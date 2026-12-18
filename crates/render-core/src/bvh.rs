//! Pure-Rust 4-wide SIMD BVH (`BVH4`) primary ray-caster for ultra-dense multi-view scenes.
//!
//! - Fast parallel 8-bin SAH BVH2 builder collapsed into 64-byte-aligned SoA `Bvh4Node`s;
//! - 4-wide SIMD (`F32x4`) slab intersection testing all 4 child AABBs simultaneously;
//! - Nearest-first traversal stack with tight `t_max` pruning;
//! - Exact camera, near-plane, CAD shading, RGSS-4 / SSAA 4x4, CAD grid, and directional cavity
//!   parity with the tile rasterizer;
//! - Zero C/C++ dependencies; lazily cached on `Scene` and reused across views.

use std::thread;

use crate::camera::{ResolvedCamera, ResolvedProjection};
use crate::grid::OrthoGrid;
use crate::math::{Aabb, Vec3};
use crate::mesh::Scene;
use crate::rasterizer::{
    apply_cad_cavity_band, pack_rgb, part_color, shade_triangle, AaMode, RenderOptions,
};
use crate::simd_rast::F32x4;

const LEAF_MAX: usize = 4;
const SAH_BINS: usize = 8;
const CHILD_EMPTY: u32 = u32::MAX;
const CHILD_LEAF_BIT: u32 = 0x8000_0000;

const RGSS4_OFFSETS: [(f32, f32); 4] = [
    (-0.375, -0.125),
    (-0.125, 0.375),
    (0.125, -0.375),
    (0.375, 0.125),
];

/// Compact 64-byte-aligned 4-wide BVH internal node (SoA child bounds for 1-pass `F32x4` slab test).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct Bvh4Node {
    min_x: [f32; 4],
    max_x: [f32; 4],
    min_y: [f32; 4],
    max_y: [f32; 4],
    min_z: [f32; 4],
    max_z: [f32; 4],
    /// `CHILD_EMPTY` = unused slot; bit 31 = leaf index; bit 31 clear = internal `Bvh4Node` index.
    child: [u32; 4],
}

impl Bvh4Node {
    fn empty() -> Self {
        Self {
            min_x: [f32::INFINITY; 4],
            max_x: [f32::NEG_INFINITY; 4],
            min_y: [f32::INFINITY; 4],
            max_y: [f32::NEG_INFINITY; 4],
            min_z: [f32::INFINITY; 4],
            max_z: [f32::NEG_INFINITY; 4],
            child: [CHILD_EMPTY; 4],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BvhLeaf {
    prim_start: u32,
    prim_count: u32,
}

/// Temporary binary BVH2 node used during construction before collapsing to `Bvh4Node`.
#[derive(Clone, Copy)]
struct Bvh2Node {
    aabb: Aabb,
    /// When `count > 0`, `left_or_first` is `prim_start`; else `left_or_first` is left child index
    /// and `right` is right child index.
    left_or_first: u32,
    right: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct BuildPrim {
    aabb: Aabb,
    centroid: [f32; 3],
    tri_idx: u32,
}

/// Pure-Rust 4-wide BVH acceleration structure lazily cached on `Scene`.
#[derive(Clone, Debug)]
pub struct Bvh4 {
    nodes: Vec<Bvh4Node>,
    leaves: Vec<BvhLeaf>,
    prim_indices: Vec<u32>,
    /// Root child handle (supports single-leaf tiny meshes cleanly).
    root: u32,
}

#[inline(always)]
fn aabb_surface_area(a: &Aabb) -> f32 {
    let e = a.extents();
    if e.x < 0.0 || e.y < 0.0 || e.z < 0.0 {
        return 0.0;
    }
    2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
}

#[inline(always)]
fn aabb_union(a: Aabb, b: Aabb) -> Aabb {
    Aabb {
        min: Vec3::new(
            a.min.x.min(b.min.x),
            a.min.y.min(b.min.y),
            a.min.z.min(b.min.z),
        ),
        max: Vec3::new(
            a.max.x.max(b.max.x),
            a.max.y.max(b.max.y),
            a.max.z.max(b.max.z),
        ),
    }
}

/// Partition `prims` in-place using 8-bin SAH across all 3 axes (median fallback if bins collapse).
fn partition_sah(prims: &mut [BuildPrim]) -> (Aabb, usize) {
    let n = prims.len();
    let mut bounds = Aabb::empty();
    let mut c_min = [f32::INFINITY; 3];
    let mut c_max = [f32::NEG_INFINITY; 3];
    for p in prims.iter() {
        bounds = aabb_union(bounds, p.aabb);
        for k in 0..3 {
            if p.centroid[k] < c_min[k] {
                c_min[k] = p.centroid[k];
            }
            if p.centroid[k] > c_max[k] {
                c_max[k] = p.centroid[k];
            }
        }
    }

    if n <= LEAF_MAX {
        return (bounds, 0);
    }

    let parent_area = aabb_surface_area(&bounds);
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0f32;

    for axis in 0..3 {
        let extent = c_max[axis] - c_min[axis];
        if !extent.is_finite() || extent <= 1e-12 {
            continue;
        }
        let scale = (SAH_BINS as f32) / extent;
        let mut bin_bounds = [Aabb::empty(); SAH_BINS];
        let mut bin_counts = [0u32; SAH_BINS];

        for p in prims.iter() {
            let b = (((p.centroid[axis] - c_min[axis]) * scale) as usize).min(SAH_BINS - 1);
            bin_counts[b] += 1;
            bin_bounds[b] = aabb_union(bin_bounds[b], p.aabb);
        }

        let mut left_area = [0.0f32; SAH_BINS - 1];
        let mut left_count = [0u32; SAH_BINS - 1];
        let mut acc_b = Aabb::empty();
        let mut acc_c = 0u32;
        for i in 0..(SAH_BINS - 1) {
            acc_c += bin_counts[i];
            if bin_counts[i] > 0 {
                acc_b = aabb_union(acc_b, bin_bounds[i]);
            }
            left_count[i] = acc_c;
            left_area[i] = if acc_c > 0 { aabb_surface_area(&acc_b) } else { 0.0 };
        }

        let mut right_b = Aabb::empty();
        let mut right_c = 0u32;
        for i in (0..(SAH_BINS - 1)).rev() {
            let bi = i + 1;
            right_c += bin_counts[bi];
            if bin_counts[bi] > 0 {
                right_b = aabb_union(right_b, bin_bounds[bi]);
            }
            if left_count[i] == 0 || right_c == 0 {
                continue;
            }
            let r_area = aabb_surface_area(&right_b);
            let cost = left_count[i] as f32 * left_area[i] + right_c as f32 * r_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = c_min[axis] + (bi as f32) * (extent / SAH_BINS as f32);
            }
        }
    }

    let leaf_cost = (n as f32) * parent_area;
    if best_cost >= leaf_cost && n <= 8 {
        return (bounds, 0);
    }

    // In-place Hoare-style partition on `best_axis` vs `best_split_pos`.
    let mut mid = if best_cost.is_finite() {
        let mut i = 0usize;
        let mut j = n;
        while i < j {
            if prims[i].centroid[best_axis] < best_split_pos {
                i += 1;
            } else {
                j -= 1;
                prims.swap(i, j);
            }
        }
        i
    } else {
        0
    };

    // Fallback to median split if all centroids fell on one side.
    if mid == 0 || mid == n {
        let mut axis = 0usize;
        let e0 = c_max[0] - c_min[0];
        let e1 = c_max[1] - c_min[1];
        let e2 = c_max[2] - c_min[2];
        if e1 > e0 && e1 >= e2 {
            axis = 1;
        } else if e2 > e0 && e2 > e1 {
            axis = 2;
        }
        mid = n / 2;
        prims.select_nth_unstable_by(mid, |a, b| {
            a.centroid[axis]
                .partial_cmp(&b.centroid[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    (bounds, mid)
}

fn build_bvh2_serial(
    prims: &mut [BuildPrim],
    base_offset: usize,
    nodes: &mut Vec<Bvh2Node>,
) -> u32 {
    let my_idx = nodes.len() as u32;
    nodes.push(Bvh2Node {
        aabb: Aabb::empty(),
        left_or_first: base_offset as u32,
        right: 0,
        count: prims.len() as u32,
    });

    let (bounds, mid) = partition_sah(prims);
    nodes[my_idx as usize].aabb = bounds;
    if mid == 0 {
        return my_idx;
    }

    let (left_slice, right_slice) = prims.split_at_mut(mid);
    let left_idx = build_bvh2_serial(left_slice, base_offset, nodes);
    let right_idx = build_bvh2_serial(right_slice, base_offset + mid, nodes);
    nodes[my_idx as usize].left_or_first = left_idx;
    nodes[my_idx as usize].right = right_idx;
    nodes[my_idx as usize].count = 0;
    my_idx
}

/// Parallel top-level BVH2 builder (splits down to depth `par_depth` across CPU threads, then serial).
fn build_bvh2_parallel(
    prims: &mut [BuildPrim],
    base_offset: usize,
    par_depth: usize,
) -> Vec<Bvh2Node> {
    if par_depth == 0 || prims.len() < 16_384 {
        let mut nodes = Vec::with_capacity((prims.len() / 2).max(1));
        build_bvh2_serial(prims, base_offset, &mut nodes);
        return nodes;
    }

    let (bounds, mid) = partition_sah(prims);
    if mid == 0 {
        return vec![Bvh2Node {
            aabb: bounds,
            left_or_first: base_offset as u32,
            right: 0,
            count: prims.len() as u32,
        }];
    }

    let (left_slice, right_slice) = prims.split_at_mut(mid);
    let (left_nodes, right_nodes) = thread::scope(|s| {
        let hl = s.spawn(move || build_bvh2_parallel(left_slice, base_offset, par_depth - 1));
        let rn = build_bvh2_parallel(right_slice, base_offset + mid, par_depth - 1);
        let ln = hl.join().expect("BVH2 build worker panicked");
        (ln, rn)
    });

    let left_offset = 1u32;
    let right_offset = 1u32 + left_nodes.len() as u32;
    let mut merged = Vec::with_capacity(1 + left_nodes.len() + right_nodes.len());
    merged.push(Bvh2Node {
        aabb: bounds,
        left_or_first: left_offset,
        right: right_offset,
        count: 0,
    });
    for mut n in left_nodes {
        if n.count == 0 {
            n.left_or_first += left_offset;
            n.right += left_offset;
        }
        merged.push(n);
    }
    for mut n in right_nodes {
        if n.count == 0 {
            n.left_or_first += right_offset;
            n.right += right_offset;
        }
        merged.push(n);
    }
    merged
}

/// Collapse a binary BVH2 into a 4-wide `Bvh4` tree by expanding the largest-area internal child
/// up to 4 children per node.
fn collapse_to_bvh4(
    bvh2: &[Bvh2Node],
    b2_idx: u32,
    nodes4: &mut Vec<Bvh4Node>,
    leaves: &mut Vec<BvhLeaf>,
) -> u32 {
    let root_node = bvh2[b2_idx as usize];
    if root_node.count > 0 {
        let li = leaves.len() as u32;
        leaves.push(BvhLeaf {
            prim_start: root_node.left_or_first,
            prim_count: root_node.count,
        });
        return CHILD_LEAF_BIT | li;
    }

    // Collect up to 4 children by repeatedly expanding the internal child with largest surface area.
    let mut children = [0u32; 4];
    let mut num_children = 2usize;
    children[0] = root_node.left_or_first;
    children[1] = root_node.right;

    while num_children < 4 {
        let mut best_slot = None;
        let mut best_area = -1.0f32;
        for (slot, &ci) in children[..num_children].iter().enumerate() {
            let cn = bvh2[ci as usize];
            if cn.count == 0 {
                let area = aabb_surface_area(&cn.aabb);
                if area > best_area {
                    best_area = area;
                    best_slot = Some(slot);
                }
            }
        }
        let Some(slot) = best_slot else {
            break;
        };
        let expand = bvh2[children[slot] as usize];
        children[slot] = expand.left_or_first;
        children[num_children] = expand.right;
        num_children += 1;
    }

    let my_idx = nodes4.len() as u32;
    nodes4.push(Bvh4Node::empty());

    let mut n4 = Bvh4Node::empty();
    for slot in 0..num_children {
        let c2 = bvh2[children[slot] as usize];
        n4.min_x[slot] = c2.aabb.min.x;
        n4.max_x[slot] = c2.aabb.max.x;
        n4.min_y[slot] = c2.aabb.min.y;
        n4.max_y[slot] = c2.aabb.max.y;
        n4.min_z[slot] = c2.aabb.min.z;
        n4.max_z[slot] = c2.aabb.max.z;
        n4.child[slot] = collapse_to_bvh4(bvh2, children[slot], nodes4, leaves);
    }
    nodes4[my_idx as usize] = n4;
    my_idx
}

impl Bvh4 {
    /// Build a 4-wide SIMD BVH over all triangles in `scene`.
    pub fn build(scene: &Scene) -> Option<Self> {
        let t_len = scene.indices.len();
        if t_len == 0 || t_len >= (CHILD_LEAF_BIT as usize) {
            return None;
        }

        let verts = &scene.vertices;
        let mut prims: Vec<BuildPrim> = Vec::with_capacity(t_len);
        for (ti, &[i0, i1, i2]) in scene.indices.iter().enumerate() {
            let p0 = verts[i0 as usize];
            let p1 = verts[i1 as usize];
            let p2 = verts[i2 as usize];
            let min = Vec3::new(
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
            );
            let max = Vec3::new(
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            );
            let centroid = [
                (min.x + max.x) * 0.5,
                (min.y + max.y) * 0.5,
                (min.z + max.z) * 0.5,
            ];
            prims.push(BuildPrim {
                aabb: Aabb { min, max },
                centroid,
                tri_idx: ti as u32,
            });
        }

        let avail = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let par_depth = if avail >= 8 && t_len >= 65_536 {
            3
        } else if avail >= 4 && t_len >= 32_768 {
            2
        } else if avail >= 2 && t_len >= 16_384 {
            1
        } else {
            0
        };

        let bvh2 = build_bvh2_parallel(&mut prims, 0, par_depth);
        let prim_indices: Vec<u32> = prims.into_iter().map(|p| p.tri_idx).collect();

        let mut nodes = Vec::with_capacity((bvh2.len() / 3).max(1));
        let mut leaves = Vec::with_capacity((t_len / LEAF_MAX).max(1));
        let root = collapse_to_bvh4(&bvh2, 0, &mut nodes, &mut leaves);

        Some(Self {
            nodes,
            leaves,
            prim_indices,
            root,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<Bvh4Node>()
            + self.leaves.capacity() * std::mem::size_of::<BvhLeaf>()
            + self.prim_indices.capacity() * std::mem::size_of::<u32>()
    }

    /// Trace a single primary ray `(orig, dir)` in `[t_min, +inf)`, returning `(t_hit, tri_idx)`.
    #[inline]
    fn intersect_ray(
        &self,
        scene: &Scene,
        orig: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        backface_culling: bool,
    ) -> Option<(f32, u32)> {
        let inv_dir = [
            if dir[0].abs() > 1e-20 { 1.0 / dir[0] } else { 1e20_f32.copysign(dir[0]) },
            if dir[1].abs() > 1e-20 { 1.0 / dir[1] } else { 1e20_f32.copysign(dir[1]) },
            if dir[2].abs() > 1e-20 { 1.0 / dir[2] } else { 1e20_f32.copysign(dir[2]) },
        ];

        let ox4 = F32x4::splat(orig[0]);
        let oy4 = F32x4::splat(orig[1]);
        let oz4 = F32x4::splat(orig[2]);
        let idx4 = F32x4::splat(inv_dir[0]);
        let idy4 = F32x4::splat(inv_dir[1]);
        let idz4 = F32x4::splat(inv_dir[2]);
        let tmin4 = F32x4::splat(t_min);

        let mut t_best = f32::INFINITY;
        let mut hit_tri = u32::MAX;

        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (self.root, t_min);

        let verts = &scene.vertices;
        let indices = &scene.indices;

        while sp > 0 {
            sp -= 1;
            let (node_ref, node_t) = stack[sp];
            if node_t >= t_best {
                continue;
            }

            if (node_ref & CHILD_LEAF_BIT) != 0 {
                let leaf = self.leaves[(node_ref & !CHILD_LEAF_BIT) as usize];
                let start = leaf.prim_start as usize;
                let end = start + leaf.prim_count as usize;
                for &ti in &self.prim_indices[start..end] {
                    let [i0, i1, i2] = indices[ti as usize];
                    let v0 = verts[i0 as usize];
                    let v1 = verts[i1 as usize];
                    let v2 = verts[i2 as usize];

                    // Möller-Trumbore ray-triangle intersection.
                    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                    let pvec = [
                        dir[1] * e2[2] - dir[2] * e2[1],
                        dir[2] * e2[0] - dir[0] * e2[2],
                        dir[0] * e2[1] - dir[1] * e2[0],
                    ];
                    let det = e1[0] * pvec[0] + e1[1] * pvec[1] + e1[2] * pvec[2];
                    if backface_culling {
                        if det <= 1e-12 {
                            continue;
                        }
                    } else if det.abs() <= 1e-12 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let tvec = [orig[0] - v0[0], orig[1] - v0[1], orig[2] - v0[2]];
                    let u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det;
                    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
                        continue;
                    }
                    let qvec = [
                        tvec[1] * e1[2] - tvec[2] * e1[1],
                        tvec[2] * e1[0] - tvec[0] * e1[2],
                        tvec[0] * e1[1] - tvec[1] * e1[0],
                    ];
                    let v = (dir[0] * qvec[0] + dir[1] * qvec[1] + dir[2] * qvec[2]) * inv_det;
                    if v < -1e-6 || u + v > 1.0 + 1e-6 {
                        continue;
                    }
                    let t = (e2[0] * qvec[0] + e2[1] * qvec[1] + e2[2] * qvec[2]) * inv_det;
                    if t >= t_min && t < t_best {
                        t_best = t;
                        hit_tri = ti;
                    }
                }
                continue;
            }

            // Internal BVH4 node: 4-wide SIMD slab intersection across all 4 children simultaneously!
            let node = &self.nodes[node_ref as usize];
            let tx0 = F32x4::load_slice(&node.min_x).sub(ox4).mul(idx4);
            let tx1 = F32x4::load_slice(&node.max_x).sub(ox4).mul(idx4);
            let tmin_x = tx0.min(tx1);
            let tmax_x = tx0.max(tx1);

            let ty0 = F32x4::load_slice(&node.min_y).sub(oy4).mul(idy4);
            let ty1 = F32x4::load_slice(&node.max_y).sub(oy4).mul(idy4);
            let tmin_y = ty0.min(ty1);
            let tmax_y = ty0.max(ty1);

            let tz0 = F32x4::load_slice(&node.min_z).sub(oz4).mul(idz4);
            let tz1 = F32x4::load_slice(&node.max_z).sub(oz4).mul(idz4);
            let tmin_z = tz0.min(tz1);
            let tmax_z = tz0.max(tz1);

            let t_enter = tmin_x.max(tmin_y).max(tmin_z).max(tmin4);
            let t_exit = tmax_x.min(tmax_y).min(tmax_z).min(F32x4::splat(t_best));
            let mask = t_enter.cmple(t_exit).movemask();
            if mask == 0 {
                continue;
            }

            let enters = t_enter.to_array();
            // Collect up to 4 hit children and sort descending by `t_enter` so nearest is popped first!
            let mut hits = [(0u32, 0.0f32); 4];
            let mut nh = 0usize;
            for lane in 0..4 {
                if (mask & (1u32 << lane)) != 0 {
                    let c = node.child[lane];
                    if c != CHILD_EMPTY {
                        hits[nh] = (c, enters[lane]);
                        nh += 1;
                    }
                }
            }
            // Tiny sorting network for nh <= 4 (descending by enter distance -> nearest on top of stack).
            for i in 1..nh {
                let key = hits[i];
                let mut j = i;
                while j > 0 && hits[j - 1].1 < key.1 {
                    hits[j] = hits[j - 1];
                    j -= 1;
                }
                hits[j] = key;
            }
            for item in &hits[..nh] {
                if sp < 64 {
                    stack[sp] = *item;
                    sp += 1;
                }
            }
        }

        if hit_tri != u32::MAX {
            Some((t_best, hit_tri))
        } else {
            None
        }
    }
}

struct BvhShadeCache {
    keys: [u32; 64],
    vals: [u32; 64],
    part_cursor: usize,
}

impl BvhShadeCache {
    #[inline(always)]
    fn new() -> Self {
        Self {
            keys: [u32::MAX; 64],
            vals: [0u32; 64],
            part_cursor: 0,
        }
    }
}

/// Render one resolved view using the pure-Rust SIMD `BVH4` ray-caster into horizontal RGB strips
/// (reusing the exact same CAD shading, OrthoGrid, and directional CAD cavity as the rasterizer).
pub(crate) fn render_bvh4_to_rgb_strips(
    scene: &Scene,
    cam: &ResolvedCamera,
    opts: &RenderOptions,
    max_threads: usize,
    reserve_bottom_px: usize,
) -> Result<Vec<(usize, usize, Vec<u8>)>, String> {
    let bvh = scene
        .get_or_build_bvh4()
        .ok_or_else(|| "Failed to build BVH4 acceleration structure".to_string())?;

    let width = opts.width as usize;
    let height = opts.height as usize;
    let bg_packed = pack_rgb(opts.background);
    let grid = if opts.show_grid {
        OrthoGrid::try_build(cam, width, height)
    } else {
        None
    };

    let part_ends: Vec<(usize, u32)> = scene
        .parts
        .iter()
        .map(|p| (p.tri_end, p.part_index))
        .collect();

    let [ox_w, oy_w, oz_w] = cam.origin;
    let basis = cam.basis;
    let hw = width as f64 * 0.5;
    let hh = height as f64 * 0.5;

    let (is_persp, ortho_px_per_unit, ortho_pullback, persp_fx, persp_fy, persp_near) =
        match cam.projection {
            ResolvedProjection::Orthographic { half_extent } => {
                let min_dim = width.min(height) as f64;
                let ppu = min_dim / (2.0 * half_extent.max(1e-12));
                if !ppu.is_finite() || ppu <= 0.0 {
                    return Err("Orthographic projection scale overflowed".to_string());
                }
                let sc = scene.aabb.center_f64();
                let diag = scene.aabb.bounding_radius_f64() * 2.0 + 1.0;
                let fwd_dist = ((sc[0] - ox_w) * basis.forward.x as f64
                    + (sc[1] - oy_w) * basis.forward.y as f64
                    + (sc[2] - oz_w) * basis.forward.z as f64)
                    .abs();
                (false, ppu, fwd_dist + diag * 2.0, 0.0, 0.0, 0.0)
            }
            ResolvedProjection::Perspective {
                tan_half_fov_y,
                near,
            } => {
                let fy = (height as f64 * 0.5) / tan_half_fov_y;
                if !fy.is_finite() || fy <= 0.0 {
                    return Err("Perspective focal length overflowed".to_string());
                }
                (true, 0.0, 0.0, fy, fy, near)
            }
        };

    let num_strips = max_threads.clamp(1, height.div_ceil(16).max(1)).min(16);
    let strip_rows = height.div_ceil(num_strips);

    let shade_tri = |tri_idx: u32, cache: &mut BvhShadeCache| -> u32 {
        let slot = ((tri_idx.wrapping_mul(0x9E37_79B1)) >> 26) as usize & 63;
        if cache.keys[slot] == tri_idx {
            return cache.vals[slot];
        }
        let ti = tri_idx as usize;
        let [i0, i1, i2] = scene.indices[ti];
        let p_idx = if !opts.color_by_part || part_ends.is_empty() {
            0
        } else if part_ends.len() == 1 {
            part_ends[0].1
        } else {
            let pos = cache.part_cursor;
            let start = if pos == 0 { 0 } else { part_ends[pos - 1].0 };
            if pos < part_ends.len() && ti >= start && ti < part_ends[pos].0 {
                part_ends[pos].1
            } else {
                let np = part_ends.partition_point(|&(end, _)| end <= ti);
                cache.part_cursor = np;
                part_ends.get(np).map_or(0, |&(_, p)| p)
            }
        };
        let base = part_color(p_idx, opts.color_by_part, opts.base_color);
        let to_cam = |p: [f32; 3]| -> Vec3 {
            let dx = p[0] as f64 - ox_w;
            let dy = p[1] as f64 - oy_w;
            let dz = p[2] as f64 - oz_w;
            Vec3::new(
                (dx * basis.right.x as f64 + dy * basis.right.y as f64 + dz * basis.right.z as f64)
                    as f32,
                (dx * basis.up.x as f64 + dy * basis.up.y as f64 + dz * basis.up.z as f64) as f32,
                (dx * basis.forward.x as f64
                    + dy * basis.forward.y as f64
                    + dz * basis.forward.z as f64) as f32,
            )
        };
        let c0 = to_cam(scene.vertices[i0 as usize]);
        let c1 = to_cam(scene.vertices[i1 as usize]);
        let c2 = to_cam(scene.vertices[i2 as usize]);
        let col = shade_triangle(c0, c1, c2, base, is_persp).unwrap_or_else(|| {
            pack_rgb([
                (base[0] as f32 * 0.5) as u8,
                (base[1] as f32 * 0.5) as u8,
                (base[2] as f32 * 0.5) as u8,
            ])
        });
        cache.keys[slot] = tri_idx;
        cache.vals[slot] = col;
        col
    };

    let trace_sample = |sx: f64, sy: f64| -> Option<(f32, u32)> {
        if !is_persp {
            let u = (sx - hw) / ortho_px_per_unit;
            let v = (hh - sy) / ortho_px_per_unit;
            let orig = [
                (ox_w + basis.right.x as f64 * u + basis.up.x as f64 * v
                    - basis.forward.x as f64 * ortho_pullback) as f32,
                (oy_w + basis.right.y as f64 * u + basis.up.y as f64 * v
                    - basis.forward.y as f64 * ortho_pullback) as f32,
                (oz_w + basis.right.z as f64 * u + basis.up.z as f64 * v
                    - basis.forward.z as f64 * ortho_pullback) as f32,
            ];
            let dir = [basis.forward.x, basis.forward.y, basis.forward.z];
            let (t, tri_idx) = bvh.intersect_ray(scene, orig, dir, 0.0, opts.backface_culling)?;
            let depth_px = ((t as f64 - ortho_pullback) * ortho_px_per_unit) as f32;
            Some((depth_px, tri_idx))
        } else {
            let rx = (sx - hw) / persp_fx;
            let ry = (hh - sy) / persp_fy;
            let orig = [ox_w as f32, oy_w as f32, oz_w as f32];
            let dir = [
                (basis.right.x as f64 * rx + basis.up.x as f64 * ry + basis.forward.x as f64) as f32,
                (basis.right.y as f64 * rx + basis.up.y as f64 * ry + basis.forward.y as f64) as f32,
                (basis.right.z as f64 * rx + basis.up.z as f64 * ry + basis.forward.z as f64) as f32,
            ];
            bvh.intersect_ray(scene, orig, dir, persp_near, opts.backface_culling)
        }
    };

    let render_strip = |y0: usize, y1: usize| -> (usize, usize, Vec<u8>, Option<Vec<f32>>) {
        let sh = y1 - y0;
        let mut strip_rgb = vec![0u8; width * sh * 3];
        let mut strip_z = if opts.cavity {
            Some(vec![f32::INFINITY; width * sh])
        } else {
            None
        };
        let mut cache = BvhShadeCache::new();

        for ly in 0..sh {
            let py = y0 + ly;
            let row_px = ly * width;
            for px in 0..width {
                let bg = if let Some(ref g) = grid {
                    pack_rgb(g.bg_color_at(px, py, opts.background))
                } else {
                    bg_packed
                };
                let di = (row_px + px) * 3;
                match opts.aa_mode {
                    AaMode::None => {
                        let (c, z) = match trace_sample(px as f64 + 0.5, py as f64 + 0.5) {
                            Some((zd, ti)) => (shade_tri(ti, &mut cache), zd),
                            None => (bg, f32::INFINITY),
                        };
                        strip_rgb[di] = (c & 0xFF) as u8;
                        strip_rgb[di + 1] = ((c >> 8) & 0xFF) as u8;
                        strip_rgb[di + 2] = ((c >> 16) & 0xFF) as u8;
                        if let Some(ref mut sz) = strip_z {
                            sz[row_px + px] = z;
                        }
                    }
                    AaMode::Rgss4 => {
                        let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                        let mut z_sum = 0.0f32;
                        let mut z_min = f32::INFINITY;
                        let mut z_max = f32::NEG_INFINITY;
                        let mut z_cnt = 0u32;
                        for &(dx, dy) in &RGSS4_OFFSETS {
                            let c = match trace_sample(
                                px as f64 + 0.5 + dx as f64,
                                py as f64 + 0.5 + dy as f64,
                            ) {
                                Some((zd, ti)) => {
                                    if zd.is_finite() {
                                        z_sum += zd;
                                        if zd < z_min { z_min = zd; }
                                        if zd > z_max { z_max = zd; }
                                        z_cnt += 1;
                                    }
                                    shade_tri(ti, &mut cache)
                                }
                                None => bg,
                            };
                            sr += c & 0xFF;
                            sg += (c >> 8) & 0xFF;
                            sb += (c >> 16) & 0xFF;
                        }
                        strip_rgb[di] = ((sr + 2) >> 2) as u8;
                        strip_rgb[di + 1] = ((sg + 2) >> 2) as u8;
                        strip_rgb[di + 2] = ((sb + 2) >> 2) as u8;
                        if let Some(ref mut sz) = strip_z {
                            if z_cnt == 4 {
                                let coherent = if is_persp {
                                    (z_max - z_min) <= z_min * 0.15
                                } else {
                                    (z_max - z_min) <= 4.0
                                };
                                sz[row_px + px] = if coherent {
                                    z_sum * 0.25
                                } else {
                                    f32::INFINITY
                                };
                            }
                        }
                    }
                    AaMode::Grid4x4 => {
                        let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                        let mut z_sum = 0.0f32;
                        let mut z_min = f32::INFINITY;
                        let mut z_max = f32::NEG_INFINITY;
                        let mut z_cnt = 0u32;
                        for sy_i in 0..4 {
                            let sy = py as f64 + (sy_i as f64 + 0.5) * 0.25;
                            for sx_i in 0..4 {
                                let sx = px as f64 + (sx_i as f64 + 0.5) * 0.25;
                                let c = match trace_sample(sx, sy) {
                                    Some((zd, ti)) => {
                                        if zd.is_finite() {
                                            z_sum += zd;
                                            if zd < z_min { z_min = zd; }
                                            if zd > z_max { z_max = zd; }
                                            z_cnt += 1;
                                        }
                                        shade_tri(ti, &mut cache)
                                    }
                                    None => bg,
                                };
                                sr += c & 0xFF;
                                sg += (c >> 8) & 0xFF;
                                sb += (c >> 16) & 0xFF;
                            }
                        }
                        strip_rgb[di] = ((sr + 8) >> 4) as u8;
                        strip_rgb[di + 1] = ((sg + 8) >> 4) as u8;
                        strip_rgb[di + 2] = ((sb + 8) >> 4) as u8;
                        if let Some(ref mut sz) = strip_z {
                            if z_cnt == 16 {
                                let coherent = if is_persp {
                                    (z_max - z_min) <= z_min * 0.15
                                } else {
                                    (z_max - z_min) <= 4.0
                                };
                                sz[row_px + px] = if coherent {
                                    z_sum * (1.0 / 16.0)
                                } else {
                                    f32::INFINITY
                                };
                            }
                        }
                    }
                }
            }
        }
        (y0, sh, strip_rgb, strip_z)
    };

    let strips = if num_strips <= 1 {
        vec![render_strip(0, height)]
    } else {
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_strips);
            let mut y0 = 0usize;
            while y0 < height {
                let y1 = (y0 + strip_rows).min(height);
                handles.push(s.spawn(move || render_strip(y0, y1)));
                y0 = y1;
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("BVH4 strip worker panicked"))
                .collect()
        })
    };

    if opts.cavity {
        let mut rgbs: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(strips.len());
        let mut zs: Vec<(Vec<f32>, usize)> = Vec::with_capacity(strips.len());
        for (y0, sh, rgb, sz) in strips {
            rgbs.push((y0, sh, rgb));
            zs.push((sz.unwrap_or_default(), sh));
        }
        let persp_fy_opt = if is_persp { Some(persp_fy as f32) } else { None };
        let n = rgbs.len();
        thread::scope(|s| {
            for (idx, (y0, sh, rgb)) in rgbs.iter_mut().enumerate() {
                let prev_z = if idx > 0 {
                    Some((zs[idx - 1].0.as_slice(), zs[idx - 1].1))
                } else {
                    None
                };
                let cur_z = zs[idx].0.as_slice();
                let next_z = if idx + 1 < n {
                    Some((zs[idx + 1].0.as_slice(), zs[idx + 1].1))
                } else {
                    None
                };
                let cur_h = *sh;
                let cur_y0 = *y0;
                let grid_ref = &grid;
                s.spawn(move || {
                    apply_cad_cavity_band(
                        rgb, width, 0, width, prev_z, cur_z, cur_h, next_z, persp_fy_opt,
                    );
                    if let Some(ref g) = grid_ref {
                        g.draw_labels_in_band(rgb, width, 0, cur_y0, cur_h, reserve_bottom_px);
                    }
                });
            }
        });
        return Ok(rgbs);
    }

    let mut rgbs: Vec<(usize, usize, Vec<u8>)> = strips
        .into_iter()
        .map(|(y0, sh, rgb, _)| (y0, sh, rgb))
        .collect();
    if let Some(ref g) = grid {
        for (y0, sh, rgb) in &mut rgbs {
            g.draw_labels_in_band(rgb, width, 0, *y0, *sh, reserve_bottom_px);
        }
    }
    Ok(rgbs)
}
