//! Pure-Rust 4-wide SIMD BVH (`BVH4`) primary ray-caster for ultra-dense multi-view scenes.
//!
//! - Parallel 1-pass 3-axis 8-bin SAH BVH2 builder (with balanced-depth safeguard) collapsed
//!   into 64-byte-aligned 128-byte SoA `Bvh4Node`s;
//! - Scene-relative coordinates (`origin_offset: [f64; 3]`) preserving full precision on high-offset
//!   scenes (`X = 2^24`) and eliminating orthographic pullback cancellation (`B2`);
//! - Exact IEEE parallel-ray slab handling for `dir == ±0` (`B1`);
//! - Scale-invariant `f64` Möller-Trumbore intersection supporting scales from `1e-7` to `1e11`
//!   with zero barycentric silhouette bloat (`B3`, `B4`) and deterministic `tri_idx` ties (`S2`);
//! - Inline 64-entry stack with automatic per-worker `Vec` spill so deep trees never drop nodes (`B5`);
//! - Strictly `O(W)` bounded-window streaming PNG output (`S1`) + immutable ortho ray context (§10.7).

use std::thread;

use crate::camera::{ResolvedCamera, ResolvedProjection};
use crate::grid::OrthoGrid;
use crate::math::{Aabb, Vec3};
use crate::mesh::Scene;
use crate::png_stream::StreamingPngEncoder;
use crate::rasterizer::{
    apply_cad_cavity_band, pack_rgb, resolve_tri_color, shade_triangle, AaMode, ClipPlane,
    RenderOptions, ResolvedLight,
};
use crate::simd_rast::F32x4;

const LEAF_MAX: usize = 4;
const SAH_BINS: usize = 8;
const MAX_SAH_DEPTH: usize = 48;
const CHILD_EMPTY: u32 = u32::MAX;
const CHILD_LEAF_BIT: u32 = 0x8000_0000;
/// Bounded streaming window height (rows) keeping uncompressed BVH4 frame memory strictly `O(W)`.
const STREAM_WINDOW_ROWS: usize = 128;

const RGSS4_OFFSETS: [(f32, f32); 4] = [
    (-0.375, -0.125),
    (-0.125, 0.375),
    (0.125, -0.375),
    (0.375, 0.125),
];

/// 64-byte-aligned, 128-byte 4-wide BVH internal node (SoA child bounds for 1-pass `F32x4` slab test).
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

#[derive(Clone, Copy)]
struct Bvh2Node {
    aabb: Aabb,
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

/// Pure-Rust 4-wide SIMD BVH acceleration structure stored in scene-relative coordinates.
#[derive(Clone, Debug)]
pub struct Bvh4 {
    /// World-space reference origin subtracted in `f64` before storing `f32` bounds (`B2`).
    origin_offset: [f64; 3],
    nodes: Vec<Bvh4Node>,
    leaves: Vec<BvhLeaf>,
    prim_indices: Vec<u32>,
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

/// Conservatively pad a scene-relative `f32` AABB using both coordinate magnitude and box extent
/// so planar boxes passing through `0.0` (exact scene center) never collapse to zero thickness
/// when subtracted from distant ray origins (Bug #3).
#[inline(always)]
fn pad_aabb_ulp(a: Aabb) -> Aabb {
    let ext = (a.max.x - a.min.x)
        .max(a.max.y - a.min.y)
        .max(a.max.z - a.min.z)
        .max(0.0);
    let floor_pad = ext * 1e-5 + f32::MIN_POSITIVE;
    let pad = |v: f32| (v.abs() * 1e-5).max(floor_pad);
    Aabb {
        min: Vec3::new(
            a.min.x - pad(a.min.x),
            a.min.y - pad(a.min.y),
            a.min.z - pad(a.min.z),
        ),
        max: Vec3::new(
            a.max.x + pad(a.max.x),
            a.max.y + pad(a.max.y),
            a.max.z + pad(a.max.z),
        ),
    }
}

/// Partition `prims` in-place using single-pass 3-axis 8-bin SAH (§10.5), with a balanced median
/// split safeguard at deep recursion depths (`B5`).
fn partition_sah(prims: &mut [BuildPrim], depth: usize) -> (Aabb, usize) {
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

    // Balanced median split safeguard prevents pathological deep overlapping trees (B5).
    if depth >= MAX_SAH_DEPTH {
        let mut axis = 0usize;
        let e0 = c_max[0] - c_min[0];
        let e1 = c_max[1] - c_min[1];
        let e2 = c_max[2] - c_min[2];
        if e1 > e0 && e1 >= e2 {
            axis = 1;
        } else if e2 > e0 && e2 > e1 {
            axis = 2;
        }
        let mid = n / 2;
        prims.select_nth_unstable_by(mid, |a, b| {
            a.centroid[axis]
                .partial_cmp(&b.centroid[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        return (bounds, mid);
    }

    let parent_area = aabb_surface_area(&bounds);
    let extents = [
        c_max[0] - c_min[0],
        c_max[1] - c_min[1],
        c_max[2] - c_min[2],
    ];
    let active_axis = [
        extents[0].is_finite() && extents[0] > 0.0,
        extents[1].is_finite() && extents[1] > 0.0,
        extents[2].is_finite() && extents[2] > 0.0,
    ];
    let scales = [
        if active_axis[0] {
            (SAH_BINS as f32) / extents[0]
        } else {
            0.0
        },
        if active_axis[1] {
            (SAH_BINS as f32) / extents[1]
        } else {
            0.0
        },
        if active_axis[2] {
            (SAH_BINS as f32) / extents[2]
        } else {
            0.0
        },
    ];

    // Single pass accumulates all 3 axis histograms simultaneously (§10.5).
    let mut bin_bounds = [[Aabb::empty(); SAH_BINS]; 3];
    let mut bin_counts = [[0u32; SAH_BINS]; 3];
    if active_axis[0] || active_axis[1] || active_axis[2] {
        for p in prims.iter() {
            for axis in 0..3 {
                if active_axis[axis] {
                    let b = (((p.centroid[axis] - c_min[axis]) * scales[axis]) as usize)
                        .min(SAH_BINS - 1);
                    bin_counts[axis][b] += 1;
                    bin_bounds[axis][b] = aabb_union(bin_bounds[axis][b], p.aabb);
                }
            }
        }
    }

    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0f32;

    for axis in 0..3 {
        if !active_axis[axis] {
            continue;
        }
        let mut left_area = [0.0f32; SAH_BINS - 1];
        let mut left_count = [0u32; SAH_BINS - 1];
        let mut acc_b = Aabb::empty();
        let mut acc_c = 0u32;
        for i in 0..(SAH_BINS - 1) {
            acc_c += bin_counts[axis][i];
            if bin_counts[axis][i] > 0 {
                acc_b = aabb_union(acc_b, bin_bounds[axis][i]);
            }
            left_count[i] = acc_c;
            left_area[i] = if acc_c > 0 {
                aabb_surface_area(&acc_b)
            } else {
                0.0
            };
        }

        let mut right_b = Aabb::empty();
        let mut right_c = 0u32;
        for i in (0..(SAH_BINS - 1)).rev() {
            let bi = i + 1;
            right_c += bin_counts[axis][bi];
            if bin_counts[axis][bi] > 0 {
                right_b = aabb_union(right_b, bin_bounds[axis][bi]);
            }
            if left_count[i] == 0 || right_c == 0 {
                continue;
            }
            let r_area = aabb_surface_area(&right_b);
            let cost = left_count[i] as f32 * left_area[i] + right_c as f32 * r_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = c_min[axis] + (bi as f32) * (extents[axis] / SAH_BINS as f32);
            }
        }
    }

    let leaf_cost = (n as f32) * parent_area;
    if best_cost >= leaf_cost && n <= 8 {
        return (bounds, 0);
    }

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

    if mid == 0 || mid == n {
        let mut axis = 0usize;
        if extents[1] > extents[0] && extents[1] >= extents[2] {
            axis = 1;
        } else if extents[2] > extents[0] && extents[2] > extents[1] {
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
    depth: usize,
    nodes: &mut Vec<Bvh2Node>,
) -> u32 {
    let my_idx = nodes.len() as u32;
    nodes.push(Bvh2Node {
        aabb: Aabb::empty(),
        left_or_first: base_offset as u32,
        right: 0,
        count: prims.len() as u32,
    });

    let (bounds, mid) = partition_sah(prims, depth);
    nodes[my_idx as usize].aabb = bounds;
    if mid == 0 {
        return my_idx;
    }

    let (left_slice, right_slice) = prims.split_at_mut(mid);
    let left_idx = build_bvh2_serial(left_slice, base_offset, depth + 1, nodes);
    let right_idx = build_bvh2_serial(right_slice, base_offset + mid, depth + 1, nodes);
    nodes[my_idx as usize].left_or_first = left_idx;
    nodes[my_idx as usize].right = right_idx;
    nodes[my_idx as usize].count = 0;
    my_idx
}

fn build_bvh2_parallel(
    prims: &mut [BuildPrim],
    base_offset: usize,
    depth: usize,
    par_depth: usize,
) -> Vec<Bvh2Node> {
    if par_depth == 0 || prims.len() < 16_384 {
        let mut nodes = Vec::with_capacity((prims.len() / 2).max(1));
        build_bvh2_serial(prims, base_offset, depth, &mut nodes);
        return nodes;
    }

    let (bounds, mid) = partition_sah(prims, depth);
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
        let hl =
            s.spawn(move || build_bvh2_parallel(left_slice, base_offset, depth + 1, par_depth - 1));
        let rn = build_bvh2_parallel(right_slice, base_offset + mid, depth + 1, par_depth - 1);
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
        let pb = pad_aabb_ulp(c2.aabb);
        n4.min_x[slot] = pb.min.x;
        n4.max_x[slot] = pb.max.x;
        n4.min_y[slot] = pb.min.y;
        n4.max_y[slot] = pb.max.y;
        n4.min_z[slot] = pb.min.z;
        n4.max_z[slot] = pb.max.z;
        n4.child[slot] = collapse_to_bvh4(bvh2, children[slot], nodes4, leaves);
    }
    nodes4[my_idx as usize] = n4;
    my_idx
}

/// Precomputed ray direction state (computed once per view for orthographic rays, §10.7).
#[derive(Clone, Copy)]
struct RayDirCtx {
    dir_f64: [f64; 3],
    dir_len_f64: f64,
    inv_dir: [F32x4; 3],
    /// `0` = normal non-zero finite reciprocal; `1` = exactly zero parallel axis (`B1`);
    /// `2` = tiny denormal whose reciprocal overflows `f32` (conservative `[-inf, +inf]` pass).
    axis_mode: [u8; 3],
}

impl RayDirCtx {
    #[inline(always)]
    fn from_dir(dir_f64: [f64; 3]) -> Self {
        // L1 norm avoids per-ray `sqrt()` while remaining an O(1) upper bound on `||dir||_2`.
        let dir_len_f64 = dir_f64[0].abs() + dir_f64[1].abs() + dir_f64[2].abs();
        let mut inv_dir = [F32x4::splat(0.0); 3];
        let mut axis_mode = [0u8; 3];
        for k in 0..3 {
            let d = dir_f64[k] as f32;
            if d == 0.0 {
                axis_mode[k] = 1;
            } else {
                let inv = 1.0f32 / d;
                if inv.is_finite() {
                    inv_dir[k] = F32x4::splat(inv);
                    axis_mode[k] = 0;
                } else {
                    axis_mode[k] = 2;
                }
            }
        }
        Self {
            dir_f64,
            dir_len_f64,
            inv_dir,
            axis_mode,
        }
    }
}

/// Evaluate one axis slab `[min_v, max_v]` with exact IEEE parallel-axis handling (`B1`).
#[inline(always)]
fn eval_axis_slab(
    bmin: &[f32; 4],
    bmax: &[f32; 4],
    orig4: F32x4,
    inv4: F32x4,
    mode: u8,
) -> (F32x4, F32x4) {
    let min_v = F32x4::load_slice(bmin);
    let max_v = F32x4::load_slice(bmax);
    match mode {
        0 => {
            let t0 = min_v.sub(orig4).mul(inv4);
            let t1 = max_v.sub(orig4).mul(inv4);
            (t0.min(t1), t0.max(t1))
        }
        1 => {
            // Exact parallel ray (`dir == +0.0` or `-0.0`): pass inclusively iff `min <= orig <= max`.
            let inside = min_v.cmple(orig4).bitand(orig4.cmple(max_v));
            let tmin =
                inside.select_f32(F32x4::splat(f32::NEG_INFINITY), F32x4::splat(f32::INFINITY));
            let tmax =
                inside.select_f32(F32x4::splat(f32::INFINITY), F32x4::splat(f32::NEG_INFINITY));
            (tmin, tmax)
        }
        _ => (F32x4::splat(f32::NEG_INFINITY), F32x4::splat(f32::INFINITY)),
    }
}

/// Reusable per-worker traversal scratch stack (64 inline + automatic spill vector, B5).
struct TraversalScratch {
    spill: Vec<(u32, f32)>,
}

impl TraversalScratch {
    fn new() -> Self {
        Self { spill: Vec::new() }
    }
}

impl Bvh4 {
    /// Build a 4-wide SIMD BVH in scene-relative coordinates over all triangles in `scene`.
    pub fn build(scene: &Scene) -> Option<Self> {
        let t_len = scene.indices.len();
        if t_len == 0 || t_len >= (1usize << 30) {
            return None;
        }

        let origin_offset = scene.aabb.center_f64();
        let verts = &scene.vertices;
        let avail = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        let build_prim_for = |ti: usize, [i0, i1, i2]: [u32; 3]| -> BuildPrim {
            let v0 = verts[i0 as usize];
            let v1 = verts[i1 as usize];
            let v2 = verts[i2 as usize];
            let p0 = [
                (v0[0] as f64 - origin_offset[0]) as f32,
                (v0[1] as f64 - origin_offset[1]) as f32,
                (v0[2] as f64 - origin_offset[2]) as f32,
            ];
            let p1 = [
                (v1[0] as f64 - origin_offset[0]) as f32,
                (v1[1] as f64 - origin_offset[1]) as f32,
                (v1[2] as f64 - origin_offset[2]) as f32,
            ];
            let p2 = [
                (v2[0] as f64 - origin_offset[0]) as f32,
                (v2[1] as f64 - origin_offset[1]) as f32,
                (v2[2] as f64 - origin_offset[2]) as f32,
            ];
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
            BuildPrim {
                aabb: Aabb { min, max },
                centroid,
                tri_idx: ti as u32,
            }
        };

        let mut prims: Vec<BuildPrim> = if avail > 1 && t_len >= 65_536 {
            let n_threads = avail.min(16);
            let chunk_size = t_len.div_ceil(n_threads);
            let mut out = vec![
                BuildPrim {
                    aabb: Aabb::empty(),
                    centroid: [0.0; 3],
                    tri_idx: 0,
                };
                t_len
            ];
            thread::scope(|s| {
                for (ci, (dst_chunk, idx_chunk)) in out
                    .chunks_mut(chunk_size)
                    .zip(scene.indices.chunks(chunk_size))
                    .enumerate()
                {
                    let base_ti = ci * chunk_size;
                    s.spawn(move || {
                        for (off, (dst, &tri)) in
                            dst_chunk.iter_mut().zip(idx_chunk.iter()).enumerate()
                        {
                            *dst = build_prim_for(base_ti + off, tri);
                        }
                    });
                }
            });
            out
        } else {
            let mut out = Vec::with_capacity(t_len);
            for (ti, &tri) in scene.indices.iter().enumerate() {
                out.push(build_prim_for(ti, tri));
            }
            out
        };
        let par_depth = if avail >= 8 && t_len >= 65_536 {
            3
        } else if avail >= 4 && t_len >= 32_768 {
            2
        } else if avail >= 2 && t_len >= 16_384 {
            1
        } else {
            0
        };

        let bvh2 = build_bvh2_parallel(&mut prims, 0, 0, par_depth);
        let prim_indices: Vec<u32> = prims.into_iter().map(|p| p.tri_idx).collect();

        // Tighter BVH4 capacity estimate (§10.5): `(t_len / (LEAF_MAX * 3))` instead of `bvh2.len() / 3`.
        let est_leaves = t_len.div_ceil(LEAF_MAX).max(1);
        let est_nodes = (est_leaves / 3).max(1);
        let mut nodes = Vec::with_capacity(est_nodes);
        let mut leaves = Vec::with_capacity(est_leaves);
        let root = collapse_to_bvh4(&bvh2, 0, &mut nodes, &mut leaves);
        nodes.shrink_to_fit();
        leaves.shrink_to_fit();

        Some(Self {
            origin_offset,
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

    /// Trace one primary ray with scene-relative `orig_rel_f64` and `dir_ctx` in `[t_min, +inf)`.
    /// Uses full `f64` scale-invariant Möller-Trumbore (`B2`, `B3`, `B4`), deterministic `tri_idx`
    /// tie-breaking (`S2`), exact parallel slabs (`B1`), and unbounded spill stack (`B5`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn intersect_ray(
        &self,
        scene: &Scene,
        orig_rel_f64: [f64; 3],
        dir_ctx: &RayDirCtx,
        t_min_d: f64,
        t_max_d: f64,
        backface_culling: bool,
        scratch: &mut TraversalScratch,
    ) -> Option<(f64, u32)> {
        if t_min_d > t_max_d {
            return None;
        }
        let ox4 = F32x4::splat(orig_rel_f64[0] as f32);
        let oy4 = F32x4::splat(orig_rel_f64[1] as f32);
        let oz4 = F32x4::splat(orig_rel_f64[2] as f32);
        let tmin4 = F32x4::splat(t_min_d as f32);

        let mut t_best_d = t_max_d;
        let mut hit_tri = u32::MAX;

        let mut inline_stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        inline_stack[0] = (self.root, f32::NEG_INFINITY);
        scratch.spill.clear();

        let verts = &scene.vertices;
        let indices = &scene.indices;
        let offset = self.origin_offset;
        let dir = dir_ctx.dir_f64;
        let dir_len = dir_ctx.dir_len_f64;

        loop {
            let (node_ref, node_t) = if let Some(top) = scratch.spill.pop() {
                top
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                break;
            };

            // Allow `<=` (with tiny f32 slack) so equal-distance ties in another leaf can win (S2).
            let t_best_f32 = t_best_d as f32;
            let t_limit = if t_best_f32.is_finite() {
                t_best_f32 + t_best_f32.abs() * 1e-5 + f32::MIN_POSITIVE
            } else {
                f32::INFINITY
            };
            if node_t > t_limit {
                continue;
            }

            if (node_ref & CHILD_LEAF_BIT) != 0 {
                let leaf = self.leaves[(node_ref & !CHILD_LEAF_BIT) as usize];
                let start = leaf.prim_start as usize;
                let end = start + leaf.prim_count as usize;
                for &ti in &self.prim_indices[start..end] {
                    let [i0, i1, i2] = indices[ti as usize];
                    let v0w = verts[i0 as usize];
                    let v1w = verts[i1 as usize];
                    let v2w = verts[i2 as usize];

                    // Bit-exact f64 edges directly from f32 world vertices (saves 6 f64 subs/tri, Opt #1).
                    let v0 = [
                        v0w[0] as f64 - offset[0],
                        v0w[1] as f64 - offset[1],
                        v0w[2] as f64 - offset[2],
                    ];
                    let e1 = [
                        v1w[0] as f64 - v0w[0] as f64,
                        v1w[1] as f64 - v0w[1] as f64,
                        v1w[2] as f64 - v0w[2] as f64,
                    ];
                    let e2 = [
                        v2w[0] as f64 - v0w[0] as f64,
                        v2w[1] as f64 - v0w[1] as f64,
                        v2w[2] as f64 - v0w[2] as f64,
                    ];
                    let max_e = e1[0]
                        .abs()
                        .max(e1[1].abs())
                        .max(e1[2].abs())
                        .max(e2[0].abs())
                        .max(e2[1].abs())
                        .max(e2[2].abs());
                    if max_e == 0.0 || !max_e.is_finite() {
                        continue;
                    }

                    // Fast unscaled f64 Möller-Trumbore for normal f64 scales (1e-100..1e100) avoids
                    // 1 f64 division + 9 f64 muls per tri, falling back to scale-normalized only at
                    // extreme exponents (Opt #1 + B3 + B4).
                    let t = if max_e > 1e-100 && max_e < 1e100 {
                        let pvec = [
                            dir[1] * e2[2] - dir[2] * e2[1],
                            dir[2] * e2[0] - dir[0] * e2[2],
                            dir[0] * e2[1] - dir[1] * e2[0],
                        ];
                        let det = e1[0] * pvec[0] + e1[1] * pvec[1] + e1[2] * pvec[2];
                        let det_tol = 1e-15 * dir_len * (max_e * max_e);
                        if backface_culling {
                            if det <= det_tol {
                                continue;
                            }
                        } else if det.abs() <= det_tol {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let tvec = [
                            orig_rel_f64[0] - v0[0],
                            orig_rel_f64[1] - v0[1],
                            orig_rel_f64[2] - v0[2],
                        ];
                        let u =
                            (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det;
                        if !(0.0..=1.0).contains(&u) {
                            continue;
                        }
                        let qvec = [
                            tvec[1] * e1[2] - tvec[2] * e1[1],
                            tvec[2] * e1[0] - tvec[0] * e1[2],
                            tvec[0] * e1[1] - tvec[1] * e1[0],
                        ];
                        let v = (dir[0] * qvec[0] + dir[1] * qvec[1] + dir[2] * qvec[2]) * inv_det;
                        if v < 0.0 || u + v > 1.0 {
                            continue;
                        }
                        (e2[0] * qvec[0] + e2[1] * qvec[1] + e2[2] * qvec[2]) * inv_det
                    } else {
                        let inv_scale = 1.0 / max_e;
                        let s1 = [e1[0] * inv_scale, e1[1] * inv_scale, e1[2] * inv_scale];
                        let s2 = [e2[0] * inv_scale, e2[1] * inv_scale, e2[2] * inv_scale];
                        let pvec = [
                            dir[1] * s2[2] - dir[2] * s2[1],
                            dir[2] * s2[0] - dir[0] * s2[2],
                            dir[0] * s2[1] - dir[1] * s2[0],
                        ];
                        let det = s1[0] * pvec[0] + s1[1] * pvec[1] + s1[2] * pvec[2];
                        let det_tol = 1e-15 * dir_len;
                        if backface_culling {
                            if det <= det_tol {
                                continue;
                            }
                        } else if det.abs() <= det_tol {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let tvec = [
                            (orig_rel_f64[0] - v0[0]) * inv_scale,
                            (orig_rel_f64[1] - v0[1]) * inv_scale,
                            (orig_rel_f64[2] - v0[2]) * inv_scale,
                        ];
                        let u =
                            (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det;
                        if !(0.0..=1.0).contains(&u) {
                            continue;
                        }
                        let qvec = [
                            tvec[1] * s1[2] - tvec[2] * s1[1],
                            tvec[2] * s1[0] - tvec[0] * s1[2],
                            tvec[0] * s1[1] - tvec[1] * s1[0],
                        ];
                        let v = (dir[0] * qvec[0] + dir[1] * qvec[1] + dir[2] * qvec[2]) * inv_det;
                        if v < 0.0 || u + v > 1.0 {
                            continue;
                        }
                        (s2[0] * qvec[0] + s2[1] * qvec[1] + s2[2] * qvec[2]) * inv_det * max_e
                    };
                    if t >= t_min_d
                        && (if hit_tri == u32::MAX {
                            t <= t_best_d
                        } else {
                            t < t_best_d || (t == t_best_d && ti < hit_tri)
                        })
                    {
                        t_best_d = t;
                        hit_tri = ti;
                    }
                }
                continue;
            }

            let node = &self.nodes[node_ref as usize];
            let (tmin_x, tmax_x) = eval_axis_slab(
                &node.min_x,
                &node.max_x,
                ox4,
                dir_ctx.inv_dir[0],
                dir_ctx.axis_mode[0],
            );
            let (tmin_y, tmax_y) = eval_axis_slab(
                &node.min_y,
                &node.max_y,
                oy4,
                dir_ctx.inv_dir[1],
                dir_ctx.axis_mode[1],
            );
            let (tmin_z, tmax_z) = eval_axis_slab(
                &node.min_z,
                &node.max_z,
                oz4,
                dir_ctx.inv_dir[2],
                dir_ctx.axis_mode[2],
            );

            let t_enter = tmin_x.max(tmin_y).max(tmin_z).max(tmin4);
            let t_exit_raw = tmax_x.min(tmax_y).min(tmax_z);
            // Thiago Ize conservative `t_exit` rounding expansion (NaN-free for +/-Inf and negative t, Bug #3).
            let t_exit_pad = t_exit_raw
                .mul(F32x4::splat(1.0 + 4e-6))
                .max(t_exit_raw.mul(F32x4::splat(1.0 - 4e-6)))
                .add(F32x4::splat(f32::MIN_POSITIVE));
            let t_exit = t_exit_pad.min(F32x4::splat(t_limit));
            let mask = t_enter.cmple(t_exit).movemask();
            if mask == 0 {
                continue;
            }

            let enters = t_enter.to_array();
            let mut hits = [(0u32, 0.0f32); 4];
            let mut nh = 0usize;
            for (lane, &enter_t) in enters.iter().enumerate() {
                if (mask & (1u32 << lane)) != 0 {
                    let c = node.child[lane];
                    if c != CHILD_EMPTY {
                        hits[nh] = (c, enter_t);
                        nh += 1;
                    }
                }
            }
            // Sort descending by `t_enter` so nearest child is popped first.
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
                if sp < 64 && scratch.spill.is_empty() {
                    inline_stack[sp] = *item;
                    sp += 1;
                } else {
                    scratch.spill.push(*item);
                }
            }
        }

        if hit_tri != u32::MAX {
            Some((t_best_d, hit_tri))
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

pub(crate) struct BvhViewCtx {
    width: usize,
    height: usize,
    bg_packed: u32,
    pub(crate) grid: Option<OrthoGrid>,
    part_ends: Vec<(usize, u32, Option<[u8; 3]>)>,
    has_part_colors: bool,
    light: ResolvedLight,
    clip_plane: Option<ClipPlane>,
    ox_w: f64,
    oy_w: f64,
    oz_w: f64,
    rel_cam: [f64; 3],
    basis: crate::math::CameraBasis,
    hw: f64,
    hh: f64,
    is_persp: bool,
    ortho_px_per_unit: f64,
    ortho_dir_ctx: RayDirCtx,
    persp_fx: f64,
    persp_fy: f64,
    persp_near: f64,
}

impl BvhViewCtx {
    pub(crate) fn new(
        scene: &Scene,
        bvh: &Bvh4,
        cam: &ResolvedCamera,
        opts: &RenderOptions,
    ) -> Result<Self, String> {
        let width = opts.width as usize;
        let height = opts.height as usize;
        let bg_packed = pack_rgb(opts.background);
        let grid = if opts.show_grid {
            OrthoGrid::try_build(cam, width, height)
        } else {
            None
        };
        let has_part_colors = scene.parts.iter().any(|p| p.color.is_some());
        let part_ends: Vec<(usize, u32, Option<[u8; 3]>)> = scene
            .parts
            .iter()
            .map(|p| (p.tri_end, p.part_index, p.color))
            .collect();
        let light = opts.light.resolve(&cam.basis);
        let clip_plane = opts.clip_plane.map(|cp| cp.normalized());
        let [ox_w, oy_w, oz_w] = cam.origin;
        let rel_cam = [
            ox_w - bvh.origin_offset[0],
            oy_w - bvh.origin_offset[1],
            oz_w - bvh.origin_offset[2],
        ];
        let basis = cam.basis;
        let hw = width as f64 * 0.5;
        let hh = height as f64 * 0.5;

        let (is_persp, ortho_px_per_unit, persp_fx, persp_fy, persp_near) = match cam.projection {
            ResolvedProjection::Orthographic { half_extent } => {
                let min_dim = width.min(height) as f64;
                let ppu = min_dim / (2.0 * half_extent.max(1e-12));
                if !ppu.is_finite() || ppu <= 0.0 {
                    return Err("Orthographic projection scale overflowed".to_string());
                }
                (false, ppu, 0.0, 0.0, 0.0)
            }
            ResolvedProjection::Perspective {
                tan_half_fov_y,
                near,
            } => {
                let fy = (height as f64 * 0.5) / tan_half_fov_y;
                if !fy.is_finite() || fy <= 0.0 {
                    return Err("Perspective focal length overflowed".to_string());
                }
                (true, 0.0, fy, fy, near as f64)
            }
        };

        let ortho_dir_ctx = RayDirCtx::from_dir([
            basis.forward.x as f64,
            basis.forward.y as f64,
            basis.forward.z as f64,
        ]);

        Ok(Self {
            width,
            height,
            bg_packed,
            grid,
            part_ends,
            has_part_colors,
            light,
            clip_plane,
            ox_w,
            oy_w,
            oz_w,
            rel_cam,
            basis,
            hw,
            hh,
            is_persp,
            ortho_px_per_unit,
            ortho_dir_ctx,
            persp_fx,
            persp_fy,
            persp_near,
        })
    }

    pub(crate) fn persp_fy_out(&self) -> Option<f32> {
        if self.is_persp {
            Some(self.persp_fy as f32)
        } else {
            None
        }
    }

    #[inline(always)]
    fn shade_tri(
        &self,
        scene: &Scene,
        opts: &RenderOptions,
        tri_idx: u32,
        cache: &mut BvhShadeCache,
    ) -> u32 {
        let slot = ((tri_idx.wrapping_mul(0x9E37_79B1)) >> 26) as usize & 63;
        if cache.keys[slot] == tri_idx {
            return cache.vals[slot];
        }
        let ti = tri_idx as usize;
        let [i0, i1, i2] = scene.indices[ti];
        let (p_idx, p_col) =
            if (!opts.color_by_part && !self.has_part_colors) || self.part_ends.is_empty() {
                (0, None)
            } else if self.part_ends.len() == 1 {
                (self.part_ends[0].1, self.part_ends[0].2)
            } else {
                let pos = cache.part_cursor;
                let start = if pos == 0 {
                    0
                } else {
                    self.part_ends[pos - 1].0
                };
                if pos < self.part_ends.len() && ti >= start && ti < self.part_ends[pos].0 {
                    (self.part_ends[pos].1, self.part_ends[pos].2)
                } else {
                    let np = self.part_ends.partition_point(|&(end, _, _)| end <= ti);
                    cache.part_cursor = np;
                    self.part_ends
                        .get(np)
                        .map_or((0, None), |&(_, p, c)| (p, c))
                }
            };
        let base = resolve_tri_color(
            scene,
            ti,
            p_idx,
            p_col,
            opts.color_by_part,
            opts.base_color,
            opts.base_color_override,
        );
        let to_cam = |p: [f32; 3]| -> Vec3 {
            let dx = p[0] as f64 - self.ox_w;
            let dy = p[1] as f64 - self.oy_w;
            let dz = p[2] as f64 - self.oz_w;
            Vec3::new(
                (dx * self.basis.right.x as f64
                    + dy * self.basis.right.y as f64
                    + dz * self.basis.right.z as f64) as f32,
                (dx * self.basis.up.x as f64
                    + dy * self.basis.up.y as f64
                    + dz * self.basis.up.z as f64) as f32,
                (dx * self.basis.forward.x as f64
                    + dy * self.basis.forward.y as f64
                    + dz * self.basis.forward.z as f64) as f32,
            )
        };
        let c0 = to_cam(scene.vertices[i0 as usize]);
        let c1 = to_cam(scene.vertices[i1 as usize]);
        let c2 = to_cam(scene.vertices[i2 as usize]);
        let col = shade_triangle(
            c0,
            c1,
            c2,
            base,
            self.is_persp,
            &self.light,
            self.clip_plane.as_ref(),
        )
        .unwrap_or_else(|| {
            pack_rgb([
                (base[0] as f32 * 0.5) as u8,
                (base[1] as f32 * 0.5) as u8,
                (base[2] as f32 * 0.5) as u8,
            ])
        });
        cache.keys[slot] = tri_idx;
        cache.vals[slot] = col;
        col
    }

    #[inline(always)]
    fn clip_ray_interval(
        cp: &ClipPlane,
        orig_world: [f64; 3],
        dir_world: [f64; 3],
        mut t_min: f64,
        mut t_max: f64,
    ) -> Option<(f64, f64)> {
        let s0 = cp.signed_dist_f64(orig_world);
        let sd = cp.normal[0] as f64 * dir_world[0]
            + cp.normal[1] as f64 * dir_world[1]
            + cp.normal[2] as f64 * dir_world[2];
        if sd.abs() <= 1e-15 {
            if s0 < 0.0 {
                return None;
            }
            return Some((t_min, t_max));
        }
        let t_hit = -s0 / sd;
        if sd > 0.0 {
            if t_hit > t_min {
                t_min = t_hit;
            }
        } else if t_hit < t_max {
            t_max = t_hit;
        }
        if t_min > t_max {
            None
        } else {
            Some((t_min, t_max))
        }
    }

    #[inline(always)]
    fn trace_sample(
        &self,
        scene: &Scene,
        bvh: &Bvh4,
        opts: &RenderOptions,
        sx: f64,
        sy: f64,
        scratch: &mut TraversalScratch,
    ) -> Option<(f32, u32)> {
        if !self.is_persp {
            let u = (sx - self.hw) / self.ortho_px_per_unit;
            let v = (self.hh - sy) / self.ortho_px_per_unit;
            let orig_rel = [
                self.rel_cam[0] + self.basis.right.x as f64 * u + self.basis.up.x as f64 * v,
                self.rel_cam[1] + self.basis.right.y as f64 * u + self.basis.up.y as f64 * v,
                self.rel_cam[2] + self.basis.right.z as f64 * u + self.basis.up.z as f64 * v,
            ];
            let (t_min, t_max) = if let Some(ref cp) = self.clip_plane {
                let orig_world = [
                    self.ox_w + self.basis.right.x as f64 * u + self.basis.up.x as f64 * v,
                    self.oy_w + self.basis.right.y as f64 * u + self.basis.up.y as f64 * v,
                    self.oz_w + self.basis.right.z as f64 * u + self.basis.up.z as f64 * v,
                ];
                Self::clip_ray_interval(
                    cp,
                    orig_world,
                    self.ortho_dir_ctx.dir_f64,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                )?
            } else {
                (f64::NEG_INFINITY, f64::INFINITY)
            };
            let (t, tri_idx) = bvh.intersect_ray(
                scene,
                orig_rel,
                &self.ortho_dir_ctx,
                t_min,
                t_max,
                opts.backface_culling,
                scratch,
            )?;
            Some(((t * self.ortho_px_per_unit) as f32, tri_idx))
        } else {
            let rx = (sx - self.hw) / self.persp_fx;
            let ry = (self.hh - sy) / self.persp_fy;
            let dir_world = [
                self.basis.right.x as f64 * rx
                    + self.basis.up.x as f64 * ry
                    + self.basis.forward.x as f64,
                self.basis.right.y as f64 * rx
                    + self.basis.up.y as f64 * ry
                    + self.basis.forward.y as f64,
                self.basis.right.z as f64 * rx
                    + self.basis.up.z as f64 * ry
                    + self.basis.forward.z as f64,
            ];
            let (t_min, t_max) = if let Some(ref cp) = self.clip_plane {
                Self::clip_ray_interval(
                    cp,
                    [self.ox_w, self.oy_w, self.oz_w],
                    dir_world,
                    self.persp_near,
                    f64::INFINITY,
                )?
            } else {
                (self.persp_near, f64::INFINITY)
            };
            let dir_ctx = RayDirCtx::from_dir(dir_world);
            let (t, tri_idx) = bvh.intersect_ray(
                scene,
                self.rel_cam,
                &dir_ctx,
                t_min,
                t_max,
                opts.backface_culling,
                scratch,
            )?;
            Some((t as f32, tri_idx))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn trace_row_range(
        &self,
        scene: &Scene,
        bvh: &Bvh4,
        opts: &RenderOptions,
        y0: usize,
        y1: usize,
        dst_rgb: &mut [u8],
        mut dst_z: Option<&mut [f32]>,
        dst_stride_px: usize,
        dst_x_off: usize,
    ) {
        let sh = y1 - y0;
        let width = self.width;
        let mut cache = BvhShadeCache::new();
        let mut scratch = TraversalScratch::new();

        for ly in 0..sh {
            let py = y0 + ly;
            let row_px = ly * dst_stride_px + dst_x_off;
            for px in 0..width {
                let bg = if let Some(ref g) = self.grid {
                    pack_rgb(g.bg_color_at(px, py, opts.background))
                } else {
                    self.bg_packed
                };
                let di = (row_px + px) * 3;
                match opts.aa_mode {
                    AaMode::None => {
                        let (c, z) = match self.trace_sample(
                            scene,
                            bvh,
                            opts,
                            px as f64 + 0.5,
                            py as f64 + 0.5,
                            &mut scratch,
                        ) {
                            Some((zd, ti)) => (self.shade_tri(scene, opts, ti, &mut cache), zd),
                            None => (bg, f32::INFINITY),
                        };
                        dst_rgb[di] = (c & 0xFF) as u8;
                        dst_rgb[di + 1] = ((c >> 8) & 0xFF) as u8;
                        dst_rgb[di + 2] = ((c >> 16) & 0xFF) as u8;
                        if let Some(ref mut sz) = dst_z {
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
                            let c = match self.trace_sample(
                                scene,
                                bvh,
                                opts,
                                px as f64 + 0.5 + dx as f64,
                                py as f64 + 0.5 + dy as f64,
                                &mut scratch,
                            ) {
                                Some((zd, ti)) => {
                                    if zd.is_finite() {
                                        z_sum += zd;
                                        if zd < z_min {
                                            z_min = zd;
                                        }
                                        if zd > z_max {
                                            z_max = zd;
                                        }
                                        z_cnt += 1;
                                    }
                                    self.shade_tri(scene, opts, ti, &mut cache)
                                }
                                None => bg,
                            };
                            sr += c & 0xFF;
                            sg += (c >> 8) & 0xFF;
                            sb += (c >> 16) & 0xFF;
                        }
                        dst_rgb[di] = ((sr + 2) >> 2) as u8;
                        dst_rgb[di + 1] = ((sg + 2) >> 2) as u8;
                        dst_rgb[di + 2] = ((sb + 2) >> 2) as u8;
                        if let Some(ref mut sz) = dst_z {
                            if z_cnt == 4 {
                                let coherent = if self.is_persp {
                                    (z_max - z_min) <= z_min * 0.15
                                } else {
                                    (z_max - z_min) <= 4.0
                                };
                                sz[row_px + px] = if coherent {
                                    z_sum * 0.25
                                } else {
                                    f32::INFINITY
                                };
                            } else {
                                sz[row_px + px] = f32::INFINITY;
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
                                let c =
                                    match self.trace_sample(scene, bvh, opts, sx, sy, &mut scratch)
                                    {
                                        Some((zd, ti)) => {
                                            if zd.is_finite() {
                                                z_sum += zd;
                                                if zd < z_min {
                                                    z_min = zd;
                                                }
                                                if zd > z_max {
                                                    z_max = zd;
                                                }
                                                z_cnt += 1;
                                            }
                                            self.shade_tri(scene, opts, ti, &mut cache)
                                        }
                                        None => bg,
                                    };
                                sr += c & 0xFF;
                                sg += (c >> 8) & 0xFF;
                                sb += (c >> 16) & 0xFF;
                            }
                        }
                        dst_rgb[di] = ((sr + 8) >> 4) as u8;
                        dst_rgb[di + 1] = ((sg + 8) >> 4) as u8;
                        dst_rgb[di + 2] = ((sb + 8) >> 4) as u8;
                        if let Some(ref mut sz) = dst_z {
                            if z_cnt == 16 {
                                let coherent = if self.is_persp {
                                    (z_max - z_min) <= z_min * 0.15
                                } else {
                                    (z_max - z_min) <= 4.0
                                };
                                sz[row_px + px] = if coherent {
                                    z_sum * (1.0 / 16.0)
                                } else {
                                    f32::INFINITY
                                };
                            } else {
                                sz[row_px + px] = f32::INFINITY;
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn trace_window_into_stride(
        &self,
        scene: &Scene,
        bvh: &Bvh4,
        opts: &RenderOptions,
        y0: usize,
        wh: usize,
        max_threads: usize,
        rgb: &mut [u8],
        z: Option<&mut [f32]>,
        dst_stride_px: usize,
        dst_x_off: usize,
    ) {
        let n_threads = max_threads.clamp(1, wh.div_ceil(4).max(1)).min(16);
        if n_threads <= 1 {
            self.trace_row_range(
                scene,
                bvh,
                opts,
                y0,
                y0 + wh,
                rgb,
                z,
                dst_stride_px,
                dst_x_off,
            );
            return;
        }
        let rows_per_t = wh.div_ceil(n_threads);
        thread::scope(|s| {
            let mut rgb_rem = &mut rgb[..wh * dst_stride_px * 3];
            let mut z_rem = z.map(|zb| &mut zb[..wh * dst_stride_px]);
            let mut cur_y = y0;
            let end_y = y0 + wh;
            while cur_y < end_y {
                let chunk_h = (end_y - cur_y).min(rows_per_t);
                let (rgb_chunk, next_rgb) = rgb_rem.split_at_mut(chunk_h * dst_stride_px * 3);
                rgb_rem = next_rgb;
                let z_chunk = match z_rem {
                    Some(zr) => {
                        let (zc, nz) = zr.split_at_mut(chunk_h * dst_stride_px);
                        z_rem = Some(nz);
                        Some(zc)
                    }
                    None => None,
                };
                let sy0 = cur_y;
                let sy1 = cur_y + chunk_h;
                s.spawn(move || {
                    self.trace_row_range(
                        scene,
                        bvh,
                        opts,
                        sy0,
                        sy1,
                        rgb_chunk,
                        z_chunk,
                        dst_stride_px,
                        dst_x_off,
                    );
                });
                cur_y = sy1;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn trace_window_parallel(
        &self,
        scene: &Scene,
        bvh: &Bvh4,
        opts: &RenderOptions,
        y0: usize,
        wh: usize,
        max_threads: usize,
        rgb: &mut [u8],
        z: Option<&mut [f32]>,
    ) {
        self.trace_window_into_stride(scene, bvh, opts, y0, wh, max_threads, rgb, z, self.width, 0);
    }
}

/// Stream-render one resolved view using `BVH4` directly into a PNG with strictly `O(W)` working
/// memory (2 recycled `STREAM_WINDOW_ROWS`-tall windows = <= 7 MiB even at 4096×4096 with cavity, S1).
pub(crate) fn render_bvh4_to_png(
    scene: &Scene,
    cam: &ResolvedCamera,
    opts: &RenderOptions,
    max_threads: usize,
) -> Result<Vec<u8>, String> {
    let bvh = scene
        .get_or_build_bvh4()
        .ok_or_else(|| "Failed to build BVH4 acceleration structure".to_string())?;
    let ctx = BvhViewCtx::new(scene, &bvh, cam, opts)?;
    let mut encoder = StreamingPngEncoder::new(opts.width, opts.height, opts.background)?;
    let width = ctx.width;
    let height = ctx.height;
    let row_bytes = width * 3;
    let win_h = STREAM_WINDOW_ROWS.min(height).max(1);

    if !opts.cavity {
        let mut rgb = vec![0u8; win_h * row_bytes];
        let mut y0 = 0usize;
        while y0 < height {
            let wh = (height - y0).min(win_h);
            ctx.trace_window_parallel(scene, &bvh, opts, y0, wh, max_threads, &mut rgb, None);
            if let Some(ref g) = ctx.grid {
                g.draw_labels_in_band(&mut rgb, width, 0, y0, wh, 0);
            }
            for ly in 0..wh {
                encoder.write_rgb_row(&rgb[ly * row_bytes..(ly + 1) * row_bytes])?;
            }
            y0 += wh;
        }
        return encoder.finish();
    }

    // 2-window ring for RGB + 3-slot ring for Z (only 128 rows each -> strictly O(W) memory!).
    let persp_fy_opt = if ctx.is_persp {
        Some(ctx.persp_fy as f32)
    } else {
        None
    };
    let mut rgb_ring = [vec![0u8; win_h * row_bytes], vec![0u8; win_h * row_bytes]];
    let mut z_ring = [
        vec![f32::INFINITY; win_h * width],
        vec![f32::INFINITY; win_h * width],
        vec![f32::INFINITY; win_h * width],
    ];
    let mut h_ring = [0usize; 3];
    let mut y_ring = [0usize; 3];

    let flush_win = |encoder: &mut StreamingPngEncoder,
                     rgb_ring: &mut [Vec<u8>; 2],
                     z_ring: &[Vec<f32>; 3],
                     h_ring: &[usize; 3],
                     y_ring: &[usize; 3],
                     w_idx: usize,
                     has_prev: bool,
                     has_next: bool|
     -> Result<(), String> {
        let zs = w_idx % 3;
        let rs = w_idx % 2;
        let cur_h = h_ring[zs];
        let cur_y0 = y_ring[zs];
        let prev_z = if has_prev {
            let ps = (w_idx - 1) % 3;
            Some((z_ring[ps].as_slice(), h_ring[ps]))
        } else {
            None
        };
        let next_z = if has_next {
            let ns = (w_idx + 1) % 3;
            Some((z_ring[ns].as_slice(), h_ring[ns]))
        } else {
            None
        };
        apply_cad_cavity_band(
            &mut rgb_ring[rs],
            width,
            0,
            width,
            prev_z,
            &z_ring[zs],
            cur_h,
            next_z,
            persp_fy_opt,
        );
        if let Some(ref g) = ctx.grid {
            g.draw_labels_in_band(&mut rgb_ring[rs], width, 0, cur_y0, cur_h, 0);
        }
        for ly in 0..cur_h {
            encoder.write_rgb_row(&rgb_ring[rs][ly * row_bytes..(ly + 1) * row_bytes])?;
        }
        Ok(())
    };

    let num_windows = height.div_ceil(win_h);
    for w_idx in 0..num_windows {
        let y0 = w_idx * win_h;
        let wh = (height - y0).min(win_h);
        let zs = w_idx % 3;
        let rs = w_idx % 2;
        ctx.trace_window_parallel(
            scene,
            &bvh,
            opts,
            y0,
            wh,
            max_threads,
            &mut rgb_ring[rs],
            Some(&mut z_ring[zs]),
        );
        h_ring[zs] = wh;
        y_ring[zs] = y0;

        if w_idx >= 1 {
            flush_win(
                &mut encoder,
                &mut rgb_ring,
                &z_ring,
                &h_ring,
                &y_ring,
                w_idx - 1,
                w_idx >= 2,
                true,
            )?;
        }
    }
    if num_windows >= 1 {
        let last = num_windows - 1;
        flush_win(
            &mut encoder,
            &mut rgb_ring,
            &z_ring,
            &h_ring,
            &y_ring,
            last,
            num_windows >= 2,
            false,
        )?;
    }

    encoder.finish()
}

/// Render one resolved view using `BVH4` into RGB strips (used by parallel blueprint panels).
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
    let ctx = BvhViewCtx::new(scene, &bvh, cam, opts)?;
    let width = ctx.width;
    let height = ctx.height;
    let row_bytes = width * 3;

    let mut rgb = vec![0u8; height * row_bytes];
    let mut z_opt = if opts.cavity {
        Some(vec![f32::INFINITY; height * width])
    } else {
        None
    };

    ctx.trace_window_parallel(
        scene,
        &bvh,
        opts,
        0,
        height,
        max_threads,
        &mut rgb,
        z_opt.as_deref_mut(),
    );

    if let Some(ref z_buf) = z_opt {
        let persp_fy_opt = if ctx.is_persp {
            Some(ctx.persp_fy as f32)
        } else {
            None
        };
        apply_cad_cavity_band(
            &mut rgb,
            width,
            0,
            width,
            None,
            z_buf,
            height,
            None,
            persp_fy_opt,
        );
    }
    if let Some(ref g) = ctx.grid {
        g.draw_labels_in_band(&mut rgb, width, 0, 0, height, reserve_bottom_px);
    }

    Ok(vec![(0, height, rgb)])
}
