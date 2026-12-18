//! Spatial triangle clusters (meshlets of up to 128 triangles) with world AABB and normal cone.
//!
//! Enables cluster-level frustum culling, cluster backface normal-cone culling, front-to-back
//! ordering for Early-Z / Tile Max-Z, and skipping vertex projection for culled 1024-vertex blocks.

use std::thread;

use crate::camera::ResolvedCamera;
use crate::math::{Aabb, Vec3};
use crate::mesh::PartSpan;

/// Minimum triangle count before building a `MeshletIndex` (tiny meshes pay zero build cost).
pub const MESHLET_MIN_TRIS: usize = 4_096;
/// Maximum triangles per spatial cluster.
pub const MESHLET_SIZE: usize = 128;
/// Granularity for skipping vertex projection on culled regions (1 bit per 1024 vertices).
pub const VERT_BLOCK_SHIFT: usize = 10;
pub const VERT_BLOCK_SIZE: usize = 1 << VERT_BLOCK_SHIFT;

#[derive(Clone, Copy, Debug)]
pub struct Meshlet {
    pub aabb: Aabb,
    pub cone_axis: [f32; 3],
    /// `sin(max_half_angle) + eps` when `< 1.0`; `>= 1.0` means cone spans >= hemisphere (no cone cull).
    pub cone_cutoff: f32,
    pub tri_start: u32,
    pub tri_count: u16,
    pub vert_min: u32,
    pub vert_max: u32,
}

#[derive(Clone, Debug)]
pub struct MeshletIndex {
    pub meshlets: Vec<Meshlet>,
    /// Empty when input `scene.indices` is already spatially coherent (0 extra bytes!).
    /// Otherwise maps `tri_start..tri_start + tri_count` -> original `scene.indices` index.
    pub tri_order: Vec<u32>,
}

#[inline(always)]
fn f32_sort_key(v: f32) -> u32 {
    let b = v.to_bits();
    if (b & 0x8000_0000) != 0 {
        !b
    } else {
        b ^ 0x8000_0000
    }
}

/// Branchless 6-bit spread (inserts 2 zero bits between consecutive bits).
#[inline(always)]
fn spread_bits6(v: u32) -> u32 {
    let mut x = v & 0x3F;
    x = (x | (x << 8)) & 0x0000_F00F;
    x = (x | (x << 4)) & 0x000C_30C3;
    x = (x | (x << 2)) & 0x0024_9249;
    x
}

/// Branchless 20-bit Morton code: 7 bits X, 7 bits Y, 6 bits Z -> fits in 2 passes of 10-bit LSD radix sort.
#[inline(always)]
fn morton20(x: u32, y: u32, z: u32) -> u32 {
    spread_bits6(x)
        | (spread_bits6(y) << 1)
        | (spread_bits6(z) << 2)
        | (((x >> 6) & 1) << 18)
        | (((y >> 6) & 1) << 19)
}

/// Fast 2-pass 10-bit LSD radix sort of `(morton20_key, tri_idx)` pairs.
fn radix_sort_morton20(pairs: &mut [(u32, u32)]) {
    let n = pairs.len();
    if n <= 64 {
        pairs.sort_unstable_by_key(|&(k, i)| (k, i));
        return;
    }
    let mut tmp = vec![(0u32, 0u32); n];
    let mut counts = [0usize; 1024];

    // Pass 0: bits 0..10
    for &(k, _) in pairs.iter() {
        counts[(k & 0x3FF) as usize] += 1;
    }
    let mut sum = 0usize;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    for &p in pairs.iter() {
        let b = (p.0 & 0x3FF) as usize;
        tmp[counts[b]] = p;
        counts[b] += 1;
    }

    // Pass 1: bits 10..20
    counts.fill(0);
    for &(k, _) in tmp.iter() {
        counts[((k >> 10) & 0x3FF) as usize] += 1;
    }
    sum = 0;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    for &p in tmp.iter() {
        let b = ((p.0 >> 10) & 0x3FF) as usize;
        pairs[counts[b]] = p;
        counts[b] += 1;
    }
}

/// Heuristic: check whether consecutive `MESHLET_SIZE` slices in `indices` are already spatially tight.
fn is_spatially_coherent(vertices: &[[f32; 3]], indices: &[[u32; 3]], scene_aabb: &Aabb) -> bool {
    let diag = scene_aabb.extents().length();
    if !diag.is_finite() || diag <= 0.0 {
        return true;
    }
    let num_blocks = indices.len() / MESHLET_SIZE;
    if num_blocks == 0 {
        return true;
    }
    let samples = num_blocks.min(64);
    let mut good = 0usize;
    for s in 0..samples {
        let block = (s * num_blocks) / samples;
        let start = block * MESHLET_SIZE;
        let end = (start + MESHLET_SIZE).min(indices.len());
        let mut aabb = Aabb::empty();
        for &[i0, i1, i2] in &indices[start..end] {
            aabb.expand(Vec3::from_array(vertices[i0 as usize]));
            aabb.expand(Vec3::from_array(vertices[i1 as usize]));
            aabb.expand(Vec3::from_array(vertices[i2 as usize]));
        }
        if aabb.extents().length() <= diag * 0.35 {
            good += 1;
        }
    }
    good * 4 >= samples * 3
}

#[inline]
fn build_single_meshlet(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    tri_order: &[u32],
    tri_start: usize,
    tri_count: usize,
) -> Meshlet {
    let mut aabb = Aabb::empty();
    let mut vert_min = u32::MAX;
    let mut vert_max = 0u32;
    let mut sum_nx = 0.0f64;
    let mut sum_ny = 0.0f64;
    let mut sum_nz = 0.0f64;
    let mut normals = [[0.0f32; 3]; MESHLET_SIZE];
    let mut n_valid = 0usize;
    let mut any_degenerate = false;

    for local_i in 0..tri_count {
        let tri_idx = if tri_order.is_empty() {
            tri_start + local_i
        } else {
            tri_order[tri_start + local_i] as usize
        };
        let [i0, i1, i2] = indices[tri_idx];
        vert_min = vert_min.min(i0).min(i1).min(i2);
        vert_max = vert_max.max(i0).max(i1).max(i2);

        let p0 = vertices[i0 as usize];
        let p1 = vertices[i1 as usize];
        let p2 = vertices[i2 as usize];
        aabb.expand(Vec3::from_array(p0));
        aabb.expand(Vec3::from_array(p1));
        aabb.expand(Vec3::from_array(p2));

        let e1x = p1[0] as f64 - p0[0] as f64;
        let e1y = p1[1] as f64 - p0[1] as f64;
        let e1z = p1[2] as f64 - p0[2] as f64;
        let e2x = p2[0] as f64 - p0[0] as f64;
        let e2y = p2[1] as f64 - p0[1] as f64;
        let e2z = p2[2] as f64 - p0[2] as f64;
        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        let len_sq = nx * nx + ny * ny + nz * nz;
        if len_sq > 0.0 && len_sq.is_finite() {
            let inv = 1.0 / len_sq.sqrt();
            let ux = (nx * inv) as f32;
            let uy = (ny * inv) as f32;
            let uz = (nz * inv) as f32;
            sum_nx += ux as f64;
            sum_ny += uy as f64;
            sum_nz += uz as f64;
            normals[n_valid] = [ux, uy, uz];
            n_valid += 1;
        } else {
            any_degenerate = true;
        }
    }

    let (cone_axis, cone_cutoff) = if any_degenerate || n_valid == 0 {
        ([0.0, 0.0, 1.0], 1.0)
    } else {
        let axis_len = (sum_nx * sum_nx + sum_ny * sum_ny + sum_nz * sum_nz).sqrt();
        if !axis_len.is_finite() || axis_len <= 1e-6 {
            ([0.0, 0.0, 1.0], 1.0)
        } else {
            let ax = (sum_nx / axis_len) as f32;
            let ay = (sum_ny / axis_len) as f32;
            let az = (sum_nz / axis_len) as f32;
            let mut min_dot = 1.0f32;
            for n in &normals[..n_valid] {
                let d = n[0] * ax + n[1] * ay + n[2] * az;
                if d < min_dot {
                    min_dot = d;
                }
            }
            if min_dot <= 0.05 {
                // Cone spans nearly a full hemisphere -> disable cone culling.
                ([ax, ay, az], 1.0)
            } else {
                // sin(theta) = sqrt(1 - cos^2(theta)), plus small safety margin for f32 rounding.
                let sin_t = (1.0f64 - (min_dot as f64).clamp(-1.0, 1.0).powi(2))
                    .max(0.0)
                    .sqrt() as f32;
                ([ax, ay, az], (sin_t + 1e-3).min(1.0))
            }
        }
    };

    Meshlet {
        aabb,
        cone_axis,
        cone_cutoff,
        tri_start: tri_start as u32,
        tri_count: tri_count as u16,
        vert_min,
        vert_max,
    }
}

impl MeshletIndex {
    /// Build a spatial meshlet index if the scene has at least `MESHLET_MIN_TRIS` triangles.
    pub fn build(
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        parts: &[PartSpan],
        scene_aabb: &Aabb,
    ) -> Option<Self> {
        let t_len = indices.len();
        if t_len < MESHLET_MIN_TRIS || t_len > u32::MAX as usize {
            return None;
        }

        let coherent = is_spatially_coherent(vertices, indices, scene_aabb);
        let tri_order: Vec<u32> = if coherent {
            Vec::new()
        } else {
            // Spatially cluster triangles within each PartSpan using 20-bit Morton radix sort.
            let mut order = Vec::with_capacity(t_len);
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for span in parts {
                let s0 = span.tri_start.min(t_len);
                let s1 = span.tri_end.min(t_len);
                if s0 >= s1 {
                    continue;
                }
                let mut paabb = Aabb::empty();
                for &[i0, i1, i2] in &indices[s0..s1] {
                    paabb.expand(Vec3::from_array(vertices[i0 as usize]));
                    paabb.expand(Vec3::from_array(vertices[i1 as usize]));
                    paabb.expand(Vec3::from_array(vertices[i2 as usize]));
                }
                let ext = paabb.extents();
                let inv_x = if ext.x > 1e-12 { 127.0 / ext.x } else { 0.0 };
                let inv_y = if ext.y > 1e-12 { 127.0 / ext.y } else { 0.0 };
                let inv_z = if ext.z > 1e-12 { 63.0 / ext.z } else { 0.0 };
                let min_p = paabb.min;

                pairs.clear();
                pairs.reserve(s1 - s0);
                for (local, &[i0, i1, i2]) in indices[s0..s1].iter().enumerate() {
                    let p0 = vertices[i0 as usize];
                    let p1 = vertices[i1 as usize];
                    let p2 = vertices[i2 as usize];
                    let cx = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
                    let cy = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
                    let cz = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
                    let qx = ((cx - min_p.x) * inv_x).clamp(0.0, 127.0) as u32;
                    let qy = ((cy - min_p.y) * inv_y).clamp(0.0, 127.0) as u32;
                    let qz = ((cz - min_p.z) * inv_z).clamp(0.0, 63.0) as u32;
                    pairs.push((morton20(qx, qy, qz), (s0 + local) as u32));
                }
                radix_sort_morton20(&mut pairs);
                order.extend(pairs.iter().map(|&(_, idx)| idx));
            }
            if order.len() != t_len {
                return None;
            }
            order
        };

        let num_meshlets = t_len.div_ceil(MESHLET_SIZE);
        let n_threads = if num_meshlets >= 512 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(8)
        } else {
            1
        };

        let meshlets = if n_threads <= 1 {
            let mut out = Vec::with_capacity(num_meshlets);
            let mut start = 0;
            while start < t_len {
                let count = (t_len - start).min(MESHLET_SIZE);
                out.push(build_single_meshlet(
                    vertices, indices, &tri_order, start, count,
                ));
                start += count;
            }
            out
        } else {
            let chunk_m = num_meshlets.div_ceil(n_threads);
            let tri_order_ref = &tri_order;
            let parts_out: Vec<Vec<Meshlet>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                let mut m0 = 0usize;
                while m0 < num_meshlets {
                    let m1 = (m0 + chunk_m).min(num_meshlets);
                    handles.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(m1 - m0);
                        for m in m0..m1 {
                            let start = m * MESHLET_SIZE;
                            let count = (t_len - start).min(MESHLET_SIZE);
                            local.push(build_single_meshlet(
                                vertices,
                                indices,
                                tri_order_ref,
                                start,
                                count,
                            ));
                        }
                        local
                    }));
                    m0 = m1;
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("meshlet build worker panicked"))
                    .collect()
            });
            let mut out = Vec::with_capacity(num_meshlets);
            for v in parts_out {
                out.extend(v);
            }
            out
        };

        Some(Self {
            meshlets,
            tri_order,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.meshlets.capacity() * std::mem::size_of::<Meshlet>()
            + self.tri_order.capacity() * std::mem::size_of::<u32>()
    }

    /// Frustum + normal-cone cull all meshlets for an orthographic view and sort visible meshlets
    /// deterministically front-to-back (smallest camera Z first).
    pub fn cull_and_sort_ortho(
        &self,
        cam: &ResolvedCamera,
        px_per_unit: f64,
        rw: f64,
        rh: f64,
        backface_culling: bool,
    ) -> (Vec<u32>, usize) {
        let [ox, oy, oz] = cam.origin;
        let rx = cam.basis.right.x as f64 * px_per_unit;
        let ry = cam.basis.right.y as f64 * px_per_unit;
        let rz = cam.basis.right.z as f64 * px_per_unit;
        let ux = -cam.basis.up.x as f64 * px_per_unit;
        let uy = -cam.basis.up.y as f64 * px_per_unit;
        let uz = -cam.basis.up.z as f64 * px_per_unit;
        let fx = cam.basis.forward.x as f64 * px_per_unit;
        let fy = cam.basis.forward.y as f64 * px_per_unit;
        let fz = cam.basis.forward.z as f64 * px_per_unit;

        let arx = rx.abs();
        let ary = ry.abs();
        let arz = rz.abs();
        let aux = ux.abs();
        let auy = uy.abs();
        let auz = uz.abs();
        let afx = fx.abs();
        let afy = fy.abs();
        let afz = fz.abs();

        let hw = rw * 0.5;
        let hh = rh * 0.5;
        let fwd = cam.basis.forward;
        // Conservative 1-pixel guard margin so edge triangles are never dropped.
        let margin = 1.0f64;

        let mut visible: Vec<(u32, u32)> = Vec::with_capacity(self.meshlets.len());
        let mut surviving_tris = 0usize;

        for (mi, m) in self.meshlets.iter().enumerate() {
            if backface_culling && m.cone_cutoff < 0.999 {
                let d = m.cone_axis[0] * fwd.x + m.cone_axis[1] * fwd.y + m.cone_axis[2] * fwd.z;
                if d > m.cone_cutoff {
                    continue;
                }
            }

            let min = m.aabb.min;
            let max = m.aabb.max;
            let cx = (min.x as f64 + max.x as f64) * 0.5 - ox;
            let cy = (min.y as f64 + max.y as f64) * 0.5 - oy;
            let cz = (min.z as f64 + max.z as f64) * 0.5 - oz;
            let ex = (max.x as f64 - min.x as f64) * 0.5;
            let ey = (max.y as f64 - min.y as f64) * 0.5;
            let ez = (max.z as f64 - min.z as f64) * 0.5;

            let sx_c = hw + cx * rx + cy * ry + cz * rz;
            let sx_e = ex * arx + ey * ary + ez * arz + margin;
            if sx_c + sx_e < 0.0 || sx_c - sx_e > rw {
                continue;
            }
            let sy_c = hh + cx * ux + cy * uy + cz * uz;
            let sy_e = ex * aux + ey * auy + ez * auz + margin;
            if sy_c + sy_e < 0.0 || sy_c - sy_e > rh {
                continue;
            }

            let sz_c = cx * fx + cy * fy + cz * fz;
            let sz_e = ex * afx + ey * afy + ez * afz;
            let min_z = (sz_c - sz_e) as f32;
            visible.push((f32_sort_key(min_z), mi as u32));
            surviving_tris += m.tri_count as usize;
        }

        visible.sort_unstable();
        (
            visible.into_iter().map(|(_, mi)| mi).collect(),
            surviving_tris,
        )
    }

    /// Frustum + normal-cone cull all meshlets for a perspective view and sort visible meshlets
    /// deterministically front-to-back.
    #[allow(clippy::too_many_arguments)]
    pub fn cull_and_sort_persp(
        &self,
        cam: &ResolvedCamera,
        fx: f64,
        fy: f64,
        half_w: f64,
        half_h: f64,
        near: f64,
        backface_culling: bool,
    ) -> (Vec<u32>, usize) {
        let [ox, oy, oz] = cam.origin;
        let rx = cam.basis.right.x as f64;
        let ry = cam.basis.right.y as f64;
        let rz = cam.basis.right.z as f64;
        let ux = cam.basis.up.x as f64;
        let uy = cam.basis.up.y as f64;
        let uz = cam.basis.up.z as f64;
        let fwx = cam.basis.forward.x as f64;
        let fwy = cam.basis.forward.y as f64;
        let fwz = cam.basis.forward.z as f64;

        let arx = rx.abs();
        let ary = ry.abs();
        let arz = rz.abs();
        let aux = ux.abs();
        let auy = uy.abs();
        let auz = uz.abs();
        let afx = fwx.abs();
        let afy = fwy.abs();
        let afz = fwz.abs();

        // Slightly widen frustum half-sizes by 1 px so boundary micro-triangles are never clipped out.
        let hw_pad = half_w + 1.0;
        let hh_pad = half_h + 1.0;

        let mut visible: Vec<(u32, u32)> = Vec::with_capacity(self.meshlets.len());
        let mut surviving_tris = 0usize;

        for (mi, m) in self.meshlets.iter().enumerate() {
            let min = m.aabb.min;
            let max = m.aabb.max;
            let dx = (min.x as f64 + max.x as f64) * 0.5 - ox;
            let dy = (min.y as f64 + max.y as f64) * 0.5 - oy;
            let dz = (min.z as f64 + max.z as f64) * 0.5 - oz;
            let ex = (max.x as f64 - min.x as f64) * 0.5;
            let ey = (max.y as f64 - min.y as f64) * 0.5;
            let ez = (max.z as f64 - min.z as f64) * 0.5;

            if backface_culling && m.cone_cutoff < 0.999 {
                let rad = (ex * ex + ey * ey + ez * ez).sqrt();
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq > rad * rad {
                    let dist = dist_sq.sqrt();
                    let dot = m.cone_axis[0] as f64 * dx
                        + m.cone_axis[1] as f64 * dy
                        + m.cone_axis[2] as f64 * dz;
                    if dot > dist * m.cone_cutoff as f64 + rad + 1e-4 * (dist + rad) {
                        continue;
                    }
                }
            }

            let cz = dx * fwx + dy * fwy + dz * fwz;
            let ez_c = ex * afx + ey * afy + ez * afz;
            let z_max = cz + ez_c;
            // Conservative near-plane guard: accounts for f64 -> f32 rounding in vertex projection (R5).
            let near_eps = z_max.abs() * 1e-6 + 1e-6;
            if z_max + near_eps < near {
                continue;
            }
            let z_min = cz - ez_c;

            let cx = dx * rx + dy * ry + dz * rz;
            let ex_c = ex * arx + ey * ary + ez * arz;
            let cy = dx * ux + dy * uy + dz * uz;
            let ey_c = ex * aux + ey * auy + ez * auz;

            // 4 perspective side planes tested against camera-space AABB positive vertex:
            // Left:   fx * x + hw_pad * z >= 0
            if fx * (cx + ex_c) + hw_pad * z_max < 0.0 {
                continue;
            }
            // Right: -fx * x + hw_pad * z >= 0
            if -fx * (cx - ex_c) + hw_pad * z_max < 0.0 {
                continue;
            }
            // Bottom: fy * y + hh_pad * z >= 0
            if fy * (cy + ey_c) + hh_pad * z_max < 0.0 {
                continue;
            }
            // Top:   -fy * y + hh_pad * z >= 0
            if -fy * (cy - ey_c) + hh_pad * z_max < 0.0 {
                continue;
            }

            visible.push((f32_sort_key(z_min as f32), mi as u32));
            surviving_tris += m.tri_count as usize;
        }

        visible.sort_unstable();
        (
            visible.into_iter().map(|(_, mi)| mi).collect(),
            surviving_tris,
        )
    }

    /// Build a compact bitset (1 bit per `VERT_BLOCK_SIZE = 1024` vertices) marking which vertex
    /// blocks are referenced by `surviving_meshlets` in `O(M + B)` time using difference-array
    /// prefix accumulation (eliminates worst-case `O(M * B)` marking on shuffled vertex IDs).
    /// Returns `None` if >= 75% of blocks are active.
    pub fn active_vertex_block_mask(
        &self,
        surviving_meshlets: &[u32],
        v_len: usize,
    ) -> Option<Vec<u64>> {
        let num_blocks = v_len.div_ceil(VERT_BLOCK_SIZE);
        if num_blocks < 16 {
            return None;
        }
        let mut diff = vec![0i32; num_blocks + 1];
        for &mi in surviving_meshlets {
            let m = &self.meshlets[mi as usize];
            if m.vert_min > m.vert_max {
                continue;
            }
            let b0 = (m.vert_min as usize) >> VERT_BLOCK_SHIFT;
            let b1 = ((m.vert_max as usize) >> VERT_BLOCK_SHIFT).min(num_blocks - 1);
            diff[b0] += 1;
            diff[b1 + 1] -= 1;
        }
        let words = num_blocks.div_ceil(64);
        let mut bits = vec![0u64; words];
        let mut active_blocks = 0usize;
        let mut running = 0i32;
        for b in 0..num_blocks {
            running += diff[b];
            if running > 0 {
                bits[b >> 6] |= 1u64 << (b & 63);
                active_blocks += 1;
            }
        }
        if active_blocks * 4 >= num_blocks * 3 {
            None
        } else {
            Some(bits)
        }
    }
}
