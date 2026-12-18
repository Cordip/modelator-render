use std::sync::{Arc, RwLock};

use crate::bvh::Bvh4;
use crate::math::{Aabb, Affine3MF, Vec3};
use crate::meshlet::MeshletIndex;

/// Compact structural + content fingerprint detecting direct Rust mutations to public `Scene` fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SceneFingerprint {
    v_len: usize,
    t_len: usize,
    p_len: usize,
    aabb_bits: [u32; 6],
    sample_hash: u64,
}

/// Lazily initialized, thread-safe acceleration structures cached on `Scene`.
/// Automatically invalidates and rebuilds if public `Scene` geometry fields are mutated directly.
#[derive(Default)]
pub(crate) struct SceneAccel {
    meshlets: RwLock<Option<(SceneFingerprint, Option<Arc<MeshletIndex>>)>>,
    bvh4: RwLock<Option<(SceneFingerprint, Option<Arc<Bvh4>>)>>,
}

impl Clone for SceneAccel {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for SceneAccel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let m_ready = self.meshlets.read().map(|g| g.is_some()).unwrap_or(false);
        let b_ready = self.bvh4.read().map(|g| g.is_some()).unwrap_or(false);
        f.debug_struct("SceneAccel")
            .field("meshlets_ready", &m_ready)
            .field("bvh4_ready", &b_ready)
            .finish()
    }
}

/// Contiguous slice of triangles and vertices belonging to a single logical part.
#[derive(Clone, Debug)]
pub struct PartSpan {
    pub tri_start: usize,
    pub tri_end: usize,
    pub vert_start: usize,
    pub vert_end: usize,
    pub part_index: u32,
    pub name: Option<String>,
    /// Optional uniform embedded color for this part (e.g. from 3MF `<basematerials>`/`<m:colorgroup>`).
    pub color: Option<[u8; 3]>,
}

/// Pack an explicit per-triangle RGB color into a non-zero `u32` (`0` means "unset / inherit").
#[inline(always)]
pub const fn pack_tri_color(rgb: [u8; 3]) -> u32 {
    0x0100_0000 | (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16)
}

/// Unpack a per-triangle color entry (`0` -> `None`, non-zero -> `Some([r, g, b])`).
#[inline(always)]
pub const fn unpack_tri_color(packed: u32) -> Option<[u8; 3]> {
    if packed == 0 {
        None
    } else {
        Some([
            (packed & 0xFF) as u8,
            ((packed >> 8) & 0xFF) as u8,
            ((packed >> 16) & 0xFF) as u8,
        ])
    }
}

/// Compact indexed triangle mesh scene.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub parts: Vec<PartSpan>,
    /// Optional per-triangle packed RGB overrides (`len() == indices.len()` when non-empty;
    /// empty when no per-triangle colors exist so uncolored scenes pay zero memory overhead).
    pub tri_colors: Vec<u32>,
    pub aabb: Aabb,
    pub(crate) accel: SceneAccel,
}

/// Validate a triangle whose vertices have already been verified finite.
#[inline]
fn validate_triangle_finite_verts(
    vertices: &[[f32; 3]],
    tri: [u32; 3],
    tri_idx: usize,
    aabb: &mut Aabb,
) -> Result<(), String> {
    let n = vertices.len();
    let [i0, i1, i2] = tri;
    if i0 as usize >= n || i1 as usize >= n || i2 as usize >= n {
        return Err(format!(
            "Triangle {tri_idx} has out-of-range vertex index [{i0}, {i1}, {i2}] for {n} vertices"
        ));
    }
    if i0 == i1 || i1 == i2 || i2 == i0 {
        return Err(format!(
            "Triangle {tri_idx} has duplicate vertex indices [{i0}, {i1}, {i2}]"
        ));
    }
    let p0 = vertices[i0 as usize];
    let p1 = vertices[i1 as usize];
    let p2 = vertices[i2 as usize];

    // Fast f64 area check; only fall back to scale-normalized cross product on extreme micro/macro
    // scales where raw `area2_sq` underflows to 0 or overflows to infinity.
    let e1x = p1[0] as f64 - p0[0] as f64;
    let e1y = p1[1] as f64 - p0[1] as f64;
    let e1z = p1[2] as f64 - p0[2] as f64;
    let e2x = p2[0] as f64 - p0[0] as f64;
    let e2y = p2[1] as f64 - p0[1] as f64;
    let e2z = p2[2] as f64 - p0[2] as f64;
    let cx = e1y * e2z - e1z * e2y;
    let cy = e1z * e2x - e1x * e2z;
    let cz = e1x * e2y - e1y * e2x;
    let area2_sq = cx * cx + cy * cy + cz * cz;
    if !area2_sq.is_finite() || area2_sq == 0.0 {
        let max_e = e1x
            .abs()
            .max(e1y.abs())
            .max(e1z.abs())
            .max(e2x.abs())
            .max(e2y.abs())
            .max(e2z.abs());
        if !max_e.is_finite() || max_e == 0.0 {
            return Err(format!(
                "Triangle {tri_idx} has zero area (collinear vertices [{i0}, {i1}, {i2}])"
            ));
        }
        let inv = 1.0 / max_e;
        let s1x = e1x * inv;
        let s1y = e1y * inv;
        let s1z = e1z * inv;
        let s2x = e2x * inv;
        let s2y = e2y * inv;
        let s2z = e2z * inv;
        let scx = s1y * s2z - s1z * s2y;
        let scy = s1z * s2x - s1x * s2z;
        let scz = s1x * s2y - s1y * s2x;
        let s_area2_sq = scx * scx + scy * scy + scz * scz;
        if !s_area2_sq.is_finite() || s_area2_sq == 0.0 {
            return Err(format!(
                "Triangle {tri_idx} has zero area (collinear vertices [{i0}, {i1}, {i2}])"
            ));
        }
    }
    aabb.expand(Vec3::from_array(p0));
    aabb.expand(Vec3::from_array(p1));
    aabb.expand(Vec3::from_array(p2));
    Ok(())
}

/// Compute scale-invariant unit normal in `f64` for a triangle; returns `None` if degenerate.
#[inline]
fn triangle_unit_normal_f64(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> Option<[f64; 3]> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let max_e = e1[0]
        .abs()
        .max(e1[1].abs())
        .max(e1[2].abs())
        .max(e2[0].abs())
        .max(e2[1].abs())
        .max(e2[2].abs());
    if !max_e.is_finite() || max_e == 0.0 {
        return None;
    }
    let inv = 1.0 / max_e;
    let s1 = [e1[0] * inv, e1[1] * inv, e1[2] * inv];
    let s2 = [e2[0] * inv, e2[1] * inv, e2[2] * inv];
    let nx = s1[1] * s2[2] - s1[2] * s2[1];
    let ny = s1[2] * s2[0] - s1[0] * s2[2];
    let nz = s1[0] * s2[1] - s1[1] * s2[0];
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    if !nlen.is_finite() || nlen <= 1e-15 {
        return None;
    }
    Some([nx / nlen, ny / nlen, nz / nlen])
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take ownership of pre-extracted vertex and index vectors (single allocation, zero extra copy).
    pub fn from_owned_mesh(
        vertices: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
        part_index: u32,
        name: Option<String>,
    ) -> Result<Self, String> {
        if vertices.is_empty() || indices.is_empty() {
            return Err("Mesh contains no triangles".to_string());
        }
        let _ = u32::try_from(vertices.len())
            .map_err(|_| "Vertex count exceeds u32::MAX".to_string())?;

        // Validate all vertices are finite once upfront so per-triangle validation doesn't repeat it.
        for (vi, &v) in vertices.iter().enumerate() {
            if !Vec3::from_array(v).is_finite() {
                return Err(format!("Vertex {vi} has non-finite coordinates"));
            }
        }

        let mut aabb = Aabb::empty();
        for (ti, &tri) in indices.iter().enumerate() {
            validate_triangle_finite_verts(&vertices, tri, ti, &mut aabb)?;
        }

        let vert_end = vertices.len();
        let tri_end = indices.len();
        Ok(Self {
            vertices,
            indices,
            parts: vec![PartSpan {
                tri_start: 0,
                tri_end,
                vert_start: 0,
                vert_end,
                part_index,
                name,
                color: None,
            }],
            tri_colors: Vec::new(),
            aabb,
            accel: SceneAccel::default(),
        })
    }

    /// Build a scene directly from flat `f32` and `u32` slices (single copy into Scene).
    pub fn from_flat_buffers(
        vertices_flat: &[f32],
        indices_flat: &[u32],
        part_index: u32,
        name: Option<String>,
    ) -> Result<Self, String> {
        if vertices_flat.len() % 3 != 0 {
            return Err("Flat vertex buffer length must be a multiple of 3".to_string());
        }
        if indices_flat.len() % 3 != 0 {
            return Err("Flat index buffer length must be a multiple of 3".to_string());
        }
        let v_count = vertices_flat.len() / 3;
        let t_count = indices_flat.len() / 3;
        if v_count == 0 || t_count == 0 {
            return Err("Mesh contains no triangles".to_string());
        }
        let _ = u32::try_from(v_count).map_err(|_| "Vertex count exceeds u32::MAX".to_string())?;

        let mut vertices = Vec::with_capacity(v_count);
        for chunk in vertices_flat.chunks_exact(3) {
            vertices.push([chunk[0], chunk[1], chunk[2]]);
        }
        let mut indices = Vec::with_capacity(t_count);
        for chunk in indices_flat.chunks_exact(3) {
            indices.push([chunk[0], chunk[1], chunk[2]]);
        }
        Self::from_owned_mesh(vertices, indices, part_index, name)
    }

    pub fn push_indexed_part(
        &mut self,
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        part_index: u32,
        name: Option<String>,
    ) -> Result<(), String> {
        self.push_transformed_part_colored(
            vertices,
            indices,
            &Affine3MF::identity(),
            part_index,
            name,
            None,
            None,
        )
    }

    /// Atomically append a transformed part to the scene. On any error, `self.vertices`,
    /// `self.indices`, `self.parts`, and `self.aabb` are restored to their exact prior state.
    pub fn push_transformed_part(
        &mut self,
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        transform: &Affine3MF,
        part_index: u32,
        name: Option<String>,
    ) -> Result<(), String> {
        self.push_transformed_part_colored(
            vertices, indices, transform, part_index, name, None, None,
        )
    }

    /// Atomically append a transformed part with optional uniform part color and/or
    /// per-triangle packed RGB overrides (`tri_colors.len() == indices.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_transformed_part_colored(
        &mut self,
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        transform: &Affine3MF,
        part_index: u32,
        name: Option<String>,
        part_color: Option<[u8; 3]>,
        part_tri_colors: Option<&[u32]>,
    ) -> Result<(), String> {
        if vertices.is_empty() || indices.is_empty() {
            return Err("Part contains no triangles".to_string());
        }
        if let Some(tc) = part_tri_colors {
            if tc.len() != indices.len() {
                return Err(format!(
                    "Part triangle color length ({}) does not match triangle count ({})",
                    tc.len(),
                    indices.len()
                ));
            }
        }
        if !transform.is_finite() {
            return Err("Part transform contains non-finite values".to_string());
        }
        let vert_start = self.vertices.len();
        let new_vert_end = vert_start
            .checked_add(vertices.len())
            .ok_or_else(|| "Scene vertex count overflow".to_string())?;
        let v_base = u32::try_from(vert_start)
            .map_err(|_| "Scene vertex count exceeds u32::MAX".to_string())?;
        let _ = u32::try_from(new_vert_end)
            .map_err(|_| "Scene vertex count exceeds u32::MAX".to_string())?;

        let tri_start = self.indices.len();
        let is_id = transform.is_identity();
        let flip_winding = !is_id && transform.is_reflection();

        let res = (|| -> Result<Aabb, String> {
            self.vertices.reserve(vertices.len());
            if is_id {
                for (vi, &v) in vertices.iter().enumerate() {
                    if !Vec3::from_array(v).is_finite() {
                        return Err(format!("Vertex {vi} has non-finite coordinates"));
                    }
                    self.vertices.push(v);
                }
            } else {
                for (vi, &v) in vertices.iter().enumerate() {
                    let p = Vec3::from_array(v);
                    if !p.is_finite() {
                        return Err(format!("Vertex {vi} has non-finite coordinates"));
                    }
                    let tp = transform.transform_point(p);
                    if !tp.is_finite() {
                        return Err(format!("Transformed vertex {vi} is non-finite"));
                    }
                    self.vertices.push(tp.to_array());
                }
            }

            let local_verts = &self.vertices[vert_start..new_vert_end];
            let mut local_aabb = Aabb::empty();
            self.indices.reserve(indices.len());
            for (ti, &[i0, i1, i2]) in indices.iter().enumerate() {
                let tri_local = if flip_winding {
                    [i0, i2, i1]
                } else {
                    [i0, i1, i2]
                };
                validate_triangle_finite_verts(local_verts, tri_local, ti, &mut local_aabb)?;
                self.indices.push([
                    v_base + tri_local[0],
                    v_base + tri_local[1],
                    v_base + tri_local[2],
                ]);
            }
            Ok(local_aabb)
        })();

        match res {
            Ok(local_aabb) => {
                self.aabb.expand(local_aabb.min);
                self.aabb.expand(local_aabb.max);
                let tri_end = self.indices.len();
                let incoming_has_tri_colors =
                    part_tri_colors.is_some_and(|tc| tc.iter().any(|&c| c != 0));
                if !self.tri_colors.is_empty() || incoming_has_tri_colors {
                    if self.tri_colors.is_empty() && tri_start > 0 {
                        self.tri_colors.resize(tri_start, 0);
                    }
                    if let Some(tc) = part_tri_colors {
                        self.tri_colors.extend_from_slice(tc);
                    } else {
                        self.tri_colors.resize(tri_end, 0);
                    }
                }
                self.parts.push(PartSpan {
                    tri_start,
                    tri_end,
                    vert_start,
                    vert_end: new_vert_end,
                    part_index,
                    name,
                    color: part_color,
                });
                self.accel = SceneAccel::default();
                Ok(())
            }
            Err(err) => {
                // Strong exception guarantee: roll back partial writes.
                self.vertices.truncate(vert_start);
                self.indices.truncate(tri_start);
                Err(err)
            }
        }
    }

    /// True if any part or triangle carries an embedded color (e.g. from 3MF materials/color groups).
    pub fn has_embedded_colors(&self) -> bool {
        !self.tri_colors.is_empty() || self.parts.iter().any(|p| p.color.is_some())
    }

    /// Resolve embedded color for triangle `tri_idx`, falling back to `part_color`.
    #[inline(always)]
    pub fn triangle_embedded_color(
        &self,
        tri_idx: usize,
        part_color: Option<[u8; 3]>,
    ) -> Option<[u8; 3]> {
        if let Some(&packed) = self.tri_colors.get(tri_idx) {
            if let Some(rgb) = unpack_tri_color(packed) {
                return Some(rgb);
            }
        }
        part_color
    }

    /// Structural sanity check for Rust callers who might mutate public `Scene` fields.
    /// Enforces ordered, non-overlapping, complete `PartSpan` partitioning and valid index bounds.
    pub fn validate_structure(&self) -> Result<(), String> {
        if self.indices.is_empty() || self.vertices.is_empty() || self.parts.is_empty() {
            return Err("Scene is empty".to_string());
        }
        if !self.aabb.is_valid() {
            return Err("Scene has invalid bounding box".to_string());
        }
        let mut prev_tri_end = 0usize;
        for (idx, p) in self.parts.iter().enumerate() {
            if p.tri_start > p.tri_end
                || p.tri_end > self.indices.len()
                || p.vert_start > p.vert_end
                || p.vert_end > self.vertices.len()
            {
                return Err(format!("Scene part {idx} has out-of-range span"));
            }
            if p.tri_start != prev_tri_end {
                return Err(format!(
                    "Scene part {idx} has non-contiguous or overlapping triangle span [{}..{}) (expected start {prev_tri_end})",
                    p.tri_start, p.tri_end
                ));
            }
            prev_tri_end = p.tri_end;
        }
        if prev_tri_end != self.indices.len() {
            return Err("Scene part spans do not cover all triangles".to_string());
        }
        if !self.tri_colors.is_empty() && self.tri_colors.len() != self.indices.len() {
            return Err(format!(
                "Scene tri_colors length ({}) does not match triangle count ({})",
                self.tri_colors.len(),
                self.indices.len()
            ));
        }
        Ok(())
    }

    /// Explicitly invalidate cached acceleration structures after direct Rust-side mutations.
    pub fn invalidate_accel(&mut self) {
        self.accel = SceneAccel::default();
    }

    /// Compute a fast O(1) structural + sampled content fingerprint so stale caches are caught
    /// automatically even if public `vertices`/`indices`/`parts`/`aabb` fields were mutated directly.
    fn accel_fingerprint(&self) -> SceneFingerprint {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0100_0000_01B3);
        };
        let v_len = self.vertices.len();
        let t_len = self.indices.len();
        let p_len = self.parts.len();
        mix(&mut h, v_len as u64);
        mix(&mut h, t_len as u64);
        mix(&mut h, p_len as u64);
        // Sample up to 32 evenly spaced vertices & triangles (plus first and last).
        if v_len > 0 {
            let n_s = v_len.min(32);
            for s in 0..n_s {
                let idx = if s + 1 == n_s {
                    v_len - 1
                } else {
                    (s * v_len) / n_s
                };
                let v = self.vertices[idx];
                mix(&mut h, v[0].to_bits() as u64);
                mix(&mut h, v[1].to_bits() as u64);
                mix(&mut h, v[2].to_bits() as u64);
            }
        }
        if t_len > 0 {
            let n_s = t_len.min(32);
            for s in 0..n_s {
                let idx = if s + 1 == n_s {
                    t_len - 1
                } else {
                    (s * t_len) / n_s
                };
                let t = self.indices[idx];
                mix(&mut h, ((t[0] as u64) << 32) | (t[1] as u64));
                mix(&mut h, t[2] as u64);
            }
        }
        for p in self.parts.iter().take(16) {
            mix(&mut h, p.tri_start as u64);
            mix(&mut h, p.tri_end as u64);
            mix(&mut h, p.part_index as u64);
        }
        SceneFingerprint {
            v_len,
            t_len,
            p_len,
            aabb_bits: [
                self.aabb.min.x.to_bits(),
                self.aabb.min.y.to_bits(),
                self.aabb.min.z.to_bits(),
                self.aabb.max.x.to_bits(),
                self.aabb.max.y.to_bits(),
                self.aabb.max.z.to_bits(),
            ],
            sample_hash: h,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[inline]
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    /// Exact retained heap memory held by the compiled scene and any cached acceleration structures (bytes).
    /// Note: lazily initialized `meshlets` / `bvh4` may grow this value after read-only renders,
    /// and cloning a `Scene` starts with empty acceleration caches.
    pub fn memory_bytes(&self) -> usize {
        let name_bytes: usize = self
            .parts
            .iter()
            .filter_map(|p| p.name.as_ref())
            .map(|s| s.capacity())
            .sum();
        let meshlet_bytes = self
            .accel
            .meshlets
            .read()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .and_then(|(_, opt)| opt.as_ref().map(|m| m.memory_bytes()))
            })
            .unwrap_or(0);
        let bvh_bytes = self
            .accel
            .bvh4
            .read()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .and_then(|(_, opt)| opt.as_ref().map(|b| b.memory_bytes()))
            })
            .unwrap_or(0);
        self.vertices.capacity() * std::mem::size_of::<[f32; 3]>()
            + self.indices.capacity() * std::mem::size_of::<[u32; 3]>()
            + self.parts.capacity() * std::mem::size_of::<PartSpan>()
            + self.tri_colors.capacity() * std::mem::size_of::<u32>()
            + name_bytes
            + meshlet_bytes
            + bvh_bytes
    }

    /// Lazily build and cache spatial meshlets (for scenes with >= `MESHLET_MIN_TRIS` triangles),
    /// automatically rebuilding if `Scene` geometry was mutated.
    pub(crate) fn get_or_build_meshlets(&self) -> Option<Arc<MeshletIndex>> {
        let fp = self.accel_fingerprint();
        if let Ok(guard) = self.accel.meshlets.read() {
            if let Some((cached_fp, ref opt)) = *guard {
                if cached_fp == fp {
                    return opt.clone();
                }
            }
        }
        let built = MeshletIndex::build(&self.vertices, &self.indices, &self.parts, &self.aabb)
            .map(Arc::new);
        if let Ok(mut guard) = self.accel.meshlets.write() {
            *guard = Some((fp, built.clone()));
        }
        built
    }

    /// Lazily build and cache the pure-Rust 4-wide SIMD BVH4 acceleration structure,
    /// automatically rebuilding if `Scene` geometry was mutated.
    pub(crate) fn get_or_build_bvh4(&self) -> Option<Arc<Bvh4>> {
        let fp = self.accel_fingerprint();
        if let Ok(guard) = self.accel.bvh4.read() {
            if let Some((cached_fp, ref opt)) = *guard {
                if cached_fp == fp {
                    return opt.clone();
                }
            }
        }
        let built = Bvh4::build(self).map(Arc::new);
        if let Ok(mut guard) = self.accel.bvh4.write() {
            *guard = Some((fp, built.clone()));
        }
        built
    }

    /// Detect potential Z-fighting: near-coplanar overlapping triangles from different parts
    /// (or optionally within the same part) whose face normals are within `angle_deg` and
    /// whose planes are symmetrically within `plane_tol` millimeters.
    pub fn detect_z_fighting(
        &self,
        plane_tol: f32,
        angle_deg: f32,
        include_same_part: bool,
    ) -> Result<ZFightReport, String> {
        if !plane_tol.is_finite() || plane_tol <= 0.0 {
            return Err(format!("plane_tol must be finite and > 0, got {plane_tol}"));
        }
        if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 90.0 {
            return Err(format!(
                "angle_deg must be finite in (0, 90), got {angle_deg}"
            ));
        }

        // Fast path: single-part or empty scene cannot have inter-part Z-fighting.
        if self.parts.is_empty() || (!include_same_part && self.parts.len() < 2) {
            return Ok(ZFightReport {
                conflict_pairs: 0,
                part_pairs: Vec::new(),
                bounds: None,
            });
        }

        // Part-level AABB pre-filtering when only checking inter-part pairs.
        let mut active_parts = vec![true; self.parts.len()];
        let mut part_aabbs: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(self.parts.len());
        if !include_same_part {
            for span in &self.parts {
                let mut pmin = [f32::INFINITY; 3];
                let mut pmax = [f32::NEG_INFINITY; 3];
                let end = span.tri_end.min(self.indices.len());
                for tri_idx in span.tri_start.min(end)..end {
                    let [i0, i1, i2] = self.indices[tri_idx];
                    for vi in [i0 as usize, i1 as usize, i2 as usize] {
                        if let Some(&p) = self.vertices.get(vi) {
                            for k in 0..3 {
                                pmin[k] = pmin[k].min(p[k]);
                                pmax[k] = pmax[k].max(p[k]);
                            }
                        }
                    }
                }
                for k in 0..3 {
                    pmin[k] -= plane_tol;
                    pmax[k] += plane_tol;
                }
                part_aabbs.push((pmin, pmax));
            }
            for i in 0..self.parts.len() {
                let (min_a, max_a) = part_aabbs[i];
                let mut overlaps_any = false;
                for (j, &(min_b, max_b)) in part_aabbs.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    if !(max_a[0] < min_b[0]
                        || max_b[0] < min_a[0]
                        || max_a[1] < min_b[1]
                        || max_b[1] < min_a[1]
                        || max_a[2] < min_b[2]
                        || max_b[2] < min_a[2])
                    {
                        overlaps_any = true;
                        break;
                    }
                }
                active_parts[i] = overlaps_any;
            }
            if !active_parts.iter().any(|&a| a) {
                return Ok(ZFightReport {
                    conflict_pairs: 0,
                    part_pairs: Vec::new(),
                    bounds: None,
                });
            }
        }

        let cos_thresh = (angle_deg as f64).to_radians().cos();
        let tol = plane_tol as f64;

        // Compact 44-byte per-triangle summary; exact f64 vertices fetched on demand for candidates.
        struct TriInfo {
            min: [f32; 3],
            max: [f32; 3],
            normal: [f32; 3],
            tri_idx: u32,
            part_pos: u32,
        }

        let mut infos = Vec::new();
        for (part_pos, span) in self.parts.iter().enumerate() {
            if !active_parts[part_pos] {
                continue;
            }
            let end = span.tri_end.min(self.indices.len());
            for tri_idx in span.tri_start.min(end)..end {
                let [i0, i1, i2] = self.indices[tri_idx];
                let (Some(&p0), Some(&p1), Some(&p2)) = (
                    self.vertices.get(i0 as usize),
                    self.vertices.get(i1 as usize),
                    self.vertices.get(i2 as usize),
                ) else {
                    continue;
                };
                let v0 = [p0[0] as f64, p0[1] as f64, p0[2] as f64];
                let v1 = [p1[0] as f64, p1[1] as f64, p1[2] as f64];
                let v2 = [p2[0] as f64, p2[1] as f64, p2[2] as f64];
                let Some(n) = triangle_unit_normal_f64(v0, v1, v2) else {
                    continue;
                };
                let min = [
                    p0[0].min(p1[0]).min(p2[0]) - plane_tol,
                    p0[1].min(p1[1]).min(p2[1]) - plane_tol,
                    p0[2].min(p1[2]).min(p2[2]) - plane_tol,
                ];
                let max = [
                    p0[0].max(p1[0]).max(p2[0]) + plane_tol,
                    p0[1].max(p1[1]).max(p2[1]) + plane_tol,
                    p0[2].max(p1[2]).max(p2[2]) + plane_tol,
                ];
                infos.push(TriInfo {
                    min,
                    max,
                    normal: [n[0] as f32, n[1] as f32, n[2] as f32],
                    tri_idx: tri_idx as u32,
                    part_pos: part_pos as u32,
                });
            }
        }

        if infos.len() < 2 {
            return Ok(ZFightReport {
                conflict_pairs: 0,
                part_pairs: Vec::new(),
                bounds: None,
            });
        }

        // Sweep-and-prune along the axis with widest spread to minimize false interval overlaps.
        let ext = self.aabb.extents_f64();
        let sweep_axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0usize
        } else if ext[1] >= ext[2] {
            1usize
        } else {
            2usize
        };
        let other1 = (sweep_axis + 1) % 3;
        let other2 = (sweep_axis + 2) % 3;

        let mut order: Vec<u32> = (0..infos.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| {
            infos[a as usize].min[sweep_axis].total_cmp(&infos[b as usize].min[sweep_axis])
        });

        let mut conflict_pairs: usize = 0;
        let mut conflict_aabb = Aabb::empty();
        let mut part_pairs: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();

        let fetch_tri_f64 = |tri_idx: u32| -> [[f64; 3]; 3] {
            let [i0, i1, i2] = self.indices[tri_idx as usize];
            let p0 = self.vertices[i0 as usize];
            let p1 = self.vertices[i1 as usize];
            let p2 = self.vertices[i2 as usize];
            [
                [p0[0] as f64, p0[1] as f64, p0[2] as f64],
                [p1[0] as f64, p1[1] as f64, p1[2] as f64],
                [p2[0] as f64, p2[1] as f64, p2[2] as f64],
            ]
        };

        // Slight f32 pre-filter slack before exact f64 dot check.
        let cos_prefilter = (cos_thresh - 1e-5).max(-1.0) as f32;

        for idx_a in 0..order.len() {
            let a = &infos[order[idx_a] as usize];
            let a_max_s = a.max[sweep_axis];
            for &ob in &order[idx_a + 1..] {
                let b = &infos[ob as usize];
                if b.min[sweep_axis] > a_max_s {
                    break;
                }
                if !include_same_part && a.part_pos == b.part_pos {
                    continue;
                }
                if a.max[other1] < b.min[other1]
                    || b.max[other1] < a.min[other1]
                    || a.max[other2] < b.min[other2]
                    || b.max[other2] < a.min[other2]
                {
                    continue;
                }
                let dot_pre = (a.normal[0] * b.normal[0]
                    + a.normal[1] * b.normal[1]
                    + a.normal[2] * b.normal[2])
                    .abs();
                if dot_pre < cos_prefilter {
                    continue;
                }

                // Exact f64 geometry fetch for candidate pairs.
                let ta = fetch_tri_f64(a.tri_idx);
                let tb = fetch_tri_f64(b.tri_idx);
                let (Some(na), Some(nb)) = (
                    triangle_unit_normal_f64(ta[0], ta[1], ta[2]),
                    triangle_unit_normal_f64(tb[0], tb[1], tb[2]),
                ) else {
                    continue;
                };
                let signed_dot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
                if signed_dot.abs() < cos_thresh {
                    continue;
                }

                // Build symmetric average plane normal for rotation-invariant 2D overlap + separation test (Bug #8).
                let sign = if signed_dot >= 0.0 { 1.0 } else { -1.0 };
                let avg = [
                    na[0] + sign * nb[0],
                    na[1] + sign * nb[1],
                    na[2] + sign * nb[2],
                ];
                let avg_len = (avg[0] * avg[0] + avg[1] * avg[1] + avg[2] * avg[2]).sqrt();
                let n_proj = if avg_len > 1e-12 {
                    [avg[0] / avg_len, avg[1] / avg_len, avg[2] / avg_len]
                } else {
                    na
                };

                if !triangles_overlap_and_close_in_plane(ta, tb, n_proj, tol) {
                    continue;
                }

                conflict_pairs += 1;
                let (pa, pb) = if a.part_pos <= b.part_pos {
                    (a.part_pos as usize, b.part_pos as usize)
                } else {
                    (b.part_pos as usize, a.part_pos as usize)
                };
                part_pairs.insert((pa, pb));
                for pt in [ta[0], ta[1], ta[2], tb[0], tb[1], tb[2]] {
                    conflict_aabb.expand(Vec3::new(pt[0] as f32, pt[1] as f32, pt[2] as f32));
                }
            }
        }

        let bounds = if conflict_pairs > 0 && conflict_aabb.is_valid() {
            Some((conflict_aabb.min.to_array(), conflict_aabb.max.to_array()))
        } else {
            None
        };

        Ok(ZFightReport {
            conflict_pairs,
            part_pairs: part_pairs.into_iter().collect(),
            bounds,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ZFightReport {
    pub conflict_pairs: usize,
    pub part_pairs: Vec<(usize, usize)>,
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

/// Strict positive-area 2D triangle overlap AND local overlap-region plane separation test
/// projected onto an orthonormal basis perpendicular to the symmetric average normal `normal`.
///
/// Evaluating separation over the actual 2D overlap polygon (rather than far non-overlapping
/// vertices of a much larger face) catches small tilted patches sitting on large faces (Bug #8)
/// while remaining strictly rotation-invariant and false-positive-free on shared edges.
fn triangles_overlap_and_close_in_plane(
    ta: [[f64; 3]; 3],
    tb: [[f64; 3]; 3],
    normal: [f64; 3],
    tol: f64,
) -> bool {
    // Construct an orthonormal basis (u, v) perpendicular to `normal`.
    let helper = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let ux = normal[1] * helper[2] - normal[2] * helper[1];
    let uy = normal[2] * helper[0] - normal[0] * helper[2];
    let uz = normal[0] * helper[1] - normal[1] * helper[0];
    let ulen = (ux * ux + uy * uy + uz * uz).sqrt();
    if ulen <= 1e-15 {
        return false;
    }
    let u = [ux / ulen, uy / ulen, uz / ulen];
    let v = [
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    ];

    // Translate relative to `ta[0]` before projecting to preserve precision at large offsets.
    let origin = ta[0];
    let proj_pt = |p: [f64; 3]| -> ([f64; 2], f64) {
        let d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
        (
            [
                d[0] * u[0] + d[1] * u[1] + d[2] * u[2],
                d[0] * v[0] + d[1] * v[1] + d[2] * v[2],
            ],
            d[0] * normal[0] + d[1] * normal[1] + d[2] * normal[2],
        )
    };

    let (a0, za0) = proj_pt(ta[0]);
    let (a1, za1) = proj_pt(ta[1]);
    let (a2, za2) = proj_pt(ta[2]);
    let (b0, zb0) = proj_pt(tb[0]);
    let (b1, zb1) = proj_pt(tb[1]);
    let (b2, zb2) = proj_pt(tb[2]);

    // Fast normal-axis slab reject before 2D clipping.
    let za_min = za0.min(za1).min(za2);
    let za_max = za0.max(za1).max(za2);
    let zb_min = zb0.min(zb1).min(zb2);
    let zb_max = zb0.max(zb1).max(zb2);
    if za_min > zb_max + tol || zb_min > za_max + tol {
        return false;
    }

    let mut pa = [a0, a1, a2];
    let mut za = [za0, za1, za2];
    let mut pb = [b0, b1, b2];
    let mut zb = [zb0, zb1, zb2];

    let signed_area2 = |t: &[[f64; 2]; 3]| -> f64 {
        (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0])
    };
    let mut area_a = signed_area2(&pa);
    if area_a < 0.0 {
        pa.swap(1, 2);
        za.swap(1, 2);
        area_a = -area_a;
    }
    let mut area_b = signed_area2(&pb);
    if area_b < 0.0 {
        pb.swap(1, 2);
        zb.swap(1, 2);
        area_b = -area_b;
    }

    let mut max_edge_len = 0.0f64;
    for tri in [&pa, &pb] {
        for i in 0..3 {
            let dx = tri[(i + 1) % 3][0] - tri[i][0];
            let dy = tri[(i + 1) % 3][1] - tri[i][1];
            max_edge_len = max_edge_len.max((dx * dx + dy * dy).sqrt());
        }
    }
    if max_edge_len == 0.0 || !max_edge_len.is_finite() {
        return false;
    }
    let min_area_eps = (max_edge_len * 1e-6).powi(2);
    if area_a <= min_area_eps || area_b <= min_area_eps {
        return false;
    }

    // Sutherland-Hodgman clip `pa` against `pb`'s 3 CCW edges (convex intersection <= 6 verts).
    let mut poly = [[0.0f64; 2]; 8];
    let mut tmp = [[0.0f64; 2]; 8];
    poly[0] = pa[0];
    poly[1] = pa[1];
    poly[2] = pa[2];
    let mut n = 3usize;

    for e in 0..3 {
        let e0 = pb[e];
        let e1 = pb[(e + 1) % 3];
        let ex = e1[0] - e0[0];
        let ey = e1[1] - e0[1];
        let mut out = 0usize;
        for i in 0..n {
            let cur = poly[i];
            let nxt = poly[(i + 1) % n];
            let d_cur = ex * (cur[1] - e0[1]) - ey * (cur[0] - e0[0]);
            let d_nxt = ex * (nxt[1] - e0[1]) - ey * (nxt[0] - e0[0]);
            let in_cur = d_cur >= 0.0;
            let in_nxt = d_nxt >= 0.0;
            if in_cur && out < 8 {
                tmp[out] = cur;
                out += 1;
            }
            if in_cur != in_nxt && out < 8 {
                let denom = d_cur - d_nxt;
                if denom.abs() > 0.0 && denom.is_finite() {
                    let t = (d_cur / denom).clamp(0.0, 1.0);
                    tmp[out] = [
                        cur[0] + t * (nxt[0] - cur[0]),
                        cur[1] + t * (nxt[1] - cur[1]),
                    ];
                    out += 1;
                }
            }
        }
        n = out;
        if n < 3 {
            return false;
        }
        poly[..n].copy_from_slice(&tmp[..n]);
    }

    // Require strictly positive overlap area (shared edges / corners have area ~ 0).
    let mut overlap_area2 = 0.0f64;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let p0 = poly[0];
    for i in 1..(n - 1) {
        let p1 = poly[i];
        let p2 = poly[i + 1];
        let tri_a2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        overlap_area2 += tri_a2;
        cx += (p0[0] + p1[0] + p2[0]) * tri_a2;
        cy += (p0[1] + p1[1] + p2[1]) * tri_a2;
    }
    let min_tri_area = area_a.min(area_b);
    if overlap_area2 <= min_area_eps.max(min_tri_area * 1e-6) {
        return false;
    }
    let centroid = [cx / (3.0 * overlap_area2), cy / (3.0 * overlap_area2)];

    let eval_z = |tri: &[[f64; 2]; 3], zs: &[f64; 3], inv_a2: f64, q: [f64; 2]| -> f64 {
        let w0 = ((tri[1][0] - q[0]) * (tri[2][1] - q[1])
            - (tri[1][1] - q[1]) * (tri[2][0] - q[0]))
            * inv_a2;
        let w1 = ((tri[2][0] - q[0]) * (tri[0][1] - q[1])
            - (tri[2][1] - q[1]) * (tri[0][0] - q[0]))
            * inv_a2;
        let w2 = 1.0 - w0 - w1;
        w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
    };
    let inv_aa = 1.0 / area_a;
    let inv_ab = 1.0 / area_b;

    let sep_c = (eval_z(&pa, &za, inv_aa, centroid) - eval_z(&pb, &zb, inv_ab, centroid)).abs();
    if sep_c > tol {
        return false;
    }
    let mut sep_min = sep_c;
    let mut sep_max = sep_c;
    for &q in &poly[..n] {
        let s = (eval_z(&pa, &za, inv_aa, q) - eval_z(&pb, &zb, inv_ab, q)).abs();
        sep_min = sep_min.min(s);
        sep_max = sep_max.max(s);
    }
    sep_min <= tol && sep_max <= tol * 4.0
}
