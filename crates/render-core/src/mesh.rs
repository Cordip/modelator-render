use crate::math::{Aabb, Affine3MF, Vec3};

/// Contiguous slice of triangles and vertices belonging to a single logical part.
#[derive(Clone, Debug)]
pub struct PartSpan {
    pub tri_start: usize,
    pub tri_end: usize,
    pub vert_start: usize,
    pub vert_end: usize,
    pub part_index: u32,
    pub name: Option<String>,
}

/// Compact indexed triangle mesh scene.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub parts: Vec<PartSpan>,
    pub aabb: Aabb,
}

#[inline]
fn validate_triangle(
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
    let v0 = Vec3::from_array(p0);
    let v1 = Vec3::from_array(p1);
    let v2 = Vec3::from_array(p2);
    if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
        return Err(format!(
            "Triangle {tri_idx} references non-finite vertex coordinates"
        ));
    }
    // Check non-zero area in f64 to avoid false rejects on small features and catch collinear faces.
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
        return Err(format!(
            "Triangle {tri_idx} has zero area (collinear vertices [{i0}, {i1}, {i2}])"
        ));
    }
    aabb.expand(v0);
    aabb.expand(v1);
    aabb.expand(v2);
    Ok(())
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

        // Validate all vertices are finite even if unreferenced? Keep strict per-vertex check on all
        // vertices so NaN poison never hides in the buffer.
        for (vi, &v) in vertices.iter().enumerate() {
            if !Vec3::from_array(v).is_finite() {
                return Err(format!("Vertex {vi} has non-finite coordinates"));
            }
        }

        let mut aabb = Aabb::empty();
        for (ti, &tri) in indices.iter().enumerate() {
            validate_triangle(&vertices, tri, ti, &mut aabb)?;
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
            }],
            aabb,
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
        let _ = u32::try_from(v_count)
            .map_err(|_| "Vertex count exceeds u32::MAX".to_string())?;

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
        self.push_transformed_part(vertices, indices, &Affine3MF::identity(), part_index, name)
    }

    pub fn push_transformed_part(
        &mut self,
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        transform: &Affine3MF,
        part_index: u32,
        name: Option<String>,
    ) -> Result<(), String> {
        if vertices.is_empty() || indices.is_empty() {
            return Err("Part contains no triangles".to_string());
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
            validate_triangle(local_verts, tri_local, ti, &mut local_aabb)?;
            self.indices
                .push([v_base + tri_local[0], v_base + tri_local[1], v_base + tri_local[2]]);
        }

        self.aabb.expand(local_aabb.min);
        self.aabb.expand(local_aabb.max);

        let tri_end = self.indices.len();
        self.parts.push(PartSpan {
            tri_start,
            tri_end,
            vert_start,
            vert_end: new_vert_end,
            part_index,
            name,
        });
        Ok(())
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

    /// Exact heap memory held by the compiled scene (bytes).
    pub fn memory_bytes(&self) -> usize {
        let name_bytes: usize = self
            .parts
            .iter()
            .filter_map(|p| p.name.as_ref())
            .map(|s| s.capacity())
            .sum();
        self.vertices.capacity() * std::mem::size_of::<[f32; 3]>()
            + self.indices.capacity() * std::mem::size_of::<[u32; 3]>()
            + self.parts.capacity() * std::mem::size_of::<PartSpan>()
            + name_bytes
    }

    /// Detect potential Z-fighting: near-coplanar overlapping triangles from different parts
    /// (or optionally within the same part) whose face normals are within `angle_deg` and
    /// whose planes are within `plane_tol` millimeters.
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

        let cos_thresh = (angle_deg as f64).to_radians().cos();
        let tol = plane_tol as f64;

        // Precompute per-triangle geometry summary (bbox, unit normal, centroid, part_index).
        struct TriInfo {
            min: [f32; 3],
            max: [f32; 3],
            v0: [f64; 3],
            v1: [f64; 3],
            v2: [f64; 3],
            normal: [f64; 3],
            part_pos: usize,
        }

        let mut infos = Vec::with_capacity(self.indices.len());
        for (part_pos, span) in self.parts.iter().enumerate() {
            for tri_idx in span.tri_start..span.tri_end {
                let [i0, i1, i2] = self.indices[tri_idx];
                let p0 = self.vertices[i0 as usize];
                let p1 = self.vertices[i1 as usize];
                let p2 = self.vertices[i2 as usize];
                let v0 = [p0[0] as f64, p0[1] as f64, p0[2] as f64];
                let v1 = [p1[0] as f64, p1[1] as f64, p1[2] as f64];
                let v2 = [p2[0] as f64, p2[1] as f64, p2[2] as f64];
                let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                let nx = e1[1] * e2[2] - e1[2] * e2[1];
                let ny = e1[2] * e2[0] - e1[0] * e2[2];
                let nz = e1[0] * e2[1] - e1[1] * e2[0];
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
                if nlen <= 1e-18 {
                    continue;
                }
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
                    v0,
                    v1,
                    v2,
                    normal: [nx / nlen, ny / nlen, nz / nlen],
                    part_pos,
                });
            }
        }

        // Sweep-and-prune along X axis so large meshes stay fast without O(N^2) blow-up.
        let mut order: Vec<usize> = (0..infos.len()).collect();
        order.sort_unstable_by(|&a, &b| infos[a].min[0].total_cmp(&infos[b].min[0]));

        let mut conflict_pairs: usize = 0;
        let mut conflict_aabb = Aabb::empty();
        let mut part_pairs: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();

        for idx_a in 0..order.len() {
            let a = &infos[order[idx_a]];
            for &ob in &order[idx_a + 1..] {
                let b = &infos[ob];
                if b.min[0] > a.max[0] {
                    break;
                }
                if !include_same_part && a.part_pos == b.part_pos {
                    continue;
                }
                // Y and Z AABB overlap test (with plane_tol margin already included).
                if a.max[1] < b.min[1]
                    || b.max[1] < a.min[1]
                    || a.max[2] < b.min[2]
                    || b.max[2] < a.min[2]
                {
                    continue;
                }
                // Check near-parallel face normals.
                let dot_n = (a.normal[0] * b.normal[0]
                    + a.normal[1] * b.normal[1]
                    + a.normal[2] * b.normal[2])
                    .abs();
                if dot_n < cos_thresh {
                    continue;
                }
                // Check that both triangles actually lie within `tol` of each other's planes.
                let dist_to_plane = |pt: [f64; 3], orig: [f64; 3], n: [f64; 3]| -> f64 {
                    ((pt[0] - orig[0]) * n[0]
                        + (pt[1] - orig[1]) * n[1]
                        + (pt[2] - orig[2]) * n[2])
                        .abs()
                };
                let d_b_min = dist_to_plane(b.v0, a.v0, a.normal)
                    .min(dist_to_plane(b.v1, a.v0, a.normal))
                    .min(dist_to_plane(b.v2, a.v0, a.normal));
                let d_b_max = dist_to_plane(b.v0, a.v0, a.normal)
                    .max(dist_to_plane(b.v1, a.v0, a.normal))
                    .max(dist_to_plane(b.v2, a.v0, a.normal));
                // Require at least two vertices (or centroid) close to the other plane so merely touching at a corner doesn't trigger.
                let b_cent = [
                    (b.v0[0] + b.v1[0] + b.v2[0]) / 3.0,
                    (b.v0[1] + b.v1[1] + b.v2[1]) / 3.0,
                    (b.v0[2] + b.v1[2] + b.v2[2]) / 3.0,
                ];
                let a_cent = [
                    (a.v0[0] + a.v1[0] + a.v2[0]) / 3.0,
                    (a.v0[1] + a.v1[1] + a.v2[1]) / 3.0,
                    (a.v0[2] + a.v1[2] + a.v2[2]) / 3.0,
                ];
                let dc_b = dist_to_plane(b_cent, a.v0, a.normal);
                let dc_a = dist_to_plane(a_cent, b.v0, b.normal);
                if d_b_min > tol || dc_b > tol || dc_a > tol || d_b_max > tol * 4.0 {
                    continue;
                }

                // 2D overlap check on the dominant projection plane (separating axis test on triangles).
                if !triangles_overlap_2d(
                    [a.v0, a.v1, a.v2],
                    [b.v0, b.v1, b.v2],
                    a.normal,
                ) {
                    continue;
                }

                conflict_pairs += 1;
                let (pa, pb) = if a.part_pos <= b.part_pos {
                    (a.part_pos, b.part_pos)
                } else {
                    (b.part_pos, a.part_pos)
                };
                part_pairs.insert((pa, pb));
                for pt in [a.v0, a.v1, a.v2, b.v0, b.v1, b.v2] {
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

/// Strict positive-area 2D triangle overlap test (Separating Axis Theorem) projected along
/// the dominant normal axis so shared-edge neighbors do NOT false-positive.
fn triangles_overlap_2d(ta: [[f64; 3]; 3], tb: [[f64; 3]; 3], normal: [f64; 3]) -> bool {
    let ax = normal[0].abs();
    let ay = normal[1].abs();
    let az = normal[2].abs();
    let (u, v) = if ax >= ay && ax >= az {
        (1usize, 2usize)
    } else if ay >= ax && ay >= az {
        (0usize, 2usize)
    } else {
        (0usize, 1usize)
    };

    let pa = [[ta[0][u], ta[0][v]], [ta[1][u], ta[1][v]], [ta[2][u], ta[2][v]]];
    let pb = [[tb[0][u], tb[0][v]], [tb[1][u], tb[1][v]], [tb[2][u], tb[2][v]]];

    const EPS: f64 = 1e-6;
    for tri in [&pa, &pb] {
        for i in 0..3 {
            let p0 = tri[i];
            let p1 = tri[(i + 1) % 3];
            let ex = p1[0] - p0[0];
            let ey = p1[1] - p0[1];
            let nx = -ey;
            let ny = ex;
            let len = (nx * nx + ny * ny).sqrt();
            if len <= 1e-12 {
                continue;
            }
            let nx = nx / len;
            let ny = ny / len;

            let (mut min_a, mut max_a) = (f64::INFINITY, f64::NEG_INFINITY);
            for p in &pa {
                let proj = p[0] * nx + p[1] * ny;
                min_a = min_a.min(proj);
                max_a = max_a.max(proj);
            }
            let (mut min_b, mut max_b) = (f64::INFINITY, f64::NEG_INFINITY);
            for p in &pb {
                let proj = p[0] * nx + p[1] * ny;
                min_b = min_b.min(proj);
                max_b = max_b.max(proj);
            }
            // Strictly separated or only touching along a shared edge -> no interior overlap!
            if max_a <= min_b + EPS || max_b <= min_a + EPS {
                return false;
            }
        }
    }
    true
}
