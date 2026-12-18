//! Fixed-point `26.6` watertight tile rasterizer with:
//! - Canonical guard-band 2D clipping (`±16384 px`) preserving exact shared-edge watertightness;
//! - Visibility Buffer storing original triangle index `orig_tri_idx: u32` (`VIS_EMPTY = u32::MAX`);
//! - Thread-count-independent deterministic equal-depth tie-breaking (`z < old || (z == old && id < old_id)`);
//! - Mathematically conservative `4×4` Subtile & Tile Max-Z (Early-Z) on snapped depth domain;
//! - `4×4` Block Trivial Accept / Trivial Reject & Micro-triangle Fast Path (`<= 2×2` px);
//! - Portable 4-wide SIMD (`I32x4` / `F32x4`) single-pass RGSS-4 and 4-pixel-wide grid rasterization.

use crate::simd_rast::{F32x4, I32x4};

pub const SUBPIXEL_BITS: i32 = 6;
pub const SP: i64 = 1 << SUBPIXEL_BITS; // 64
pub const SP_I32: i32 = 1 << SUBPIXEL_BITS; // 64
pub const SP_F64: f64 = 64.0;
pub const INV_SP_F64: f64 = 1.0 / 64.0;
pub const GUARD_BAND_PX: f64 = 16_384.0;

/// Visibility buffer sentinel indicating untouched background.
pub const VIS_EMPTY: u32 = u32::MAX;

/// Exact `26.6` subpixel coordinates inside a pixel `[0..64)` for RGSS-4:
/// `(1/8, 3/8), (3/8, 7/8), (5/8, 1/8), (7/8, 5/8)` -> `(8, 24), (24, 56), (40, 8), (56, 40)`.
const RGSS4_SUB_X: [i32; 4] = [8, 24, 40, 56];
const RGSS4_SUB_Y: [i32; 4] = [24, 56, 8, 40];

/// RGSS-4 offsets relative to pixel center `(0.5, 0.5)` for depth plane interpolation.
const RGSS4_DZ_X: [f32; 4] = [-0.375, -0.125, 0.125, 0.375];
const RGSS4_DZ_Y: [f32; 4] = [-0.125, 0.375, -0.375, 0.125];

/// Compact 32-bit triangle reference (top bit distinguishes clipped vs original triangle).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TriRef(pub u32);

impl TriRef {
    const CLIPPED_BIT: u32 = 0x8000_0000;
    const INDEX_MASK: u32 = 0x7FFF_FFFF;

    #[inline(always)]
    pub fn original(idx: usize) -> Result<Self, String> {
        if idx >= Self::INDEX_MASK as usize {
            return Err("Triangle index exceeds 31-bit compact reference limit".to_string());
        }
        Ok(Self(idx as u32))
    }

    #[inline(always)]
    pub fn clipped(idx: usize) -> Result<Self, String> {
        if idx >= Self::INDEX_MASK as usize {
            return Err(
                "Clipped triangle index exceeds 31-bit compact reference limit".to_string(),
            );
        }
        Ok(Self((idx as u32) | Self::CLIPPED_BIT))
    }

    #[inline(always)]
    pub fn is_clipped(self) -> bool {
        (self.0 & Self::CLIPPED_BIT) != 0
    }

    #[inline(always)]
    pub fn index(self) -> usize {
        (self.0 & Self::INDEX_MASK) as usize
    }
}

#[inline(always)]
fn fmin(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// Scalar deterministic depth + triangle-rank tie-breaker (matches SIMD `F32x4::depth_wins_u32`).
#[inline(always)]
fn depth_wins_scalar(new_z: f32, old_z: f32, new_vis: u32, old_vis: u32) -> bool {
    new_z < old_z || (new_z == old_z && new_vis < old_vis)
}

/// Check whether any screen-space vertex falls outside the guard band `[-GB, rw+GB] x [-GB, rh+GB]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn exceeds_guard_band(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    rw: i32,
    rh: i32,
) -> bool {
    let lo = -(GUARD_BAND_PX as f32);
    let hi_x = rw as f32 + GUARD_BAND_PX as f32;
    let hi_y = rh as f32 + GUARD_BAND_PX as f32;
    x0 < lo
        || x0 > hi_x
        || x1 < lo
        || x1 > hi_x
        || x2 < lo
        || x2 > hi_x
        || y0 < lo
        || y0 > hi_y
        || y1 < lo
        || y1 > hi_y
        || y2 < lo
        || y2 > hi_y
}

/// Canonical edge-plane intersection in `f64`: sorts endpoints deterministically and interpolates
/// from the endpoint closer to `bound`, guaranteeing bitwise identical results for opposite-directed
/// shared edges even across extreme dynamic ranges (e.g. `±2^70`, S3).
#[inline(always)]
fn canonical_clip_edge(a: [f64; 3], b: [f64; 3], axis: usize, bound: f64) -> [f64; 3] {
    let swap = a[axis] > b[axis]
        || (a[axis] == b[axis]
            && (a[1 - axis] > b[1 - axis] || (a[1 - axis] == b[1 - axis] && a[2] > b[2])));
    let (lo, hi) = if swap { (b, a) } else { (a, b) };
    let denom = hi[axis] - lo[axis];
    if denom == 0.0 || !denom.is_finite() {
        let mut mid = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ];
        mid[axis] = bound;
        return mid;
    }
    let d_lo = (bound - lo[axis]).abs();
    let d_hi = (hi[axis] - bound).abs();
    let mut inter = if d_lo <= d_hi {
        let t = ((bound - lo[axis]) / denom).clamp(0.0, 1.0);
        [
            lo[0] + (hi[0] - lo[0]) * t,
            lo[1] + (hi[1] - lo[1]) * t,
            lo[2] + (hi[2] - lo[2]) * t,
        ]
    } else {
        let t = ((hi[axis] - bound) / denom).clamp(0.0, 1.0);
        [
            hi[0] + (lo[0] - hi[0]) * t,
            hi[1] + (lo[1] - hi[1]) * t,
            hi[2] + (lo[2] - hi[2]) * t,
        ]
    };
    inter[axis] = bound;
    inter
}

/// Sutherland-Hodgman 2D clip of a projected screen-space triangle `(x, y, z)` against the guard
/// band `[-GUARD_BAND_PX, rw + GUARD_BAND_PX] x [-GUARD_BAND_PX, rh + GUARD_BAND_PX]`.
/// Returns `(tri_count, triangles)` where `tri_count <= 5`.
pub fn guard_band_clip_2d(
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    rw: i32,
    rh: i32,
) -> (usize, [([f32; 3], [f32; 3], [f32; 3]); 5]) {
    let mut out_tris = [([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]); 5];
    if !v0[0].is_finite()
        || !v0[1].is_finite()
        || !v0[2].is_finite()
        || !v1[0].is_finite()
        || !v1[1].is_finite()
        || !v1[2].is_finite()
        || !v2[0].is_finite()
        || !v2[1].is_finite()
        || !v2[2].is_finite()
    {
        return (0, out_tris);
    }

    let x_lo = -GUARD_BAND_PX;
    let x_hi = rw as f64 + GUARD_BAND_PX;
    let y_lo = -GUARD_BAND_PX;
    let y_hi = rh as f64 + GUARD_BAND_PX;

    let mut poly_a = [[0.0f64; 3]; 8];
    let mut poly_b = [[0.0f64; 3]; 8];
    poly_a[0] = [v0[0] as f64, v0[1] as f64, v0[2] as f64];
    poly_a[1] = [v1[0] as f64, v1[1] as f64, v1[2] as f64];
    poly_a[2] = [v2[0] as f64, v2[1] as f64, v2[2] as f64];
    let mut count = 3usize;

    let push_dedup = |dst: &mut [[f64; 3]; 8], out: &mut usize, pt: [f64; 3]| {
        if *out > 0 {
            let prev = dst[*out - 1];
            if prev[0] == pt[0] && prev[1] == pt[1] && prev[2] == pt[2] {
                return;
            }
        }
        if *out < 8 {
            dst[*out] = pt;
            *out += 1;
        }
    };

    let clip_axis = |src: &[[f64; 3]; 8],
                     src_len: usize,
                     dst: &mut [[f64; 3]; 8],
                     axis: usize,
                     bound: f64,
                     keep_ge: bool|
     -> usize {
        if src_len == 0 {
            return 0;
        }
        let mut out = 0usize;
        for i in 0..src_len {
            let a = src[i];
            let b = src[(i + 1) % src_len];
            let a_in = if keep_ge {
                a[axis] >= bound
            } else {
                a[axis] <= bound
            };
            let b_in = if keep_ge {
                b[axis] >= bound
            } else {
                b[axis] <= bound
            };
            if a_in {
                push_dedup(dst, &mut out, a);
            }
            if a_in != b_in {
                let inter = canonical_clip_edge(a, b, axis, bound);
                push_dedup(dst, &mut out, inter);
            }
        }
        // Drop closing wrap-around duplicate when boundary-coincident vertices repeat `dst[0]`.
        while out > 1 {
            let last = dst[out - 1];
            let first = dst[0];
            if last[0] == first[0] && last[1] == first[1] && last[2] == first[2] {
                out -= 1;
            } else {
                break;
            }
        }
        out
    };

    count = clip_axis(&poly_a, count, &mut poly_b, 0, x_lo, true);
    count = clip_axis(&poly_b, count, &mut poly_a, 0, x_hi, false);
    count = clip_axis(&poly_a, count, &mut poly_b, 1, y_lo, true);
    count = clip_axis(&poly_b, count, &mut poly_a, 1, y_hi, false);

    if count < 3 {
        return (0, out_tris);
    }
    let to_f32 = |p: [f64; 3]| [p[0] as f32, p[1] as f32, p[2] as f32];
    let n_tris = (count - 2).min(5);
    let p0 = to_f32(poly_a[0]);
    for i in 0..n_tris {
        out_tris[i] = (p0, to_f32(poly_a[i + 1]), to_f32(poly_a[i + 2]));
    }
    (n_tris, out_tris)
}

#[inline(always)]
pub fn quantize_coord(v: f32) -> i64 {
    let s = v as f64 * SP_F64;
    (s + 0.5_f64.copysign(s)) as i64
}

/// Physical (unsnapped) signed 2x screen area in `f64` used for backface classification (`R3`)
/// and rejecting genuinely edge-on zero-area triangles before snapping (`R4`).
#[inline(always)]
pub fn unsnapped_signed_area2(x0: f32, y0: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f64 {
    let dx1 = x1 as f64 - x0 as f64;
    let dy1 = y1 as f64 - y0 as f64;
    let dx2 = x2 as f64 - x0 as f64;
    let dy2 = y2 as f64 - y0 as f64;
    dy1 * dx2 - dx1 * dy2
}

/// Exact integer sample-grid bounding box in pixel/subpixel coordinates `[0..rw) x [0..rh)`
/// from quantized `26.6` coordinates. Drops micro-triangles strictly between sample locations!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn sample_grid_bbox_fixed(
    ix0: i64,
    iy0: i64,
    ix1: i64,
    iy1: i64,
    ix2: i64,
    iy2: i64,
    rw: i32,
    rh: i32,
    is_rgss4: bool,
) -> Option<(i32, i32, i32, i32)> {
    let min_ix = ix0.min(ix1).min(ix2);
    let max_ix = ix0.max(ix1).max(ix2);
    let min_iy = iy0.min(iy1).min(iy2);
    let max_iy = iy0.max(iy1).max(iy2);

    // RGSS-4 samples live in `[px*64 + 8 ..= px*64 + 56]`; standard grid centers at `px*64 + 32`.
    // Arithmetic right shift `>> 6` is exact Euclidean floor division by 64 in 1 CPU cycle.
    let (lo_add, hi_sub) = if is_rgss4 {
        (7i64, 8i64)
    } else {
        (31i64, 32i64)
    };

    let min_x = ((min_ix + lo_add) >> SUBPIXEL_BITS).max(0);
    let max_x = ((max_ix - hi_sub) >> SUBPIXEL_BITS).min((rw - 1) as i64);
    if min_x > max_x {
        return None;
    }
    let min_y = ((min_iy + lo_add) >> SUBPIXEL_BITS).max(0);
    let max_y = ((max_iy - hi_sub) >> SUBPIXEL_BITS).min((rh - 1) as i64);
    if min_y > max_y {
        return None;
    }
    Some((min_x as i32, max_x as i32, min_y as i32, max_y as i32))
}

/// Compact 80-byte fixed-point `26.6` triangle setup for Visibility Buffer rasterization.
#[derive(Clone, Copy)]
pub struct TriSetup {
    /// Original `scene.indices` index (serves as both Visibility Buffer ID and stable depth-tie rank).
    pub vis_id: u32,
    /// Exact edge values at pixel corner `(min_x * 64, min_y * 64)` INCLUDING top-left bias.
    e0: i64,
    e1: i64,
    e2: i64,
    /// Directed edge deltas in `26.6` subpixel units (`step_x = a * 64`, `step_y = b * 64`).
    a0: i32,
    b0: i32,
    a1: i32,
    b1: i32,
    a2: i32,
    b2: i32,
    /// Linear depth plane computed over the EXACT snapped `26.6` triangle, evaluated at `(min_x + 0.5, min_y + 0.5)`.
    dz_dx: f32,
    dz_dy: f32,
    z_origin: f32,
    /// Mathematically conservative lower bound on interpolated sample depth for Early-Z (`R2`).
    pub z_min: f32,
    pub min_x: i16,
    pub max_x: i16,
    pub min_y: i16,
    pub max_y: i16,
    /// Bit 0: `is_micro` (<= 2x2 px and fits in i32); Bit 1: `is_small` (<= 32 px wide).
    flags: u8,
}

const FLAG_MICRO_I32: u8 = 1;
const FLAG_SMALL_SPAN: u8 = 2;

impl TriSetup {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        vis_id: u32,
        x0: f32,
        y0: f32,
        z0: f32,
        x1: f32,
        y1: f32,
        mut z1: f32,
        x2: f32,
        y2: f32,
        mut z2: f32,
        rw: i32,
        rh: i32,
        is_rgss4: bool,
        backface_culling: bool,
    ) -> Option<Self> {
        if !x0.is_finite()
            || !y0.is_finite()
            || !z0.is_finite()
            || !x1.is_finite()
            || !y1.is_finite()
            || !z1.is_finite()
            || !x2.is_finite()
            || !y2.is_finite()
            || !z2.is_finite()
        {
            return None;
        }

        // Physical (unsnapped) facing & zero-area rejection BEFORE fixed-point snapping (R3, R4).
        let area_phys = unsnapped_signed_area2(x0, y0, x1, y1, x2, y2);
        if !area_phys.is_finite() || area_phys.abs() <= 1e-12 {
            return None;
        }
        if backface_culling && area_phys < 0.0 {
            return None;
        }

        let ix0 = quantize_coord(x0);
        let iy0 = quantize_coord(y0);
        let mut ix1 = quantize_coord(x1);
        let mut iy1 = quantize_coord(y1);
        let mut ix2 = quantize_coord(x2);
        let mut iy2 = quantize_coord(y2);

        let mut area_i = (iy1 - iy0) * (ix2 - ix0) - (ix1 - ix0) * (iy2 - iy0);
        if area_i == 0 {
            return None;
        }
        if area_i < 0 {
            // Independently normalize snapped winding for positive-interior integer coverage.
            std::mem::swap(&mut z1, &mut z2);
            std::mem::swap(&mut ix1, &mut ix2);
            std::mem::swap(&mut iy1, &mut iy2);
            area_i = -area_i;
        }

        let (min_x, max_x, min_y, max_y) =
            sample_grid_bbox_fixed(ix0, iy0, ix1, iy1, ix2, iy2, rw, rh, is_rgss4)?;

        // Edge 0: v1 -> v2, Edge 1: v2 -> v0, Edge 2: v0 -> v1 (positive interior for area_i > 0).
        let a0 = (iy2 - iy1) as i32;
        let b0 = (ix1 - ix2) as i32;
        let a1 = (iy0 - iy2) as i32;
        let b1 = (ix2 - ix0) as i32;
        let a2 = (iy1 - iy0) as i32;
        let b2 = (ix0 - ix1) as i32;

        // Exact top-left fill rule bias: 0 for top/left edges, -1 for bottom/right edges.
        let bias0: i64 = if a0 > 0 || (a0 == 0 && b0 > 0) { 0 } else { -1 };
        let bias1: i64 = if a1 > 0 || (a1 == 0 && b1 > 0) { 0 } else { -1 };
        let bias2: i64 = if a2 > 0 || (a2 == 0 && b2 > 0) { 0 } else { -1 };

        let ox_i = (min_x as i64) * SP;
        let oy_i = (min_y as i64) * SP;
        let e0 = (a0 as i64) * (ox_i - ix1) + (b0 as i64) * (oy_i - iy1) + bias0;
        let e1 = (a1 as i64) * (ox_i - ix2) + (b1 as i64) * (oy_i - iy2) + bias1;
        let e2 = (a2 as i64) * (ox_i - ix0) + (b2 as i64) * (oy_i - iy0) + bias2;

        // Compute linear depth plane on the EXACT snapped `26.6` coordinates (R2):
        // Since coverage is evaluated strictly inside the snapped triangle, interpolated Z is
        // mathematically bounded by `[min(z0,z1,z2), max(z0,z1,z2)]` with zero extrapolation!
        let sx0 = (ix0 as f64) * INV_SP_F64;
        let sy0 = (iy0 as f64) * INV_SP_F64;
        let dx1 = (ix1 - ix0) as f64 * INV_SP_F64;
        let dy1 = (iy1 - iy0) as f64 * INV_SP_F64;
        let dx2 = (ix2 - ix0) as f64 * INV_SP_F64;
        let dy2 = (iy2 - iy0) as f64 * INV_SP_F64;
        let area_snapped = (area_i as f64) * (INV_SP_F64 * INV_SP_F64);

        let dz1 = z1 as f64 - z0 as f64;
        let dz2 = z2 as f64 - z0 as f64;
        let inv_area = 1.0 / area_snapped;
        let dz_dx_d = (dz2 * dy1 - dz1 * dy2) * inv_area;
        let dz_dy_d = (dx2 * dz1 - dx1 * dz2) * inv_area;
        let ox = min_x as f64 + 0.5;
        let oy = min_y as f64 + 0.5;
        let z_origin_d = z0 as f64 + dz_dx_d * (ox - sx0) + dz_dy_d * (oy - sy0);

        let dz_dx = dz_dx_d as f32;
        let dz_dy = dz_dy_d as f32;
        let z_origin = z_origin_d as f32;
        if !dz_dx.is_finite() || !dz_dy.is_finite() || !z_origin.is_finite() {
            return None;
        }

        let bw = max_x - min_x;
        let bh = max_y - min_y;

        // Conservative ULP-aware lower bound computed in f64 to avoid f32 overflow on extreme Z (R2).
        let z_lo = (z0 as f64).min(z1 as f64).min(z2 as f64);
        let z_hi = (z0 as f64).max(z1 as f64).max(z2 as f64);
        let z_mag = z_lo.abs().max(z_hi.abs());
        let step_drift =
            (dz_dx_d.abs() * ((bw + 2) as f64) + dz_dy_d.abs() * ((bh + 2) as f64)) * 1e-4;
        let z_min_d = z_lo - (z_hi - z_lo) * 1e-4 - z_mag * 2e-5 - step_drift - 1e-6;
        let z_min = if z_min_d.is_finite() {
            z_min_d.clamp(f32::MIN as f64, f32::MAX as f64) as f32
        } else {
            f32::NEG_INFINITY
        };

        let mut flags = 0u8;
        if bw <= 32 {
            flags |= FLAG_SMALL_SPAN;
        }
        if bw <= 1 && bh <= 1 {
            let max_span_sub = 2 * SP;
            let r0 = e0.abs() + (a0 as i64).abs() * max_span_sub + (b0 as i64).abs() * max_span_sub;
            let r1 = e1.abs() + (a1 as i64).abs() * max_span_sub + (b1 as i64).abs() * max_span_sub;
            let r2 = e2.abs() + (a2 as i64).abs() * max_span_sub + (b2 as i64).abs() * max_span_sub;
            if r0.max(r1).max(r2) < 2_000_000_000 {
                flags |= FLAG_MICRO_I32;
            }
        }

        Some(Self {
            vis_id,
            e0,
            e1,
            e2,
            a0,
            b0,
            a1,
            b1,
            a2,
            b2,
            dz_dx,
            dz_dy,
            z_origin,
            z_min,
            min_x: min_x as i16,
            max_x: max_x as i16,
            min_y: min_y as i16,
            max_y: max_y as i16,
            flags,
        })
    }

    #[inline(always)]
    pub fn is_micro(&self) -> bool {
        (self.flags & FLAG_MICRO_I32) != 0
    }

    /// Compute conservative horizontal `[bx0, bx1]` span within band rows `[band_y0..=band_y1]`.
    /// All horizontal clamping arithmetic stays in `i64` until intersected with `[min_x, max_x]` (R1).
    #[inline]
    pub fn band_x_span(&self, band_y0: i32, band_y1: i32) -> Option<(i32, i32)> {
        let min_y = self.min_y as i32;
        let max_y = self.max_y as i32;
        let y0 = min_y.max(band_y0);
        let y1 = max_y.min(band_y1);
        if y0 > y1 {
            return None;
        }
        let min_x = self.min_x as i64;
        let max_x = self.max_x as i64;
        if (self.flags & FLAG_SMALL_SPAN) != 0 {
            return Some((min_x as i32, max_x as i32));
        }

        let sy_lo = (y0 - min_y) as i64 * SP;
        let sy_hi = (y1 - min_y + 1) as i64 * SP;

        let mut lo = min_x;
        let mut hi = max_x;

        let edges = [
            (self.e0, self.a0 as i64, self.b0 as i64),
            (self.e1, self.a1 as i64, self.b1 as i64),
            (self.e2, self.a2 as i64, self.b2 as i64),
        ];
        for (e_c, a, b) in edges {
            let r_max = e_c + b * (if b >= 0 { sy_hi } else { sy_lo });
            if a > 0 {
                if r_max < 0 {
                    let step = a * SP;
                    let u = ((-r_max) / step).saturating_sub(1);
                    lo = lo.max(min_x.saturating_add(u));
                }
            } else if a < 0 {
                if r_max < 0 {
                    return None;
                }
                let step = (-a) * SP;
                let u = (r_max / step).saturating_add(1);
                hi = hi.min(min_x.saturating_add(u));
            } else if r_max < 0 {
                return None;
            }
        }

        let lo_c = lo.max(min_x);
        let hi_c = hi.min(max_x);
        if lo_c <= hi_c {
            Some((lo_c as i32, hi_c as i32))
        } else {
            None
        }
    }
}

/// 16-byte aligned stack tile buffer for single-pass SIMD RGSS-4 (`16×16` pixels × 4 samples).
#[repr(C, align(16))]
pub struct TileStateRgss4 {
    pub z: [[f32; 4]; 256],
    pub vis: [[u32; 4]; 256],
    subtile_zmax: [f32; 16],
    subtile_cov: [u64; 16],
    tile_zmax: f32,
    covered_subtiles: u16,
}

impl TileStateRgss4 {
    #[inline]
    pub fn new() -> Self {
        Self {
            z: [[f32::INFINITY; 4]; 256],
            vis: [[VIS_EMPTY; 4]; 256],
            subtile_zmax: [f32::INFINITY; 16],
            subtile_cov: [0u64; 16],
            tile_zmax: f32::INFINITY,
            covered_subtiles: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, out_h: usize) {
        let used = out_h * 16;
        self.z[..used].fill([f32::INFINITY; 4]);
        self.vis[..used].fill([VIS_EMPTY; 4]);
        self.subtile_zmax = [f32::INFINITY; 16];
        self.subtile_cov = [0u64; 16];
        self.tile_zmax = f32::INFINITY;
        self.covered_subtiles = 0;
    }

    #[inline(always)]
    fn refresh_subtile_zmax(&mut self, st: usize) {
        let sx0 = (st & 3) * 4;
        let sy0 = (st >> 2) * 4;
        let mut vmax = F32x4::splat(f32::NEG_INFINITY);
        for dy in 0..4 {
            let row = (sy0 + dy) * 16 + sx0;
            vmax = vmax.max(F32x4::load_slice(&self.z[row]));
            vmax = vmax.max(F32x4::load_slice(&self.z[row + 1]));
            vmax = vmax.max(F32x4::load_slice(&self.z[row + 2]));
            vmax = vmax.max(F32x4::load_slice(&self.z[row + 3]));
        }
        self.subtile_zmax[st] = vmax.horizontal_max();
        self.covered_subtiles |= 1u16 << st;
        if self.covered_subtiles == u16::MAX {
            let m0 = F32x4::load_slice(&[
                self.subtile_zmax[0],
                self.subtile_zmax[1],
                self.subtile_zmax[2],
                self.subtile_zmax[3],
            ]);
            let m1 = F32x4::load_slice(&[
                self.subtile_zmax[4],
                self.subtile_zmax[5],
                self.subtile_zmax[6],
                self.subtile_zmax[7],
            ]);
            let m2 = F32x4::load_slice(&[
                self.subtile_zmax[8],
                self.subtile_zmax[9],
                self.subtile_zmax[10],
                self.subtile_zmax[11],
            ]);
            let m3 = F32x4::load_slice(&[
                self.subtile_zmax[12],
                self.subtile_zmax[13],
                self.subtile_zmax[14],
                self.subtile_zmax[15],
            ]);
            self.tile_zmax = m0.max(m1).max(m2).max(m3).horizontal_max();
        }
    }

    #[inline(always)]
    pub fn rasterize_tri(
        &mut self,
        tri: &TriSetup,
        tile_x0: i32,
        tile_y0: i32,
        tile_w: i32,
        tile_h: i32,
    ) {
        if tri.z_min > self.tile_zmax {
            return;
        }

        let min_x = tri.min_x as i32;
        let max_x = tri.max_x as i32;
        let min_y = tri.min_y as i32;
        let max_y = tri.max_y as i32;

        let x0 = min_x.max(tile_x0);
        let x1 = max_x.min(tile_x0 + tile_w - 1);
        if x0 > x1 {
            return;
        }
        let y0 = min_y.max(tile_y0);
        let y1 = max_y.min(tile_y0 + tile_h - 1);
        if y0 > y1 {
            return;
        }

        let vis_id = tri.vis_id;
        let dz_off = F32x4::from_array([
            tri.dz_dx * RGSS4_DZ_X[0] + tri.dz_dy * RGSS4_DZ_Y[0],
            tri.dz_dx * RGSS4_DZ_X[1] + tri.dz_dy * RGSS4_DZ_Y[1],
            tri.dz_dx * RGSS4_DZ_X[2] + tri.dz_dy * RGSS4_DZ_Y[2],
            tri.dz_dx * RGSS4_DZ_X[3] + tri.dz_dy * RGSS4_DZ_Y[3],
        ]);
        let dz_dx4 = F32x4::splat(tri.dz_dx);

        if tri.is_micro() {
            let e0_off = I32x4::from_array([
                tri.a0 * RGSS4_SUB_X[0] + tri.b0 * RGSS4_SUB_Y[0],
                tri.a0 * RGSS4_SUB_X[1] + tri.b0 * RGSS4_SUB_Y[1],
                tri.a0 * RGSS4_SUB_X[2] + tri.b0 * RGSS4_SUB_Y[2],
                tri.a0 * RGSS4_SUB_X[3] + tri.b0 * RGSS4_SUB_Y[3],
            ]);
            let e1_off = I32x4::from_array([
                tri.a1 * RGSS4_SUB_X[0] + tri.b1 * RGSS4_SUB_Y[0],
                tri.a1 * RGSS4_SUB_X[1] + tri.b1 * RGSS4_SUB_Y[1],
                tri.a1 * RGSS4_SUB_X[2] + tri.b1 * RGSS4_SUB_Y[2],
                tri.a1 * RGSS4_SUB_X[3] + tri.b1 * RGSS4_SUB_Y[3],
            ]);
            let e2_off = I32x4::from_array([
                tri.a2 * RGSS4_SUB_X[0] + tri.b2 * RGSS4_SUB_Y[0],
                tri.a2 * RGSS4_SUB_X[1] + tri.b2 * RGSS4_SUB_Y[1],
                tri.a2 * RGSS4_SUB_X[2] + tri.b2 * RGSS4_SUB_Y[2],
                tri.a2 * RGSS4_SUB_X[3] + tri.b2 * RGSS4_SUB_Y[3],
            ]);

            let step_x0 = tri.a0 * SP_I32;
            let step_y0 = tri.b0 * SP_I32;
            let step_x1 = tri.a1 * SP_I32;
            let step_y1 = tri.b1 * SP_I32;
            let step_x2 = tri.a2 * SP_I32;
            let step_y2 = tri.b2 * SP_I32;

            let du = x0 - min_x;
            let dv = y0 - min_y;
            let mut er0 = (tri.e0 as i32)
                .wrapping_add(step_x0.wrapping_mul(du))
                .wrapping_add(step_y0.wrapping_mul(dv));
            let mut er1 = (tri.e1 as i32)
                .wrapping_add(step_x1.wrapping_mul(du))
                .wrapping_add(step_y1.wrapping_mul(dv));
            let mut er2 = (tri.e2 as i32)
                .wrapping_add(step_x2.wrapping_mul(du))
                .wrapping_add(step_y2.wrapping_mul(dv));
            let mut zr = tri.z_origin + tri.dz_dx * (du as f32) + tri.dz_dy * (dv as f32);

            let mut dirty_subtiles = 0u16;
            for py in y0..=y1 {
                let ly = (py - tile_y0) as usize;
                let mut e0 = er0;
                let mut e1 = er1;
                let mut e2 = er2;
                let mut z = zr;
                for px in x0..=x1 {
                    let lx = (px - tile_x0) as usize;
                    let st = (ly >> 2) * 4 + (lx >> 2);
                    if tri.z_min <= self.subtile_zmax[st] {
                        let m_in = I32x4::all_nonneg3(
                            I32x4::splat(e0).add(e0_off),
                            I32x4::splat(e1).add(e1_off),
                            I32x4::splat(e2).add(e2_off),
                        );
                        if m_in.movemask() != 0 {
                            let idx = ly * 16 + lx;
                            let z4 = F32x4::splat(z).add(dz_off);
                            let old_z = F32x4::load_slice(&self.z[idx]);
                            let pass = m_in.bitand(F32x4::depth_wins_u32(
                                z4,
                                old_z,
                                vis_id,
                                &self.vis[idx],
                            ));
                            let bits = pass.movemask();
                            if bits != 0 {
                                pass.select_f32(z4, old_z).store_slice(&mut self.z[idx]);
                                pass.store_u32_splat(vis_id, &mut self.vis[idx]);
                                let lp = (ly & 3) * 4 + (lx & 3);
                                self.subtile_cov[st] |= (bits as u64) << (lp * 4);
                                dirty_subtiles |= 1u16 << st;
                            }
                        }
                    }
                    e0 = e0.wrapping_add(step_x0);
                    e1 = e1.wrapping_add(step_x1);
                    e2 = e2.wrapping_add(step_x2);
                    z += tri.dz_dx;
                }
                er0 = er0.wrapping_add(step_y0);
                er1 = er1.wrapping_add(step_y1);
                er2 = er2.wrapping_add(step_y2);
                zr += tri.dz_dy;
            }
            while dirty_subtiles != 0 {
                let st = dirty_subtiles.trailing_zeros() as usize;
                dirty_subtiles &= dirty_subtiles - 1;
                if self.subtile_cov[st] == u64::MAX {
                    self.refresh_subtile_zmax(st);
                }
            }
            return;
        }

        let bx_start = ((x0 - tile_x0) >> 2) as usize;
        let bx_end = ((x1 - tile_x0) >> 2) as usize;
        let by_start = ((y0 - tile_y0) >> 2) as usize;
        let by_end = ((y1 - tile_y0) >> 2) as usize;

        let a0_64 = tri.a0 as i64;
        let b0_64 = tri.b0 as i64;
        let a1_64 = tri.a1 as i64;
        let b1_64 = tri.b1 as i64;
        let a2_64 = tri.a2 as i64;
        let b2_64 = tri.b2 as i64;

        let e0_off = I32x4::from_array([
            tri.a0 * RGSS4_SUB_X[0] + tri.b0 * RGSS4_SUB_Y[0],
            tri.a0 * RGSS4_SUB_X[1] + tri.b0 * RGSS4_SUB_Y[1],
            tri.a0 * RGSS4_SUB_X[2] + tri.b0 * RGSS4_SUB_Y[2],
            tri.a0 * RGSS4_SUB_X[3] + tri.b0 * RGSS4_SUB_Y[3],
        ]);
        let e1_off = I32x4::from_array([
            tri.a1 * RGSS4_SUB_X[0] + tri.b1 * RGSS4_SUB_Y[0],
            tri.a1 * RGSS4_SUB_X[1] + tri.b1 * RGSS4_SUB_Y[1],
            tri.a1 * RGSS4_SUB_X[2] + tri.b1 * RGSS4_SUB_Y[2],
            tri.a1 * RGSS4_SUB_X[3] + tri.b1 * RGSS4_SUB_Y[3],
        ]);
        let e2_off = I32x4::from_array([
            tri.a2 * RGSS4_SUB_X[0] + tri.b2 * RGSS4_SUB_Y[0],
            tri.a2 * RGSS4_SUB_X[1] + tri.b2 * RGSS4_SUB_Y[1],
            tri.a2 * RGSS4_SUB_X[2] + tri.b2 * RGSS4_SUB_Y[2],
            tri.a2 * RGSS4_SUB_X[3] + tri.b2 * RGSS4_SUB_Y[3],
        ]);

        let step_x0 = tri.a0 * SP_I32;
        let step_y0 = tri.b0 * SP_I32;
        let step_x1 = tri.a1 * SP_I32;
        let step_y1 = tri.b1 * SP_I32;
        let step_x2 = tri.a2 * SP_I32;
        let step_y2 = tri.b2 * SP_I32;

        let z_rgss_min_off = fmin(
            fmin(
                tri.dz_dx * RGSS4_DZ_X[0] + tri.dz_dy * RGSS4_DZ_Y[0],
                tri.dz_dx * RGSS4_DZ_X[1] + tri.dz_dy * RGSS4_DZ_Y[1],
            ),
            fmin(
                tri.dz_dx * RGSS4_DZ_X[2] + tri.dz_dy * RGSS4_DZ_Y[2],
                tri.dz_dx * RGSS4_DZ_X[3] + tri.dz_dy * RGSS4_DZ_Y[3],
            ),
        );

        for by in by_start..=by_end {
            let py0 = (tile_y0 + (by as i32) * 4).max(y0);
            let py1 = (tile_y0 + (by as i32) * 4 + 3).min(y1);
            let sy_lo = (py0 - min_y) as i64 * SP + 8;
            let sy_hi = (py1 - min_y) as i64 * SP + 56;
            let bh_f = (py1 - py0) as f32;

            for bx in bx_start..=bx_end {
                let st = by * 4 + bx;
                let st_zmax = self.subtile_zmax[st];
                if tri.z_min > st_zmax {
                    continue;
                }

                let px0 = (tile_x0 + (bx as i32) * 4).max(x0);
                let px1 = (tile_x0 + (bx as i32) * 4 + 3).min(x1);
                let bw_f = (px1 - px0) as f32;

                // ULP-safe conservative block depth lower bound (R2).
                let z_b0 = tri.z_origin
                    + tri.dz_dx * ((px0 - min_x) as f32)
                    + tri.dz_dy * ((py0 - min_y) as f32);
                let block_span =
                    (tri.dz_dx.abs() * (bw_f + 1.0) + tri.dz_dy.abs() * (bh_f + 1.0)) * 1e-4;
                let block_err = z_b0.abs() * 2e-5 + block_span + 1e-6;
                let block_z_min = z_b0
                    + fmin(0.0, tri.dz_dx * bw_f)
                    + fmin(0.0, tri.dz_dy * bh_f)
                    + z_rgss_min_off
                    - block_err;
                if block_z_min.is_finite() && fmax(tri.z_min, block_z_min) > st_zmax {
                    continue;
                }

                let sx_lo = (px0 - min_x) as i64 * SP + 8;
                let sx_hi = (px1 - min_x) as i64 * SP + 56;

                let e0_max = tri.e0
                    + a0_64 * (if a0_64 >= 0 { sx_hi } else { sx_lo })
                    + b0_64 * (if b0_64 >= 0 { sy_hi } else { sy_lo });
                if e0_max < 0 {
                    continue;
                }
                let e1_max = tri.e1
                    + a1_64 * (if a1_64 >= 0 { sx_hi } else { sx_lo })
                    + b1_64 * (if b1_64 >= 0 { sy_hi } else { sy_lo });
                if e1_max < 0 {
                    continue;
                }
                let e2_max = tri.e2
                    + a2_64 * (if a2_64 >= 0 { sx_hi } else { sx_lo })
                    + b2_64 * (if b2_64 >= 0 { sy_hi } else { sy_lo });
                if e2_max < 0 {
                    continue;
                }

                let e0_min = tri.e0
                    + a0_64 * (if a0_64 >= 0 { sx_lo } else { sx_hi })
                    + b0_64 * (if b0_64 >= 0 { sy_lo } else { sy_hi });
                let e1_min = tri.e1
                    + a1_64 * (if a1_64 >= 0 { sx_lo } else { sx_hi })
                    + b1_64 * (if b1_64 >= 0 { sy_lo } else { sy_hi });
                let e2_min = tri.e2
                    + a2_64 * (if a2_64 >= 0 { sx_lo } else { sx_hi })
                    + b2_64 * (if b2_64 >= 0 { sy_lo } else { sy_hi });

                let mut wrote = false;
                if e0_min >= 0 && e1_min >= 0 && e2_min >= 0 {
                    let mut zr = z_b0;
                    let is_full_block = px0 == tile_x0 + (bx as i32) * 4
                        && px1 == px0 + 3
                        && py0 == tile_y0 + (by as i32) * 4
                        && py1 == py0 + 3;
                    for py in py0..=py1 {
                        let ly = (py - tile_y0) as usize;
                        let mut z4 = F32x4::splat(zr).add(dz_off);
                        for px in px0..=px1 {
                            let lx = (px - tile_x0) as usize;
                            let idx = ly * 16 + lx;
                            let old_z = F32x4::load_slice(&self.z[idx]);
                            let pass = F32x4::depth_wins_u32(z4, old_z, vis_id, &self.vis[idx]);
                            let bits = pass.movemask();
                            if bits != 0 {
                                pass.select_f32(z4, old_z).store_slice(&mut self.z[idx]);
                                pass.store_u32_splat(vis_id, &mut self.vis[idx]);
                                if !is_full_block {
                                    let lp = (ly & 3) * 4 + (lx & 3);
                                    self.subtile_cov[st] |= (bits as u64) << (lp * 4);
                                }
                                wrote = true;
                            }
                            z4 = z4.add(dz_dx4);
                        }
                        zr += tri.dz_dy;
                    }
                    if is_full_block {
                        self.subtile_cov[st] = u64::MAX;
                    }
                    if wrote && self.subtile_cov[st] == u64::MAX {
                        self.refresh_subtile_zmax(st);
                    }
                    continue;
                }

                let max_ab = (a0_64.abs() + b0_64.abs())
                    .max(a1_64.abs() + b1_64.abs())
                    .max(a2_64.abs() + b2_64.abs());
                let fits_i32 = max_ab < 2_000_000
                    && e0_min >= -1_500_000_000
                    && e0_max <= 1_500_000_000
                    && e1_min >= -1_500_000_000
                    && e1_max <= 1_500_000_000
                    && e2_min >= -1_500_000_000
                    && e2_max <= 1_500_000_000;

                let du64 = (px0 - min_x) as i64 * SP;
                let dv64 = (py0 - min_y) as i64 * SP;
                let er0_64 = tri.e0 + a0_64 * du64 + b0_64 * dv64;
                let er1_64 = tri.e1 + a1_64 * du64 + b1_64 * dv64;
                let er2_64 = tri.e2 + a2_64 * du64 + b2_64 * dv64;

                if fits_i32
                    && er0_64.abs() < 1_500_000_000
                    && er1_64.abs() < 1_500_000_000
                    && er2_64.abs() < 1_500_000_000
                {
                    let mut er0 = er0_64 as i32;
                    let mut er1 = er1_64 as i32;
                    let mut er2 = er2_64 as i32;
                    let mut zr = z_b0;
                    for py in py0..=py1 {
                        let ly = (py - tile_y0) as usize;
                        let mut e0 = er0;
                        let mut e1 = er1;
                        let mut e2 = er2;
                        let mut z4 = F32x4::splat(zr).add(dz_off);
                        for px in px0..=px1 {
                            let lx = (px - tile_x0) as usize;
                            let m_in = I32x4::all_nonneg3(
                                I32x4::splat(e0).add(e0_off),
                                I32x4::splat(e1).add(e1_off),
                                I32x4::splat(e2).add(e2_off),
                            );
                            if m_in.movemask() != 0 {
                                let idx = ly * 16 + lx;
                                let old_z = F32x4::load_slice(&self.z[idx]);
                                let pass = m_in.bitand(F32x4::depth_wins_u32(
                                    z4,
                                    old_z,
                                    vis_id,
                                    &self.vis[idx],
                                ));
                                let bits = pass.movemask();
                                if bits != 0 {
                                    pass.select_f32(z4, old_z).store_slice(&mut self.z[idx]);
                                    pass.store_u32_splat(vis_id, &mut self.vis[idx]);
                                    let lp = (ly & 3) * 4 + (lx & 3);
                                    self.subtile_cov[st] |= (bits as u64) << (lp * 4);
                                    wrote = true;
                                }
                            }
                            e0 = e0.wrapping_add(step_x0);
                            e1 = e1.wrapping_add(step_x1);
                            e2 = e2.wrapping_add(step_x2);
                            z4 = z4.add(dz_dx4);
                        }
                        er0 = er0.wrapping_add(step_y0);
                        er1 = er1.wrapping_add(step_y1);
                        er2 = er2.wrapping_add(step_y2);
                        zr += tri.dz_dy;
                    }
                } else {
                    let sx0_64 = a0_64 * SP;
                    let sy0_64 = b0_64 * SP;
                    let sx1_64 = a1_64 * SP;
                    let sy1_64 = b1_64 * SP;
                    let sx2_64 = a2_64 * SP;
                    let sy2_64 = b2_64 * SP;
                    let mut er0 = er0_64;
                    let mut er1 = er1_64;
                    let mut er2 = er2_64;
                    let mut zr = z_b0;
                    for py in py0..=py1 {
                        let ly = (py - tile_y0) as usize;
                        let mut e0 = er0;
                        let mut e1 = er1;
                        let mut e2 = er2;
                        let mut z = zr;
                        for px in px0..=px1 {
                            let lx = (px - tile_x0) as usize;
                            let idx = ly * 16 + lx;
                            let lp = (ly & 3) * 4 + (lx & 3);
                            for s in 0..4 {
                                let se0 = e0
                                    + a0_64 * (RGSS4_SUB_X[s] as i64)
                                    + b0_64 * (RGSS4_SUB_Y[s] as i64);
                                let se1 = e1
                                    + a1_64 * (RGSS4_SUB_X[s] as i64)
                                    + b1_64 * (RGSS4_SUB_Y[s] as i64);
                                let se2 = e2
                                    + a2_64 * (RGSS4_SUB_X[s] as i64)
                                    + b2_64 * (RGSS4_SUB_Y[s] as i64);
                                if (se0 | se1 | se2) >= 0 {
                                    let zs =
                                        z + tri.dz_dx * RGSS4_DZ_X[s] + tri.dz_dy * RGSS4_DZ_Y[s];
                                    if depth_wins_scalar(
                                        zs,
                                        self.z[idx][s],
                                        vis_id,
                                        self.vis[idx][s],
                                    ) {
                                        self.z[idx][s] = zs;
                                        self.vis[idx][s] = vis_id;
                                        self.subtile_cov[st] |= 1u64 << (lp * 4 + s);
                                        wrote = true;
                                    }
                                }
                            }
                            e0 += sx0_64;
                            e1 += sx1_64;
                            e2 += sx2_64;
                            z += tri.dz_dx;
                        }
                        er0 += sy0_64;
                        er1 += sy1_64;
                        er2 += sy2_64;
                        zr += tri.dz_dy;
                    }
                }

                if wrote && self.subtile_cov[st] == u64::MAX {
                    self.refresh_subtile_zmax(st);
                }
            }
        }
    }
}

/// 16-byte aligned stack tile buffer for grid modes (`AaMode::None` 16×16, `AaMode::Grid4x4` 32×32).
#[repr(C, align(16))]
pub struct TileStateGrid<const TILE_DIM: usize, const PIXELS: usize, const SUBTILES: usize> {
    pub z: [f32; PIXELS],
    pub vis: [u32; PIXELS],
    subtile_zmax: [f32; SUBTILES],
    subtile_cov: [u16; SUBTILES],
    tile_zmax: f32,
    covered_count: u16,
}

impl<const TILE_DIM: usize, const PIXELS: usize, const SUBTILES: usize>
    TileStateGrid<TILE_DIM, PIXELS, SUBTILES>
{
    #[inline]
    pub fn new() -> Self {
        Self {
            z: [f32::INFINITY; PIXELS],
            vis: [VIS_EMPTY; PIXELS],
            subtile_zmax: [f32::INFINITY; SUBTILES],
            subtile_cov: [0u16; SUBTILES],
            tile_zmax: f32::INFINITY,
            covered_count: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, sub_h: usize) {
        let used = sub_h * TILE_DIM;
        self.z[..used].fill(f32::INFINITY);
        self.vis[..used].fill(VIS_EMPTY);
        self.subtile_zmax.fill(f32::INFINITY);
        self.subtile_cov.fill(0);
        self.tile_zmax = f32::INFINITY;
        self.covered_count = 0;
    }

    #[inline(always)]
    fn refresh_subtile_zmax(&mut self, st: usize) {
        let blocks_x = TILE_DIM / 4;
        let sx0 = (st % blocks_x) * 4;
        let sy0 = (st / blocks_x) * 4;
        let was_inf = !self.subtile_zmax[st].is_finite();
        let mut vmax = F32x4::splat(f32::NEG_INFINITY);
        for dy in 0..4 {
            let row = (sy0 + dy) * TILE_DIM + sx0;
            let chunk: &[f32; 4] = self.z[row..row + 4].try_into().unwrap();
            vmax = vmax.max(F32x4::load_slice(chunk));
        }
        self.subtile_zmax[st] = vmax.horizontal_max();
        if was_inf && self.subtile_zmax[st].is_finite() {
            self.covered_count += 1;
        }
        if self.covered_count as usize == SUBTILES {
            let mut tmax = f32::NEG_INFINITY;
            for &sz in &self.subtile_zmax {
                if sz > tmax {
                    tmax = sz;
                }
            }
            self.tile_zmax = tmax;
        }
    }

    #[inline(always)]
    pub fn rasterize_tri(
        &mut self,
        tri: &TriSetup,
        tile_x0: i32,
        tile_y0: i32,
        tile_w: i32,
        tile_h: i32,
    ) {
        if tri.z_min > self.tile_zmax {
            return;
        }

        let min_x = tri.min_x as i32;
        let max_x = tri.max_x as i32;
        let min_y = tri.min_y as i32;
        let max_y = tri.max_y as i32;

        let x0 = min_x.max(tile_x0);
        let x1 = max_x.min(tile_x0 + tile_w - 1);
        if x0 > x1 {
            return;
        }
        let y0 = min_y.max(tile_y0);
        let y1 = max_y.min(tile_y0 + tile_h - 1);
        if y0 > y1 {
            return;
        }

        let blocks_x = TILE_DIM / 4;
        let vis_id = tri.vis_id;

        if tri.is_micro() {
            let step_x0 = tri.a0 * SP_I32;
            let step_y0 = tri.b0 * SP_I32;
            let step_x1 = tri.a1 * SP_I32;
            let step_y1 = tri.b1 * SP_I32;
            let step_x2 = tri.a2 * SP_I32;
            let step_y2 = tri.b2 * SP_I32;

            let du = x0 - min_x;
            let dv = y0 - min_y;
            let mut er0 = (tri.e0 as i32)
                .wrapping_add(step_x0.wrapping_mul(du))
                .wrapping_add(step_y0.wrapping_mul(dv))
                .wrapping_add((tri.a0 + tri.b0) * 32);
            let mut er1 = (tri.e1 as i32)
                .wrapping_add(step_x1.wrapping_mul(du))
                .wrapping_add(step_y1.wrapping_mul(dv))
                .wrapping_add((tri.a1 + tri.b1) * 32);
            let mut er2 = (tri.e2 as i32)
                .wrapping_add(step_x2.wrapping_mul(du))
                .wrapping_add(step_y2.wrapping_mul(dv))
                .wrapping_add((tri.a2 + tri.b2) * 32);
            let mut zr = tri.z_origin + tri.dz_dx * (du as f32) + tri.dz_dy * (dv as f32);

            for py in y0..=y1 {
                let ly = (py - tile_y0) as usize;
                let mut e0 = er0;
                let mut e1 = er1;
                let mut e2 = er2;
                let mut z = zr;
                for px in x0..=x1 {
                    let lx = (px - tile_x0) as usize;
                    let st = (ly >> 2) * blocks_x + (lx >> 2);
                    if tri.z_min <= self.subtile_zmax[st] && (e0 | e1 | e2) >= 0 {
                        let idx = ly * TILE_DIM + lx;
                        if depth_wins_scalar(z, self.z[idx], vis_id, self.vis[idx]) {
                            self.z[idx] = z;
                            self.vis[idx] = vis_id;
                            let lp = (ly & 3) * 4 + (lx & 3);
                            self.subtile_cov[st] |= 1u16 << lp;
                            if self.subtile_cov[st] == u16::MAX {
                                self.refresh_subtile_zmax(st);
                            }
                        }
                    }
                    e0 = e0.wrapping_add(step_x0);
                    e1 = e1.wrapping_add(step_x1);
                    e2 = e2.wrapping_add(step_x2);
                    z += tri.dz_dx;
                }
                er0 = er0.wrapping_add(step_y0);
                er1 = er1.wrapping_add(step_y1);
                er2 = er2.wrapping_add(step_y2);
                zr += tri.dz_dy;
            }
            return;
        }

        let bx_start = ((x0 - tile_x0) >> 2) as usize;
        let bx_end = ((x1 - tile_x0) >> 2) as usize;
        let by_start = ((y0 - tile_y0) >> 2) as usize;
        let by_end = ((y1 - tile_y0) >> 2) as usize;

        let a0_64 = tri.a0 as i64;
        let b0_64 = tri.b0 as i64;
        let a1_64 = tri.a1 as i64;
        let b1_64 = tri.b1 as i64;
        let a2_64 = tri.a2 as i64;
        let b2_64 = tri.b2 as i64;

        let step_x0 = tri.a0 * SP_I32;
        let step_y0 = tri.b0 * SP_I32;
        let step_x1 = tri.a1 * SP_I32;
        let step_y1 = tri.b1 * SP_I32;
        let step_x2 = tri.a2 * SP_I32;
        let step_y2 = tri.b2 * SP_I32;

        let e0_lane =
            I32x4::from_array([0, step_x0, step_x0.wrapping_mul(2), step_x0.wrapping_mul(3)]);
        let e1_lane =
            I32x4::from_array([0, step_x1, step_x1.wrapping_mul(2), step_x1.wrapping_mul(3)]);
        let e2_lane =
            I32x4::from_array([0, step_x2, step_x2.wrapping_mul(2), step_x2.wrapping_mul(3)]);
        let dz_lane = F32x4::from_array([0.0, tri.dz_dx, tri.dz_dx * 2.0, tri.dz_dx * 3.0]);

        for by in by_start..=by_end {
            let block_y0 = tile_y0 + (by as i32) * 4;
            let py0 = block_y0.max(y0);
            let py1 = (block_y0 + 3).min(y1);
            let sy_lo = (py0 - min_y) as i64 * SP + 32;
            let sy_hi = (py1 - min_y) as i64 * SP + 32;
            let bh_f = (py1 - py0) as f32;

            for bx in bx_start..=bx_end {
                let st = by * blocks_x + bx;
                let st_zmax = self.subtile_zmax[st];
                if tri.z_min > st_zmax {
                    continue;
                }

                let block_x0 = tile_x0 + (bx as i32) * 4;
                let px0 = block_x0.max(x0);
                let px1 = (block_x0 + 3).min(x1);
                let bw_f = (px1 - px0) as f32;

                let z_b0 = tri.z_origin
                    + tri.dz_dx * ((px0 - min_x) as f32)
                    + tri.dz_dy * ((py0 - min_y) as f32);
                let block_span =
                    (tri.dz_dx.abs() * (bw_f + 1.0) + tri.dz_dy.abs() * (bh_f + 1.0)) * 1e-4;
                let block_err = z_b0.abs() * 2e-5 + block_span + 1e-6;
                let block_z_min =
                    z_b0 + fmin(0.0, tri.dz_dx * bw_f) + fmin(0.0, tri.dz_dy * bh_f) - block_err;
                if block_z_min.is_finite() && fmax(tri.z_min, block_z_min) > st_zmax {
                    continue;
                }

                let sx_lo = (px0 - min_x) as i64 * SP + 32;
                let sx_hi = (px1 - min_x) as i64 * SP + 32;

                let e0_max = tri.e0
                    + a0_64 * (if a0_64 >= 0 { sx_hi } else { sx_lo })
                    + b0_64 * (if b0_64 >= 0 { sy_hi } else { sy_lo });
                if e0_max < 0 {
                    continue;
                }
                let e1_max = tri.e1
                    + a1_64 * (if a1_64 >= 0 { sx_hi } else { sx_lo })
                    + b1_64 * (if b1_64 >= 0 { sy_hi } else { sy_lo });
                if e1_max < 0 {
                    continue;
                }
                let e2_max = tri.e2
                    + a2_64 * (if a2_64 >= 0 { sx_hi } else { sx_lo })
                    + b2_64 * (if b2_64 >= 0 { sy_hi } else { sy_lo });
                if e2_max < 0 {
                    continue;
                }

                let e0_min = tri.e0
                    + a0_64 * (if a0_64 >= 0 { sx_lo } else { sx_hi })
                    + b0_64 * (if b0_64 >= 0 { sy_lo } else { sy_hi });
                let e1_min = tri.e1
                    + a1_64 * (if a1_64 >= 0 { sx_lo } else { sx_hi })
                    + b1_64 * (if b1_64 >= 0 { sy_lo } else { sy_hi });
                let e2_min = tri.e2
                    + a2_64 * (if a2_64 >= 0 { sx_lo } else { sx_hi })
                    + b2_64 * (if b2_64 >= 0 { sy_lo } else { sy_hi });

                let full_x = px0 == block_x0 && px1 == block_x0 + 3;
                let mut wrote = false;

                if e0_min >= 0 && e1_min >= 0 && e2_min >= 0 {
                    let mut zr = z_b0;
                    if full_x {
                        let lx_base = bx * 4;
                        for py in py0..=py1 {
                            let ly = (py - tile_y0) as usize;
                            let row = ly * TILE_DIM + lx_base;
                            let z4 = F32x4::splat(zr).add(dz_lane);
                            let z_arr: &mut [f32; 4] =
                                (&mut self.z[row..row + 4]).try_into().unwrap();
                            let v_arr: &mut [u32; 4] =
                                (&mut self.vis[row..row + 4]).try_into().unwrap();
                            let old_z = F32x4::load_slice(z_arr);
                            let pass = F32x4::depth_wins_u32(z4, old_z, vis_id, v_arr);
                            let bits = pass.movemask();
                            if bits != 0 {
                                pass.select_f32(z4, old_z).store_slice(z_arr);
                                pass.store_u32_splat(vis_id, v_arr);
                                self.subtile_cov[st] |= (bits as u16) << ((ly & 3) * 4);
                                wrote = true;
                            }
                            zr += tri.dz_dy;
                        }
                        if py0 == block_y0 && py1 == block_y0 + 3 {
                            self.subtile_cov[st] = u16::MAX;
                        }
                    } else {
                        for py in py0..=py1 {
                            let ly = (py - tile_y0) as usize;
                            let mut z = zr;
                            for px in px0..=px1 {
                                let lx = (px - tile_x0) as usize;
                                let idx = ly * TILE_DIM + lx;
                                if depth_wins_scalar(z, self.z[idx], vis_id, self.vis[idx]) {
                                    self.z[idx] = z;
                                    self.vis[idx] = vis_id;
                                    let lp = (ly & 3) * 4 + (lx & 3);
                                    self.subtile_cov[st] |= 1u16 << lp;
                                    wrote = true;
                                }
                                z += tri.dz_dx;
                            }
                            zr += tri.dz_dy;
                        }
                    }
                    if wrote && self.subtile_cov[st] == u16::MAX {
                        self.refresh_subtile_zmax(st);
                    }
                    continue;
                }

                let er0_64 = tri.e0 + a0_64 * sx_lo + b0_64 * sy_lo;
                let er1_64 = tri.e1 + a1_64 * sx_lo + b1_64 * sy_lo;
                let er2_64 = tri.e2 + a2_64 * sx_lo + b2_64 * sy_lo;

                let fits_i32 = full_x
                    && e0_min >= -2_000_000_000
                    && e0_max <= 2_000_000_000
                    && e1_min >= -2_000_000_000
                    && e1_max <= 2_000_000_000
                    && e2_min >= -2_000_000_000
                    && e2_max <= 2_000_000_000
                    && (step_x0 as i64).abs() * 3 < 500_000_000
                    && (step_x1 as i64).abs() * 3 < 500_000_000
                    && (step_x2 as i64).abs() * 3 < 500_000_000;

                if fits_i32 {
                    let lx_base = bx * 4;
                    let mut er0 = er0_64 as i32;
                    let mut er1 = er1_64 as i32;
                    let mut er2 = er2_64 as i32;
                    let mut zr = z_b0;
                    for py in py0..=py1 {
                        let ly = (py - tile_y0) as usize;
                        let m_in = I32x4::all_nonneg3(
                            I32x4::splat(er0).add(e0_lane),
                            I32x4::splat(er1).add(e1_lane),
                            I32x4::splat(er2).add(e2_lane),
                        );
                        if m_in.movemask() != 0 {
                            let row = ly * TILE_DIM + lx_base;
                            let z4 = F32x4::splat(zr).add(dz_lane);
                            let z_arr: &mut [f32; 4] =
                                (&mut self.z[row..row + 4]).try_into().unwrap();
                            let v_arr: &mut [u32; 4] =
                                (&mut self.vis[row..row + 4]).try_into().unwrap();
                            let old_z = F32x4::load_slice(z_arr);
                            let pass = m_in.bitand(F32x4::depth_wins_u32(z4, old_z, vis_id, v_arr));
                            let bits = pass.movemask();
                            if bits != 0 {
                                pass.select_f32(z4, old_z).store_slice(z_arr);
                                pass.store_u32_splat(vis_id, v_arr);
                                self.subtile_cov[st] |= (bits as u16) << ((ly & 3) * 4);
                                wrote = true;
                            }
                        }
                        er0 = er0.wrapping_add(step_y0);
                        er1 = er1.wrapping_add(step_y1);
                        er2 = er2.wrapping_add(step_y2);
                        zr += tri.dz_dy;
                    }
                } else {
                    let sx0_64 = a0_64 * SP;
                    let sy0_64 = b0_64 * SP;
                    let sx1_64 = a1_64 * SP;
                    let sy1_64 = b1_64 * SP;
                    let sx2_64 = a2_64 * SP;
                    let sy2_64 = b2_64 * SP;
                    let mut er0 = er0_64;
                    let mut er1 = er1_64;
                    let mut er2 = er2_64;
                    let mut zr = z_b0;
                    for py in py0..=py1 {
                        let ly = (py - tile_y0) as usize;
                        let mut e0 = er0;
                        let mut e1 = er1;
                        let mut e2 = er2;
                        let mut z = zr;
                        for px in px0..=px1 {
                            if (e0 | e1 | e2) >= 0 {
                                let lx = (px - tile_x0) as usize;
                                let idx = ly * TILE_DIM + lx;
                                if depth_wins_scalar(z, self.z[idx], vis_id, self.vis[idx]) {
                                    self.z[idx] = z;
                                    self.vis[idx] = vis_id;
                                    let lp = (ly & 3) * 4 + (lx & 3);
                                    self.subtile_cov[st] |= 1u16 << lp;
                                    wrote = true;
                                }
                            }
                            e0 += sx0_64;
                            e1 += sx1_64;
                            e2 += sx2_64;
                            z += tri.dz_dx;
                        }
                        er0 += sy0_64;
                        er1 += sy1_64;
                        er2 += sy2_64;
                        zr += tri.dz_dy;
                    }
                }

                if wrote && self.subtile_cov[st] == u16::MAX {
                    self.refresh_subtile_zmax(st);
                }
            }
        }
    }
}
