use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::camera::{CameraSpec, ResolvedCamera, ResolvedProjection};
use crate::font::{badge_size_px, draw_badge_in_band, FontWeight};
use crate::grid::{format_dim_mm, OrthoGrid};
use crate::math::{AxisPreset, Vec3};
use crate::mesh::Scene;
use crate::png_stream::StreamingPngEncoder;

const TILE_PIXELS_MAX: usize = 32 * 32; // 1024 samples -> 4 KB zbuf + 4 KB cbuf in L1 cache!
const TILE_COL_CHUNK: usize = 32; // Bounds per-chunk tile hit list memory even at 4096px SSAA 4x4.
const MAX_CHUNK_TILE_HITS: usize = 16_000_000;

/// 4x Rotated-Grid Supersampling (RGSS) subpixel offsets relative to pixel center (0.5, 0.5).
/// Sample positions are (1/8, 3/8), (3/8, 7/8), (5/8, 1/8), (7/8, 5/8) -> 4 distinct X and 4 distinct Y!
const RGSS4_OFFSETS: [(f32, f32); 4] = [
    (-0.375, -0.125),
    (-0.125, 0.375),
    (0.125, -0.375),
    (0.375, 0.125),
];

/// Anti-aliasing mode (all three fit inside the exact same 8 KB L1-cache stack tile buffer!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AaMode {
    /// 1 sample/pixel (no AA), 16x16 output tiles.
    None,
    /// 4x Rotated-Grid SSAA (default for `ssaa=True` or `ssaa=2`), 16x16 output tiles x 4 sample planes.
    Rgss4,
    /// 4x4 = 16-sample SSAA (`ssaa=4`), 8x8 output tiles x 4x4 subpixels = 32x32 subpixels.
    Grid4x4,
}

impl AaMode {
    pub fn from_level(level: u8) -> Result<Self, String> {
        match level {
            1 => Ok(Self::None),
            2 => Ok(Self::Rgss4),
            4 => Ok(Self::Grid4x4),
            other => Err(format!(
                "Unsupported ssaa level {other}. Expected False/True or 1, 2 (RGSS-4), or 4 (4x4 SSAA)."
            )),
        }
    }

    #[inline(always)]
    const fn tile_out(self) -> usize {
        match self {
            Self::None | Self::Rgss4 => 16,
            Self::Grid4x4 => 8,
        }
    }

    #[inline(always)]
    const fn coord_scale(self) -> usize {
        match self {
            Self::None | Self::Rgss4 => 1,
            Self::Grid4x4 => 4,
        }
    }

    #[inline(always)]
    const fn tile_sub(self) -> usize {
        self.tile_out() * self.coord_scale()
    }
}

#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub padding: f32,
    pub aa_mode: AaMode,
    pub color_by_part: bool,
    pub backface_culling: bool,
    pub show_grid: bool,
    pub cavity: bool,
    pub background: [u8; 3],
    pub base_color: [u8; 3],
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            padding: 0.15,
            aa_mode: AaMode::Rgss4,
            color_by_part: false,
            backface_culling: false,
            show_grid: false,
            cavity: true,
            background: [245, 247, 250],
            base_color: [148, 174, 206],
        }
    }
}

/// Distinct, high-contrast palette for multi-part inspection (e.g. joint checks).
const PART_PALETTE: &[[u8; 3]] = &[
    [116, 169, 224], // blue
    [232, 146, 98],  // terracotta
    [118, 194, 146], // sage green
    [196, 142, 214], // lavender
    [232, 198, 96],  // ochre
    [108, 196, 204], // teal
    [224, 122, 148], // rose
    [168, 184, 114], // olive
];

#[inline(always)]
const fn pack_rgb(rgb: [u8; 3]) -> u32 {
    (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16)
}

#[inline(always)]
fn safe_floor(x: f32) -> i32 {
    let c = x.clamp(-1.0e7, 1.0e7);
    let i = c as i32;
    i - ((c < i as f32) as i32)
}

#[inline(always)]
fn safe_ceil(x: f32) -> i32 {
    let c = x.clamp(-1.0e7, 1.0e7);
    let i = c as i32;
    i + ((c > i as f32) as i32)
}

#[inline(always)]
fn fmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn fmin3(a: f32, b: f32, c: f32) -> f32 {
    fmin(fmin(a, b), c)
}

#[inline(always)]
fn fmax3(a: f32, b: f32, c: f32) -> f32 {
    fmax(fmax(a, b), c)
}

/// Consistent signed 2x screen-space area used across all `prepare` branches and `TriSetup::build`.
/// Uses fast `f32` and promotes to exact `f64` whenever the triangle is small/thin.
#[inline(always)]
fn signed_area2(x0: f32, y0: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f64 {
    let fast = (y1 - y0) * (x2 - x0) - (x1 - x0) * (y2 - y0);
    if fast.is_finite() && fast.abs() > 1e-3 {
        fast as f64
    } else {
        let dx1 = x1 as f64 - x0 as f64;
        let dy1 = y1 as f64 - y0 as f64;
        let dx2 = x2 as f64 - x0 as f64;
        let dy2 = y2 as f64 - y0 as f64;
        dy1 * dx2 - dx1 * dy2
    }
}

/// Tight conservative sample-grid bounding box in subpixel coordinates `[0..rw) x [0..rh)`.
/// Drops micro-triangles strictly between sample locations before binning and shading.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sample_grid_bbox(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    rw: i32,
    rh: i32,
    aa_mode: AaMode,
) -> Option<(i32, i32, i32, i32)> {
    let xmin = fmin3(x0, x1, x2);
    let xmax = fmax3(x0, x1, x2);
    let ymin = fmin3(y0, y1, y2);
    let ymax = fmax3(y0, y1, y2);
    if !xmin.is_finite() || !xmax.is_finite() || !ymin.is_finite() || !ymax.is_finite() {
        return None;
    }
    let (lo_off, hi_off) = match aa_mode {
        AaMode::Rgss4 => (0.875_1f32, 0.124_9f32),
        AaMode::None | AaMode::Grid4x4 => (0.500_1f32, 0.499_9f32),
    };
    let min_x = safe_ceil(xmin - lo_off).max(0);
    let max_x = safe_floor(xmax - hi_off).min(rw - 1);
    if min_x > max_x {
        return None;
    }
    let min_y = safe_ceil(ymin - lo_off).max(0);
    let max_y = safe_floor(ymax - hi_off).min(rh - 1);
    if min_y > max_y {
        return None;
    }
    Some((min_x, max_x, min_y, max_y))
}

/// Watertight canonical-order `f64` half-plane test for directed edge `a -> b` of a
/// positively-oriented triangle (screen Y-down, `area > 0`).
///
/// For any two neighboring triangles sharing edge `(P, Q)` in opposite directions, both evaluate
/// the exact same sorted vertex pair `(lo, hi)` in `f64` -> bitwise opposite partitioning with
/// ZERO cracks and ZERO double-hits along all shared edges!
#[inline(always)]
fn canonical_edge_inside(ax: f64, ay: f64, bx: f64, by: f64, sx: f64, sy: f64) -> bool {
    let swapped = ay > by || (ay == by && ax > bx);
    let (lx, ly, hx, hy) = if swapped {
        (bx, by, ax, ay)
    } else {
        (ax, ay, bx, by)
    };
    let val = (hy - ly) * (sx - lx) - (hx - lx) * (sy - ly);
    if !swapped {
        if hy > ly {
            val >= 0.0
        } else {
            val > 0.0
        }
    } else if hy > ly {
        val < 0.0
    } else {
        val <= 0.0
    }
}

/// Compact pre-computed setup for a projected triangle.
/// Stores oriented vertex coordinates for exact shared-edge tie-breaking at scanline boundaries,
/// plus fast `f32` incremental coefficients for interior loops.
#[derive(Clone, Copy)]
struct TriSetup {
    a0: f32,
    b0: f32,
    e0_origin: f32,
    inv_a0: f32,
    a1: f32,
    b1: f32,
    e1_origin: f32,
    inv_a1: f32,
    a2: f32,
    b2: f32,
    e2_origin: f32,
    inv_a2: f32,
    dz_dx: f32,
    dz_dy: f32,
    z_origin: f32,
    vx: [f32; 3],
    vy: [f32; 3],
    edge_eps: [f32; 3],
    color: u32,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    is_small: bool,
}

impl TriSetup {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn build(
        x0: f32,
        y0: f32,
        z0: f32,
        mut x1: f32,
        mut y1: f32,
        mut z1: f32,
        mut x2: f32,
        mut y2: f32,
        mut z2: f32,
        color: u32,
        rw: i32,
        rh: i32,
        aa_mode: AaMode,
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

        let mut dx1 = x1 as f64 - x0 as f64;
        let mut dy1 = y1 as f64 - y0 as f64;
        let mut dx2 = x2 as f64 - x0 as f64;
        let mut dy2 = y2 as f64 - y0 as f64;

        let mut area = dy1 * dx2 - dx1 * dy2;
        if !area.is_finite() || area.abs() <= 1e-9 {
            return None;
        }
        if area < 0.0 {
            if backface_culling {
                return None;
            }
            std::mem::swap(&mut x1, &mut x2);
            std::mem::swap(&mut y1, &mut y2);
            std::mem::swap(&mut z1, &mut z2);
            std::mem::swap(&mut dx1, &mut dx2);
            std::mem::swap(&mut dy1, &mut dy2);
            area = -area;
        }

        let (min_x, max_x, min_y, max_y) =
            sample_grid_bbox(x0, y0, x1, y1, x2, y2, rw, rh, aa_mode)?;

        let x0d = x0 as f64;
        let y0d = y0 as f64;
        let x1d = x1 as f64;
        let y1d = y1 as f64;
        let x2d = x2 as f64;
        let y2d = y2 as f64;

        let a0d = y2d - y1d;
        let b0d = x1d - x2d;
        let a1d = y0d - y2d;
        let b1d = x2d - x0d;
        let a2d = y1d - y0d;
        let b2d = x0d - x1d;

        let dz1 = z1 as f64 - z0 as f64;
        let dz2 = z2 as f64 - z0 as f64;
        let inv_area = 1.0 / area;
        let dz_dx_d = (dz2 * dy1 - dz1 * dy2) * inv_area;
        let dz_dy_d = (dx2 * dz1 - dx1 * dz2) * inv_area;

        let ox = min_x as f64 + 0.5;
        let oy = min_y as f64 + 0.5;

        let e0_origin = (a0d * (ox - x1d) + b0d * (oy - y1d)) as f32;
        let e1_origin = (a1d * (ox - x2d) + b1d * (oy - y2d)) as f32;
        let e2_origin = (a2d * (ox - x0d) + b2d * (oy - y0d)) as f32;
        let z_origin = (z0 as f64 + dz_dx_d * (ox - x0d) + dz_dy_d * (oy - y0d)) as f32;

        let a0 = a0d as f32;
        let b0 = b0d as f32;
        let a1 = a1d as f32;
        let b1 = b1d as f32;
        let a2 = a2d as f32;
        let b2 = b2d as f32;
        let dz_dx = dz_dx_d as f32;
        let dz_dy = dz_dy_d as f32;

        if !e0_origin.is_finite()
            || !e1_origin.is_finite()
            || !e2_origin.is_finite()
            || !z_origin.is_finite()
            || !a0.is_finite()
            || !b0.is_finite()
            || !a1.is_finite()
            || !b1.is_finite()
            || !a2.is_finite()
            || !b2.is_finite()
            || !dz_dx.is_finite()
            || !dz_dy.is_finite()
        {
            return None;
        }

        let bbox_w = max_x - min_x;
        let bbox_h = max_y - min_y;
        let is_small = bbox_w <= 12 && bbox_h <= 12;

        let (inv_a0, inv_a1, inv_a2) = if is_small {
            (0.0, 0.0, 0.0)
        } else {
            let ia0 = if a0 != 0.0 { (1.0 / a0d) as f32 } else { 0.0 };
            let ia1 = if a1 != 0.0 { (1.0 / a1d) as f32 } else { 0.0 };
            let ia2 = if a2 != 0.0 { (1.0 / a2d) as f32 } else { 0.0 };
            if !ia0.is_finite() || !ia1.is_finite() || !ia2.is_finite() {
                return None;
            }
            (ia0, ia1, ia2)
        };

        // Guard band for Pineda fast path: only fall back to exact f64 canonical test when a sample
        // lands within ~1e-5 pixels of an edge.
        let edge_eps = [
            (a0.abs() + b0.abs()) * 1e-5 + 1e-7,
            (a1.abs() + b1.abs()) * 1e-5 + 1e-7,
            (a2.abs() + b2.abs()) * 1e-5 + 1e-7,
        ];

        Some(Self {
            a0,
            b0,
            e0_origin,
            inv_a0,
            a1,
            b1,
            e1_origin,
            inv_a1,
            a2,
            b2,
            e2_origin,
            inv_a2,
            dz_dx,
            dz_dy,
            z_origin,
            vx: [x0, x1, x2],
            vy: [y0, y1, y2],
            edge_eps,
            color,
            min_x,
            max_x,
            min_y,
            max_y,
            is_small,
        })
    }

    /// Exact canonical-order `f64` point-in-triangle test at sample `(px + 0.5 + dx_s, py + 0.5 + dy_s)`.
    #[inline(always)]
    fn point_inside_exact(&self, px: i32, py: i32, dx_s: f32, dy_s: f32) -> bool {
        let sx = px as f64 + 0.5 + dx_s as f64;
        let sy = py as f64 + 0.5 + dy_s as f64;
        let x0 = self.vx[0] as f64;
        let y0 = self.vy[0] as f64;
        let x1 = self.vx[1] as f64;
        let y1 = self.vy[1] as f64;
        let x2 = self.vx[2] as f64;
        let y2 = self.vy[2] as f64;
        canonical_edge_inside(x1, y1, x2, y2, sx, sy)
            && canonical_edge_inside(x2, y2, x0, y0, sx, sy)
            && canonical_edge_inside(x0, y0, x1, y1, sx, sy)
    }

    /// Compute conservative horizontal `[bx0, bx1]` span within subpixel band rows `[band_y0, band_y1]`.
    #[inline]
    fn band_x_span(&self, band_y0: i32, band_y1: i32, subpixel_margin: f32) -> Option<(i32, i32)> {
        let y0 = self.min_y.max(band_y0);
        let y1 = self.max_y.min(band_y1);
        if y0 > y1 {
            return None;
        }
        if self.is_small {
            return Some((self.min_x, self.max_x));
        }

        let dy0 = (y0 - self.min_y) as f32 - subpixel_margin;
        let dy1 = (y1 - self.min_y) as f32 + subpixel_margin;

        let mut lo = self.min_x;
        let mut hi = self.max_x;

        let edges = [
            (self.a0, self.b0, self.e0_origin, self.inv_a0),
            (self.a1, self.b1, self.e1_origin, self.inv_a1),
            (self.a2, self.b2, self.e2_origin, self.inv_a2),
        ];
        for (a, b, e0, inv_a) in edges {
            let extra = subpixel_margin * a.abs();
            let r_top = e0 + b * dy0 + extra;
            let r_bot = e0 + b * dy1 + extra;
            if a > 0.0 {
                let r_max = fmax(r_top, r_bot);
                lo = lo.max(self.min_x + safe_floor(-r_max * inv_a) - 1);
            } else if a < 0.0 {
                let r_max = fmax(r_top, r_bot);
                hi = hi.min(self.min_x + safe_ceil(-r_max * inv_a) + 1);
            } else if r_top < -1e-4 && r_bot < -1e-4 {
                return None;
            }
        }

        let lo_c = lo.max(self.min_x);
        let hi_c = hi.min(self.max_x);
        if lo_c <= hi_c {
            Some((lo_c, hi_c))
        } else {
            None
        }
    }

    /// Rasterize triangle into a tile slice at subpixel sample offset `(dx_s, dy_s)` relative to
    /// pixel center `(0.5, 0.5)`. Works identically for standard grid `(0.0, 0.0)` and RGSS-4 planes!
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rasterize_tile_shifted(
        &self,
        tile_x0: i32,
        tile_y0: i32,
        tile_w: i32,
        tile_h: i32,
        tile_stride: usize,
        dx_s: f32,
        dy_s: f32,
        tile_z: &mut [f32],
        tile_c: &mut [u32],
    ) {
        let tx1 = tile_x0 + tile_w - 1;
        let ty1 = tile_y0 + tile_h - 1;

        let y_start = self.min_y.max(tile_y0);
        let y_end = self.max_y.min(ty1);
        if y_start > y_end {
            return;
        }
        let x_clamp_lo = self.min_x.max(tile_x0);
        let x_clamp_hi = self.max_x.min(tx1);
        if x_clamp_lo > x_clamp_hi {
            return;
        }

        let e0_base = self.e0_origin + self.a0 * dx_s + self.b0 * dy_s;
        let e1_base = self.e1_origin + self.a1 * dx_s + self.b1 * dy_s;
        let e2_base = self.e2_origin + self.a2 * dx_s + self.b2 * dy_s;
        let z_base = self.z_origin + self.dz_dx * dx_s + self.dz_dy * dy_s;

        if self.is_small {
            self.rasterize_tile_pineda_shifted(
                tile_x0,
                tile_y0,
                tile_stride,
                x_clamp_lo,
                x_clamp_hi,
                y_start,
                y_end,
                dx_s,
                dy_s,
                e0_base,
                e1_base,
                e2_base,
                z_base,
                tile_z,
                tile_c,
            );
            return;
        }

        let dy_init = (y_start - self.min_y) as f32;
        let mut r0 = e0_base + self.b0 * dy_init;
        let mut r1 = e1_base + self.b1 * dy_init;
        let mut r2 = e2_base + self.b2 * dy_init;
        let mut z_row_origin = z_base + self.dz_dy * dy_init;

        let u_clamp_lo = x_clamp_lo - self.min_x;
        let u_clamp_hi = x_clamp_hi - self.min_x;

        let color = self.color;
        let dz_dx = self.dz_dx;
        let dz_dx2 = dz_dx * 2.0;
        let dz_dx3 = dz_dx * 3.0;
        let dz_dx4 = dz_dx * 4.0;

        for py in y_start..=y_end {
            let mut u0 = u_clamp_lo;
            let mut u1 = u_clamp_hi;

            // Compute fast conservative span candidate, then refine endpoints with exact canonical f64
            // edge checks so shared diagonals NEVER crack or double-cover regardless of local `min_x`.
            let mut skip_row = false;
            if self.a0 > 0.0 {
                u0 = u0.max(safe_floor(-r0 * self.inv_a0) - 1);
            } else if self.a0 < 0.0 {
                u1 = u1.min(safe_ceil(-r0 * self.inv_a0) + 1);
            } else if r0 < -self.edge_eps[0] {
                skip_row = true;
            }

            if !skip_row {
                if self.a1 > 0.0 {
                    u0 = u0.max(safe_floor(-r1 * self.inv_a1) - 1);
                } else if self.a1 < 0.0 {
                    u1 = u1.min(safe_ceil(-r1 * self.inv_a1) + 1);
                } else if r1 < -self.edge_eps[1] {
                    skip_row = true;
                }
            }

            if !skip_row {
                if self.a2 > 0.0 {
                    u0 = u0.max(safe_floor(-r2 * self.inv_a2) - 1);
                } else if self.a2 < 0.0 {
                    u1 = u1.min(safe_ceil(-r2 * self.inv_a2) + 1);
                } else if r2 < -self.edge_eps[2] {
                    skip_row = true;
                }
            }

            if !skip_row && u0 <= u1 {
                // Trim left/right candidate pixels against the exact canonical f64 edge partition.
                while u0 <= u1 && !self.point_inside_exact(self.min_x + u0, py, dx_s, dy_s) {
                    u0 += 1;
                }
                if u0 <= u1 {
                    while u1 > u0 && !self.point_inside_exact(self.min_x + u1, py, dx_s, dy_s) {
                        u1 -= 1;
                    }
                    // Also guard shallow edges where f32 inv_a drifted slightly inward.
                    while u0 > u_clamp_lo
                        && self.point_inside_exact(self.min_x + u0 - 1, py, dx_s, dy_s)
                    {
                        u0 -= 1;
                    }
                    while u1 < u_clamp_hi
                        && self.point_inside_exact(self.min_x + u1 + 1, py, dx_s, dy_s)
                    {
                        u1 += 1;
                    }

                    let ix0 = self.min_x + u0;
                    let ix1 = self.min_x + u1;
                    let ly = (py - tile_y0) as usize;
                    let lx0 = (ix0 - tile_x0) as usize;
                    let lx1 = (ix1 - tile_x0) as usize;
                    let row_off = ly * tile_stride;

                    let mut z = z_row_origin + (u0 as f32) * dz_dx;
                    let z_slice = &mut tile_z[row_off + lx0..=row_off + lx1];
                    let c_slice = &mut tile_c[row_off + lx0..=row_off + lx1];

                    let mut z_chunks = z_slice.chunks_exact_mut(4);
                    let mut c_chunks = c_slice.chunks_exact_mut(4);
                    for (zc, cc) in z_chunks.by_ref().zip(c_chunks.by_ref()) {
                        let z0 = z;
                        let z1 = z + dz_dx;
                        let z2 = z + dz_dx2;
                        let z3 = z + dz_dx3;
                        if z0 < zc[0] {
                            zc[0] = z0;
                            cc[0] = color;
                        }
                        if z1 < zc[1] {
                            zc[1] = z1;
                            cc[1] = color;
                        }
                        if z2 < zc[2] {
                            zc[2] = z2;
                            cc[2] = color;
                        }
                        if z3 < zc[3] {
                            zc[3] = z3;
                            cc[3] = color;
                        }
                        z += dz_dx4;
                    }
                    for (zb, cb) in z_chunks
                        .into_remainder()
                        .iter_mut()
                        .zip(c_chunks.into_remainder().iter_mut())
                    {
                        if z < *zb {
                            *zb = z;
                            *cb = color;
                        }
                        z += dz_dx;
                    }
                }
            }

            r0 += self.b0;
            r1 += self.b1;
            r2 += self.b2;
            z_row_origin += self.dz_dy;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rasterize_tile_pineda_shifted(
        &self,
        tile_x0: i32,
        tile_y0: i32,
        tile_stride: usize,
        x0: i32,
        x1: i32,
        y0: i32,
        y1: i32,
        dx_s: f32,
        dy_s: f32,
        e0_base: f32,
        e1_base: f32,
        e2_base: f32,
        z_base: f32,
        tile_z: &mut [f32],
        tile_c: &mut [u32],
    ) {
        let du = (x0 - self.min_x) as f32;
        let dv = (y0 - self.min_y) as f32;

        let mut e0_row = e0_base + self.a0 * du + self.b0 * dv;
        let mut e1_row = e1_base + self.a1 * du + self.b1 * dv;
        let mut e2_row = e2_base + self.a2 * du + self.b2 * dv;
        let mut z_row = z_base + self.dz_dx * du + self.dz_dy * dv;

        let lx0 = (x0 - tile_x0) as usize;
        let lx1 = (x1 - tile_x0) as usize;
        let color = self.color;
        let eps0 = self.edge_eps[0];
        let eps1 = self.edge_eps[1];
        let eps2 = self.edge_eps[2];

        for py in y0..=y1 {
            let mut e0 = e0_row;
            let mut e1 = e1_row;
            let mut e2 = e2_row;
            let mut z = z_row;
            let row_off = ((py - tile_y0) as usize) * tile_stride;
            let z_slice = &mut tile_z[row_off + lx0..=row_off + lx1];
            let c_slice = &mut tile_c[row_off + lx0..=row_off + lx1];

            for (dx_i, (zb, cb)) in z_slice.iter_mut().zip(c_slice.iter_mut()).enumerate() {
                if z < *zb {
                    let inside = if e0 > eps0 && e1 > eps1 && e2 > eps2 {
                        true
                    } else if e0 < -eps0 || e1 < -eps1 || e2 < -eps2 {
                        false
                    } else {
                        self.point_inside_exact(x0 + dx_i as i32, py, dx_s, dy_s)
                    };
                    if inside {
                        *zb = z;
                        *cb = color;
                    }
                }
                e0 += self.a0;
                e1 += self.a1;
                e2 += self.a2;
                z += self.dz_dx;
            }

            e0_row += self.b0;
            e1_row += self.b1;
            e2_row += self.b2;
            z_row += self.dz_dy;
        }
    }
}

/// Compact 32-bit triangle reference (top bit distinguishes clipped vs original triangle).
/// Cuts view binning and active storage by 4x compared to `(usize, bool)`.
#[derive(Clone, Copy)]
struct TriRef(u32);

impl TriRef {
    const CLIPPED_BIT: u32 = 0x8000_0000;
    const INDEX_MASK: u32 = 0x7FFF_FFFF;

    #[inline(always)]
    fn original(idx: usize) -> Result<Self, String> {
        if idx > Self::INDEX_MASK as usize {
            return Err("Triangle index exceeds 31-bit compact reference limit".to_string());
        }
        Ok(Self(idx as u32))
    }

    #[inline(always)]
    fn clipped(idx: usize) -> Result<Self, String> {
        if idx > Self::INDEX_MASK as usize {
            return Err("Clipped triangle index exceeds 31-bit compact reference limit".to_string());
        }
        Ok(Self((idx as u32) | Self::CLIPPED_BIT))
    }

    #[inline(always)]
    fn is_clipped(self) -> bool {
        (self.0 & Self::CLIPPED_BIT) != 0
    }

    #[inline(always)]
    fn index(self) -> usize {
        (self.0 & Self::INDEX_MASK) as usize
    }
}

/// Compact 8-byte band entry `(TriRef, u16)` (3x smaller than `(TriRef_16B, u16)`).
#[derive(Clone, Copy)]
struct BinEntry {
    tref: TriRef,
    band: u16,
}

#[derive(Clone, Copy)]
struct PerspParams {
    fx: f32,
    fy: f32,
    half_w: f32,
    half_h: f32,
    near: f32,
}

#[derive(Clone, Copy)]
struct ClippedTri {
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    color: u32,
}

struct BandScratch {
    tile_counts: Vec<u32>,
    tile_offsets: Vec<u32>,
    tile_tris: Vec<u32>,
    spans: Vec<(u32, u16, u16)>,
}

impl BandScratch {
    fn new(num_tiles_x: usize) -> Self {
        let cap = num_tiles_x.min(TILE_COL_CHUNK);
        Self {
            tile_counts: Vec::with_capacity(cap),
            tile_offsets: Vec::with_capacity(cap + 1),
            tile_tris: Vec::new(),
            spans: Vec::new(),
        }
    }
}

struct PreparedView {
    width: usize,
    height: usize,
    rw: usize,
    rh: usize,
    aa_mode: AaMode,
    tile_out: usize,
    coord_scale: usize,
    tile_sub: usize,
    num_bands: usize,
    num_tiles_x: usize,
    background: [u8; 3],
    bg_packed: u32,
    backface_culling: bool,
    color_by_part: bool,
    base_color: [u8; 3],
    proj_verts: Vec<[f32; 3]>,
    persp: Option<PerspParams>,
    clipped_tris: Vec<ClippedTri>,
    enter_offsets: Vec<usize>,
    enter_tris: Vec<TriRef>,
    part_ends: Vec<(usize, u32)>,
    grid: Option<OrthoGrid>,
}

/// Scale-invariant CAD shading: uses fast `f32` cross product on normal meshes and automatically
/// falls back to scale-normalized `f64` when raw `n_len_sq` underflows (1e-7) or overflows (1e11).
#[inline(always)]
fn shade_triangle(
    c0: Vec3,
    c1: Vec3,
    c2: Vec3,
    base: [u8; 3],
    is_perspective: bool,
) -> Option<u32> {
    let e1 = c1.sub(c0);
    let e2 = c2.sub(c0);
    let n_fast = e1.cross(e2);
    let n_len_sq_f = n_fast.length_sq();
    let normal = if n_len_sq_f > 1e-24 && n_len_sq_f.is_finite() {
        let inv_len = 1.0 / n_len_sq_f.sqrt();
        let flip = if is_perspective {
            n_fast.dot(c0) > 0.0
        } else {
            n_fast.z > 0.0
        };
        n_fast.scale(if flip { -inv_len } else { inv_len })
    } else {
        let e1x = c1.x as f64 - c0.x as f64;
        let e1y = c1.y as f64 - c0.y as f64;
        let e1z = c1.z as f64 - c0.z as f64;
        let e2x = c2.x as f64 - c0.x as f64;
        let e2y = c2.y as f64 - c0.y as f64;
        let e2z = c2.z as f64 - c0.z as f64;
        let max_e = e1x
            .abs()
            .max(e1y.abs())
            .max(e1z.abs())
            .max(e2x.abs())
            .max(e2y.abs())
            .max(e2z.abs());
        if !max_e.is_finite() || max_e == 0.0 {
            return None;
        }
        let inv_e = 1.0 / max_e;
        let s1x = e1x * inv_e;
        let s1y = e1y * inv_e;
        let s1z = e1z * inv_e;
        let s2x = e2x * inv_e;
        let s2y = e2y * inv_e;
        let s2z = e2z * inv_e;
        let nx = s1y * s2z - s1z * s2y;
        let ny = s1z * s2x - s1x * s2z;
        let nz = s1x * s2y - s1y * s2x;
        let n_len_sq = nx * nx + ny * ny + nz * nz;
        if !n_len_sq.is_finite() || n_len_sq <= 1e-24 {
            return None;
        }
        let inv_len = 1.0 / n_len_sq.sqrt();
        let flip = if is_perspective {
            nx * (c0.x as f64) + ny * (c0.y as f64) + nz * (c0.z as f64) > 0.0
        } else {
            nz > 0.0
        };
        let sign = if flip { -inv_len } else { inv_len };
        Vec3::new((nx * sign) as f32, (ny * sign) as f32, (nz * sign) as f32)
    };

    // Classic CAD light-from-top-left-front rig in camera space (+X right, +Y up, -Z toward camera):
    let key = Vec3::new(-0.460_977_2, 0.561_189_7, -0.686_455_3);
    let fill = Vec3::new(0.719_645_8, -0.249_877_0, -0.647_681_2);
    let diff_key = fmax(normal.dot(key), 0.0);
    let diff_fill = fmax(normal.dot(fill), 0.0);
    let hemi = 0.23 + 0.06 * (normal.y * 0.5 + 0.5);
    let diffuse = fmin(fmax(hemi + 0.62 * diff_key + 0.19 * diff_fill, 0.0), 1.0);

    // Camera-axis view direction ensures exact shading invariance under near-plane clipping
    // and triangle subdivision while producing clean directional CAD specular & rim highlights.
    let view_dir = Vec3::new(0.0, 0.0, -1.0);
    let half_vec = key.add(view_dir).normalize();
    let ndoth = fmax(normal.dot(half_vec), 0.0);
    let s2 = ndoth * ndoth;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let spec = s8 * s8;

    let ndotv = fmax(normal.dot(view_dir), 0.0);
    let omv = 1.0 - ndotv;
    let rim = (omv * omv * omv) * (0.35 + 0.65 * fmax(normal.y, 0.0));

    let highlight = (0.16 * spec + 0.055 * rim) * 255.0;
    let r = fmin(fmax(base[0] as f32 * diffuse + highlight, 0.0), 255.0);
    let g = fmin(fmax(base[1] as f32 * diffuse + highlight, 0.0), 255.0);
    let b = fmin(fmax(base[2] as f32 * diffuse + highlight, 0.0), 255.0);
    Some(pack_rgb([(r + 0.5) as u8, (g + 0.5) as u8, (b + 0.5) as u8]))
}

#[inline(always)]
fn part_color(part_index: u32, color_by_part: bool, base_color: [u8; 3]) -> [u8; 3] {
    if color_by_part {
        PART_PALETTE[(part_index as usize) % PART_PALETTE.len()]
    } else {
        base_color
    }
}

fn clip_near_plane(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    near: f32,
) -> (usize, [(Vec3, Vec3, Vec3); 2]) {
    let near_d = near as f64;
    let verts = [
        [v0.x as f64, v0.y as f64, v0.z as f64],
        [v1.x as f64, v1.y as f64, v1.z as f64],
        [v2.x as f64, v2.y as f64, v2.z as f64],
    ];
    let inside = [
        verts[0][2] >= near_d,
        verts[1][2] >= near_d,
        verts[2][2] >= near_d,
    ];
    let mut max_coord = near_d.abs();
    for v in &verts {
        max_coord = max_coord.max(v[0].abs()).max(v[1].abs()).max(v[2].abs());
    }
    let dup_eps = (max_coord * 1e-12).max(f64::MIN_POSITIVE);
    let dup_eps_sq = dup_eps * dup_eps;

    let mut poly = [[0.0f64; 3]; 4];
    let mut count = 0usize;

    let push_unique = |poly: &mut [[f64; 3]; 4], count: &mut usize, pt: [f64; 3]| {
        if *count > 0 {
            let prev = poly[*count - 1];
            let dx = pt[0] - prev[0];
            let dy = pt[1] - prev[1];
            let dz = pt[2] - prev[2];
            if dx * dx + dy * dy + dz * dz <= dup_eps_sq {
                return;
            }
        }
        if *count < 4 {
            poly[*count] = pt;
            *count += 1;
        }
    };

    for i in 0..3 {
        let j = (i + 1) % 3;
        let a = verts[i];
        let b = verts[j];
        let a_in = inside[i];
        let b_in = inside[j];

        if a_in {
            push_unique(&mut poly, &mut count, a);
        }
        if a_in != b_in {
            let (lo, hi) = if a[2] <= b[2] { (a, b) } else { (b, a) };
            let denom = hi[2] - lo[2];
            // Since a_in != b_in, hi[2] >= near_d > lo[2], so denom > 0 in f64.
            let t = if denom > 0.0 {
                ((near_d - lo[2]) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let inter = [
                lo[0] + (hi[0] - lo[0]) * t,
                lo[1] + (hi[1] - lo[1]) * t,
                near_d,
            ];
            push_unique(&mut poly, &mut count, inter);
        }
    }

    if count >= 2 {
        let first = poly[0];
        let last = poly[count - 1];
        let dx = first[0] - last[0];
        let dy = first[1] - last[1];
        let dz = first[2] - last[2];
        if dx * dx + dy * dy + dz * dz <= dup_eps_sq {
            count -= 1;
        }
    }

    let to_v3 = |p: [f64; 3]| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
    match count {
        3 => (
            1,
            [
                (to_v3(poly[0]), to_v3(poly[1]), to_v3(poly[2])),
                (Vec3::default(), Vec3::default(), Vec3::default()),
            ],
        ),
        4 => (
            2,
            [
                (to_v3(poly[0]), to_v3(poly[1]), to_v3(poly[2])),
                (to_v3(poly[0]), to_v3(poly[2]), to_v3(poly[3])),
            ],
        ),
        _ => (0, [(Vec3::default(), Vec3::default(), Vec3::default()); 2]),
    }
}

#[inline]
fn intra_view_threads(allow_parallel: bool, work_items: usize, min_per_thread: usize) -> usize {
    if !allow_parallel || work_items < min_per_thread * 2 {
        return 1;
    }
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let max_useful = (work_items / min_per_thread).max(1);
    avail.min(8).min(max_useful)
}

impl PreparedView {
    fn prepare(
        scene: &Scene,
        cam: &ResolvedCamera,
        opts: &RenderOptions,
        max_threads: usize,
        num_strips: usize,
    ) -> Result<Self, String> {
        let width = opts.width as usize;
        let height = opts.height as usize;
        let aa_mode = opts.aa_mode;
        let tile_out = aa_mode.tile_out();
        let coord_scale = aa_mode.coord_scale();
        let tile_sub = aa_mode.tile_sub();
        let rw = width * coord_scale;
        let rh = height * coord_scale;
        let num_bands = height.div_ceil(tile_out);
        let num_tiles_x = width.div_ceil(tile_out);
        let num_strips = num_strips.clamp(1, num_bands.max(1));
        let strip_bands = num_bands.div_ceil(num_strips);

        let basis = cam.basis;
        let [ox_w, oy_w, oz_w] = cam.origin;

        let half_w = rw as f32 * 0.5;
        let half_h = rh as f32 * 0.5;

        let v_len = scene.vertices.len();
        let mut proj_verts = vec![[0.0f32; 3]; v_len];
        let allow_parallel = max_threads > 1;
        let v_threads = intra_view_threads(allow_parallel, v_len, 32_768).min(max_threads.max(1));

        let persp = match cam.projection {
            ResolvedProjection::Orthographic { half_extent } => {
                let min_dim = (rw.min(rh)) as f64;
                let px_per_unit = min_dim / (2.0 * half_extent.max(1e-12));
                if !px_per_unit.is_finite() || px_per_unit <= 0.0 {
                    return Err("Orthographic projection scale overflowed".to_string());
                }
                let hw = rw as f64 * 0.5;
                let hh = rh as f64 * 0.5;

                let project_ortho_chunk = |src: &[[f32; 3]], dst: &mut [[f32; 3]]| match cam.axis_preset {
                    AxisPreset::Front => {
                        for (&[vx, vy, vz], out) in src.iter().zip(dst.iter_mut()) {
                            *out = [
                                (hw + (vx as f64 - ox_w) * px_per_unit) as f32,
                                (hh - (vz as f64 - oz_w) * px_per_unit) as f32,
                                ((vy as f64 - oy_w) * px_per_unit) as f32,
                            ];
                        }
                    }
                    AxisPreset::Right => {
                        for (&[vx, vy, vz], out) in src.iter().zip(dst.iter_mut()) {
                            *out = [
                                (hw + (vy as f64 - oy_w) * px_per_unit) as f32,
                                (hh - (vz as f64 - oz_w) * px_per_unit) as f32,
                                (-(vx as f64 - ox_w) * px_per_unit) as f32,
                            ];
                        }
                    }
                    AxisPreset::Top => {
                        for (&[vx, vy, vz], out) in src.iter().zip(dst.iter_mut()) {
                            *out = [
                                (hw + (vx as f64 - ox_w) * px_per_unit) as f32,
                                (hh - (vy as f64 - oy_w) * px_per_unit) as f32,
                                (-(vz as f64 - oz_w) * px_per_unit) as f32,
                            ];
                        }
                    }
                    AxisPreset::General => {
                        let rx = basis.right.x as f64 * px_per_unit;
                        let ry = basis.right.y as f64 * px_per_unit;
                        let rz = basis.right.z as f64 * px_per_unit;
                        let ux = -basis.up.x as f64 * px_per_unit;
                        let uy = -basis.up.y as f64 * px_per_unit;
                        let uz = -basis.up.z as f64 * px_per_unit;
                        let fx = basis.forward.x as f64 * px_per_unit;
                        let fy = basis.forward.y as f64 * px_per_unit;
                        let fz = basis.forward.z as f64 * px_per_unit;

                        for (&[vx, vy, vz], out) in src.iter().zip(dst.iter_mut()) {
                            let dx = vx as f64 - ox_w;
                            let dy = vy as f64 - oy_w;
                            let dz = vz as f64 - oz_w;
                            *out = [
                                (hw + dx * rx + dy * ry + dz * rz) as f32,
                                (hh + dx * ux + dy * uy + dz * uz) as f32,
                                (dx * fx + dy * fy + dz * fz) as f32,
                            ];
                        }
                    }
                };

                if v_threads <= 1 {
                    project_ortho_chunk(&scene.vertices, &mut proj_verts);
                } else {
                    let chunk = v_len.div_ceil(v_threads);
                    thread::scope(|s| {
                        for (src_c, dst_c) in scene
                            .vertices
                            .chunks(chunk)
                            .zip(proj_verts.chunks_mut(chunk))
                        {
                            s.spawn(move || project_ortho_chunk(src_c, dst_c));
                        }
                    });
                }
                None
            }
            ResolvedProjection::Perspective {
                tan_half_fov_y,
                near,
            } => {
                let fy_d = (rh as f64 * 0.5) / tan_half_fov_y;
                let fy = fy_d as f32;
                if !fy.is_finite() || fy <= 0.0 {
                    return Err("Perspective focal length overflowed f32".to_string());
                }
                let fx = fy;
                let rx = basis.right.x as f64;
                let ry = basis.right.y as f64;
                let rz = basis.right.z as f64;
                let ux = basis.up.x as f64;
                let uy = basis.up.y as f64;
                let uz = basis.up.z as f64;
                let fx_b = basis.forward.x as f64;
                let fy_b = basis.forward.y as f64;
                let fz_b = basis.forward.z as f64;

                let project_persp_chunk = |src: &[[f32; 3]], dst: &mut [[f32; 3]]| {
                    for (&[vx, vy, vz], out) in src.iter().zip(dst.iter_mut()) {
                        let dx = vx as f64 - ox_w;
                        let dy = vy as f64 - oy_w;
                        let dz = vz as f64 - oz_w;
                        *out = [
                            (dx * rx + dy * ry + dz * rz) as f32,
                            (dx * ux + dy * uy + dz * uz) as f32,
                            (dx * fx_b + dy * fy_b + dz * fz_b) as f32,
                        ];
                    }
                };

                if v_threads <= 1 {
                    project_persp_chunk(&scene.vertices, &mut proj_verts);
                } else {
                    let chunk = v_len.div_ceil(v_threads);
                    thread::scope(|s| {
                        for (src_c, dst_c) in scene
                            .vertices
                            .chunks(chunk)
                            .zip(proj_verts.chunks_mut(chunk))
                        {
                            s.spawn(move || project_persp_chunk(src_c, dst_c));
                        }
                    });
                }
                Some(PerspParams {
                    fx,
                    fy,
                    half_w,
                    half_h,
                    near,
                })
            }
        };

        let rw_i = rw as i32;
        let rh_i = rh as i32;
        let tile_sub_i = tile_sub as i32;
        let max_band = (num_bands - 1) as i32;
        let part_ends: Vec<(usize, u32)> = scene
            .parts
            .iter()
            .map(|p| (p.tri_end, p.part_index))
            .collect();

        let mut enter_counts = vec![0usize; num_bands];
        let mut clipped_tris: Vec<ClippedTri> = Vec::new();
        let enter_tris: Vec<TriRef>;

        let t_len = scene.indices.len();
        let t_threads = intra_view_threads(allow_parallel, t_len, 32_768).min(max_threads.max(1));

        let emit_strip_entries = |tref: TriRef,
                                  b0: usize,
                                  b1: usize,
                                  local_counts: &mut [usize],
                                  local_entries: &mut Vec<BinEntry>| {
            local_counts[b0] += 1;
            local_entries.push(BinEntry {
                tref,
                band: b0 as u16,
            });
            if num_strips > 1 {
                let s0 = b0 / strip_bands;
                let s1 = b1 / strip_bands;
                for s in (s0 + 1)..=s1 {
                    let sb = s * strip_bands;
                    if sb < num_bands {
                        local_counts[sb] += 1;
                        local_entries.push(BinEntry {
                            tref,
                            band: sb as u16,
                        });
                    }
                }
            }
        };

        match persp {
            None => {
                let bin_ortho_range = |start: usize, end: usize| -> Result<(Vec<usize>, Vec<BinEntry>), String> {
                    let mut local_counts = vec![0usize; num_bands];
                    let est_cap = if opts.backface_culling {
                        (end - start) / 2
                    } else {
                        end - start
                    };
                    let mut local_entries = Vec::with_capacity(est_cap.min(1_048_576));
                    for tri_idx in start..end {
                        let [i0, i1, i2] = scene.indices[tri_idx];
                        let p0 = proj_verts[i0 as usize];
                        let p1 = proj_verts[i1 as usize];
                        let p2 = proj_verts[i2 as usize];

                        let area = signed_area2(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]);
                        if !area.is_finite()
                            || area.abs() <= 1e-9
                            || (opts.backface_culling && area < 0.0)
                        {
                            continue;
                        }
                        let Some((_, _, min_y, max_y)) = sample_grid_bbox(
                            p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], rw_i, rh_i, aa_mode,
                        ) else {
                            continue;
                        };
                        let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                        let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                        emit_strip_entries(
                            TriRef::original(tri_idx)?,
                            b0,
                            b1,
                            &mut local_counts,
                            &mut local_entries,
                        );
                    }
                    Ok((local_counts, local_entries))
                };

                if t_threads <= 1 {
                    let (local_counts, local_entries) = bin_ortho_range(0, t_len)?;
                    enter_counts = local_counts;
                    let mut enter_offsets_tmp = Vec::with_capacity(num_bands + 1);
                    let mut total = 0usize;
                    enter_offsets_tmp.push(0);
                    for &c in &enter_counts {
                        total += c;
                        enter_offsets_tmp.push(total);
                    }
                    let mut tris = vec![TriRef(0); total];
                    let mut cursors = enter_offsets_tmp[..num_bands].to_vec();
                    for e in local_entries {
                        let cur = &mut cursors[e.band as usize];
                        tris[*cur] = e.tref;
                        *cur += 1;
                    }
                    enter_tris = tris;
                } else {
                    let chunk = t_len.div_ceil(t_threads);
                    let partials: Vec<Result<(Vec<usize>, Vec<BinEntry>), String>> = thread::scope(|s| {
                        let mut handles = Vec::with_capacity(t_threads);
                        let mut start = 0;
                        while start < t_len {
                            let end = (start + chunk).min(t_len);
                            handles.push(s.spawn(move || bin_ortho_range(start, end)));
                            start = end;
                        }
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join()
                                    .map_err(|_| "Ortho binning thread panicked".to_string())?
                            })
                            .collect()
                    });
                    let mut chunks_out = Vec::with_capacity(partials.len());
                    for p in partials {
                        let (lc, le) = p?;
                        for (dst, &src) in enter_counts.iter_mut().zip(lc.iter()) {
                            *dst += src;
                        }
                        chunks_out.push(le);
                    }
                    let mut total = 0usize;
                    let mut cursors = Vec::with_capacity(num_bands);
                    for &c in &enter_counts {
                        cursors.push(total);
                        total += c;
                    }
                    let mut tris = vec![TriRef(0); total];
                    for local_entries in chunks_out {
                        for e in local_entries {
                            let cur = &mut cursors[e.band as usize];
                            tris[*cur] = e.tref;
                            *cur += 1;
                        }
                    }
                    enter_tris = tris;
                }
            }
            Some(pp) => {
                let lookup_part_at = |tri_idx: usize, cached_pos: &mut usize| -> u32 {
                    if !opts.color_by_part || part_ends.is_empty() {
                        return 0;
                    }
                    if *cached_pos < part_ends.len() && tri_idx < part_ends[*cached_pos].0 {
                        return part_ends[*cached_pos].1;
                    }
                    let pos = part_ends.partition_point(|&(end, _)| end <= tri_idx);
                    *cached_pos = pos;
                    part_ends.get(pos).map_or(0, |&(_, p)| p)
                };

                let bin_persp_range = |start: usize, end: usize| -> Result<(Vec<usize>, Vec<BinEntry>, Vec<ClippedTri>), String> {
                    let mut local_counts = vec![0usize; num_bands];
                    let est_cap = if opts.backface_culling {
                        (end - start) / 2
                    } else {
                        end - start
                    };
                    let mut local_entries = Vec::with_capacity(est_cap.min(1_048_576));
                    let mut local_clipped: Vec<ClippedTri> = Vec::new();
                    let mut part_cursor = 0usize;

                    for tri_idx in start..end {
                        let [i0, i1, i2] = scene.indices[tri_idx];
                        let c0 = proj_verts[i0 as usize];
                        let c1 = proj_verts[i1 as usize];
                        let c2 = proj_verts[i2 as usize];

                        let in0 = c0[2] >= pp.near;
                        let in1 = c1[2] >= pp.near;
                        let in2 = c2[2] >= pp.near;
                        if !in0 && !in1 && !in2 {
                            continue;
                        }
                        if in0 && in1 && in2 {
                            let inv0 = 1.0 / c0[2];
                            let inv1 = 1.0 / c1[2];
                            let inv2 = 1.0 / c2[2];
                            let x0 = pp.half_w + c0[0] * pp.fx * inv0;
                            let y0 = pp.half_h - c0[1] * pp.fy * inv0;
                            let x1 = pp.half_w + c1[0] * pp.fx * inv1;
                            let y1 = pp.half_h - c1[1] * pp.fy * inv1;
                            let x2 = pp.half_w + c2[0] * pp.fx * inv2;
                            let y2 = pp.half_h - c2[1] * pp.fy * inv2;

                            let area = signed_area2(x0, y0, x1, y1, x2, y2);
                            if !area.is_finite()
                                || area.abs() <= 1e-9
                                || (opts.backface_culling && area < 0.0)
                            {
                                continue;
                            }
                            let Some((_, _, min_y, max_y)) =
                                sample_grid_bbox(x0, y0, x1, y1, x2, y2, rw_i, rh_i, aa_mode)
                            else {
                                continue;
                            };
                            let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                            let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                            emit_strip_entries(
                                TriRef::original(tri_idx)?,
                                b0,
                                b1,
                                &mut local_counts,
                                &mut local_entries,
                            );
                        } else {
                            let p_idx = lookup_part_at(tri_idx, &mut part_cursor);
                            let base = part_color(p_idx, opts.color_by_part, opts.base_color);
                            let v0 = Vec3::from_array(c0);
                            let v1 = Vec3::from_array(c1);
                            let v2 = Vec3::from_array(c2);
                            let Some(color) = shade_triangle(v0, v1, v2, base, true) else {
                                continue;
                            };
                            let (n_clipped, tris) = clip_near_plane(v0, v1, v2, pp.near);
                            for &(a, b, c) in tris.iter().take(n_clipped) {
                                let inv0 = 1.0 / a.z;
                                let inv1 = 1.0 / b.z;
                                let inv2 = 1.0 / c.z;
                                if !inv0.is_finite() || !inv1.is_finite() || !inv2.is_finite() {
                                    continue;
                                }
                                let p0 = [
                                    pp.half_w + a.x * pp.fx * inv0,
                                    pp.half_h - a.y * pp.fy * inv0,
                                    -inv0,
                                ];
                                let p1 = [
                                    pp.half_w + b.x * pp.fx * inv1,
                                    pp.half_h - b.y * pp.fy * inv1,
                                    -inv1,
                                ];
                                let p2 = [
                                    pp.half_w + c.x * pp.fx * inv2,
                                    pp.half_h - c.y * pp.fy * inv2,
                                    -inv2,
                                ];
                                let area = signed_area2(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]);
                                if !area.is_finite()
                                    || area.abs() <= 1e-9
                                    || (opts.backface_culling && area < 0.0)
                                {
                                    continue;
                                }
                                let Some((_, _, min_y, max_y)) = sample_grid_bbox(
                                    p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], rw_i, rh_i, aa_mode,
                                ) else {
                                    continue;
                                };
                                let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                                let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                                let ci = local_clipped.len();
                                local_clipped.push(ClippedTri {
                                    v0: p0,
                                    v1: p1,
                                    v2: p2,
                                    color,
                                });
                                emit_strip_entries(
                                    TriRef::clipped(ci)?,
                                    b0,
                                    b1,
                                    &mut local_counts,
                                    &mut local_entries,
                                );
                            }
                        }
                    }
                    Ok((local_counts, local_entries, local_clipped))
                };

                if t_threads <= 1 {
                    let (local_counts, local_entries, local_clipped) = bin_persp_range(0, t_len)?;
                    enter_counts = local_counts;
                    clipped_tris = local_clipped;
                    let mut total = 0usize;
                    let mut cursors = Vec::with_capacity(num_bands);
                    for &c in &enter_counts {
                        cursors.push(total);
                        total += c;
                    }
                    let mut tris = vec![TriRef(0); total];
                    for e in local_entries {
                        let cur = &mut cursors[e.band as usize];
                        tris[*cur] = e.tref;
                        *cur += 1;
                    }
                    enter_tris = tris;
                } else {
                    let chunk = t_len.div_ceil(t_threads);
                    let partials: Vec<Result<(Vec<usize>, Vec<BinEntry>, Vec<ClippedTri>), String>> =
                        thread::scope(|s| {
                            let mut handles = Vec::with_capacity(t_threads);
                            let mut start = 0;
                            while start < t_len {
                                let end = (start + chunk).min(t_len);
                                handles.push(s.spawn(move || bin_persp_range(start, end)));
                                start = end;
                            }
                            handles
                                .into_iter()
                                .map(|h| {
                                    h.join()
                                        .map_err(|_| "Persp binning thread panicked".to_string())?
                                })
                                .collect()
                        });
                    let mut chunks_out = Vec::with_capacity(partials.len());
                    for p in partials {
                        let (lc, le, lclip) = p?;
                        for (dst, &src) in enter_counts.iter_mut().zip(lc.iter()) {
                            *dst += src;
                        }
                        let clip_base = clipped_tris.len();
                        clipped_tris.extend(lclip);
                        chunks_out.push((le, clip_base));
                    }
                    let mut total = 0usize;
                    let mut cursors = Vec::with_capacity(num_bands);
                    for &c in &enter_counts {
                        cursors.push(total);
                        total += c;
                    }
                    let mut tris = vec![TriRef(0); total];
                    for (local_entries, clip_base) in chunks_out {
                        for e in local_entries {
                            let tref = if e.tref.is_clipped() {
                                TriRef::clipped(clip_base + e.tref.index())?
                            } else {
                                e.tref
                            };
                            let cur = &mut cursors[e.band as usize];
                            tris[*cur] = tref;
                            *cur += 1;
                        }
                    }
                    enter_tris = tris;
                }
            }
        }

        let mut enter_offsets = Vec::with_capacity(num_bands + 1);
        let mut total = 0usize;
        enter_offsets.push(0);
        for &c in &enter_counts {
            total += c;
            enter_offsets.push(total);
        }

        let grid = if opts.show_grid {
            OrthoGrid::try_build(cam, width, height)
        } else {
            None
        };

        Ok(Self {
            width,
            height,
            rw,
            rh,
            aa_mode,
            tile_out,
            coord_scale,
            tile_sub,
            num_bands,
            num_tiles_x,
            background: opts.background,
            bg_packed: pack_rgb(opts.background),
            backface_culling: opts.backface_culling,
            color_by_part: opts.color_by_part,
            base_color: opts.base_color,
            proj_verts,
            persp,
            clipped_tris,
            enter_offsets,
            enter_tris,
            part_ends,
            grid,
        })
    }

    #[inline(always)]
    fn lookup_part_cached(&self, tri_idx: usize, part_cursor: &mut usize) -> u32 {
        if !self.color_by_part || self.part_ends.is_empty() {
            return 0;
        }
        if self.part_ends.len() == 1 {
            return self.part_ends[0].1;
        }
        let pos = *part_cursor;
        if pos < self.part_ends.len() {
            let start = if pos == 0 { 0 } else { self.part_ends[pos - 1].0 };
            if tri_idx >= start && tri_idx < self.part_ends[pos].0 {
                return self.part_ends[pos].1;
            }
        }
        let new_pos = self.part_ends.partition_point(|&(end, _)| end <= tri_idx);
        *part_cursor = new_pos;
        self.part_ends
            .get(new_pos)
            .map_or(0, |&(_, part_idx)| part_idx)
    }

    fn build_setup(&self, scene: &Scene, tref: TriRef, part_cursor: &mut usize) -> Option<TriSetup> {
        let rw_i = self.rw as i32;
        let rh_i = self.rh as i32;
        if tref.is_clipped() {
            let ct = &self.clipped_tris[tref.index()];
            return TriSetup::build(
                ct.v0[0],
                ct.v0[1],
                ct.v0[2],
                ct.v1[0],
                ct.v1[1],
                ct.v1[2],
                ct.v2[0],
                ct.v2[1],
                ct.v2[2],
                ct.color,
                rw_i,
                rh_i,
                self.aa_mode,
                self.backface_culling,
            );
        }

        let tri_idx = tref.index();
        let [i0, i1, i2] = scene.indices[tri_idx];
        let base = part_color(
            self.lookup_part_cached(tri_idx, part_cursor),
            self.color_by_part,
            self.base_color,
        );
        match self.persp {
            None => {
                let p0 = self.proj_verts[i0 as usize];
                let p1 = self.proj_verts[i1 as usize];
                let p2 = self.proj_verts[i2 as usize];
                let c0 = Vec3::new(p0[0], -p0[1], p0[2]);
                let c1 = Vec3::new(p1[0], -p1[1], p1[2]);
                let c2 = Vec3::new(p2[0], -p2[1], p2[2]);
                let color = shade_triangle(c0, c1, c2, base, false)?;
                TriSetup::build(
                    p0[0],
                    p0[1],
                    p0[2],
                    p1[0],
                    p1[1],
                    p1[2],
                    p2[0],
                    p2[1],
                    p2[2],
                    color,
                    rw_i,
                    rh_i,
                    self.aa_mode,
                    self.backface_culling,
                )
            }
            Some(pp) => {
                let c0 = self.proj_verts[i0 as usize];
                let c1 = self.proj_verts[i1 as usize];
                let c2 = self.proj_verts[i2 as usize];
                let color = shade_triangle(
                    Vec3::from_array(c0),
                    Vec3::from_array(c1),
                    Vec3::from_array(c2),
                    base,
                    true,
                )?;
                let inv0 = 1.0 / c0[2];
                let inv1 = 1.0 / c1[2];
                let inv2 = 1.0 / c2[2];
                TriSetup::build(
                    pp.half_w + c0[0] * pp.fx * inv0,
                    pp.half_h - c0[1] * pp.fy * inv0,
                    -inv0,
                    pp.half_w + c1[0] * pp.fx * inv1,
                    pp.half_h - c1[1] * pp.fy * inv1,
                    -inv1,
                    pp.half_w + c2[0] * pp.fx * inv2,
                    pp.half_h - c2[1] * pp.fy * inv2,
                    -inv2,
                    color,
                    rw_i,
                    rh_i,
                    self.aa_mode,
                    self.backface_culling,
                )
            }
        }
    }

    fn advance_active(&self, scene: &Scene, band: usize, active: &mut Vec<TriSetup>) {
        let band_sub_y0 = (band * self.tile_sub) as i32;
        active.retain(|s| s.max_y >= band_sub_y0);

        let start = self.enter_offsets[band];
        let end = self.enter_offsets[band + 1];
        let mut part_cursor = 0usize;
        for &tref in &self.enter_tris[start..end] {
            if let Some(setup) = self.build_setup(scene, tref, &mut part_cursor) {
                active.push(setup);
            }
        }
    }

    #[inline(always)]
    fn persp_fy_out(&self) -> Option<f32> {
        self.persp.map(|pp| pp.fy / self.coord_scale as f32)
    }

    #[inline(always)]
    fn decode_depth(&self, z_raw: f32) -> f32 {
        if !z_raw.is_finite() {
            return f32::INFINITY;
        }
        if self.persp.is_some() {
            if z_raw < 0.0 {
                let lin = -1.0 / z_raw;
                if lin.is_finite() { lin } else { f32::INFINITY }
            } else {
                f32::INFINITY
            }
        } else {
            z_raw / self.coord_scale as f32
        }
    }

    /// Rasterize one tile `tx` from slice `tris_in_tile` into the given band output buffers.
    #[allow(clippy::too_many_arguments)]
    fn rasterize_single_tile(
        &self,
        tx: usize,
        out_y0: usize,
        out_h: usize,
        sub_y0: i32,
        sub_h: i32,
        active: &[TriSetup],
        tris_in_tile: &[u32],
        band_rgb: &mut [u8],
        band_z: &mut Option<&mut [f32]>,
        dst_stride_px: usize,
        dst_x_offset: usize,
        tile_z: &mut [f32; TILE_PIXELS_MAX],
        tile_c: &mut [u32; TILE_PIXELS_MAX],
    ) {
        let out_x0 = tx * self.tile_out;
        let out_w = (self.width - out_x0).min(self.tile_out);

        if tris_in_tile.is_empty() {
            if let Some(ref grid) = self.grid {
                grid.fill_rect_in_band(
                    band_rgb,
                    dst_stride_px,
                    dst_x_offset,
                    out_x0,
                    out_y0,
                    out_w,
                    out_h,
                    self.background,
                );
            } else {
                fill_rect_bg(
                    band_rgb,
                    dst_stride_px,
                    dst_x_offset + out_x0,
                    out_w,
                    out_h,
                    self.background,
                );
            }
            if let Some(ref mut bz) = band_z {
                fill_rect_z_inf(bz, dst_stride_px, dst_x_offset + out_x0, out_w, out_h);
            }
            return;
        }

        let sub_x0 = (out_x0 * self.coord_scale) as i32;
        let sub_w = (out_w * self.coord_scale) as i32;
        let tile_stride = self.tile_sub;
        let is_persp = self.persp.is_some();

        match self.aa_mode {
            AaMode::None => {
                let used = out_h * tile_stride;
                tile_z[..used].fill(f32::INFINITY);
                if let Some(ref grid) = self.grid {
                    for ly in 0..out_h {
                        let gy = out_y0 + ly;
                        let r = ly * tile_stride;
                        for lx in 0..out_w {
                            tile_c[r + lx] =
                                pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background));
                        }
                    }
                } else {
                    tile_c[..used].fill(self.bg_packed);
                }

                for &ai in tris_in_tile {
                    active[ai as usize].rasterize_tile_shifted(
                        sub_x0,
                        sub_y0,
                        sub_w,
                        sub_h,
                        tile_stride,
                        0.0,
                        0.0,
                        &mut tile_z[..used],
                        &mut tile_c[..used],
                    );
                }

                for ly in 0..out_h {
                    let sy = ly * tile_stride;
                    let dst_px_row = ly * dst_stride_px + dst_x_offset + out_x0;
                    let dst_row_off = dst_px_row * 3;
                    for lx in 0..out_w {
                        let c = tile_c[sy + lx];
                        let di = dst_row_off + lx * 3;
                        band_rgb[di] = (c & 0xFF) as u8;
                        band_rgb[di + 1] = ((c >> 8) & 0xFF) as u8;
                        band_rgb[di + 2] = ((c >> 16) & 0xFF) as u8;
                        if let Some(ref mut bz) = band_z {
                            bz[dst_px_row + lx] = self.decode_depth(tile_z[sy + lx]);
                        }
                    }
                }
            }

            AaMode::Rgss4 => {
                const PLANE: usize = 16 * 16;
                let used_plane = out_h * 16;
                for s in 0..4 {
                    let base = s * PLANE;
                    tile_z[base..base + used_plane].fill(f32::INFINITY);
                }
                if let Some(ref grid) = self.grid {
                    for ly in 0..out_h {
                        let gy = out_y0 + ly;
                        let r = ly * 16;
                        for lx in 0..out_w {
                            let c = pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background));
                            tile_c[r + lx] = c;
                            tile_c[PLANE + r + lx] = c;
                            tile_c[2 * PLANE + r + lx] = c;
                            tile_c[3 * PLANE + r + lx] = c;
                        }
                    }
                } else {
                    for s in 0..4 {
                        let base = s * PLANE;
                        tile_c[base..base + used_plane].fill(self.bg_packed);
                    }
                }

                // Single-pass over `tris_in_tile` keeps each `TriSetup` in registers/L1 across all 4 RGSS planes!
                for &ai in tris_in_tile {
                    let tri = &active[ai as usize];
                    for (s, &(dx_s, dy_s)) in RGSS4_OFFSETS.iter().enumerate() {
                        let base = s * PLANE;
                        tri.rasterize_tile_shifted(
                            sub_x0,
                            sub_y0,
                            sub_w,
                            sub_h,
                            16,
                            dx_s,
                            dy_s,
                            &mut tile_z[base..base + used_plane],
                            &mut tile_c[base..base + used_plane],
                        );
                    }
                }

                for ly in 0..out_h {
                    let sy = ly * 16;
                    let dst_px_row = ly * dst_stride_px + dst_x_offset + out_x0;
                    let dst_row_off = dst_px_row * 3;
                    for lx in 0..out_w {
                        let idx = sy + lx;
                        let c0 = tile_c[idx];
                        let c1 = tile_c[PLANE + idx];
                        let c2 = tile_c[2 * PLANE + idx];
                        let c3 = tile_c[3 * PLANE + idx];

                        let di = dst_row_off + lx * 3;
                        if c0 == c1 && c0 == c2 && c0 == c3 {
                            band_rgb[di] = (c0 & 0xFF) as u8;
                            band_rgb[di + 1] = ((c0 >> 8) & 0xFF) as u8;
                            band_rgb[di + 2] = ((c0 >> 16) & 0xFF) as u8;
                        } else {
                            band_rgb[di] = (((c0 & 0xFF)
                                + (c1 & 0xFF)
                                + (c2 & 0xFF)
                                + (c3 & 0xFF)
                                + 2)
                                >> 2) as u8;
                            band_rgb[di + 1] = ((((c0 >> 8) & 0xFF)
                                + ((c1 >> 8) & 0xFF)
                                + ((c2 >> 8) & 0xFF)
                                + ((c3 >> 8) & 0xFF)
                                + 2)
                                >> 2) as u8;
                            band_rgb[di + 2] = ((((c0 >> 16) & 0xFF)
                                + ((c1 >> 16) & 0xFF)
                                + ((c2 >> 16) & 0xFF)
                                + ((c3 >> 16) & 0xFF)
                                + 2)
                                >> 2) as u8;
                        }
                        if let Some(ref mut bz) = band_z {
                            // Only emit finite cavity depth for fully covered, depth-coherent pixels
                            // so silhouettes never tint background-blended pixels or invent phantom Z.
                            let z0 = self.decode_depth(tile_z[idx]);
                            let z1 = self.decode_depth(tile_z[PLANE + idx]);
                            let z2 = self.decode_depth(tile_z[2 * PLANE + idx]);
                            let z3 = self.decode_depth(tile_z[3 * PLANE + idx]);
                            if z0.is_finite()
                                && z1.is_finite()
                                && z2.is_finite()
                                && z3.is_finite()
                            {
                                let z_min = fmin(fmin(z0, z1), fmin(z2, z3));
                                let z_max = fmax(fmax(z0, z1), fmax(z2, z3));
                                let z_avg = 0.25 * (z0 + z1 + z2 + z3);
                                let coherent = if is_persp {
                                    (z_max - z_min) <= z_min * 0.15
                                } else {
                                    (z_max - z_min) <= 4.0
                                };
                                bz[dst_px_row + lx] = if coherent { z_avg } else { f32::INFINITY };
                            } else {
                                bz[dst_px_row + lx] = f32::INFINITY;
                            }
                        }
                    }
                }
            }

            AaMode::Grid4x4 => {
                let used = (sub_h as usize) * tile_stride;
                tile_z[..used].fill(f32::INFINITY);
                if let Some(ref grid) = self.grid {
                    for ly in 0..out_h {
                        let gy = out_y0 + ly;
                        for lx in 0..out_w {
                            let c = pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background));
                            let sy_base = ly * 4;
                            let sx_base = lx * 4;
                            for dy in 0..4 {
                                let row = (sy_base + dy) * tile_stride + sx_base;
                                tile_c[row] = c;
                                tile_c[row + 1] = c;
                                tile_c[row + 2] = c;
                                tile_c[row + 3] = c;
                            }
                        }
                    }
                } else {
                    tile_c[..used].fill(self.bg_packed);
                }

                for &ai in tris_in_tile {
                    active[ai as usize].rasterize_tile_shifted(
                        sub_x0,
                        sub_y0,
                        sub_w,
                        sub_h,
                        tile_stride,
                        0.0,
                        0.0,
                        &mut tile_z[..used],
                        &mut tile_c[..used],
                    );
                }

                for ly in 0..out_h {
                    let sy_base = ly * 4;
                    let dst_px_row = ly * dst_stride_px + dst_x_offset + out_x0;
                    let dst_row_off = dst_px_row * 3;
                    for lx in 0..out_w {
                        let sx_base = lx * 4;
                        let first = tile_c[sy_base * tile_stride + sx_base];
                        let mut uniform = true;
                        let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                        let mut z_sum = 0.0f32;
                        let mut z_min = f32::INFINITY;
                        let mut z_max = f32::NEG_INFINITY;
                        let mut z_cnt = 0u32;
                        let need_z = band_z.is_some();
                        for dy in 0..4 {
                            let row = (sy_base + dy) * tile_stride + sx_base;
                            for dx in 0..4 {
                                let c = tile_c[row + dx];
                                if c != first {
                                    uniform = false;
                                }
                                sr += c & 0xFF;
                                sg += (c >> 8) & 0xFF;
                                sb += (c >> 16) & 0xFF;
                                if need_z {
                                    let zd = self.decode_depth(tile_z[row + dx]);
                                    if zd.is_finite() {
                                        z_sum += zd;
                                        z_min = fmin(z_min, zd);
                                        z_max = fmax(z_max, zd);
                                        z_cnt += 1;
                                    }
                                }
                            }
                        }
                        let di = dst_row_off + lx * 3;
                        if uniform {
                            band_rgb[di] = (first & 0xFF) as u8;
                            band_rgb[di + 1] = ((first >> 8) & 0xFF) as u8;
                            band_rgb[di + 2] = ((first >> 16) & 0xFF) as u8;
                        } else {
                            band_rgb[di] = ((sr + 8) >> 4) as u8;
                            band_rgb[di + 1] = ((sg + 8) >> 4) as u8;
                            band_rgb[di + 2] = ((sb + 8) >> 4) as u8;
                        }
                        if let Some(ref mut bz) = band_z {
                            if z_cnt == 16 {
                                let coherent = if is_persp {
                                    (z_max - z_min) <= z_min * 0.15
                                } else {
                                    (z_max - z_min) <= 4.0
                                };
                                bz[dst_px_row + lx] = if coherent {
                                    z_sum * (1.0 / 16.0)
                                } else {
                                    f32::INFINITY
                                };
                            } else {
                                bz[dst_px_row + lx] = f32::INFINITY;
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_active_band(
        &self,
        band: usize,
        active: &[TriSetup],
        band_rgb: &mut [u8],
        mut band_z: Option<&mut [f32]>,
        dst_stride_px: usize,
        dst_x_offset: usize,
        scratch: &mut BandScratch,
    ) -> (usize, bool) {
        let out_y0 = band * self.tile_out;
        let out_h = (self.height - out_y0).min(self.tile_out);

        if active.is_empty() {
            if let Some(ref grid) = self.grid {
                grid.fill_rect_in_band(
                    band_rgb,
                    dst_stride_px,
                    dst_x_offset,
                    0,
                    out_y0,
                    self.width,
                    out_h,
                    self.background,
                );
            } else {
                fill_rect_bg(
                    band_rgb,
                    dst_stride_px,
                    dst_x_offset,
                    self.width,
                    out_h,
                    self.background,
                );
            }
            if let Some(ref mut bz) = band_z {
                fill_rect_z_inf(bz, dst_stride_px, dst_x_offset, self.width, out_h);
            }
            return (out_h, true);
        }

        let sub_y0 = (out_y0 * self.coord_scale) as i32;
        let sub_h = (out_h * self.coord_scale) as i32;
        let sub_y1 = sub_y0 + sub_h - 1;
        let tile_sub_i = self.tile_sub as i32;
        let max_tx = (self.num_tiles_x - 1) as i32;
        let subpixel_margin = if self.aa_mode == AaMode::Rgss4 { 0.5 } else { 0.0 };

        scratch.spans.clear();
        for (ai, s) in active.iter().enumerate() {
            if let Some((bx0, bx1)) = s.band_x_span(sub_y0, sub_y1, subpixel_margin) {
                let tx0 = (bx0 / tile_sub_i).clamp(0, max_tx) as u16;
                let tx1 = (bx1 / tile_sub_i).clamp(0, max_tx) as u16;
                scratch.spans.push((ai as u32, tx0, tx1));
            }
        }

        if scratch.spans.is_empty() {
            if let Some(ref grid) = self.grid {
                grid.fill_rect_in_band(
                    band_rgb,
                    dst_stride_px,
                    dst_x_offset,
                    0,
                    out_y0,
                    self.width,
                    out_h,
                    self.background,
                );
            } else {
                fill_rect_bg(
                    band_rgb,
                    dst_stride_px,
                    dst_x_offset,
                    self.width,
                    out_h,
                    self.background,
                );
            }
            if let Some(ref mut bz) = band_z {
                fill_rect_z_inf(bz, dst_stride_px, dst_x_offset, self.width, out_h);
            }
            return (out_h, true);
        }

        // Bounded-memory chunked path: processes at most `TILE_COL_CHUNK` tiles at a time so
        // even 300K wide overlapping triangles at 4096px never blow up `tile_tris`.
        let spans_owned_len = scratch.spans.len();
        let mut tile_z = [f32::INFINITY; TILE_PIXELS_MAX];
        let mut tile_c = [self.bg_packed; TILE_PIXELS_MAX];

        let mut tx_base = 0usize;
        while tx_base < self.num_tiles_x {
            let tx_end = (tx_base + TILE_COL_CHUNK).min(self.num_tiles_x);
            let chunk_tiles = tx_end - tx_base;
            let lo_u16 = tx_base as u16;
            let hi_u16 = (tx_end - 1) as u16;

            scratch.tile_counts.clear();
            scratch.tile_counts.resize(chunk_tiles, 0);
            for i in 0..spans_owned_len {
                let (_, tx0, tx1) = scratch.spans[i];
                if tx1 < lo_u16 || tx0 > hi_u16 {
                    continue;
                }
                let c0 = (tx0.max(lo_u16) - lo_u16) as usize;
                let c1 = (tx1.min(hi_u16) - lo_u16) as usize;
                for c in &mut scratch.tile_counts[c0..=c1] {
                    *c += 1;
                }
            }

            scratch.tile_offsets.clear();
            scratch.tile_offsets.reserve(chunk_tiles + 1);
            let mut total_hits: usize = 0;
            let mut overflowed = false;
            scratch.tile_offsets.push(0);
            for &c in &scratch.tile_counts {
                match total_hits.checked_add(c as usize) {
                    Some(next) if next <= MAX_CHUNK_TILE_HITS && next <= u32::MAX as usize => {
                        total_hits = next;
                        scratch.tile_offsets.push(total_hits as u32);
                    }
                    _ => {
                        overflowed = true;
                        break;
                    }
                }
            }

            if overflowed {
                for tx in tx_base..tx_end {
                    let tx_u16 = tx as u16;
                    scratch.tile_tris.clear();
                    for i in 0..spans_owned_len {
                        let (ai, tx0, tx1) = scratch.spans[i];
                        if tx_u16 >= tx0 && tx_u16 <= tx1 {
                            scratch.tile_tris.push(ai);
                        }
                    }
                    self.rasterize_single_tile(
                        tx,
                        out_y0,
                        out_h,
                        sub_y0,
                        sub_h,
                        active,
                        &scratch.tile_tris,
                        band_rgb,
                        &mut band_z,
                        dst_stride_px,
                        dst_x_offset,
                        &mut tile_z,
                        &mut tile_c,
                    );
                }
            } else {
                scratch.tile_tris.clear();
                scratch.tile_tris.resize(total_hits, 0);
                scratch
                    .tile_counts
                    .copy_from_slice(&scratch.tile_offsets[..chunk_tiles]);

                for i in 0..spans_owned_len {
                    let (ai, tx0, tx1) = scratch.spans[i];
                    if tx1 < lo_u16 || tx0 > hi_u16 {
                        continue;
                    }
                    let c0 = (tx0.max(lo_u16) - lo_u16) as usize;
                    let c1 = (tx1.min(hi_u16) - lo_u16) as usize;
                    for c in c0..=c1 {
                        let cur = &mut scratch.tile_counts[c];
                        scratch.tile_tris[*cur as usize] = ai;
                        *cur += 1;
                    }
                }

                for c in 0..chunk_tiles {
                    let tx = tx_base + c;
                    let t_start = scratch.tile_offsets[c] as usize;
                    let t_end = scratch.tile_offsets[c + 1] as usize;
                    self.rasterize_single_tile(
                        tx,
                        out_y0,
                        out_h,
                        sub_y0,
                        sub_h,
                        active,
                        &scratch.tile_tris[t_start..t_end],
                        band_rgb,
                        &mut band_z,
                        dst_stride_px,
                        dst_x_offset,
                        &mut tile_z,
                        &mut tile_c,
                    );
                }
            }

            tx_base = tx_end;
        }

        (out_h, false)
    }

    /// Rasterize all bands of this prepared view across `num_strips` horizontal strips in ONE
    /// single `thread::scope` (zero per-band thread spawns!), then apply CAD cavity and grid labels.
    fn render_to_rgb_strips(
        &self,
        scene: &Scene,
        cavity: bool,
        num_strips: usize,
        reserve_bottom_px: usize,
    ) -> Vec<(usize, usize, Vec<u8>)> {
        let num_strips = num_strips.clamp(1, self.num_bands.max(1));
        let strip_bands = self.num_bands.div_ceil(num_strips);

        // 1. Parallel strip rasterization (1 thread per horizontal strip, 0 per-band spawns).
        let strips: Vec<(usize, usize, Vec<u8>, Option<Vec<f32>>)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_strips);
            for strip_idx in 0..num_strips {
                let b_start = strip_idx * strip_bands;
                if b_start >= self.num_bands {
                    break;
                }
                let b_end = (b_start + strip_bands).min(self.num_bands);
                handles.push(s.spawn(move || {
                    let y_start = b_start * self.tile_out;
                    let y_end = (b_end * self.tile_out).min(self.height);
                    let strip_h = y_end - y_start;
                    let mut strip_rgb = vec![0u8; self.width * strip_h * 3];
                    let mut strip_z = if cavity {
                        Some(vec![f32::INFINITY; self.width * strip_h])
                    } else {
                        None
                    };
                    let mut active: Vec<TriSetup> = Vec::new();
                    let mut scratch = BandScratch::new(self.num_tiles_x);

                    for band in b_start..b_end {
                        self.advance_active(scene, band, &mut active);
                        let local_y = band * self.tile_out - y_start;
                        let out_h = (self.height - band * self.tile_out).min(self.tile_out);
                        let rgb_off = local_y * self.width * 3;
                        let rgb_slice = &mut strip_rgb[rgb_off..rgb_off + out_h * self.width * 3];
                        let z_slice = strip_z.as_mut().map(|z| {
                            let z_off = local_y * self.width;
                            &mut z[z_off..z_off + out_h * self.width]
                        });
                        self.rasterize_active_band(
                            band,
                            &active,
                            rgb_slice,
                            z_slice,
                            self.width,
                            0,
                            &mut scratch,
                        );
                    }
                    (y_start, strip_h, strip_rgb, strip_z)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("strip rasterizer worker panicked"))
                .collect()
        });

        // 2. Parallel CAD cavity pass reading neighboring strips' Z slices directly (exact match!).
        if cavity {
            let mut rgbs: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(strips.len());
            let mut zs: Vec<(Vec<f32>, usize)> = Vec::with_capacity(strips.len());
            for (y0, sh, rgb, sz) in strips {
                rgbs.push((y0, sh, rgb));
                zs.push((sz.unwrap_or_default(), sh));
            }
            let persp_fy = self.persp_fy_out();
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
                    let width = self.width;
                    let grid_ref = &self.grid;
                    s.spawn(move || {
                        apply_cad_cavity_band(
                            rgb, width, 0, width, prev_z, cur_z, cur_h, next_z, persp_fy,
                        );
                        if let Some(ref grid) = grid_ref {
                            grid.draw_labels_in_band(
                                rgb,
                                width,
                                0,
                                cur_y0,
                                cur_h,
                                reserve_bottom_px,
                            );
                        }
                    });
                }
            });
            return rgbs;
        }

        // Draw grid labels when cavity is off.
        let mut rgbs: Vec<(usize, usize, Vec<u8>)> = strips
            .into_iter()
            .map(|(y0, sh, rgb, _)| (y0, sh, rgb))
            .collect();
        if let Some(ref grid) = self.grid {
            for (y0, sh, rgb) in &mut rgbs {
                grid.draw_labels_in_band(rgb, self.width, 0, *y0, *sh, reserve_bottom_px);
            }
        }
        rgbs
    }
}

#[inline]
fn fill_rect_bg(
    band_rgb: &mut [u8],
    stride_px: usize,
    x0: usize,
    w: usize,
    h: usize,
    bg: [u8; 3],
) {
    for ly in 0..h {
        let start = (ly * stride_px + x0) * 3;
        let row = &mut band_rgb[start..start + w * 3];
        for px in row.chunks_exact_mut(3) {
            px[0] = bg[0];
            px[1] = bg[1];
            px[2] = bg[2];
        }
    }
}

#[inline]
fn fill_rect_z_inf(
    band_z: &mut [f32],
    stride_px: usize,
    x0: usize,
    w: usize,
    h: usize,
) {
    for ly in 0..h {
        let start = ly * stride_px + x0;
        band_z[start..start + w].fill(f32::INFINITY);
    }
}

/// Screen-space CAD Cavity + soft contact AO over a 3-band streaming depth ring.
///
/// - For orthographic views, evaluates opposite-pair second-order depth curvature in pixel depth units.
/// - For perspective views, evaluates curvature in inverse depth `q = 1 / Z` where flat tilted
///   planes are strictly affine (`(q+ + q-)/2 - q0 == 0`) so flat faces get ZERO false brightening
///   or darkening!
#[allow(clippy::too_many_arguments)]
fn apply_cad_cavity_band(
    cur_rgb: &mut [u8],
    stride_px: usize,
    panel_x0: usize,
    panel_x1: usize,
    prev_z: Option<(&[f32], usize)>,
    cur_z: &[f32],
    cur_h: usize,
    next_z: Option<(&[f32], usize)>,
    persp_fy_out: Option<f32>,
) {
    const INNER_PAIRS: [(isize, isize, f32); 4] = [
        (2, 0, 2.0),
        (0, 2, 2.0),
        (2, 2, 2.828_427_1),
        (2, -2, 2.828_427_1),
    ];
    const OUTER_PAIRS: [(isize, isize, f32); 4] = [
        (5, 0, 5.0),
        (0, 5, 5.0),
        (4, 4, 5.656_854_2),
        (4, -4, 5.656_854_2),
    ];
    const MAX_DZ_INNER: f32 = 6.5;
    const W_INNER: f32 = 0.145;
    const MAX_DZ_OUTER: f32 = 15.0;
    const W_OUTER: f32 = 0.115;

    let cur_h_i = cur_h as isize;
    let x0_i = panel_x0 as isize;
    let x1_i = panel_x1 as isize;

    let get_row = |sy: isize| -> Option<&[f32]> {
        if sy < 0 {
            let (pz, ph) = prev_z?;
            let py = ph as isize + sy;
            if py >= 0 && py < ph as isize {
                let off = (py as usize) * stride_px;
                Some(&pz[off..off + stride_px])
            } else {
                None
            }
        } else if sy < cur_h_i {
            let off = (sy as usize) * stride_px;
            Some(&cur_z[off..off + stride_px])
        } else {
            let (nz, nh) = next_z?;
            let ny = sy - cur_h_i;
            if ny >= 0 && ny < nh as isize {
                let off = (ny as usize) * stride_px;
                Some(&nz[off..off + stride_px])
            } else {
                None
            }
        }
    };

    #[inline(always)]
    fn pair_contrib(
        zc: f32,
        zp: f32,
        zm: f32,
        r_px: f32,
        persp_fy_out: Option<f32>,
        max_dz: f32,
        valley_thresh: f32,
        valley_gain: f32,
        ridge_thresh: f32,
        ridge_gain: f32,
        weight: f32,
        valley: &mut f32,
        ridge: &mut f32,
    ) {
        if !zp.is_finite() || !zm.is_finite() {
            return;
        }
        let (dp, dm, max_abs) = match persp_fy_out {
            Some(fy_out) => {
                // Inverse-depth difference: exact zero on any flat tilted plane in perspective!
                let zc_s = zc.max(1e-12);
                let zp_s = zp.max(1e-12);
                let zm_s = zm.max(1e-12);
                let dp_lin = ((zc_s - zp_s) / zc_s) * fy_out;
                let dm_lin = ((zc_s - zm_s) / zc_s) * fy_out;
                let max_lin = dp_lin.abs().max(dm_lin.abs());
                let dp_inv = (zc_s / zp_s - 1.0) * fy_out;
                let dm_inv = (zc_s / zm_s - 1.0) * fy_out;
                (dp_inv, dm_inv, max_lin)
            }
            None => {
                let dp = zc - zp;
                let dm = zc - zm;
                (dp, dm, dp.abs().max(dm.abs()))
            }
        };
        if max_abs < max_dz {
            let curv = 0.5 * (dp + dm) / r_px;
            let t = max_abs / max_dz;
            let atten = 1.0 - t * t;
            if curv > valley_thresh {
                *valley += fmin((curv - valley_thresh) * valley_gain, 1.0) * atten * weight;
            } else if curv < -ridge_thresh {
                *ridge += fmin((-curv - ridge_thresh) * ridge_gain, 1.0) * atten * weight;
            }
        }
    }

    let inner_x0 = (panel_x0 + 5).min(panel_x1);
    let inner_x1 = panel_x1.saturating_sub(5).max(inner_x0);

    for ly in 0..cur_h {
        let y_i = ly as isize;
        let row_px = ly * stride_px;
        let cur_row = &cur_z[row_px..row_px + stride_px];

        // Quick skip if the entire panel scanline has no finite surface depth.
        if !cur_row[panel_x0..panel_x1].iter().any(|z| z.is_finite()) {
            continue;
        }

        // Pre-resolve neighbor row slices once per scanline (eliminating 16 closures per pixel).
        let row_m5 = get_row(y_i - 5);
        let row_m4 = get_row(y_i - 4);
        let row_m2 = get_row(y_i - 2);
        let row_p2 = get_row(y_i + 2);
        let row_p4 = get_row(y_i + 4);
        let row_p5 = get_row(y_i + 5);

        // Fast branchless interior columns [inner_x0..inner_x1)
        for x in inner_x0..inner_x1 {
            let zc = cur_row[x];
            if !zc.is_finite() {
                continue;
            }
            let mut valley = 0.0f32;
            let mut ridge = 0.0f32;

            // Inner ring (dx, dy): (2,0), (0,2), (2,2), (2,-2)
            pair_contrib(zc, cur_row[x + 2], cur_row[x - 2], 2.0, persp_fy_out, MAX_DZ_INNER, 0.03, 1.25, 0.04, 0.90, W_INNER, &mut valley, &mut ridge);
            if let (Some(rp2), Some(rm2)) = (row_p2, row_m2) {
                pair_contrib(zc, rp2[x], rm2[x], 2.0, persp_fy_out, MAX_DZ_INNER, 0.03, 1.25, 0.04, 0.90, W_INNER, &mut valley, &mut ridge);
                pair_contrib(zc, rp2[x + 2], rm2[x - 2], 2.828_427_1, persp_fy_out, MAX_DZ_INNER, 0.03, 1.25, 0.04, 0.90, W_INNER, &mut valley, &mut ridge);
                pair_contrib(zc, rm2[x + 2], rp2[x - 2], 2.828_427_1, persp_fy_out, MAX_DZ_INNER, 0.03, 1.25, 0.04, 0.90, W_INNER, &mut valley, &mut ridge);
            }

            // Outer ring (dx, dy): (5,0), (0,5), (4,4), (4,-4)
            pair_contrib(zc, cur_row[x + 5], cur_row[x - 5], 5.0, persp_fy_out, MAX_DZ_OUTER, 0.025, 1.15, 0.04, 0.70, W_OUTER, &mut valley, &mut ridge);
            if let (Some(rp5), Some(rm5)) = (row_p5, row_m5) {
                pair_contrib(zc, rp5[x], rm5[x], 5.0, persp_fy_out, MAX_DZ_OUTER, 0.025, 1.15, 0.04, 0.70, W_OUTER, &mut valley, &mut ridge);
            }
            if let (Some(rp4), Some(rm4)) = (row_p4, row_m4) {
                pair_contrib(zc, rp4[x + 4], rm4[x - 4], 5.656_854_2, persp_fy_out, MAX_DZ_OUTER, 0.025, 1.15, 0.04, 0.70, W_OUTER, &mut valley, &mut ridge);
                pair_contrib(zc, rm4[x + 4], rp4[x - 4], 5.656_854_2, persp_fy_out, MAX_DZ_OUTER, 0.025, 1.15, 0.04, 0.70, W_OUTER, &mut valley, &mut ridge);
            }

            if valley > 1e-4 || ridge > 1e-4 {
                let ao = 1.0 - 0.34 * fmin(valley, 1.0);
                let boost = 1.0 + 0.085 * fmin(ridge, 1.0);
                let mul = ao * boost;
                let di = (row_px + x) * 3;
                cur_rgb[di] = fmin(fmax(cur_rgb[di] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                cur_rgb[di + 1] = fmin(fmax(cur_rgb[di + 1] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                cur_rgb[di + 2] = fmin(fmax(cur_rgb[di + 2] as f32 * mul + 0.5, 0.0), 255.0) as u8;
            }
        }

        // Border columns (up to 5 px on left and right of panel) with bounds checks
        let sample_z_border = |sx: isize, sy: isize| -> f32 {
            if sx < x0_i || sx >= x1_i {
                return f32::INFINITY;
            }
            match get_row(sy) {
                Some(r) => r[sx as usize],
                None => f32::INFINITY,
            }
        };
        for range in [panel_x0..inner_x0, inner_x1..panel_x1] {
            for x in range {
                let zc = cur_row[x];
                if !zc.is_finite() {
                    continue;
                }
                let x_i = x as isize;
                let mut valley = 0.0f32;
                let mut ridge = 0.0f32;
                for &(dx, dy, r_px) in &INNER_PAIRS {
                    let zp = sample_z_border(x_i + dx, y_i + dy);
                    let zm = sample_z_border(x_i - dx, y_i - dy);
                    pair_contrib(zc, zp, zm, r_px, persp_fy_out, MAX_DZ_INNER, 0.03, 1.25, 0.04, 0.90, W_INNER, &mut valley, &mut ridge);
                }
                for &(dx, dy, r_px) in &OUTER_PAIRS {
                    let zp = sample_z_border(x_i + dx, y_i + dy);
                    let zm = sample_z_border(x_i - dx, y_i - dy);
                    pair_contrib(zc, zp, zm, r_px, persp_fy_out, MAX_DZ_OUTER, 0.025, 1.15, 0.04, 0.70, W_OUTER, &mut valley, &mut ridge);
                }
                if valley > 1e-4 || ridge > 1e-4 {
                    let ao = 1.0 - 0.34 * fmin(valley, 1.0);
                    let boost = 1.0 + 0.085 * fmin(ridge, 1.0);
                    let mul = ao * boost;
                    let di = (row_px + x) * 3;
                    cur_rgb[di] = fmin(fmax(cur_rgb[di] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                    cur_rgb[di + 1] = fmin(fmax(cur_rgb[di + 1] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                    cur_rgb[di + 2] = fmin(fmax(cur_rgb[di + 2] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                }
            }
        }
    }
}

fn validate_scene_and_opts(scene: &Scene, opts: &RenderOptions) -> Result<(), String> {
    scene.validate_structure()?;
    if opts.width == 0 || opts.height == 0 || opts.width > 4096 || opts.height > 4096 {
        return Err("Image width and height must be in 1..=4096".to_string());
    }
    if !opts.padding.is_finite() || opts.padding < 0.0 || opts.padding > 10.0 {
        return Err(format!(
            "padding must be finite in 0.0..=10.0, got {}",
            opts.padding
        ));
    }
    Ok(())
}

pub fn render_single_camera(
    scene: &Scene,
    camera: &CameraSpec,
    opts: &RenderOptions,
) -> Result<Vec<u8>, String> {
    validate_scene_and_opts(scene, opts)?;
    let resolved = camera.resolve(&scene.aabb, opts.padding, opts.width, opts.height)?;
    render_resolved_to_png(scene, &resolved, opts, true)
}

fn render_resolved_to_png(
    scene: &Scene,
    resolved: &ResolvedCamera,
    opts: &RenderOptions,
    allow_intra_parallel: bool,
) -> Result<Vec<u8>, String> {
    let avail = if allow_intra_parallel {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
    } else {
        1
    };
    let num_bands = (opts.height as usize).div_ceil(opts.aa_mode.tile_out());
    let px_count = (opts.width as usize) * (opts.height as usize);
    // Strip-parallel path activates for large meshes on normal resolutions (<= 2048^2 -> <= 28 MB strip buf).
    let use_strip_parallel =
        avail > 1 && scene.indices.len() >= 16_384 && num_bands >= 2 && px_count <= 2048 * 2048;
    let num_strips = if use_strip_parallel {
        avail.min(num_bands)
    } else {
        1
    };

    let view = PreparedView::prepare(scene, resolved, opts, avail, num_strips)?;
    let mut encoder = StreamingPngEncoder::new(opts.width, opts.height, opts.background)?;
    let row_bytes = view.width * 3;

    if num_strips > 1 {
        let strips = view.render_to_rgb_strips(scene, opts.cavity, num_strips, 0);
        for (_, strip_h, strip_rgb) in strips {
            for ly in 0..strip_h {
                encoder.write_rgb_row(&strip_rgb[ly * row_bytes..(ly + 1) * row_bytes])?;
            }
        }
        return encoder.finish();
    }

    let mut active: Vec<TriSetup> = Vec::new();
    let mut scratch = BandScratch::new(view.num_tiles_x);

    if !opts.cavity {
        let mut band_rgb = vec![0u8; view.width * view.tile_out * 3];
        for band in 0..view.num_bands {
            let out_y0 = band * view.tile_out;
            let out_h = (view.height - out_y0).min(view.tile_out);
            view.advance_active(scene, band, &mut active);

            if active.is_empty() && view.grid.is_none() {
                encoder.write_background_rows(out_h)?;
                continue;
            }

            view.rasterize_active_band(
                band,
                &active,
                &mut band_rgb,
                None,
                view.width,
                0,
                &mut scratch,
            );

            if let Some(ref grid) = view.grid {
                grid.draw_labels_in_band(&mut band_rgb, view.width, 0, out_y0, out_h, 0);
            }

            for ly in 0..out_h {
                encoder.write_rgb_row(&band_rgb[ly * row_bytes..(ly + 1) * row_bytes])?;
            }
        }
        return encoder.finish();
    }

    // 3-band Z ring + 2-band RGB ring (cavity only reads neighbor Z, never neighbor RGB).
    let band_px = view.width * view.tile_out;
    let mut rgb_ring = [vec![0u8; band_px * 3], vec![0u8; band_px * 3]];
    let mut z_ring = [
        vec![f32::INFINITY; band_px],
        vec![f32::INFINITY; band_px],
        vec![f32::INFINITY; band_px],
    ];
    let mut h_ring = [0usize; 3];
    let mut empty_ring = [true; 3];
    let persp_fy = view.persp_fy_out();

    let flush_band = |encoder: &mut StreamingPngEncoder,
                      rgb_ring: &mut [Vec<u8>; 2],
                      z_ring: &[Vec<f32>; 3],
                      h_ring: &[usize; 3],
                      empty_ring: &[bool; 3],
                      cur_band: usize,
                      has_prev: bool,
                      has_next: bool|
     -> Result<(), String> {
        let cur_z_s = cur_band % 3;
        let cur_rgb_s = cur_band % 2;
        let cur_h = h_ring[cur_z_s];
        let out_y0 = cur_band * view.tile_out;

        if empty_ring[cur_z_s] && view.grid.is_none() {
            return encoder.write_background_rows(cur_h);
        }

        if !empty_ring[cur_z_s] {
            let prev_z = if has_prev {
                let ps = (cur_band - 1) % 3;
                Some((z_ring[ps].as_slice(), h_ring[ps]))
            } else {
                None
            };
            let next_z = if has_next {
                let ns = (cur_band + 1) % 3;
                Some((z_ring[ns].as_slice(), h_ring[ns]))
            } else {
                None
            };

            apply_cad_cavity_band(
                &mut rgb_ring[cur_rgb_s],
                view.width,
                0,
                view.width,
                prev_z,
                &z_ring[cur_z_s],
                cur_h,
                next_z,
                persp_fy,
            );
        }

        if let Some(ref grid) = view.grid {
            grid.draw_labels_in_band(&mut rgb_ring[cur_rgb_s], view.width, 0, out_y0, cur_h, 0);
        }

        for ly in 0..cur_h {
            encoder.write_rgb_row(&rgb_ring[cur_rgb_s][ly * row_bytes..(ly + 1) * row_bytes])?;
        }
        Ok(())
    };

    for band in 0..view.num_bands {
        let z_s = band % 3;
        let rgb_s = band % 2;
        view.advance_active(scene, band, &mut active);
        let (h, is_empty) = view.rasterize_active_band(
            band,
            &active,
            &mut rgb_ring[rgb_s],
            Some(&mut z_ring[z_s]),
            view.width,
            0,
            &mut scratch,
        );
        h_ring[z_s] = h;
        empty_ring[z_s] = is_empty;

        if band >= 1 {
            flush_band(
                &mut encoder,
                &mut rgb_ring,
                &z_ring,
                &h_ring,
                &empty_ring,
                band - 1,
                band >= 2,
                true,
            )?;
        }
    }

    if view.num_bands >= 1 {
        let last = view.num_bands - 1;
        flush_band(
            &mut encoder,
            &mut rgb_ring,
            &z_ring,
            &h_ring,
            &empty_ring,
            last,
            view.num_bands >= 2,
            false,
        )?;
    }

    encoder.finish()
}

pub fn render_scene_views(
    scene: &Scene,
    views: &[String],
    opts: &RenderOptions,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    validate_scene_and_opts(scene, opts)?;
    if views.is_empty() {
        return Err("views cannot be empty".to_string());
    }
    let mut seen = HashSet::with_capacity(views.len());
    let mut specs = Vec::with_capacity(views.len());
    for name in views {
        if !seen.insert(name.clone()) {
            continue;
        }
        let spec = CameraSpec::Preset {
            name: name.clone(),
            zoom: 1.0,
        };
        let resolved = spec.resolve(&scene.aabb, opts.padding, opts.width, opts.height)?;
        specs.push((name.clone(), resolved));
    }
    render_resolved_batch(scene, &specs, opts)
}

pub fn render_scene_cameras(
    scene: &Scene,
    cameras: &[(String, CameraSpec)],
    opts: &RenderOptions,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    validate_scene_and_opts(scene, opts)?;
    if cameras.is_empty() {
        return Err("cameras cannot be empty".to_string());
    }
    let mut seen = HashSet::with_capacity(cameras.len());
    let mut resolved_list = Vec::with_capacity(cameras.len());
    for (name, spec) in cameras {
        if !seen.insert(name.as_str()) {
            return Err(format!("Duplicate camera name '{name}' in cameras list"));
        }
        let resolved = spec.resolve(&scene.aabb, opts.padding, opts.width, opts.height)?;
        resolved_list.push((name.clone(), resolved));
    }
    render_resolved_batch(scene, &resolved_list, opts)
}

fn render_resolved_batch(
    scene: &Scene,
    items: &[(String, ResolvedCamera)],
    opts: &RenderOptions,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    if items.len() <= 1 {
        let mut out = Vec::with_capacity(items.len());
        if let Some((name, resolved)) = items.first() {
            out.push((
                name.clone(),
                render_resolved_to_png(scene, resolved, opts, true)?,
            ));
        }
        return Ok(out);
    }

    let max_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(items.len());

    if max_threads <= 1 {
        let mut out = Vec::with_capacity(items.len());
        for (name, resolved) in items {
            out.push((
                name.clone(),
                render_resolved_to_png(scene, resolved, opts, false)?,
            ));
        }
        return Ok(out);
    }

    // Dynamic work-stealing across views so all cores stay busy even when items.len() isn't a multiple of threads.
    let next_idx = AtomicUsize::new(0);
    let results: Vec<Result<Vec<(usize, Vec<u8>)>, String>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(max_threads);
        for _ in 0..max_threads {
            let next_ref = &next_idx;
            let spawn_res = thread::Builder::new().spawn_scoped(s, move || {
                let mut local = Vec::new();
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= items.len() {
                        break;
                    }
                    let png = render_resolved_to_png(scene, &items[i].1, opts, false)?;
                    local.push((i, png));
                }
                Ok::<_, String>(local)
            });
            match spawn_res {
                Ok(h) => handles.push(Ok(h)),
                Err(e) => handles.push(Err(format!("Failed spawning render thread: {e}"))),
            }
        }

        handles
            .into_iter()
            .map(|h_res| {
                let h = h_res?;
                h.join()
                    .map_err(|_| "Worker thread panicked during rendering".to_string())?
            })
            .collect()
    });

    let mut ordered: Vec<Option<Vec<u8>>> = vec![None; items.len()];
    for batch in results {
        for (i, png) in batch? {
            ordered[i] = Some(png);
        }
    }
    let mut out = Vec::with_capacity(items.len());
    for ((name, _), png_opt) in items.iter().zip(ordered.into_iter()) {
        out.push((
            name.clone(),
            png_opt.ok_or_else(|| "Missing rendered view in batch".to_string())?,
        ));
    }
    Ok(out)
}

pub fn render_blueprint_sheet(
    scene: &Scene,
    panel_views: &[String; 4],
    opts: &RenderOptions,
    show_labels: bool,
) -> Result<Vec<u8>, String> {
    validate_scene_and_opts(scene, opts)?;
    if opts.width > 2048 || opts.height > 2048 {
        return Err("Blueprint panel width and height must be in 1..=2048".to_string());
    }

    let pw = opts.width as usize;
    let ph = opts.height as usize;
    let total_w = pw * 2;
    let total_h = ph * 2;
    let tile_out = opts.aa_mode.tile_out();

    let resolved: Vec<ResolvedCamera> = panel_views
        .iter()
        .map(|name| {
            CameraSpec::Preset {
                name: name.clone(),
                zoom: 1.0,
            }
            .resolve(&scene.aabb, opts.padding, opts.width, opts.height)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut encoder = StreamingPngEncoder::new(total_w as u32, total_h as u32, opts.background)?;
    let band_px = total_w * tile_out;
    // Allocate only what's needed: 1 RGB band when cavity is off, 2 RGB + 3 Z bands when cavity is on.
    let mut rgb_ring = if opts.cavity {
        vec![vec![0u8; band_px * 3], vec![0u8; band_px * 3]]
    } else {
        vec![vec![0u8; band_px * 3]]
    };
    let mut z_ring = if opts.cavity {
        vec![
            vec![f32::INFINITY; band_px],
            vec![f32::INFINITY; band_px],
            vec![f32::INFINITY; band_px],
        ]
    } else {
        Vec::new()
    };
    let mut h_ring = [0usize; 3];
    let mut active_left: Vec<TriSetup> = Vec::new();
    let mut active_right: Vec<TriSetup> = Vec::new();
    let mut scratch_left = BandScratch::new(pw.div_ceil(tile_out));
    let mut scratch_right = BandScratch::new(pw.div_ceil(tile_out));

    let border_color = [180u8, 188, 198];
    let label_color = [40u8, 52, 70];
    let badge_bg = [250u8, 251, 253];
    let badge_border = [196u8, 206, 220];
    let title_size = if pw >= 700 {
        14.0
    } else if pw >= 420 {
        12.5
    } else {
        10.5
    };
    let footer_size = if pw >= 700 {
        12.0
    } else if pw >= 420 {
        11.0
    } else {
        9.5
    };
    let ext_f64 = scene.aabb.extents_f64();
    let dims_text = format!(
        "SIZE: {} × {} × {} mm",
        format_dim_mm(ext_f64[0]),
        format_dim_mm(ext_f64[1]),
        format_dim_mm(ext_f64[2]),
    );

    let panel_labels: [String; 4] = [
        panel_views[0].to_ascii_uppercase(),
        panel_views[1].to_ascii_uppercase(),
        panel_views[2].to_ascii_uppercase(),
        panel_views[3].to_ascii_uppercase(),
    ];
    let panel_badge_sizes: [(usize, usize); 4] = [
        badge_size_px(&panel_labels[0], title_size, FontWeight::Bold, 8, 4),
        badge_size_px(&panel_labels[1], title_size, FontWeight::Bold, 8, 4),
        badge_size_px(&panel_labels[2], title_size, FontWeight::Bold, 8, 4),
        badge_size_px(&panel_labels[3], title_size, FontWeight::Bold, 8, 4),
    ];
    let (dims_bw, dims_bh) = badge_size_px(&dims_text, footer_size, FontWeight::Bold, 8, 4);

    let avail_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let can_parallel = avail_threads > 1;
    let row_bytes = total_w * 3;

    let num_bands = ph.div_ceil(tile_out);
    let use_parallel_panels = can_parallel && pw * ph <= 1024 * 1024 && num_bands >= 2;

    for row_pair in 0..2 {
        let cam_l = &resolved[row_pair * 2];
        let cam_r = &resolved[row_pair * 2 + 1];
        let left_label = &panel_labels[row_pair * 2];
        let right_label = &panel_labels[row_pair * 2 + 1];
        let (lw, lbh) = panel_badge_sizes[row_pair * 2];
        let (rw_badge, _) = panel_badge_sizes[row_pair * 2 + 1];

        // Prevent title and footer badges from ever overlapping on short panels (e.g. 512x48).
        let title_bottom = 10 + lbh;
        let dim_y = ph.saturating_sub(dims_bh + 8);
        let show_dims_footer =
            show_labels && row_pair == 1 && pw >= dims_bw + 24 && dim_y >= title_bottom + 6;
        let reserve_bottom_left = if show_dims_footer { dims_bh + 12 } else { 0 };

        if use_parallel_panels {
            // Render both panels in parallel (and strip-parallel inside each panel for big meshes),
            // ZERO per-band thread spawns!
            let panel_threads = (avail_threads / 2).clamp(1, 4);
            let panel_strips = if scene.indices.len() >= 16_384 {
                panel_threads.min(num_bands)
            } else {
                1
            };
            let (left_strips, right_strips) = thread::scope(|s| -> Result<_, String> {
                let hl = thread::Builder::new()
                    .spawn_scoped(s, move || {
                        let v = PreparedView::prepare(scene, cam_l, opts, panel_threads, panel_strips)?;
                        Ok::<_, String>(v.render_to_rgb_strips(
                            scene,
                            opts.cavity,
                            panel_strips,
                            reserve_bottom_left,
                        ))
                    })
                    .map_err(|e| format!("Failed spawning blueprint thread: {e}"))?;
                let right_v = PreparedView::prepare(scene, cam_r, opts, panel_threads, panel_strips)?;
                let right_s = right_v.render_to_rgb_strips(scene, opts.cavity, panel_strips, 0);
                let left_s = hl
                    .join()
                    .map_err(|_| "Blueprint left panel thread panicked".to_string())??;
                Ok((left_s, right_s))
            })?;

            // Flatten each panel's strips row-by-row with divider border and badges into PNG encoder.
            let mut combined_row = vec![0u8; row_bytes];
            let mut l_iter = left_strips.into_iter().flat_map(|(_, sh, rgb)| {
                (0..sh).map(move |ly| rgb[ly * pw * 3..(ly + 1) * pw * 3].to_vec())
            });
            let mut r_iter = right_strips.into_iter().flat_map(|(_, sh, rgb)| {
                (0..sh).map(move |ly| rgb[ly * pw * 3..(ly + 1) * pw * 3].to_vec())
            });

            for y in 0..ph {
                let lrow = l_iter.next().unwrap_or_default();
                let rrow = r_iter.next().unwrap_or_default();
                combined_row[0..pw * 3].copy_from_slice(&lrow);
                combined_row[pw * 3..row_bytes].copy_from_slice(&rrow);
                combined_row[pw * 3..pw * 3 + 3].copy_from_slice(&border_color);
                if row_pair == 1 && y == 0 {
                    for px in combined_row.chunks_exact_mut(3) {
                        px.copy_from_slice(&border_color);
                    }
                }
                if show_labels && pw >= 64 && ph >= 48 {
                    if pw > lw + 20 {
                        draw_badge_in_band(
                            &mut combined_row, total_w, y, 1, left_label, 10, 10,
                            4, pw.saturating_sub(4), title_size, FontWeight::Bold, 8, 4,
                            label_color, badge_bg, 225, badge_border,
                        );
                    }
                    if pw > rw_badge + 20 {
                        draw_badge_in_band(
                            &mut combined_row, total_w, y, 1, right_label, pw + 10, 10,
                            pw + 4, total_w.saturating_sub(4), title_size, FontWeight::Bold, 8, 4,
                            label_color, badge_bg, 225, badge_border,
                        );
                    }
                    if show_dims_footer {
                        draw_badge_in_band(
                            &mut combined_row, total_w, y, 1, &dims_text, 10, dim_y,
                            4, pw.saturating_sub(4), footer_size, FontWeight::Bold, 8, 4,
                            label_color, badge_bg, 230, badge_border,
                        );
                    }
                }
                encoder.write_rgb_row(&combined_row)?;
            }
            continue;
        }

        let (left_v, right_v) = (
            PreparedView::prepare(scene, cam_l, opts, 1, 1)?,
            PreparedView::prepare(scene, cam_r, opts, 1, 1)?,
        );
        active_left.clear();
        active_right.clear();
        let left_fy = left_v.persp_fy_out();
        let right_fy = right_v.persp_fy_out();

        let flush_pair_band = |encoder: &mut StreamingPngEncoder,
                               rgb_ring: &mut [Vec<u8>],
                               z_ring: &[Vec<f32>],
                               h_ring: &[usize; 3],
                               cur_band: usize,
                               has_prev: bool,
                               has_next: bool|
         -> Result<(), String> {
            let cur_z_s = cur_band % 3;
            let cur_rgb_s = if opts.cavity { cur_band % 2 } else { 0 };
            let out_h = h_ring[cur_z_s];
            let local_y0 = cur_band * tile_out;

            if opts.cavity {
                let prev_z = if has_prev {
                    let ps = (cur_band - 1) % 3;
                    Some((z_ring[ps].as_slice(), h_ring[ps]))
                } else {
                    None
                };
                let next_z = if has_next {
                    let ns = (cur_band + 1) % 3;
                    Some((z_ring[ns].as_slice(), h_ring[ns]))
                } else {
                    None
                };
                apply_cad_cavity_band(
                    &mut rgb_ring[cur_rgb_s], total_w, 0, pw, prev_z, &z_ring[cur_z_s],
                    out_h, next_z, left_fy,
                );
                apply_cad_cavity_band(
                    &mut rgb_ring[cur_rgb_s], total_w, pw, total_w, prev_z, &z_ring[cur_z_s],
                    out_h, next_z, right_fy,
                );
            }

            let band_rgb = &mut rgb_ring[cur_rgb_s];
            if let Some(ref grid_l) = left_v.grid {
                grid_l.draw_labels_in_band(band_rgb, total_w, 0, local_y0, out_h, reserve_bottom_left);
            }
            if let Some(ref grid_r) = right_v.grid {
                grid_r.draw_labels_in_band(band_rgb, total_w, pw, local_y0, out_h, 0);
            }

            for ly in 0..out_h {
                let idx = (ly * total_w + pw) * 3;
                band_rgb[idx..idx + 3].copy_from_slice(&border_color);
            }
            if row_pair == 1 && local_y0 == 0 {
                let row_slice = &mut band_rgb[0..total_w * 3];
                for px in row_slice.chunks_exact_mut(3) {
                    px.copy_from_slice(&border_color);
                }
            }

            if show_labels && pw >= 64 && ph >= 48 {
                if pw > lw + 20 {
                    draw_badge_in_band(
                        band_rgb, total_w, local_y0, out_h, left_label, 10, 10,
                        4, pw.saturating_sub(4), title_size, FontWeight::Bold, 8, 4,
                        label_color, badge_bg, 225, badge_border,
                    );
                }
                if pw > rw_badge + 20 {
                    draw_badge_in_band(
                        band_rgb, total_w, local_y0, out_h, right_label, pw + 10, 10,
                        pw + 4, total_w.saturating_sub(4), title_size, FontWeight::Bold, 8, 4,
                        label_color, badge_bg, 225, badge_border,
                    );
                }
                if show_dims_footer {
                    draw_badge_in_band(
                        band_rgb, total_w, local_y0, out_h, &dims_text, 10, dim_y,
                        4, pw.saturating_sub(4), footer_size, FontWeight::Bold, 8, 4,
                        label_color, badge_bg, 230, badge_border,
                    );
                }
            }

            for ly in 0..out_h {
                encoder.write_rgb_row(&band_rgb[ly * row_bytes..(ly + 1) * row_bytes])?;
            }
            Ok(())
        };

        for band in 0..left_v.num_bands {
            let z_s = band % 3;
            let rgb_s = if opts.cavity { band % 2 } else { 0 };
            left_v.advance_active(scene, band, &mut active_left);
            right_v.advance_active(scene, band, &mut active_right);
            let bz_l = if opts.cavity {
                Some(z_ring[z_s].as_mut_slice())
            } else {
                None
            };
            let (h_l, _) = left_v.rasterize_active_band(
                band, &active_left, &mut rgb_ring[rgb_s], bz_l, total_w, 0, &mut scratch_left,
            );
            let bz_r = if opts.cavity {
                Some(z_ring[z_s].as_mut_slice())
            } else {
                None
            };
            right_v.rasterize_active_band(
                band, &active_right, &mut rgb_ring[rgb_s], bz_r, total_w, pw, &mut scratch_right,
            );
            h_ring[z_s] = h_l;

            if !opts.cavity {
                flush_pair_band(&mut encoder, &mut rgb_ring, &z_ring, &h_ring, band, false, false)?;
            } else if band >= 1 {
                flush_pair_band(
                    &mut encoder, &mut rgb_ring, &z_ring, &h_ring, band - 1, band >= 2, true,
                )?;
            }
        }

        if opts.cavity && left_v.num_bands >= 1 {
            let last = left_v.num_bands - 1;
            flush_pair_band(
                &mut encoder, &mut rgb_ring, &z_ring, &h_ring, last, left_v.num_bands >= 2, false,
            )?;
        }
    }

    encoder.finish()
}
