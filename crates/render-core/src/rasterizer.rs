use std::collections::HashSet;
use std::thread;

use crate::camera::{CameraSpec, ResolvedCamera, ResolvedProjection};
use crate::font::{badge_size_px, draw_badge_in_band, FontWeight};
use crate::grid::OrthoGrid;
use crate::math::{AxisPreset, Vec3};
use crate::mesh::Scene;
use crate::png_stream::StreamingPngEncoder;

const TILE_PIXELS_MAX: usize = 32 * 32; // 1024 samples -> 4 KB zbuf + 4 KB cbuf in L1 cache!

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

/// Compact pre-computed setup for a projected triangle.
/// All edge & depth constants are computed in `f64` relative to `(min_x + 0.5, min_y + 0.5)`
/// so there is zero catastrophic cancellation even for tiny triangles at large screen coordinates.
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
    color: u32,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    tl_mask: u8,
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
        if area.abs() <= 1e-9 {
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

        let min_x = safe_floor(fmin3(x0, x1, x2)).max(0);
        let max_x = safe_ceil(fmax3(x0, x1, x2)).min(rw - 1);
        let min_y = safe_floor(fmin3(y0, y1, y2)).max(0);
        let max_y = safe_ceil(fmax3(y0, y1, y2)).min(rh - 1);
        if min_x > max_x || min_y > max_y {
            return None;
        }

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

        let tl0 = a0 > 0.0 || (a0 == 0.0 && b0 > 0.0);
        let tl1 = a1 > 0.0 || (a1 == 0.0 && b1 > 0.0);
        let tl2 = a2 > 0.0 || (a2 == 0.0 && b2 > 0.0);
        let tl_mask = (tl0 as u8) | ((tl1 as u8) << 1) | ((tl2 as u8) << 2);

        let bbox_w = max_x - min_x;
        let bbox_h = max_y - min_y;
        let is_small = bbox_w <= 12 && bbox_h <= 12;

        let (inv_a0, inv_a1, inv_a2) = if is_small {
            (0.0, 0.0, 0.0)
        } else {
            (
                if a0 != 0.0 { (1.0 / a0d) as f32 } else { 0.0 },
                if a1 != 0.0 { (1.0 / a1d) as f32 } else { 0.0 },
                if a2 != 0.0 { (1.0 / a2d) as f32 } else { 0.0 },
            )
        };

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
            dz_dx: dz_dx_d as f32,
            dz_dy: dz_dy_d as f32,
            z_origin,
            color,
            min_x,
            max_x,
            min_y,
            max_y,
            tl_mask,
            is_small,
        })
    }

    /// Compute conservative horizontal `[bx0, bx1]` span within subpixel band rows `[band_y0, band_y1]`.
    /// When `subpixel_margin > 0` (RGSS-4), expands edges slightly by 0.5 px so shifted subpixel samples
    /// at the very edge of a band are never dropped.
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
                lo = lo.max(self.min_x + safe_floor(-r_max * inv_a));
            } else if a < 0.0 {
                let r_max = fmax(r_top, r_bot);
                hi = hi.min(self.min_x + safe_ceil(-r_max * inv_a));
            } else if r_top < 0.0 && r_bot < 0.0 {
                return None;
            }
        }

        if lo <= hi {
            Some((lo.max(self.min_x), hi.min(self.max_x)))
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
        let tl0 = (self.tl_mask & 1) != 0;
        let tl1 = (self.tl_mask & 2) != 0;
        let tl2 = (self.tl_mask & 4) != 0;

        for py in y_start..=y_end {
            let mut u0 = u_clamp_lo;
            let mut u1 = u_clamp_hi;

            if self.a0 > 0.0 {
                u0 = u0.max(safe_ceil(-r0 * self.inv_a0));
            } else if self.a0 < 0.0 {
                u1 = u1.min(safe_ceil(-r0 * self.inv_a0) - 1);
            } else if if tl0 { r0 < 0.0 } else { r0 <= 0.0 } {
                r0 += self.b0;
                r1 += self.b1;
                r2 += self.b2;
                z_row_origin += self.dz_dy;
                continue;
            }

            if self.a1 > 0.0 {
                u0 = u0.max(safe_ceil(-r1 * self.inv_a1));
            } else if self.a1 < 0.0 {
                u1 = u1.min(safe_ceil(-r1 * self.inv_a1) - 1);
            } else if if tl1 { r1 < 0.0 } else { r1 <= 0.0 } {
                r0 += self.b0;
                r1 += self.b1;
                r2 += self.b2;
                z_row_origin += self.dz_dy;
                continue;
            }

            if self.a2 > 0.0 {
                u0 = u0.max(safe_ceil(-r2 * self.inv_a2));
            } else if self.a2 < 0.0 {
                u1 = u1.min(safe_ceil(-r2 * self.inv_a2) - 1);
            } else if if tl2 { r2 < 0.0 } else { r2 <= 0.0 } {
                r0 += self.b0;
                r1 += self.b1;
                r2 += self.b2;
                z_row_origin += self.dz_dy;
                continue;
            }

            if u0 <= u1 {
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
        let tl0 = (self.tl_mask & 1) != 0;
        let tl1 = (self.tl_mask & 2) != 0;
        let tl2 = (self.tl_mask & 4) != 0;

        for py in y0..=y1 {
            let mut e0 = e0_row;
            let mut e1 = e1_row;
            let mut e2 = e2_row;
            let mut z = z_row;
            let row_off = ((py - tile_y0) as usize) * tile_stride;
            let z_slice = &mut tile_z[row_off + lx0..=row_off + lx1];
            let c_slice = &mut tile_c[row_off + lx0..=row_off + lx1];

            for (zb, cb) in z_slice.iter_mut().zip(c_slice.iter_mut()) {
                let in0 = if tl0 { e0 >= 0.0 } else { e0 > 0.0 };
                let in1 = if tl1 { e1 >= 0.0 } else { e1 > 0.0 };
                let in2 = if tl2 { e2 >= 0.0 } else { e2 > 0.0 };
                if in0 && in1 && in2 && z < *zb {
                    *zb = z;
                    *cb = color;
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

#[derive(Clone, Copy)]
struct TriRef {
    index: usize,
    is_clipped: bool,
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
    let mut normal = e1.cross(e2);
    let n_len_sq = normal.length_sq();
    if n_len_sq <= 1e-24 || !n_len_sq.is_finite() {
        return None;
    }
    let inv_len = 1.0 / n_len_sq.sqrt();
    let flip = if is_perspective {
        normal.dot(c0) > 0.0
    } else {
        normal.z > 0.0
    };
    normal = normal.scale(if flip { -inv_len } else { inv_len });

    // Classic CAD light-from-top-left-front rig in camera space (+X right, +Y up, -Z toward camera):
    // Key upper-left-front, soft fill lower-right-front, plus Blinn-Phong satin specular & subtle Fresnel rim.
    let key = Vec3::new(-0.460_977_2, 0.561_189_7, -0.686_455_3);
    let fill = Vec3::new(0.719_645_8, -0.249_877_0, -0.647_681_2);
    let diff_key = fmax(normal.dot(key), 0.0);
    let diff_fill = fmax(normal.dot(fill), 0.0);
    let hemi = 0.23 + 0.06 * (normal.y * 0.5 + 0.5);
    let diffuse = fmin(fmax(hemi + 0.62 * diff_key + 0.19 * diff_fill, 0.0), 1.0);

    // Camera-axis view direction ensures exact shading invariance under near-plane clipping
    // and triangle subdivision while producing clean directional CAD specular & rim highlights.
    let view_dir = Vec3::new(0.0, 0.0, -1.0);

    // Soft satin Blinn-Phong specular highlight (broad enough to sculpt fillets without harsh glare)
    let half_vec = key.add(view_dir).normalize();
    let ndoth = fmax(normal.dot(half_vec), 0.0);
    // powi(16) via 4 squarings — branchless & fast
    let s2 = ndoth * ndoth;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let spec = s8 * s8;

    // Subtle upper-side Fresnel rim to separate curved silhouettes cleanly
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
    let mut poly = [[0.0f64; 3]; 4];
    let mut count = 0usize;

    let push_unique = |poly: &mut [[f64; 3]; 4], count: &mut usize, pt: [f64; 3]| {
        if *count > 0 {
            let prev = poly[*count - 1];
            let dx = pt[0] - prev[0];
            let dy = pt[1] - prev[1];
            let dz = pt[2] - prev[2];
            if dx * dx + dy * dy + dz * dz <= 1e-24 {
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
            let t = if denom > 1e-18 {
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
        if dx * dx + dy * dy + dz * dz <= 1e-24 {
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

impl PreparedView {
    fn prepare(scene: &Scene, cam: &ResolvedCamera, opts: &RenderOptions) -> Self {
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

        let basis = cam.basis;
        let origin = cam.origin;
        let ox_w = origin.x as f64;
        let oy_w = origin.y as f64;
        let oz_w = origin.z as f64;

        let half_w = rw as f32 * 0.5;
        let half_h = rh as f32 * 0.5;

        let mut proj_verts = Vec::with_capacity(scene.vertices.len());
        let mut clipped_tris: Vec<ClippedTri> = Vec::new();

        let persp = match cam.projection {
            ResolvedProjection::Orthographic { half_extent } => {
                let min_dim = (rw.min(rh)) as f64;
                let px_per_unit = min_dim / (2.0 * (half_extent as f64).max(1e-12));
                let hw = rw as f64 * 0.5;
                let hh = rh as f64 * 0.5;

                match cam.axis_preset {
                    AxisPreset::Front => {
                        for &[vx, vy, vz] in &scene.vertices {
                            proj_verts.push([
                                (hw + (vx as f64 - ox_w) * px_per_unit) as f32,
                                (hh - (vz as f64 - oz_w) * px_per_unit) as f32,
                                ((vy as f64 - oy_w) * px_per_unit) as f32,
                            ]);
                        }
                    }
                    AxisPreset::Right => {
                        for &[vx, vy, vz] in &scene.vertices {
                            proj_verts.push([
                                (hw + (vy as f64 - oy_w) * px_per_unit) as f32,
                                (hh - (vz as f64 - oz_w) * px_per_unit) as f32,
                                (-(vx as f64 - ox_w) * px_per_unit) as f32,
                            ]);
                        }
                    }
                    AxisPreset::Top => {
                        for &[vx, vy, vz] in &scene.vertices {
                            proj_verts.push([
                                (hw + (vx as f64 - ox_w) * px_per_unit) as f32,
                                (hh - (vy as f64 - oy_w) * px_per_unit) as f32,
                                (-(vz as f64 - oz_w) * px_per_unit) as f32,
                            ]);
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

                        for &[vx, vy, vz] in &scene.vertices {
                            let dx = vx as f64 - ox_w;
                            let dy = vy as f64 - oy_w;
                            let dz = vz as f64 - oz_w;
                            proj_verts.push([
                                (hw + dx * rx + dy * ry + dz * rz) as f32,
                                (hh + dx * ux + dy * uy + dz * uz) as f32,
                                (dx * fx + dy * fy + dz * fz) as f32,
                            ]);
                        }
                    }
                }
                None
            }
            ResolvedProjection::Perspective {
                tan_half_fov_y,
                near,
            } => {
                let fy = (rh as f32 * 0.5) / tan_half_fov_y.max(1e-5);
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
                for &[vx, vy, vz] in &scene.vertices {
                    let dx = vx as f64 - ox_w;
                    let dy = vy as f64 - oy_w;
                    let dz = vz as f64 - oz_w;
                    proj_verts.push([
                        (dx * rx + dy * ry + dz * rz) as f32,
                        (dx * ux + dy * uy + dz * uz) as f32,
                        (dx * fx_b + dy * fy_b + dz * fz_b) as f32,
                    ]);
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

        let mut enter_counts = vec![0usize; num_bands];
        let mut entries: Vec<(TriRef, u16)> = Vec::with_capacity(scene.indices.len());
        let rw_i = rw as i32;
        let rh_i = rh as i32;
        let tile_sub_i = tile_sub as i32;
        let max_band = (num_bands - 1) as i32;

        match persp {
            None => {
                for (tri_idx, &[i0, i1, i2]) in scene.indices.iter().enumerate() {
                    let p0 = proj_verts[i0 as usize];
                    let p1 = proj_verts[i1 as usize];
                    let p2 = proj_verts[i2 as usize];

                    let area = (p1[1] - p0[1]) * (p2[0] - p0[0]) - (p1[0] - p0[0]) * (p2[1] - p0[1]);
                    if area.abs() <= 1e-6 || (opts.backface_culling && area < 0.0) {
                        continue;
                    }

                    let min_x = safe_floor(fmin3(p0[0], p1[0], p2[0]));
                    let max_x = safe_ceil(fmax3(p0[0], p1[0], p2[0]));
                    if max_x < 0 || min_x >= rw_i {
                        continue;
                    }
                    let min_y = safe_floor(fmin3(p0[1], p1[1], p2[1]));
                    let max_y = safe_ceil(fmax3(p0[1], p1[1], p2[1]));
                    if max_y < 0 || min_y >= rh_i {
                        continue;
                    }
                    let b0 = (min_y.max(0) / tile_sub_i).min(max_band) as usize;
                    enter_counts[b0] += 1;
                    entries.push((
                        TriRef {
                            index: tri_idx,
                            is_clipped: false,
                        },
                        b0 as u16,
                    ));
                }
            }
            Some(pp) => {
                for span in &scene.parts {
                    let base = part_color(span.part_index, opts.color_by_part, opts.base_color);
                    for tri_idx in span.tri_start..span.tri_end {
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

                            let area = (y1 - y0) * (x2 - x0) - (x1 - x0) * (y2 - y0);
                            if area.abs() <= 1e-6 || (opts.backface_culling && area < 0.0) {
                                continue;
                            }
                            let min_x = safe_floor(fmin3(x0, x1, x2));
                            let max_x = safe_ceil(fmax3(x0, x1, x2));
                            if max_x < 0 || min_x >= rw_i {
                                continue;
                            }
                            let min_y = safe_floor(fmin3(y0, y1, y2));
                            let max_y = safe_ceil(fmax3(y0, y1, y2));
                            if max_y < 0 || min_y >= rh_i {
                                continue;
                            }
                            let b0 = (min_y.max(0) / tile_sub_i).min(max_band) as usize;
                            enter_counts[b0] += 1;
                            entries.push((
                                TriRef {
                                    index: tri_idx,
                                    is_clipped: false,
                                },
                                b0 as u16,
                            ));
                        } else {
                            let v0 = Vec3::from_array(c0);
                            let v1 = Vec3::from_array(c1);
                            let v2 = Vec3::from_array(c2);
                            let Some(color) = shade_triangle(v0, v1, v2, base, true) else {
                                continue;
                            };
                            let (n_clipped, tris) = clip_near_plane(v0, v1, v2, pp.near);
                            for k in 0..n_clipped {
                                let (a, b, c) = tris[k];
                                let inv0 = 1.0 / a.z;
                                let inv1 = 1.0 / b.z;
                                let inv2 = 1.0 / c.z;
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
                                let area = (p1[1] - p0[1]) * (p2[0] - p0[0])
                                    - (p1[0] - p0[0]) * (p2[1] - p0[1]);
                                if area.abs() <= 1e-6 || (opts.backface_culling && area < 0.0) {
                                    continue;
                                }
                                let min_x = safe_floor(fmin3(p0[0], p1[0], p2[0]));
                                let max_x = safe_ceil(fmax3(p0[0], p1[0], p2[0]));
                                if max_x < 0 || min_x >= rw_i {
                                    continue;
                                }
                                let min_y = safe_floor(fmin3(p0[1], p1[1], p2[1]));
                                let max_y = safe_ceil(fmax3(p0[1], p1[1], p2[1]));
                                if max_y < 0 || min_y >= rh_i {
                                    continue;
                                }
                                let b0 = (min_y.max(0) / tile_sub_i).min(max_band) as usize;
                                let ci = clipped_tris.len();
                                clipped_tris.push(ClippedTri {
                                    v0: p0,
                                    v1: p1,
                                    v2: p2,
                                    color,
                                });
                                enter_counts[b0] += 1;
                                entries.push((
                                    TriRef {
                                        index: ci,
                                        is_clipped: true,
                                    },
                                    b0 as u16,
                                ));
                            }
                        }
                    }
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

        let mut enter_tris = vec![
            TriRef {
                index: 0,
                is_clipped: false
            };
            total
        ];
        let mut write_cursors = enter_offsets[..num_bands].to_vec();
        for (tref, b0) in entries {
            let cur = &mut write_cursors[b0 as usize];
            enter_tris[*cur] = tref;
            *cur += 1;
        }

        let part_ends = scene
            .parts
            .iter()
            .map(|p| (p.tri_end, p.part_index))
            .collect();

        let grid = if opts.show_grid {
            OrthoGrid::try_build(cam, width, height)
        } else {
            None
        };

        Self {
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
        }
    }

    #[inline(always)]
    fn lookup_part(&self, tri_idx: usize) -> u32 {
        if !self.color_by_part || self.part_ends.is_empty() {
            return 0;
        }
        if self.part_ends.len() == 1 {
            return self.part_ends[0].1;
        }
        let pos = self.part_ends.partition_point(|&(end, _)| end <= tri_idx);
        self.part_ends
            .get(pos)
            .map_or(0, |&(_, part_idx)| part_idx)
    }

    fn build_setup(&self, scene: &Scene, tref: TriRef) -> Option<TriSetup> {
        let rw_i = self.rw as i32;
        let rh_i = self.rh as i32;
        if tref.is_clipped {
            let ct = &self.clipped_tris[tref.index];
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
                self.backface_culling,
            );
        }

        let tri_idx = tref.index;
        let [i0, i1, i2] = scene.indices[tri_idx];
        let base = part_color(
            self.lookup_part(tri_idx),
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
        for &tref in &self.enter_tris[start..end] {
            if let Some(setup) = self.build_setup(scene, tref) {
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
            // Perspective stores -1/cam_z -> recover positive linear cam_z
            if z_raw < -1e-12 {
                -1.0 / z_raw
            } else {
                f32::INFINITY
            }
        } else {
            // Orthographic stores view_z * px_per_unit * coord_scale -> output pixel units
            z_raw / self.coord_scale as f32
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
        scratch_tile_counts: &mut Vec<usize>,
        scratch_tile_offsets: &mut Vec<usize>,
        scratch_tile_tris: &mut Vec<usize>,
        scratch_spans: &mut Vec<(usize, i32, i32)>,
    ) -> usize {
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
            return out_h;
        }

        let sub_y0 = (out_y0 * self.coord_scale) as i32;
        let sub_h = (out_h * self.coord_scale) as i32;
        let sub_y1 = sub_y0 + sub_h - 1;
        let tile_sub_i = self.tile_sub as i32;
        let max_tx = (self.num_tiles_x - 1) as i32;
        let subpixel_margin = if self.aa_mode == AaMode::Rgss4 { 0.5 } else { 0.0 };

        scratch_tile_counts.clear();
        scratch_tile_counts.resize(self.num_tiles_x, 0);
        scratch_spans.clear();

        for (ai, s) in active.iter().enumerate() {
            if let Some((bx0, bx1)) = s.band_x_span(sub_y0, sub_y1, subpixel_margin) {
                let tx0 = (bx0 / tile_sub_i).clamp(0, max_tx);
                let tx1 = (bx1 / tile_sub_i).clamp(0, max_tx);
                for tx in tx0..=tx1 {
                    scratch_tile_counts[tx as usize] += 1;
                }
                scratch_spans.push((ai, tx0, tx1));
            }
        }

        if scratch_spans.is_empty() {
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
            return out_h;
        }

        scratch_tile_offsets.clear();
        scratch_tile_offsets.reserve(self.num_tiles_x + 1);
        let mut total_hits = 0usize;
        scratch_tile_offsets.push(0);
        for &c in scratch_tile_counts.iter() {
            total_hits += c;
            scratch_tile_offsets.push(total_hits);
        }

        scratch_tile_tris.clear();
        scratch_tile_tris.resize(total_hits, 0);
        scratch_tile_counts.copy_from_slice(&scratch_tile_offsets[..self.num_tiles_x]);

        for &(ai, tx0, tx1) in scratch_spans.iter() {
            for tx in tx0..=tx1 {
                let cur = &mut scratch_tile_counts[tx as usize];
                scratch_tile_tris[*cur] = ai;
                *cur += 1;
            }
        }

        // Shared 8 KB L1-cache-resident stack tile buffers for ALL 3 AA modes!
        let mut tile_z = [f32::INFINITY; TILE_PIXELS_MAX];
        let mut tile_c = [self.bg_packed; TILE_PIXELS_MAX];
        let tile_stride = self.tile_sub;

        for tx in 0..self.num_tiles_x {
            let out_x0 = tx * self.tile_out;
            let out_w = (self.width - out_x0).min(self.tile_out);
            let t_start = scratch_tile_offsets[tx];
            let t_end = scratch_tile_offsets[tx + 1];

            if t_start == t_end {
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
                continue;
            }

            let sub_x0 = (out_x0 * self.coord_scale) as i32;
            let sub_w = (out_w * self.coord_scale) as i32;
            let tris_in_tile = &scratch_tile_tris[t_start..t_end];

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
                        active[ai].rasterize_tile_shifted(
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
                    // 4 rotated-grid sample planes of 16x16 = 256 pixels each (total 1024 = 8 KB!).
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
                                let c =
                                    pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background));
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

                    for (s, &(dx_s, dy_s)) in RGSS4_OFFSETS.iter().enumerate() {
                        let base = s * PLANE;
                        let pz = &mut tile_z[base..base + used_plane];
                        let pc = &mut tile_c[base..base + used_plane];
                        for &ai in tris_in_tile {
                            active[ai].rasterize_tile_shifted(
                                sub_x0,
                                sub_y0,
                                sub_w,
                                sub_h,
                                16,
                                dx_s,
                                dy_s,
                                pz,
                                pc,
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
                                let zs = [
                                    tile_z[idx],
                                    tile_z[PLANE + idx],
                                    tile_z[2 * PLANE + idx],
                                    tile_z[3 * PLANE + idx],
                                ];
                                let mut z_sum = 0.0f32;
                                let mut z_cnt = 0u32;
                                for zv in zs {
                                    if zv.is_finite() {
                                        z_sum += self.decode_depth(zv);
                                        z_cnt += 1;
                                    }
                                }
                                bz[dst_px_row + lx] = if z_cnt > 0 {
                                    z_sum / z_cnt as f32
                                } else {
                                    f32::INFINITY
                                };
                            }
                        }
                    }
                }

                AaMode::Grid4x4 => {
                    // 8x8 output tile * 4x4 SSAA = 32x32 subpixels (1024 = same 8 KB stack buffer!).
                    let used = (sub_h as usize) * tile_stride;
                    tile_z[..used].fill(f32::INFINITY);
                    if let Some(ref grid) = self.grid {
                        for ly in 0..out_h {
                            let gy = out_y0 + ly;
                            for lx in 0..out_w {
                                let c =
                                    pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background));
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
                        active[ai].rasterize_tile_shifted(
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

                    // 4x4 box downsample (16 samples -> exact rounded RGB).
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
                                        let zv = tile_z[row + dx];
                                        if zv.is_finite() {
                                            z_sum += self.decode_depth(zv);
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
                                bz[dst_px_row + lx] = if z_cnt > 0 {
                                    z_sum / z_cnt as f32
                                } else {
                                    f32::INFINITY
                                };
                            }
                        }
                    }
                }
            }
        }

        out_h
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
/// Uses opposite-pair second-order depth curvature so tilted flat faces have zero false
/// darkening, silhouettes have zero dark halos, inner corners/grooves get subtle contact
/// shadows, and convex bevels/edges get a crisp highlight.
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
    // 2 concentric rings of opposite pairs:
    // Inner ring (r ~ 2 px): sharp micro-cavity for threads, gear teeth, louvers, chamfers
    // Outer ring (r ~ 5 px): soft contact AO for deep pockets, yokes, wheel arches, inner angles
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

    let x0_i = panel_x0 as isize;
    let x1_i = panel_x1 as isize;
    let cur_h_i = cur_h as isize;

    let sample_z = |sx: isize, sy: isize| -> f32 {
        if sx < x0_i || sx >= x1_i {
            return f32::INFINITY;
        }
        let ux = sx as usize;
        if sy < 0 {
            if let Some((pz, ph)) = prev_z {
                let py = ph as isize + sy;
                if py >= 0 && py < ph as isize {
                    return pz[(py as usize) * stride_px + ux];
                }
            }
            f32::INFINITY
        } else if sy < cur_h_i {
            cur_z[(sy as usize) * stride_px + ux]
        } else {
            if let Some((nz, nh)) = next_z {
                let ny = sy - cur_h_i;
                if ny >= 0 && ny < nh as isize {
                    return nz[(ny as usize) * stride_px + ux];
                }
            }
            f32::INFINITY
        }
    };

    for ly in 0..cur_h {
        let y_i = ly as isize;
        let row_px = ly * stride_px;
        for x in panel_x0..panel_x1 {
            let zc = cur_z[row_px + x];
            if !zc.is_finite() {
                continue;
            }
            let x_i = x as isize;
            let inv_px_unit = match persp_fy_out {
                Some(fy_out) => fy_out / zc.max(1e-6),
                None => 1.0,
            };

            let mut valley = 0.0f32;
            let mut ridge = 0.0f32;

            // Inner micro-cavity ring
            const MAX_DZ_INNER: f32 = 6.5;
            const W_INNER: f32 = 0.145; // 4 pairs -> up to ~0.58
            for &(dx, dy, r_px) in &INNER_PAIRS {
                let zp = sample_z(x_i + dx, y_i + dy);
                let zm = sample_z(x_i - dx, y_i - dy);
                if zp.is_finite() && zm.is_finite() {
                    let dp = (zc - zp) * inv_px_unit;
                    let dm = (zc - zm) * inv_px_unit;
                    let max_abs = dp.abs().max(dm.abs());
                    if max_abs < MAX_DZ_INNER {
                        let curv = 0.5 * (dp + dm) / r_px;
                        let t = max_abs / MAX_DZ_INNER;
                        let atten = 1.0 - t * t;
                        if curv > 0.03 {
                            valley += fmin((curv - 0.03) * 1.25, 1.0) * atten * W_INNER;
                        } else if curv < -0.04 {
                            ridge += fmin((-curv - 0.04) * 0.90, 1.0) * atten * W_INNER;
                        }
                    }
                }
            }

            // Outer soft contact AO ring
            const MAX_DZ_OUTER: f32 = 15.0;
            const W_OUTER: f32 = 0.115; // 4 pairs -> up to ~0.46
            for &(dx, dy, r_px) in &OUTER_PAIRS {
                let zp = sample_z(x_i + dx, y_i + dy);
                let zm = sample_z(x_i - dx, y_i - dy);
                if zp.is_finite() && zm.is_finite() {
                    let dp = (zc - zp) * inv_px_unit;
                    let dm = (zc - zm) * inv_px_unit;
                    let max_abs = dp.abs().max(dm.abs());
                    if max_abs < MAX_DZ_OUTER {
                        let curv = 0.5 * (dp + dm) / r_px;
                        let t = max_abs / MAX_DZ_OUTER;
                        let atten = 1.0 - t * t;
                        if curv > 0.025 {
                            valley += fmin((curv - 0.025) * 1.15, 1.0) * atten * W_OUTER;
                        } else if curv < -0.04 {
                            ridge += fmin((-curv - 0.04) * 0.70, 1.0) * atten * W_OUTER;
                        }
                    }
                }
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

fn validate_scene_and_opts(scene: &Scene, opts: &RenderOptions) -> Result<(), String> {
    if scene.is_empty() {
        return Err("Scene has no triangles to render".to_string());
    }
    if opts.width == 0 || opts.height == 0 || opts.width > 4096 || opts.height > 4096 {
        return Err("Image width and height must be in 1..=4096".to_string());
    }
    if !opts.padding.is_finite() || opts.padding < 0.0 || opts.padding > 10.0 {
        return Err(format!("padding must be finite in 0.0..=10.0, got {}", opts.padding));
    }
    if !scene.aabb.is_valid() {
        return Err("Scene has invalid bounding box".to_string());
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
    render_resolved_to_png(scene, &resolved, opts)
}

fn render_resolved_to_png(
    scene: &Scene,
    resolved: &ResolvedCamera,
    opts: &RenderOptions,
) -> Result<Vec<u8>, String> {
    let view = PreparedView::prepare(scene, resolved, opts);
    let mut encoder = StreamingPngEncoder::new(opts.width, opts.height, opts.background)?;

    let mut active: Vec<TriSetup> = Vec::new();
    let mut scratch_tile_counts = Vec::with_capacity(view.num_tiles_x);
    let mut scratch_tile_offsets = Vec::with_capacity(view.num_tiles_x + 1);
    let mut scratch_tile_tris = Vec::new();
    let mut scratch_spans = Vec::new();
    let row_bytes = view.width * 3;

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
                &mut scratch_tile_counts,
                &mut scratch_tile_offsets,
                &mut scratch_tile_tris,
                &mut scratch_spans,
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

    // 3-band ring buffer for streaming O(W) screen-space CAD Cavity & contact AO
    let band_px = view.width * view.tile_out;
    let mut rgb_ring = [
        vec![0u8; band_px * 3],
        vec![0u8; band_px * 3],
        vec![0u8; band_px * 3],
    ];
    let mut z_ring = [
        vec![f32::INFINITY; band_px],
        vec![f32::INFINITY; band_px],
        vec![f32::INFINITY; band_px],
    ];
    let mut h_ring = [0usize; 3];
    let persp_fy = view.persp_fy_out();

    let flush_band = |encoder: &mut StreamingPngEncoder,
                      rgb_ring: &mut [Vec<u8>; 3],
                      z_ring: &[Vec<f32>; 3],
                      h_ring: &[usize; 3],
                      cur_band: usize,
                      has_prev: bool,
                      has_next: bool|
     -> Result<(), String> {
        let cur_s = cur_band % 3;
        let cur_h = h_ring[cur_s];
        let out_y0 = cur_band * view.tile_out;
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
            &mut rgb_ring[cur_s],
            view.width,
            0,
            view.width,
            prev_z,
            &z_ring[cur_s],
            cur_h,
            next_z,
            persp_fy,
        );

        if let Some(ref grid) = view.grid {
            grid.draw_labels_in_band(&mut rgb_ring[cur_s], view.width, 0, out_y0, cur_h, 0);
        }

        for ly in 0..cur_h {
            encoder.write_rgb_row(&rgb_ring[cur_s][ly * row_bytes..(ly + 1) * row_bytes])?;
        }
        Ok(())
    };

    for band in 0..view.num_bands {
        let s = band % 3;
        view.advance_active(scene, band, &mut active);
        h_ring[s] = view.rasterize_active_band(
            band,
            &active,
            &mut rgb_ring[s],
            Some(&mut z_ring[s]),
            view.width,
            0,
            &mut scratch_tile_counts,
            &mut scratch_tile_offsets,
            &mut scratch_tile_tris,
            &mut scratch_spans,
        );

        if band >= 1 {
            flush_band(
                &mut encoder,
                &mut rgb_ring,
                &z_ring,
                &h_ring,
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
    let mut resolved_list = Vec::with_capacity(cameras.len());
    for (name, spec) in cameras {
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
            out.push((name.clone(), render_resolved_to_png(scene, resolved, opts)?));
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
            out.push((name.clone(), render_resolved_to_png(scene, resolved, opts)?));
        }
        return Ok(out);
    }

    let chunk_size = items.len().div_ceil(max_threads);
    let results: Vec<Result<Vec<(String, Vec<u8>)>, String>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in items.chunks(chunk_size) {
            let spawn_res = thread::Builder::new().spawn_scoped(s, move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (name, resolved) in chunk {
                    let png = render_resolved_to_png(scene, resolved, opts)?;
                    local.push((name.clone(), png));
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

    let mut out = Vec::with_capacity(items.len());
    for batch in results {
        out.extend(batch?);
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
    let mut rgb_ring = [
        vec![0u8; band_px * 3],
        vec![0u8; band_px * 3],
        vec![0u8; band_px * 3],
    ];
    let mut z_ring = [
        vec![f32::INFINITY; band_px],
        vec![f32::INFINITY; band_px],
        vec![f32::INFINITY; band_px],
    ];
    let mut h_ring = [0usize; 3];
    let mut active_left: Vec<TriSetup> = Vec::new();
    let mut active_right: Vec<TriSetup> = Vec::new();
    let mut scratch_tile_counts = Vec::new();
    let mut scratch_tile_offsets = Vec::new();
    let mut scratch_tile_tris = Vec::new();
    let mut scratch_spans = Vec::new();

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
    let extents = scene.aabb.extents();
    let dims_text = format!(
        "SIZE: {:.1} × {:.1} × {:.1} mm",
        extents.x, extents.y, extents.z
    );

    let panel_labels: [String; 4] = [
        panel_views[0].to_ascii_uppercase(),
        panel_views[1].to_ascii_uppercase(),
        panel_views[2].to_ascii_uppercase(),
        panel_views[3].to_ascii_uppercase(),
    ];

    let can_parallel = thread::available_parallelism()
        .map(|n| n.get() > 1)
        .unwrap_or(false);
    let row_bytes = total_w * 3;

    for row_pair in 0..2 {
        let cam_l = &resolved[row_pair * 2];
        let cam_r = &resolved[row_pair * 2 + 1];
        let (left_v, right_v) = if can_parallel {
            thread::scope(|s| -> Result<(PreparedView, PreparedView), String> {
                let hl = thread::Builder::new()
                    .spawn_scoped(s, move || PreparedView::prepare(scene, cam_l, opts))
                    .map_err(|e| format!("Failed spawning blueprint thread: {e}"))?;
                let right_v = PreparedView::prepare(scene, cam_r, opts);
                let left_v = hl
                    .join()
                    .map_err(|_| "Blueprint prepare thread panicked".to_string())?;
                Ok((left_v, right_v))
            })?
        } else {
            (
                PreparedView::prepare(scene, cam_l, opts),
                PreparedView::prepare(scene, cam_r, opts),
            )
        };

        let left_label = &panel_labels[row_pair * 2];
        let right_label = &panel_labels[row_pair * 2 + 1];
        active_left.clear();
        active_right.clear();

        let (dims_bw, dims_bh) = badge_size_px(&dims_text, footer_size, FontWeight::Bold, 8, 4);
        let show_dims_footer = show_labels && row_pair == 1 && pw >= dims_bw + 24;
        let reserve_bottom_left = if show_dims_footer { dims_bh + 12 } else { 0 };
        let left_fy = left_v.persp_fy_out();
        let right_fy = right_v.persp_fy_out();

        let flush_pair_band = |encoder: &mut StreamingPngEncoder,
                               rgb_ring: &mut [Vec<u8>; 3],
                               z_ring: &[Vec<f32>; 3],
                               h_ring: &[usize; 3],
                               cur_band: usize,
                               has_prev: bool,
                               has_next: bool|
         -> Result<(), String> {
            let cur_s = cur_band % 3;
            let out_h = h_ring[cur_s];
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
                    &mut rgb_ring[cur_s],
                    total_w,
                    0,
                    pw,
                    prev_z,
                    &z_ring[cur_s],
                    out_h,
                    next_z,
                    left_fy,
                );
                apply_cad_cavity_band(
                    &mut rgb_ring[cur_s],
                    total_w,
                    pw,
                    total_w,
                    prev_z,
                    &z_ring[cur_s],
                    out_h,
                    next_z,
                    right_fy,
                );
            }

            let band_rgb = &mut rgb_ring[cur_s];

            if let Some(ref grid_l) = left_v.grid {
                grid_l.draw_labels_in_band(
                    band_rgb,
                    total_w,
                    0,
                    local_y0,
                    out_h,
                    reserve_bottom_left,
                );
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
                let (lw, _) = badge_size_px(left_label, title_size, FontWeight::Bold, 8, 4);
                if pw > lw + 20 {
                    draw_badge_in_band(
                        band_rgb,
                        total_w,
                        local_y0,
                        out_h,
                        left_label,
                        10,
                        10,
                        4,
                        pw.saturating_sub(4),
                        title_size,
                        FontWeight::Bold,
                        8,
                        4,
                        label_color,
                        badge_bg,
                        225,
                        badge_border,
                    );
                }
                let (rw, _) = badge_size_px(right_label, title_size, FontWeight::Bold, 8, 4);
                if pw > rw + 20 {
                    draw_badge_in_band(
                        band_rgb,
                        total_w,
                        local_y0,
                        out_h,
                        right_label,
                        pw + 10,
                        10,
                        pw + 4,
                        total_w.saturating_sub(4),
                        title_size,
                        FontWeight::Bold,
                        8,
                        4,
                        label_color,
                        badge_bg,
                        225,
                        badge_border,
                    );
                }
                if show_dims_footer {
                    let dim_y = ph.saturating_sub(dims_bh + 8);
                    draw_badge_in_band(
                        band_rgb,
                        total_w,
                        local_y0,
                        out_h,
                        &dims_text,
                        10,
                        dim_y,
                        4,
                        pw.saturating_sub(4),
                        footer_size,
                        FontWeight::Bold,
                        8,
                        4,
                        label_color,
                        badge_bg,
                        230,
                        badge_border,
                    );
                }
            }

            for ly in 0..out_h {
                encoder.write_rgb_row(&band_rgb[ly * row_bytes..(ly + 1) * row_bytes])?;
            }
            Ok(())
        };

        for band in 0..left_v.num_bands {
            let s = band % 3;
            left_v.advance_active(scene, band, &mut active_left);
            right_v.advance_active(scene, band, &mut active_right);

            let (bz_l, bz_r) = if opts.cavity {
                (Some(z_ring[s].as_mut_slice()), true)
            } else {
                (None, false)
            };
            let h_l = left_v.rasterize_active_band(
                band,
                &active_left,
                &mut rgb_ring[s],
                bz_l,
                total_w,
                0,
                &mut scratch_tile_counts,
                &mut scratch_tile_offsets,
                &mut scratch_tile_tris,
                &mut scratch_spans,
            );
            let bz_r_opt = if bz_r { Some(z_ring[s].as_mut_slice()) } else { None };
            right_v.rasterize_active_band(
                band,
                &active_right,
                &mut rgb_ring[s],
                bz_r_opt,
                total_w,
                pw,
                &mut scratch_tile_counts,
                &mut scratch_tile_offsets,
                &mut scratch_tile_tris,
                &mut scratch_spans,
            );
            h_ring[s] = h_l;

            if !opts.cavity {
                flush_pair_band(&mut encoder, &mut rgb_ring, &z_ring, &h_ring, band, false, false)?;
            } else if band >= 1 {
                flush_pair_band(
                    &mut encoder,
                    &mut rgb_ring,
                    &z_ring,
                    &h_ring,
                    band - 1,
                    band >= 2,
                    true,
                )?;
            }
        }

        if opts.cavity && left_v.num_bands >= 1 {
            let last = left_v.num_bands - 1;
            flush_pair_band(
                &mut encoder,
                &mut rgb_ring,
                &z_ring,
                &h_ring,
                last,
                left_v.num_bands >= 2,
                false,
            )?;
        }
    }

    encoder.finish()
}
