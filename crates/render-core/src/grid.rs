use crate::camera::{ResolvedCamera, ResolvedProjection};
use crate::font::{
    badge_size_px, draw_badge_in_band, draw_text_in_band, text_height_px, text_width_px, FontWeight,
};
use crate::math::Vec3;

const MINOR_COLOR: [u8; 3] = [228, 233, 240]; // #E4E9F0 — subtle minor grid
const MAJOR_COLOR: [u8; 3] = [207, 216, 227]; // #CFD8E3 — major grid
const AXIS_COLOR: [u8; 3] = [166, 180, 198]; // #A6B4C6 — origin X=0/Y=0/Z=0 axis
const TICK_TEXT_COLOR: [u8; 3] = [92, 106, 126];
const AXIS_TAG_COLOR: [u8; 3] = [56, 70, 92];
const BADGE_BG_COLOR: [u8; 3] = [250, 251, 253];
const BADGE_BORDER_COLOR: [u8; 3] = [204, 214, 226];

#[derive(Clone, Copy, Debug)]
struct AxisMapping {
    name: &'static str,
    sign: f64,
    origin_world: f64,
}

/// Precomputed orthographic CAD coordinate grid in world millimeters.
/// Rendered strictly behind geometry (on background pixels) with zero extra framebuffer memory.
#[derive(Clone, Debug)]
pub struct OrthoGrid {
    pub width: usize,
    pub height: usize,
    pub h_axis: &'static str,
    pub v_axis: &'static str,
    tick_size_px: f32,
    tick_height_px: usize,
    h_tag_w: usize,
    badge_w: usize,
    /// Per-column background RGB kind: 0 = bg, 1 = minor, 2 = major, 3 = origin axis.
    col_kind: Vec<u8>,
    /// Per-row background RGB kind: 0 = bg, 1 = minor, 2 = major, 3 = origin axis.
    row_kind: Vec<u8>,
    /// Precomputed horizontal tick positions `(pixel_x, label_text, label_width)` sorted by `pixel_x`.
    x_ticks: Vec<(usize, String, usize)>,
    /// Precomputed vertical tick positions `(pixel_y, label_text)` sorted by `pixel_y`.
    y_ticks: Vec<(usize, String)>,
    /// Preformatted badge text, e.g. `"GRID: 20 mm (X/Z)"`.
    pub badge_text: String,
}

fn detect_world_axis(dir: Vec3, origin: [f64; 3]) -> Option<AxisMapping> {
    const EPS: f32 = 1e-4;
    if dir.x.abs() > 1.0 - EPS && dir.y.abs() < EPS && dir.z.abs() < EPS {
        Some(AxisMapping {
            name: "X",
            sign: if dir.x > 0.0 { 1.0 } else { -1.0 },
            origin_world: origin[0],
        })
    } else if dir.y.abs() > 1.0 - EPS && dir.x.abs() < EPS && dir.z.abs() < EPS {
        Some(AxisMapping {
            name: "Y",
            sign: if dir.y > 0.0 { 1.0 } else { -1.0 },
            origin_world: origin[1],
        })
    } else if dir.z.abs() > 1.0 - EPS && dir.x.abs() < EPS && dir.y.abs() < EPS {
        Some(AxisMapping {
            name: "Z",
            sign: if dir.z > 0.0 { 1.0 } else { -1.0 },
            origin_world: origin[2],
        })
    } else {
        None
    }
}

/// Choose a clean engineering step from `{1, 2, 5} * 10^k` targeting ~6..10 major divisions.
pub fn nice_grid_step(span_mm: f64, target_divisions: f64) -> f64 {
    let raw = (span_mm / target_divisions.max(1.0)).max(1e-9);
    let exp = raw.log10().floor();
    let pow10 = 10.0f64.powf(exp);
    let norm = raw / pow10;
    let nice = if norm <= 1.4 {
        1.0
    } else if norm <= 3.0 {
        2.0
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    nice * pow10
}

/// Format a millimeter coordinate cleanly at the precision dictated by `step`,
/// preventing micro-scale collapse to `"0"` and adjacent duplicate labels.
pub fn format_mm_with_step(v: f64, step: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let abs_step = step.abs().max(1e-12);
    let decimals = if abs_step >= 1.0 {
        0usize
    } else {
        ((-abs_step.log10()).ceil() as isize).clamp(1, 9) as usize
    };
    let v_clean = if v.abs() < abs_step * 1e-4 { 0.0 } else { v };
    if v_clean.abs() >= 1e7 || (v_clean != 0.0 && abs_step < 1e-6) {
        return format!("{v_clean:.3e}");
    }
    if decimals == 0 {
        let rounded = v_clean.round();
        let rounded = if rounded == 0.0 { 0.0 } else { rounded };
        format!("{}", rounded as i64)
    } else {
        let mut s = format!("{v_clean:.decimals$}");
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        if s == "-0" {
            "0".to_string()
        } else {
            s
        }
    }
}

/// Format a positive physical dimension in millimeters without ever collapsing a
/// non-zero micro-feature to `0.0`.
pub fn format_dim_mm(v: f64) -> String {
    if !v.is_finite() || v <= 0.0 {
        return "0.0".to_string();
    }
    if v >= 1e7 || v < 1e-4 {
        format!("{v:.2e}")
    } else if v >= 1.0 {
        format!("{v:.1}")
    } else if v >= 0.01 {
        format!("{v:.3}")
    } else {
        format!("{v:.5}")
    }
}

fn safe_grid_index_range(
    world_min: f64,
    world_max: f64,
    minor_step: f64,
    max_lines: i64,
) -> Option<(i64, i64)> {
    if !world_min.is_finite()
        || !world_max.is_finite()
        || !minor_step.is_finite()
        || minor_step <= 0.0
    {
        return None;
    }
    let lo_f = (world_min / minor_step).floor();
    let hi_f = (world_max / minor_step).ceil();
    if !lo_f.is_finite() || !hi_f.is_finite() {
        return None;
    }
    // Ensure i64 arithmetic (±1) cannot overflow and f64 can distinguish adjacent integer ticks.
    const MAX_EXACT_F64_INT: f64 = 4_503_599_627_370_496.0; // 2^52
    if lo_f.abs() >= MAX_EXACT_F64_INT || hi_f.abs() >= MAX_EXACT_F64_INT {
        return None;
    }
    let k_start = (lo_f as i64).checked_sub(1)?;
    let k_end = (hi_f as i64).checked_add(1)?;
    if k_end < k_start || (k_end - k_start) > max_lines {
        return None;
    }
    Some((k_start, k_end))
}

impl OrthoGrid {
    /// Build a coordinate grid only if the camera is an axis-aligned orthographic view.
    pub fn try_build(cam: &ResolvedCamera, width: usize, height: usize) -> Option<Self> {
        let ResolvedProjection::Orthographic { half_extent } = cam.projection else {
            return None;
        };
        if width < 64 || height < 64 || !half_extent.is_finite() || half_extent <= 0.0 {
            return None;
        }
        let h_map = detect_world_axis(cam.basis.right, cam.origin)?;
        let v_map = detect_world_axis(cam.basis.up, cam.origin)?;

        let min_dim = width.min(height) as f64;
        let px_per_mm = min_dim / (2.0 * half_extent.max(1e-12));
        if !px_per_mm.is_finite() || px_per_mm <= 0.0 {
            return None;
        }
        let span_mm = (min_dim / px_per_mm).max(1e-9);

        let target_divs = if width.min(height) >= 400 { 7.0 } else { 5.0 };
        let major_step = nice_grid_step(span_mm, target_divs);
        let minor_step = if major_step * px_per_mm >= 24.0 {
            major_step * 0.5
        } else {
            major_step
        };

        let half_w = width as f64 * 0.5;
        let half_h = height as f64 * 0.5;
        let max_lines = (width.max(height) as i64) * 4 + 128;

        let h_min = h_map.origin_world - (half_w / px_per_mm);
        let h_max = h_map.origin_world + (half_w / px_per_mm);
        let (k_start, k_end) = safe_grid_index_range(h_min, h_max, minor_step, max_lines)?;

        let v_min = v_map.origin_world - (half_h / px_per_mm);
        let v_max = v_map.origin_world + (half_h / px_per_mm);
        let (ky_start, ky_end) = safe_grid_index_range(v_min, v_max, minor_step, max_lines)?;

        let tick_size_px = if width.min(height) >= 700 {
            11.5
        } else if width.min(height) >= 400 {
            10.5
        } else {
            9.0
        };
        let tick_height_px = text_height_px(tick_size_px, FontWeight::Regular);
        let th = tick_height_px as i32;

        let mut col_kind = vec![0u8; width];
        let mut row_kind = vec![0u8; height];
        let major_ratio = (major_step / minor_step).round().max(1.0) as i64;

        // Populate vertical grid lines (constant world H coordinate).
        // Collect & sort X label candidates by ascending screen pixel so inverted axes (`back`, `left`)
        // get full ruler ticks just like `front` and `right`!
        let mut x_candidates: Vec<(usize, String)> = Vec::new();
        for k in k_start..=k_end {
            let world_val = k as f64 * minor_step;
            let cam_x = (world_val - h_map.origin_world) * h_map.sign;
            let px_f = half_w + cam_x * px_per_mm;
            let px = px_f.round() as isize;
            if px < 0 || px >= width as isize {
                continue;
            }
            let pxi = px as usize;
            let is_origin = k == 0;
            let is_major = k % major_ratio == 0;
            let kind = if is_origin {
                3
            } else if is_major {
                2
            } else {
                1
            };
            col_kind[pxi] = col_kind[pxi].max(kind);

            if is_major && pxi >= 28 && pxi + 28 < width {
                x_candidates.push((pxi, format_mm_with_step(world_val, major_step)));
            }
        }
        x_candidates.sort_by_key(|&(px, _)| px);
        let mut x_ticks = Vec::new();
        let mut last_x_label_right: i32 = -100;
        for (pxi, label) in x_candidates {
            let lw = text_width_px(&label, tick_size_px, FontWeight::Regular);
            let left = pxi as i32 - (lw as i32) / 2;
            if left > last_x_label_right + 12 {
                x_ticks.push((pxi, label, lw));
                last_x_label_right = left + lw as i32;
            }
        }

        // Populate horizontal grid lines (constant world V coordinate).
        let mut y_candidates: Vec<(usize, String)> = Vec::new();
        for k in ky_start..=ky_end {
            let world_val = k as f64 * minor_step;
            let cam_y = (world_val - v_map.origin_world) * v_map.sign;
            let py_f = half_h - cam_y * px_per_mm;
            let py = py_f.round() as isize;
            if py < 0 || py >= height as isize {
                continue;
            }
            let pyi = py as usize;
            let is_origin = k == 0;
            let is_major = k % major_ratio == 0;
            let kind = if is_origin {
                3
            } else if is_major {
                2
            } else {
                1
            };
            row_kind[pyi] = row_kind[pyi].max(kind);

            if is_major && pyi >= 44 && pyi + 28 < height {
                y_candidates.push((pyi, format_mm_with_step(world_val, major_step)));
            }
        }
        y_candidates.sort_by_key(|&(py, _)| py);
        let mut y_ticks = Vec::new();
        let mut last_y_bottom: i32 = -100;
        for (pyi, label) in y_candidates {
            let top = pyi as i32 - th / 2;
            if top > last_y_bottom + 8 {
                y_ticks.push((pyi, label));
                last_y_bottom = top + th;
            }
        }

        let badge_text = format!(
            "GRID: {} mm ({}/{})",
            format_mm_with_step(major_step, major_step),
            h_map.name,
            v_map.name
        );
        let h_tag_w = text_width_px(h_map.name, tick_size_px, FontWeight::Bold);
        let (badge_w, _) = badge_size_px(&badge_text, tick_size_px, FontWeight::Regular, 7, 3);

        Some(Self {
            width,
            height,
            h_axis: h_map.name,
            v_axis: v_map.name,
            tick_size_px,
            tick_height_px,
            h_tag_w,
            badge_w,
            col_kind,
            row_kind,
            x_ticks,
            y_ticks,
            badge_text,
        })
    }

    #[inline(always)]
    pub fn bg_color_at(&self, x: usize, y: usize, base_bg: [u8; 3]) -> [u8; 3] {
        let k = self.col_kind[x].max(self.row_kind[y]);
        match k {
            0 => base_bg,
            1 => MINOR_COLOR,
            2 => MAJOR_COLOR,
            _ => AXIS_COLOR,
        }
    }

    /// Fill an empty rectangular region inside `band_rgb` directly with grid background.
    pub fn fill_rect_in_band(
        &self,
        band_rgb: &mut [u8],
        stride_px: usize,
        dst_x_offset: usize,
        local_x0: usize,
        local_y0: usize,
        w: usize,
        h: usize,
        base_bg: [u8; 3],
    ) {
        for ly in 0..h {
            let gy = local_y0 + ly;
            let rk = self.row_kind[gy];
            let row_start = (ly * stride_px + dst_x_offset + local_x0) * 3;
            for lx in 0..w {
                let k = rk.max(self.col_kind[local_x0 + lx]);
                let c = match k {
                    0 => base_bg,
                    1 => MINOR_COLOR,
                    2 => MAJOR_COLOR,
                    _ => AXIS_COLOR,
                };
                let di = row_start + lx * 3;
                band_rgb[di] = c[0];
                band_rgb[di + 1] = c[1];
                band_rgb[di + 2] = c[2];
            }
        }
    }

    /// Draw tick coordinate labels and axis names along panel borders (after geometry rasterization).
    /// `reserve_bottom_px` leaves space if a blueprint dimension footer is drawn at the bottom.
    pub fn draw_labels_in_band(
        &self,
        band_rgb: &mut [u8],
        img_w: usize,
        panel_x0: usize,
        band_y0: usize,
        band_h: usize,
        reserve_bottom_px: usize,
    ) {
        let clip_x0 = panel_x0 + 2;
        let clip_x1 = panel_x0 + self.width.saturating_sub(2);
        let sz = self.tick_size_px;
        let th = self.tick_height_px;
        let band_y1 = band_y0 + band_h;

        // Bottom X/horizontal ruler ticks (skip entirely if band doesn't intersect bottom_y).
        let bottom_y = self.height.saturating_sub(reserve_bottom_px + th + 5);
        if bottom_y > 38 && bottom_y < band_y1 && bottom_y + th + 4 > band_y0 {
            for (px, label, lw) in &self.x_ticks {
                let tx = panel_x0 + px.saturating_sub(*lw / 2);
                draw_text_in_band(
                    band_rgb,
                    img_w,
                    band_y0,
                    band_h,
                    label,
                    tx,
                    bottom_y,
                    clip_x0,
                    clip_x1,
                    sz,
                    FontWeight::Regular,
                    TICK_TEXT_COLOR,
                );
            }
            let h_tag_x = panel_x0 + self.width.saturating_sub(self.h_tag_w + 8);
            draw_text_in_band(
                band_rgb,
                img_w,
                band_y0,
                band_h,
                self.h_axis,
                h_tag_x,
                bottom_y,
                clip_x0,
                clip_x1,
                sz,
                FontWeight::Bold,
                AXIS_TAG_COLOR,
            );
        }

        // Left Y/vertical ruler ticks + vertical axis tag
        let v_tag_y = if self.width >= 480 { 40 } else { 32 };
        if self.height > v_tag_y + 32 && v_tag_y < band_y1 && v_tag_y + th + 4 > band_y0 {
            draw_text_in_band(
                band_rgb,
                img_w,
                band_y0,
                band_h,
                self.v_axis,
                panel_x0 + 8,
                v_tag_y,
                clip_x0,
                clip_x1,
                sz,
                FontWeight::Bold,
                AXIS_TAG_COLOR,
            );
        }
        for (py, label) in &self.y_ticks {
            if *py < v_tag_y + th + 6 || *py + th + 5 >= bottom_y {
                continue;
            }
            let ty = py.saturating_sub(th / 2);
            if ty >= band_y1 || ty + th + 4 <= band_y0 {
                continue;
            }
            draw_text_in_band(
                band_rgb,
                img_w,
                band_y0,
                band_h,
                label,
                panel_x0 + 8,
                ty,
                clip_x0,
                clip_x1,
                sz,
                FontWeight::Regular,
                TICK_TEXT_COLOR,
            );
        }

        // Top-right grid step & axis badge (e.g. "GRID: 20 mm (X/Z)")
        if self.width > self.badge_w + 100 && band_y0 < 10 + th + 10 {
            let bx = panel_x0 + self.width - self.badge_w - 10;
            draw_badge_in_band(
                band_rgb,
                img_w,
                band_y0,
                band_h,
                &self.badge_text,
                bx,
                10,
                clip_x0,
                clip_x1,
                sz,
                FontWeight::Regular,
                7,
                3,
                TICK_TEXT_COLOR,
                BADGE_BG_COLOR,
                215,
                BADGE_BORDER_COLOR,
            );
        }
    }
}
