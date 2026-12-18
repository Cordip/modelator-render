//! Anti-aliased engineering typography powered by `fontdue` and compact embedded
//! DejaVu Sans Mono ASCII subsets (Regular + Bold, ~14 KB each, zero system font dependencies).

use std::sync::OnceLock;

use fontdue::{Font, FontSettings};

const FONT_REGULAR_BYTES: &[u8] = include_bytes!("../assets/DejaVuSansMono-subset.ttf");
const FONT_BOLD_BYTES: &[u8] = include_bytes!("../assets/DejaVuSansMono-Bold-subset.ttf");

static FONT_REGULAR: OnceLock<Font> = OnceLock::new();
static FONT_BOLD: OnceLock<Font> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontWeight {
    Regular,
    Bold,
}

#[inline]
fn get_font(weight: FontWeight) -> &'static Font {
    match weight {
        FontWeight::Regular => FONT_REGULAR.get_or_init(|| {
            Font::from_bytes(FONT_REGULAR_BYTES, FontSettings::default())
                .expect("embedded regular TTF font is valid")
        }),
        FontWeight::Bold => FONT_BOLD.get_or_init(|| {
            Font::from_bytes(FONT_BOLD_BYTES, FontSettings::default())
                .expect("embedded bold TTF font is valid")
        }),
    }
}

#[inline]
fn ascent_px(font: &Font, size_px: f32) -> f32 {
    if let Some(lm) = font.horizontal_line_metrics(size_px) {
        lm.ascent
    } else {
        size_px * 0.8
    }
}

/// Horizontal pixel width of `text` rendered at `size_px`.
pub fn text_width_px(text: &str, size_px: f32, weight: FontWeight) -> usize {
    let font = get_font(weight);
    let mut pen_x = 0.0f32;
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if let Some(p) = prev {
            if let Some(kern) = font.horizontal_kern(p, ch, size_px) {
                pen_x += kern;
            }
        }
        let m = font.metrics(ch, size_px);
        pen_x += m.advance_width;
        prev = Some(ch);
    }
    pen_x.ceil().max(0.0) as usize
}

/// Tight cap/line pixel height of `text` rendered at `size_px`.
pub fn text_height_px(size_px: f32, weight: FontWeight) -> usize {
    let font = get_font(weight);
    if let Some(lm) = font.horizontal_line_metrics(size_px) {
        (lm.ascent - lm.descent).ceil().max(1.0) as usize
    } else {
        size_px.ceil().max(1.0) as usize
    }
}

#[inline(always)]
fn blend_pixel(dst: &mut [u8], color: [u8; 3], alpha: u8) {
    if alpha == 0 {
        return;
    }
    if alpha == 255 {
        dst[0] = color[0];
        dst[1] = color[1];
        dst[2] = color[2];
        return;
    }
    let a = alpha as u16;
    let inv = 255 - a;
    dst[0] = ((color[0] as u16 * a + dst[0] as u16 * inv + 127) / 255) as u8;
    dst[1] = ((color[1] as u16 * a + dst[1] as u16 * inv + 127) / 255) as u8;
    dst[2] = ((color[2] as u16 * a + dst[2] as u16 * inv + 127) / 255) as u8;
}

/// Draw crisp anti-aliased text into an RGB band buffer spanning global rows
/// `[band_y0, band_y0 + band_h)`, clipped strictly to horizontal pixels `[clip_x0, clip_x1)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_in_band(
    band_rgb: &mut [u8],
    img_w: usize,
    band_y0: usize,
    band_h: usize,
    text: &str,
    x0: usize,
    y0: usize,
    clip_x0: usize,
    clip_x1: usize,
    size_px: f32,
    weight: FontWeight,
    color: [u8; 3],
) {
    let font = get_font(weight);
    let line_h = text_height_px(size_px, weight) + 4;
    let band_y1 = band_y0 + band_h;
    if y0 >= band_y1 || y0 + line_h <= band_y0 || clip_x0 >= clip_x1 {
        return;
    }

    let max_x = clip_x1.min(img_w) as i32;
    let min_x = clip_x0 as i32;
    let baseline = y0 as f32 + ascent_px(font, size_px);

    let mut pen_x = x0 as f32;
    let mut prev: Option<char> = None;

    for ch in text.chars() {
        if let Some(p) = prev {
            if let Some(kern) = font.horizontal_kern(p, ch, size_px) {
                pen_x += kern;
            }
        }
        let (metrics, bitmap) = font.rasterize(ch, size_px);
        let gx0 = (pen_x + metrics.xmin as f32).round() as i32;
        let gy0 = (baseline - metrics.height as f32 - metrics.ymin as f32).round() as i32;
        let gw = metrics.width as i32;
        let gh = metrics.height as i32;

        if gw > 0 && gh > 0 {
            let y_start = gy0.max(band_y0 as i32);
            let y_end = (gy0 + gh).min(band_y1 as i32);
            let x_start = gx0.max(min_x);
            let x_end = (gx0 + gw).min(max_x);

            if y_start < y_end && x_start < x_end {
                for py in y_start..y_end {
                    let row_in_glyph = (py - gy0) as usize;
                    let ly = (py as usize) - band_y0;
                    let row_off = ly * img_w;
                    let glyph_row_off = row_in_glyph * metrics.width;
                    for px in x_start..x_end {
                        let col_in_glyph = (px - gx0) as usize;
                        let alpha = bitmap[glyph_row_off + col_in_glyph];
                        if alpha > 0 {
                            let idx = (row_off + px as usize) * 3;
                            blend_pixel(&mut band_rgb[idx..idx + 3], color, alpha);
                        }
                    }
                }
            }
        }

        pen_x += metrics.advance_width;
        prev = Some(ch);
    }
}

/// Measure badge dimensions `(width, height)` including padding around `text`.
pub fn badge_size_px(
    text: &str,
    size_px: f32,
    weight: FontWeight,
    pad_x: usize,
    pad_y: usize,
) -> (usize, usize) {
    let tw = text_width_px(text, size_px, weight);
    let th = text_height_px(size_px, weight);
    (tw + pad_x * 2, th + pad_y * 2)
}

/// Draw a subtle CAD pill/badge (translucent background + hairline border + anti-aliased text)
/// clipped to `[clip_x0, clip_x1)` within the current raster band.
#[allow(clippy::too_many_arguments)]
pub fn draw_badge_in_band(
    band_rgb: &mut [u8],
    img_w: usize,
    band_y0: usize,
    band_h: usize,
    text: &str,
    x0: usize,
    y0: usize,
    clip_x0: usize,
    clip_x1: usize,
    size_px: f32,
    weight: FontWeight,
    pad_x: usize,
    pad_y: usize,
    text_color: [u8; 3],
    bg_color: [u8; 3],
    bg_alpha: u8,
    border_color: [u8; 3],
) {
    let (bw, bh) = badge_size_px(text, size_px, weight, pad_x, pad_y);
    let band_y1 = band_y0 + band_h;
    if y0 >= band_y1 || y0 + bh <= band_y0 || clip_x0 >= clip_x1 {
        return;
    }

    let rx0 = x0;
    let ry0 = y0;
    let rx1 = x0 + bw;
    let ry1 = y0 + bh;

    let y_start = ry0.max(band_y0);
    let y_end = ry1.min(band_y1);
    let x_start = rx0.max(clip_x0);
    let x_end = rx1.min(clip_x1.min(img_w));

    for py in y_start..y_end {
        let ly = py - band_y0;
        let row_off = ly * img_w;
        let is_top = py == ry0;
        let is_bot = py + 1 == ry1;
        for px in x_start..x_end {
            let is_left = px == rx0;
            let is_right = px + 1 == rx1;
            // Trim 1px outer corners for a refined CAD tag feel.
            if (is_top || is_bot) && (is_left || is_right) {
                continue;
            }
            let idx = (row_off + px) * 3;
            if is_top || is_bot || is_left || is_right {
                blend_pixel(&mut band_rgb[idx..idx + 3], border_color, 210);
            } else {
                blend_pixel(&mut band_rgb[idx..idx + 3], bg_color, bg_alpha);
            }
        }
    }

    draw_text_in_band(
        band_rgb,
        img_w,
        band_y0,
        band_h,
        text,
        x0 + pad_x,
        y0 + pad_y,
        clip_x0,
        clip_x1,
        size_px,
        weight,
        text_color,
    );
}
