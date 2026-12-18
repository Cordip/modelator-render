//! Original pure-Rust geometric CAD monospace vector font ("Modelator Mono").
//!
//! Zero external font files, zero third-party font licenses, and zero extra crate
//! dependencies. Glyphs are defined as clean geometric stroke primitives (line
//! segments, quadratic curves, and dots) rasterized analytically via signed-distance
//! coverage with smooth subpixel anti-aliasing for both Regular and Bold weights.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontWeight {
    Regular,
    Bold,
}

#[derive(Clone, Copy)]
enum Prim {
    /// Line segment from `(x0, y0)` to `(x1, y1)` in normalized cell coordinates
    /// (`x in [0, 10]`, `y in [0, 14]`, cap top = `2.0`, baseline = `12.0`).
    Seg(f32, f32, f32, f32),
    /// Quadratic Bezier curve from `(x0, y0)` via `(cx, cy)` to `(x1, y1)`.
    Quad(f32, f32, f32, f32, f32, f32),
    /// Circular dot at `(cx, cy)` with radius multiplier `r_mult` relative to stroke radius.
    Dot(f32, f32, f32),
}

use Prim::{Dot, Quad, Seg};

const CELL_W: f32 = 10.0;
const CELL_H: f32 = 14.0;
const ADVANCE_RATIO: f32 = 0.62;

#[inline]
fn glyph_prims(ch: char) -> &'static [Prim] {
    match ch {
        ' ' => &[],
        '0' => &[
            Quad(5.0, 2.0, 1.5, 2.0, 1.5, 7.0),
            Quad(1.5, 7.0, 1.5, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 8.5, 12.0, 8.5, 7.0),
            Quad(8.5, 7.0, 8.5, 2.0, 5.0, 2.0),
            Seg(2.7, 10.1, 7.3, 3.9),
        ],
        '1' => &[
            Seg(2.8, 4.0, 5.3, 2.0),
            Seg(5.3, 2.0, 5.3, 12.0),
            Seg(2.5, 12.0, 8.0, 12.0),
        ],
        '2' => &[
            Quad(1.8, 4.4, 2.2, 2.0, 5.1, 2.0),
            Quad(5.1, 2.0, 8.2, 2.0, 8.2, 4.6),
            Quad(8.2, 4.6, 8.2, 6.4, 5.8, 8.2),
            Seg(5.8, 8.2, 1.7, 12.0),
            Seg(1.7, 12.0, 8.5, 12.0),
        ],
        '3' => &[
            Quad(2.0, 3.8, 2.5, 2.0, 5.1, 2.0),
            Quad(5.1, 2.0, 8.1, 2.0, 8.1, 4.4),
            Quad(8.1, 4.4, 8.1, 6.7, 4.6, 6.8),
            Quad(4.6, 6.8, 8.4, 6.9, 8.4, 9.5),
            Quad(8.4, 9.5, 8.4, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 2.3, 12.0, 1.8, 10.1),
        ],
        '4' => &[
            Seg(6.8, 12.0, 6.8, 2.0),
            Seg(6.8, 2.0, 1.5, 8.9),
            Seg(1.5, 8.9, 8.7, 8.9),
        ],
        '5' => &[
            Seg(8.0, 2.0, 2.4, 2.0),
            Seg(2.4, 2.0, 2.1, 6.6),
            Quad(2.1, 6.6, 3.3, 5.6, 5.2, 5.6),
            Quad(5.2, 5.6, 8.4, 5.6, 8.4, 8.8),
            Quad(8.4, 8.8, 8.4, 12.0, 4.9, 12.0),
            Quad(4.9, 12.0, 2.3, 12.0, 1.8, 10.2),
        ],
        '6' => &[
            Quad(7.8, 3.3, 7.0, 2.0, 5.2, 2.0),
            Quad(5.2, 2.0, 1.7, 2.0, 1.7, 7.5),
            Quad(1.7, 7.5, 1.7, 12.0, 5.2, 12.0),
            Quad(5.2, 12.0, 8.4, 12.0, 8.4, 9.0),
            Quad(8.4, 9.0, 8.4, 6.0, 5.2, 6.0),
            Quad(5.2, 6.0, 2.2, 6.0, 1.8, 8.2),
        ],
        '7' => &[Seg(1.7, 2.0, 8.5, 2.0), Seg(8.5, 2.0, 3.8, 12.0)],
        '8' => &[
            Quad(5.0, 2.0, 2.1, 2.0, 2.1, 4.3),
            Quad(2.1, 4.3, 2.1, 6.6, 5.0, 6.6),
            Quad(5.0, 6.6, 7.9, 6.6, 7.9, 4.3),
            Quad(7.9, 4.3, 7.9, 2.0, 5.0, 2.0),
            Quad(5.0, 6.6, 1.7, 6.6, 1.7, 9.3),
            Quad(1.7, 9.3, 1.7, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 8.3, 12.0, 8.3, 9.3),
            Quad(8.3, 9.3, 8.3, 6.6, 5.0, 6.6),
        ],
        '9' => &[
            Quad(2.2, 10.7, 3.0, 12.0, 4.8, 12.0),
            Quad(4.8, 12.0, 8.3, 12.0, 8.3, 6.5),
            Quad(8.3, 6.5, 8.3, 2.0, 4.8, 2.0),
            Quad(4.8, 2.0, 1.6, 2.0, 1.6, 5.0),
            Quad(1.6, 5.0, 1.6, 8.0, 4.8, 8.0),
            Quad(4.8, 8.0, 7.8, 8.0, 8.2, 5.8),
        ],
        'A' => &[
            Seg(1.4, 12.0, 5.0, 2.0),
            Seg(5.0, 2.0, 8.6, 12.0),
            Seg(2.6, 8.8, 7.4, 8.8),
        ],
        'B' => &[
            Seg(2.0, 2.0, 2.0, 12.0),
            Seg(2.0, 2.0, 5.5, 2.0),
            Quad(5.5, 2.0, 8.1, 2.0, 8.1, 4.4),
            Quad(8.1, 4.4, 8.1, 6.7, 5.3, 6.7),
            Seg(2.0, 6.7, 5.6, 6.7),
            Quad(5.6, 6.7, 8.5, 6.7, 8.5, 9.4),
            Quad(8.5, 9.4, 8.5, 12.0, 5.6, 12.0),
            Seg(2.0, 12.0, 5.6, 12.0),
        ],
        'C' => &[
            Quad(8.3, 4.1, 7.5, 2.0, 5.2, 2.0),
            Quad(5.2, 2.0, 1.6, 2.0, 1.6, 7.0),
            Quad(1.6, 7.0, 1.6, 12.0, 5.2, 12.0),
            Quad(5.2, 12.0, 7.5, 12.0, 8.3, 9.9),
        ],
        'D' => &[
            Seg(2.0, 2.0, 2.0, 12.0),
            Seg(2.0, 2.0, 4.8, 2.0),
            Quad(4.8, 2.0, 8.5, 2.0, 8.5, 7.0),
            Quad(8.5, 7.0, 8.5, 12.0, 4.8, 12.0),
            Seg(2.0, 12.0, 4.8, 12.0),
        ],
        'E' => &[
            Seg(8.1, 2.0, 2.1, 2.0),
            Seg(2.1, 2.0, 2.1, 12.0),
            Seg(2.1, 12.0, 8.2, 12.0),
            Seg(2.1, 6.8, 7.1, 6.8),
        ],
        'F' => &[
            Seg(8.2, 2.0, 2.1, 2.0),
            Seg(2.1, 2.0, 2.1, 12.0),
            Seg(2.1, 6.9, 7.2, 6.9),
        ],
        'G' => &[
            Quad(8.2, 4.0, 7.4, 2.0, 5.2, 2.0),
            Quad(5.2, 2.0, 1.6, 2.0, 1.6, 7.0),
            Quad(1.6, 7.0, 1.6, 12.0, 5.2, 12.0),
            Quad(5.2, 12.0, 8.3, 12.0, 8.3, 8.8),
            Seg(8.3, 8.8, 8.3, 7.2),
            Seg(5.4, 7.2, 8.3, 7.2),
        ],
        'H' => &[
            Seg(2.0, 2.0, 2.0, 12.0),
            Seg(8.0, 2.0, 8.0, 12.0),
            Seg(2.0, 6.8, 8.0, 6.8),
        ],
        'I' => &[
            Seg(2.8, 2.0, 7.2, 2.0),
            Seg(5.0, 2.0, 5.0, 12.0),
            Seg(2.8, 12.0, 7.2, 12.0),
        ],
        'J' => &[
            Seg(3.2, 2.0, 7.8, 2.0),
            Seg(6.6, 2.0, 6.6, 9.2),
            Quad(6.6, 9.2, 6.6, 12.0, 4.2, 12.0),
            Quad(4.2, 12.0, 2.2, 12.0, 1.8, 10.1),
        ],
        'K' => &[
            Seg(2.0, 2.0, 2.0, 12.0),
            Seg(8.2, 2.0, 2.3, 7.4),
            Seg(4.1, 5.8, 8.4, 12.0),
        ],
        'L' => &[Seg(2.2, 2.0, 2.2, 12.0), Seg(2.2, 12.0, 8.3, 12.0)],
        'M' => &[
            Seg(1.5, 12.0, 1.5, 2.0),
            Seg(1.5, 2.0, 5.0, 8.2),
            Seg(5.0, 8.2, 8.5, 2.0),
            Seg(8.5, 2.0, 8.5, 12.0),
        ],
        'N' => &[
            Seg(1.9, 12.0, 1.9, 2.0),
            Seg(1.9, 2.0, 8.1, 12.0),
            Seg(8.1, 12.0, 8.1, 2.0),
        ],
        'O' => &[
            Quad(5.0, 2.0, 1.5, 2.0, 1.5, 7.0),
            Quad(1.5, 7.0, 1.5, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 8.5, 12.0, 8.5, 7.0),
            Quad(8.5, 7.0, 8.5, 2.0, 5.0, 2.0),
        ],
        'P' => &[
            Seg(2.1, 12.0, 2.1, 2.0),
            Seg(2.1, 2.0, 5.6, 2.0),
            Quad(5.6, 2.0, 8.4, 2.0, 8.4, 4.7),
            Quad(8.4, 4.7, 8.4, 7.4, 5.6, 7.4),
            Seg(2.1, 7.4, 5.6, 7.4),
        ],
        'Q' => &[
            Quad(5.0, 2.0, 1.5, 2.0, 1.5, 7.0),
            Quad(1.5, 7.0, 1.5, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 8.5, 12.0, 8.5, 7.0),
            Quad(8.5, 7.0, 8.5, 2.0, 5.0, 2.0),
            Seg(5.8, 9.6, 8.7, 12.7),
        ],
        'R' => &[
            Seg(2.1, 12.0, 2.1, 2.0),
            Seg(2.1, 2.0, 5.6, 2.0),
            Quad(5.6, 2.0, 8.3, 2.0, 8.3, 4.6),
            Quad(8.3, 4.6, 8.3, 7.2, 5.6, 7.2),
            Seg(2.1, 7.2, 5.6, 7.2),
            Seg(5.4, 7.2, 8.4, 12.0),
        ],
        'S' => &[
            Quad(8.0, 3.8, 7.5, 2.0, 5.0, 2.0),
            Quad(5.0, 2.0, 1.9, 2.0, 1.9, 4.4),
            Quad(1.9, 4.4, 1.9, 6.4, 5.1, 6.9),
            Quad(5.1, 6.9, 8.4, 7.4, 8.4, 9.6),
            Quad(8.4, 9.6, 8.4, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 2.3, 12.0, 1.7, 10.1),
        ],
        'T' => &[Seg(1.3, 2.0, 8.7, 2.0), Seg(5.0, 2.0, 5.0, 12.0)],
        'U' => &[
            Seg(1.9, 2.0, 1.9, 8.6),
            Quad(1.9, 8.6, 1.9, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 8.1, 12.0, 8.1, 8.6),
            Seg(8.1, 8.6, 8.1, 2.0),
        ],
        'V' => &[Seg(1.5, 2.0, 5.0, 12.0), Seg(5.0, 12.0, 8.5, 2.0)],
        'W' => &[
            Seg(1.1, 2.0, 2.8, 12.0),
            Seg(2.8, 12.0, 5.0, 5.2),
            Seg(5.0, 5.2, 7.2, 12.0),
            Seg(7.2, 12.0, 8.9, 2.0),
        ],
        'X' => &[Seg(1.7, 2.0, 8.3, 12.0), Seg(8.3, 2.0, 1.7, 12.0)],
        'Y' => &[
            Seg(1.6, 2.0, 5.0, 7.2),
            Seg(8.4, 2.0, 5.0, 7.2),
            Seg(5.0, 7.2, 5.0, 12.0),
        ],
        'Z' => &[
            Seg(1.7, 2.0, 8.3, 2.0),
            Seg(8.3, 2.0, 1.7, 12.0),
            Seg(1.7, 12.0, 8.4, 12.0),
        ],
        'a' => &[
            Quad(2.3, 6.4, 3.0, 5.3, 5.0, 5.3),
            Quad(5.0, 5.3, 7.8, 5.3, 7.8, 7.6),
            Seg(7.8, 7.6, 7.8, 12.0),
            Quad(7.8, 8.2, 2.0, 7.9, 2.0, 10.1),
            Quad(2.0, 10.1, 2.0, 12.0, 4.7, 12.0),
            Quad(4.7, 12.0, 7.0, 12.0, 7.8, 10.5),
        ],
        'b' => &[
            Seg(2.1, 1.8, 2.1, 12.0),
            Quad(2.1, 6.8, 3.1, 5.3, 5.2, 5.3),
            Quad(5.2, 5.3, 8.2, 5.3, 8.2, 8.7),
            Quad(8.2, 8.7, 8.2, 12.0, 5.2, 12.0),
            Quad(5.2, 12.0, 3.1, 12.0, 2.1, 10.6),
        ],
        'c' => &[
            Quad(8.0, 6.7, 7.2, 5.3, 5.1, 5.3),
            Quad(5.1, 5.3, 2.0, 5.3, 2.0, 8.7),
            Quad(2.0, 8.7, 2.0, 12.0, 5.1, 12.0),
            Quad(5.1, 12.0, 7.3, 12.0, 8.0, 10.6),
        ],
        'd' => &[
            Seg(7.9, 1.8, 7.9, 12.0),
            Quad(7.9, 6.8, 6.9, 5.3, 4.8, 5.3),
            Quad(4.8, 5.3, 1.8, 5.3, 1.8, 8.7),
            Quad(1.8, 8.7, 1.8, 12.0, 4.8, 12.0),
            Quad(4.8, 12.0, 6.9, 12.0, 7.9, 10.6),
        ],
        'e' => &[
            Seg(2.0, 8.5, 8.1, 8.5),
            Quad(8.1, 8.5, 8.1, 5.3, 5.1, 5.3),
            Quad(5.1, 5.3, 1.9, 5.3, 1.9, 8.7),
            Quad(1.9, 8.7, 1.9, 12.0, 5.2, 12.0),
            Quad(5.2, 12.0, 7.2, 12.0, 7.9, 11.0),
        ],
        'f' => &[
            Quad(7.6, 2.1, 4.4, 1.6, 4.4, 4.3),
            Seg(4.4, 4.3, 4.4, 12.0),
            Seg(2.2, 5.6, 7.4, 5.6),
        ],
        'g' => &[
            Seg(7.9, 5.3, 7.9, 11.9),
            Quad(7.9, 11.9, 7.9, 14.0, 4.9, 14.0),
            Quad(4.9, 14.0, 2.9, 14.0, 2.2, 13.0),
            Quad(7.9, 6.7, 6.9, 5.3, 4.8, 5.3),
            Quad(4.8, 5.3, 1.9, 5.3, 1.9, 8.6),
            Quad(1.9, 8.6, 1.9, 11.8, 4.8, 11.8),
            Quad(4.8, 11.8, 6.9, 11.8, 7.9, 10.4),
        ],
        'h' => &[
            Seg(2.1, 1.8, 2.1, 12.0),
            Quad(2.1, 6.9, 3.2, 5.3, 5.4, 5.3),
            Quad(5.4, 5.3, 7.9, 5.3, 7.9, 7.8),
            Seg(7.9, 7.8, 7.9, 12.0),
        ],
        'i' => &[
            Dot(5.0, 2.8, 1.25),
            Seg(3.2, 5.4, 5.2, 5.4),
            Seg(5.2, 5.4, 5.2, 12.0),
            Seg(2.8, 12.0, 7.4, 12.0),
        ],
        'j' => &[
            Dot(5.8, 2.8, 1.25),
            Seg(3.4, 5.4, 5.8, 5.4),
            Seg(5.8, 5.4, 5.8, 12.0),
            Quad(5.8, 12.0, 5.8, 14.0, 3.6, 14.0),
            Seg(3.6, 14.0, 2.4, 13.8),
        ],
        'k' => &[
            Seg(2.1, 1.8, 2.1, 12.0),
            Seg(7.8, 5.3, 2.3, 9.2),
            Seg(4.0, 8.0, 8.1, 12.0),
        ],
        'l' => &[
            Seg(3.2, 2.0, 5.2, 2.0),
            Seg(5.2, 2.0, 5.2, 12.0),
            Seg(2.8, 12.0, 7.6, 12.0),
        ],
        'm' => &[
            Seg(1.2, 5.3, 1.2, 12.0),
            Quad(1.2, 6.7, 2.1, 5.3, 3.4, 5.3),
            Quad(3.4, 5.3, 5.0, 5.3, 5.0, 7.4),
            Seg(5.0, 7.4, 5.0, 12.0),
            Quad(5.0, 6.7, 5.9, 5.3, 7.2, 5.3),
            Quad(7.2, 5.3, 8.8, 5.3, 8.8, 7.4),
            Seg(8.8, 7.4, 8.8, 12.0),
        ],
        'n' => &[
            Seg(2.1, 5.3, 2.1, 12.0),
            Quad(2.1, 6.9, 3.2, 5.3, 5.4, 5.3),
            Quad(5.4, 5.3, 7.9, 5.3, 7.9, 7.8),
            Seg(7.9, 7.8, 7.9, 12.0),
        ],
        'o' => &[
            Quad(5.0, 5.3, 1.9, 5.3, 1.9, 8.65),
            Quad(1.9, 8.65, 1.9, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 8.1, 12.0, 8.1, 8.65),
            Quad(8.1, 8.65, 8.1, 5.3, 5.0, 5.3),
        ],
        'p' => &[
            Seg(2.1, 5.3, 2.1, 14.0),
            Quad(2.1, 6.8, 3.1, 5.3, 5.2, 5.3),
            Quad(5.2, 5.3, 8.2, 5.3, 8.2, 8.6),
            Quad(8.2, 8.6, 8.2, 11.9, 5.2, 11.9),
            Quad(5.2, 11.9, 3.1, 11.9, 2.1, 10.5),
        ],
        'q' => &[
            Seg(7.9, 5.3, 7.9, 14.0),
            Quad(7.9, 6.8, 6.9, 5.3, 4.8, 5.3),
            Quad(4.8, 5.3, 1.8, 5.3, 1.8, 8.6),
            Quad(1.8, 8.6, 1.8, 11.9, 4.8, 11.9),
            Quad(4.8, 11.9, 6.9, 11.9, 7.9, 10.5),
        ],
        'r' => &[
            Seg(2.5, 5.3, 2.5, 12.0),
            Quad(2.5, 7.4, 3.6, 5.3, 6.5, 5.3),
            Seg(6.5, 5.3, 8.0, 5.6),
        ],
        's' => &[
            Quad(7.7, 6.5, 7.1, 5.3, 5.0, 5.3),
            Quad(5.0, 5.3, 2.2, 5.3, 2.2, 7.0),
            Quad(2.2, 7.0, 2.2, 8.3, 5.1, 8.7),
            Quad(5.1, 8.7, 8.0, 9.1, 8.0, 10.4),
            Quad(8.0, 10.4, 8.0, 12.0, 5.0, 12.0),
            Quad(5.0, 12.0, 2.6, 12.0, 2.0, 10.7),
        ],
        't' => &[
            Seg(4.5, 2.8, 4.5, 10.2),
            Quad(4.5, 10.2, 4.5, 12.0, 6.7, 12.0),
            Seg(6.7, 12.0, 7.9, 11.8),
            Seg(2.2, 5.5, 7.5, 5.5),
        ],
        'u' => &[
            Seg(2.1, 5.3, 2.1, 9.5),
            Quad(2.1, 9.5, 2.1, 12.0, 4.7, 12.0),
            Quad(4.7, 12.0, 6.8, 12.0, 7.9, 10.4),
            Seg(7.9, 5.3, 7.9, 12.0),
        ],
        'v' => &[Seg(1.7, 5.3, 5.0, 12.0), Seg(5.0, 12.0, 8.3, 5.3)],
        'w' => &[
            Seg(1.1, 5.3, 2.8, 12.0),
            Seg(2.8, 12.0, 5.0, 6.8),
            Seg(5.0, 6.8, 7.2, 12.0),
            Seg(7.2, 12.0, 8.9, 5.3),
        ],
        'x' => &[Seg(1.9, 5.3, 8.1, 12.0), Seg(8.1, 5.3, 1.9, 12.0)],
        'y' => &[
            Seg(1.8, 5.3, 5.1, 11.7),
            Seg(8.2, 5.3, 3.9, 13.7),
            Seg(3.9, 13.7, 2.3, 14.0),
        ],
        'z' => &[
            Seg(2.0, 5.3, 8.0, 5.3),
            Seg(8.0, 5.3, 2.0, 12.0),
            Seg(2.0, 12.0, 8.1, 12.0),
        ],
        '.' => &[Dot(5.0, 11.4, 1.35)],
        ',' => &[Dot(5.2, 11.1, 1.2), Seg(5.3, 11.4, 4.0, 13.5)],
        ':' => &[Dot(5.0, 6.2, 1.3), Dot(5.0, 11.2, 1.3)],
        ';' => &[
            Dot(5.0, 6.2, 1.3),
            Dot(5.0, 11.0, 1.2),
            Seg(5.1, 11.3, 3.8, 13.4),
        ],
        '!' => &[Seg(5.0, 2.0, 5.0, 8.8), Dot(5.0, 11.4, 1.35)],
        '?' => &[
            Quad(2.4, 4.0, 2.8, 2.0, 5.2, 2.0),
            Quad(5.2, 2.0, 7.9, 2.0, 7.9, 4.3),
            Quad(7.9, 4.3, 7.9, 6.0, 5.3, 7.0),
            Seg(5.3, 7.0, 5.0, 8.9),
            Dot(5.0, 11.4, 1.35),
        ],
        '-' | '\u{2013}' | '\u{2014}' => &[Seg(2.0, 7.4, 8.0, 7.4)],
        '_' => &[Seg(1.2, 12.8, 8.8, 12.8)],
        '+' => &[Seg(1.8, 7.4, 8.2, 7.4), Seg(5.0, 4.2, 5.0, 10.6)],
        '=' => &[Seg(1.8, 5.8, 8.2, 5.8), Seg(1.8, 9.0, 8.2, 9.0)],
        '/' => &[Seg(2.4, 12.4, 7.6, 1.8)],
        '\\' => &[Seg(2.4, 1.8, 7.6, 12.4)],
        '|' => &[Seg(5.0, 1.4, 5.0, 13.2)],
        '(' => &[
            Quad(6.8, 1.6, 3.2, 4.4, 3.2, 7.2),
            Quad(3.2, 7.2, 3.2, 10.0, 6.8, 12.8),
        ],
        ')' => &[
            Quad(3.2, 1.6, 6.8, 4.4, 6.8, 7.2),
            Quad(6.8, 7.2, 6.8, 10.0, 3.2, 12.8),
        ],
        '[' => &[
            Seg(6.8, 1.8, 3.6, 1.8),
            Seg(3.6, 1.8, 3.6, 12.8),
            Seg(3.6, 12.8, 6.8, 12.8),
        ],
        ']' => &[
            Seg(3.2, 1.8, 6.4, 1.8),
            Seg(6.4, 1.8, 6.4, 12.8),
            Seg(6.4, 12.8, 3.2, 12.8),
        ],
        '{' => &[
            Quad(6.8, 1.8, 4.6, 1.8, 4.6, 4.4),
            Quad(4.6, 4.4, 4.6, 7.2, 2.8, 7.2),
            Quad(2.8, 7.2, 4.6, 7.2, 4.6, 10.0),
            Quad(4.6, 10.0, 4.6, 12.8, 6.8, 12.8),
        ],
        '}' => &[
            Quad(3.2, 1.8, 5.4, 1.8, 5.4, 4.4),
            Quad(5.4, 4.4, 5.4, 7.2, 7.2, 7.2),
            Quad(7.2, 7.2, 5.4, 7.2, 5.4, 10.0),
            Quad(5.4, 10.0, 5.4, 12.8, 3.2, 12.8),
        ],
        '<' => &[Seg(7.8, 3.8, 2.2, 7.4), Seg(2.2, 7.4, 7.8, 11.0)],
        '>' => &[Seg(2.2, 3.8, 7.8, 7.4), Seg(7.8, 7.4, 2.2, 11.0)],
        '*' => &[
            Seg(5.0, 3.6, 5.0, 10.0),
            Seg(2.2, 5.2, 7.8, 8.4),
            Seg(7.8, 5.2, 2.2, 8.4),
        ],
        '#' => &[
            Seg(3.6, 2.2, 2.6, 12.0),
            Seg(7.4, 2.2, 6.4, 12.0),
            Seg(1.4, 5.4, 8.8, 5.4),
            Seg(1.2, 8.8, 8.6, 8.8),
        ],
        '%' => &[
            Seg(2.2, 12.0, 7.8, 2.2),
            Quad(2.8, 2.2, 1.2, 2.2, 1.2, 4.0),
            Quad(1.2, 4.0, 1.2, 5.8, 2.8, 5.8),
            Quad(2.8, 5.8, 4.4, 5.8, 4.4, 4.0),
            Quad(4.4, 4.0, 4.4, 2.2, 2.8, 2.2),
            Quad(7.2, 8.4, 5.6, 8.4, 5.6, 10.2),
            Quad(5.6, 10.2, 5.6, 12.0, 7.2, 12.0),
            Quad(7.2, 12.0, 8.8, 12.0, 8.8, 10.2),
            Quad(8.8, 10.2, 8.8, 8.4, 7.2, 8.4),
        ],
        '\'' => &[Seg(5.0, 2.0, 4.8, 5.0)],
        '"' => &[Seg(3.6, 2.0, 3.5, 5.0), Seg(6.5, 2.0, 6.4, 5.0)],
        '`' => &[Seg(3.8, 2.0, 6.0, 4.2)],
        '^' => &[Seg(2.2, 5.6, 5.0, 2.2), Seg(5.0, 2.2, 7.8, 5.6)],
        '~' => &[
            Quad(1.5, 7.8, 3.2, 5.4, 5.0, 7.4),
            Quad(5.0, 7.4, 6.8, 9.4, 8.5, 7.0),
        ],
        '@' => &[
            Quad(6.5, 6.2, 6.2, 5.0, 4.8, 5.0),
            Quad(4.8, 5.0, 3.0, 5.0, 3.0, 7.4),
            Quad(3.0, 7.4, 3.0, 9.6, 4.8, 9.6),
            Quad(4.8, 9.6, 6.5, 9.6, 6.6, 7.4),
            Seg(6.6, 5.0, 6.6, 9.2),
            Quad(6.6, 9.2, 8.6, 9.8, 8.6, 6.8),
            Quad(8.6, 6.8, 8.6, 2.4, 5.0, 2.4),
            Quad(5.0, 2.4, 1.4, 2.4, 1.4, 7.2),
            Quad(1.4, 7.2, 1.4, 12.0, 5.4, 12.0),
            Seg(5.4, 12.0, 7.6, 11.7),
        ],
        '$' => &[
            Seg(5.0, 1.2, 5.0, 13.0),
            Quad(7.8, 4.0, 7.2, 2.4, 5.0, 2.4),
            Quad(5.0, 2.4, 2.1, 2.4, 2.1, 4.6),
            Quad(2.1, 4.6, 2.1, 6.5, 5.0, 7.0),
            Quad(5.0, 7.0, 8.1, 7.5, 8.1, 9.6),
            Quad(8.1, 9.6, 8.1, 11.8, 5.0, 11.8),
            Quad(5.0, 11.8, 2.4, 11.8, 1.9, 10.0),
        ],
        '&' => &[
            Seg(8.4, 12.0, 2.6, 5.4),
            Quad(2.6, 5.4, 2.1, 2.2, 4.7, 2.2),
            Quad(4.7, 2.2, 7.0, 2.2, 6.8, 4.3),
            Quad(6.8, 4.3, 6.6, 5.9, 2.2, 8.1),
            Quad(2.2, 8.1, 1.5, 12.0, 4.8, 12.0),
            Quad(4.8, 12.0, 7.2, 12.0, 8.4, 8.2),
        ],
        // Engineering symbols commonly used in CAD labels
        '\u{00D7}' => &[Seg(2.2, 4.6, 7.8, 10.2), Seg(7.8, 4.6, 2.2, 10.2)], // ×
        '\u{00B7}' => &[Dot(5.0, 7.4, 1.4)],                                 // ·
        '\u{00B0}' => &[
            // °
            Quad(5.0, 2.2, 3.0, 2.2, 3.0, 4.0),
            Quad(3.0, 4.0, 3.0, 5.8, 5.0, 5.8),
            Quad(5.0, 5.8, 7.0, 5.8, 7.0, 4.0),
            Quad(7.0, 4.0, 7.0, 2.2, 5.0, 2.2),
        ],
        '\u{00B1}' => &[
            // ±
            Seg(2.0, 6.2, 8.0, 6.2),
            Seg(5.0, 3.2, 5.0, 9.2),
            Seg(2.0, 11.4, 8.0, 11.4),
        ],
        _ => &[
            // Unknown glyph: neat CAD replacement box
            Seg(2.0, 2.4, 8.0, 2.4),
            Seg(8.0, 2.4, 8.0, 11.8),
            Seg(8.0, 11.8, 2.0, 11.8),
            Seg(2.0, 11.8, 2.0, 2.4),
        ],
    }
}

#[inline(always)]
fn advance_px(size_px: f32) -> f32 {
    (size_px.max(1.0) * ADVANCE_RATIO).max(1.0)
}

#[inline(always)]
fn stroke_radius_px(size_px: f32, weight: FontWeight) -> f32 {
    let s = size_px.max(1.0);
    match weight {
        FontWeight::Regular => (s * 0.048).max(0.54),
        FontWeight::Bold => (s * 0.072).max(0.80),
    }
}

/// Horizontal pixel width of `text` rendered at `size_px`.
pub fn text_width_px(text: &str, size_px: f32, _weight: FontWeight) -> usize {
    let count = text.chars().count();
    if count == 0 {
        return 0;
    }
    (count as f32 * advance_px(size_px)).ceil().max(0.0) as usize
}

/// Tight cap/line pixel height of `text` rendered at `size_px`.
pub fn text_height_px(size_px: f32, _weight: FontWeight) -> usize {
    (size_px.max(1.0) * 0.92).ceil().max(1.0) as usize
}

#[inline(always)]
fn dist_sq_point_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let len_sq = vx * vx + vy * vy;
    let t = if len_sq > 1e-8 {
        ((wx * vx + wy * vy) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = wx - vx * t;
    let dy = wy - vy * t;
    dx * dx + dy * dy
}

/// Flatten a glyph's primitives into pixel-space line segments and dots once per glyph.
fn flatten_glyph(
    prims: &[Prim],
    ox: f32,
    oy: f32,
    sx: f32,
    sy: f32,
    segs_out: &mut Vec<[f32; 4]>,
    dots_out: &mut Vec<[f32; 3]>,
) {
    segs_out.clear();
    dots_out.clear();
    const QUAD_STEPS: usize = 6;
    for &p in prims {
        match p {
            Seg(x0, y0, x1, y1) => {
                segs_out.push([ox + x0 * sx, oy + y0 * sy, ox + x1 * sx, oy + y1 * sy]);
            }
            Quad(x0, y0, cx, cy, x1, y1) => {
                let mut px0 = ox + x0 * sx;
                let mut py0 = oy + y0 * sy;
                for step in 1..=QUAD_STEPS {
                    let t = step as f32 / QUAD_STEPS as f32;
                    let mt = 1.0 - t;
                    let qx = mt * mt * x0 + 2.0 * mt * t * cx + t * t * x1;
                    let qy = mt * mt * y0 + 2.0 * mt * t * cy + t * t * y1;
                    let px1 = ox + qx * sx;
                    let py1 = oy + qy * sy;
                    segs_out.push([px0, py0, px1, py1]);
                    px0 = px1;
                    py0 = py1;
                }
            }
            Dot(cx, cy, r_mult) => {
                dots_out.push([ox + cx * sx, oy + cy * sy, r_mult]);
            }
        }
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
    let s = size_px.max(1.0);
    let line_h = text_height_px(s, weight);
    let band_y1 = band_y0 + band_h;
    if y0 >= band_y1 || y0 + line_h + 4 <= band_y0 || clip_x0 >= clip_x1 {
        return;
    }

    let adv = advance_px(s);
    let sx = adv / CELL_W;
    let sy = (s * 0.92) / CELL_H;
    let radius = stroke_radius_px(s, weight);
    let aa_half = 0.55f32;
    let inv_aa_span = 1.0 / (2.0 * aa_half);
    let margin = (radius + aa_half + 1.0).ceil() as i32;

    let min_x = clip_x0 as i32;
    let max_x = clip_x1.min(img_w) as i32;
    let oy = y0 as f32;

    let mut segs: Vec<[f32; 4]> = Vec::with_capacity(32);
    let mut dots: Vec<[f32; 3]> = Vec::with_capacity(4);
    let mut pen_x = x0 as f32;

    for ch in text.chars() {
        let prims = glyph_prims(ch);
        if !prims.is_empty() {
            let gx0 = (pen_x.floor() as i32 - margin).max(min_x);
            let gx1 = ((pen_x + adv).ceil() as i32 + margin).min(max_x);
            let gy0 = (oy.floor() as i32 - margin).max(band_y0 as i32);
            let gy1 = ((oy + CELL_H * sy).ceil() as i32 + margin).min(band_y1 as i32);

            if gx0 < gx1 && gy0 < gy1 {
                flatten_glyph(prims, pen_x, oy, sx, sy, &mut segs, &mut dots);
                for py in gy0..gy1 {
                    let cy = py as f32 + 0.5;
                    let ly = (py as usize) - band_y0;
                    let row_off = ly * img_w;
                    for px in gx0..gx1 {
                        let cx = px as f32 + 0.5;
                        // Signed distance to nearest stroke or dot (negative = inside).
                        let mut sd = f32::INFINITY;
                        for &[ax, ay, bx, by] in &segs {
                            let d2 = dist_sq_point_segment(cx, cy, ax, ay, bx, by);
                            let d = d2.sqrt() - radius;
                            if d < sd {
                                sd = d;
                            }
                        }
                        for &[dx, dy, r_mult] in &dots {
                            let d = ((cx - dx) * (cx - dx) + (cy - dy) * (cy - dy)).sqrt()
                                - radius * r_mult;
                            if d < sd {
                                sd = d;
                            }
                        }
                        if sd < aa_half {
                            let t = ((aa_half - sd) * inv_aa_span).clamp(0.0, 1.0);
                            // Smoothstep coverage produces crisp stems without jagged diagonals.
                            let cov = t * t * (3.0 - 2.0 * t);
                            let alpha = (cov * 255.0 + 0.5) as u8;
                            if alpha > 0 {
                                let idx = (row_off + px as usize) * 3;
                                blend_pixel(&mut band_rgb[idx..idx + 3], color, alpha);
                            }
                        }
                    }
                }
            }
        }
        pen_x += adv;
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
