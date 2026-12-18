use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::bvh::{render_bvh4_to_png, render_bvh4_to_rgb_strips, BvhViewCtx};
use crate::camera::{CameraSpec, ResolvedCamera, ResolvedProjection};
use crate::font::{badge_size_px, draw_badge_in_band, FontWeight};
use crate::grid::{format_dim_mm, OrthoGrid};
use crate::math::{AxisPreset, Vec3};
use crate::mesh::Scene;
use crate::meshlet::VERT_BLOCK_SIZE;
use crate::png_stream::StreamingPngEncoder;
use crate::tile_rast::{
    exceeds_guard_band, guard_band_clip_2d, quantize_coord, sample_grid_bbox_fixed,
    unsnapped_signed_area2, TileStateGrid, TileStateRgss4, TriRef, TriSetup, VIS_EMPTY,
};

const TILE_COL_CHUNK: usize = 32; // Bounds per-chunk tile hit list memory even at 4096px SSAA 4x4.
const MAX_CHUNK_TILE_HITS: usize = 16_000_000;
/// Maximum inclusive tile count (`tx1 - tx0 + 1 <= 4`) placed in dense per-tile lists; wider
/// triangles use two-level coarse chunk-filtered binning.
const WIDE_TILE_SPAN_THRESHOLD: u16 = 4;

/// Rendering backend selector (`Auto` chooses the fastest pure-Rust backend automatically).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RenderBackend {
    #[default]
    Auto,
    Raster,
    Bvh4,
}

impl RenderBackend {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "raster" | "rasterizer" => Ok(Self::Raster),
            "bvh" | "bvh4" | "ray" | "raycast" => Ok(Self::Bvh4),
            other => Err(format!(
                "Unknown backend '{other}'. Expected 'auto', 'raster', or 'bvh4'."
            )),
        }
    }
}

/// Anti-aliasing mode (all three fit inside the exact same ~8 KB L1-cache stack tile buffer!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AaMode {
    /// 1 sample/pixel (no AA), 16x16 output tiles.
    None,
    /// 4x Rotated-Grid SSAA (default for `ssaa=True` or `ssaa=2`), 16x16 output tiles x 4 SIMD samples.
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
    pub(crate) const fn tile_out(self) -> usize {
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

/// Customizable directional CAD lighting rig (supported identically by both `raster` and `bvh4`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightConfig {
    /// Key light direction (pointing from surface toward the light source).
    /// Interpreted in camera space (`+X` right, `+Y` up, `-Z` toward camera) unless `world_space` is true.
    pub key_dir: [f32; 3],
    /// Secondary fill light direction (pointing from surface toward the fill light).
    pub fill_dir: [f32; 3],
    /// When `true`, `key_dir` and `fill_dir` are in world space (Z-up) instead of camera space.
    pub world_space: bool,
    /// Key light diffuse intensity (default `0.62`).
    pub key_intensity: f32,
    /// Fill light diffuse intensity (default `0.19`).
    pub fill_intensity: f32,
    /// Base hemisphere ambient intensity (default `0.23`).
    pub ambient: f32,
    /// Blinn-Phong specular highlight intensity (default `0.16`).
    pub specular: f32,
    /// Blinn-Phong specular exponent (default `16.0`).
    pub shininess: f32,
    /// Fresnel rim highlight intensity (default `0.055`).
    pub rim: f32,
}

impl Default for LightConfig {
    fn default() -> Self {
        Self {
            key_dir: [-0.460_977_2, 0.561_189_7, -0.686_455_3],
            fill_dir: [0.719_645_8, -0.249_877_0, -0.647_681_2],
            world_space: false,
            key_intensity: 0.62,
            fill_intensity: 0.19,
            ambient: 0.23,
            specular: 0.16,
            shininess: 16.0,
            rim: 0.055,
        }
    }
}

impl LightConfig {
    /// Built-in studio lighting presets (`"cad"`, `"top"`, `"front"`, `"dramatic"`, `"flat"`).
    pub fn preset(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "cad" | "default" | "studio" => Ok(Self::default()),
            "top" | "overhead" => Ok(Self {
                key_dir: [-0.15, 0.90, -0.41],
                fill_dir: [0.45, -0.20, -0.87],
                world_space: false,
                key_intensity: 0.66,
                fill_intensity: 0.22,
                ambient: 0.24,
                specular: 0.14,
                shininess: 20.0,
                rim: 0.06,
            }),
            "front" | "headlamp" => Ok(Self {
                key_dir: [-0.12, 0.14, -0.98],
                fill_dir: [0.55, -0.30, -0.78],
                world_space: false,
                key_intensity: 0.72,
                fill_intensity: 0.14,
                ambient: 0.22,
                specular: 0.12,
                shininess: 16.0,
                rim: 0.03,
            }),
            "dramatic" | "raking" => Ok(Self {
                key_dir: [-0.82, 0.44, -0.37],
                fill_dir: [0.72, -0.32, -0.62],
                world_space: false,
                key_intensity: 0.78,
                fill_intensity: 0.12,
                ambient: 0.15,
                specular: 0.24,
                shininess: 28.0,
                rim: 0.10,
            }),
            "flat" | "albedo" => Ok(Self {
                key_dir: [0.0, 0.0, -1.0],
                fill_dir: [0.0, 0.0, -1.0],
                world_space: false,
                key_intensity: 0.15,
                fill_intensity: 0.0,
                ambient: 0.85,
                specular: 0.0,
                shininess: 16.0,
                rim: 0.0,
            }),
            other => Err(format!(
                "Unknown light preset '{other}'. Expected 'cad', 'top', 'front', 'dramatic', or 'flat'."
            )),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let check_dir = |d: [f32; 3], label: &str| -> Result<(), String> {
            if !d[0].is_finite() || !d[1].is_finite() || !d[2].is_finite() {
                return Err(format!("Light {label} contains non-finite values"));
            }
            let len_sq =
                d[0] as f64 * d[0] as f64 + d[1] as f64 * d[1] as f64 + d[2] as f64 * d[2] as f64;
            if len_sq <= 1e-18 {
                return Err(format!("Light {label} must be non-zero"));
            }
            Ok(())
        };
        check_dir(self.key_dir, "key_dir")?;
        check_dir(self.fill_dir, "fill_dir")?;
        for (val, name, lo, hi) in [
            (self.key_intensity, "key_intensity", 0.0f32, 4.0f32),
            (self.fill_intensity, "fill_intensity", 0.0, 4.0),
            (self.ambient, "ambient", 0.0, 2.0),
            (self.specular, "specular", 0.0, 2.0),
            (self.shininess, "shininess", 1.0, 512.0),
            (self.rim, "rim", 0.0, 2.0),
        ] {
            if !val.is_finite() || val < lo || val > hi {
                return Err(format!(
                    "Light {name} must be finite in {lo}..={hi}, got {val}"
                ));
            }
        }
        Ok(())
    }

    /// Resolve light directions into normalized camera-space vectors for a specific camera.
    pub(crate) fn resolve(&self, basis: &crate::math::CameraBasis) -> ResolvedLight {
        let normalize_dir = |d: [f32; 3]| -> Vec3 {
            let v = if self.world_space {
                Vec3::new(
                    d[0] * basis.right.x + d[1] * basis.right.y + d[2] * basis.right.z,
                    d[0] * basis.up.x + d[1] * basis.up.y + d[2] * basis.up.z,
                    d[0] * basis.forward.x + d[1] * basis.forward.y + d[2] * basis.forward.z,
                )
            } else {
                Vec3::from_array(d)
            };
            let len = (v.x as f64 * v.x as f64 + v.y as f64 * v.y as f64 + v.z as f64 * v.z as f64)
                .sqrt();
            if len > 1e-12 && len.is_finite() {
                Vec3::new(
                    (v.x as f64 / len) as f32,
                    (v.y as f64 / len) as f32,
                    (v.z as f64 / len) as f32,
                )
            } else {
                Vec3::new(0.0, 0.0, -1.0)
            }
        };
        let key = normalize_dir(self.key_dir);
        let fill = normalize_dir(self.fill_dir);
        let hx = key.x as f64;
        let hy = key.y as f64;
        let hz = key.z as f64 - 1.0;
        let hlen = (hx * hx + hy * hy + hz * hz).sqrt();
        let half_vec = if hlen > 1e-12 && hlen.is_finite() {
            Vec3::new((hx / hlen) as f32, (hy / hlen) as f32, (hz / hlen) as f32)
        } else {
            Vec3::new(0.0, 0.0, 0.0)
        };
        ResolvedLight {
            key,
            fill,
            half_vec,
            key_intensity: self.key_intensity,
            fill_intensity: self.fill_intensity,
            ambient: self.ambient,
            specular: self.specular,
            shininess: self.shininess,
            rim: self.rim,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedLight {
    pub key: Vec3,
    pub fill: Vec3,
    pub half_vec: Vec3,
    pub key_intensity: f32,
    pub fill_intensity: f32,
    pub ambient: f32,
    pub specular: f32,
    pub shininess: f32,
    pub rim: f32,
}

/// World-space 3D cross-section clipping plane (`dot(normal, p) >= offset` is kept).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipPlane {
    /// Plane normal pointing toward the KEPT half-space (normalized automatically).
    pub normal: [f32; 3],
    /// Signed offset along unit normal (`dot(unit_normal, p) >= offset` is kept).
    pub offset: f32,
    /// Optional RGB tint applied to interior backfaces revealed by the section cut.
    pub section_tint: Option<[u8; 3]>,
}

impl ClipPlane {
    /// Construct a clip plane from normal `(nx, ny, nz)` and signed offset.
    pub fn new(
        normal: [f32; 3],
        offset: f32,
        section_tint: Option<[u8; 3]>,
    ) -> Result<Self, String> {
        let cp = Self {
            normal,
            offset,
            section_tint,
        };
        cp.validate()?;
        Ok(cp.normalized())
    }

    /// Construct an axis-aligned section plane (`"x"`, `"y"`, or `"z"`).
    /// When `flip == false`, keeps `coord >= offset`; when `flip == true`, keeps `coord <= offset`.
    pub fn axis(
        axis: &str,
        offset: f32,
        flip: bool,
        section_tint: Option<[u8; 3]>,
    ) -> Result<Self, String> {
        let sign = if flip { -1.0f32 } else { 1.0f32 };
        let normal = match axis.to_ascii_lowercase().as_str() {
            "x" => [sign, 0.0, 0.0],
            "y" => [0.0, sign, 0.0],
            "z" => [0.0, 0.0, sign],
            other => {
                return Err(format!(
                    "Unknown clip axis '{other}'. Expected 'x', 'y', or 'z'."
                ));
            }
        };
        let signed_off = if flip { -offset } else { offset };
        Self::new(normal, signed_off, section_tint)
    }

    /// Construct a clip plane passing through `point` keeping the side pointed to by `normal`.
    pub fn from_point_normal(
        point: [f32; 3],
        normal: [f32; 3],
        section_tint: Option<[u8; 3]>,
    ) -> Result<Self, String> {
        if !point[0].is_finite() || !point[1].is_finite() || !point[2].is_finite() {
            return Err("ClipPlane point must be finite".to_string());
        }
        let unit = Self::new(normal, 0.0, section_tint)?;
        let off = (unit.normal[0] as f64 * point[0] as f64
            + unit.normal[1] as f64 * point[1] as f64
            + unit.normal[2] as f64 * point[2] as f64) as f32;
        if !off.is_finite() {
            return Err("ClipPlane offset overflowed f32".to_string());
        }
        Ok(Self {
            normal: unit.normal,
            offset: off,
            section_tint,
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.normal[0].is_finite()
            || !self.normal[1].is_finite()
            || !self.normal[2].is_finite()
            || !self.offset.is_finite()
        {
            return Err("ClipPlane normal and offset must be finite".to_string());
        }
        let len_sq = self.normal[0] as f64 * self.normal[0] as f64
            + self.normal[1] as f64 * self.normal[1] as f64
            + self.normal[2] as f64 * self.normal[2] as f64;
        if !len_sq.is_finite() || len_sq <= 1e-18 {
            return Err("ClipPlane normal must be non-zero".to_string());
        }
        Ok(())
    }

    pub(crate) fn normalized(&self) -> Self {
        let len = (self.normal[0] as f64 * self.normal[0] as f64
            + self.normal[1] as f64 * self.normal[1] as f64
            + self.normal[2] as f64 * self.normal[2] as f64)
            .sqrt();
        Self {
            normal: [
                (self.normal[0] as f64 / len) as f32,
                (self.normal[1] as f64 / len) as f32,
                (self.normal[2] as f64 / len) as f32,
            ],
            offset: self.offset,
            section_tint: self.section_tint,
        }
    }

    #[inline(always)]
    pub(crate) fn signed_dist_f64(&self, p: [f64; 3]) -> f64 {
        self.normal[0] as f64 * p[0] + self.normal[1] as f64 * p[1] + self.normal[2] as f64 * p[2]
            - self.offset as f64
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
    /// When `true`, `base_color` explicitly overrides embedded 3MF material/color-group colors.
    pub base_color_override: bool,
    pub backend: RenderBackend,
    pub light: LightConfig,
    pub clip_plane: Option<ClipPlane>,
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
            base_color_override: false,
            backend: RenderBackend::Auto,
            light: LightConfig::default(),
            clip_plane: None,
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
pub(crate) const fn pack_rgb(rgb: [u8; 3]) -> u32 {
    (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16)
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

/// Compact 8-byte band entry `(TriRef, u16)`.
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
    /// Original `scene.indices` index — preserves deferred Visibility Buffer shading (A5) and
    /// thread-count-independent equal-depth tie-breaking (S2).
    orig_tri_idx: u32,
}

struct BandScratch {
    tile_counts: Vec<u32>,
    tile_offsets: Vec<u32>,
    tile_tris: Vec<u32>,
    /// Small triangles spanning `<= WIDE_TILE_SPAN_THRESHOLD` inclusive tiles in this band.
    spans_small: Vec<(u32, u16, u16)>,
    /// Wide triangles spanning `> WIDE_TILE_SPAN_THRESHOLD` inclusive tiles in this band.
    spans_wide: Vec<(u32, u16, u16)>,
    /// Wide spans filtered to the current 32-tile column chunk (§10.9).
    chunk_wide: Vec<(u32, u16, u16)>,
    /// Reusable per-worker L1 tile states (allocated once per worker, zero per-band memset!).
    rgss_state: Box<TileStateRgss4>,
    grid16_state: Box<TileStateGrid<16, 256, 16>>,
    grid32_state: Box<TileStateGrid<32, 1024, 64>>,
}

impl BandScratch {
    fn new(num_tiles_x: usize) -> Self {
        let cap = num_tiles_x.min(TILE_COL_CHUNK);
        Self {
            tile_counts: Vec::with_capacity(cap),
            tile_offsets: Vec::with_capacity(cap + 1),
            tile_tris: Vec::new(),
            spans_small: Vec::new(),
            spans_wide: Vec::new(),
            chunk_wide: Vec::new(),
            rgss_state: Box::new(TileStateRgss4::new()),
            grid16_state: Box::new(TileStateGrid::new()),
            grid32_state: Box::new(TileStateGrid::new()),
        }
    }
}

/// 64-entry direct-mapped L1 stack shade cache for Visibility Buffer resolution.
/// Direct-mapped hits avoid redundant `shade_triangle` calls on repeated visible triangle IDs.
struct TileShadeCache {
    keys: [u32; 64],
    vals: [u32; 64],
    part_cursor: usize,
}

impl TileShadeCache {
    #[inline(always)]
    fn new() -> Self {
        Self {
            keys: [VIS_EMPTY; 64],
            vals: [0u32; 64],
            part_cursor: 0,
        }
    }

    #[inline(always)]
    fn lookup_or_shade(&mut self, view: &PreparedView, scene: &Scene, vis_id: u32) -> u32 {
        let slot = ((vis_id.wrapping_mul(0x9E37_79B1)) >> 26) as usize & 63;
        if self.keys[slot] == vis_id {
            return self.vals[slot];
        }
        let c = view.shade_vis_id(scene, vis_id, &mut self.part_cursor);
        self.keys[slot] = vis_id;
        self.vals[slot] = c;
        c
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
    base_color_override: bool,
    has_part_colors: bool,
    light: ResolvedLight,
    clip_plane: Option<ClipPlane>,
    proj_verts: Vec<[f32; 3]>,
    persp: Option<PerspParams>,
    clipped_tris: Vec<ClippedTri>,
    enter_offsets: Vec<usize>,
    enter_tris: Vec<TriRef>,
    part_ends: Vec<(usize, u32, Option<[u8; 3]>)>,
    grid: Option<OrthoGrid>,
}

/// Scale-invariant CAD shading: uses fast `f32` cross product on normal meshes and automatically
/// falls back to scale-normalized `f64` when raw `n_len_sq` underflows (1e-7) or overflows (1e11).
#[inline(always)]
pub(crate) fn shade_triangle(
    c0: Vec3,
    c1: Vec3,
    c2: Vec3,
    base: [u8; 3],
    is_perspective: bool,
    light: &ResolvedLight,
    clip_plane: Option<&ClipPlane>,
) -> Option<u32> {
    let e1 = c1.sub(c0);
    let e2 = c2.sub(c0);
    let n_fast = e1.cross(e2);
    let n_len_sq_f = n_fast.length_sq();
    let (normal, flipped) = if n_len_sq_f > 1e-24 && n_len_sq_f.is_finite() {
        let inv_len = 1.0 / n_len_sq_f.sqrt();
        let flip = if is_perspective {
            n_fast.dot(c0) > 0.0
        } else {
            n_fast.z > 0.0
        };
        (n_fast.scale(if flip { -inv_len } else { inv_len }), flip)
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
        (
            Vec3::new((nx * sign) as f32, (ny * sign) as f32, (nz * sign) as f32),
            flip,
        )
    };

    // When a 3D cross-section clip plane is active, visually distinguish revealed interior backfaces.
    // Note: in our camera basis `(right, up, +forward)`, `right × up = -forward`, so outward-facing
    // CCW front triangles have `flipped == true` and interior backfaces have `flipped == false`.
    let eff_base = if !flipped {
        if let Some(cp) = clip_plane {
            if let Some(tint) = cp.section_tint {
                tint
            } else {
                [
                    ((base[0] as f32) * 0.78) as u8,
                    ((base[1] as f32) * 0.74) as u8,
                    ((base[2] as f32) * 0.70) as u8,
                ]
            }
        } else {
            base
        }
    } else {
        base
    };

    let diff_key = fmax(normal.dot(light.key), 0.0);
    let diff_fill = fmax(normal.dot(light.fill), 0.0);
    let hemi = light.ambient + 0.06 * (normal.y * 0.5 + 0.5);
    let diffuse = fmin(
        fmax(
            hemi + light.key_intensity * diff_key + light.fill_intensity * diff_fill,
            0.0,
        ),
        1.0,
    );

    let spec = if light.specular > 0.0 && diff_key > 0.0 {
        let ndoth = fmax(normal.dot(light.half_vec), 0.0);
        if (light.shininess - 16.0).abs() < 1e-4 {
            let s2 = ndoth * ndoth;
            let s4 = s2 * s2;
            let s8 = s4 * s4;
            s8 * s8
        } else if ndoth > 0.0 {
            ndoth.powf(light.shininess)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let rim = if light.rim > 0.0 {
        let ndotv = fmax(-normal.z, 0.0);
        let omv = 1.0 - ndotv;
        (omv * omv * omv) * (0.35 + 0.65 * fmax(normal.y, 0.0))
    } else {
        0.0
    };

    let highlight = (light.specular * spec + light.rim * rim) * 255.0;
    let r = fmin(fmax(eff_base[0] as f32 * diffuse + highlight, 0.0), 255.0);
    let g = fmin(fmax(eff_base[1] as f32 * diffuse + highlight, 0.0), 255.0);
    let b = fmin(fmax(eff_base[2] as f32 * diffuse + highlight, 0.0), 255.0);
    Some(pack_rgb([
        (r + 0.5) as u8,
        (g + 0.5) as u8,
        (b + 0.5) as u8,
    ]))
}

#[inline(always)]
pub(crate) fn resolve_tri_color(
    scene: &Scene,
    tri_idx: usize,
    part_index: u32,
    part_embedded_color: Option<[u8; 3]>,
    color_by_part: bool,
    base_color: [u8; 3],
    base_color_override: bool,
) -> [u8; 3] {
    if color_by_part {
        PART_PALETTE[(part_index as usize) % PART_PALETTE.len()]
    } else if base_color_override {
        base_color
    } else if let Some(rgb) = scene.triangle_embedded_color(tri_idx, part_embedded_color) {
        rgb
    } else {
        base_color
    }
}

/// Watertight `f64` triangle clipper against a world-space half-space `dot(n, p) >= offset`.
/// Canonical edge ordering guarantees adjacent triangles sharing an edge compute bit-identical
/// intersection points along the section boundary.
fn clip_world_triangle_plane(
    w0: [f32; 3],
    w1: [f32; 3],
    w2: [f32; 3],
    cp: &ClipPlane,
) -> (usize, [([f64; 3], [f64; 3], [f64; 3]); 2]) {
    let verts = [
        [w0[0] as f64, w0[1] as f64, w0[2] as f64],
        [w1[0] as f64, w1[1] as f64, w1[2] as f64],
        [w2[0] as f64, w2[1] as f64, w2[2] as f64],
    ];
    let dists = [
        cp.signed_dist_f64(verts[0]),
        cp.signed_dist_f64(verts[1]),
        cp.signed_dist_f64(verts[2]),
    ];
    let inside = [dists[0] >= 0.0, dists[1] >= 0.0, dists[2] >= 0.0];
    let mut max_coord = cp.offset.abs() as f64;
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
        let da = dists[i];
        let db = dists[j];
        let a_in = inside[i];
        let b_in = inside[j];

        if a_in {
            push_unique(&mut poly, &mut count, a);
        }
        if a_in != b_in {
            // Canonical ordering by distance (then coordinates) keeps shared edges watertight.
            let (lo, hi, dlo, dhi) = if da < db || (da == db && a < b) {
                (a, b, da, db)
            } else {
                (b, a, db, da)
            };
            let denom = dhi - dlo;
            let t = if denom.abs() > 1e-30 {
                (-dlo / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let pt = [
                lo[0] + t * (hi[0] - lo[0]),
                lo[1] + t * (hi[1] - lo[1]),
                lo[2] + t * (hi[2] - lo[2]),
            ];
            push_unique(&mut poly, &mut count, pt);
        }
    }
    if count >= 2 {
        let first = poly[0];
        let last = poly[count - 1];
        let dx = last[0] - first[0];
        let dy = last[1] - first[1];
        let dz = last[2] - first[2];
        if dx * dx + dy * dy + dz * dz <= dup_eps_sq {
            count -= 1;
        }
    }

    match count {
        3 => (
            1,
            [(poly[0], poly[1], poly[2]), ([0.0; 3], [0.0; 3], [0.0; 3])],
        ),
        4 => (
            2,
            [(poly[0], poly[1], poly[2]), (poly[0], poly[2], poly[3])],
        ),
        _ => (
            0,
            [
                ([0.0; 3], [0.0; 3], [0.0; 3]),
                ([0.0; 3], [0.0; 3], [0.0; 3]),
            ],
        ),
    }
}

fn clip_near_plane(v0: Vec3, v1: Vec3, v2: Vec3, near: f32) -> (usize, [(Vec3, Vec3, Vec3); 2]) {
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

/// Batched 4-wide `f64` orthographic vertex projection preserving full `f64` origin-subtraction precision.
#[allow(clippy::too_many_arguments)]
fn project_ortho_soa(
    src: &[[f32; 3]],
    dst: &mut [[f32; 3]],
    axis_preset: AxisPreset,
    ox_w: f64,
    oy_w: f64,
    oz_w: f64,
    hw: f64,
    hh: f64,
    px_per_unit: f64,
    m: [f64; 9],
) {
    match axis_preset {
        AxisPreset::Front => {
            let mut s_chunks = src.chunks_exact(4);
            let mut d_chunks = dst.chunks_exact_mut(4);
            for (sc, dc) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
                let mut dx = [0.0f64; 4];
                let mut dy = [0.0f64; 4];
                let mut dz = [0.0f64; 4];
                for k in 0..4 {
                    dx[k] = sc[k][0] as f64 - ox_w;
                    dy[k] = sc[k][1] as f64 - oy_w;
                    dz[k] = sc[k][2] as f64 - oz_w;
                }
                for k in 0..4 {
                    dc[k] = [
                        (hw + dx[k] * px_per_unit) as f32,
                        (hh - dz[k] * px_per_unit) as f32,
                        (dy[k] * px_per_unit) as f32,
                    ];
                }
            }
            for (&[vx, vy, vz], out) in s_chunks.remainder().iter().zip(d_chunks.into_remainder()) {
                *out = [
                    (hw + (vx as f64 - ox_w) * px_per_unit) as f32,
                    (hh - (vz as f64 - oz_w) * px_per_unit) as f32,
                    ((vy as f64 - oy_w) * px_per_unit) as f32,
                ];
            }
        }
        AxisPreset::Right => {
            let mut s_chunks = src.chunks_exact(4);
            let mut d_chunks = dst.chunks_exact_mut(4);
            for (sc, dc) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
                let mut dx = [0.0f64; 4];
                let mut dy = [0.0f64; 4];
                let mut dz = [0.0f64; 4];
                for k in 0..4 {
                    dx[k] = sc[k][0] as f64 - ox_w;
                    dy[k] = sc[k][1] as f64 - oy_w;
                    dz[k] = sc[k][2] as f64 - oz_w;
                }
                for k in 0..4 {
                    dc[k] = [
                        (hw + dy[k] * px_per_unit) as f32,
                        (hh - dz[k] * px_per_unit) as f32,
                        (-dx[k] * px_per_unit) as f32,
                    ];
                }
            }
            for (&[vx, vy, vz], out) in s_chunks.remainder().iter().zip(d_chunks.into_remainder()) {
                *out = [
                    (hw + (vy as f64 - oy_w) * px_per_unit) as f32,
                    (hh - (vz as f64 - oz_w) * px_per_unit) as f32,
                    (-(vx as f64 - ox_w) * px_per_unit) as f32,
                ];
            }
        }
        AxisPreset::Top => {
            let mut s_chunks = src.chunks_exact(4);
            let mut d_chunks = dst.chunks_exact_mut(4);
            for (sc, dc) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
                let mut dx = [0.0f64; 4];
                let mut dy = [0.0f64; 4];
                let mut dz = [0.0f64; 4];
                for k in 0..4 {
                    dx[k] = sc[k][0] as f64 - ox_w;
                    dy[k] = sc[k][1] as f64 - oy_w;
                    dz[k] = sc[k][2] as f64 - oz_w;
                }
                for k in 0..4 {
                    dc[k] = [
                        (hw + dx[k] * px_per_unit) as f32,
                        (hh - dy[k] * px_per_unit) as f32,
                        (-dz[k] * px_per_unit) as f32,
                    ];
                }
            }
            for (&[vx, vy, vz], out) in s_chunks.remainder().iter().zip(d_chunks.into_remainder()) {
                *out = [
                    (hw + (vx as f64 - ox_w) * px_per_unit) as f32,
                    (hh - (vy as f64 - oy_w) * px_per_unit) as f32,
                    (-(vz as f64 - oz_w) * px_per_unit) as f32,
                ];
            }
        }
        AxisPreset::General => {
            let [rx, ry, rz, ux, uy, uz, fx, fy, fz] = m;
            let mut s_chunks = src.chunks_exact(4);
            let mut d_chunks = dst.chunks_exact_mut(4);
            for (sc, dc) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
                let mut dx = [0.0f64; 4];
                let mut dy = [0.0f64; 4];
                let mut dz = [0.0f64; 4];
                for k in 0..4 {
                    dx[k] = sc[k][0] as f64 - ox_w;
                    dy[k] = sc[k][1] as f64 - oy_w;
                    dz[k] = sc[k][2] as f64 - oz_w;
                }
                let mut ox = [0.0f64; 4];
                let mut oy = [0.0f64; 4];
                let mut oz = [0.0f64; 4];
                for k in 0..4 {
                    ox[k] = hw + dx[k] * rx + dy[k] * ry + dz[k] * rz;
                    oy[k] = hh + dx[k] * ux + dy[k] * uy + dz[k] * uz;
                    oz[k] = dx[k] * fx + dy[k] * fy + dz[k] * fz;
                }
                for k in 0..4 {
                    dc[k] = [ox[k] as f32, oy[k] as f32, oz[k] as f32];
                }
            }
            for (&[vx, vy, vz], out) in s_chunks.remainder().iter().zip(d_chunks.into_remainder()) {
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
    }
}

/// SoA 4-wide `f64` batch perspective camera-space vertex projection.
fn project_persp_soa(
    src: &[[f32; 3]],
    dst: &mut [[f32; 3]],
    ox_w: f64,
    oy_w: f64,
    oz_w: f64,
    m: [f64; 9],
) {
    let [rx, ry, rz, ux, uy, uz, fx, fy, fz] = m;
    let mut s_chunks = src.chunks_exact(4);
    let mut d_chunks = dst.chunks_exact_mut(4);
    for (sc, dc) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
        let mut dx = [0.0f64; 4];
        let mut dy = [0.0f64; 4];
        let mut dz = [0.0f64; 4];
        for k in 0..4 {
            dx[k] = sc[k][0] as f64 - ox_w;
            dy[k] = sc[k][1] as f64 - oy_w;
            dz[k] = sc[k][2] as f64 - oz_w;
        }
        let mut cx = [0.0f64; 4];
        let mut cy = [0.0f64; 4];
        let mut cz = [0.0f64; 4];
        for k in 0..4 {
            cx[k] = dx[k] * rx + dy[k] * ry + dz[k] * rz;
            cy[k] = dx[k] * ux + dy[k] * uy + dz[k] * uz;
            cz[k] = dx[k] * fx + dy[k] * fy + dz[k] * fz;
        }
        for k in 0..4 {
            dc[k] = [cx[k] as f32, cy[k] as f32, cz[k] as f32];
        }
    }
    for (&[vx, vy, vz], out) in s_chunks.remainder().iter().zip(d_chunks.into_remainder()) {
        let dx = vx as f64 - ox_w;
        let dy = vy as f64 - oy_w;
        let dz = vz as f64 - oz_w;
        *out = [
            (dx * rx + dy * ry + dz * rz) as f32,
            (dx * ux + dy * uy + dz * uz) as f32,
            (dx * fx + dy * fy + dz * fz) as f32,
        ];
    }
}

#[inline(always)]
fn vert_block_active(mask: Option<&[u64]>, block_idx: usize) -> bool {
    match mask {
        None => true,
        Some(bits) => (bits[block_idx >> 6] & (1u64 << (block_idx & 63))) != 0,
    }
}

#[inline(always)]
fn quick_quant_area_and_bbox(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    rw: i32,
    rh: i32,
    is_rgss4: bool,
    backface_culling: bool,
) -> Option<(i32, i32)> {
    if !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
        || !x2.is_finite()
        || !y2.is_finite()
    {
        return None;
    }
    // Fast f32 screen-bounds reject before f64 quantization (Opt #6).
    let fmin_x = fmin(fmin(x0, x1), x2);
    let fmax_x = fmax(fmax(x0, x1), x2);
    if fmax_x < 0.0 || fmin_x > rw as f32 {
        return None;
    }
    let fmin_y = fmin(fmin(y0, y1), y2);
    let fmax_y = fmax(fmax(y0, y1), y2);
    if fmax_y < 0.0 || fmin_y > rh as f32 {
        return None;
    }
    // Check physical (unsnapped) facing & zero-area BEFORE fixed-point snapping (R3, R4).
    let area_phys = unsnapped_signed_area2(x0, y0, x1, y1, x2, y2);
    if !area_phys.is_finite() || area_phys.abs() <= 1e-12 {
        return None;
    }
    if backface_culling && area_phys < 0.0 {
        return None;
    }
    let ix0 = quantize_coord(x0);
    let iy0 = quantize_coord(y0);
    let ix1 = quantize_coord(x1);
    let iy1 = quantize_coord(y1);
    let ix2 = quantize_coord(x2);
    let iy2 = quantize_coord(y2);
    let area_i = (iy1 - iy0) * (ix2 - ix0) - (ix1 - ix0) * (iy2 - iy0);
    if area_i == 0 {
        return None;
    }
    let (_, _, min_y, max_y) =
        sample_grid_bbox_fixed(ix0, iy0, ix1, iy1, ix2, iy2, rw, rh, is_rgss4)?;
    Some((min_y, max_y))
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
        let is_rgss4 = aa_mode == AaMode::Rgss4;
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

        let meshlets_arc = scene.get_or_build_meshlets();
        let meshlets_opt = meshlets_arc.as_deref();
        let v_len = scene.vertices.len();
        let allow_parallel = max_threads > 1;
        let v_threads = intra_view_threads(allow_parallel, v_len, 32_768).min(max_threads.max(1));

        // 1. Cluster Frustum + Normal-Cone Culling & Front-to-Back Ordering (before vertex projection!).
        let (persp, visible_meshlets, vert_block_mask): (
            Option<PerspParams>,
            Option<Vec<u32>>,
            Option<Vec<u64>>,
        ) = match cam.projection {
            ResolvedProjection::Orthographic { half_extent } => {
                let min_dim = (rw.min(rh)) as f64;
                let px_per_unit = min_dim / (2.0 * half_extent.max(1e-12));
                if !px_per_unit.is_finite() || px_per_unit <= 0.0 {
                    return Err("Orthographic projection scale overflowed".to_string());
                }
                let (vis_m, mask) = if let Some(mi) = meshlets_opt {
                    let (vm, _surv) = mi.cull_and_sort_ortho(
                        cam,
                        px_per_unit,
                        rw as f64,
                        rh as f64,
                        opts.backface_culling,
                    );
                    let mask = mi.active_vertex_block_mask(&vm, v_len);
                    (Some(vm), mask)
                } else {
                    (None, None)
                };
                (None, vis_m, mask)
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
                let (vis_m, mask) = if let Some(mi) = meshlets_opt {
                    let (vm, _surv) = mi.cull_and_sort_persp(
                        cam,
                        fx as f64,
                        fy as f64,
                        half_w as f64,
                        half_h as f64,
                        near as f64,
                        opts.backface_culling,
                    );
                    let mask = mi.active_vertex_block_mask(&vm, v_len);
                    (Some(vm), mask)
                } else {
                    (None, None)
                };
                (
                    Some(PerspParams {
                        fx,
                        fy,
                        half_w,
                        half_h,
                        near,
                    }),
                    vis_m,
                    mask,
                )
            }
        };

        // 2. SoA 4-wide Vertex Projection (skipping culled 1024-vertex blocks when mask is active).
        let mut proj_verts = vec![[0.0f32; 3]; v_len];
        let mask_slice = vert_block_mask.as_deref();
        match cam.projection {
            ResolvedProjection::Orthographic { half_extent } => {
                let min_dim = (rw.min(rh)) as f64;
                let px_per_unit = min_dim / (2.0 * half_extent.max(1e-12));
                let hw = rw as f64 * 0.5;
                let hh = rh as f64 * 0.5;
                let m = [
                    basis.right.x as f64 * px_per_unit,
                    basis.right.y as f64 * px_per_unit,
                    basis.right.z as f64 * px_per_unit,
                    -basis.up.x as f64 * px_per_unit,
                    -basis.up.y as f64 * px_per_unit,
                    -basis.up.z as f64 * px_per_unit,
                    basis.forward.x as f64 * px_per_unit,
                    basis.forward.y as f64 * px_per_unit,
                    basis.forward.z as f64 * px_per_unit,
                ];
                let project_range = |start_block: usize, src: &[[f32; 3]], dst: &mut [[f32; 3]]| {
                    if mask_slice.is_none() {
                        project_ortho_soa(
                            src,
                            dst,
                            cam.axis_preset,
                            ox_w,
                            oy_w,
                            oz_w,
                            hw,
                            hh,
                            px_per_unit,
                            m,
                        );
                    } else {
                        for (bi, (sb, db)) in src
                            .chunks(VERT_BLOCK_SIZE)
                            .zip(dst.chunks_mut(VERT_BLOCK_SIZE))
                            .enumerate()
                        {
                            if vert_block_active(mask_slice, start_block + bi) {
                                project_ortho_soa(
                                    sb,
                                    db,
                                    cam.axis_preset,
                                    ox_w,
                                    oy_w,
                                    oz_w,
                                    hw,
                                    hh,
                                    px_per_unit,
                                    m,
                                );
                            }
                        }
                    }
                };
                if v_threads <= 1 {
                    project_range(0, &scene.vertices, &mut proj_verts);
                } else {
                    let blocks_total = v_len.div_ceil(VERT_BLOCK_SIZE);
                    let blocks_per_t = blocks_total.div_ceil(v_threads);
                    let chunk = blocks_per_t * VERT_BLOCK_SIZE;
                    thread::scope(|s| {
                        for (ti, (src_c, dst_c)) in scene
                            .vertices
                            .chunks(chunk)
                            .zip(proj_verts.chunks_mut(chunk))
                            .enumerate()
                        {
                            let sb = ti * blocks_per_t;
                            s.spawn(move || project_range(sb, src_c, dst_c));
                        }
                    });
                }
            }
            ResolvedProjection::Perspective { .. } => {
                let m = [
                    basis.right.x as f64,
                    basis.right.y as f64,
                    basis.right.z as f64,
                    basis.up.x as f64,
                    basis.up.y as f64,
                    basis.up.z as f64,
                    basis.forward.x as f64,
                    basis.forward.y as f64,
                    basis.forward.z as f64,
                ];
                let project_range = |start_block: usize, src: &[[f32; 3]], dst: &mut [[f32; 3]]| {
                    if mask_slice.is_none() {
                        project_persp_soa(src, dst, ox_w, oy_w, oz_w, m);
                    } else {
                        for (bi, (sb, db)) in src
                            .chunks(VERT_BLOCK_SIZE)
                            .zip(dst.chunks_mut(VERT_BLOCK_SIZE))
                            .enumerate()
                        {
                            if vert_block_active(mask_slice, start_block + bi) {
                                project_persp_soa(sb, db, ox_w, oy_w, oz_w, m);
                            }
                        }
                    }
                };
                if v_threads <= 1 {
                    project_range(0, &scene.vertices, &mut proj_verts);
                } else {
                    let blocks_total = v_len.div_ceil(VERT_BLOCK_SIZE);
                    let blocks_per_t = blocks_total.div_ceil(v_threads);
                    let chunk = blocks_per_t * VERT_BLOCK_SIZE;
                    thread::scope(|s| {
                        for (ti, (src_c, dst_c)) in scene
                            .vertices
                            .chunks(chunk)
                            .zip(proj_verts.chunks_mut(chunk))
                            .enumerate()
                        {
                            let sb = ti * blocks_per_t;
                            s.spawn(move || project_range(sb, src_c, dst_c));
                        }
                    });
                }
            }
        }

        // 3. Band Binning in Front-to-Back Cluster Order + 3D Clip Plane + Guard-Band 2D Clipping.
        let rw_i = rw as i32;
        let rh_i = rh as i32;
        let tile_sub_i = tile_sub as i32;
        let max_band = (num_bands - 1) as i32;
        let clip_plane = opts.clip_plane.map(|cp| cp.normalized());
        let resolved_light = opts.light.resolve(&basis);
        let has_part_colors = scene.parts.iter().any(|p| p.color.is_some());
        let part_ends: Vec<(usize, u32, Option<[u8; 3]>)> = scene
            .parts
            .iter()
            .map(|p| (p.tri_end, p.part_index, p.color))
            .collect();

        // Precompute projection transform closures for 3D-clipped world vertices (only hit on straddling tris).
        let (ortho_hw, ortho_hh, ortho_m) = match cam.projection {
            ResolvedProjection::Orthographic { half_extent } => {
                let min_dim = (rw.min(rh)) as f64;
                let ppu = min_dim / (2.0 * half_extent.max(1e-12));
                (
                    rw as f64 * 0.5,
                    rh as f64 * 0.5,
                    [
                        basis.right.x as f64 * ppu,
                        basis.right.y as f64 * ppu,
                        basis.right.z as f64 * ppu,
                        -basis.up.x as f64 * ppu,
                        -basis.up.y as f64 * ppu,
                        -basis.up.z as f64 * ppu,
                        basis.forward.x as f64 * ppu,
                        basis.forward.y as f64 * ppu,
                        basis.forward.z as f64 * ppu,
                    ],
                )
            }
            ResolvedProjection::Perspective { .. } => (0.0, 0.0, [0.0; 9]),
        };
        let persp_m = [
            basis.right.x as f64,
            basis.right.y as f64,
            basis.right.z as f64,
            basis.up.x as f64,
            basis.up.y as f64,
            basis.up.z as f64,
            basis.forward.x as f64,
            basis.forward.y as f64,
            basis.forward.z as f64,
        ];

        let emit_strip_entries =
            |tref: TriRef,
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

        let emit_screen_clipped_tri = |p0: [f32; 3],
                                       p1: [f32; 3],
                                       p2: [f32; 3],
                                       orig_u32: u32,
                                       local_counts: &mut [usize],
                                       local_entries: &mut Vec<BinEntry>,
                                       local_clipped: &mut Vec<ClippedTri>|
         -> Result<(), String> {
            if exceeds_guard_band(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], rw_i, rh_i) {
                let (ng, gtris) = guard_band_clip_2d(p0, p1, p2, rw_i, rh_i);
                for &(ga, gb, gc) in gtris.iter().take(ng) {
                    let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                        ga[0],
                        ga[1],
                        gb[0],
                        gb[1],
                        gc[0],
                        gc[1],
                        rw_i,
                        rh_i,
                        is_rgss4,
                        opts.backface_culling,
                    ) else {
                        continue;
                    };
                    let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                    let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                    let ci = local_clipped.len();
                    local_clipped.push(ClippedTri {
                        v0: ga,
                        v1: gb,
                        v2: gc,
                        orig_tri_idx: orig_u32,
                    });
                    emit_strip_entries(TriRef::clipped(ci)?, b0, b1, local_counts, local_entries);
                }
            } else {
                let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    p2[0],
                    p2[1],
                    rw_i,
                    rh_i,
                    is_rgss4,
                    opts.backface_culling,
                ) else {
                    return Ok(());
                };
                let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                let ci = local_clipped.len();
                local_clipped.push(ClippedTri {
                    v0: p0,
                    v1: p1,
                    v2: p2,
                    orig_tri_idx: orig_u32,
                });
                emit_strip_entries(TriRef::clipped(ci)?, b0, b1, local_counts, local_entries);
            }
            Ok(())
        };

        // Helper to emit a single triangle (ortho or perspective) into local band counts/entries,
        // automatically handling 3D clip plane, perspective near-plane clipping, and 2D guard-band clipping.
        // Shading is fully deferred even for clipped fragments via `orig_tri_idx` (A5 + S2).
        let process_triangle = |tri_idx: usize,
                                local_counts: &mut [usize],
                                local_entries: &mut Vec<BinEntry>,
                                local_clipped: &mut Vec<ClippedTri>|
         -> Result<(), String> {
            let orig_u32 = u32::try_from(tri_idx)
                .map_err(|_| "Triangle index exceeds u32::MAX".to_string())?;
            let [i0, i1, i2] = scene.indices[tri_idx];

            // Optional 3D world-space cross-section clip plane.
            if let Some(ref cp) = clip_plane {
                let w0 = scene.vertices[i0 as usize];
                let w1 = scene.vertices[i1 as usize];
                let w2 = scene.vertices[i2 as usize];
                let d0 = cp.signed_dist_f64([w0[0] as f64, w0[1] as f64, w0[2] as f64]);
                let d1 = cp.signed_dist_f64([w1[0] as f64, w1[1] as f64, w1[2] as f64]);
                let d2 = cp.signed_dist_f64([w2[0] as f64, w2[1] as f64, w2[2] as f64]);
                if d0 < 0.0 && d1 < 0.0 && d2 < 0.0 {
                    return Ok(());
                }
                if d0 < 0.0 || d1 < 0.0 || d2 < 0.0 {
                    let (n_w, wtris) = clip_world_triangle_plane(w0, w1, w2, cp);
                    for &(wa, wb, wc) in wtris.iter().take(n_w) {
                        match persp {
                            None => {
                                let proj_w = |w: [f64; 3]| -> [f32; 3] {
                                    let dx = w[0] - ox_w;
                                    let dy = w[1] - oy_w;
                                    let dz = w[2] - oz_w;
                                    [
                                        (ortho_hw
                                            + dx * ortho_m[0]
                                            + dy * ortho_m[1]
                                            + dz * ortho_m[2])
                                            as f32,
                                        (ortho_hh
                                            + dx * ortho_m[3]
                                            + dy * ortho_m[4]
                                            + dz * ortho_m[5])
                                            as f32,
                                        (dx * ortho_m[6] + dy * ortho_m[7] + dz * ortho_m[8])
                                            as f32,
                                    ]
                                };
                                emit_screen_clipped_tri(
                                    proj_w(wa),
                                    proj_w(wb),
                                    proj_w(wc),
                                    orig_u32,
                                    local_counts,
                                    local_entries,
                                    local_clipped,
                                )?;
                            }
                            Some(pp) => {
                                let to_cam_w = |w: [f64; 3]| -> Vec3 {
                                    let dx = w[0] - ox_w;
                                    let dy = w[1] - oy_w;
                                    let dz = w[2] - oz_w;
                                    Vec3::new(
                                        (dx * persp_m[0] + dy * persp_m[1] + dz * persp_m[2])
                                            as f32,
                                        (dx * persp_m[3] + dy * persp_m[4] + dz * persp_m[5])
                                            as f32,
                                        (dx * persp_m[6] + dy * persp_m[7] + dz * persp_m[8])
                                            as f32,
                                    )
                                };
                                let ca = to_cam_w(wa);
                                let cb = to_cam_w(wb);
                                let cc = to_cam_w(wc);
                                if ca.z < pp.near && cb.z < pp.near && cc.z < pp.near {
                                    continue;
                                }
                                let (n_near, ntris) =
                                    if ca.z >= pp.near && cb.z >= pp.near && cc.z >= pp.near {
                                        let z0 = Vec3::new(0.0, 0.0, 0.0);
                                        (1, [(ca, cb, cc), (z0, z0, z0)])
                                    } else {
                                        clip_near_plane(ca, cb, cc, pp.near)
                                    };
                                for &(a, b, c) in ntris.iter().take(n_near) {
                                    let inv0 = 1.0 / a.z;
                                    let inv1 = 1.0 / b.z;
                                    let inv2 = 1.0 / c.z;
                                    if !inv0.is_finite() || !inv1.is_finite() || !inv2.is_finite() {
                                        continue;
                                    }
                                    let p0 = [
                                        pp.half_w + (a.x * inv0) * pp.fx,
                                        pp.half_h - (a.y * inv0) * pp.fy,
                                        -inv0,
                                    ];
                                    let p1 = [
                                        pp.half_w + (b.x * inv1) * pp.fx,
                                        pp.half_h - (b.y * inv1) * pp.fy,
                                        -inv1,
                                    ];
                                    let p2 = [
                                        pp.half_w + (c.x * inv2) * pp.fx,
                                        pp.half_h - (c.y * inv2) * pp.fy,
                                        -inv2,
                                    ];
                                    emit_screen_clipped_tri(
                                        p0,
                                        p1,
                                        p2,
                                        orig_u32,
                                        local_counts,
                                        local_entries,
                                        local_clipped,
                                    )?;
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
            match persp {
                None => {
                    let p0 = proj_verts[i0 as usize];
                    let p1 = proj_verts[i1 as usize];
                    let p2 = proj_verts[i2 as usize];
                    if exceeds_guard_band(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], rw_i, rh_i) {
                        let (nc, gtris) = guard_band_clip_2d(p0, p1, p2, rw_i, rh_i);
                        for &(a, b, c) in gtris.iter().take(nc) {
                            let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                                a[0],
                                a[1],
                                b[0],
                                b[1],
                                c[0],
                                c[1],
                                rw_i,
                                rh_i,
                                is_rgss4,
                                opts.backface_culling,
                            ) else {
                                continue;
                            };
                            let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                            let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                            let ci = local_clipped.len();
                            local_clipped.push(ClippedTri {
                                v0: a,
                                v1: b,
                                v2: c,
                                orig_tri_idx: orig_u32,
                            });
                            emit_strip_entries(
                                TriRef::clipped(ci)?,
                                b0,
                                b1,
                                local_counts,
                                local_entries,
                            );
                        }
                        return Ok(());
                    }
                    let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                        p0[0],
                        p0[1],
                        p1[0],
                        p1[1],
                        p2[0],
                        p2[1],
                        rw_i,
                        rh_i,
                        is_rgss4,
                        opts.backface_culling,
                    ) else {
                        return Ok(());
                    };
                    let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                    let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                    emit_strip_entries(
                        TriRef::original(tri_idx)?,
                        b0,
                        b1,
                        local_counts,
                        local_entries,
                    );
                }
                Some(pp) => {
                    let c0 = proj_verts[i0 as usize];
                    let c1 = proj_verts[i1 as usize];
                    let c2 = proj_verts[i2 as usize];
                    let in0 = c0[2] >= pp.near;
                    let in1 = c1[2] >= pp.near;
                    let in2 = c2[2] >= pp.near;
                    if !in0 && !in1 && !in2 {
                        return Ok(());
                    }
                    if in0 && in1 && in2 {
                        let inv0 = 1.0 / c0[2];
                        let inv1 = 1.0 / c1[2];
                        let inv2 = 1.0 / c2[2];
                        let p0 = [
                            pp.half_w + (c0[0] * inv0) * pp.fx,
                            pp.half_h - (c0[1] * inv0) * pp.fy,
                            -inv0,
                        ];
                        let p1 = [
                            pp.half_w + (c1[0] * inv1) * pp.fx,
                            pp.half_h - (c1[1] * inv1) * pp.fy,
                            -inv1,
                        ];
                        let p2 = [
                            pp.half_w + (c2[0] * inv2) * pp.fx,
                            pp.half_h - (c2[1] * inv2) * pp.fy,
                            -inv2,
                        ];
                        if exceeds_guard_band(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], rw_i, rh_i)
                        {
                            let (nc, gtris) = guard_band_clip_2d(p0, p1, p2, rw_i, rh_i);
                            for &(a, b, c) in gtris.iter().take(nc) {
                                let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                                    a[0],
                                    a[1],
                                    b[0],
                                    b[1],
                                    c[0],
                                    c[1],
                                    rw_i,
                                    rh_i,
                                    is_rgss4,
                                    opts.backface_culling,
                                ) else {
                                    continue;
                                };
                                let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                                let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                                let ci = local_clipped.len();
                                local_clipped.push(ClippedTri {
                                    v0: a,
                                    v1: b,
                                    v2: c,
                                    orig_tri_idx: orig_u32,
                                });
                                emit_strip_entries(
                                    TriRef::clipped(ci)?,
                                    b0,
                                    b1,
                                    local_counts,
                                    local_entries,
                                );
                            }
                            return Ok(());
                        }
                        let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                            p0[0],
                            p0[1],
                            p1[0],
                            p1[1],
                            p2[0],
                            p2[1],
                            rw_i,
                            rh_i,
                            is_rgss4,
                            opts.backface_culling,
                        ) else {
                            return Ok(());
                        };
                        let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                        let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                        emit_strip_entries(
                            TriRef::original(tri_idx)?,
                            b0,
                            b1,
                            local_counts,
                            local_entries,
                        );
                    } else {
                        let v0 = Vec3::from_array(c0);
                        let v1 = Vec3::from_array(c1);
                        let v2 = Vec3::from_array(c2);
                        let (n_clipped, tris) = clip_near_plane(v0, v1, v2, pp.near);
                        for &(a, b, c) in tris.iter().take(n_clipped) {
                            let inv0 = 1.0 / a.z;
                            let inv1 = 1.0 / b.z;
                            let inv2 = 1.0 / c.z;
                            if !inv0.is_finite() || !inv1.is_finite() || !inv2.is_finite() {
                                continue;
                            }
                            let p0 = [
                                pp.half_w + (a.x * inv0) * pp.fx,
                                pp.half_h - (a.y * inv0) * pp.fy,
                                -inv0,
                            ];
                            let p1 = [
                                pp.half_w + (b.x * inv1) * pp.fx,
                                pp.half_h - (b.y * inv1) * pp.fy,
                                -inv1,
                            ];
                            let p2 = [
                                pp.half_w + (c.x * inv2) * pp.fx,
                                pp.half_h - (c.y * inv2) * pp.fy,
                                -inv2,
                            ];
                            if exceeds_guard_band(
                                p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], rw_i, rh_i,
                            ) {
                                let (ng, gtris) = guard_band_clip_2d(p0, p1, p2, rw_i, rh_i);
                                for &(ga, gb, gc) in gtris.iter().take(ng) {
                                    let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                                        ga[0],
                                        ga[1],
                                        gb[0],
                                        gb[1],
                                        gc[0],
                                        gc[1],
                                        rw_i,
                                        rh_i,
                                        is_rgss4,
                                        opts.backface_culling,
                                    ) else {
                                        continue;
                                    };
                                    let b0 = (min_y / tile_sub_i).min(max_band) as usize;
                                    let b1 = (max_y / tile_sub_i).min(max_band) as usize;
                                    let ci = local_clipped.len();
                                    local_clipped.push(ClippedTri {
                                        v0: ga,
                                        v1: gb,
                                        v2: gc,
                                        orig_tri_idx: orig_u32,
                                    });
                                    emit_strip_entries(
                                        TriRef::clipped(ci)?,
                                        b0,
                                        b1,
                                        local_counts,
                                        local_entries,
                                    );
                                }
                            } else {
                                let Some((min_y, max_y)) = quick_quant_area_and_bbox(
                                    p0[0],
                                    p0[1],
                                    p1[0],
                                    p1[1],
                                    p2[0],
                                    p2[1],
                                    rw_i,
                                    rh_i,
                                    is_rgss4,
                                    opts.backface_culling,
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
                                    orig_tri_idx: orig_u32,
                                });
                                emit_strip_entries(
                                    TriRef::clipped(ci)?,
                                    b0,
                                    b1,
                                    local_counts,
                                    local_entries,
                                );
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        let mut enter_counts = vec![0usize; num_bands];
        let mut clipped_tris: Vec<ClippedTri> = Vec::new();
        let enter_tris: Vec<TriRef>;

        if let (Some(mi), Some(ref vis_m)) = (meshlets_opt, visible_meshlets) {
            let m_len = vis_m.len();
            let t_threads = intra_view_threads(allow_parallel, m_len, 256).min(max_threads.max(1));

            let bin_meshlet_slice =
                |slice: &[u32]| -> Result<(Vec<usize>, Vec<BinEntry>, Vec<ClippedTri>), String> {
                    let mut local_counts = vec![0usize; num_bands];
                    let mut local_entries = Vec::with_capacity((slice.len() * 64).min(1_048_576));
                    let mut local_clipped = Vec::new();
                    for &m_idx in slice {
                        let m = &mi.meshlets[m_idx as usize];
                        let start = m.tri_start as usize;
                        let end = start + m.tri_count as usize;
                        if mi.tri_order.is_empty() {
                            for tri_idx in start..end {
                                process_triangle(
                                    tri_idx,
                                    &mut local_counts,
                                    &mut local_entries,
                                    &mut local_clipped,
                                )?;
                            }
                        } else {
                            for &tri_idx in &mi.tri_order[start..end] {
                                process_triangle(
                                    tri_idx as usize,
                                    &mut local_counts,
                                    &mut local_entries,
                                    &mut local_clipped,
                                )?;
                            }
                        }
                    }
                    Ok((local_counts, local_entries, local_clipped))
                };

            if t_threads <= 1 {
                let (lc, le, lclip) = bin_meshlet_slice(vis_m)?;
                enter_counts = lc;
                clipped_tris = lclip;
                let mut total = 0usize;
                let mut cursors = Vec::with_capacity(num_bands);
                for &c in &enter_counts {
                    cursors.push(total);
                    total += c;
                }
                let mut tris = vec![TriRef(0); total];
                for e in le {
                    let cur = &mut cursors[e.band as usize];
                    tris[*cur] = e.tref;
                    *cur += 1;
                }
                enter_tris = tris;
            } else {
                let chunk = m_len.div_ceil(t_threads);
                let partials: Vec<Result<(Vec<usize>, Vec<BinEntry>, Vec<ClippedTri>), String>> =
                    thread::scope(|s| {
                        let mut handles = Vec::with_capacity(t_threads);
                        for sl in vis_m.chunks(chunk) {
                            handles.push(s.spawn(move || bin_meshlet_slice(sl)));
                        }
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join()
                                    .map_err(|_| "Meshlet binning thread panicked".to_string())?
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
        } else {
            let t_len = scene.indices.len();
            let t_threads =
                intra_view_threads(allow_parallel, t_len, 32_768).min(max_threads.max(1));

            let bin_range =
                |start: usize,
                 end: usize|
                 -> Result<(Vec<usize>, Vec<BinEntry>, Vec<ClippedTri>), String> {
                    let mut local_counts = vec![0usize; num_bands];
                    let est_cap = if opts.backface_culling {
                        (end - start) / 2
                    } else {
                        end - start
                    };
                    let mut local_entries = Vec::with_capacity(est_cap.min(1_048_576));
                    let mut local_clipped = Vec::new();
                    for tri_idx in start..end {
                        process_triangle(
                            tri_idx,
                            &mut local_counts,
                            &mut local_entries,
                            &mut local_clipped,
                        )?;
                    }
                    Ok((local_counts, local_entries, local_clipped))
                };

            if t_threads <= 1 {
                let (lc, le, lclip) = bin_range(0, t_len)?;
                enter_counts = lc;
                clipped_tris = lclip;
                let mut total = 0usize;
                let mut cursors = Vec::with_capacity(num_bands);
                for &c in &enter_counts {
                    cursors.push(total);
                    total += c;
                }
                let mut tris = vec![TriRef(0); total];
                for e in le {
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
                            handles.push(s.spawn(move || bin_range(start, end)));
                            start = end;
                        }
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join()
                                    .map_err(|_| "Range binning thread panicked".to_string())?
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
            base_color_override: opts.base_color_override,
            has_part_colors,
            light: resolved_light,
            clip_plane,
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
    fn lookup_part_cached(
        &self,
        tri_idx: usize,
        part_cursor: &mut usize,
    ) -> (u32, Option<[u8; 3]>) {
        if (!self.color_by_part && !self.has_part_colors) || self.part_ends.is_empty() {
            return (0, None);
        }
        if self.part_ends.len() == 1 {
            return (self.part_ends[0].1, self.part_ends[0].2);
        }
        let pos = *part_cursor;
        if pos < self.part_ends.len() {
            let start = if pos == 0 {
                0
            } else {
                self.part_ends[pos - 1].0
            };
            if tri_idx >= start && tri_idx < self.part_ends[pos].0 {
                return (self.part_ends[pos].1, self.part_ends[pos].2);
            }
        }
        let new_pos = self
            .part_ends
            .partition_point(|&(end, _, _)| end <= tri_idx);
        *part_cursor = new_pos;
        self.part_ends
            .get(new_pos)
            .map_or((0, None), |&(_, part_idx, col)| (part_idx, col))
    }

    /// Deferred Visibility Buffer shader: evaluated ONLY for triangles that survive Z-test
    /// (including near-plane and guard-band clipped fragments via `orig_tri_idx`, A5).
    #[inline]
    fn shade_vis_id(&self, scene: &Scene, vis_id: u32, part_cursor: &mut usize) -> u32 {
        let tri_idx = vis_id as usize;
        let [i0, i1, i2] = scene.indices[tri_idx];
        let (part_idx, part_col) = self.lookup_part_cached(tri_idx, part_cursor);
        let base = resolve_tri_color(
            scene,
            tri_idx,
            part_idx,
            part_col,
            self.color_by_part,
            self.base_color,
            self.base_color_override,
        );
        let cp_ref = self.clip_plane.as_ref();
        let shaded = match self.persp {
            None => {
                let p0 = self.proj_verts[i0 as usize];
                let p1 = self.proj_verts[i1 as usize];
                let p2 = self.proj_verts[i2 as usize];
                shade_triangle(
                    Vec3::new(p0[0], -p0[1], p0[2]),
                    Vec3::new(p1[0], -p1[1], p1[2]),
                    Vec3::new(p2[0], -p2[1], p2[2]),
                    base,
                    false,
                    &self.light,
                    cp_ref,
                )
            }
            Some(_) => {
                let c0 = self.proj_verts[i0 as usize];
                let c1 = self.proj_verts[i1 as usize];
                let c2 = self.proj_verts[i2 as usize];
                shade_triangle(
                    Vec3::from_array(c0),
                    Vec3::from_array(c1),
                    Vec3::from_array(c2),
                    base,
                    true,
                    &self.light,
                    cp_ref,
                )
            }
        };
        shaded.unwrap_or_else(|| {
            pack_rgb([
                (base[0] as f32 * 0.5) as u8,
                (base[1] as f32 * 0.5) as u8,
                (base[2] as f32 * 0.5) as u8,
            ])
        })
    }

    /// Build compact 80-byte `TriSetup` WITHOUT shading (Visibility Buffer defers shading!).
    #[inline]
    fn build_setup(&self, scene: &Scene, tref: TriRef) -> Option<TriSetup> {
        let rw_i = self.rw as i32;
        let rh_i = self.rh as i32;
        let is_rgss4 = self.aa_mode == AaMode::Rgss4;
        if tref.is_clipped() {
            let ct = &self.clipped_tris[tref.index()];
            return TriSetup::build(
                ct.orig_tri_idx,
                ct.v0[0],
                ct.v0[1],
                ct.v0[2],
                ct.v1[0],
                ct.v1[1],
                ct.v1[2],
                ct.v2[0],
                ct.v2[1],
                ct.v2[2],
                rw_i,
                rh_i,
                is_rgss4,
                self.backface_culling,
            );
        }

        let tri_idx = tref.index();
        let vis_id = tri_idx as u32;
        let [i0, i1, i2] = scene.indices[tri_idx];
        match self.persp {
            None => {
                let p0 = self.proj_verts[i0 as usize];
                let p1 = self.proj_verts[i1 as usize];
                let p2 = self.proj_verts[i2 as usize];
                TriSetup::build(
                    vis_id,
                    p0[0],
                    p0[1],
                    p0[2],
                    p1[0],
                    p1[1],
                    p1[2],
                    p2[0],
                    p2[1],
                    p2[2],
                    rw_i,
                    rh_i,
                    is_rgss4,
                    self.backface_culling,
                )
            }
            Some(pp) => {
                let c0 = self.proj_verts[i0 as usize];
                let c1 = self.proj_verts[i1 as usize];
                let c2 = self.proj_verts[i2 as usize];
                let inv0 = 1.0 / c0[2];
                let inv1 = 1.0 / c1[2];
                let inv2 = 1.0 / c2[2];
                TriSetup::build(
                    vis_id,
                    pp.half_w + (c0[0] * inv0) * pp.fx,
                    pp.half_h - (c0[1] * inv0) * pp.fy,
                    -inv0,
                    pp.half_w + (c1[0] * inv1) * pp.fx,
                    pp.half_h - (c1[1] * inv1) * pp.fy,
                    -inv1,
                    pp.half_w + (c2[0] * inv2) * pp.fx,
                    pp.half_h - (c2[1] * inv2) * pp.fy,
                    -inv2,
                    rw_i,
                    rh_i,
                    is_rgss4,
                    self.backface_culling,
                )
            }
        }
    }

    fn advance_active(&self, scene: &Scene, band: usize, active: &mut Vec<TriSetup>) {
        let band_sub_y0 = (band * self.tile_sub) as i16;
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
            if z_raw < 0.0 {
                let lin = -1.0 / z_raw;
                if lin.is_finite() {
                    lin
                } else {
                    f32::INFINITY
                }
            } else {
                f32::INFINITY
            }
        } else {
            z_raw / self.coord_scale as f32
        }
    }

    /// Iterate merged small + wide triangles touching tile `tx` in exact `ai` draw order.
    #[inline(always)]
    fn for_each_tile_tri<F: FnMut(&TriSetup)>(
        tx: u16,
        active: &[TriSetup],
        small_tris: &[u32],
        wide_spans: &[(u32, u16, u16)],
        mut f: F,
    ) {
        if wide_spans.is_empty() {
            for &ai in small_tris {
                f(&active[ai as usize]);
            }
            return;
        }
        let mut si = 0usize;
        let mut wi = 0usize;
        while si < small_tris.len() && wi < wide_spans.len() {
            let (wai, w0, w1) = wide_spans[wi];
            if tx < w0 || tx > w1 {
                wi += 1;
                continue;
            }
            let sai = small_tris[si];
            if sai < wai {
                f(&active[sai as usize]);
                si += 1;
            } else {
                f(&active[wai as usize]);
                wi += 1;
            }
        }
        while si < small_tris.len() {
            f(&active[small_tris[si] as usize]);
            si += 1;
        }
        while wi < wide_spans.len() {
            let (wai, w0, w1) = wide_spans[wi];
            if tx >= w0 && tx <= w1 {
                f(&active[wai as usize]);
            }
            wi += 1;
        }
    }

    /// Rasterize one tile `tx` into the Visibility Buffer and resolve surviving pixels to `band_rgb`/`band_z`.
    #[allow(clippy::too_many_arguments)]
    fn rasterize_single_tile(
        &self,
        scene: &Scene,
        tx: usize,
        out_y0: usize,
        out_h: usize,
        sub_y0: i32,
        sub_h: i32,
        active: &[TriSetup],
        small_tris: &[u32],
        wide_spans: &[(u32, u16, u16)],
        band_rgb: &mut [u8],
        band_z: &mut Option<&mut [f32]>,
        dst_stride_px: usize,
        dst_x_offset: usize,
        rgss_state: &mut TileStateRgss4,
        grid16_state: &mut TileStateGrid<16, 256, 16>,
        grid32_state: &mut TileStateGrid<32, 1024, 64>,
    ) {
        let out_x0 = tx * self.tile_out;
        let out_w = (self.width - out_x0).min(self.tile_out);
        let tx_u16 = tx as u16;

        let has_wide = wide_spans
            .iter()
            .any(|&(_, w0, w1)| tx_u16 >= w0 && tx_u16 <= w1);
        if small_tris.is_empty() && !has_wide {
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
        let is_persp = self.persp.is_some();
        let mut shade_cache = TileShadeCache::new();

        match self.aa_mode {
            AaMode::None => {
                grid16_state.reset(out_h);
                Self::for_each_tile_tri(tx_u16, active, small_tris, wide_spans, |tri| {
                    grid16_state.rasterize_tri(tri, sub_x0, sub_y0, sub_w, sub_h);
                });

                for ly in 0..out_h {
                    let sy = ly * 16;
                    let gy = out_y0 + ly;
                    let dst_px_row = ly * dst_stride_px + dst_x_offset + out_x0;
                    let dst_row_off = dst_px_row * 3;
                    for lx in 0..out_w {
                        let vis = grid16_state.vis[sy + lx];
                        let c = if vis == VIS_EMPTY {
                            if let Some(ref grid) = self.grid {
                                pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background))
                            } else {
                                self.bg_packed
                            }
                        } else {
                            shade_cache.lookup_or_shade(self, scene, vis)
                        };
                        let di = dst_row_off + lx * 3;
                        band_rgb[di] = (c & 0xFF) as u8;
                        band_rgb[di + 1] = ((c >> 8) & 0xFF) as u8;
                        band_rgb[di + 2] = ((c >> 16) & 0xFF) as u8;
                        if let Some(ref mut bz) = band_z {
                            bz[dst_px_row + lx] = self.decode_depth(grid16_state.z[sy + lx]);
                        }
                    }
                }
            }

            AaMode::Rgss4 => {
                rgss_state.reset(out_h);
                Self::for_each_tile_tri(tx_u16, active, small_tris, wide_spans, |tri| {
                    rgss_state.rasterize_tri(tri, sub_x0, sub_y0, sub_w, sub_h);
                });

                for ly in 0..out_h {
                    let sy = ly * 16;
                    let gy = out_y0 + ly;
                    let dst_px_row = ly * dst_stride_px + dst_x_offset + out_x0;
                    let dst_row_off = dst_px_row * 3;
                    for lx in 0..out_w {
                        let idx = sy + lx;
                        let [v0, v1, v2, v3] = rgss_state.vis[idx];
                        let di = dst_row_off + lx * 3;

                        if v0 == v1 && v0 == v2 && v0 == v3 {
                            let c = if v0 == VIS_EMPTY {
                                if let Some(ref grid) = self.grid {
                                    pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background))
                                } else {
                                    self.bg_packed
                                }
                            } else {
                                shade_cache.lookup_or_shade(self, scene, v0)
                            };
                            band_rgb[di] = (c & 0xFF) as u8;
                            band_rgb[di + 1] = ((c >> 8) & 0xFF) as u8;
                            band_rgb[di + 2] = ((c >> 16) & 0xFF) as u8;
                        } else {
                            let bg = if let Some(ref grid) = self.grid {
                                pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background))
                            } else {
                                self.bg_packed
                            };
                            let c0 = if v0 == VIS_EMPTY {
                                bg
                            } else {
                                shade_cache.lookup_or_shade(self, scene, v0)
                            };
                            let c1 = if v1 == VIS_EMPTY {
                                bg
                            } else {
                                shade_cache.lookup_or_shade(self, scene, v1)
                            };
                            let c2 = if v2 == VIS_EMPTY {
                                bg
                            } else {
                                shade_cache.lookup_or_shade(self, scene, v2)
                            };
                            let c3 = if v3 == VIS_EMPTY {
                                bg
                            } else {
                                shade_cache.lookup_or_shade(self, scene, v3)
                            };

                            band_rgb[di] =
                                (((c0 & 0xFF) + (c1 & 0xFF) + (c2 & 0xFF) + (c3 & 0xFF) + 2) >> 2)
                                    as u8;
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
                            let [zr0, zr1, zr2, zr3] = rgss_state.z[idx];
                            if zr0.is_finite()
                                && zr1.is_finite()
                                && zr2.is_finite()
                                && zr3.is_finite()
                            {
                                let z0 = self.decode_depth(zr0);
                                let z1 = self.decode_depth(zr1);
                                let z2 = self.decode_depth(zr2);
                                let z3 = self.decode_depth(zr3);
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
                                    bz[dst_px_row + lx] =
                                        if coherent { z_avg } else { f32::INFINITY };
                                } else {
                                    bz[dst_px_row + lx] = f32::INFINITY;
                                }
                            } else {
                                bz[dst_px_row + lx] = f32::INFINITY;
                            }
                        }
                    }
                }
            }

            AaMode::Grid4x4 => {
                grid32_state.reset(sub_h as usize);
                Self::for_each_tile_tri(tx_u16, active, small_tris, wide_spans, |tri| {
                    grid32_state.rasterize_tri(tri, sub_x0, sub_y0, sub_w, sub_h);
                });

                for ly in 0..out_h {
                    let sy_base = ly * 4;
                    let gy = out_y0 + ly;
                    let dst_px_row = ly * dst_stride_px + dst_x_offset + out_x0;
                    let dst_row_off = dst_px_row * 3;
                    for lx in 0..out_w {
                        let sx_base = lx * 4;
                        let first_v = grid32_state.vis[sy_base * 32 + sx_base];
                        let mut uniform_v = true;
                        for dy in 0..4 {
                            let row = (sy_base + dy) * 32 + sx_base;
                            if grid32_state.vis[row] != first_v
                                || grid32_state.vis[row + 1] != first_v
                                || grid32_state.vis[row + 2] != first_v
                                || grid32_state.vis[row + 3] != first_v
                            {
                                uniform_v = false;
                                break;
                            }
                        }

                        let di = dst_row_off + lx * 3;
                        if uniform_v {
                            let c = if first_v == VIS_EMPTY {
                                if let Some(ref grid) = self.grid {
                                    pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background))
                                } else {
                                    self.bg_packed
                                }
                            } else {
                                shade_cache.lookup_or_shade(self, scene, first_v)
                            };
                            band_rgb[di] = (c & 0xFF) as u8;
                            band_rgb[di + 1] = ((c >> 8) & 0xFF) as u8;
                            band_rgb[di + 2] = ((c >> 16) & 0xFF) as u8;
                        } else {
                            let bg = if let Some(ref grid) = self.grid {
                                pack_rgb(grid.bg_color_at(out_x0 + lx, gy, self.background))
                            } else {
                                self.bg_packed
                            };
                            let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                            for dy in 0..4 {
                                let row = (sy_base + dy) * 32 + sx_base;
                                for dx in 0..4 {
                                    let v = grid32_state.vis[row + dx];
                                    let c = if v == VIS_EMPTY {
                                        bg
                                    } else {
                                        shade_cache.lookup_or_shade(self, scene, v)
                                    };
                                    sr += c & 0xFF;
                                    sg += (c >> 8) & 0xFF;
                                    sb += (c >> 16) & 0xFF;
                                }
                            }
                            band_rgb[di] = ((sr + 8) >> 4) as u8;
                            band_rgb[di + 1] = ((sg + 8) >> 4) as u8;
                            band_rgb[di + 2] = ((sb + 8) >> 4) as u8;
                        }

                        if let Some(ref mut bz) = band_z {
                            let mut z_sum = 0.0f32;
                            let mut z_min = f32::INFINITY;
                            let mut z_max = f32::NEG_INFINITY;
                            let mut z_cnt = 0u32;
                            for dy in 0..4 {
                                let row = (sy_base + dy) * 32 + sx_base;
                                for dx in 0..4 {
                                    let zd = self.decode_depth(grid32_state.z[row + dx]);
                                    if zd.is_finite() {
                                        z_sum += zd;
                                        z_min = fmin(z_min, zd);
                                        z_max = fmax(z_max, zd);
                                        z_cnt += 1;
                                    }
                                }
                            }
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
        scene: &Scene,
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

        // Two-level binning: triangles spanning `<= WIDE_TILE_SPAN_THRESHOLD` inclusive tiles
        // (`tx1 - tx0 < 4`) enter dense local tile lists; wider triangles use chunk-filtered lists (§10.9).
        scratch.spans_small.clear();
        scratch.spans_wide.clear();
        for (ai, s) in active.iter().enumerate() {
            if let Some((bx0, bx1)) = s.band_x_span(sub_y0, sub_y1) {
                let tx0 = (bx0 / tile_sub_i).clamp(0, max_tx) as u16;
                let tx1 = (bx1 / tile_sub_i).clamp(0, max_tx) as u16;
                if tx1 - tx0 < WIDE_TILE_SPAN_THRESHOLD {
                    scratch.spans_small.push((ai as u32, tx0, tx1));
                } else {
                    scratch.spans_wide.push((ai as u32, tx0, tx1));
                }
            }
        }

        if scratch.spans_small.is_empty() && scratch.spans_wide.is_empty() {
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

        let small_len = scratch.spans_small.len();

        let mut tx_base = 0usize;
        while tx_base < self.num_tiles_x {
            let tx_end = (tx_base + TILE_COL_CHUNK).min(self.num_tiles_x);
            let chunk_tiles = tx_end - tx_base;
            let lo_u16 = tx_base as u16;
            let hi_u16 = (tx_end - 1) as u16;

            // Pre-filter wide spans to this 32-tile chunk (§10.9) so tiles never scan unrelated wide spans.
            scratch.chunk_wide.clear();
            for &(ai, tx0, tx1) in &scratch.spans_wide {
                if tx1 >= lo_u16 && tx0 <= hi_u16 {
                    scratch.chunk_wide.push((ai, tx0, tx1));
                }
            }

            scratch.tile_counts.clear();
            scratch.tile_counts.resize(chunk_tiles, 0);
            for i in 0..small_len {
                let (_, tx0, tx1) = scratch.spans_small[i];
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
                    for i in 0..small_len {
                        let (ai, tx0, tx1) = scratch.spans_small[i];
                        if tx_u16 >= tx0 && tx_u16 <= tx1 {
                            scratch.tile_tris.push(ai);
                        }
                    }
                    self.rasterize_single_tile(
                        scene,
                        tx,
                        out_y0,
                        out_h,
                        sub_y0,
                        sub_h,
                        active,
                        &scratch.tile_tris,
                        &scratch.chunk_wide,
                        band_rgb,
                        &mut band_z,
                        dst_stride_px,
                        dst_x_offset,
                        &mut scratch.rgss_state,
                        &mut scratch.grid16_state,
                        &mut scratch.grid32_state,
                    );
                }
            } else {
                scratch.tile_tris.clear();
                scratch.tile_tris.resize(total_hits, 0);
                scratch
                    .tile_counts
                    .copy_from_slice(&scratch.tile_offsets[..chunk_tiles]);

                for i in 0..small_len {
                    let (ai, tx0, tx1) = scratch.spans_small[i];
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
                        scene,
                        tx,
                        out_y0,
                        out_h,
                        sub_y0,
                        sub_h,
                        active,
                        &scratch.tile_tris[t_start..t_end],
                        &scratch.chunk_wide,
                        band_rgb,
                        &mut band_z,
                        dst_stride_px,
                        dst_x_offset,
                        &mut scratch.rgss_state,
                        &mut scratch.grid16_state,
                        &mut scratch.grid32_state,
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
                            scene,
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
fn fill_rect_bg(band_rgb: &mut [u8], stride_px: usize, x0: usize, w: usize, h: usize, bg: [u8; 3]) {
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
fn fill_rect_z_inf(band_z: &mut [f32], stride_px: usize, x0: usize, w: usize, h: usize) {
    for ly in 0..h {
        let start = ly * stride_px + x0;
        band_z[start..start + w].fill(f32::INFINITY);
    }
}

/// Screen-space directional CAD Cavity + soft contact AO over a 3-band streaming depth ring.
///
/// - For orthographic views, evaluates opposite-pair second-order depth curvature in pixel depth units.
/// - For perspective views, evaluates curvature in inverse depth `q = 1 / Z` where flat tilted
///   planes are strictly affine (`(q+ + q-)/2 - q0 == 0`) so flat faces get ZERO false brightening
///   or darkening.
/// - Directional sky-light asymmetry (inspired by OSPRay `scivis`): vertical/diagonal pairs subtly
///   emphasize overhang shadows (`zm` above closer -> `1.12x`) and top-lit convex bevels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_cad_cavity_band(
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
    // `(dx, dy, r_px, has_vertical)`: for `has_vertical = true`, `zp` is BELOW (`+dy`) and `zm` is ABOVE (`-dy`).
    const INNER_PAIRS: [(isize, isize, f32, bool); 4] = [
        (2, 0, 2.0, false),
        (0, 2, 2.0, true),
        (2, 2, 2.828_427_1, true),
        (-2, 2, 2.828_427_1, true),
    ];
    const OUTER_PAIRS: [(isize, isize, f32, bool); 4] = [
        (5, 0, 5.0, false),
        (0, 5, 5.0, true),
        (4, 4, 5.656_854_2, true),
        (-4, 4, 5.656_854_2, true),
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
    #[allow(clippy::too_many_arguments)]
    fn pair_contrib(
        zc: f32,
        zp_below: f32,
        zm_above: f32,
        r_px: f32,
        has_vertical: bool,
        persp_fy_out: Option<(f32, f32)>,
        max_dz: f32,
        valley_thresh: f32,
        valley_gain: f32,
        ridge_thresh: f32,
        ridge_gain: f32,
        weight: f32,
        valley: &mut f32,
        ridge: &mut f32,
    ) {
        if !zp_below.is_finite() || !zm_above.is_finite() {
            return;
        }
        let (dp, dm, max_abs) = match persp_fy_out {
            Some((fy_out, inv_zc_fy)) => {
                let zc_s = zc.max(f32::MIN_POSITIVE);
                let zp_s = zp_below.max(f32::MIN_POSITIVE);
                let zm_s = zm_above.max(f32::MIN_POSITIVE);
                let dp_lin = (zc_s - zp_s) * inv_zc_fy;
                let dm_lin = (zc_s - zm_s) * inv_zc_fy;
                let max_lin = dp_lin.abs().max(dm_lin.abs());
                let dp_inv = (zc_s / zp_s - 1.0) * fy_out;
                let dm_inv = (zc_s / zm_s - 1.0) * fy_out;
                (dp_inv, dm_inv, max_lin)
            }
            None => {
                let dp = zc - zp_below;
                let dm = zc - zm_above;
                (dp, dm, dp.abs().max(dm.abs()))
            }
        };
        if max_abs < max_dz {
            let curv = 0.5 * (dp + dm) / r_px;
            let t = max_abs / max_dz;
            let atten = 1.0 - t * t;
            if curv > valley_thresh {
                let sky_bias = if has_vertical {
                    if dm > dp {
                        1.12
                    } else {
                        0.88
                    }
                } else {
                    1.0
                };
                *valley +=
                    fmin((curv - valley_thresh) * valley_gain, 1.0) * atten * weight * sky_bias;
            } else if curv < -ridge_thresh {
                let sky_bias = if has_vertical {
                    if dm < dp {
                        1.12
                    } else {
                        0.90
                    }
                } else {
                    1.0
                };
                *ridge +=
                    fmin((-curv - ridge_thresh) * ridge_gain, 1.0) * atten * weight * sky_bias;
            }
        }
    }

    let inner_x0 = (panel_x0 + 5).min(panel_x1);
    let inner_x1 = panel_x1.saturating_sub(5).max(inner_x0);

    for ly in 0..cur_h {
        let y_i = ly as isize;
        let row_px = ly * stride_px;
        let cur_row = &cur_z[row_px..row_px + stride_px];

        if !cur_row[panel_x0..panel_x1].iter().any(|z| z.is_finite()) {
            continue;
        }

        let row_m5 = get_row(y_i - 5);
        let row_m4 = get_row(y_i - 4);
        let row_m2 = get_row(y_i - 2);
        let row_p2 = get_row(y_i + 2);
        let row_p4 = get_row(y_i + 4);
        let row_p5 = get_row(y_i + 5);

        for x in inner_x0..inner_x1 {
            let zc = cur_row[x];
            if !zc.is_finite() {
                continue;
            }
            let persp_px = persp_fy_out.map(|fy| (fy, fy / zc.max(f32::MIN_POSITIVE)));
            let mut valley = 0.0f32;
            let mut ridge = 0.0f32;

            pair_contrib(
                zc,
                cur_row[x + 2],
                cur_row[x - 2],
                2.0,
                false,
                persp_px,
                MAX_DZ_INNER,
                0.03,
                1.25,
                0.04,
                0.90,
                W_INNER,
                &mut valley,
                &mut ridge,
            );
            if let (Some(rp2), Some(rm2)) = (row_p2, row_m2) {
                pair_contrib(
                    zc,
                    rp2[x],
                    rm2[x],
                    2.0,
                    true,
                    persp_px,
                    MAX_DZ_INNER,
                    0.03,
                    1.25,
                    0.04,
                    0.90,
                    W_INNER,
                    &mut valley,
                    &mut ridge,
                );
                pair_contrib(
                    zc,
                    rp2[x + 2],
                    rm2[x - 2],
                    2.828_427_1,
                    true,
                    persp_px,
                    MAX_DZ_INNER,
                    0.03,
                    1.25,
                    0.04,
                    0.90,
                    W_INNER,
                    &mut valley,
                    &mut ridge,
                );
                pair_contrib(
                    zc,
                    rp2[x - 2],
                    rm2[x + 2],
                    2.828_427_1,
                    true,
                    persp_px,
                    MAX_DZ_INNER,
                    0.03,
                    1.25,
                    0.04,
                    0.90,
                    W_INNER,
                    &mut valley,
                    &mut ridge,
                );
            }

            pair_contrib(
                zc,
                cur_row[x + 5],
                cur_row[x - 5],
                5.0,
                false,
                persp_px,
                MAX_DZ_OUTER,
                0.025,
                1.15,
                0.04,
                0.70,
                W_OUTER,
                &mut valley,
                &mut ridge,
            );
            if let (Some(rp5), Some(rm5)) = (row_p5, row_m5) {
                pair_contrib(
                    zc,
                    rp5[x],
                    rm5[x],
                    5.0,
                    true,
                    persp_px,
                    MAX_DZ_OUTER,
                    0.025,
                    1.15,
                    0.04,
                    0.70,
                    W_OUTER,
                    &mut valley,
                    &mut ridge,
                );
            }
            if let (Some(rp4), Some(rm4)) = (row_p4, row_m4) {
                pair_contrib(
                    zc,
                    rp4[x + 4],
                    rm4[x - 4],
                    5.656_854_2,
                    true,
                    persp_px,
                    MAX_DZ_OUTER,
                    0.025,
                    1.15,
                    0.04,
                    0.70,
                    W_OUTER,
                    &mut valley,
                    &mut ridge,
                );
                pair_contrib(
                    zc,
                    rp4[x - 4],
                    rm4[x + 4],
                    5.656_854_2,
                    true,
                    persp_px,
                    MAX_DZ_OUTER,
                    0.025,
                    1.15,
                    0.04,
                    0.70,
                    W_OUTER,
                    &mut valley,
                    &mut ridge,
                );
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
                let persp_px = persp_fy_out.map(|fy| (fy, fy / zc.max(f32::MIN_POSITIVE)));
                let mut valley = 0.0f32;
                let mut ridge = 0.0f32;
                for &(dx, dy, r_px, has_v) in &INNER_PAIRS {
                    let zp = sample_z_border(x_i + dx, y_i + dy);
                    let zm = sample_z_border(x_i - dx, y_i - dy);
                    pair_contrib(
                        zc,
                        zp,
                        zm,
                        r_px,
                        has_v,
                        persp_px,
                        MAX_DZ_INNER,
                        0.03,
                        1.25,
                        0.04,
                        0.90,
                        W_INNER,
                        &mut valley,
                        &mut ridge,
                    );
                }
                for &(dx, dy, r_px, has_v) in &OUTER_PAIRS {
                    let zp = sample_z_border(x_i + dx, y_i + dy);
                    let zm = sample_z_border(x_i - dx, y_i - dy);
                    pair_contrib(
                        zc,
                        zp,
                        zm,
                        r_px,
                        has_v,
                        persp_px,
                        MAX_DZ_OUTER,
                        0.025,
                        1.15,
                        0.04,
                        0.70,
                        W_OUTER,
                        &mut valley,
                        &mut ridge,
                    );
                }
                if valley > 1e-4 || ridge > 1e-4 {
                    let ao = 1.0 - 0.34 * fmin(valley, 1.0);
                    let boost = 1.0 + 0.085 * fmin(ridge, 1.0);
                    let mul = ao * boost;
                    let di = (row_px + x) * 3;
                    cur_rgb[di] = fmin(fmax(cur_rgb[di] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                    cur_rgb[di + 1] =
                        fmin(fmax(cur_rgb[di + 1] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                    cur_rgb[di + 2] =
                        fmin(fmax(cur_rgb[di + 2] as f32 * mul + 0.5, 0.0), 255.0) as u8;
                }
            }
        }
    }
}

pub(crate) fn validate_scene_and_opts(scene: &Scene, opts: &RenderOptions) -> Result<(), String> {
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
    opts.light.validate()?;
    if let Some(ref cp) = opts.clip_plane {
        cp.validate()?;
    }
    Ok(())
}

/// Pure deterministic backend selector (never depends on runtime cache state, B6).
#[inline]
fn should_use_bvh4(scene: &Scene, opts: &RenderOptions, view_count: usize) -> bool {
    match opts.backend {
        RenderBackend::Raster => false,
        RenderBackend::Bvh4 => true,
        RenderBackend::Auto => view_count >= 4 && scene.indices.len() >= 8_000_000,
    }
}

pub fn render_single_camera(
    scene: &Scene,
    camera: &CameraSpec,
    opts: &RenderOptions,
) -> Result<Vec<u8>, String> {
    validate_scene_and_opts(scene, opts)?;
    let resolved = camera.resolve(&scene.aabb, opts.padding, opts.width, opts.height)?;
    render_resolved_to_png(
        scene,
        &resolved,
        opts,
        true,
        should_use_bvh4(scene, opts, 1),
    )
}

fn render_resolved_to_png(
    scene: &Scene,
    resolved: &ResolvedCamera,
    opts: &RenderOptions,
    allow_intra_parallel: bool,
    use_bvh4: bool,
) -> Result<Vec<u8>, String> {
    let avail = if allow_intra_parallel {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
    } else {
        1
    };

    if use_bvh4 {
        let bvh_threads = if allow_intra_parallel {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(16)
        } else {
            1
        };
        return render_bvh4_to_png(scene, resolved, opts, bvh_threads);
    }
    let num_bands = (opts.height as usize).div_ceil(opts.aa_mode.tile_out());
    let px_count = (opts.width as usize) * (opts.height as usize);
    // Keep parallel strip working buffer strictly bounded (<= 1024^2 = <= 7 MB even with cavity, S1);
    // larger frames (2048px–4096px) use the O(W) 3-band streaming ring.
    let use_strip_parallel =
        avail > 1 && scene.indices.len() >= 16_384 && num_bands >= 2 && px_count <= 1024 * 1024;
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
                scene,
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
            scene,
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
    let use_bvh4 = should_use_bvh4(scene, opts, items.len());
    if items.len() <= 1 {
        let mut out = Vec::with_capacity(items.len());
        if let Some((name, resolved)) = items.first() {
            out.push((
                name.clone(),
                render_resolved_to_png(scene, resolved, opts, true, use_bvh4)?,
            ));
        }
        return Ok(out);
    }

    // Warm up the active acceleration structure once across all cores before per-view workers start.
    if use_bvh4 {
        let _ = scene.get_or_build_bvh4();
        // For BVH4, tracing one view at a time across all cores preserves L2/L3 BVH node coherence
        // and keeps strip memory 4x lower than tracing all views concurrently.
        let mut out = Vec::with_capacity(items.len());
        for (name, resolved) in items {
            out.push((
                name.clone(),
                render_resolved_to_png(scene, resolved, opts, true, true)?,
            ));
        }
        return Ok(out);
    } else {
        let _ = scene.get_or_build_meshlets();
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
                render_resolved_to_png(scene, resolved, opts, false, use_bvh4)?,
            ));
        }
        return Ok(out);
    }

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
                    let png = render_resolved_to_png(scene, &items[i].1, opts, false, use_bvh4)?;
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
    for ((name, _), png_opt) in items.iter().zip(ordered) {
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

    let use_bvh4 = should_use_bvh4(scene, opts, 4);
    if use_bvh4 {
        let _ = scene.get_or_build_bvh4();
    } else {
        let _ = scene.get_or_build_meshlets();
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

    let avail_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let can_parallel = avail_threads > 1;
    let row_bytes = total_w * 3;
    let num_bands = ph.div_ceil(tile_out);
    let use_parallel_panels = can_parallel && pw * ph <= 1024 * 1024 && num_bands >= 2;

    // For large streaming BVH4 blueprints (> 1024x1024), use 64-row windows (8x fewer thread spawns, Opt #2).
    let stream_band_h = if use_bvh4 && !use_parallel_panels {
        64usize.min(ph).max(1)
    } else {
        tile_out
    };
    let stream_num_bands = ph.div_ceil(stream_band_h);

    let mut encoder = StreamingPngEncoder::new(total_w as u32, total_h as u32, opts.background)?;
    let band_px = if use_parallel_panels {
        0
    } else {
        total_w * stream_band_h
    };
    let mut rgb_ring = if band_px == 0 {
        Vec::new()
    } else if opts.cavity {
        vec![vec![0u8; band_px * 3], vec![0u8; band_px * 3]]
    } else {
        vec![vec![0u8; band_px * 3]]
    };
    let mut z_ring = if band_px > 0 && opts.cavity {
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

    for row_pair in 0..2 {
        let cam_l = &resolved[row_pair * 2];
        let cam_r = &resolved[row_pair * 2 + 1];
        let left_label = &panel_labels[row_pair * 2];
        let right_label = &panel_labels[row_pair * 2 + 1];
        let (lw, lbh) = panel_badge_sizes[row_pair * 2];
        let (rw_badge, _) = panel_badge_sizes[row_pair * 2 + 1];

        let title_bottom = 10 + lbh;
        let dim_y = ph.saturating_sub(dims_bh + 8);
        let show_dims_footer =
            show_labels && row_pair == 1 && pw >= dims_bw + 24 && dim_y >= title_bottom + 6;
        let reserve_bottom_left = if show_dims_footer { dims_bh + 12 } else { 0 };

        if use_parallel_panels {
            let panel_threads = (avail_threads / 2).clamp(1, 4);
            let panel_strips = if scene.indices.len() >= 16_384 {
                panel_threads.min(num_bands)
            } else {
                1
            };
            let (left_strips, right_strips) = thread::scope(|s| -> Result<_, String> {
                let hl = thread::Builder::new()
                    .spawn_scoped(s, move || {
                        if use_bvh4 {
                            render_bvh4_to_rgb_strips(
                                scene,
                                cam_l,
                                opts,
                                panel_threads,
                                reserve_bottom_left,
                            )
                        } else {
                            let v = PreparedView::prepare(
                                scene,
                                cam_l,
                                opts,
                                panel_threads,
                                panel_strips,
                            )?;
                            Ok::<_, String>(v.render_to_rgb_strips(
                                scene,
                                opts.cavity,
                                panel_strips,
                                reserve_bottom_left,
                            ))
                        }
                    })
                    .map_err(|e| format!("Failed spawning blueprint thread: {e}"))?;
                let right_s = if use_bvh4 {
                    render_bvh4_to_rgb_strips(scene, cam_r, opts, panel_threads, 0)?
                } else {
                    let right_v =
                        PreparedView::prepare(scene, cam_r, opts, panel_threads, panel_strips)?;
                    right_v.render_to_rgb_strips(scene, opts.cavity, panel_strips, 0)
                };
                let left_s = hl
                    .join()
                    .map_err(|_| "Blueprint left panel thread panicked".to_string())??;
                Ok((left_s, right_s))
            })?;

            // Zero-allocation row slice borrowing + per-band badge rendering (§10.10).
            let pw_bytes = pw * 3;
            let mut l_s = 0usize;
            let mut l_ly = 0usize;
            let mut r_s = 0usize;
            let mut r_ly = 0usize;
            let mut band_buf = vec![0u8; row_bytes * tile_out];

            let mut y = 0usize;
            while y < ph {
                let bh = (ph - y).min(tile_out);
                for by in 0..bh {
                    while l_s < left_strips.len() && l_ly >= left_strips[l_s].1 {
                        l_s += 1;
                        l_ly = 0;
                    }
                    while r_s < right_strips.len() && r_ly >= right_strips[r_s].1 {
                        r_s += 1;
                        r_ly = 0;
                    }
                    let dst_off = by * row_bytes;
                    let dst_row = &mut band_buf[dst_off..dst_off + row_bytes];
                    if l_s < left_strips.len() {
                        let loff = l_ly * pw_bytes;
                        dst_row[0..pw_bytes]
                            .copy_from_slice(&left_strips[l_s].2[loff..loff + pw_bytes]);
                        l_ly += 1;
                    }
                    if r_s < right_strips.len() {
                        let roff = r_ly * pw_bytes;
                        dst_row[pw_bytes..row_bytes]
                            .copy_from_slice(&right_strips[r_s].2[roff..roff + pw_bytes]);
                        r_ly += 1;
                    }
                    dst_row[pw_bytes..pw_bytes + 3].copy_from_slice(&border_color);
                    if row_pair == 1 && y + by == 0 {
                        for px in dst_row.chunks_exact_mut(3) {
                            px.copy_from_slice(&border_color);
                        }
                    }
                }
                if show_labels && pw >= 64 && ph >= 48 {
                    if pw > lw + 20 {
                        draw_badge_in_band(
                            &mut band_buf,
                            total_w,
                            y,
                            bh,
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
                    if pw > rw_badge + 20 {
                        draw_badge_in_band(
                            &mut band_buf,
                            total_w,
                            y,
                            bh,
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
                        draw_badge_in_band(
                            &mut band_buf,
                            total_w,
                            y,
                            bh,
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
                for by in 0..bh {
                    encoder.write_rgb_row(&band_buf[by * row_bytes..(by + 1) * row_bytes])?;
                }
                y += bh;
            }
            continue;
        }

        // Strictly O(W) streaming path for large panels (> 1024x1024) or single-threaded mode (S1).
        enum PairBackend {
            Raster {
                left: PreparedView,
                right: PreparedView,
            },
            Bvh4 {
                bvh: std::sync::Arc<crate::bvh::Bvh4>,
                left: BvhViewCtx,
                right: BvhViewCtx,
            },
        }
        let pair_backend = if use_bvh4 {
            let bvh = scene
                .get_or_build_bvh4()
                .ok_or_else(|| "Failed to build BVH4 acceleration structure".to_string())?;
            let left = BvhViewCtx::new(scene, &bvh, cam_l, opts)?;
            let right = BvhViewCtx::new(scene, &bvh, cam_r, opts)?;
            PairBackend::Bvh4 { bvh, left, right }
        } else {
            let left = PreparedView::prepare(scene, cam_l, opts, 1, 1)?;
            let right = PreparedView::prepare(scene, cam_r, opts, 1, 1)?;
            active_left.clear();
            active_right.clear();
            PairBackend::Raster { left, right }
        };
        let (left_fy, right_fy, left_grid, right_grid) = match &pair_backend {
            PairBackend::Raster { left, right } => (
                left.persp_fy_out(),
                right.persp_fy_out(),
                left.grid.as_ref(),
                right.grid.as_ref(),
            ),
            PairBackend::Bvh4 { left, right, .. } => (
                left.persp_fy_out(),
                right.persp_fy_out(),
                left.grid.as_ref(),
                right.grid.as_ref(),
            ),
        };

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
            let local_y0 = cur_band * stream_band_h;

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
                    &mut rgb_ring[cur_rgb_s],
                    total_w,
                    0,
                    pw,
                    prev_z,
                    &z_ring[cur_z_s],
                    out_h,
                    next_z,
                    left_fy,
                );
                apply_cad_cavity_band(
                    &mut rgb_ring[cur_rgb_s],
                    total_w,
                    pw,
                    total_w,
                    prev_z,
                    &z_ring[cur_z_s],
                    out_h,
                    next_z,
                    right_fy,
                );
            }

            let band_rgb = &mut rgb_ring[cur_rgb_s];
            if let Some(grid_l) = left_grid {
                grid_l.draw_labels_in_band(
                    band_rgb,
                    total_w,
                    0,
                    local_y0,
                    out_h,
                    reserve_bottom_left,
                );
            }
            if let Some(grid_r) = right_grid {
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
                if pw > rw_badge + 20 {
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

        for band in 0..stream_num_bands {
            let z_s = band % 3;
            let rgb_s = if opts.cavity { band % 2 } else { 0 };
            let local_y0 = band * stream_band_h;
            let out_h = (ph - local_y0).min(stream_band_h);
            match &pair_backend {
                PairBackend::Raster { left, right } => {
                    left.advance_active(scene, band, &mut active_left);
                    right.advance_active(scene, band, &mut active_right);
                    let bz_l = if opts.cavity {
                        Some(z_ring[z_s].as_mut_slice())
                    } else {
                        None
                    };
                    left.rasterize_active_band(
                        scene,
                        band,
                        &active_left,
                        &mut rgb_ring[rgb_s],
                        bz_l,
                        total_w,
                        0,
                        &mut scratch_left,
                    );
                    let bz_r = if opts.cavity {
                        Some(z_ring[z_s].as_mut_slice())
                    } else {
                        None
                    };
                    right.rasterize_active_band(
                        scene,
                        band,
                        &active_right,
                        &mut rgb_ring[rgb_s],
                        bz_r,
                        total_w,
                        pw,
                        &mut scratch_right,
                    );
                }
                PairBackend::Bvh4 { bvh, left, right } => {
                    let bz_l = if opts.cavity {
                        Some(z_ring[z_s].as_mut_slice())
                    } else {
                        None
                    };
                    left.trace_window_into_stride(
                        scene,
                        bvh,
                        opts,
                        local_y0,
                        out_h,
                        avail_threads,
                        &mut rgb_ring[rgb_s],
                        bz_l,
                        total_w,
                        0,
                    );
                    let bz_r = if opts.cavity {
                        Some(z_ring[z_s].as_mut_slice())
                    } else {
                        None
                    };
                    right.trace_window_into_stride(
                        scene,
                        bvh,
                        opts,
                        local_y0,
                        out_h,
                        avail_threads,
                        &mut rgb_ring[rgb_s],
                        bz_r,
                        total_w,
                        pw,
                    );
                }
            }
            h_ring[z_s] = out_h;

            if !opts.cavity {
                flush_pair_band(
                    &mut encoder,
                    &mut rgb_ring,
                    &z_ring,
                    &h_ring,
                    band,
                    false,
                    false,
                )?;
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

        if opts.cavity && stream_num_bands >= 1 {
            let last = stream_num_bands - 1;
            flush_pair_band(
                &mut encoder,
                &mut rgb_ring,
                &z_ring,
                &h_ring,
                last,
                stream_num_bands >= 2,
                false,
            )?;
        }
    }

    encoder.finish()
}

#[cfg(test)]
pub(crate) fn verify_strip_count_determinism_test_hook(
    scene: &Scene,
    cam: &CameraSpec,
    opts: &RenderOptions,
) {
    let resolved = cam
        .resolve(&scene.aabb, opts.padding, opts.width, opts.height)
        .unwrap();
    let v1 = PreparedView::prepare(scene, &resolved, opts, 1, 1).unwrap();
    let v4 = PreparedView::prepare(scene, &resolved, opts, 4, 4).unwrap();
    let s1 = v1.render_to_rgb_strips(scene, opts.cavity, 1, 0);
    let s4 = v4.render_to_rgb_strips(scene, opts.cavity, 4, 0);
    let mut flat1 = Vec::new();
    for (_, _, b) in s1 {
        flat1.extend_from_slice(&b);
    }
    let mut flat4 = Vec::new();
    for (_, _, b) in s4 {
        flat4.extend_from_slice(&b);
    }
    assert_eq!(
        flat1, flat4,
        "S2: Rendered pixels differed between 1-strip and 4-strip parallel schedules!"
    );
}
