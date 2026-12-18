use std::fs::File;
use std::path::PathBuf;

use modelator_render_core::camera::{CameraSpec, ProjectionMode};
use modelator_render_core::math::{Affine3MF, Vec3};
use modelator_render_core::mesh::Scene;
use modelator_render_core::rasterizer::{
    render_blueprint_sheet, render_scene_cameras, render_scene_views, render_single_camera, AaMode,
    ClipPlane, LightConfig, RenderBackend, RenderOptions,
};
use modelator_render_core::threemf;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMemoryView};

fn resolve_views(views: Option<Vec<String>>) -> PyResult<Vec<String>> {
    match views {
        None => Ok(vec!["front".into(), "right".into(), "top".into()]),
        Some(v) if v.is_empty() => Err(PyValueError::new_err("views cannot be empty")),
        Some(v) => Ok(v),
    }
}

fn parse_projection(name: &str) -> PyResult<ProjectionMode> {
    match name.to_ascii_lowercase().as_str() {
        "ortho" | "orthographic" => Ok(ProjectionMode::Orthographic),
        "persp" | "perspective" => Ok(ProjectionMode::Perspective),
        other => Err(PyValueError::new_err(format!(
            "Unknown projection '{other}'. Expected 'perspective' or 'orthographic'."
        ))),
    }
}

/// Fallible `PyBytes` creation that raises Python `MemoryError` on allocation failure instead of panicking.
fn bytes_to_py(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyBytes>> {
    let pb = PyBytes::new_bound_with(py, data.len(), |dst| {
        dst.copy_from_slice(data);
        Ok(())
    })?;
    Ok(pb.unbind())
}

/// Convert ordered `(name, png_bytes)` pairs into a Python `dict[str, bytes]` preserving order.
fn to_ordered_py_dict(py: Python<'_>, rendered: Vec<(String, Vec<u8>)>) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new_bound(py);
    for (name, bytes) in rendered {
        dict.set_item(name, bytes_to_py(py, &bytes)?)?;
    }
    Ok(dict.unbind())
}

#[allow(clippy::too_many_arguments)]
fn build_options(
    width: u32,
    height: u32,
    padding: f32,
    ssaa_level: u8,
    color_by_part: bool,
    backface_culling: bool,
    show_grid: bool,
    cavity: bool,
    background: Option<[u8; 3]>,
    base_color: Option<[u8; 3]>,
    backend: &str,
    light: Option<&PyLight>,
    clip_plane: Option<&PyClipPlane>,
) -> PyResult<RenderOptions> {
    let aa_mode = AaMode::from_level(ssaa_level).map_err(PyValueError::new_err)?;
    let render_backend = RenderBackend::from_name(backend).map_err(PyValueError::new_err)?;
    let mut opts = RenderOptions {
        width,
        height,
        padding,
        aa_mode,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        backend: render_backend,
        ..RenderOptions::default()
    };
    if let Some(bg) = background {
        opts.background = bg;
    }
    if let Some(bc) = base_color {
        opts.base_color = bc;
        opts.base_color_override = true;
    }
    if let Some(l) = light {
        l.config.validate().map_err(PyValueError::new_err)?;
        opts.light = l.config;
    }
    if let Some(cp) = clip_plane {
        cp.plane.validate().map_err(PyValueError::new_err)?;
        opts.clip_plane = Some(cp.plane);
    }
    Ok(opts)
}

fn parse_ssaa_arg(obj: &Bound<'_, PyAny>) -> PyResult<u8> {
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(if b { 2 } else { 1 });
    }
    if let Ok(i) = obj.extract::<i64>() {
        return match i {
            1 => Ok(1),
            2 => Ok(2),
            4 => Ok(4),
            other => Err(PyValueError::new_err(format!(
                "Unsupported ssaa level {other}. Expected False/True or 1, 2 (RGSS-4), or 4 (4x4 SSAA)."
            ))),
        };
    }
    Err(PyValueError::new_err(
        "ssaa must be a bool or int (1, 2, or 4)",
    ))
}

fn parse_ssaa_opt(ssaa: Option<&Bound<'_, PyAny>>) -> PyResult<u8> {
    match ssaa {
        Some(v) => parse_ssaa_arg(v),
        None => Ok(2),
    }
}

/// Inspect a Python buffer's `struct` format string for strict native-endian `expected_code`
/// (`'f'` for `float32`, `'I'` for `uint32`).
///
/// Explicitly avoids PyO3 0.22's inverted `is_matching_endian` check (which rejects `<f` and
/// accepts `>f` on little-endian hosts!) and supports unaligned C-contiguous byte views safely.
fn check_native_buffer_format(fmt: &str, expected_code: char, label: &str) -> PyResult<bool> {
    let mut chars = fmt.chars();
    let Some(first) = chars.next() else {
        return Ok(false);
    };
    let (prefix, rest) = match first {
        '@' | '=' | '<' | '>' | '!' => (Some(first), chars.as_str()),
        _ => (None, fmt),
    };
    let code_matches = rest.len() == 1
        && match rest.chars().next() {
            Some(c) if c == expected_code => true,
            // On 64-bit Windows (LLP64), `ctypes.c_uint32` / `array('L')` expose `'L'` (4-byte ulong).
            Some('L')
                if expected_code == 'I' && std::mem::size_of::<std::os::raw::c_ulong>() == 4 =>
            {
                true
            }
            _ => false,
        };
    if !code_matches {
        return Ok(false);
    }
    let is_wrong_endian = match prefix {
        None | Some('@') | Some('=') => false,
        Some('<') => !cfg!(target_endian = "little"),
        Some('>') | Some('!') => cfg!(target_endian = "little"),
        _ => true,
    };
    if is_wrong_endian {
        return Err(PyValueError::new_err(format!(
            "Non-native byte order '{fmt}' is not supported for {label}; use native endianness"
        )));
    }
    Ok(true)
}

/// Extract a C-contiguous native-endian `float32` buffer directly into `Vec<[f32; 3]>` in a
/// single allocation (zero intermediate flat `Vec<f32>` copy, alignment-safe, endian-safe).
/// Returns `Ok(None)` if `obj` is not a buffer of format `f` (so callers can fall back to sequences).
fn try_extract_f32_triples_from_buffer(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    label: &str,
    strict: bool,
) -> PyResult<Option<Vec<[f32; 3]>>> {
    let mv = match PyMemoryView::from_bound(obj) {
        Ok(m) => m,
        Err(_) if !strict => return Ok(None),
        Err(e) => {
            return Err(PyValueError::new_err(format!(
                "{label} must export the Python buffer protocol: {e}"
            )));
        }
    };

    let fmt: String = mv.getattr("format")?.extract()?;
    if !check_native_buffer_format(&fmt, 'f', label)? {
        if strict {
            return Err(PyValueError::new_err(format!(
                "{label} buffer must have native float32 format ('f'), got '{fmt}'"
            )));
        }
        return Ok(None);
    }

    let c_contig: bool = mv.getattr("c_contiguous")?.extract()?;
    if !c_contig {
        return Err(PyValueError::new_err(format!(
            "{label} buffer must be C-contiguous"
        )));
    }
    let shape: Vec<usize> = mv.getattr("shape")?.extract()?;
    let n_triples = match shape.len() {
        1 => {
            if shape[0] % 3 != 0 {
                return Err(PyValueError::new_err(format!(
                    "1D {label} buffer length must be a multiple of 3, got {}",
                    shape[0]
                )));
            }
            shape[0] / 3
        }
        2 => {
            if shape[1] != 3 {
                return Err(PyValueError::new_err(format!(
                    "2D {label} buffer must have shape (N, 3), got ({}, {})",
                    shape[0], shape[1]
                )));
            }
            shape[0]
        }
        ndim => {
            return Err(PyValueError::new_err(format!(
                "{label} buffer must be 1D (3*N,) or 2D (N, 3), got {ndim}D"
            )));
        }
    };

    let raw_mv = mv.call_method1("cast", ("B",))?;
    let buf: PyBuffer<u8> = PyBuffer::get_bound(&raw_mv)?;
    let expected_bytes = n_triples
        .checked_mul(12)
        .ok_or_else(|| PyValueError::new_err(format!("{label} buffer byte length overflow")))?;

    let mut out = Vec::new();
    out.try_reserve_exact(n_triples)
        .map_err(|_| PyValueError::new_err(format!("Out of memory allocating {label}")))?;

    if let Some(slice) = buf.as_slice(py) {
        if slice.len() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "{label} buffer byte size mismatch (expected {expected_bytes}, got {})",
                slice.len()
            )));
        }
        // Fast bulk memcpy into `Vec<[f32; 3]>` (alignment-safe via byte copy, native endian verified, Opt #3).
        // SAFETY: `slice` is a valid C-contiguous buffer of `expected_bytes == n_triples * 12` bytes,
        // `out` has capacity >= `n_triples` (`expected_bytes` bytes), and `f32` has no invalid bit patterns.
        unsafe {
            std::ptr::copy_nonoverlapping(
                slice.as_ptr() as *const u8,
                out.as_mut_ptr() as *mut u8,
                expected_bytes,
            );
            out.set_len(n_triples);
        }
    } else {
        let raw = buf.to_vec(py)?;
        if raw.len() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "{label} buffer byte size mismatch (expected {expected_bytes}, got {})",
                raw.len()
            )));
        }
        for chunk in raw.chunks_exact(12) {
            let x = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let z = f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            out.push([x, y, z]);
        }
    }
    Ok(Some(out))
}

/// Extract a C-contiguous native-endian `uint32` buffer directly into `Vec<[u32; 3]>` in a
/// single allocation (zero intermediate flat `Vec<u32>` copy, alignment-safe, endian-safe).
fn try_extract_u32_triples_from_buffer(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    label: &str,
    strict: bool,
) -> PyResult<Option<Vec<[u32; 3]>>> {
    let mv = match PyMemoryView::from_bound(obj) {
        Ok(m) => m,
        Err(_) if !strict => return Ok(None),
        Err(e) => {
            return Err(PyValueError::new_err(format!(
                "{label} must export the Python buffer protocol: {e}"
            )));
        }
    };

    let fmt: String = mv.getattr("format")?.extract()?;
    if !check_native_buffer_format(&fmt, 'I', label)? {
        if strict {
            return Err(PyValueError::new_err(format!(
                "{label} buffer must have native uint32 format ('I'), got '{fmt}'"
            )));
        }
        return Ok(None);
    }

    let c_contig: bool = mv.getattr("c_contiguous")?.extract()?;
    if !c_contig {
        return Err(PyValueError::new_err(format!(
            "{label} buffer must be C-contiguous"
        )));
    }
    let shape: Vec<usize> = mv.getattr("shape")?.extract()?;
    let n_triples = match shape.len() {
        1 => {
            if shape[0] % 3 != 0 {
                return Err(PyValueError::new_err(format!(
                    "1D {label} buffer length must be a multiple of 3, got {}",
                    shape[0]
                )));
            }
            shape[0] / 3
        }
        2 => {
            if shape[1] != 3 {
                return Err(PyValueError::new_err(format!(
                    "2D {label} buffer must have shape (N, 3), got ({}, {})",
                    shape[0], shape[1]
                )));
            }
            shape[0]
        }
        ndim => {
            return Err(PyValueError::new_err(format!(
                "{label} buffer must be 1D (3*N,) or 2D (N, 3), got {ndim}D"
            )));
        }
    };

    let raw_mv = mv.call_method1("cast", ("B",))?;
    let buf: PyBuffer<u8> = PyBuffer::get_bound(&raw_mv)?;
    let expected_bytes = n_triples
        .checked_mul(12)
        .ok_or_else(|| PyValueError::new_err(format!("{label} buffer byte length overflow")))?;

    let mut out = Vec::new();
    out.try_reserve_exact(n_triples)
        .map_err(|_| PyValueError::new_err(format!("Out of memory allocating {label}")))?;

    if let Some(slice) = buf.as_slice(py) {
        if slice.len() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "{label} buffer byte size mismatch (expected {expected_bytes}, got {})",
                slice.len()
            )));
        }
        // Fast bulk memcpy into `Vec<[u32; 3]>` (alignment-safe via byte copy, native endian verified, Opt #3).
        // SAFETY: `slice` is a valid C-contiguous buffer of `expected_bytes == n_triples * 12` bytes,
        // `out` has capacity >= `n_triples` (`expected_bytes` bytes), and `u32` has no invalid bit patterns.
        unsafe {
            std::ptr::copy_nonoverlapping(
                slice.as_ptr() as *const u8,
                out.as_mut_ptr() as *mut u8,
                expected_bytes,
            );
            out.set_len(n_triples);
        }
    } else {
        let raw = buf.to_vec(py)?;
        if raw.len() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "{label} buffer byte size mismatch (expected {expected_bytes}, got {})",
                raw.len()
            )));
        }
        for chunk in raw.chunks_exact(12) {
            let a = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let b = u32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let c = u32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            out.push([a, b, c]);
        }
    }
    Ok(Some(out))
}

/// Extract vertices from either a native `float32` buffer OR a Python sequence of `[x, y, z]`.
fn extract_vertices_any(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<[f32; 3]>> {
    if let Some(v) = try_extract_f32_triples_from_buffer(py, obj, "vertices", false)? {
        return Ok(v);
    }
    obj.extract::<Vec<[f32; 3]>>()
}

/// Extract triangles from either a native `uint32` buffer OR a Python sequence of `[i0, i1, i2]`.
fn extract_triangles_any(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<[u32; 3]>> {
    if let Some(t) = try_extract_u32_triples_from_buffer(py, obj, "triangles", false)? {
        return Ok(t);
    }
    obj.extract::<Vec<[u32; 3]>>()
}

/// Extract immutable `Py<PyBytes>` (zero-copy across `allow_threads`) or snapshot a bytes-like object.
enum BytesHolder {
    PyImmutable(Py<PyBytes>),
    Owned(Vec<u8>),
}

impl BytesHolder {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(pb) = obj.downcast::<PyBytes>() {
            return Ok(Self::PyImmutable(pb.clone().unbind()));
        }
        let py = obj.py();
        if let Ok(buf) = PyBuffer::<u8>::get_bound(obj) {
            return Ok(Self::Owned(buf.to_vec(py)?));
        }
        if let Ok(mv) = PyMemoryView::from_bound(obj) {
            let raw = mv.call_method0("tobytes")?;
            if let Ok(pb) = raw.downcast::<PyBytes>() {
                return Ok(Self::PyImmutable(pb.clone().unbind()));
            }
        }
        Err(PyTypeError::new_err(
            "Expected bytes, bytearray, memoryview, or bytes-like object",
        ))
    }
}

/// Build a `Scene` from extracted parts with zero extra copy in the single-part case.
fn build_scene_from_parts(
    mut parts: Vec<(Vec<[f32; 3]>, Vec<[u32; 3]>)>,
    names: Option<Vec<Option<String>>>,
    colors: Option<Vec<Option<[u8; 3]>>>,
) -> Result<Scene, String> {
    if parts.is_empty() {
        return Err("parts cannot be empty".to_string());
    }
    if parts.len() == 1 {
        let (verts, tris) = parts.pop().unwrap();
        let pname = names.and_then(|mut ns| if !ns.is_empty() { ns.remove(0) } else { None });
        let pcol = colors.and_then(|mut cs| if !cs.is_empty() { cs.remove(0) } else { None });
        let mut s = Scene::from_owned_mesh(verts, tris, 0, pname)?;
        s.parts[0].color = pcol;
        return Ok(s);
    }
    let mut s = Scene::new();
    for (idx, (verts, tris)) in parts.into_iter().enumerate() {
        let pname = names
            .as_ref()
            .and_then(|ns| ns.get(idx))
            .and_then(|o| o.clone());
        let pcol = colors.as_ref().and_then(|cs| cs.get(idx)).and_then(|&o| o);
        s.push_transformed_part_colored(
            &verts,
            &tris,
            &Affine3MF::identity(),
            idx as u32,
            pname,
            pcol,
            None,
        )?;
    }
    Ok(s)
}

/// Custom directional studio lighting configuration.
#[pyclass(name = "NativeLight", module = "modelator_render._native")]
#[derive(Clone)]
pub struct PyLight {
    pub config: LightConfig,
}

#[pymethods]
impl PyLight {
    #[staticmethod]
    fn preset(name: &str) -> PyResult<Self> {
        let config = LightConfig::preset(name).map_err(PyValueError::new_err)?;
        Ok(Self { config })
    }

    #[staticmethod]
    #[pyo3(signature = (
        key_dir=[-0.4609772, 0.5611897, -0.6864553],
        fill_dir=[0.7196458, -0.249877, -0.6476812],
        world_space=false,
        key_intensity=0.62,
        fill_intensity=0.19,
        ambient=0.23,
        specular=0.16,
        shininess=16.0,
        rim=0.055,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn custom(
        key_dir: [f32; 3],
        fill_dir: [f32; 3],
        world_space: bool,
        key_intensity: f32,
        fill_intensity: f32,
        ambient: f32,
        specular: f32,
        shininess: f32,
        rim: f32,
    ) -> PyResult<Self> {
        let config = LightConfig {
            key_dir,
            fill_dir,
            world_space,
            key_intensity,
            fill_intensity,
            ambient,
            specular,
            shininess,
            rim,
        };
        config.validate().map_err(PyValueError::new_err)?;
        Ok(Self { config })
    }
}

/// 3D world-space cross-section clipping plane (`dot(normal, p) >= offset` is kept).
#[pyclass(name = "NativeClipPlane", module = "modelator_render._native")]
#[derive(Clone)]
pub struct PyClipPlane {
    pub plane: ClipPlane,
}

#[pymethods]
impl PyClipPlane {
    #[staticmethod]
    #[pyo3(signature = (axis, offset=0.0, flip=false, section_tint=None))]
    fn axis(axis: &str, offset: f32, flip: bool, section_tint: Option<[u8; 3]>) -> PyResult<Self> {
        let plane =
            ClipPlane::axis(axis, offset, flip, section_tint).map_err(PyValueError::new_err)?;
        Ok(Self { plane })
    }

    #[staticmethod]
    #[pyo3(signature = (normal, offset=0.0, section_tint=None))]
    fn plane(normal: [f32; 3], offset: f32, section_tint: Option<[u8; 3]>) -> PyResult<Self> {
        let plane = ClipPlane::new(normal, offset, section_tint).map_err(PyValueError::new_err)?;
        Ok(Self { plane })
    }

    #[staticmethod]
    #[pyo3(signature = (point, normal, section_tint=None))]
    fn from_point_normal(
        point: [f32; 3],
        normal: [f32; 3],
        section_tint: Option<[u8; 3]>,
    ) -> PyResult<Self> {
        let plane = ClipPlane::from_point_normal(point, normal, section_tint)
            .map_err(PyValueError::new_err)?;
        Ok(Self { plane })
    }
}

/// Camera configuration for free-angle or blueprint rendering.
#[pyclass(name = "NativeCamera", module = "modelator_render._native")]
#[derive(Clone)]
pub struct PyCamera {
    pub spec: CameraSpec,
}

#[pymethods]
impl PyCamera {
    #[staticmethod]
    #[pyo3(signature = (name, zoom=1.0))]
    fn preset(name: String, zoom: f32) -> PyResult<Self> {
        if !zoom.is_finite() || zoom <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "zoom must be finite and > 0, got {zoom}"
            )));
        }
        Ok(Self {
            spec: CameraSpec::Preset { name, zoom },
        })
    }

    #[staticmethod]
    #[pyo3(signature = (position, target=None, up=[0.0, 0.0, 1.0], projection="perspective", fov_deg=45.0, ortho_half_extent=None, near=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn look_at(
        position: [f32; 3],
        target: Option<[f32; 3]>,
        up: [f32; 3],
        projection: &str,
        fov_deg: f32,
        ortho_half_extent: Option<f32>,
        near: f32,
    ) -> PyResult<Self> {
        let proj = parse_projection(projection)?;
        if let Some(ohe) = ortho_half_extent {
            if !ohe.is_finite() || ohe <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "ortho_half_extent must be finite and > 0, got {ohe}"
                )));
            }
        }
        Ok(Self {
            spec: CameraSpec::LookAt {
                position: Vec3::from_array(position),
                target: target.map(Vec3::from_array),
                up: Vec3::from_array(up),
                projection: proj,
                fov_deg,
                ortho_half_extent,
                near,
            },
        })
    }

    #[staticmethod]
    #[pyo3(signature = (azimuth_deg, elevation_deg, target=None, distance=None, up=None, projection="perspective", fov_deg=45.0, zoom=1.0, near=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn orbit(
        azimuth_deg: f32,
        elevation_deg: f32,
        target: Option<[f32; 3]>,
        distance: Option<f32>,
        up: Option<[f32; 3]>,
        projection: &str,
        fov_deg: f32,
        zoom: f32,
        near: f32,
    ) -> PyResult<Self> {
        let proj = parse_projection(projection)?;
        if !zoom.is_finite() || zoom <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "zoom must be finite and > 0, got {zoom}"
            )));
        }
        if let Some(d) = distance {
            if !d.is_finite() || d <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "distance must be finite and > 0, got {d}"
                )));
            }
        }
        Ok(Self {
            spec: CameraSpec::Orbit {
                azimuth_deg,
                elevation_deg,
                target: target.map(Vec3::from_array),
                distance,
                up: up.map(Vec3::from_array),
                projection: proj,
                fov_deg,
                zoom,
                near,
            },
        })
    }

    #[staticmethod]
    #[pyo3(signature = (box_min, box_max, azimuth_deg=35.0, elevation_deg=25.0, projection="perspective", fov_deg=40.0, padding=0.35))]
    #[allow(clippy::too_many_arguments)]
    fn focus_box(
        box_min: [f32; 3],
        box_max: [f32; 3],
        azimuth_deg: f32,
        elevation_deg: f32,
        projection: &str,
        fov_deg: f32,
        padding: f32,
    ) -> PyResult<Self> {
        let proj = parse_projection(projection)?;
        let bmin = Vec3::from_array(box_min);
        let bmax = Vec3::from_array(box_max);
        if !bmin.is_finite() || !bmax.is_finite() {
            return Err(PyValueError::new_err(
                "box_min and box_max must contain finite coordinates",
            ));
        }
        if bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z {
            return Err(PyValueError::new_err(
                "FocusBox bounds must satisfy box_min <= box_max",
            ));
        }
        if !padding.is_finite() || !(0.0..=10.0).contains(&padding) {
            return Err(PyValueError::new_err(format!(
                "padding must be finite in 0.0..=10.0, got {padding}"
            )));
        }
        if !fov_deg.is_finite() || !(1.0..=175.0).contains(&fov_deg) {
            return Err(PyValueError::new_err(format!(
                "fov_deg must be finite in 1.0..=175.0, got {fov_deg}"
            )));
        }
        Ok(Self {
            spec: CameraSpec::FocusBox {
                box_min: bmin,
                box_max: bmax,
                azimuth_deg,
                elevation_deg,
                projection: proj,
                fov_deg,
                padding,
            },
        })
    }
}

/// Compiled, compact indexed 3D scene stored in Rust memory.
#[pyclass(name = "NativeScene", module = "modelator_render._native")]
pub struct PyScene {
    scene: Scene,
}

#[pymethods]
impl PyScene {
    #[staticmethod]
    #[pyo3(signature = (vertices, triangles, part_index=0, name=None))]
    fn from_mesh(
        py: Python<'_>,
        vertices: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
        part_index: u32,
        name: Option<String>,
    ) -> PyResult<Self> {
        let verts = extract_vertices_any(py, vertices)?;
        let tris = extract_triangles_any(py, triangles)?;
        let scene = py
            .allow_threads(|| Scene::from_owned_mesh(verts, tris, part_index, name))
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    /// Single-allocation ingestion from C-contiguous native-endian `float32` vertices and `uint32` indices.
    #[staticmethod]
    #[pyo3(signature = (vertices, triangles, part_index=0, name=None))]
    fn from_buffers(
        py: Python<'_>,
        vertices: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
        part_index: u32,
        name: Option<String>,
    ) -> PyResult<Self> {
        let verts = try_extract_f32_triples_from_buffer(py, vertices, "vertices", true)?
            .ok_or_else(|| PyValueError::new_err("vertices must be a float32 buffer"))?;
        let tris = try_extract_u32_triples_from_buffer(py, triangles, "triangles", true)?
            .ok_or_else(|| PyValueError::new_err("triangles must be a uint32 buffer"))?;
        let scene = py
            .allow_threads(|| Scene::from_owned_mesh(verts, tris, part_index, name))
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    #[staticmethod]
    #[pyo3(signature = (parts, names=None, colors=None))]
    fn from_parts(
        py: Python<'_>,
        parts: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
        names: Option<Vec<Option<String>>>,
        colors: Option<Vec<Option<[u8; 3]>>>,
    ) -> PyResult<Self> {
        if parts.is_empty() {
            return Err(PyValueError::new_err("parts cannot be empty"));
        }
        let mut extracted = Vec::with_capacity(parts.len());
        for (v_obj, t_obj) in parts {
            let v = extract_vertices_any(py, &v_obj)?;
            let t = extract_triangles_any(py, &t_obj)?;
            extracted.push((v, t));
        }
        let scene = py
            .allow_threads(|| build_scene_from_parts(extracted, names, colors))
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    #[staticmethod]
    fn from_3mf(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        // Open and parse completely outside the GIL while preserving exact OSError / FileNotFoundError!
        let res = py.allow_threads(move || {
            let file = File::open(&path).map_err(PyErr::from)?;
            threemf::parse_3mf_reader(file).map_err(PyValueError::new_err)
        });
        Ok(Self { scene: res? })
    }

    #[staticmethod]
    fn from_3mf_bytes(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let holder = BytesHolder::from_py(data)?;
        let scene = match holder {
            BytesHolder::PyImmutable(pb) => {
                let slice: &[u8] = pb.as_bytes(py);
                py.allow_threads(|| threemf::parse_3mf_bytes(slice))
                    .map_err(PyValueError::new_err)?
            }
            BytesHolder::Owned(owned) => py
                .allow_threads(|| threemf::parse_3mf_bytes(&owned))
                .map_err(PyValueError::new_err)?,
        };
        Ok(Self { scene })
    }

    #[pyo3(signature = (verify=true))]
    fn to_3mf_bytes(&self, py: Python<'_>, verify: bool) -> PyResult<Py<PyBytes>> {
        let bytes = py
            .allow_threads(|| threemf::export_3mf_bytes(&self.scene, verify))
            .map_err(PyValueError::new_err)?;
        bytes_to_py(py, &bytes)
    }

    /// Stream-export directly to a `.3mf` file on disk (atomic temp + fsync + rename, no RAM copy of ZIP).
    #[pyo3(signature = (path, verify=true))]
    fn save_3mf(&self, py: Python<'_>, path: PathBuf, verify: bool) -> PyResult<()> {
        py.allow_threads(|| threemf::export_3mf_file(&self.scene, &path, verify))
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.scene.vertex_count()
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.scene.triangle_count()
    }

    #[getter]
    fn part_count(&self) -> usize {
        self.scene.part_count()
    }

    #[getter]
    fn part_names(&self) -> Vec<Option<String>> {
        self.scene.parts.iter().map(|p| p.name.clone()).collect()
    }

    #[getter]
    fn part_colors(&self) -> Vec<Option<(u8, u8, u8)>> {
        self.scene
            .parts
            .iter()
            .map(|p| p.color.map(|c| (c[0], c[1], c[2])))
            .collect()
    }

    #[getter]
    fn has_embedded_colors(&self) -> bool {
        self.scene.has_embedded_colors()
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.scene.memory_bytes()
    }

    #[getter]
    fn bounds(&self) -> ((f32, f32, f32), (f32, f32, f32)) {
        let mn = self.scene.aabb.min;
        let mx = self.scene.aabb.max;
        ((mn.x, mn.y, mn.z), (mx.x, mx.y, mx.z))
    }

    #[getter]
    fn center(&self) -> (f32, f32, f32) {
        let c = self.scene.aabb.center();
        (c.x, c.y, c.z)
    }

    #[getter]
    fn extents(&self) -> (f32, f32, f32) {
        let e = self.scene.aabb.extents();
        (e.x, e.y, e.z)
    }

    #[pyo3(signature = (plane_tol=0.15, angle_deg=12.0, include_same_part=false))]
    fn detect_z_fighting(
        &self,
        py: Python<'_>,
        plane_tol: f32,
        angle_deg: f32,
        include_same_part: bool,
    ) -> PyResult<Py<PyDict>> {
        let report = py
            .allow_threads(|| {
                self.scene
                    .detect_z_fighting(plane_tol, angle_deg, include_same_part)
            })
            .map_err(PyValueError::new_err)?;
        let dict = PyDict::new_bound(py);
        dict.set_item("has_z_fighting", report.conflict_pairs > 0)?;
        dict.set_item("conflict_pairs", report.conflict_pairs)?;
        dict.set_item("part_pairs", report.part_pairs)?;
        let bounds_py = report
            .bounds
            .map(|(mn, mx)| ((mn[0], mn[1], mn[2]), (mx[0], mx[1], mx[2])));
        dict.set_item("bounds", bounds_py)?;
        Ok(dict.unbind())
    }

    #[pyo3(signature = (views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
    #[allow(clippy::too_many_arguments)]
    fn render_views(
        &self,
        py: Python<'_>,
        views: Option<Vec<String>>,
        width: u32,
        height: u32,
        padding: f32,
        ssaa: Option<&Bound<'_, PyAny>>,
        color_by_part: bool,
        backface_culling: bool,
        show_grid: bool,
        cavity: bool,
        background: Option<[u8; 3]>,
        base_color: Option<[u8; 3]>,
        backend: &str,
        light: Option<&PyLight>,
        clip_plane: Option<&PyClipPlane>,
    ) -> PyResult<Py<PyDict>> {
        let view_list = resolve_views(views)?;
        let opts = build_options(
            width,
            height,
            padding,
            parse_ssaa_opt(ssaa)?,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
            backend,
            light,
            clip_plane,
        )?;
        let rendered = py
            .allow_threads(|| render_scene_views(&self.scene, &view_list, &opts))
            .map_err(PyValueError::new_err)?;
        to_ordered_py_dict(py, rendered)
    }

    #[pyo3(signature = (camera, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
    #[allow(clippy::too_many_arguments)]
    fn render_camera(
        &self,
        py: Python<'_>,
        camera: &PyCamera,
        width: u32,
        height: u32,
        padding: f32,
        ssaa: Option<&Bound<'_, PyAny>>,
        color_by_part: bool,
        backface_culling: bool,
        show_grid: bool,
        cavity: bool,
        background: Option<[u8; 3]>,
        base_color: Option<[u8; 3]>,
        backend: &str,
        light: Option<&PyLight>,
        clip_plane: Option<&PyClipPlane>,
    ) -> PyResult<Py<PyBytes>> {
        let spec = camera.spec.clone();
        let opts = build_options(
            width,
            height,
            padding,
            parse_ssaa_opt(ssaa)?,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
            backend,
            light,
            clip_plane,
        )?;
        let bytes = py
            .allow_threads(|| render_single_camera(&self.scene, &spec, &opts))
            .map_err(PyValueError::new_err)?;
        bytes_to_py(py, &bytes)
    }

    #[pyo3(signature = (cameras, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
    #[allow(clippy::too_many_arguments)]
    fn render_cameras(
        &self,
        py: Python<'_>,
        cameras: Vec<(String, PyRef<'_, PyCamera>)>,
        width: u32,
        height: u32,
        padding: f32,
        ssaa: Option<&Bound<'_, PyAny>>,
        color_by_part: bool,
        backface_culling: bool,
        show_grid: bool,
        cavity: bool,
        background: Option<[u8; 3]>,
        base_color: Option<[u8; 3]>,
        backend: &str,
        light: Option<&PyLight>,
        clip_plane: Option<&PyClipPlane>,
    ) -> PyResult<Py<PyDict>> {
        let cam_list: Vec<(String, CameraSpec)> = cameras
            .into_iter()
            .map(|(name, c)| (name, c.spec.clone()))
            .collect();
        let opts = build_options(
            width,
            height,
            padding,
            parse_ssaa_opt(ssaa)?,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
            backend,
            light,
            clip_plane,
        )?;
        let rendered = py
            .allow_threads(|| render_scene_cameras(&self.scene, &cam_list, &opts))
            .map_err(PyValueError::new_err)?;
        to_ordered_py_dict(py, rendered)
    }

    #[pyo3(signature = (views=None, panel_width=512, panel_height=512, padding=0.15, ssaa=None, color_by_part=true, show_labels=true, show_grid=true, backface_culling=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
    #[allow(clippy::too_many_arguments)]
    fn render_blueprint(
        &self,
        py: Python<'_>,
        views: Option<Vec<String>>,
        panel_width: u32,
        panel_height: u32,
        padding: f32,
        ssaa: Option<&Bound<'_, PyAny>>,
        color_by_part: bool,
        show_labels: bool,
        show_grid: bool,
        backface_culling: bool,
        cavity: bool,
        background: Option<[u8; 3]>,
        base_color: Option<[u8; 3]>,
        backend: &str,
        light: Option<&PyLight>,
        clip_plane: Option<&PyClipPlane>,
    ) -> PyResult<Py<PyBytes>> {
        let panel_views: [String; 4] = match views {
            Some(v) => {
                if v.len() != 4 {
                    return Err(PyValueError::new_err(
                        "Blueprint sheet requires exactly 4 view names (e.g. ['front', 'right', 'top', 'iso'])",
                    ));
                }
                [v[0].clone(), v[1].clone(), v[2].clone(), v[3].clone()]
            }
            None => ["front".into(), "right".into(), "top".into(), "iso".into()],
        };
        let opts = build_options(
            panel_width,
            panel_height,
            padding,
            parse_ssaa_opt(ssaa)?,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
            backend,
            light,
            clip_plane,
        )?;
        let bytes = py
            .allow_threads(|| render_blueprint_sheet(&self.scene, &panel_views, &opts, show_labels))
            .map_err(PyValueError::new_err)?;
        bytes_to_py(py, &bytes)
    }
}

/// Render a single triangle mesh `(vertices, triangles)` into orthographic PNG views.
#[pyfunction]
#[pyo3(signature = (vertices, triangles, views=None, width=512, height=512, padding=0.15, ssaa=None, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
#[allow(clippy::too_many_arguments)]
fn render(
    py: Python<'_>,
    vertices: &Bound<'_, PyAny>,
    triangles: &Bound<'_, PyAny>,
    views: Option<Vec<String>>,
    width: u32,
    height: u32,
    padding: f32,
    ssaa: Option<&Bound<'_, PyAny>>,
    backface_culling: bool,
    show_grid: bool,
    cavity: bool,
    background: Option<[u8; 3]>,
    base_color: Option<[u8; 3]>,
    backend: &str,
    light: Option<&PyLight>,
    clip_plane: Option<&PyClipPlane>,
) -> PyResult<Py<PyDict>> {
    let view_list = resolve_views(views)?;
    let opts = build_options(
        width,
        height,
        padding,
        parse_ssaa_opt(ssaa)?,
        false,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
        backend,
        light,
        clip_plane,
    )?;
    let verts = extract_vertices_any(py, vertices)?;
    let tris = extract_triangles_any(py, triangles)?;
    let rendered = py
        .allow_threads(|| {
            let scene = Scene::from_owned_mesh(verts, tris, 0, None)?;
            render_scene_views(&scene, &view_list, &opts)
        })
        .map_err(PyValueError::new_err)?;
    to_ordered_py_dict(py, rendered)
}

/// Render multiple parts `[(vertices, triangles), ...]` in one shared scale.
#[pyfunction]
#[pyo3(signature = (parts, views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=true, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
#[allow(clippy::too_many_arguments)]
fn render_parts(
    py: Python<'_>,
    parts: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    views: Option<Vec<String>>,
    width: u32,
    height: u32,
    padding: f32,
    ssaa: Option<&Bound<'_, PyAny>>,
    color_by_part: bool,
    backface_culling: bool,
    show_grid: bool,
    cavity: bool,
    background: Option<[u8; 3]>,
    base_color: Option<[u8; 3]>,
    backend: &str,
    light: Option<&PyLight>,
    clip_plane: Option<&PyClipPlane>,
) -> PyResult<Py<PyDict>> {
    if parts.is_empty() {
        return Err(PyValueError::new_err("parts cannot be empty"));
    }
    let view_list = resolve_views(views)?;
    let opts = build_options(
        width,
        height,
        padding,
        parse_ssaa_opt(ssaa)?,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
        backend,
        light,
        clip_plane,
    )?;
    let mut extracted = Vec::with_capacity(parts.len());
    for (v_obj, t_obj) in parts {
        let v = extract_vertices_any(py, &v_obj)?;
        let t = extract_triangles_any(py, &t_obj)?;
        extracted.push((v, t));
    }
    let rendered = py
        .allow_threads(|| {
            let scene = build_scene_from_parts(extracted, None, None)?;
            render_scene_views(&scene, &view_list, &opts)
        })
        .map_err(PyValueError::new_err)?;
    to_ordered_py_dict(py, rendered)
}

/// Render a `.3mf` file from disk into orthographic PNG views (streams directly from File).
#[pyfunction]
#[pyo3(signature = (path, views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
#[allow(clippy::too_many_arguments)]
fn render_3mf(
    py: Python<'_>,
    path: PathBuf,
    views: Option<Vec<String>>,
    width: u32,
    height: u32,
    padding: f32,
    ssaa: Option<&Bound<'_, PyAny>>,
    color_by_part: bool,
    backface_culling: bool,
    show_grid: bool,
    cavity: bool,
    background: Option<[u8; 3]>,
    base_color: Option<[u8; 3]>,
    backend: &str,
    light: Option<&PyLight>,
    clip_plane: Option<&PyClipPlane>,
) -> PyResult<Py<PyDict>> {
    let view_list = resolve_views(views)?;
    let opts = build_options(
        width,
        height,
        padding,
        parse_ssaa_opt(ssaa)?,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
        backend,
        light,
        clip_plane,
    )?;
    let rendered = py.allow_threads(move || {
        let file = File::open(&path).map_err(PyErr::from)?;
        let scene = threemf::parse_3mf_reader(file).map_err(PyValueError::new_err)?;
        render_scene_views(&scene, &view_list, &opts).map_err(PyValueError::new_err)
    })?;
    to_ordered_py_dict(py, rendered)
}

/// Render a `.3mf` archive directly from in-memory bytes (`Model3MF.bytes`).
#[pyfunction]
#[pyo3(signature = (data, views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None, backend="auto", light=None, clip_plane=None))]
#[allow(clippy::too_many_arguments)]
fn render_3mf_bytes(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    views: Option<Vec<String>>,
    width: u32,
    height: u32,
    padding: f32,
    ssaa: Option<&Bound<'_, PyAny>>,
    color_by_part: bool,
    backface_culling: bool,
    show_grid: bool,
    cavity: bool,
    background: Option<[u8; 3]>,
    base_color: Option<[u8; 3]>,
    backend: &str,
    light: Option<&PyLight>,
    clip_plane: Option<&PyClipPlane>,
) -> PyResult<Py<PyDict>> {
    let holder = BytesHolder::from_py(data)?;
    let view_list = resolve_views(views)?;
    let opts = build_options(
        width,
        height,
        padding,
        parse_ssaa_opt(ssaa)?,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
        backend,
        light,
        clip_plane,
    )?;
    let rendered = match holder {
        BytesHolder::PyImmutable(pb) => {
            let slice: &[u8] = pb.as_bytes(py);
            py.allow_threads(|| {
                let scene = threemf::parse_3mf_bytes(slice)?;
                render_scene_views(&scene, &view_list, &opts)
            })
            .map_err(PyValueError::new_err)?
        }
        BytesHolder::Owned(owned) => py
            .allow_threads(|| {
                let scene = threemf::parse_3mf_bytes(&owned)?;
                render_scene_views(&scene, &view_list, &opts)
            })
            .map_err(PyValueError::new_err)?,
    };
    to_ordered_py_dict(py, rendered)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyCamera>()?;
    m.add_class::<PyLight>()?;
    m.add_class::<PyClipPlane>()?;
    m.add_class::<PyScene>()?;
    m.add_function(wrap_pyfunction!(render, m)?)?;
    m.add_function(wrap_pyfunction!(render_parts, m)?)?;
    m.add_function(wrap_pyfunction!(render_3mf, m)?)?;
    m.add_function(wrap_pyfunction!(render_3mf_bytes, m)?)?;
    Ok(())
}
