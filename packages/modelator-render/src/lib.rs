use std::fs::File;

use modelator_render_core::camera::{CameraSpec, ProjectionMode};
use modelator_render_core::math::Vec3;
use modelator_render_core::mesh::Scene;
use modelator_render_core::rasterizer::{
    render_blueprint_sheet, render_scene_cameras, render_scene_views, render_single_camera,
    AaMode, RenderOptions,
};
use modelator_render_core::threemf;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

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

/// Convert ordered `(name, png_bytes)` pairs into a Python `dict[str, bytes]` preserving order.
fn to_ordered_py_dict(
    py: Python<'_>,
    rendered: Vec<(String, Vec<u8>)>,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new_bound(py);
    for (name, bytes) in rendered {
        dict.set_item(name, PyBytes::new_bound(py, &bytes))?;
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
) -> PyResult<RenderOptions> {
    let aa_mode = AaMode::from_level(ssaa_level).map_err(PyValueError::new_err)?;
    let mut opts = RenderOptions {
        width,
        height,
        padding,
        aa_mode,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        ..RenderOptions::default()
    };
    if let Some(bg) = background {
        opts.background = bg;
    }
    if let Some(bc) = base_color {
        opts.base_color = bc;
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
        Ok(Self {
            spec: CameraSpec::FocusBox {
                box_min: Vec3::from_array(box_min),
                box_max: Vec3::from_array(box_max),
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
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        part_index: u32,
        name: Option<String>,
    ) -> PyResult<Self> {
        let scene = py
            .allow_threads(|| Scene::from_owned_mesh(vertices, triangles, part_index, name))
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    /// Single-copy ingestion from C-contiguous native-endian `float32` vertices and `uint32` indices.
    #[staticmethod]
    #[pyo3(signature = (vertices, triangles, part_index=0, name=None))]
    fn from_buffers(
        py: Python<'_>,
        vertices: PyBuffer<f32>,
        triangles: PyBuffer<u32>,
        part_index: u32,
        name: Option<String>,
    ) -> PyResult<Self> {
        validate_buffer_shape(&vertices, "vertices")?;
        validate_buffer_shape(&triangles, "triangles")?;
        let verts_vec = vertices.to_vec(py)?;
        let tris_vec = triangles.to_vec(py)?;
        let scene = py
            .allow_threads(|| Scene::from_flat_buffers(&verts_vec, &tris_vec, part_index, name))
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    #[staticmethod]
    #[pyo3(signature = (parts, names=None))]
    fn from_parts(
        py: Python<'_>,
        parts: Vec<(Vec<[f32; 3]>, Vec<[u32; 3]>)>,
        names: Option<Vec<Option<String>>>,
    ) -> PyResult<Self> {
        if parts.is_empty() {
            return Err(PyValueError::new_err("parts cannot be empty"));
        }
        let scene = py
            .allow_threads(|| {
                let mut s = Scene::new();
                for (idx, (verts, tris)) in parts.into_iter().enumerate() {
                    let pname = names
                        .as_ref()
                        .and_then(|ns| ns.get(idx))
                        .and_then(|o| o.clone());
                    s.push_indexed_part(&verts, &tris, idx as u32, pname)?;
                }
                Ok::<_, String>(s)
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    #[staticmethod]
    fn from_3mf(py: Python<'_>, path: String) -> PyResult<Self> {
        let file = File::open(&path)?; // Preserves FileNotFoundError / PermissionError!
        let scene = py
            .allow_threads(|| threemf::parse_3mf_reader(file))
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    #[staticmethod]
    fn from_3mf_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        let owned = data.to_vec();
        let scene = py
            .allow_threads(|| threemf::parse_3mf_bytes(&owned))
            .map_err(PyValueError::new_err)?;
        Ok(Self { scene })
    }

    #[pyo3(signature = (verify=true))]
    fn to_3mf_bytes(&self, py: Python<'_>, verify: bool) -> PyResult<Py<PyBytes>> {
        let bytes = py
            .allow_threads(|| threemf::export_3mf_bytes(&self.scene, verify))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new_bound(py, &bytes).unbind())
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
        let bounds_py = report.bounds.map(|(mn, mx)| ((mn[0], mn[1], mn[2]), (mx[0], mx[1], mx[2])));
        dict.set_item("bounds", bounds_py)?;
        Ok(dict.unbind())
    }

    #[pyo3(signature = (views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None))]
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
    ) -> PyResult<Py<PyDict>> {
        let view_list = resolve_views(views)?;
        let ssaa_level = match ssaa {
            Some(v) => parse_ssaa_arg(v)?,
            None => 2,
        };
        let opts = build_options(
            width,
            height,
            padding,
            ssaa_level,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
        )?;
        let rendered = py
            .allow_threads(|| render_scene_views(&self.scene, &view_list, &opts))
            .map_err(PyValueError::new_err)?;
        to_ordered_py_dict(py, rendered)
    }

    #[pyo3(signature = (camera, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None))]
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
    ) -> PyResult<Py<PyBytes>> {
        let spec = camera.spec.clone();
        let ssaa_level = match ssaa {
            Some(v) => parse_ssaa_arg(v)?,
            None => 2,
        };
        let opts = build_options(
            width,
            height,
            padding,
            ssaa_level,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
        )?;
        let bytes = py
            .allow_threads(|| render_single_camera(&self.scene, &spec, &opts))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new_bound(py, &bytes).unbind())
    }

    #[pyo3(signature = (cameras, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None))]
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
    ) -> PyResult<Py<PyDict>> {
        let cam_list: Vec<(String, CameraSpec)> = cameras
            .into_iter()
            .map(|(name, c)| (name, c.spec.clone()))
            .collect();
        let ssaa_level = match ssaa {
            Some(v) => parse_ssaa_arg(v)?,
            None => 2,
        };
        let opts = build_options(
            width,
            height,
            padding,
            ssaa_level,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
        )?;
        let rendered = py
            .allow_threads(|| render_scene_cameras(&self.scene, &cam_list, &opts))
            .map_err(PyValueError::new_err)?;
        to_ordered_py_dict(py, rendered)
    }

    #[pyo3(signature = (views=None, panel_width=512, panel_height=512, padding=0.15, ssaa=None, color_by_part=true, show_labels=true, show_grid=true, backface_culling=false, cavity=true, background=None, base_color=None))]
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
        let ssaa_level = match ssaa {
            Some(v) => parse_ssaa_arg(v)?,
            None => 2,
        };
        let opts = build_options(
            panel_width,
            panel_height,
            padding,
            ssaa_level,
            color_by_part,
            backface_culling,
            show_grid,
            cavity,
            background,
            base_color,
        )?;
        let bytes = py
            .allow_threads(|| render_blueprint_sheet(&self.scene, &panel_views, &opts, show_labels))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new_bound(py, &bytes).unbind())
    }
}

fn validate_buffer_shape<T: pyo3::buffer::Element>(
    buf: &PyBuffer<T>,
    label: &str,
) -> PyResult<()> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{label} buffer must be C-contiguous"
        )));
    }
    let shape = buf.shape();
    match shape.len() {
        1 => {
            if shape[0] % 3 != 0 {
                return Err(PyValueError::new_err(format!(
                    "1D {label} buffer length must be a multiple of 3, got {}",
                    shape[0]
                )));
            }
        }
        2 => {
            if shape[1] != 3 {
                return Err(PyValueError::new_err(format!(
                    "2D {label} buffer must have shape (N, 3), got ({}, {})",
                    shape[0], shape[1]
                )));
            }
        }
        ndim => {
            return Err(PyValueError::new_err(format!(
                "{label} buffer must be 1D (3*N,) or 2D (N, 3), got {ndim}D"
            )));
        }
    }
    Ok(())
}

/// Render a single triangle mesh `(vertices, triangles)` into orthographic PNG views.
#[pyfunction]
#[pyo3(signature = (vertices, triangles, views=None, width=512, height=512, padding=0.15, ssaa=None, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None))]
#[allow(clippy::too_many_arguments)]
fn render(
    py: Python<'_>,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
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
) -> PyResult<Py<PyDict>> {
    let view_list = resolve_views(views)?;
    let ssaa_level = match ssaa {
        Some(v) => parse_ssaa_arg(v)?,
        None => 2,
    };
    let opts = build_options(
        width,
        height,
        padding,
        ssaa_level,
        false,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
    )?;
    let rendered = py
        .allow_threads(|| {
            let scene = Scene::from_owned_mesh(vertices, triangles, 0, None)?;
            render_scene_views(&scene, &view_list, &opts)
        })
        .map_err(PyValueError::new_err)?;
    to_ordered_py_dict(py, rendered)
}

/// Render multiple parts `[(vertices, triangles), ...]` in one shared scale.
#[pyfunction]
#[pyo3(signature = (parts, views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=true, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None))]
#[allow(clippy::too_many_arguments)]
fn render_parts(
    py: Python<'_>,
    parts: Vec<(Vec<[f32; 3]>, Vec<[u32; 3]>)>,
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
) -> PyResult<Py<PyDict>> {
    if parts.is_empty() {
        return Err(PyValueError::new_err("parts cannot be empty"));
    }
    let view_list = resolve_views(views)?;
    let ssaa_level = match ssaa {
        Some(v) => parse_ssaa_arg(v)?,
        None => 2,
    };
    let opts = build_options(
        width,
        height,
        padding,
        ssaa_level,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
    )?;
    let rendered = py
        .allow_threads(|| {
            let mut scene = Scene::new();
            for (idx, (verts, tris)) in parts.into_iter().enumerate() {
                scene.push_indexed_part(&verts, &tris, idx as u32, None)?;
            }
            render_scene_views(&scene, &view_list, &opts)
        })
        .map_err(PyValueError::new_err)?;
    to_ordered_py_dict(py, rendered)
}

/// Render a `.3mf` file from disk into orthographic PNG views (streams directly from File).
#[pyfunction]
#[pyo3(signature = (path, views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None))]
#[allow(clippy::too_many_arguments)]
fn render_3mf(
    py: Python<'_>,
    path: String,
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
) -> PyResult<Py<PyDict>> {
    let view_list = resolve_views(views)?;
    let file = File::open(&path)?;
    let ssaa_level = match ssaa {
        Some(v) => parse_ssaa_arg(v)?,
        None => 2,
    };
    let opts = build_options(
        width,
        height,
        padding,
        ssaa_level,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
    )?;
    let rendered = py
        .allow_threads(|| {
            let scene = threemf::parse_3mf_reader(file)?;
            render_scene_views(&scene, &view_list, &opts)
        })
        .map_err(PyValueError::new_err)?;
    to_ordered_py_dict(py, rendered)
}

/// Render a `.3mf` archive directly from in-memory bytes (`Model3MF.bytes`).
#[pyfunction]
#[pyo3(signature = (data, views=None, width=512, height=512, padding=0.15, ssaa=None, color_by_part=false, backface_culling=false, show_grid=false, cavity=true, background=None, base_color=None))]
#[allow(clippy::too_many_arguments)]
fn render_3mf_bytes(
    py: Python<'_>,
    data: &[u8],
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
) -> PyResult<Py<PyDict>> {
    let owned = data.to_vec();
    let view_list = resolve_views(views)?;
    let ssaa_level = match ssaa {
        Some(v) => parse_ssaa_arg(v)?,
        None => 2,
    };
    let opts = build_options(
        width,
        height,
        padding,
        ssaa_level,
        color_by_part,
        backface_culling,
        show_grid,
        cavity,
        background,
        base_color,
    )?;
    let rendered = py
        .allow_threads(|| {
            let scene = threemf::parse_3mf_bytes(&owned)?;
            render_scene_views(&scene, &view_list, &opts)
        })
        .map_err(PyValueError::new_err)?;
    to_ordered_py_dict(py, rendered)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCamera>()?;
    m.add_class::<PyScene>()?;
    m.add_function(wrap_pyfunction!(render, m)?)?;
    m.add_function(wrap_pyfunction!(render_parts, m)?)?;
    m.add_function(wrap_pyfunction!(render_3mf, m)?)?;
    m.add_function(wrap_pyfunction!(render_3mf_bytes, m)?)?;
    Ok(())
}
