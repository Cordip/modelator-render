use crate::math::{Aabb, AxisPreset, CameraBasis, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionMode {
    Orthographic,
    Perspective,
}

/// High-level camera specification that an AI agent or script can construct freely.
#[derive(Clone, Debug)]
pub enum CameraSpec {
    /// Named orthographic preset (`front`, `right`, `top`, `back`, `left`, `bottom`, `iso`, `iso_back`).
    Preset { name: String, zoom: f32 },

    /// Free camera positioned at `position`, looking at `target` (or scene center if `None`).
    LookAt {
        position: Vec3,
        target: Option<Vec3>,
        up: Vec3,
        projection: ProjectionMode,
        fov_deg: f32,
        ortho_half_extent: Option<f32>,
        near: f32,
    },

    /// Spherical orbit camera around `target` (or scene center if `None`).
    Orbit {
        azimuth_deg: f32,
        elevation_deg: f32,
        target: Option<Vec3>,
        distance: Option<f32>,
        up: Option<Vec3>,
        projection: ProjectionMode,
        fov_deg: f32,
        zoom: f32,
        near: f32,
    },

    /// Camera focused specifically on a 3D bounding box (ideal for inspecting a joint/buffer zone).
    FocusBox {
        box_min: Vec3,
        box_max: Vec3,
        azimuth_deg: f32,
        elevation_deg: f32,
        projection: ProjectionMode,
        fov_deg: f32,
        padding: f32,
    },
}

/// Fully resolved camera parameters ready for rasterization.
#[derive(Clone, Copy, Debug)]
pub struct ResolvedCamera {
    pub basis: CameraBasis,
    pub axis_preset: AxisPreset,
    /// View origin in full `f64` precision (prevents half-frame shift on high-offset scenes).
    pub origin: [f64; 3],
    pub projection: ResolvedProjection,
}

#[derive(Clone, Copy, Debug)]
pub enum ResolvedProjection {
    /// Orthographic: `origin` is the view center, `half_extent` maps to `min(rw, rh) / 2`.
    Orthographic { half_extent: f64 },
    /// Perspective: `origin` is the eye position, `tan_half_fov_y` is `tan(vertical_fov / 2)`, `near` > 0.
    Perspective { tan_half_fov_y: f64, near: f32 },
}

fn validate_positive_finite(val: f32, name: &str) -> Result<f32, String> {
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("{name} must be finite and > 0, got {val}"));
    }
    Ok(val)
}

fn validate_nonneg_finite(val: f32, name: &str) -> Result<f32, String> {
    if !val.is_finite() || val < 0.0 {
        return Err(format!("{name} must be finite and >= 0, got {val}"));
    }
    Ok(val)
}

fn validate_padding(val: f32) -> Result<f64, String> {
    let p = validate_nonneg_finite(val, "padding")?;
    if p > 10.0 {
        return Err(format!("padding must be <= 10.0, got {p}"));
    }
    Ok(p as f64)
}

fn validate_fov_tan(fov_deg: f32) -> Result<f64, String> {
    if !fov_deg.is_finite() || fov_deg <= 0.0 || fov_deg >= 180.0 {
        return Err(format!(
            "fov_deg must be finite and strictly between 0 and 180, got {fov_deg}"
        ));
    }
    let tan_half = ((fov_deg as f64).to_radians() * 0.5).tan();
    if !tan_half.is_finite() || tan_half <= 0.0 {
        return Err(format!(
            "fov_deg {fov_deg} produces non-representable tangent"
        ));
    }
    Ok(tan_half)
}

/// Exact projected half-extents `(half_w_world, half_h_world)` of an AABB onto camera `(right, up)`.
fn projected_aabb_half_extents(aabb: &Aabb, basis: &CameraBasis) -> Result<(f64, f64), String> {
    let e = aabb.extents_f64();
    if !e[0].is_finite() || !e[1].is_finite() || !e[2].is_finite() {
        return Err("Bounding box extents overflow representable range".to_string());
    }
    let hx = e[0] * 0.5;
    let hy = e[1] * 0.5;
    let hz = e[2] * 0.5;
    let rx = hx * (basis.right.x as f64).abs()
        + hy * (basis.right.y as f64).abs()
        + hz * (basis.right.z as f64).abs();
    let ry = hx * (basis.up.x as f64).abs()
        + hy * (basis.up.y as f64).abs()
        + hz * (basis.up.z as f64).abs();
    if !rx.is_finite() || !ry.is_finite() {
        return Err("Projected bounding box extents overflow representable range".to_string());
    }
    Ok((rx.max(1e-12), ry.max(1e-12)))
}

fn fit_ortho_half_extent(
    aabb: &Aabb,
    basis: &CameraBasis,
    aspect: f64,
    pad: f64,
) -> Result<f64, String> {
    let (rx, ry) = projected_aabb_half_extents(aabb, basis)?;
    let needed = if aspect >= 1.0 {
        ry.max(rx / aspect)
    } else {
        rx.max(ry * aspect)
    };
    let he = needed * (1.0 + pad);
    if !he.is_finite() || he <= 0.0 {
        return Err("Resolved orthographic half_extent is out of range".to_string());
    }
    Ok(he)
}

fn fit_perspective_distance(
    aabb: &Aabb,
    tan_half_fov_y: f64,
    aspect: f64,
    pad: f64,
    zoom: f64,
) -> Result<f64, String> {
    let radius = aabb.bounding_radius_f64();
    if !radius.is_finite() {
        return Err("Bounding radius overflowed representable range".to_string());
    }
    let tan_half_fov_x = tan_half_fov_y * aspect;
    let tan_lim = tan_half_fov_y.min(tan_half_fov_x);
    if !tan_lim.is_finite() || tan_lim <= 0.0 {
        return Err("Perspective FOV tangent is out of representable range".to_string());
    }
    let sin_lim = tan_lim / (1.0 + tan_lim * tan_lim).sqrt();
    let dist = (radius * (1.0 + pad)) / sin_lim / zoom;
    if !dist.is_finite() || dist <= 0.0 {
        return Err(
            "Resolved perspective camera distance overflowed representable range".to_string(),
        );
    }
    Ok(dist)
}

fn adaptive_near(explicit_near: f32, dist: f64, scale_hint: f64) -> Result<f32, String> {
    let n = validate_nonneg_finite(explicit_near, "near")?;
    let chosen = if n > 0.0 {
        n as f64
    } else {
        (dist * 1e-4).max(scale_hint * 1e-6).max(1e-30)
    };
    // `1.0 / near` must remain finite in f32 during perspective rasterization.
    let near_f32 = chosen as f32;
    if !near_f32.is_finite() || near_f32 <= 0.0 || !(1.0f32 / near_f32).is_finite() {
        return Err(format!(
            "Perspective near plane {chosen} is outside representable f32 reciprocal range"
        ));
    }
    Ok(near_f32)
}

fn vec3_to_f64(v: Vec3) -> [f64; 3] {
    [v.x as f64, v.y as f64, v.z as f64]
}

fn sub_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn len_f64(d: [f64; 3]) -> f64 {
    let m = d[0].abs().max(d[1].abs()).max(d[2].abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let sx = d[0] / m;
    let sy = d[1] / m;
    let sz = d[2] / m;
    m * (sx * sx + sy * sy + sz * sz).sqrt()
}

fn direction_f64_to_unit_vec3(d: [f64; 3]) -> Result<(Vec3, f64), String> {
    let len = len_f64(d);
    if !len.is_finite() {
        return Err("Camera position/target offset overflowed representable range".to_string());
    }
    if len == 0.0 {
        return Err("Camera position and target cannot be identical".to_string());
    }
    let u = Vec3::new(
        (d[0] / len) as f32,
        (d[1] / len) as f32,
        (d[2] / len) as f32,
    );
    if !u.is_finite() {
        return Err("Camera direction is non-finite".to_string());
    }
    Ok((u, len))
}

impl CameraSpec {
    pub fn resolve(
        &self,
        scene_aabb: &Aabb,
        padding: f32,
        width: u32,
        height: u32,
    ) -> Result<ResolvedCamera, String> {
        let pad = validate_padding(padding)?;
        let aspect = (width as f64) / (height.max(1) as f64);
        let center_f64 = scene_aabb.center_f64();
        let max_ext_f64 = scene_aabb.max_extent_f64();
        if !center_f64.iter().all(|v| v.is_finite()) || !max_ext_f64.is_finite() {
            return Err("Scene bounding box exceeds representable range".to_string());
        }
        let shared_half_extent = max_ext_f64 * 0.5 * (1.0 + pad);

        match self {
            CameraSpec::Preset { name, zoom } => {
                let z = validate_positive_finite(*zoom, "zoom")? as f64;
                let (basis, axis_preset) = CameraBasis::from_view_name(name)?;
                let is_iso = matches!(
                    name.to_ascii_lowercase().as_str(),
                    "iso" | "isometric" | "iso_back" | "isometric_back"
                );
                let half_extent = if is_iso {
                    fit_ortho_half_extent(scene_aabb, &basis, aspect, pad)?
                } else {
                    shared_half_extent
                } / z;
                if !half_extent.is_finite() || half_extent <= 0.0 {
                    return Err("Resolved preset half_extent is out of range".to_string());
                }
                Ok(ResolvedCamera {
                    basis,
                    axis_preset,
                    origin: center_f64,
                    projection: ResolvedProjection::Orthographic { half_extent },
                })
            }

            CameraSpec::LookAt {
                position,
                target,
                up,
                projection,
                fov_deg,
                ortho_half_extent,
                near,
            } => {
                if !position.is_finite() {
                    return Err("Camera position must contain finite coordinates".to_string());
                }
                if let Some(t) = target {
                    if !t.is_finite() {
                        return Err("Camera target must contain finite coordinates".to_string());
                    }
                }
                if !up.is_finite() {
                    return Err("Camera up vector must contain finite coordinates".to_string());
                }
                let pos_f64 = vec3_to_f64(*position);
                let tgt_f64 = target.map_or(center_f64, vec3_to_f64);
                let (forward_unit, dist) = direction_f64_to_unit_vec3(sub_f64(tgt_f64, pos_f64))?;
                let basis = CameraBasis::from_forward_and_up(forward_unit, *up)?;
                match projection {
                    ProjectionMode::Orthographic => {
                        let he = match ortho_half_extent {
                            Some(v) => validate_positive_finite(*v, "ortho_half_extent")? as f64,
                            None => fit_ortho_half_extent(scene_aabb, &basis, aspect, pad)?,
                        };
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: tgt_f64,
                            projection: ResolvedProjection::Orthographic { half_extent: he },
                        })
                    }
                    ProjectionMode::Perspective => {
                        let tan_half_fov_y = validate_fov_tan(*fov_deg)?;
                        let near_plane =
                            adaptive_near(*near, dist, scene_aabb.bounding_radius_f64())?;
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: pos_f64,
                            projection: ResolvedProjection::Perspective {
                                tan_half_fov_y,
                                near: near_plane,
                            },
                        })
                    }
                }
            }

            CameraSpec::Orbit {
                azimuth_deg,
                elevation_deg,
                target,
                distance,
                up,
                projection,
                fov_deg,
                zoom,
                near,
            } => {
                if !azimuth_deg.is_finite() || !elevation_deg.is_finite() {
                    return Err("azimuth_deg and elevation_deg must be finite".to_string());
                }
                if let Some(t) = target {
                    if !t.is_finite() {
                        return Err("Camera target must contain finite coordinates".to_string());
                    }
                }
                let z = validate_positive_finite(*zoom, "zoom")? as f64;
                let tgt_f64 = target.map_or(center_f64, vec3_to_f64);

                let (mut basis, dir_to_cam) = CameraBasis::from_orbit(*azimuth_deg, *elevation_deg);
                if let Some(custom_up) = up {
                    if !custom_up.is_finite() {
                        return Err("Camera up vector must contain finite coordinates".to_string());
                    }
                    let is_default_z_up =
                        (custom_up.x == 0.0) && (custom_up.y == 0.0) && (custom_up.z > 0.0);
                    if !is_default_z_up {
                        basis =
                            CameraBasis::from_forward_and_up(dir_to_cam.scale(-1.0), *custom_up)?;
                    }
                }

                match projection {
                    ProjectionMode::Orthographic => {
                        let he = fit_ortho_half_extent(scene_aabb, &basis, aspect, pad)? / z;
                        if !he.is_finite() || he <= 0.0 {
                            return Err(
                                "Resolved orthographic half_extent is out of range".to_string()
                            );
                        }
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: tgt_f64,
                            projection: ResolvedProjection::Orthographic { half_extent: he },
                        })
                    }
                    ProjectionMode::Perspective => {
                        let tan_half_fov_y = validate_fov_tan(*fov_deg)?;
                        let dist = match distance {
                            Some(d) => {
                                let dd = validate_positive_finite(*d, "distance")? as f64 / z;
                                if !dd.is_finite() || dd <= 0.0 {
                                    return Err(
                                        "Resolved orbit distance is out of range".to_string()
                                    );
                                }
                                dd
                            }
                            None => fit_perspective_distance(
                                scene_aabb,
                                tan_half_fov_y,
                                aspect,
                                pad,
                                z,
                            )?,
                        };
                        let position = [
                            tgt_f64[0] + dir_to_cam.x as f64 * dist,
                            tgt_f64[1] + dir_to_cam.y as f64 * dist,
                            tgt_f64[2] + dir_to_cam.z as f64 * dist,
                        ];
                        if !position.iter().all(|v| v.is_finite()) {
                            return Err("Resolved orbit camera position overflowed".to_string());
                        }
                        let near_plane =
                            adaptive_near(*near, dist, scene_aabb.bounding_radius_f64())?;
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: position,
                            projection: ResolvedProjection::Perspective {
                                tan_half_fov_y,
                                near: near_plane,
                            },
                        })
                    }
                }
            }

            CameraSpec::FocusBox {
                box_min,
                box_max,
                azimuth_deg,
                elevation_deg,
                projection,
                fov_deg,
                padding: box_pad,
            } => {
                if !box_min.is_finite() || !box_max.is_finite() {
                    return Err("FocusBox bounds must contain finite coordinates".to_string());
                }
                if box_min.x > box_max.x || box_min.y > box_max.y || box_min.z > box_max.z {
                    return Err("FocusBox bounds must satisfy box_min <= box_max".to_string());
                }
                if !azimuth_deg.is_finite() || !elevation_deg.is_finite() {
                    return Err("azimuth_deg and elevation_deg must be finite".to_string());
                }
                let bp = validate_padding(*box_pad)?;
                let focus_aabb = Aabb::from_min_max(*box_min, *box_max);
                let tgt_f64 = focus_aabb.center_f64();
                let (basis, dir_to_cam) = CameraBasis::from_orbit(*azimuth_deg, *elevation_deg);

                match projection {
                    ProjectionMode::Orthographic => {
                        let half_extent = fit_ortho_half_extent(&focus_aabb, &basis, aspect, bp)?;
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: tgt_f64,
                            projection: ResolvedProjection::Orthographic { half_extent },
                        })
                    }
                    ProjectionMode::Perspective => {
                        let tan_half_fov_y = validate_fov_tan(*fov_deg)?;
                        let dist =
                            fit_perspective_distance(&focus_aabb, tan_half_fov_y, aspect, bp, 1.0)?;
                        let position = [
                            tgt_f64[0] + dir_to_cam.x as f64 * dist,
                            tgt_f64[1] + dir_to_cam.y as f64 * dist,
                            tgt_f64[2] + dir_to_cam.z as f64 * dist,
                        ];
                        if !position.iter().all(|v| v.is_finite()) {
                            return Err("Resolved FocusBox camera position overflowed".to_string());
                        }
                        let near_plane =
                            adaptive_near(0.0, dist, focus_aabb.bounding_radius_f64())?;
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: position,
                            projection: ResolvedProjection::Perspective {
                                tan_half_fov_y,
                                near: near_plane,
                            },
                        })
                    }
                }
            }
        }
    }
}
