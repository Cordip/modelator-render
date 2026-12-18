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
    pub origin: Vec3,
    pub projection: ResolvedProjection,
}

#[derive(Clone, Copy, Debug)]
pub enum ResolvedProjection {
    /// Orthographic: `origin` is the view center, `half_extent` maps to `min(rw, rh) / 2`.
    Orthographic { half_extent: f32 },
    /// Perspective: `origin` is the eye position, `tan_half_fov_y` is `tan(vertical_fov / 2)`, `near` > 0.
    Perspective { tan_half_fov_y: f32, near: f32 },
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

fn validate_fov(fov_deg: f32) -> Result<f32, String> {
    if !fov_deg.is_finite() || fov_deg <= 0.0 || fov_deg >= 180.0 {
        return Err(format!(
            "fov_deg must be finite and strictly between 0 and 180, got {fov_deg}"
        ));
    }
    Ok(fov_deg)
}

/// Exact projected half-extents `(half_w_world, half_h_world)` of an AABB onto camera `(right, up)`.
fn projected_aabb_half_extents(aabb: &Aabb, basis: &CameraBasis) -> (f32, f32) {
    let e = aabb.extents();
    let hx = e.x as f64 * 0.5;
    let hy = e.y as f64 * 0.5;
    let hz = e.z as f64 * 0.5;
    let rx = (hx * (basis.right.x as f64).abs()
        + hy * (basis.right.y as f64).abs()
        + hz * (basis.right.z as f64).abs()) as f32;
    let ry = (hx * (basis.up.x as f64).abs()
        + hy * (basis.up.y as f64).abs()
        + hz * (basis.up.z as f64).abs()) as f32;
    (rx.max(1e-12), ry.max(1e-12))
}

fn fit_ortho_half_extent(aabb: &Aabb, basis: &CameraBasis, aspect: f32, pad: f32) -> f32 {
    let (rx, ry) = projected_aabb_half_extents(aabb, basis);
    // Orthographic maps `half_extent` to `min(rw, rh) / 2`.
    // For aspect >= 1 (landscape), vertical half is `half_extent` and horizontal half is `half_extent * aspect`.
    // For aspect < 1 (portrait), horizontal half is `half_extent` and vertical half is `half_extent / aspect`.
    let needed = if aspect >= 1.0 {
        ry.max(rx / aspect)
    } else {
        rx.max(ry * aspect)
    };
    needed * (1.0 + pad)
}

fn fit_perspective_distance(
    aabb: &Aabb,
    tan_half_fov_y: f32,
    aspect: f32,
    pad: f32,
    zoom: f32,
) -> f32 {
    let radius = aabb.bounding_radius();
    let tan_half_fov_x = tan_half_fov_y * aspect;
    // Limiting half-angle ensures the bounding sphere fits both horizontally and vertically.
    let tan_lim = tan_half_fov_y.min(tan_half_fov_x).max(1e-5);
    let sin_lim = tan_lim / (1.0 + tan_lim * tan_lim).sqrt();
    (radius * (1.0 + pad)) / sin_lim / zoom
}

fn adaptive_near(explicit_near: f32, dist: f32, scale_hint: f32) -> Result<f32, String> {
    let n = validate_nonneg_finite(explicit_near, "near")?;
    if n > 0.0 {
        Ok(n)
    } else {
        Ok((dist * 1e-4).max(scale_hint * 1e-6).max(1e-9))
    }
}

impl CameraSpec {
    pub fn resolve(
        &self,
        scene_aabb: &Aabb,
        padding: f32,
        width: u32,
        height: u32,
    ) -> Result<ResolvedCamera, String> {
        let pad = validate_nonneg_finite(padding, "padding")?;
        if pad > 10.0 {
            return Err(format!("padding must be <= 10.0, got {pad}"));
        }
        let aspect = (width as f32) / (height.max(1) as f32);
        let center = scene_aabb.center();
        let shared_half_extent = scene_aabb.max_extent() * 0.5 * (1.0 + pad);

        match self {
            CameraSpec::Preset { name, zoom } => {
                let z = validate_positive_finite(*zoom, "zoom")?;
                let (basis, axis_preset) = CameraBasis::from_view_name(name)?;
                let is_iso = matches!(
                    name.to_ascii_lowercase().as_str(),
                    "iso" | "isometric" | "iso_back" | "isometric_back"
                );
                let half_extent = if is_iso {
                    fit_ortho_half_extent(scene_aabb, &basis, aspect, pad)
                } else {
                    // All axis-aligned engineering views share one exact scale.
                    shared_half_extent
                };
                Ok(ResolvedCamera {
                    basis,
                    axis_preset,
                    origin: center,
                    projection: ResolvedProjection::Orthographic {
                        half_extent: half_extent / z,
                    },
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
                let tgt = target.unwrap_or(center);
                let forward = tgt.sub(*position);
                let basis = CameraBasis::from_forward_and_up(forward, *up)?;
                let dist = forward.length();
                match projection {
                    ProjectionMode::Orthographic => {
                        let he = match ortho_half_extent {
                            Some(v) => validate_positive_finite(*v, "ortho_half_extent")?,
                            None => fit_ortho_half_extent(scene_aabb, &basis, aspect, pad),
                        };
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: tgt,
                            projection: ResolvedProjection::Orthographic { half_extent: he },
                        })
                    }
                    ProjectionMode::Perspective => {
                        let fov = validate_fov(*fov_deg)?.to_radians();
                        let tan_half_fov_y = (fov * 0.5).tan();
                        let near_plane = adaptive_near(*near, dist, scene_aabb.bounding_radius())?;
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: *position,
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
                let z = validate_positive_finite(*zoom, "zoom")?;
                let tgt = target.unwrap_or(center);

                let (mut basis, dir_to_cam) = CameraBasis::from_orbit(*azimuth_deg, *elevation_deg);
                if let Some(custom_up) = up {
                    if !custom_up.is_finite() {
                        return Err("Camera up vector must contain finite coordinates".to_string());
                    }
                    // Only override default Z-up basis when user passed a custom non-Z-up vector.
                    let is_default_z_up =
                        (custom_up.x == 0.0) && (custom_up.y == 0.0) && (custom_up.z > 0.0);
                    if !is_default_z_up {
                        basis = CameraBasis::from_forward_and_up(dir_to_cam.scale(-1.0), *custom_up)?;
                    }
                }

                match projection {
                    ProjectionMode::Orthographic => {
                        let he = fit_ortho_half_extent(scene_aabb, &basis, aspect, pad) / z;
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: tgt,
                            projection: ResolvedProjection::Orthographic { half_extent: he },
                        })
                    }
                    ProjectionMode::Perspective => {
                        let fov = validate_fov(*fov_deg)?.to_radians();
                        let tan_half_fov_y = (fov * 0.5).tan();
                        let dist = match distance {
                            Some(d) => validate_positive_finite(*d, "distance")? / z,
                            None => {
                                fit_perspective_distance(scene_aabb, tan_half_fov_y, aspect, pad, z)
                            }
                        };
                        let position = tgt.add(dir_to_cam.scale(dist));
                        let near_plane = adaptive_near(*near, dist, scene_aabb.bounding_radius())?;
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
                if !azimuth_deg.is_finite() || !elevation_deg.is_finite() {
                    return Err("azimuth_deg and elevation_deg must be finite".to_string());
                }
                let bp = validate_nonneg_finite(*box_pad, "padding")?;
                let focus_aabb = Aabb::from_min_max(*box_min, *box_max);
                let tgt = focus_aabb.center();
                let (basis, dir_to_cam) = CameraBasis::from_orbit(*azimuth_deg, *elevation_deg);

                match projection {
                    ProjectionMode::Orthographic => {
                        let half_extent = fit_ortho_half_extent(&focus_aabb, &basis, aspect, bp);
                        Ok(ResolvedCamera {
                            basis,
                            axis_preset: AxisPreset::General,
                            origin: tgt,
                            projection: ResolvedProjection::Orthographic { half_extent },
                        })
                    }
                    ProjectionMode::Perspective => {
                        let fov = validate_fov(*fov_deg)?.to_radians();
                        let tan_half_fov_y = (fov * 0.5).tan();
                        let dist =
                            fit_perspective_distance(&focus_aabb, tan_half_fov_y, aspect, bp, 1.0);
                        let position = tgt.add(dir_to_cam.scale(dist));
                        let near_plane = adaptive_near(0.0, dist, focus_aabb.bounding_radius())?;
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
