#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    #[inline(always)]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }

    #[inline(always)]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline(always)]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline(always)]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    #[inline(always)]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn length(self) -> f32 {
        self.length_f64() as f32
    }

    /// Overflow- and underflow-safe Euclidean length in `f64`.
    #[inline(always)]
    pub fn length_f64(self) -> f64 {
        let x = (self.x as f64).abs();
        let y = (self.y as f64).abs();
        let z = (self.z as f64).abs();
        let m = x.max(y).max(z);
        if m == 0.0 || !m.is_finite() {
            return m;
        }
        let sx = x / m;
        let sy = y / m;
        let sz = z / m;
        m * (sx * sx + sy * sy + sz * sz).sqrt()
    }

    /// Overflow- and underflow-safe normalization returning `None` for zero or non-finite vectors.
    #[inline]
    pub fn try_normalize(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        let x = self.x as f64;
        let y = self.y as f64;
        let z = self.z as f64;
        let m = x.abs().max(y.abs()).max(z.abs());
        if m == 0.0 || !m.is_finite() {
            return None;
        }
        let sx = x / m;
        let sy = y / m;
        let sz = z / m;
        let len = (sx * sx + sy * sy + sz * sz).sqrt();
        if !len.is_finite() || len == 0.0 {
            return None;
        }
        let out = Self::new((sx / len) as f32, (sy / len) as f32, (sz / len) as f32);
        if out.is_finite() {
            Some(out)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        self.try_normalize().unwrap_or(Self::new(0.0, 0.0, 1.0))
    }

    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

/// 3MF 4x3 row-vector affine matrix stored in `f64` to prevent intermediate rounding/overflow:
/// `[x', y', z'] = [x, y, z, 1] * M`
/// Stored as 4 rows of 3 floats: `[m00, m01, m02, m10, m11, m12, m20, m21, m22, m30, m31, m32]`.
#[derive(Clone, Copy, Debug)]
pub struct Affine3MF {
    pub m: [f64; 12],
}

impl Default for Affine3MF {
    fn default() -> Self {
        Self::identity()
    }
}

impl Affine3MF {
    pub const fn identity() -> Self {
        Self {
            m: [
                1.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, //
                0.0, 0.0, 1.0, //
                0.0, 0.0, 0.0,
            ],
        }
    }

    pub const fn uniform_scale(scale: f64) -> Self {
        Self {
            m: [
                scale, 0.0, 0.0, //
                0.0, scale, 0.0, //
                0.0, 0.0, scale, //
                0.0, 0.0, 0.0,
            ],
        }
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        self.m == Self::identity().m
    }

    pub fn parse_str(s: &str) -> Result<Self, String> {
        let mut m = [0.0f64; 12];
        let mut count = 0usize;
        for tok in s.split_whitespace() {
            if count >= 12 {
                return Err("Expected 12 floats in 3MF transform, got more".to_string());
            }
            let val: f64 = fast_float2::parse(tok.as_bytes())
                .map_err(|e| format!("Invalid 3MF transform matrix float '{tok}': {e}"))?;
            if !val.is_finite() {
                return Err(format!("Non-finite float '{tok}' in 3MF transform matrix"));
            }
            m[count] = val;
            count += 1;
        }
        if count != 12 {
            return Err(format!("Expected 12 floats in 3MF transform, got {count}"));
        }
        let tf = Self { m };
        // Scale-invariant invertibility check so valid tiny/huge uniform scales (e.g. diag(1e-7))
        // are accepted while genuinely singular matrices are rejected.
        let r0 = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
        let r1 = (m[3] * m[3] + m[4] * m[4] + m[5] * m[5]).sqrt();
        let r2 = (m[6] * m[6] + m[7] * m[7] + m[8] * m[8]).sqrt();
        let scale_norm = r0.max(r1).max(r2);
        if !scale_norm.is_finite() || scale_norm == 0.0 {
            return Err("Degenerate (singular) 3MF transform matrix".to_string());
        }
        let inv = 1.0 / scale_norm;
        let norm_tf = Self {
            m: [
                m[0] * inv,
                m[1] * inv,
                m[2] * inv,
                m[3] * inv,
                m[4] * inv,
                m[5] * inv,
                m[6] * inv,
                m[7] * inv,
                m[8] * inv,
                0.0,
                0.0,
                0.0,
            ],
        };
        let norm_det = norm_tf.determinant_3x3();
        if !norm_det.is_finite() || norm_det.abs() <= 1e-12 {
            return Err("Degenerate (singular) 3MF transform matrix".to_string());
        }
        Ok(tf)
    }

    #[inline]
    pub fn determinant_3x3(&self) -> f64 {
        let m = &self.m;
        m[0] * (m[4] * m[8] - m[5] * m[7])
            - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }

    #[inline]
    pub fn is_reflection(&self) -> bool {
        let m = &self.m;
        let max_abs = m[..9].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if max_abs == 0.0 || !max_abs.is_finite() {
            return false;
        }
        let inv = 1.0 / max_abs;
        let a00 = m[0] * inv;
        let a01 = m[1] * inv;
        let a02 = m[2] * inv;
        let a10 = m[3] * inv;
        let a11 = m[4] * inv;
        let a12 = m[5] * inv;
        let a20 = m[6] * inv;
        let a21 = m[7] * inv;
        let a22 = m[8] * inv;
        (a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20))
            < 0.0
    }

    /// Scale translation component by `unit_scale` (used to convert 3MF units to mm once).
    pub fn with_scaled_translation(&self, unit_scale: f64) -> Self {
        let mut out = *self;
        out.m[9] *= unit_scale;
        out.m[10] *= unit_scale;
        out.m[11] *= unit_scale;
        out
    }

    #[inline(always)]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let m = &self.m;
        let x = p.x as f64;
        let y = p.y as f64;
        let z = p.z as f64;
        Vec3::new(
            (x * m[0] + y * m[3] + z * m[6] + m[9]) as f32,
            (x * m[1] + y * m[4] + z * m[7] + m[10]) as f32,
            (x * m[2] + y * m[5] + z * m[8] + m[11]) as f32,
        )
    }

    /// Compose `self` followed by `parent`: `v * (self * parent)`.
    pub fn then(&self, parent: &Self) -> Self {
        let a = &self.m;
        let b = &parent.m;
        let mut out = [0.0f64; 12];
        for row in 0..3 {
            let r = row * 3;
            for col in 0..3 {
                out[r + col] = a[r] * b[col] + a[r + 1] * b[3 + col] + a[r + 2] * b[6 + col];
            }
        }
        for col in 0..3 {
            out[9 + col] = a[9] * b[col] + a[10] * b[3 + col] + a[11] * b[6 + col] + b[9 + col];
        }
        Self { m: out }
    }

    #[inline]
    pub fn is_finite(&self) -> bool {
        self.m.iter().all(|v| v.is_finite())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::empty()
    }
}

impl Aabb {
    pub const fn empty() -> Self {
        Self {
            min: Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
            max: Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
        }
    }

    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        Self {
            min: Vec3::new(min.x.min(max.x), min.y.min(max.y), min.z.min(max.z)),
            max: Vec3::new(min.x.max(max.x), min.y.max(max.y), min.z.max(max.z)),
        }
    }

    #[inline(always)]
    pub fn expand(&mut self, p: Vec3) {
        if !p.is_finite() {
            return;
        }
        self.min.x = self.min.x.min(p.x);
        self.min.y = self.min.y.min(p.y);
        self.min.z = self.min.z.min(p.z);
        self.max.x = self.max.x.max(p.x);
        self.max.y = self.max.y.max(p.y);
        self.max.z = self.max.z.max(p.z);
    }

    pub fn is_valid(&self) -> bool {
        self.min.is_finite()
            && self.max.is_finite()
            && self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
    }

    /// Overflow-safe center calculation in f64, narrowed to f32 for external APIs.
    pub fn center(&self) -> Vec3 {
        let c = self.center_f64();
        Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32)
    }

    pub fn center_f64(&self) -> [f64; 3] {
        [
            self.min.x as f64 + (self.max.x as f64 - self.min.x as f64) * 0.5,
            self.min.y as f64 + (self.max.y as f64 - self.min.y as f64) * 0.5,
            self.min.z as f64 + (self.max.z as f64 - self.min.z as f64) * 0.5,
        ]
    }

    pub fn extents_f64(&self) -> [f64; 3] {
        [
            self.max.x as f64 - self.min.x as f64,
            self.max.y as f64 - self.min.y as f64,
            self.max.z as f64 - self.min.z as f64,
        ]
    }

    pub fn extents(&self) -> Vec3 {
        let e = self.extents_f64();
        Vec3::new(e[0] as f32, e[1] as f32, e[2] as f32)
    }

    pub fn max_extent_f64(&self) -> f64 {
        let e = self.extents_f64();
        e[0].max(e[1]).max(e[2]).max(1e-12)
    }

    pub fn max_extent(&self) -> f32 {
        let e = self.extents();
        e.x.max(e.y).max(e.z).max(1e-12)
    }

    pub fn bounding_radius_f64(&self) -> f64 {
        let e = self.extents_f64();
        let dx = e[0] * 0.5;
        let dy = e[1] * 0.5;
        let dz = e[2] * 0.5;
        let m = dx.abs().max(dy.abs()).max(dz.abs());
        if m == 0.0 {
            return 1e-12;
        }
        let sx = dx / m;
        let sy = dy / m;
        let sz = dz / m;
        (m * (sx * sx + sy * sy + sz * sz).sqrt()).max(1e-12)
    }

    pub fn bounding_radius(&self) -> f32 {
        let r = self.bounding_radius_f64();
        if r.is_finite() {
            (r as f32).max(1e-12)
        } else {
            f32::INFINITY
        }
    }
}

/// Orthonormal camera basis in right-handed Z-up world coordinates.
/// `forward` points from the camera into the scene (increasing depth).
#[derive(Clone, Copy, Debug)]
pub struct CameraBasis {
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
}

/// Optional fast-path hint for the three canonical CAD orthographic projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisPreset {
    Front,
    Right,
    Top,
    General,
}

impl CameraBasis {
    pub fn from_forward_and_up(forward: Vec3, hint_up: Vec3) -> Result<Self, String> {
        if !forward.is_finite() || !hint_up.is_finite() {
            return Err("Camera direction and up vectors must be finite".to_string());
        }
        let Some(f) = forward.try_normalize() else {
            return Err("Camera position and target cannot be identical".to_string());
        };
        let Some(mut up_ref) = hint_up.try_normalize() else {
            return Err("Camera up vector cannot be zero".to_string());
        };
        if f.dot(up_ref).abs() > 0.9999 {
            up_ref = if f.z.abs() > 0.9 {
                Vec3::new(0.0, 1.0, 0.0)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
        }
        let Some(right) = f.cross(up_ref).try_normalize() else {
            return Err("Degenerate camera basis".to_string());
        };
        let Some(up) = right.cross(f).try_normalize() else {
            return Err("Degenerate camera basis".to_string());
        };
        Ok(Self {
            right,
            up,
            forward: f,
        })
    }

    /// Stable CAD orbit basis with exact pole handling at `elevation_deg = ±90°`.
    /// - `azimuth = 0, elevation = 0` -> exact `front`
    /// - `azimuth = 90, elevation = 0` -> exact `right`
    /// - `azimuth = 0, elevation = +90` -> exact `top`
    /// - `azimuth = 0, elevation = -90` -> exact `bottom`
    pub fn from_orbit(azimuth_deg: f32, elevation_deg: f32) -> (Self, Vec3) {
        let az = (azimuth_deg as f64).to_radians();
        let el = (elevation_deg.clamp(-90.0, 90.0) as f64).to_radians();
        let (sin_az, cos_az) = az.sin_cos();
        let (sin_el, cos_el) = el.sin_cos();

        // Unit vector pointing FROM target TO camera.
        let dir_to_cam = Vec3::new(
            (cos_el * sin_az) as f32,
            (-cos_el * cos_az) as f32,
            sin_el as f32,
        )
        .normalize();

        let forward = dir_to_cam.scale(-1.0);
        // Right vector always stays in the XY plane rotated by azimuth -> smooth even at ±90° poles!
        let right = Vec3::new(cos_az as f32, sin_az as f32, 0.0).normalize();
        let up = right.cross(forward).normalize();
        (
            Self {
                right,
                up,
                forward,
            },
            dir_to_cam,
        )
    }

    pub fn from_view_name(name: &str) -> Result<(Self, AxisPreset), String> {
        let res = match name.to_ascii_lowercase().as_str() {
            "front" => (
                Self {
                    right: Vec3::new(1.0, 0.0, 0.0),
                    up: Vec3::new(0.0, 0.0, 1.0),
                    forward: Vec3::new(0.0, 1.0, 0.0),
                },
                AxisPreset::Front,
            ),
            "back" => (
                Self {
                    right: Vec3::new(-1.0, 0.0, 0.0),
                    up: Vec3::new(0.0, 0.0, 1.0),
                    forward: Vec3::new(0.0, -1.0, 0.0),
                },
                AxisPreset::General,
            ),
            "right" => (
                Self {
                    right: Vec3::new(0.0, 1.0, 0.0),
                    up: Vec3::new(0.0, 0.0, 1.0),
                    forward: Vec3::new(-1.0, 0.0, 0.0),
                },
                AxisPreset::Right,
            ),
            "left" => (
                Self {
                    right: Vec3::new(0.0, -1.0, 0.0),
                    up: Vec3::new(0.0, 0.0, 1.0),
                    forward: Vec3::new(1.0, 0.0, 0.0),
                },
                AxisPreset::General,
            ),
            "top" => (
                Self {
                    right: Vec3::new(1.0, 0.0, 0.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    forward: Vec3::new(0.0, 0.0, -1.0),
                },
                AxisPreset::Top,
            ),
            "bottom" => (
                Self {
                    right: Vec3::new(1.0, 0.0, 0.0),
                    up: Vec3::new(0.0, -1.0, 0.0),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                },
                AxisPreset::General,
            ),
            "iso" | "isometric" => {
                let forward = Vec3::new(-1.0, 1.0, -0.82).normalize();
                (
                    Self::from_forward_and_up(forward, Vec3::new(0.0, 0.0, 1.0))?,
                    AxisPreset::General,
                )
            }
            "iso_back" | "isometric_back" => {
                let forward = Vec3::new(1.0, -1.0, -0.82).normalize();
                (
                    Self::from_forward_and_up(forward, Vec3::new(0.0, 0.0, 1.0))?,
                    AxisPreset::General,
                )
            }
            other => {
                return Err(format!(
                    "Unknown view '{other}'. Supported views: front, back, right, left, top, bottom, iso, iso_back"
                ))
            }
        };
        Ok(res)
    }
}
