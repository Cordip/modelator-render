//! Portable 4-wide SIMD primitives (`I32x4`, `F32x4`, `U32x4`) with zero external dependencies.
//!
//! Uses baseline x86_64 SSE2 intrinsics (guaranteed on 100% of x86_64 CPUs), aarch64 NEON
//! intrinsics (guaranteed on 100% of aarch64 CPUs), and an auto-vectorizable scalar fallback
//! on all other targets.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// 4-lane signed 32-bit integer vector used for exact fixed-point edge evaluation.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct I32x4 {
    #[cfg(target_arch = "x86_64")]
    v: __m128i,
    #[cfg(target_arch = "aarch64")]
    v: int32x4_t,
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    v: [i32; 4],
}

/// 4-lane 32-bit float vector used for depth testing, RGSS-4 interpolation, and BVH4 slabs.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct F32x4 {
    #[cfg(target_arch = "x86_64")]
    v: __m128,
    #[cfg(target_arch = "aarch64")]
    v: float32x4_t,
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    v: [f32; 4],
}

/// 4-lane bitmask (`0xFFFF_FFFF` for true lanes, `0` for false lanes).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Mask4 {
    #[cfg(target_arch = "x86_64")]
    v: __m128,
    #[cfg(target_arch = "aarch64")]
    v: uint32x4_t,
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    v: [u32; 4],
}

impl I32x4 {
    #[inline(always)]
    pub fn splat(x: i32) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_set1_epi32(x),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self { v: vdupq_n_s32(x) }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self { v: [x, x, x, x] }
        }
    }

    #[inline(always)]
    pub fn from_array(a: [i32; 4]) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_setr_epi32(a[0], a[1], a[2], a[3]),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vld1q_s32(a.as_ptr()),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self { v: a }
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_add_epi32(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vaddq_s32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    self.v[0].wrapping_add(rhs.v[0]),
                    self.v[1].wrapping_add(rhs.v[1]),
                    self.v[2].wrapping_add(rhs.v[2]),
                    self.v[3].wrapping_add(rhs.v[3]),
                ],
            }
        }
    }

    #[inline(always)]
    pub fn bitor(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_or_si128(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vorrq_s32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    self.v[0] | rhs.v[0],
                    self.v[1] | rhs.v[1],
                    self.v[2] | rhs.v[2],
                    self.v[3] | rhs.v[3],
                ],
            }
        }
    }

    /// Return mask where lane is true iff `e0 >= 0 && e1 >= 0 && e2 >= 0`.
    /// Exploits two's complement sign bits: `(e0 | e1 | e2) >= 0` iff all three are `>= 0`.
    #[inline(always)]
    pub fn all_nonneg3(e0: Self, e1: Self, e2: Self) -> Mask4 {
        let combined = e0.bitor(e1).bitor(e2);
        #[cfg(target_arch = "x86_64")]
        unsafe {
            // `combined >= 0` <=> `combined > -1`
            let neg_one = _mm_set1_epi32(-1);
            let m = _mm_cmpgt_epi32(combined.v, neg_one);
            Mask4 {
                v: _mm_castsi128_ps(m),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let zero = vdupq_n_s32(0);
            Mask4 {
                v: vcgeq_s32(combined.v, zero),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Mask4 {
                v: [
                    if combined.v[0] >= 0 { !0u32 } else { 0 },
                    if combined.v[1] >= 0 { !0u32 } else { 0 },
                    if combined.v[2] >= 0 { !0u32 } else { 0 },
                    if combined.v[3] >= 0 { !0u32 } else { 0 },
                ],
            }
        }
    }
}

impl F32x4 {
    #[inline(always)]
    pub fn splat(x: f32) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self { v: _mm_set1_ps(x) }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self { v: vdupq_n_f32(x) }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self { v: [x, x, x, x] }
        }
    }

    #[inline(always)]
    pub fn from_array(a: [f32; 4]) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_setr_ps(a[0], a[1], a[2], a[3]),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vld1q_f32(a.as_ptr()),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self { v: a }
        }
    }

    #[inline(always)]
    pub fn load_slice(s: &[f32; 4]) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_loadu_ps(s.as_ptr()),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vld1q_f32(s.as_ptr()),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self { v: *s }
        }
    }

    #[inline(always)]
    pub fn store_slice(self, dst: &mut [f32; 4]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_storeu_ps(dst.as_mut_ptr(), self.v);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            vst1q_f32(dst.as_mut_ptr(), self.v);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            *dst = self.v;
        }
    }

    #[inline(always)]
    pub fn to_array(self) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        self.store_slice(&mut out);
        out
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_add_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vaddq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    self.v[0] + rhs.v[0],
                    self.v[1] + rhs.v[1],
                    self.v[2] + rhs.v[2],
                    self.v[3] + rhs.v[3],
                ],
            }
        }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_sub_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vsubq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    self.v[0] - rhs.v[0],
                    self.v[1] - rhs.v[1],
                    self.v[2] - rhs.v[2],
                    self.v[3] - rhs.v[3],
                ],
            }
        }
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_mul_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vmulq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    self.v[0] * rhs.v[0],
                    self.v[1] * rhs.v[1],
                    self.v[2] * rhs.v[2],
                    self.v[3] * rhs.v[3],
                ],
            }
        }
    }

    #[inline(always)]
    pub fn min(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_min_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vminq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    if self.v[0] < rhs.v[0] { self.v[0] } else { rhs.v[0] },
                    if self.v[1] < rhs.v[1] { self.v[1] } else { rhs.v[1] },
                    if self.v[2] < rhs.v[2] { self.v[2] } else { rhs.v[2] },
                    if self.v[3] < rhs.v[3] { self.v[3] } else { rhs.v[3] },
                ],
            }
        }
    }

    #[inline(always)]
    pub fn max(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_max_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vmaxq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    if self.v[0] > rhs.v[0] { self.v[0] } else { rhs.v[0] },
                    if self.v[1] > rhs.v[1] { self.v[1] } else { rhs.v[1] },
                    if self.v[2] > rhs.v[2] { self.v[2] } else { rhs.v[2] },
                    if self.v[3] > rhs.v[3] { self.v[3] } else { rhs.v[3] },
                ],
            }
        }
    }

    #[inline(always)]
    pub fn horizontal_max(self) -> f32 {
        let a = self.to_array();
        let m0 = if a[0] > a[1] { a[0] } else { a[1] };
        let m1 = if a[2] > a[3] { a[2] } else { a[3] };
        if m0 > m1 { m0 } else { m1 }
    }

    #[inline(always)]
    pub fn cmplt(self, rhs: Self) -> Mask4 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Mask4 {
                v: _mm_cmplt_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Mask4 {
                v: vcltq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Mask4 {
                v: [
                    if self.v[0] < rhs.v[0] { !0u32 } else { 0 },
                    if self.v[1] < rhs.v[1] { !0u32 } else { 0 },
                    if self.v[2] < rhs.v[2] { !0u32 } else { 0 },
                    if self.v[3] < rhs.v[3] { !0u32 } else { 0 },
                ],
            }
        }
    }

    #[inline(always)]
    pub fn cmple(self, rhs: Self) -> Mask4 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Mask4 {
                v: _mm_cmple_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Mask4 {
                v: vcleq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Mask4 {
                v: [
                    if self.v[0] <= rhs.v[0] { !0u32 } else { 0 },
                    if self.v[1] <= rhs.v[1] { !0u32 } else { 0 },
                    if self.v[2] <= rhs.v[2] { !0u32 } else { 0 },
                    if self.v[3] <= rhs.v[3] { !0u32 } else { 0 },
                ],
            }
        }
    }
}

impl Mask4 {
    #[inline(always)]
    pub fn bitand(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self {
                v: _mm_and_ps(self.v, rhs.v),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self {
                v: vandq_u32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                v: [
                    self.v[0] & rhs.v[0],
                    self.v[1] & rhs.v[1],
                    self.v[2] & rhs.v[2],
                    self.v[3] & rhs.v[3],
                ],
            }
        }
    }

    /// Return a 4-bit integer mask (bit `i` is 1 iff lane `i` is true).
    #[inline(always)]
    pub fn movemask(self) -> u32 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_movemask_ps(self.v) as u32
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let mut arr = [0u32; 4];
            vst1q_u32(arr.as_mut_ptr(), self.v);
            ((arr[0] >> 31)
                | ((arr[1] >> 31) << 1)
                | ((arr[2] >> 31) << 2)
                | ((arr[3] >> 31) << 3))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            ((self.v[0] >> 31)
                | ((self.v[1] >> 31) << 1)
                | ((self.v[2] >> 31) << 2)
                | ((self.v[3] >> 31) << 3))
        }
    }

    #[inline(always)]
    pub fn select_f32(self, on_true: F32x4, on_false: F32x4) -> F32x4 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            F32x4 {
                v: _mm_or_ps(_mm_and_ps(self.v, on_true.v), _mm_andnot_ps(self.v, on_false.v)),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            F32x4 {
                v: vbslq_f32(self.v, on_true.v, on_false.v),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            F32x4 {
                v: [
                    if self.v[0] != 0 { on_true.v[0] } else { on_false.v[0] },
                    if self.v[1] != 0 { on_true.v[1] } else { on_false.v[1] },
                    if self.v[2] != 0 { on_true.v[2] } else { on_false.v[2] },
                    if self.v[3] != 0 { on_true.v[3] } else { on_false.v[3] },
                ],
            }
        }
    }

    /// Masked write of a single `vis_id: u32` into 4 lanes of `dst: &mut [u32; 4]`.
    #[inline(always)]
    pub fn store_u32_splat(self, vis_id: u32, dst: &mut [u32; 4]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let m = _mm_castps_si128(self.v);
            let old = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
            let val = _mm_set1_epi32(vis_id as i32);
            let res = _mm_or_si128(_mm_and_si128(m, val), _mm_andnot_si128(m, old));
            _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, res);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let old = vld1q_u32(dst.as_ptr());
            let val = vdupq_n_u32(vis_id);
            let res = vbslq_u32(self.v, val, old);
            vst1q_u32(dst.as_mut_ptr(), res);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            for i in 0..4 {
                if self.v[i] != 0 {
                    dst[i] = vis_id;
                }
            }
        }
    }
}
