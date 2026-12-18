//! Portable 4-wide SIMD primitives (`I32x4`, `F32x4`, `Mask4`) with zero external dependencies.
//!
//! Uses explicit `target_feature` gates: x86_64 SSE2, aarch64 NEON, and a consistent scalar
//! fallback on all other targets. Floating-point `min`/`max` follow identical IEEE comparison
//! semantics (`a < b ? a : b` / `a > b ? a : b`) across all architectures.

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use core::arch::x86_64::*;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use core::arch::aarch64::*;

/// 4-lane signed 32-bit integer vector used for exact fixed-point edge evaluation.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct I32x4 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    v: __m128i,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    v: int32x4_t,
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    v: [i32; 4],
}

/// 4-lane 32-bit float vector used for depth testing, RGSS-4 interpolation, and BVH4 slabs.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct F32x4 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    v: __m128,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    v: float32x4_t,
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    v: [f32; 4],
}

/// 4-lane bitmask (`0xFFFF_FFFF` for true lanes, `0` for false lanes).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Mask4 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    v: __m128,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    v: uint32x4_t,
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    v: [u32; 4],
}

impl I32x4 {
    #[inline(always)]
    pub fn splat(x: i32) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_set1_epi32(x),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self { v: vdupq_n_s32(x) }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self { v: [x, x, x, x] }
        }
    }

    #[inline(always)]
    pub fn from_array(a: [i32; 4]) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_setr_epi32(a[0], a[1], a[2], a[3]),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vld1q_s32(a.as_ptr()),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self { v: a }
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_add_epi32(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vaddq_s32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_or_si128(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vorrq_s32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            let neg_one = _mm_set1_epi32(-1);
            let m = _mm_cmpgt_epi32(combined.v, neg_one);
            Mask4 {
                v: _mm_castsi128_ps(m),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            let zero = vdupq_n_s32(0);
            Mask4 {
                v: vcgeq_s32(combined.v, zero),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self { v: _mm_set1_ps(x) }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self { v: vdupq_n_f32(x) }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self { v: [x, x, x, x] }
        }
    }

    #[inline(always)]
    pub fn from_array(a: [f32; 4]) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_setr_ps(a[0], a[1], a[2], a[3]),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vld1q_f32(a.as_ptr()),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self { v: a }
        }
    }

    #[inline(always)]
    pub fn load_slice(s: &[f32; 4]) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_loadu_ps(s.as_ptr()),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vld1q_f32(s.as_ptr()),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self { v: *s }
        }
    }

    #[inline(always)]
    pub fn store_slice(self, dst: &mut [f32; 4]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            _mm_storeu_ps(dst.as_mut_ptr(), self.v);
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            vst1q_f32(dst.as_mut_ptr(), self.v);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_add_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vaddq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_sub_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vsubq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_mul_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vmulq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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

    /// Lane-wise `if self < rhs { self } else { rhs }` (identical NaN/signed-zero semantics on SSE2, NEON, scalar).
    #[inline(always)]
    pub fn min(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_min_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            let lt = vcltq_f32(self.v, rhs.v);
            Self {
                v: vbslq_f32(lt, self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self {
                v: [
                    if self.v[0] < rhs.v[0] {
                        self.v[0]
                    } else {
                        rhs.v[0]
                    },
                    if self.v[1] < rhs.v[1] {
                        self.v[1]
                    } else {
                        rhs.v[1]
                    },
                    if self.v[2] < rhs.v[2] {
                        self.v[2]
                    } else {
                        rhs.v[2]
                    },
                    if self.v[3] < rhs.v[3] {
                        self.v[3]
                    } else {
                        rhs.v[3]
                    },
                ],
            }
        }
    }

    /// Lane-wise `if self > rhs { self } else { rhs }` (identical NaN/signed-zero semantics on SSE2, NEON, scalar).
    #[inline(always)]
    pub fn max(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_max_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            let gt = vcgtq_f32(self.v, rhs.v);
            Self {
                v: vbslq_f32(gt, self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self {
                v: [
                    if self.v[0] > rhs.v[0] {
                        self.v[0]
                    } else {
                        rhs.v[0]
                    },
                    if self.v[1] > rhs.v[1] {
                        self.v[1]
                    } else {
                        rhs.v[1]
                    },
                    if self.v[2] > rhs.v[2] {
                        self.v[2]
                    } else {
                        rhs.v[2]
                    },
                    if self.v[3] > rhs.v[3] {
                        self.v[3]
                    } else {
                        rhs.v[3]
                    },
                ],
            }
        }
    }

    #[inline(always)]
    pub fn horizontal_max(self) -> f32 {
        let a = self.to_array();
        let m0 = if a[0] > a[1] { a[0] } else { a[1] };
        let m1 = if a[2] > a[3] { a[2] } else { a[3] };
        if m0 > m1 {
            m0
        } else {
            m1
        }
    }

    #[inline(always)]
    pub fn cmplt(self, rhs: Self) -> Mask4 {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Mask4 {
                v: _mm_cmplt_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Mask4 {
                v: vcltq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Mask4 {
                v: _mm_cmple_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Mask4 {
                v: vcleq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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

    #[inline(always)]
    pub fn cmpeq(self, rhs: Self) -> Mask4 {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Mask4 {
                v: _mm_cmpeq_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Mask4 {
                v: vceqq_f32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Mask4 {
                v: [
                    if self.v[0] == rhs.v[0] { !0u32 } else { 0 },
                    if self.v[1] == rhs.v[1] { !0u32 } else { 0 },
                    if self.v[2] == rhs.v[2] { !0u32 } else { 0 },
                    if self.v[3] == rhs.v[3] { !0u32 } else { 0 },
                ],
            }
        }
    }

    /// Deterministic depth + triangle-rank tie-break test:
    /// `new_z < old_z || (new_z == old_z && new_vis < old_vis)` (unsigned `u32` comparison).
    #[inline(always)]
    pub fn depth_wins_u32(new_z: Self, old_z: Self, new_vis: u32, old_vis: &[u32; 4]) -> Mask4 {
        let lt_z = new_z.cmplt(old_z);
        let eq_z = new_z.cmpeq(old_z);
        if eq_z.movemask() == 0 {
            return lt_z;
        }
        let lt_vis = u32_splat_lt_slice(new_vis, old_vis);
        lt_z.bitor(eq_z.bitand(lt_vis))
    }
}

/// Unsigned 4-lane comparison `splat(a) < b` (`u32`).
#[inline(always)]
pub fn u32_splat_lt_slice(a: u32, b: &[u32; 4]) -> Mask4 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        // Unsigned compare via XOR with 0x8000_0000 -> signed compare `b_s > a_s`.
        let bias = _mm_set1_epi32(i32::MIN);
        let va = _mm_xor_si128(_mm_set1_epi32(a as i32), bias);
        let vb = _mm_xor_si128(_mm_loadu_si128(b.as_ptr() as *const __m128i), bias);
        Mask4 {
            v: _mm_castsi128_ps(_mm_cmpgt_epi32(vb, va)),
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        let va = vdupq_n_u32(a);
        let vb = vld1q_u32(b.as_ptr());
        Mask4 {
            v: vcltq_u32(va, vb),
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        Mask4 {
            v: [
                if a < b[0] { !0u32 } else { 0 },
                if a < b[1] { !0u32 } else { 0 },
                if a < b[2] { !0u32 } else { 0 },
                if a < b[3] { !0u32 } else { 0 },
            ],
        }
    }
}

impl Mask4 {
    #[inline(always)]
    pub fn bitand(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_and_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vandq_u32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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

    #[inline(always)]
    pub fn bitor(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            Self {
                v: _mm_or_ps(self.v, rhs.v),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            Self {
                v: vorrq_u32(self.v, rhs.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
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

    /// Return a 4-bit integer mask (bit `i` is 1 iff lane `i` is true).
    #[inline(always)]
    pub fn movemask(self) -> u32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            _mm_movemask_ps(self.v) as u32
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            let mut arr = [0u32; 4];
            vst1q_u32(arr.as_mut_ptr(), self.v);
            (arr[0] >> 31) | ((arr[1] >> 31) << 1) | ((arr[2] >> 31) << 2) | ((arr[3] >> 31) << 3)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            (self.v[0] >> 31)
                | ((self.v[1] >> 31) << 1)
                | ((self.v[2] >> 31) << 2)
                | ((self.v[3] >> 31) << 3)
        }
    }

    #[inline(always)]
    pub fn select_f32(self, on_true: F32x4, on_false: F32x4) -> F32x4 {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            F32x4 {
                v: _mm_or_ps(
                    _mm_and_ps(self.v, on_true.v),
                    _mm_andnot_ps(self.v, on_false.v),
                ),
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            F32x4 {
                v: vbslq_f32(self.v, on_true.v, on_false.v),
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            F32x4 {
                v: [
                    if self.v[0] != 0 {
                        on_true.v[0]
                    } else {
                        on_false.v[0]
                    },
                    if self.v[1] != 0 {
                        on_true.v[1]
                    } else {
                        on_false.v[1]
                    },
                    if self.v[2] != 0 {
                        on_true.v[2]
                    } else {
                        on_false.v[2]
                    },
                    if self.v[3] != 0 {
                        on_true.v[3]
                    } else {
                        on_false.v[3]
                    },
                ],
            }
        }
    }

    /// Masked write of a single `vis_id: u32` into 4 lanes of `dst: &mut [u32; 4]`.
    #[inline(always)]
    pub fn store_u32_splat(self, vis_id: u32, dst: &mut [u32; 4]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        unsafe {
            let m = _mm_castps_si128(self.v);
            let old = _mm_loadu_si128(dst.as_ptr() as *const __m128i);
            let val = _mm_set1_epi32(vis_id as i32);
            let res = _mm_or_si128(_mm_and_si128(m, val), _mm_andnot_si128(m, old));
            _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, res);
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            let old = vld1q_u32(dst.as_ptr());
            let val = vdupq_n_u32(vis_id);
            let res = vbslq_u32(self.v, val, old);
            vst1q_u32(dst.as_mut_ptr(), res);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            for i in 0..4 {
                if self.v[i] != 0 {
                    dst[i] = vis_id;
                }
            }
        }
    }
}
