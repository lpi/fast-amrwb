//! NEON versions of the kernels in lags.rs.

use super::kernels::Sums4;
use super::lags::*;
use super::neon::{ld4_s32, ld4_s64};
use crate::neon::*;
use crate::simd::Neon;
use crate::tables::{INTER4_1, TABLE_ISQRT};
use core::arch::aarch64::*;

impl Lags for Neon {
    #[inline(always)]
    fn best_quarter(self, x: &Near, at: usize, first: i32, step: i32) -> i32 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { best_quarter(x, at, first, step) }
    }
}

/// Lanes for the quarters -3..=3 and one to spare, that a search looks at.
static LOOK: [[i32; 8]; 4] = [
    // from -3 by 1; from -2 by 2; from 0 by 1; from 0 by 2
    [-1, -1, -1, -1, -1, -1, -1, 0],
    [0, -1, 0, -1, 0, -1, 0, 0],
    [0, 0, 0, -1, -1, -1, -1, 0],
    [0, 0, 0, -1, 0, -1, 0, 0],
];
/// The octets of the samples from 4 before `Near::mid` on, in a table of `mid` and `ends`.
static WHERE: [u8; 48] = {
    let mut t = [0; 48];
    let mut i = 0;
    while i < 48 {
        t[i] = if i < 8 {
            32 + i
        } else if i < 40 {
            i - 8
        } else {
            i
        } as u8;
        i += 1;
    }
    t
};
/// 3 - i in the low bits: the first of equals is the largest.
static ORDER: [i32; 8] = [6, 5, 4, 3, 2, 1, 0, 0];

#[inline]
#[target_feature(enable = "neon")]
fn best_quarter(x: &Near, i0: usize, first: i32, step: i32) -> i32 {
    // from a table in registers: a load there would span two stores that have just been made
    let [a, b] = [0, 8].map(|i| vreinterpretq_u8_s16(ld8(at(&x.mid, i))));
    let row = uint8x16x3_t(a, b, vreinterpretq_u8_s16(vcombine_s16(ld4(&x.ends[0]), ld4(&x.ends[1]))));
    // the samples from i0 - 4 for -3..=-1, from i0 - 3 for 0..=3
    let [u, v] = [2 * i0, 2 * i0 + 2].map(|o| {
        let w: &[u8; 16] = WHERE[o..].first_chunk().unwrap();
        // SAFETY: 16 readable octets.
        vreinterpretq_s16_u8(vqtbl3q_u8(row, unsafe { vld1q_u8(w.as_ptr()) }))
    });
    let c = |frac: usize| ld8(&INTER4_1[3 - frac]);
    #[inline]
    #[target_feature(enable = "neon")]
    fn mul(x: int16x8_t, c: int16x8_t) -> int32x4_t {
        vmlal_high_s16(vmull_s16(vget_low_s16(x), vget_low_s16(c)), x, c)
    }
    let four = |a, b, c, d| vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
    let lo = four(mul(u, c(1)), mul(u, c(2)), mul(u, c(3)), mul(v, c(0)));
    let hi = four(mul(v, c(1)), mul(v, c(2)), mul(v, c(3)), vdupq_n_s32(0));
    // the value in the upper bits
    let key = |l: int32x4_t, k: usize| {
        let v = vmovl_s16(vqrshrn_n_s32::<16>(vqshlq_n_s32::<2>(l)));
        vorrq_s32(vshlq_n_s32::<3>(v), ld4_s32(ORDER[k..k + 4].first_chunk().unwrap()))
    };
    let look = &LOOK[2 * (first == 0) as usize + (step == 2) as usize];
    let none = vdupq_n_s32(i32::MIN);
    let pick = |v: int32x4_t, k: usize| vbslq_s32(vreinterpretq_u32_s32(ld4_s32(look[k..k + 4].first_chunk().unwrap())), v, none);
    3 - (vmaxvq_s32(vmaxq_s32(pick(key(lo, 0), 0), pick(key(hi, 4), 4))) & 7)
}

/// `TABLE_ISQRT` from 16 on and the steps to its next entries (none above 0), in octets: the low
/// ones of the entries, their high ones, and those of the steps.
static ROOT: [[u8; 64]; 4] = {
    let mut t = [[0; 64]; 4];
    let mut i = 0;
    while i < 48 {
        let (v, d) = (TABLE_ISQRT[i].to_le_bytes(), (TABLE_ISQRT[i + 1] - TABLE_ISQRT[i]).to_le_bytes());
        (t[0][i + 16], t[1][i + 16], t[2][i + 16], t[3][i + 16]) = (v[0], v[1], d[0], d[1]);
        i += 1;
    }
    t
};

/// `Kernels::normalised_corr` before it is rounded to the upper halves: up to 16 lags in one pass,
/// the roots of all of them looked up at once. The choice of the lag waits for the last step of
/// this, so there are as few as can be.
#[inline]
#[target_feature(enable = "neon")]
fn correlations<const N: usize>(s: &[Sums4; N], scale: i32) -> [int32x4_t; N] {
    const { assert!(N <= 4) };
    let (one, zero) = (vdupq_n_s32(1), vdupq_n_s32(0));
    let (mut f, mut corr, mut up) = ([zero; 4], [zero; 4], [zero; 4]);
    for (i, (l, yy)) in s.iter().enumerate() {
        debug_assert!(yy.iter().all(|yy| (0..1 << 30).contains(yy)));
        let (l, yy) = (ld4_s32(l), ld4_s64(yy));
        // 2 yy + 1
        let y = vsliq_n_s32::<1>(one, vuzp1q_s32(vreinterpretq_s32_s64(yy.0), vreinterpretq_s32_s64(yy.1)));
        // redundant sign bits: norm32 but for 0, which stays 0 whatever the shift
        let (e, n) = (vclsq_s32(l), vclsq_s32(y));
        corr[i] = vshlq_s32(l, e);
        // isqrt_norm(y << n, 30 - n), which halves for an odd n: 2^29 <= f < 2^31
        f[i] = vshlq_s32(y, vbicq_s32(n, one));
        // 30 - e, half of 29 - n off, and `scale`: a shift to the right loses the bits as in the scalar code
        up[i] = vsraq_n_s32::<1>(vsubq_s32(vdupq_n_s32(16 + scale), e), n);
    }
    let high = |x: &[int32x4_t; 4], j: usize| vuzp2q_s16(vreinterpretq_s16_s32(x[2 * j]), vreinterpretq_s16_s32(x[2 * j + 1]));
    // the six bits below the sign, from 16 on
    let i = vshrq_n_u8::<1>(vuzp2q_u8(vreinterpretq_u8_s16(high(&f, 0)), vreinterpretq_u8_s16(high(&f, 1))));
    let [t0, t1, d0, d1] = [0, 1, 2, 3].map(|p: usize| vqtbl4q_u8(ld64(&ROOT[p]), i));
    let (t, d) = ([vzip1q_u8(t0, t1), vzip2q_u8(t0, t1)], [vzip1q_u8(d0, d1), vzip2q_u8(d0, d1)]);
    let mut r = [zero; N];
    for (j, r) in r.chunks_mut(2).enumerate() {
        // and the 15 bits after those
        let a = [2 * j, 2 * j + 1].map(|i| vreinterpretq_s16_s32(vshrq_n_s32::<10>(f[i])));
        let a = vandq_s16(vuzp1q_s16(a[0], a[1]), vdupq_n_s16(0x7fff));
        let root = vaddq_s16(vreinterpretq_s16_u8(t[j]), vqdmulhq_s16(vreinterpretq_s16_u8(d[j]), a));
        let corr = high(&corr, j);
        r[0] = vqshlq_s32(vqdmull_s16(vget_low_s16(corr), vget_low_s16(root)), up[2 * j]);
        if let Some(r) = r.get_mut(1) {
            *r = vqshlq_s32(vqdmull_high_s16(corr, root), up[2 * j + 1]);
        }
    }
    r
}
/// `Kernels::normalised_corr`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn normalised_corr<const N: usize>(s: &[Sums4; N], scale: i32) -> [[i16; 4]; N] {
    correlations(s, scale).map(|v| {
        let mut r = [0; 4];
        st4(&mut r, vqrshrn_n_s32::<16>(v));
        r
    })
}
/// `Kernels::best_lag`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn best_lag(s: &[Sums4; 4], scale: i32) -> ([i16; 16], usize) {
    static LAG: [[i32; 4]; 4] = {
        let mut t = [[0; 4]; 4];
        let mut i = 0;
        while i < 16 {
            t[i / 4][i % 4] = (i as i32) << 16;
            i += 1;
        }
        t
    };
    // rounded, and in the lower half the number of the lag: the largest one has the last of equals
    let [a, b, c, d] = correlations(s, scale);
    let key = |v, i: usize| vsriq_n_s32::<16>(vqaddq_s32(v, vdupq_n_s32(0x8000)), ld4_s32(&LAG[i]));
    let [a, b, c, d] = [key(a, 0), key(b, 1), key(c, 2), key(d, 3)];
    let best = vmaxvq_s32(vmaxq_s32(vmaxq_s32(a, b), vmaxq_s32(c, d)));
    let high = |a, b| vuzp2q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
    let mut r = [0; 16];
    st8(at_mut(&mut r, 0), high(a, b));
    st8(at_mut(&mut r, 8), high(c, d));
    (r, best as usize & 15)
}
#[inline]
#[target_feature(enable = "neon")]
fn ld64(x: &[u8; 64]) -> uint8x16x4_t {
    // SAFETY: `x` points to 64 readable octets.
    unsafe { vld1q_u8_x4(x.as_ptr()) }
}
