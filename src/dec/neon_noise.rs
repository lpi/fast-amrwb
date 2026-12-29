//! The noise of the high band and what its gains are made of, a frame at a time.

use super::kernels::*;
use super::ops::MAX_32;
use crate::neon::*;
use crate::simd::Sve;
use core::arch::aarch64::*;

/// Vectors of noise made at a time, each from itself: as many as fit twice into a
/// subframe, so that none waits for the last one.
const N: usize = L_SUBFR16K / 16;

/// The noise generator goes from s to a * s + c in 1 to 8N steps.
static STEPS: [[[i16; 8]; N]; 2] = {
    let mut t = [[[0; 8]; N]; 2];
    let (mut a, mut c, mut i) = (1u16, 0u16, 0);
    while i < 8 * N {
        a = a.wrapping_mul(31821);
        c = c.wrapping_mul(31821).wrapping_add(13849);
        (t[0][i / 8][i % 8], t[1][i / 8][i % 8]) = (a as i16, c as i16);
        i += 1;
    }
    t
};

/// Energies of `$x` to `$s`, modulo 2^32.
macro_rules! squares {
    ($s:expr, $x:expr) => {
        $s[0] = vmlal_s16($s[0], vget_low_s16($x), vget_low_s16($x));
        $s[1] = vmlal_high_s16($s[1], $x, $x);
    };
}

/// `Kernels::high_noise`.
#[inline]
#[target_feature(enable = "neon")]
pub fn high_noise(exc: &[[i16; L_SUBFR]; 4], hf: &mut [[i16; L_SUBFR16K]; 4], seed: &mut i16) -> [[i32; 2]; 4] {
    let zero = vdupq_n_s32(0);
    let (a, c) = (STEPS[0][N - 1][7], vdupq_n_s16(STEPS[1][N - 1][7]));
    let mut w: [int16x8_t; N] = core::array::from_fn(|i| vmlaq_n_s16(ld8(&STEPS[1][i]), ld8(&STEPS[0][i]), *seed));
    let mut e = [[0; 2]; 4];
    let mut last = *seed;
    for ((hf, exc), e) in hf.iter_mut().zip(exc).zip(&mut e) {
        // 80 squares of 2^24 at most, and 64
        let (mut s, mut t) = ([[zero; 2]; 2], [[zero; 2]; 2]);
        for (n, hf) in hf.chunks_exact_mut(8 * N).enumerate() {
            last = vgetq_lane_s16::<7>(w[N - 1]);
            for (i, w) in w.iter_mut().enumerate() {
                let v = vshrq_n_s16::<3>(*w);
                st8(at_mut(hf, 8 * i), v);
                squares!(s[(n + i) % 2], v);
                *w = vmlaq_n_s16(c, *w, a);
            }
        }
        for (i, x) in exc.chunks_exact(8).enumerate() {
            let v = vrshrq_n_s16::<3>(ld8(at(x, 0)));
            squares!(t[i % 2], v);
        }
        let sum = |s: [[int32x4_t; 2]; 2]| vaddq_s32(vaddq_s32(s[0][0], s[0][1]), vaddq_s32(s[1][0], s[1][1]));
        let p = vpaddq_s32(sum(s), sum(t));
        let p = vget_low_s32(vpaddq_s32(p, p));
        *e = [vget_lane_s32::<0>(p), vget_lane_s32::<1>(p)];
    }
    *seed = last;
    e
}

/// `Kernels::tilts`.
#[inline]
#[target_feature(enable = "neon")]
pub fn tilts(x: &[[i16; L_SUBFR]; 4]) -> [[i32; 2]; 4] {
    let zero = vdupq_n_s32(0);
    x.each_ref().map(|x| {
        // twice the energy: a sum that gets to the limit stays there, and then so
        // does the sum of the sums
        let (mut e, mut l) = ([[zero; 2]; 2], [[zero; 2]; 2]);
        for i in 0..L_SUBFR / 8 {
            let v = ld8(at(x, 8 * i));
            let next = if i < 7 { ld8(at(x, 8 * i + 1)) } else { vextq_s16::<1>(v, vdupq_n_s16(0)) };
            let (e, l) = (&mut e[i % 2], &mut l[i % 2]);
            e[0] = vqdmlal_s16(e[0], vget_low_s16(v), vget_low_s16(v));
            e[1] = vqdmlal_high_s16(e[1], v, v);
            l[0] = vmlal_s16(l[0], vget_low_s16(v), vget_low_s16(next));
            l[1] = vmlal_high_s16(l[1], v, next);
        }
        let e = vqaddq_s32(vqaddq_s32(e[0][0], e[0][1]), vqaddq_s32(e[1][0], e[1][1]));
        let l = vaddq_s32(vaddq_s32(l[0][0], l[0][1]), vaddq_s32(l[1][0], l[1][1]));
        [(vaddlvq_s32(e) + 1).min(MAX_32 as i64) as i32, vaddvq_s32(l).wrapping_mul(2).wrapping_add(1)]
    })
}

/// The same with SVE's dot product, which has room for the energy: only its limit is to be kept.
#[inline]
#[target_feature(enable = "neon")]
pub fn tilts_sve(k: Sve, x: &[[i16; L_SUBFR]; 4]) -> [[i32; 2]; 4] {
    x.each_ref().map(|x| {
        let (mut e, mut l) = ([vdupq_n_s64(0); 2], [vdupq_n_s64(0); 2]);
        for i in 0..L_SUBFR / 8 {
            let v = ld8(at(x, 8 * i));
            let next = if i < 7 { ld8(at(x, 8 * i + 1)) } else { vextq_s16::<1>(v, vdupq_n_s16(0)) };
            e[i % 2] = k.sdot(e[i % 2], v, v);
            l[i % 2] = k.sdot(l[i % 2], v, next);
        }
        let s = vpaddq_s64(vaddq_s64(e[0], e[1]), vaddq_s64(l[0], l[1]));
        let [e, l] = [vgetq_lane_s64::<0>(s), vgetq_lane_s64::<1>(s)];
        [(2 * e + 1).min(MAX_32 as i64) as i32, (2 * l + 1) as i32]
    })
}

/// `neon_exc::energy_eighth` with SVE's dot product.
#[inline]
#[target_feature(enable = "neon")]
pub fn energy_eighth_sve(k: Sve, x: &[i16; L_SUBFR]) -> i32 {
    let mut s = [vdupq_n_s64(0); 2];
    for (i, x) in x.chunks_exact(8).enumerate() {
        let v = vrshrq_n_s16::<3>(ld8(at(x, 0)));
        s[i % 2] = k.sdot(s[i % 2], v, v);
    }
    vaddvq_s64(vaddq_s64(s[0], s[1])) as i32
}

/// `Kernels::high_gains`.
#[inline]
#[target_feature(enable = "neon")]
pub fn high_gains(hf: &mut [[i16; L_SUBFR16K]; 4], g: &[[i16; 2]; 4], double: [bool; 4]) {
    for ((hf, g), double) in hf.iter_mut().zip(g).zip(double) {
        let shift = vdupq_n_s16(double as i16);
        for x in hf.chunks_exact_mut(8) {
            let x = at_mut(x, 0);
            let v = vqdmulhq_n_s16(vqdmulhq_n_s16(ld8(x), g[0]), g[1]);
            st8(x, vqshlq_s16(v, shift));
        }
    }
}
