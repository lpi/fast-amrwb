//! Kernels of the pitch search with the 16-bit dot product of SVE, for CPUs that
//! have it; each has a plain NEON version.
//!
//! `sdot` adds eight products of 16 bits to two sums of 64 bits, two of them per
//! cycle: `smull`, `smlal2` and `sadalp` in one, and half the multiplications. The
//! NEON registers are the low 128 bits of the SVE ones, and only those are looked
//! at, so the length of the vectors does not matter.

use super::kernels::{Block, Kernels as _, Sums4, GAMMA_POWERS, M};
use super::neon::{peak, st4_s32, st4_s64, QUIET};
use super::ops::sat16;
use super::pitch_mm::reversed;
use crate::dec::kernels::{EXC_PAST, L_SUBFR};
use crate::neon::*;
use crate::simd::{Neon, Scalar, Sve};
use crate::tables::INTER4_2;
use core::arch::aarch64::*;

/// `Kernels::dots`: one pass for all of them.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn dots_sve<const N: usize>(sve: Sve, x: [&[i16]; N], y: [&[i16]; N]) -> [i64; N] {
    let mut s = [vdupq_n_s64(0); N];
    for o in (0..x[0].len()).step_by(8) {
        for i in 0..N {
            s[i] = sve.sdot(s[i], ld8(at(x[i], o)), ld8(at(y[i], o)));
        }
    }
    s.map(|s| vaddvq_s64(s))
}

/// `Kernels::energy_scaled16`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn energy_scaled16_sve(sve: Sve, x: &Block, exp: i16) -> i64 {
    let (e, mut s) = (vdupq_n_s16(exp), [vdupq_n_s64(0); 2]);
    for x in x.chunks_exact(16) {
        for i in 0..2 {
            let v = vqrshlq_s16(ld8(at(x, 8 * i)), e);
            s[i] = sve.sdot(s[i], v, v);
        }
    }
    vaddvq_s64(vaddq_s64(s[0], s[1]))
}

/// `Kernels::updt_tar2`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn updt_tar2_sve(sve: Sve, x: &Block, y: [&Block; 2], gain: [i16; 2]) -> ([Block; 2], [i64; 2]) {
    debug_assert!(gain[0] >= 0 && gain[1] >= 0);
    // x - floor-wise y g / 2^14 with g = 2^14 k + f, k = 0 or 1: sqdmulh is floor(-y f / 2^14), and as
    // it has the sign of -y k (or is 0) what saturates on the way stays there
    let k = gain.map(|g| vdupq_n_s16(-(g >> 14)));
    let f = gain.map(|g| -2 * (g & 16383));
    let (mut r, mut s) = ([[0i16; L_SUBFR]; 2], [vdupq_n_s64(0); 2]);
    for o in (0..L_SUBFR).step_by(8) {
        let x = ld8(at(x, o));
        for i in 0..2 {
            let y = ld8(at(y[i], o));
            let v = vqaddq_s16(vqsubq_s16(x, vandq_s16(y, k[i])), vqdmulhq_n_s16(y, f[i]));
            s[i] = sve.sdot(s[i], v, v);
            st8(at_mut(&mut r[i], o), v);
        }
    }
    (r, s.map(|s| vaddvq_s64(s)))
}

/// `norm_corr_4` with the sums.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn norm_corr_4_sve(sve: Sve, f: &Block, to: &mut Block, xn: &Block, h: &Block, next: &[i16; 4], s: &mut Sums4) {
    let (mut xy, mut yy) = ([vdupq_n_s64(0); 4], [vdupq_n_s64(0); 4]);
    let mut e = [vdupq_n_s16(0); 4];
    let g = ld4(next);
    // two blocks a round: the second gets the last sample of the first from its register, which
    // spares the copies of a round for each block
    for o in (0..L_SUBFR).step_by(16) {
        let two = |x: &Block| [ld8(at(x, o)), ld8(at(x, o + 8))];
        let (x, h, mut v) = (two(xn), two(h), two(f));
        macro_rules! lag {
            ($i:literal) => {
                for k in 0..2 {
                    xy[$i] = sve.sdot(xy[$i], x[k], v[k]);
                    yy[$i] = sve.sdot(yy[$i], v[k], v[k]);
                }
                let a = vqaddq_s16(vqdmulhq_lane_s16::<$i>(h[0], g), vextq_s16::<7>(e[$i], v[0]));
                let b = vqaddq_s16(vqdmulhq_lane_s16::<$i>(h[1], g), vextq_s16::<7>(v[0], v[1]));
                e[$i] = v[1];
                v = [a, b];
            };
        }
        lag!(0);
        lag!(1);
        lag!(2);
        lag!(3);
        st8(at_mut(to, o), v[0]);
        st8(at_mut(to, o + 8), v[1]);
    }
    let xy = vcombine_s32(vmovn_s64(vpaddq_s64(xy[0], xy[1])), vmovn_s64(vpaddq_s64(xy[2], xy[3])));
    st4_s32(&mut s.0, vaddq_s32(vshlq_n_s32::<1>(xy), vdupq_n_s32(1)));
    st4_s64(&mut s.1, int64x2x2_t(vpaddq_s64(yy[0], yy[1]), vpaddq_s64(yy[2], yy[3])));
}

/// [v[0..4], w[0..4]] and [v[4..8], w[4..8]]. With the samples from o on in v and
/// those from o + 1 on in w, what the outputs o and o + 1 of a filter need for
/// four taps, and the same four samples on.
#[inline]
#[target_feature(enable = "neon")]
fn pair(v: int16x8_t, w: int16x8_t) -> [int16x8_t; 2] {
    let (v, w) = (vreinterpretq_s64_s16(v), vreinterpretq_s64_s16(w));
    [vreinterpretq_s16_s64(vzip1q_s64(v, w)), vreinterpretq_s16_s64(vzip2q_s64(v, w))]
}
/// c[4 i..4 i + 4] twice.
#[inline]
#[target_feature(enable = "neon")]
fn twice(c: &[i16], i: usize) -> int16x8_t {
    let c = ld4(at(c, 4 * i));
    vcombine_s16(c, c)
}
type Two = (int32x4_t, int32x4_t);
/// The low halves of eight sums.
#[inline]
#[target_feature(enable = "neon")]
fn low(s: &[int64x2_t]) -> Two {
    let v = |i: usize| vreinterpretq_s32_s64(s[i]);
    (vuzp1q_s32(v(0), v(1)), vuzp1q_s32(v(2), v(3)))
}

/// `Common::pred_lt4`, with three dot products of eight for two outputs as in
/// `weigh_speech_sve`, for the taps 0..16 and 16..32. A block of 16 never needs its own
/// output: the lag is 34 or more. If a difference of samples does not fit in 16 bits, all
/// of it is done once more without them.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn pred_lt4_sve(sve: Sve, exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
    // sums of two taps fit
    const {
        let mut i = 0;
        while i < 4 * 16 {
            let (t, k) = (&INTER4_2[i / 16], i % 8 + i % 16 / 8 * 16);
            assert!((t[k] as i32 + t[k + 8] as i32).abs() <= 32767 && t[k] != i16::MIN);
            i += 1;
        }
    }
    let t = &INTER4_2[phase & 3];
    let c: [int16x8_t; 4] = core::array::from_fn(|i| ld8(at(t, 8 * i)));
    let (ab, cd) = (vaddq_s16(c[0], c[1]), vaddq_s16(c[2], c[3]));
    let (a, c2) = (vnegq_s16(c[0]), vnegq_s16(c[2]));
    let mut most = vdupq_n_s16(0);
    let mut d = [0i16; L_SUBFR + 24];
    // d[i] = x[i + 8] - x[i]
    macro_rules! diff {
        ($n:literal, $from:expr) => {
            let x: &[i16; $n + 8] = at(exc, src + $from);
            let d: &mut [i16; $n] = at_mut(&mut d, $from);
            let mut u = ld8(at(x, 0));
            for i in (0..$n).step_by(8) {
                let v = ld8(at(x, i + 8));
                let w = vqsubq_s16(v, u);
                most = vmaxq_s16(most, vqabsq_s16(w));
                st8(at_mut(d, i), w);
                u = v;
            }
        };
    }
    // as many of them first as the lag allows: a load across stores just made waits
    diff!(40, 0);
    let mut made = 40;
    while made < L_SUBFR + 24 && src + made + 24 <= EXC_PAST {
        diff!(16, made);
        made += 16;
    }
    for j in (0..L_SUBFR).step_by(16) {
        if made < j + 40 {
            diff!(16, j + 24);
            made += 16;
        }
        let x: &[i16; 40] = at(exc, src + j);
        let e: &[i16; 40] = at(&d, j);
        let z = vdupq_n_s64(0);
        let mut lo: [_; 8] = core::array::from_fn(|p| sve.sdot(z, ld8(at(x, p + 8)), ab));
        // sum by sum, for chains that overlap
        macro_rules! add {
            ($s:ident $x:ident $o:literal $c:expr) => {
                for p in 0..8 {
                    $s[p] = sve.sdot($s[p], ld8(at($x, p + $o)), $c);
                }
            };
        }
        add!(lo x 24 cd);
        let mut hi = lo;
        add!(lo e 0 a);
        add!(hi e 8 c[1]);
        add!(lo e 16 c2);
        add!(hi e 24 c[3]);
        for (k, s) in [lo, hi].iter().enumerate() {
            let r = low(&[vpaddq_s64(s[0], s[1]), vpaddq_s64(s[2], s[3]), vpaddq_s64(s[4], s[5]), vpaddq_s64(s[6], s[7])]);
            st8(at_mut(exc, EXC_PAST + j + 8 * k), vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(r.0), r.1));
        }
    }
    if vmaxvq_s16(most) == i16::MAX {
        keep_branch();
        return pred_lt4_loud(sve, exc, src, phase);
    }
    let x: &[i16; 32] = at(exc, src + L_SUBFR);
    let [s] = dots_sve(sve, [&x[..]], [&t[..]]);
    exc[EXC_PAST + L_SUBFR] = sat16((s as i32).wrapping_add(0x2000) >> 14);
}
/// The same with four of four, for any samples.
#[inline(never)]
#[target_feature(enable = "neon")]
fn pred_lt4_loud(sve: Sve, exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
    let t = &INTER4_2[phase & 3];
    let c: [int16x8_t; 8] = core::array::from_fn(|i| twice(t, i));
    for j in (0..L_SUBFR).step_by(16) {
        let x: &[i16; 52] = at(exc, src + j);
        let w = |o: usize| pair(ld8(at(x, o)), ld8(at(x, o + 1)));
        let mut s = [vdupq_n_s64(0); 8];
        // the samples for the sums 2 i and 2 i + 1, moving on by four with the taps
        let ([w0, w2], [w1, w3]) = (w(0), w(2));
        let ([w4, w6], [w5, w7]) = (w(8), w(10));
        let mut v = [w0, w1, w2, w3, w4, w5, w6, w7];
        for q in 0..4 {
            let ([a, c0], [b, d]) = (w(16 + 8 * q), w(18 + 8 * q));
            for i in 0..8 {
                s[i] = sve.sdot(s[i], v[i], c[2 * q]);
            }
            let u = [v[2], v[3], v[4], v[5], v[6], v[7], a, b];
            for i in 0..8 {
                s[i] = sve.sdot(s[i], u[i], c[2 * q + 1]);
            }
            v = [u[2], u[3], u[4], u[5], u[6], u[7], c0, d];
        }
        for k in 0..2 {
            let r = low(&s[4 * k..][..4]);
            st8(at_mut(exc, EXC_PAST + j + 8 * k), vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(r.0), r.1));
        }
    }
    let x: &[i16; 32] = at(exc, src + L_SUBFR);
    let [s] = dots_sve(sve, [&x[..]], [&t[..]]);
    exc[EXC_PAST + L_SUBFR] = sat16((s as i32).wrapping_add(0x2000) >> 14);
}

/// `Kernels::weigh_speech`. With A the taps 16..=9 and B the taps 8..=1, U the eight
/// samples from m on and D(m) = U(m + 8) - U(m), the outputs m and m + 8 are
///   A U(m) + B U(m + 8)      = (A + B) U(m + 8) - A D(m)
///   A U(m + 8) + B U(m + 16) = (A + B) U(m + 8) + B D(m + 8)
/// and their own samples times a[0]: three dot products of eight for two outputs.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn weigh_speech_sve(k: Neon, sve: Sve, a: &[[i16; M + 1]; 4], x: &[i16; M + 4 * L_SUBFR], y: &mut [i16; 4 * L_SUBFR]) {
    const LEN: usize = M + 4 * L_SUBFR;
    let px = peak(x);
    let mut d = [0i16; LEN - 8];
    for (o, d) in d.chunks_exact_mut(8).enumerate() {
        st8(at_mut(d, 0), vsubq_s16(ld8(at(x, 8 * o + 8)), ld8(at(x, 8 * o))));
    }
    let (g0, g1) = (ld8(at(&GAMMA_POWERS, 0)), ld8(at(&GAMMA_POWERS, 8)));
    for (i, (a, y)) in a.iter().zip(y.chunks_exact_mut(L_SUBFR)).enumerate() {
        let x: &[i16; M + L_SUBFR] = at(x, L_SUBFR * i);
        let d: &[i16; M + L_SUBFR - 8] = at(&d, L_SUBFR * i);
        // the factor is positive: this saturates like the scalar product
        let (tb, ta) = (vqrdmulhq_s16(ld8(at(a, 1)), g0), vqrdmulhq_s16(ld8(at(a, 9)), g1));
        let abs = |v: int16x8_t| vreinterpretq_u16_s16(vabsq_s16(v));
        let l1 = vaddlvq_u16(abs(ta)) as i64 + vaddlvq_u16(abs(tb)) as i64 + a[0].unsigned_abs() as i64;
        let pair = vmaxvq_u16(vqaddq_u16(abs(ta), abs(tb)));
        if l1 * px >= QUIET || px >= 16384 || pair > 32767 {
            k.residu(&Scalar.weight_wsp(a), x, y);
            continue;
        }
        let (ta, tb) = (reversed(ta), reversed(tb));
        let (tab, less) = (vaddq_s16(ta, tb), vnegq_s16(ta));
        for (o, y) in (0..L_SUBFR).step_by(16).zip(y.chunks_exact_mut(16)) {
            let (mut lo, mut hi) = ([vdupq_n_s64(0); 8], [vdupq_n_s64(0); 8]);
            for p in 0..8 {
                let both = sve.sdot(vdupq_n_s64(0), ld8(at(x, o + p + 8)), tab);
                lo[p] = sve.sdot(both, ld8(at(d, o + p)), less);
                hi[p] = sve.sdot(both, ld8(at(d, o + p + 8)), tb);
            }
            for (y, (s, own)) in y.chunks_exact_mut(8).zip([(lo, ld8(at(x, o + M))), (hi, ld8(at(x, o + M + 8)))]) {
                let s = low(&[vpaddq_s64(s[0], s[1]), vpaddq_s64(s[2], s[3]), vpaddq_s64(s[4], s[5]), vpaddq_s64(s[6], s[7])]);
                let s = (vmlal_n_s16(s.0, vget_low_s16(own), a[0]), vmlal_high_n_s16(s.1, own, a[0]));
                st8(at_mut(y, 0), vqrshrn_high_n_s32::<11>(vqrshrn_n_s32::<11>(s.0), s.1));
            }
        }
    }
}
