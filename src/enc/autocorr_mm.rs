//! The sums of the autocorrelation with the 8-bit matrix product of FEAT_I8MM.

use super::lpc::L_WINDOW;
use super::mm;
use super::ops::norm32;
use super::pitch_mm::Octets;
use crate::dec::kernels::M;
use crate::neon::*;
use crate::simd::Sve;
use crate::tables::VO_WINDOW;
use core::arch::aarch64::*;

/// Zeros before and behind the octets of the signal, for blocks that are not there.
const PAD: usize = 2 * 8;
const LEN: usize = PAD + L_WINDOW + 4 * 8;

#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[i8; LEN], i: usize) -> int8x16_t {
    let x: &[i8; 16] = x[i..i + 16].first_chunk().unwrap();
    // SAFETY: 16 readable octets.
    unsafe { vld1q_s8(x.as_ptr()) }
}
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn smmla(s: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: this function wants FEAT_I8MM, too.
    unsafe { mm::smmla(s, a, b) }
}
/// The first halves, and the second ones of a with the first ones of b.
#[inline]
#[target_feature(enable = "neon")]
fn rows(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)))
}

/// The exponent of the sum of the squares of y, each over 2^7 and rounded down,
/// and of 2^20. From the sum of the squares S where that settles it: every
/// rounding takes less than 1. Past 2^31 all of them wrap, and below 2^32.
#[inline]
#[target_feature(enable = "neon")]
fn exponent(y: &[i16; L_WINDOW], squares: i64) -> i16 {
    let most = (16 << 16) + (squares >> 7) as i32 as i64;
    let (most, least) = (most as i32, (most - L_WINDOW as i64) as i32);
    if norm32(most) == norm32(least) {
        return norm32(most);
    }
    let mut sum = vdupq_n_s32(0);
    for y in y.chunks_exact(8) {
        let v = ld8(at(y, 0));
        sum = vsraq_n_s32::<7>(sum, vmull_s16(vget_low_s16(v), vget_low_s16(v)));
        sum = vsraq_n_s32::<7>(sum, vmull_high_s16(v, v));
    }
    norm32((16i32 << 16).wrapping_add(vaddvq_s32(sum)))
}

/// `lag_sums`. A sample is 256 * h + l with two signed octets, a product of two
/// samples four products of octets. In a matrix product with the blocks of eight
/// i and i + 2 on one side, and on the other 16 octets from r behind the start of
/// block i, all four sums are of use: those of the lags r, r + 8, 16 - r and 8 - r.
///
/// No sample is past `SPLIT_MAX`. With a shift each is 2^14 at most. Without one the
/// exponent is 8 or more, the sum it is from below 2^23, and that is 2^20 and the
/// squares over 2^7, each rounded down: they are below 2^30 - 2^27 + 384 * 2^7
/// together, a sample below 30653.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub(super) fn lag_sums_mm(sve: Option<Sve>, x: &[i16; L_WINDOW]) -> [i32; M + 1] {
    let mut y = [0i16; L_WINDOW];
    let mut s = [vdupq_n_s64(0); 2];
    for ((y, x), w) in y.chunks_exact_mut(16).zip(x.chunks_exact(16)).zip(VO_WINDOW.chunks_exact(16)) {
        for i in 0..2 {
            let v = vqrdmulhq_s16(ld8(at(x, 8 * i)), ld8(at(w, 8 * i)));
            st8(at_mut(y, 8 * i), v);
            s[i] = match sve {
                Some(sve) => sve.sdot(s[i], v, v),
                None => vpadalq_s32(vpadalq_s32(s[i], vmull_s16(vget_low_s16(v), vget_low_s16(v))), vmull_high_s16(v, v)),
            };
        }
    }
    let shift = 4 - (exponent(&y, vaddvq_s64(vaddq_s64(s[0], s[1]))) >> 1);
    let down = vdupq_n_s16(-shift.max(0));
    let mut z = Octets { hi: [0; LEN], lo: [0; LEN] };
    for (i, y) in y.chunks_exact(16).enumerate() {
        z.put(PAD + 16 * i, vrshlq_s16(ld8(at(y, 0)), down), vrshlq_s16(ld8(at(y, 8)), down));
    }
    let Octets { hi: h, lo: l } = &z;

    let zero = vdupq_n_s32(0);
    // for r = 1, 2, 3 the products h h, h l and l h, l l
    let mut odd = [[zero; 3]; 3];
    // the lags 4 and 12, 0 and 8: h h, l h, and h l, l l
    let (mut four, mut none) = ([zero; 2], [zero; 2]);
    let mut last = zero;
    // two blocks from i, i + 1 and i + 2 on, of h and of l, and the first of both
    let nil = vdupq_n_s8(0);
    let (mut h0, mut l0, mut b0) = (nil, nil, nil);
    let (mut h1, mut l1, mut b1) = (load(h, 8), load(l, 8), nil);
    let (mut h2, mut l2, mut b2);
    macro_rules! block {
        ($o:expr, $h0:ident $l0:ident $b0:ident, $h2:ident $l2:ident $b2:ident) => {{
            let o = $o;
            ($h2, $l2) = (load(h, o + 16), load(l, o + 16));
            $b2 = rows($h2, $l2);
            let (ah, al) = (rows($h0, $h2), rows($l0, $l2));
            for r in 1..4 {
                let (bh, bl) = (load(h, o + r), load(l, o + r));
                let s = &mut odd[r - 1];
                s[0] = smmla(s[0], ah, bh);
                s[1] = smmla(smmla(s[1], ah, bl), al, bh);
                s[2] = smmla(s[2], al, bl);
            }
            four = [smmla(four[0], $b0, load(h, o + 4)), smmla(four[1], $b0, load(l, o + 4))];
            none = [smmla(none[0], $b0, $h0), smmla(none[1], $b0, $l0)];
            last = smmla(last, $b0, $b2);
        }};
    }
    // the last of these 51 blocks is not there at all
    for o in (0..L_WINDOW + 24).step_by(24) {
        block!(o, h0 l0 b0, h2 l2 b2);
        block!(o + 8, h1 l1 b1, h0 l0 b0);
        block!(o + 16, h2 l2 b2, h1 l1 b1);
    }
    let mut r = [0; M + 1];
    let sum = |hh, hl, ll| vaddq_s32(vaddq_s32(vshlq_n_s32::<16>(hh), vshlq_n_s32::<8>(hl)), ll);
    let mut put = |v, lags: [usize; 4]| {
        r[lags[0]] = vgetq_lane_s32::<0>(v);
        r[lags[1]] = vgetq_lane_s32::<1>(v);
        r[lags[2]] = vgetq_lane_s32::<2>(v);
        r[lags[3]] = vgetq_lane_s32::<3>(v);
    };
    for (r, s) in (1..).zip(odd) {
        put(sum(s[0], s[1], s[2]), [r, 8 + r, 16 - r, 8 - r]);
    }
    // hh of two lags, lh of two; hl of two, ll of two
    let two = |[a, b]: [int32x4_t; 2]| {
        let (a, b) = (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b));
        let f = |v| vreinterpretq_s32_s64(v);
        (f(vzip1q_s64(a, a)), vaddq_s32(f(vzip2q_s64(a, a)), f(vzip1q_s64(b, b))), f(vzip2q_s64(b, b)))
    };
    let ((a, b, c), (d, e, f)) = (two(four), two(none));
    let low = |a: int32x4_t, b: int32x4_t| vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)));
    put(sum(low(a, d), low(b, e), low(c, f)), [4, 12, 0, 8]);
    let l: [i32; 4] = [vgetq_lane_s32::<0>(last), vgetq_lane_s32::<1>(last), vgetq_lane_s32::<2>(last), vgetq_lane_s32::<3>(last)];
    r[16] = (l[0] << 16).wrapping_add(l[1].wrapping_add(l[2]) << 8).wrapping_add(l[3]);
    r
}
