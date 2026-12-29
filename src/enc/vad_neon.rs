//! The loops of the voice activity detection over its bands, in NEON.

use super::vad::{BANDS, NOISE_MAX, NOISE_MIN, SCALE, STAT_THR_LEVEL};
use crate::neon::*;
use core::arch::aarch64::*;

/// The bands 0 to 7 and 8 to 11, the lower half of the second.
#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[i16; BANDS]) -> [int16x8_t; 2] {
    [ld8(at(x, 0)), vcombine_s16(ld4(x.last_chunk().unwrap()), vdup_n_s16(0))]
}
#[inline]
#[target_feature(enable = "neon")]
fn store(x: &mut [i16; BANDS], v: [int16x8_t; 2]) {
    st8(at_mut(x, 0), v[0]);
    st4(x.last_chunk_mut().unwrap(), vget_low_s16(v[1]));
}
/// a * 2^15 / b for 0 <= a < 2^14 <= b, rounded down, but where the exact quotient
/// is just below a whole number n maybe n.
///
/// The callers do not see that. They have b = d * 2^e and shift the quotient right
/// by s >= 6 - e, or left: only an n that is a multiple of 2^s counts. n * b and
/// a * 2^15 then are multiples of 2^6, so the quotient is n or at least 2^6 / b, more
/// than 2^-9, below it, and floats below 2^15 are no further apart than that.
#[inline]
#[target_feature(enable = "neon")]
fn div(a: int16x4_t, b: int16x4_t) -> int32x4_t {
    let (a, b) = (vshll_n_s16::<15>(a), vmovl_s16(b));
    vcvtq_s32_f32(vdivq_f32(vcvtq_f32_s32(a), vcvtq_f32_s32(b)))
}
/// `div` of the twelve bands.
#[inline]
#[target_feature(enable = "neon")]
fn div12(a: [int16x8_t; 2], b: [int16x8_t; 2]) -> [int16x8_t; 2] {
    let low = div(vget_low_s16(a[0]), vget_low_s16(b[0]));
    let mid = div(vget_low_s16(vextq_s16::<4>(a[0], a[0])), vget_low_s16(vextq_s16::<4>(b[0], b[0])));
    let high = div(vget_low_s16(a[1]), vget_low_s16(b[1]));
    [vmovn_high_s32(vmovn_s32(low), mid), vcombine_s16(vmovn_s32(high), vdup_n_s16(0))]
}

/// `vad::snr`. A normalised noise level is 2^14 at least, half a level is less.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn snr(noise: &[i16; BANDS], level: &[i16; BANDS]) -> i32 {
    let (noise, level) = (load(noise), load(level));
    // the shift that normalises, and one more
    let up = noise.map(|b| vclzq_s16(b));
    let one = vdupq_n_s16(1);
    let b = [0, 1].map(|i| vshlq_s16(noise[i], vsubq_s16(up[i], one)));
    // where there is no band: 0 / 1
    let b = [b[0], vorrq_s16(b[1], vcombine_s16(vdup_n_s16(0), vdup_n_s16(1)))];
    let q = div12(level.map(|l| vshrq_n_s16::<1>(l)), b);
    let t = [0, 1].map(|i| vqshlq_s16(q[i], vsubq_s16(up[i], vdupq_n_s16(7))));
    let s = vpaddlq_u32(vreinterpretq_u32_s32(vmull_s16(vget_low_s16(t[0]), vget_low_s16(t[0]))));
    let s = vpadalq_u32(s, vreinterpretq_u32_s32(vmull_high_s16(t[0], t[0])));
    let s = vpadalq_u32(s, vreinterpretq_u32_s32(vmull_s16(vget_low_s16(t[1]), vget_low_s16(t[1]))));
    (2 * vaddvq_u64(s)).min(i32::MAX as u64) as i32
}
/// `vad::change`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn change(level: &[i16; BANDS], ave: &[i16; BANDS]) -> i16 {
    let (level, ave, least) = (load(level), load(ave), vdupq_n_s16(STAT_THR_LEVEL));
    let num = [0, 1].map(|i| vmaxq_s16(vmaxq_s16(level[i], ave[i]), least));
    let denom = [0, 1].map(|i| vmaxq_s16(vminq_s16(level[i], ave[i]), least));
    let up = denom.map(|d| vsubq_s16(vclzq_s16(d), vdupq_n_s16(1)));
    let q = div12(num.map(|n| vshrq_n_s16::<1>(n)), [0, 1].map(|i| vshlq_s16(denom[i], up[i])));
    let t = [0, 1].map(|i| vshlq_s16(q[i], vsubq_s16(up[i], vdupq_n_s16(8))));
    (vaddlvq_s16(t[0]) + vaddlv_s16(vget_low_s16(t[1]))).min(i16::MAX as i32) as i16
}
/// `vad::approach`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn approach(ave: &mut [i16; BANDS], level: &[i16; BANDS], alpha: i16) {
    let (a, l) = (load(ave), load(level));
    store(ave, [0, 1].map(|i| vqaddq_s16(a[i], vqrdmulhq_n_s16(vqsubq_s16(l[i], a[i]), alpha))));
}
/// `vad::follow`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn follow(noise: &mut [i16; BANDS], old: &[i16; BANDS], up: i16, down: i16, step: i16) {
    let (b, old) = (load(noise), load(old));
    store(
        noise,
        [0, 1].map(|i| {
            let t = vsubq_s16(old[i], b[i]);
            let less = vcltzq_s16(t);
            let pick = |a, b| vbslq_s16(less, vdupq_n_s16(a), vdupq_n_s16(b));
            let v = vqaddq_s16(pick(-2, step), vqaddq_s16(b[i], vqrdmulhq_s16(pick(down, up), t)));
            vbslq_s16(less, vmaxq_s16(v, vdupq_n_s16(NOISE_MIN)), vminq_s16(v, vdupq_n_s16(NOISE_MAX)))
        }),
    );
}

/// `vad::level` of all bands from the sums of |x| that the filter bank has in its
/// lanes, over the first quarter of the frame and over all of it.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn levels(mut first: [uint32x4_t; 7], mut all: [uint32x4_t; 7], sub_level: &mut [i16; BANDS]) -> [i16; BANDS] {
    // the highest band has all four lanes
    let top = vpaddq_u32(first[0], all[0]);
    let top = vpaddq_u32(top, top);
    (first[0], all[0]) = (vdupq_laneq_u32::<0>(top), vdupq_laneq_u32::<1>(top));
    /// Which two vectors and which of their eight lanes.
    const WHERE: [([usize; 2], [u8; 4]); 3] = [([5, 6], [0, 4, 5, 1]), ([4, 3], [0, 4, 6, 2]), ([1, 2], [2, 3, 7, 0])];
    static LANES: [[u8; 16]; 3] = {
        let mut t = [[0; 16]; 3];
        let mut i = 0;
        while i < 48 {
            t[i / 16][i % 16] = 4 * WHERE[i / 16].1[i % 16 / 4] + (i % 4) as u8;
            i += 1;
        }
        t
    };
    static SCALES: [[i32; 4]; 3] = {
        let mut t = [[0; 4]; 3];
        let mut b = 0;
        while b < BANDS {
            t[b / 4][b % 4] = SCALE[b] as i32;
            b += 1;
        }
        t
    };
    let mut out = [0; BANDS];
    for g in 0..3 {
        let [a, b] = WHERE[g].0;
        // SAFETY: 16 readable octets and four i32.
        let (lanes, scale) = unsafe { (vld1q_u8(LANES[g].as_ptr()), vld1q_s32(SCALES[g].as_ptr())) };
        let pick = |s: &[uint32x4_t; 7]| {
            let mut v = vqtbl2q_u8(uint8x16x2_t(vreinterpretq_u8_u32(s[a]), vreinterpretq_u8_u32(s[b])), lanes);
            if g == 2 {
                v = vreinterpretq_u8_u32(vcopyq_laneq_u32::<3, 0>(vreinterpretq_u32_u8(v), s[0]));
            }
            vshlq_n_s32::<1>(vreinterpretq_s32_u8(v))
        };
        let (first, all) = (pick(&first), pick(&all));
        let rest = vsubq_s32(all, first);
        let sub: &mut [i16; 4] = sub_level[4 * g..][..4].first_chunk_mut().unwrap();
        let last = vqshlq_s32(vmovl_s16(ld4(sub)), vsubq_s32(vdupq_n_s32(16), scale));
        let l = vaddq_s32(vqaddq_s32(rest, last), first);
        st4(sub, vshrn_n_s32::<16>(vqshlq_s32(rest, scale)));
        st4(out[4 * g..][..4].first_chunk_mut().unwrap(), vshrn_n_s32::<16>(vqshlq_s32(l, scale)));
    }
    out
}
