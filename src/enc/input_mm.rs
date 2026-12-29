//! The decimator from 16 to 12.8 kHz with the 8-bit matrix products of FEAT_I8MM,
//! for CPUs that have them but no SVE: next to input_sve.rs it gains nothing.
//!
//! Output 4 i + f, of phase f, has taps for the samples t = f + 1 to f + 30 of
//! those from 5 i on, and none where t is a multiple of five, but for t = 15 of
//! phase 0. So for all phases the samples come in the same groups of four that
//! follow one another, 5 j + 1 to 5 j + 4: seven of them, two in a row of a matrix.
//!
//! A sample is 256 h + l with l unsigned, a tap the same with l signed. One product
//! is that of two phases and of the samples of i and i + 1.

use super::mm::{smmla, usmmla};
use crate::neon::*;
use crate::tables::FIR_DOWN1;
use core::arch::aarch64::*;

/// What a block of 32 outputs reads: the 70 samples from 5 i on, and what the loads
/// have with them.
pub(super) type Window = [i16; 80];

/// The octets of the taps [phases 0 and 1, 2 and 3][groups 2 k and 2 k + 1][upper, lower].
static TAPS: [[[[i8; 16]; 2]; 4]; 2] = {
    let mut c = [[[[0; 16]; 2]; 4]; 2];
    let mut f = 0;
    while f < 4 {
        let mut i = 0;
        while i < 30 {
            let (t, v) = (f + 1 + i, FIR_DOWN1[f][i]);
            if t % 5 != 0 {
                let (n, l) = (t / 5 * 4 + t % 5 - 1, v as i8);
                let h = (v - l as i16) >> 8;
                assert!(h as i8 as i16 == h);
                // the last group has small ones
                assert!(n < 24 || h == 0);
                c[f / 2][n / 8][0][f % 2 * 8 + n % 8] = h as i8;
                c[f / 2][n / 8][1][f % 2 * 8 + n % 8] = l;
            } else {
                assert!(v == 0 || (f == 0 && t == 15));
            }
            i += 1;
        }
        f += 1;
    }
    c
};

/// Upper and lower octets of the groups j, j + 1 and j + 1, j + 2.
type Rows = (int8x16_t, uint8x16_t);
#[inline]
#[target_feature(enable = "neon")]
fn rows(x: &Window, j: usize) -> Rows {
    static H: [u8; 16] = octets(1);
    static L: [u8; 16] = octets(0);
    const fn octets(high: u8) -> [u8; 16] {
        let mut t = [0; 16];
        let mut i = 0;
        while i < 16 {
            // which of the three groups, and where in it
            let (group, k) = (i / 8 + i % 8 / 4, i % 4);
            t[i] = 2 * (5 * group + k) as u8 + high;
            i += 1;
        }
        t
    }
    let v = uint8x16x2_t(vreinterpretq_u8_s16(ld8(at(x, 5 * j + 1))), vreinterpretq_u8_s16(ld8(at(x, 5 * j + 9))));
    // SAFETY: 16 readable octets each.
    let (h, l) = unsafe { (vld1q_u8(H.as_ptr()), vld1q_u8(L.as_ptr())) };
    (vreinterpretq_s8_u8(vqtbl2q_u8(v, h)), vqtbl2q_u8(v, l))
}
/// The rows from the groups j, j + 2, j + 4 and j + 6 on.
pub(super) type Groups = [Rows; 4];
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn before(x: &Window) -> Groups {
    let zero = vdupq_n_s8(0);
    [(zero, vreinterpretq_u8_s8(zero)), rows(x, 0), rows(x, 2), rows(x, 4)]
}
/// Those from j on, from those from j - 2 on.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn next(x: &Window, v: &Groups, j: usize) -> Groups {
    [v[1], v[2], v[3], rows(x, j + 6)]
}
#[inline]
#[target_feature(enable = "neon")]
fn octets(x: &[i8; 16]) -> int8x16_t {
    // SAFETY: 16 readable octets.
    unsafe { vld1q_s8(x.as_ptr()) }
}
/// The outputs of the phases 2 `P` and 2 `P` + 1 for i = j, then for j + 1, before rounding;
/// `v`: the rows from j on. No sum leaves 32 bits: the taps of a phase add up to less than 2^15.
///
/// # Safety
/// For a CPU with NEON and FEAT_I8MM. Not declared so, as then it could not always be inlined.
#[inline(always)]
pub(super) unsafe fn four<const P: usize>(x: &Window, v: &Groups, j: usize) -> int32x4_t {
    // SAFETY: as above; the loads are of one i16 each.
    unsafe {
        let c: &[[int8x16_t; 2]; 4] = &TAPS[P].each_ref().map(|c| c.each_ref().map(|c| octets(c)));
        // one sum: 256 * (256 * h h + h l + l h) + l l
        let mut s = smmla(vdupq_n_s32(0), v[0].0, c[0][0]);
        s = smmla(smmla(s, v[1].0, c[1][0]), v[2].0, c[2][0]);
        s = vshlq_n_s32::<8>(s);
        for k in 0..3 {
            s = usmmla(smmla(s, v[k].0, c[k][1]), v[k].1, c[k][0]);
        }
        s = vshlq_n_s32::<8>(smmla(s, v[3].0, c[3][1]));
        for k in 0..4 {
            s = usmmla(s, v[k].1, c[k][1]);
        }
        if P == 0 {
            let mid = vld1_lane_s16::<2>(&x[5 * j + 20], vld1_lane_s16::<0>(&x[5 * j + 15], vdup_n_s16(0)));
            s = vmlal_n_s16(s, mid, FIR_DOWN1[0][14]);
        }
        s
    }
}
/// `round(l << 2)` of the eight sums, in order.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn rounded(a: int32x4_t, b: int32x4_t) -> int16x8_t {
    let (a, b) = (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b));
    let (l, h) = (vreinterpretq_s32_s64(vzip1q_s64(a, b)), vreinterpretq_s32_s64(vzip2q_s64(a, b)));
    vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(l), h)
}
