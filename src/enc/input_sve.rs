//! The decimator from 16 to 12.8 kHz with the 16-bit dot product of SVE.
//!
//! Output 4 i + f, of phase f, has taps for the samples t = f + 1 to f + 30 of
//! those from 5 i on, and none where t is a multiple of five, but for t = 15 of
//! phase 0. So for all phases the samples come in the same groups of four that
//! follow one another, 5 j + 1 to 5 j + 4: what `sdot` takes.

use super::front_neon::Window;
use crate::neon::*;
use crate::simd::Sve;
use crate::tables::FIR_DOWN1;
use core::arch::aarch64::*;

/// Per phase the taps of the groups j = 0..7, and that of t = 15 in the last.
static TAPS: [[i16; 32]; 4] = {
    let mut c = [[0; 32]; 4];
    let mut f = 0;
    while f < 4 {
        let mut i = 0;
        while i < 30 {
            let t = f + 1 + i;
            if t % 5 != 0 {
                c[f][t / 5 * 4 + t % 5 - 1] = FIR_DOWN1[f][i];
            } else if t == 15 && f == 0 {
                c[f][28] = FIR_DOWN1[f][i];
            } else {
                assert!(FIR_DOWN1[f][i] == 0);
            }
            i += 1;
        }
        f += 1;
    }
    c
};
pub(super) type Taps = [[int16x8_t; 4]; 4];
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn taps() -> Taps {
    TAPS.each_ref().map(|c| [0, 8, 16, 24].map(|o| ld8(at(c, o))))
}

/// s[i] + the sum of a[4 i + k] * c[4 `G` + k] over k in 0..4.
#[inline]
#[target_feature(enable = "neon")]
fn sdot_group<const G: u32>(_: Sve, mut s: int64x2_t, a: int16x8_t, c: int16x8_t) -> int64x2_t {
    const { assert!(G < 2) };
    // `sdot zS.d, zA.h, zC.h[G]`, put together as `encoded` of sve.rs.
    // Not `pure`: see there.
    // SAFETY: an `Sve` value exists only on a CPU with SVE; registers only.
    unsafe {
        core::arch::asm!(
            ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31",
            ".set .Lamrwb_v\\n, \\n",
            ".endr",
            ".inst 0x44e00000 | {3} << 20 | .Lamrwb_{0:v} | .Lamrwb_{1:v} << 5 | .Lamrwb_{2:v} << 16",
            inout(vreg) s, in(vreg) a, in(vreg_low16) c, const G, options(nomem, nostack, preserves_flags)
        );
    }
    s
}

/// x[5 j + r..][..4] and x[5 (j + 4) + r..][..4].
#[inline]
#[target_feature(enable = "neon")]
fn group(x: &Window, j: usize, r: usize) -> int16x8_t {
    let o = 5 * j + r;
    vcombine_s16(ld4(at(x, o)), ld4(at(x, o + 20)))
}
/// The groups from j to j + 6, and those four further.
pub(super) type Groups = [int16x8_t; 7];
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn first(x: &Window) -> Groups {
    core::array::from_fn(|k| group(x, k, 1))
}
/// The first of a block, from the last of the block before: j = 8 there is 0 here.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn next_block(x: &Window, v: &Groups) -> Groups {
    let g = |k: usize| group(x, k, 1);
    [v[5], v[6], g(2), g(3), g(4), g(5), g(6)]
}
/// Those from j on, from those from j - 1 on.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn next(x: &Window, v: &Groups, j: usize) -> Groups {
    [v[1], v[2], v[3], v[4], v[5], v[6], group(x, j + 6, 1)]
}
/// The outputs 4 i..4 i + 4, before rounding, for i = j and j + 4; `v`: the groups
/// from j on. `between` runs after three of the phases and gives back what it got.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn four(sve: Sve, x: &Window, v: &Groups, j: usize, c: &Taps, mut between: impl FnMut(int16x8_t) -> int16x8_t) -> [int32x4_t; 2] {
    let mut s = [vdupq_n_s64(0); 4];
    macro_rules! dot {
        ($f:literal: $($k:literal $r:literal $g:literal),*) => { $( s[$f] = sdot_group::<$g>(sve, s[$f], v[$k], c[$f][$r]); )* };
    }
    dot!(0: 0 0 0, 1 0 1, 2 1 0, 3 1 1, 4 2 0, 5 2 1);
    s[0] = sdot_group::<1>(sve, s[0], group(x, j + 3, 0), c[0][3]);
    s[0] = vreinterpretq_s64_s16(between(vreinterpretq_s16_s64(s[0])));
    dot!(1: 0 0 0, 1 0 1, 2 1 0, 3 1 1, 4 2 0, 5 2 1, 6 3 0);
    s[1] = vreinterpretq_s64_s16(between(vreinterpretq_s16_s64(s[1])));
    dot!(2: 0 0 0, 1 0 1, 2 1 0, 3 1 1, 4 2 0, 5 2 1, 6 3 0);
    s[2] = vreinterpretq_s64_s16(between(vreinterpretq_s16_s64(s[2])));
    dot!(3: 0 0 0, 1 0 1, 2 1 0, 3 1 1, 4 2 0, 5 2 1, 6 3 0);
    // the low halves of the sums
    let s = s.map(|s| vreinterpretq_s32_s64(s));
    let (a, b) = (vreinterpretq_s64_s32(vtrn1q_s32(s[0], s[1])), vreinterpretq_s64_s32(vtrn1q_s32(s[2], s[3])));
    [vreinterpretq_s32_s64(vzip1q_s64(a, b)), vreinterpretq_s32_s64(vzip2q_s64(a, b))]
}
/// `round(l << 2)` of eight sums.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn rounded(a: int32x4_t, b: int32x4_t) -> int16x8_t {
    vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(a), b)
}
