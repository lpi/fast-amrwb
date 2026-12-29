//! NEON version of `Kernels::convolve2`: two signals through one impulse response.

use super::neon::QUIET;
use crate::dec::kernels::L_SUBFR;
use crate::neon::*;
use core::arch::aarch64::*;

type Two = (int32x4_t, int32x4_t);

/// H times c[n] for both signals, H the 8 by 8 matrix of the taps -7..=7 found in
/// lo:hi from -8 on. Odd and even taps have sums of their own.
#[inline]
#[target_feature(enable = "neon")]
fn block(lo: int16x8_t, hi: int16x8_t, c: [int16x8_t; 2]) -> [Two; 2] {
    let z = vdupq_n_s32(0);
    let (mut s, mut t) = ([(z, z); 2], [(z, z); 2]);
    macro_rules! tap {
        ($s:ident, $l:literal, $h:expr) => {
            let h = $h;
            $s = [mla8::<$l>($s[0], h, c[0]), mla8::<$l>($s[1], h, c[1])];
        };
    }
    tap!(s, 0, hi);
    tap!(t, 1, vextq_s16::<7>(lo, hi));
    tap!(s, 2, vextq_s16::<6>(lo, hi));
    tap!(t, 3, vextq_s16::<5>(lo, hi));
    tap!(s, 4, vextq_s16::<4>(lo, hi));
    tap!(t, 5, vextq_s16::<3>(lo, hi));
    tap!(s, 6, vextq_s16::<2>(lo, hi));
    tap!(t, 7, vextq_s16::<1>(lo, hi));
    [plus(s[0], t[0]), plus(s[1], t[1])]
}
#[inline]
#[target_feature(enable = "neon")]
fn plus(a: Two, b: Two) -> Two {
    (vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1))
}
#[inline]
#[target_feature(enable = "neon")]
fn minus(a: Two, b: Two) -> Two {
    (vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1))
}

/// With x and h in blocks of eight, block s of y is the sum of H(i) x(s - i), H(i)
/// the matrix of the taps around 8i. As in `convolve_exc`, the products of a pair
/// of blocks come from one:
///   H(i) x(j) + H(j) x(i) = (H(i) + H(j)) (x(i) + x(j)) - H(i) x(i) - H(j) x(j)
/// 24 per signal instead of 36, and the taps are put in place once for both.
/// `false` if a sum of two blocks could leave 16 bits, or a sum of `convolve` could
/// saturate. The 32-bit sums in between may wrap, the outputs are in range.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) fn convolve2_pairs(x: &[&[i16; L_SUBFR]; 2], h: &[i16; L_SUBFR], y: &mut [[i16; L_SUBFR]; 2]) -> bool {
    // h comes doubled when the signal is not loud, and then may be too large to
    // add up: take it without the factor
    let z = vdupq_n_s16(0);
    let (mut hv, mut xv) = ([z; 9], [[z; 2]; 8]);
    let mut bits = z;
    for i in 0..8 {
        hv[i + 1] = ld8(at(h, 8 * i));
        xv[i] = [ld8(at(x[0], 8 * i)), ld8(at(x[1], 8 * i))];
        bits = vorrq_s16(bits, hv[i + 1]);
    }
    let even = 1 - (or8(bits) & 1);
    // largest |v[n]|, and largest |v[n]| + |v[m]| for n, m in the same place of
    // two blocks: what a sum of two blocks may reach
    let none = vdupq_n_u16(0);
    let (mut one, mut two) = ([none; 3], [none; 3]);
    let mut l1 = vdupq_n_u32(0);
    for i in 0..8 {
        hv[i + 1] = vshlq_s16(hv[i + 1], vdupq_n_s16(-even as i16));
        for (k, v) in [hv[i + 1], xv[i][0], xv[i][1]].into_iter().enumerate() {
            let v = vreinterpretq_u16_s16(vabsq_s16(v));
            two[k] = vmaxq_u16(two[k], vqaddq_u16(one[k], v));
            one[k] = vmaxq_u16(one[k], v);
            if k == 0 {
                l1 = vpadalq_u16(l1, v);
            }
        }
    }
    let l1 = (vaddvq_u32(l1) as i64) << even;
    let two = vmaxvq_u16(vmaxq_u16(two[0], vmaxq_u16(two[1], two[2])));
    if l1 * vmaxvq_u16(vmaxq_u16(one[1], one[2])) as i64 >= QUIET || two > 32767 {
        return false;
    }
    let zz = (vdupq_n_s32(0), vdupq_n_s32(0));
    let double = vdupq_n_s32(even);
    let mut own = [[zz; 2]; 8];
    // all H(i) x(i) so far
    let mut sum = [zz; 2];
    macro_rules! out {
        ($s:literal: $($i:literal)*) => {
            own[$s] = block(hv[$s], hv[$s + 1], xv[$s]);
            let mut t = [zz; 2];
            for n in 0..2 {
                sum[n] = plus(sum[n], own[$s][n]);
                t[n] = minus(t[n], sum[n]);
                if $s % 2 == 0 {
                    // the one without a partner, taken off with the others
                    t[n] = plus(t[n], plus(own[$s / 2][n], own[$s / 2][n]));
                }
            }
            $(
                let (a, b) = (xv[$i], xv[$s - $i]);
                let both = [vaddq_s16(a[0], b[0]), vaddq_s16(a[1], b[1])];
                let p = block(vaddq_s16(hv[$i], hv[$s - $i]), vaddq_s16(hv[$i + 1], hv[$s - $i + 1]), both);
                t = [plus(t[0], p[0]), plus(t[1], p[1])];
            )*
            for (y, t) in y.iter_mut().zip(t) {
                let t = (vshlq_s32(t.0, double), vshlq_s32(t.1, double));
                st8(at_mut(y, 8 * $s), vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(t.0), t.1));
            }
        };
    }
    out!(0: );
    out!(1: 0);
    out!(2: 0);
    out!(3: 0 1);
    out!(4: 0 1);
    out!(5: 0 1 2);
    out!(6: 0 1 2);
    out!(7: 0 1 2 3);
    true
}
