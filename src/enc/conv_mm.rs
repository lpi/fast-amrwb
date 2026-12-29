//! `Kernels::convolve` and `convolve2` with the 8-bit matrix products of FEAT_I8MM,
//! for CPUs that have them (`Neon::i8mm`): `triangle` of pitch_mm.rs, with h as the
//! factor that is put in place for each lag, so that all the signals share that.

use super::kernels::Block;
use super::neon::QUIET;
use super::pitch_mm::{reversed, triangle, Octets, SPLIT_MAX};
use crate::neon::*;
use core::arch::aarch64::*;

/// `false` if a tap does not split into octets or a sum of `convolve` could saturate.
/// y[n] is the sum number 63 - n with h backwards.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub(super) fn convolve_mm<const N: usize>(x: &[&Block; N], h: &Block, y: &mut [Block; N]) -> bool {
    let abs = |v| vreinterpretq_u16_s16(vabsq_s16(v));
    let mut g = Octets { hi: [0; 80], lo: [0; 80] };
    let (mut l1, mut tap, mut peak) = (vdupq_n_u32(0), vdupq_n_u16(0), vdupq_n_u16(0));
    for i in (0..h.len()).step_by(16) {
        let (u, v) = (reversed(ld8(at(h, 56 - i))), reversed(ld8(at(h, 48 - i))));
        l1 = vpadalq_u16(vpadalq_u16(l1, abs(u)), abs(v));
        tap = vmaxq_u16(tap, vmaxq_u16(abs(u), abs(v)));
        g.put(i, u, v);
        for x in x {
            peak = vmaxq_u16(peak, vmaxq_u16(abs(ld8(at(*x, i))), abs(ld8(at(*x, i + 8)))));
        }
    }
    if vmaxvq_u16(tap) > SPLIT_MAX || (vaddvq_u32(l1) as i64) * (vmaxvq_u16(peak) as i64) >= QUIET {
        return false;
    }
    for (x, y) in x.iter().zip(y) {
        let r = triangle(x, &g);
        for (y, r) in y.chunks_exact_mut(8).rev().zip(&r) {
            st8(at_mut(y, 0), reversed(vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(r.0), r.1)));
        }
    }
    true
}
