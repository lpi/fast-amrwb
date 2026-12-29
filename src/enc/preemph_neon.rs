//! The pre-emphasis of a frame in 16 bits, with the scaling it allows.
//!
//! With e = x * 2^15 - p * fac for x behind p: `vqrdmulh` of p and -fac is -p * fac / 2^15 to the
//! nearest, so u = x + that is e / 2^15 to the nearest, and the largest |e| is within 2^14 of the
//! largest |u| * 2^15. The output is (e * 2^q + 2^15) >> 16. For q > 0, X = x * 2^(q - 1) and P
//! alike that is (X * 2^16 - 2 * P * fac + 2^15) >> 16 = X + `vqrdmulh`(P, -fac), exactly.

use super::front::{L_NEW, PREEMPH_FAC, Q_MAX};
use super::vad::FRAME_LEN;
use crate::neon::*;
use crate::simd::Sve;
use core::arch::aarch64::*;

const FAC: i16 = -PREEMPH_FAC as i16;

/// The largest |u| and |x| so far.
#[derive(Clone, Copy)]
pub(super) struct Levels {
    top: int16x8_t,
    size: int16x8_t,
    /// The samples before the next ones, the nearest last.
    last: int16x8_t,
}
impl Levels {
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn new(prev: i16) -> Self {
        let last = vdupq_n_s16(prev);
        Self { top: vdupq_n_s16(0), size: vqabsq_s16(last), last }
    }
    /// The next eight samples; `all`: or only four of them, and no more after that.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn take(&mut self, x: int16x8_t, all: bool) {
        let u = vqabsq_s16(vqaddq_s16(x, vqrdmulhq_n_s16(vextq_s16::<7>(self.last, x), FAC)));
        self.top = vmaxq_s16(self.top, if all { u } else { vcombine_s16(vget_low_s16(u), vdup_n_s16(0)) });
        self.size = vmaxq_s16(self.size, vqabsq_s16(if all { x } else { vcombine_s16(vget_low_s16(x), vdup_n_s16(0)) }));
        self.last = x;
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn of(x: &[i16; L_NEW], prev: i16) -> Self {
        let mut l = Self::new(prev);
        for x in x.as_chunks::<8>().0 {
            l.take(ld8(x), true);
        }
        let last = ld4(at(x, L_NEW - 4));
        l.take(vcombine_s16(last, last), false);
        l
    }
}

/// `front::preemph_frame` with the `Levels` of x known; `None` where the largest value is too
/// close to a power of two for them to tell the scaling.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn preemph(
    sve: Option<Sve>,
    x: &[i16; L_NEW],
    levels: Option<&Levels>,
    prev: i16,
    most: i16,
    y: &mut [i16; L_NEW],
    z: &mut [i16; FRAME_LEN],
) -> Option<(i16, i16, i64)> {
    let l = match levels {
        Some(l) => *l,
        None => Levels::of(x, prev),
    };
    let (top, size) = (vmaxvq_s16(l.top) as u16, vmaxvq_s16(l.size) as i32);
    if top >= 128 && top.is_power_of_two() {
        return None;
    }
    let shift = (top.leading_zeros() as i16 - 1).min(Q_MAX);
    let q = shift.min(most);

    let blocks = x.as_chunks::<8>().0;
    // the samples and those before them, the last ones of `v`
    let two = |v: &mut int16x8_t, x: &[i16; 8]| {
        let x = ld8(x);
        let p = vextq_s16::<7>(*v, x);
        *v = x;
        (x, p)
    };
    // the last eight, some of them again
    let end = (ld8(at(x, L_NEW - 8)), ld8(at(x, L_NEW - 9)));
    let down = vdupq_n_s16(1 - q);
    let mut energy = [vdupq_n_s64(0); 2];
    macro_rules! each {
        ($f:expr) => {{
            let mut v = vdupq_n_s16(prev);
            for ((x, y), z) in blocks.as_chunks::<2>().0.iter().zip(y.as_chunks_mut::<16>().0).zip(z.as_chunks_mut::<16>().0) {
                for i in 0..2 {
                    let s = $f(two(&mut v, &x[i]));
                    st8(at_mut(y, 8 * i), s);
                    let s = vqrshlq_s16(s, down);
                    st8(at_mut(z, 8 * i), s);
                    energy[i] = match sve {
                        Some(sve) => sve.sdot(energy[i], s, s),
                        None => vpadalq_s32(vpadalq_s32(energy[i], vmull_s16(vget_low_s16(s), vget_low_s16(s))), vmull_high_s16(s, s)),
                    };
                }
            }
            st8(at_mut(y, FRAME_LEN), $f(two(&mut v, &blocks[FRAME_LEN / 8])));
            st8(at_mut(y, L_NEW - 8), $f(end));
        }};
    }
    if q > 0 && size << (q - 1) <= i16::MAX as i32 {
        let up = vdupq_n_s16(q - 1);
        each!(|(x, p)| vaddq_s16(vshlq_s16(x, up), vqrdmulhq_n_s16(vshlq_s16(p, up), FAC)));
    } else {
        let up = vdupq_n_s32(q as i32);
        each!(|(x, p)| {
            let l = vmlal_n_s16(vshll_n_s16::<15>(vget_low_s16(x)), vget_low_s16(p), FAC);
            let h = vmlal_high_n_s16(vshll_high_n_s16::<15>(x), p, FAC);
            vrshrn_high_n_s32::<16>(vrshrn_n_s32::<16>(vshlq_s32(l, up)), vshlq_s32(h, up))
        });
    }
    Some((shift, q, vaddvq_s64(vaddq_s64(energy[0], energy[1]))))
}
