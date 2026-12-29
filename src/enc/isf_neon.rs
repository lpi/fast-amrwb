//! The conversions between ISPs and ISFs and the values of the ISF quantiser's
//! indices, in NEON.

use super::isf::{ISF_GAP, MU};
use super::lpc::{COS_FROM, COS_INDEX};
use crate::dec::kernels::M;
use crate::dec::lpc::row;
use crate::neon::*;
use crate::tables::*;
use core::arch::aarch64::*;

/// The first and the second of each of eight pairs.
#[inline]
#[target_feature(enable = "neon")]
fn deal(p: [&[i16; 2]; 8]) -> (int16x8_t, int16x8_t) {
    let mut v = [vdupq_n_s32(0); 2];
    macro_rules! lanes {
        ($($v:literal $l:literal),*) => { $(
            // SAFETY: two readable i16; the load needs no alignment.
            v[$v] = unsafe { vld1q_lane_s32::<$l>(p[4 * $v + $l].as_ptr().cast(), v[$v]) };
        )* };
    }
    lanes!(0 0, 0 1, 0 2, 0 3, 1 0, 1 1, 1 2, 1 3);
    let v = v.map(|v| vreinterpretq_s16_s32(v));
    (vuzp1q_s16(v[0], v[1]), vuzp2q_s16(v[0], v[1]))
}
#[inline]
#[target_feature(enable = "neon")]
fn store(v: [int16x8_t; 2]) -> [i16; M] {
    let mut x = [0; M];
    st8(at_mut(&mut x, 0), v[0]);
    st8(at_mut(&mut x, 8), v[1]);
    x
}

/// Cosine and slope.
static COS_SLOPE: [[i16; 2]; 128] = {
    let mut t = [[0; 2]; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = [ISF_COS[i], ISF_SLOPE[i]];
        i += 1;
    }
    t
};
/// `lpc::isp_isf`; `None` for ISPs that do not fall.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn isp_isf(isp: &[i16; M]) -> Option<[i16; M]> {
    let x = [ld8(at(isp, 0)), ld8(at(isp, 8))];
    // all but the last: they are a search of their own each if they fall
    let rise = vorrq_u16(vcgtq_s16(ld8(at(isp, 1)), x[0]), vcgtq_s16(ld8(at(isp, 7)), ld8(at(isp, 6))));
    if vmaxvq_u16(rise) != 0 {
        return None;
    }
    let from = x.map(|x| vreinterpretq_s16_u16(vshrq_n_u16::<6>(vreinterpretq_u16_s16(veorq_s16(x, vdupq_n_s16(i16::MIN))))));
    let from = store(from).map(|b| COS_INDEX[(b & 1023) as usize]);
    // the next two cosines, the second below the first; no index passes 127
    const {
        let mut b = 0;
        while b < COS_INDEX.len() {
            assert!(COS_INDEX[b] + 2 < 128);
            b += 1;
        }
    }
    let i = [0, 1].map(|h| {
        let (a, b) = deal(core::array::from_fn(|n| at(&COS_FROM, from[8 * h + n] as usize + 1)));
        vaddq_u16(vcgeq_s16(a, x[h]), vcgeq_s16(b, x[h]))
    });
    // SAFETY: 16 readable octets.
    let from = unsafe { vld1q_u8(from.as_ptr()) };
    let i = [vsubq_u16(vmovl_u8(vget_low_u8(from)), i[0]), vsubq_u16(vmovl_high_u8(from), i[1])].map(|i| vreinterpretq_s16_u16(i));
    let at_table = store(i);
    let mut isf = store([0, 1].map(|h| {
        let (cos, slope) = deal(core::array::from_fn(|n| &COS_SLOPE[(at_table[8 * h + n] & 127) as usize]));
        // no further below the cosine than the next one is: 2^4 times that fits
        let y = vqrdmulhq_s16(vshlq_n_s16::<4>(vsubq_s16(x[h], cos)), slope);
        vqaddq_s16(y, vshlq_n_s16::<7>(i[h]))
    }));
    isf[M - 1] >>= 1;
    Some(isf)
}

/// `ISF_COS`, and one more like the last.
static COS_TWICE: [i16; 130] = {
    let mut t = [ISF_COS[128]; 130];
    let mut i = 0;
    while i < 129 {
        t[i] = ISF_COS[i];
        i += 1;
    }
    t
};
/// `lpc::isf_isp`
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn isf_isp(isf: &[i16; M]) -> [i16; M] {
    // the last one twice
    let up = vcombine_s16(vdup_n_s16(0), vcreate_s16(1 << 48));
    let x = [ld8(at(isf, 0)), vshlq_s16(ld8(at(isf, 8)), up)];
    let i = store(x.map(|x| vminq_s16(vmaxq_s16(vshrq_n_s16::<7>(x), vdupq_n_s16(0)), vdupq_n_s16(128))));
    store([0, 1].map(|h| {
        let (cos, next) = deal(core::array::from_fn(|n| at(&COS_TWICE, i[8 * h + n] as usize)));
        // the lower seven bits on top, of 15
        let part = vshrq_n_u16::<1>(vshlq_n_u16::<9>(vreinterpretq_u16_s16(x[h])));
        vaddq_s16(cos, vqdmulhq_s16(vsubq_s16(next, cos), vreinterpretq_s16_u16(part)))
    }))
}

/// `isf::dequant` for the 16 residuals.
#[inline]
#[target_feature(enable = "neon")]
fn dequant(r: [int16x8_t; 2], isf: &mut [i16; M], past: &mut [i16; M]) {
    let v = [0, 1].map(|h| {
        let old = vqdmulhq_n_s16(ld8(at(past, 8 * h)), MU);
        vqaddq_s16(vqaddq_s16(r[h], ld8(at(&MEAN_ISF, 8 * h))), old)
    });
    *past = store(r);
    *isf = store(v);
    // Is each far enough from the one before, or from 0? The last may be anywhere.
    let gap = vdupq_n_s16(ISF_GAP);
    let before = [vextq_s16::<7>(vdupq_n_s16(0), v[0]), vextq_s16::<7>(v[0], v[1])];
    let close = [0, 1].map(|h| vcgtq_s16(vqaddq_s16(before[h], gap), v[h]));
    if vmaxvq_u16(vorrq_u16(close[0], vsetq_lane_u16::<7>(0, close[1]))) != 0 {
        super::isf::reorder(isf);
    }
}
/// Where in two rows, behind each other in octets.
const fn lanes(from: [u8; 8]) -> [u8; 16] {
    let mut t = [0; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = 2 * from[i / 2] + (i % 2) as u8;
        i += 1;
    }
    t
}
#[inline]
#[target_feature(enable = "neon")]
fn pick(a: int16x8_t, b: int16x8_t, lanes: &'static [u8; 16]) -> int16x8_t {
    // SAFETY: 16 readable octets.
    let lanes = unsafe { vld1q_u8(lanes.as_ptr()) };
    vreinterpretq_s16_u8(vqtbl2q_u8(uint8x16x2_t(vreinterpretq_u8_s16(a), vreinterpretq_u8_s16(b)), lanes))
}
/// Three values, and a fourth.
#[inline]
#[target_feature(enable = "neon")]
fn three(x: &[i16; 3]) -> int16x4_t {
    let two: &[i16; 2] = x.first_chunk().unwrap();
    // SAFETY: two readable i16; the load needs no alignment.
    let v = unsafe { vld1_dup_s32(two.as_ptr().cast()) };
    // SAFETY: one readable i16.
    unsafe { vld1_lane_s16::<2>(&x[2], vreinterpret_s16_s32(v)) }
}
/// The rows of the first stage: 9 and 7 values.
#[inline]
#[target_feature(enable = "neon")]
fn first(a: i16, b: i16) -> [int16x8_t; 2] {
    let (a, b) = (row::<9>(&DICO1_ISF, a), row::<7>(&DICO2_ISF, b));
    static HIGH: [u8; 16] = lanes([0, 8, 9, 10, 11, 13, 14, 15]);
    // b[0..4] and b[3..7]
    let b = vcombine_s16(ld4(b.first_chunk().unwrap()), ld4(b.last_chunk().unwrap()));
    [ld8(at(a, 0)), pick(vdupq_n_s16(a[8]), b, &HIGH)]
}
/// `isf::dequant_46b`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn dequant_46b(ind: &[i16; 7], isf: &mut [i16; M], past: &mut [i16; M]) {
    dequant(residuals_46b(ind), isf, past)
}
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn residuals_46b(ind: &[i16; 7]) -> [int16x8_t; 2] {
    let r = first(ind[0], ind[1]);
    let ab = vcombine_s16(three(row(&DICO21_ISF, ind[2])), three(row(&DICO22_ISF, ind[3])));
    let cd = vcombine_s16(three(row(&DICO23_ISF, ind[4])), three(row(&DICO24_ISF, ind[5])));
    let e = ld4(row(&DICO25_ISF, ind[6]));
    static LOW: [u8; 16] = lanes([0, 1, 2, 4, 5, 6, 8, 9]);
    static HIGH: [u8; 16] = lanes([2, 4, 5, 6, 8, 9, 10, 11]);
    let d = [pick(ab, cd, &LOW), pick(cd, vcombine_s16(e, e), &HIGH)];
    [vqaddq_s16(r[0], d[0]), vqaddq_s16(r[1], d[1])]
}
/// `isf::dequant_36b`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn dequant_36b(ind: &[i16; 5], isf: &mut [i16; M], past: &mut [i16; M]) {
    dequant(residuals_36b(ind), isf, past)
}
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn residuals_36b(ind: &[i16; 5]) -> [int16x8_t; 2] {
    let r = first(ind[0], ind[1]);
    let (a, b, c) = (row::<5>(&DICO21_ISF_36B, ind[2]), row::<4>(&DICO22_ISF_36B, ind[3]), row::<7>(&DICO23_ISF_36B, ind[4]));
    // a[0..4] and a[4], b[0..3]
    let low = vcombine_s16(ld4(a.first_chunk().unwrap()), vext_s16::<3>(vdup_n_s16(a[4]), ld4(b)));
    // b[3], c[0..3] and c[3..7]
    let high = vcombine_s16(vext_s16::<3>(ld4(b), ld4(c.first_chunk().unwrap())), ld4(c.last_chunk().unwrap()));
    [vqaddq_s16(r[0], low), vqaddq_s16(r[1], high)]
}
