//! What only the lowest modes need: the high-band filters of 6.60 for the four
//! subframes at once, one lane each; phase dispersion and gain control.

use super::kernels::*;
use super::neon_exc::{columns, isp_filter4};
use super::ops::{div, norm16};
use crate::neon::*;
use crate::simd::Sve;
use crate::tables::{INTERPOL_FRAC, ISF_COS};
use core::arch::aarch64::*;

/// `ISF_COS`, and the step to the next one, zero from the last one on.
static COS: [[i16; 2]; 256] = {
    let mut t = [[0; 2]; 256];
    let mut i = 0;
    while i < 129 {
        t[i] = [ISF_COS[i], if i < 128 { ISF_COS[i + 1] - ISF_COS[i] } else { 0 }];
        i += 1;
    }
    t
};
/// 0.9^i as the C rounds it on the way.
static FAC: [i16; M16K + 1] = {
    let mut t = [32767; M16K + 1];
    let (mut i, mut fac) = (1, 29491i32);
    while i <= M16K {
        t[i] = fac as i16;
        fac = (fac * 29491 + 0x4000) >> 15;
        i += 1;
    }
    t
};

/// `lpc::isf_isp`, shifted left by 15.
#[inline]
#[target_feature(enable = "neon")]
fn cosine(v: int16x4_t) -> int32x4_t {
    let i = vmin_s16(vmax_s16(vshr_n_s16::<7>(v), vdup_n_s16(0)), vdup_n_s16(128));
    let i = vget_lane_u64::<0>(vreinterpret_u64_s16(i));
    let mut t = vdupq_n_s32(0);
    macro_rules! lane {
        ($($j:literal)*) => { $(
            let e: &[i16; 2] = &COS[(i >> (16 * $j)) as u8 as usize];
            // SAFETY: `e` has the 4 octets of an i32; no alignment needed.
            t = unsafe { vld1q_lane_s32::<$j>(e.as_ptr().cast(), t) };
        )* };
    }
    lane!(0 1 2 3);
    let step = vmull_s16(vshrn_n_s32::<16>(t), vand_s16(v, vdup_n_s16(0x7f)));
    vshll_n_s16::<15>(vqadd_s16(vmovn_s32(t), vshrn_n_s32::<7>(step)))
}

#[inline]
#[target_feature(enable = "neon")]
pub fn high_filters(old: &[i16; M], new: &[i16; M], ap: &mut [[i16; M16K + 1]; 4]) {
    let f = ld4(&INTERPOL_FRAC);
    let g = vsub_s16(vdup_n_s16(32767), f);
    let isf: [int16x4_t; M] = core::array::from_fn(|i| vqrshrn_n_s32::<16>(vqdmlal_s16(vqdmull_s16(vdup_n_s16(old[i]), g), vdup_n_s16(new[i]), f)));

    // `isf_extrapolation`. The distances of the first 15
    let raw: [int16x4_t; M - 2] = core::array::from_fn(|i| vqsub_s16(isf[i + 1], isf[i]));
    let (mut sum, mut max) = (vdupq_n_s32(0), vmax_s16(raw[0], raw[1]));
    for &d in &raw[2..] {
        sum = vaddw_s16(sum, d);
        max = vmax_s16(max, d);
    }
    // 2 / 12 in Q15. The C adds up the products, and could saturate only if all
    // twelve were above 32700, but the ISFs cannot go up by that three times on end
    let mean = vqrshrn_n_s32::<16>(vmulq_n_s32(sum, 2 * 2731));
    let exp = vand_s16(vcls_s16(max), vreinterpret_s16_u16(vcgtz_s16(max)));
    let mean = vqshl_s16(mean, exp);
    let e: [int16x4_t; M - 2] = core::array::from_fn(|i| vqsub_s16(vqshl_s16(raw[i], exp), mean));
    let corr = |lag: usize| {
        let mut l = vdupq_n_s32(0);
        for i in 7..M - 2 {
            let p = vqdmull_s16(e[i], e[i - lag]);
            // p * p from its halves. No product here can be -32768 * -32768
            let (h, lo) = (vshrn_n_s32::<16>(p), vand_s16(vshrn_n_s32::<1>(p), vdup_n_s16(0x7fff)));
            l = vqaddq_s32(l, vmlal_n_s16(vqdmull_s16(h, h), vqdmulh_s16(h, lo), 4));
        }
        l
    };
    let c = [corr(2), corr(3), corr(4)];
    let first = vcgtq_s32(c[0], c[1]);
    let third = vmovn_u32(vcgtq_s32(c[2], vbslq_s32(first, c[0], c[1])));
    let first = vmovn_u32(first);
    let pick = |a, b, c| vbsl_s16(third, c, vbsl_s16(first, a, b));
    let mut h = [isf[M - 2]; 5];
    h[1] = vqadd_s16(h[0], pick(raw[12], raw[11], raw[10]));
    h[2] = vqadd_s16(h[1], pick(raw[13], raw[12], raw[11]));
    let n = vqsub_s16(h[1], h[0]);
    h[3] = vqadd_s16(h[2], pick(n, raw[13], raw[12]));
    h[4] = vqadd_s16(h[3], pick(vqsub_s16(h[2], h[1]), n, raw[13]));

    // stretched to end where it should
    let t = vqdmulh_n_s16(vqsub_s16(isf[2], vqadd_s16(isf[4], isf[3])), 5461);
    let t = vqsub_s16(vmin_s16(vadd_s16(t, vdup_n_s16(20390)), vdup_n_s16(19456)), h[0]);
    let (mut num, mut den) = ([0i16; 4], [0i16; 4]);
    st4(&mut num, t);
    st4(&mut den, vqsub_s16(h[4], h[0]));
    let (mut coeff, mut exp) = ([0i16; 4], [0i16; 4]);
    for j in 0..4 {
        let (e, e2) = (norm16(num[j]) - 1, norm16(den[j]));
        let shl = |v: i16, e: i16| (v as i32).wrapping_shl(e as u32) as i16;
        coeff[j] = div(shl(num[j], e), shl(den[j], e2));
        exp[j] = e2 - e;
    }
    let (coeff, exp) = (ld4(&coeff), ld4(&exp));
    let mut d: [int16x4_t; 4] = core::array::from_fn(|i| vqshl_s16(vqdmulh_s16(vqsub_s16(h[i + 1], h[i]), coeff), exp));
    let gap = vdup_n_s16(1280);
    for i in 1..4 {
        let near = vcltz_s16(vsub_s16(vadd_s16(d[i], d[i - 1]), gap));
        let up = vcgt_s16(d[i], d[i - 1]);
        let (a, b) = (vsub_s16(gap, d[i]), vsub_s16(gap, d[i - 1]));
        d[i - 1] = vbsl_s16(vand_u16(near, up), a, d[i - 1]);
        d[i] = vbsl_s16(vbic_u16(near, up), b, d[i]);
    }
    for i in 0..4 {
        h[i + 1] = vqadd_s16(h[i], d[i]);
    }

    let c: [int32x4_t; M16K] = core::array::from_fn(|i| {
        cosine(match i {
            0..15 => vqdmulh_n_s16(isf[i], 26214),
            15..19 => vqdmulh_n_s16(h[i - 14], 26214),
            _ => vqshl_n_s16::<1>(isf[M - 1]),
        })
    });

    let a = isp_filter4(&c);
    let a: [int16x4_t; M16K + 1] = core::array::from_fn(|i| if i > 0 { vqrdmulh_n_s16(a[i], FAC[i]) } else { a[0] });
    for k in (0..M16K).step_by(4) {
        let t = columns(a[k], a[k + 1], a[k + 2], a[k + 3]);
        for (ap, t) in ap.iter_mut().zip([t.0, t.1, t.2, t.3]) {
            st4(at_mut(ap, k), t);
        }
    }
    let mut last = [0i16; 4];
    st4(&mut last, a[M16K]);
    for (ap, a) in ap.iter_mut().zip(last) {
        ap[M16K] = a;
    }
}

/// `code::disperse`, sample by sample of the code vector: few are not zero.
#[inline]
#[target_feature(enable = "neon")]
pub fn disperse(code: &mut [i16; L_SUBFR], much: bool) {
    let mut size = vdupq_n_u32(0);
    let (mut used, bit) = (0u64, vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201)));
    for (i, c) in code.chunks_exact(16).enumerate() {
        let (l, h) = (ld8(at(c, 0)), ld8(at(c, 8)));
        // unsigned: the magnitude of -32768 is 32768
        size = vpadalq_u16(vpadalq_u16(size, vreinterpretq_u16_s16(vabsq_s16(l))), vreinterpretq_u16_s16(vabsq_s16(h)));
        let b = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(l, l)), vreinterpretq_u8_u16(vtstq_s16(h, h))), bit);
        let b = vpaddq_u8(b, b);
        let b = vpaddq_u8(b, b);
        let b = vreinterpretq_u16_u8(vpaddq_u8(b, b));
        used |= (vgetq_lane_u16::<0>(b) as u64) << (16 * i);
    }
    // no sum of products, which are 0.74 of it (the largest sample of either
    // response) and a half for each sample, can leave 16 bits
    if vaddvq_u32(size) > 40000 {
        return super::code::disperse(code, much);
    }
    let mut s = [vdupq_n_s16(0); 8];
    while used != 0 {
        let i = used.trailing_zeros() as usize;
        used &= used - 1;
        let h = impulse_turned(much, i);
        for (k, s) in s.iter_mut().enumerate() {
            *s = vaddq_s16(*s, vqrdmulhq_n_s16(ld8(at(h, 8 * k)), code[i]));
        }
    }
    for (c, s) in code.chunks_exact_mut(8).zip(s) {
        st8(at_mut(c, 0), s);
    }
}

/// `Kernels::shape_code`; no `mu` of -32768, and a lag of 32 at least: what is added in the
/// second half is in the first one then, and not sharpened itself.
#[inline]
#[target_feature(enable = "neon")]
pub fn shape_code(sve: Option<Sve>, x: &mut [i16; L_SUBFR], mu: i16, lag: usize) -> i64 {
    let mut p = vdupq_n_s16(0);
    let mut v = [p; 8];
    for (v, x) in v.iter_mut().zip(x.chunks_exact(8)) {
        let x = ld8(at(x, 0));
        // see `preemph_code`
        *v = vqaddq_s16(x, vqrdmulhq_n_s16(vextq_s16::<7>(p, x), -mu));
        p = x;
    }
    if lag < L_SUBFR {
        let b = |i: usize| vreinterpretq_u8_s16(v[i]);
        let first = uint8x16x4_t(b(0), b(1), b(2), b(3));
        // the octets of sample i - lag; those out of range, on either side, give 0
        const FROM: [u8; 16] = [64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79];
        // SAFETY: 16 octets.
        let from = unsafe { vld1q_u8(FROM.as_ptr()) };
        let mut at = vsubq_u8(from, vdupq_n_u8(2 * lag as u8));
        for v in &mut v[4..] {
            let y = vreinterpretq_s16_u8(vqtbl4q_u8(first, at));
            *v = vqaddq_s16(*v, vqrdmulhq_n_s16(y, PIT_SHARP));
            at = vaddq_u8(at, vdupq_n_u8(16));
        }
    }
    if let Some(k) = sve {
        let mut s = vdupq_n_s64(0);
        for (x, v) in x.chunks_exact_mut(8).zip(v) {
            st8(at_mut(x, 0), v);
            s = k.sdot(s, v, v);
        }
        return vaddvq_s64(s);
    }
    let mut s = vdupq_n_u64(0);
    for (x, v) in x.chunks_exact_mut(8).zip(v) {
        st8(at_mut(x, 0), v);
        // two products of 2^30 at most
        let p = vmlal_high_s16(vmull_s16(vget_low_s16(v), vget_low_s16(v)), v, v);
        s = vpadalq_u32(s, vreinterpretq_u32_s32(p));
    }
    vaddvq_u64(s) as i64
}

#[inline]
#[target_feature(enable = "neon")]
pub fn energy_quarter(x: &[i16; L_SUBFR]) -> i64 {
    // 32 products of 2^26 at most in each half
    let mut s = [vdupq_n_u32(0); 2];
    for x in x.chunks_exact(8) {
        let v = vshrq_n_s16::<2>(ld8(at(x, 0)));
        s[0] = vreinterpretq_u32_s32(vmlal_s16(vreinterpretq_s32_u32(s[0]), vget_low_s16(v), vget_low_s16(v)));
        s[1] = vreinterpretq_u32_s32(vmlal_high_s16(vreinterpretq_s32_u32(s[1]), v, v));
    }
    (vaddlvq_u32(s[0]) + vaddlvq_u32(s[1])) as i64
}

/// `Kernels::add_energies`: the sum and both energies in one pass.
#[inline]
#[target_feature(enable = "neon")]
pub fn add_energies(x: &mut [i16; L_SUBFR], y: &[i16; L_SUBFR]) -> [i64; 2] {
    // 16 products of 2^26 at most in each lane, unsigned
    let mut s = [[vdupq_n_u32(0); 2]; 2];
    for (x, y) in x.chunks_exact_mut(8).zip(y.chunks_exact(8)) {
        let y = ld8(at(y, 0));
        let v = vqaddq_s16(ld8(at(x, 0)), y);
        st8(at_mut(x, 0), v);
        for (s, v) in s.iter_mut().zip([v, y]) {
            let v = vshrq_n_s16::<2>(v);
            s[0] = vreinterpretq_u32_s32(vmlal_s16(vreinterpretq_s32_u32(s[0]), vget_low_s16(v), vget_low_s16(v)));
            s[1] = vreinterpretq_u32_s32(vmlal_high_s16(vreinterpretq_s32_u32(s[1]), v, v));
        }
    }
    s.map(|s| (vaddlvq_u32(s[0]) + vaddlvq_u32(s[1])) as i64)
}

/// `Kernels::sharpen_pitch`: x / 8 has 13 bits, so nothing saturates.
#[inline]
#[target_feature(enable = "neon")]
pub fn sharpen_pitch(x: &[i16; L_SUBFR], sharp: i16, gain: i16) -> [i16; L_SUBFR] {
    let mut y = [0; L_SUBFR];
    for (y, x) in y.chunks_exact_mut(8).zip(x.chunks_exact(8)) {
        let v = vqdmulhq_n_s16(vrshrq_n_s16::<3>(ld8(at(x, 0))), sharp);
        let (l, h) = (vmull_n_s16(vget_low_s16(v), gain), vmull_high_n_s16(v, gain));
        // rounding shifts by 16, in the cheaper instruction
        let zero = vdupq_n_s32(0);
        st8(at_mut(y, 0), vraddhn_high_s32(vraddhn_s32(l, zero), h, zero));
    }
    y
}

#[inline]
#[target_feature(enable = "neon")]
pub fn scale_by(x: &mut [i16; L_SUBFR], g: i16) {
    if (1..1 << 14).contains(&g) {
        // x * g >> 13 is x + (x * (g - 2^13) >> 13), for every x (all tried)
        let g = 4 * (g - (1 << 13));
        for x in x.chunks_exact_mut(8) {
            let x = at_mut(x, 0);
            let v = ld8(x);
            st8(x, vqaddq_s16(v, vqdmulhq_n_s16(v, g)));
        }
        return;
    }
    for x in x.chunks_exact_mut(8) {
        let x = at_mut(x, 0);
        let v = ld8(x);
        let (l, h) = (vmull_n_s16(vget_low_s16(v), g), vmull_high_n_s16(v, g));
        st8(x, vshrn_high_n_s32::<16>(vshrn_n_s32::<16>(vqshlq_n_s32::<3>(l)), vqshlq_n_s32::<3>(h)));
    }
}
