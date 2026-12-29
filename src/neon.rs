//! NEON helpers shared by both codecs. The only pointer-based intrinsics of
//! the crate are the loads and stores below, on array references.

pub(crate) use crate::simd::keep_branch;
use crate::simd::Sve;
use core::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
pub fn ld8(x: &[i16; 8]) -> int16x8_t {
    // SAFETY: `x` points to 8 readable i16; vld1q needs no alignment beyond i16.
    unsafe { vld1q_s16(x.as_ptr()) }
}
#[inline]
#[target_feature(enable = "neon")]
pub fn ld4(x: &[i16; 4]) -> int16x4_t {
    // SAFETY: `x` points to 4 readable i16.
    unsafe { vld1_s16(x.as_ptr()) }
}
#[inline]
#[target_feature(enable = "neon")]
pub fn st8(x: &mut [i16; 8], v: int16x8_t) {
    // SAFETY: `x` points to 8 writable i16.
    unsafe { vst1q_s16(x.as_mut_ptr(), v) }
}
#[inline]
#[target_feature(enable = "neon")]
pub fn st4(x: &mut [i16; 4], v: int16x4_t) {
    // SAFETY: `x` points to 4 writable i16.
    unsafe { vst1_s16(x.as_mut_ptr(), v) }
}

/// Eight groups of four, one vector per position.
#[inline]
#[target_feature(enable = "neon")]
pub fn ld8x4(x: &[i16; 32]) -> int16x8x4_t {
    // SAFETY: `x` points to 32 readable i16.
    unsafe { vld4q_s16(x.as_ptr()) }
}

/// `N` elements of `x` from `o` on.
#[inline(always)]
pub fn at<const N: usize>(x: &[i16], o: usize) -> &[i16; N] {
    x[o..o + N].first_chunk().unwrap()
}
#[inline(always)]
pub fn atf<const N: usize>(x: &[f32], o: usize) -> &[f32; N] {
    x[o..o + N].first_chunk().unwrap()
}
#[inline]
#[target_feature(enable = "neon")]
pub fn ld4f(x: &[f32; 4]) -> float32x4_t {
    // SAFETY: `x` points to 4 readable f32.
    unsafe { vld1q_f32(x.as_ptr()) }
}
#[inline(always)]
pub fn at_mut<const N: usize>(x: &mut [i16], o: usize) -> &mut [i16; N] {
    x[o..o + N].first_chunk_mut().unwrap()
}

/// lo:hi += x * c[LANE]
#[inline]
#[target_feature(enable = "neon")]
pub fn mla8<const LANE: i32>(s: (int32x4_t, int32x4_t), x: int16x8_t, c: int16x8_t) -> (int32x4_t, int32x4_t) {
    (vmlal_laneq_s16::<LANE>(s.0, vget_low_s16(x), c), vmlal_high_laneq_s16::<LANE>(s.1, x, c))
}
/// Eight outputs of the eight-tap FIR `c` over x[0..15].
#[inline]
#[target_feature(enable = "neon")]
pub fn fir8(mut s: (int32x4_t, int32x4_t), x: &[i16; 15], c: int16x8_t) -> (int32x4_t, int32x4_t) {
    s = mla8::<0>(s, ld8(at(x, 0)), c);
    s = mla8::<1>(s, ld8(at(x, 1)), c);
    s = mla8::<2>(s, ld8(at(x, 2)), c);
    s = mla8::<3>(s, ld8(at(x, 3)), c);
    s = mla8::<4>(s, ld8(at(x, 4)), c);
    s = mla8::<5>(s, ld8(at(x, 5)), c);
    s = mla8::<6>(s, ld8(at(x, 6)), c);
    mla8::<7>(s, ld8(at(x, 7)), c)
}

/// Sum of x[i] * y[i], exact; both of the same length.
#[inline]
#[target_feature(enable = "neon")]
pub fn dot64(x: &[i16], y: &[i16]) -> i64 {
    let (mut s0, mut s1) = (vdupq_n_s64(0), vdupq_n_s64(0));
    let (cx, cy) = (x.chunks_exact(8), y.chunks_exact(8));
    let tail: i64 = cx.remainder().iter().zip(cy.remainder()).map(|(&a, &b)| (a as i32 * b as i32) as i64).sum();
    for (a, b) in cx.zip(cy) {
        let (a, b) = (ld8(at(a, 0)), ld8(at(b, 0)));
        s0 = vpadalq_s32(s0, vmull_s16(vget_low_s16(a), vget_low_s16(b)));
        s1 = vpadalq_s32(s1, vmull_high_s16(a, b));
    }
    vaddvq_s64(vaddq_s64(s0, s1)) + tail
}
/// `dot64(x, x)` with one instruction for eight squares.
#[inline]
#[target_feature(enable = "neon")]
pub fn energy_sve(sve: Sve, x: &[i16]) -> i64 {
    let mut s = [vdupq_n_s64(0); 2];
    let (pairs, rest) = x.as_chunks::<16>();
    for x in pairs {
        for (i, s) in s.iter_mut().enumerate() {
            let v = ld8(at(x, 8 * i));
            *s = sve.sdot(*s, v, v);
        }
    }
    let (one, tail) = rest.as_chunks::<8>();
    for x in one {
        let v = ld8(x);
        s[0] = sve.sdot(s[0], v, v);
    }
    vaddvq_s64(vaddq_s64(s[0], s[1])) + tail.iter().map(|&v| (v as i32 * v as i32) as i64).sum::<i64>()
}

/// Taps of a recursive filter, arranged for four outputs at a time: t[k] holds
/// a[k + 1 ..= k + 4], zeros past the end.
pub type Taps<const N: usize> = [int16x4_t; N];
#[inline]
#[target_feature(enable = "neon")]
pub fn taps<const N: usize>(a: &[i16]) -> Taps<N> {
    let mut b = [0i16; 24];
    b[..N].copy_from_slice(&a[1..=N]);
    let mut t = [vdup_n_s16(0); N];
    for (k, t) in t.iter_mut().enumerate() {
        *t = ld4(at(&b, k));
    }
    t
}
/// s -= the part of the next four outputs that depends on the 16 before them.
#[inline]
#[target_feature(enable = "neon")]
pub fn iir4_hist<const N: usize>(mut s: int32x4_t, t: &Taps<N>, h0: int16x8_t, h1: int16x8_t) -> int32x4_t {
    macro_rules! lanes {
        ($h:expr, $($k:literal $l:literal),*) => { $( s = vmlsl_laneq_s16::<$l>(s, t[$k], $h); )* };
    }
    lanes!(h0, 15 0, 14 1, 13 2, 12 3, 11 4, 10 5, 9 6, 8 7);
    lanes!(h1, 7 0, 6 1, 5 2, 4 3, 3 4, 2 5, 1 6, 0 7);
    s
}
#[inline]
#[target_feature(enable = "neon")]
pub fn pack4(v: [i32; 4]) -> int16x4_t {
    let u = |i: usize| v[i] as u16 as u64;
    vcreate_s16(u(0) | u(1) << 16 | u(2) << 32 | u(3) << 48)
}
#[inline]
#[target_feature(enable = "neon")]
pub fn lanes_u32(v: int32x4_t) -> [u32; 4] {
    let v = vreinterpretq_u64_s32(v);
    let (a, b) = (vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v));
    [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
}

/// 1/A(z) of order 16 in double precision: 64 outputs behind 16 of history.
#[inline]
#[target_feature(enable = "neon")]
pub fn syn_filt_32(a: &[i16; 17], e: &[i32; 64], hi: &mut [i16; 80], lo: &mut [i16; 80]) {
    let t: Taps<16> = taps(a);
    let c = [0, a[1] as u32, a[2] as u32, a[3] as u32];
    let (mut h0, mut h1) = (ld8(at(hi, 0)), ld8(at(hi, 8)));
    let (mut l0, mut l1) = (ld8(at(lo, 0)), ld8(at(lo, 8)));
    let zero = vdupq_n_s32(0);
    for ((e, hi), lo) in e.chunks_exact(4).zip(hi[16..].chunks_exact_mut(4)).zip(lo[16..].chunks_exact_mut(4)) {
        let mut h = lanes_u32(iir4_hist(zero, &t, h0, h1));
        let mut l = lanes_u32(iir4_hist(zero, &t, l0, l1));
        let (mut yh, mut yl) = ([0i32; 4], [0i32; 4]);
        for k in 0..4 {
            for j in 0..k {
                h[k] = h[k].wrapping_sub(c[k - j].wrapping_mul(yh[j] as u32));
                l[k] = l[k].wrapping_sub(c[k - j].wrapping_mul(yl[j] as u32));
            }
            let s = (l[k] as i32 >> 11).wrapping_add(e[k]).wrapping_add((h[k] << 1) as i32);
            let mut r = s.wrapping_shl(3);
            if r >> 3 != s {
                keep_branch();
                r = if s < 0 { i32::MIN } else { i32::MAX };
            }
            yh[k] = r >> 16;
            yl[k] = (r >> 4) & 0xfff;
        }
        let (ph, pl) = (pack4(yh), pack4(yl));
        st4(at_mut(hi, 0), ph);
        st4(at_mut(lo, 0), pl);
        h0 = vextq_s16::<4>(h0, h1);
        h1 = vcombine_s16(vget_high_s16(h1), ph);
        l0 = vextq_s16::<4>(l0, l1);
        l1 = vcombine_s16(vget_high_s16(l1), pl);
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn ld32(c: &[i16; 32]) -> [int16x8_t; 4] {
    [ld8(at(c, 0)), ld8(at(c, 8)), ld8(at(c, 16)), ld8(at(c, 24))]
}

/// e = code * gain_code + e * gain_pit, rounded; eight samples.
#[inline]
#[target_feature(enable = "neon")]
pub fn mix8(e: int16x8_t, c: int16x8_t, gain_code: i16, gain_pit: i16) -> int16x8_t {
    let lo = vqshlq_n_s32::<5>(vqdmull_n_s16(vget_low_s16(c), gain_code));
    let hi = vqshlq_n_s32::<5>(vqdmull_high_n_s16(c, gain_code));
    let lo = vqdmlal_n_s16(lo, vget_low_s16(e), gain_pit);
    let hi = vqdmlal_high_n_s16(hi, e, gain_pit);
    vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(lo), hi)
}
#[inline]
#[target_feature(enable = "neon")]
pub fn or8(m: int16x8_t) -> i32 {
    let m = vreinterpretq_u64_s16(m);
    let w = vgetq_lane_u64::<0>(m) | vgetq_lane_u64::<1>(m);
    let w = w | w >> 32;
    ((w | w >> 16) & 0xffff) as i32
}
/// exc = code * gain_code + exc * gain_pit; returns the OR of the magnitudes.
#[inline]
#[target_feature(enable = "neon")]
pub fn mix_exc(exc: &mut [i16; 64], code: &[i16; 64], gain_code: i16, gain_pit: i16) -> i32 {
    let mut m = vdupq_n_s16(0);
    for (e, c) in exc.chunks_exact_mut(8).zip(code.chunks_exact(8)) {
        let e = at_mut(e, 0);
        let v = mix8(ld8(e), ld8(at(c, 0)), gain_code, gain_pit);
        st8(e, v);
        m = vorrq_s16(m, vqabsq_s16(v));
    }
    or8(m)
}

/// x[i] -= mu * x[i - 1], in 16 bits: x has no bits below the rounding, so it may be
/// added after it, and one saturation is as good as the two of the C. -mu has to exist.
#[inline]
#[target_feature(enable = "neon")]
pub fn preemph_code(x: &mut [i16; 64], mu: i16) {
    debug_assert!(mu != i16::MIN);
    let mut p = vdupq_n_s16(0);
    for x in x.chunks_exact_mut(32) {
        let v = [0, 8, 16, 24].map(|i| ld8(at(x, i)));
        for i in 0..4 {
            let d = vextq_s16::<7>(if i == 0 { p } else { v[i - 1] }, v[i]);
            st8(at_mut(x, 8 * i), vqaddq_s16(v[i], vqrdmulhq_n_s16(d, -mu)));
        }
        p = v[3];
    }
}

/// x[i] -= mu * x[i - 1], times two for `DBL`; a multiple of eight samples.
/// Returns the last input.
#[inline]
#[target_feature(enable = "neon")]
pub fn preemph<const DBL: bool>(x: &mut [i16], mu: i16, prev: i16) -> i16 {
    let mut p = vdupq_n_s16(prev);
    for x in x.chunks_exact_mut(8) {
        let x = at_mut(x, 0);
        let v = ld8(x);
        let d = vextq_s16::<7>(p, v);
        let lo = vqdmlsl_n_s16(vshll_n_s16::<16>(vget_low_s16(v)), vget_low_s16(d), mu);
        let hi = vqdmlsl_high_n_s16(vshll_high_n_s16::<16>(v), d, mu);
        st8(x, if DBL { vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(lo), hi) } else { vqrshrn_high_n_s32::<16>(vqrshrn_n_s32::<16>(lo), hi) });
        p = v;
    }
    vgetq_lane_s16::<7>(p)
}

/// Symmetric 31-tap FIR, half of the taps in `f`; 30 samples of history in x.
/// Taps 7 and 23 are zero in all of them.
#[inline]
#[target_feature(enable = "neon")]
pub fn band_pass(out: &mut [i16], x: &[i16], f: &[i16; 16]) {
    let (f0, f8) = (ld8(at(f, 0)), ld8(at(f, 8)));
    for (i, out) in out.chunks_exact_mut(8).enumerate() {
        let x: &[i16; 38] = at(x, 8 * i);
        let mut s = (vdupq_n_s32(0x4000), vdupq_n_s32(0x4000));
        macro_rules! pairs {
            ($f:expr, $($k:literal $l:literal),*) => {
                $( s = mla8::<$l>(s, vaddq_s16(ld8(at(x, $k)), ld8(at(x, 30 - $k))), $f); )*
            };
        }
        pairs!(f0, 0 0, 1 1, 2 2, 3 3, 4 4, 5 5, 6 6);
        pairs!(f8, 8 0, 9 1, 10 2, 11 3, 12 4, 13 5, 14 6);
        s = mla8::<7>(s, ld8(at(x, 15)), f8);
        st8(at_mut(out, 0), vshrn_high_n_s32::<15>(vshrn_n_s32::<15>(s.0), s.1));
    }
}

/// The noise generator, eight steps at a time, output >> 3.
#[inline]
#[target_feature(enable = "neon")]
pub fn noise_fill(x: &mut [i16], seed: &mut i16) {
    let mut s = [0i16; 8];
    let (mut v, mut a, mut c) = (*seed as u16, 1u16, 0u16);
    for s in &mut s {
        v = v.wrapping_mul(31821).wrapping_add(13849);
        c = c.wrapping_mul(31821).wrapping_add(13849);
        a = a.wrapping_mul(31821);
        *s = v as i16;
    }
    let mut w = ld8(&s);
    for x in x.chunks_exact_mut(8) {
        st8(at_mut(x, 0), vshrq_n_s16::<3>(w));
        *seed = vgetq_lane_s16::<7>(w);
        w = vmlaq_n_s16(vdupq_n_s16(c as i16), w, a as i16);
    }
}
