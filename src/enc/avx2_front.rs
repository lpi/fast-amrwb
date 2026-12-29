//! AVX2 versions of the front end's kernels. A kernel that returns `None` or
//! `false` has seen a signal too loud for it: the scalar one takes over.

use super::filter::HighPass;
use super::front::*;
use super::lpc::{chebyshev, opposite, root, sum_diff, Az4, Residual, K_MAX, L_WINDOW, NC};
use super::ops::{join, l_add, mult, norm32, split, sub};
use super::vad::{level, Bank, BANDS, COEFF3, COEFF5_1, COEFF5_2, SCALE};
use super::vq::{Padded, Part, Second};
use super::vq_first::First;
use super::{avx2_isf, avx2_vad};
use crate::avx2::*;
use crate::dec::avx2_exc::interpolate_isp;
use crate::dec::kernels::M;
use crate::simd::{Avx2, Scalar};
use crate::tables::{FIR_DOWN1, HP50_A, HP50_B, VOGRID, VOLAG_H, VOLAG_L, VO_WINDOW};
use core::arch::x86_64::*;

// SAFETY of every call below: an `Avx2` value exists only on a CPU with AVX2 (simd.rs).
impl Front for Avx2 {
    #[inline(always)]
    fn input(self, pcm: &[i16; 320], mem: &mut [i16; 30], hp: &mut HighPass) -> [i16; L_NEW] {
        // SAFETY: as above.
        unsafe { input(pcm, mem, hp).unwrap_or_else(|| super::avx2_loud::input(pcm, mem, hp)) }
    }
    #[inline(always)]
    fn nearest<const N: usize, const LEN: usize>(self, x: &[i16; N], book: &'static Book<N, LEN>) -> (usize, i32) {
        // SAFETY: as above.
        unsafe { nearest_avx2(x, book) }.unwrap_or_else(|| Scalar.nearest(x, book))
    }
    #[inline(always)]
    fn survivors<const N: usize>(self, x: &Padded, book: &First<N>) -> [i16; SURVIVORS] {
        // SAFETY: as above.
        unsafe { book.nearest4_avx2(x) }.unwrap_or_else(|| Scalar.survivors(x, book))
    }
    #[inline(always)]
    fn second<const N: usize, A: Part, B: Part, C: Part>(self, s: &Second<N, A, B, C>, x: &Padded, kept: &[i16; SURVIVORS]) -> [i16; 4] {
        // SAFETY: as above.
        unsafe { s.best_avx2(x, kept) }.unwrap_or_else(|| Scalar.second(s, x, kept))
    }
    #[inline(always)]
    fn filter_bank(self, x: &[i16; 256], bank: &mut Bank) -> [i16; BANDS] {
        // SAFETY: as above.
        unsafe { filter_bank(x, bank, &mut Rows::none()) }
    }
    #[inline(always)]
    fn bank_and_levinson(self, x: &[i16; 256], bank: &mut Bank, r: &[(i16, i16); M + 1]) -> ([i16; BANDS], Option<[i16; M + 1]>) {
        // SAFETY: as above.
        let (levels, a) = unsafe { bank_and_levinson(x, bank, r) };
        (levels, a.unwrap_or_else(|| Scalar.levinson(r)))
    }
    #[inline(always)]
    fn isp_isf(self, isp: &[i16; M]) -> [i16; M] {
        // SAFETY: as above.
        unsafe { avx2_isf::isp_isf(isp) }.unwrap_or_else(|| Scalar.isp_isf(isp))
    }
    #[inline(always)]
    fn isf_isp(self, isf: &[i16; M]) -> [i16; M] {
        // SAFETY: as above.
        unsafe { avx2_isf::isf_isp(isf) }
    }
    #[inline(always)]
    fn dequant_46b(self, ind: &[i16; 7], isf: &mut [i16; M], past: &mut [i16; M]) {
        // SAFETY: as above.
        unsafe { avx2_isf::dequant_46b(ind, isf, past) }
    }
    #[inline(always)]
    fn dequant_36b(self, ind: &[i16; 5], isf: &mut [i16; M], past: &mut [i16; M]) {
        // SAFETY: as above.
        unsafe { avx2_isf::dequant_36b(ind, isf, past) }
    }
    #[inline(always)]
    fn snr(self, noise: &[i16; BANDS], level: &[i16; BANDS]) -> i32 {
        // SAFETY: as above.
        unsafe { avx2_vad::snr(noise, level) }
    }
    #[inline(always)]
    fn change(self, level: &[i16; BANDS], ave: &[i16; BANDS]) -> i16 {
        // SAFETY: as above.
        unsafe { avx2_vad::change(level, ave) }
    }
    #[inline(always)]
    fn approach(self, ave: &mut [i16; BANDS], level: &[i16; BANDS], alpha: i16) {
        // SAFETY: as above.
        unsafe { avx2_vad::approach(ave, level, alpha) }
    }
    #[inline(always)]
    fn follow(self, noise: &mut [i16; BANDS], old: &[i16; BANDS], up: i16, down: i16, step: i16) {
        // SAFETY: as above.
        unsafe { avx2_vad::follow(noise, old, up, down, step) }
    }
    #[inline(always)]
    fn lag_window(self, sums: &[i32; M], norm: u32, r: &mut [(i16, i16); M]) {
        // SAFETY: as above.
        unsafe { lag_window(sums, norm, r) }
    }
    #[inline(always)]
    fn lag_sums(self, x: &[i16; L_WINDOW]) -> [i32; M + 1] {
        // SAFETY: as above.
        unsafe { lag_sums(x) }
    }
    #[inline(always)]
    fn levinson(self, r: &[(i16, i16); M + 1]) -> Option<[i16; M + 1]> {
        // SAFETY: as above.
        unsafe { levinson(r) }.unwrap_or_else(|| Scalar.levinson(r))
    }
    #[inline(always)]
    fn az_isp(self, a: &[i16; M + 1], old: &[i16; M]) -> [i16; M] {
        // SAFETY: as above.
        unsafe { az_isp(a, old) }.unwrap_or_else(|| Scalar.az_isp(a, old))
    }
    #[inline(always)]
    fn int_isp(self, old: &[i16; M], new: &[i16; M]) -> Az4 {
        let mut az = [[0; M + 1]; 4];
        // SAFETY: as above.
        if !unsafe { interpolate_isp::<true>(old, new, &mut az) } {
            return Scalar.int_isp(old, new);
        }
        az
    }
}

/// Do all sums of squared differences to `book` stay below 2^30?
#[inline(always)]
fn near<const N: usize, const LEN: usize>(x: &[i16; N], book: &Book<N, LEN>) -> bool {
    const { assert!(LEN % (16 * N) == 0) };
    let d = x.iter().fold(0, |m, &v| m.max((v as i32).abs())) as i64 + book.peak as i64;
    N as i64 * d * d < 1 << 30
}
/// Half the distances of x (one value per vector) to sixteen entries: to the
/// entries 0..4 and 8..12, then to the others, as `packs` puts them in order.
#[inline]
#[target_feature(enable = "avx2")]
fn distance16<const N: usize>(q: &[__m256i; N], cols: &[i16]) -> (__m256i, __m256i) {
    let (a, b) = cols.split_at(8 * N);
    let diff = |k: usize| {
        let d = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld8(at(a, 8 * k))), ld8(at(b, 8 * k)));
        _mm256_sub_epi16(d, q[k])
    };
    let mut s = (_mm256_setzero_si256(), _mm256_setzero_si256());
    for k in (0..N).step_by(2) {
        let (t, u) = (diff(k), if k + 1 < N { diff(k + 1) } else { _mm256_setzero_si256() });
        let (l, h) = (_mm256_unpacklo_epi16(t, u), _mm256_unpackhi_epi16(t, u));
        s.0 = _mm256_add_epi32(s.0, _mm256_madd_epi16(l, l));
        s.1 = _mm256_add_epi32(s.1, _mm256_madd_epi16(h, h));
    }
    s
}

#[inline]
#[target_feature(enable = "avx2")]
fn nearest_avx2<const N: usize, const LEN: usize>(x: &[i16; N], book: &Book<N, LEN>) -> Option<(usize, i32)> {
    if !near(x, book) {
        return None;
    }
    let q = x.map(|v| _mm256_set1_epi16(v));
    // per lane the smallest distance and the first entry that has it
    let mut m = (_mm256_set1_epi32(i32::MAX), _mm256_set1_epi32(i32::MAX));
    let mut i = (_mm256_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11), _mm256_setr_epi32(4, 5, 6, 7, 12, 13, 14, 15));
    let mut best = i;
    for cols in book.cols.chunks_exact(16 * N) {
        let d = distance16(&q, cols);
        let lane = |d, m: &mut __m256i, i: &mut __m256i, best: &mut __m256i| {
            *best = _mm256_blendv_epi8(*best, *i, _mm256_cmpgt_epi32(*m, d));
            *m = _mm256_min_epi32(*m, d);
            *i = _mm256_add_epi32(*i, _mm256_set1_epi32(16));
        };
        lane(d.0, &mut m.0, &mut i.0, &mut best.0);
        lane(d.1, &mut m.1, &mut i.1, &mut best.1);
    }
    let min = min8u(_mm256_min_epu32(m.0, m.1)) as i32;
    // all lanes but the nearest out of reach
    let other = |m, best| _mm256_or_si256(best, _mm256_cmpgt_epi32(m, _mm256_set1_epi32(min)));
    let i = min8u(_mm256_min_epu32(other(m.0, best.0), other(m.1, best.1)));
    Some((i as usize, 2 * min))
}

/// The recursive half of an all-pass filter, from the last output `d` of the
/// call before: t[i] = x[i] - c * t[i - 1]. Takes x[i] * 2^15 + 2^15 - 1
/// and needs |x| + c < 2^15: then nothing saturates, as |c * t| < c + 1.
#[inline(always)]
fn pole(x: &[i32; 8], c: i16, d: &mut i16, t: &mut [i16; 8]) {
    let mut v = *d as i32;
    for (t, &x) in t.iter_mut().zip(x) {
        // x - floor(p / 2^15) = floor((x * 2^15 + 2^15 - 1 - p) / 2^15)
        v = x.wrapping_sub(c as i32 * v) >> 15;
        *t = v as i16;
    }
    *d = v as i16;
}
/// Coefficients c below 2^15 as `mulhi` wants them, 2 * c modulo 2^16, and where
/// that is a negative number.
#[derive(Clone, Copy)]
struct Coeff {
    c: __m128i,
    neg: __m128i,
}
impl Coeff {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(c: [i16; 8]) -> Self {
        let c = _mm_slli_epi16::<1>(ld8(&c));
        Self { c, neg: _mm_srai_epi16::<15>(c) }
    }
    /// mult(x, c)
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mult(&self, x: __m128i) -> __m128i {
        _mm_add_epi16(_mm_mulhi_epi16(x, self.c), _mm_and_si128(x, self.neg))
    }
    /// One step of all-pass filters side by side: the outputs, and in `t` the
    /// memory of each.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn allpass(&self, x: __m128i, t: &mut __m128i) -> __m128i {
        let old = *t;
        *t = _mm_subs_epi16(x, self.mult(old));
        _mm_adds_epi16(old, self.mult(*t))
    }
}
/// Half sum and half difference, rounded down.
#[inline]
#[target_feature(enable = "avx2")]
fn butterfly(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let half = _mm_srai_epi16::<1>(_mm_xor_si128(a, b));
    (_mm_add_epi16(half, _mm_and_si128(a, b)), _mm_sub_epi16(half, _mm_andnot_si128(a, b)))
}
#[inline]
#[target_feature(enable = "avx2")]
fn magnitude(v: __m128i) -> __m128i {
    _mm_min_epu16(_mm_abs_epi16(v), _mm_set1_epi16(i16::MAX))
}
/// Lanes of |v|, the lower or the upper four, added to s.
#[inline]
#[target_feature(enable = "avx2")]
fn abs_low(s: __m128i, v: __m128i) -> __m128i {
    _mm_add_epi32(s, _mm_cvtepu16_epi32(magnitude(v)))
}
#[inline]
#[target_feature(enable = "avx2")]
fn abs_high(s: __m128i, v: __m128i) -> __m128i {
    _mm_add_epi32(s, _mm_unpackhi_epi16(magnitude(v), _mm_setzero_si128()))
}

/// Sample n of the scalar version, where every filter halves its band's rate in
/// place, is in lane n mod 4 from the second stage on, n mod 8 from the third:
/// the filters of a stage are the lanes of one vector. The first stage has only
/// two filters: they run on their own, 32 samples ahead. The levels are summed a
/// quarter of a frame at a time. All of it mostly waits for its own last results, and so
/// do `rows`, which take turns with it: in pieces of less than a hundred instructions, as
/// a CPU does not look much further ahead for one that need not wait.
#[inline]
#[target_feature(enable = "avx2")]
fn filter_bank(x: &[i16; 256], bank: &mut Bank, rows: &mut Rows) -> [i16; BANDS] {
    let Bank { sub_level, data5: d5, data3: d3 } = bank;
    let z = _mm_setzero_si128();
    // the memories of the first stage, the last one of the frame before in front
    let (mut t0, mut t1) = ([0; 129], [0; 129]);
    (t0[0], t1[0]) = (d5[0][0], d5[0][1]);
    let (mut x0, mut x1) = ([0i32; 32], [0i32; 32]);
    let mut loud = false;
    let (c0, c1) = (Coeff::new([COEFF5_1; 8]), Coeff::new([COEFF5_2; 8]));
    const A: i16 = COEFF5_1;
    const B: i16 = COEFF5_2;
    let c2 = Coeff::new([A, A, B, B, A, A, B, B]);
    let mut m2 = ld4(&[d5[1][0], d5[2][0], d5[1][1], d5[2][1]]);
    // the lanes with 0 are finished; lane 3 is the branch without a filter
    let c3 = Coeff::new([A, 0, A, 0, B, 0, B, COEFF3]);
    let mut m3 = ld8(&[d5[3][0], 0, d5[4][0], 0, d5[3][1], 0, d5[4][1], d3[0]]);
    // from here on only the lanes 0, 4 and 6 count, then 0 and 1
    let c45 = Coeff::new([COEFF3; 8]);
    let mut m4 = ld8(&[d3[1], 0, 0, 0, d3[2], 0, d3[3], 0]);
    let mut m5 = ld8(&[d3[4], d3[5], 0, 0, 0, 0, 0, 0]);
    // sums of |x|: every fourth sample from 1, every eighth from 0..4 and 4..8,
    // every 16th from 4..8 and 12..16, every 32nd from 0 and 8, from 16 and 24
    let mut sum = [z; 7];
    let mut first = sum;
    // the first stage for the samples 32 n.. and the others for those 32 before them
    for n in 0..9 {
        if n % 2 == 0 && n < 8 {
            let mut peak = _mm256_setzero_si256();
            for i in 0..4 {
                let v = ld16(at(x, 32 * n + 16 * i));
                // x >> 1 in the upper 17 bits, ones below
                let ones = _mm256_set1_epi32(0x7fff);
                let e = _mm256_or_si256(_mm256_srai_epi32::<2>(_mm256_slli_epi32::<16>(v)), ones);
                let o = _mm256_or_si256(_mm256_srai_epi32::<2>(v), ones);
                peak = _mm256_max_epu32(peak, _mm256_abs_epi32(e));
                st8w(at_mut(&mut x0, 8 * i), e);
                st8w(at_mut(&mut x1, 8 * i), o);
            }
            loud = max8u(peak) >= (32767 - A as u32) << 15;
        }
        // eight outputs of both filters of the first stage
        macro_rules! poles {
            ($part:literal) => {
                if n < 8 {
                    let (i, j) = (n % 2 * 16 + $part * 8, 16 * n + $part * 8 + 1);
                    let t: &mut [i16; 8] = at_mut(&mut t0, j);
                    if loud {
                        keep_branch();
                        let v = &mut d5[0][0];
                        for (t, &x) in t.iter_mut().zip(&x0[i..]) {
                            *v = sub((x >> 15) as i16, mult(A, *v));
                            *t = *v;
                        }
                    } else {
                        pole(at(&x0, i), A, &mut d5[0][0], t);
                    }
                    // halved samples are at most 2^14 in size
                    const { assert!(COEFF5_2 < 1 << 14) };
                    pole(at(&x1, i), B, &mut d5[0][1], at_mut(&mut t1, j));
                }
            };
        }
        let on = n > 0;
        let i = 16 * n.saturating_sub(1);
        // stage 1: 32 outputs, in order as stage 2 wants them, four a step
        let half = |t0: &[i16; 129], t1: &[i16; 129], j: usize| {
            let a = _mm_adds_epi16(ld8(at(t0, j)), c0.mult(ld8(at(t0, j + 1))));
            let b = _mm_adds_epi16(ld8(at(t1, j)), c1.mult(ld8(at(t1, j + 1))));
            let (l, h) = butterfly(a, b);
            (_mm_unpacklo_epi16(l, h), _mm_unpackhi_epi16(l, h))
        };
        let mut two = |x: __m128i| {
            let u = _mm_subs_epi16(x, c2.mult(m2));
            let v = _mm_subs_epi16(_mm_unpackhi_epi64(x, x), c2.mult(u));
            let (old, new) = (_mm_unpacklo_epi64(m2, u), _mm_unpacklo_epi64(u, v));
            m2 = v;
            _mm_adds_epi16(old, c2.mult(new))
        };
        let ((mut y0, mut y1), (mut y2, mut y3)) = ((z, z), (z, z));
        if on {
            let a = half(&t0, &t1, i);
            (y0, y1) = (two(a.0), two(a.1));
        }
        rows.sum::<0>();
        poles!(0);
        rows.reflect::<0>();
        if on {
            let b = half(&t0, &t1, i + 8);
            (y2, y3) = (two(b.0), two(b.1));
        }
        rows.update::<0>();
        // the lanes 0 and 1 of the steps with their lanes 2 and 3
        let mut pairs = |a: __m128i, b: __m128i| {
            let (a, b) = (_mm_castsi128_ps(a), _mm_castsi128_ps(b));
            let (l, h) = (_mm_shuffle_ps::<0b10_00_10_00>(a, b), _mm_shuffle_ps::<0b11_01_11_01>(a, b));
            let (l, h) = butterfly(_mm_castps_si128(l), _mm_castps_si128(h));
            sum[0] = _mm_add_epi32(sum[0], _mm_srli_epi32::<16>(magnitude(l)));
            (_mm_unpacklo_epi32(l, h), _mm_unpackhi_epi32(l, h))
        };
        let (a, b) = if on { (pairs(y0, y1), pairs(y2, y3)) } else { ((z, z), (z, z)) };
        // stage 3, eight samples a step; two steps make one of stage 4
        let mut four = |a: __m128i, b: __m128i| {
            let mut one = |a| _mm_blend_epi16::<0b1000>(c3.allpass(a, &mut m3), a);
            let (y0, y1) = (one(a), one(b));
            let (l, h) = butterfly(_mm_unpacklo_epi64(y0, y1), _mm_unpackhi_epi64(y0, y1));
            sum[1] = abs_high(abs_low(sum[1], l), l);
            sum[2] = abs_high(abs_low(sum[2], h), h);
            let (l, h) = (_mm_unpacklo_epi64(l, h), c45.allpass(_mm_unpackhi_epi64(l, h), &mut m4));
            let (l, h) = butterfly(l, h);
            sum[3] = abs_high(sum[3], l);
            sum[4] = abs_high(sum[4], h);
            _mm_unpacklo_epi16(l, h)
        };
        let l = if on { four(a.0, a.1) } else { z };
        rows.sum::<1>();
        poles!(1);
        rows.reflect::<1>();
        if on {
            let h = four(b.0, b.1);
            let (l, h) = butterfly(l, c45.allpass(h, &mut m5));
            sum[5] = abs_low(sum[5], l);
            sum[6] = abs_low(sum[6], h);
        }
        rows.update::<1>();
        if n == 2 {
            first = sum;
        }
    }
    let mut m = [0i16; 8];
    st8(&mut m, m2);
    [d5[1][0], d5[2][0], d5[1][1], d5[2][1], ..] = m;
    st8(&mut m, m3);
    [d5[3][0], _, d5[4][0], _, d5[3][1], _, d5[4][1], d3[0]] = m;
    st8(&mut m, m4);
    [d3[1], _, _, _, d3[2], _, d3[3], _] = m;
    st8(&mut m, m5);
    [d3[4], d3[5], ..] = m;

    // which sum and lane; the lowest twelfth of the rate has all four lanes
    let mut s = [[0i32; 4]; 14];
    for (i, (&f, &a)) in first.iter().zip(&sum).enumerate() {
        st4w(&mut s[2 * i], _mm_slli_epi32::<1>(f));
        st4w(&mut s[2 * i + 1], _mm_slli_epi32::<1>(_mm_sub_epi32(a, f)));
    }
    s[0][0] = s[0].iter().sum();
    s[1][0] = s[1].iter().sum();
    const WHERE: [(usize, usize); BANDS] = [(5, 0), (6, 0), (6, 1), (5, 1), (4, 0), (3, 0), (3, 2), (4, 2), (1, 2), (1, 3), (2, 3), (0, 0)];
    core::array::from_fn(|b| {
        let (i, lane) = WHERE[b];
        level(s[2 * i][lane], s[2 * i + 1][lane], &mut sub_level[b], SCALE[b])
    })
}

/// Coefficients of a Chebyshev series, twice as large as [`chebyshev`] has them.
type Series = [__m256i; NC + 1];
#[inline]
#[target_feature(enable = "avx2")]
fn series(f: &[i16; NC + 1]) -> Series {
    f.map(|f| _mm256_set1_epi32((f as i32) << 13))
}
/// `chebyshev` at eight points for each of K, of series f[k] with n[k] + 1 coefficients:
/// step by step side by side, as each waits for its own last step. The b are held times
/// two: what it does to keep them in 31 bits comes for free. They are even also without that.
#[inline]
#[target_feature(enable = "avx2")]
fn chebyshev8<const K: usize>(x: [__m256i; K], f: [&Series; K], n: [usize; K]) -> [__m256i; K] {
    let (low, high) = (x.map(|x| _mm256_and_si256(x, _mm256_set1_epi32(0xffff))), x.map(|x| _mm256_slli_epi32::<16>(x)));
    // b * x / 2^16, rounded down
    let mul = |b, k: usize| {
        // the lower half of b, halved: a positive number of 15 bits
        let l = _mm256_srai_epi32::<15>(_mm256_madd_epi16(_mm256_srli_epi16::<1>(b), low[k]));
        _mm256_add_epi32(_mm256_madd_epi16(b, high[k]), l)
    };
    let mut b2 = f.map(|f| f[0]);
    let mut b1: [__m256i; K] = core::array::from_fn(|k| _mm256_add_epi32(_mm256_slli_epi32::<2>(mul(b2[k], k)), f[k][1]));
    for i in 2..NC {
        for k in 0..K {
            if i < n[k] {
                let t = _mm256_add_epi32(_mm256_slli_epi32::<2>(mul(b1[k], k)), _mm256_sub_epi32(f[k][i], b2[k]));
                b2[k] = b1[k];
                b1[k] = t;
            }
        }
    }
    core::array::from_fn(|k| {
        let t = _mm256_add_epi32(_mm256_slli_epi32::<1>(mul(b1[k], k)), _mm256_srai_epi32::<1>(f[k][n[k]]));
        // times 64, saturated, then the upper half
        let t = _mm256_srai_epi32::<10>(_mm256_sub_epi32(t, b2[k]));
        _mm256_max_epi32(_mm256_min_epi32(t, _mm256_set1_epi32(32767)), _mm256_set1_epi32(-32767))
    })
}
/// The lower halves of the lanes as numbers.
#[inline]
#[target_feature(enable = "avx2")]
fn low16(v: __m256i) -> __m256i {
    _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v))
}
/// Product of numbers of 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn mul16(a: __m256i, b: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_and_si256(a, _mm256_set1_epi32(0xffff)), b)
}
/// `root` for eight pairs of points of each series.
#[inline]
#[target_feature(enable = "avx2")]
fn roots(f: &[Series; 2], mut low: [(__m256i, __m256i); 2], mut high: [(__m256i, __m256i); 2]) -> [__m256i; 2] {
    for _ in 0..2 {
        let x: [__m256i; 2] = core::array::from_fn(|p| _mm256_add_epi32(_mm256_srai_epi32::<1>(low[p].0), _mm256_srai_epi32::<1>(high[p].0)));
        let y = chebyshev8(x, [&f[0], &f[1]], [NC, NC - 1]);
        for p in 0..2 {
            // not `opposite`
            let same = _mm256_cmpgt_epi32(mul16(low[p].1, y[p]), _mm256_setzero_si256());
            high[p] = (pick32(same, high[p].0, x[p]), pick32(same, high[p].1, y[p]));
            low[p] = (pick32(same, x[p], low[p].0), pick32(same, y[p], low[p].1));
        }
    }
    [between(low[0], high[0]), between(low[1], high[1])]
}
/// The last step of `root`: where the line from one point to the other meets zero.
#[inline]
#[target_feature(enable = "avx2")]
fn between(low: (__m256i, __m256i), high: (__m256i, __m256i)) -> __m256i {
    let x = low16(_mm256_sub_epi32(high.0, low.0));
    let y = low16(_mm256_sub_epi32(high.1, low.1));
    let m = _mm256_min_epi32(_mm256_abs_epi32(y), _mm256_set1_epi32(32767));
    // 14 - log2(m) is the scalar's `exp`. With y = 0 both values are 0, as there is a
    // root between them: whatever q is then, d is 0 and the root the lower point
    let log = _mm256_sub_epi32(_mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(m))), _mm256_set1_epi32(127));
    let m = _mm256_sllv_epi32(m, _mm256_sub_epi32(_mm256_set1_epi32(14), log));
    // 16383 * 2^15 / m, rounded down. That number and m are exact, the quotient is
    // rounded: it can reach the next integer but not pass it
    let n = _mm256_set1_epi32(16383 << 15);
    let q = _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(n), _mm256_cvtepi32_ps(m)));
    let q = _mm256_add_epi32(q, _mm256_srai_epi32::<31>(_mm256_sub_epi32(n, _mm256_mullo_epi32(q, m))));
    let q = _mm256_srav_epi32(_mm256_mullo_epi32(x, q), _mm256_add_epi32(log, _mm256_set1_epi32(19 - 14)));
    // truncated to 16 bits, then with the sign of y
    let q = low16(_mm256_sign_epi32(q, y));
    let d = low16(_mm256_srai_epi32::<10>(mul16(low.1, q)));
    let r = _mm256_sub_epi32(low.0, d);
    _mm256_max_epi32(_mm256_min_epi32(r, _mm256_set1_epi32(32767)), _mm256_set1_epi32(-32768))
}

/// Points of the search grid.
const GRID: usize = VOGRID.len();
/// Bit j: a root of the series lies between the grid points j - 1 and j.
#[inline]
#[target_feature(enable = "avx2")]
fn crossings(y: &[i32; 128]) -> u128 {
    let z = _mm256_setzero_si256();
    let (mut p, mut n) = (0u128, 0u128);
    for (i, y) in y.chunks_exact(32).enumerate() {
        let v = |i: usize| ld8w(at(y, 8 * i));
        let v = _mm256_packs_epi16(_mm256_packs_epi32(v(0), v(1)), _mm256_packs_epi32(v(2), v(3)));
        // octets saturate and keep their sign; the groups of four are in turns
        let v = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        p |= (_mm256_movemask_epi8(_mm256_cmpgt_epi8(v, z)) as u32 as u128) << (32 * i);
        n |= (_mm256_movemask_epi8(v) as u32 as u128) << (32 * i);
    }
    !(p & p << 1 | n & n << 1) & ((1 << GRID) - 2)
}

/// A root between two grid points of its own series depends on nothing but
/// these: all of them are found at once, with the value of the other series
/// there. Only a root right behind one of the other series, whose upper point
/// is that root, is left for the search in order. `None` for a series with more
/// than eight crossings.
#[inline]
#[target_feature(enable = "avx2")]
fn az_isp(a: &[i16; M + 1], old: &[i16; M]) -> Option<[i16; M]> {
    const NONE: u8 = 255;
    let f = sum_diff(a);
    let s = [series(&f[0]), series(&f[1])];
    // zeros behind the grid
    let mut grid = zeros8w::<32>();
    let (grid, _) = grid.as_flattened_mut().as_chunks_mut::<128>();
    let points = |j: usize| _mm256_cvtepi16_epi32(ld8(at(&VOGRID, j)));
    const { assert!(GRID > 96 && GRID <= 104) };
    for j in [0, 32, 64] {
        let x: [__m256i; 4] = core::array::from_fn(|i| points(j + 8 * i));
        for (p, grid) in grid.iter_mut().enumerate() {
            for (i, y) in chebyshev8(x, [&s[p]; 4], [NC - p; 4]).into_iter().enumerate() {
                st8w(at_mut(grid, j + 8 * i), y);
            }
        }
    }
    let y = chebyshev8([points(GRID - 8); 2], [&s[0], &s[1]], [NC, NC - 1]);
    for (grid, y) in grid.iter_mut().zip(y) {
        st8w(at_mut(grid, GRID - 8), y);
    }
    let mut place = [[NONE; 9]; 2];
    let (mut x, mut y) = ([[0i32; 8]; 2], [[0i32; 8]; 2]);
    let mut around = [[[0i32; 8]; 4]; 2];
    for p in 0..2 {
        let mut m = crossings(&grid[p]);
        let at_grid = &mut around[p];
        for i in 0..8 {
            // the spare lanes take the first interval
            let j = if m != 0 { m.trailing_zeros() as usize } else { NONE as usize };
            place[p][i] = j as u8;
            m &= m.wrapping_sub(1);
            let j = if j < GRID { j } else { 1 };
            at_grid[0][i] = VOGRID[j] as i32;
            at_grid[1][i] = grid[p][j];
            at_grid[2][i] = VOGRID[j - 1] as i32;
            at_grid[3][i] = grid[p][j - 1];
        }
        if m != 0 {
            return None;
        }
    }
    let g = |i: usize| [(ld8w(&around[0][i]), ld8w(&around[0][i + 1])), (ld8w(&around[1][i]), ld8w(&around[1][i + 1]))];
    let r = roots(&s, g(0), g(2));
    let other = chebyshev8(r, [&s[1], &s[0]], [NC - 1, NC]);
    for p in 0..2 {
        st8w(&mut x[p], r[p]);
        st8w(&mut y[p], other[p]);
    }

    let mut isp = [0i16; M];
    let (mut nf, mut ip, mut from) = (0, 0, 1);
    let mut next = [0; 2];
    loop {
        // the next root between two grid points
        let mut i = next[ip];
        while (place[ip][i & 7] as usize) < from && i < 8 {
            i += 1;
        }
        let j = place[ip][i];
        if j == NONE {
            return Some(*old);
        }
        next[ip] = i + 1;
        from = j as usize;
        let (mut xr, mut yr) = (x[ip][i & 7] as i16, y[ip][i & 7] as i16);
        loop {
            isp[nf & 15] = xr;
            nf += 1;
            if nf == M - 1 {
                isp[M - 1] = a[M] << 3;
                return Some(isp);
            }
            ip ^= 1;
            from += 1;
            if from >= GRID {
                return Some(*old);
            }
            // and those right behind one
            let low = (VOGRID[from], grid[ip][from] as i16);
            if !opposite(low.1, yr) {
                from += 1;
                break;
            }
            keep_branch();
            xr = root(&f[ip], NC - ip, low, (xr, yr));
            yr = chebyshev(xr, &f[ip ^ 1], NC - (ip ^ 1));
        }
    }
}

/// The taps of the four phases of the decimator, two zeros behind each.
static DOWN: [[i16; 32]; 4] = {
    let mut c = [[0; 32]; 4];
    let mut f = 0;
    while f < 4 {
        let (mut i, mut sum) = (0, 0);
        while i < 30 {
            c[f][i] = FIR_DOWN1[f][i];
            sum += (c[f][i] as i64).abs();
            i += 1;
        }
        // no sum of the scalar version saturates before its output does
        assert!(sum * 32768 + 0x2000 < 1 << 31);
        f += 1;
    }
    c
};
/// Outputs, rounded up to whole blocks.
pub const L_BLOCKS: usize = 272;
/// The history, the frame, and silence behind it.
#[inline]
#[target_feature(enable = "avx2")]
pub fn padded(pcm: &[i16; 320], mem: &[i16; 30]) -> [[i16; 16]; 25] {
    let mut r = zeros16();
    let x = r.as_flattened_mut();
    x[..30].copy_from_slice(mem);
    copy16(&mut x[30..350], pcm);
    r
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn taps() -> [[__m256i; 2]; 4] {
    core::array::from_fn(|f| [ld16(at(&DOWN[f], 0)), ld16(at(&DOWN[f], 16))])
}
/// Block m of `decim`'s outputs, not saturated.
#[inline]
#[target_feature(enable = "avx2")]
pub fn decim8(x: &[i16; 400], c: &[[__m256i; 2]; 4], m: usize) -> __m256i {
    let four = |o: usize| {
        let x: &[i16; 48] = at(x, o);
        let one = |f: usize, o: usize| {
            let x: &[i16; 32] = at(x, o);
            _mm256_add_epi32(_mm256_madd_epi16(c[f][0], ld16(at(x, 0))), _mm256_madd_epi16(c[f][1], ld16(at(x, 16))))
        };
        _mm256_hadd_epi32(_mm256_hadd_epi32(one(0, 0), one(1, 1)), _mm256_hadd_epi32(one(2, 2), one(3, 3)))
    };
    let (a, b) = (four(10 * m + 1), four(10 * m + 6));
    let s = _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
    _mm256_srai_epi32::<14>(_mm256_add_epi32(s, _mm256_set1_epi32(0x2000)))
}
/// Eight outputs at a time, two of each phase. The recursion of the high pass runs
/// on y / 2 and has the rest of its sum ready: a sample is one multiply and one
/// shift behind the last. `None`, and nothing changed, where the decimator or y would
/// saturate: below that one exact sum serves for what is loud too (`low_band_quiet`).
#[inline]
#[target_feature(enable = "avx2")]
fn input(pcm: &[i16; 320], mem: &mut [i16; 30], hp: &mut HighPass) -> Option<[i16; L_NEW]> {
    // of y / 2
    const LIM: u32 = (1 << 29) - 1;
    // the state in halves; what has not been saturated is even
    if hp.y1.unsigned_abs() > 2 * LIM || hp.y2.unsigned_abs() > 2 * LIM || (hp.y1 | hp.y2) & 1 != 0 {
        return None;
    }
    let (x, c) = (padded(pcm, mem), taps());
    const { assert!(HP50_B[0] == HP50_B[2] && HP50_B[1] == -2 * HP50_B[0]) };
    // 2^12 * (4 * feed-forward half + 1)
    let b0 = _mm256_set1_epi64x((4 * HP50_B[0] as i64) << 12);
    let mut last = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, hp.x1 as i32, hp.x0 as i32);
    let mut peak = _mm256_abs_epi32(last);
    let mut x_end = last;
    // the last output, and the part of the next one that is known
    let mut state = ((hp.y1 >> 1) as i64, (hp.y2 >> 1) as i64 * HP50_A[2] as i64);
    let mut y = zeros8w::<{ L_BLOCKS / 8 }>();
    for (m, y) in y.iter_mut().enumerate() {
        // a sample that would saturate is past the limit
        let v = decim8(at(x.as_flattened(), 0), &c, m);
        peak = _mm256_max_epi32(peak, _mm256_abs_epi32(v));
        let mid = _mm256_permute2x128_si256::<0x21>(last, v);
        let (p1, p2) = (_mm256_alignr_epi8::<12>(v, mid), _mm256_alignr_epi8::<8>(v, mid));
        last = v;
        let d = _mm256_sub_epi32(_mm256_add_epi32(v, p2), _mm256_add_epi32(p1, p1));
        let (l, h) = halves(d);
        let part = |d| _mm256_add_epi64(_mm256_mul_epi32(_mm256_cvtepi32_epi64(d), b0), _mm256_set1_epi64x(1 << 12));
        let mut f = [0i64; 8];
        st4q(at_mut(&mut f, 0), part(l));
        st4q(at_mut(&mut f, 4), part(h));
        state = recurse::<{ HP50_A[1] as i64 }, { HP50_A[2] as i64 }>(state, &f, y);
        if m == 256 / 8 - 1 {
            x_end = last;
        }
    }
    let y = y.as_flattened();
    let mut out = [0i16; L_BLOCKS];
    let mut top = _mm256_setzero_si256();
    for (out, y) in out.chunks_exact_mut(16).zip(y.chunks_exact(16)) {
        let (l, h) = (ld8w(at(y, 0)), ld8w(at(y, 8)));
        top = _mm256_max_epu32(top, _mm256_max_epu32(_mm256_abs_epi32(l), _mm256_abs_epi32(h)));
        let r = |v| _mm256_srai_epi32::<13>(_mm256_add_epi32(v, _mm256_set1_epi32(1 << 12)));
        st16(at_mut(out, 0), _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(r(l), r(h))));
    }
    // An output past the limit is seen: the first one is below 2^32 - 2^29 in size
    // and cannot wrap to a small one.
    if max8u(peak) > i16::MAX as u32 || max8u(top) > LIM {
        return None;
    }
    let mut e = [0i32; 8];
    st8w(&mut e, x_end);
    *hp = HighPass { y1: 2 * y[255], y2: 2 * y[254], x0: e[7] as i16, x1: e[6] as i16 };
    mem.copy_from_slice(&pcm[290..]);
    Some(*out.first_chunk().unwrap())
}

/// `lpc::lag_window`
#[inline]
#[target_feature(enable = "avx2")]
fn lag_window(sums: &[i32; M], norm: u32, r: &mut [(i16, i16); M]) {
    /// H with nothing; L with nothing; nothing with H.
    static LAGS: [[i32; M]; 3] = {
        let mut t = [[0; M]; 3];
        let mut i = 0;
        while i < M {
            (t[0][i], t[1][i], t[2][i]) = (two(VOLAG_H[i], 0), two(VOLAG_L[i], 0), two(0, VOLAG_H[i]));
            i += 1;
        }
        t
    };
    let mut out = [0i16; 2 * M];
    for i in [0, 8] {
        let l = _mm256_sll_epi32(ld8w(at(sums, i)), _mm_cvtsi32_si128(norm as i32));
        // the upper and the lower half of each
        let hl = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi32::<15>(l), _mm256_set1_epi32(0xffff)),
            _mm256_srli_epi32::<1>(_mm256_slli_epi32::<17>(l)),
        );
        let part = |t: usize| _mm256_madd_epi16(hl, ld8w(at(&LAGS[t], i)));
        let low = _mm256_add_epi32(_mm256_srai_epi32::<15>(part(1)), _mm256_srai_epi32::<15>(part(2)));
        // twice the sum: its upper half, then its lower one over 2
        let s = _mm256_add_epi32(part(0), low);
        let high = _mm256_srli_epi32::<16>(_mm256_slli_epi32::<1>(s));
        st16(at_mut(&mut out, 2 * i), _mm256_or_si256(high, _mm256_slli_epi32::<16>(_mm256_and_si256(s, _mm256_set1_epi32(0x7fff)))));
    }
    for (r, v) in r.iter_mut().zip(out.chunks_exact(2)) {
        *r = (v[0], v[1]);
    }
}

/// Sums modulo 2^32, so any signal will do.
#[inline]
#[target_feature(enable = "avx2")]
fn lag_sums(x: &[i16; L_WINDOW]) -> [i32; M + 1] {
    // zeros behind it
    let mut y = zeros16::<{ L_WINDOW / 16 + 2 }>();
    let y = y.as_flattened_mut();
    let mut sum = _mm256_setzero_si256();
    let blocks = y.chunks_exact_mut(16).zip(x.chunks_exact(16)).zip(VO_WINDOW.chunks_exact(16));
    for ((y, x), w) in blocks {
        let v = _mm256_mulhrs_epi16(ld16(at(x, 0)), ld16(at(w, 0)));
        st16(at_mut(y, 0), v);
        // each square / 2^7 rounded down: the seven bits of both off the sum
        let low = _mm256_and_si256(_mm256_mullo_epi16(v, v), _mm256_set1_epi16(127));
        let s = _mm256_sub_epi32(_mm256_madd_epi16(v, v), _mm256_madd_epi16(low, _mm256_set1_epi16(1)));
        sum = _mm256_add_epi32(sum, _mm256_srli_epi32::<7>(s));
    }
    let shift = 4 - (norm32((16i32 << 16).wrapping_add(sum8(sum))) >> 1);
    if shift > 0 {
        let down = _mm256_set1_epi16(1 << (15 - shift));
        for y in y[..L_WINDOW].chunks_exact_mut(16) {
            let y = at_mut(y, 0);
            st16(y, _mm256_mulhrs_epi16(ld16(y), down));
        }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lags<const N: usize>(y: &[i16; L_WINDOW + 32], from: usize) -> [__m256i; N] {
        let mut s = [_mm256_setzero_si256(); N];
        for i in (0..L_WINDOW).step_by(16) {
            let later: &[i16; 32] = at(y, i + from);
            let v = ld16(at(y, i));
            for (k, s) in s.iter_mut().enumerate() {
                *s = _mm256_add_epi32(*s, _mm256_madd_epi16(v, ld16(at(later, k))));
            }
        }
        s
    }
    let mut r = [0; M + 1];
    let (a, b) = (lags::<9>(at(y, 0), 0), lags::<8>(at(y, 0), 9));
    for (r, s) in r.iter_mut().zip(a.into_iter().chain(b)) {
        *r = sum8(s);
    }
    r
}

/// A number h * 2^15 + l by its halves, as the factor of numbers v = vh * 2^15 + vl
/// held as the 16-bit pairs (vl, vh).
#[derive(Clone, Copy)]
struct Half {
    h_vh: __m256i,
    h_vl: __m256i,
    l_vh: __m256i,
}
impl Half {
    /// Lanes with h, and with l, in their upper halves.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(h: __m256i, l: __m256i) -> Self {
        Self { h_vh: h, h_vl: _mm256_srli_epi32::<16>(h), l_vh: l }
    }
    /// Half of `mul_32`
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mul(&self, v: __m256i) -> __m256i {
        let a = _mm256_srai_epi32::<15>(_mm256_madd_epi16(v, self.h_vl));
        let b = _mm256_srai_epi32::<15>(_mm256_madd_epi16(v, self.l_vh));
        _mm256_add_epi32(_mm256_madd_epi16(v, self.h_vh), _mm256_add_epi32(a, b))
    }
}
/// v below 2^30 in size as the pair (v mod 2^15, v / 2^15).
#[inline]
#[target_feature(enable = "avx2")]
fn pair(v: __m256i) -> __m256i {
    _mm256_add_epi32(v, _mm256_and_si256(v, _mm256_set1_epi32(!0x7fff)))
}
/// The scalar recursion, a row at a time. Coefficients are kept halved, which
/// drops the bit that is always 0. b is a backwards, as the next row needs it:
/// b[j] = a[i - j], so that it moves on by one lane a row.
struct Rows<'a> {
    r: &'a [(i16, i16); M + 1],
    // r[1..] backwards; what is behind r[1] meets zeros
    rh: [i32; 2 * M],
    rl: [i32; 2 * M],
    rest: Residual,
    a: [__m256i; 2],
    b: [__m256i; 2],
    /// Did no sum leave 32 bits? `worst` is the largest sum of |p| / 16, each rounded
    /// down: twice the sum of the |p| has to stay below 2^31. `top` is the largest
    /// halved coefficient.
    top: __m256i,
    worst: i32,
    /// The next row; none is left from M + 1 on.
    i: usize,
    stable: bool,
    /// Between the parts of a row: is there one, its sum with `worst`, `pair` of `a` and `b`,
    /// the reflection.
    on: bool,
    s: i64,
    x: [__m256i; 2],
    y: [__m256i; 2],
    t: i32,
}
impl<'a> Rows<'a> {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(r: &'a [(i16, i16); M + 1]) -> Self {
        let (mut rh, mut rl) = ([0i32; 2 * M], [0i32; 2 * M]);
        for (j, r) in r[1..].iter().enumerate() {
            rh[M - 1 - j] = (r.0 as i32) << 16;
            rl[M - 1 - j] = (r.1 as i32) << 16;
        }
        let zero = _mm256_setzero_si256();
        let mut rest = Residual::new(r[0]);
        let t = rest.reflection(join(r[1].0, r[1].1));
        rest.shrink(split(t));
        let a = [_mm256_zextsi128_si256(_mm_cvtsi32_si128(t >> 5)), zero];
        Self { r, rh, rl, rest, a, b: a, top: zero, worst: 0, i: 2, stable: true, on: false, s: 0, x: [zero; 2], y: [zero; 2], t: 0 }
    }
    /// No rows at all.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn none() -> Self {
        static ANY: [(i16, i16); M + 1] = [(1 << 14, 0); M + 1];
        Rows { i: M + 1, ..Rows::new(&ANY) }
    }
    /// The first part of a row: a[1..] with r[i - 1], r[i - 2], ... `SITE` is another
    /// number for each call in the source, so that all are inlined.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sum<const SITE: usize>(&mut self) {
        self.on = self.i <= M;
        if !self.on {
            return;
        }
        let o = M + 1 - self.i;
        (self.x, self.y) = (self.a.map(|a| pair(a)), self.b.map(|b| pair(b)));
        let p: [__m256i; 2] = core::array::from_fn(|v| Half::new(ld8w(at(&self.rh, o + 8 * v)), ld8w(at(&self.rl, o + 8 * v))).mul(self.x[v]));
        let size = |p| _mm256_srli_epi32::<4>(_mm256_abs_epi32(p));
        let s = _mm256_hadd_epi32(_mm256_add_epi32(p[0], p[1]), _mm256_add_epi32(size(p[0]), size(p[1])));
        let (l, h) = halves(s);
        let s = _mm_add_epi32(l, h);
        self.s = _mm_cvtsi128_si64(_mm_hadd_epi32(s, s));
    }
    /// The second one: the reflection, and what is left after it.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn reflect<const SITE: usize>(&mut self) {
        if !self.on {
            return;
        }
        let (i, s) = (self.i, self.s);
        self.worst = self.worst.max((s >> 32) as i32);
        let t0 = (s as i32).wrapping_mul(2);
        // The sign is as good as random: it goes around `reflection`, which would branch.
        let t0 = l_add(t0.wrapping_shl(4), join(self.r[i].0, self.r[i].1));
        let sign = ahead(-((t0 > 0) as i64)) as i32;
        let turn = |v: i32| (v ^ sign).wrapping_sub(sign);
        self.t = turn(self.rest.reflection(turn(t0)));
        let k = split(self.t);
        if k.0.saturating_abs() > K_MAX {
            (self.stable, self.on, self.i) = (false, false, M + 1);
            return;
        }
        self.rest.shrink(k);
    }
    /// The third one: the new coefficients.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn update<const SITE: usize>(&mut self) {
        static LAST: [i32; 2 * M] = {
            let mut x = [0; 2 * M];
            x[M - 1] = -1;
            x
        };
        if !self.on {
            return;
        }
        let (i, k) = (self.i, split(self.t));
        self.i = i + 1;
        let k = Half::new(_mm256_set1_epi32((k.0 as i32) << 16), _mm256_set1_epi32((k.1 as i32) << 16));
        let new = _mm256_set1_epi32(self.t >> 5);
        let mut before = new;
        for v in 0..2 {
            let next = _mm256_add_epi32(self.a[v], k.mul(self.y[v]));
            let back = _mm256_add_epi32(self.b[v], k.mul(self.x[v]));
            self.top = _mm256_max_epu32(self.top, _mm256_abs_epi32(next));
            self.a[v] = _mm256_or_si256(next, _mm256_and_si256(new, ld8w(at(&LAST, M - i + 8 * v))));
            self.b[v] = _mm256_alignr_epi8::<12>(back, _mm256_permute2x128_si256::<0x21>(before, back));
            before = back;
        }
    }
    /// After the last row. `None` if a sum could have saturated: only without that is
    /// it true that the filter is not stable.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn end(&self) -> Option<Option<[i16; M + 1]>> {
        if self.worst > (1 << 26) - 16 || max8u(self.top) >= 1 << 30 {
            return None;
        }
        if !self.stable {
            return Some(None);
        }
        let mut out = [4096; M + 1];
        // round(a * 4), whose first shift wraps
        let [l, h] = self.a.map(|a| {
            let a = _mm256_srai_epi32::<15>(_mm256_slli_epi32::<2>(a));
            _mm256_srai_epi32::<1>(_mm256_add_epi32(a, _mm256_set1_epi32(1)))
        });
        st16(at_mut(&mut out, 1), _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(l, h)));
        Some(Some(out))
    }
}
#[inline]
#[target_feature(enable = "avx2")]
fn levinson(r: &[(i16, i16); M + 1]) -> Option<Option<[i16; M + 1]>> {
    let mut rows = Rows::new(r);
    for _ in 2..=M {
        rows.sum::<2>();
        rows.reflect::<2>();
        rows.update::<2>();
    }
    rows.end()
}
/// The rows and the filter bank, which take turns: two rows with each of nine pieces.
#[inline]
#[target_feature(enable = "avx2")]
fn bank_and_levinson(x: &[i16; 256], bank: &mut Bank, r: &[(i16, i16); M + 1]) -> ([i16; BANDS], Option<Option<[i16; M + 1]>>) {
    const { assert!(M - 1 <= 18) };
    let mut rows = Rows::new(r);
    let levels = filter_bank(x, bank, &mut rows);
    (levels, rows.end())
}

#[cfg(test)]
mod tests {
    use super::super::lpc::{interpolate, tests::every_divisor};
    use super::*;
    use crate::simd::Simd;

    /// The quotient rounds up to the next integer for 18 of the divisors: random polynomials do not
    /// show if that is put right.
    #[test]
    fn between_is_interpolate_for_every_divisor() {
        let Simd::Avx2(_) = Simd::detect() else { return };
        every_divisor(|p| {
            let get = |f: fn(&[(i16, i16); 2]) -> i16| p.each_ref().map(|p| f(p) as i32);
            let ([xl, yl], [xh, yh]) = ([get(|p| p[0].0), get(|p| p[0].1)], [get(|p| p[1].0), get(|p| p[1].1)]);
            let mut got = [0; 8];
            // SAFETY: the CPU has AVX2.
            unsafe { st8w(&mut got, between((ld8w(&xl), ld8w(&yl)), (ld8w(&xh), ld8w(&yh)))) };
            assert_eq!(got, p.map(|[low, high]| interpolate(low, high) as i32), "{p:?}");
        });
    }
}
