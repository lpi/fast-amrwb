//! AVX2 versions of the steps of the pitch search that look serial: the
//! de-emphasis of the weighted speech, its high pass, and the scores of the lags.

use super::avx2::{four_sums, ol_corr_quiet};
use super::filter::HpWsp;
use super::kernels::{Sums4, L_SUBFR, OL_LAGS, OL_MAX};
use crate::avx2::*;
use crate::tables::{HP_WSP_A, HP_WSP_B, H_FIR, TABLE_ISQRT};
use core::arch::x86_64::*;

const L: usize = 4 * L_SUBFR;
const MU: i16 = 22282;
/// What the input 15 - r samples before the end of a stretch adds to its last
/// output: 0.68^(15 - r) / 2.
static TAIL: [i16; 16] = {
    let mut t = [0; 16];
    let (mut r, mut c) = (16, 16384i64 << 16);
    while r > 0 {
        r -= 1;
        t[r] = ((c + 0x8000) >> 16) as i16;
        c = (c * MU as i64) >> 15;
    }
    t
};

/// Eight rows of eight in each half.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(x: [__m256i; 8]) -> [__m256i; 8] {
    let p = |a, b| (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b));
    let ((a0, a1), (b0, b1), (c0, c1), (d0, d1)) = (p(x[0], x[1]), p(x[2], x[3]), p(x[4], x[5]), p(x[6], x[7]));
    let q = |a, b| (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let ((e0, e1), (e2, e3), (f0, f1), (f2, f3)) = (q(a0, b0), q(a1, b1), q(c0, d0), q(c1, d1));
    let r = |a, b| (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
    let ((g0, g1), (g2, g3), (g4, g5), (g6, g7)) = (r(e0, f0), r(e1, f1), r(e2, f2), r(e3, f3));
    [g0, g1, g2, g3, g4, g5, g6, g7]
}

/// The recursion y[i] = round(x[i] / 2 + 0.68 * y[i - 1]) in 16 stretches of 16
/// at once. Each needs the last output of the one before. It starts from an
/// estimate, usually right or off by one; then all start again from the outputs
/// found, until every stretch meets what it had. From there on it is the same,
/// as an output depends on its input and the output before only. So the last
/// round has started every stretch from the final output of the one before; and a
/// round makes at least one more of them right.
#[inline]
#[target_feature(enable = "avx2")]
fn deemph_rows(x: &[i16; L], mem: i16) -> [__m256i; 16] {
    // rows[r]: sample r of the stretches 0..8 and 8..16
    let mut rows = [_mm256_setzero_si256(); 16];
    for r in [0, 8] {
        let v = |s: usize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld8(at(&x[..], 16 * s + r))), ld8(at(&x[..], 128 + 16 * s + r)));
        *at_mut(&mut rows, r) = transpose([v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7)]);
    }
    // the last outputs of all stretches moved on by one, `mem` in front
    let first = _mm256_set1_epi16(mem);
    let shift = |e| later1(first, e);
    // Saturating at 32 bits is saturating the output at 16.
    let step = |x, y| {
        let c = _mm256_set1_epi32(two(1 << 14, MU));
        let part = |v| _mm256_srai_epi32::<15>(_mm256_add_epi32(_mm256_madd_epi16(v, c), _mm256_set1_epi32(0x4000)));
        _mm256_packs_epi32(part(_mm256_unpacklo_epi16(x, y)), part(_mm256_unpackhi_epi16(x, y)))
    };

    // the estimate: the samples of the stretch before, and 0.68^16 of its own start
    let mut s = (_mm256_set1_epi32(0x4000), _mm256_set1_epi32(0x4000));
    for (x, c) in rows.chunks_exact(2).zip(TAIL.chunks_exact(2)) {
        let c = _mm256_set1_epi32(two(c[0], c[1]));
        s.0 = _mm256_add_epi32(s.0, _mm256_madd_epi16(_mm256_unpacklo_epi16(x[0], x[1]), c));
        s.1 = _mm256_add_epi32(s.1, _mm256_madd_epi16(_mm256_unpackhi_epi16(x[0], x[1]), c));
    }
    let e = _mm256_packs_epi32(_mm256_srai_epi32::<15>(s.0), _mm256_srai_epi32::<15>(s.1));
    // 2^15 * 0.68^16
    let far = _mm256_set1_epi16(68);
    let mut y = shift(_mm256_adds_epi16(e, _mm256_mulhrs_epi16(shift(e), far)));

    let mut out = [_mm256_setzero_si256(); 16];
    for (o, &x) in out.iter_mut().zip(&rows) {
        y = step(x, y);
        *o = y;
    }
    'round: loop {
        y = shift(y);
        for (r, (o, &x)) in out.iter_mut().zip(&rows).enumerate() {
            y = step(x, y);
            let old = core::mem::replace(o, y);
            if r % 4 == 3 && _mm256_movemask_epi8(_mm256_cmpeq_epi16(old, y)) == -1 {
                break 'round;
            }
        }
    }
    out
}
/// `Kernels::deemph_wsp`
#[inline]
#[target_feature(enable = "avx2")]
pub fn deemph_wsp(x: &mut [i16; L], mem: &mut i16) {
    let out = deemph_rows(x, *mem);
    *mem = _mm256_extract_epi16::<15>(out[15]) as i16;
    for r in [0, 8] {
        for (s, v) in transpose(*at(&out, r)).into_iter().enumerate() {
            let (a, b) = halves(v);
            st8(at_mut(&mut x[..], 16 * s + r), a);
            st8(at_mut(&mut x[..], 128 + 16 * s + r), b);
        }
    }
}

/// `Kernels::weighted_half`: the low pass runs on the rows, before the samples that it
/// keeps go back to their places.
#[inline]
#[target_feature(enable = "avx2")]
pub fn weighted_half(x: &mut [i16; L], mem: &mut i16, past: &mut [i16; 3]) -> i16 {
    // no output leaves 16 bits
    const { assert!(H_FIR[0] == H_FIR[4] && H_FIR[1] == H_FIR[3] && 2 * (H_FIR[0] as i32 + H_FIR[1] as i32) + H_FIR[2] as i32 <= 1 << 15) };
    const { assert!(H_FIR[0] >= 0 && H_FIR[1] >= 0 && H_FIR[2] >= 0) };
    let o = &deemph_rows(x, *mem);
    let most = o.iter().fold(_mm256_setzero_si256(), |m, &v| _mm256_max_epu16(m, _mm256_abs_epi16(v)));
    // of the stretch before
    let before = |r: usize| later1(_mm256_set1_epi16(past[r]), o[13 + r]);
    let p = [before(0), before(1), before(2)];
    let outer = _mm256_set1_epi32(two(H_FIR[0], H_FIR[0]));
    let inner = _mm256_set1_epi32(two(H_FIR[1], H_FIR[1]));
    // with the rounding
    let mid = _mm256_set1_epi32(two(H_FIR[2], 1 << 14));
    let one = _mm256_set1_epi16(1);
    let low = |a, b, c, d, e| {
        let sum = |ae, bd, c| {
            let s = _mm256_add_epi32(_mm256_madd_epi16(ae, outer), _mm256_madd_epi16(bd, inner));
            _mm256_srai_epi32::<15>(_mm256_add_epi32(s, _mm256_madd_epi16(c, mid)))
        };
        let l = sum(_mm256_unpacklo_epi16(a, e), _mm256_unpacklo_epi16(b, d), _mm256_unpacklo_epi16(c, one));
        let h = sum(_mm256_unpackhi_epi16(a, e), _mm256_unpackhi_epi16(b, d), _mm256_unpackhi_epi16(c, one));
        _mm256_packs_epi32(l, h)
    };
    let v = transpose([
        low(p[0], p[1], p[2], o[0], o[1]),
        low(p[2], o[0], o[1], o[2], o[3]),
        low(o[1], o[2], o[3], o[4], o[5]),
        low(o[3], o[4], o[5], o[6], o[7]),
        low(o[5], o[6], o[7], o[8], o[9]),
        low(o[7], o[8], o[9], o[10], o[11]),
        low(o[9], o[10], o[11], o[12], o[13]),
        low(o[11], o[12], o[13], o[14], o[15]),
    ]);
    for (s, v) in v.chunks_exact(2).enumerate() {
        st16(at_mut(&mut x[..], 16 * s), _mm256_permute2x128_si256::<0x20>(v[0], v[1]));
        st16(at_mut(&mut x[..], 64 + 16 * s), _mm256_permute2x128_si256::<0x31>(v[0], v[1]));
    }
    *past = [13, 14, 15].map(|r: usize| _mm256_extract_epi16::<15>(o[r]) as i16);
    *mem = past[2];
    max16u(most).min(i16::MAX as u16) as i16
}

/// `Kernels::normalised_corr` for four lags, without the branches on the sign of
/// the exponents.
#[inline]
#[target_feature(enable = "avx2")]
pub fn normalised_corr4(s: &Sums4, scale: i32) -> [i16; 4] {
    // The lower halves of 64-bit lanes
    let narrow = |v: __m256i| _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)));
    // floor(log2(v)), exact as a double has all bits of v >= 0; far below 0 for 0
    let log2 = |v: __m128i| _mm_sub_epi32(narrow(_mm256_srli_epi64::<52>(_mm256_castpd_si256(_mm256_cvtepi32_pd(v)))), _mm_set1_epi32(1023));
    let l = ld4w(&s.0);
    let yy = ld4q(&s.1);
    let yy = _mm256_add_epi64(_mm256_add_epi64(yy, yy), _mm256_set1_epi64x(1));
    let most = _mm256_set1_epi64x(i32::MAX as i64);
    let y = narrow(_mm256_blendv_epi8(yy, most, _mm256_cmpgt_epi64(yy, most)));
    let thirty = _mm_set1_epi32(30);
    // norm32 but for 0, which stays 0 whatever the shift; 31 for -1
    let e = _mm_sub_epi32(thirty, log2(_mm_xor_si128(l, _mm_srai_epi32::<31>(l))));
    let e = _mm_min_epi32(e, _mm_set1_epi32(31));
    let corr = _mm_srai_epi32::<16>(_mm_sllv_epi32(l, e));
    // isqrt_norm(y << n, 30 - n): the index is in 0..48 as y > 0
    let n = _mm_sub_epi32(thirty, log2(y));
    let odd = _mm_and_si128(n, _mm_set1_epi32(1));
    let f = _mm_srlv_epi32(_mm_sllv_epi32(y, n), _mm_add_epi32(_mm_set1_epi32(9), odd));
    let a = _mm_and_si128(_mm_srli_epi32::<1>(f), _mm_set1_epi32(0x7fff));
    let mut i = [0i32; 4];
    st4w(&mut i, _mm_srli_epi32::<16>(f));
    let t = |i: i32| {
        let i = (i as usize).wrapping_sub(16).min(47);
        // the entry less the next one, and the entry
        two(TABLE_ISQRT[i] - TABLE_ISQRT[i + 1], TABLE_ISQRT[i])
    };
    let t = _mm_setr_epi32(t(i[0]), t(i[1]), t(i[2]), t(i[3]));
    // the upper half counts: the entry times 2^16 less a product below 2^26
    let m = _mm_sub_epi32(_mm_andnot_si128(_mm_set1_epi32(0xffff), t), _mm_slli_epi32::<1>(_mm_madd_epi16(t, a)));
    let m = _mm_srli_epi32::<16>(m);
    let half = _mm_srai_epi32::<1>(_mm_sub_epi32(_mm_set1_epi32(29), n));
    let e = _mm_sub_epi32(_mm_sub_epi32(_mm_set1_epi32(30 + scale), e), half);
    let p = _mm_slli_epi32::<1>(_mm_madd_epi16(corr, m));
    // -31..=31: to the right without, to the left with saturation
    let right = _mm_srav_epi32(p, _mm_sub_epi32(_mm_setzero_si128(), e));
    let left = _mm_sllv_epi32(p, e);
    let rail = _mm_xor_si128(_mm_srai_epi32::<31>(p), _mm_set1_epi32(i32::MAX));
    let left = _mm_blendv_epi8(rail, left, _mm_cmpeq_epi32(_mm_srav_epi32(left, e), p));
    let r = _mm_blendv_epi8(left, right, _mm_srai_epi32::<31>(e));
    // `round`
    let r = _mm_min_epi32(r, _mm_set1_epi32(i32::MAX - 0x8000));
    let r = _mm_srai_epi32::<16>(_mm_add_epi32(r, _mm_set1_epi32(0x8000)));
    let mut out = [0; 4];
    st4(&mut out, _mm_packs_epi32(r, r));
    out
}

/// `ol_corr_quiet` and `HpWsp::run` for w[115..]. The high pass is one long chain of
/// 64 or 128 steps of five cycles, the correlations have none: so `STEPS` samples of
/// it go with every four lags. For the arithmetic see `HpWsp::run_quiet`.
#[inline]
#[target_feature(enable = "avx2")]
pub fn ol_quiet(w: &[i16], r: &mut [i32; OL_LAGS], hp: &mut HpWsp, out: &mut [i16]) {
    let quiet = hp.is_quiet() && if w.len() == OL_MAX + 128 { ol_blocks::<8, 6>(w, r, hp, out) } else { ol_blocks::<4, 3>(w, r, hp, out) };
    if !quiet {
        ol_corr_quiet(w, r);
        hp.run(&w[OL_MAX..], out);
    }
}
/// For 16 * B samples. False, with `hp` left alone, if an output of the high pass was
/// too large.
#[inline]
#[target_feature(enable = "avx2")]
fn ol_blocks<const B: usize, const STEPS: usize>(w: &[i16], r: &mut [i32; OL_LAGS], hp: &mut HpWsp, out: &mut [i16]) -> bool {
    let n = 16 * B;
    let (w, out) = (&w[..OL_MAX + n], &mut out[..n]);
    let x = &w[OL_MAX..];
    // the input's part of the high pass: 2^14 * (b[0] * x[i] + ... + b[3] * x[i - 3]) and the rounding
    // (zeros for the three samples after them)
    let mut f = zeros4q::<33>();
    let f = f.as_flattened_mut();
    let b = HP_WSP_B;
    let (new, old) = (_mm256_set1_epi32(two(b[1], b[0])), _mm256_set1_epi32(two(b[3], b[2])));
    let mut head = [0i16; 19];
    [head[2], head[1], head[0]] = hp.x;
    head[3..].copy_from_slice(&x[..16]);
    for i in 0..B {
        let x: &[i16; 19] = if i == 0 { &head } else { at(x, 16 * i - 3) };
        let four = |o: usize| _mm256_add_epi32(_mm256_madd_epi16(ld16(at(x, o)), old), _mm256_madd_epi16(ld16(at(x, o + 2)), new));
        let (e, o) = (four(0), four(1));
        let (l, h) = (_mm256_unpacklo_epi32(e, o), _mm256_unpackhi_epi32(e, o));
        let own = |v| _mm256_add_epi64(_mm256_slli_epi64::<14>(_mm256_cvtepi32_epi64(v)), _mm256_set1_epi64x(4096));
        let ((l0, l1), (h0, h1)) = (halves(l), halves(h));
        for (k, v) in [l0, h0, l1, h1].into_iter().enumerate() {
            st4q(at_mut(f, 16 * i + 4 * k), own(v));
        }
    }
    let a = HP_WSP_A.map(i64::from);
    let [y1, y2, y3] = hp.y.map(i64::from);
    // the sums for the next three outputs
    let mut s = [f[0] + ((y1 * a[1] + y2 * a[2] + y3 * a[3]) >> 1), f[1] + ((y1 * a[2] + y2 * a[3]) >> 1), f[2] + ((y1 * a[3]) >> 1)];
    let mut y = [0i32; 8 * 16];
    let mut step = |i: usize| {
        let i = i & 127;
        let l = s[0] >> 13;
        // the first one that is too large fits in 32 bits
        y[i] = l as i32;
        s = [s[1].wrapping_add(l.wrapping_mul(a[1])), s[2].wrapping_add(l.wrapping_mul(a[2])), f[i + 3].wrapping_add(l.wrapping_mul(a[3]))];
    };

    for g in 0..OL_LAGS.div_ceil(4) {
        // the last two lags once more with the two before them
        let j = (4 * g).min(OL_LAGS - 4);
        let mut c = [_mm256_setzero_si256(); 4];
        for i in 0..B {
            let (x, w): (_, &[i16; 19]) = (ld16(at(x, 16 * i)), at(w, j + 16 * i));
            for (k, c) in c.iter_mut().enumerate() {
                *c = _mm256_add_epi32(*c, _mm256_madd_epi16(x, ld16(at(w, k))));
            }
        }
        let c = _mm256_castsi128_si256(four_sums(c));
        st4w(at_mut(r, j), _mm256_castsi256_si128(adds32(c, c)));
        if g < n / STEPS {
            for i in 0..STEPS {
                step(STEPS * g + i);
            }
        }
    }
    for i in n / STEPS * STEPS..n {
        step(i);
    }

    let mut top = _mm256_setzero_si256();
    for (out, y) in out.chunks_exact_mut(16).zip(y.chunks_exact(16)) {
        let (l, h) = (ld8w(at(y, 0)), ld8w(at(y, 8)));
        top = _mm256_max_epu32(top, _mm256_max_epu32(_mm256_abs_epi32(l), _mm256_abs_epi32(h)));
        let r = |v| _mm256_srai_epi32::<13>(_mm256_add_epi32(v, _mm256_set1_epi32(4096)));
        st16(at_mut(out, 0), _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(r(l), r(h))));
    }
    if max8u(top) > (HpWsp::LIM as u32) << 14 {
        return false;
    }
    hp.y = [y[n - 1], y[n - 2], y[n - 3]].map(|y| y << 1);
    hp.x = [x[n - 1], x[n - 2], x[n - 3]];
    true
}
