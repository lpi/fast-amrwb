//! AVX2 versions of what only the lowest modes need: the high-band filters of 6.60
//! for the four subframes at once, one lane each; phase dispersion and gain control.

use super::avx2_exc::{columns, four, isp_pol4};
use super::kernels::*;
use super::ops::{div, norm16};
use crate::avx2::*;
use crate::tables::{INTERPOL_FRAC, ISF_COS};
use core::arch::x86_64::*;

/// The step from each entry of `ISF_COS` to the next, zero from the last one on, and the
/// entry: times (x, 128) it is 128 * cos.
static COS: [i32; 129] = {
    let mut t = [0; 129];
    let mut i = 0;
    while i < 129 {
        t[i] = two(if i < 128 { ISF_COS[i + 1] - ISF_COS[i] } else { 0 }, ISF_COS[i]);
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

/// `lpc::isf_isp`, in 64-bit lanes. Like all here the ISFs are 16-bit numbers in lanes
/// of 32 bits, whose upper halves are zero: so both 16-bit operations and `madd` do.
#[inline]
#[target_feature(enable = "avx2")]
fn cosine(v: __m128i) -> __m256i {
    let mut i = [0i32; 4];
    // negative ones go to 0; the largest is 255
    let k = _mm_max_epi16(_mm_srai_epi16::<7>(v), _mm_setzero_si128());
    st4w(&mut i, _mm_min_epi16(k, _mm_set1_epi32(128)));
    let c = |j: usize| COS[(i[j] as usize).min(128)];
    let x = _mm_or_si128(_mm_and_si128(v, _mm_set1_epi32(0x7f)), _mm_set1_epi32(128 << 16));
    _mm256_cvtepi32_epi64(_mm_srai_epi32::<7>(_mm_madd_epi16(_mm_setr_epi32(c(0), c(1), c(2), c(3)), x)))
}
/// Where `m` is set, a, elsewhere b.
#[inline]
#[target_feature(enable = "avx2")]
fn pick4(m: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_blendv_epi8(b, a, m)
}

/// `false`, with `ap` as it was, where a product of the polynomials saturates; that takes
/// ISFs no quantiser gives.
#[inline]
#[target_feature(enable = "avx2")]
pub fn high_filters(old: &[i16; M], new: &[i16; M], ap: &mut [[i16; M16K + 1]; 4]) -> bool {
    let low = _mm_set1_epi32(0xffff);
    let all = |v: i16| _mm_set1_epi32(v as u16 as i32);
    let signed = |v| _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(v));
    // 32 bits to 16, saturated
    let narrow = |v| {
        let v = _mm_min_epi32(v, _mm_set1_epi32(32767));
        _mm_and_si128(_mm_max_epi32(v, _mm_set1_epi32(-32768)), low)
    };
    let w: [i32; 4] = core::array::from_fn(|j| two(32767 - INTERPOL_FRAC[j], INTERPOL_FRAC[j]));
    let w = ld4w(&w);
    let isf: [__m128i; M] = core::array::from_fn(|i| {
        let s = _mm_madd_epi16(_mm_set1_epi32(two(old[i], new[i])), w);
        _mm_and_si128(_mm_srai_epi32::<15>(_mm_add_epi32(s, _mm_set1_epi32(0x4000))), low)
    });

    // `isf_extrapolation`. The distances of the first 15
    let raw: [__m128i; M - 2] = core::array::from_fn(|i| _mm_subs_epi16(isf[i + 1], isf[i]));
    // 2 / 12 in Q15. The C adds up the products, and could saturate only if all twelve
    // were above 32700, but the ISFs cannot go up by that three times on end
    let (mut sum, mut max) = (_mm_set1_epi32(0x8000), _mm_max_epi16(raw[0], raw[1]));
    for &d in &raw[2..] {
        sum = _mm_add_epi32(sum, _mm_madd_epi16(d, _mm_set1_epi32(2 * 2731)));
        max = _mm_max_epi16(max, d);
    }
    let mean = _mm_srai_epi32::<16>(sum);
    // norm16, from the exponent of the number as a float; 0 if there is no positive one
    let max = signed(max);
    let exp = _mm_sub_epi32(_mm_set1_epi32(14 + 127), _mm_srli_epi32::<23>(_mm_castps_si128(_mm_cvtepi32_ps(max))));
    let exp = _mm_and_si128(exp, _mm_cmpgt_epi32(max, _mm_setzero_si128()));
    let mean = narrow(_mm_sllv_epi32(mean, exp));
    let e: [__m128i; M - 2] = core::array::from_fn(|i| {
        // the first three are not used
        if i < 3 {
            mean
        } else {
            _mm_subs_epi16(narrow(_mm_sllv_epi32(signed(raw[i]), exp)), mean)
        }
    });
    let wide = |a, b| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
    let corr = |lags: [usize; 2]| {
        let mut l = _mm256_setzero_si256();
        for i in 7..M - 2 {
            let p = _mm256_madd_epi16(wide(e[i], e[i]), wide(e[i - lags[0]], e[i - lags[1]]));
            let p = _mm256_add_epi32(p, p);
            // twice -32768 * -32768 is one too large
            let p = _mm256_add_epi32(p, _mm256_cmpeq_epi32(p, _mm256_set1_epi32(i32::MIN)));
            // p * p from its halves, the upper one above -32768
            let (h, lo) = (_mm256_srli_epi32::<16>(p), _mm256_and_si256(_mm256_srli_epi32::<1>(p), _mm256_set1_epi32(0x7fff)));
            let t = _mm256_srai_epi32::<15>(_mm256_madd_epi16(h, lo));
            let hh = _mm256_madd_epi16(h, h);
            l = adds32(l, _mm256_slli_epi32::<1>(_mm256_add_epi32(hh, _mm256_add_epi32(t, t))));
        }
        halves(l)
    };
    let ((c0, c1), (c2, _)) = (corr([2, 3]), corr([4, 4]));
    let first = _mm_cmpgt_epi32(c0, c1);
    let third = _mm_cmpgt_epi32(c2, pick4(first, c0, c1));
    let pick = |a, b, c| pick4(third, c, pick4(first, a, b));
    let mut h = [isf[M - 2]; 5];
    h[1] = _mm_adds_epi16(h[0], pick(raw[12], raw[11], raw[10]));
    h[2] = _mm_adds_epi16(h[1], pick(raw[13], raw[12], raw[11]));
    let n = _mm_subs_epi16(h[1], h[0]);
    h[3] = _mm_adds_epi16(h[2], pick(n, raw[13], raw[12]));
    h[4] = _mm_adds_epi16(h[3], pick(_mm_subs_epi16(h[2], h[1]), n, raw[13]));

    // stretched to end where it should
    let t = _mm_mulhi_epi16(_mm_subs_epi16(isf[2], _mm_adds_epi16(isf[4], isf[3])), all(2 * 5461));
    let t = _mm_subs_epi16(_mm_min_epi16(_mm_add_epi16(t, all(20390)), all(19456)), h[0]);
    let (mut num, mut den) = ([0i32; 4], [0i32; 4]);
    st4w(&mut num, t);
    st4w(&mut den, _mm_subs_epi16(h[4], h[0]));
    let (mut coeff, mut exp) = ([0i32; 4], [0i32; 4]);
    for j in 0..4 {
        let (num, den) = (num[j] as i16, den[j] as i16);
        let (e, e2) = (norm16(num) - 1, norm16(den));
        let shl = |v: i16, e: i16| (v as i32).wrapping_shl(e as u32) as i16;
        coeff[j] = div(shl(num, e), shl(den, e2)) as i32;
        exp[j] = (e2 - e).min(15) as i32;
    }
    let (coeff, exp) = (ld4w(&coeff), ld4w(&exp));
    let mut d: [__m128i; 4] = core::array::from_fn(|i| {
        let v = _mm_srai_epi32::<15>(_mm_madd_epi16(_mm_subs_epi16(h[i + 1], h[i]), coeff));
        // to the left, or to the right if the shift is negative
        let right = _mm_srav_epi32(v, _mm_sub_epi32(_mm_setzero_si128(), exp));
        narrow(pick4(_mm_srai_epi32::<31>(exp), right, _mm_sllv_epi32(v, exp)))
    });
    let gap = all(1280);
    for i in 1..4 {
        let near = _mm_cmpgt_epi16(_mm_setzero_si128(), _mm_sub_epi16(_mm_add_epi16(d[i], d[i - 1]), gap));
        let up = _mm_cmpgt_epi16(d[i], d[i - 1]);
        let (a, b) = (_mm_sub_epi16(gap, d[i]), _mm_sub_epi16(gap, d[i - 1]));
        d[i - 1] = pick4(_mm_and_si128(near, up), a, d[i - 1]);
        d[i] = pick4(_mm_andnot_si128(up, near), b, d[i]);
    }
    for i in 0..4 {
        h[i + 1] = _mm_adds_epi16(h[i], d[i]);
    }

    let c: [__m256i; M16K] = core::array::from_fn(|i| {
        // v * 26214 >> 15
        let shrink = |v| _mm_add_epi16(_mm_mulhi_epi16(v, all((2 * 26214 - 65536) as i16)), v);
        cosine(match i {
            0..15 => shrink(isf[i]),
            15..19 => shrink(h[i - 14]),
            _ => _mm_adds_epi16(isf[M - 1], isf[M - 1]),
        })
    });

    // `isp_az` of order 20
    let mut bad = _mm256_setzero_si256();
    let mut f1 = isp_pol4::<false, 10>(core::array::from_fn(|i| c[2 * i]), &mut bad);
    let mut f2 = isp_pol4::<false, 9>(core::array::from_fn(|i| c[2 * i + 1]), &mut bad);
    for f in f1.iter_mut().chain(&mut f2) {
        bad = _mm256_or_si256(bad, _mm256_add_epi32(*f, _mm256_set1_epi32(1 << 29)));
        *f = _mm256_slli_epi32::<2>(*f);
    }
    if _mm256_testz_si256(bad, _mm256_set1_epi64x(0xc000_0000)) == 0 {
        return false;
    }
    for i in (2..10).rev() {
        f2[i] = _mm256_sub_epi32(f2[i], f2[i - 2]);
    }
    let last = c[M16K - 1];
    let part = |f| _mm256_slli_epi32::<1>(_mm256_srli_epi64::<16>(_mm256_mul_epi32(f, last)));
    let round = |v| _mm256_srli_epi32::<12>(_mm256_add_epi32(v, _mm256_set1_epi32(1 << 11)));
    let mut a = [_mm256_set1_epi32(4096); M16K + 1];
    for i in 1..10 {
        let p = _mm256_add_epi32(f1[i], part(f1[i]));
        let q = _mm256_sub_epi32(f2[i], part(f2[i]));
        a[i] = round(adds32(p, q));
        a[M16K - i] = round(subs32(p, q));
    }
    a[10] = round(adds32(f1[10], part(f1[10])));
    a[M16K] = _mm256_srai_epi32::<3>(_mm256_add_epi32(last, _mm256_set1_epi32(4)));

    // `weight_lpc`
    let fac = ld16(at(&FAC, 1));
    for (ap, r) in ap.iter_mut().zip(columns(at(&a, 1))) {
        ap[0] = 4096;
        st16(at_mut(ap, 1), _mm256_mulhrs_epi16(r, fac));
    }
    let fac = ld4(at(&FAC, 17));
    let (l, h) = halves(_mm256_mulhrs_epi16(four(&a, 17), _mm256_broadcastq_epi64(fac)));
    for (ap, r) in ap.iter_mut().zip([l, _mm_unpackhi_epi64(l, l), h, _mm_unpackhi_epi64(h, h)]) {
        st4(at_mut(ap, 17), r);
    }
    true
}

/// `code::disperse`, sample by sample of the code vector: few are not zero. `false`, with
/// nothing done, if a sum could leave 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
pub fn disperse(code: &mut [i16; L_SUBFR], much: bool) -> bool {
    let (mut size, mut used) = (_mm256_setzero_si256(), 0u64);
    for i in 0..2 {
        let (a, b) = (ld16(at(code, 32 * i)), ld16(at(code, 32 * i + 16)));
        for v in [a, b] {
            // unsigned: the magnitude of -32768 is 32768
            let v = _mm256_abs_epi16(v);
            size = _mm256_add_epi32(size, _mm256_and_si256(v, _mm256_set1_epi32(0xffff)));
            size = _mm256_add_epi32(size, _mm256_srli_epi32::<16>(v));
        }
        let z = _mm256_setzero_si256();
        let v = _mm256_packs_epi16(_mm256_cmpeq_epi16(a, z), _mm256_cmpeq_epi16(b, z));
        let v = !_mm256_movemask_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(v)) as u32;
        used |= (v as u64) << (32 * i);
    }
    // no sum of products, which are 0.74 of it (the largest sample of either response)
    // and a half for each sample, can leave 16 bits
    if sum8(size) > 40000 {
        return false;
    }
    let mut s = [_mm256_setzero_si256(); 4];
    while used != 0 {
        let i = used.trailing_zeros() as usize;
        used &= used - 1;
        let h = impulse_turned(much, i);
        let c = _mm256_set1_epi16(code[i]);
        for (k, s) in s.iter_mut().enumerate() {
            *s = _mm256_add_epi16(*s, _mm256_mulhrs_epi16(ld16(at(h, 16 * k)), c));
        }
    }
    for (c, s) in code.chunks_exact_mut(16).zip(s) {
        st16(at_mut(c, 0), s);
    }
    true
}

#[inline]
#[target_feature(enable = "avx2")]
pub fn energy_quarter(x: &[i16; L_SUBFR]) -> i64 {
    // eight products of 2^26 at most in each lane
    let mut s = _mm256_setzero_si256();
    for x in x.chunks_exact(16) {
        let v = _mm256_srai_epi16::<2>(ld16(at(x, 0)));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(v, v));
    }
    sum4q(add_unsigned(_mm256_setzero_si256(), s))
}

/// `Kernels::sharpen_pitch`: x / 8 has 13 bits, so nothing saturates.
#[inline]
#[target_feature(enable = "avx2")]
pub fn sharpen_pitch(x: &[i16; L_SUBFR], sharp: i16, gain: i16) -> [i16; L_SUBFR] {
    let (sharp, gain) = (_mm256_set1_epi16(sharp), _mm256_set1_epi16(gain));
    let mut y = [0; L_SUBFR];
    for (y, x) in y.chunks_exact_mut(16).zip(x.chunks_exact(16)) {
        let v = _mm256_mulhrs_epi16(ld16(at(x, 0)), _mm256_set1_epi16(1 << 12));
        let v = _mm256_mulhi_epi16(_mm256_slli_epi16::<1>(v), sharp);
        // the upper half, and what the lower one rounds to
        let half = _mm256_srli_epi16::<15>(_mm256_mullo_epi16(v, gain));
        st16(at_mut(y, 0), _mm256_add_epi16(_mm256_mulhi_epi16(v, gain), half));
    }
    y
}

/// x * g with the shift to the left by 3 saturated, the upper half: as much as the
/// product / 2^13 saturated to 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
pub fn scale_by(x: &mut [i16; L_SUBFR], g: i16) {
    let g = _mm256_set1_epi16(g);
    for x in x.chunks_exact_mut(16) {
        let x = at_mut(x, 0);
        let v = ld16(x);
        let (l, h) = (_mm256_mullo_epi16(v, g), _mm256_mulhi_epi16(v, g));
        let part = |v| _mm256_srai_epi32::<13>(v);
        st16(x, _mm256_packs_epi32(part(_mm256_unpacklo_epi16(l, h)), part(_mm256_unpackhi_epi16(l, h))));
    }
}
