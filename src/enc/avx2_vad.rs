//! The loops of the voice activity detection over its bands, in AVX2.

use super::vad::{BANDS, NOISE_MAX, NOISE_MIN, STAT_THR_LEVEL};
use crate::avx2::*;
use core::arch::x86_64::*;

/// The bands 0 to 7 and 8 to 11 in 32 bits, `fill` behind the last.
#[inline]
#[target_feature(enable = "avx2")]
fn wide(x: &[i16; BANDS], fill: i32) -> [__m256i; 2] {
    let high = _mm256_inserti128_si256::<0>(_mm256_set1_epi32(fill), _mm_cvtepi16_epi32(ld4(at(x, 8))));
    [_mm256_cvtepi16_epi32(ld8(at(x, 0))), high]
}
#[inline]
#[target_feature(enable = "avx2")]
fn load(x: &[i16; BANDS]) -> __m256i {
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld8(at(x, 0))), ld4(at(x, 8)))
}
#[inline]
#[target_feature(enable = "avx2")]
fn store(x: &mut [i16; BANDS], v: __m256i) {
    let (a, b) = halves(v);
    st8(at_mut(x, 0), a);
    st4(at_mut(x, 8), b);
}
/// div(a, d << e) * 2^e with e = norm16(d), for 0 <= a < 2^14 and d > 0, but where the
/// exact quotient is just below a whole number n maybe with n.
///
/// The callers do not see that. They shift the result right by s, 6 or 8: if s > e, only an
/// n that is a multiple of 2^(s - e) counts. With D = d << e, a multiple of 2^e, n * D then
/// is a multiple of 2^6 in any case, as is a * 2^15. So the quotient is n or at least
/// 2^6 / D, more than 2^-9, below it, and floats below 2^15 are no further apart than that.
#[inline]
#[target_feature(enable = "avx2")]
fn quotient(a: __m256i, d: __m256i) -> __m256i {
    let d = _mm256_castps_si256(_mm256_cvtepi32_ps(d));
    let e = _mm256_sub_epi32(_mm256_set1_epi32(127 + 14), _mm256_srli_epi32::<23>(d));
    // d << e: from 2^14 on
    let d = _mm256_or_si256(_mm256_and_si256(d, _mm256_set1_epi32((1 << 23) - 1)), _mm256_set1_epi32((127 + 14) << 23));
    let q = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_slli_epi32::<15>(a)), _mm256_castsi256_ps(d));
    _mm256_sllv_epi32(_mm256_cvttps_epi32(q), e)
}

/// `vad::snr`. A noise level has at least six bits: the quotient, below 2^15, goes up by
/// nine at most.
#[inline]
#[target_feature(enable = "avx2")]
pub fn snr(noise: &[i16; BANDS], level: &[i16; BANDS]) -> i32 {
    const { assert!(NOISE_MIN >= 1 << 5) };
    let (noise, level) = (wide(noise, 1 << 14), wide(level, 0));
    let squares = |i: usize| {
        let t = _mm256_srai_epi32::<6>(quotient(_mm256_srai_epi32::<1>(level[i]), noise[i]));
        let t = _mm256_min_epi32(t, _mm256_set1_epi32(i16::MAX as i32));
        _mm256_madd_epi16(t, t)
    };
    // two of them are below 2^31
    let s = _mm256_add_epi32(squares(0), squares(1));
    let s = _mm256_add_epi64(_mm256_srli_epi64::<32>(s), _mm256_and_si256(s, _mm256_set1_epi64x(u32::MAX as i64)));
    (2 * sum4q(s)).min(i32::MAX as i64) as i32
}
/// `vad::change`
#[inline]
#[target_feature(enable = "avx2")]
pub fn change(level: &[i16; BANDS], ave: &[i16; BANDS]) -> i16 {
    const { assert!(STAT_THR_LEVEL >= 1 << 5) };
    let least = _mm256_set1_epi32(STAT_THR_LEVEL as i32);
    let (level, ave) = (wide(level, 0), wide(ave, 0));
    let ratios = |i: usize| {
        let num = _mm256_max_epi32(_mm256_max_epi32(level[i], ave[i]), least);
        let denom = _mm256_max_epi32(_mm256_min_epi32(level[i], ave[i]), least);
        _mm256_srai_epi32::<8>(quotient(_mm256_srai_epi32::<1>(num), denom))
    };
    let (a, b) = (ratios(0), _mm256_castsi256_si128(ratios(1)));
    (sum8(a) + sum4(b)).min(i16::MAX as i32) as i16
}
/// `vad::approach`
#[inline]
#[target_feature(enable = "avx2")]
pub fn approach(ave: &mut [i16; BANDS], level: &[i16; BANDS], alpha: i16) {
    let a = load(ave);
    store(ave, _mm256_adds_epi16(a, _mm256_mulhrs_epi16(_mm256_subs_epi16(load(level), a), _mm256_set1_epi16(alpha))));
}
/// `vad::follow`
#[inline]
#[target_feature(enable = "avx2")]
pub fn follow(noise: &mut [i16; BANDS], old: &[i16; BANDS], up: i16, down: i16, step: i16) {
    let b = load(noise);
    let t = _mm256_sub_epi16(load(old), b);
    let less = negative(t);
    let pick = |a, b| _mm256_blendv_epi8(b, a, less);
    let v = _mm256_adds_epi16(b, _mm256_mulhrs_epi16(pick(_mm256_set1_epi16(down), _mm256_set1_epi16(up)), t));
    let v = _mm256_adds_epi16(pick(_mm256_set1_epi16(-2), _mm256_set1_epi16(step)), v);
    store(noise, pick(_mm256_max_epi16(v, _mm256_set1_epi16(NOISE_MIN)), _mm256_min_epi16(v, _mm256_set1_epi16(NOISE_MAX))));
}
/// -1 where v is negative.
#[inline]
#[target_feature(enable = "avx2")]
fn negative(v: __m256i) -> __m256i {
    _mm256_srai_epi16::<15>(v)
}
