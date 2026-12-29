//! The conversions between ISPs and ISFs and the values of the ISF quantiser's
//! indices, in AVX2.

use super::isf::{reorder, ISF_GAP, MU};
use super::lpc::{COS_FROM, COS_INDEX};
use crate::avx2::*;
use crate::dec::kernels::M;
use crate::dec::lpc::row;
use crate::simd::keep_branch;
use crate::tables::*;
use core::arch::x86_64::*;

/// Eight pairs of values.
#[inline]
#[target_feature(enable = "avx2")]
fn pairs(p: [&[i16; 2]; 8]) -> __m256i {
    let [a, b, c, d, e, f, g, h] = p.map(|p| two(p[0], p[1]));
    _mm256_setr_epi32(a, b, c, d, e, f, g, h)
}
/// In 32 bits, and back with saturation.
#[inline]
#[target_feature(enable = "avx2")]
fn wide(x: __m256i) -> [__m256i; 2] {
    let (a, b) = halves(x);
    [_mm256_cvtepi16_epi32(a), _mm256_cvtepi16_epi32(b)]
}
#[inline]
#[target_feature(enable = "avx2")]
fn narrow([a, b]: [__m256i; 2]) -> __m256i {
    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(a, b))
}
/// The first of each pair.
#[inline]
#[target_feature(enable = "avx2")]
fn firsts(v: __m256i) -> __m256i {
    _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v))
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
#[target_feature(enable = "avx2")]
pub fn isp_isf(isp: &[i16; M]) -> Option<[i16; M]> {
    let x = ld16(isp);
    // all but the last: they are a search of their own each if they fall
    let rise = _mm256_cmpgt_epi16(x, later1(_mm256_set1_epi16(i16::MAX), x));
    if _mm256_movemask_epi8(rise) & 0x3fff_ffff != 0 {
        return None;
    }
    let mut from = [0i16; M];
    st16(&mut from, _mm256_srli_epi16::<6>(_mm256_xor_si256(x, _mm256_set1_epi16(i16::MIN))));
    let from = from.map(|b| COS_INDEX[(b & 1023) as usize]);
    // the next two cosines, the second below the first; no index passes 127
    const {
        let mut b = 0;
        while b < COS_INDEX.len() {
            assert!(COS_INDEX[b] + 2 < 128);
            b += 1;
        }
    }
    let x = wide(x);
    let index = [0, 1].map(|h: usize| {
        let next = pairs(core::array::from_fn(|n| at(&COS_FROM, from[8 * h + n] as usize + 1)));
        let twice = _mm256_blend_epi16::<0b1010_1010>(x[h], _mm256_slli_epi32::<16>(x[h]));
        // -1 for each cosine below x
        let below = _mm256_madd_epi16(_mm256_cmpgt_epi16(twice, next), _mm256_set1_epi16(1));
        let from = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*at(&from, 8 * h))));
        _mm256_add_epi32(_mm256_add_epi32(from, _mm256_set1_epi32(2)), below)
    });
    let mut table = [[0i32; 8]; 2];
    st8w(&mut table[0], index[0]);
    st8w(&mut table[1], index[1]);
    let isf = [0, 1].map(|h: usize| {
        let v = pairs(table[h].map(|i| &COS_SLOPE[(i & 127) as usize]));
        // the upper half of the difference meets a zero
        let l = _mm256_madd_epi16(_mm256_sub_epi32(x[h], firsts(v)), _mm256_srli_epi32::<16>(v));
        let y = _mm256_srai_epi32::<16>(_mm256_add_epi32(_mm256_slli_epi32::<5>(l), _mm256_set1_epi32(0x8000)));
        _mm256_add_epi32(y, _mm256_slli_epi32::<7>(index[h]))
    });
    let mut out = [0; M];
    st16(&mut out, narrow(isf));
    out[M - 1] >>= 1;
    Some(out)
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
#[target_feature(enable = "avx2")]
pub fn isf_isp(isf: &[i16; M]) -> [i16; M] {
    // the last one twice
    static LAST: [i16; M] = {
        let mut t = [0; M];
        t[M - 1] = -1;
        t
    };
    let x = ld16(isf);
    let x = _mm256_add_epi16(x, _mm256_and_si256(x, ld16(&LAST)));
    let mut i = [0i16; M];
    let high = _mm256_max_epi16(_mm256_srai_epi16::<7>(x), _mm256_setzero_si256());
    st16(&mut i, _mm256_min_epi16(high, _mm256_set1_epi16(128)));
    let part = wide(_mm256_and_si256(x, _mm256_set1_epi16(127)));
    let isp = [0, 1].map(|h: usize| {
        let v = pairs(core::array::from_fn(|n| at(&COS_TWICE, i[8 * h + n] as usize)));
        let d = _mm256_madd_epi16(v, _mm256_set1_epi32(two(-1, 1)));
        _mm256_add_epi32(firsts(v), _mm256_srai_epi32::<7>(_mm256_madd_epi16(d, part[h])))
    });
    let mut out = [0; M];
    st16(&mut out, narrow(isp));
    out
}

/// Four values as one number, the first in its lowest bits; three.
#[inline(always)]
fn four(x: &[i16], o: usize) -> u64 {
    let x: &[i16; 4] = at(x, o);
    x[0] as u16 as u64 | (x[1] as u16 as u64) << 16 | (x[2] as u16 as u64) << 32 | (x[3] as u16 as u64) << 48
}
#[inline(always)]
fn three(x: &[i16; 3]) -> u64 {
    x[0] as u16 as u64 | (x[1] as u16 as u64) << 16 | (x[2] as u16 as u64) << 32
}
#[inline]
#[target_feature(enable = "avx2")]
fn four_times_four(v: [u64; 4]) -> __m256i {
    _mm256_set_epi64x(v[3] as i64, v[2] as i64, v[1] as i64, v[0] as i64)
}
/// The rows of the first stage: 9 and 7 values.
#[inline]
#[target_feature(enable = "avx2")]
fn first(a: i16, b: i16) -> __m256i {
    let (a, b) = (row::<9>(&DICO1_ISF, a), row::<7>(&DICO2_ISF, b));
    // the fourth of b falls out and comes back with the next three
    let high = _mm_set_epi64x(four(b, 3) as i64, (a[8] as u16 as u64 | four(b, 0) << 16) as i64);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld8(at(a, 0))), high)
}
/// `isf::dequant` for the two stages.
#[inline]
#[target_feature(enable = "avx2")]
fn dequant(a: __m256i, b: __m256i, isf: &mut [i16; M], past: &mut [i16; M]) {
    let r = _mm256_adds_epi16(a, b);
    // old * MU / 2^15, rounded down
    let (old, mu) = (ld16(past), _mm256_set1_epi16(MU));
    let old = _mm256_or_si256(_mm256_slli_epi16::<1>(_mm256_mulhi_epi16(old, mu)), _mm256_srli_epi16::<15>(_mm256_mullo_epi16(old, mu)));
    let v = _mm256_adds_epi16(_mm256_adds_epi16(r, ld16(&MEAN_ISF)), old);
    st16(past, r);
    st16(isf, v);
    // Is each far enough from the one before, or from 0? The last may be anywhere.
    let before = later1(_mm256_setzero_si256(), v);
    let close = _mm256_cmpgt_epi16(_mm256_adds_epi16(before, _mm256_set1_epi16(ISF_GAP)), v);
    if _mm256_movemask_epi8(close) & 0x3fff_ffff != 0 {
        keep_branch();
        reorder(isf);
    }
}
/// `isf::dequant_46b`
#[inline]
#[target_feature(enable = "avx2")]
pub fn dequant_46b(ind: &[i16; 7], isf: &mut [i16; M], past: &mut [i16; M]) {
    let (a, b) = (three(row(&DICO21_ISF, ind[2])), three(row(&DICO22_ISF, ind[3])));
    let (c, d) = (three(row(&DICO23_ISF, ind[4])), three(row(&DICO24_ISF, ind[5])));
    let e = four(row::<4>(&DICO25_ISF, ind[6]), 0);
    let second = four_times_four([a | b << 48, b >> 16 | c << 32, c >> 32 | d << 16, e]);
    dequant(first(ind[0], ind[1]), second, isf, past)
}
/// `isf::dequant_36b`
#[inline]
#[target_feature(enable = "avx2")]
pub fn dequant_36b(ind: &[i16; 5], isf: &mut [i16; M], past: &mut [i16; M]) {
    let (a, c) = (row::<5>(&DICO21_ISF_36B, ind[2]), row::<7>(&DICO23_ISF_36B, ind[4]));
    let b = four(row::<4>(&DICO22_ISF_36B, ind[3]), 0);
    let second = four_times_four([four(a, 0), a[4] as u16 as u64 | b << 16, b >> 48 | four(c, 0) << 16, four(c, 3)]);
    dequant(first(ind[0], ind[1]), second, isf, past)
}
