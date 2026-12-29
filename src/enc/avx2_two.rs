//! AVX2 version of the search of the 2-track codebook: two_neon.rs has the scheme and
//! the bound for its errors, which are the same here (`vpmulhrsw` rounds as
//! `sqrdmulh` does, and no factor is -32768).

use super::avx2_codebook::narrow;
use super::codebook::*;
use super::kernels::L_SUBFR;
use crate::avx2::*;
use core::arch::x86_64::*;

/// 32 numbers of 16 bits.
type Row = [__m256i; 2];

/// The even elements, then the odd ones.
#[inline]
#[target_feature(enable = "avx2")]
fn split(x: &[i16; L_SUBFR]) -> [Row; 2] {
    let v: [__m256i; 4] = core::array::from_fn(|i| ld16(at(x, 16 * i)));
    let even = |v| _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v));
    let odd = |v| _mm256_srai_epi32::<16>(v);
    [[narrow(even(v[0]), even(v[1])), narrow(even(v[2]), even(v[3]))], [narrow(odd(v[0]), odd(v[1])), narrow(odd(v[2]), odd(v[3]))]]
}
#[inline]
#[target_feature(enable = "avx2")]
fn ld32(x: &[i16; NB_POS_2T]) -> Row {
    [ld16(at(x, 0)), ld16(at(x, 16))]
}
/// Last to first.
#[inline]
#[target_feature(enable = "avx2")]
fn back(v: Row) -> Row {
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1));
    let r = |v| _mm256_permute4x64_epi64::<0b01_00_11_10>(_mm256_shuffle_epi8(v, order));
    [r(v[1]), r(v[0])]
}
/// The largest size.
#[inline]
#[target_feature(enable = "avx2")]
fn size(v: Row) -> i32 {
    max16u(_mm256_max_epu16(_mm256_abs_epi16(v[0]), _mm256_abs_epi16(v[1]))) as i32
}
#[inline]
#[target_feature(enable = "avx2")]
fn floats(v: __m256i) -> [__m256; 2] {
    let (a, b) = halves(v);
    [_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(a)), _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(b))]
}
#[inline]
#[target_feature(enable = "avx2")]
fn rounded(v: [__m256; 2]) -> __m256i {
    narrow(_mm256_cvtps_epi32(v[0]), _mm256_cvtps_epi32(v[1]))
}
#[inline]
#[target_feature(enable = "avx2")]
fn scaled(v: [__m256; 2], by: f32) -> [__m256; 2] {
    let by = _mm256_set1_ps(by);
    [_mm256_mul_ps(v[0], by), _mm256_mul_ps(v[1], by)]
}
/// A bit per element of two masks.
#[inline]
#[target_feature(enable = "avx2")]
fn bits32(m: Row) -> u32 {
    _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi16(m[0], m[1]))) as u32
}
/// Where the first of the largest is.
#[inline]
#[target_feature(enable = "avx2")]
fn first(v: Row) -> usize {
    let (a, b) = halves(_mm256_max_epi16(v[0], v[1]));
    // the largest one is the smallest unsigned
    let top = _mm_minpos_epu16(_mm_xor_si128(_mm_max_epi16(a, b), _mm_set1_epi16(i16::MAX)));
    let top = _mm256_broadcastw_epi16(_mm_xor_si128(top, _mm_set1_epi16(i16::MAX)));
    bits32([_mm256_cmpeq_epi16(v[0], top), _mm256_cmpeq_epi16(v[1], top)]).trailing_zeros() as usize & 31
}
/// Where the two largest are; none is negative.
#[inline]
#[target_feature(enable = "avx2")]
fn top2(v: Row) -> [usize; 2] {
    let a = first(v);
    let mut w = [0i16; NB_POS_2T];
    st16(at_mut(&mut w, 0), v[0]);
    st16(at_mut(&mut w, 16), v[1]);
    w[a] = -1;
    [a, first(ld32(&w))]
}
/// x, negated where the sign s is.
#[inline]
#[target_feature(enable = "avx2")]
fn apply(x: __m256i, s: __m256i) -> __m256i {
    let s = _mm256_srai_epi16::<15>(s);
    _mm256_sub_epi16(_mm256_xor_si256(x, s), s)
}

/// The energy of h from which on the scalar search takes over: below it none of
/// the sums that the C saturates gets that far.
const H_MAX: i64 = 1 << 28;
/// With more rows than this left a better K pays.
const MANY: u32 = 3;

/// `None` if h is too loud.
#[inline]
#[target_feature(enable = "avx2")]
pub fn half_energies(h: &[i16; L_SUBFR]) -> Option<[[i16; NB_POS_2T]; 2]> {
    if energy(h) >= H_MAX {
        return None;
    }
    // the energy before these samples, and the rounding
    let mut e = _mm256_set1_epi32(0x8000);
    let mut r = [[0; NB_POS_2T]; 2];
    // of eight, the even ones last to first, then the odd ones
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(12, 13, 8, 9, 4, 5, 0, 1, 14, 15, 10, 11, 6, 7, 2, 3));
    for (n, h) in h.chunks_exact(16).enumerate() {
        let mut eight = |h: __m128i| {
            let v = _mm256_cvtepu16_epi32(h);
            let v = _mm256_madd_epi16(v, v);
            let v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
            let v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
            let last = _mm256_shuffle_epi32::<0b11_11_11_11>(v);
            let v = _mm256_add_epi32(v, _mm256_permute2x128_si256::<0x08>(last, last));
            let sum = _mm256_add_epi32(e, v);
            e = _mm256_permutevar8x32_epi32(sum, _mm256_set1_epi32(7));
            _mm256_srli_epi32::<16>(sum)
        };
        let (a, b) = halves(ld16(at(h, 0)));
        let (a, b) = (eight(a), eight(b));
        let (a, b) = halves(_mm256_shuffle_epi8(narrow(a, b), order));
        st8(at_mut(&mut r[1], 24 - 8 * n), _mm_unpacklo_epi64(b, a));
        st8(at_mut(&mut r[0], 24 - 8 * n), _mm_unpackhi_epi64(b, a));
    }
    Some(r)
}

/// What a pair is made of. The first pulse is at 2i, the second one at 2j + 1.
struct Pairs<'a> {
    dn: &'a [i16; L_SUBFR],
    sign: &'a [i16; L_SUBFR],
    diag: &'a [[i16; NB_POS_2T]; 2],
    /// h behind as many zeros.
    late: [i16; 2 * L_SUBFR],
}
impl Pairs<'_> {
    /// sq and en of a pair, as the C has them if no sum of two dn saturates.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn exact(&self, i: usize, j: usize) -> (i32, i32) {
        let (i, j) = (i & (NB_POS_2T - 1), j & (NB_POS_2T - 1));
        let (x, y) = (at::<L_SUBFR, _>(&self.late, L_SUBFR - 2 * i), at::<L_SUBFR, _>(&self.late, L_SUBFR - 1 - 2 * j));
        let mut a = _mm256_setzero_si256();
        for n in 0..L_SUBFR / 16 {
            a = _mm256_add_epi32(a, _mm256_madd_epi16(ld16(at(x, 16 * n)), ld16(at(y, 16 * n))));
        }
        let r = (2 * sum8(a) + 0x8000) >> 16;
        let (s, t) = (self.sign[2 * i], self.sign[2 * j + 1]);
        let r = r * (if s < 0 { !t } else { t }) as i32 >> 15;
        let sat = |v: i32| v.clamp(-32768, 32767);
        let q = sat(self.dn[2 * i] as i32 + self.dn[2 * j + 1] as i32);
        (q * q >> 15, sat(self.diag[0][i] as i32 + sat(self.diag[1][j] as i32 + r)))
    }
}

/// The first of the best pairs in the order of the C. `None` if the numbers are too
/// large, or if an energy is not positive: then the order of the comparisons
/// matters.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub fn search_two(dn: &[i16; L_SUBFR], h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], diag: &[[i16; NB_POS_2T]; 2]) -> Option<(usize, usize)> {
    let energy = energy(h);
    if energy >= H_MAX {
        return None;
    }
    let mut late = [0i16; 2 * L_SUBFR];
    late[L_SUBFR..].copy_from_slice(h);
    let pairs = Pairs { dn, sign, diag, late };

    // the first pulses come last to first
    let ([p, d], [sp, sd]) = (split(dn), split(sign));
    let (p, sp, ep) = (back(p), back(sp), back(ld32(&diag[0])));
    let ed = ld32(&diag[1]);
    let (p_max, d_max) = (size(p), size(d));
    if p_max + d_max > 32767 {
        return None;
    }
    let mut k = f32::INFINITY;
    let js = top2(d);
    for i in top2(p) {
        for j in js {
            let (sq, en) = pairs.exact(NB_POS_2T - 1 - i, j);
            k = k.min(en as f32 / sq as f32);
        }
    }
    let top = (p_max + d_max) as f32;
    let r_max = energy as f32 * (1.0 / 32768.0);
    let room = k * top * top * (1.0 / 32768.0) + 2.0 * (size(ep).max(size(ed)) as f32 + r_max) + 8.0;
    // false for a NaN, too
    if !(k > 0.0 && room < 32000.0) {
        return if (p_max + d_max) * (p_max + d_max) < 32768 { no_correlation(&pairs) } else { None };
    }
    // log2 of s; as (2 R s) < 2^15, h^2 s is below 2^29
    let g = (((32000.0 / room).to_bits() >> 23) as i32 - 127).min(8);
    let s = (1 << g) as f32;
    let part = |k: f32, x: __m256i, e: __m256i| {
        let (x, e) = (floats(x), floats(e));
        let (k, s) = (_mm256_set1_ps(k * (1.0 / 32768.0)), _mm256_set1_ps(s));
        let one = |i: usize| _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(_mm256_mul_ps(x[i], x[i]), k), e[i]), s);
        rounded([one(0), one(1)])
    };
    let cols = |k: f32| [part(k, d[0], ed[0]), part(k, d[1], ed[1])];
    let up = (d_max | 1).leading_zeros() as i32 - 17;
    let d8 = [0, 1].map(|t: usize| _mm256_sll_epi16(apply(d[t], sd[t]), _mm_cvtsi32_si128(up)));
    let factor = 2.0 * s / (1 << (up & 31)) as f32;
    let least = _mm256_set1_epi16(-(36 + (3 << g >> 1)) as i16);
    let open = |v: Row| bits32([_mm256_cmpgt_epi16(v[0], least), _mm256_cmpgt_epi16(v[1], least)]);

    // h[61 - 2j], 0 at the end, and h[62 - 2j]
    let z = _mm256_setzero_si256();
    let (some, more) = (_mm_cvtsi32_si128(g / 2), _mm_cvtsi32_si128(g - g / 2));
    let [h1, h0] = split(h).map(|v| back(v).map(|v| _mm256_sll_epi16(v, some)));
    let h0 = [earlier1(h0[0], h0[1]), earlier1(h0[1], z)];
    let mut f = [0i16; L_SUBFR];
    for n in 0..L_SUBFR / 16 {
        st16(at_mut(&mut f, 16 * n), _mm256_sll_epi16(ld16(at(h, 16 * n)), more));
    }
    let mut xs = [0i16; NB_POS_2T];
    for b in 0..2 {
        st16(at_mut(&mut xs, 16 * b), rounded(scaled(floats(apply(p[b], sp[b])), k * factor)));
    }
    let mut col = cols(k);
    let row = [part(k, p[0], ep[0]), part(k, p[1], ep[1])];
    // The correlations of a row are those of the row before, one j on and with two
    // more products.
    let mut c = [z; 2];
    let mut r = [[0i16; NB_POS_2T]; NB_POS_2T];
    let mut most = [0i16; NB_POS_2T];
    for (b, r) in r.chunks_exact_mut(8).enumerate() {
        let mut m = [z; 8];
        for (n, (r, m)) in r.iter_mut().zip(&mut m).enumerate() {
            let n = 8 * b + n;
            let (f0, f1) = (_mm256_set1_epi16(f[2 * n]), _mm256_set1_epi16(f[2 * n + 1]));
            let x = _mm256_set1_epi16(xs[n]);
            let after = [c[1], z];
            let mut one = |t: usize| {
                let two = _mm256_add_epi16(_mm256_mulhrs_epi16(h0[t], f0), _mm256_mulhrs_epi16(h1[t], f1));
                c[t] = _mm256_add_epi16(earlier1(c[t], after[t]), two);
                st16(at_mut(r, 16 * t), c[t]);
                _mm256_add_epi16(col[t], _mm256_abs_epi16(_mm256_sub_epi16(_mm256_mulhrs_epi16(d8[t], x), c[t])))
            };
            *m = _mm256_max_epi16(one(0), one(1));
        }
        // the largest one of each
        macro_rules! both {
            ($lo:ident $hi:ident $a:expr, $b:expr) => {
                _mm256_max_epi16($lo($a, $b), $hi($a, $b))
            };
        }
        let two = |i: usize| both!(_mm256_unpacklo_epi16 _mm256_unpackhi_epi16 m[i], m[i + 1]);
        let four = |i: usize| both!(_mm256_unpacklo_epi32 _mm256_unpackhi_epi32 two(i), two(i + 2));
        let (l, h) = halves(both!(_mm256_unpacklo_epi64 _mm256_unpackhi_epi64 four(0), four(4)));
        st8(at_mut(&mut most, 8 * b), _mm_max_epi16(l, h));
    }
    let most = ld32(&most);
    let most = [_mm256_add_epi16(most[0], row[0]), _mm256_add_epi16(most[1], row[1])];
    let mut left = open(most);
    // the scores of row n with another K, with all parts of it
    let scores = |k: f32, col: &Row, n: usize| {
        let i = NB_POS_2T - 1 - n;
        let (p, neg) = (dn[2 * i] as f32, sign[2 * i] < 0);
        let near = |v: f32| _mm256_broadcastw_epi16(_mm_cvtsi32_si128(_mm_cvtss_si32(_mm_set_ss(v))));
        let row = near((p * p * k * (1.0 / 32768.0) - diag[0][i] as f32) * s);
        let x = near(if neg { -p } else { p } * k * factor);
        [0, 1].map(|t: usize| {
            let both = _mm256_sub_epi16(_mm256_mulhrs_epi16(d8[t], x), ld16(at(&r[n], 16 * t)));
            _mm256_add_epi16(_mm256_add_epi16(col[t], row), _mm256_abs_epi16(both))
        })
    };
    if left.count_ones() > MANY {
        let n = first(most);
        let (sq, en) = pairs.exact(NB_POS_2T - 1 - n, first(scores(k, &col, n)));
        if en <= 0 {
            return None;
        }
        k = k.min(en as f32 / sq as f32);
        col = cols(k);
    }

    let (mut best, mut sq0, mut en0) = (0, -1i32, 1i32);
    while left != 0 {
        // rows from the last one here, the first one of the C
        let n = 31 - left.leading_zeros() as usize & 31;
        left ^= 1 << n;
        let mut open = open(scores(k, &col, n));
        while open != 0 {
            let (i, j) = (NB_POS_2T - 1 - n, open.trailing_zeros() as usize);
            open &= open - 1;
            let (sq, en) = pairs.exact(i, j);
            if en <= 0 {
                return None;
            }
            if sq * en0 > sq0 * en {
                (best, sq0, en0) = (i * NB_POS_2T + j, sq, en);
            }
        }
    }
    Some((2 * (best / NB_POS_2T), 2 * (best % NB_POS_2T) + 1))
}
/// If sq is 0 for all pairs the first one with any energy wins.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn no_correlation(pairs: &Pairs) -> Option<(usize, usize)> {
    let ij = (0..NB_POS_2T * NB_POS_2T).find(|&n| pairs.exact(n / NB_POS_2T, n % NB_POS_2T).1 > 0).unwrap_or(0);
    Some((2 * (ij / NB_POS_2T), 2 * (ij % NB_POS_2T) + 1))
}
