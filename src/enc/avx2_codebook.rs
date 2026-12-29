//! AVX2 versions of the kernels in codebook.rs. A kernel that returns `false` or
//! `None` has seen a signal too loud for its sums: the scalar one takes over.

use super::avx2::{l1, peak, QUIET};
use super::codebook::*;
use super::kernels::{L_SUBFR, M};
use super::ops::*;
use super::pulses::{Begun, Quiet, Room, PULSES_MAX};
use super::{avx2_index, avx2_single, avx2_two};
use crate::avx2::*;
use crate::simd::{Avx2, Scalar};
use core::arch::x86_64::*;

// SAFETY of every call below: an `Avx2` value exists only on a CPU with AVX2 (simd.rs).
impl Codebook for Avx2 {
    #[inline(always)]
    fn cor_h_x(self, h: &[i16; L_SUBFR], x: &[i16; L_SUBFR], dn: &mut [i16; L_SUBFR]) {
        // SAFETY: as above.
        if !unsafe { cor_h_x(h, x, dn) } {
            Scalar.cor_h_x(h, x, dn);
        }
    }
    #[inline(always)]
    fn impulse(self, a: &[i16; M + 1], x: &mut [i16; L_SUBFR]) {
        // SAFETY: as above.
        unsafe { impulse(a, x) }
    }
    #[inline(always)]
    fn signs(self, a: i16, cn: &[i16; L_SUBFR], b: i16, dn: &mut [i16; L_SUBFR]) -> ([i16; L_SUBFR], [i16; L_SUBFR]) {
        // SAFETY: as above.
        unsafe { signs(a, cn, b, dn) }
    }
    #[inline(always)]
    fn table(self, h: &[i16; L_SUBFR], r: &mut Table) {
        // SAFETY: as above.
        unsafe { table(h, &backwards(h), r) }
    }
    #[inline(always)]
    fn table_diag(self, h: &[i16; L_SUBFR], r: &mut Table, d: &mut Diag) {
        // SAFETY: as above.
        unsafe {
            let hq = backwards(h);
            table(h, &hq, r);
            diag(&hq, d);
        }
    }
    #[inline(always)]
    fn by_track(self, x: &[i16; L_SUBFR]) -> Tracks<i16> {
        // SAFETY: as above.
        unsafe { by_track(x) }
    }
    #[inline(always)]
    fn cross_rows(self, r: &Table, sign: &Tracks<i16>, order: &Order, cross: &mut Cross) {
        // SAFETY: as above.
        unsafe { cross_rows(r, sign, order, cross) }
    }
    #[inline(always)]
    fn add_rows(self, sum: &mut Tracks<i32>, x: &Tracks<i32>, sx: i16, y: &Tracks<i32>, sy: i16) {
        // SAFETY: as above.
        unsafe { add_rows(sum, x, sx, y, sy) }
    }
    #[inline(always)]
    fn round_cor(self, sum: &[i32; NB_POS], sign: &[i16; NB_POS], diag: &[i16; NB_POS]) -> [i16; NB_POS] {
        // SAFETY: as above.
        unsafe { round_cor(sum, sign, diag) }
    }
    #[inline(always)]
    fn best8(self, x: &[i16; L_SUBFR]) -> Order {
        // SAFETY: as above.
        unsafe { best8(x) }
    }
    #[inline(always)]
    fn pulses(self, q: &Quiet, room: &mut Room, cross: &mut Cross) -> Option<[usize; PULSES_MAX]> {
        // SAFETY: as above.
        unsafe { super::pulses_avx2::pulses(q, room, cross) }
    }
    #[inline(always)]
    fn cross_corr(self, h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], r: &mut Cross) {
        // SAFETY: as above.
        if !unsafe { cross_corr(h, sign, r) } {
            Scalar.cross_corr(h, sign, r);
        }
    }
    #[inline(always)]
    fn cor_h_vec(
        self,
        h: &Padded,
        vec: &[i16; L_SUBFR],
        tx: usize,
        ty: usize,
        sign: &[i16; L_SUBFR],
        diag: &Diag,
        cor_x: &mut [i16; NB_POS],
        cor_y: &mut [i16; NB_POS],
    ) {
        // SAFETY: as above.
        if !unsafe { cor_h_vec(h, vec, [tx & 3, ty & 3], sign, diag, [&mut *cor_x, &mut *cor_y]) } {
            Scalar.cor_h_vec(h, vec, tx, ty, sign, diag, cor_x, cor_y);
        }
    }
    #[inline(always)]
    fn search_pair(self, s: &PairSearch, b: &Pair) -> Pair {
        if b.alp.unsigned_abs() > ALP_MAX {
            return search_pair(s, b);
        }
        // SAFETY: as above.
        unsafe { search::<false>(s, b) }.unwrap_or_else(|| search_pair(s, b))
    }
    #[inline(always)]
    fn search_quiet(self, s: &PairSearch, b: &Pair) -> Pair {
        // SAFETY: as above.
        unsafe { search::<true>(s, b) }.unwrap_or_else(|| search_pair(s, b))
    }
    #[inline(always)]
    fn search_two(self, dn: &[i16; L_SUBFR], h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], diag: &[[i16; NB_POS_2T]; 2]) -> (usize, usize) {
        // SAFETY: as above.
        unsafe { avx2_two::search_two(dn, h, sign, diag) }.unwrap_or_else(|| Scalar.search_two(dn, h, sign, diag))
    }
    #[inline(always)]
    fn single(self, q: &Quiet, _: &mut Room, cross: &Cross) -> Option<Begun> {
        // SAFETY: as above.
        Some(unsafe { avx2_single::single(q, cross) })
    }
    #[inline(always)]
    fn half_energies(self, h: &[i16; L_SUBFR]) -> [[i16; NB_POS_2T]; 2] {
        // SAFETY: as above.
        unsafe { avx2_two::half_energies(h) }.unwrap_or_else(|| Scalar.half_energies(h))
    }
    #[inline(always)]
    fn indices(self, bits: u8, pos: &[u64; 4]) -> [i32; 4] {
        // SAFETY: as above.
        unsafe { avx2_index::indices(bits, pos) }
    }
    #[inline(always)]
    fn add2(self, vec: &mut [i16; L_SUBFR], p0: &[i16; L_SUBFR], p1: &[i16; L_SUBFR]) {
        // SAFETY: as above.
        unsafe { add2(vec, p0, p1) }
    }
}

/// `convolve` the other way round: output n is 1 + 2 * the sum of x[n + k] * h[k].
#[inline]
#[target_feature(enable = "avx2")]
fn cor_h_x(h: &[i16; L_SUBFR], x: &[i16; L_SUBFR], dn: &mut [i16; L_SUBFR]) -> bool {
    if l1(h) * peak(x) >= QUIET {
        return false;
    }
    let mut xz = [0i16; L_SUBFR + 16];
    xz[..L_SUBFR].copy_from_slice(x);
    let mut hp = [0i32; L_SUBFR / 2];
    for i in 0..4 {
        st8w(at_mut(&mut hp, 8 * i), ld16(at(h, 16 * i)));
    }
    let z = _mm256_setzero_si256();
    let (mut y, mut m) = ([(z, z); 4], (z, z));
    for (b, y) in y.iter_mut().enumerate() {
        let (mut e, mut o) = (z, z);
        for (j, &h) in hp[..L_SUBFR / 2 - 8 * b].iter().enumerate() {
            let h = _mm256_set1_epi32(h);
            let x: &[i16; 17] = at(&xz, 16 * b + 2 * j);
            e = _mm256_add_epi32(e, _mm256_madd_epi16(ld16(at(x, 0)), h));
            o = _mm256_add_epi32(o, _mm256_madd_epi16(ld16(at(x, 1)), h));
        }
        let out = |s| _mm256_add_epi32(_mm256_slli_epi32::<1>(s), _mm256_set1_epi32(1));
        *y = (out(e), out(o));
        // tracks 0 and 2 in turns, and 1 and 3
        m = (_mm256_max_epi32(m.0, _mm256_abs_epi32(y.0)), _mm256_max_epi32(m.1, _mm256_abs_epi32(y.1)));
    }
    let top = |m| {
        let (a, b) = halves(m);
        let m = _mm_max_epi32(a, b);
        let m = _mm_max_epi32(m, _mm_unpackhi_epi64(m, m));
        [_mm_cvtsi128_si32(m), _mm_extract_epi32::<1>(m)]
    };
    let (e, o) = (top(m.0), top(m.1));
    let tot = [e[0], o[0], e[1], o[1]].iter().fold(1, |t, &m| l_add(l_add(t, m >> 2), m >> 3));
    // The largest |y| is below 8/3 tot + 8, or tot on its rail: with this shift it
    // stays below 2^30, and neither the shift nor the rounding saturates.
    let j = norm32(tot) as i32 - 4;
    let (up, down) = (_mm_cvtsi32_si128(j.max(0)), _mm_cvtsi32_si128((-j).max(0)));
    for (b, y) in y.into_iter().enumerate() {
        let out = |y| {
            let y = _mm256_sra_epi32(_mm256_sll_epi32(y, up), down);
            _mm256_srai_epi32::<16>(_mm256_add_epi32(y, _mm256_set1_epi32(0x8000)))
        };
        st16(at_mut(dn, 16 * b), weave(out(y.0), out(y.1)));
    }
    true
}

/// The outputs before the previous four are summed up in vectors, while the serial
/// part, which takes the last four from registers, is still at those.
#[inline]
#[target_feature(enable = "avx2")]
fn impulse(a: &[i16; M + 1], x: &mut [i16; L_SUBFR]) {
    // -a may not fit 16 bits: a sum to take off, with a itself. t[p][i]: the taps
    // that meet the pair p + 1 before the block for output i
    let b = |k: usize| if k <= M { a[k] } else { 0 };
    let t: [__m128i; 6] = core::array::from_fn(|p| {
        let c: [i16; 8] = core::array::from_fn(|i| b(i / 2 + 2 * (p + 2) + 2 - i % 2));
        ld8(&c)
    });
    let c: [i32; 8] = core::array::from_fn(|k| a[k] as i32);
    // `s` holds the sum and half a unit of the output
    let out = |s: i32| {
        let y = s >> 12;
        if y != y as i16 as i32 {
            keep_branch();
            let l = s.wrapping_sub(0x800);
            return ((l >> 12) + (l >> 11 & 1)).clamp(-32768, 32767);
        }
        y
    };
    let mut p = [0i32; 4];
    // the pairs before those four, the oldest first
    let mut h = [0i32; 6];
    for x in x.chunks_exact_mut(4) {
        let x = at_mut(x, 0);
        let mut s = _mm_setzero_si128();
        for (t, &h) in t.iter().rev().zip(&h) {
            s = _mm_add_epi32(s, _mm_madd_epi16(_mm_set1_epi32(h), *t));
        }
        let i = _mm_add_epi32(_mm_slli_epi32::<14>(_mm_cvtepi16_epi32(ld4(x))), _mm_set1_epi32(0x800));
        let mut v = [0i32; 4];
        st4w(&mut v, _mm_sub_epi32(i, s));
        let sub = |s: i32, k: usize, y: i32| s.wrapping_sub(c[k].wrapping_mul(y));
        let past = |i: usize| sub(sub(sub(sub(v[i], i + 4, p[0]), i + 3, p[1]), i + 2, p[2]), i + 1, p[3]);
        let y0 = out(past(0));
        let y1 = out(sub(past(1), 1, y0));
        let y2 = out(sub(sub(past(2), 2, y0), 1, y1));
        let y3 = out(sub(sub(sub(past(3), 3, y0), 2, y1), 1, y2));
        h = [h[2], h[3], h[4], h[5], two(p[0] as i16, p[1] as i16), two(p[2] as i16, p[3] as i16)];
        p = [y0, y1, y2, y3];
        *x = p.map(|v| v as i16);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn signs(a: i16, cn: &[i16; L_SUBFR], b: i16, dn: &mut [i16; L_SUBFR]) -> ([i16; L_SUBFR], [i16; L_SUBFR]) {
    let (mut sign, mut size) = ([0; L_SUBFR], [0; L_SUBFR]);
    let (ab, most) = (_mm256_set1_epi32(two(a, b)), _mm256_set1_epi16(i16::MAX));
    for i in 0..4 {
        let (c, d) = (ld16(at(cn, 16 * i)), ld16(at(dn, 16 * i)));
        let part = |v| _mm256_srai_epi32::<7>(_mm256_madd_epi16(v, ab));
        let s = _mm256_packs_epi32(part(_mm256_unpacklo_epi16(c, d)), part(_mm256_unpackhi_epi16(c, d)));
        let neg = _mm256_srai_epi16::<15>(s);
        st16(at_mut(&mut sign, 16 * i), _mm256_xor_si256(neg, most));
        st16(at_mut(&mut size, 16 * i), _mm256_min_epu16(_mm256_abs_epi16(s), most));
        st16(at_mut(dn, 16 * i), _mm256_subs_epi16(_mm256_xor_si256(d, neg), neg));
    }
    (sign, size)
}

/// Value and position in one number, the earlier position the larger one. The two
/// halves of every track side by side through a sorting network, then the larger
/// half of both merged.
#[inline]
#[target_feature(enable = "avx2")]
fn best8(x: &[i16; L_SUBFR]) -> Order {
    let mut v = [_mm256_setzero_si256(); 8];
    for i in 0..4 {
        let x = _mm256_set_m128i(ld8(at(x, 8 * i + 32)), ld8(at(x, 8 * i)));
        let low = |i: i16| _mm256_set_m128i(_mm_set1_epi16(7 - i), _mm_set1_epi16(15 - i));
        v[2 * i] = _mm256_unpacklo_epi16(low(2 * i as i16), x);
        v[2 * i + 1] = _mm256_unpackhi_epi16(low(2 * i as i16 + 1), x);
    }
    macro_rules! order {
        ($max:ident $min:ident $v:ident $($a:literal $b:literal)*) => { $(
            ($v[$a], $v[$b]) = ($max($v[$a], $v[$b]), $min($v[$a], $v[$b]));
        )* };
    }
    order!(_mm256_max_epi32 _mm256_min_epi32 v 0 2 1 3 4 6 5 7);
    order!(_mm256_max_epi32 _mm256_min_epi32 v 0 4 1 5 2 6 3 7);
    order!(_mm256_max_epi32 _mm256_min_epi32 v 0 1 2 3 4 5 6 7);
    order!(_mm256_max_epi32 _mm256_min_epi32 v 2 4 3 5);
    order!(_mm256_max_epi32 _mm256_min_epi32 v 1 4 3 6);
    order!(_mm256_max_epi32 _mm256_min_epi32 v 1 2 3 4 5 6);
    let mut w: [__m128i; 8] = core::array::from_fn(|i| _mm_max_epi32(halves(v[i]).0, halves(v[7 - i]).1));
    order!(_mm_max_epi32 _mm_min_epi32 w 0 4 1 5 2 6 3 7);
    order!(_mm_max_epi32 _mm_min_epi32 w 0 2 1 3 4 6 5 7);
    order!(_mm_max_epi32 _mm_min_epi32 w 0 1 2 3 4 5 6 7);
    // the lowest octets of four ranks in one lane per track
    let four = |a: __m128i, b: __m128i, c: __m128i, d: __m128i| {
        let two = |a, b| _mm_blend_epi16::<0b1010_1010>(a, _mm_slli_epi32::<16>(b));
        _mm_or_si128(two(a, c), _mm_slli_epi16::<8>(two(b, d)))
    };
    let (a, b) = (four(w[0], w[1], w[2], w[3]), four(w[4], w[5], w[6], w[7]));
    let low = _mm_set1_epi8(15);
    let mut r = [[0; 8]; 4];
    for (i, v) in [_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b)].into_iter().enumerate() {
        let v = _mm_xor_si128(v, low);
        r[2 * i] = _mm_cvtsi128_si64(v).to_le_bytes();
        r[2 * i + 1] = _mm_extract_epi64::<1>(v).to_le_bytes();
    }
    r
}

/// Sixteen lanes of 32 bits.
pub(super) type Wide = [__m256i; 2];
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn ldw(x: &[i32; NB_POS]) -> Wide {
    [ld8w(at(x, 0)), ld8w(at(x, 8))]
}
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn stw(x: &mut [i32; NB_POS], v: Wide) {
    st8w(at_mut(x, 0), v[0]);
    st8w(at_mut(x, 8), v[1]);
}
/// Lanes i + 1; the last one is that of `end`.
#[inline]
#[target_feature(enable = "avx2")]
fn on_by_one(v: Wide, end: __m256i) -> Wide {
    let next = |a, b| _mm256_alignr_epi8::<4>(_mm256_permute2x128_si256::<0x21>(a, b), a);
    [next(v[0], v[1]), next(v[1], end)]
}
/// The upper halves of the lanes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn upper(v: Wide) -> __m256i {
    narrow(_mm256_srai_epi32::<16>(v[0]), _mm256_srai_epi32::<16>(v[1]))
}
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn narrow(a: __m256i, b: __m256i) -> __m256i {
    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(a, b))
}
/// h[63 - q] over the positions q of each track, the upper half of each lane zero.
#[inline]
#[target_feature(enable = "avx2")]
fn backwards(h: &[i16; L_SUBFR]) -> [Wide; 4] {
    let r = by_track(&core::array::from_fn(|q| h[L_SUBFR - 1 - q]));
    r.map(|r| [_mm256_cvtepu16_epi32(ld8(at(&r, 0))), _mm256_cvtepu16_epi32(ld8(at(&r, 8)))])
}

/// As the scalar one: the sums stay in registers and change tracks from row to
/// row; those that leave track 0 move by a lane.
#[inline]
#[target_feature(enable = "avx2")]
fn table(h: &[i16; L_SUBFR], hq: &[Wide; 4], r: &mut Table) {
    let z = _mm256_setzero_si256();
    let mut c = [[z; 2]; 4];
    for (&h, r) in h.iter().zip(r.0.as_flattened_mut()) {
        // below 2^13 before
        let g = _mm256_set1_epi16(4 * h);
        c = [c[1], c[2], c[3], on_by_one(c[0], z)];
        for ((c, hq), r) in c.iter_mut().zip(hq).zip(r) {
            c[0] = _mm256_add_epi32(c[0], _mm256_madd_epi16(hq[0], g));
            c[1] = _mm256_add_epi32(c[1], _mm256_madd_epi16(hq[1], g));
            stw(r, *c);
        }
    }
}

/// `Codebook::table_diag` without the table: r(p, p) is four times the sum of the squares
/// of hq from p on.
#[inline]
#[target_feature(enable = "avx2")]
fn diag(hq: &[Wide; 4], d: &mut Diag) {
    let add = |a: Wide, b: Wide| [_mm256_add_epi32(a[0], b[0]), _mm256_add_epi32(a[1], b[1])];
    // over the tracks from t on, at each place
    let mut s = hq.map(|h| h.map(|h| _mm256_madd_epi16(h, h)));
    for t in (0..3).rev() {
        s[t] = add(s[t], s[t + 1]);
    }
    // all four tracks at the places behind, and half a unit
    let from = |v: __m256i| {
        let v = _mm256_add_epi32(v, _mm256_srli_si256::<4>(v));
        let v = _mm256_add_epi32(v, _mm256_srli_si256::<8>(v));
        _mm256_add_epi32(v, _mm256_shuffle_epi32::<0>(_mm256_permute2x128_si256::<0x81>(v, v)))
    };
    let high = from(s[0][1]);
    let low = _mm256_add_epi32(from(s[0][0]), _mm256_broadcastd_epi32(_mm256_castsi256_si128(high)));
    let half = _mm256_set1_epi32(1 << 14);
    let rest = [low, high].map(|v| _mm256_add_epi32(v, half));
    let rest = [_mm256_sub_epi32(rest[0], s[0][0]), _mm256_sub_epi32(rest[1], s[0][1])];
    for (d, s) in d.iter_mut().zip(s) {
        let [a, b] = add(s, rest).map(|v| _mm256_srai_epi32::<15>(v));
        st16(d, narrow(a, b));
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn by_track(x: &[i16; L_SUBFR]) -> Tracks<i16> {
    // two samples of a track next to each other, then four vectors into one
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
    let v: [__m256i; 4] = core::array::from_fn(|i| _mm256_shuffle_epi8(ld16(at(x, 16 * i)), order));
    let (a, b) = (_mm256_unpacklo_epi32(v[0], v[1]), _mm256_unpackhi_epi32(v[0], v[1]));
    let (c, d) = (_mm256_unpacklo_epi32(v[2], v[3]), _mm256_unpackhi_epi32(v[2], v[3]));
    let sort = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut r = [[0; NB_POS]; 4];
    let t = [_mm256_unpacklo_epi64(a, c), _mm256_unpackhi_epi64(a, c), _mm256_unpacklo_epi64(b, d), _mm256_unpackhi_epi64(b, d)];
    for (r, t) in r.iter_mut().zip(t) {
        st16(r, _mm256_permutevar8x32_epi32(t, sort));
    }
    r
}

/// mult(v, s) for s = 32767 where `neg` is 0 and -32768 where it is -1; v is not -32768.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn signed(v: __m256i, neg: __m256i) -> __m256i {
    let less = _mm256_andnot_si256(neg, _mm256_cmpgt_epi16(v, _mm256_setzero_si256()));
    _mm256_sub_epi16(_mm256_xor_si256(_mm256_add_epi16(v, less), neg), neg)
}
/// The same for any v: -32768 becomes what -32767 does, with either sign.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn signed_any(v: __m256i, neg: __m256i) -> __m256i {
    signed(_mm256_max_epi16(v, _mm256_set1_epi16(-i16::MAX)), neg)
}
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn negative(s: &[i16; NB_POS]) -> __m256i {
    _mm256_srai_epi16::<15>(ld16(s))
}
/// One bit per lane of a mask.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn bits(m: __m256i) -> u32 {
    let (a, b) = halves(m);
    _mm_movemask_epi8(_mm_packs_epi16(a, b)) as u32
}

#[inline]
#[target_feature(enable = "avx2")]
fn cross_rows(r: &Table, sign: &Tracks<i16>, order: &Order, cross: &mut Cross) {
    let half = _mm256_set1_epi32(1 << 16);
    for (t, cross) in cross.iter_mut().enumerate() {
        let u = (t + 1) & 3;
        let neg = ld16(&sign[u]);
        for i in order[t].map(|i| i as usize) {
            let v = ldw(&r.row(4 * i + t)[u]).map(|v| _mm256_srai_epi32::<17>(_mm256_add_epi32(v, half)));
            // both are 32767 or -32768: 0 or -1
            let n = _mm256_set1_epi16(sign[t][i]);
            st16(at_mut(cross, NB_POS * i), signed(narrow(v[0], v[1]), _mm256_xor_si256(neg, n)));
        }
    }
}
#[inline]
#[target_feature(enable = "avx2")]
fn add_rows(sum: &mut Tracks<i32>, x: &Tracks<i32>, sx: i16, y: &Tracks<i32>, sy: i16) {
    let s = |s: i16| _mm256_set1_epi32((s >> 15 | 1) as i32);
    let (sx, sy) = (s(sx), s(sy));
    for (sum, (x, y)) in sum.iter_mut().zip(x.iter().zip(y)) {
        for o in [0, 8] {
            let l = _mm256_add_epi32(_mm256_sign_epi32(ld8w(at(x, o)), sx), _mm256_sign_epi32(ld8w(at(y, o)), sy));
            let sum = at_mut(sum, o);
            st8w(sum, _mm256_add_epi32(ld8w(sum), l));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn round_cor(sum: &[i32; NB_POS], sign: &[i16; NB_POS], diag: &[i16; NB_POS]) -> [i16; NB_POS] {
    let mut r = [0; NB_POS];
    st16(&mut r, _mm256_adds_epi16(signed_any(upper(ldw(sum)), negative(sign)), ld16(diag)));
    r
}

/// Row p = 4i + t is r(p, q) = sum of h[63 - p - s] * h[63 - q - s] over the 16
/// positions q of the next track. r(p - 1, q - 1) is one product more than r(p, q),
/// so the rows from the last one up share one set of sums, which move by a lane
/// where q - 1 falls into the track's position before.
#[inline]
#[target_feature(enable = "avx2")]
fn cross_corr(h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], r: &mut Cross) -> bool {
    if peak(h) >= 16384 || energy(h) >= 0x3fff_0000 {
        return false;
    }
    let hq = backwards(h);
    let neg = by_track(sign).map(|s| ld16(&s));
    let half = _mm256_set1_epi32(0x8000);
    let mut c = [half; 2];
    for (n, &h) in h.iter().enumerate() {
        let p = L_SUBFR - 1 - n;
        let (i, t) = (p >> 2, p & 3);
        let u = (t + 1) & 3;
        if u == 3 {
            c = on_by_one(c, half);
        }
        let g = _mm256_set1_epi16(2 * h);
        c = [_mm256_add_epi32(c[0], _mm256_madd_epi16(hq[u][0], g)), _mm256_add_epi32(c[1], _mm256_madd_epi16(hq[u][1], g))];
        let n = _mm256_set1_epi16(sign[p]);
        st16(at_mut(&mut r[t], NB_POS * i), signed(upper(c), _mm256_xor_si256(neg[u], n)));
    }
    true
}

/// Sixteen outputs per track, four samples apart: pairs of samples at the same place
/// of all of them are one vector.
#[inline]
#[target_feature(enable = "avx2")]
fn cor_h_vec(h: &Padded, vec: &[i16; L_SUBFR], tracks: [usize; 2], sign: &[i16; L_SUBFR], diag: &Diag, cor: [&mut [i16; NB_POS]; 2]) -> bool {
    let h: &[i16; L_SUBFR] = at(h, L_SUBFR);
    if l1(h) * peak(vec) >= 0x7fff_ffff - 0x2000 {
        return false;
    }
    // p[r][m]: the samples 4m + r and the next; zeros behind the end
    let mut p = [[0i32; NB_POS + 24]; 4];
    let mut v = [0i16; L_SUBFR + 1];
    v[..L_SUBFR].copy_from_slice(vec);
    for r in 0..2 {
        for m in [0, 8] {
            let (a, b) = (ld16(at(&v, 4 * m + r)), ld16(at(&v, 4 * m + r + 16)));
            let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
            let order = |v| _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(v));
            st8w(at_mut(&mut p[r], m), order(_mm256_shuffle_ps::<0b10_00_10_00>(a, b)));
            st8w(at_mut(&mut p[r + 2], m), order(_mm256_shuffle_ps::<0b11_01_11_01>(a, b)));
        }
    }
    let half = _mm256_set1_epi32(1 << 13);
    for (t, cor) in tracks.into_iter().zip(cor) {
        let mut s = [half; 2];
        for j in 0..L_SUBFR / 2 {
            let c = _mm256_set1_epi32(two(h[2 * j], h[2 * j + 1]));
            let q = t + 2 * j;
            let x: &[i32; 16] = at(&p[q & 3], q >> 2);
            s[0] = _mm256_add_epi32(s[0], _mm256_madd_epi16(ld8w(at(x, 0)), c));
            if j < L_SUBFR / 4 {
                s[1] = _mm256_add_epi32(s[1], _mm256_madd_epi16(ld8w(at(x, 8)), c));
            }
        }
        let c = narrow(_mm256_srai_epi32::<14>(s[0]), _mm256_srai_epi32::<14>(s[1]));
        let sg: [i16; NB_POS] = core::array::from_fn(|i| sign[4 * i + t]);
        st16(cor, _mm256_adds_epi16(signed_any(c, negative(&sg)), ld16(&diag[t])));
    }
    true
}

/// Squared correlation, energy and order of sixteen candidates.
#[derive(Clone, Copy)]
pub(super) struct Cand {
    pub(super) sq: __m256i,
    pub(super) en: __m256i,
    pub(super) od: __m256i,
}
/// sq of b times en of a less the same the other way round, + `first`: all lanes
/// where this is above 0.
#[inline]
#[target_feature(enable = "avx2")]
fn beats(b: &Cand, a: &Cand, first: __m256i) -> __m256i {
    let less = _mm256_sub_epi16(_mm256_setzero_si256(), b.en);
    let part = |s, e, f| _mm256_sub_epi32(_mm256_madd_epi16(s, e), f);
    let l = part(_mm256_unpacklo_epi16(b.sq, a.sq), _mm256_unpacklo_epi16(a.en, less), _mm256_unpacklo_epi16(first, first));
    let h = part(_mm256_unpackhi_epi16(b.sq, a.sq), _mm256_unpackhi_epi16(a.en, less), _mm256_unpackhi_epi16(first, first));
    // with its sign, and 0 only for 0
    _mm256_cmpgt_epi16(_mm256_packs_epi32(l, h), _mm256_setzero_si256())
}
#[inline]
#[target_feature(enable = "avx2")]
fn pick(w: __m256i, b: &Cand, a: &Cand) -> Cand {
    let p = |b, a| _mm256_blendv_epi8(a, b, w);
    Cand { sq: p(b.sq, a.sq), en: p(b.en, a.en), od: p(b.od, a.od) }
}
/// Per lane the better of two, the earlier one on a tie.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn better(a: &Cand, b: &Cand) -> Cand {
    pick(beats(b, a, _mm256_cmpgt_epi16(a.od, b.od)), b, a)
}
/// The best of all lanes: its order and energy.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn best_lane(mut a: Cand) -> (i16, i16) {
    macro_rules! fold {
        ($f:expr) => {
            let f = $f;
            a = better(&a, &Cand { sq: f(a.sq), en: f(a.en), od: f(a.od) });
        };
    }
    fold!(|v| _mm256_permute4x64_epi64::<0b01_00_11_10>(v));
    fold!(|v| _mm256_shuffle_epi32::<0b01_00_11_10>(v));
    fold!(|v| _mm256_shuffle_epi32::<0b10_11_00_01>(v));
    fold!(|v| _mm256_srli_epi32::<16>(v));
    (_mm256_extract_epi16::<0>(a.od) as i16, _mm256_extract_epi16::<0>(a.en) as i16)
}
/// mult(q, q), for -32768 too: 2^15 * (2^16 - 1) / 2^16 is what it saturates to.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn square(q: __m256i) -> __m256i {
    let a = _mm256_abs_epi16(q);
    _mm256_mulhi_epu16(a, _mm256_adds_epu16(a, a))
}

/// Up to this no energy of `search_pair` leaves 16 bits on the way.
const ALP_MAX: u16 = 16383;
/// `search_pair`: the energy is alp + (cor_x + cor_y + 2 cross + 4) / 8, rounded down,
/// which is alp + ((cor_x + cor_y) / 2 + cross + 2) / 4 with both rounded down. Sums in
/// 16 bits where they fit, for `QUIET`; else means of two. `None` when an energy is
/// not positive: then the order of the comparisons matters.
#[inline]
#[target_feature(enable = "avx2")]
fn search<const QUIET: bool>(p: &PairSearch, b: &Pair) -> Option<Pair> {
    let less = _mm256_set1_epi16(i16::MAX);
    // 32767 - x, unsigned: the mean of two such, rounded up, is 32767 less the mean
    // rounded down
    let turned = |v| _mm256_xor_si256(v, less);
    let (dy, cy) = (ld16(p.dn_y), turned(ld16(p.cor_y)));
    // per row: its part of the correlation, and 32767 - cor_x
    let (mut dx, mut cx) = ([0; NB_POS], [0; NB_POS]);
    st16(&mut dx, _mm256_adds_epi16(_mm256_set1_epi16(b.ps), ld16(p.dn_x)));
    st16(&mut cx, turned(ld16(p.cor_x)));
    let (alp, one) = (_mm256_set1_epi16(b.alp), _mm256_set1_epi16(1));
    let mut low = one;
    let mut row = |k: usize| {
        let k = k & 15;
        let sq = square(_mm256_adds_epi16(_mm256_set1_epi16(dx[k]), dy));
        let r = ld16(at(p.cross, NB_POS * k));
        let mean = _mm256_avg_epu16(_mm256_set1_epi16(cx[k]), cy);
        let en = if QUIET {
            // 32767 - mean, and the 2
            let s = _mm256_add_epi16(_mm256_sub_epi16(_mm256_set1_epi16((i16::MAX as i32 + 2) as i16), mean), r);
            _mm256_add_epi16(alp, _mm256_srai_epi16::<2>(s))
        } else {
            let s = turned(_mm256_avg_epu16(mean, turned(r)));
            // (s + 1) / 2
            _mm256_add_epi16(alp, _mm256_sub_epi16(s, _mm256_srai_epi16::<1>(s)))
        };
        low = _mm256_min_epi16(low, en);
        Cand { sq, en, od: _mm256_set1_epi16(ROW[k]) }
    };
    let mut best = Cand { sq: _mm256_set1_epi16(-1), en: one, od: _mm256_setzero_si256() };
    let mut m = bits(_mm256_cmpgt_epi16(_mm256_set1_epi16(p.thres), ld16(p.mark)));
    while m != 0 {
        let mut c = row(m.trailing_zeros() as usize);
        m &= m - 1;
        if m != 0 {
            c = better_row(&c, &row(m.trailing_zeros() as usize));
            m &= m - 1;
        }
        best = better_row(&best, &c);
    }
    if bits(_mm256_cmpgt_epi16(one, low)) != 0 {
        return None;
    }
    best.od = _mm256_add_epi16(best.od, ld16(&IOTA));
    let (od, alp) = best_lane(best);
    let (i, j) = (od as usize >> 4 & 15, od as usize & 15);
    Some(Pair { ix: 4 * i + p.track_x, iy: 4 * j + p.track_y, ps: add(b.ps, add(p.dn_x[i], p.dn_y[j])), alp })
}
/// Per lane the better of a and b, whose order is later in all lanes: a on a tie.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn better_row(a: &Cand, b: &Cand) -> Cand {
    let w = beats(b, a, _mm256_setzero_si256());
    let p = |b, a| _mm256_blendv_epi8(a, b, w);
    Cand { sq: p(b.sq, a.sq), en: p(b.en, a.en), od: _mm256_max_epi16(a.od, _mm256_and_si256(b.od, w)) }
}
/// Order of the first lane of each row.
pub(super) static ROW: [i16; 16] = [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240];
pub(super) static IOTA: [i16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[inline]
#[target_feature(enable = "avx2")]
fn add2(vec: &mut [i16; L_SUBFR], p0: &[i16; L_SUBFR], p1: &[i16; L_SUBFR]) {
    for i in 0..4 {
        let v = at_mut(vec, 16 * i);
        st16(v, _mm256_adds_epi16(ld16(v), _mm256_adds_epi16(ld16(at(p0, 16 * i)), ld16(at(p1, 16 * i)))));
    }
}
