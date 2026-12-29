//! AVX2 version of the pulse-pair searches of a quiet subframe. pulses_neon.rs
//! says how it works and why its result is that of the search pair by pair: one
//! ratio K = en / sq for all candidates, first a guess, then that of the best
//! candidate so far, which rules out nearly all others. The scores have the
//! same three parts here and are no further off than `off` there:
//!   0.5 + a for the product: `vpmulhrsw` rounds as `sqrdmulh` does;
//!   0.5 + 0.5 + a^2/2 for the column, the same;
//!   0.51 for the row, whose square is a float: half a unit for the rounding and,
//!   as the row stays below 2^15, 3 * 2^-24 * 2^15 for the three before it.
//! The approximate reciprocals of `guess` differ from CPU to CPU. They only choose
//! the first K, on which the result does not depend.

use super::avx2_codebook::*;
use super::codebook::*;
use super::pulses::*;
use crate::avx2::*;
use crate::tables::TIPOS;
use core::arch::x86_64::*;

/// What the search needs of a track.
#[derive(Clone, Copy)]
struct Track {
    /// Positions by rank.
    at: [u8; 8],
    /// The same for `pick8`.
    octets: __m128i,
    /// dn by rank, and by position.
    dn: __m128i,
    dns: [i16; NB_POS],
    /// 8 dn, and its square / 2^15.
    dn8: __m256i,
    square: __m256i,
    /// -1 where the sign is negative; the energies of the pulses.
    neg: __m256i,
    diag: __m256i,
    /// The largest size of dn.
    peak: i32,
    /// Two correlations with the next track, times the signs, and 4, for the first
    /// four ranks of both tracks.
    block: __m256i,
}
/// Eight positions as octets for `pick8`: 2p and 2p + 1 in the lowest four bits,
/// and 128 or more in the upper octet from position 8 on.
#[inline]
#[target_feature(enable = "avx2")]
fn octets_of(pos: [u8; 8]) -> __m128i {
    let p = _mm_cvtsi64_si128(i64::from_le_bytes(pos));
    let two = _mm_slli_epi16::<1>(_mm_unpacklo_epi8(p, p));
    _mm_or_si128(two, _mm_set1_epi16(0x100))
}
/// The lanes of v at eight positions.
#[inline]
#[target_feature(enable = "avx2")]
fn pick8(v: __m256i, octets: __m128i) -> __m128i {
    let (a, b) = halves(v);
    let low = _mm_and_si128(octets, _mm_set1_epi8(15));
    let upper = _mm_slli_epi16::<3>(octets);
    _mm_blendv_epi8(_mm_shuffle_epi8(a, low), _mm_shuffle_epi8(b, low), upper)
}
#[inline]
#[target_feature(enable = "avx2")]
fn track(q: &Quiet, t: usize, g: i32, cross: &mut Ranked, tr: &mut Track) {
    let (t, u) = (t & 3, (t + 1) & 3);
    let pos = q.order[t];
    let octets = octets_of(pos);
    let dn = ld16(&q.dns[t]);
    let dn8 = _mm256_slli_epi16::<3>(dn);
    let (neg, up, half) = (ld16(&q.signs[u]), _mm_cvtsi32_si128(g - 2), _mm256_set1_epi32(1 << 16));
    let other = octets_of(q.order[u]);
    let mut block = [_mm_setzero_si128(); 4];
    for (k, cross) in cross[t].iter_mut().enumerate() {
        // as `cross_rows`
        let i = pos[k] as usize & 15;
        let v = ldw(&q.table.row(4 * i + t)[u]).map(|v| _mm256_srai_epi32::<17>(_mm256_add_epi32(v, half)));
        let n = _mm256_set1_epi16(q.signs[t][i]);
        let c = signed(narrow(v[0], v[1]), _mm256_xor_si256(neg, n));
        st16(cross, _mm256_sll_epi16(c, up));
        if k < 4 {
            block[k] = pick8(c, other);
        }
    }
    let rows = _mm256_set_m128i(_mm_unpacklo_epi64(block[2], block[3]), _mm_unpacklo_epi64(block[0], block[1]));
    *tr = Track {
        at: pos,
        octets,
        dn: pick8(dn, octets),
        dns: q.dns[t],
        dn8,
        square: _mm256_mulhrs_epi16(dn8, dn8),
        neg: negative(&q.signs[t]),
        diag: ld16(&q.diag[t]),
        peak: max16u(_mm256_abs_epi16(dn)) as i32,
        block: _mm256_add_epi16(_mm256_slli_epi16::<1>(rows), _mm256_set1_epi16(4)),
    };
}
/// The tracks, and the scale they are made for.
struct Tracks4<'a> {
    t: &'a [Track; 4],
    /// Correlations with the next track, times the signs and 2^(g - 2), by tracks
    /// and ranks.
    cross: &'a mut Ranked,
    /// log2 of the units to one of the energy.
    g: i32,
    /// 2^g
    s: f32,
    /// Scores up to this rule a candidate out.
    out: i32,
    /// The energy of h in those of the search, rounded up.
    e: i32,
    /// By how much a score may come out too low.
    off: f32,
}
impl Tracks4<'_> {
    #[inline(always)]
    fn scale(&mut self) {
        self.s = (1 << self.g) as f32;
        self.out = -((0.375 * self.s + self.off) as i32) - 1;
    }
    /// Half the scale.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn halve(&mut self) -> bool {
        self.g -= 1;
        self.scale();
        for c in self.cross.as_flattened_mut() {
            st16(c, _mm256_srai_epi16::<1>(ld16(c)));
        }
        self.g >= 2
    }
}

/// One iteration of the search.
struct Iter<'a> {
    sums: &'a mut Sums2,
    /// How many pulses the sums of a track are over: `from` for those of `Quiet::start`.
    done: [u8; 4],
    ps: i32,
    alp: i32,
    /// alp / ps^2 in the units of the search.
    ratio: f32,
    /// Track of the next pulse; the one after is on the next track. Both of them.
    t: usize,
    on: [&'a Track; 2],
    /// The pulses so far, counted from the end as the rows of the table are, and the
    /// index in `BY` of the signs of each two.
    ind: [u8; 2 * PAIRS],
    by: [u8; PAIRS],
}
/// Room for the pulses: PULSES_MAX / 2 up to a power of two.
const PAIRS: usize = 16;
/// The signs of two pulses.
static BY: [[i32; 2]; 4] = [[1, 1], [1, -1], [-1, 1], [-1, -1]];

/// Two rows of the table and their signs.
type Rows<'a> = (&'a Tracks<i32>, &'a Tracks<i32>, &'static [i32; 2]);

impl<'a> Iter<'a> {
    /// The pulses j and j + 1 are x and y.
    #[inline(always)]
    fn put(&mut self, q: &Quiet, j: usize, x: usize, y: usize) {
        let j = j / 2 % PAIRS;
        (self.ind[2 * j], self.ind[2 * j + 1]) = (!x as u8, !y as u8);
        self.by[j] = (q.sign[x & 63] as u16 >> 15 << 1 | q.sign[y & 63] as u16 >> 15) as u8;
    }
    /// The rows of the pulses j and j + 1, and their signs.
    #[inline(always)]
    fn rows<'b>(&self, q: &Quiet<'b>, j: usize) -> Rows<'b> {
        let (j, rows) = (j / 2 % PAIRS, q.table.0.as_flattened());
        (&rows[self.ind[2 * j] as usize & 63], &rows[self.ind[2 * j + 1] as usize & 63], &BY[self.by[j] as usize & 3])
    }
    /// The next pulse is number j, on track t: brings the sums of the two tracks
    /// up to it. `from`: the number of pulses in `Quiet::start`. `N`, `I`: other numbers
    /// for each call in the source, so that it is inlined.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn turn<const N: usize, const I: usize>(&mut self, q: &Quiet, tr: &Tracks4<'a>, t: usize, j: usize, step: usize, from: usize) {
        let (t, u) = (t & 3, (t + 1) & 3);
        let (m, n) = (self.done[t] as usize, self.done[u] as usize);
        let mut v = ldw(if m == from { &q.start.cor[t] } else { &self.sums.exact[t] });
        let mut w = ldw(if n == from { &q.start.cor[u] } else { &self.sums.exact[u] });
        // the pairs that only one of them is without: none or one
        let mut i = m.min(n);
        while i < m.max(n) {
            let r = self.rows(q, i);
            if m < n {
                v = plus(r, t, v);
            } else {
                w = plus(r, u, w);
            }
            i += 2;
        }
        while i < j {
            let r = self.rows(q, i);
            (v, w) = (plus(r, t, v), plus(r, u, w));
            i += 2;
        }
        (self.done[t], self.done[u]) = (j as u8, j as u8);
        (self.t, self.on) = (t, [&tr.t[t], &tr.t[u]]);
        self.round(t, 0, step, v);
        self.round(u, 1, step, w);
    }
    /// Keeps the sums v of track t, and what `round_cor` makes of them.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn round(&mut self, t: usize, i: usize, step: usize, v: Wide) {
        let r = self.on[i & 1];
        st16(&mut self.sums.cor[step & 1][i & 1], _mm256_adds_epi16(signed_any(upper(v), r.neg), r.diag));
        stw(&mut self.sums.exact[t & 3], v);
    }
    /// The pulses j and j + 1 are x and y after all: after `turn` for the pulse
    /// j + 2.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn change(&mut self, q: &Quiet, j: usize, x: usize, y: usize, step: usize) {
        let t = [self.t & 3, (self.t + 1) & 3];
        let less = |v: Wide| v.map(|v| _mm256_sub_epi32(_mm256_setzero_si256(), v));
        let v = t.map(|t| less(plus(self.rows(q, j), t, less(ldw(&self.sums.exact[t])))));
        self.put(q, j, x, y);
        for i in 0..2 {
            let v = plus(self.rows(q, j), t[i], v[i]);
            self.round(t[i], i, step, v);
        }
    }
}
/// v and two rows on track t
#[inline]
#[target_feature(enable = "avx2")]
fn plus((x, y, by): Rows, t: usize, v: Wide) -> Wide {
    let (x, y, a, b) = (ldw(&x[t & 3]), ldw(&y[t & 3]), _mm256_set1_epi32(by[0]), _mm256_set1_epi32(by[1]));
    let one = |i: usize| _mm256_add_epi32(v[i], _mm256_add_epi32(_mm256_sign_epi32(x[i], a), _mm256_sign_epi32(y[i], b)));
    [one(0), one(1)]
}
#[inline(always)]
fn ratio(ps: i32, alp: i32) -> f32 {
    alp as f32 / (ps * ps >> 15) as f32
}

/// One step of an iteration on its way.
#[derive(Clone, Copy)]
struct Step<'a> {
    /// `Iter::t` and `Iter::on` of this step.
    t: usize,
    on: [&'a Track; 2],
    /// p << shift, and p^2.
    p: __m128i,
    square: __m256,
    /// The part of the row without K, negated.
    row: __m128i,
    /// s * cor(j) / 8
    col: __m256i,
    /// The factors of s * K: 2^(13 - shift), 2^9, and for `fits`.
    scale: __m128,
    /// What `fits` adds to the products.
    more: __m128i,
    /// s * K, and in the units of `scale`.
    k: f32,
    ks: __m128i,
    /// The first part of `scores`.
    v: __m128i,
    f: Found,
}
/// The pair of a step.
#[derive(Clone, Copy)]
struct Found {
    /// Rank of the first position, the second position.
    k: usize,
    j: usize,
    ps: i32,
    alp: i32,
    ratio: f32,
}
/// Octets of the element k in all elements.
static LANE: [[u8; 32]; 8] = {
    let mut t = [[0; 32]; 8];
    let mut i = 0;
    while i < 256 {
        t[i / 32][i % 32] = (i / 32 * 2 + i % 2) as u8;
        i += 1;
    }
    t
};
/// The largest number for the first k + 1 elements, the lowest one for the others.
static ROWS: [[i16; 8]; 8] = {
    let mut t = [[i16::MIN; 8]; 8];
    let mut i = 0;
    while i < 64 {
        if i % 8 <= i / 8 {
            t[i / 8][i % 8] = i16::MAX;
        }
        i += 1;
    }
    t
};
/// The element k in all elements.
#[inline]
#[target_feature(enable = "avx2")]
fn lane(v: __m256i, k: usize) -> __m256i {
    _mm256_shuffle_epi8(v, ld32b(&LANE[k & 7]))
}
/// The scores of N rows of candidates without the part of the row, which comes
/// second; first the largest one of each row with it, the lowest number for rows
/// that are not to be tried.
#[inline]
#[target_feature(enable = "avx2")]
fn scores<const N: usize>(tr: &Tracks4, w: &Step, tries: usize, d: &mut Scores) -> (__m128i, __m128i) {
    let (ty, cross) = (w.on[1], &tr.cross[w.t & 3]);
    let p = _mm256_broadcastsi128_si256(_mm_mulhrs_epi16(w.p, _mm_broadcastw_epi16(w.ks)));
    let col = _mm256_mulhrs_epi16(ty.square, _mm256_broadcastw_epi16(_mm_srli_si128::<4>(w.ks)));
    let col = _mm256_subs_epi16(col, w.col);
    let none = _mm256_set1_epi16(i16::MIN);
    let mut r = [none; 8];
    macro_rules! row {
        ($($k:literal)*) => { $( if $k < N {
            let v = _mm256_adds_epi16(_mm256_mulhrs_epi16(ty.dn8, lane(p, $k)), col);
            r[$k] = _mm256_subs_epi16(v, ld16(&cross[$k]));
            st16(&mut d[$k], r[$k]);
        } )* };
    }
    row!(0 1 2 3 4 5 6 7);
    // the larger one of neighbours, one row next to the other
    let two = |a, b| _mm256_max_epi16(_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b));
    let four = |a, b| _mm256_max_epi16(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let low = four(two(r[0], r[1]), two(r[2], r[3]));
    let most = if N > 4 {
        let high = four(two(r[4], r[5]), two(r[6], r[7]));
        let (a, b) = halves(_mm256_max_epi16(_mm256_unpacklo_epi64(low, high), _mm256_unpackhi_epi64(low, high)));
        _mm_max_epi16(a, b)
    } else {
        let (a, b) = halves(low);
        let m = _mm_max_epi16(a, b);
        _mm_unpacklo_epi64(_mm_max_epi16(m, _mm_unpackhi_epi64(m, m)), _mm256_castsi256_si128(none))
    };
    let square = _mm256_cvtps_epi32(_mm256_mul_ps(w.square, _mm256_set1_ps(w.k * (1.0 / 32768.0))));
    let (a, b) = halves(square);
    let part = _mm_subs_epi16(_mm_packs_epi32(a, b), w.row);
    (_mm_min_epi16(_mm_adds_epi16(most, part), ld8(&ROWS[tries - 1 & 7])), part)
}
/// The smallest en / sq of the first four ranks of both tracks: often that of the
/// best candidate, or close to it. `p`, `cx`: ps with the first pulse, and its
/// correlation, by rank.
#[inline]
#[target_feature(enable = "avx2")]
fn guess(tx: &Track, ty: &Track, tries: usize, alp: i32, p: __m128i, cx: __m128i, cy: __m256i) -> f32 {
    // by candidates: the four of the second track over and over
    let each = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    let four = |v| _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(v), each);
    let q = _mm256_add_epi16(four(p), _mm256_broadcastq_epi64(ty.dn));
    let sq = _mm256_mulhrs_epi16(q, q);
    let c = _mm256_add_epi16(_mm256_add_epi16(four(cx), _mm256_broadcastq_epi64(pick8(cy, ty.octets))), tx.block);
    let en = _mm256_add_epi16(_mm256_set1_epi16(alp as i16), _mm256_srai_epi16::<3>(c));
    let float = |v| _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v));
    let part = |en, sq| _mm256_mul_ps(float(en), _mm256_rcp_ps(float(sq)));
    let ((en0, en1), (sq0, sq1)) = (halves(en), halves(sq));
    // not for the third and fourth row if they are not tried
    const F: f32 = f32::MAX;
    static LAST: [[f32; 8]; 3] = [[F; 8], [0.0, 0.0, 0.0, 0.0, F, F, F, F], [0.0; 8]];
    let last = _mm256_max_ps(part(en1, sq1), ldf(&LAST[tries.clamp(2, 4) - 2]));
    let r = _mm256_min_ps(part(en0, sq0), last);
    let m = _mm_min_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps::<1>(r));
    let m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    _mm_cvtss_f32(_mm_min_ps(m, _mm_shuffle_ps::<1>(m, m)))
}
#[inline]
#[target_feature(enable = "avx2")]
fn ldf(x: &[f32; 8]) -> __m256 {
    // SAFETY: `x` points to 32 readable octets; the load needs no alignment.
    unsafe { _mm256_loadu_ps(x.as_ptr()) }
}
/// s * K in the units of `scale`.
#[inline]
#[target_feature(enable = "avx2")]
fn set(w: &mut Step, k: f32) {
    w.k = k;
    w.ks = _mm_cvtps_epi32(_mm_mul_ps(w.scale, _mm_set1_ps(k)));
}
/// What both passes over the candidates share, and K for the first.
#[inline]
#[target_feature(enable = "avx2")]
fn begin<'a>(tr: &Tracks4, s: &Iter<'a>, now: &Now, w: &mut Step<'a>) {
    let [tx, ty] = s.on;
    (w.t, w.on) = (s.t, s.on);
    // no ps + dx + dy is larger than this, and this not than 2^15 - 1 (`run`)
    let top = s.ps.abs() + tx.peak + ty.peak;
    let shift = (top | 1).leading_zeros() as i32 - 17;
    // times 2^g / 8, rounded down
    let (up, down) = (_mm_cvtsi32_si128((tr.g - 3).max(0)), _mm_cvtsi32_si128((3 - tr.g).max(0)));
    let p = _mm_add_epi16(_mm_set1_epi16(s.ps as i16), tx.dn);
    let c = &s.sums.cor[now.step & 1];
    let (cx, cy) = (pick8(ld16(&c[0]), tx.octets), ld16(&c[1]));
    let guess = if now.step < EXACT { guess(tx, ty, now.tries, s.alp, p, cx, cy) } else { s.ratio * now.growth };
    w.p = _mm_sll_epi16(p, _mm_cvtsi32_si128(shift));
    let f = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(p));
    w.square = _mm256_mul_ps(f, f);
    let row = _mm_sra_epi16(_mm_sll_epi16(cx, up), down);
    w.row = _mm_adds_epi16(row, _mm_set1_epi16((s.alp << tr.g) as i16));
    w.col = _mm256_sra_epi16(_mm256_sll_epi16(cy, up), down);
    w.scale = _mm_setr_ps(f32::from_bits(((127 + 13 - shift) as u32) << 23), 512.0, (top * top) as f32 * (1.0 / 32768.0), 0.0);
    w.more = _mm_setr_epi32(-1, -1, (s.alp + 4 * tr.e + 32) << tr.g, 0);
    set(w, guess * tr.s);
}
/// The pair k, j after `s`.
#[inline(always)]
fn take(tr: &Tracks4, s: &Iter, w: &Step, step: usize, k: usize, j: usize) -> (i32, i32) {
    let ([x, y], c) = (w.on, &s.sums.cor[step & 1]);
    let (i, j) = (x.at[k & 7] as usize & 15, j & 15);
    let cross = tr.cross[w.t & 3][k & 7][j] as i32 >> (tr.g - 2 & 31);
    (s.ps + x.dns[i] as i32 + y.dns[j] as i32, s.alp + ((c[0][i] as i32 + c[1][j] as i32 + 2 * cross + 4) >> 3))
}
/// The first of the largest lanes: its number in the upper half, below it how far
/// it is from 32767.
#[inline]
#[target_feature(enable = "avx2")]
fn largest(v: __m128i) -> u32 {
    _mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(v, _mm_set1_epi16(i16::MAX)))) as u32
}
/// The candidate with the largest score, and its K. Not zero if the numbers do not
/// fit this scale, or if it has no energy or no correlation.
#[inline]
#[target_feature(enable = "avx2")]
fn choose(tr: &Tracks4, s: &Iter, now: &Now, w: &mut Step, d: &Scores) -> __m128i {
    // (a guess that is far off can leave all rows at the lowest value)
    let k = ((largest(w.v) >> 16) as usize).min(now.tries - 1);
    let (a, b) = halves(ld16(&d[k & 7]));
    let j = largest(a).rotate_left(16).min(largest(b).rotate_left(16) | 8) as usize & 15;
    let (ps, alp) = take(tr, s, w, now.step, k, j);
    w.f = Found { k, j, ps, alp, ratio: ratio(ps, alp) };
    // `fits`: the factors have 15 bits, and no partial sum of a score reaches
    // 2^15. No K, a negative one, or one that does not fit 32 bits is out of
    // range here as well.
    set(w, w.f.ratio * tr.s);
    let most = _mm_set1_epi32(32764);
    _mm_xor_si128(_mm_max_epu32(_mm_add_epi32(w.ks, w.more), most), most)
}
/// After the second pass: is the pair proven, that is the only one left?
#[inline]
#[target_feature(enable = "avx2")]
fn alone(tr: &Tracks4, f: &Found, (v, part): (__m128i, __m128i), d: &Scores) -> bool {
    let out = _mm256_set1_epi16(tr.out as i16);
    let own = lane(_mm256_broadcastsi128_si256(part), f.k);
    let left = _mm256_cmpgt_epi16(_mm256_adds_epi16(ld16(&d[f.k & 7]), own), out);
    let rows = _mm_cmpgt_epi16(v, _mm256_castsi256_si128(out));
    // one row and one of its elements, a bit each: that is the pair, its score is
    // about 0 (no `count_ones`, which here would do without popcnt)
    let both = _mm256_movemask_epi8(_mm256_packs_epi16(left, _mm256_zextsi128_si256(rows))) as u32;
    let but_one = both & both.wrapping_sub(1);
    but_one != 0 && but_one & (but_one - 1) == 0
}
/// The best of those left; the first one of the scalar search on a tie. `None` if
/// one has no energy: all that were ruled out have some.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn rest(tr: &Tracks4, s: &Iter, w: &Step, now: &Now, (v, part): (__m128i, __m128i), d: &Scores) -> Option<Found> {
    let out = _mm256_set1_epi16(tr.out as i16);
    let (mut best, mut sq0, mut en0, mut od0) = (None, -1i32, 1i32, 0);
    let part = _mm256_broadcastsi128_si256(part);
    let mut rows = bits(_mm256_castsi128_si256(_mm_cmpgt_epi16(v, _mm256_castsi256_si128(out)))) & 0xff;
    while rows != 0 {
        let k = rows.trailing_zeros() as usize;
        rows &= rows - 1;
        let mut b = bits(_mm256_cmpgt_epi16(_mm256_adds_epi16(ld16(&d[k & 7]), lane(part, k)), out));
        while b != 0 {
            let j = b.trailing_zeros() as usize;
            b &= b - 1;
            let (ps, en) = take(tr, s, w, now.step, k, j);
            if en <= 0 {
                // the outcome depends on the order of the comparisons
                return None;
            }
            let sq = ps * ps >> 15;
            let od = w.on[0].at[k & 7] as usize * NB_POS + j;
            let (x, y) = (sq * en0, sq0 * en);
            if x > y || x == y && od < od0 {
                (best, sq0, en0, od0) = (Some((k, j, ps, en)), sq, en, od);
            }
        }
    }
    best.map(|(k, j, ps, alp)| Found { k, j, ps, alp, ratio: ratio(ps, alp) })
}
/// The positions of the pair.
#[inline(always)]
fn pair(w: &Step, f: &Found) -> (usize, usize) {
    (4 * (w.on[0].at[f.k & 7] as usize & 15) + (w.t & 3), 4 * (f.j & 15) + ((w.t + 1) & 3))
}
/// The next two pulses of all iterations. The searches of one iteration wait for
/// each other, but not for the others': so they take turns, part by part. N: 4, 6
/// or 8 rows for up to as many tries; fewer versions, so that the code stays small.
/// `next`: the track of the pulses after these.
#[inline]
#[target_feature(enable = "avx2")]
fn step_all<'a, const N: usize, const I: usize>(
    q: &Quiet,
    tr: &mut Tracks4<'a>,
    its: &mut [Iter<'a>; I],
    work: &mut [Step<'a>; I],
    d: &mut [Scores; 4],
    now: &Now,
    next: Option<[usize; I]>,
) -> bool {
    loop {
        for i in 0..I {
            begin(tr, &its[i], now, &mut work[i]);
        }
        for i in 0..I {
            work[i].v = scores::<N>(tr, &work[i], now.tries, &mut d[i & 3]).0;
        }
        let mut bad = _mm_setzero_si128();
        for i in 0..I {
            bad = _mm_or_si128(bad, choose(tr, &its[i], now, &mut work[i], &d[i & 3]));
        }
        if _mm_testz_si128(bad, bad) != 0 {
            break;
        }
        if !tr.halve() {
            return false;
        }
    }
    // the proof is still to come, but it seldom fails: go on
    for i in 0..I {
        let s = &mut its[i];
        let (x, y) = pair(&work[i], &work[i].f);
        s.put(q, now.j, x, y);
        if let Some(next) = &next {
            s.turn::<N, I>(q, tr, next[i], now.j + 2, now.step + 1, now.from);
        }
    }
    for i in 0..I {
        let (s, w, d, mut f) = (&mut its[i], &work[i], &mut d[i & 3], work[i].f);
        let left = scores::<N>(tr, w, now.tries, d);
        if !alone(tr, &f, left, d) {
            let Some(new) = rest(tr, s, w, now, left, d) else { return false };
            if (new.k, new.j) != (f.k, f.j) {
                f = new;
                let (x, y) = pair(w, &f);
                if next.is_some() {
                    s.change(q, now.j, x, y, now.step + 1);
                } else {
                    s.put(q, now.j, x, y);
                }
            }
        }
        (s.ps, s.alp, s.ratio) = (f.ps, f.alp, f.ratio);
    }
    true
}

/// Where the search is.
struct Now {
    step: usize,
    /// First positions tried.
    tries: usize,
    /// The next pulse.
    j: usize,
    growth: f32,
    /// The number of pulses in `Quiet::start`.
    from: usize,
}

/// In how many steps `guess` is better than what the step before says.
const EXACT: usize = 3;
/// The largest energy so far for the sums to stay in range (`Sums::in_range`):
/// four units of it are 2^20 of the exact one, and per pair the rounded parts
/// are less than 4 units off.
pub(super) const ALP_MAX: i32 = 4000;

/// The pulses of the best iteration, or `None` if the signal gets too loud for
/// the exact sums, or if there is none. Not for a single iteration (`search_4t`).
#[inline]
#[target_feature(enable = "avx2")]
pub fn pulses(q: &Quiet, room: &mut Room, cross: &mut Cross) -> Option<[usize; PULSES_MAX]> {
    match q.iter {
        2 => run::<2>(q, room, cross),
        3 => run::<3>(q, room, cross),
        4 => run::<4>(q, room, cross),
        _ => None,
    }
}
/// The same for I iterations.
#[inline]
#[target_feature(enable = "avx2")]
fn run<const I: usize>(q: &Quiet, room: &mut Room, cross: &mut Cross) -> Option<[usize; PULSES_MAX]> {
    let n = q.pulses;
    // as many units as the energies at the end usually leave room for
    let e = q.energy as f32 * (1.0 / 262144.0);
    let g = ((32767.0 / (q.range * e.max(1.0))).to_bits() >> 23) as i32 - 127;
    let g = g.clamp(2, 5);
    // at most 256: `Tracks4::cross`, below 2 e s, has room for any scale
    let e = (q.energy >> 18) as i32 + 1;
    // the first half of it, by ranks instead of positions
    let cross: &mut Ranked = cross.as_flattened_mut().as_chunks_mut::<NB_POS>().0.as_chunks_mut::<8>().0.first_chunk_mut().unwrap();
    let (y, z) = (_mm256_setzero_si256(), _mm_setzero_si128());
    let mut t = [Track { at: [0; 8], octets: z, dn: z, dns: [0; NB_POS], dn8: y, square: y, neg: y, diag: y, peak: 0, block: y }; 4];
    for (i, t) in t.iter_mut().enumerate() {
        track(q, i, g, cross, t);
    }
    let t = &t;
    let mut tr = Tracks4 { t, cross, g, s: 0.0, out: 0, e, off: 0.0 };
    // 8 dn has to fit, and |ps| with all pulses
    let peak = t.iter().fold((0, 0), |p, t| (p.0.max(t.peak), p.1 + t.peak));
    let a = peak.0 as f32 * (1.0 / 4096.0);
    tr.off = 2.3 + a + 0.5 * a * a;
    tr.scale();
    if peak.0 > 4095 || peak.1 * n.div_ceil(4) as i32 > 32767 {
        return None;
    }
    // the first of the two tracks that the pulses j and j + 1 are on
    let again = match q.bits {
        44 => 8,
        72 => 16,
        _ => PULSES_MAX,
    };
    let on = |it: usize, j: usize| if j == again { 0 } else { TIPOS[4 * it + j] as usize & 3 };
    let fixed = match q.bits {
        20 => 0,
        36 | 44 => 2,
        _ => 4,
    };
    let from = if fixed == 4 { 4 } else { 0 };
    let f = Found { k: 0, j: 0, ps: 0, alp: 0, ratio: 0.0 };
    let both = [&t[0], &t[1]];
    let mut work =
        [Step { t: 0, on: both, p: z, square: _mm256_setzero_ps(), row: z, col: y, scale: _mm_setzero_ps(), more: z, k: 0.0, ks: z, v: z, f }; I];
    let iter = |sums| Iter { sums, done: [from as u8; 4], ps: 0, alp: 0, ratio: 0.0, t: 0, on: both, ind: [0; 2 * PAIRS], by: [0; PAIRS] };
    let [a, b, c, d] = &mut room.sums;
    let its = &mut [iter(a), iter(b), iter(c), iter(d)];
    let its: &mut [Iter; I] = its.first_chunk_mut().unwrap();
    for (it, s) in its.iter_mut().enumerate() {
        let t = on(it, 0);
        for i in (0..fixed).step_by(2) {
            s.put(q, i, q.first[(t + i) & 3], q.first[(t + i + 1) & 3]);
        }
        if fixed == 2 {
            let u = (t + 1) & 3;
            let (i, j) = (q.first[t] >> 2 & 15, q.first[u] >> 2 & 15);
            s.ps = q.dns[t][i] as i32 + q.dns[u][j] as i32;
            let cross = tr.cross[t][0][j] as i32 >> (g - 2);
            s.alp = (q.diag[t][i] as i32 + q.diag[u][j] as i32 + 2 * cross + 4) >> 3;
        } else if fixed == 4 {
            s.ps = (0..4).map(|t| q.dns[t][q.first[t] >> 2 & 15] as i32).sum();
            let l = (q.start.energy >> 1).min(i32::MAX as i64) as i32;
            s.alp = ((l >> 3) + 0x8000) >> 16;
        }
        s.turn::<0, I>(q, &tr, on(it, fixed), fixed, 0, from);
    }
    for (step, (&tries, j)) in q.tries.iter().zip((fixed..n).step_by(2)).enumerate() {
        if its.iter().any(|s| !(0..=ALP_MAX).contains(&s.alp)) {
            return None;
        }
        let next: Option<[usize; I]> = if j + 2 < n { Some(core::array::from_fn(|it| on(it, j + 2))) } else { None };
        let (tr, its, work, d, now) = (
            &mut tr,
            &mut *its,
            &mut work,
            &mut room.scores,
            &Now { step, tries: tries as usize, j, growth: q.growth.get(step.wrapping_sub(EXACT)).copied().unwrap_or(0.0), from },
        );
        let ok = match tries {
            ..=4 => step_all::<4, I>(q, tr, its, work, d, now, next),
            5 | 6 => step_all::<6, I>(q, tr, its, work, d, now, next),
            _ => step_all::<8, I>(q, tr, its, work, d, now, next),
        };
        if !ok {
            return None;
        }
    }
    let (mut psk, mut alpk) = (-1i32, 1i32);
    let mut best = I;
    for (i, s) in its.iter().enumerate() {
        let sq = s.ps * s.ps >> 15;
        if alpk * sq > psk * s.alp {
            (psk, alpk) = (sq, s.alp);
            best = i;
        }
    }
    // None: no iteration has any energy. (`ahead`: else all pulses of all iterations
    // are loaded and picked one by one)
    let best = &its.get(ahead(best as i64) as usize)?.ind;
    let mut all = [0; PULSES_MAX];
    for (to, p) in all.as_chunks_mut::<4>().0.iter_mut().zip(best.as_chunks::<4>().0) {
        *to = p.map(|p| !p as usize & 63);
    }
    Some(all)
}
