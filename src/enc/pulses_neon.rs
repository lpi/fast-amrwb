//! NEON version of the pulse-pair searches of a quiet subframe.
//!
//! A pair wins with the largest sq / en. Comparing two candidates takes four
//! products, and each comparison waits for the one before. Here all candidates
//! are held against one ratio K = en / sq: the score K * sq - en is at most 0
//! if K is that of the best one. First with a K that is only a guess, from a few
//! promising candidates (`guess`) or from the step before: the candidate w with
//! the largest score is nearly always the best one. Then with K = en(w) / sq(w),
//! which rules out all that are worse than w. If more than w is left, those few
//! are compared as they always were (`rest`). So the guess has no influence on
//! the result.
//!
//! Without the rounding of sq and en the score falls into a part of the first
//! pulse i, one of the second pulse j, and two of both. With q = p + d,
//! p = ps + dn(i), d = dn(j), and s units to one of the energy:
//!   s * (K * q^2 / 2^15 - alp - (cor(i) + cor(j) + 2 * cross(i, j)) / 8)
//!     = [s * K * p^2 / 2^15 - s * alp - s * cor(i) / 8]             row
//!     + [s * K * d^2 / 2^15 - s * cor(j) / 8]                       column
//!     + 2 * s * K * p * d / 2^15 - s * cross(i, j) / 4              both
//! so a candidate takes one product and three sums.
//!
//! What the second pass rules out is worse than w: sq <= q^2 / 2^15, and en is
//! at least its value before the rounding less 3/8. So if the score above is
//! below -3/8 s, then K * sq < en, that is sq * en(w) < sq(w) * en. The score as
//! computed is at most `off` too low. With a = 8 |d| / 2^15 <= 1 at its peak that is
//!   0.5 + a            for the product: its own rounding, and those of K and of K p
//!   0.5 + 0.5 + a^2/2  for the column: its own, and those of d^2 and of K
//!   0.5 + 0.25         for the row: its own and that of K
//! and less than 0.05 for the quotient K itself (floats with 24 bits, scores with 15).
//! Where s < 8 the cor are rounded, too, but down, which makes no score lower. Sums
//! that saturate at the low end are too large, which rules out less. At the high end
//! none does: `fits` bounds all partial sums, with |cor| / 8 <= alp + 2 e and
//! |cross| / 4 <= 2 e, e being the energy of h (Cauchy-Schwarz).

use super::codebook::*;
use super::codebook_neon::{better, both_signs, first_of, round17, Cand};
use super::kernels::L_SUBFR;
use super::pulses::*;
use crate::neon::*;
use crate::tables::TIPOS;
use core::arch::aarch64::*;
use core::mem::zeroed;

type Row = [int32x4_t; 4];
type Vec16 = [int16x8_t; 2];
type Rows<'a> = (&'a Tracks<i32>, &'a Tracks<i32>, int32x2_t);

#[inline]
#[target_feature(enable = "neon")]
fn ld_row(x: &[i32; NB_POS]) -> Row {
    // SAFETY: 16 readable i32.
    unsafe { [vld1q_s32(x.as_ptr()), vld1q_s32(x.as_ptr().add(4)), vld1q_s32(x.as_ptr().add(8)), vld1q_s32(x.as_ptr().add(12))] }
}
#[inline]
#[target_feature(enable = "neon")]
fn st_row(x: &mut [i32; NB_POS], v: Row) {
    // SAFETY: 16 writable i32.
    unsafe {
        vst1q_s32(x.as_mut_ptr(), v[0]);
        vst1q_s32(x.as_mut_ptr().add(4), v[1]);
        vst1q_s32(x.as_mut_ptr().add(8), v[2]);
        vst1q_s32(x.as_mut_ptr().add(12), v[3]);
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn ld16(x: &[i16; NB_POS]) -> Vec16 {
    [ld8(at(x, 0)), ld8(at(x, 8))]
}
#[inline]
#[target_feature(enable = "neon")]
fn st16(x: &mut [i16; NB_POS], v: Vec16) {
    st8(at_mut(x, 0), v[0]);
    st8(at_mut(x, 8), v[1]);
}

/// What the search needs of a track.
#[derive(Clone, Copy)]
struct Track {
    /// Positions by rank.
    at: [u8; 8],
    /// The same as octets of a table of 16 i16.
    octets: uint8x16_t,
    /// dn by rank.
    dn: int16x8_t,
    /// 8 dn, and its square / 2^15.
    dn8: Vec16,
    square: Vec16,
    /// The largest size of dn.
    peak: i32,
    /// Two correlations with the next track, times the signs, and 4, for its first four
    /// ranks and two of this one.
    block: int16x8_t,
}
/// Eight positions as octets of a table of 16 i16.
#[inline]
#[target_feature(enable = "neon")]
fn octets_of(pos: [u8; 8]) -> uint8x16_t {
    let two = vshl_n_u8::<1>(vcreate_u8(u64::from_le_bytes(pos)));
    let odd = vorr_u8(two, vdup_n_u8(1));
    vcombine_u8(vzip1_u8(two, odd), vzip2_u8(two, odd))
}
#[inline]
#[target_feature(enable = "neon")]
fn track(q: &Quiet, t: usize, g: i32, cross: &mut Ranked, tr: &mut Track) {
    let (t, u) = (t & 3, (t + 1) & 3);
    let pos = q.order[t];
    let octets = octets_of(pos);
    let dn = ld16(&q.dns[t]);
    let peak = vmaxvq_u16(vmaxq_u16(vreinterpretq_u16_s16(vabsq_s16(dn[0])), vreinterpretq_u16_s16(vabsq_s16(dn[1])))) as i32;
    let dn8 = [vqshlq_n_s16::<3>(dn[0]), vqshlq_n_s16::<3>(dn[1])];
    let square = [vqrdmulhq_s16(dn8[0], dn8[0]), vqrdmulhq_s16(dn8[1], dn8[1])];
    let up = vdupq_n_s16(g as i16 - 2);
    let (own, both) = (&q.signs[t], both_signs(&q.signs[u]));
    let other = octets_of(q.order[u]);
    let mut block = [vdupq_n_s16(0); 2];
    macro_rules! row {
        ($($k:literal)*) => { $(
            // as `cross_rows`
            let v = round17(ld_row(&q.table.row(4 * pos[$k] as usize + t)[u]));
            let s = ld16(&both[(own[pos[$k] as usize & 15] < 0) as usize]);
            let (lo, hi) = (vqdmulhq_s16(v[0], s[0]), vqdmulhq_s16(v[1], s[1]));
            st16(&mut cross[t][$k], [vshlq_s16(lo, up), vshlq_s16(hi, up)]);
            if $k < 2 {
                block[$k & 1] = pick8([lo, hi], other);
            }
        )* };
    }
    row!(0 1 2 3 4 5 6 7);
    tr.block = vaddq_s16(vshlq_n_s16::<1>(vcombine_s16(vget_low_s16(block[0]), vget_low_s16(block[1]))), vdupq_n_s16(4));
    (tr.at, tr.octets, tr.dn, tr.dn8, tr.square, tr.peak) = (pos, octets, pick8(dn, octets), dn8, square, peak);
}
/// Work space that lasts for a frame: on the stack it would be cleared per
/// subframe. What it holds before has no effect.
pub struct Own {
    t: [Track; 4],
    work: [Step; 4],
    pub its: [Iter; 4],
}
impl Own {
    pub const EMPTY: Self = {
        // SAFETY: vectors of integers, where no bit pattern is invalid.
        let (z, z4, z8) = unsafe { (zeroed::<int16x8_t>(), zeroed::<int32x4_t>(), zeroed::<uint8x16_t>()) };
        // SAFETY: the same for vectors of floats and of unsigned integers.
        let (scale, more) = unsafe { (zeroed(), zeroed()) };
        let f = Found { k: 0, j: 0, at: (0, 0), ps: 0, alp: 0, ratio: 0.0 };
        Self {
            t: [Track { at: [0; 8], octets: z8, dn: z, dn8: [z; 2], square: [z; 2], peak: 0, block: z }; 4],
            work: [Step { p: z, square: [z4; 2], row: z, col: [z; 2], scale, more, k: z4, f }; 4],
            its: [const { Iter { sums: Sums2::EMPTY, ps: 0, alp: 0, ratio: 0.0, t: 0, n: 0, seen: 0 } }; 4],
        }
    };
}
/// The tracks, and the scale they are made for.
struct Tracks4<'a> {
    t: &'a mut [Track; 4],
    /// Correlations with the next track, times the signs and 2^(g - 2), by tracks
    /// and ranks.
    cross: &'a mut Ranked,
    /// log2 of the units to one of the energy.
    g: i32,
    /// 2^g
    s: f32,
    /// Scores below this rule a candidate out.
    least: i32,
    /// The energy of h in those of the search, rounded up.
    e: i32,
    /// By how much a score may come out too low.
    off: f32,
}
impl Tracks4<'_> {
    #[inline]
    #[target_feature(enable = "neon")]
    fn scale(&mut self) {
        self.s = (1 << self.g) as f32;
        self.least = -((0.375 * self.s + self.off) as i32);
    }
    /// Half the scale, if `cross` stays exact.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "neon")]
    fn halve(&mut self) -> bool {
        if self.g == 2 {
            return false;
        }
        self.g -= 1;
        self.scale();
        for c in self.cross.as_flattened_mut() {
            let v = ld16(c);
            st16(c, [vshrq_n_s16::<1>(v[0]), vshrq_n_s16::<1>(v[1])]);
        }
        true
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn pick8(v: Vec16, octets: uint8x16_t) -> int16x8_t {
    vreinterpretq_s16_u8(vqtbl2q_u8(uint8x16x2_t(vreinterpretq_u8_s16(v[0]), vreinterpretq_u8_s16(v[1])), octets))
}

/// One iteration of the search.
pub struct Iter {
    pub sums: Sums2,
    ps: i32,
    alp: i32,
    /// alp / ps^2 in the units of the search.
    ratio: f32,
    /// Track of the next pulse; the one after is on the next track.
    t: usize,
    /// The pulses that `ps` and `alp` have in, once `pulses` has stopped.
    n: usize,
    /// The pulses in its signal, for `in_range`.
    seen: usize,
}
impl Iter {
    /// The pulses j and j + 1 are x and y.
    #[inline(always)]
    fn put(&mut self, j: usize, (x, y): (usize, usize)) {
        let j = j / 2 % PAIRS;
        (self.sums.ind[2 * j], self.sums.ind[2 * j + 1]) = (x as u8, y as u8);
    }
    /// The next pulse is on track t: adds the two before it, at `at`, to the sums, to
    /// `Quiet::start` if they are the first ones there.
    #[inline]
    #[target_feature(enable = "neon")]
    fn turn(&mut self, q: &Quiet, at: (usize, usize), t: usize, step: usize, first: bool, more: bool) {
        let r = rows(q, at);
        for i in 0..2 {
            let c = (t + i) & 3;
            let v = plus(r, c, ld_row(if first { &q.start.cor[c] } else { &self.sums.exact[c] }));
            st_row(&mut self.sums.exact[c], v);
            self.round(q, c, i, step, v);
        }
        // the last step asks for no other track
        if more {
            self.others(q, r, t, first);
        }
        self.t = t & 3;
    }
    /// The rows r of two pulses into the sums that a step on track t does not ask for.
    #[inline]
    #[target_feature(enable = "neon")]
    fn others(&mut self, q: &Quiet, r: Rows, t: usize, first: bool) {
        for i in 2..4 {
            let c = (t + i) & 3;
            let v = plus(r, c, ld_row(if first { &q.start.cor[c] } else { &self.sums.exact[c] }));
            st_row(&mut self.sums.exact[c], v);
        }
    }
    /// What `round_cor` makes of the sums v of track t.
    #[inline]
    #[target_feature(enable = "neon")]
    fn round(&mut self, q: &Quiet, t: usize, i: usize, step: usize, v: Row) {
        st16(&mut self.sums.cor[step & 1][i & 1], rounded(q, t, v));
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn rounded(q: &Quiet, t: usize, v: Row) -> Vec16 {
    let w = v.map(|v| vreinterpretq_s16_s32(v));
    let (lo, hi) = (vuzp2q_s16(w[0], w[1]), vuzp2q_s16(w[2], w[3]));
    let (s, d) = (ld16(&q.signs[t & 3]), ld16(&q.diag[t & 3]));
    [vqaddq_s16(vqdmulhq_s16(lo, s[0]), d[0]), vqaddq_s16(vqdmulhq_s16(hi, s[1]), d[1])]
}
/// The first pulse that the iteration `it` searches is on track `on(it)`, and all sums are
/// `Quiet::start`: what two iterations need of a track is made once.
#[inline]
#[target_feature(enable = "neon")]
fn from_start<const I: usize>(q: &Quiet, its: &mut [Iter; I], on: impl Fn(usize) -> usize) {
    let mut cor = [[vdupq_n_s16(0); 2]; 4];
    for (t, cor) in cor.iter_mut().enumerate() {
        *cor = rounded(q, t, ld_row(&q.start.cor[t]));
    }
    for (it, s) in its.iter_mut().enumerate() {
        let t = on(it) & 3;
        s.t = t;
        st16(&mut s.sums.cor[0][0], cor[t]);
        st16(&mut s.sums.cor[0][1], cor[(t + 1) & 3]);
    }
}
/// The iteration `it` starts with the best pulses of the tracks `it` and `it + 1`: their
/// rows are the sums. Each row is in two of them.
#[inline]
#[target_feature(enable = "neon")]
fn from_two<const I: usize>(q: &Quiet, its: &mut [Iter; I]) {
    let row = |t: usize| q.table.row(q.first[t]);
    let r = [row(0), row(1), row(2), row(3)];
    // 1 or -1, as in `rows`
    let by = [0, 1, 2, 3].map(|t: usize| (q.sign[q.first[t] & 63] >> 15 | 1) as i32);
    for c in 0..4 {
        // with half of the 0x8000 that no pulses are (`Sums::NONE`)
        let one = |t: usize| ld_row(&r[t][c]).map(|v| vmlaq_n_s32(vdupq_n_s32(0x4000), v, by[t]));
        let one = [one(0), one(1), one(2), one(3)];
        for (it, s) in its.iter_mut().enumerate() {
            let (x, y) = (&one[it & 3], &one[(it + 1) & 3]);
            let v = [vaddq_s32(x[0], y[0]), vaddq_s32(x[1], y[1]), vaddq_s32(x[2], y[2]), vaddq_s32(x[3], y[3])];
            st_row(&mut s.sums.exact[c], v);
            // the next two are on the two other tracks
            let i = c.wrapping_sub(it + 2) & 3;
            if i < 2 {
                s.round(q, c, i, 0, v);
            }
        }
    }
    for (it, s) in its.iter_mut().enumerate() {
        s.t = (it + 2) & 3;
    }
}
/// The rows of two pulses, and their signs.
#[inline]
#[target_feature(enable = "neon")]
fn rows<'a>(q: &Quiet<'a>, (x, y): (usize, usize)) -> Rows<'a> {
    // a sign is 32767 or -32768: rounded, 1 or -1
    let by = vset_lane_s16::<1>(q.sign[y & 63], vdup_n_s16(q.sign[x & 63]));
    (q.table.row(x), q.table.row(y), vget_low_s32(vmovl_s16(vrshr_n_s16::<15>(by))))
}
/// v and two rows on track t
#[inline]
#[target_feature(enable = "neon")]
fn plus((x, y, by): Rows, t: usize, v: Row) -> Row {
    let (x, y) = (ld_row(&x[t & 3]), ld_row(&y[t & 3]));
    let one = |i: usize| vmlaq_lane_s32::<1>(vmlaq_lane_s32::<0>(v[i], x[i], by), y[i], by);
    [one(0), one(1), one(2), one(3)]
}
#[inline(always)]
fn ratio(ps: i32, alp: i32) -> f32 {
    alp as f32 / (ps * ps >> 15) as f32
}

/// One step of an iteration on its way.
#[derive(Clone, Copy)]
struct Step {
    /// p << shift, and p^2.
    p: int16x8_t,
    square: [int32x4_t; 2],
    /// The part of the row without K, negated.
    row: int16x8_t,
    /// s * cor(j) / 8
    col: Vec16,
    /// The factors of s * K: 2^(13 - shift), 2^9, 2^16, and for `fits`.
    scale: float32x4_t,
    /// What `fits` adds to the products.
    more: uint32x4_t,
    /// s * K in the units of `scale`.
    k: int32x4_t,
    f: Found,
}
/// The pair of a step.
#[derive(Clone, Copy)]
struct Found {
    /// Rank of the first position, the second position.
    k: usize,
    j: usize,
    /// The positions of the two.
    at: (usize, usize),
    ps: i32,
    alp: i32,
    ratio: f32,
}
/// The candidates of N rows that are not ruled out: an octet per column, a bit per row,
/// the last row in the highest one.
#[inline]
#[target_feature(enable = "neon")]
fn open<const N: usize>(tr: &Tracks4, t: usize, w: &Step) -> u128 {
    let (ty, cross) = (&tr.t[(t + 1) & 3], &tr.cross[t & 3]);
    let k = w.k;
    let k16 = vreinterpretq_s16_s32(k);
    let p = vqrdmulhq_laneq_s16::<0>(w.p, k16);
    let col = |h: usize| vqsubq_s16(vqrdmulhq_laneq_s16::<2>(ty.square[h], k16), w.col[h]);
    let col = [col(0), col(1)];
    let square = [vqrdmulhq_laneq_s32::<2>(w.square[0], k), vqrdmulhq_laneq_s32::<2>(w.square[1], k)];
    let part = vqsubq_s16(vqmovn_high_s32(vqmovn_s32(square[0]), square[1]), w.row);
    // where the score without the part of the row has to be
    let least = vqsubq_s16(vdupq_n_s16(tr.least as i16), part);
    let mut open = vdupq_n_u8(0);
    macro_rules! row {
        ($($k:literal)*) => { $( if $k < N {
            let (c, least) = (ld16(&cross[$k]), vdupq_laneq_s16::<$k>(least));
            let one = |h: usize| vcgeq_s16(vqsubq_s16(vqaddq_s16(vqrdmulhq_laneq_s16::<$k>(ty.dn8[h], p), col[h]), c[h]), least);
            open = vsriq_n_u8::<1>(vuzp1q_u8(vreinterpretq_u8_u16(one(0)), vreinterpretq_u8_u16(one(1))), open);
        } )* };
    }
    row!(0 1 2 3 4 5 6 7);
    let open = vreinterpretq_u64_u8(open);
    (vgetq_lane_u64::<1>(open) as u128) << 64 | vgetq_lane_u64::<0>(open) as u128
}
static NUMBERS: [[i16; 8]; 2] = [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]];
/// The row and the column of the largest score, both at once and without a look at
/// the scores again. On a tie they may be those of two different candidates.
#[inline]
#[target_feature(enable = "neon")]
fn top<const N: usize>(tr: &Tracks4, t: usize, w: &Step) -> (usize, usize) {
    let (ty, cross) = (&tr.t[(t + 1) & 3], &tr.cross[t & 3]);
    let k = w.k;
    let k16 = vreinterpretq_s16_s32(k);
    let p = vqrdmulhq_laneq_s16::<0>(w.p, k16);
    let col = |h: usize| vqsubq_s16(vqrdmulhq_laneq_s16::<2>(ty.square[h], k16), w.col[h]);
    let col = [col(0), col(1)];
    let square = [vqrdmulhq_laneq_s32::<2>(w.square[0], k), vqrdmulhq_laneq_s32::<2>(w.square[1], k)];
    let part = vqsubq_s16(vqmovn_high_s32(vqmovn_s32(square[0]), square[1]), w.row);
    let none = vdupq_n_s16(i16::MIN);
    let (mut r, mut most) = ([none; 8], [none; 2]);
    macro_rules! row {
        ($($k:literal)*) => { $( if $k < N {
            let (c, own) = (ld16(&cross[$k]), vdupq_laneq_s16::<$k>(part));
            let one = |h: usize| {
                let v = vqsubq_s16(vqaddq_s16(vqrdmulhq_laneq_s16::<$k>(ty.dn8[h], p), col[h]), c[h]);
                vqaddq_s16(v, own)
            };
            let v = [one(0), one(1)];
            most = [vmaxq_s16(most[0], v[0]), vmaxq_s16(most[1], v[1])];
            r[$k] = vmaxq_s16(v[0], v[1]);
        } )* };
    }
    row!(0 1 2 3 4 5 6 7);
    let lo = vpmaxq_s16(vpmaxq_s16(r[0], r[1]), vpmaxq_s16(r[2], r[3]));
    let hi = if N > 4 { vpmaxq_s16(vpmaxq_s16(r[4], r[5]), vpmaxq_s16(r[6], r[7])) } else { none };
    // the number of a score below it in 32 bits: one maximum finds both, and the column does
    // not wait for the row
    let (n0, n1) = (ld8(&NUMBERS[0]), ld8(&NUMBERS[1]));
    let with = |n: int16x8_t, v: int16x8_t| vmaxq_s32(vreinterpretq_s32_s16(vzip1q_s16(n, v)), vreinterpretq_s32_s16(vzip2q_s16(n, v)));
    let k = vmaxvq_s32(with(n0, vpmaxq_s16(lo, hi)));
    let j = vmaxvq_s32(vmaxq_s32(with(n0, most[0]), with(n1, most[1])));
    ((k as usize & 7).min(N - 1), j as usize & 15)
}
/// The smallest en / sq of two ranks of the first track and four of the second one: often
/// that of the best candidate, or close to it. `p`, `cx`: ps with the first pulse, and its
/// correlation, by rank.
#[inline]
#[target_feature(enable = "neon")]
fn guess(tx: &Track, ty: &Track, alp: i32, p: int16x8_t, cx: int16x8_t, cy: Vec16) -> f32 {
    // by candidates: the four of the second track twice
    let four = |v: int16x8_t| vcombine_s16(vdup_laneq_s16::<0>(v), vdup_laneq_s16::<1>(v));
    let over = |v: int16x8_t| vcombine_s16(vget_low_s16(v), vget_low_s16(v));
    let q = vaddq_s16(four(p), over(ty.dn));
    let sq = vqdmulhq_s16(q, q);
    let en = vaddq_s16(vdupq_n_s16(alp as i16), vshrq_n_s16::<3>(vaddq_s16(vaddq_s16(four(cx), over(pick8(cy, ty.octets))), tx.block)));
    // eight bits of the quotient are enough
    let low = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(en))), vrecpeq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sq)))));
    let high = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(en)), vrecpeq_f32(vcvtq_f32_s32(vmovl_high_s16(sq))));
    vminnmvq_f32(vminnmq_f32(low, high))
}
/// What both passes over the candidates share, and K for the first.
#[inline]
#[target_feature(enable = "neon")]
fn begin<const N: usize>(tr: &Tracks4, s: &Iter, now: &Now, w: &mut Step) {
    let (tx, ty) = (&tr.t[s.t & 3], &tr.t[(s.t + 1) & 3]);
    // no ps + dx + dy is larger than this, and this not than 2^15 - 1 (`run`)
    let top = s.ps.abs() + tx.peak + ty.peak;
    let shift = (top | 1).leading_zeros() as i32 - 17;
    let up = vdupq_n_s16(tr.g as i16 - 3);
    let p = vaddq_s16(vdupq_n_s16(s.ps as i16), tx.dn);
    let c = &s.sums.cor[now.step & 1];
    let (cx, cy) = (pick8(ld16(&c[0]), tx.octets), ld16(&c[1]));
    let scale = vsetq_lane_f32::<0>(f32::from_bits(((127 + 13 - shift) as u32) << 23), vdupq_n_f32(512.0));
    let scale = vsetq_lane_f32::<3>((top * top) as f32 * (1.0 / 32768.0), vsetq_lane_f32::<2>(65536.0, scale));
    let less1 = vcombine_u32(vdup_n_u32(!0), vdup_n_u32(0));
    let guess = if now.exact { guess(tx, ty, s.alp, p, cx, cy) } else { s.ratio * now.growth };
    w.p = vshlq_s16(p, vdupq_n_s16(shift as i16));
    w.square = [vmull_s16(vget_low_s16(p), vget_low_s16(p)), vmull_high_s16(p, p)];
    w.row = vqaddq_s16(vshlq_s16(cx, up), vdupq_n_s16((s.alp << tr.g) as i16));
    w.col = [vshlq_s16(cy[0], up), vshlq_s16(cy[1], up)];
    w.scale = scale;
    w.more = vsetq_lane_u32::<3>(((s.alp + 4 * tr.e + 32) << tr.g) as u32, less1);
    w.k = vcvtnq_s32_f32(vmulq_n_f32(scale, guess * tr.s));
}
/// The pair k, j after `s`.
#[inline(always)]
fn take(q: &Quiet, tr: &Tracks4, s: &Iter, t: usize, step: usize, k: usize, j: usize) -> (i32, i32) {
    let (t, u, c) = (t & 3, (t + 1) & 3, &s.sums.cor[step & 1]);
    let (i, j) = (tr.t[t].at[k & 7] as usize & 15, j & 15);
    let cross = tr.cross[t][k & 7][j] as i32 >> (tr.g - 2 & 31);
    (s.ps + q.dns[t][i] as i32 + q.dns[u][j] as i32, s.alp + ((c[0][i] as i32 + c[1][j] as i32 + 2 * cross + 4) >> 3))
}
/// The candidate k, j and its K. Not zero if the numbers do not fit this scale, or
/// if it has no energy or no correlation.
#[inline]
#[target_feature(enable = "neon")]
fn choose(q: &Quiet, tr: &Tracks4, s: &Iter, step: usize, w: &mut Step) -> uint32x4_t {
    let (k, j) = (w.f.k, w.f.j);
    let (ps, alp) = take(q, tr, s, s.t, step, k, j);
    w.f = Found { k, j, at: pair(tr, s.t, k, j), ps, alp, ratio: ratio(ps, alp) };
    // `fits`: the factors have 15 bits, and no partial sum of a score reaches
    // 2^15. No K, or a negative one, is out of range here as well.
    w.k = vcvtnq_s32_f32(vmulq_n_f32(w.scale, w.f.ratio * tr.s));
    let most = vsetq_lane_u32::<2>(!0, vdupq_n_u32(32764));
    vcgtq_u32(vaddq_u32(vreinterpretq_u32_s32(w.k), w.more), most)
}
/// `step_all` where the energies leave no scale for the scores: all pairs of N rows are
/// compared as they always were.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
fn step_loud<const N: usize>(q: &Quiet, tr: &Tracks4, its: &mut [Iter], now: &Now, next: Option<&[usize]>) -> bool {
    let n = its.len();
    for i in 0..n {
        let s = &mut its[i];
        let Some((at, alp)) = all::<N>(q, tr, s, now.step) else { return stop(its, now.j, i) };
        s.put(now.j, at);
        s.ps += q.dns[at.0 & 3][at.0 >> 2 & 15] as i32 + q.dns[at.1 & 3][at.1 >> 2 & 15] as i32;
        (s.alp, s.ratio) = (alp, ratio(s.ps, alp));
        if let Some(next) = next {
            s.turn(q, at, next[i], now.step + 1, now.first, now.more && n != LATE);
        }
    }
    true
}
/// The best of all pairs of N rows and its energy; `None` if one has no energy.
#[inline]
#[target_feature(enable = "neon")]
fn all<const N: usize>(q: &Quiet, tr: &Tracks4, s: &Iter, step: usize) -> Option<((usize, usize), i32)> {
    let (t, u, c) = (s.t & 3, (s.t + 1) & 3, &s.sums.cor[step & 1]);
    let (dn, cy, sy) = (ld16(&q.dns[u]), ld16(&c[1]), ld16(&q.signs[u]));
    let mut most: Option<[Cand; 2]> = None;
    let mut low = vdupq_n_s16(i16::MAX);
    for &i in &tr.t[t].at[..N] {
        let i = i as usize & 15;
        // as `cross_rows` and `single`
        let v = ld_row(&q.table.row(4 * i + t)[u]).map(|v| vreinterpretq_s16_s32(vrshrq_n_s32::<17>(v)));
        let n = vdupq_n_s16(q.signs[t][i] >> 15);
        let half = |h: usize| {
            let p = vaddq_s16(vdupq_n_s16(s.ps as i16 + q.dns[t][i]), dn[h]);
            let cross = vqdmulhq_s16(vuzp1q_s16(v[2 * h], v[2 * h + 1]), veorq_s16(sy[h], n));
            let sum = vaddq_s16(vhaddq_s16(vdupq_n_s16(c[0][i]), cy[h]), cross);
            Cand { sq: vqdmulhq_s16(p, p), en: vrsraq_n_s16::<2>(vdupq_n_s16(s.alp as i16), sum), od: vdupq_n_s16((i << 4) as i16) }
        };
        let row = [half(0), half(1)];
        low = vminq_s16(low, vminq_s16(row[0].en, row[1].en));
        most = Some(most.map_or(row, |m| [better(&m[0], &row[0]), better(&m[1], &row[1])]));
    }
    if vminvq_s16(low) <= 0 {
        // the outcome depends on the order of the comparisons
        return None;
    }
    let (od, en) = first_of(most?);
    Some(((4 * (od as usize >> 4 & 15) + t, 4 * (od as usize & 15) + u), en as i32))
}
/// The best of those left; the first one of the scalar search on a tie. `None` if
/// one has no energy: all that were ruled out have some.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
fn rest<const N: usize>(q: &Quiet, tr: &Tracks4, s: &Iter, step: usize, mut open: u128) -> Option<Found> {
    let t = s.t;
    // mostly two: no branch depends on which one wins
    let (mut f, mut sq0, mut od0) = (Found { k: 0, j: 0, at: (0, 0), ps: 0, alp: 1, ratio: 0.0 }, -1i32, 0);
    while open != 0 {
        let b = open.trailing_zeros() as usize;
        open &= open - 1;
        let (k, j) = ((b & 7).wrapping_sub(8 - N) & 7, b >> 3 & 15);
        let (ps, en) = take(q, tr, s, t, step, k, j);
        if en <= 0 {
            // the outcome depends on the order of the comparisons
            return None;
        }
        let sq = ps * ps >> 15;
        let od = tr.t[t & 3].at[k] as usize * NB_POS + j;
        let (x, y) = (sq * f.alp, sq0 * en);
        let new = (x > y) | (x == y) & (od < od0);
        let pick = |a: usize, b: usize| core::hint::select_unpredictable(new, a, b);
        f = Found {
            k: pick(k, f.k),
            j: pick(j, f.j),
            at: (0, 0),
            ps: pick(ps as usize, f.ps as usize) as i32,
            alp: pick(en as usize, f.alp as usize) as i32,
            ratio: 0.0,
        };
        (sq0, od0) = (pick(sq as usize, sq0 as usize) as i32, pick(od, od0));
    }
    (f.at, f.ratio) = (pair(tr, t, f.k, f.j), ratio(f.ps, f.alp));
    (sq0 >= 0).then_some(f)
}
/// The positions of the pair k, j.
#[inline(always)]
fn pair(tr: &Tracks4, t: usize, k: usize, j: usize) -> (usize, usize) {
    (4 * (tr.t[t & 3].at[k & 7] as usize & 15) + (t & 3), 4 * (j & 15) + ((t + 1) & 3))
}
/// The next two pulses of all iterations. The searches of one iteration wait for
/// each other, but not for the others': so they take turns, part by part. The
/// parts are short enough for the CPU to see all of one at once. `next`: the track
/// of the pulses after these.
#[inline]
#[target_feature(enable = "neon")]
fn step_all<const N: usize, const I: usize>(
    q: &Quiet,
    tr: &mut Tracks4,
    its: &mut [Iter; I],
    work: &mut [Step; I],
    now: &Now,
    next: Option<[usize; I]>,
) -> bool {
    let mut late = I == LATE && now.step > 0 && next.is_some();
    loop {
        for i in 0..I {
            begin::<N>(tr, &its[i], now, &mut work[i]);
        }
        if late {
            for s in its.iter_mut() {
                let ind = &s.sums.ind[(now.j / 2 - 1) % PAIRS * 2..][..2];
                let r = rows(q, (ind[0] as usize, ind[1] as usize));
                s.others(q, r, s.t, now.second);
            }
            late = false;
        }
        for i in 0..I {
            (work[i].f.k, work[i].f.j) = top::<N>(tr, its[i].t, &work[i]);
        }
        let mut bad = vdupq_n_u32(0);
        for i in 0..I {
            bad = vorrq_u32(bad, choose(q, tr, &its[i], now.step, &mut work[i]));
        }
        if vmaxvq_u32(bad) == 0 {
            break;
        }
        if !tr.halve() {
            return step_loud::<N>(q, tr, its, now, next.as_ref().map(|n| &n[..]));
        }
    }
    let on: [usize; I] = core::array::from_fn(|i| its[i].t & 3);
    // An iteration at a time: the proof, then the sums, which nothing has to correct so.
    // Written out: the proofs' branches would hide the end of a loop from the prediction.
    macro_rules! finish {
        ($($i:literal)*) => { $( if $i < I {
            let (s, mut f) = (&mut its[$i], work[$i].f);
            let left = open::<N>(tr, on[$i], &work[$i]);
            // the pair itself is always left: its score is about 0
            if left & left.wrapping_sub(1) != 0 {
                f = match rest::<N>(q, tr, s, now.step, left) {
                    Some(f) => f,
                    None => return stop(its, now.j, $i),
                };
            }
            s.put(now.j, f.at);
            (s.ps, s.alp, s.ratio) = (f.ps, f.alp, f.ratio);
            if let Some(next) = next {
                s.turn(q, f.at, next[$i], now.step + 1, now.first, now.more && I != LATE);
            }
        } )* };
    }
    finish!(0 1 2 3);
    true
}
/// The way out of `pulses` without any, for `begun`: the iterations have n pulses, the
/// first `ahead` of them two more.
#[cold]
#[inline(never)]
fn stop(its: &mut [Iter], n: usize, ahead: usize) -> bool {
    for (i, s) in its.iter_mut().enumerate() {
        s.n = if i < ahead { n + 2 } else { n };
    }
    false
}
/// With so many iterations the first pass of a step has to wait for `begin`, and the sums that
/// the step does not ask for fill the gap. With more of them there is none.
const LATE: usize = 2;

/// Where the search is.
struct Now {
    step: usize,
    /// The next pulse.
    j: usize,
    /// Is `guess` better than what the step before says, `growth` times?
    exact: bool,
    growth: f32,
    /// Are the sums `Quiet::start`?
    first: bool,
    /// Were they for the step before?
    second: bool,
    /// Do two more steps follow?
    more: bool,
}

/// Do the exact sums still stand for the filtered pulses `ind` with the energy `alp`? They
/// do if no sample was out of range, now or before a step before this one. A pair of
/// pulses has less than 2^14. `signal`: the first `seen` of these, for the next call.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
pub fn in_range<T: Copy + Into<usize>>(q: &Quiet, alp: i32, ind: &[T], signal: &mut [i16; L_SUBFR], seen: &mut usize) -> bool {
    if (0..=ALP_MAX).contains(&alp) {
        return true;
    }
    let mut v: [int16x8_t; 8] = core::array::from_fn(|i| if *seen == 0 { vdupq_n_s16(0) } else { ld8(at(signal, 8 * i)) });
    for p in ind[*seen..].as_chunks::<2>().0 {
        let (a, b) = (q.resp.at(p[0].into() & 63, q.sign), q.resp.at(p[1].into() & 63, q.sign));
        for (i, v) in v.iter_mut().enumerate() {
            *v = vqaddq_s16(*v, vaddq_s16(ld8(at(a, 8 * i)), ld8(at(b, 8 * i))));
        }
    }
    *seen = ind.len();
    let mut most = vdupq_n_s16(0);
    for (i, &v) in v.iter().enumerate() {
        st8(at_mut(signal, 8 * i), v);
        most = vmaxq_s16(most, vqabsq_s16(v));
    }
    (0..=ALP_LOUD).contains(&alp) && vmaxvq_s16(most) < i16::MAX
}

/// How far the iteration `it` was when `pulses` stopped; None if not even its first
/// pulses were there.
#[cold]
#[inline(never)]
pub fn begun(room: &Room, it: usize) -> Option<Begun> {
    let s = room.own.its.get(it).filter(|s| s.n > 0)?;
    Some(Begun { ind: core::array::from_fn(|i| s.sums.ind[i] as usize), n: s.n, ps: s.ps as i16, alp: s.alp as i16 })
}
/// The pulses of the best iteration, or `None` if the signal gets too loud for
/// the exact sums, or if there is none.
#[inline]
#[target_feature(enable = "neon")]
pub fn pulses(q: &Quiet, room: &mut Room, cross: &mut Cross) -> Option<[usize; PULSES_MAX]> {
    match q.iter {
        1 => run::<1>(q, room, cross),
        2 => run::<2>(q, room, cross),
        3 => run::<3>(q, room, cross),
        _ => run::<4>(q, room, cross),
    }
}
/// The same for I iterations.
#[inline]
#[target_feature(enable = "neon")]
fn run<const I: usize>(q: &Quiet, room: &mut Room, cross: &mut Cross) -> Option<[usize; PULSES_MAX]> {
    let n = q.pulses;
    // as many units as the energies at the end usually leave room for
    let e = q.energy as f32 * (1.0 / 262144.0);
    let g = ((32767.0 / (q.range * e.max(1.0))).to_bits() >> 23) as i32 - 127;
    let g = g.clamp(2, 5);
    // at most 256: `Track::cross`, below 2 e s, has room for any scale
    let e = (q.energy >> 18) as i32 + 1;
    // the first half of it, by ranks instead of positions
    let (cross, signals) = cross.as_flattened_mut().split_at_mut(4 * 8 * NB_POS);
    let cross: &mut Ranked = cross.as_chunks_mut::<NB_POS>().0.as_chunks_mut::<8>().0.first_chunk_mut().unwrap();
    // room for the filtered pulses of the iterations
    let signals = signals.as_chunks_mut::<L_SUBFR>().0;
    let work: &mut [Step; I] = room.own.work.first_chunk_mut().unwrap();
    let mut tr = Tracks4 { t: &mut room.own.t, cross, g, s: 0.0, least: 0, e, off: 0.0 };
    for (i, t) in tr.t.iter_mut().enumerate() {
        track(q, i, g, tr.cross, t);
    }
    // 8 dn has to fit, and |ps| with all pulses
    let peak = tr.t.iter().fold((0, 0), |p, t| (p.0.max(t.peak), p.1 + t.peak));
    let a = peak.0 as f32 * (1.0 / 4096.0);
    tr.off = 2.3 + a + 0.5 * a * a;
    tr.scale();
    if peak.0 > 4095 || peak.1 * n.div_ceil(4) as i32 > 32767 {
        stop(&mut room.own.its, 0, 0);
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
    let its: &mut [Iter; I] = room.own.its.first_chunk_mut().unwrap();
    for (it, s) in its.iter_mut().enumerate() {
        // where nothing is said below: the first step sets `ratio` and `t`
        (s.ps, s.alp) = (0, 0);
        s.seen = 0;
        let t = on(it, 0);
        for i in (0..fixed).step_by(2) {
            s.put(i, (q.first[(t + i) & 3], q.first[(t + i + 1) & 3]));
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
    }
    if fixed == 2 {
        from_two(q, its);
    } else {
        from_start(q, its, |it| on(it, fixed));
    }
    // the steps in which `guess` does better; from 12 pulses on it is no better in the third
    let exact = if q.bits < 52 { 3 } else { 2 };
    for (step, (&tries, j)) in q.tries.iter().zip((fixed..n).step_by(2)).enumerate() {
        if its.iter().any(|s| !(0..=ALP_MAX).contains(&s.alp))
            && !its.iter_mut().zip(&mut *signals).all(|(s, v)| in_range(q, s.alp, &s.sums.ind[..j], v, &mut s.seen))
        {
            stop(its, j, 0);
            return None;
        }
        let next: Option<[usize; I]> = if j + 2 < n { Some(core::array::from_fn(|it| on(it, j + 2))) } else { None };
        let (tr, its, work, now) = (
            &mut tr,
            &mut *its,
            &mut *work,
            &Now {
                step,
                j,
                exact: step < exact,
                growth: if step == 2 { 0.935 } else { q.growth.get(step.wrapping_sub(3)).copied().unwrap_or(0.0) },
                first: step == 0 && fixed != 2,
                second: step == 1 && fixed != 2,
                more: j + 4 < n,
            },
        );
        let ok = match tries {
            2 => step_all::<2, I>(q, tr, its, work, now, next),
            3 => step_all::<3, I>(q, tr, its, work, now, next),
            4 => step_all::<4, I>(q, tr, its, work, now, next),
            5 => step_all::<5, I>(q, tr, its, work, now, next),
            6 => step_all::<6, I>(q, tr, its, work, now, next),
            7 => step_all::<7, I>(q, tr, its, work, now, next),
            _ => step_all::<8, I>(q, tr, its, work, now, next),
        };
        if !ok {
            return None;
        }
    }
    let (mut psk, mut alpk) = (-1i32, 1i32);
    let mut best = None;
    for s in its.iter() {
        let sq = s.ps * s.ps >> 15;
        if alpk * sq > psk * s.alp {
            (psk, alpk) = (sq, s.alp);
            best = Some(&s.sums.ind);
        }
    }
    let Some(best) = best else {
        // no iteration has any energy
        stop(its, n, 0);
        return None;
    };
    let mut r = [0; PULSES_MAX];
    for (r, &p) in r.iter_mut().zip(best) {
        *r = p as usize;
    }
    Some(r)
}
