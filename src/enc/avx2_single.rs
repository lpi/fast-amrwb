//! AVX2 version of the pulse-pair search of a quiet subframe with one iteration: the
//! search pair by pair of code.rs with its sums in registers from step to step (see
//! single_neon.rs).
//!
//! Every step waits for the pair of the one before. So that is guessed: the candidate
//! with the best score sq * a - en * b, a / b being the ratio en / sq that the step
//! before lets expect, for all rows independently of each other. The next step starts
//! with it, and beside that its own ratio proves it. It is the best and has no equal if
//! the scores of all others by that ratio are below 0. Else the exact comparison, row
//! against row, decides.

use super::avx2_codebook::*;
use super::codebook::*;
use super::kernels::L_SUBFR;
use super::ops::add;
use super::pulses::*;
use super::pulses_avx2::ALP_MAX;
use crate::avx2::*;
use crate::tables::TIPOS;
use core::arch::x86_64::*;

/// The sums `v` of track t as `round_cor` makes them.
#[inline]
#[target_feature(enable = "avx2")]
fn rounded(q: &Quiet, t: usize, v: Wide) -> __m256i {
    _mm256_adds_epi16(signed_any(upper(v), negative(&q.signs[t & 3])), ld16(&q.diag[t & 3]))
}

/// How the ratio en / sq of the best pair changes from step to step, in 2^-15: the
/// median over speech, as in single_neon.rs.
static GROWTH: [i32; 10] = [24740, 27820, 29786, 30048, 31130, 31326, 31752, 31818, 32178, 32080];
/// Rows of one step.
const ROWS: usize = 8;
/// The candidates of a row, sq and en next to each other: the lanes 0 to 3 and 8 to 11,
/// then the others.
type Row = [i32; NB_POS];

/// The position of number i of a `Row`.
#[inline(always)]
fn position(i: usize) -> usize {
    i & 3 | (i & 4) << 1 | (i & 8) >> 1
}
/// Factors a and -b for a pair (sq, en) and a / b = en / sq * `by` / 2^15, both with as
/// many bits as they can have.
#[inline(always)]
fn factors(sq: i32, en: i32, by: i32) -> i32 {
    let (a, b) = (en * by >> 15, sq);
    let n = (a | b | 1).leading_zeros() as i32 - 17 & 15;
    two((a << n) as i16, -(b << n) as i16)
}
/// Whether more than one candidate, or one better than that, is as good as the best by
/// the ratio in `f`.
#[inline]
#[target_feature(enable = "avx2")]
fn doubt(rows: &[Row], f: i32) -> bool {
    let f = _mm256_set1_epi32(f);
    let mut less = _mm256_setzero_si256();
    for r in rows {
        for o in [0, 8] {
            less = _mm256_add_epi32(less, _mm256_srli_epi32::<31>(_mm256_madd_epi16(ld8w(at(r, o)), f)));
        }
    }
    let less = _mm256_sad_epu8(less, _mm256_setzero_si256());
    let (a, b) = halves(less);
    let a = _mm_add_epi64(a, b);
    _mm_cvtsi128_si64(_mm_add_epi64(a, _mm_unpackhi_epi64(a, a))) != (NB_POS * rows.len()) as i64 - 1
}
/// The best of the rows at the positions `places` by exact comparisons, the first position on a
/// tie: row, column, sq and en.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn exact(rows: &[Row], places: &[u8; 8]) -> (usize, usize, i32, i32) {
    let mut m = rows.iter().enumerate().map(|(i, r)| {
        let (l, h) = (ld8w(at(r, 0)), ld8w(at(r, 8)));
        let low = _mm256_set1_epi32(0xffff);
        let sq = _mm256_packus_epi32(_mm256_and_si256(l, low), _mm256_and_si256(h, low));
        let en = _mm256_packs_epi32(_mm256_srai_epi32::<16>(l), _mm256_srai_epi32::<16>(h));
        Cand { sq, en, od: _mm256_add_epi16(_mm256_set1_epi16(ROW[places[i & 7] as usize & 15]), ld16(&IOTA)) }
    });
    let first = m.next().unwrap();
    let (od, en) = best_lane(m.fold(first, |a, b| better(&a, &b)));
    let (x, y) = (od as usize >> 4 & 15, od as usize & 15);
    let i = places.iter().position(|&p| p as usize & 15 == x).unwrap() & 7;
    (x, y, rows[i][position(y)] & 0xffff, en as i32)
}
/// The pulses up to where the signal gets too loud for the exact sums or where a
/// candidate has no energy.
#[inline]
#[target_feature(enable = "avx2")]
pub fn single(q: &Quiet, cross: &Cross) -> Begun {
    const { assert!(PULSES_MAX == 24 && L_SUBFR == 4 * NB_POS) };
    let n = q.pulses.min(PULSES_MAX);
    let mut ind = [0; PULSES_MAX];
    ind[..4].copy_from_slice(q.first);
    let mut ps = (0..4).fold(0, |s, t| add(s, q.dns[t][q.first[t] >> 2 & 15]));
    let l = (q.start.energy >> 1).min(i32::MAX as i64) as i32;
    let mut alp = (((l >> 3) + 0x8000) >> 16) as i16;
    let mut sums = q.start.cor;
    let mut j = 4;
    let mut ratio = (ps as i32 * ps as i32 >> 15, alp as i32);
    let mut rows = [[0; NB_POS]; ROWS];
    // on the tracks of the next two pulses
    let t = TIPOS[j] as usize & 3;
    let (mut cx, mut cy) = (rounded(q, t, ldw(&sums[t])), rounded(q, t + 1, ldw(&sums[(t + 1) & 3])));
    for &many in q.tries {
        if j + 2 > n || !(0..=ALP_MAX).contains(&(alp as i32)) {
            break;
        }
        let tx = TIPOS[j % 32] as usize & 3;
        let ty = (tx + 1) & 3;
        let (dnx, dny) = (&q.dns[tx], &q.dns[ty]);
        // per row: its part of the correlation, and 32767 - cor_x
        let turned = |v| _mm256_xor_si256(v, _mm256_set1_epi16(i16::MAX));
        let (mut px, mut qx) = ([0; NB_POS], [0; NB_POS]);
        st16(&mut px, _mm256_adds_epi16(_mm256_set1_epi16(ps), ld16(dnx)));
        st16(&mut qx, turned(cx));
        let (dy, qy) = (ld16(dny), turned(cy));
        // 32767 - the mean of both correlations, and the 2 of the rounding; the
        // energies before are not above 4000
        let base = _mm256_set1_epi16((i16::MAX as i32 + 2) as i16);
        let va = _mm256_set1_epi16(alp);
        let order = &q.order[tx];
        let many = (many as usize).clamp(1, ROWS);
        let f = _mm256_set1_epi32(factors(ratio.0, ratio.1, GROWTH[(j - 4) / 2 % 10]));
        let (mut most0, mut most1) = (_mm256_set1_epi32(i32::MIN), _mm256_set1_epi32(i32::MIN));
        let mut low = _mm256_set1_epi16(i16::MAX);
        for i in 0..many {
            let k = order[i & (ROWS - 1)] as usize & 15;
            let sq = square(_mm256_adds_epi16(_mm256_set1_epi16(px[k]), dy));
            let mean = _mm256_avg_epu16(_mm256_set1_epi16(qx[k]), qy);
            let s = _mm256_add_epi16(_mm256_sub_epi16(base, mean), ld16(at(&cross[tx], NB_POS * k)));
            let en = _mm256_add_epi16(va, _mm256_srai_epi16::<2>(s));
            low = _mm256_min_epi16(low, en);
            let (v0, v1) = (_mm256_unpacklo_epi16(sq, en), _mm256_unpackhi_epi16(sq, en));
            let to = &mut rows[i & (ROWS - 1)];
            st8w(at_mut(to, 0), v0);
            st8w(at_mut(to, 8), v1);
            // the row in the last bits of its scores
            let score =
                |v| _mm256_or_si256(_mm256_and_si256(_mm256_madd_epi16(v, f), _mm256_set1_epi32(-(ROWS as i32))), _mm256_set1_epi32(i as i32));
            (most0, most1) = (_mm256_max_epi32(most0, score(v0)), _mm256_max_epi32(most1, score(v1)));
        }
        if bits(_mm256_cmpgt_epi16(_mm256_set1_epi16(1), low)) != 0 {
            break;
        }
        let (a, b) = halves(_mm256_max_epi32(most0, most1));
        let a = _mm_max_epi32(a, b);
        let a = _mm_max_epi32(a, _mm_unpackhi_epi64(a, a));
        let a = _mm_max_epi32(a, _mm_shuffle_epi32::<1>(a));
        let there = |m| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(m, _mm256_broadcastd_epi32(a)))) as u32;
        let i = (there(most0) | there(most1) << 8).trailing_zeros() as usize & 15;
        let row = _mm_cvtsi128_si32(a) as usize & (ROWS - 1);
        let (mut x, mut y) = (order[row] as usize & 15, position(i));
        let pair = rows[row][i];
        ratio = (pair & 0xffff, pair >> 16);
        if doubt(&rows[..many], two(ratio.1 as i16, -ratio.0 as i16)) {
            (x, y, ratio.0, ratio.1) = exact(&rows[..many], order);
        }
        ps = add(ps, add(dnx[x], dny[y]));
        alp = ratio.1 as i16;
        let (x, y) = (4 * x + tx, 4 * y + ty);
        (ind[j], ind[j + 1]) = (x, y);
        j += 2;
        if j >= n {
            break;
        }
        let (rx, ry) = (q.table.row(x), q.table.row(y));
        let (sx, sy) = (_mm256_set1_epi32((q.sign[x] >> 15 | 1) as i32), _mm256_set1_epi32((q.sign[y] >> 15 | 1) as i32));
        let mut more = |t: usize| {
            let (v, x, y) = (ldw(&sums[t]), ldw(&rx[t]), ldw(&ry[t]));
            let v = [0, 1].map(|i: usize| _mm256_add_epi32(v[i], _mm256_add_epi32(_mm256_sign_epi32(x[i], sx), _mm256_sign_epi32(y[i], sy))));
            stw(&mut sums[t], v);
            v
        };
        // first the two tracks that the next step waits for
        let t = TIPOS[j % 32] as usize & 3;
        let (v, w) = (more(t), more((t + 1) & 3));
        (cx, cy) = (rounded(q, t, v), rounded(q, t + 1, w));
        more((t + 2) & 3);
        more((t + 3) & 3);
    }
    Begun { ind, n: j, ps, alp }
}
