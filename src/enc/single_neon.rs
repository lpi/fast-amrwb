//! NEON version of the pulse-pair search of a quiet subframe with one iteration.
//!
//! Every step waits for the one before, so a ratio for all candidates, as in
//! pulses_neon.rs, does not pay here: this is the search pair by pair of code.rs,
//! row against row, with the sums in registers from step to step.

use super::codebook::*;
use super::codebook_neon::*;
use super::neon::ld4_s32;
use super::ops::add;
use super::pulses::*;
use super::pulses_neon::in_range;
use crate::neon::*;
use crate::tables::TIPOS;
use core::arch::aarch64::*;

/// The sums `v` of track t as `round_cor` makes them.
#[inline]
#[target_feature(enable = "neon")]
fn rounded(q: &Quiet, t: usize, v: [int32x4_t; 4]) -> [int16x8_t; 2] {
    let v = v.map(|v| vreinterpretq_s16_s32(v));
    let (s, d) = (&q.signs[t & 3], &q.diag[t & 3]);
    let one = |v: int16x8_t, i: usize| vqaddq_s16(vqdmulhq_s16(v, ld8(at(s, i))), ld8(at(d, i)));
    [one(vuzp2q_s16(v[0], v[1]), 0), one(vuzp2q_s16(v[2], v[3]), 8)]
}

/// Octets of the element k of 16 in all elements.
static LANE: [[u8; 16]; NB_POS] = {
    let mut t = [[0; 16]; NB_POS];
    let mut i = 0;
    while i < 256 {
        t[i / 16][i % 16] = (i / 16 * 2 + i % 2) as u8;
        i += 1;
    }
    t
};
/// How the ratio en / sq of the best pair changes from step to step, in 2^-15: the
/// median over speech.
static GROWTH: [i32; 10] = [24740, 27820, 29786, 30048, 31130, 31326, 31752, 31818, 32178, 32080];

/// The lanes of 16 candidates.
static LANES: [[i32; 4]; 4] = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]];

/// sq * a - en * b of eight candidates, added to `from`.
#[inline]
#[target_feature(enable = "neon")]
fn score(from: [int32x4_t; 2], c: &Cand, a: int16x8_t, b: int16x8_t) -> [int32x4_t; 2] {
    [
        vmlsl_s16(vmlal_s16(from[0], vget_low_s16(c.sq), vget_low_s16(a)), vget_low_s16(c.en), vget_low_s16(b)),
        vmlsl_high_s16(vmlal_high_s16(from[1], c.sq, a), c.en, b),
    ]
}
/// `first_of` for energies above 0. The one with the best score by the ratio a / b to
/// expect is it nine times out of ten: the next step starts with that one while the
/// scores by its own ratio prove it, all others being below zero.
#[inline]
#[target_feature(enable = "neon")]
fn likely(best: [Cand; 2], a: i32, b: i32) -> (i16, i16) {
    // Both with 15 bits, the last four of them zeros: those of a score are the lane then,
    // and one maximum finds both.
    let n = (a | b | 1).leading_zeros() as i32 - 17;
    let of = |v: i32| vdupq_n_s16((v << (n & 31) & !15) as i16);
    let (a, b) = (of(a), of(b));
    let most = |i: usize| {
        let s = score([ld4_s32(&LANES[2 * i]), ld4_s32(&LANES[2 * i + 1])], &best[i], a, b);
        vmaxq_s32(s[0], s[1])
    };
    let lane = vmaxvq_s32(vmaxq_s32(most(0), most(1))) as usize & 15;
    let mut c = [[0; NB_POS]; 3];
    for (i, b) in best.iter().enumerate() {
        for (c, v) in c.iter_mut().zip([b.sq, b.en, b.od]) {
            st8(at_mut(c, 8 * i), v);
        }
    }
    let en = c[1][lane];
    let (a, b) = (vdupq_n_s16(en), vdupq_n_s16(c[0][lane]));
    let open = |i: usize| {
        let s = score([vdupq_n_s32(0); 2], &best[i], a, b);
        vcgezq_s16(vuzp2q_s16(vreinterpretq_s16_s32(s[0]), vreinterpretq_s16_s32(s[1])))
    };
    if vaddvq_u16(vaddq_u16(open(0), open(1))) != u16::MAX {
        return tied(&c);
    }
    (c[2][lane] | lane as i16, en)
}
/// `first_of` if the guess was wrong, or on a tie.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
fn tied(c: &[[i16; NB_POS]; 3]) -> (i16, i16) {
    let half = |i: usize| Cand { sq: ld8(at(&c[0], i)), en: ld8(at(&c[1], i)), od: ld8(at(&c[2], i)) };
    first_of([half(0), half(8)])
}
/// The pulses up to where the signal gets too loud for the exact sums or where a
/// candidate has no energy.
#[inline(never)]
#[target_feature(enable = "neon")]
pub fn single(q: &Quiet, room: &mut Room, cross: &Cross) -> Begun {
    let n = q.pulses.min(PULSES_MAX);
    // the positions to try, a bit each, by track and their number
    let mut tries = [[0u32; 8]; 4];
    for (tries, order) in tries.iter_mut().zip(q.order) {
        let mut m = 0;
        for (tries, &p) in tries.iter_mut().zip(order) {
            m |= 1 << (p & 15);
            *tries = m;
        }
    }
    let mut ind = [0; PULSES_MAX];
    ind[..4].copy_from_slice(q.first);
    let mut ps = (0..4).fold(0, |s, t| add(s, q.dns[t][q.first[t] >> 2 & 15]));
    let l = (q.start.energy >> 1).min(i32::MAX as i64) as i32;
    let mut alp = (((l >> 3) + 0x8000) >> 16) as i16;
    let mut sums = q.start.cor;
    // not used otherwise with one iteration
    let signal = room.own.its[0].sums.cor.as_flattened_mut().as_flattened_mut().first_chunk_mut().unwrap();
    let mut seen = 0;
    let mut j = 4;
    // on the tracks of the next two pulses
    let t = TIPOS[j] as usize & 3;
    let (mut cx, mut cy) = (rounded(q, t, ld16_32(&sums[t])), rounded(q, t + 1, ld16_32(&sums[(t + 1) & 3])));
    for &many in q.tries {
        if j + 2 > n || !(0..=ALP_MAX).contains(&(alp as i32)) && !in_range(q, alp as i32, &ind[..j], signal, &mut seen) {
            break;
        }
        let tx = TIPOS[j % 32] as usize & 3;
        let ty = (tx + 1) & 3;
        let (dx, dn) = (&q.dns[tx], [ld8(at(&q.dns[ty], 0)), ld8(at(&q.dns[ty], 8))]);
        let cor = uint8x16x2_t(vreinterpretq_u8_s16(cx[0]), vreinterpretq_u8_s16(cx[1]));
        let (vp, va) = (vdupq_n_s16(ps), vdupq_n_s16(alp));
        let row = |k: usize| {
            let px = vqaddq_s16(vp, vdupq_n_s16(dx[k]));
            // SAFETY: 16 readable octets.
            let c = vreinterpretq_s16_u8(vqtbl2q_u8(cor, unsafe { vld1q_u8(LANE[k & 15].as_ptr()) }));
            let r: &[i16; NB_POS] = at(&cross[tx], NB_POS * k);
            let half = |i: usize| {
                let p = vqaddq_s16(px, dn[i]);
                let sum = vaddq_s16(vhaddq_s16(c, cy[i]), ld8(at(r, 8 * i)));
                Cand { sq: vqdmulhq_s16(p, p), en: vrsraq_n_s16::<2>(va, sum), od: vdupq_n_s16((k << 4) as i16) }
            };
            [half(0), half(1)]
        };
        let mut m = tries[tx][(many as usize).wrapping_sub(1) & 7];
        let mut best = row(m.trailing_zeros() as usize & 15);
        let mut low = vminq_s16(best[0].en, best[1].en);
        loop {
            m &= m - 1;
            if m == 0 {
                break;
            }
            for (c, best) in row(m.trailing_zeros() as usize & 15).iter().zip(&mut best) {
                low = vminq_s16(low, c.en);
                *best = pick(beats(c, best), c, best);
            }
        }
        if vminvq_s16(low) <= 0 {
            break;
        }
        let (od, en) = likely(best, alp as i32 * GROWTH[(j - 4) / 2 % 10] >> 15, ps as i32 * ps as i32 >> 15);
        let (x, y) = (od as usize >> 4 & 15, od as usize & 15);
        ps = add(ps, add(dx[x], q.dns[ty][y]));
        alp = en;
        let (x, y) = (4 * x + tx, 4 * y + ty);
        (ind[j], ind[j + 1]) = (x, y);
        j += 2;
        if j >= n {
            break;
        }
        let (rx, ry) = (q.table.row(x), q.table.row(y));
        let (sx, sy) = (vdupq_n_s32((q.sign[x] >> 15 | 1) as i32), vdupq_n_s32((q.sign[y] >> 15 | 1) as i32));
        let mut more = |t: usize| {
            let (v, x, y) = (ld16_32(&sums[t]), ld16_32(&rx[t]), ld16_32(&ry[t]));
            let v: [int32x4_t; 4] = core::array::from_fn(|i| vmlaq_s32(vmlaq_s32(v[i], x[i], sx), y[i], sy));
            st16_32(&mut sums[t], v);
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
