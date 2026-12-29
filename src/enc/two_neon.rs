//! NEON version of the search of the 2-track codebook.
//!
//! As in pulses_neon.rs all pairs are held against one ratio K = en / sq, here
//! that of the best of four promising pairs. A pair whose K * sq - en is below what
//! rounding explains is worse than that one; the few others get their exact
//! correlation and are compared as before. If they are many, the one with the
//! largest score, nearly always the best pair, gives a better K first. With q = p + d, r the correlation of the
//! two pulses with their signs in, and s units to one of the energy:
//!   s * (K * q^2 / 2^15 - en) = [s * K * p^2 / 2^15 - s * e(i)]     row
//!     + [s * K * d^2 / 2^15 - s * e(j)]                              column
//!     + 2 * s * K * p * d / 2^15 - s * r(i, j)                       both
//! The last two terms are at most |2 * s * K * p' * d' / 2^15 - s * r'(i, j)|, all
//! without the signs taken out: one instruction, and hardly a pair more is left.
//!
//! r' is summed up in 16 bits, too: at most 63 products, each rounded, so it is
//! less than 32 units off. The row, the column and the product add 0.5, 0.5 and 1.
//! And en itself is up to 1.5 below its value above: 0.5 for the rounding of the
//! exact r', 1 where it gets its sign. sq is at most q^2 / 2^15. No partial sum
//! leaves 16 bits: all are below s * (K * (P + D)^2 / 2^15 + 2 E + 2 R), P, D, E
//! being the largest sizes of p, d, e and R = energy of h / 2^15 a bound of r.

use super::codebook::*;
use super::kernels::L_SUBFR;
use super::neon::IOTA;
use crate::neon::*;
use core::arch::aarch64::*;

type Row = [int16x8_t; 4];

/// The even elements, then the odd ones.
#[inline]
#[target_feature(enable = "neon")]
fn halves(x: &[i16; L_SUBFR]) -> [Row; 2] {
    let v = |i: usize| (ld8(at(x, 16 * i)), ld8(at(x, 16 * i + 8)));
    let v = [v(0), v(1), v(2), v(3)];
    [v.map(|v| vuzp1q_s16(v.0, v.1)), v.map(|v| vuzp2q_s16(v.0, v.1))]
}
#[inline]
#[target_feature(enable = "neon")]
fn ld32(x: &[i16; NB_POS_2T]) -> Row {
    [ld8(at(x, 0)), ld8(at(x, 8)), ld8(at(x, 16)), ld8(at(x, 24))]
}
#[inline]
#[target_feature(enable = "neon")]
fn st32(x: &mut [[i16; 4]; NB_POS_2T / 4], v: Row) {
    for (i, v) in v.into_iter().enumerate() {
        st8(at_mut(x.as_flattened_mut(), 8 * i), v);
    }
}
/// Last to first.
#[inline]
#[target_feature(enable = "neon")]
fn back(v: Row) -> Row {
    let r = |v: int16x8_t| {
        let v = vrev64q_s16(v);
        vextq_s16::<4>(v, v)
    };
    [r(v[3]), r(v[2]), r(v[1]), r(v[0])]
}
/// The largest size.
#[inline]
#[target_feature(enable = "neon")]
fn size(v: Row) -> i32 {
    let v = v.map(|v| vreinterpretq_u16_s16(vabsq_s16(v)));
    vmaxvq_u16(vmaxq_u16(vmaxq_u16(v[0], v[1]), vmaxq_u16(v[2], v[3]))) as i32
}
#[inline]
#[target_feature(enable = "neon")]
fn floats(v: int16x8_t) -> [float32x4_t; 2] {
    [vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vcvtq_f32_s32(vmovl_high_s16(v))]
}
#[inline]
#[target_feature(enable = "neon")]
fn rounded(v: [float32x4_t; 2]) -> int16x8_t {
    vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(v[0])), vcvtnq_s32_f32(v[1]))
}

/// The energy of h from which on the scalar search takes over: below it none of
/// the sums that the C saturates gets that far.
const H_MAX: i64 = 1 << 28;
/// With more rows than this left a better K pays.
const MANY: u32 = 3;

/// `None` if h is too loud.
#[inline]
#[target_feature(enable = "neon")]
pub fn half_energies(h: &[i16; L_SUBFR]) -> Option<[[i16; NB_POS_2T]; 2]> {
    if dot64(h, h) >= H_MAX {
        return None;
    }
    let z = vdupq_n_s32(0);
    // the energy before these samples
    let mut e = z;
    let mut r = [0; L_SUBFR];
    for (h, r) in h.chunks_exact(8).zip(r.chunks_exact_mut(8)) {
        let h = ld8(at(h, 0));
        let mut four = |v: int32x4_t| {
            let v = vaddq_s32(v, vextq_s32::<3>(z, v));
            let v = vaddq_s32(v, vextq_s32::<2>(z, v));
            let sum = vaddq_s32(e, v);
            e = vaddq_s32(e, vdupq_laneq_s32::<3>(v));
            sum
        };
        let (a, b) = (four(vmull_s16(vget_low_s16(h), vget_low_s16(h))), four(vmull_high_s16(h, h)));
        st8(at_mut(r, 0), vrshrn_high_n_s32::<16>(vrshrn_n_s32::<16>(a), b));
    }
    let [even, odd] = halves(&r).map(|v| back(v));
    let mut r = [[0; NB_POS_2T]; 2];
    for t in 0..4 {
        st8(at_mut(&mut r[0], 8 * t), odd[t]);
        st8(at_mut(&mut r[1], 8 * t), even[t]);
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
    #[target_feature(enable = "neon")]
    fn exact(&self, i: usize, j: usize) -> (i32, i32) {
        let (i, j) = (i & (NB_POS_2T - 1), j & (NB_POS_2T - 1));
        let (x, y) = (at::<L_SUBFR>(&self.late, L_SUBFR - 2 * i), at::<L_SUBFR>(&self.late, L_SUBFR - 1 - 2 * j));
        let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for n in 0..L_SUBFR / 8 {
            let (x, y) = (ld8(at(x, 8 * n)), ld8(at(y, 8 * n)));
            a = vmlal_s16(a, vget_low_s16(x), vget_low_s16(y));
            b = vmlal_high_s16(b, x, y);
        }
        let r = (2 * vaddvq_s32(vaddq_s32(a, b)) + 0x8000) >> 16;
        let (s, t) = (self.sign[2 * i], self.sign[2 * j + 1]);
        let r = r * (if s < 0 { !t } else { t }) as i32 >> 15;
        let sat = |v: i32| v.clamp(-32768, 32767);
        let q = sat(self.dn[2 * i] as i32 + self.dn[2 * j + 1] as i32);
        (q * q >> 15, sat(self.diag[0][i] as i32 + sat(self.diag[1][j] as i32 + r)))
    }
}
/// Where the two largest are.
#[inline]
#[target_feature(enable = "neon")]
fn top2(v: Row) -> [usize; 2] {
    let first = |v: Row| {
        let top = vdupq_n_s16(vmaxvq_s16(vmaxq_s16(vmaxq_s16(v[0], v[1]), vmaxq_s16(v[2], v[3]))));
        bits32(v.map(|v| vceqq_s16(v, top))).trailing_zeros() as usize & 31
    };
    let a = first(v);
    let at = |t: usize| vceqq_s16(vaddq_s16(ld8(at(&IOTA, 0)), vdupq_n_s16(8 * t as i16)), vdupq_n_s16(a as i16));
    let less = |t: usize| vbslq_s16(at(t), vdupq_n_s16(-1), v[t]);
    [a, first([less(0), less(1), less(2), less(3)])]
}

/// The first of the best pairs in the order of the C. `None` if the numbers are too
/// large, or if an energy is not positive: then the order of the comparisons
/// matters.
#[inline(never)]
#[target_feature(enable = "neon")]
pub fn search_two(dn: &[i16; L_SUBFR], h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], diag: &[[i16; NB_POS_2T]; 2]) -> Option<(usize, usize)> {
    let energy = dot64(h, h);
    if energy >= H_MAX {
        return None;
    }
    let mut late = [0i16; 2 * L_SUBFR];
    late[L_SUBFR..].copy_from_slice(h);
    let pairs = Pairs { dn, sign, diag, late };

    // the first pulses come last to first
    let ([p, d], [sp, sd]) = (halves(dn), halves(sign));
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
    let part = |k: f32, x: int16x8_t, e: int16x8_t| {
        let (x, e) = (floats(x), floats(e));
        let one = |i: usize| vmulq_n_f32(vsubq_f32(vmulq_n_f32(vmulq_f32(x[i], x[i]), k * (1.0 / 32768.0)), e[i]), s);
        rounded([one(0), one(1)])
    };
    let cols = |k: f32| [part(k, d[0], ed[0]), part(k, d[1], ed[1]), part(k, d[2], ed[2]), part(k, d[3], ed[3])];
    let col = cols(k);
    let up = (d_max | 1).leading_zeros() as i32 - 17;
    let up8 = vdupq_n_s16(up as i16);
    let signed = |t: usize| vshlq_s16(apply(d[t], sd[t]), up8);
    let d8 = [signed(0), signed(1), signed(2), signed(3)];
    let factor = 2.0 * s / (1 << (up & 31)) as f32;
    let least = -(35 + (3 << g >> 1));

    // h[61 - 2j], 0 at the end, and h[62 - 2j]
    let z = vdupq_n_s16(0);
    let (some, more) = (vdupq_n_s16((g / 2) as i16), vdupq_n_s16((g - g / 2) as i16));
    let [h1, h0] = halves(h).map(|v| back(v).map(|v| vshlq_s16(v, some)));
    let h0 = [vextq_s16::<1>(h0[0], h0[1]), vextq_s16::<1>(h0[1], h0[2]), vextq_s16::<1>(h0[2], h0[3]), vextq_s16::<1>(h0[3], z)];
    // The correlations of a row are those of the row before, one j on and with two
    // more products.
    let mut c = [z; 5];
    let mut most = [[0i16; 4]; NB_POS_2T / 4];
    let xs: Row = core::array::from_fn(|b| {
        let x = floats(apply(p[b], sp[b]));
        rounded([vmulq_n_f32(x[0], k * factor), vmulq_n_f32(x[1], k * factor)])
    });
    let mut x4 = [[0i16; 4]; NB_POS_2T / 4];
    st32(&mut x4, xs);
    // made in place, without 2 KB of zeros first
    let r: [[Row; 4]; NB_POS_2T / 4] = core::array::from_fn(|n| {
        let (g, x) = (vshlq_s16(ld8(at(h, 8 * n)), more), ld4(&x4[n]));
        let mut r = [[z; 4]; 4];
        macro_rules! row {
            ($n:literal $a:literal $b:literal) => {{
                let out = &mut r[$n];
                let mut one = |t: usize| {
                    let two = vaddq_s16(vqrdmulhq_laneq_s16::<$a>(h0[t], g), vqrdmulhq_laneq_s16::<$b>(h1[t], g));
                    c[t] = vaddq_s16(vextq_s16::<1>(c[t], c[t + 1]), two);
                    out[t] = c[t];
                    vabaq_s16(col[t], vqrdmulhq_lane_s16::<$n>(d8[t], x), c[t])
                };
                let s = [one(0), one(1), one(2), one(3)];
                vmaxq_s16(vmaxq_s16(s[0], s[1]), vmaxq_s16(s[2], s[3]))
            }};
        }
        let m = vpmaxq_s16(row!(0 0 1), row!(1 2 3));
        let m = vpmaxq_s16(m, vpmaxq_s16(row!(2 4 5), row!(3 6 7)));
        st4(&mut most[n], vget_low_s16(vpmaxq_s16(m, m)));
        r
    });
    let rows = |b: usize| part(k, p[b], ep[b]);
    let row = [rows(0), rows(1), rows(2), rows(3)];
    let most = ld32(most.as_flattened().first_chunk().unwrap());
    let most = [vaddq_s16(most[0], row[0]), vaddq_s16(most[1], row[1]), vaddq_s16(most[2], row[2]), vaddq_s16(most[3], row[3])];
    let mut left = bits32(most.map(|m| vcgeq_s16(m, vdupq_n_s16(least))));
    // the scores of row n with another K, with all parts of it
    let scores = |k: f32, col: &Row, n: usize| {
        let i = NB_POS_2T - 1 - n;
        let (p, neg) = (dn[2 * i] as f32, sign[2 * i] < 0);
        let row = vcvtns_s32_f32((p * p * k * (1.0 / 32768.0) - diag[0][i] as f32) * s) as i16;
        let x = vdupq_n_s16(vcvtns_s32_f32(if neg { -p } else { p } * k * factor) as i16);
        let one = |t: usize| vabaq_s16(vaddq_s16(col[t], vdupq_n_s16(row)), vqrdmulhq_s16(d8[t], x), r[n >> 2 & 7][n & 3][t]);
        [one(0), one(1), one(2), one(3)]
    };
    let (mut k, mut col) = (k, col);
    if left.count_ones() > MANY {
        let max = |v: &Row| vdupq_n_s16(vmaxvq_s16(vmaxq_s16(vmaxq_s16(v[0], v[1]), vmaxq_s16(v[2], v[3]))));
        let first = |v: Row| {
            let top = max(&v);
            bits32(v.map(|v| vceqq_s16(v, top))).trailing_zeros() as usize & 31
        };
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
        let mut open = bits32(scores(k, &col, n).map(|v| vcgeq_s16(v, vdupq_n_s16(least))));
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
#[target_feature(enable = "neon")]
fn no_correlation(pairs: &Pairs) -> Option<(usize, usize)> {
    let ij = (0..NB_POS_2T * NB_POS_2T).find(|&n| pairs.exact(n / NB_POS_2T, n % NB_POS_2T).1 > 0).unwrap_or(0);
    Some((2 * (ij / NB_POS_2T), 2 * (ij % NB_POS_2T) + 1))
}
/// x, negated where the sign s is.
#[inline]
#[target_feature(enable = "neon")]
fn apply(x: int16x8_t, s: int16x8_t) -> int16x8_t {
    let s = vshrq_n_s16::<15>(s);
    vsubq_s16(veorq_s16(x, s), s)
}
/// A bit per element.
#[inline]
#[target_feature(enable = "neon")]
fn bits32(m: [uint16x8_t; 4]) -> u32 {
    let bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
    let two = |a: uint16x8_t, b: uint16x8_t| vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), bit);
    let v = vpaddq_u8(two(m[0], m[1]), two(m[2], m[3]));
    let v = vpaddq_u8(v, v);
    vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vpaddq_u8(v, v)))
}
