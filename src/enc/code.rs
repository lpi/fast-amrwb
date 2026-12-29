//! Algebraic codebook search: 2 pulses on 2 tracks (6.60), 4 to 24 pulses on
//! 4 tracks (the other modes), and the coding of the positions.

use super::codebook::*;
use super::kernels::*;
use super::ops::*;
use super::pulses::{Quiet, PULSES_MAX};
use crate::tables::TIPOS;

/// The impulse response and its negative, each behind 64 zeros.
pub struct Signed([Padded; 2]);
impl Signed {
    pub const EMPTY: Self = Self([[0; 2 * L_SUBFR]; 2]);
    #[inline(always)]
    pub fn set(&mut self, h: &[i16; L_SUBFR]) {
        self.0[0][L_SUBFR..].copy_from_slice(h);
        for (n, &h) in self.0[1][L_SUBFR..].iter_mut().zip(h) {
            *n = negate(h);
        }
    }
    /// The response of a pulse of sign `sign[at]` at `at`.
    #[inline(always)]
    pub fn at(&self, at: usize, sign: &[i16; L_SUBFR]) -> &[i16; L_SUBFR] {
        // the sign is anyone's guess: an index, not a branch
        self.0[(sign[at] < 0) as usize][L_SUBFR - at..].first_chunk().unwrap()
    }
}
/// The pulses `ind` through the filter, two at a time as the search adds them.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn filtered<K: Codebook>(k: K, ind: &[usize], resp: &Signed, sign: &[i16; L_SUBFR]) -> [i16; L_SUBFR] {
    let mut vec = [0; L_SUBFR];
    for p in ind.chunks_exact(2) {
        k.add2(&mut vec, resp.at(p[0], sign), resp.at(p[1], sign));
    }
    vec
}
/// The filtered pulses so far without the signal itself.
#[derive(Clone, Copy)]
pub struct Sums {
    /// Four times its correlation with h at every position, and 0x8000.
    pub cor: Tracks<i32>,
    /// Four times its energy.
    pub energy: i64,
}
impl Sums {
    #[inline(always)]
    fn none() -> Self {
        Self { cor: [[0x8000 + crate::simd::zero() as i32; NB_POS]; 4], energy: 0 }
    }
    /// Adds a pulse each at x and y to a signal in range.
    #[inline(always)]
    fn add<K: Kernels>(&mut self, k: K, r: &Table, x: usize, y: usize, sign: &[i16; L_SUBFR]) {
        let by = |p: usize, v: i32| if sign[p] < 0 { -(v as i64) } else { v as i64 };
        let at = |p: usize| by(p, self.cor[p & 3][p >> 2 & (NB_POS - 1)] - 0x8000);
        self.energy += 2 * (at(x) + at(y) + by(x, 1) * by(y, r.at(x, y))) + (r.at(x, x) + r.at(y, y)) as i64;
        k.add_rows(&mut self.cor, r.row(x), sign[x], r.row(y), sign[y]);
    }
    /// The energy is below 2^30: then no sample of the signal is out of range,
    /// so none was saturated, and no correlation with an h below `QUIET_H`
    /// reaches 2^28.
    #[inline(always)]
    fn in_range(&self) -> bool {
        self.energy < 1 << 32
    }
}

/// The weights of `cn` and `dn` in the signal that picks signs and positions, for
/// `Kernels::signs`. Two roots to wait for: what does not need them goes between.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn weights<K: Kernels>(k: K, dn: &[i16; L_SUBFR], cn: &[i16; L_SUBFR], alp: i16, wrap: bool) -> (i16, i16) {
    let (l, e) = dot12(k.energy(&cn[..]));
    let (l, e) = isqrt_norm(l, e);
    let k_cn = round(shl32(l, add(e, 5)));
    let (l, e) = dot12(k.energy(&dn[..]));
    let (l, e) = isqrt_norm(l, e);
    let l = shl32(l, e + 8);
    // the 4-track search rounds without saturation
    let k_dn = if wrap { hi(l.wrapping_add(0x8000)) } else { round(l) };
    (k_cn, mult_r(alp, k_dn))
}

/// `ACELP_2t64_fx`: returns the 12-bit index; `code` the pulses, `y` filtered.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn search_2t<K: Kernels>(
    k: K,
    dn: &mut [i16; L_SUBFR],
    cn: &[i16; L_SUBFR],
    h: &[i16; L_SUBFR],
    code: &mut [i16; L_SUBFR],
    y: &mut [i16; L_SUBFR],
) -> i16 {
    const POS: usize = NB_POS_2T;
    let (k_cn, k_dn) = weights(k, dn, cn, 8192, false);
    let mut resp = Signed::EMPTY;
    resp.set(h);
    let diag = k.half_energies(h);

    let (sign, _) = k.signs(k_cn, cn, k_dn, dn);
    let (ix, iy) = k.search_two(dn, h, &sign, &diag);

    code.fill(0);
    let mut index = [(ix >> 1) as i16, (iy >> 1) as i16];
    for (p, i) in [ix, iy].into_iter().zip(&mut index) {
        if sign[p] > 0 {
            code[p] = 512;
        } else {
            code[p] = -512;
            *i += POS as i16;
        }
    }
    let (p0, p1) = (resp.at(ix, &sign), resp.at(iy, &sign));
    for i in 0..L_SUBFR {
        y[i] = shr_round(add(p0[i], p1[i]) as i32, 3) as i16;
    }
    (index[0] << 6) + index[1]
}

/// One 4-track codebook: bits, iterations, weight, pulses, first positions
/// tried per pulse pair.
pub struct Book {
    bits: u8,
    iter: usize,
    alp: i16,
    pulses: usize,
    tries: &'static [i16],
    /// `Quiet::growth`; the median over speech and 1 to 4% on top, by which the first pass
    /// picks the best pair most often.
    growth: &'static [f32],
    /// `Quiet::range`; what nine of ten subframes of speech stay below.
    range: f32,
}
const GROWTH_24: [f32; 7] = [1.0 / 1.052, 1.0 / 1.031, 1.0 / 1.027, 1.0 / 1.017, 1.0 / 1.017, 1.0 / 1.009, 1.0 / 1.015];
/// Per mode from 8.85 on.
pub static BOOKS: [Book; 8] = [
    Book { bits: 20, iter: 4, alp: 8192, pulses: 4, tries: &[4, 8], growth: &[], range: 13.0 },
    Book { bits: 36, iter: 4, alp: 4096, pulses: 8, tries: &[4, 8, 8], growth: &[], range: 27.0 },
    Book { bits: 44, iter: 4, alp: 4096, pulses: 10, tries: &[4, 6, 8, 8], growth: &[1.0 / 1.054], range: 34.0 },
    Book { bits: 52, iter: 4, alp: 4096, pulses: 12, tries: &[4, 6, 8, 8], growth: &[1.0 / 1.047], range: 43.0 },
    Book { bits: 64, iter: 3, alp: 3277, pulses: 16, tries: &[4, 4, 6, 6, 8, 8], growth: &[1.0 / 1.043, 1.0 / 1.026, 1.0 / 1.023], range: 55.0 },
    Book {
        bits: 72,
        iter: 3,
        alp: 3072,
        pulses: 18,
        tries: &[2, 3, 4, 5, 6, 7, 8],
        growth: &[1.0 / 1.054, 1.0 / 1.028, 1.0 / 1.025, 1.0 / 1.020],
        range: 63.0,
    },
    Book { bits: 88, iter: 2, alp: 2048, pulses: 24, tries: &[2, 2, 3, 4, 5, 6, 7, 8, 8, 8], growth: &GROWTH_24, range: 83.0 },
    Book { bits: 88, iter: 1, alp: 2048, pulses: 24, tries: &[2, 2, 3, 4, 5, 6, 7, 8, 8, 8], growth: &GROWTH_24, range: 83.0 },
];

/// Pulses per track at most.
pub const PER_TRACK: usize = PULSES_MAX / 4;

/// `ACELP_4t64_fx`. If no candidate wins, `y` keeps (an eighth of) what it
/// held, as in the C. Returns the indices, tracks 0..=3, then the lower parts.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn search_4t<K: Kernels>(
    k: K,
    book: &Book,
    dn: &mut [i16; L_SUBFR],
    cn: &[i16; L_SUBFR],
    h: &[i16; L_SUBFR],
    code: &mut [i16; L_SUBFR],
    y: &mut [i16; L_SUBFR],
    scratch: &mut Scratch,
) -> [i16; 8] {
    let n = book.pulses;
    let (k_cn, k_dn) = weights(k, dn, cn, book.alp, true);

    // headroom for the energies
    let val = hi(sat32((k.energy(&h[..]) * 2).min(MAX_32 as i64)));
    let h_shift = match val {
        v if v > 0x6000 => 2,
        v if n >= 12 && v > 1024 => 1,
        _ => 0,
    };
    let h = h.map(|v| v >> h_shift);
    let Scratch { table, cross, room, resp } = scratch;
    resp.set(&h);
    let resp = &*resp;
    let mut diag: Diag = [[0; NB_POS]; 4];
    let quiet = k.energy(&h[..]) < QUIET_H;
    if quiet {
        k.table_diag(&h, table, &mut diag);
    }

    let (sign, dn2) = k.signs(k_cn, cn, k_dn, dn);
    let order = k.best8(&dn2);
    let pos_max: [usize; 4] = core::array::from_fn(|t| 4 * (order[t][0] as usize & (NB_POS - 1)) + t);
    let (signs, dns) = (k.by_track(&sign), k.by_track(dn));
    let quiet = if quiet {
        Some(&*table)
    } else {
        let mut cor = 0x8000;
        for (i, h) in h.chunks_exact(4).enumerate() {
            for (j, &h) in h.iter().enumerate() {
                cor = l_mac(cor, h, h);
                diag[3 - j][NB_POS - 1 - i] = hi(cor);
            }
        }
        k.cross_corr(&h, &sign, cross);
        None
    };
    // from 12 pulses on every iteration starts with the best of each track
    let mut start = Sums::none();
    if let (Some(r), 12..) = (quiet, n) {
        start.add(k, r, pos_max[0], pos_max[1], &sign);
        start.add(k, r, pos_max[2], pos_max[3], &sign);
    }

    let q = quiet.map(|table| Quiet {
        bits: book.bits,
        iter: book.iter,
        pulses: n,
        tries: book.tries,
        growth: book.growth,
        range: book.range,
        energy: k.energy(&h[..]),
        table,
        sign: &sign,
        signs: &signs,
        order: &order,
        dns: &dns,
        diag: &diag,
        resp,
        first: &pos_max,
        start: &start,
    });
    // a single iteration is quicker pair by pair
    let mut found = q.as_ref().filter(|_| book.iter > 1).and_then(|q| k.pulses(q, room, cross));
    let mut begun = None;
    // `pulses` had to stop: the loop goes on from there
    let stopped = q.is_some() && found.is_none() && book.iter > 1;
    if let (Some(q), None) = (&q, found) {
        k.cross_rows(q.table, &signs, &order, cross);
        if book.iter == 1 {
            begun = k.single(q, room, cross);
            found = begun.as_ref().filter(|b| b.n == n && b.alp > 0).map(|b| b.ind);
        }
    }
    // -8..=-1 for the eight largest of each track, largest first
    let mut marks: Tracks<i16> = [[0; NB_POS]; 4];
    if found.is_none() {
        for (m, order) in marks.iter_mut().zip(&order) {
            for (k, &i) in order.iter().enumerate() {
                m[i as usize & (NB_POS - 1)] = k as i16 - NB_MAX;
            }
        }
    }
    let (mut psk, mut alpk) = (-1i16, 1i16);
    let mut best: [usize; PULSES_MAX] = core::array::from_fn(|i| i);
    // `best` stands for `y`
    let mut pending = false;
    let iter = if let Some(p) = found {
        (best, pending) = (p, true);
        0
    } else {
        book.iter
    };
    for it in 0..iter {
        // track of each pulse
        let mut trk = [0usize; PULSES_MAX];
        for (t, &p) in trk[..n].iter_mut().zip(&TIPOS[4 * it..]) {
            *t = p as usize & 3;
        }
        let mut ind = [0usize; PULSES_MAX];
        // the filtered pulses, unless `sums` stand for them
        let mut vec = [0i16; L_SUBFR];
        // `start`, in pieces that x86_64 copies without `memcpy`
        let (mut table, mut sums) = (quiet, Sums { cor: start.cor, energy: start.energy });
        let (mut ps, mut alp) = (0i16, 0i16);
        let fixed = match book.bits {
            20 => 0,
            36 | 44 => {
                let (ix, iy) = (pos_max[trk[0]], pos_max[trk[1]]);
                (ind[0], ind[1]) = (ix, iy);
                ps = add(dn[ix], dn[iy]);
                let (i, j) = (ix >> 2, iy >> 2);
                let l = l_mac(l_mult(diag[trk[0]][i], 4096), diag[trk[1]][j], 4096);
                alp = round(l_mac(l, cross[trk[0]][(i << 4) + j], 8192));
                match table {
                    Some(r) => sums.add(k, r, ix, iy, &sign),
                    None => vec = filtered(k, &ind[..2], resp, &sign),
                }
                if book.bits == 44 {
                    (trk[8], trk[9]) = (0, 1);
                }
                2
            }
            _ => {
                for i in 0..4 {
                    ind[i] = pos_max[trk[i]];
                    ps = add(ps, dn[ind[i]]);
                }
                let e = match table {
                    Some(_) => sums.energy >> 2,
                    None => {
                        for &i in &ind[..4] {
                            for (v, &p) in vec.iter_mut().zip(resp.at(i, &sign)) {
                                *v = add(*v, p);
                            }
                        }
                        k.energy(&vec)
                    }
                };
                let l = (e * 2).min(MAX_32 as i64) as i32;
                alp = hi((l >> 3).wrapping_add(0x8000));
                if book.bits == 72 {
                    (trk[16], trk[17]) = (0, 1);
                }
                4
            }
        };
        let mut from = fixed;
        let so_far = if stopped { k.begun(room, it) } else { None };
        if let Some(b) = so_far.as_ref().or(begun.as_ref()) {
            // the rest of it, with the signal itself
            (ind, from, ps, alp) = (b.ind, b.n, b.ps, b.alp);
            table = None;
            vec = filtered(k, &ind[..from], resp, &sign);
        }
        for (j, &tries) in (fixed..n).step_by(2).zip(book.tries).filter(|(j, _)| *j >= from) {
            let (tx, ty) = (trk[j] & 3, trk[j + 1] & 3);
            if table.is_some() && !(sums.in_range() && alp.unsigned_abs() <= 16000) {
                table = None;
                vec = filtered(k, &ind[..j], resp, &sign);
            }
            // the C correlates with the track after tx, which is always ty
            let (mut cor_x, mut cor_y) = ([0i16; NB_POS], [0i16; NB_POS]);
            if table.is_some() {
                cor_x = k.round_cor(&sums.cor[tx], &signs[tx], &diag[tx]);
                cor_y = k.round_cor(&sums.cor[(tx + 1) & 3], &signs[(tx + 1) & 3], &diag[(tx + 1) & 3]);
            } else {
                k.cor_h_vec(&resp.0[0], &vec, tx, (tx + 1) & 3, &sign, &diag, &mut cor_x, &mut cor_y);
            }
            let s = PairSearch {
                thres: tries - NB_MAX,
                track_x: tx,
                track_y: ty,
                mark: &marks[tx],
                dn_x: &dns[tx],
                dn_y: &dns[ty],
                cor_x: &cor_x,
                cor_y: &cor_y,
                cross: &cross[tx],
            };
            let b = Pair { ix: 0, iy: 0, ps, alp };
            let p = if table.is_some() { k.search_quiet(&s, &b) } else { k.search_pair(&s, &b) };
            (ps, alp) = (p.ps, p.alp);
            (ind[j], ind[j + 1]) = (p.ix, p.iy);
            if let Some(r) = table {
                if j + 2 < n {
                    sums.add(k, r, p.ix, p.iy, &sign);
                }
            } else {
                k.add2(&mut vec, resp.at(p.ix, &sign), resp.at(p.iy, &sign));
            }
        }
        let sq = mult(ps, ps);
        if l_msu(l_mult(alpk, sq), psk, alp) > 0 {
            psk = sq;
            alpk = alp;
            best = ind;
            pending = table.is_some();
            if !pending {
                *y = vec;
            }
        }
    }
    if pending {
        k.eighth(&best[..n], resp, &sign, y);
    } else {
        for v in y.iter_mut() {
            *v = shr_round(*v as i32, 3) as i16;
        }
    }

    // positions per track, 16 added for a negative pulse: the last one on top
    code.fill(0);
    let val = 512 >> h_shift;
    let mut pos = [0u64; 4];
    for &p in &best[..n] {
        let t = p & 3;
        let neg = sign[p] >> 15;
        code[p] = code[p].wrapping_add((val ^ neg) - neg);
        let index = (p >> 2) as i16 + (neg & NB_POS as i16);
        pos[t] = pos[t] >> 8 | (index as u64) << 56;
    }
    // the first one in the lowest octet: the first two tracks have the odd pair
    let pos: [u64; 4] = core::array::from_fn(|t| pos[t] >> (64 - 8 * ((n + 3 - t) / 4) & 63));
    let mut out = [0i16; 8];
    let mut wide = |t: usize, l: i32, low_bits: u32| {
        out[t] = (l >> low_bits) as i16;
        out[t + 4] = (l & ((1 << low_bits) - 1)) as i16;
    };
    if book.bits >= 64 {
        for (t, l) in k.indices(book.bits, &pos).into_iter().enumerate() {
            wide(t, l, low_bits(book.bits, t));
        }
        return out;
    }
    for (t, &p) in pos.iter().enumerate() {
        let p = positions(p);
        match (book.bits, t) {
            (20, _) => out_low(&mut wide, t, quant_1p(p[0], 4)),
            (36, _) | (44, 2..) => out_low(&mut wide, t, quant_2p(p[0], p[1], 4)),
            _ => out_low(&mut wide, t, quant_3p([p[0], p[1], p[2]], 4)),
        }
    }
    out
}
/// How many bits of an index are in its second part.
fn low_bits(bits: u8, t: usize) -> u32 {
    match (bits, t) {
        (88, _) => 11,
        (72, ..2) => 10,
        _ => 14,
    }
}
/// The pulses of a track, an octet each: the position, and 16 if it is negative.
#[inline(always)]
fn positions(p: u64) -> [i16; PER_TRACK] {
    core::array::from_fn(|i| (p >> (8 * i) & 31) as i16)
}
/// The indices of the tracks for 64, 72 or 88 bits, `pos` as `positions` reads it.
pub fn indices(bits: u8, pos: &[u64; 4]) -> [i32; 4] {
    core::array::from_fn(|t| {
        let p = &positions(pos[t]);
        match (bits, t) {
            (88, _) => quant_6p(*p, 4),
            (72, ..2) => quant_5p([p[0], p[1], p[2], p[3], p[4]], 4),
            _ => quant_4p([p[0], p[1], p[2], p[3]], 4),
        }
    })
}
/// An index in one part.
#[inline(always)]
fn out_low(wide: &mut impl FnMut(usize, i32, u32), t: usize, l: i32) {
    wide(t, l, 0)
}

// q_pulse.c: positions with the sign in bit 4, `n` = log2(positions). Indices
// stay below 2^22, so plain sums and shifts equal the C's saturating ones.

fn quant_1p(pos: i16, n: u32) -> i32 {
    let mask = (1 << n) - 1;
    (pos as i32 & mask) + if pos & 16 != 0 { 1 << n } else { 0 }
}
pub(super) const fn quant_2p(p1: i16, p2: i16, n: u32) -> i32 {
    let mask = (1i16 << n) - 1;
    // same sign: ascending; else the larger position first. The first one's
    // sign is coded.
    let same = (p1 ^ p2) & 16 == 0;
    let keep = (same & (p1 <= p2)) | (!same & ((p1 & mask) > (p2 & mask)));
    let (a, b) = if keep { (p1, p2) } else { (p2, p1) };
    (((a & mask) as i32) << n) + (b & mask) as i32 + (((a >> 4 & 1) as i32) << (2 * n))
}
/// Two of `p` in the same half as (a, b), the rest coded by the caller:
/// 2n bits.
pub(super) const fn half_pair(a: i16, b: i16, n: u32) -> i32 {
    quant_2p(a, b, n - 1) + (((a & (1 << (n - 1))) as i32) << n)
}
/// The first two of the three that are in the same half, then the other one.
#[inline(always)]
fn pair_up(p0: i16, p1: i16, p2: i16, n: u32) -> (i16, i16, i16) {
    let half = 1i16 << (n - 1);
    let (s01, s02) = ((p0 ^ p1) & half == 0, (p0 ^ p2) & half == 0);
    let rest = if s02 { p1 } else { p0 };
    (if s01 | s02 { p0 } else { p1 }, if s01 { p1 } else { p2 }, if s01 { p2 } else { rest })
}
fn quant_3p(p: [i16; 3], n: u32) -> i32 {
    let (a, b, rest) = pair_up(p[0], p[1], p[2], n);
    half_pair(a, b, n) + (quant_1p(rest, n) << (2 * n))
}
/// `quant_4p_4N1`
fn quant_4p1(p: [i16; 4], n: u32) -> i32 {
    let (a, b, rest) = pair_up(p[0], p[1], p[2], n);
    half_pair(a, b, n) + (quant_2p(rest, p[3], n) << (2 * n))
}
/// Positions of the lower half, then those of the upper one, both in order;
/// what is behind them in either array has no meaning.
fn halves<const N: usize>(p: [i16; N], n: u32) -> (usize, [i16; N], [i16; N]) {
    let half = 1i16 << (n - 1);
    let (mut a, mut b) = ([0i16; N], [0i16; N]);
    let mut i = 0;
    for (k, p) in p.into_iter().enumerate() {
        a[i.min(k)] = p;
        b[k - i.min(k)] = p;
        i += (p & half == 0) as usize;
    }
    (i, a, b)
}
fn quant_4p(p: [i16; 4], n: u32) -> i32 {
    let m = n - 1;
    let (i, a, b) = halves(p, n);
    let l = match i {
        0 => (1 << (4 * n - 3)) + quant_4p1(b, m),
        1 => (quant_1p(a[0], m) << (3 * m + 1)) + quant_3p([b[0], b[1], b[2]], m),
        2 => (quant_2p(a[0], a[1], m) << (2 * m + 1)) + quant_2p(b[0], b[1], m),
        3 => (quant_3p([a[0], a[1], a[2]], m) << n) + quant_1p(b[0], m),
        _ => quant_4p1(a, m),
    };
    l + ((i as i32 & 3) << (4 * n - 2))
}
fn quant_5p(p: [i16; 5], n: u32) -> i32 {
    let m = n - 1;
    let (i, a, b) = halves(p, n);
    let three = |p: &[i16; 5]| quant_3p([p[0], p[1], p[2]], m) << (2 * n + 1);
    let upper = 1 << (5 * n - 1);
    match i {
        0 => upper + three(&b) + quant_2p(b[3], b[4], n),
        1 => upper + three(&b) + quant_2p(b[3], a[0], n),
        2 => upper + three(&b) + quant_2p(a[0], a[1], n),
        3 => three(&a) + quant_2p(b[0], b[1], n),
        4 => three(&a) + quant_2p(a[3], b[0], n),
        _ => three(&a) + quant_2p(a[3], a[4], n),
    }
}
/// `quant_6p_6N_2`
fn quant_6p(p: [i16; PER_TRACK], n: u32) -> i32 {
    let m = n - 1;
    let (i, a, b) = halves(p, n);
    let five = |p: &[i16; 6]| quant_5p([p[0], p[1], p[2], p[3], p[4]], m) << n;
    let four = |p: &[i16; 6]| quant_4p([p[0], p[1], p[2], p[3]], m) << (2 * m + 1);
    let upper = 1 << (6 * n - 5);
    let (kind, l) = match i {
        0 => (0, upper + five(&b) + quant_1p(b[5], m)),
        1 => (1, upper + five(&b) + quant_1p(a[0], m)),
        2 => (2, upper + four(&b) + quant_2p(a[0], a[1], m)),
        3 => (3, (quant_3p([a[0], a[1], a[2]], m) << (3 * m + 1)) + quant_3p([b[0], b[1], b[2]], m)),
        4 => (2, four(&a) + quant_2p(b[0], b[1], m)),
        5 => (1, five(&a) + quant_1p(b[0], m)),
        _ => (0, five(&a) + quant_1p(a[5], m)),
    };
    l + (kind << (6 * n - 4))
}
