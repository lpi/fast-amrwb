//! Kernels of the algebraic codebook search. Every default method is the scalar
//! reference; `Neon` overrides them with the same results
//! (lab/src/bin/fuzz_kernels.rs).

use super::code::{filtered, indices, Signed};
use super::ops::*;
use super::pulses::{Begun, Quiet, Room, PULSES_MAX};
use crate::dec::kernels::{Kernels as Common, L_SUBFR, M};
use crate::simd::Scalar;

/// Pulse positions per track of the 4-track codebook.
pub const NB_POS: usize = 16;
pub const NB_MAX: i16 = 8;
/// The same for the 2-track codebook.
pub const NB_POS_2T: usize = 32;
/// Impulse response behind a subframe of zeros.
pub type Padded = [i16; 2 * L_SUBFR];
pub type Cross = [[i16; NB_POS * NB_POS]; 4];
pub type Diag = [[i16; NB_POS]; 4];
/// One value per position, by tracks.
pub type Tracks<T> = [[T; NB_POS]; 4];
/// Positions 0..16 per track, by rank.
pub type Order = [[u8; NB_MAX as usize]; 4];
/// Correlations of h with itself, exact: r(p, q) = 4 * sum of h[n - p] * h[n - q].
/// The rows go from p = 63 down, four at a time.
pub struct Table(pub [[Tracks<i32>; 4]; NB_POS]);
impl Table {
    pub const EMPTY: Self = Self([[[[0; NB_POS]; 4]; 4]; NB_POS]);
    /// r(p, q) over all q.
    #[inline(always)]
    pub fn row(&self, p: usize) -> &Tracks<i32> {
        &self.0.as_flattened()[L_SUBFR - 1 - (p & (L_SUBFR - 1))]
    }
    #[inline(always)]
    pub fn at(&self, p: usize, q: usize) -> i32 {
        self.row(p)[q & 3][q >> 2 & (NB_POS - 1)]
    }
}
/// Large tables of `search_4t`; what they hold before it has no effect.
pub struct Scratch {
    pub table: Table,
    /// Only the rows of the first pulses to try are made and read.
    pub cross: Cross,
    pub room: Room,
    pub resp: Signed,
}
impl Scratch {
    pub const EMPTY: Self = Self { table: Table::EMPTY, cross: [[0; NB_POS * NB_POS]; 4], room: Room::EMPTY, resp: Signed::EMPTY };
}
/// The energy of h from which on `Table` is not used. Below it no entry reaches
/// 2^28, and no sample of h 2^13.
pub const QUIET_H: i64 = 1 << 26;
/// The best pulse pair so far: position of both, correlation, energy.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Pair {
    pub ix: usize,
    pub iy: usize,
    pub ps: i16,
    pub alp: i16,
}
/// What the pulse-pair search reads.
pub struct PairSearch<'a> {
    /// Positions of the first pulse with a `mark` below this are tried.
    pub thres: i16,
    pub mark: &'a [i16; NB_POS],
    pub track_x: usize,
    pub track_y: usize,
    pub dn_x: &'a [i16; NB_POS],
    pub dn_y: &'a [i16; NB_POS],
    pub cor_x: &'a [i16; NB_POS],
    pub cor_y: &'a [i16; NB_POS],
    pub cross: &'a [i16; NB_POS * NB_POS],
}

pub trait Codebook: Common {
    /// Correlation of the target x with h, scaled for the pulse search.
    #[inline(always)]
    fn cor_h_x(self, h: &[i16; L_SUBFR], x: &[i16; L_SUBFR], dn: &mut [i16; L_SUBFR]) {
        let mut y = [0i32; L_SUBFR];
        let mut max = [0i32; 4];
        for i in 0..L_SUBFR {
            y[i] = x[i..].iter().zip(h).fold(1, |l, (&x, &h)| l_mac(l, x, h));
            max[i & 3] = max[i & 3].max(y[i].saturating_abs());
        }
        let tot = max.iter().fold(1, |t, &m| l_add(l_add(t, m >> 2), m >> 3));
        let j = norm32(tot) - 4;
        for (d, &y) in dn.iter_mut().zip(&y) {
            *d = round(shl32(y, j));
        }
    }
    /// 1/A(z) from rest, in place, Q14 input; the sums wrap.
    #[inline(always)]
    fn impulse(self, a: &[i16; M + 1], x: &mut [i16; L_SUBFR]) {
        for n in 0..L_SUBFR {
            let mut l = (x[n] as i32) << 14;
            for k in 1..=M.min(n) {
                l = l.wrapping_sub(a[k] as i32 * x[n - k] as i32);
            }
            x[n] = round(shl32(l, 4));
        }
    }
    /// The signs of a * cn + b * dn (which may wrap), the size of that sum / 128,
    /// and `dn` with the signs taken out.
    #[inline(always)]
    fn signs(self, a: i16, cn: &[i16; L_SUBFR], b: i16, dn: &mut [i16; L_SUBFR]) -> ([i16; L_SUBFR], [i16; L_SUBFR]) {
        let (mut sign, mut size) = ([32767; L_SUBFR], [0; L_SUBFR]);
        for i in 0..L_SUBFR {
            let s = (a as i32 * cn[i] as i32).wrapping_add(b as i32 * dn[i] as i32);
            size[i] = sat16(s >> 7);
            if size[i] < 0 {
                sign[i] = -32768;
                dn[i] = negate(dn[i]);
                size[i] = negate(size[i]);
            }
        }
        (sign, size)
    }
    /// All correlations of h, whose energy is below `QUIET_H`.
    #[inline(always)]
    fn table(self, h: &[i16; L_SUBFR], r: &mut Table) {
        // r(p - 1, q - 1) is one product more than r(p, q)
        let mut l: Tracks<i32> = [[0; NB_POS]; 4];
        for (n, r) in r.0.as_flattened_mut().iter_mut().enumerate() {
            for q in 0..L_SUBFR {
                let next = if q + 1 < L_SUBFR { l[(q + 1) & 3][(q + 1) >> 2] } else { 0 };
                l[q & 3][q >> 2] = next + 4 * h[n] as i32 * h[L_SUBFR - 1 - q] as i32;
            }
            *r = l;
        }
    }
    /// That, and r(p, p) / 2^17, rounded, by tracks.
    #[inline(always)]
    fn table_diag(self, h: &[i16; L_SUBFR], r: &mut Table, diag: &mut Diag) {
        self.table(h, r);
        for (t, d) in diag.iter_mut().enumerate() {
            for (i, d) in d.iter_mut().enumerate() {
                let p = 4 * i + t;
                *d = ((r.at(p, p) + 0x1_0000) >> 17) as i16;
            }
        }
    }
    /// x by tracks.
    #[inline(always)]
    fn by_track(self, x: &[i16; L_SUBFR]) -> Tracks<i16> {
        core::array::from_fn(|t| core::array::from_fn(|i| x[4 * i + t]))
    }
    /// `cross_corr` for the rows in `order`, from the table.
    #[inline(always)]
    fn cross_rows(self, r: &Table, sign: &Tracks<i16>, order: &Order, cross: &mut Cross) {
        for (t, cross) in cross.iter_mut().enumerate() {
            let u = (t + 1) & 3;
            for i in order[t].map(|i| i as usize) {
                for (j, c) in cross[NB_POS * i..][..NB_POS].iter_mut().enumerate() {
                    let s = if sign[t][i] < 0 { !sign[u][j] } else { sign[u][j] };
                    *c = mult(((r.row(4 * i + t)[u][j] + 0x1_0000) >> 17) as i16, s);
                }
            }
        }
    }
    /// sum += the rows x and y, each with the sign of `sx` and `sy`; wraps.
    #[inline(always)]
    fn add_rows(self, sum: &mut Tracks<i32>, x: &Tracks<i32>, sx: i16, y: &Tracks<i32>, sy: i16) {
        for (sum, (x, y)) in sum.iter_mut().zip(x.iter().zip(y)) {
            for (sum, (&x, &y)) in sum.iter_mut().zip(x.iter().zip(y)) {
                *sum = sum.wrapping_add(if sx < 0 { -x } else { x }).wrapping_add(if sy < 0 { -y } else { y });
            }
        }
    }
    /// What `cor_h_vec` gives for a track, from four times the exact sums and
    /// 0x8000, if that fits 32 bits.
    #[inline(always)]
    fn round_cor(self, sum: &[i32; NB_POS], sign: &[i16; NB_POS], diag: &[i16; NB_POS]) -> [i16; NB_POS] {
        core::array::from_fn(|i| add(mult(hi(sum[i]), sign[i]), diag[i]))
    }
    /// The positions of the eight largest of each track, largest first, the
    /// earlier of two equal ones ahead. No value is negative.
    #[inline(always)]
    fn best8(self, x: &[i16; L_SUBFR]) -> Order {
        core::array::from_fn(|t| {
            let mut x: [i16; NB_POS] = core::array::from_fn(|i| x[4 * i + t]);
            core::array::from_fn(|_| {
                let i = (1..NB_POS).fold(0, |a, i| if x[i] > x[a] { i } else { a });
                x[i] = -1;
                i as u8
            })
        })
    }
    /// Correlations of h between the tracks t and t + 1, with the signs in.
    #[inline(always)]
    fn cross_corr(self, h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], r: &mut Cross) {
        for k in 0..NB_POS {
            // lags 4k + 1 and 4k + 3; from the end of the subframe backwards
            let (mut c1, mut c3) = (0x8000i32, 0x8000i32);
            let o = 4 * k;
            let end = 255 - 16 * k;
            for m in 0..NB_POS - k {
                let n = 4 * m;
                let d = 17 * m;
                for (t, p) in [(2, 0), (1, 1), (0, 2)] {
                    c1 = l_mac(c1, h[n + p], h[n + p + 1 + o]);
                    r[t][end - d] = hi(c1);
                }
                let q = 255 - k;
                c3 = l_mac(c3, h[n], h[n + 3 + o]);
                r[3][q - d] = hi(c3);
                if m + 1 < NB_POS - k {
                    c1 = l_mac(c1, h[n + 3], h[n + 4 + o]);
                    r[3][end - 16 - d] = hi(c1);
                    for (t, p) in [(2, 1), (1, 2), (0, 3)] {
                        c3 = l_mac(c3, h[n + p], h[n + p + 3 + o]);
                        r[t][q - 1 - d] = hi(c3);
                    }
                }
            }
        }
        for (t, r) in r.iter_mut().enumerate() {
            for (i, r) in r.chunks_exact_mut(NB_POS).enumerate() {
                let neg = sign[4 * i + t] < 0;
                for (j, r) in r.iter_mut().enumerate() {
                    let s = sign[4 * j + (t + 1) % 4];
                    *r = mult(*r, if neg { !s } else { s });
                }
            }
        }
    }
    /// Correlation of h with the pulses so far at every position of the tracks
    /// `tx` and `ty`, with the signs and the pulse's own energy in.
    #[allow(clippy::too_many_arguments)]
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
        for (t, cor) in [(tx, cor_x), (ty, cor_y)] {
            for (i, c) in cor.iter_mut().enumerate() {
                let p = 4 * i + t;
                let s: i64 = vec[p..].iter().zip(&h[L_SUBFR..]).map(|(&v, &h)| (v as i32 * h as i32) as i64).sum();
                let r = ((s * 4 + 0x8000) >> 16).clamp(-32768, 32767) as i16;
                *c = add(mult(r, sign[p]), diag[t][i]);
            }
        }
    }
    /// `search_ixiy`: the pair that maximises ps^2 / alp after `b`.
    #[inline(always)]
    fn search_pair(self, s: &PairSearch, b: &Pair) -> Pair {
        search_pair(s, b)
    }
    /// The same where no sum can saturate: no `cor` is above 24000 in size, no
    /// `cross` above 4000 and `b.alp` not above 16000.
    #[inline(always)]
    fn search_quiet(self, s: &PairSearch, b: &Pair) -> Pair {
        search_pair(s, b)
    }
    /// The pulses of the best iteration of a quiet subframe; `None`: the caller
    /// searches pair by pair.
    #[inline(always)]
    fn pulses(self, _: &Quiet, _: &mut Room, _: &mut Cross) -> Option<[usize; PULSES_MAX]> {
        None
    }
    /// After a `pulses` that gave none: how far the iteration `it` was.
    #[inline(always)]
    fn begun(self, _: &Room, _: usize) -> Option<Begun> {
        None
    }
    /// The pulses of a single iteration that starts with four, as far as the
    /// subframe is quiet. `cross`: from `cross_rows`.
    #[inline(always)]
    fn single(self, _: &Quiet, _: &mut Room, _: &Cross) -> Option<Begun> {
        None
    }
    /// The indices of the tracks for 64, 72 or 88 bits. `pos`: an octet per pulse, the
    /// first one lowest: the position, and 16 if it is negative.
    #[inline(always)]
    fn indices(self, bits: u8, pos: &[u64; 4]) -> [i32; 4] {
        indices(bits, pos)
    }
    /// Half the energy of a pulse at 2i, then at 2i + 1.
    #[inline(always)]
    fn half_energies(self, h: &[i16; L_SUBFR]) -> [[i16; NB_POS_2T]; 2] {
        let mut r = [[0; NB_POS_2T]; 2];
        // an energy with a limit equals the C's saturated one: no term is negative
        let mut cor = 0x1_0000i64;
        for (n, h) in h.iter().enumerate() {
            cor += (*h as i32 * *h as i32) as i64 * 2;
            let p = L_SUBFR - 1 - n;
            r[p & 1][p >> 1] = hi(cor.min(MAX_32 as i64) as i32) >> 1;
        }
        r
    }
    /// The search of the 2-track codebook: positions of the best pair, the first
    /// one even. `diag` holds half the energy of a pulse at 2i, then at 2i + 1.
    #[inline(always)]
    fn search_two(self, dn: &[i16; L_SUBFR], h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], diag: &[[i16; NB_POS_2T]; 2]) -> (usize, usize) {
        let mut cross = [0i16; NB_POS_2T * NB_POS_2T];
        for j in 0..NB_POS_2T {
            let mut cor = 0x8000;
            let lag = 2 * j + 1;
            for m in 0..NB_POS_2T - j {
                cor = l_mac(cor, h[2 * m], h[2 * m + lag]);
                cross[NB_POS_2T * NB_POS_2T - 1 - NB_POS_2T * j - (NB_POS_2T + 1) * m] = hi(cor);
                if m + 1 < NB_POS_2T - j {
                    cor = l_mac(cor, h[2 * m + 1], h[2 * m + 1 + lag]);
                    cross[NB_POS_2T * NB_POS_2T - 2 - j - (NB_POS_2T + 1) * m] = hi(cor);
                }
            }
        }
        for (i, r) in cross.chunks_exact_mut(NB_POS_2T).enumerate() {
            let neg = sign[2 * i] < 0;
            for (j, r) in r.iter_mut().enumerate() {
                let s = sign[2 * j + 1];
                *r = mult(*r, if neg { !s } else { s });
            }
        }

        let (mut psk, mut alpk) = (-1i16, 1i16);
        let (mut ix, mut iy) = (0, 1);
        for (i, r) in cross.chunks_exact(NB_POS_2T).enumerate() {
            let ps1 = dn[2 * i];
            let alp1 = diag[0][i];
            for (j, &r) in r.iter().enumerate() {
                let ps2 = add(ps1, dn[2 * j + 1]);
                let alp2 = add(alp1, add(diag[1][j], r));
                let sq = mult(ps2, ps2);
                if alpk as i32 * sq as i32 > psk as i32 * alp2 as i32 {
                    psk = sq;
                    alpk = alp2;
                    (ix, iy) = (2 * i, 2 * j + 1);
                }
            }
        }
        (ix, iy)
    }
    /// vec += p0 + p1
    #[inline(always)]
    fn add2(self, vec: &mut [i16; L_SUBFR], p0: &[i16; L_SUBFR], p1: &[i16; L_SUBFR]) {
        for i in 0..L_SUBFR {
            vec[i] = add(vec[i], add(p0[i], p1[i]));
        }
    }
    /// An eighth of the pulses `ind` through the filter, two at a time as the search adds
    /// them.
    #[inline(always)]
    fn eighth(self, ind: &[usize], resp: &Signed, sign: &[i16; L_SUBFR], y: &mut [i16; L_SUBFR]) {
        *y = filtered(self, ind, resp, sign);
        for v in y.iter_mut() {
            *v = shr_round(*v as i32, 3) as i16;
        }
    }
}
impl Codebook for Scalar {}

pub fn search_pair(s: &PairSearch, b: &Pair) -> Pair {
    let alp0 = l_add(deposit_h(b.alp), 0x8000);
    let (mut sqk, mut alpk) = (-1i16, 1i16);
    let (mut ix, mut iy) = (0, 0);
    for (i, cross) in s.cross.chunks_exact(NB_POS).enumerate() {
        if s.mark[i] >= s.thres {
            continue;
        }
        let ps1 = add(b.ps, s.dn_x[i]);
        let alp1 = l_mac(alp0, s.cor_x[i], 4096);
        for j in 0..NB_POS {
            let ps2 = add(ps1, s.dn_y[j]);
            let alp2 = hi(l_mac(l_mac(alp1, s.cor_y[j], 4096), cross[j], 8192));
            let sq = mult(ps2, ps2);
            if alpk as i32 * sq as i32 > sqk as i32 * alp2 as i32 {
                sqk = sq;
                alpk = alp2;
                (ix, iy) = (i, j);
            }
        }
    }
    Pair { ix: 4 * ix + s.track_x, iy: 4 * iy + s.track_y, ps: add(b.ps, add(s.dn_x[ix], s.dn_y[iy])), alp: alpk }
}
