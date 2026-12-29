//! The encoder's inner loops. Every default method is the scalar reference;
//! `Neon` overrides them with the same results (lab/src/bin/fuzz_kernels.rs).

use super::codebook::Codebook;
use super::filter::{band_pass, deemph2, lp_decim2, HpWsp};
use super::front::Front;
use super::high::HighBand;
use super::lags::Lags;
use super::ops::*;
use super::target::Target;
pub use crate::dec::kernels::{Kernels as Common, EXC_PAST, L_SUBFR, L_SUBFR16K, M};
use crate::simd::Scalar;
use crate::tables::ENC_FIR_6K_7K;

/// 0.92^1 ..= 0.92^16 as `weight_a` makes them, each rounded from the one before.
pub static GAMMA_POWERS: [i16; M] = {
    let mut t = [30147; M];
    let mut i = 1;
    while i < M {
        t[i] = ((2 * t[i - 1] as i32 * 30147 + 0x8000) >> 16) as i16;
        i += 1;
    }
    t
};
/// Longest open-loop lag at 6.4 kHz.
pub const OL_MAX: usize = 115;
pub const OL_MIN: usize = 17;
/// The lags 115 down to 18.
pub const OL_LAGS: usize = OL_MAX - OL_MIN;

/// A subframe.
pub type Block = [i16; L_SUBFR];
/// 2 * sum(target * excitation) + 1 and sum(excitation^2) at four lags.
pub type Sums4 = ([i32; 4], [i64; 4]);

/// `start` + the sum of 2 * x[i] * y[i], saturated at every step as in the
/// reference; where no step does, `Kernels::corr` is the same and faster.
pub fn mac_all<'a>(start: i32, x: &[i16], y: impl IntoIterator<Item = &'a i16>) -> i32 {
    x.iter().zip(y).fold(start, |l, (&a, &b)| l_mac(l, a, b))
}
/// No partial sum of 2 * x[i] * y[i], from 0 or 1 on, leaves 32 bits if x and y
/// have these energies: by Cauchy-Schwarz it is at most 2 * sqrt(ex * ey).
#[inline(always)]
pub fn sums_fit(ex: i64, ey: i64) -> bool {
    ex.saturating_mul(ey) <= (FIT_MAX * FIT_MAX) as i64
}
pub const FIT_MAX: u64 = (1 << 30) - 1;

/// The filtered excitation f one lag further back, where the sample `next` enters.
#[inline(always)]
pub fn next_lag(f: &mut Block, h: &Block, next: i16) {
    for i in (0..L_SUBFR).rev() {
        f[i] = add(mult(next, h[i]), if i > 0 { f[i - 1] } else { 0 });
    }
}

/// Output n of 1/A(z), from the outputs before it in x and `mem`.
#[inline(always)]
pub fn syn_filt_at(n: usize, a: &[i16; M + 1], x: &[i16], mem: &[i16; M]) -> i16 {
    let mut l = l_mult(x[n], a[0] >> 1);
    for k in 1..=M {
        l = l_msu(l, a[k], if k <= n { x[n - k] } else { mem[M + n - k] });
    }
    round(shl32(l, 3))
}

pub trait Kernels: Common + Front + HighBand + Codebook + Lags + Target {
    /// Sum of x[i] * y[i].
    #[inline(always)]
    fn dot(self, x: &[i16], y: &[i16]) -> i64 {
        x.iter().zip(y).map(|(&a, &b)| (a as i32 * b as i32) as i64).sum()
    }
    /// Several of them at once, over a multiple of eight samples: x[i] with y[i].
    #[inline(always)]
    fn dots<const N: usize>(self, x: [&[i16]; N], y: [&[i16]; N]) -> [i64; N] {
        core::array::from_fn(|i| self.dot(x[i], y[i]))
    }
    /// `mac_all`; `start` is 0 or 1.
    #[inline(always)]
    fn corr(self, start: i32, x: &[i16], y: &[i16]) -> i32 {
        if sums_fit(self.energy(x), self.energy(y)) {
            (self.dot(x, y) * 2) as i32 + start
        } else {
            mac_all(start, x, y)
        }
    }
    /// Largest |x[i]|, of eight samples or more.
    #[inline(always)]
    fn largest(self, x: &[i16]) -> u16 {
        x.iter().fold(0, |m: u16, v| m.max(v.unsigned_abs()))
    }
    /// `energy` of `scale`.
    #[inline(always)]
    fn energy_scaled16(self, x: &Block, exp: i16) -> i64 {
        let mut x = *x;
        self.scale(&mut x, exp);
        self.energy(&x)
    }
    /// y = x * h, truncated to the subframe.
    #[inline(always)]
    fn convolve(self, x: &[i16; L_SUBFR], h: &[i16; L_SUBFR], y: &mut [i16; L_SUBFR]) {
        for n in 0..L_SUBFR {
            y[n] = round(mac_all(0, &x[..=n], h[..=n].iter().rev()));
        }
    }
    /// `convolve` for two signals and the same h.
    #[inline(always)]
    fn convolve2(self, x: &[&[i16; L_SUBFR]; 2], h: &[i16; L_SUBFR], y: &mut [[i16; L_SUBFR]; 2]) {
        for (x, y) in x.iter().zip(y) {
            self.convolve(x, h, y);
        }
    }
    /// A(z): y[i] from x[i..=i + 16], i.e. 16 samples of history in front of x.
    #[inline(always)]
    fn residu(self, a: &[i16; M + 1], x: &[i16], y: &mut [i16]) {
        for (y, x) in y.iter_mut().zip(x.windows(M + 1)) {
            let l = x.iter().rev().zip(a).fold(0, |l, (&x, &a)| l_mac(l, x, a));
            *y = round(shl32(l, 4));
        }
    }
    /// `responses`, and in `res` the residual of the speech, 16 samples of history in front.
    #[inline(always)]
    fn start(
        self,
        a: &[[i16; M + 1]; 4],
        aq: &[[i16; M + 1]; 4],
        speech: &[i16; M + 4 * L_SUBFR],
        h: &mut [[i16; L_SUBFR]; 4],
        res: &mut [[i16; L_SUBFR]; 4],
    ) -> [[i16; M + 1]; 4] {
        for (i, (a, res)) in aq.iter().zip(res).enumerate() {
            self.residu(a, &speech[L_SUBFR * i..][..M + L_SUBFR], res);
        }
        self.responses(a, aq, h)
    }
    /// The weighted error: `residu`, then `deemph2` over it.
    #[inline(always)]
    fn weigh(self, a: &[i16; M + 1], x: &[i16; M + L_SUBFR], y: &mut [i16; L_SUBFR], mem: &mut i16) {
        self.residu(a, x, y);
        deemph2(y, mem);
    }
    /// The target `xn` of a subframe: `res` through 1/A(z) from `mem` on, weighted; and its
    /// first half back in the residual domain, `cn`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn targets(
        self,
        ap: &[i16; M + 1],
        aq: &[i16; M + 1],
        res: &[i16; L_SUBFR],
        mem: &[i16; M],
        mem_w0: &mut i16,
        xn: &mut [i16; L_SUBFR],
        cn: &mut [i16; L_SUBFR],
    ) {
        let mut err = [0i16; M + L_SUBFR];
        let (before, e) = err.split_at_mut(M);
        before.copy_from_slice(mem);
        e.copy_from_slice(res);
        self.syn_filt(aq, e, mem);
        self.weigh(ap, &err, xn, mem_w0);

        let mut x = [0i16; M + L_SUBFR / 2];
        x[M..].copy_from_slice(&xn[..L_SUBFR / 2]);
        self.preemph2(super::at_mut(&mut x, M), super::TILT_FAC);
        self.syn_filt(ap, &mut x[M..], &[0; M]);
        self.residu(aq, &x, &mut cn[..L_SUBFR / 2]);
        cn[L_SUBFR / 2..].copy_from_slice(&res[L_SUBFR / 2..]);
    }
    /// 1/A(z) in place, `mem` = the 16 outputs before.
    #[inline(always)]
    fn syn_filt(self, a: &[i16; M + 1], x: &mut [i16], mem: &[i16; M]) {
        for n in 0..x.len() {
            x[n] = syn_filt_at(n, a, x, mem);
        }
    }
    /// `syn_filt` on two signals that have nothing to do with each other, x[1] no
    /// shorter than x[0].
    #[inline(always)]
    fn syn_filt2(self, a: [&[i16; M + 1]; 2], x: [&mut [i16]; 2], mem: [&[i16; M]; 2]) {
        let [x0, x1] = x;
        self.syn_filt(a[0], x0, mem[0]);
        self.syn_filt(a[1], x1, mem[1]);
    }
    /// x * 2^exp, rounded and saturated.
    #[inline(always)]
    fn scale(self, x: &mut [i16], exp: i16) {
        for v in x {
            *v = if exp > 0 {
                shl16(*v, exp)
            } else {
                // a shift of 17 or more leaves nothing
                ((((*v as i32) << 16) >> (-exp.max(-31)) as u32).wrapping_add(0x8000) >> 16) as i16
            };
        }
    }
    /// x[i] = 2 * (x[i] - mu * x[i - 1]), from rest.
    #[inline(always)]
    fn preemph2(self, x: &mut [i16; L_SUBFR / 2], mu: i16) {
        for i in (0..x.len()).rev() {
            let p = if i > 0 { x[i - 1] } else { 0 };
            x[i] = round(shl32(l_msu(deposit_h(x[i]), p, mu), 1));
        }
    }
    /// x - gain * y
    #[inline(always)]
    fn updt_tar(self, x: &[i16; L_SUBFR], y: &[i16; L_SUBFR], gain: i16) -> [i16; L_SUBFR] {
        core::array::from_fn(|i| hi(shl32(l_msu((x[i] as i32) << 15, y[i], gain), 1)))
    }
    /// `updt_tar` for two signals and their gains, which are not negative, and the energies of the results.
    #[inline(always)]
    fn updt_tar2(self, x: &Block, y: [&Block; 2], gain: [i16; 2]) -> ([Block; 2], [i64; 2]) {
        let r = [self.updt_tar(x, y[0], gain[0]), self.updt_tar(x, y[1], gain[1])];
        let e = self.dots([&r[0], &r[1]], [&r[0], &r[1]]);
        (r, e)
    }
    /// 6-7 kHz band pass, history of 30 samples in front of x.
    #[inline(always)]
    fn band_pass_enc(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        for (o, x) in out.iter_mut().zip(x.windows(31)) {
            let l = x.iter().zip(&ENC_FIR_6K_7K).fold(0x4000i32, |l, (&x, &c)| l.wrapping_add(x as i32 * c as i32));
            *o = (l >> 15) as i16;
        }
    }
    /// Energy behind the 6-7 kHz band pass, `half`: of its output divided by two.
    #[inline(always)]
    fn band_energy(self, x: &[i16; L_SUBFR16K], mem: &mut [i16; 30], half: bool) -> i64 {
        let mut y = *x;
        band_pass(self, &mut y, mem);
        if half {
            self.scale(&mut y, -1);
        }
        self.energy(&y)
    }
    /// A(z / 0.92) of the weighted speech: a[i] * 0.92^i.
    #[inline(always)]
    fn weight_wsp(self, a: &[i16; M + 1]) -> [i16; M + 1] {
        let mut r = *a;
        for (r, &g) in r[1..].iter_mut().zip(&GAMMA_POWERS) {
            *r = round(l_mult(*r, g));
        }
        r
    }
    /// A(z / 0.92) per subframe over the speech, 16 samples of history in front.
    #[inline(always)]
    fn weigh_speech(self, a: &[[i16; M + 1]; 4], x: &[i16; M + 4 * L_SUBFR], y: &mut [i16; 4 * L_SUBFR]) {
        for (i, (a, y)) in a.iter().zip(y.chunks_exact_mut(L_SUBFR)).enumerate() {
            self.residu(&self.weight_wsp(a), &x[L_SUBFR * i..][..M + L_SUBFR], y);
        }
    }
    /// `deemph2` over the weighted speech of a frame.
    #[inline(always)]
    fn deemph_wsp(self, x: &mut [i16; 4 * L_SUBFR], mem: &mut i16) {
        deemph2(x, mem)
    }
    /// That, the largest of its samples, and `lp_decim2`: 128 samples, and what follows them
    /// in `x` means nothing.
    #[inline(always)]
    fn weighted_half(self, x: &mut [i16; 4 * L_SUBFR], mem: &mut i16, past: &mut [i16; 3]) -> i16 {
        self.deemph_wsp(x, mem);
        let max = x.iter().fold(0, |m: i16, v| m.max(v.saturating_abs()));
        lp_decim2(x, past);
        max
    }
    /// Correlations of w[115..] (64 or 128 samples) at the lags 115 down to 18:
    /// r[j] with w[j..].
    #[inline(always)]
    fn ol_corr(self, w: &[i16], r: &mut [i32; OL_LAGS]) {
        let n = w.len() - OL_MAX;
        for (j, r) in r.iter_mut().enumerate() {
            *r = sat32(self.dot(&w[OL_MAX..], &w[j..j + n]) * 2);
        }
    }
    /// The same if no sample is larger than 4095.
    #[inline(always)]
    fn ol_corr_quiet(self, w: &[i16], r: &mut [i32; OL_LAGS]) {
        self.ol_corr(w, r)
    }
    /// That and the high pass of w[115..].
    #[inline(always)]
    fn ol_quiet(self, w: &[i16], r: &mut [i32; OL_LAGS], hp: &mut HpWsp, out: &mut [i16]) {
        self.ol_corr_quiet(w, r);
        hp.run(&w[OL_MAX..], out);
    }
    /// Index of the largest r[j] * w1[j] (* w2[j]), the last one on a tie. All r[j]
    /// are even, the weights positive numbers of 16 bits times 2^15.
    #[inline(always)]
    fn ol_best(self, r: &[i32; OL_LAGS], w1: &[i32; OL_LAGS], w2: Option<&[i32; OL_LAGS]>) -> usize {
        let weigh = |l: i32, w: i32| {
            let (h, lo) = split(l);
            mul_32by16(h, lo, (w >> 15) as i16)
        };
        let mut best = (i32::MIN, 0);
        for (j, (&l, &w)) in r.iter().zip(w1).enumerate() {
            let mut l = weigh(l, w);
            if let Some(w2) = w2 {
                l = weigh(l, w2[j]);
            }
            if l >= best.0 {
                best = (l, j);
            }
        }
        best.1
    }
    /// Four lags of the normalised correlation: with `SUMS` 2 * sum(xn * f) + 1,
    /// wrapping, and the sum of f^2 at each. f is the filtered excitation at the
    /// first lag, `to` becomes that of the lag after the four, `next` holds the
    /// excitation samples that enter. No sample of xn is -32768.
    #[inline(always)]
    fn norm_corr_4<const SUMS: bool>(self, f: &Block, to: &mut Block, xn: &Block, h: &Block, next: &[i16; 4], s: &mut Sums4) {
        *to = *f;
        for (j, &next) in next.iter().enumerate() {
            if SUMS {
                s.0[j] = (self.dot(xn, to) * 2) as i32 + 1;
                s.1[j] = self.energy(&to[..]);
            }
            next_lag(to, h, next);
        }
    }
    /// Puts what `convolve_exc` and `cor_h` want of an impulse response in place: well before
    /// they run, as octets just written cannot be read at another offset for a while.
    #[inline(always)]
    fn response(self, _r: &mut Response) {}
    /// `Codebook::cor_h_x`
    #[inline(always)]
    fn cor_h(self, h: &Response, x: &Block, dn: &mut Block) {
        self.cor_h_x(&h.h, x, dn)
    }
    /// `convolve` for the closed-loop search.
    #[inline(always)]
    fn convolve_exc(self, x: &Block, h: &Response, y: &mut Block) {
        self.convolve(x, &h.h, y)
    }
    /// The same for two signals.
    #[inline(always)]
    fn convolve_exc2(self, x: &[&Block; 2], h: &Response, y: &mut [Block; 2]) {
        self.convolve2(x, &h.h, y)
    }
    /// `pred_lt4` for the adaptive codebook.
    #[inline(always)]
    fn pred_exc(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
        self.pred_lt4(exc, src, phase)
    }
    /// l / sqrt(2 * yy + 1) with the exponent `scale` (-16..=0) of the target.
    /// The energies are below 2^30.
    #[inline(always)]
    fn normalised_corr<const N: usize>(self, s: &[Sums4; N], scale: i32) -> [[i16; 4]; N] {
        s.map(|s| {
            core::array::from_fn(|j| {
                let l = s.0[j];
                let e = norm32(l);
                let corr = hi(l << e);
                let exp_corr = 30 - e as i32;
                let l = sat32(s.1[j] * 2 + 1);
                let e = norm32(l);
                let (l, exp_norm) = isqrt_norm(l << e, 30 - e);
                let l = l_mult(corr, hi(l));
                let e = exp_corr + exp_norm as i32 + scale;
                round(if e < 0 { l.wrapping_shr(-e as u32) } else { shl32(l, e as i16) })
            })
        })
    }
    /// `normalised_corr` of 16 lags, and where the largest one is, the last one on a tie.
    #[inline(always)]
    fn best_lag(self, s: &[Sums4; 4], scale: i32) -> ([i16; 16], usize) {
        let r = *self.normalised_corr(s, scale).as_flattened().first_chunk().unwrap();
        (r, self.last_max(&r))
    }
    /// How many of the pitch gains (the first of each pair) are below `gain`.
    #[inline(always)]
    fn pitch_gains_below(self, pairs: &[i16], gain: i16) -> usize {
        pairs.iter().step_by(2).filter(|&&p| gain > p).count()
    }
    /// The pair of gains (pitch, code) with the least error: the sum of c[i],
    /// as hi:lo, times pitch^2, pitch, code^2, code and pitch * code. The first
    /// one on a tie. A multiple of eight pairs, none with a -32768.
    #[inline(always)]
    fn gain_search(self, pairs: &[i16], c: &[(i16, i16); 5], gcode0: i16) -> usize {
        let mut best = (MAX_32, 0);
        for (i, t) in pairs.chunks_exact(2).enumerate() {
            let e = gain_error(t[0], t[1], c, gcode0);
            if e < best.0 {
                best = (e, i);
            }
        }
        best.1
    }
    /// `gain_search` among `size` pairs of `t` from `first` on, 48 or 64 of them.
    /// c[i] is hi * 4096 + lo and at most 2^25 in size, `gcode0` not negative.
    #[inline(always)]
    fn gain_search_in(self, t: &GainTable, first: usize, size: usize, c: &[i32; 5], gcode0: i16) -> usize {
        self.gain_search(&t.pairs[2 * first..2 * (first + size)], &gain_factors(c), gcode0)
    }
    /// `gain_search_in` with the factors from `gain_common`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn gain_index(self, t: &GainTable, first: usize, size: usize, sums: &[i32; 3], g: &[i16; 4], q: i16, gcode0: i16) -> usize {
        self.gain_search_in(t, first, size, &gain_common(sums, g, q), gcode0)
    }
}

/// The error of `gain_search` for one pair.
#[inline(always)]
pub fn gain_error(pitch: i16, code: i16, c: &[(i16, i16); 5], gcode0: i16) -> i32 {
    let c = c.map(|(h, l)| (h as i32, l as i32));
    let q15 = |a: i32, b: i32| ((a * b + 0x4000) >> 15) as i16 as i32;
    // the sums wrap as in the C
    let two = |a: i32, b: i32| (a * b).wrapping_shl(1);
    let gp = pitch as i32;
    let gc = q15(code as i32, gcode0 as i32);
    let gp2 = q15(gp, gp);
    let gpc = q15(gc, gp);
    let (h, l) = split(two(gc, gc));
    let (gc2, gc2_lo) = (h as i32, l as i32);
    let l = two(c[2].0, gc2_lo) >> 3;
    let l = l
        .wrapping_add(two(c[0].1, gp2))
        .wrapping_add(two(c[1].1, gp))
        .wrapping_add(two(c[2].1, gc2))
        .wrapping_add(two(c[3].1, gc))
        .wrapping_add(two(c[4].1, gpc));
    (l >> 12)
        .wrapping_add(two(c[0].0, gp2))
        .wrapping_add(two(c[1].0, gp))
        .wrapping_add(two(c[2].0, gc2))
        .wrapping_add(two(c[3].0, gc))
        .wrapping_add(two(c[4].0, gpc))
}

/// The factors of `gain_search_in` as `gain_search` takes them.
#[inline(always)]
pub fn gain_factors(c: &[i32; 5]) -> [(i16, i16); 5] {
    c.map(|c| ((c >> 12) as i16, (c & 0xfff) as i16))
}

/// The factors of the errors of `quant_gain` on a common exponent, from 2 * sum + 1 for y2 * y2,
/// xn * y2 and y1 * y2, and the normalised y1 * y1 and xn * y1. `q`: the scaling of the target and
/// the exponent of the predicted gain.
#[inline(always)]
pub fn gain_common(sums: &[i32; 3], g: &[i16; 4], q: i16) -> [i32; 5] {
    let [(c2, e2), (c3, e3), (c4, e4)] = sums.map(normalised);
    let coeff = [g[0], negate(g[2]), hi(c2), hi(c3.saturating_neg()), hi(c4)];
    let max = [g[1] - 13, g[3] - 13, e2 - 3 + 2 * q, e3 - 8 + q, e4 - 7 + q];
    let e_max = max.iter().fold(i16::MIN, |a, &b| a.max(b));
    core::array::from_fn(|i| (deposit_h(coeff[i]) >> (e_max - max[i] + 2).min(31)) >> 4)
}

impl Kernels for Scalar {}

/// An impulse response, and what `Kernels::response` adds.
pub struct Response {
    pub h: Block,
    /// h backwards in octets, h = 256 * hi + lo, and 0 after it.
    pub hi: [i8; 80],
    pub lo: [i8; 80],
    /// The sum of |h|; `i64::MAX` if there are no octets.
    pub sum: i64,
}
impl Response {
    #[inline(always)]
    pub fn new<K: Kernels>(k: K, h: &Block) -> Self {
        let mut r = Self { h: *h, hi: [0; 80], lo: [0; 80], sum: i64::MAX };
        k.response(&mut r);
        // field by field: small enough for x86_64 not to call `memcpy`
        Self { h: r.h, hi: r.hi, lo: r.lo, sum: r.sum }
    }
}

/// A gain table, and what `Kernels::gain_search_in` needs of it.
pub struct GainTable {
    /// (pitch, code), neither of them negative.
    pub pairs: [i16; 256],
    pub pitch: [i16; 128],
    pub code: [i16; 128],
    pub pitch_f: [f32; 128],
    /// The rounded squares.
    pub pitch2_f: [f32; 128],
    /// What the predictor keeps of the code gain.
    pub energy: [i16; 128],
}
impl GainTable {
    /// No pitch gain is above this.
    pub const PITCH_MAX: i16 = 21234;

    pub const fn new(p: &[i16]) -> Self {
        let mut t = GainTable { pairs: [0; 256], pitch: [0; 128], code: [0; 128], pitch_f: [0.0; 128], pitch2_f: [0.0; 128], energy: [0; 128] };
        let mut i = 0;
        while i < p.len() / 2 {
            let (gp, gc) = (p[2 * i], p[2 * i + 1]);
            assert!(gp >= 0 && gp <= Self::PITCH_MAX && gc >= 0);
            (t.pairs[2 * i], t.pairs[2 * i + 1]) = (gp, gc);
            (t.pitch[i], t.code[i]) = (gp, gc);
            t.pitch_f[i] = gp as f32;
            t.pitch2_f[i] = ((gp as i32 * gp as i32 + 0x4000) >> 15) as f32;
            let (e, frac) = log2(gc as i32);
            t.energy[i] = (mul_32by16(e - 11, frac, 24660) >> 3) as i16;
            i += 1;
        }
        t
    }
}
