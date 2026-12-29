//! Pitch analysis: open loop on the weighted speech, closed loop on the
//! target, gain and gain clipping.

use super::filter::HpWsp;
use super::kernels::*;
use super::lags::Near;
use super::ops::*;
use crate::tables::CORRWEIGHT;

pub const PIT_MIN: i16 = 34;
pub const PIT_FR2: i16 = 128;
pub const PIT_FR1_9B: i16 = 160;
pub const PIT_FR1_8B: i16 = 92;
pub const PIT_MAX: i16 = 231;
/// Past excitation in front of a subframe.
pub use crate::dec::kernels::EXC_PAST;

/// State of the open-loop search.
#[derive(Clone, Copy)]
pub struct OpenLoop {
    old_t0_med: i16,
    pub gain: i16,
    ada_w: i16,
    wght: bool,
    old_lag: [i16; 5],
    hp: HpWsp,
    old_hp_wsp: [i16; OL_MAX + 128],
}
impl OpenLoop {
    pub const INIT: Self = Self { old_t0_med: 40, gain: 0, ada_w: 0, wght: false, old_lag: [40; 5], hp: HpWsp::INIT, old_hp_wsp: [0; OL_MAX + 128] };

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub fn scale<K: Kernels>(&mut self, k: K, exp: i16) {
        k.scale(&mut self.old_hp_wsp[..OL_MAX], exp);
        self.hp.scale(exp);
    }

    /// `Pitch_med_ol` with the median tracking around it. `w` holds 115 past
    /// samples and the 64 or 128 of this search. Returns the lag at 6.4 kHz.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub fn search<K: Kernels>(&mut self, k: K, w: &[i16]) -> i16 {
        let n = (w.len() - OL_MAX).min(128);
        let mut r = [0i32; OL_LAGS];
        let peak = k.largest(w);
        if peak <= OL_QUIET && (n == 64 || peak <= OL_FIT || sums_fit(k.energy(&w[OL_MAX..]), k.energy(w))) {
            // a partial sum of 64 products is at most 64 * 2 * 4095^2 < 2^31
            k.ol_quiet(w, &mut r, &mut self.hp, &mut self.old_hp_wsp[OL_MAX..OL_MAX + n]);
        } else {
            if sums_fit(k.energy(&w[OL_MAX..]), k.energy(w)) {
                k.ol_corr(w, &mut r);
            } else {
                for (j, r) in r.iter_mut().enumerate() {
                    *r = mac_all(0, &w[OL_MAX..], &w[j..]);
                }
            }
            // twice a sum, or the largest number, which halved is that of the one below
            r = r.map(|r| r & !1);
            self.hp.run(&w[OL_MAX..], &mut self.old_hp_wsp[OL_MAX..OL_MAX + n]);
        }
        let near = self.wght.then(|| OL_WEIGHT[med_offset(self.old_t0_med)..].first_chunk().unwrap());
        let tm = OL_MAX - k.ol_best(&r, OL_WEIGHT[..].first_chunk().unwrap(), near);

        // gain at that lag, on the high-passed signal
        let cur = &self.old_hp_wsp[OL_MAX..OL_MAX + n];
        let past = &self.old_hp_wsp[OL_MAX - tm..][..n];
        let [r0, r1, r2] = k.dots([cur, past, cur], [past, past, cur]);
        let r0 = if sums_fit(r1, r2) { (r0 * 2) as i32 } else { mac_all(0, cur, past) };
        let (r1, r2) = (sat32(r1 * 2 + 1), sat32(r2 * 2 + 1));
        let (e0, e1, e2) = (norm32(r0), norm32(r1), norm32(r2));
        let p = l_mult(round(r1 << e1), round(r2 << e2));
        let i = norm32(p);
        let (l, e) = isqrt_norm(p << i, 62 - (e1 + e2 + i));
        let l = l_mult(round(r0 << e0), round(l));
        self.gain = round(shl32(l, 31 - e0 + e));
        crate::simd::last_to_start::<OL_MAX>(&mut self.old_hp_wsp[..n + OL_MAX]);

        let tm = tm as i16;
        if self.gain > 19661 {
            self.old_lag.copy_within(0..4, 1);
            self.old_lag[0] = tm;
            self.old_t0_med = median(self.old_lag);
            self.ada_w = 32767;
        } else {
            self.ada_w = mult(self.ada_w, 29491);
        }
        self.wght = self.ada_w >= 26214;
        tm
    }
}
/// Without a branch: neither the smallest nor the largest of the first four is it, which leaves
/// the median of the other two and the last.
#[inline(always)]
fn median([a, b, c, d, e]: [i16; 5]) -> i16 {
    let (f, g) = (a.min(b).max(c.min(d)), a.max(b).min(c.max(d)));
    f.min(g).max(f.max(g).min(e))
}
#[cfg(test)]
#[test]
fn median_of_five() {
    // all orders, with and without equal ones
    for n in 0..5usize.pow(5) {
        let v: [i16; 5] = core::array::from_fn(|i| (n / 5usize.pow(i as u32) % 5) as i16);
        let mut s = v;
        s.sort_unstable();
        assert_eq!(median(v), s[2], "{v:?}");
    }
}
/// No sample above this: the open-loop correlations need no care.
const OL_QUIET: u16 = 4095;
/// Nor one above this: no sum of 128 products leaves 32 bits.
const OL_FIT: u16 = 2896;
const _: () = assert!(128 * 2 * OL_FIT as i64 * OL_FIT as i64 <= i32::MAX as i64);

/// `CORRWEIGHT` backwards, as the search goes from lag 115 down. Lag 115 - j has
/// the weight j for its length, and j + `med_offset` for its distance from the
/// median lag. In `ol_best`'s form.
static OL_WEIGHT: [i32; 199] = {
    let mut t = [0; 199];
    let mut i = 0;
    while i < 199 {
        t[i] = (CORRWEIGHT[198 - i] as i32) << 15;
        i += 1;
    }
    t
};
/// The median lag is one the search has returned (18..=115), 40 at first.
#[inline(always)]
fn med_offset(med: i16) -> usize {
    (med as i32 - 15).clamp(0, (199 - OL_LAGS) as i32) as usize
}

/// Closed-loop search limits: 16 lags around an open-loop estimate.
pub fn lag_range(t: i16) -> (i16, i16) {
    let min = (t - 8).clamp(PIT_MIN, PIT_MAX - 15);
    (min, min + 15)
}

/// The samples that enter after each of the lags t..t + 4. `exc` starts
/// `EXC_PAST` samples before the subframe.
#[inline(always)]
fn entering(exc: &[i16], t: usize) -> [i16; 4] {
    let e: &[i16; 4] = exc[EXC_PAST - t - 4..].first_chunk().unwrap();
    [e[3], e[2], e[1], e[0]]
}
/// `Kernels::norm_corr_4` for the lags from t on, where a sum may saturate on
/// the way.
#[cold]
#[inline(never)]
fn norm_corr_loud<K: Kernels>(k: K, exc: &[i16], t: usize, f: &Block, to: &mut Block, xn: &Block, h: &Block, s: &mut Sums4) {
    *to = *f;
    for (j, next) in entering(exc, t).into_iter().enumerate() {
        s.0[j] = k.corr(1, xn, to);
        s.1[j] = k.energy(&to[..]);
        next_lag(to, h, next);
    }
}

/// 2 * this + 1 is the largest number of 32 bits.
const ENERGY_MAX: i64 = (1 << 30) - 1;
#[cold]
#[inline(never)]
fn saturate(s: &mut [Sums4]) {
    for yy in s.iter_mut().flat_map(|s| &mut s.1) {
        *yy = (*yy).min(ENERGY_MAX);
    }
}

/// `Pitch_fr4`: lag and fraction (quarters) for a range of 16 lags.
/// `absolute`: the lag is coded on its own, with less resolution from
/// `t0_fr2` on and none from `t0_fr1` on. `xx` is the energy of `xn`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn closed_loop<K: Kernels>(
    k: K,
    exc: &[i16],
    xn: &[i16; L_SUBFR],
    xx: i64,
    r: &Response,
    t0_min: i16,
    absolute: bool,
    t0_fr2: i16,
    t0_fr1: i16,
) -> (i16, i16) {
    // `Norm_Corr`: 24 lags from t on, four at a time. The filtered excitation of
    // a lag comes from the one before with its rounding, so none is left out;
    // the first and the last four lags get their sums when they are needed.
    let t = t0_min as usize - 4;
    debug_assert_eq!(xx, k.energy(&xn[..]));
    let scale = -((32 - norm32(sat32(xx * 2 + 1)) as i32) >> 1);
    let quiet = xn.iter().fold(0, |m: i16, &v| m.min(v)) > i16::MIN;
    // sums_fit(xx, yy) for all yy up to this; the product in place of the division is slower
    let fits = if quiet { (FIT_MAX * FIT_MAX / xx.max(1) as u64) as i64 } else { -1 };
    // the filtered excitation at the lags 0, 4, 8 and so on from t, the last two in turns
    let (mut f0, mut a, mut b) = ([0i16; L_SUBFR], [0i16; L_SUBFR], [0i16; L_SUBFR]);
    let (mut f, mut to) = (&mut a, &mut b);
    k.convolve_exc(exc[EXC_PAST - t..].first_chunk().unwrap(), r, &mut f0);
    let h = &r.h;
    let mut s: [Sums4; 4] = [([0; 4], [0; 4]); 4];
    k.norm_corr_4::<false>(&f0, f, xn, h, &entering(exc, t), &mut s[0]);
    if quiet {
        // a loop, for one copy of the code: the encoder is larger than the instruction cache
        for (i, s) in s.iter_mut().enumerate() {
            k.norm_corr_4::<true>(f, to, xn, h, &entering(exc, t + 4 * i + 4), s);
            core::mem::swap(&mut f, &mut to);
        }
    }
    // an energy above that; it is at most 2^36, so no difference overflows
    let above = |s: &[Sums4], most: i64| s.iter().flat_map(|s| s.1).fold(0, |m, yy| m | (most - yy)) < 0;
    // or above where twice as much stops fitting in 32 bits
    let usual = fits.min(ENERGY_MAX);
    if above(&s, usual) {
        if above(&s, fits) {
            k.norm_corr_4::<false>(&f0, f, xn, h, &entering(exc, t), &mut s[0]);
            for (i, s) in s.iter_mut().enumerate() {
                norm_corr_loud(k, exc, t + 4 * i + 4, f, to, xn, h, s);
                core::mem::swap(&mut f, &mut to);
            }
        }
        saturate(&mut s);
    }
    let (mid, i0) = k.best_lag(&s, scale);
    let mut corr = Near { mid, ends: [[0; 4]; 2] };
    let t0 = t0_min + i0 as i16;
    if t0 >= if absolute { t0_fr1 } else { i16::MAX } {
        return (t0, 0);
    }
    // the interpolation reads the correlations i0 - 4 ..= i0 + 4
    if !(4..12).contains(&i0) {
        // one branch for both sides, as it is hard to predict
        let (end, i, f) = if i0 < 4 { (0, 0, &f0) } else { (1, 20, &*f) };
        let mut s = [([0; 4], [0; 4])];
        if quiet {
            k.norm_corr_4::<true>(f, to, xn, h, &entering(exc, t + i), &mut s[0]);
        }
        if above(&s, usual) {
            if above(&s, fits) {
                norm_corr_loud(k, exc, t + i, f, to, xn, h, &mut s[0]);
            }
            saturate(&mut s);
        }
        corr.ends[end] = k.normalised_corr(&s, scale)[0];
    }
    let (step, first) = if t0_fr2 == PIT_MIN || (absolute && t0 >= t0_fr2) { (2, -2) } else { (1, -3) };
    let first = if t0 == t0_min { 0 } else { first };
    let frac = k.best_quarter(&corr, i0, first, step);
    if frac < 0 {
        (t0 - 1, frac as i16 + 4)
    } else {
        (t0, frac as i16)
    }
}

/// First sample and filter phase of `Pred_lt4`, for `Common::pred_lt4`.
pub fn ltp_position(t0: i16, frac: i16) -> (usize, usize) {
    let (back, frac) = if frac > 0 { (1, 4 - frac) } else { (0, 0) };
    ((EXC_PAST as i32 - 15 - t0 as i32 - back).clamp(0, EXC_PAST as i32 - 25) as usize, (3 - frac) as usize & 3)
}

/// What a pitch gain was made of, for `quant_gain`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainCoeff {
    /// Normalised correlations: yy, its exponent, xy, its exponent.
    pub norm: [i16; 4],
    /// The energies of xn and y1.
    pub energy: [i64; 2],
}

/// `G_pitch`; `xx` is the energy of `xn`.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn gain_pitch<K: Kernels>(k: K, xn: &[i16; L_SUBFR], xx: i64, y1: &[i16; L_SUBFR]) -> (i16, GainCoeff) {
    debug_assert_eq!(xx, k.energy(&xn[..]));
    let [yy, xy] = k.dots([y1, xn], [y1, y1]);
    pitch_gain(xn, xx, y1, yy, xy)
}
/// `gain_pitch` for two signals.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn gain_pitch2<K: Kernels>(k: K, xn: &[i16; L_SUBFR], xx: i64, y: [&[i16; L_SUBFR]; 2]) -> [(i16, GainCoeff); 2] {
    let [yy0, xy0, yy1, xy1] = k.dots([y[0], xn, y[1], xn], [y[0], y[0], y[1], y[1]]);
    [pitch_gain(xn, xx, y[0], yy0, xy0), pitch_gain(xn, xx, y[1], yy1, xy1)]
}
/// The gain from the sums over xn^2, y1^2 and xn * y1.
#[inline(always)]
fn pitch_gain(xn: &[i16; L_SUBFR], xx: i64, y1: &[i16; L_SUBFR], yy: i64, xy: i64) -> (i16, GainCoeff) {
    // `Kernels::corr`, with the energies at hand
    let (xy, exp_xy) = normalised(if sums_fit(xx, yy) { (xy * 2) as i32 + 1 } else { loud_sum(xn, y1) });
    let energy = [xx, yy];
    // `dot12`, but an energy is not negative
    let yy = (yy * 2 + 1).min(i32::MAX as i64) as i32;
    let n = yy.leading_zeros() as i16 - 1;
    let (xy, yy, exp_yy) = (hi(xy), hi(yy << n), 30 - n);
    let g = GainCoeff { norm: [yy, exp_yy, xy, exp_xy], energy };
    if xy < 0 {
        return (0, g);
    }
    // `div`, as xy / 2 < 2^14 <= yy, and `shl16`, but no branch on the direction, which no CPU can
    // guess; the quotient is not negative
    let q = (xy as u32 >> 1 << 15) / (yy as u32).max(1);
    let n = (exp_xy - exp_yy).min(16) as i32;
    ((((q as u64) << (32 + n)) >> 32).min(19661) as i16, g)
}
#[cold]
#[inline(never)]
fn loud_sum(x: &[i16; L_SUBFR], y: &[i16; L_SUBFR]) -> i32 {
    mac_all(1, x, y)
}

/// Pitch gain clipping: distance between ISFs and past gains.
#[derive(Clone, Copy)]
pub struct GainClip {
    dist: i16,
    gain: i16,
}
impl GainClip {
    const DIST_MAX: i16 = 307;
    const DIST_MAX_LOW: i16 = 384;
    const GAIN_MIN: i16 = 9830;
    pub const INIT: Self = Self { dist: Self::DIST_MAX, gain: Self::GAIN_MIN };

    /// `Gp_clip`; `low` = 6.60 and 8.85.
    pub fn clip(&self, low: bool) -> bool {
        if low {
            let frac = l_mult(self.dist, 16384 / Self::DIST_MAX_LOW) as i16;
            return self.gain > add(14746, mult(1638, frac));
        }
        self.dist < 154 && self.gain > 14746
    }
    /// `Gp_clip_test_isf`
    pub fn isf(&mut self, low: bool, isf: &[i16; M]) {
        let min = isf[..M - 1].windows(2).fold(i16::MAX, |m, w| m.min(sub(w[1], w[0])));
        let d = hi(l_mac(l_mult(26214, self.dist), 6554, min));
        self.dist = d.min(if low { Self::DIST_MAX_LOW } else { Self::DIST_MAX });
    }
    /// `Gp_clip_test_gain_pit`
    pub fn pitch_gain(&mut self, low: bool, gain_pit: i16) {
        let (a, b) = if low { (32113, 655) } else { (29491, 3277) };
        self.gain = hi(l_mac(l_mult(a, self.gain), b, gain_pit)).max(Self::GAIN_MIN);
    }
}
