//! NEON versions of the encoder kernels. A kernel that returns `false` or `None`
//! has seen a signal too loud for its 32-bit sums: the scalar one takes over.

use super::conv_mm;
use super::conv_neon::convolve2_pairs;
use super::filter::deemph2_quiet;
use super::filter::HpWsp;
use super::kernels::*;
use super::pitch_mm::{convolve_mm, cor_h_x_mm, ol_quiet_mm, response};
use super::pitch_sve::{dots_sve, energy_scaled16_sve, norm_corr_4_sve, pred_lt4_sve, updt_tar2_sve, weigh_speech_sve};
use super::sve;
use super::synth_neon::syn_filt;
use super::target::Target;
use super::wsp_neon::weighted_half;
use crate::neon::*;
use crate::simd::{Neon, Scalar};
use crate::tables::ENC_FIR_6K_7K;
use core::arch::aarch64::*;

impl Kernels for Neon {
    #[inline(always)]
    fn dot(self, x: &[i16], y: &[i16]) -> i64 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { dot64(x, y) }
    }
    #[inline(always)]
    fn dots<const N: usize>(self, x: [&[i16]; N], y: [&[i16]; N]) -> [i64; N] {
        match self.sve() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON.
            Some(v) => unsafe { dots_sve(v, x, y) },
            None => core::array::from_fn(|i| self.dot(x[i], y[i])),
        }
    }
    #[inline(always)]
    fn convolve(self, x: &[i16; L_SUBFR], h: &[i16; L_SUBFR], y: &mut [i16; L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, and says if it has I8MM.
        if !unsafe { self.i8mm() && conv_mm::convolve_mm(&[x], h, core::array::from_mut(y)) || convolve(x, h, y) } {
            Scalar.convolve(x, h, y);
        }
    }
    #[inline(always)]
    fn convolve2(self, x: &[&[i16; L_SUBFR]; 2], h: &[i16; L_SUBFR], y: &mut [[i16; L_SUBFR]; 2]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, and says if it has I8MM.
        if !unsafe { self.i8mm() && conv_mm::convolve_mm(x, h, y) || convolve2_pairs(x, h, y) || convolve2(x, h, y) } {
            Scalar.convolve2(x, h, y);
        }
    }
    #[inline(always)]
    fn residu(self, a: &[i16; M + 1], x: &[i16], y: &mut [i16]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        let done = unsafe {
            match self.sve() {
                Some(k) => sve::residu_then(k, a, x, y, |_| {}),
                None => residu(a, x, y),
            }
        };
        if !done {
            Scalar.residu(a, x, y);
        }
    }
    #[inline(always)]
    fn start(
        self,
        a: &[[i16; M + 1]; 4],
        aq: &[[i16; M + 1]; 4],
        speech: &[i16; M + 4 * L_SUBFR],
        h: &mut [[i16; L_SUBFR]; 4],
        res: &mut [[i16; L_SUBFR]; 4],
    ) -> [[i16; M + 1]; 4] {
        if let Some(k) = self.sve() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON.
            if let Some(ap) = unsafe { super::target_sve::start(k, a, aq, speech, h, res) } {
                return ap;
            }
        }
        for (i, (a, res)) in aq.iter().zip(res).enumerate() {
            self.residu(a, &speech[L_SUBFR * i..][..M + L_SUBFR], res);
        }
        self.responses(a, aq, h)
    }
    #[inline(always)]
    fn weigh(self, a: &[i16; M + 1], x: &[i16; M + L_SUBFR], y: &mut [i16; L_SUBFR], mem: &mut i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        let done = unsafe {
            match self.sve() {
                Some(k) => sve::weigh(k, a, x, y, mem),
                None => weigh(a, x, y, mem),
            }
        };
        if !done {
            Scalar.weigh(a, x, y, mem);
        }
    }
    #[inline(always)]
    fn syn_filt(self, a: &[i16; M + 1], x: &mut [i16], mem: &[i16; M]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        if !unsafe { syn_filt(a, x, mem) } {
            // SAFETY: a `Neon` value exists only on a CPU with NEON.
            unsafe { syn_filt_loud(a, x, mem) }
        }
    }
    #[inline(always)]
    fn scale(self, x: &mut [i16], exp: i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { scale(x, exp) }
    }
    #[inline(always)]
    fn largest(self, x: &[i16]) -> u16 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { largest(x) }
    }
    #[inline(always)]
    fn energy_scaled16(self, x: &Block, exp: i16) -> i64 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            match self.sve() {
                Some(v) => energy_scaled16_sve(v, x, exp),
                None => energy_scaled16(x, exp),
            }
        }
    }
    #[inline(always)]
    fn preemph2(self, x: &mut [i16; L_SUBFR / 2], mu: i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { preemph::<true>(x, mu, 0) };
    }
    #[inline(always)]
    fn updt_tar(self, x: &[i16; L_SUBFR], y: &[i16; L_SUBFR], gain: i16) -> [i16; L_SUBFR] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { updt_tar(x, y, gain) }
    }
    #[inline(always)]
    fn updt_tar2(self, x: &Block, y: [&Block; 2], gain: [i16; 2]) -> ([Block; 2], [i64; 2]) {
        match self.sve() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON.
            Some(v) => unsafe { updt_tar2_sve(v, x, y, gain) },
            None => {
                let r = [self.updt_tar(x, y[0], gain[0]), self.updt_tar(x, y[1], gain[1])];
                let e = self.dots([&r[0], &r[1]], [&r[0], &r[1]]);
                (r, e)
            }
        }
    }
    #[inline(always)]
    fn band_pass_enc(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { band_pass(out, x, at(&ENC_FIR_6K_7K, 0)) }
    }
    #[inline(always)]
    fn band_energy(self, x: &[i16; L_SUBFR16K], mem: &mut [i16; 30], half: bool) -> i64 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            match self.sve() {
                Some(k) if self.i8mm() => super::sve::band_energy(k, x, mem, half),
                _ => {
                    let mut y = *x;
                    super::filter::band_pass(self, &mut y, mem);
                    if half {
                        scale(&mut y, -1);
                    }
                    self.energy(&y)
                }
            }
        }
    }
    #[inline(always)]
    fn weigh_speech(self, a: &[[i16; M + 1]; 4], x: &[i16; M + 4 * L_SUBFR], y: &mut [i16; 4 * L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            match self.sve() {
                Some(sve) => weigh_speech_sve(self, sve, a, x, y),
                None => weigh_speech(self, a, x, y),
            }
        }
    }
    #[inline(always)]
    fn weighted_half(self, x: &mut [i16; 4 * L_SUBFR], mem: &mut i16, past: &mut [i16; 3]) -> i16 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        match unsafe { weighted_half(x, mem, past) } {
            Some(max) => max,
            None => loud_half(x, mem, past),
        }
    }
    #[inline(always)]
    fn ol_corr(self, w: &[i16], r: &mut [i32; OL_LAGS]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { ol_corr(w, r) }
    }
    #[inline(always)]
    fn ol_corr_quiet(self, w: &[i16], r: &mut [i32; OL_LAGS]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { ol_corr_quiet(w, r) }
    }
    #[inline(always)]
    fn ol_quiet(self, w: &[i16], r: &mut [i32; OL_LAGS], hp: &mut HpWsp, out: &mut [i16]) {
        if self.i8mm() {
            // SAFETY: the CPU has I8MM.
            unsafe { ol_quiet_mm(w, r, hp, out) }
        } else {
            self.ol_corr_quiet(w, r);
            hp.run(&w[OL_MAX..], out);
        }
    }
    #[inline(always)]
    fn ol_best(self, r: &[i32; OL_LAGS], w1: &[i32; OL_LAGS], w2: Option<&[i32; OL_LAGS]>) -> usize {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { ol_best(r, w1, w2) }
    }
    #[inline(always)]
    fn norm_corr_4<const SUMS: bool>(self, f: &Block, to: &mut Block, xn: &Block, h: &Block, next: &[i16; 4], s: &mut Sums4) {
        match self.sve() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON, a `Sve` value only on one with SVE.
            Some(v) if SUMS => unsafe { norm_corr_4_sve(v, f, to, xn, h, next, s) },
            // SAFETY: as above, for NEON.
            _ => unsafe { norm_corr_4::<SUMS>(f, to, xn, h, next, s) },
        }
    }
    #[inline(always)]
    fn convolve_exc(self, x: &Block, h: &Response, y: &mut Block) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, and says if it has I8MM.
        if !unsafe { self.i8mm() && convolve_mm(x, h, y) || convolve_exc(x, &h.h, y) } {
            self.convolve(x, &h.h, y);
        }
    }
    #[inline(always)]
    fn convolve_exc2(self, x: &[&Block; 2], h: &Response, y: &mut [Block; 2]) {
        if self.i8mm() {
            // h is in place already
            self.convolve_exc(x[0], h, &mut y[0]);
            self.convolve_exc(x[1], h, &mut y[1]);
        } else {
            self.convolve2(x, &h.h, y);
        }
    }
    #[inline(always)]
    fn response(self, r: &mut Response) {
        if self.i8mm() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON.
            unsafe { response(r) }
        }
    }
    #[inline(always)]
    fn cor_h(self, h: &Response, x: &Block, dn: &mut Block) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, and says if it has I8MM.
        if !unsafe { self.i8mm() && cor_h_x_mm(h, x, dn) } {
            super::codebook::Codebook::cor_h_x(self, &h.h, x, dn);
        }
    }
    #[inline(always)]
    fn pred_exc(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
        match self.sve() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON.
            Some(v) => unsafe { pred_lt4_sve(v, exc, src, phase) },
            None => self.pred_lt4(exc, src, phase),
        }
    }
    #[inline(always)]
    fn normalised_corr<const N: usize>(self, s: &[Sums4; N], scale: i32) -> [[i16; 4]; N] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { super::lags_neon::normalised_corr(s, scale) }
    }
    #[inline(always)]
    fn best_lag(self, s: &[Sums4; 4], scale: i32) -> ([i16; 16], usize) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { super::lags_neon::best_lag(s, scale) }
    }
    #[inline(always)]
    fn pitch_gains_below(self, pairs: &[i16], gain: i16) -> usize {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { pitch_gains_below(pairs, gain) }
    }
    #[inline(always)]
    fn gain_search(self, pairs: &[i16], c: &[(i16, i16); 5], gcode0: i16) -> usize {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { gain_search(pairs, c, gcode0) }
    }
    #[inline(always)]
    fn gain_search_in(self, t: &GainTable, first: usize, size: usize, c: &[i32; 5], gcode0: i16) -> usize {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { gain_search_in(t, first, size, c, gcode0) }
    }
    #[inline(always)]
    fn gain_index(self, t: &GainTable, first: usize, size: usize, sums: &[i32; 3], g: &[i16; 4], q: i16, gcode0: i16) -> usize {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { gain_index(t, first, size, sums, g, q, gcode0) }
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn ld4_s32(x: &[i32; 4]) -> int32x4_t {
    // SAFETY: `x` points to 4 readable i32.
    unsafe { vld1q_s32(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn st4_s32(x: &mut [i32; 4], v: int32x4_t) {
    // SAFETY: `x` points to 4 writable i32.
    unsafe { vst1q_s32(x.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn ld4_s64(x: &[i64; 4]) -> int64x2x2_t {
    // SAFETY: `x` points to 4 readable i64.
    unsafe { vld1q_s64_x2(x.as_ptr()) }
}
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn st4_s64(x: &mut [i64; 4], v: int64x2x2_t) {
    // SAFETY: `x` points to 4 writable i64.
    unsafe { vst1q_s64_x2(x.as_mut_ptr(), v) }
}

/// Largest |x[i]|, with -32768 counted as 32768.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn peak(x: &[i16]) -> i64 {
    let mut m = vdupq_n_u16(0);
    let c = x.chunks_exact(8);
    let tail = c.remainder().iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    for x in c {
        m = vmaxq_u16(m, vreinterpretq_u16_s16(vabsq_s16(ld8(at(x, 0)))));
    }
    vmaxvq_u16(m).max(tail) as i64
}
/// Sum of |x[i]| over a multiple of eight.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn l1(x: &[i16]) -> i64 {
    let mut s = vdupq_n_u32(0);
    for x in x.chunks_exact(8) {
        s = vpadalq_u16(s, vreinterpretq_u16_s16(vabsq_s16(ld8(at(x, 0)))));
    }
    vaddvq_u32(s) as i64
}
pub(super) static IOTA: [i16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
/// Products summed below this neither overflow nor saturate.
pub(super) const QUIET: i64 = 0x4000_0000;
/// The same for A(z), where the sum of an output is out of 16 bits from 2^26 on. Sums of
/// 32 bits are exact below 2^31, and a sum on the way that saturates in the scalar version,
/// at 2^30, changes nothing: it is at most (sizes + F) / 2 if F is the whole sum. What is
/// lost, that less 2^30, is below (F - 2^26) / 2. So F is above 2^26, what is left of it as
/// well, and the output is on its rail either way.
pub(super) const QUIET_FIR: i64 = (1 << 31) - (1 << 26);

/// lo:hi += eight consecutive outputs of the taps `c`, x at `o`, `o - 1`, ...
#[inline]
#[target_feature(enable = "neon")]
fn fir8_down(mut s: (int32x4_t, int32x4_t), x: &[i16; 15], c: int16x8_t) -> (int32x4_t, int32x4_t) {
    s = mla8::<0>(s, ld8(at(x, 7)), c);
    s = mla8::<1>(s, ld8(at(x, 6)), c);
    s = mla8::<2>(s, ld8(at(x, 5)), c);
    s = mla8::<3>(s, ld8(at(x, 4)), c);
    s = mla8::<4>(s, ld8(at(x, 3)), c);
    s = mla8::<5>(s, ld8(at(x, 2)), c);
    s = mla8::<6>(s, ld8(at(x, 1)), c);
    mla8::<7>(s, ld8(at(x, 0)), c)
}

/// Block `B` of the outputs of `N` convolutions with the same h, `B` = 0..=7.
/// Odd and even taps have sums of their own: chains twice as short.
#[inline]
#[target_feature(enable = "neon")]
fn convolve_row<const B: usize, const N: usize>(x: &[&[i16; L_SUBFR]; N], h: &[i16; L_SUBFR], y: &mut [[i16; L_SUBFR]; N]) {
    let z = vdupq_n_s32(0);
    let mut s = [[(z, z); 2]; N];
    macro_rules! taps {
        ($h0:expr, $h1:expr, $x:expr, $($l:literal $e:literal),*) => { $(
            let v = vextq_s16::<$e>($h0, $h1);
            for n in 0..N {
                s[n][$l & 1] = mla8::<$l>(s[n][$l & 1], v, $x[n]);
            }
        )* };
    }
    let mut h1 = ld8(at(h, 8 * B));
    for i in 0..B {
        let h0 = ld8(at(h, 8 * (B - i - 1)));
        let x: [int16x8_t; N] = core::array::from_fn(|n| ld8(at(x[n], 8 * i)));
        for n in 0..N {
            s[n][0] = mla8::<0>(s[n][0], h1, x[n]);
        }
        taps!(h0, h1, x, 1 7, 2 6, 3 5, 4 4, 5 3, 6 2, 7 1);
        h1 = h0;
    }
    // the triangle: from tap 4 on only the upper outputs get anything
    let h0 = vdupq_n_s16(0);
    let x: [int16x8_t; N] = core::array::from_fn(|n| ld8(at(x[n], 8 * B)));
    for n in 0..N {
        s[n][0] = mla8::<0>(s[n][0], h1, x[n]);
    }
    taps!(h0, h1, x, 1 7, 2 6, 3 5);
    macro_rules! upper {
        ($($l:literal $e:literal),*) => { $(
            let v = vextq_s16::<$e>(h0, h1);
            for n in 0..N {
                s[n][$l & 1].1 = vmlal_high_laneq_s16::<$l>(s[n][$l & 1].1, v, x[n]);
            }
        )* };
    }
    upper!(4 4, 5 3, 6 2, 7 1);
    for (y, [s, t]) in y.iter_mut().zip(&s) {
        let s = (vaddq_s32(s.0, t.0), vaddq_s32(s.1, t.1));
        st8(at_mut(y, 8 * B), vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(s.0), s.1));
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn convolve_all<const N: usize>(x: &[&[i16; L_SUBFR]; N], h: &[i16; L_SUBFR], y: &mut [[i16; L_SUBFR]; N]) -> bool {
    let p = x.iter().fold(0, |p, x| p.max(peak(&x[..])));
    if l1(h) * p >= QUIET {
        return false;
    }
    convolve_row::<0, N>(x, h, y);
    convolve_row::<1, N>(x, h, y);
    convolve_row::<2, N>(x, h, y);
    convolve_row::<3, N>(x, h, y);
    convolve_row::<4, N>(x, h, y);
    convolve_row::<5, N>(x, h, y);
    convolve_row::<6, N>(x, h, y);
    convolve_row::<7, N>(x, h, y);
    true
}
#[inline(never)]
#[target_feature(enable = "neon")]
fn convolve(x: &[i16; L_SUBFR], h: &[i16; L_SUBFR], y: &mut [i16; L_SUBFR]) -> bool {
    convolve_all::<1>(&[x], h, core::array::from_mut(y))
}
#[inline(never)]
#[target_feature(enable = "neon")]
fn convolve2(x: &[&[i16; L_SUBFR]; 2], h: &[i16; L_SUBFR], y: &mut [[i16; L_SUBFR]; 2]) -> bool {
    convolve_all::<2>(x, h, y)
}

#[inline]
#[target_feature(enable = "neon")]
fn residu(a: &[i16; M + 1], x: &[i16], y: &mut [i16]) -> bool {
    residu_then(a, x, y, |_| {})
}

/// `residu`, handing out each eight samples as they are done.
#[inline]
#[target_feature(enable = "neon")]
fn residu_then(a: &[i16; M + 1], x: &[i16], y: &mut [i16], mut then: impl FnMut(&mut [i16; 8])) -> bool {
    if y.len() % 8 != 0 || (l1(&a[..16]) + a[16].unsigned_abs() as i64) * peak(x) >= QUIET_FIR {
        return false;
    }
    let (a0, a8) = (ld8(at(a, 0)), ld8(at(a, 8)));
    for (b, y) in y.chunks_exact_mut(8).enumerate() {
        let x: &[i16; 24] = at(x, 8 * b);
        let v = ld8(at(x, 0));
        let s = (vmull_n_s16(vget_low_s16(v), a[16]), vmull_high_n_s16(v, a[16]));
        let s = fir8_down(s, at(x, 9), a0);
        let s = fir8_down(s, at(x, 1), a8);
        st8(at_mut(y, 0), vqrshrn_high_n_s32::<11>(vqrshrn_n_s32::<11>(s.0), s.1));
        then(at_mut(y, 0));
    }
    true
}

/// One loop: `deemph2` mostly waits for its own last output, `residu` for the
/// multipliers. Leaves the memory alone if it returns `false`.
#[inline]
#[target_feature(enable = "neon")]
fn weigh(a: &[i16; M + 1], x: &[i16; M + L_SUBFR], y: &mut [i16; L_SUBFR], mem: &mut i16) -> bool {
    let (mut m, mut large) = (*mem as i32, 0);
    if !residu_then(a, x, y, |y| deemph2_quiet(y, &mut m, &mut large)) || large >> 16 != 0 {
        return false;
    }
    *mem = m as i16;
    true
}

/// `v`, in a general register: the compiler would else gather the short sums of a
/// recursive filter into vectors and wait for the way there and back.
#[inline(always)]
pub(super) fn in_gpr(mut v: i64) -> i64 {
    // SAFETY: an empty instruction sequence; hands `v` back as it is.
    unsafe { core::arch::asm!("/* {0} */", inout(reg) v, options(pure, nomem, nostack, preserves_flags)) }
    v
}

/// `syn_filt` for what is too loud for the others: each output has its own bound,
/// the sum of the sizes of its products. Below 2^30 no sum on the way saturates
/// and exact sums will do; else that one output is done step by step. The products
/// with all but the last output are summed one output ahead.
#[inline(never)]
#[target_feature(enable = "neon")]
fn syn_filt_loud(a: &[i16; M + 1], x: &mut [i16], mem: &[i16; M]) {
    let z = vdupq_n_s16(0);
    // taps 2.. and the outputs they meet, the newest first
    let (a2, a10) = (ld8(at(a, 2)), vextq_s16::<1>(ld8(at(a, 9)), z));
    let back: [i16; M] = core::array::from_fn(|i| mem[M - 1 - i]);
    let (mut u, mut v) = (vextq_s16::<1>(ld8(at(&back, 0)), ld8(at(&back, 8))), vextq_s16::<1>(ld8(at(&back, 8)), z));
    let mut y = mem[M - 1] as i64;
    for n in 0..x.len() {
        let p = [
            vmull_s16(vget_low_s16(a2), vget_low_s16(u)),
            vmull_high_s16(a2, u),
            vmull_s16(vget_low_s16(a10), vget_low_s16(v)),
            vmull_high_s16(a10, v),
        ];
        let sum = vaddq_s64(vpadalq_s32(vpaddlq_s32(p[0]), p[1]), vpadalq_s32(vpaddlq_s32(p[2]), p[3]));
        let size = |p| vreinterpretq_u32_s32(vabsq_s32(p));
        let sizes = vaddq_u64(vpadalq_u32(vpaddlq_u32(size(p[0])), size(p[1])), vpadalq_u32(vpaddlq_u32(size(p[2])), size(p[3])));
        let input = x[n] as i64 * (a[0] >> 1) as i64;
        let last = a[1] as i64 * y;
        // the next output's history: this one's last output comes in
        v = vextq_s16::<7>(u, v);
        u = vextq_s16::<7>(vdupq_n_s16(y as i16), u);
        y = if input.abs() + last.abs() + (vaddvq_u64(sizes) as i64) < QUIET {
            (input - vaddvq_s64(sum) - last + 0x800 >> 12).clamp(-32768, 32767)
        } else {
            syn_filt_at(n, a, x, mem) as i64
        };
        x[n] = y as i16;
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn scale(x: &mut [i16], exp: i16) {
    let s = vdupq_n_s16(exp);
    let mut c = x.chunks_exact_mut(8);
    for x in &mut c {
        let x = at_mut(x, 0);
        st8(x, vqrshlq_s16(ld8(x), s));
    }
    for v in c.into_remainder() {
        *v = vqrshlh_s16(*v, exp);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn largest(x: &[i16]) -> u16 {
    let abs = |x: &[i16; 8]| vreinterpretq_u16_s16(vabsq_s16(ld8(x)));
    // the last eight first, some of them again after that
    let mut m = [abs(x.last_chunk().unwrap()); 2];
    for x in x.chunks_exact(16) {
        m = [vmaxq_u16(m[0], abs(at(x, 0))), vmaxq_u16(m[1], abs(at(x, 8)))];
    }
    if x.len() % 16 >= 8 {
        m[0] = vmaxq_u16(m[0], abs(at(x, x.len() / 16 * 16)));
    }
    vmaxvq_u16(vmaxq_u16(m[0], m[1]))
}

#[inline]
#[target_feature(enable = "neon")]
fn energy_scaled16(x: &Block, exp: i16) -> i64 {
    let (e, mut s) = (vdupq_n_s16(exp), [vdupq_n_s64(0); 2]);
    for x in x.chunks_exact(16) {
        for i in 0..2 {
            let v = vqrshlq_s16(ld8(at(x, 8 * i)), e);
            // two squares of 16 bits fit in 32 without a sign
            let sq = vreinterpretq_u32_s32(vmlal_high_s16(vmull_s16(vget_low_s16(v), vget_low_s16(v)), v, v));
            s[i] = vreinterpretq_s64_u64(vpadalq_u32(vreinterpretq_u64_s64(s[i]), sq));
        }
    }
    vaddvq_s64(vaddq_s64(s[0], s[1]))
}

#[inline]
#[target_feature(enable = "neon")]
fn updt_tar(x: &[i16; L_SUBFR], y: &[i16; L_SUBFR], gain: i16) -> [i16; L_SUBFR] {
    let mut r = [0i16; L_SUBFR];
    if gain >= 0 {
        // The gain is k + f / 2^14, k = 0 or 1. The product with -f, rounded down, has the
        // sign of -y or is 0: where the difference saturates, the sum does so too, at the
        // same end.
        let (k, f) = (vdupq_n_s16(-(gain >> 14)), -2 * (gain & 16383));
        for ((x, y), r) in x.chunks_exact(8).zip(y.chunks_exact(8)).zip(r.chunks_exact_mut(8)) {
            let (x, y) = (ld8(at(x, 0)), ld8(at(y, 0)));
            st8(at_mut(r, 0), vqaddq_s16(vqsubq_s16(x, vandq_s16(y, k)), vqdmulhq_n_s16(y, f)));
        }
        return r;
    }
    for ((x, y), r) in x.chunks_exact(8).zip(y.chunks_exact(8)).zip(r.chunks_exact_mut(8)) {
        let (u, v) = (ld8(at(x, 0)), ld8(at(y, 0)));
        let lo = vqdmlsl_n_s16(vshll_n_s16::<15>(vget_low_s16(u)), vget_low_s16(v), gain);
        let hi = vqdmlsl_high_n_s16(vshll_high_n_s16::<15>(u), v, gain);
        st8(at_mut(r, 0), vqshrn_high_n_s32::<15>(vqshrn_n_s32::<15>(lo), hi));
    }
    r
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn transpose8(r: &[int16x8_t; 8]) -> [int16x8_t; 8] {
    #[inline]
    #[target_feature(enable = "neon")]
    fn zip(r: &[int16x8_t; 8]) -> [int16x8_t; 8] {
        [
            vzip1q_s16(r[0], r[4]),
            vzip2q_s16(r[0], r[4]),
            vzip1q_s16(r[1], r[5]),
            vzip2q_s16(r[1], r[5]),
            vzip1q_s16(r[2], r[6]),
            vzip2q_s16(r[2], r[6]),
            vzip1q_s16(r[3], r[7]),
            vzip2q_s16(r[3], r[7]),
        ]
    }
    zip(&zip(&zip(r)))
}

/// The taps 1..=8 and 9..=16 of a filter are A and B, W(b) the samples they meet
/// for block b of eight outputs, so that B meets W(b - 1). Two blocks together:
///   b:      W(b) A + W(b - 1) B = W(b) (A + B) - (W(b) - W(b - 1)) B
///   b + 1:  W(b + 1) A + W(b) B = W(b) (A + B) + (W(b + 1) - W(b)) A
/// three products of 8 by 8 instead of four. Sums in between may wrap.
#[inline]
#[target_feature(enable = "neon")]
fn weigh_speech(k: Neon, a: &[[i16; M + 1]; 4], x: &[i16; M + 4 * L_SUBFR], y: &mut [i16; 4 * L_SUBFR]) {
    let px = peak(x);
    let (g0, g1) = (ld8(at(&GAMMA_POWERS, 0)), ld8(at(&GAMMA_POWERS, 8)));
    for (i, (a, y)) in a.iter().zip(y.chunks_exact_mut(L_SUBFR)).enumerate() {
        let x: &[i16; M + L_SUBFR] = at(x, L_SUBFR * i);
        // the factor is positive: this saturates like the scalar product
        let (t0, t1) = (vqrdmulhq_s16(ld8(at(a, 1)), g0), vqrdmulhq_s16(ld8(at(a, 9)), g1));
        let abs = |v: int16x8_t| vreinterpretq_u16_s16(vabsq_s16(v));
        let l1 = vaddlvq_u16(abs(t0)) as i64 + vaddlvq_u16(abs(t1)) as i64 + a[0].unsigned_abs() as i64;
        let pair = vmaxvq_u16(vqaddq_u16(abs(t0), abs(t1)));
        if l1 * px >= QUIET || px >= 16384 || pair > 32767 {
            k.residu(&Scalar.weight_wsp(a), x, y);
            continue;
        }
        let t01 = vaddq_s16(t0, t1);
        /// w = the 8 samples before the block and its own; the taps are 1..=8.
        #[inline]
        #[target_feature(enable = "neon")]
        fn block(lo: int16x8_t, hi: int16x8_t, c: int16x8_t) -> (int32x4_t, int32x4_t) {
            let z = vdupq_n_s32(0);
            let s = mla8::<0>((z, z), vextq_s16::<7>(lo, hi), c);
            let t = mla8::<1>((z, z), vextq_s16::<6>(lo, hi), c);
            let s = mla8::<2>(s, vextq_s16::<5>(lo, hi), c);
            let t = mla8::<3>(t, vextq_s16::<4>(lo, hi), c);
            let s = mla8::<4>(s, vextq_s16::<3>(lo, hi), c);
            let t = mla8::<5>(t, vextq_s16::<2>(lo, hi), c);
            let s = mla8::<6>(s, vextq_s16::<1>(lo, hi), c);
            let t = mla8::<7>(t, lo, c);
            (vaddq_s32(s.0, t.0), vaddq_s32(s.1, t.1))
        }
        // samples of the blocks b - 2 and b - 1, and their difference
        let mut u = ld8(at(x, 8));
        let mut du = vsubq_s16(u, ld8(at(x, 0)));
        for (x, y) in x[M..].chunks_exact(16).zip(y.chunks_exact_mut(16)) {
            let (v, w) = (ld8(at(x, 0)), ld8(at(x, 8)));
            let (dv, dw) = (vsubq_s16(v, u), vsubq_s16(w, v));
            let p = block(u, v, t01);
            let q = block(du, dv, t1);
            let r = block(dv, dw, t0);
            let own = |v: int16x8_t| (vmull_n_s16(vget_low_s16(v), a[0]), vmull_high_n_s16(v, a[0]));
            let (e, f) = (own(v), own(w));
            let lo = (vaddq_s32(e.0, vsubq_s32(p.0, q.0)), vaddq_s32(e.1, vsubq_s32(p.1, q.1)));
            let hi = (vaddq_s32(f.0, vaddq_s32(p.0, r.0)), vaddq_s32(f.1, vaddq_s32(p.1, r.1)));
            st8(at_mut(y, 0), vqrshrn_high_n_s32::<11>(vqrshrn_n_s32::<11>(lo.0), lo.1));
            st8(at_mut(y, 8), vqrshrn_high_n_s32::<11>(vqrshrn_n_s32::<11>(hi.0), hi.1));
            (u, du) = (w, dw);
        }
    }
}

/// `Kernels::weighted_half` for loud samples.
#[cold]
#[inline(never)]
fn loud_half(x: &mut [i16; 4 * L_SUBFR], mem: &mut i16, past: &mut [i16; 3]) -> i16 {
    Scalar.weighted_half(x, mem, past)
}

#[inline]
#[target_feature(enable = "neon")]
fn ol_corr(w: &[i16], r: &mut [i32; OL_LAGS]) {
    let cur = &w[OL_MAX..];
    for (j, r) in r.iter_mut().enumerate() {
        *r = super::ops::sat32(dot64(cur, &w[j..][..cur.len()]) * 2);
    }
}

/// Eight samples c of the current stretch in the three forms a split needs.
type Split = [int16x8_t; 3];
/// Sixteen sums.
type Sums16 = [int32x4_t; 4];

/// e[k] = g[k] - g[k + half]
#[inline]
#[target_feature(enable = "neon")]
fn halves_diff(g: &[i16], e: &mut [i16], half: usize) {
    for ((e, a), b) in e.chunks_exact_mut(8).zip(g.chunks_exact(8)).zip(g[half..].chunks_exact(8)) {
        st8(at_mut(e, 0), vsubq_s16(ld8(at(a, 0)), ld8(at(b, 0))));
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn add16(a: &Sums16, b: &Sums16) -> Sums16 {
    [vaddq_s32(a[0], b[0]), vaddq_s32(a[1], b[1]), vaddq_s32(a[2], b[2]), vaddq_s32(a[3], b[3])]
}
/// Sums of c[n] * g[j + n] over 16 n for 16 j. e holds g[k] - g[k + 8].
///
/// With the halves c0, c1 of c and G(j) = the table from j on:
///   first 8 j:  G(0) c0 + G(8) c1  = G(8) (c0 + c1) + (G(0) - G(8)) c0
///   next 8:     G(8) c0 + G(16) c1 = G(8) (c0 + c1) - (G(8) - G(16)) c1
/// three products of 8 by 8 instead of four; the same again at 32 and 64.
#[inline]
#[target_feature(enable = "neon")]
fn hankel16(g: &[i16; 32], e: &[i16; 24], c: &Split) -> Sums16 {
    let z = (vdupq_n_s32(0), vdupq_n_s32(0));
    let p = fir8(z, at(g, 8), c[2]);
    let lo = fir8(z, at(e, 0), c[0]);
    let hi = fir8(z, at(e, 8), c[1]);
    [vaddq_s32(p.0, lo.0), vaddq_s32(p.1, lo.1), vaddq_s32(p.0, hi.0), vaddq_s32(p.1, hi.1)]
}

/// The lags 115 down to 18 in blocks of 32, each split three times: 45 products
/// of 8 by 8 instead of 96. The samples are at most 4095: a sum of eight fits
/// in 16 bits, and twice a sum of 64 products in 32. Sums in between may wrap.
#[inline]
#[target_feature(enable = "neon")]
fn ol_corr_quiet(w: &[i16], r: &mut [i32; OL_LAGS]) {
    let z = vdupq_n_s32(0);
    let mut sum = [[[z; 4]; 2]; 3];
    let mut last = [0i32; 2];
    for (w, cur) in w.windows(OL_MAX + 64).step_by(64).zip(w[OL_MAX..].chunks_exact(64)) {
        // c by halves of 32, 16 and 8: [first, -second, first + second]
        let v: [int16x8_t; 8] = [
            ld8(at(cur, 0)),
            ld8(at(cur, 8)),
            ld8(at(cur, 16)),
            ld8(at(cur, 24)),
            ld8(at(cur, 32)),
            ld8(at(cur, 40)),
            ld8(at(cur, 48)),
            ld8(at(cur, 56)),
        ];
        let neg = |v: int16x8_t| vnegq_s16(v);
        let add = |a: int16x8_t, b: int16x8_t| vaddq_s16(a, b);
        let c32: [[int16x8_t; 4]; 3] = [
            [v[0], v[1], v[2], v[3]],
            [neg(v[4]), neg(v[5]), neg(v[6]), neg(v[7])],
            [add(v[0], v[4]), add(v[1], v[5]), add(v[2], v[6]), add(v[3], v[7])],
        ];
        let split8 = |a: int16x8_t, b: int16x8_t| -> Split { [a, neg(b), add(a, b)] };
        let c = c32.map(|c| [split8(c[0], c[1]), split8(neg(c[2]), neg(c[3])), split8(add(c[0], c[2]), add(c[1], c[3]))]);

        // the tables: differences at 32, then for each block at 16 and 8
        let mut e32 = [0i16; 96];
        halves_diff(w, &mut e32, 32);
        let g: [&[i16; 64]; 5] = [at(&e32, 0), at(&e32, 32), at(w, 32), at(w, 64), at(w, 96)];
        let mut e16 = [[0i16; 48]; 5];
        let mut e8 = [[[0i16; 24]; 3]; 5];
        for ((g, e16), e8) in g.iter().zip(&mut e16).zip(&mut e8) {
            halves_diff(&g[..], e16, 16);
            halves_diff(&e16[..32], &mut e8[0], 8);
            halves_diff(&e16[16..], &mut e8[1], 8);
            halves_diff(&g[16..48], &mut e8[2], 8);
        }
        let block = |b: usize, c: &[Split; 3]| -> [Sums16; 2] {
            let p = hankel16(at(g[b], 16), &e8[b][2], &c[2]);
            [add16(&p, &hankel16(at(&e16[b], 0), &e8[b][0], &c[0])), add16(&p, &hankel16(at(&e16[b], 16), &e8[b][1], &c[1]))]
        };
        let p = block(2, &c[2]);
        let r0 = block(0, &c[0]);
        let r1 = block(1, &c[1]);
        // the third block has no partner: table at 64 by c0, at 96 by c1
        let r2 = block(3, &c[0]);
        let r3 = block(4, &c[1]);
        for i in 0..2 {
            sum[0][i] = add16(&sum[0][i], &add16(&p[i], &r0[i]));
            sum[1][i] = add16(&sum[1][i], &add16(&p[i], &r1[i]));
            for k in 0..4 {
                sum[2][i][k] = vaddq_s32(sum[2][i][k], vsubq_s32(r2[i][k], r3[i][k]));
            }
        }
        for (j, l) in last.iter_mut().enumerate() {
            *l = l.wrapping_add(dot64(cur, &w[96 + j..][..64]) as i32);
        }
    }
    for (r, s) in r.chunks_exact_mut(4).zip(sum.as_flattened().as_flattened()) {
        st4_s32(r.first_chunk_mut().unwrap(), vqshlq_n_s32::<1>(*s));
    }
    for (r, l) in r[96..].iter_mut().zip(last) {
        *r = l.saturating_mul(2);
    }
}

/// Both weights are factors on l >> 1, which takes one multiply each.
#[inline]
#[target_feature(enable = "neon")]
fn ol_best(r: &[i32; OL_LAGS], w1: &[i32; OL_LAGS], w2: Option<&[i32; OL_LAGS]>) -> usize {
    match w2 {
        Some(w2) => ol_best_of::<true>(r, w1, w2),
        None => ol_best_of::<false>(r, w1, w1),
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn ol_best_of<const NEAR: bool>(r: &[i32; OL_LAGS], w1: &[i32; OL_LAGS], w2: &[i32; OL_LAGS]) -> usize {
    // two chains: the lags 8 n to 8 n + 3 and the other four
    let mut best = [(vdupq_n_s32(i32::MIN), vdupq_n_s32(0)); 2];
    let four = |x: &[i32; OL_LAGS], j: usize| ld4_s32(x[j..j + 4].first_chunk().unwrap());
    let mut eight = |j: usize, at: [int32x4_t; 2]| {
        for i in 0..2 {
            // r is even: (r / 2 * w) >> 15 of the C in one step
            let mut l = vqdmulhq_s32(four(r, j + 4 * i), four(w1, j + 4 * i));
            if NEAR {
                l = vqdmulhq_s32(vaddq_s32(l, l), four(w2, j + 4 * i));
            }
            let m = vcgeq_s32(l, best[i].0);
            best[i] = (vmaxq_s32(l, best[i].0), vbslq_s32(m, at[i], best[i].1));
        }
    };
    let mut at = [vmovl_s16(ld4(at(&IOTA, 0))), vmovl_s16(ld4(at(&IOTA, 4)))];
    for j in (0..96).step_by(8) {
        eight(j, at);
        at = at.map(|v| vaddq_s32(v, vdupq_n_s32(8)));
    }
    // the last two lags once more in full vectors: a value met again changes nothing
    eight(OL_LAGS - 8, at.map(|v| vsubq_s32(v, vdupq_n_s32(6))));
    // the largest, and of equal ones the last
    let most = vdupq_n_s32(vmaxvq_s32(vmaxq_s32(best[0].0, best[1].0)));
    let of = |b: (int32x4_t, int32x4_t)| vandq_s32(b.1, vreinterpretq_s32_u32(vceqq_s32(b.0, most)));
    vmaxvq_s32(vmaxq_s32(of(best[0]), of(best[1]))) as usize
}

/// `convolve` for the closed-loop search. With x and h in blocks of eight, block
/// s of y is the sum of H(i) x(s - i), H(i) the 8 by 8 matrix of the taps around
/// 8i. The products of a pair of blocks come from one:
///   H(i) x(j) + H(j) x(i) = (H(i) + H(j)) (x(i) + x(j)) - H(i) x(i) - H(j) x(j)
/// 24 in all instead of 36. Sums in between may wrap.
#[inline]
#[target_feature(enable = "neon")]
fn convolve_exc(x: &Block, h: &Block, y: &mut Block) -> bool {
    // h comes doubled when the signal is not loud, and then may be too large to
    // add up: take it without the factor
    let (mut hv, mut xv) = ([vdupq_n_s16(0); 9], [vdupq_n_s16(0); 8]);
    let mut bits = vdupq_n_s16(0);
    for i in 0..8 {
        // the taps -8..64: the 15 around 8i in two vectors, one to spare
        hv[i + 1] = ld8(at(h, 8 * i));
        xv[i] = ld8(at(x, 8 * i));
        bits = vorrq_s16(bits, hv[i + 1]);
    }
    let even = 1 - (or8(bits) & 1);
    // largest |v[n]|, and largest |v[n]| + |v[m]| for n, m in the same place of
    // two blocks: what a sum of two blocks may reach
    let (mut one, mut two) = ([vdupq_n_u16(0); 2], [vdupq_n_u16(0); 2]);
    let mut l1 = vdupq_n_u32(0);
    for i in 0..8 {
        hv[i + 1] = vshlq_s16(hv[i + 1], vdupq_n_s16(-even as i16));
        for (k, v) in [hv[i + 1], xv[i]].into_iter().enumerate() {
            let v = vreinterpretq_u16_s16(vabsq_s16(v));
            two[k] = vmaxq_u16(two[k], vqaddq_u16(one[k], v));
            one[k] = vmaxq_u16(one[k], v);
            if k == 0 {
                l1 = vpadalq_u16(l1, v);
            }
        }
    }
    let l1 = (vaddvq_u32(l1) as i64) << even;
    if l1 * vmaxvq_u16(one[1]) as i64 >= QUIET || vmaxvq_u16(vmaxq_u16(two[0], two[1])) > 32767 {
        return false;
    }
    type Two = (int32x4_t, int32x4_t);
    /// Taps -7..=7 in lo:hi from -8 on, times c.
    #[inline]
    #[target_feature(enable = "neon")]
    fn block(lo: int16x8_t, hi: int16x8_t, c: int16x8_t) -> Two {
        let z = vdupq_n_s32(0);
        let s = mla8::<0>((z, z), hi, c);
        let t = mla8::<1>((z, z), vextq_s16::<7>(lo, hi), c);
        let s = mla8::<2>(s, vextq_s16::<6>(lo, hi), c);
        let t = mla8::<3>(t, vextq_s16::<5>(lo, hi), c);
        let s = mla8::<4>(s, vextq_s16::<4>(lo, hi), c);
        let t = mla8::<5>(t, vextq_s16::<3>(lo, hi), c);
        let s = mla8::<6>(s, vextq_s16::<2>(lo, hi), c);
        let t = mla8::<7>(t, vextq_s16::<1>(lo, hi), c);
        (vaddq_s32(s.0, t.0), vaddq_s32(s.1, t.1))
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn minus(a: Two, b: Two) -> Two {
        (vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1))
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn plus(a: Two, b: Two) -> Two {
        (vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1))
    }
    let zz = (vdupq_n_s32(0), vdupq_n_s32(0));
    let double = vdupq_n_s32(even);
    let mut own = [zz; 8];
    // all H(i) x(i) so far
    let mut sum = zz;
    macro_rules! out {
        ($s:literal: $($i:literal)*) => {
            own[$s] = block(hv[$s], hv[$s + 1], xv[$s]);
            sum = plus(sum, own[$s]);
            let mut t = minus(zz, sum);
            if $s % 2 == 0 {
                // the one without a partner, taken off with the others
                t = plus(t, plus(own[$s / 2], own[$s / 2]));
            }
            $(
                let p = block(vaddq_s16(hv[$i], hv[$s - $i]), vaddq_s16(hv[$i + 1], hv[$s - $i + 1]), vaddq_s16(xv[$i], xv[$s - $i]));
                t = plus(t, p);
            )*
            let t = (vshlq_s32(t.0, double), vshlq_s32(t.1, double));
            st8(at_mut(y, 8 * $s), vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(t.0), t.1));
        };
    }
    out!(0: );
    out!(1: 0);
    out!(2: 0);
    out!(3: 0 1);
    out!(4: 0 1);
    out!(5: 0 1 2);
    out!(6: 0 1 2);
    out!(7: 0 1 2 3);
    true
}

/// Four lags in one pass: block by block each excitation is made from the one
/// before without going through memory.
#[inline]
#[target_feature(enable = "neon")]
fn norm_corr_4<const SUMS: bool>(f: &Block, to: &mut Block, xn: &Block, h: &Block, next: &[i16; 4], s: &mut Sums4) {
    let (mut xy, mut yy) = ([vdupq_n_s64(0); 4], [vdupq_n_u64(0); 4]);
    let mut e = [vdupq_n_s16(0); 4];
    let g = ld4(next);
    for (((f, to), xn), h) in f.chunks_exact(8).zip(to.chunks_exact_mut(8)).zip(xn.chunks_exact(8)).zip(h.chunks_exact(8)) {
        let (x, h) = (ld8(at(xn, 0)), ld8(at(h, 0)));
        let mut v = ld8(at(f, 0));
        macro_rules! lag {
            ($i:literal) => {
                if SUMS {
                    let t = vmlal_high_s16(vmull_s16(vget_low_s16(x), vget_low_s16(v)), x, v);
                    let u = vmlal_high_s16(vmull_s16(vget_low_s16(v), vget_low_s16(v)), v, v);
                    xy[$i] = vpadalq_s32(xy[$i], t);
                    yy[$i] = vpadalq_u32(yy[$i], vreinterpretq_u32_s32(u));
                }
                let w = vqaddq_s16(vqdmulhq_lane_s16::<$i>(h, g), vextq_s16::<7>(e[$i], v));
                e[$i] = v;
                v = w;
            };
        }
        lag!(0);
        lag!(1);
        lag!(2);
        lag!(3);
        st8(at_mut(to, 0), v);
    }
    if SUMS {
        let xy = vcombine_s32(vmovn_s64(vpaddq_s64(xy[0], xy[1])), vmovn_s64(vpaddq_s64(xy[2], xy[3])));
        st4_s32(&mut s.0, vaddq_s32(vshlq_n_s32::<1>(xy), vdupq_n_s32(1)));
        let y = int64x2x2_t(vreinterpretq_s64_u64(vpaddq_u64(yy[0], yy[1])), vreinterpretq_s64_u64(vpaddq_u64(yy[2], yy[3])));
        st4_s64(&mut s.1, y);
    }
}

/// The four tracks of a subframe: x[4 * i + t].
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn tracks(x: &[i16; L_SUBFR]) -> [(int16x8_t, int16x8_t); 4] {
    let (a, b) = (ld8x4(at(x, 0)), ld8x4(at(x, 32)));
    [(a.0, b.0), (a.1, b.1), (a.2, b.2), (a.3, b.3)]
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn narrow(lo: uint32x4_t, hi: uint32x4_t) -> uint16x8_t {
    vuzp1q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi))
}

#[inline]
#[target_feature(enable = "neon")]
fn pitch_gains_below(pairs: &[i16], gain: i16) -> usize {
    let g = vdupq_n_s16(gain);
    let mut n = vdupq_n_s16(0);
    let c = pairs.chunks_exact(16);
    let tail = c.remainder().iter().step_by(2).filter(|&&p| gain > p).count();
    for p in c {
        let p = vuzp1q_s16(ld8(at(p, 0)), ld8(at(p, 8)));
        n = vsubq_s16(n, vreinterpretq_s16_u16(vcgtq_s16(g, p)));
    }
    vaddvq_s16(n) as usize + tail
}

/// How far apart the errors of `gain_search_in` may be in floating point and still
/// be in the wrong order, in units of the exact ones. With factors of the pairs f
/// = c / 2048, at most 2^14, one value is wrong by at most
/// - 59 for the five factors rounded to 24 bits, 2^-11 each, times pitch^2 (up to
///   13760), pitch (21234), code (32767, twice) and pitch * code (21234),
/// - 32 for f2 code + f3, up to 2^15 with an error of 2^-10, times code,
/// - 16, 32, 32 and 64 for the sums after each further term, which stay below
///   2^29, 2^30, 2^30 and 2^31,
/// - 3 for what the exact one leaves out: the product of the low parts and the
///   bits it shifts out,
///
/// together 238. Twice that, and 64 for the rounding of the limit itself.
const NEAR: f32 = (2 * 238 + 64) as f32;

/// All the errors in floating point, where a multiplication costs what an addition
/// does; then the exact ones of those too near to the least to tell. There is
/// none but the least itself 24 times out of 25.
#[inline]
#[target_feature(enable = "neon")]
fn gain_search_in(t: &GainTable, first: usize, size: usize, c: &[i32; 5], gcode0: i16) -> usize {
    debug_assert!(c.iter().all(|c| c.unsigned_abs() <= 1 << 25));
    gain_search_by(t, first, size, c.map(|c| vdupq_n_f32(c as f32)), || *c, gcode0)
}
/// `Kernels::gain_index`: `gain_common` without leaving the vector registers.
#[inline]
#[target_feature(enable = "neon")]
fn gain_index(t: &GainTable, first: usize, size: usize, sums: &[i32; 3], g: &[i16; 4], q: i16, gcode0: i16) -> usize {
    static BIAS: [i32; 4] = [30 - 3, 30 - 8, 30 - 7, -1000];
    static TIMES: [i32; 4] = [2, 1, 1, 0];
    static MINUS: [i32; 4] = [0, -1, 0, 0];
    // no sum is 0
    let l = ld4_s32(&[sums[0], sums[1], sums[2], 1]);
    let n = vclsq_s32(l);
    let l = vshlq_s32(l, n);
    let l = vbslq_s32(vreinterpretq_u32_s32(ld4_s32(&MINUS)), vqnegq_s32(l), l);
    let max = vmlaq_n_s32(vsubq_s32(ld4_s32(&BIAS), n), ld4_s32(&TIMES), q as i32);
    let g = [g[0], g[2].saturating_neg(), g[1], g[3]].map(i32::from);
    let g = ld4_s32(&g);
    let max_g = vsubq_s32(vcombine_s32(vget_high_s32(g), vget_high_s32(g)), vdupq_n_s32(13));
    let most = vdupq_n_s32(vmaxvq_s32(vmaxq_s32(max, max_g)) + 6);
    // to the right by as much as an exponent is below the largest, and 2 and 4 more
    let least = vdupq_n_s32(-35);
    let c = vshlq_s32(vandq_s32(l, vdupq_n_s32(!0xffff)), vmaxq_s32(vsubq_s32(max, most), least));
    let c_g = vshlq_s32(vshlq_n_s32::<16>(g), vmaxq_s32(vsubq_s32(max_g, most), least));
    let (f, f_g) = (vcvtq_f32_s32(c), vcvtq_f32_s32(c_g));
    let f = [vdupq_laneq_f32::<0>(f_g), vdupq_laneq_f32::<1>(f_g), vdupq_laneq_f32::<0>(f), vdupq_laneq_f32::<1>(f), vdupq_laneq_f32::<2>(f)];
    let exact = || [vgetq_lane_s32::<0>(c_g), vgetq_lane_s32::<1>(c_g), vgetq_lane_s32::<0>(c), vgetq_lane_s32::<1>(c), vgetq_lane_s32::<2>(c)];
    gain_search_by(t, first, size, f, exact, gcode0)
}
/// `gain_search_in` with the factors as floats in all lanes, and `exact` for the integers.
#[inline]
#[target_feature(enable = "neon")]
fn gain_search_by(t: &GainTable, first: usize, size: usize, f: [float32x4_t; 5], exact: impl Fn() -> [i32; 5], gcode0: i16) -> usize {
    debug_assert!(gcode0 >= 0);
    // everything times 2048
    let f2 = vmulq_n_f32(f[2], 1.0 / 32768.0);
    // 0 <= x < 2^16 below the exponent of 2^23 is 2^23 + x
    let (e23, two23) = (vdupq_n_s16(0x4b00), vdupq_n_f32(8388608.0));
    let float = |x: int16x8_t| {
        let (l, h) = (vreinterpretq_f32_s16(vzip1q_s16(x, e23)), vreinterpretq_f32_s16(vzip2q_s16(x, e23)));
        [vsubq_f32(l, two23), vsubq_f32(h, two23)]
    };
    let (pitch, code): (&[i16; 64], &[i16; 64]) = (at(&t.pitch, first), at(&t.code, first));
    let (pitch_f, pitch2_f): (&[f32; 64], &[f32; 64]) = (atf(&t.pitch_f, first), atf(&t.pitch2_f, first));
    let mut e = [vdupq_n_f32(f32::INFINITY); 16];
    let mut min = [vdupq_n_f32(f32::INFINITY); 2];
    for o in (0..size.min(64)).step_by(8) {
        let gc = vqrdmulhq_n_s16(ld8(at(code, o)), gcode0);
        let gpc = float(vqrdmulhq_s16(gc, ld8(at(pitch, o))));
        let gc = float(gc);
        for i in 0..2 {
            let (gp, gp2) = (ld4f(atf(pitch_f, o + 4 * i)), ld4f(atf(pitch2_f, o + 4 * i)));
            let s = vfmaq_f32(vmulq_f32(gpc[i], f[4]), gp2, f[0]);
            let s = vfmaq_f32(s, gp, f[1]);
            let s = vfmaq_f32(s, vfmaq_f32(f[3], gc[i], f2), gc[i]);
            e[o / 4 + i] = s;
            min[i] = vminq_f32(min[i], s);
        }
    }
    let limit = vdupq_n_f32(vminvq_f32(vminq_f32(min[0], min[1])) + 2048.0 * NEAR);
    let near = |i: usize| vreinterpretq_u16_u32(vcleq_f32(e[i], limit));
    let bytes = |i: usize| {
        let (a, b) = (vuzp1q_u16(near(i), near(i + 1)), vuzp1q_u16(near(i + 2), near(i + 3)));
        let m = vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        vandq_u8(m, vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201)))
    };
    let m = vpaddq_u8(vpaddq_u8(bytes(0), bytes(4)), vpaddq_u8(bytes(8), bytes(12)));
    let mut m = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(m, m)));
    let i = m.trailing_zeros() as usize;
    if m & (m - 1) == 0 {
        return i;
    }
    let (c, mut best) = (gain_factors(&exact()), (i32::MAX, i));
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        let e = gain_error(pitch[i % 64], code[i % 64], &c, gcode0);
        if e < best.0 {
            best = (e, i);
        }
        m &= m - 1;
    }
    best.1
}

/// Eight pairs at a time. Every factor has 16 bits; the 32-bit sums wrap, like
/// those of the scalar version, so the order of the terms is free.
#[inline]
#[target_feature(enable = "neon")]
fn gain_search(pairs: &[i16], c: &[(i16, i16); 5], gcode0: i16) -> usize {
    let hi = [c[0].0, c[1].0, c[2].0, c[3].0, c[4].0, 0, 0, 0];
    let lo = [c[0].1, c[1].1, c[2].1, c[3].1, c[4].1, 0, 0, 0];
    let (hi, lo) = (ld8(&hi), ld8(&lo));
    let z = (vdupq_n_s32(0), vdupq_n_s32(0));
    let mut min = (vdupq_n_s32(i32::MAX), vdupq_n_s32(i32::MAX));
    let mut idx = z;
    // index of the pair in each lane
    let (mut i0, mut i1) = (vmovl_s16(ld4(at(&IOTA, 0))), vmovl_s16(ld4(at(&IOTA, 4))));
    let eight = vdupq_n_s32(8);
    for p in pairs.chunks_exact(16) {
        let (u, v) = (ld8(at(p, 0)), ld8(at(p, 8)));
        let gp = vuzp1q_s16(u, v);
        let gc = vqrdmulhq_n_s16(vuzp2q_s16(u, v), gcode0);
        let gp2 = vqrdmulhq_s16(gp, gp);
        let gpc = vqrdmulhq_s16(gc, gp);
        let gc2 = vqdmulhq_s16(gc, gc);
        let gc2_lo = vandq_s16(vmulq_s16(gc, gc), vdupq_n_s16(0x7fff));
        let sum = |c: int16x8_t| {
            let s = mla8::<1>(mla8::<0>(z, gp2, c), gp, c);
            mla8::<4>(mla8::<3>(mla8::<2>(s, gc2, c), gc, c), gpc, c)
        };
        let (l, h, t) = (sum(lo), sum(hi), mla8::<2>(z, gc2_lo, hi));
        let total = |l: int32x4_t, h: int32x4_t, t: int32x4_t| vsraq_n_s32::<12>(vshlq_n_s32::<1>(h), vsraq_n_s32::<2>(vshlq_n_s32::<1>(l), t));
        let e = (total(l.0, h.0, t.0), total(l.1, h.1, t.1));
        let w = (vcgtq_s32(min.0, e.0), vcgtq_s32(min.1, e.1));
        idx = (vbslq_s32(w.0, i0, idx.0), vbslq_s32(w.1, i1, idx.1));
        min = (vminq_s32(min.0, e.0), vminq_s32(min.1, e.1));
        (i0, i1) = (vaddq_s32(i0, eight), vaddq_s32(i1, eight));
    }
    // the first of the lanes that hold the least error
    let m = vdupq_n_s32(vminvq_s32(vminq_s32(min.0, min.1)));
    let none = vdupq_n_s32(i32::MAX);
    let a = vbslq_s32(vceqq_s32(min.0, m), idx.0, none);
    let b = vbslq_s32(vceqq_s32(min.1, m), idx.1, none);
    vminvq_s32(vminq_s32(a, b)) as usize
}
