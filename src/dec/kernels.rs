//! The decoder's inner loops. Every default method is the scalar reference;
//! `Neon` overrides them with the same results (lab/src/bin/fuzz_kernels.rs).

use super::code::Track;
use super::dtx::L_FRAME;
use super::lpc::L_MEANBUF;
use super::ops::*;
use super::{Order, Packed, FRAME, STORAGE_MAX};
use crate::simd::{keep_branch, Scalar};
use crate::tables::{DEC_FIR_6K_7K, FIR_7K, FIR_UP, INTER4_2};

pub const M: usize = 16;
pub const M16K: usize = 20;
pub const L_SUBFR: usize = 64;
pub const L_SUBFR16K: usize = 80;
/// Samples before the current subframe that the long-term predictor may read.
pub const EXC_PAST: usize = 231 + 17;

/// Second-order IIR memory: the last two outputs in 32 bits, two inputs.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Hp {
    pub y1: i32,
    pub y2: i32,
    pub x0: i16,
    pub x1: i16,
}
impl Hp {
    const INIT: Self = Self { y1: 0, y2: 0, x0: 0, x1: 0 };
}

/// Memory of the filters from the excitation to 12.8 kHz speech.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LowBand {
    /// The last outputs of 1/A(z), 28 bits. The C keeps them as hi:lo with 12
    /// low bits; with Y = hi * 4096 + lo its two sums are one exact 64-bit sum.
    pub syn: [i32; M],
    pub deemph: i16,
    pub hp50: Hp,
    pub hp400: Hp,
}
impl LowBand {
    pub const INIT: Self = Self { syn: [0; M], deemph: 0, hp50: Hp::INIT, hp400: Hp::INIT };
}

/// Everything behind 1/A(z), sample by sample, so that the four recursions
/// overlap: de-emphasis, 50 Hz and 400 Hz high pass. The rare saturations are
/// branches to keep them out of the recursions' latency.
#[derive(Clone, Copy)]
pub(crate) struct LowTail {
    y: i64,
    h: Hp,
    g: Hp,
}
impl LowTail {
    #[inline(always)]
    pub fn new(m: &LowBand) -> Self {
        Self { y: m.deemph as i64, h: m.hp50, g: m.hp400 }
    }
    #[inline(always)]
    pub fn save(&self, m: &mut LowBand) {
        m.deemph = self.y as i16;
        m.hp50 = self.h;
        m.hp400 = self.g;
    }
    /// Returns the outputs of the 50 Hz and of the 400 Hz high pass.
    #[inline(always)]
    pub fn step(&mut self, syn: i32) -> (i16, i16) {
        // `deemphasis_32`. The C first saturates syn << 7 to 32 bits: where that
        // does anything the result is past 16 bits with or without it.
        let mut y = (((syn as i64) << 7) + 0x4000 + self.y * 22282) >> 15;
        if y != y as i16 as i64 {
            keep_branch();
            y = if y < 0 { -32768 } else { 32767 };
        }
        self.y = y;

        // the inputs' part is a multiple of the divisor: one shift for all
        let m = &mut self.h;
        let d = y as i32 - 2 * m.x0 as i32 + m.x1 as i32;
        let l = ((8192 + 16211 * m.y1 as i64 - 8021 * m.y2 as i64 + d as i64 * (8106 << 14)) >> 14) as i32;
        (m.x1, m.x0) = (m.x0, y as i16);
        m.y2 = m.y1;
        m.y1 = l.wrapping_shl(1);
        if l.wrapping_shl(2) >> 2 != l {
            keep_branch();
            m.y1 = if l < 0 { i32::MIN >> 1 } else { i32::MAX >> 1 };
        }
        let o50 = ((l as i64 + 0x1000) >> 13).clamp(-32768, 32767) as i16;

        let m = &mut self.g;
        let d = o50 as i32 - 2 * m.x0 as i32 + m.x1 as i32;
        let l = ((8192 + 29280 * m.y1 as i64 - 14160 * m.y2 as i64 + d as i64 * (3660 << 13)) >> 13) as i32;
        (m.x1, m.x0) = (m.x0, o50);
        m.y2 = m.y1;
        m.y1 = l >> 1;
        (o50, (l.wrapping_add(0x8000) >> 16) as i16)
    }
}

/// What the synthesis of the low band puts out at 12.8 kHz.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct LowOut {
    /// Of the 50 Hz filter, behind the last 24 of the frame before.
    pub o50: [i16; 24 + L_FRAME],
    /// Of the 400 Hz filter behind it.
    pub o400: [[i16; L_SUBFR]; 4],
}
impl LowOut {
    pub const ZERO: Self = Self { o50: [0; 24 + L_FRAME], o400: [[0; L_SUBFR]; 4] };
}

/// The last inputs of the filters behind the high band: of the 6-7 kHz band pass, and
/// of the low pass of 23.85.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HighMem {
    pub band: [i16; 30],
    pub low: [i16; 30],
}
impl HighMem {
    pub const INIT: Self = Self { band: [0; 30], low: [0; 30] };
}

/// Samples to scale when the excitation gets a new exponent: what is left of the
/// past for the next subframe, and this one.
pub const L_SCALE: usize = EXC_PAST + 8;

/// x / 2^n, rounded, for n in 0..=15.
#[inline(always)]
fn shr_round(x: i16, n: i16) -> i16 {
    ((x as i32 + ((1 << n) >> 1)) >> n) as i16
}

/// `phase_dispersion`: the impulse response for much dispersion or for little.
#[inline(always)]
pub fn impulse(much: bool) -> &'static [i16; L_SUBFR] {
    if much {
        &crate::tables::PH_IMP_LOW
    } else {
        &crate::tables::PH_IMP_MID
    }
}

/// The two of [`impulse`], each twice, one after the other: each turn of a
/// response is a piece of that.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
static TWICE: [[i16; 2 * L_SUBFR]; 2] = [twice(&crate::tables::PH_IMP_MID), twice(&crate::tables::PH_IMP_LOW)];
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const fn twice(h: &[i16; L_SUBFR]) -> [i16; 2 * L_SUBFR] {
    let mut t = [0; 2 * L_SUBFR];
    let mut i = 0;
    while i < t.len() {
        t[i] = h[i % L_SUBFR];
        i += 1;
    }
    t
}
/// [`impulse`] turned by `i` samples.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
pub fn impulse_turned(much: bool, i: usize) -> &'static [i16; L_SUBFR] {
    TWICE[much as usize][L_SUBFR - i..].first_chunk().unwrap()
}

pub const PIT_SHARP: i16 = 27853;

pub trait Kernels: Copy {
    /// The bits of a storage frame in codec order. What an earlier, longer frame
    /// left behind the last one stays.
    #[inline(always)]
    fn unpack(self, o: &Order, frame: &[u8; STORAGE_MAX], bits: &mut Packed) {
        for (i, (from, mask)) in o.from[..o.len].chunks(8).zip(o.mask.chunks(8)).enumerate() {
            let mut v = 0u32;
            for (&f, &m) in from.iter().zip(mask) {
                let f = f as usize - if f < 48 { 0 } else { 3 };
                v = v << 1 | (frame[f] & m != 0) as u32;
            }
            let rest = 8 - from.len();
            bits[i] = (v << rest) as u8 | bits[i] & ((1 << rest) - 1) as u8;
        }
    }
    /// `lpc::dpisf_46b`
    #[inline(always)]
    fn dpisf_46b(self, ind: &[i16; 7], past: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) -> [i16; M] {
        super::lpc::dpisf_46b(ind, past, buf)
    }
    /// `lpc::dpisf_36b`
    #[inline(always)]
    fn dpisf_36b(self, ind: &[i16; 5], past: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) -> [i16; M] {
        super::lpc::dpisf_36b(ind, past, buf)
    }
    /// `lpc::isf_isp` for order 16, not in place.
    #[inline(always)]
    fn isps_of(self, isf: &[i16; M]) -> [i16; M] {
        let mut isp = *isf;
        super::lpc::isf_isp(&mut isp);
        isp
    }
    /// ISPs of the last frame and of this one to one LP filter per subframe.
    #[inline(always)]
    fn interpolate_isp(self, old: &[i16; M], new: &[i16; M], az: &mut [[i16; M + 1]; 4]) {
        super::lpc::interpolate_isp(old, new, az)
    }
    /// 6.60: ISFs of the last frame and of this one to the high-band filters.
    #[inline(always)]
    fn high_filters(self, old: &[i16; M], new: &[i16; M], ap: &mut [[i16; M16K + 1]; 4]) {
        super::lpc::high_filters(old, new, ap)
    }
    /// The four tracks of a code vector to samples: 512 per pulse.
    #[inline(always)]
    fn spread(self, tracks: &[Track; 4], code: &mut [i16; L_SUBFR]) {
        for (i, c) in code.iter_mut().enumerate() {
            *c = (((tracks[i % 4] >> (i / 4 * 4)) & 15) as i16 - 8) * 512;
        }
    }
    /// Phase dispersion of a code vector, much of it or little.
    #[inline(always)]
    fn disperse(self, code: &mut [i16; L_SUBFR], much: bool) {
        super::code::disperse(code, much)
    }
    /// Sum of (x[i] >> 2)^2.
    #[inline(always)]
    fn energy_quarter(self, x: &[i16; L_SUBFR]) -> i64 {
        super::code::energy_quarter(x)
    }
    /// The pitch enhancer of the two lowest modes: x / 8 * sharp * gain / 2, rounded.
    #[inline(always)]
    fn add_energies(self, x: &mut [i16; L_SUBFR], y: &[i16; L_SUBFR]) -> [i64; 2] {
        for (x, &y) in x.iter_mut().zip(y) {
            *x = add(*x, y);
        }
        [self.energy_quarter(x), self.energy_quarter(y)]
    }
    #[inline(always)]
    fn sharpen_pitch(self, x: &[i16; L_SUBFR], sharp: i16, gain: i16) -> [i16; L_SUBFR] {
        x.map(|v| round(l_mult(mult(((v as i32 + 4) >> 3) as i16, sharp), gain) >> 1))
    }
    /// x * g, g in Q13.
    #[inline(always)]
    fn scale_by(self, x: &mut [i16; L_SUBFR], g: i16) {
        for v in x {
            *v = hi(shl32(*v as i32 * g as i32, 3));
        }
    }
    /// Sum of x[i]^2.
    #[inline(always)]
    fn energy(self, x: &[i16]) -> i64 {
        x.iter().map(|&v| (v as i32 * v as i32) as i64).sum()
    }
    /// x * 2^exp, rounded and saturated; `exp` is -15..=15.
    #[inline(always)]
    fn scale_exc(self, x: &mut [i16; L_SCALE], exp: i16) {
        for v in x {
            *v = if exp >= 0 { sat16((*v as i32) << exp) } else { shr_round(*v, -exp) };
        }
    }
    /// Sum of (x[i] / 2^q, rounded)^2; `q` is 0..=15.
    #[inline(always)]
    fn energy_scaled(self, x: &[i16; L_FRAME], q: i16) -> i64 {
        x.iter().map(|&v| shr_round(v, q) as i32).map(|v| (v * v) as i64).sum()
    }
    /// Sum of (x[i] / 8, rounded)^2: each at most 2^24, all of them 2^30.
    #[inline(always)]
    fn energy_eighth(self, x: &[i16; L_SUBFR]) -> i32 {
        x.iter().map(|&v| (v as i32 + 4) >> 3).map(|v| v * v).sum()
    }
    /// Sum of x[i] * x[i + 1].
    #[inline(always)]
    fn lag1(self, x: &[i16; L_SUBFR]) -> i64 {
        x.windows(2).map(|w| (w[0] as i32 * w[1] as i32) as i64).sum()
    }
    /// 1/A(z) in double precision, history in the first 16 of hi and lo.
    #[inline(always)]
    fn syn_filt_32(self, a: &[i16; M + 1], e: &[i32; L_SUBFR], hi: &mut [i16; M + L_SUBFR], lo: &mut [i16; M + L_SUBFR]) {
        syn_filt_32_scaled(a, 0, e, hi, lo)
    }
    /// Excitation to 12.8 kHz speech: 1/A(z), de-emphasis and 50 Hz high pass to
    /// `o50` behind its 24 samples of history, the 400 Hz high pass of that to
    /// `o400`, and `up_samp` of `o50` to `out`.
    #[inline(always)]
    fn low_band(
        self,
        a: &[i16; M + 1],
        e: &[i32; L_SUBFR],
        m: &mut LowBand,
        o50: &mut [i16; 24 + L_SUBFR],
        o400: &mut [i16; L_SUBFR],
        out: &mut [i16; L_SUBFR16K],
    ) {
        low_band_scaled(a, 0, e, m, o50.last_chunk_mut().unwrap(), o400);
        self.up_samp(out, o50)
    }
    /// `low_band` for the four subframes of a frame, whose excitation is given in
    /// 16 bits with an exponent of 0..=8. `loud`: 0 or what the frame before left there,
    /// only a hint for the speed.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn low_frame(
        self,
        a: &[[i16; M + 1]; 4],
        exc: &[[i16; L_SUBFR]; 4],
        q: &[i16; 4],
        m: &mut LowBand,
        o: &mut LowOut,
        out: &mut [i16; FRAME],
        _loud: &mut u8,
    ) {
        subframes(self, 0, a, exc, q, m, &mut o.o50, &mut o.o400, out)
    }
    /// Long-term prediction with 1/4 resolution: 65 samples at `exc[EXC_PAST..]`
    /// from `src` on, in place. The caller keeps `src + 47 <= EXC_PAST`.
    #[inline(always)]
    fn pred_lt4(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
        let c = &INTER4_2[phase & 3];
        for n in 0..=L_SUBFR {
            let mut s = 0x2000i32;
            for k in 0..32 {
                s = s.wrapping_add(exc[src + n + k] as i32 * c[k] as i32);
            }
            exc[EXC_PAST + n] = sat16(s >> 14);
        }
    }
    /// Low-pass of the adaptive codebook: 0.18, 0.64, 0.18. The taps add up to
    /// 2^15: neither the sum nor the rounding overflows.
    #[inline(always)]
    fn ltp_filter(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1]) {
        let mut f = [0i16; L_SUBFR];
        for (f, w) in f.iter_mut().zip(exc[EXC_PAST - 1..].windows(3)) {
            let l = (w[0] as i32 + w[2] as i32) * 5898 + w[1] as i32 * 20972;
            *f = ((l + 0x4000) >> 15) as i16;
        }
        exc[EXC_PAST..EXC_PAST + L_SUBFR].copy_from_slice(&f);
    }
    /// exc = code * gain_code + exc * gain_pit. Returns the OR of the magnitudes.
    #[inline(always)]
    fn mix_exc(self, exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], gain_code: i16, gain_pit: i16) -> i32 {
        let mut max = 0;
        for (e, &c) in exc.iter_mut().zip(code) {
            let l = l_mac(shl32(l_mult(c, gain_code), 5), *e, gain_pit);
            *e = round(shl32(l, 1));
            max |= e.saturating_abs();
        }
        max as i32
    }
    /// The same after code[i] -= tmp * (code[i - 1] + code[i + 1]).
    #[inline(always)]
    fn enhance_exc(self, exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], tmp: i16, gain_code: i16, gain_pit: i16) {
        let mut c2 = [0i16; L_SUBFR];
        for i in 0..L_SUBFR {
            let p = if i > 0 { code[i - 1] } else { 0 };
            let n = if i + 1 < L_SUBFR { code[i + 1] } else { 0 };
            c2[i] = round(l_msu(deposit_h(code[i]), p.wrapping_add(n), tmp));
        }
        self.mix_exc(exc, &c2, gain_code, gain_pit);
    }
    #[inline(always)]
    fn preemph(self, x: &mut [i16; L_SUBFR], mu: i16) {
        for i in (1..L_SUBFR).rev() {
            x[i] = round(l_msu(deposit_h(x[i]), x[i - 1], mu));
        }
    }
    /// The fixed codebook's filters: `preemph`, then the pitch sharpened. Returns the energy.
    #[inline(always)]
    fn shape_code(self, x: &mut [i16; L_SUBFR], mu: i16, lag: usize) -> i64 {
        self.preemph(x, mu);
        super::code::pitch_sharp(x, lag, PIT_SHARP);
        self.energy(x)
    }
    /// 1/A(z) of order `m` (16 or 20) in place, memory = last `m` outputs.
    #[inline(always)]
    fn wb_syn_filt(self, a: &[i16; M16K + 1], m: usize, x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
        wb_syn_filt_scaled(a, 0, m, x, mem)
    }
    /// The same for the four subframes of a frame, one after the other.
    #[inline(always)]
    fn wb_syn_frame(self, a: &[[i16; M16K + 1]; 4], m: usize, x: &mut [[i16; L_SUBFR16K]; 4], mem: &mut [i16; M16K]) {
        for (a, x) in a.iter().zip(x) {
            self.wb_syn_filt(a, m, x, mem);
        }
    }
    /// Keeps 6 to 7 kHz of the high band of a frame and adds it to the output.
    #[inline(always)]
    fn high_add(self, hf: &[[i16; L_SUBFR16K]; 4], mem: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
        high_add(self, hf, mem, low_pass, out)
    }
    /// 6-7 kHz band pass, history of 30 samples in front of x.
    #[inline(always)]
    fn band_pass(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        for (n, o) in out.iter_mut().enumerate() {
            let mut l = 0x4000 - ((x[n + 30] as i32) << 5);
            for k in 0..30 {
                l = l.wrapping_add(x[n + k] as i32 * DEC_FIR_6K_7K[k] as i32);
            }
            *o = (l >> 15) as i16;
        }
    }
    /// 7 kHz low pass, history of 30 samples in front of x. The outer pair is
    /// added in 16 bits, as in the C.
    #[inline(always)]
    fn low_pass_7k(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        for (n, o) in out.iter_mut().enumerate() {
            let mut l = 0x4000 + x[n].wrapping_add(x[n + 30]) as i32 * FIR_7K[0] as i32;
            for k in 1..30 {
                l = l.wrapping_add(x[n + k] as i32 * FIR_7K[k] as i32);
            }
            *o = (l >> 15) as i16;
        }
    }
    /// 12.8 -> 16 kHz, history of 24 samples in front of x.
    #[inline(always)]
    fn up_samp(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 24 + L_SUBFR]) {
        for (j, o) in out.chunks_exact_mut(5).enumerate() {
            let x: &[i16] = &x[4 * j + 1..];
            o[0] = x[11];
            for (f, c) in FIR_UP.iter().enumerate() {
                let s = c.iter().zip(&x[f..]).fold(0x2000i32, |s, (&c, &x)| s.wrapping_add(c as i32 * x as i32));
                o[f + 1] = sat16(s >> 14);
            }
        }
    }
    #[inline(always)]
    fn noise_fill(self, x: &mut [i16; L_SUBFR16K], seed: &mut i16) {
        for v in x {
            *v = noise(seed) >> 3;
        }
    }
    /// `noise_fill` of a frame; the energies of it and of the excitation / 8, rounded.
    #[inline(always)]
    fn high_noise(self, exc: &[[i16; L_SUBFR]; 4], hf: &mut [[i16; L_SUBFR16K]; 4], seed: &mut i16) -> [[i32; 2]; 4] {
        core::array::from_fn(|i| {
            self.noise_fill(&mut hf[i], seed);
            [self.energy(&hf[i]) as i32, self.energy_eighth(&exc[i])]
        })
    }
    /// 2 * energy + 1, saturated, and 2 * `lag1` + 1 modulo 2^32.
    #[inline(always)]
    fn tilts(self, x: &[[i16; L_SUBFR]; 4]) -> [[i32; 2]; 4] {
        core::array::from_fn(|i| [(self.energy(&x[i]) * 2 + 1).min(MAX_32 as i64) as i32, (self.lag1(&x[i]) * 2 + 1) as i32])
    }
    /// The high band but for 6.60: noise by `gains` of its and the excitation's energies
    /// (see `high_noise`, `high_gains`), through the filters `a` of order 16 with memory
    /// `mem`, and what `high_add` does. No noise is past 13 bits.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn high_frame(
        self,
        exc: &[[i16; L_SUBFR]; 4],
        seed: &mut i16,
        gains: impl FnOnce([[i32; 2]; 4]) -> ([[i16; 2]; 4], [bool; 4]),
        a: &[[i16; M16K + 1]; 4],
        mem: &mut [i16; M16K],
        add: &mut HighMem,
        low_pass: bool,
        out: &mut [i16; FRAME],
    ) {
        high_frame(self, exc, seed, gains, a, mem, add, low_pass, out)
    }
    /// The noise by two gains >= 0, twice that if `double`.
    #[inline(always)]
    fn high_gains(self, hf: &mut [[i16; L_SUBFR16K]; 4], g: &[[i16; 2]; 4], double: [bool; 4]) {
        for (i, hf) in hf.iter_mut().enumerate() {
            for v in hf {
                *v = shl16(mult(mult(*v, g[i][0]), g[i][1]), double[i] as i16);
            }
        }
    }
}

/// `Kernels::high_frame`, step by step.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn high_frame<K: Kernels>(
    k: K,
    exc: &[[i16; L_SUBFR]; 4],
    seed: &mut i16,
    gains: impl FnOnce([[i32; 2]; 4]) -> ([[i16; 2]; 4], [bool; 4]),
    a: &[[i16; M16K + 1]; 4],
    mem: &mut [i16; M16K],
    add: &mut HighMem,
    low_pass: bool,
    out: &mut [i16; FRAME],
) {
    let mut hf = [[0i16; L_SUBFR16K]; 4];
    let (g, double) = gains(k.high_noise(exc, &mut hf, seed));
    k.high_gains(&mut hf, &g, double);
    k.wb_syn_frame(a, M, &mut hf, mem);
    k.high_add(&hf, add, low_pass, out);
}

/// `Kernels::syn_filt_32` for a[] halved `scale` times (a[0] = 4096 >> scale),
/// as `isp_az` leaves the filter of a peaky comfort-noise spectrum. Too rare for
/// a SIMD version.
pub fn syn_filt_32_scaled(a: &[i16; M + 1], scale: i16, e: &[i32; L_SUBFR], hi: &mut [i16; M + L_SUBFR], lo: &mut [i16; M + L_SUBFR]) {
    for n in 0..L_SUBFR {
        let (mut h, mut l) = (0i32, 0i32);
        for k in 1..=M {
            h = h.wrapping_sub(hi[M + n - k] as i32 * a[k] as i32);
            l = l.wrapping_sub(lo[M + n - k] as i32 * a[k] as i32);
        }
        let s = (l >> 11).wrapping_add(e[n]).wrapping_add(h.wrapping_shl(1));
        let r = shl32(s, 3 + scale);
        hi[M + n] = (r >> 16) as i16;
        lo[M + n] = ((r >> 4) & 0xfff) as i16;
    }
}
/// `Kernels::low_band` for the same.
pub fn low_band_scaled(a: &[i16; M + 1], scale: i16, e: &[i32; L_SUBFR], m: &mut LowBand, o50: &mut [i16; L_SUBFR], o400: &mut [i16; L_SUBFR]) {
    let (mut hi, mut lo) = ([0i16; M + L_SUBFR], [0i16; M + L_SUBFR]);
    for ((h, l), &y) in hi.iter_mut().zip(&mut lo).zip(&m.syn) {
        (*h, *l) = ((y >> 12) as i16, (y & 0xfff) as i16);
    }
    syn_filt_32_scaled(a, scale, e, &mut hi, &mut lo);
    let y = |n: usize| (hi[n] as i32) << 12 | lo[n] as i32;
    let mut t = LowTail::new(m);
    for n in 0..L_SUBFR {
        (o50[n], o400[n]) = t.step(y(M + n));
    }
    t.save(m);
    m.syn = core::array::from_fn(|i| y(L_SUBFR + i));
}
/// `Kernels::wb_syn_filt` for the same, `scale` <= 4.
pub fn wb_syn_filt_scaled(a: &[i16; M16K + 1], scale: i16, m: usize, x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
    let mut y = [0i16; M16K + L_SUBFR16K];
    y[..M16K].copy_from_slice(mem);
    for n in 0..L_SUBFR16K {
        let mut l = -((x[n] as i32) << (11 - scale));
        for k in 1..=m.min(M16K) {
            l = l.wrapping_add(y[M16K + n - k] as i32 * a[k] as i32);
        }
        y[M16K + n] = round(shl32(l, 4 + scale).wrapping_neg());
    }
    x.copy_from_slice(&y[M16K..]);
    let keep = M16K - m.min(M16K);
    mem[keep..].copy_from_slice(&y[L_SUBFR16K + keep..]);
}

/// `Kernels::high_add`, one subframe after the other.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn high_add<K: Kernels>(k: K, hf: &[[i16; L_SUBFR16K]; 4], mem: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
    for (hf, out) in hf.iter().zip(out.chunks_exact_mut(L_SUBFR16K)) {
        let mut x = [0i16; 30 + L_SUBFR16K];
        x[..30].copy_from_slice(&mem.band);
        for (x, &v) in x[30..].iter_mut().zip(hf) {
            *x = v >> 2;
        }
        let mut y = [0i16; L_SUBFR16K];
        k.band_pass(&mut y, &x);
        mem.band.copy_from_slice(&x[L_SUBFR16K..]);
        if low_pass {
            x[..30].copy_from_slice(&mem.low);
            x[30..].copy_from_slice(&y);
            k.low_pass_7k(&mut y, &x);
            mem.low.copy_from_slice(&x[L_SUBFR16K..]);
        }
        for (o, &h) in out.iter_mut().zip(&y) {
            *o = add(*o, h);
        }
    }
}

/// `Kernels::low_band`, or a part of it, for subframe `i` of a frame.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn subframe(
    i: usize,
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o50: &mut [i16; 24 + L_FRAME],
    o400: &mut [[i16; L_SUBFR]; 4],
    out: &mut [i16; FRAME],
    low_band: impl FnOnce(&[i16; M + 1], &[i32; L_SUBFR], &mut LowBand, &mut [i16; 24 + L_SUBFR], &mut [i16; L_SUBFR], &mut [i16; L_SUBFR16K]),
) {
    let e = exc[i].map(|v| (v as i32).wrapping_shl(9 - q[i] as u32));
    let (o50, out) = (o50[i * L_SUBFR..].first_chunk_mut().unwrap(), out[i * L_SUBFR16K..].first_chunk_mut().unwrap());
    low_band(&a[i], &e, m, o50, &mut o400[i], out)
}
/// `Kernels::low_frame` from subframe `from` on, one after the other.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn subframes<K: Kernels>(
    k: K,
    from: usize,
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o50: &mut [i16; 24 + L_FRAME],
    o400: &mut [[i16; L_SUBFR]; 4],
    out: &mut [i16; FRAME],
) {
    for i in from..4 {
        subframe(i, a, exc, q, m, o50, o400, out, |a, e, m, o50, o400, out| k.low_band(a, e, m, o50, o400, out));
    }
}

impl Kernels for Scalar {}
