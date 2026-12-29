//! AMR-WB decoder (3GPP TS 26.173 fixed point), after opencore-amr 0.1.6.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2_exc;
#[cfg(target_arch = "x86_64")]
mod avx2_ext;
#[cfg(target_arch = "x86_64")]
mod avx2_high;
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2_synth;
mod code;
mod dtx;
mod homing;
pub mod kernels;
pub(crate) mod lpc;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_exc;
#[cfg(target_arch = "aarch64")]
mod neon_ext;
#[cfg(target_arch = "aarch64")]
mod neon_high;
#[cfg(target_arch = "aarch64")]
mod neon_high20;
#[cfg(target_arch = "aarch64")]
mod neon_low;
#[cfg(target_arch = "aarch64")]
mod neon_low_mm;
#[cfg(target_arch = "aarch64")]
mod neon_mm;
#[cfg(target_arch = "aarch64")]
mod neon_noise;
#[cfg(target_arch = "aarch64")]
mod neon_synth;
pub mod ops;
#[cfg(kani)]
mod proofs;
mod synth;

use crate::simd::{with_simd, Aligned, Simd};
use crate::tables::*;
use code::*;
use dtx::{Dtx, DtxState, L_FRAME};
use kernels::*;
use lpc::*;
use ops::*;

/// Samples of one 20 ms frame at 16 kHz.
pub const FRAME: usize = 320;
/// Largest storage-format frame (RFC 4867 octet-aligned): ToC octet and data.
pub const STORAGE_MAX: usize = 61;
/// Bits of a frame per mode; 9 = SID.
pub const MODE_BITS: [usize; 10] = [132, 177, 253, 285, 317, 365, 397, 461, 477, 35];
const MODE_SID: u8 = 9;

const PIT_MIN: i16 = 34;
const PIT_FR2: i16 = 128;
const PIT_FR1_9B: i16 = 160;
const PIT_FR1_8B: i16 = 92;
const PIT_MAX: i16 = 231;
const Q_MAX: i16 = 8;
const EHF_MASK: i16 = 8;

/// 3GPP receive frame types.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum RxType {
    /// Speech, decoded as it is.
    SpeechGood = 0,
    /// Never returned: speech of doubtful quality, for the serial format only.
    SpeechDegraded = 1,
    /// No frame, or one of type 14, where speech was due: concealed.
    SpeechLost = 2,
    /// Speech with the quality bit off: damaged, partly concealed.
    SpeechBad = 3,
    /// The start of a pause: comfort noise from the speech before it.
    SidFirst = 4,
    /// New parameters of the comfort noise.
    SidUpdate = 5,
    /// Comfort noise parameters with the quality bit off: not used.
    SidBad = 6,
    /// Nothing sent: comfort noise goes on in a pause; in speech, a lost frame.
    NoData = 7,
}
impl RxType {
    /// The type with this number.
    pub fn from_code(v: i32) -> Option<Self> {
        use RxType::*;
        [SpeechGood, SpeechDegraded, SpeechLost, SpeechBad, SidFirst, SidUpdate, SidBad, NoData].into_iter().find(|&t| t as i32 == v)
    }
}

/// A frame type or mode outside the 3GPP range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BadFrame;

pub(crate) const BITS_LEN: usize = 512;
/// The parameters of a frame in codec order, the first bit on top. Eight zero
/// octets follow, so that a 64-bit read from any of the others stays inside.
pub(crate) type Packed = [u8; BITS_LEN / 8 + 8];
/// Reads parameters from the packed bits; zeros past the end.
pub struct Bits<'a> {
    b: &'a Packed,
    pos: usize,
}
impl Bits<'_> {
    /// The next `n` <= 15 bits.
    #[inline(always)]
    pub fn get(&mut self, n: usize) -> i16 {
        let w: [u8; 4] = *self.b[(self.pos / 8).min(BITS_LEN / 8)..].first_chunk().unwrap();
        let w = u32::from_be_bytes(w) << (self.pos % 8);
        self.pos += n;
        // n = 0 gives 0 too
        (w >> 1 >> (31 - n)) as i16
    }
    /// The next `N` parameters of `n` bits each, with one read: 1..=57 bits.
    #[inline(always)]
    fn fields<const N: usize>(&mut self, n: [u32; N]) -> [i32; N] {
        let w: [u8; 8] = *self.b[(self.pos / 8).min(BITS_LEN / 8)..].first_chunk().unwrap();
        let mut w = u64::from_be_bytes(w) << (self.pos % 8);
        self.pos += n.iter().sum::<u32>() as usize;
        n.map(|n| {
            let v = (w >> (64 - n)) as i32;
            w <<= n;
            v
        })
    }
}

/// Where each bit of a frame in codec order comes from: octet of the storage
/// frame and mask in it. Nothing past the end of the mode.
pub struct Order {
    /// As `octet` numbers them.
    pub from: [u8; BITS_LEN],
    pub mask: [u8; BITS_LEN],
    pub len: usize,
}
/// Number of an octet of the storage frame in the 64 that the four vectors at
/// 0, 16, 32 and 45 hold.
pub(crate) const fn octet(i: usize) -> u8 {
    if i < 48 {
        i as u8
    } else {
        i as u8 + 3
    }
}
const fn order(sort: &[i16]) -> Order {
    let mut o = Order { from: [u8::MAX; BITS_LEN], mask: [0; BITS_LEN], len: sort.len() };
    let mut i = 0;
    while i < sort.len() {
        let at = sort[i] as usize;
        // a permutation: every bit of the mode once
        assert!(at < sort.len() && o.mask[at] == 0);
        o.from[at] = octet(1 + i / 8);
        o.mask[at] = 0x80 >> (i % 8);
        i += 1;
    }
    o
}
/// Bit order of a storage-format frame per mode, as the decoder needs it.
pub static ORDER: [Order; 10] = [
    order(&SORT_660),
    order(&SORT_885),
    order(&SORT_1265),
    order(&SORT_1425),
    order(&SORT_1585),
    order(&SORT_1825),
    order(&SORT_1985),
    order(&SORT_2305),
    order(&SORT_2385),
    order(&SORT_SID),
];

/// Codec state between frames.
#[derive(Clone, Copy)]
struct State {
    /// Excitation: the past, the frame and, as the LTP filter looks ahead by
    /// one, a sample more. Between frames only the past counts.
    exc: Aligned<[i16; EXC_PAST + L_FRAME + 1]>,
    /// Excitation of the synthesis. Nothing of it is read in the next frame.
    exc_syn: Aligned<[[i16; L_SUBFR]; 4]>,
    ispold: [i16; M],
    isfold: [i16; M],
    isf_buf: [[i16; M]; L_MEANBUF],
    past_isfq: [i16; M],
    tilt_code: i16,
    q_old: i16,
    q_subfr: [i16; 4],
    l_gc_thres: i32,
    syn: synth::Synth,
    seed: i16,
    seed3: i16,
    old_t0: i16,
    lag_hist: [i16; 5],
    gain: GainMem,
    disp: DispMem,
    prev_bfi: bool,
    /// Consecutive-loss state, 0..=6.
    state: usize,
    first_frame: bool,
    dtx: Dtx,
    vad_hist: i16,
}

impl State {
    const INIT: Self = Self {
        exc: Aligned([0; EXC_PAST + L_FRAME + 1]),
        exc_syn: Aligned([[0; L_SUBFR]; 4]),
        ispold: ISP_INIT,
        isfold: ISF_INIT,
        isf_buf: [ISF_INIT; L_MEANBUF],
        past_isfq: [0; M],
        tilt_code: 0,
        q_old: Q_MAX,
        q_subfr: [Q_MAX; 4],
        l_gc_thres: 0,
        syn: synth::Synth::INIT,
        seed: 21845,
        seed3: 21845,
        old_t0: 64,
        lag_hist: [64; 5],
        gain: GainMem::INIT,
        disp: DispMem::INIT,
        prev_bfi: false,
        state: 0,
        first_frame: true,
        dtx: Dtx::INIT,
        vad_hist: 0,
    };

    /// `pvDecoder_AmrWb_Reset(st, 0)`: after a comfort-noise frame.
    fn reset_speech(&mut self) {
        self.exc[..EXC_PAST].fill(0);
        self.past_isfq = [0; M];
        self.old_t0 = 64;
        self.first_frame = true;
        self.l_gc_thres = 0;
        self.tilt_code = 0;
        self.disp = DispMem::INIT;
        self.q_old = Q_MAX;
        self.q_subfr = [Q_MAX; 4];
    }

    /// `pvDecoder_AmrWb`. `mode` is 0..=9 (see [`MODE_BITS`]).
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn decode<K: Kernels>(&mut self, k: K, mode: u8, ft: RxType, bits: &Packed, out: &mut [i16; FRAME]) {
        let mut prm = Bits { b: bits, pos: 0 };
        let new_dtx = self.dtx.handle(ft);
        let bfi = matches!(ft, RxType::SpeechBad | RxType::SpeechDegraded | RxType::NoData | RxType::SpeechLost);
        let unusable = matches!(ft, RxType::NoData | RxType::SpeechLost);

        self.state = if bfi { (self.state + 1).min(6) } else { self.state >> 1 };
        match self.dtx.global_state {
            DtxState::Speech => {}
            s => {
                self.state = 5;
                self.prev_bfi = s == DtxState::Mute;
            }
        }

        if new_dtx != DtxState::Speech {
            let mut exc = [0i16; L_FRAME];
            let isf = self.dtx.decode(k, &mut exc, new_dtx, &mut prm);
            let isp = k.isps_of(&isf);
            let mut aq = [0i16; M + 1];
            isp_az(&isp, &mut aq, true);
            let e = core::array::from_fn(|i| *sub_mut(&mut exc[i * L_SUBFR..]));
            let high = [(mode == 8 && !bfi).then_some(1); 4];
            self.syn.frame(k, &[aq; 4], &e, &[0; 4], out, high, mode == 8, None, self.vad_hist);
            self.reset_speech();
            self.isfold = isf;
            self.prev_bfi = bfi;
            self.dtx.global_state = new_dtx;
            return;
        }
        self.speech(k, mode, bfi, unusable, &mut prm, out);
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn speech<K: Kernels>(&mut self, k: K, mode: u8, bfi: bool, unusable: bool, prm: &mut Bits, out: &mut [i16; FRAME]) {
        // mode 9 (a SID passed as speech) reads like 6.60, as in the C
        let mode = if mode == MODE_SID { 0 } else { mode };
        let vad_flag = prm.get(1);
        if !bfi {
            self.vad_hist = if vad_flag == 0 { add(self.vad_hist, 1) } else { 0 };
        }
        self.dtx.voice((!bfi).then_some(vad_flag != 0));

        let isf = if mode > 0 {
            let ind = prm.fields([8, 8, 6, 7, 7, 5, 5]).map(|v| v as i16);
            if bfi {
                dpisf_lost(&mut self.past_isfq, &self.isfold, &self.isf_buf)
            } else {
                k.dpisf_46b(&ind, &mut self.past_isfq, &mut self.isf_buf)
            }
        } else {
            let ind = [prm.get(8), prm.get(8), prm.get(7), prm.get(7), prm.get(6)];
            if bfi {
                dpisf_lost(&mut self.past_isfq, &self.isfold, &self.isf_buf)
            } else {
                k.dpisf_36b(&ind, &mut self.past_isfq, &mut self.isf_buf)
            }
        };
        // what depends on the bits only is done where the rest waits: the first
        // subframe's here, the others' in the one before
        let mut t0_min = 0i16;
        let mut codes = [[0i16; L_SUBFR]; 2];
        let [a, b] = &mut codes;
        let (mut code, mut ahead) = (a, b);
        let mut next = coded(k, 0, mode, unusable, &mut t0_min, &mut self.seed, prm, code);
        let isp = k.isps_of(&isf);
        if self.first_frame {
            self.first_frame = false;
            self.ispold = isp;
        }
        let mut aq = [[0i16; M + 1]; 4];
        k.interpolate_isp(&self.ispold, &isp, &mut aq);
        self.ispold = isp;

        // spectral stability -> noise enhancer
        let dist = isf[..M - 1].iter().zip(&self.isfold).fold(0, |l, (&a, &b)| {
            let d = sub(a, b);
            l_mac(l, d, d)
        });
        let stab_fac = shl16(20480i16.wrapping_sub(mult(hi(shl32(dist, 8)), 26214)), 1).max(0);
        let isf_prev = self.isfold;
        self.isfold = isf;

        let mut q_new = 0i16;
        // what the synthesis needs, for the whole frame
        let (mut q_syn, mut high) = ([0i16; 4], [None; 4]);
        for sf in 0..4 {
            let at = sf * L_SUBFR;

            let Coded { mut t0, mut frac, select, index, high: g } = next;
            if bfi {
                t0 = lag_conceal(&self.gain.pbuf2, &self.lag_hist, t0, self.old_t0, &mut self.seed3, unusable);
                frac = 0;
            }

            // from here to the code vector's gain one step waits for the other, so
            // it goes before the long sums of the adaptive codebook
            let code_energy = energy12(k.shape_code(code, self.tilt_code, (t0 + (frac > 2) as i16) as usize));

            // gains
            let quality = Quality { bfi, unusable, prev_bfi: self.prev_bfi, state: self.state, vad_hist: self.vad_hist };
            let seven = mode > 1;
            let (gain_pit, mut l_gain_code) = dec_gain2(index, seven, code_energy, quality, &mut self.gain);

            // adaptive codebook
            let (src, phase) = ltp_position(t0, frac);
            k.pred_lt4(at_exc(&mut self.exc, at), src, phase);
            if !select {
                k.ltp_filter(at_exc(&mut self.exc, at));
            }

            // scaling of the excitation
            let lim = self.q_subfr.iter().fold(Q_MAX, |m, &q| m.min(q));
            q_new = headroom(l_gain_code, lim);
            let gain_code = round(l_gain_code << q_new);
            // not what only this subframe could still reach: the next one starts
            // L_SUBFR later. (Eight samples of it are in the last frame's sum.)
            k.scale_exc(sub_mut(&mut self.exc[at + L_SUBFR - 8..at + EXC_PAST + L_SUBFR]), q_new - self.q_old);
            self.q_old = q_new;
            if !bfi {
                self.lag_hist.copy_within(..4, 1);
                self.lag_hist[0] = t0;
                self.old_t0 = t0;
            }

            // total excitation
            let e: &mut [i16; L_SUBFR] = sub_mut(&mut self.exc[EXC_PAST + at..EXC_PAST + at + L_SUBFR]);
            let pit_sharp = if mode <= 1 { shl16(gain_pit, 1) } else { 0 };
            let excp = (pit_sharp > 16384).then(|| k.sharpen_pitch(e, pit_sharp, gain_pit));
            let exc_energy = energy12(k.energy_eighth(e) as i64);
            if sf < 3 {
                next = coded(k, sf + 1, mode, unusable, &mut t0_min, &mut self.seed, prm, ahead);
            }
            let voice_fac = voice_factor(exc_energy, -3, gain_pit, code_energy, gain_code);
            self.tilt_code = (voice_fac >> 2) + 8192;
            let exc2 = &mut self.exc_syn[sf];
            *exc2 = *e;
            let max = k.mix_exc(e, code, gain_code, gain_pit) | 1;
            let q = add(norm16(max as i16), q_new) - 1;
            self.q_subfr.copy_within(..3, 1);
            self.q_subfr[0] = q;

            // excitation of the synthesis: noise and pitch enhancer
            phase_dispersion(k, hi(l_gain_code), gain_pit, code, mode.min(2) as i16, &mut self.disp);
            let fac = mult(stab_fac, 16384i16.wrapping_sub(voice_fac >> 1));
            let thres = self.l_gc_thres;
            let l = if l_gain_code < thres {
                l_gain_code.wrapping_add(mul32_16b(l_gain_code, 6226) << 1).min(thres)
            } else {
                (mul32_16b(l_gain_code, 27536) << 1).max(thres)
            };
            self.l_gc_thres = l;
            l_gain_code = mul32_16b(l_gain_code, 32767 - fac as i32).wrapping_shl(1);
            l_gain_code = l_add(l_gain_code, mul32_16b(l, fac as i32).wrapping_shl(1));
            let gain_code = round(shl32(l_gain_code, q_new));
            k.enhance_exc(exc2, code, (voice_fac >> 3) + 4096, gain_code, gain_pit);
            if let Some(mut p) = excp {
                agc2(k, exc2, &mut p);
                *exc2 = p;
            }

            q_syn[sf] = q_new;
            if mode == 8 {
                high[sf] = (!bfi).then_some(g);
            }
            (code, ahead) = (ahead, code);
        }
        if mode > 0 {
            self.syn.clear_hf_order20();
        }
        let isfs = (mode == 0).then_some((&isf_prev, &isf));
        self.syn.frame(k, &aq, &self.exc_syn, &q_syn, out, high, mode == 8, isfs, self.vad_hist);

        let frame: &mut [i16; L_FRAME] = sub_mut(&mut self.exc[EXC_PAST..EXC_PAST + L_FRAME]);
        self.dtx.activity(&isf, k.energy_scaled(frame, q_new));
        crate::simd::last_to_start::<EXC_PAST>(&mut self.exc[..L_FRAME + EXC_PAST]);
        self.dtx.global_state = DtxState::Speech;
        self.prev_bfi = bfi;
    }
}

/// A slice of exactly `N` elements as an array.
#[inline(always)]
fn sub_mut<const N: usize>(x: &mut [i16]) -> &mut [i16; N] {
    x.first_chunk_mut().unwrap()
}
#[inline(always)]
fn at_exc(exc: &mut [i16; EXC_PAST + L_FRAME + 1], at: usize) -> &mut [i16; EXC_PAST + L_SUBFR + 1] {
    sub_mut(&mut exc[at..at + EXC_PAST + L_SUBFR + 1])
}

/// Lag and quarter-sample fraction from an 8- (`mode` <= 1) or 9-bit index.
fn abs_lag(index: i16, mode: u8) -> (i16, i16) {
    // in quarters of a sample: steps of one, from PIT_FR2 on of two, from PIT_FR1 on of four
    let past = |lag: i16, at: i16| (index - lag * at).max(0);
    let quarters = 4 * PIT_MIN
        + if mode <= 1 {
            2 * (index + past(PIT_FR1_8B - PIT_MIN, 2))
        } else {
            index + past(PIT_FR2 - PIT_MIN, 4) + 2 * past(4 * (PIT_FR2 - PIT_MIN) + 2 * (PIT_FR1_9B - PIT_FR2), 1)
        };
    (quarters >> 2, quarters & 3)
}

/// How often to double `gain` to get to 0x0800_0000 or more, at most `lim` times
/// (-1 is like 0). The gain is not negative (proofs.rs).
#[inline(always)]
fn headroom(gain: i32, lim: i16) -> i16 {
    (gain.leading_zeros() as i16 - 4).min(lim).max(0)
}

/// Where the interpolation filter starts reading (relative to `EXC_PAST`
/// samples before the subframe) and its phase. The lag is 34..=231 on every
/// path; the clamp keeps the reads inside the buffer whatever happens.
#[inline(always)]
fn ltp_position(t0: i16, frac: i16) -> (usize, usize) {
    let t0 = t0.clamp(PIT_MIN, PIT_MAX) as usize;
    let frac = (frac & 3) as usize;
    if frac == 0 {
        (EXC_PAST - t0 - 15, 3)
    } else {
        (EXC_PAST - t0 - 16, frac - 1)
    }
}

/// What the bits of a subframe say.
struct Coded {
    t0: i16,
    frac: i16,
    /// The adaptive codebook without its low pass.
    select: bool,
    /// Of the gains.
    index: i16,
    /// High-band gain of 23.85.
    high: i16,
}
/// Reads subframe `sf`, its pulses (or noise) into `code`; `t0_min` is where the
/// relative lags start.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn coded<K: Kernels>(
    k: K,
    sf: usize,
    mode: u8,
    unusable: bool,
    t0_min: &mut i16,
    seed: &mut i16,
    prm: &mut Bits,
    code: &mut [i16; L_SUBFR],
) -> Coded {
    let absolute = sf == 0 || (sf == 2 && mode > 0);
    let (t0, frac) = if absolute {
        abs_lag(prm.get(if mode <= 1 { 8 } else { 9 }), mode)
    } else {
        let index = prm.get(if mode <= 1 { 5 } else { 6 });
        if mode <= 1 {
            (*t0_min + (index >> 1), (index & 1) << 1)
        } else {
            (*t0_min + (index >> 2), index & 3)
        }
    };
    if absolute {
        *t0_min = (t0 - 8).clamp(PIT_MIN, PIT_MAX - 15);
    }
    let select = unusable || (mode > 1 && prm.get(1) != 0);
    if unusable {
        for c in code {
            *c = noise(seed) >> 3;
        }
    } else {
        read_code(k, mode, prm, code);
    }
    let index = prm.get(if mode > 1 { 7 } else { 6 });
    let high = if mode == 8 { prm.get(4) } else { 0 };
    Coded { t0, frac, select, index, high }
}

/// The algebraic codebook indices of one subframe.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn read_code<K: Kernels>(k: K, mode: u8, prm: &mut Bits, code: &mut [i16; L_SUBFR]) {
    let mut p = |n| prm.fields(n);
    match mode {
        0 => dec_acelp_2t(prm.get(12), code),
        1 => dec_acelp_4t(k, &p([5; 4]), &[1; 4], code),
        2 => dec_acelp_4t(k, &p([9; 4]), &[2; 4], code),
        3 => dec_acelp_4t(k, &p([13, 13, 9, 9]), &[3, 3, 2, 2], code),
        4 => dec_acelp_4t(k, &p([13; 4]), &[3; 4], code),
        5 => {
            let (h, l) = (p([2; 4]), p([14; 4]));
            dec_acelp_4t(k, &core::array::from_fn(|t| (h[t] << 14) + l[t]), &[4; 4], code)
        }
        6 => {
            let (h, l) = (p([10, 10, 2, 2]), p([10, 10, 14, 14]));
            dec_acelp_4t(k, &[(h[0] << 10) + l[0], (h[1] << 10) + l[1], (h[2] << 14) + l[2], (h[3] << 14) + l[3]], &[5, 5, 4, 4], code)
        }
        _ => {
            let (h, l) = (p([11; 4]), p([11; 4]));
            dec_acelp_4t(k, &core::array::from_fn(|t| (h[t] << 11) + l[t]), &[6; 4], code)
        }
    }
}

/// One decoder. Plain memory: no allocation, no pointers; the caller decides
/// where it lives.
pub struct Decoder {
    simd: Simd,
    st: State,
    /// The parameters of the last frame that carried any.
    bits: Packed,
    /// Last mode with data, 0..=9.
    mode_old: u8,
    /// Last speech mode seen by the unpacker, 0..=8.
    prev_mode: u8,
    homing: bool,
    resume: bool,
    before: State,
    have_before: bool,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self::with_simd(Simd::detect())
    }
    pub fn with_simd(simd: Simd) -> Self {
        Self {
            simd,
            st: State::INIT,
            bits: [0; BITS_LEN / 8 + 8],
            mode_old: 0,
            prev_mode: 0,
            homing: true,
            resume: false,
            before: State::INIT,
            have_before: false,
        }
    }
    /// Back to the initial state. The resume setting stays.
    pub fn reset(&mut self) {
        self.st = State::INIT;
        self.have_before = false;
        self.homing = true;
        self.mode_old = 0;
        self.prev_mode = 0;
    }
    /// Whether speech after a loss goes on from the state before the loss
    /// instead of the one the concealment left.
    pub fn set_resume(&mut self, on: bool) {
        self.resume = on;
    }

    /// Decode one storage-format frame (ToC octet, then the data).
    pub fn decode(&mut self, frame: &[u8; STORAGE_MAX], out: &mut [i16; FRAME]) -> RxType {
        let good = (frame[0] >> 2) & 1 != 0;
        let ft = (frame[0] >> 3) & 0x0f;
        let (rx, mode) = match ORDER.get(ft as usize) {
            Some(order) => {
                with_simd!(self.simd, k => k.unpack(order, frame, &mut self.bits), k.unpack(order, frame, &mut self.bits));
                // the bit after the last one: the type of a SID frame
                let sti = (frame[1 + order.len / 8] << (order.len % 8)) & 0x80 != 0;
                match (ft == MODE_SID, good) {
                    (false, true) => (RxType::SpeechGood, ft),
                    (false, false) => (RxType::SpeechBad, ft),
                    (true, true) if sti => (RxType::SidUpdate, self.prev_mode),
                    (true, true) => (RxType::SidFirst, self.prev_mode),
                    (true, false) => (RxType::SidBad, self.prev_mode),
                }
            }
            None if ft == 14 => (RxType::SpeechLost, self.prev_mode),
            None => (RxType::NoData, self.prev_mode),
        };
        self.prev_mode = mode;
        match rx {
            RxType::SpeechGood => {
                if self.have_before {
                    self.st = self.before;
                }
                self.have_before = false;
            }
            RxType::SpeechLost | RxType::SpeechBad => {}
            _ => self.have_before = false,
        }
        self.run(rx, mode, out);
        rx
    }

    /// Conceal one missing frame: NO_DATA inside DTX, a lost speech frame
    /// otherwise.
    pub fn lost(&mut self, in_dtx: bool, out: &mut [i16; FRAME]) -> RxType {
        if self.resume && !in_dtx && !self.have_before {
            self.before = self.st;
            self.have_before = true;
        }
        let rx = if in_dtx { RxType::NoData } else { RxType::SpeechLost };
        self.run(rx, self.prev_mode, out);
        rx
    }

    /// Decode the parameters of a 3GPP serial frame: one element per bit, 127
    /// for a one. `mode` 0..=8, 9 for SID.
    pub fn decode_serial(&mut self, rx: RxType, mode: u8, bits: &[i16], out: &mut [i16; FRAME]) -> Result<RxType, BadFrame> {
        if mode > MODE_SID {
            return Err(BadFrame);
        }
        self.bits = [0; BITS_LEN / 8 + 8];
        for (i, &b) in bits.iter().take(MODE_BITS[8]).enumerate() {
            self.bits[i / 8] |= ((b == 127) as u8) << (7 - i % 8);
        }
        self.run(rx, mode, out);
        Ok(rx)
    }

    /// The frame loop of the 3GPP decoder: homing frames around `State::decode`.
    fn run(&mut self, rx: RxType, mode: u8, out: &mut [i16; FRAME]) {
        let was_homed = self.homing;
        let mut mode = mode;
        let mut home = was_homed;
        if matches!(rx, RxType::NoData | RxType::SpeechLost) {
            mode = self.mode_old;
            home = false;
        } else {
            self.mode_old = mode;
            if was_homed {
                home = homing::is_first(&self.bits, mode);
            }
        }
        if home && was_homed {
            out.fill(EHF_MASK);
        } else {
            with_simd!(self.simd, k => self.st.decode(k, mode, rx, &self.bits, out), avx2::decode(k, &mut self.st, mode, rx, &self.bits, out));
        }
        for v in out.iter_mut() {
            *v &= !3;
        }
        if !was_homed {
            home = homing::is_homing(&self.bits, mode);
        }
        if home {
            self.st = State::INIT;
        }
        self.homing = home;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_are_single_reads() {
        let mut b: Packed = [0; BITS_LEN / 8 + 8];
        let mut seed = 21845i16;
        for b in &mut b[..BITS_LEN / 8] {
            *b = (noise(&mut seed) >> 7) as u8;
        }
        fn check<const N: usize>(b: &Packed, n: [u32; N]) {
            for pos in 0..BITS_LEN + 100 {
                let (mut x, mut y) = (Bits { b, pos }, Bits { b, pos });
                assert_eq!(x.fields(n), n.map(|n| y.get(n as usize) as i32), "{n:?} at {pos}");
                assert_eq!(x.pos, y.pos);
            }
        }
        check(&b, [8, 8, 6, 7, 7, 5, 5]);
        check(&b, [8, 8, 7, 7, 6]);
        check(&b, [14; 4]);
        check(&b, [2; 4]);
        check(&b, [13, 13, 9, 9]);
        check(&b, [10, 10, 14, 14]);
        check(&b, [15, 15, 15, 12]);
    }
}
