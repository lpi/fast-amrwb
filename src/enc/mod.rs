//! AMR-WB encoder (3GPP TS 26.173 fixed point), after vo-amrwbenc 0.1.3.

#[cfg(target_arch = "aarch64")]
mod autocorr_mm;
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_codebook;
#[cfg(target_arch = "x86_64")]
mod avx2_front;
#[cfg(target_arch = "x86_64")]
mod avx2_index;
#[cfg(target_arch = "x86_64")]
mod avx2_isf;
#[cfg(target_arch = "x86_64")]
mod avx2_loud;
#[cfg(target_arch = "x86_64")]
mod avx2_open;
#[cfg(target_arch = "x86_64")]
mod avx2_single;
#[cfg(target_arch = "x86_64")]
mod avx2_target;
#[cfg(target_arch = "x86_64")]
mod avx2_two;
#[cfg(target_arch = "x86_64")]
mod avx2_vad;
// public for the comparisons function by function (lab/), not an API
#[doc(hidden)]
pub mod code;
pub mod codebook;
#[cfg(target_arch = "aarch64")]
mod codebook_neon;
#[cfg(target_arch = "aarch64")]
mod conv_mm;
#[cfg(target_arch = "aarch64")]
mod conv_neon;
mod dtx;
#[doc(hidden)]
pub mod filter;
#[doc(hidden)]
pub mod front;
#[cfg(target_arch = "aarch64")]
mod front_neon;
#[doc(hidden)]
pub mod gain;
#[cfg(target_arch = "aarch64")]
mod grid_neon;
#[doc(hidden)]
pub mod high;
#[cfg(target_arch = "aarch64")]
mod high_neon;
#[cfg(target_arch = "aarch64")]
mod index_neon;
#[cfg(target_arch = "aarch64")]
mod input_mm;
#[cfg(target_arch = "aarch64")]
mod input_sve;
#[doc(hidden)]
pub mod isf;
#[cfg(target_arch = "aarch64")]
pub(crate) mod isf_neon;
#[doc(hidden)]
pub mod kernels;
pub mod lags;
#[cfg(target_arch = "aarch64")]
mod lags_neon;
#[cfg(target_arch = "aarch64")]
mod levinson_neon;
#[doc(hidden)]
pub mod lpc;
#[cfg(target_arch = "aarch64")]
mod mm;
#[cfg(target_arch = "aarch64")]
mod near;
#[cfg(target_arch = "aarch64")]
mod neon;
#[doc(hidden)]
pub mod ops;
#[doc(hidden)]
pub mod pitch;
#[cfg(target_arch = "aarch64")]
mod pitch_mm;
#[cfg(target_arch = "aarch64")]
pub(crate) mod pitch_sve;
#[cfg(target_arch = "aarch64")]
mod preemph_neon;
#[doc(hidden)]
pub mod pulses;
#[cfg(target_arch = "x86_64")]
mod pulses_avx2;
#[cfg(target_arch = "aarch64")]
mod pulses_neon;
#[cfg(target_arch = "aarch64")]
mod single_neon;
#[cfg(target_arch = "aarch64")]
mod sve;
#[cfg(target_arch = "aarch64")]
mod synth_neon;
#[doc(hidden)]
pub mod target;
#[cfg(target_arch = "aarch64")]
mod target_neon;
#[cfg(target_arch = "aarch64")]
mod target_sve;
#[cfg(target_arch = "aarch64")]
mod two_neon;
#[doc(hidden)]
pub mod vad;
#[cfg(target_arch = "aarch64")]
mod vad_neon;
#[doc(hidden)]
pub mod vq;
#[doc(hidden)]
pub mod vq_first;
#[cfg(target_arch = "aarch64")]
mod wsp_neon;

use crate::dec::{octet, Order, BITS_LEN};
pub use crate::dec::{FRAME, MODE_BITS, STORAGE_MAX};
use crate::simd::{with_simd, Aligned, Simd};
use crate::tables::*;
use dtx::Dtx;
use filter::*;
use gain::*;
use high::{low_input, Low};
use kernels::*;
use lpc::*;
use ops::*;
use pitch::*;
use vad::Vad;

/// Octets of the longest encoded frame: a serial one of 23.85.
pub const OUT_MAX: usize = 2 * (3 + MODE_BITS[8]);

const L_FRAME: usize = 256;
const L_FILT: usize = 12;
/// Speech kept between frames: the window reaches back.
const L_PAST: usize = 128;
/// The first sample the frame codes, in `State::speech`.
const SPEECH: usize = L_PAST - 64;
const GP_CLIP: i16 = 15565;
const TILT_FAC: i16 = 22282;
const EHF_MASK: i16 = 8;
const MODE_SID: usize = 9;
const TX_FRAME_TYPE: u16 = 0x6b21;

/// Layout of an encoded frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    /// 3GPP TS 26.173 serial words, native endian: 0x6b21, frame type, mode,
    /// then 127 or -127 per bit.
    Serial,
    /// RFC 4867 octet-aligned storage: ToC octet, then the sorted bits.
    Storage,
}

/// 3GPP transmit frame types.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TxType {
    Speech = 0,
    SidFirst = 1,
    SidUpdate = 2,
    NoData = 3,
}

/// Collects the parameters of a frame.
pub struct Prm {
    /// Packed, the first bit on top. `put` writes four octets; the longest frame ends
    /// in octet 59.
    b: [u8; 64],
    /// The bits of the octet that is not full yet, on top; zeros below.
    open: u32,
    pos: usize,
}
impl Prm {
    const EMPTY: Self = Prm { b: [0; 64], open: 0, pos: 0 };
    /// The `n` low bits of `v`, highest first; `n` up to 16. What is behind them
    /// becomes zero.
    #[inline(always)]
    pub fn put(&mut self, v: i16, n: usize) {
        self.open |= ((v as u16 as u32) << 16) << (16 - n) >> (self.pos % 8);
        if let Some(b) = self.b.get_mut(self.pos / 8..self.pos / 8 + 4) {
            b.copy_from_slice(&self.open.to_be_bytes());
        }
        self.open <<= (self.pos % 8 + n) / 8 * 8;
        self.pos += n;
    }
    /// `put` for several values at once, 56 bits at most, the last of them in front
    /// of octet 56.
    #[inline(always)]
    fn put_all(&mut self, v: &[i16], n: &[usize]) {
        let (mut w, mut len) = (0u64, 0);
        for (&v, &n) in v.iter().zip(n) {
            w = w << n | v as u64 & ((1 << n) - 1);
            len += n;
        }
        debug_assert!(len <= 56 && self.pos / 8 + 8 <= self.b.len());
        w = (self.open as u64) << 32 | w << (63 - len) << 1 >> (self.pos % 8);
        if let Some(b) = self.b.get_mut(self.pos / 8..self.pos / 8 + 8) {
            b.copy_from_slice(&w.to_be_bytes());
        }
        self.open = (w << ((self.pos % 8 + len) & !7) >> 32) as u32;
        self.pos += len;
    }
    /// The four bits in front of `end`, put as zeros before. Not with a `put` after it:
    /// that may write their octet again.
    #[inline(always)]
    fn fill(&mut self, end: usize, v: i16) {
        let w = (v as u16) << 12 >> ((end - 4) % 8);
        for (b, w) in self.b[(end - 4) / 8..].iter_mut().zip(w.to_be_bytes()) {
            *b |= w;
        }
    }
}

/// Where the bits of a storage frame come from: octet of the packed parameters, and
/// mask in it, as the decoder's kernel `unpack` takes them for the way back.
const fn sorted(sort: &[i16]) -> Order {
    let mut o = Order { from: [u8::MAX; BITS_LEN], mask: [0; BITS_LEN], len: sort.len() };
    let mut i = 0;
    while i < sort.len() {
        o.from[i] = octet(sort[i] as usize / 8);
        o.mask[i] = 0x80 >> (sort[i] % 8);
        i += 1;
    }
    o
}
static SORTED: [Order; 10] = [
    sorted(&SORT_660),
    sorted(&SORT_885),
    sorted(&SORT_1265),
    sorted(&SORT_1425),
    sorted(&SORT_1585),
    sorted(&SORT_1825),
    sorted(&SORT_1985),
    sorted(&SORT_2305),
    sorted(&SORT_2385),
    sorted(&SORT_SID),
];

/// Codec state between frames.
#[derive(Clone, Copy)]
struct State {
    mem_decim: [i16; 30],
    hp_in: HighPass,
    mem_preemph: i16,
    /// Speech after pre-emphasis: the past, then the frame. Between frames only
    /// the past counts.
    speech: Aligned<[i16; L_WINDOW]>,
    /// Weighted speech at 6.4 kHz: the past, then the frame. Between frames only
    /// the past counts.
    wsp: Aligned<[i16; OL_MAX + L_FRAME / 2]>,
    /// Excitation: the past, the frame and one more sample. Between frames only
    /// the past counts.
    exc: Aligned<[i16; EXC_PAST + L_FRAME + 1]>,
    /// Last stable filter.
    /// The last stable A(z).
    a: [i16; M + 1],
    ispold: [i16; M],
    ispold_q: [i16; M],
    past_isfq: [i16; M],
    mem_wsp: i16,
    mem_decim2: [i16; 3],
    mem_w0: i16,
    mem_syn: [i16; M],
    tilt_code: i16,
    old_wsp_max: i16,
    old_wsp_shift: i16,
    q_old: i16,
    q_max: [i16; 2],
    clip: GainClip,
    gain: GainMem,
    ol: OpenLoop,
    vad: Vad,
    dtx: Dtx,
    first_frame: bool,
    isfold: [i16; M],
    l_gc_thres: i32,
    high: High,
}

/// Local synthesis for the high-band gain of 23.85.
#[derive(Clone, Copy)]
struct High {
    low: Low,
    mem_syn_hf: [i16; M],
    mem_hf: [i16; 30],
    mem_hf2: [i16; 30],
    seed2: i16,
    vad_hist: i16,
    gain_alpha: i16,
    /// Of the input's band and of the noise, per subframe. Nothing of them outlives the
    /// frame.
    energies: [[i64; 2]; 4],
}

impl State {
    const INIT: Self = Self {
        mem_decim: [0; 30],
        hp_in: HighPass::INIT,
        mem_preemph: 0,
        speech: Aligned([0; L_WINDOW]),
        wsp: Aligned([0; OL_MAX + L_FRAME / 2]),
        exc: Aligned([0; EXC_PAST + L_FRAME + 1]),
        a: {
            let mut a = [0; M + 1];
            a[0] = 4096;
            a
        },
        ispold: ISP_INIT,
        ispold_q: ISP_INIT,
        past_isfq: [0; M],
        mem_wsp: 0,
        mem_decim2: [0; 3],
        mem_w0: 0,
        mem_syn: [0; M],
        tilt_code: 0,
        old_wsp_max: 0,
        old_wsp_shift: 0,
        q_old: 15,
        q_max: [15; 2],
        clip: GainClip::INIT,
        gain: GAIN_MEM_INIT,
        ol: OpenLoop::INIT,
        vad: Vad::INIT,
        dtx: Dtx::INIT,
        first_frame: true,
        isfold: ISF_INIT,
        l_gc_thres: 0,
        high: High {
            low: Low::INIT,
            mem_syn_hf: [0; M],
            mem_hf: [0; 30],
            mem_hf2: [0; 30],
            seed2: 21845,
            vad_hist: 0,
            gain_alpha: 32767,
            energies: [[0; 2]; 4],
        },
    };

    /// `Reset_encoder(st, 1)`
    fn reset(&mut self) {
        let mut vad = self.vad;
        vad.reset();
        *self = Self { vad, ..Self::INIT };
    }
    /// `Reset_encoder(st, 0)`: after a comfort-noise frame.
    fn reset_speech(&mut self) {
        self.exc[..EXC_PAST].fill(0);
        self.mem_syn = [0; M];
        self.past_isfq = [0; M];
        self.mem_w0 = 0;
        self.tilt_code = 0;
        self.first_frame = true;
        self.clip = GainClip::INIT;
        self.l_gc_thres = 0;
    }

    /// `coder`: one frame. Returns the mode sent, `MODE_SID` for comfort noise.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn encode<K: Kernels>(&mut self, k: K, mode: usize, dtx: bool, speech16k: &[i16; FRAME], prm: &mut Prm) -> usize {
        let low = mode <= 1;
        // speech: 128 past samples, then the frame; `new` starts 12 before
        // the frame's end minus the look-ahead of the decimator
        const NEW: usize = L_PAST - L_FILT;

        // 12.8 kHz, 12 samples ahead as if silence followed; the pre-emphasis with the scaling
        // the frame allows, and half of that for the detector
        let mut buf = [crate::simd::zero(); L_FRAME];
        let most = self.q_max[0].min(self.q_max[1]);
        let (shift, q_new, power) = k.input_preemph(
            speech16k,
            &mut self.mem_decim,
            &mut self.hp_in,
            &mut self.mem_preemph,
            most,
            at_mut(&mut self.speech[..], NEW),
            &mut buf,
        );
        let exp = q_new - self.q_old;
        self.q_old = q_new;
        self.q_max = [shift, self.q_max[0]];
        k.scale(&mut self.speech[..NEW], exp);
        k.scale(&mut self.exc[..EXC_PAST], exp);
        k.scale(&mut self.mem_syn, exp);
        k.scale(&mut self.mem_decim2, exp);
        k.scale(core::slice::from_mut(&mut self.mem_wsp), exp);
        k.scale(core::slice::from_mut(&mut self.mem_w0), exp);

        // the voice activity, and the LPC analysis up to the filter
        let r = autocorr(k, &self.speech);
        let (speech, a) = self.vad.run(k, &buf, power, &r);
        self.high.vad_hist = if speech { 0 } else { self.high.vad_hist.wrapping_add(1) };
        let noise = dtx && self.dtx.handler(speech);
        if !noise {
            prm.put(speech as i16, 1);
        }

        self.a = a.unwrap_or(self.a);
        let isp = k.az_isp(&self.a, &self.ispold);
        let a = k.int_isp(&self.ispold, &isp);
        self.ispold = isp;
        let mut isf = k.isp_isf(&isp);
        self.clip.isf(low && !noise, &isf);

        // weighted speech at 6.4 kHz
        let mut wsp = [0i16; L_FRAME];
        k.weigh_speech(&a, at(&self.speech[..], SPEECH - M), &mut wsp);
        let max = k.weighted_half(&mut wsp, &mut self.mem_wsp, &mut self.mem_decim2);
        let shift = (norm16(max.max(self.old_wsp_max)) - 3).min(0);
        self.old_wsp_max = max;
        k.scale(&mut wsp[..L_FRAME / 2], shift);
        self.wsp[OL_MAX..].copy_from_slice(&wsp[..L_FRAME / 2]);
        let exp = exp + (shift - self.old_wsp_shift);
        self.old_wsp_shift = shift;
        k.scale(&mut self.wsp[..OL_MAX], exp);
        self.ol.scale(k, exp);

        // open-loop pitch: once per frame at 6.60, twice above
        let single = mode == 0 && !noise;
        let half = L_FRAME / 4;
        let t_op = 2 * self.ol.search(k, &self.wsp[..OL_MAX + if single { 2 * half } else { half }]);
        self.vad.tone(self.ol.gain);
        let t_op2 = if single {
            t_op
        } else {
            let t = self.ol.search(k, &self.wsp[half..]);
            self.vad.tone(self.ol.gain);
            2 * t
        };
        self.wsp.copy_within(L_FRAME / 2.., 0);

        if noise {
            let mut exc = [0i16; L_FRAME];
            k.residu(&a[3], &self.speech[SPEECH - M..SPEECH + L_FRAME], &mut exc);
            for v in &mut exc {
                *v = shr16(*v, q_new);
            }
            self.dtx.push(&isf, energy(k, &exc), mode as u8);
            self.dtx.encode(k, &mut isf, &mut exc, prm);
            let aq = isp_az(&k.isf_isp(&isf));
            // the hangover is over: nothing is left for later
            debug_assert!(!High::low_later(self.dtx.hangover));
            for (i, exc) in exc.chunks_exact_mut(64).enumerate() {
                self.high.synthesis(k, &aq, at_mut(exc, 0), 0, at(speech16k, 80 * i), self.dtx.hangover, None, &mut [0; 64], i);
            }
            self.isfold = isf;
            self.reset_speech();
            self.speech.copy_within(L_FRAME.., 0);
            return MODE_SID;
        }

        // quantised ISFs
        if mode == 0 {
            let ind = isf::quant_36b(k, &mut isf, &mut self.past_isfq);
            prm.put_all(&ind, &[8, 8, 7, 7, 6]);
        } else {
            let ind = isf::quant_46b(k, &mut isf, &mut self.past_isfq);
            prm.put_all(&ind, &[8, 8, 6, 7, 7, 5, 5]);
        }
        let stab_fac = stability(&isf, &self.isfold);
        self.isfold = isf;
        let isp_q = k.isf_isp(&isf);
        if self.first_frame {
            self.first_frame = false;
            self.ispold_q = isp_q;
        }
        let aq = k.int_isp(&self.ispold_q, &isp_q);
        self.ispold_q = isp_q;
        let mut h1 = [[0i16; 64]; 4];
        let mut res = [[0i16; 64]; 4];
        let ap = k.start(&a, &aq, at(&self.speech[..], SPEECH - M), &mut h1, &mut res);
        if !speech {
            let exc = res.map(|r| r.map(|v| v >> q_new));
            self.dtx.push(&isf, energy(k, exc.as_flattened()), mode as u8);
        }

        let mut lags = lag_range(t_op);
        macro_rules! subframes {
            ($st:expr, $scratch:expr) => {
                for sf in 0..4 {
                    if sf == 2 && mode > 0 {
                        lags = lag_range(t_op2);
                    }
                    let absolute = sf == 0 || (sf == 2 && mode > 0);
                    let mut s = Subframe {
                        mode,
                        ap: &ap[sf],
                        h1: &h1[sf],
                        aq: &aq[sf],
                        res: &mut res[sf],
                        start: 64 * sf,
                        speech16k: at(speech16k, 80 * sf),
                        q_new,
                        shift,
                        absolute,
                        stab_fac,
                        scratch: $scratch.as_deref_mut(),
                    };
                    $st.subframe(k, &mut s, &mut lags, prm);
                }
            };
        }
        // 18 KB to clear, and 6.60 has no use for it
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut subframes = |st: &mut Self, mut scratch: Option<&mut codebook::Scratch>| subframes!(st, scratch);
            if mode > 0 {
                let mut scratch = codebook::Scratch::EMPTY;
                subframes(self, Some(&mut scratch));
            } else {
                subframes(self, None);
            }
        }
        // not a closure: that would not be compiled for what `k` stands for
        #[cfg(target_arch = "x86_64")]
        {
            let mut room;
            let mut scratch = None;
            if mode > 0 {
                room = codebook::Scratch::EMPTY;
                scratch = Some(&mut room);
            }
            subframes!(self, scratch);
        }
        if mode == 8 && High::low_later(self.dtx.hangover) {
            k.low_band_frame(&aq, &res, 4 + q_new, &mut self.high.low);
            // the four side by side: each is little work and a long wait
            for (e, end) in self.high.energies.iter().zip(GAIN_END) {
                prm.fill(end, nearest_gain(mult(high_gain(e), 32767)));
            }
        }
        crate::simd::last_to_start::<EXC_PAST>(&mut self.exc[..L_FRAME + EXC_PAST]);
        self.speech.copy_within(L_FRAME.., 0);
        mode
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn subframe<K: Kernels>(&mut self, k: K, s: &mut Subframe, lags: &mut (i16, i16), prm: &mut Prm) {
        let Subframe { mode, ap, aq, q_new, shift, .. } = *s;
        let low = mode <= 1;

        // impulse response of the weighted synthesis
        let mut h1 = *s.h1;
        let mut h2 = h1;
        k.scale(&mut h2, -2);
        k.scale(&mut h1, 1 + shift);
        let h1 = Response::new(k, &h1);

        // target: the weighted error of the past synthesis and the residual
        let res = &*s.res;
        let past: &mut [i16; EXC_PAST + 65] = at_mut(&mut self.exc[..], s.start);
        past[EXC_PAST..EXC_PAST + 64].copy_from_slice(res);
        let before: &[i16; M] = at(&self.speech[..], SPEECH + s.start - M);
        let mem: [i16; M] = core::array::from_fn(|i| sub(before[i], self.mem_syn[i]));
        // cn: the same in the residual domain, for the choice of pulse signs
        let (mut xn, mut cn) = ([0i16; 64], [0i16; 64]);
        k.targets(ap, aq, res, &mem, &mut self.mem_w0, &mut xn, &mut cn);

        k.scale(&mut xn, shift);

        // closed-loop pitch lag
        let (t0_min, t0_max) = *lags;
        debug_assert!(t0_max == t0_min + 15);
        let (fr2, fr1) = if low { (PIT_MIN, PIT_FR1_8B) } else { (PIT_FR2, PIT_FR1_9B) };
        let [xx] = k.dots([&xn], [&xn]);
        let (t0, t0_frac) = closed_loop(k, &past[..], &xn, xx, &h1, t0_min, s.absolute, fr2, fr1);
        if s.absolute {
            let index = if low {
                if t0 < PIT_FR1_8B {
                    2 * t0 + (t0_frac >> 1) - 2 * PIT_MIN
                } else {
                    t0 - PIT_FR1_8B + 2 * (PIT_FR1_8B - PIT_MIN)
                }
            } else if t0 < PIT_FR2 {
                4 * t0 + t0_frac - 4 * PIT_MIN
            } else if t0 < PIT_FR1_9B {
                2 * t0 + (t0_frac >> 1) - 2 * PIT_FR2 + 4 * (PIT_FR2 - PIT_MIN)
            } else {
                t0 - PIT_FR1_9B + 4 * (PIT_FR2 - PIT_MIN) + 2 * (PIT_FR1_9B - PIT_FR2)
            };
            prm.put(index, if low { 8 } else { 9 });
            *lags = lag_range(t0);
        } else if low {
            prm.put(2 * (t0 - t0_min) + (t0_frac >> 1), 5);
        } else {
            prm.put(4 * (t0 - t0_min) + t0_frac, 6);
        }

        // the response with the filters of the algebraic codebook
        let t0_sharp = (t0 + (t0_frac > 2) as i16) as usize;
        k.shape_code(&mut h2, self.tilt_code, t0_sharp);
        let h2 = Response::new(k, &h2);

        // adaptive codebook, plain or low-passed
        let clip = self.clip.clip(low);
        let limit = |g: i16| if clip { g.min(GP_CLIP) } else { g };
        let (src, phase) = ltp_position(t0, t0_frac);
        k.pred_exc(past, src, phase);
        let e: &[i16; 66] = at(&past[..], EXC_PAST - 1);
        let mut code: [i16; 64] =
            core::array::from_fn(|i| ((5898 * (e[i] as i32 + e[i + 2] as i32) + 20972 * e[i + 1] as i32 + 0x4000) >> 15) as i16);
        let mut y = [[0i16; 64]; 2];
        if low {
            k.convolve_exc(&code, &h1, &mut y[1]);
        } else {
            k.convolve_exc2(&[at(e, 1), &code], &h1, &mut y);
        }
        let [y1, y2] = &mut y;
        let (gain_pit, coeff, xn2, plain): (_, _, &[i16; 64], _);
        let (one, both);
        if low {
            let (g, c) = gain_pitch(k, &xn, xx, y2);
            let g = limit(g);
            one = k.updt_tar(&xn, y2, g);
            (gain_pit, coeff, xn2, plain) = (g, c, &one, false);
        } else {
            let [(g1, c1), (g2, c2)] = gain_pitch2(k, &xn, xx, [y1, y2]);
            let (g1, g2) = (limit(g1), limit(g2));
            both = k.updt_tar2(&xn, [y1, y2], [g1, g2]);
            let ([d1, d2], [e1, e2]) = &both;
            // the first energy stops at 32 bits, the second is taken off it
            plain = sat32(*e1 * 2) as i64 <= *e2 * 2;
            prm.put(plain as i16, 1);
            (gain_pit, coeff, xn2) = if plain { (g1, c1, d1) } else { (g2, c2, d2) };
        }
        if !plain {
            past[EXC_PAST..EXC_PAST + 64].copy_from_slice(&code);
            *y1 = *y2;
        }

        // algebraic codebook
        let mut cn = k.updt_tar(&cn, at(&past[..], EXC_PAST), gain_pit);
        k.scale(&mut cn, shift);
        let mut dn = [0i16; 64];
        k.cor_h(&h2, xn2, &mut dn);
        if let Some(scratch) = s.scratch.as_deref_mut() {
            let ind = code::search_4t(k, &code::BOOKS[mode - 1], &mut dn, &cn, &h2.h, &mut code, y2, scratch);
            let bits = &INDEX_BITS[mode - 1];
            prm.put_all(&ind[..4], &bits[..4]);
            if mode > 4 {
                prm.put_all(&ind[4..], &bits[4..]);
            }
        } else {
            prm.put(code::search_2t(k, &mut dn, &cn, &h2.h, &mut code, y2), 12);
        }
        let energy = k.shape_code(&mut code, self.tilt_code, t0_sharp);

        // gains
        let g = quant_gain(k, &xn, y1, q_new + shift, y2, energy, &coeff, low, gain_pit, clip, &mut self.gain);
        prm.put(g.index, if low { 6 } else { 7 });
        let gain_pit = g.pitch;
        self.clip.pitch_gain(low, gain_pit);
        let gain_code = round(shl32(g.code, q_new));
        let voice_fac = voice_factor(k, at(&past[..], EXC_PAST), shift, gain_pit, energy, gain_code);
        self.tilt_code = (voice_fac >> 2) + 8192;

        // filter memories
        let l = shl32(l_mult(gain_code, y2[63]), 5 + shift).saturating_neg();
        let l = l_msu(l_mac(l, xn[63], 16384), y1[63], gain_pit);
        self.mem_w0 = round(shl32(l, 1 - shift));
        let exc: &mut [i16; 64] = at_mut(&mut past[..], EXC_PAST);
        let unmixed = *exc;
        k.mix_exc(exc, &code, gain_code, gain_pit);
        let mut syn = *exc;
        if mode != 8 {
            k.syn_filt(aq, &mut syn, &self.mem_syn);
        } else {
            // the decoder's anti-sparseness and enhancement, for the high band
            let mut exc2 = unmixed;
            let (h, l) = split(g.code);
            let fac = mult(s.stab_fac, 16384i16.wrapping_sub(voice_fac >> 1));
            self.l_gc_thres = if g.code < self.l_gc_thres {
                l_add(g.code, mul_32by16(h, l, 6226)).min(self.l_gc_thres)
            } else {
                mul_32by16(h, l, 27536).max(self.l_gc_thres)
            };
            let (h2, l2) = split(self.l_gc_thres);
            let g_code = l_add(mul_32by16(h, l, 32767i16.wrapping_sub(fac)), mul_32by16(h2, l2, fac));
            let gain_code = round(shl32(g_code, q_new));
            // code stays far below the size where these sums saturate
            k.enhance_exc(&mut exc2, &code, (voice_fac >> 3) + 4096, gain_code, gain_pit);
            let syn = Some((&mut syn, &self.mem_syn));
            let i = self.high.synthesis(k, aq, &mut exc2, q_new, s.speech16k, self.dtx.hangover, syn, s.res, s.start / 64);
            prm.put(i, 4);
            debug_assert_eq!(prm.pos, GAIN_END[s.start / 64]);
        }
        self.mem_syn = last16(&syn);
    }
}

/// What `State::subframe` works on.
struct Subframe<'a> {
    mode: usize,
    /// A(z / 0.92), and `Target::responses`.
    ap: &'a [i16; M + 1],
    h1: &'a [i16; 64],
    aq: &'a [i16; M + 1],
    /// The LPC residual; `High::synthesis` leaves something else here.
    res: &'a mut [i16; 64],
    /// Its first sample in the frame, and where its past starts in `State::exc`.
    start: usize,
    speech16k: &'a [i16; L_SUBFR16K],
    q_new: i16,
    shift: i16,
    /// The pitch lag is coded on its own, not relative to the last one.
    absolute: bool,
    stab_fac: i16,
    /// Of the codebook search, but at 6.60; cleared once, not per subframe.
    scratch: Option<&'a mut codebook::Scratch>,
}

/// Bits of the codebook indices per mode from 8.85 on.
static INDEX_BITS: [[usize; 8]; 8] = [
    [5, 5, 5, 5, 0, 0, 0, 0],
    [9, 9, 9, 9, 0, 0, 0, 0],
    [13, 13, 9, 9, 0, 0, 0, 0],
    [13, 13, 13, 13, 0, 0, 0, 0],
    [2, 2, 2, 2, 14, 14, 14, 14],
    [10, 10, 2, 2, 10, 10, 14, 14],
    [11; 8],
    [11; 8],
];

/// Where the gains of the high band end in a frame of 23.85: behind the voice activity,
/// 46 bits of ISFs, and subframes of 109 and 106 bits in turns.
const GAIN_END: [usize; 4] = [156, 262, 371, 477];

/// `N` elements of `x` from `o` on.
#[inline(always)]
fn at<const N: usize>(x: &[i16], o: usize) -> &[i16; N] {
    x[o..o + N].first_chunk().unwrap()
}
#[inline(always)]
fn at_mut<const N: usize>(x: &mut [i16], o: usize) -> &mut [i16; N] {
    x[o..o + N].first_chunk_mut().unwrap()
}

/// Energy of a residual as the noise estimator takes it: half of a sum that
/// stops at 32 bits.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn energy<K: Kernels>(k: K, x: &[i16]) -> i32 {
    sat32(k.energy(x) * 2) >> 1
}

/// Stability factor from the distance to the last ISFs.
fn stability(isf: &[i16; M], old: &[i16; M]) -> i16 {
    let l = isf[..M - 1].iter().zip(old).fold(0i32, |l, (&a, &b)| {
        let t = sub(a, b);
        l_mac(l, t, t)
    });
    let t = mult(hi(shl32(l, 8)), 26214);
    shl16(sub(20480, t), 1).max(0)
}

impl High {
    /// `synthesis`: what the decoder makes of the subframe below 6.4 kHz, and
    /// the index of the gain that brings its noise to the level of the input's
    /// 6-7 kHz band. `syn`: the excitation and memory of the synthesis the target
    /// is made of, which is filtered along with the noise. With `low_later`, `exc` is
    /// left in `later` for `low_band_frame` after the last subframe, and the energies of
    /// subframe `sf` for `high_gain`: no index then, but 0.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn synthesis<K: Kernels>(
        &mut self,
        k: K,
        aq: &[i16; M + 1],
        exc: &mut [i16; 64],
        q_new: i16,
        input: &[i16; L_SUBFR16K],
        hangover: i16,
        syn: Option<(&mut [i16; 64], &[i16; M])>,
        later: &mut [i16; 64],
        sf: usize,
    ) -> i16 {
        let synth = if Self::low_later(hangover) {
            *later = *exc;
            None
        } else {
            Some(k.low_band_enc(aq, &low_input(aq, exc, 4 + q_new), &mut self.low))
        };

        // noise at the level of the excitation
        let mut hf = [0i16; L_SUBFR16K];
        k.noise_fill(&mut hf, &mut self.seed2);
        k.scale(&mut exc[..], -3);
        let (energy_exc, energy_hf) = (k.energy(&exc[..]), k.energy(&hf[..]));
        // the input's band here, where the energies are waited for
        let energy_in = k.band_energy(input, &mut self.mem_hf2, true);
        let (l, e) = dot12(energy_exc);
        let (l, e) = ratio(energy_hf, hi(l), e - 2 * (q_new - 3));
        let g = hi(shl32(l, e + 1));
        let ap = k.colour(&mut hf, g, aq);

        match syn {
            Some((syn, mem)) => k.syn_filt2([aq, &ap], [syn, &mut hf], [mem, &self.mem_syn_hf]),
            None => k.syn_filt(&ap, &mut hf, &self.mem_syn_hf),
        }
        self.mem_syn_hf = last16(&hf);
        let energy_hf = k.band_energy(&hf, &mut self.mem_hf, false);

        self.energies[sf] = [energy_in, energy_hf];
        let Some(synth) = synth else {
            self.gain_alpha = 32767;
            return 0;
        };
        self.gain_alpha = mult(self.gain_alpha, hi(l_mult(hangover, 4681).wrapping_shl(15)));
        let g = mult(high_gain(&self.energies[sf]), self.gain_alpha);
        nearest_gain(add(g, mult(32767 - self.gain_alpha, self.tilt_gain(k, &synth) >> 1)))
    }

    /// Whether the gain takes nothing from the synthesis below 6.4 kHz: then only its
    /// filters' memory is wanted, and once a frame is enough.
    fn low_later(hangover: i16) -> bool {
        hangover > 6
    }

    /// The gain expected from the tilt of the synthesis.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn tilt_gain<K: Kernels>(&self, k: K, synth: &[i16; 64]) -> i16 {
        let e0 = k.energy(synth) * 2 + 1;
        let (l0, l1) = if e0 <= MAX_32 as i64 {
            (e0 as i32, (k.lag1(synth) * 2 + 1) as i32)
        } else {
            // the lag-1 sum may saturate on the way: term by term
            (MAX_32, synth.windows(2).fold(1, |l, w| l_mac(l, w[1], w[0])))
        };
        let e = norm32(l0);
        let t = hi(l1.wrapping_shl(e as u32));
        let fac = if t > 0 { div(t, hi(l0 << e)) } else { 0 };
        let g1 = 32767 - fac;
        let g = if self.vad_hist > 0 { mult(32767, shl16(mult(g1, 20480), 1)) } else { mult(32767, g1) };
        (if g != 0 { g + 1 } else { 0 }).max(3277)
    }
}
/// The gain between the energies of the input's band and of the noise.
fn high_gain(&[energy_in, energy_hf]: &[i64; 2]) -> i16 {
    let (l, e) = dot12(energy_in);
    let (l, e) = ratio(energy_hf, hi(l), e);
    hi(shl32(l, e))
}
/// Index of the nearest `HP_GAIN`, the first one on a tie, for g from 0 on: every gain
/// it is made of is. The largest g for each index, found by the search in the test.
fn nearest_gain(g: i16) -> i16 {
    static UP_TO: [i16; 16] = [4161, 5151, 6040, 6957, 7903, 8856, 9802, 10742, 11721, 12806, 14119, 15812, 18218, 21973, 28509, 32767];
    debug_assert!(g >= 0);
    UP_TO.iter().map(|&t| (g > t) as i16).sum()
}
/// 1 / sqrt(energy / (ener * 2^exp)) as mantissa and exponent.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn ratio(energy: i64, ener: i16, exp: i16) -> (i32, i16) {
    let (l, mut e) = dot12(energy);
    let mut t = hi(l);
    if t > ener {
        t >>= 1;
        e += 1;
    }
    isqrt_norm(deposit_h(div(t, ener)), sub(e, exp))
}

/// One encoder. Plain memory: no allocation, no pointers; the caller decides
/// where it lives.
pub struct Encoder {
    simd: Simd,
    format: Format,
    st: State,
    // frame types sent; no reset touches these
    sid_update_counter: i16,
    prev_tx: TxType,
}

impl Encoder {
    pub fn new(format: Format) -> Self {
        Self::with_simd(format, Simd::detect())
    }
    pub fn with_simd(format: Format, simd: Simd) -> Self {
        Self { simd, format, st: State::INIT, sid_update_counter: 3, prev_tx: TxType::Speech }
    }
    /// Back to the initial state, except the SID schedule (as in the C).
    pub fn reset(&mut self) {
        self.st.reset();
    }

    /// Encode 20 ms. `mode` 0..=8 (6.60 to 23.85 kbit/s; above: 23.85), `dtx`
    /// allows comfort-noise frames. Returns the octets written to `out`.
    pub fn encode(&mut self, mode: u8, dtx: bool, pcm: &[i16; FRAME], out: &mut [u8; OUT_MAX]) -> usize {
        match self.format {
            Format::Serial => self.frame(mode, dtx, pcm, |_, prm, sent, mode, tx| pack_serial(prm, sent, mode, tx, out)),
            Format::Storage => self.encode_storage(mode, dtx, pcm, out.first_chunk_mut().unwrap()),
        }
    }
    /// [`Encoder::encode`] in the storage format, whatever the format of this encoder is.
    pub fn encode_storage(&mut self, mode: u8, dtx: bool, pcm: &[i16; FRAME], out: &mut [u8; STORAGE_MAX]) -> usize {
        self.frame(mode, dtx, pcm, |simd, prm, sent, mode, tx| pack_storage(simd, prm, sent, mode, tx, out))
    }
    /// Encodes a frame and hands its parameters, the kind of frame sent, the mode and the type to `pack`.
    #[inline(always)]
    fn frame(&mut self, mode: u8, dtx: bool, pcm: &[i16; FRAME], pack: impl FnOnce(Simd, &Prm, usize, usize, TxType) -> usize) -> usize {
        let mode = mode.min(8) as usize;
        let homing = pcm.iter().all(|&v| v == EHF_MASK);
        let mut input = [crate::simd::zero(); FRAME];
        for (v, &p) in input.iter_mut().zip(pcm) {
            *v = p & !3;
        }
        let mut prm = Prm::EMPTY;
        let sent =
            with_simd!(self.simd, k => self.st.encode(k, mode, dtx, &input, &mut prm), avx2::encode(k, &mut self.st, mode, dtx, &input, &mut prm));
        let tx = self.schedule(sent == MODE_SID);
        let n = pack(self.simd, &prm, sent, mode, tx);
        if homing {
            self.reset();
        }
        n
    }

    /// Frame type: the first SID, an update after 3 frames, then every 8th.
    fn schedule(&mut self, noise: bool) -> TxType {
        let tx = if !noise {
            self.sid_update_counter = 8;
            TxType::Speech
        } else {
            self.sid_update_counter = self.sid_update_counter.wrapping_sub(1);
            if self.prev_tx == TxType::Speech {
                self.sid_update_counter = 3;
                TxType::SidFirst
            } else if self.sid_update_counter == 0 {
                self.sid_update_counter = 8;
                TxType::SidUpdate
            } else {
                TxType::NoData
            }
        };
        self.prev_tx = tx;
        tx
    }
}

fn pack_serial(prm: &Prm, sent: usize, mode: usize, tx: TxType, out: &mut [u8; OUT_MAX]) -> usize {
    let head = [TX_FRAME_TYPE, tx as u16, mode as u16];
    let bits = (0..MODE_BITS[sent]).map(|i| if prm.b[i / 8] << (i % 8) & 0x80 != 0 { 127i16 } else { -127 } as u16);
    for (o, w) in out.chunks_exact_mut(2).zip(head.into_iter().chain(bits)) {
        o.copy_from_slice(&w.to_ne_bytes());
    }
    2 * (3 + MODE_BITS[sent])
}

/// `PackBits`, format 2: ToC with the quality bit, then the bits by importance.
fn pack_storage(simd: Simd, prm: &Prm, sent: usize, mode: usize, tx: TxType, out: &mut [u8; STORAGE_MAX]) -> usize {
    if tx == TxType::NoData {
        out[0] = 15 << 3 | 4;
        return 1;
    }
    out[0] = (sent as u8) << 3 | 4;
    let order = &SORTED[sent];
    let n = order.len.div_ceil(8);
    let data = &mut out[1..=n];
    let mut bits = [0; BITS_LEN / 8 + 8];
    if tx != TxType::SidFirst {
        let b = prm.b.first_chunk().unwrap();
        with_simd!(simd, k => k.unpack(order, b, &mut bits), k.unpack(order, b, &mut bits));
    }
    data.copy_from_slice(&bits[..n]);
    if sent == MODE_SID {
        // SID type and the mode of the speech around it
        data[n - 1] |= ((tx == TxType::SidUpdate) as u8) << 4 | (mode as u8 & 15);
    }
    1 + n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every gain, against the search of the C.
    #[test]
    fn nearest_gain_is_the_nearest() {
        for g in 0..=i16::MAX {
            let mut best = (32767, 0);
            for (i, &t) in HP_GAIN.iter().enumerate() {
                let d = g as i32 - t as i32;
                let d = (d.wrapping_mul(d) >> 15).min(32767);
                if d < best.0 {
                    best = (d, i as i16);
                }
            }
            assert_eq!(nearest_gain(g), best.1, "{g}");
        }
    }
    /// Four bits left out and filled in later against all in order, at every bit.
    #[test]
    fn fill_is_put() {
        for before in 0..=16 {
            for v in 0..16 {
                let (mut a, mut b) = (Prm::EMPTY, Prm::EMPTY);
                for (p, v) in [(&mut a, v), (&mut b, 0)] {
                    p.put(-1, 16);
                    p.put(-1, before);
                    p.put(v, 4);
                }
                let end = b.pos;
                for p in [&mut a, &mut b] {
                    p.put(0x2aaa, 14);
                    p.put(-1, 16);
                }
                b.fill(end, v);
                assert_eq!(a.b, b.b, "{before} {v}");
            }
        }
    }
    /// Several at once against one after the other, from every bit of an octet on.
    #[test]
    fn put_all_is_put() {
        let mut seed = 1i16;
        for round in 0..200_000 {
            let mut next = || {
                seed = seed.wrapping_mul(31821).wrapping_add(13849);
                seed
            };
            let (v, n): ([i16; 4], [usize; 4]) = (core::array::from_fn(|_| next()), core::array::from_fn(|_| (next() as u16 % 15) as usize));
            let (mut p, mut q) = (Prm::EMPTY, Prm::EMPTY);
            for p in [&mut p, &mut q] {
                p.put(-1, round % 16);
            }
            p.put_all(&v, &n);
            v.iter().zip(n).for_each(|(&v, n)| q.put(v, n));
            assert!((p.pos, p.open) == (q.pos, q.open) && p.b == q.b, "{v:?} in {n:?} bits from {}", round % 16);
        }
    }
    /// Every value and width, against one bit at a time.
    #[test]
    fn put_is_bit_by_bit() {
        for n in 0..=16 {
            for v in i16::MIN..=i16::MAX {
                let mut p = Prm::EMPTY;
                p.put(-1, 3);
                p.put(v, n);
                p.put(-1, 2);
                let want = |i: usize| if (3..n + 3).contains(&i) { (v >> (n + 2 - i)) as u8 & 1 } else { (i < n + 5) as u8 };
                assert!(p.pos == n + 5 && (0..32).all(|i| p.b[i / 8] >> (7 - i % 8) & 1 == want(i)), "{v} in {n} bits");
            }
        }
    }
}
