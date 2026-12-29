//! Discontinuous transmission: frame-type state machine and comfort noise.

use super::kernels::{Kernels, M};
use super::lpc::disf_ns;
use super::ops::*;
use super::{Bits, RxType};
use crate::tables::ISF_INIT;

const HIST: usize = 8;
const MAX_EMPTY_THRESH: i16 = 50;
const HANG_CONST: i16 = 7;
const ELAPSED_FRAMES_THRESH: i16 = 24 + 7 - 1;
const ISF_GAP: i16 = 128;
const ISF_DITH_GAP: i16 = 448;
const ISF_FACTOR_LOW: i16 = 256;
const ISF_FACTOR_STEP: i16 = 2;
const GAIN_FACTOR: i16 = 75;
const SEED: i16 = 21845;
pub const L_FRAME: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DtxState {
    Speech,
    Dtx,
    Mute,
}

#[derive(Clone, Copy)]
pub struct Dtx {
    since_last_sid: i16,
    true_sid_period_inv: i16,
    log_en: i16,
    old_log_en: i16,
    isf: [i16; M],
    isf_old: [i16; M],
    cng_seed: i16,
    isf_hist: [[i16; M]; HIST],
    log_en_hist: [i16; HIST],
    /// 0..HIST
    hist_ptr: usize,
    hangover_count: i16,
    ana_elapsed_count: i16,
    sid_frame: bool,
    valid_data: bool,
    hangover_added: bool,
    pub global_state: DtxState,
    data_updated: bool,
    dither_seed: i16,
    cn_dith: bool,
    /// Frames since the last one with voice activity.
    vad_hist: i16,
}

impl Dtx {
    pub const INIT: Self = Self {
        since_last_sid: 0,
        true_sid_period_inv: 1 << 13,
        log_en: 3500,
        old_log_en: 3500,
        isf: ISF_INIT,
        isf_old: ISF_INIT,
        cng_seed: SEED,
        isf_hist: [ISF_INIT; HIST],
        // the history holds eighths, for the mean of eight
        log_en_hist: [3500 >> 3; HIST],
        hist_ptr: 0,
        hangover_count: HANG_CONST,
        ana_elapsed_count: 32767,
        sid_frame: false,
        valid_data: false,
        hangover_added: false,
        global_state: DtxState::Speech,
        data_updated: false,
        dither_seed: SEED,
        cn_dith: false,
        vad_hist: 0,
    };

    fn next_hist(&self) -> usize {
        (self.hist_ptr + 1) % HIST
    }

    /// `rx_amr_wb_dtx_handler`: what to synthesise for this frame type.
    pub fn handle(&mut self, ft: RxType) -> DtxState {
        use RxType::*;
        let in_dtx = self.global_state != DtxState::Speech;
        let sid = matches!(ft, SidFirst | SidUpdate | SidBad);
        let new = if sid || (in_dtx && matches!(ft, NoData | SpeechBad | SpeechLost)) {
            self.since_last_sid = add(self.since_last_sid, 1);
            let muted = self.global_state == DtxState::Mute && matches!(ft, SidBad | SidFirst | SpeechLost | NoData);
            // a late SID_UPDATE brings new parameters: no reason to mute
            if muted || (ft != SidUpdate && self.since_last_sid > MAX_EMPTY_THRESH) {
                DtxState::Mute
            } else {
                DtxState::Dtx
            }
        } else {
            self.since_last_sid = 0;
            DtxState::Speech
        };

        // what the encoder must have done: hangover bookkeeping
        if !self.data_updated && ft == SidUpdate {
            self.ana_elapsed_count = 0;
        }
        self.ana_elapsed_count = add(self.ana_elapsed_count, 1);
        self.hangover_added = false;
        // NO_DATA in speech: DTX only if the encoder's hangover can be over
        let no_data = ft == NoData && (in_dtx || self.vad_hist >= HANG_CONST);
        if !(sid || no_data) {
            self.hangover_count = HANG_CONST;
        } else if self.ana_elapsed_count > ELAPSED_FRAMES_THRESH {
            self.hangover_added = true;
            self.ana_elapsed_count = 0;
            self.hangover_count = 0;
        } else if self.hangover_count == 0 {
            self.ana_elapsed_count = 0;
        } else {
            self.hangover_count -= 1;
        }

        if new != DtxState::Speech {
            self.sid_frame = sid;
            self.valid_data = ft == SidUpdate;
            if ft == SidBad {
                self.hangover_added = false;
            }
        }
        new
    }

    /// A frame decoded as speech: its VAD flag, None if it was bad.
    pub fn voice(&mut self, active: Option<bool>) {
        self.vad_hist = match active {
            Some(true) => 0,
            None if self.vad_hist == 0 => 0,
            _ => add(self.vad_hist, 1),
        };
    }

    /// `dtx_dec_amr_wb`: comfort-noise excitation and ISFs for one frame.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub fn decode<K: Kernels>(&mut self, k: K, exc: &mut [i16; L_FRAME], state: DtxState, bits: &mut Bits) -> [i16; M] {
        if self.hangover_added && self.sid_frame {
            // energy and ISFs averaged over the last eight speech frames
            let next = self.next_hist();
            self.isf_hist[next] = self.isf_hist[self.hist_ptr];
            self.log_en_hist[next] = self.log_en_hist[self.hist_ptr];
            let en = self.log_en_hist.iter().fold(0, |s, &e| add(s, e));
            self.log_en = (en >> 1).wrapping_add(1024).max(0);
            for j in 0..M {
                let s: i32 = self.isf_hist.iter().map(|h| h[j] as i32).sum();
                self.isf[j] = (s >> 3) as i16;
            }
        }
        if self.sid_frame {
            self.isf_old = self.isf;
            self.old_log_en = self.log_en;
            if self.valid_data {
                let len = self.since_last_sid.min(32);
                self.true_sid_period_inv = if len >= 2 { div(1 << 10, shl16(len, 10)) } else { 1 << 14 };
                let ind = [bits.get(6), bits.get(6), bits.get(6), bits.get(5), bits.get(5)];
                self.isf = disf_ns(&ind);
                let en = bits.get(6);
                self.cn_dith = bits.get(1) != 0;
                self.log_en = mult(shl16(en, 15 - 6), 12483);
                if !self.data_updated || self.global_state == DtxState::Speech {
                    self.isf_old = self.isf;
                    self.old_log_en = self.log_en;
                }
            }
        }
        if self.sid_frame && self.valid_data {
            self.since_last_sid = 0;
        }

        // interpolate between the last two SIDs
        let f = shl16(mult(shl16(self.since_last_sid, 10), self.true_sid_period_inv).min(1024), 4);
        let g = 16384i16.wrapping_sub(f);
        let mut l_en = l_mac(l_mult(f, self.log_en), g, self.old_log_en);
        let mut isf = [0i16; M];
        for i in 0..M {
            isf[i] = shl16(add(mult(f, self.isf[i]), mult(g, self.isf_old[i])), 1);
        }
        if self.cn_dith {
            dither(&mut isf, &mut l_en, &mut self.dither_seed);
        }

        // log energy -> level
        let l_en = l_en >> 9;
        let e = hi(l_en);
        let m = (l_sub(l_en, deposit_h(e)) >> 1) as i16;
        let level = pow2(e.wrapping_add(15), m);
        let s = norm32(level);
        let exp0 = 15 - s;
        let level = hi(level.wrapping_shl(s as u32));

        for v in exc.iter_mut() {
            *v = noise(&mut self.cng_seed) >> 4;
        }
        let (en, exp) = energy12(k.energy(exc));
        let (en, exp) = isqrt_norm(en, exp);
        let gain = mult(level, hi(en));
        let exp = exp.wrapping_add(exp0).wrapping_add(4);
        for v in exc.iter_mut() {
            *v = shl16(mult(*v, gain), exp);
        }

        if state == DtxState::Mute {
            let len = if self.since_last_sid > 0 { self.since_last_sid.min(32) } else { 8 };
            self.true_sid_period_inv = div(1 << 10, shl16(len, 10));
            self.since_last_sid = 0;
            self.old_log_en = self.log_en;
            // below zero too: the level goes on to nothing
            self.log_en = sub(self.log_en, 64);
        }
        if self.sid_frame && (self.valid_data || self.hangover_added) {
            self.since_last_sid = 0;
            self.data_updated = true;
        }
        isf
    }

    /// `dtx_dec_amr_wb_activity_update`: remember a speech frame, `energy` is that
    /// of its excitation.
    pub fn activity(&mut self, isf: &[i16; M], energy: i64) {
        self.hist_ptr = self.next_hist();
        self.isf_hist[self.hist_ptr] = *isf;
        let en = (energy * 2).min(MAX_32 as i64) as i32 >> 1;
        let (e, m) = log2(en);
        self.log_en_hist[self.hist_ptr] = shl16(e, 7).wrapping_add(m >> 8).wrapping_sub(1024);
    }
}

/// `CN_dithering`
fn dither(isf: &mut [i16; M], l_en: &mut i32, seed: &mut i16) {
    let mut rand = || {
        let a = noise(seed) >> 1;
        a.wrapping_add(noise(seed) >> 1)
    };
    *l_en = l_add(*l_en, l_mult(rand(), GAIN_FACTOR)).max(0);
    let mut fac = ISF_FACTOR_LOW;
    isf[0] = add(isf[0], mult_r(rand(), fac)).max(ISF_GAP);
    for i in 1..M - 1 {
        fac = add(fac, ISF_FACTOR_STEP);
        let t = add(isf[i], mult_r(rand(), fac));
        isf[i] = if sub(t, isf[i - 1]) < ISF_DITH_GAP { isf[i - 1].wrapping_add(ISF_DITH_GAP) } else { t };
    }
    isf[M - 2] = isf[M - 2].min(16384);
}
