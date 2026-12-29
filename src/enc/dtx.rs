//! Discontinuous transmission: hangover, noise parameters, frame types.

use super::isf::quant_noise;
use super::kernels::{Kernels, M};
use super::ops::*;
use super::Prm;
use crate::tables::{EN_ADJUST, ISF_INIT};

const HIST: usize = 8;
const HANG_CONST: i16 = 7;
const ELAPSED_FRAMES_THRESH: i16 = 24 + 7 - 1;
const INV_MED_THRESH: i16 = 14564;
const GAIN_THR: i16 = 180;
const L_FRAME: usize = 256;

#[derive(Clone, Copy)]
pub struct Dtx {
    isf_hist: [[i16; M]; HIST],
    log_en_hist: [i16; HIST],
    hist_ptr: usize,
    cng_seed: i16,
    pub hangover: i16,
    ana_elapsed: i16,
    /// Distances between the frames of the history, and their sums.
    d: [i32; 28],
    sum_d: [i32; HIST],
}

impl Dtx {
    pub const INIT: Self = Self {
        isf_hist: [ISF_INIT; HIST],
        log_en_hist: [0; HIST],
        hist_ptr: 0,
        cng_seed: 21845,
        hangover: HANG_CONST,
        ana_elapsed: 32767,
        d: [0; 28],
        sum_d: [0; HIST],
    };

    /// `tx_dtx_handler`: is this frame comfort noise?
    pub fn handler(&mut self, speech: bool) -> bool {
        self.ana_elapsed = add(self.ana_elapsed, 1);
        if speech {
            self.hangover = HANG_CONST;
            return false;
        }
        if self.hangover == 0 {
            self.ana_elapsed = 0;
            return true;
        }
        self.hangover -= 1;
        sub(add(self.ana_elapsed, self.hangover), ELAPSED_FRAMES_THRESH) < 0
    }

    /// `dtx_buffer`: one more frame of ISFs and energy.
    pub fn push(&mut self, isf: &[i16; M], ener: i32, mode: u8) {
        self.hist_ptr = (self.hist_ptr + 1) % HIST;
        self.isf_hist[self.hist_ptr] = *isf;
        let (e, m) = log2(ener);
        let l = add(shl16(e, 7), shr16(m, 15 - 7));
        self.log_en_hist[self.hist_ptr] = sub(l, add(1024, EN_ADJUST[mode.min(8) as usize]));
    }

    /// `dtx_enc`: writes a SID frame; `isf` becomes the noise's, `exc` noise.
    pub fn encode<K: Kernels>(&mut self, k: K, isf: &mut [i16; M], exc: &mut [i16; L_FRAME], prm: &mut Prm) {
        let log_en = self.log_en_hist.iter().fold(0, |s, &v| add(s, v));
        *isf = self.average_isf();
        let l = mult(add(log_en >> 2, 512), 21504);
        let index = (l >> 6).clamp(0, 63);

        for (i, bits) in quant_noise(k, isf).into_iter().zip([6, 6, 6, 5, 5]) {
            prm.put(i, bits);
        }
        prm.put(index, 6);
        prm.put(self.dithering() as i16, 1);

        // the noise the decoder will make
        let l = mult(index << 9, 12483);
        let level = pow2((l >> 10) + 15, (l & 0x3ff) << 5);
        let n = norm32(level);
        let level = hi(level << n);
        for e in exc.iter_mut() {
            *e = noise(&mut self.cng_seed) >> 4;
        }
        let (l, e) = dot12(k.energy(&exc[..]));
        let (l, e) = isqrt_norm(l, e);
        let gain = mult(level, hi(l));
        let e = 15 - n + e + 4;
        for x in exc.iter_mut() {
            *x = shl16(mult(*x, gain), e);
        }
    }

    /// `find_frame_indices` and `aver_isf_history`: mean of the ISFs, with up
    /// to two outliers replaced by the median frame.
    fn average_isf(&mut self) -> [i16; M] {
        let mut j = 0;
        for i in 0..HIST - 1 {
            // j = 6, 12, 17, 21, 24, 26, 27: distances to the oldest frame
            j += HIST - 1 - i;
            self.sum_d[i] = l_sub(self.sum_d[i], self.d[j - 1]);
        }
        self.sum_d.copy_within(0..HIST - 1, 1);
        self.sum_d[0] = 0;
        let (mut i, mut t) = (27, 0);
        while i >= 12 {
            t += 1;
            for j in (1..=t).rev() {
                self.d[i - j + 1] = self.d[i - j - t];
            }
            i -= t;
        }
        for i in 1..HIST {
            let p = (self.hist_ptr + HIST - i) % HIST;
            let mut l = 0;
            for (&a, &b) in self.isf_hist[self.hist_ptr].iter().zip(&self.isf_hist[p]) {
                let t = sub(a, b);
                l = l_mac(l, t, t);
            }
            self.d[i - 1] = l;
            self.sum_d[0] = l_add(self.sum_d[0], l);
            self.sum_d[i] = l_add(self.sum_d[i], l);
        }

        // farthest, second farthest and nearest to all others
        let s = &self.sum_d;
        let above = |a: i32, b: i32| l_sub(a, b) > 0;
        let (mut max, mut med) = (0, 0);
        for i in 1..HIST {
            if above(s[i], s[max]) {
                max = i;
            }
            if above(s[med], s[i]) {
                med = i;
            }
        }
        let mut second = None;
        let mut max2 = -MAX_32;
        for i in 0..HIST {
            if above(s[i], max2) && i != max {
                second = Some(i);
                max2 = s[i];
            }
        }
        let n = norm32(s[max]);
        let limit = s[med].wrapping_shl(n as u32);
        let outlier = |l: i32| l_mult(round(l), INV_MED_THRESH) > limit;
        let at = |i: usize| (self.hist_ptr + HIST - i) % HIST;
        let mut h = self.isf_hist;
        if outlier(s[max].wrapping_shl(n as u32)) {
            h[at(max)] = h[at(med)];
        }
        if let Some(i) = second.filter(|_| outlier(shl32(max2, n))) {
            h[at(i)] = h[at(med)];
        }
        core::array::from_fn(|j| (h.iter().map(|f| f[j] as i32).sum::<i32>() >> 3) as i16)
    }

    /// `dithering_control`: is the background not stationary?
    fn dithering(&self) -> bool {
        let isf = self.sum_d.iter().fold(0, |s, &v| l_add(s, v));
        let mean = self.log_en_hist.iter().fold(0, |s, &v| add(s, v)) >> 3;
        let gain = self.log_en_hist.iter().fold(0, |s, &v| add(s, sub(v, mean).saturating_abs()));
        isf >> 26 > 0 || gain > GAIN_THR
    }
}
