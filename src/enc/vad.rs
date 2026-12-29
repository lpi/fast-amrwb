//! Voice activity detection (3GPP TS 26.194), after `wb_vad.c`.

use super::kernels::{Kernels, M};
use super::ops::*;

pub const FRAME_LEN: usize = 256;
/// Bands of the filter bank.
pub const BANDS: usize = 12;

const TONE_THR: i16 = 21298;
const POW_TONE_THR: i32 = 686080;
const VAD_POW_LOW: i32 = 30000;
const SP_EST_COUNT: i16 = 80;
const SP_ACTIVITY_COUNT: i16 = 25;
const ALPHA_SP: i16 = 4915;
const SPEECH_LEVEL_INIT: i16 = 2050;
const MIN_SPEECH_LEVEL1: i16 = 129;
const MIN_SPEECH_LEVEL2: i16 = 410;
const MIN_SPEECH_SNR: i16 = 4096;
const ALPHA_UP1: i16 = 1638;
const ALPHA_DOWN1: i16 = 2097;
const ALPHA_UP2: i16 = 491;
const ALPHA_DOWN2: i16 = 1867;
const ALPHA3: i16 = 1638;
const ALPHA4: i16 = 3276;
const ALPHA5: i16 = 16383;
const THR_MIN: i16 = 204;
const THR_HIGH: i16 = 768;
const NO_P1: i16 = 31744;
const NO_SLOPE: i16 = 1509;
const SP_CH_MIN: i16 = -96;
const SP_CH_MAX: i16 = 96;
const SP_P1: i16 = 22527;
const SP_SLOPE: i16 = -1339;
const HANG_HIGH: i16 = 12;
const HANG_LOW: i16 = 2;
const HANG_P1: i16 = 217;
const HANG_SLOPE: i16 = -1110;
const BURST_HIGH: i16 = 8;
const BURST_P1: i16 = 768;
const BURST_SLOPE: i16 = 297;
const STAT_COUNT: i16 = 20;
pub const STAT_THR_LEVEL: i16 = 184;
const STAT_THR: i16 = 1000;
pub const NOISE_MIN: i16 = 40;
pub const NOISE_MAX: i16 = 20000;
const NOISE_INIT: i16 = 150;
/// Coefficients of the all-pass filters: of the third-order halving filters, of
/// the two branches of the fifth-order ones.
pub const COEFF3: i16 = 13363;
pub const COEFF5_1: i16 = 21955;
pub const COEFF5_2: i16 = 6390;

#[derive(Clone, Copy)]
pub struct Vad {
    bckr_est: [i16; BANDS],
    ave_level: [i16; BANDS],
    old_level: [i16; BANDS],
    bank: Bank,
    burst_count: i16,
    hang_count: i16,
    stat_count: i16,
    /// Decisions of the last 15 frames, newest in bit 14.
    vadreg: i16,
    tone_flag: i16,
    sp_est_cnt: i16,
    sp_max: i16,
    sp_max_cnt: i16,
    speech_level: i16,
    prev_pow_sum: i32,
}

/// Memory of the filter bank.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Bank {
    /// Per band the level of the last three quarters of a frame.
    pub sub_level: [i16; BANDS],
    pub data5: [[i16; 2]; 5],
    pub data3: [i16; 6],
}

/// log2 with 10 fractional bits, negated and offset.
fn ilog2(mant: i16) -> i16 {
    let mant = mant.max(1);
    let ex = norm16(mant);
    let mut m = mant << ex;
    for _ in 0..3 {
        m = mult(m, m);
    }
    let l = l_mult(m, m);
    let ex2 = norm32(l);
    let m = hi(l << ex2);
    let r = add((ex + 16) << 10, ex2 << 6);
    sub(add(r, 127), m >> 8)
}

/// Half sum and half difference.
#[inline(always)]
fn butterfly(a: i16, b: i16) -> (i16, i16) {
    (((a as i32 + b as i32) >> 1) as i16, ((a as i32 - b as i32) >> 1) as i16)
}
#[inline(always)]
fn filter5(x: &mut [i16; FRAME_LEN], i0: usize, i1: usize, data: &mut [i16; 2]) {
    let t0 = sub(x[i0], mult(COEFF5_1, data[0]));
    let t1 = add(data[0], mult(COEFF5_1, t0));
    data[0] = t0;
    let t0 = sub(x[i1], mult(COEFF5_2, data[1]));
    let t2 = add(data[1], mult(COEFF5_2, t0));
    data[1] = t0;
    (x[i0], x[i1]) = butterfly(t1, t2);
}
#[inline(always)]
fn filter3(x: &mut [i16; FRAME_LEN], i0: usize, i1: usize, data: &mut i16) {
    let t1 = sub(x[i1], mult(COEFF3, *data));
    let t2 = add(*data, mult(COEFF3, t1));
    *data = t1;
    (x[i0], x[i1]) = butterfly(x[i0], t2);
}

/// `level_calculation` from the sums of 2 * |x| over the first quarter of the
/// band's samples, which completes the last frame, and over the rest.
#[inline(always)]
pub fn level(first: i32, rest: i32, sub_level: &mut i16, scale: i16) -> i16 {
    let l = l_add(rest, shl32(*sub_level as i32, 16 - scale));
    *sub_level = hi(shl32(rest, scale));
    hi(shl32(l.wrapping_add(first), scale))
}
/// Scale of each band's level.
pub const SCALE: [i16; BANDS] = [17, 17, 17, 17, 16, 16, 16, 16, 15, 15, 15, 14];

impl Bank {
    pub const INIT: Self = Self { sub_level: [0; BANDS], data5: [[0; 2]; 5], data3: [0; 6] };
    /// `filter_bank`: the level per band, lowest first.
    pub fn run(&mut self, input: &[i16; FRAME_LEN]) -> [i16; BANDS] {
        let mut x = input.map(|v| v >> 1);
        let (d5, d3) = (&mut self.data5, &mut self.data3);
        for i in 0..128 {
            filter5(&mut x, 2 * i, 2 * i + 1, &mut d5[0]);
        }
        for i in 0..64 {
            filter5(&mut x, 4 * i, 4 * i + 2, &mut d5[1]);
            filter5(&mut x, 4 * i + 1, 4 * i + 3, &mut d5[2]);
        }
        for i in 0..32 {
            filter5(&mut x, 8 * i, 8 * i + 4, &mut d5[3]);
            filter5(&mut x, 8 * i + 2, 8 * i + 6, &mut d5[4]);
            filter3(&mut x, 8 * i + 3, 8 * i + 7, &mut d3[0]);
        }
        for i in 0..16 {
            filter3(&mut x, 16 * i, 16 * i + 8, &mut d3[1]);
            filter3(&mut x, 16 * i + 4, 16 * i + 12, &mut d3[2]);
            filter3(&mut x, 16 * i + 6, 16 * i + 14, &mut d3[3]);
        }
        for i in 0..8 {
            filter3(&mut x, 32 * i, 32 * i + 16, &mut d3[4]);
            filter3(&mut x, 32 * i + 8, 32 * i + 24, &mut d3[5]);
        }
        /// Step and first sample per band.
        const LAYOUT: [(usize, usize); BANDS] =
            [(32, 0), (32, 16), (32, 24), (32, 8), (16, 12), (16, 4), (16, 6), (16, 14), (8, 2), (8, 3), (8, 7), (4, 1)];
        core::array::from_fn(|b| {
            let (step, first) = LAYOUT[b];
            let sum = |x: &[i16]| x[first..].iter().step_by(step).fold(0i32, |l, v| l + ((v.saturating_abs() as i32) << 1));
            level(sum(&x[..FRAME_LEN / 4]), sum(&x[FRAME_LEN / 4..]), &mut self.sub_level[b], SCALE[b])
        })
    }
}

impl Vad {
    pub const INIT: Self = Self {
        bckr_est: [NOISE_INIT; BANDS],
        ave_level: [NOISE_INIT; BANDS],
        old_level: [NOISE_INIT; BANDS],
        bank: Bank::INIT,
        burst_count: 0,
        hang_count: 0,
        stat_count: 0,
        vadreg: 0,
        tone_flag: 0,
        sp_est_cnt: 0,
        sp_max: 0,
        sp_max_cnt: 0,
        speech_level: SPEECH_LEVEL_INIT,
        prev_pow_sum: 0,
    };
    /// `wb_vad_reset`, which leaves the stationarity counter alone.
    pub fn reset(&mut self) {
        *self = Self { stat_count: self.stat_count, ..Self::INIT };
    }

    /// `update_cntrl`: how stationary the signal is.
    fn update_control<K: Kernels>(&mut self, k: K, level: &[i16; BANDS]) {
        if self.tone_flag & 0x7c00 == 0x7c00 || self.vadreg & 0x7f80 == 0 || k.change(level, &self.ave_level) > STAT_THR {
            self.stat_count = STAT_COUNT;
        } else if self.vadreg & 0x4000 != 0 && self.stat_count != 0 {
            self.stat_count -= 1;
        }
        let alpha = if self.stat_count == STAT_COUNT {
            32767
        } else if self.vadreg & 0x4000 == 0 {
            ALPHA5
        } else {
            ALPHA4
        };
        k.approach(&mut self.ave_level, level, alpha);
    }

    fn hangover(&mut self, low_power: bool, hang_len: i16, burst_len: i16) -> bool {
        if low_power {
            self.burst_count = 0;
            self.hang_count = 0;
            return false;
        }
        if self.vadreg & 0x4000 != 0 {
            self.burst_count = self.burst_count.wrapping_add(1);
            if self.burst_count >= burst_len {
                self.hang_count = hang_len;
            }
            return true;
        }
        self.burst_count = 0;
        if self.hang_count > 0 {
            self.hang_count -= 1;
            return true;
        }
        false
    }

    fn noise_update<K: Kernels>(&mut self, k: K, level: &[i16; BANDS]) {
        self.update_control(k, level);
        let (up, down, step) = if self.vadreg & 0x7800 == 0 {
            (ALPHA_UP1, ALPHA_DOWN1, 2)
        } else if self.stat_count == 0 {
            (ALPHA_UP2, ALPHA_DOWN2, 2)
        } else {
            (0, ALPHA3, 0)
        };
        k.follow(&mut self.bckr_est, &self.old_level, up, down, step);
        self.old_level = *level;
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn decide<K: Kernels>(&mut self, k: K, level: &[i16; BANDS], pow_sum: i32) -> bool {
        let snr = k.snr(&self.bckr_est, level);
        let noise = mean_level(&self.bckr_est);
        let least = shl16(mult(noise, MIN_SPEECH_SNR), 3);
        self.speech_level = self.speech_level.max(least);
        // the differences are taken in 32 bits
        let slope = |s: i16, x: i16, x0: i16| ((s as i32 * (x as i32 - x0 as i32)) >> 15).min(32767) as i16;
        let t = add(slope(NO_SLOPE, ilog2(noise), NO_P1), THR_HIGH);
        let t2 = add(SP_CH_MIN, slope(SP_SLOPE, ilog2(self.speech_level.wrapping_sub(least)), SP_P1));
        let thr = add(t, t2.clamp(SP_CH_MIN, SP_CH_MAX)).max(THR_MIN);

        self.vadreg >>= 1;
        if snr > l_mult(thr, 512 * BANDS as i16) {
            self.vadreg |= 0x4000;
        }
        self.noise_update(k, level);
        let hang = add(slope(HANG_SLOPE, thr, HANG_P1), HANG_HIGH).max(HANG_LOW);
        let burst = add(slope(BURST_SLOPE, thr, BURST_P1), BURST_HIGH);
        self.hangover(pow_sum < VAD_POW_LOW, hang, burst)
    }

    /// `Estimate_Speech`
    fn estimate_speech(&mut self, level: i16) {
        if self.sp_est_cnt - self.sp_max_cnt > SP_EST_COUNT - SP_ACTIVITY_COUNT {
            self.sp_est_cnt = 0;
            self.sp_max = 0;
            self.sp_max_cnt = 0;
        }
        self.sp_est_cnt += 1;
        if (self.vadreg & 0x4000 != 0 || level > self.speech_level) && level > MIN_SPEECH_LEVEL1 {
            self.sp_max = self.sp_max.max(level);
            self.sp_max_cnt += 1;
            if self.sp_max_cnt >= SP_ACTIVITY_COUNT {
                let t = self.sp_max >> 1;
                if t > MIN_SPEECH_LEVEL2 {
                    self.speech_level = add(self.speech_level, mult_r(ALPHA_SP, sub(t, self.speech_level)));
                }
                self.sp_max = 0;
                self.sp_max_cnt = 0;
                self.sp_est_cnt = 0;
            }
        }
    }

    /// `wb_vad_tone_detection`, with the open-loop pitch gain.
    pub fn tone(&mut self, gain: i16) {
        self.tone_flag >>= 1;
        if gain > TONE_THR {
            self.tone_flag |= 0x4000;
        }
    }

    /// `wb_vad`: is this frame speech? And `levinson` of `r`, next to it.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub fn run<K: Kernels>(&mut self, k: K, x: &[i16; FRAME_LEN], energy: i64, r: &[(i16, i16); M + 1]) -> (bool, Option<[i16; M + 1]>) {
        let pow = (energy * 2).min(MAX_32 as i64) as i32;
        let pow_sum = l_add(pow, self.prev_pow_sum);
        self.prev_pow_sum = pow;
        if pow_sum < POW_TONE_THR {
            self.tone_flag &= 0x1fff;
        }
        let (level, a) = k.bank_and_levinson(x, &mut self.bank, r);
        let speech = self.decide(k, &level, pow_sum);
        self.estimate_speech(mean_level(&level));
        (speech, a)
    }
}
/// The sum of the squares of level / noise. Every noise is from `NOISE_MIN` to
/// `NOISE_MAX`: it begins and `follow` keeps it there. No level is negative: a
/// sum of 2 * |x| never leaves 31 bits.
pub fn snr(noise: &[i16; BANDS], level: &[i16; BANDS]) -> i32 {
    noise.iter().zip(level).fold(0, |snr, (&b, &l)| {
        let exp = norm16(b);
        let t = shl16(div(l >> 1, b << exp), exp - 6);
        l_mac(snr, t, t)
    })
}
/// The sum of the larger over the smaller of the level and its average.
pub fn change(level: &[i16; BANDS], ave: &[i16; BANDS]) -> i16 {
    level.iter().zip(ave).fold(0, |sum, (&l, &a)| {
        let num = l.max(a).max(STAT_THR_LEVEL);
        let denom = l.min(a).max(STAT_THR_LEVEL);
        let exp = norm16(denom);
        add(sum, shr16(div(num >> 1, denom << exp), 8 - exp))
    })
}
/// The average goes to the level by `alpha`.
pub fn approach(ave: &mut [i16; BANDS], level: &[i16; BANDS], alpha: i16) {
    for (a, &l) in ave.iter_mut().zip(level) {
        *a = add(*a, mult_r(alpha, sub(l, *a)));
    }
}
/// The noise goes to the last frame's level, up and down at different speeds.
pub fn follow(noise: &mut [i16; BANDS], old: &[i16; BANDS], up: i16, down: i16, step: i16) {
    for (b, &old) in noise.iter_mut().zip(old) {
        let t = old.wrapping_sub(*b);
        *b = if t < 0 { add(-2, add(*b, mult_r(down, t))).max(NOISE_MIN) } else { add(step, add(*b, mult_r(up, t))).min(NOISE_MAX) };
    }
}
/// Sum over the bands but the lowest, / 16.
fn mean_level(l: &[i16; BANDS]) -> i16 {
    hi(shl32(l[1..].iter().fold(0, |s, &v| l_add(s, v as i32)), 12))
}
