//! Algebraic codebook, gains, lag concealment and excitation post-processing.

use super::kernels::{impulse, Kernels, L_SUBFR};
use super::ops::*;
use crate::tables::*;

const NB_POS: i16 = 16;
const TRACKS: usize = 4;

// Which bits a track has is random: decided without branches.
#[inline(always)]
const fn dec_1p(index: i32, n: i32, offset: i16) -> i16 {
    (index & ((1 << n) - 1)) as i16 + offset + (((index >> n) & 1) as i16) * NB_POS
}
#[inline(always)]
const fn dec_2p(index: i32, n: i32, offset: i16) -> [i16; 2] {
    let mask = (1 << n) - 1;
    let p1 = ((index >> n) & mask) as i16;
    let p2 = (index & mask) as i16;
    let neg = ((index >> (2 * n)) & 1) as i16;
    // positions in falling order: the signs differ
    [p1 + offset + neg * NB_POS, p2 + offset + (neg ^ (p2 < p1) as i16) * NB_POS]
}
/// `offset` or half a range of 2^n further, as bit 2n - 1 says.
#[inline(always)]
const fn half(index: i32, n: i32, offset: i16) -> i16 {
    offset + (((index >> (2 * n - 1)) & 1) << (n - 1)) as i16
}
#[inline(always)]
const fn dec_3p(index: i32, n: i32, offset: i16) -> [i16; 3] {
    let [a, b] = dec_2p(index, n - 1, half(index, n, offset));
    [a, b, dec_1p(index >> (2 * n), n, offset)]
}
/// The bits of four pulses as the standard has them; `Shape` is made from this.
#[cfg(test)]
fn dec_4p(index: i32, n: i32, offset: i16) -> [i16; 4] {
    let n1 = n - 1;
    let j = offset + (1 << n1);
    match (index >> (4 * n - 2)) & 3 {
        0 => {
            let o = offset + (((index >> (4 * n1 + 1)) & 1) << n1) as i16;
            let [a, b] = dec_2p(index, n1 - 1, half(index, n1, o));
            let [c, d] = dec_2p(index >> (2 * n1), n1, o);
            [a, b, c, d]
        }
        1 => {
            let [b, c, d] = dec_3p(index, n1, j);
            [dec_1p(index >> (3 * n1 + 1), n1, offset), b, c, d]
        }
        2 => {
            let [a, b] = dec_2p(index >> (2 * n1 + 1), n1, offset);
            let [c, d] = dec_2p(index, n1, j);
            [a, b, c, d]
        }
        _ => {
            let [a, b, c] = dec_3p(index >> (n1 + 1), n1, offset);
            [a, b, c, dec_1p(index, n1, j)]
        }
    }
}
#[inline(always)]
fn dec_5p(index: i32, n: i32, offset: i16) -> [i16; 5] {
    let n1 = n - 1;
    let o = offset + (((index >> (5 * n - 1)) & 1) << n1) as i16;
    let [a, b, c] = dec_3p(index >> (2 * n + 1), n1, o);
    let [d, e] = dec_2p(index, n, offset);
    [a, b, c, d, e]
}
#[cfg(test)]
fn dec_6p(index: i32, n: i32, offset: i16) -> [i16; 6] {
    let n1 = n - 1;
    let up = (((index >> (6 * n - 5)) & 1) << n1) as i16;
    let (a, b) = (offset + up, offset + (1 << n1) - up);
    match (index >> (6 * n - 4)) & 3 {
        k @ (0 | 1) => {
            let [p, q, r, s, t] = dec_5p(index >> n, n1, a);
            [p, q, r, s, t, dec_1p(index, n1, if k == 0 { a } else { b })]
        }
        2 => {
            let [p, q, r, s] = dec_4p(index >> (2 * n1 + 1), n1, a);
            let [t, u] = dec_2p(index, n1, b);
            [p, q, r, s, t, u]
        }
        _ => {
            let [p, q, r] = dec_3p(index >> (3 * n1 + 1), n1, offset);
            let [s, t, u] = dec_3p(index, n1, offset + (1 << n1));
            [p, q, r, s, t, u]
        }
    }
}

/// Sum of the pulses on each of the 16 positions of a track, four bits each,
/// position 0 lowest, plus 8: six pulses reach 2..=14, so nothing carries.
pub type Track = u64;
const EMPTY: Track = 0x8888_8888_8888_8888;
/// `pos`: position 0..16, +16 for a negative sign.
#[inline(always)]
fn sum<const N: usize>(pos: [i16; N]) -> Track {
    pos.into_iter().fold(EMPTY, |s, p| {
        // the shift is taken modulo 64: the sign falls out
        let one = (1 as Track).wrapping_shl(4 * p as u32);
        s.wrapping_add(if p & NB_POS != 0 { one.wrapping_neg() } else { one })
    })
}

// Four and six pulses have several shapes, a random choice that a branch would
// get wrong most of the time. But a track is a sum: each shape is made of
// groups of one to three pulses in a range of 4 or 8 positions, and what a
// group adds is in a table by its bits.
/// Two pulses in 8 positions, 7 bits.
const PAIR_8: usize = 0;
/// Three in 4, 7 bits.
const TRIPLE_4: usize = 128;
/// Two in the half of 8 positions that bit 5 says; without that bit two in 4.
const PAIR_4: usize = 256;
/// Two in the half of 4 positions that bit 3 says.
const PAIR_2: usize = 320;
/// One in 8, 4 bits.
const ONE_8: usize = 336;
/// One in 4, 3 bits.
const ONE_4: usize = 352;
/// No pulse, one bit.
const NONE: usize = 360;
static GROUPS: [i32; 512] = {
    const fn add<const N: usize>(pos: [i16; N]) -> i32 {
        let (mut s, mut i) = (0, 0);
        while i < N {
            let one = 1 << (4 * (pos[i] & (NB_POS - 1)));
            s += if pos[i] & NB_POS != 0 { -one } else { one };
            i += 1;
        }
        s
    }
    let mut g = [0; 512];
    let mut i = 0;
    while i < 128 {
        let b = i as i32;
        g[PAIR_8 + i] = add(dec_2p(b, 3, 0));
        g[TRIPLE_4 + i] = add(dec_3p(b, 2, 0));
        if i < 64 {
            g[PAIR_4 + i] = add(dec_2p(b, 2, half(b, 3, 0)));
        }
        if i < 16 {
            g[PAIR_2 + i] = add(dec_2p(b, 1, half(b, 2, 0)));
            g[ONE_8 + i] = add([dec_1p(b, 3, 0)]);
        }
        if i < 8 {
            g[ONE_4 + i] = add([dec_1p(b, 2, 0)]);
        }
        i += 1;
    }
    g
};
/// The groups of one shape, whose bits follow each other from bit 0 on: how many bits,
/// where they go in the track (bit 8), where they are in `GROUPS` (bit 16) and the mask
/// of the bits (bit 25).
type Shape = [u32; 4];
/// `bits` bits, positions from `offset` on.
const fn group(bits: u32, table: usize, offset: u32) -> u32 {
    bits | (4 * offset) << 8 | (table as u32) << 16 | ((1 << bits) - 1) << 25
}
const NO_GROUP: u32 = group(0, NONE, 0);
/// Four pulses in 16 positions, by the bits from 13 on.
static FOUR: [Shape; 8] = {
    let mut t = [[NO_GROUP; 4]; 8];
    let mut i = 0;
    while i < 8 {
        let o = (i as u32 & 1) * 8;
        t[i] = match i >> 1 {
            0 => [group(6, PAIR_4, o), group(7, PAIR_8, o), NO_GROUP, NO_GROUP],
            1 => [group(6, PAIR_4, 8), group(4, ONE_8, 8), group(4, ONE_8, 0), NO_GROUP],
            2 => [group(7, PAIR_8, 8), group(7, PAIR_8, 0), NO_GROUP, NO_GROUP],
            _ => [group(4, ONE_8, 8), group(6, PAIR_4, 0), group(4, ONE_8, 0), NO_GROUP],
        };
        i += 1;
    }
    t
};
/// Six, by the bits from 16 on.
static SIX: [Shape; 64] = {
    let mut t = [[NO_GROUP; 4]; 64];
    let mut i = 0;
    while i < 64 {
        let a = (i as u32 >> 3 & 1) * 8;
        let b = 8 - a;
        t[i] = match (i >> 4, i >> 1 & 3) {
            (k @ (0 | 1), _) => {
                let o = a + (i as u32 >> 2 & 1) * 4;
                [group(4, ONE_8, if k == 0 { a } else { b }), group(7, PAIR_8, a), group(7, TRIPLE_4, o), NO_GROUP]
            }
            (2, 0) => {
                let o = a + (i as u32 & 1) * 4;
                [group(7, PAIR_8, b), group(4, PAIR_2, o), group(5, PAIR_4, o), NO_GROUP]
            }
            (2, 1) => [group(7, PAIR_8, b), group(7, TRIPLE_4, a + 4), group(3, ONE_4, a), NO_GROUP],
            (2, 2) => [group(7, PAIR_8, b), group(5, PAIR_4, a + 4), group(5, PAIR_4, a), NO_GROUP],
            (2, _) => [group(7, PAIR_8, b), group(3, ONE_4, a + 4), group(7, TRIPLE_4, a), NO_GROUP],
            _ => [group(6, PAIR_4, 8), group(4, ONE_8, 8), group(6, PAIR_4, 0), group(4, ONE_8, 0)],
        };
        i += 1;
    }
    t
};
#[inline(always)]
fn by_shape(index: i32, shape: &Shape) -> Track {
    // One group after the other: as independent terms the compiler puts them into
    // vectors, whose pipes the steps around this one need.
    let mut left = index as u64;
    shape.iter().fold(EMPTY, |s, &g| {
        let add = GROUPS[(g >> 16) as usize & 511 | (left & (g >> 25) as u64) as usize];
        // shifts are taken modulo 64
        left = left.wrapping_shr(g);
        s.wrapping_add((add as i64 as u64).wrapping_shl(g >> 8))
    })
}
/// Decode one track of `pulses` pulses.
pub fn dec_track(index: i32, pulses: usize) -> Track {
    match pulses {
        1 => sum([dec_1p(index, 4, 0)]),
        2 => sum(dec_2p(index, 4, 0)),
        3 => sum(dec_3p(index, 4, 0)),
        4 => by_shape(index, &FOUR[(index >> 13) as usize & 7]),
        5 => sum(dec_5p(index, 4, 0)),
        _ => by_shape(index, &SIX[(index >> 16) as usize & 63]),
    }
}

/// `dec_acelp_4p_in_64`: `index` holds each track's bits, `pulses` how many.
#[inline(always)]
pub fn dec_acelp_4t<K: Kernels>(k: K, index: &[i32; TRACKS], pulses: &[usize; TRACKS], code: &mut [i16; L_SUBFR]) {
    k.spread(&core::array::from_fn(|t| dec_track(index[t], pulses[t])), code);
}

/// `dec_acelp_2p_in_64`: two pulses, 12 bits.
pub fn dec_acelp_2t(index: i16, code: &mut [i16; L_SUBFR]) {
    *code = [0; L_SUBFR];
    let sign = |neg: bool| if neg { -512 } else { 512 };
    code[((index >> 5) & 0x3e) as usize] = sign((index >> 6) & 32 != 0);
    code[((index & 0x1f) << 1) as usize + 1] = sign(index & 32 != 0);
}

/// Gain predictor and concealment memory.
#[derive(Clone, Copy)]
pub struct GainMem {
    past_qua_en: [i16; 4],
    past_gain_pit: i16,
    past_gain_code: i16,
    prev_gc: i16,
    pbuf: [i16; 5],
    gbuf: [i16; 5],
    /// Pitch gains of good frames only: what [`lag_conceal`] looks at.
    pub pbuf2: [i16; 5],
}
impl GainMem {
    pub const INIT: Self =
        Self { past_qua_en: [-14336; 4], past_gain_pit: 0, past_gain_code: 0, prev_gc: 0, pbuf: [0; 5], gbuf: [0; 5], pbuf2: [0; 5] };
}
fn push5(b: &mut [i16; 5], v: i16) {
    b.copy_within(1.., 0);
    b[4] = v;
}
fn median5(x: &[i16; 5]) -> i16 {
    let mut x = *x;
    x.sort_unstable();
    x[2]
}

/// How good the frame is.
#[derive(Clone, Copy)]
pub struct Quality {
    pub bfi: bool,
    pub unusable: bool,
    pub prev_bfi: bool,
    /// Consecutive-loss state, 0..=6.
    pub state: usize,
    pub vad_hist: i16,
}

/// `dec_gain2_amr_wb`: (pitch gain Q14, code gain Q16). `index` has 6 or 7 bits
/// (`seven`), `code` is the energy of the code vector ([`energy12`]).
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn dec_gain2(index: i16, seven: bool, (l, e): (i32, i16), q: Quality, m: &mut GainMem) -> (i16, i32) {
    let (l, e) = isqrt_norm(l, e - 24);
    let gcode_inov = hi(shl32(l, e - 3));

    if q.bfi {
        let state = q.state.min(6);
        let (pdown, cdown) = if q.unusable { (PDOWN_UNUSABLE[state], CDOWN_UNUSABLE[state]) } else { (PDOWN_USABLE[state], CDOWN_USABLE[state]) };
        m.past_gain_pit = median5(&m.pbuf).min(15565);
        let gain_pit = mult(pdown, m.past_gain_pit);
        let g = median5(&m.gbuf);
        m.past_gain_code = if q.vad_hist > 2 { g } else { mult(cdown, g) };
        let sum: i32 = m.past_qua_en.iter().map(|&e| e as i32).sum();
        let en = ((sum >> 2) as i16).wrapping_sub(3072).max(-14336);
        push_en(m, en);
        push5(&mut m.gbuf, m.past_gain_code);
        push5(&mut m.pbuf, m.past_gain_pit);
        return (gain_pit, l_mult(m.past_gain_code, gcode_inov));
    }

    let l = PRED.iter().zip(&m.past_qua_en).fold(shl32(deposit_h(30), 8), |l, (&p, &e)| l_mac(l, p, e));
    let (e, frac) = dpf((hi(l) as i32 * 5443) >> 7);
    let gcode0 = pow2(14, frac) as i16;
    let i = index as usize * 2;
    let (gain_pit, g_code) = if seven { (T_QUA_GAIN7B[i], T_QUA_GAIN7B[i + 1]) } else { (T_QUA_GAIN6B[i], T_QUA_GAIN6B[i + 1]) };
    let mut gain = shl32(l_mult(g_code, gcode0), e - 14 + 4);
    if q.prev_bfi {
        let lim = l_mult(m.prev_gc, 5120);
        if gain > lim && gain > 6553600 {
            gain = lim;
        }
    }
    m.past_gain_code = round(shl32(gain, 3));
    m.past_gain_pit = gain_pit;
    m.prev_gc = m.past_gain_code;
    push5(&mut m.gbuf, m.past_gain_code);
    push5(&mut m.pbuf, gain_pit);
    push5(&mut m.pbuf2, gain_pit);
    let (h, lo) = dpf(gain);
    let gain = shl32(mul_32by16(h, lo, gcode_inov), 3);
    push_en(m, if seven { QUA_EN7B[index as usize] } else { QUA_EN6B[index as usize] });
    (gain_pit, gain)
}
/// Quantised energy of each code gain in the tables: 20 log10(g), Q10.
static QUA_EN7B: [i16; 128] = energies(&T_QUA_GAIN7B);
static QUA_EN6B: [i16; 64] = energies(&T_QUA_GAIN6B);
const fn energies<const N: usize>(gains: &[i16]) -> [i16; N] {
    let mut en = [0; N];
    let mut i = 0;
    while i < N {
        let (e, frac) = log2(gains[2 * i + 1] as i32);
        en[i] = (mul_32by16(e - 11, frac, 24660) >> 3) as i16;
        i += 1;
    }
    en
}
fn push_en(m: &mut GainMem, en: i16) {
    m.past_qua_en.copy_within(..3, 1);
    m.past_qua_en[0] = en;
}

/// `lagconceal`: the pitch lag of a bad frame.
pub fn lag_conceal(gain_hist: &[i16; 5], lag_hist: &[i16; 5], t0: i16, old_t0: i16, seed: &mut i16, unusable: bool) -> i16 {
    let last_gain = gain_hist[4];
    let sec_last_gain = gain_hist[3];
    let last_lag = lag_hist[0];
    let min_lag = lag_hist.iter().fold(last_lag, |m, &v| m.min(v));
    let max_lag = lag_hist.iter().fold(last_lag, |m, &v| m.max(v));
    let min_gain = gain_hist.iter().fold(gain_hist[0], |m, &v| m.min(v));
    let dif = sub(max_lag, min_lag);
    let loud = last_gain > 8192 && sec_last_gain > 8192;
    let mut random = || {
        let mut s = *lag_hist;
        s.sort_unstable();
        let d = sub(s[4], s[2]).min(40);
        let r = mult(d >> 1, noise(seed));
        add(mult(add(add(s[2], s[3]), s[4]), 10923), r)
    };
    let t = if unusable {
        if min_gain > 8192 && dif < 10 {
            old_t0
        } else if loud {
            last_lag
        } else {
            random()
        }
    } else {
        let mean = mult(lag_hist.iter().fold(0, |s, &v| add(s, v)), 6554);
        let d_max = t0.wrapping_sub(max_lag);
        let d_last = t0.wrapping_sub(last_lag);
        let inside = t0 > min_lag && t0 < max_lag;
        if (dif < 10 && t0 as i32 > min_lag as i32 - 5 && d_max < 5)
            || (loud && d_last as i32 + 10 > 0 && d_last < 10)
            || (min_gain < 6554 && last_gain == min_gain && inside)
            || (dif < 70 && inside)
            || (t0 > mean && t0 < max_lag)
        {
            return t0;
        }
        if (min_gain > 8192 && dif < 10) || loud {
            last_lag
        } else {
            random()
        }
    };
    t.min(max_lag).max(min_lag)
}

/// `Pit_shrp`
pub fn pitch_sharp(x: &mut [i16; L_SUBFR], lag: usize, sharp: i16) {
    for i in lag..L_SUBFR {
        x[i] = round(l_mac(deposit_h(x[i]), x[i - lag], sharp));
    }
}

/// `voice_factor`: 1 = purely voiced, -1 = purely unvoiced (Q15). `exc` and
/// `code` are the energies of the two vectors ([`energy12`]).
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn voice_factor(exc: (i32, i16), q_exc: i16, gain_pit: i16, code: (i32, i16), gain_code: i16) -> i16 {
    // gains and energies are not negative (`proofs` below), so nothing here saturates
    debug_assert!(gain_pit >= 0 && gain_code >= 0 && exc.0 >= 0 && code.0 >= 0);
    let g = 2 * gain_pit as i32 * gain_pit as i32;
    let n = norm32(g);
    let ener1 = (exc.0 >> 16) * (g << n >> 16) >> 15;
    let e1 = (exc.1 - 2 * q_exc - n - 10) as i32;
    let n = norm16(gain_code);
    let g = (gain_code as i32) << n;
    let ener2 = (code.0 >> 16) * (g * g >> 15) >> 15;
    let i = e1 - (code.1 - 2 * n) as i32;
    let (ener1, ener2) = (ener1 >> (1 - i).clamp(1, 15), ener2 >> (1 + i).clamp(1, 15));
    let sum = ener1 + ener2 + 1;
    if sum <= 0 {
        return 0;
    }
    (((ener1 - ener2) << 15) / sum) as i16
}

/// Anti-sparseness memory.
#[derive(Clone, Copy)]
pub struct DispMem {
    prev_state: i16,
    prev_gain_code: i16,
    /// Whether the pitch gain was low, for the last six subframes: a bit each.
    low_pit: u8,
}
impl DispMem {
    pub const INIT: Self = Self { prev_state: 0, prev_gain_code: 0, low_pit: 0x3f };
}
/// A bit for each `low_pit`: whether more than two of its bits are set.
const OFTEN_LOW: u64 = {
    let (mut t, mut i) = (0, 0u32);
    while i < 64 {
        t |= ((i.count_ones() > 2) as u64) << i;
        i += 1;
    }
    t
};
/// `phase_dispersion`; `mode` 0 at 6.60, 1 at 8.85, 2 above.
pub fn phase_dispersion<K: Kernels>(k: K, gain_code: i16, gain_pit: i16, code: &mut [i16; L_SUBFR], mode: i16, m: &mut DispMem) {
    let mut state = if gain_pit < 9830 {
        0
    } else if gain_pit < 14746 {
        1
    } else {
        2
    };
    m.low_pit = (m.low_pit << 1 | (gain_pit < 9830) as u8) & 0x3f;
    if sub(gain_code, m.prev_gain_code) > shl16(m.prev_gain_code, 1) {
        if state < 2 {
            state += 1;
        }
    } else {
        if OFTEN_LOW >> m.low_pit & 1 != 0 {
            state = 0;
        }
        if state > m.prev_state + 1 {
            state -= 1;
        }
    }
    m.prev_gain_code = gain_code;
    m.prev_state = state;
    if state + mode < 2 {
        k.disperse(code, state + mode == 0)
    }
}

/// Circular convolution of the code vector with an impulse response.
pub fn disperse(code: &mut [i16; L_SUBFR], much: bool) {
    let imp = impulse(much);
    let mut c2 = [0i16; 2 * L_SUBFR];
    for (i, &c) in code.iter().enumerate() {
        if c != 0 {
            for (o, &h) in c2[i..i + L_SUBFR].iter_mut().zip(imp) {
                *o = add(*o, mult_r(c, h));
            }
        }
    }
    let (a, b) = c2.split_at(L_SUBFR);
    for ((c, &a), &b) in code.iter_mut().zip(a).zip(b) {
        *c = add(a, b);
    }
}

/// Sum of (x[i] >> 2)^2.
pub fn energy_quarter(x: &[i16; L_SUBFR]) -> i64 {
    x.iter().map(|&v| ((v >> 2) as i32 * (v >> 2) as i32) as i64).sum()
}
/// `agc2_amr_wb`: add `reference` to `out`, and scale the sum to its energy.
pub fn agc2<K: Kernels>(k: K, reference: &[i16; L_SUBFR], out: &mut [i16; L_SUBFR]) {
    let [s, energy] = k.add_energies(out, reference).map(|s| (2 * s).min(MAX_32 as i64) as i32);
    if s == 0 {
        return;
    }
    // -1 for a full-scale sum: a right shift
    let mut exp = norm32(s) - 1;
    let gain_out = round(shl32(s, exp));
    let s = energy;
    let g0 = if s == 0 {
        0
    } else {
        let i = norm32(s);
        let gain_in = round(s << i);
        exp -= i;
        let s = shr32(shl32(div(gain_out, gain_in) as i32, 7), exp);
        round(shl32(isqrt(s), 9))
    };
    k.scale_by(out, g0)
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// No gain is negative, nor what is kept for the next subframe. 1/sqrt and
    /// 2^x stand for any value in their range.
    #[kani::proof]
    #[kani::unwind(65)]
    fn table_gains_are_not_negative() {
        let i: usize = kani::any();
        kani::assume(i < 64);
        assert!(T_QUA_GAIN6B[2 * i + 1] >= 0 && T_QUA_GAIN7B[2 * i + 1] >= 0 && T_QUA_GAIN7B[2 * i + 129] >= 0);
        assert!(T_QUA_GAIN6B[2 * i] >= 0 && T_QUA_GAIN7B[2 * i] >= 0 && T_QUA_GAIN7B[2 * i + 128] >= 0);
        let f: i16 = kani::any();
        kani::assume(f >= 0);
        assert!((0..32768).contains(&pow2(14, f)));
        let (l, e) = isqrt_norm(kani::any(), kani::any());
        assert!(l >= 0 && hi(shl32(l, e)) >= 0);
    }
    /// Nothing in it overflows (Kani reports that as a failure).
    #[kani::proof]
    fn voice_factor_fits() {
        let energy = || {
            let (l, e): (i32, i16) = (kani::any(), kani::any());
            kani::assume(l >= 0 && (0..=30).contains(&e));
            (l, e)
        };
        let (q, gain_pit, gain_code): (i16, i16, i16) = (kani::any(), kani::any(), kani::any());
        kani::assume((-15..=15).contains(&q) && gain_pit >= 0 && gain_code >= 0);
        voice_factor(energy(), q, gain_pit, energy(), gain_code);
    }
    #[kani::proof]
    fn gain_steps_keep_the_sign() {
        let (a, b): (i16, i16) = (kani::any(), kani::any());
        kani::assume(a >= 0 && b >= 0);
        let l = l_mult(a, b);
        assert!(l >= 0 && shl32(l, kani::any()) >= 0 && mult(a, b) >= 0);
        let gain: i32 = kani::any();
        kani::assume(gain >= 0);
        assert!(round(gain) >= 0);
        let (h, lo) = dpf(gain);
        assert!(h >= 0 && lo >= 0 && mul_32by16(h, lo, b) >= 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_are_the_standards() {
        for i in 0..1 << 16 {
            assert!(dec_track(i, 4) == sum(dec_4p(i, 4, 0)), "{i:x}");
        }
        for i in 0..1 << 22 {
            assert!(dec_track(i, 6) == sum(dec_6p(i, 4, 0)), "{i:x}");
        }
    }
}
