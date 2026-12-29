//! Joint quantisation of the pitch and code gains; voicing.

use super::kernels::{mac_all, sums_fit, GainTable, Kernels, L_SUBFR};
use super::ops::*;
use super::pitch::GainCoeff;
use crate::simd::Scalar;
use crate::tables::{LOG2_NORM_TABLE, PRED, T_QUA_GAIN6B, T_QUA_GAIN7B};

/// Past quantised energies of the MA predictor.
pub type GainMem = [i16; 4];
pub const GAIN_MEM_INIT: GainMem = [-14336; 4];

const MEAN_ENER: i32 = 30;
const RANGE: usize = 64;
static GAINS6: GainTable = GainTable::new(&T_QUA_GAIN6B);
static GAINS7: GainTable = GainTable::new(&T_QUA_GAIN7B);

/// What `Q_gain2` hands back.
pub struct Gains {
    pub index: i16,
    pub pitch: i16,
    /// Q16
    pub code: i32,
}

/// `Q_gain2`: 6 bits for `low` modes, 7 for the others. `gain_pit` is the
/// unquantised pitch gain, `g` what it was made of, `q_xn` the scaling of the target,
/// `energy` that of the code vector.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn quant_gain<K: Kernels>(
    k: K,
    xn: &[i16; L_SUBFR],
    y1: &[i16; L_SUBFR],
    q_xn: i16,
    y2: &[i16; L_SUBFR],
    energy: i64,
    g: &GainCoeff,
    low: bool,
    gain_pit: i16,
    clip: bool,
    mem: &mut GainMem,
) -> Gains {
    let (table, first, size): (&GainTable, usize, usize) = if low {
        (&GAINS6, 0, if clip { RANGE - 16 } else { RANGE })
    } else {
        let n = if clip { RANGE - 27 } else { RANGE };
        let above = k.pitch_gains_below(&T_QUA_GAIN7B[RANGE..RANGE + 2 * n], gain_pit);
        (&GAINS7, above, RANGE)
    };

    // error = sum of c[i] * (pitch^2, pitch, code^2, code, pitch * code)
    let [zz, xz, yz] = k.dots([y2, xn, y1], [y2; 3]);
    let (g, [xx, yy]) = (&g.norm, g.energy);
    debug_assert_eq!([xx, yy], [k.energy(xn), k.energy(y1)]);

    let (gcode0, exp_gcode0) = predicted_gain(energy, mem);
    let ec = exp_gcode0 + 4;
    // `Kernels::corr`, with the energies at hand
    let index = if sums_fit(xx, zz) && sums_fit(yy, zz) {
        k.gain_index(table, first, size, &[sat32(zz * 2 + 1), (xz * 2) as i32 + 1, (yz * 2) as i32 + 1], g, q_xn + ec, gcode0)
    } else {
        loud_index(table, first, size, &[sat32(zz * 2 + 1), mac_all(1, xn, y2), mac_all(1, y1, y2)], g, q_xn + ec, gcode0)
    } + first;
    let (pitch, g_code) = (table.pairs[2 * index], table.pairs[2 * index + 1]);
    mem.copy_within(0..3, 1);
    mem[0] = table.energy[index];
    Gains { index: index as i16, pitch, code: shl32(l_mult(g_code, gcode0), ec) }
}
/// The predicted code gain, 2^exponent * mantissa, as (mantissa, exponent): the search waits for all
/// of it, so the logarithm (`log2`) takes the number as normalised, and the sum of the past is apart.
#[inline(always)]
fn predicted_gain(energy: i64, mem: &GainMem) -> (i16, i16) {
    let past = PRED.iter().zip(mem.iter()).fold((MEAN_ENER * 8192) << 11, |l, (&p, &m)| l.wrapping_add((p as i32 * m as i32) << 1));
    let (l, e) = dot12(energy);
    // 2^30 <= l < 2^31
    let i = (l >> 25) as usize & 31;
    let t = LOG2_NORM_TABLE[i] as i32;
    let frac = ((t << 16) - 2 * (t - LOG2_NORM_TABLE[i + 1] as i32) * (l >> 10 & 0x7fff)) >> 16;
    let l = mul_32by16(e + 30 - (18 + 6 + 31), frac as i16, -24660).wrapping_shl(10).wrapping_add(past);
    let (e, frac) = split(l_mult(hi(l), 5443) >> 8);
    (pow2(14, frac) as i16, e - 14)
}
#[cfg(test)]
#[test]
fn predicted_gain_as_in_c() {
    let mut x = 1u64;
    for n in 0..2_000_000u64 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let energy = if n < 70_000 { n } else { (x >> 24) >> (x & 39) } as i64;
        let mem: GainMem = core::array::from_fn(|i| if n % 5 == 0 { -14336 } else { (x >> (16 * i)) as i16 });
        let (l, e) = dot12(energy);
        let (e2, frac) = log2(l);
        let e = e2 + e - (18 + 6 + 31);
        let l = mul_32by16(e, frac, -24660).wrapping_add((MEAN_ENER * 8192) << 1).wrapping_shl(10);
        let l = PRED.iter().zip(mem.iter()).fold(l, |l, (&p, &m)| l.wrapping_add((p as i32 * m as i32) << 1));
        let (exp, frac) = split(l_mult(hi(l), 5443) >> 8);
        assert_eq!(predicted_gain(energy, &mem), (pow2(14, frac) as i16, exp - 14), "{energy} {mem:?}");
    }
}

/// `Kernels::gain_index` where a sum may saturate on the way.
#[cold]
#[inline(never)]
fn loud_index(t: &GainTable, first: usize, size: usize, sums: &[i32; 3], g: &[i16; 4], q: i16, gcode0: i16) -> usize {
    Scalar.gain_index(t, first, size, sums, g, q, gcode0)
}

/// `voice_factor`: 32767 = voiced, -32768 = unvoiced. `exc` is taken times 2^`q_exc`,
/// `energy` is that of the code.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn voice_factor<K: Kernels>(k: K, exc: &[i16; L_SUBFR], q_exc: i16, gain_pit: i16, energy: i64, gain_code: i16) -> i16 {
    let exc = k.energy_scaled16(exc, q_exc);
    // gains and energies are not negative, so nothing here saturates
    debug_assert!(gain_pit >= 0 && gain_code >= 0);
    let (l, e) = dot12(exc);
    let sq = 2 * gain_pit as i32 * gain_pit as i32;
    let n = norm32(sq);
    let ener1 = (l >> 16) * (sq << n >> 16) >> 15;
    let exp1 = (e - 2 * q_exc - n - 10) as i32;

    let (l, e) = dot12(energy);
    let n = norm16(gain_code);
    let g = (gain_code as i32) << n;
    let ener2 = (l >> 16) * (g * g >> 15) >> 15;
    let i = exp1 - (e - 2 * n) as i32;

    let (ener1, ener2) = (ener1 >> (1 - i).clamp(1, 15), ener2 >> (1 + i).clamp(1, 15));
    // the sum is at least 1, both halves at most 16383
    (((ener1 - ener2) << 15) / (ener1 + ener2 + 1).max(1)) as i16
}
