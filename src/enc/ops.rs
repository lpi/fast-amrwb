//! Fixed-point operators of the encoder: those of 3GPP TS 26.173 but for some
//! corner cases (lab/src/proofs.rs proves where). Those that agree with the
//! decoder's are taken from there; the rest differ in corner cases.

pub use crate::dec::ops::{
    add, deposit_h, hi, isqrt_norm, l_add, l_mac, l_msu, l_mult, l_sub, log2, mul_32by16, mult, mult_r, negate, noise, round, sat16, shl16, sub,
    MAX_16, MAX_32,
};
use crate::dec::ops::{pow2_index, shl32 as shl32_sat};
use crate::tables::TABLE_POW2;

/// The low 32 bits, or the nearest end of their range.
#[inline(always)]
pub fn sat32(v: i64) -> i32 {
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
/// `shr`: arithmetic right shift, saturating left shift for n < 0.
#[inline(always)]
pub fn shr16(a: i16, n: i16) -> i16 {
    shl16(a, -n.max(-16))
}
/// `L_shl2`: saturating left shift. 0 for n <= 0, as in the C.
#[inline(always)]
pub fn shl32_pos(l: i32, n: i16) -> i32 {
    if n > 0 {
        shl32_sat(l, n)
    } else {
        0
    }
}
/// `L_shl`: saturating left shift, arithmetic right shift for n <= 0.
#[inline(always)]
pub fn shl32(l: i32, n: i16) -> i32 {
    if n > 0 {
        shl32_sat(l, n)
    } else {
        l.wrapping_shr(-(n.max(-32) as i32) as u32)
    }
}
/// `vo_L_shr_r` / `vo_shr_r`: right shift with rounding, for n in 1..=31.
#[inline(always)]
pub fn shr_round(l: i32, n: i32) -> i32 {
    l.wrapping_add(1i32.wrapping_shl(n as u32 - 1)).wrapping_shr(n as u32)
}

/// `norm_l`: left shifts that normalise l; 0 for 0, 31 for -1.
#[inline(always)]
pub fn norm32(l: i32) -> i16 {
    if l == 0 {
        0
    } else {
        ((l ^ (l >> 31)).leading_zeros() - 1) as i16
    }
}
/// `norm_s`: the same for 16 bits; 15 for -1.
#[inline(always)]
pub fn norm16(a: i16) -> i16 {
    if a == 0 {
        0
    } else {
        ((a ^ (a >> 15)).leading_zeros() - 1) as i16
    }
}

/// `div_s`: a / b in Q15 for 0 <= a < b, 32767 for everything else.
#[inline(always)]
pub fn div(a: i16, b: i16) -> i16 {
    if a < 0 || b <= 0 || a >= b {
        MAX_16
    } else {
        // 0 <= a < b
        (((a as i32) << 15) / b as i32) as i16
    }
}

/// `VO_L_Extract`: split into hi:lo (15 low bits).
#[inline(always)]
pub fn split(l: i32) -> (i16, i16) {
    (hi(l), ((l & 0xffff) >> 1) as i16)
}
#[inline(always)]
pub fn join(h: i16, l: i16) -> i32 {
    deposit_h(h).wrapping_add((l as i32) << 1)
}
/// `Mpy_32`: (h1:l1) * (h2:l2).
#[inline(always)]
pub fn mul_32(h1: i16, l1: i16, h2: i16, l2: i16) -> i32 {
    let (h1, l1, h2, l2) = (h1 as i32, l1 as i32, h2 as i32, l2 as i32);
    (h1 * h2).wrapping_add((h1 * l2) >> 15).wrapping_add((l1 * h2) >> 15).wrapping_shl(1)
}
/// `Div_32`: l / (dh:dl), the denominator normalised.
pub fn div_32(l: i32, dh: i16, dl: i16) -> i32 {
    let approx = div(0x3fff, dh);
    let (h, lo) = split(l_sub(MAX_32, mul_32by16(dh, dl, approx)));
    let (h, lo) = split(mul_32by16(h, lo, approx));
    let (nh, nl) = split(l);
    shl32_pos(mul_32(nh, nl, h, lo), 2)
}

/// `Pow2`: 2^(exponent.fraction), exponent below 30.
pub fn pow2(exponent: i16, fraction: i16) -> i32 {
    let i = pow2_index(fraction);
    let a = (((fraction as i32) << 5) & 0x7fff) as i16;
    let t = TABLE_POW2[i] - TABLE_POW2[i + 1];
    let l = deposit_h(TABLE_POW2[i]) - ((t as i32 * a as i32) << 1);
    shr_round(l, 30 - exponent as i32)
}

/// `Dot_product12` from the exact sum of products: 2 * sum + 1, saturated and
/// normalised. Returns (mantissa, exponent).
#[inline(always)]
pub fn dot12(sum: i64) -> (i32, i16) {
    normalised(sat32(sum * 2 + 1))
}
/// l = mantissa * 2^(exponent - 30)
#[inline(always)]
pub fn normalised(l: i32) -> (i32, i16) {
    let s = norm32(l);
    (l << s, 30 - s)
}
