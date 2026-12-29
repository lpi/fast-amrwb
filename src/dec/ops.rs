//! Fixed-point operators of the decoder: those of 3GPP TS 26.173 but for some
//! corner cases (lab/src/proofs.rs proves where). The encoder's operators of the
//! same purpose have others; do not merge them.
//!
//! Plain sums wrap, and a shift count outside the word is taken modulo 32.

use crate::tables::{LOG2_NORM_TABLE, TABLE_ISQRT, TABLE_POW2};

pub const MAX_32: i32 = i32::MAX;
pub const MAX_16: i16 = i16::MAX;

#[inline(always)]
pub fn sat16(v: i32) -> i16 {
    v.clamp(-32768, 32767) as i16
}
#[inline(always)]
pub fn add(a: i16, b: i16) -> i16 {
    a.saturating_add(b)
}
#[inline(always)]
pub fn sub(a: i16, b: i16) -> i16 {
    a.saturating_sub(b)
}
/// Q15 product, truncated, saturated.
#[inline(always)]
pub fn mult(a: i16, b: i16) -> i16 {
    sat16((a as i32 * b as i32) >> 15)
}
/// Q15 product, rounded, saturated.
#[inline(always)]
pub fn mult_r(a: i16, b: i16) -> i16 {
    sat16((a as i32 * b as i32 + 0x4000) >> 15)
}
#[inline(always)]
pub fn negate(a: i16) -> i16 {
    a.saturating_neg()
}
#[inline(always)]
pub fn l_add(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}
#[inline(always)]
pub fn l_sub(a: i32, b: i32) -> i32 {
    a.saturating_sub(b)
}
/// 2ab, saturated (only -32768 * -32768 does).
#[inline(always)]
pub const fn l_mult(a: i16, b: i16) -> i32 {
    (a as i32 * b as i32).saturating_mul(2)
}
#[inline(always)]
pub fn l_mac(l: i32, a: i16, b: i16) -> i32 {
    l.saturating_add(l_mult(a, b))
}
#[inline(always)]
pub const fn l_msu(l: i32, a: i16, b: i16) -> i32 {
    l.saturating_sub(l_mult(a, b))
}
/// Upper half with rounding, saturated upwards.
#[inline(always)]
pub fn round(l: i32) -> i16 {
    (l.saturating_add(0x8000) >> 16) as i16
}
/// `round(shl(l, 1))` in one step.
#[inline(always)]
pub fn shl1_round(l: i32) -> i16 {
    if l >= 0x3fff_c000 {
        MAX_16
    } else if l.wrapping_shl(1) >> 1 == l {
        ((l + 0x4000) >> 15) as i16
    } else {
        ((l >> 31) ^ MAX_32).wrapping_shr(16) as i16
    }
}
#[inline(always)]
pub const fn hi(l: i32) -> i16 {
    (l >> 16) as i16
}
#[inline(always)]
pub const fn deposit_h(a: i16) -> i32 {
    (a as i32) << 16
}

/// `shl_int16`: saturating left shift, arithmetic right shift for n < 0.
#[inline(always)]
pub fn shl16(a: i16, n: i16) -> i16 {
    if n < 0 {
        let n = n.wrapping_neg();
        (a as i32).wrapping_shr(if n > 15 { 15 } else { n as u32 }) as i16
    } else if n > 15 {
        if a == 0 {
            0
        } else {
            (a >> 15) ^ MAX_16
        }
    } else {
        sat16((a as i32) << n)
    }
}
/// `shl_int32`: saturating left shift, arithmetic right shift for n <= 0.
#[inline(always)]
pub const fn shl32(l: i32, n: i16) -> i32 {
    if n > 0 {
        shl32_pos(l, n)
    } else {
        let n = n.wrapping_neg();
        l.wrapping_shr(if n > 31 { 31 } else { n as u32 })
    }
}
/// `shr_int32`: arithmetic right shift, saturating left shift for n < 0.
#[inline(always)]
pub fn shr32(l: i32, n: i16) -> i32 {
    if n >= 0 {
        l >> n.min(31)
    } else {
        shl32_pos(l, n.wrapping_neg())
    }
}
#[inline(always)]
const fn shl32_pos(l: i32, n: i16) -> i32 {
    if n > 31 {
        return if l == 0 { 0 } else { (l >> 31) ^ MAX_32 };
    }
    let r = l.wrapping_shl(n as u32);
    if r.wrapping_shr(n as u32) != l {
        (l >> 31) ^ MAX_32
    } else {
        r
    }
}
/// Right shift with rounding on the last bit shifted out.
#[inline(always)]
pub fn shr_rnd(a: i16, n: i16) -> i16 {
    let r = a >> (n & 0xf);
    if n != 0 && a as i32 & 1i32.wrapping_shl(n.wrapping_sub(1) as u32) != 0 {
        r.wrapping_add(1)
    } else {
        r
    }
}

/// `normalize_amr_wb`: left shifts that normalise a positive value. For a
/// negative one the C gives 27..=30, whatever the size; kept as it is.
#[inline(always)]
pub const fn norm32(x: i32) -> i16 {
    if x > 0 {
        (x.leading_zeros() - 1) as i16
    } else {
        norm32_neg(x)
    }
}
#[inline(never)]
#[cold]
const fn norm32_neg(x: i32) -> i16 {
    if x == 0 {
        return 0;
    }
    match x & 0xf {
        1 => 30,
        2 | 3 => 29,
        4..=7 => 28,
        _ => 27,
    }
}
/// `norm_s`: the same for 16 bits.
#[inline(always)]
pub fn norm16(x: i16) -> i16 {
    if x == 0 {
        0
    } else {
        norm32(x as i32) - 16
    }
}

/// a / b in Q15 for 0 <= a <= b; 0 outside that.
#[inline(always)]
pub fn div(a: i16, b: i16) -> i16 {
    if a > b || a <= 0 {
        0
    } else if a == b {
        MAX_16
    } else {
        // 0 < a < b
        (((a as i32) << 15) / b as i32) as i16
    }
}

/// (hi:lo) * n in Q15, hi:lo as made by [`dpf`].
#[inline(always)]
pub const fn mul_32by16(hi: i16, lo: i16, n: i16) -> i32 {
    (hi as i32 * n as i32).wrapping_add((lo as i32 * n as i32) >> 15).wrapping_shl(1)
}
/// `fxp_mul32_by_16b`: upper word of l * (n << 16).
#[inline(always)]
pub fn mul32_16b(l: i32, n: i32) -> i32 {
    ((l as i64 * n.wrapping_shl(16) as i64) >> 32) as i32
}
/// Split into hi:lo (15 low bits).
#[inline(always)]
pub fn dpf(l: i32) -> (i16, i16) {
    let h = hi(l);
    (h, (l.wrapping_sub(deposit_h(h)) >> 1) as i16)
}
pub fn mpy_dpf(h1: i16, l1: i16, h2: i16, l2: i16) -> i32 {
    let l = l_mult(h1, h2);
    let l = l_mac(l, mult(h1, l2), 1);
    l_mac(l, mult(l1, h2), 1)
}

/// Index of the 1/sqrt table for a normalised mantissa (already >> 9).
#[inline(always)]
pub fn isqrt_index(frac: i32) -> usize {
    (hi(frac) as i32 - 16).clamp(0, 47) as usize
}
/// 1/sqrt(frac * 2^exp), frac normalised; both are replaced.
pub fn isqrt_norm(frac: i32, exp: i16) -> (i32, i16) {
    if frac <= 0 {
        return (MAX_32, 0);
    }
    let f = if exp & 1 == 1 { frac >> 1 } else { frac } >> 9;
    let i = isqrt_index(f);
    let a = ((f >> 1) & 0x7fff) as i16;
    let t = TABLE_ISQRT[i] - TABLE_ISQRT[i + 1];
    let exp = negate((exp.wrapping_sub(1)) >> 1);
    (l_msu(deposit_h(TABLE_ISQRT[i]), t, a), exp)
}
pub fn isqrt(l: i32) -> i32 {
    let e = norm32(l);
    let (f, e) = isqrt_norm(l.wrapping_shl(e as u32), 31 - e);
    shl32(f, e)
}

/// Index of the 2^x table for a Q15 fraction.
#[inline(always)]
pub fn pow2_index(fraction: i16) -> usize {
    ((fraction >> 10) & 31) as usize
}
/// 2^(exponent.fraction); 0 for exponents that leave nothing.
pub fn pow2(exponent: i16, fraction: i16) -> i32 {
    let i = pow2_index(fraction);
    let a = (((fraction as i32) << 5) & 0x7fff) as i16;
    let t = TABLE_POW2[i] - TABLE_POW2[i + 1];
    let l = ((TABLE_POW2[i] as i32) << 15) - t as i32 * a as i32;
    let e = 29i16.wrapping_sub(exponent);
    if e > 31 {
        0
    } else if e != 0 {
        l.wrapping_shr(e as u32).wrapping_add(l.wrapping_shr(e.wrapping_sub(1) as u32) & 1)
    } else {
        l
    }
}

/// Index of the log2 table for a normalised mantissa (already >> 9).
#[inline(always)]
pub const fn log2_index(l: i32) -> usize {
    let i = hi(l) as i32 - 32;
    (if i < 0 {
        0
    } else if i > 31 {
        31
    } else {
        i
    }) as usize
}
/// log2(l) as (exponent, Q15 fraction); (0, 0) for l <= 0.
pub const fn log2(l: i32) -> (i16, i16) {
    let e = norm32(l);
    let l = shl32(l, e);
    if l <= 0 {
        return (0, 0);
    }
    let l = l >> 9;
    let i = log2_index(l);
    let a = ((l >> 1) & 0x7fff) as i16;
    let t = LOG2_NORM_TABLE[i] - LOG2_NORM_TABLE[i + 1];
    (30 - e, hi(l_msu(deposit_h(LOG2_NORM_TABLE[i]), t, a)))
}

/// `Dot_product12(x, x)` from the exact energy: 2 * sum + 1, saturated and
/// normalised. Returns (mantissa, exponent).
#[inline(always)]
pub fn energy12(sum: i64) -> (i32, i16) {
    let l = (sum * 2 + 1).min(MAX_32 as i64) as i32;
    let s = norm32(l);
    (l << s, 30 - s)
}

/// The codec's noise generator.
#[inline(always)]
pub fn noise(seed: &mut i16) -> i16 {
    *seed = (*seed as i32 * 31821 + 13849) as i16;
    *seed
}
