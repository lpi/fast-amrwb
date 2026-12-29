//! ISF dequantisation and the way from ISF to LPC coefficients.

use super::kernels::{M, M16K};
use super::ops::*;
use crate::tables::*;

pub const ISF_GAP: i16 = 128;
pub const MU: i16 = 10923;
const ALPHA: i16 = 29491;
const ONE_ALPHA: i16 = (32768 - ALPHA as i32) as i16;
pub const L_MEANBUF: usize = 3;
const INV_LENGTH: i16 = 2731;

/// Row `i` of a codebook with `N` values per entry.
#[inline(always)]
pub fn row<const N: usize>(table: &'static [i16], i: i16) -> &'static [i16; N] {
    let i = i as usize * N;
    table[i..i + N].first_chunk().unwrap()
}

/// `Disf_ns`: comfort-noise ISFs, five indices of 6, 6, 6, 5, 5 bits.
pub fn disf_ns(ind: &[i16; 5]) -> [i16; M] {
    let mut q = [0i16; M];
    q[..2].copy_from_slice(row::<2>(&DICO1_ISF_NOISE, ind[0]));
    q[2..5].copy_from_slice(row::<3>(&DICO2_ISF_NOISE, ind[1]));
    q[5..8].copy_from_slice(row::<3>(&DICO3_ISF_NOISE, ind[2]));
    q[8..12].copy_from_slice(row::<4>(&DICO4_ISF_NOISE, ind[3]));
    q[12..].copy_from_slice(row::<4>(&DICO5_ISF_NOISE, ind[4]));
    for (q, m) in q.iter_mut().zip(&MEAN_ISF_NOISE) {
        *q = add(*q, *m);
    }
    reorder_isf(&mut q);
    q
}

/// `Dpisf_2s_46b`, good frame: seven indices of 8, 8, 6, 7, 7, 5, 5 bits.
/// These sums wrap in the C, those of the 36-bit quantiser saturate.
/// With these tables nothing gets that far, whatever `past` is (`SUMS_FIT`).
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn dpisf_46b(ind: &[i16; 7], past: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) -> [i16; M] {
    let mut r = [0i16; M];
    r[..9].copy_from_slice(row::<9>(&DICO1_ISF, ind[0]));
    r[9..].copy_from_slice(row::<7>(&DICO2_ISF, ind[1]));
    let split: [(usize, &[i16]); 5] = [
        (0, row::<3>(&DICO21_ISF, ind[2])),
        (3, row::<3>(&DICO22_ISF, ind[3])),
        (6, row::<3>(&DICO23_ISF, ind[4])),
        (9, row::<3>(&DICO24_ISF, ind[5])),
        (12, row::<4>(&DICO25_ISF, ind[6])),
    ];
    for (o, d) in split {
        for (r, d) in r[o..].iter_mut().zip(d) {
            *r = r.wrapping_add(*d);
        }
    }
    let mut q = [0i16; M];
    for i in 0..M {
        q[i] = r[i].wrapping_add(MEAN_ISF[i]).wrapping_add(((MU as i32 * past[i] as i32) >> 15) as i16);
    }
    *past = r;
    push_isf(&mut q, buf);
    q
}

/// No sum of `dpisf_46b` leaves 16 bits: the vectors may saturate where the C wraps.
#[cfg(target_arch = "aarch64")]
pub const SUMS_FIT: () = {
    const fn most(t: &[i16], n: usize, k: usize) -> i32 {
        let (mut i, mut m) = (k, 0);
        while i < t.len() {
            let v = (t[i] as i32).abs();
            m = if v > m { v } else { m };
            i += n;
        }
        m
    }
    let mut i = 0;
    while i < M {
        let first = if i < 9 { most(&DICO1_ISF, 9, i) } else { most(&DICO2_ISF, 7, i - 9) };
        let second = match i {
            0..3 => most(&DICO21_ISF, 3, i),
            3..6 => most(&DICO22_ISF, 3, i - 3),
            6..9 => most(&DICO23_ISF, 3, i - 6),
            9..12 => most(&DICO24_ISF, 3, i - 9),
            _ => most(&DICO25_ISF, 4, i - 12),
        };
        assert!(first + second + (MEAN_ISF[i] as i32).abs() + MU as i32 <= 32767);
        i += 1;
    }
};

/// `Dpisf_2s_36b`, good frame: five indices of 8, 8, 7, 7, 6 bits.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn dpisf_36b(ind: &[i16; 5], past: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) -> [i16; M] {
    let mut r = [0i16; M];
    r[..9].copy_from_slice(row::<9>(&DICO1_ISF, ind[0]));
    r[9..].copy_from_slice(row::<7>(&DICO2_ISF, ind[1]));
    let split: [(usize, &[i16]); 3] =
        [(0, row::<5>(&DICO21_ISF_36B, ind[2])), (5, row::<4>(&DICO22_ISF_36B, ind[3])), (9, row::<7>(&DICO23_ISF_36B, ind[4]))];
    for (o, d) in split {
        for (r, d) in r[o..].iter_mut().zip(d) {
            *r = add(*r, *d);
        }
    }
    let mut q = [0i16; M];
    for i in 0..M {
        q[i] = add(add(r[i], MEAN_ISF[i]), mult(MU, past[i]));
    }
    *past = r;
    push_isf(&mut q, buf);
    q
}

fn push_isf(q: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) {
    buf[2] = buf[1];
    buf[1] = buf[0];
    buf[0] = *q;
    reorder_isf(q);
}

/// Both quantisers on a bad frame: towards the mean of the last three.
pub fn dpisf_lost(past: &mut [i16; M], isfold: &[i16; M], buf: &[[i16; M]; L_MEANBUF]) -> [i16; M] {
    let mut q = [0i16; M];
    for i in 0..M {
        let l = buf.iter().fold(l_mult(MEAN_ISF[i], 8192), |l, b| l_mac(l, b[i], 8192));
        let r = round(l);
        q[i] = add(mult(ALPHA, isfold[i]), mult(ONE_ALPHA, r));
        past[i] = sub(q[i], add(r, mult(past[i], MU))) >> 1;
    }
    reorder_isf(&mut q);
    q
}

pub fn reorder_isf(isf: &mut [i16; M]) {
    let mut min = ISF_GAP;
    for v in &mut isf[..M - 1] {
        if *v < min {
            *v = min;
        }
        min = add(*v, ISF_GAP);
    }
}

/// Table position of an ISF: 0..=128 (128 only for +1.0 exactly, or beyond).
#[inline(always)]
pub fn cos_index(isp: i16) -> usize {
    (isp >> 7).clamp(0, 128) as usize
}
/// `Isf_isp`: cosine of each ISF, in place.
pub fn isf_isp(isp: &mut [i16]) {
    if let Some(last) = isp.last_mut() {
        *last = shl16(*last, 1);
    }
    for v in isp {
        let i = cos_index(*v);
        let next = ISF_COS[(i + 1).min(128)];
        let l = l_mult(next - ISF_COS[i], *v & 0x7f);
        *v = add(ISF_COS[i], (l >> 8) as i16);
    }
}

/// `Get_isp_pol`: `unit` = 0x800000 >> 9 (order 16) or 0x200000 >> 7 (order 20)
/// expressed as the left shift of the ISPs.
#[inline(always)]
fn isp_pol(isp: &[i16], f: &mut [i32], n: usize, shift: u32) {
    f[0] = 1 << (shift + 14);
    f[1] = -(isp[0] as i32) << shift;
    for i in 2..=n {
        let c = isp[2 * i - 2];
        f[i] = f[i - 2];
        for k in (2..=i).rev() {
            let t = shl32(mul32_16b(f[k - 1], c as i32), 2);
            f[k] = f[k].wrapping_sub(t).wrapping_add(f[k - 2]);
        }
        f[1] = f[1].wrapping_sub((c as i32) << shift);
    }
}

#[inline(always)]
fn q_round(l: i32, q: i32) -> i16 {
    (l >> q).wrapping_add((l >> (q - 1)) & 1) as i16
}

/// `Isp_Az` for order 16 or 20 (`isp.len()`), a[0] = 4096 (Q12). With
/// `scaling` all of a[] is halved until it fits 16 bits.
pub fn isp_az(isp: &[i16], a: &mut [i16], scaling: bool) {
    let m = isp.len();
    let nc = m >> 1;
    debug_assert!((m == M || m == M16K) && a.len() > m);
    let (mut f1, mut f2) = ([0i32; M16K / 2 + 1], [0i32; M16K / 2 + 1]);
    if nc > 8 {
        isp_pol(isp, &mut f1, nc, 7);
        isp_pol(&isp[1..], &mut f2, nc - 1, 7);
        for f in f1.iter_mut().chain(&mut f2) {
            *f = shl32(*f, 2);
        }
    } else {
        isp_pol(isp, &mut f1, nc, 9);
        isp_pol(&isp[1..], &mut f2, nc - 1, 9);
    }
    for i in (2..nc).rev() {
        f2[i] = f2[i].wrapping_sub(f2[i - 2]);
    }
    let last = isp[m - 1];
    for (f1, f2) in f1[..nc].iter_mut().zip(&mut f2[..nc]) {
        *f1 = f1.wrapping_add(mul32_16b(*f1, last as i32).wrapping_shl(1));
        *f2 = f2.wrapping_sub(mul32_16b(*f2, last as i32).wrapping_shl(1));
    }
    a[0] = 4096;
    let mut max = 1i32;
    let mag = |t: i32| {
        let t = t.wrapping_sub((t < 0) as i32);
        t ^ (t >> 31)
    };
    for i in 1..nc {
        let (s, d) = (l_add(f1[i], f2[i]), l_sub(f1[i], f2[i]));
        max |= mag(s) | mag(d);
        a[i] = q_round(s, 12);
        a[m - i] = q_round(d, 12);
    }
    let q = if scaling { (4 - norm32(max)).max(0) } else { 0 };
    if q > 0 {
        for i in 1..nc {
            a[i] = q_round(l_add(f1[i], f2[i]), 12 + q as i32);
            a[m - i] = q_round(l_sub(f1[i], f2[i]), 12 + q as i32);
        }
        a[0] >>= q;
    }
    let t = (((f1[nc] as i64 * last as i64) >> 16) as i32).wrapping_shl(1);
    a[nc] = q_round(l_add(f1[nc], t), 12 + q as i32);
    a[m] = shr_rnd(last, 3 + q);
}

/// `interpolate_isp`: one filter per subframe.
pub fn interpolate_isp(old: &[i16; M], new: &[i16; M], az: &mut [[i16; M + 1]; 4]) {
    for (az, &f) in az.iter_mut().zip(&INTERPOL_FRAC[..3]) {
        let g = add(sub(32767, f), 1);
        let mut isp = [0i16; M];
        for i in 0..M {
            isp[i] = round(l_mac(l_mult(old[i], g), new[i], f));
        }
        isp_az(&isp, az, false);
    }
    isp_az(new, &mut az[3], false);
}

/// a[i] * gamma^i
pub fn weight_lpc(a: &[i16], ap: &mut [i16; M16K + 1], gamma: i16) {
    ap[0] = a[0];
    let mut fac = gamma as i32;
    for (ap, &a) in ap[1..].iter_mut().zip(&a[1..]) {
        *ap = ((a as i32 * fac + 0x4000) >> 15) as i16;
        fac = (fac * gamma as i32 + 0x4000) >> 15;
    }
}

/// ISFs of the high band for subframe `j`, interpolated.
fn hf_isf(old: &[i16; M], new: &[i16; M], j: usize) -> [i16; M16K] {
    let mut hf = [0i16; M16K];
    let f = INTERPOL_FRAC[j];
    for i in 0..M {
        hf[i] = round(l_mac(l_mult(old[i], sub(32767, f)), new[i], f));
    }
    hf
}

/// 6.60: the filters of the high band for the four subframes, weighted, from the
/// ISFs of the last frame and of this one.
pub fn high_filters(old: &[i16; M], new: &[i16; M], ap: &mut [[i16; M16K + 1]; 4]) {
    for (j, ap) in ap.iter_mut().enumerate() {
        let mut isf = hf_isf(old, new, j);
        isf_extrapolation(&mut isf);
        let mut a = [0i16; M16K + 1];
        isp_az(&isf, &mut a, false);
        weight_lpc(&a, ap, 29491);
    }
}

/// `isf_extrapolation`: 16 ISFs at 12.8 kHz to 20 ISPs at 16 kHz, in place.
fn isf_extrapolation(hf: &mut [i16; M16K]) {
    hf[M16K - 1] = hf[M - 1];
    let mut diff = [0i16; M - 2];
    for i in 1..M - 1 {
        diff[i - 1] = sub(hf[i], hf[i - 1]);
    }
    let mean = round(diff[2..].iter().fold(0, |l, &d| l_mac(l, d, INV_LENGTH)));
    let exp = norm16(diff.iter().fold(0, |m, &d| m.max(d)));
    for d in &mut diff {
        *d = shl16(*d, exp);
    }
    let mean = shl16(mean, exp);
    let corr = |lag: usize| {
        (7..M - 2).fold(0i32, |l, i| {
            let (h, lo) = dpf(l_mult(sub(diff[i], mean), sub(diff[i - lag], mean)));
            l_add(l, mpy_dpf(h, lo, h, lo))
        })
    };
    let c = [corr(2), corr(3), corr(4)];
    let mut best = if c[0] > c[1] { 0 } else { 1 };
    if c[2] > c[best] {
        best = 2;
    }
    let lag = best + 1;
    for i in M - 1..M16K - 1 {
        hf[i] = add(hf[i - 1], sub(hf[i - 1 - lag], hf[i - 2 - lag]));
    }
    let t = mult(sub(hf[2], add(hf[4], hf[3])), 5461).wrapping_add(20390).min(19456);
    let t = sub(t, hf[M - 2]);
    let t2 = sub(hf[M16K - 2], hf[M - 2]);
    let e2 = norm16(t2);
    let e = norm16(t) - 1;
    let coeff = div((t as i32).wrapping_shl(e as u32) as i16, (t2 as i32).wrapping_shl(e2 as u32) as i16);
    let e = e2 - e;
    for i in M - 1..M16K - 1 {
        diff[i - (M - 1)] = shl16(mult(sub(hf[i], hf[i - 1]), coeff), e);
    }
    for i in 1..M16K - M {
        if (diff[i] as i32 + diff[i - 1] as i32 - 1280) as i16 >= 0 {
            continue;
        }
        if diff[i] > diff[i - 1] {
            diff[i - 1] = 1280i16.wrapping_sub(diff[i]);
        } else {
            diff[i] = 1280i16.wrapping_sub(diff[i - 1]);
        }
    }
    for i in M - 1..M16K - 1 {
        hf[i] = add(hf[i - 1], diff[i - (M - 1)]);
    }
    for v in &mut hf[..M16K - 1] {
        *v = mult(*v, 26214);
    }
    isf_isp(hf);
}
