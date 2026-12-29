//! NEON versions of the kernels in codebook.rs. A kernel that returns `false` or
//! `None` has seen a signal too loud for its sums: the scalar one takes over.

use super::code::Signed;
use super::codebook::*;
use super::kernels::{L_SUBFR, M};
use super::neon::*;
use super::ops::*;
use super::pulses::{Begun, Quiet, Room, PULSES_MAX};
use crate::neon::*;
use crate::simd::{Neon, Scalar};
use core::arch::aarch64::*;

impl Codebook for Neon {
    #[inline(always)]
    fn cor_h_x(self, h: &[i16; L_SUBFR], x: &[i16; L_SUBFR], dn: &mut [i16; L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, and says if it has I8MM.
        if !unsafe { cor_h_x(h, x, dn) } {
            Scalar.cor_h_x(h, x, dn);
        }
    }
    #[inline(always)]
    fn impulse(self, a: &[i16; M + 1], x: &mut [i16; L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { impulse(a, x) }
    }
    #[inline(always)]
    fn signs(self, a: i16, cn: &[i16; L_SUBFR], b: i16, dn: &mut [i16; L_SUBFR]) -> ([i16; L_SUBFR], [i16; L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { signs(a, cn, b, dn) }
    }
    #[inline(always)]
    fn table(self, h: &[i16; L_SUBFR], r: &mut Table) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { table(h, r) }
    }
    #[inline(always)]
    fn by_track(self, x: &[i16; L_SUBFR]) -> Tracks<i16> {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { by_track(x) }
    }
    #[inline(always)]
    fn cross_rows(self, r: &Table, sign: &Tracks<i16>, order: &Order, cross: &mut Cross) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { cross_rows(r, sign, order, cross) }
    }
    #[inline(always)]
    fn add_rows(self, sum: &mut Tracks<i32>, x: &Tracks<i32>, sx: i16, y: &Tracks<i32>, sy: i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { add_rows(sum, x, sx, y, sy) }
    }
    #[inline(always)]
    fn round_cor(self, sum: &[i32; NB_POS], sign: &[i16; NB_POS], diag: &[i16; NB_POS]) -> [i16; NB_POS] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { round_cor(sum, sign, diag) }
    }
    #[inline(always)]
    fn best8(self, x: &[i16; L_SUBFR]) -> Order {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { best8(x) }
    }
    #[inline(always)]
    fn cross_corr(self, h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], r: &mut Cross) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        if !unsafe { cross_corr(h, sign, r) } {
            Scalar.cross_corr(h, sign, r);
        }
    }
    #[inline(always)]
    fn cor_h_vec(
        self,
        h: &Padded,
        vec: &[i16; L_SUBFR],
        tx: usize,
        ty: usize,
        sign: &[i16; L_SUBFR],
        diag: &Diag,
        cor_x: &mut [i16; NB_POS],
        cor_y: &mut [i16; NB_POS],
    ) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        if !unsafe { cor_h_vec(h, vec, tx, ty, sign, diag, cor_x, cor_y) } {
            Scalar.cor_h_vec(h, vec, tx, ty, sign, diag, cor_x, cor_y);
        }
    }
    #[inline(always)]
    fn search_pair(self, s: &PairSearch, b: &Pair) -> Pair {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        match unsafe { search_pair_neon(s, b) } {
            Some(p) => p,
            None => search_pair(s, b),
        }
    }
    #[inline(always)]
    fn search_quiet(self, s: &PairSearch, b: &Pair) -> Pair {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        match unsafe { search_quiet(s, b) } {
            Some(p) => p,
            None => search_pair(s, b),
        }
    }
    #[inline(always)]
    fn pulses(self, q: &Quiet, room: &mut Room, cross: &mut Cross) -> Option<[usize; PULSES_MAX]> {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { super::pulses_neon::pulses(q, room, cross) }
    }
    #[inline(always)]
    fn begun(self, room: &Room, it: usize) -> Option<Begun> {
        super::pulses_neon::begun(room, it)
    }
    #[inline(always)]
    fn single(self, q: &Quiet, room: &mut Room, cross: &Cross) -> Option<Begun> {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        Some(unsafe { super::single_neon::single(q, room, cross) })
    }
    #[inline(always)]
    fn indices(self, bits: u8, pos: &[u64; 4]) -> [i32; 4] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { super::index_neon::indices(bits, pos) }
    }
    #[inline(always)]
    fn half_energies(self, h: &[i16; L_SUBFR]) -> [[i16; NB_POS_2T]; 2] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { super::two_neon::half_energies(h) }.unwrap_or_else(|| Scalar.half_energies(h))
    }
    #[inline(always)]
    fn search_two(self, dn: &[i16; L_SUBFR], h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], diag: &[[i16; NB_POS_2T]; 2]) -> (usize, usize) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        match unsafe { super::two_neon::search_two(dn, h, sign, diag) } {
            Some(p) => p,
            None => Scalar.search_two(dn, h, sign, diag),
        }
    }
    #[inline(always)]
    fn eighth(self, ind: &[usize], resp: &Signed, sign: &[i16; L_SUBFR], y: &mut [i16; L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { eighth(ind, resp, sign, y) }
    }
    #[inline(always)]
    fn add2(self, vec: &mut [i16; L_SUBFR], p0: &[i16; L_SUBFR], p1: &[i16; L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { add2(vec, p0, p1) }
    }
}

/// No sum of products of h and x reaches `QUIET`.
#[inline]
#[target_feature(enable = "neon")]
fn quiet(h: &[i16; L_SUBFR], x: &[i16; L_SUBFR]) -> bool {
    let (mut sum, mut max) = (vdupq_n_u32(0), vdupq_n_u16(0));
    for (h, x) in h.chunks_exact(8).zip(x.chunks_exact(8)) {
        sum = vpadalq_u16(sum, vreinterpretq_u16_s16(vabsq_s16(ld8(at(h, 0)))));
        max = vmaxq_u16(max, vreinterpretq_u16_s16(vabsq_s16(ld8(at(x, 0)))));
    }
    (vaddvq_u32(sum) as i64) * (vmaxvq_u16(max) as i64) < QUIET
}
#[inline]
#[target_feature(enable = "neon")]
fn cor_h_x(h: &[i16; L_SUBFR], x: &[i16; L_SUBFR], dn: &mut [i16; L_SUBFR]) -> bool {
    if !quiet(h, x) {
        return false;
    }
    let mut last = [0i16; 16];
    last[..8].copy_from_slice(&x[L_SUBFR - 8..]);
    let (z, one) = (vdupq_n_s32(0), vdupq_n_s32(1));
    // eight outputs from sample 8 * (i + k) on, over eight taps from 8 * k on;
    // four such sums side by side, so that none waits for its last product
    let mut y = [(z, z); 8];
    let (first, second) = y.split_at_mut(4);
    let rows = |y: &mut (int32x4_t, int32x4_t), j: usize, h: int16x8_t| {
        *y = fir8(*y, if j < 7 { at(x, 8 * j) } else { at(&last, 0) }, h);
    };
    macro_rules! taps {
        ($y:ident, $from:literal, $k:expr, $($i:literal)*) => {
            let t = ld8(at(h, 8 * $k));
            $( rows(&mut $y[$i], $from + $k + $i, t); )*
        };
    }
    for k in 0..5 {
        taps!(first, 0, k, 0 1 2 3);
    }
    taps!(first, 0, 5, 0 1 2);
    taps!(first, 0, 6, 0 1);
    taps!(first, 0, 7, 0);
    taps!(second, 4, 0, 0 1 2 3);
    taps!(second, 4, 1, 0 1 2);
    taps!(second, 4, 2, 0 1);
    taps!(second, 4, 3, 0);
    let mut m = z;
    for y in &mut y {
        *y = (vaddq_s32(vshlq_n_s32::<1>(y.0), one), vaddq_s32(vshlq_n_s32::<1>(y.1), one));
        m = vmaxq_s32(m, vmaxq_s32(vqabsq_s32(y.0), vqabsq_s32(y.1)));
    }
    let m = vshrq_n_s32::<2>(m);
    let m = [vgetq_lane_s32::<0>(m), vgetq_lane_s32::<1>(m), vgetq_lane_s32::<2>(m), vgetq_lane_s32::<3>(m)];
    let tot = m.iter().fold(1, |t, &m| l_add(l_add(t, m), m >> 1));
    let sh = vdupq_n_s32(norm32(tot) as i32 - 4);
    for (d, y) in dn.chunks_exact_mut(8).zip(&y) {
        let lo = vqrshrn_n_s32::<16>(vqshlq_s32(y.0, sh));
        st8(at_mut(d, 0), vqrshrn_high_n_s32::<16>(lo, vqshlq_s32(y.1, sh)));
    }
    true
}

/// The outputs before the previous four are summed up in vectors, while the
/// serial part, which takes the last four from registers, is still at those.
#[inline]
#[target_feature(enable = "neon")]
fn impulse(a: &[i16; M + 1], x: &mut [i16; L_SUBFR]) {
    let t: Taps<16> = taps(a);
    let c: [u32; 8] = core::array::from_fn(|k| a[k] as u32);
    // `s` holds the sum and half a unit of the output
    let out = |s: u32| {
        let y = s as i32 >> 12;
        if y != y as i16 as i32 {
            keep_branch();
            let l = s.wrapping_sub(0x800) as i32;
            return ((l >> 12) + (l >> 11 & 1)).clamp(-32768, 32767) as u32;
        }
        y as u32
    };
    // the last four outputs, and the twelve before them
    let mut p = [0u32; 4];
    let (mut h0, mut h1, mut h2) = (vdup_n_s16(0), vdup_n_s16(0), vdup_n_s16(0));
    for x in x.chunks_exact_mut(4) {
        let x = at_mut(x, 0);
        let mut s = vmlal_n_s16(vdupq_n_s32(0x800), ld4(x), 1 << 14);
        macro_rules! lanes {
            ($h:expr, $a:literal, $b:literal, $c:literal, $d:literal) => {
                s = vmlsl_lane_s16::<0>(s, t[$a], $h);
                s = vmlsl_lane_s16::<1>(s, t[$b], $h);
                s = vmlsl_lane_s16::<2>(s, t[$c], $h);
                s = vmlsl_lane_s16::<3>(s, t[$d], $h);
            };
        }
        lanes!(h0, 15, 14, 13, 12);
        lanes!(h1, 11, 10, 9, 8);
        lanes!(h2, 7, 6, 5, 4);
        let s = lanes_u32(s);
        let sub = |s: u32, k: usize, y: u32| s.wrapping_sub(c[k].wrapping_mul(y));
        let past = |i: usize| sub(sub(sub(sub(s[i], i + 4, p[0]), i + 3, p[1]), i + 2, p[2]), i + 1, p[3]);
        let y0 = out(past(0));
        let y1 = out(sub(past(1), 1, y0));
        let y2 = out(sub(sub(past(2), 2, y0), 1, y1));
        let y3 = out(sub(sub(sub(past(3), 3, y0), 2, y1), 1, y2));
        (h0, h1, h2) = (h1, h2, pack4(p.map(|v| v as i32)));
        p = [y0, y1, y2, y3];
        *x = p.map(|v| v as i16);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn signs(a: i16, cn: &[i16; L_SUBFR], b: i16, dn: &mut [i16; L_SUBFR]) -> ([i16; L_SUBFR], [i16; L_SUBFR]) {
    let (mut sign, mut size) = ([0; L_SUBFR], [0; L_SUBFR]);
    let out = sign.chunks_exact_mut(8).zip(size.chunks_exact_mut(8));
    for ((cn, dn), (sign, size)) in cn.chunks_exact(8).zip(dn.chunks_exact_mut(8)).zip(out) {
        let dn = at_mut(dn, 0);
        let (c, d) = (ld8(at(cn, 0)), ld8(dn));
        let lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(c), a), vget_low_s16(d), b);
        let hi = vmlal_high_n_s16(vmull_high_n_s16(c, a), d, b);
        let s = vqshrn_high_n_s32::<7>(vqshrn_n_s32::<7>(lo), hi);
        let neg = vshrq_n_s16::<15>(s);
        st8(at_mut(sign, 0), veorq_s16(neg, vdupq_n_s16(32767)));
        st8(at_mut(size, 0), vqabsq_s16(s));
        st8(dn, vbslq_s16(vreinterpretq_u16_s16(neg), vqnegq_s16(d), d));
    }
    (sign, size)
}

/// All tracks side by side: sorts the two halves of a track, value and position
/// in one number, then merges the larger half of both.
#[inline]
#[target_feature(enable = "neon")]
fn best8(x: &[i16; L_SUBFR]) -> Order {
    let mut v = [vdupq_n_s32(0); 16];
    for i in 0..8 {
        // the earlier position is the larger number
        let x = ld8(at(x, 8 * i));
        let low = |i: usize| vdupq_n_s16(15 - i as i16);
        v[2 * i] = vreinterpretq_s32_s16(vzip1q_s16(low(2 * i), x));
        v[2 * i + 1] = vreinterpretq_s32_s16(vzip2q_s16(low(2 * i + 1), x));
    }
    macro_rules! order {
        ($o:expr, $($a:literal $b:literal)*) => { $(
            (v[$o + $a], v[$o + $b]) = (vmaxq_s32(v[$o + $a], v[$o + $b]), vminq_s32(v[$o + $a], v[$o + $b]));
        )* };
    }
    for o in [0, 8] {
        order!(o, 0 2 1 3 4 6 5 7);
        order!(o, 0 4 1 5 2 6 3 7);
        order!(o, 0 1 2 3 4 5 6 7);
        order!(o, 2 4 3 5);
        order!(o, 1 4 3 6);
        order!(o, 1 2 3 4 5 6);
    }
    for i in 0..8 {
        v[i] = vmaxq_s32(v[i], v[15 - i]);
    }
    order!(0, 0 4 1 5 2 6 3 7);
    order!(0, 0 2 1 3 4 6 5 7);
    order!(0, 0 1 2 3 4 5 6 7);
    // the lowest octets, by rank and track; then by track and rank
    let two = |a: int32x4_t, b: int32x4_t| vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
    let four = |a: int16x8_t, b: int16x8_t| vuzp1q_u8(vreinterpretq_u8_s16(a), vreinterpretq_u8_s16(b));
    let p = uint8x16x2_t(four(two(v[0], v[1]), two(v[2], v[3])), four(two(v[4], v[5]), two(v[6], v[7])));
    let by = vcombine_u8(vcreate_u8(0x1c18_1410_0c08_0400), vcreate_u8(0x1d19_1511_0d09_0501));
    let low = vdupq_n_u8(15);
    let mut r = [[0; 8]; 4];
    // SAFETY: 32 writable octets.
    unsafe {
        let out = r.as_mut_ptr().cast::<u8>();
        vst1q_u8(out, veorq_u8(vqtbl2q_u8(p, by), low));
        vst1q_u8(out.add(16), veorq_u8(vqtbl2q_u8(p, vaddq_u8(by, vdupq_n_u8(2))), low));
    }
    r
}

#[inline]
#[target_feature(enable = "neon")]
fn rev8(v: int16x8_t) -> int16x8_t {
    let v = vrev64q_s16(v);
    vextq_s16::<4>(v, v)
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn ld16_32(x: &[i32; NB_POS]) -> [int32x4_t; 4] {
    // SAFETY: 16 readable i32.
    unsafe { core::array::from_fn(|i| vld1q_s32(x.as_ptr().add(4 * i))) }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn st16_32(x: &mut [i32; NB_POS], v: [int32x4_t; 4]) {
    for (i, v) in v.into_iter().enumerate() {
        // SAFETY: 16 writable i32.
        unsafe { vst1q_s32(x.as_mut_ptr().add(4 * i), v) }
    }
}

/// As the scalar one: the sums stay in registers and change tracks from row to
/// row; those that leave track 0 move by a lane.
#[inline]
#[target_feature(enable = "neon")]
fn table(h: &[i16; L_SUBFR], r: &mut Table) {
    // h[63 - q] over the positions q of each track
    let v = tracks(h);
    let hq: [(int16x8_t, int16x8_t); 4] = core::array::from_fn(|t| (rev8(v[3 - t].1), rev8(v[3 - t].0)));
    let z = vdupq_n_s32(0);
    let mut c = [[z; 4]; 4];
    for (g, r) in h.chunks_exact(4).zip(&mut r.0) {
        // below 2^13 before
        let g = vshl_n_s16::<2>(ld4(at(g, 0)));
        macro_rules! row {
            ($n:literal) => {
                let l = c[0];
                let moved = [vextq_s32::<1>(l[0], l[1]), vextq_s32::<1>(l[1], l[2]), vextq_s32::<1>(l[2], l[3]), vextq_s32::<1>(l[3], z)];
                c = [c[1], c[2], c[3], moved];
                for (t, (c, h)) in c.iter_mut().zip(&hq).enumerate() {
                    c[0] = vmlal_lane_s16::<$n>(c[0], vget_low_s16(h.0), g);
                    c[1] = vmlal_high_lane_s16::<$n>(c[1], h.0, g);
                    c[2] = vmlal_lane_s16::<$n>(c[2], vget_low_s16(h.1), g);
                    c[3] = vmlal_high_lane_s16::<$n>(c[3], h.1, g);
                    st16_32(&mut r[$n][t], *c);
                }
            };
        }
        row!(0);
        row!(1);
        row!(2);
        row!(3);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn by_track(x: &[i16; L_SUBFR]) -> Tracks<i16> {
    let mut r = [[0; NB_POS]; 4];
    for (r, v) in r.iter_mut().zip(tracks(x)) {
        st8(at_mut(r, 0), v.0);
        st8(at_mut(r, 8), v.1);
    }
    r
}

/// Four bits per element: 15 where the mask is set.
#[inline]
#[target_feature(enable = "neon")]
fn mask16(a: uint16x8_t, b: uint16x8_t) -> u64 {
    let m = vcombine_u8(vmovn_u16(a), vmovn_u16(b));
    vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(m))))
}

/// One bit per element of a `mask16`, for `trailing_zeros() / 4`.
const FIRST_BITS: u64 = 0x1111_1111_1111_1111;

/// v / 2^17, rounded: half of the upper halves, which `vrhaddq` rounds as the shift
/// does, and on twice as many pipes of a Neoverse V2.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn round17(v: [int32x4_t; 4]) -> [int16x8_t; 2] {
    let v = v.map(|v| vreinterpretq_s16_s32(v));
    let z = vdupq_n_s16(0);
    [vrhaddq_s16(vuzp2q_s16(v[0], v[1]), z), vrhaddq_s16(vuzp2q_s16(v[2], v[3]), z)]
}
/// The signs of a track, and all of them turned (32767 and -32768 for each other).
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn both_signs(s: &[i16; NB_POS]) -> [[i16; NB_POS]; 2] {
    let mut r = [*s; 2];
    for i in [0, 8] {
        st8(at_mut(&mut r[1], i), vmvnq_s16(ld8(at(s, i))));
    }
    r
}
#[inline]
#[target_feature(enable = "neon")]
fn cross_rows(r: &Table, sign: &Tracks<i16>, order: &Order, cross: &mut Cross) {
    for (t, cross) in cross.iter_mut().enumerate() {
        let u = (t + 1) & 3;
        let s = both_signs(&sign[u]);
        for i in order[t] {
            let i = i as usize & 15;
            let [lo, hi] = round17(ld16_32(&r.row(4 * i + t)[u]));
            let s = &s[(sign[t][i] < 0) as usize];
            let c: &mut [i16; NB_POS] = at_mut(cross, NB_POS * i);
            st8(at_mut(c, 0), vqdmulhq_s16(lo, ld8(at(s, 0))));
            st8(at_mut(c, 8), vqdmulhq_s16(hi, ld8(at(s, 8))));
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn add_rows(sum: &mut Tracks<i32>, x: &Tracks<i32>, sx: i16, y: &Tracks<i32>, sy: i16) {
    let (sx, sy) = ((sx >> 15 | 1) as i32, (sy >> 15 | 1) as i32);
    for (sum, (x, y)) in sum.iter_mut().zip(x.iter().zip(y)) {
        let (s, x, y) = (ld16_32(sum), ld16_32(x), ld16_32(y));
        st16_32(sum, core::array::from_fn(|i| vmlaq_n_s32(vmlaq_n_s32(s[i], x[i], sx), y[i], sy)));
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn round_cor(sum: &[i32; NB_POS], sign: &[i16; NB_POS], diag: &[i16; NB_POS]) -> [i16; NB_POS] {
    let v = ld16_32(sum);
    let v = v.map(|v| vreinterpretq_s16_s32(v));
    let (lo, hi) = (vuzp2q_s16(v[0], v[1]), vuzp2q_s16(v[2], v[3]));
    let mut r = [0; NB_POS];
    st8(at_mut(&mut r, 0), vqaddq_s16(vqdmulhq_s16(lo, ld8(at(sign, 0))), ld8(at(diag, 0))));
    st8(at_mut(&mut r, 8), vqaddq_s16(vqdmulhq_s16(hi, ld8(at(sign, 8))), ld8(at(diag, 8))));
    r
}

/// Row p = 4i + t of the table is r(p, q) = sum of h[63 - p - s] * h[63 - q - s]
/// over the 16 positions q of the next track. r(p - 1, q - 1) is one product
/// more than r(p, q), so the rows from the last one up share one set of sums:
/// four products per row, and the sums move by a lane where q - 1 falls into
/// the track's position before.
#[inline]
#[target_feature(enable = "neon")]
fn cross_corr(h: &[i16; L_SUBFR], sign: &[i16; L_SUBFR], r: &mut Cross) -> bool {
    if peak(h) >= 16384 || dot64(h, h) >= 0x3fff_0000 {
        return false;
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn rev(v: int16x8_t) -> int16x8_t {
        let v = vrev64q_s16(v);
        vextq_s16::<4>(v, v)
    }
    // h[63 - q] over the positions q of each track
    let hq = tracks(h).map(|(a, b)| (rev(b), rev(a)));
    let sg = tracks(sign);
    let half = vdupq_n_s32(0x8000);
    let mut c = [half; 4];
    for i in (0..NB_POS).rev() {
        let g = vshl_n_s16::<1>(ld4(at(h, 60 - 4 * i)));
        macro_rules! row {
            ($t:literal, $lane:literal) => {{
                const U: usize = ($t + 1) & 3;
                let v = hq[3 - U];
                c[0] = vmlal_lane_s16::<$lane>(c[0], vget_low_s16(v.0), g);
                c[1] = vmlal_high_lane_s16::<$lane>(c[1], v.0, g);
                c[2] = vmlal_lane_s16::<$lane>(c[2], vget_low_s16(v.1), g);
                c[3] = vmlal_high_lane_s16::<$lane>(c[3], v.1, g);
                let up = |a: int32x4_t, b: int32x4_t| vuzp2q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
                let n = vdupq_n_s16(sign[4 * i + $t] >> 15);
                let r = at_mut::<NB_POS>(&mut r[$t], NB_POS * i);
                st8(at_mut(r, 0), vqdmulhq_s16(up(c[0], c[1]), veorq_s16(sg[U].0, n)));
                st8(at_mut(r, 8), vqdmulhq_s16(up(c[2], c[3]), veorq_s16(sg[U].1, n)));
            }};
        }
        row!(3, 0);
        c = [vextq_s32::<1>(c[0], c[1]), vextq_s32::<1>(c[1], c[2]), vextq_s32::<1>(c[2], c[3]), vextq_s32::<1>(c[3], half)];
        row!(2, 1);
        row!(1, 2);
        row!(0, 3);
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn cor_h_vec(
    h: &Padded,
    vec: &[i16; L_SUBFR],
    tx: usize,
    ty: usize,
    sign: &[i16; L_SUBFR],
    diag: &Diag,
    cor_x: &mut [i16; NB_POS],
    cor_y: &mut [i16; NB_POS],
) -> bool {
    if l1(&h[L_SUBFR..]) * peak(vec) >= 0x7fff_ffff {
        return false;
    }
    let (tx, ty) = (tx & 3, ty & 3);
    let z = vdupq_n_s16(0);
    let mut v = tracks(vec);
    let mut x = [vdupq_n_s32(0); 4];
    let mut y = x;
    macro_rules! phase {
        ($p:literal, $hx:expr, $hy:expr, $both:expr) => {
            let (a, b) = v[$p];
            x[0] = vmlal_lane_s16::<$p>(x[0], vget_low_s16(a), $hx);
            x[1] = vmlal_high_lane_s16::<$p>(x[1], a, $hx);
            y[0] = vmlal_lane_s16::<$p>(y[0], vget_low_s16(a), $hy);
            y[1] = vmlal_high_lane_s16::<$p>(y[1], a, $hy);
            if $both {
                x[2] = vmlal_lane_s16::<$p>(x[2], vget_low_s16(b), $hx);
                x[3] = vmlal_high_lane_s16::<$p>(x[3], b, $hx);
                y[2] = vmlal_lane_s16::<$p>(y[2], vget_low_s16(b), $hy);
                y[3] = vmlal_high_lane_s16::<$p>(y[3], b, $hy);
                v[$p] = (vextq_s16::<1>(a, b), vextq_s16::<1>(b, z));
            } else {
                v[$p].0 = vextq_s16::<1>(a, z);
            }
        };
    }
    for r in 0..8 {
        let (hx, hy) = (ld4(at(h, L_SUBFR + 4 * r - tx)), ld4(at(h, L_SUBFR + 4 * r - ty)));
        phase!(0, hx, hy, true);
        phase!(1, hx, hy, true);
        phase!(2, hx, hy, true);
        phase!(3, hx, hy, true);
    }
    for r in 8..16 {
        let (hx, hy) = (ld4(at(h, L_SUBFR + 4 * r - tx)), ld4(at(h, L_SUBFR + 4 * r - ty)));
        phase!(0, hx, hy, false);
        phase!(1, hx, hy, false);
        phase!(2, hx, hy, false);
        phase!(3, hx, hy, false);
    }
    let sg = tracks(sign);
    for (t, s, cor) in [(tx, &x, cor_x), (ty, &y, cor_y)] {
        let c0 = vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(s[0]), s[1]);
        let c1 = vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(s[2]), s[3]);
        st8(at_mut(cor, 0), vqaddq_s16(vqdmulhq_s16(c0, sg[t].0), ld8(at(&diag[t], 0))));
        st8(at_mut(cor, 8), vqaddq_s16(vqdmulhq_s16(c1, sg[t].1), ld8(at(&diag[t], 8))));
    }
    true
}

/// Squared correlation, energy and order of eight candidates.
#[derive(Clone, Copy)]
pub(super) struct Cand {
    pub sq: int16x8_t,
    pub en: int16x8_t,
    pub od: int16x8_t,
}

/// Per lane the better of two, the earlier one on a tie.
#[inline]
#[target_feature(enable = "neon")]
fn best_of(a: Cand, b: Cand) -> Cand {
    let (l0, h0) = (vmull_s16(vget_low_s16(b.sq), vget_low_s16(a.en)), vmull_high_s16(b.sq, a.en));
    let (l1, h1) = (vmull_s16(vget_low_s16(a.sq), vget_low_s16(b.en)), vmull_high_s16(a.sq, b.en));
    let gt = narrow(vcgtq_s32(l0, l1), vcgtq_s32(h0, h1));
    let eq = narrow(vceqq_s32(l0, l1), vceqq_s32(h0, h1));
    let w = vorrq_u16(gt, vandq_u16(eq, vcltq_s16(b.od, a.od)));
    Cand { sq: vbslq_s16(w, b.sq, a.sq), en: vbslq_s16(w, b.en, a.en), od: vbslq_s16(w, b.od, a.od) }
}

/// `None` when an energy is not positive: then the order of the comparisons
/// matters.
#[inline]
#[target_feature(enable = "neon")]
fn search_pair_neon(p: &PairSearch, b: &Pair) -> Option<Pair> {
    let dy = (ld8(at(p.dn_y, 0)), ld8(at(p.dn_y, 8)));
    let (cy0, cy1) = (ld8(at(p.cor_y, 0)), ld8(at(p.cor_y, 8)));
    let e = [vshll_n_s16::<13>(vget_low_s16(cy0)), vshll_high_n_s16::<13>(cy0), vshll_n_s16::<13>(vget_low_s16(cy1)), vshll_high_n_s16::<13>(cy1)];
    let alp0 = l_add(deposit_h(b.alp), 0x8000);
    let (all, one, zero) = (vdupq_n_s16(-1), vdupq_n_s16(1), vdupq_n_s16(0));
    let mut best = [Cand { sq: all, en: one, od: zero }; 2];
    let mut low = one;
    for (k, rr) in p.cross.chunks_exact(NB_POS).enumerate() {
        if p.mark[k] >= p.thres {
            continue;
        }
        let ps = vdupq_n_s16(add(b.ps, p.dn_x[k]));
        let bs = vdupq_n_s32(l_mac(alp0, p.cor_x[k], 4096));
        let od = vdupq_n_s16((k << 4) as i16);
        let energy = |r: int16x8_t, e0: int32x4_t, e1: int32x4_t| {
            let l = vqaddq_s32(vqaddq_s32(bs, e0), vshll_n_s16::<14>(vget_low_s16(r)));
            let h = vqaddq_s32(vqaddq_s32(bs, e1), vshll_high_n_s16::<14>(r));
            vuzp2q_s16(vreinterpretq_s16_s32(l), vreinterpretq_s16_s32(h))
        };
        for (i, (dy, best)) in [dy.0, dy.1].into_iter().zip(&mut best).enumerate() {
            let q = vqaddq_s16(ps, dy);
            let sq = vqdmulhq_s16(q, q);
            let en = energy(ld8(at(rr, 8 * i)), e[2 * i], e[2 * i + 1]);
            low = vminq_s16(low, en);
            let w = narrow(
                vcgtq_s32(vmull_s16(vget_low_s16(sq), vget_low_s16(best.en)), vmull_s16(vget_low_s16(best.sq), vget_low_s16(en))),
                vcgtq_s32(vmull_high_s16(sq, best.en), vmull_high_s16(best.sq, en)),
            );
            *best = Cand { sq: vbslq_s16(w, sq, best.sq), en: vbslq_s16(w, en, best.en), od: vbslq_s16(w, od, best.od) };
        }
    }
    if vminvq_s16(low) <= 0 {
        return None;
    }
    let [mut a, mut c] = best;
    a.od = vaddq_s16(a.od, ld8(at(&IOTA, 0)));
    c.od = vaddq_s16(c.od, ld8(at(&IOTA, 8)));
    a = best_of(a, c);
    macro_rules! fold {
        ($n:literal) => {
            let f = Cand { sq: vextq_s16::<$n>(a.sq, a.sq), en: vextq_s16::<$n>(a.en, a.en), od: vextq_s16::<$n>(a.od, a.od) };
            a = best_of(a, f);
        };
    }
    fold!(4);
    fold!(2);
    fold!(1);
    Some(chosen(p, b, vgetq_lane_s16::<0>(a.od), vgetq_lane_s16::<0>(a.en)))
}

/// The pair of order `od`.
#[inline]
#[target_feature(enable = "neon")]
fn chosen(p: &PairSearch, b: &Pair, od: i16, alp: i16) -> Pair {
    let od = od as usize & 255;
    let (i, j) = (od >> 4, od & 15);
    Pair { ix: 4 * i + (p.track_x & 3), iy: 4 * j + (p.track_y & 3), ps: add(b.ps, add(p.dn_x[i], p.dn_y[j])), alp }
}

/// Where b has the larger sq / en than a, both en positive.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn beats(b: &Cand, a: &Cand) -> uint16x8_t {
    narrow(
        vcgtq_s32(vmull_s16(vget_low_s16(b.sq), vget_low_s16(a.en)), vmull_s16(vget_low_s16(a.sq), vget_low_s16(b.en))),
        vcgtq_s32(vmull_high_s16(b.sq, a.en), vmull_high_s16(a.sq, b.en)),
    )
}
/// The same, and on a tie where b is the earlier one. Products are below 2^30.
#[inline]
#[target_feature(enable = "neon")]
fn beats_or_ties(b: &Cand, a: &Cand) -> uint16x8_t {
    // -1 where b is the earlier one
    let first = vreinterpretq_s16_u16(vcltq_s16(b.od, a.od));
    narrow(
        vcgtq_s32(
            vsubw_s16(vmull_s16(vget_low_s16(b.sq), vget_low_s16(a.en)), vget_low_s16(first)),
            vmull_s16(vget_low_s16(a.sq), vget_low_s16(b.en)),
        ),
        vcgtq_s32(vsubw_high_s16(vmull_high_s16(b.sq, a.en), first), vmull_high_s16(a.sq, b.en)),
    )
}
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn pick(w: uint16x8_t, b: &Cand, a: &Cand) -> Cand {
    Cand { sq: vbslq_s16(w, b.sq, a.sq), en: vbslq_s16(w, b.en, a.en), od: vbslq_s16(w, b.od, a.od) }
}

/// Per lane the better of two, the earlier one on a tie.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn better(a: &Cand, b: &Cand) -> Cand {
    pick(beats_or_ties(b, a), b, a)
}

/// Set in all lanes but that of the best one, the earliest on a tie.
#[inline]
#[target_feature(enable = "neon")]
fn losers(a: &Cand) -> uint16x8_t {
    // every two of the eight at once: lane i against i + 1 .. i + 4; the orders
    // differ, so exactly one of two loses
    let mut lost = vdupq_n_u16(0);
    macro_rules! rotate {
        ($n:literal, $back:literal) => {
            let f = Cand { sq: vextq_s16::<$n>(a.sq, a.sq), en: vextq_s16::<$n>(a.en, a.en), od: vextq_s16::<$n>(a.od, a.od) };
            let w = beats_or_ties(&f, a);
            let v = vmvnq_u16(w);
            lost = vorrq_u16(lost, vorrq_u16(w, vextq_u16::<$back>(v, v)));
        };
    }
    rotate!(1, 7);
    rotate!(2, 6);
    rotate!(3, 5);
    rotate!(4, 4);
    lost
}

/// `search_pair_neon` for sums that fit 16 bits: the energy is
/// alp + (cor_x + cor_y + 2 cross + 4) / 8 = alp + ((cor_x + cor_y) / 2 + cross + 2) / 4,
/// both rounded down.
#[inline]
#[target_feature(enable = "neon")]
fn search_quiet(p: &PairSearch, b: &Pair) -> Option<Pair> {
    let dy = [ld8(at(p.dn_y, 0)), ld8(at(p.dn_y, 8))];
    let cy = [ld8(at(p.cor_y, 0)), ld8(at(p.cor_y, 8))];
    let (ps, alp) = (vdupq_n_s16(b.ps), vdupq_n_s16(b.alp));
    let thres = vdupq_n_s16(p.thres);
    let mut m = mask16(vcltq_s16(ld8(at(p.mark, 0)), thres), vcltq_s16(ld8(at(p.mark, 8)), thres)) & FIRST_BITS;
    let row = |m: u64| {
        let k = (m.trailing_zeros() >> 2) as usize & 15;
        let px = vqaddq_s16(ps, vdupq_n_s16(p.dn_x[k]));
        let cx = vdupq_n_s16(p.cor_x[k]);
        let od = vdupq_n_s16((k << 4) as i16);
        let r: &[i16; NB_POS] = at(p.cross, NB_POS * k);
        let half = |i: usize| {
            let q = vqaddq_s16(px, dy[i]);
            let sum = vaddq_s16(vhaddq_s16(cx, cy[i]), ld8(at(r, 8 * i)));
            Cand { sq: vqdmulhq_s16(q, q), en: vrsraq_n_s16::<2>(alp, sum), od }
        };
        [half(0), half(1)]
    };
    if m == 0 {
        return None;
    }
    // the first row beats the start of the scalar search, -1 / 1, everywhere:
    // squares are not negative
    let mut best = row(m);
    let mut low = vminq_s16(best[0].en, best[1].en);
    loop {
        m &= m - 1;
        if m == 0 {
            break;
        }
        for (c, best) in row(m).iter().zip(&mut best) {
            low = vminq_s16(low, c.en);
            *best = pick(beats(c, best), c, best);
        }
    }
    if vminvq_s16(low) <= 0 {
        return None;
    }
    let (od, alp) = first_of(best);
    Some(chosen(p, b, od, alp))
}
/// Order and energy of the best of 16 candidates, `od` being that of their rows;
/// the earlier one on a tie.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn first_of(best: [Cand; 2]) -> (i16, i16) {
    let [mut a, mut c] = best;
    a.od = vaddq_s16(a.od, ld8(at(&IOTA, 0)));
    c.od = vaddq_s16(c.od, ld8(at(&IOTA, 8)));
    a = better(&a, &c);
    let lost = losers(&a);
    let lost = vreinterpretq_s16_u16(lost);
    (vaddvq_s16(vbicq_s16(a.od, lost)), vaddvq_s16(vbicq_s16(a.en, lost)))
}

/// The whole sum in registers: in memory every two pulses would wait for the two before.
#[inline]
#[target_feature(enable = "neon")]
fn eighth(ind: &[usize], resp: &Signed, sign: &[i16; L_SUBFR], y: &mut [i16; L_SUBFR]) {
    let mut v = [vdupq_n_s16(0); 8];
    for p in ind.as_chunks::<2>().0 {
        let (a, b) = (resp.at(p[0], sign), resp.at(p[1], sign));
        for (i, v) in v.iter_mut().enumerate() {
            *v = vqaddq_s16(*v, vqaddq_s16(ld8(at(a, 8 * i)), ld8(at(b, 8 * i))));
        }
    }
    for (y, v) in y.as_chunks_mut::<8>().0.iter_mut().zip(v) {
        st8(y, vrshrq_n_s16::<3>(v));
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn add2(vec: &mut [i16; L_SUBFR], p0: &[i16; L_SUBFR], p1: &[i16; L_SUBFR]) {
    for ((v, a), b) in vec.chunks_exact_mut(8).zip(p0.chunks_exact(8)).zip(p1.chunks_exact(8)) {
        let v = at_mut(v, 0);
        st8(v, vqaddq_s16(ld8(v), vqaddq_s16(ld8(at(a, 0)), ld8(at(b, 0)))));
    }
}
