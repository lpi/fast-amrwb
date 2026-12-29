//! `az_isp`: the roots of two Chebyshev series between the points of a grid. The
//! reference walks along the grid; here a search in floating point only guesses
//! where the roots are, and exact values on both sides of all of them prove it.
//!
//! The proof. With V = 2 * sum of f[i] * T[n - i](x), i < n, plus f[n], `chebyshev`
//! ends at t = 4096 * V + e and returns floor(t / 1024). Each step b = 2 * x * b' -
//! b'' + c rounds down by less than 2, the last product by less than 1 before it
//! is doubled, and step i comes out with weight 2 * T[n - i], at most 2: |e| < 30.
//! Nothing wraps if the sum of (n - i) * |f[i]|, which bounds b / 4096, is below 2^18.
//!
//! V is a polynomial of degree 8, or 7. If it changes its sign in as many separate
//! intervals, it has one root in each and no others. So log |V| is concave from
//! one root to the next, and V rises or falls steadily beyond the last ones:
//! at any point outside the intervals |V| is at least what it is at one of the
//! two ends that enclose the point. With t > 1084 or t < -61 at all ends
//! `chebyshev` has the sign of V at all these points, and never zero, without
//! a look at them.

use super::lpc::{chebyshev, interpolate, opposite, NC};
use crate::dec::kernels::M;
use crate::neon::*;
use crate::tables::VOGRID;
use core::arch::aarch64::*;

/// Every second point of the grid is looked at: points 0 to `HALF` and those times -1.
const HALF: usize = 25;
/// Vectors of points. Point c is in lane c / 7 of vector c % 7: the bits of a lane
/// then are neighbours.
const COLS: usize = 7;
/// [vector][m - 1][lane]: 2 * T_m(x), m = 1..=8.
static COSINES: [[[f32; 4]; NC]; COLS] = {
    let mut t = [[[0.0; 4]; NC]; COLS];
    let mut c = 0;
    while c <= HALF {
        let x = VOGRID[2 * c] as f64 / 32768.0;
        let (mut t0, mut t1, mut m) = (1.0, x, 0);
        while m < NC {
            t[c % COLS][m][c / COLS] = (2.0 * t1) as f32;
            (t0, t1) = (t1, 2.0 * x * t1 - t0);
            m += 1;
        }
        c += 1;
    }
    t
};

/// Point k of the grid's quarters as the two bisections of `root` get them, from
/// the first point on; the ends for a k beyond them.
const fn quarter(k: i32) -> i16 {
    if k < 0 {
        return VOGRID[0];
    }
    if k >= 400 {
        return VOGRID[100];
    }
    let (high, low) = (VOGRID[k as usize / 4], VOGRID[k as usize / 4 + 1]);
    let mid = (low >> 1) + (high >> 1);
    match k % 4 {
        0 => high,
        1 => (mid >> 1) + (high >> 1),
        2 => mid,
        _ => (low >> 1) + (mid >> 1),
    }
}
/// Row c, 1..=50: the quarters from grid point 2 * c - 2 to 2 * c (0..=8), the
/// number of the latter (`LAST`), the quarters before and after them.
static ROWS: [[i16; 16]; 64] = {
    let mut t = [[0; 16]; 64];
    let mut c = 1;
    while c <= 50 {
        let (first, mut k) = (8 * (c as i32 - 1), 0);
        while k <= 8 {
            t[c][k] = quarter(first + k as i32);
            assert!(k == 0 || t[c][k] < t[c][k - 1]);
            k += 1;
        }
        t[c][LAST] = 2 * c as i16;
        t[c][BEFORE] = quarter(first - 1);
        t[c][AFTER] = quarter(first + 9);
        c += 1;
    }
    t
};
const LAST: usize = 9;
const BEFORE: usize = 10;
const AFTER: usize = 11;

/// Per series a bit for every second grid point: is it negative there? A guess.
#[inline]
#[target_feature(enable = "neon")]
fn signs(f1: int16x8_t, f2: int16x8_t, last: [f32; 2]) -> [u64; 2] {
    let float = |f: int16x8_t| (vcvtq_f32_s32(vmovl_s16(vget_low_s16(f))), vcvtq_f32_s32(vmovl_high_s16(f)));
    let ((a, b), (c, d)) = (float(f1), float(f2));
    let [k1, k2] = last.map(|k| vdupq_n_f32(k));
    let mut neg = [vdupq_n_u32(0); 4];
    for t in &COSINES {
        // SAFETY: four readable f32 each.
        let t: [float32x4_t; NC] = core::array::from_fn(|m| unsafe { vld1q_f32(t[m].as_ptr()) });
        // the even T are the same for x and -x, the odd ones change their sign
        let e1 = vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<0>(k1, t[7], a), t[5], a);
        let e1 = vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<0>(e1, t[3], b), t[1], b);
        let o1 = vfmaq_laneq_f32::<3>(vmulq_laneq_f32::<1>(t[6], a), t[4], a);
        let o1 = vfmaq_laneq_f32::<3>(vfmaq_laneq_f32::<1>(o1, t[2], b), t[0], b);
        let e2 = vfmaq_laneq_f32::<3>(vfmaq_laneq_f32::<1>(k2, t[5], c), t[3], c);
        let e2 = vfmaq_laneq_f32::<1>(e2, t[1], d);
        let o2 = vfmaq_laneq_f32::<2>(vmulq_laneq_f32::<0>(t[6], c), t[4], c);
        let o2 = vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<0>(o2, t[2], d), t[0], d);
        let v = [vaddq_f32(e1, o1), vsubq_f32(e1, o1), vaddq_f32(e2, o2), vsubq_f32(e2, o2)];
        for (neg, v) in neg.iter_mut().zip(v) {
            // one more bit per lane on top
            *neg = vsriq_n_u32::<1>(vreinterpretq_u32_f32(v), *neg);
        }
    }
    // point c, or point 50 - c, to bit c
    let bits = |v: uint32x4_t| {
        let v = vreinterpretq_u64_u32(vshrq_n_u32::<{ 32 - COLS as i32 }>(v));
        let v = vsraq_n_u64::<{ 32 - COLS as i32 }>(v, v);
        let half = |v: u64| v & ((1 << (2 * COLS)) - 1);
        half(vgetq_lane_u64::<0>(v)) | half(vgetq_lane_u64::<1>(v)) << (2 * COLS)
    };
    [0, 2].map(|i| {
        let (p, m) = (bits(neg[i]), bits(neg[i + 1]));
        p & ((1 << (HALF + 1)) - 1) | (m << (64 - HALF)).reverse_bits() << (HALF + 1)
    })
}

/// The coefficients of x^0 to x^8 of V / 2, but for f[8].
#[inline]
#[target_feature(enable = "neon")]
fn powers(f: int16x8_t) -> [float32x4_t; NC + 1] {
    // SAFETY: four readable f32.
    let v = |x: [f32; 4]| unsafe { vld1q_f32(x.as_ptr()) };
    let (a, b) = (vcvtq_f32_s32(vmovl_s16(vget_low_s16(f))), vcvtq_f32_s32(vmovl_high_s16(f)));
    // x^8, x^6, x^4, x^2 of T8, T6, T4 and T2, and x^7, x^5, x^3, x of T7, T5, T3 and T1
    let e = vfmaq_laneq_f32::<2>(vmulq_laneq_f32::<0>(v([128., -256., 160., -32.]), a), v([0., 32., -48., 18.]), a);
    let e = vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<0>(e, v([0., 0., 8., -8.]), b), v([0., 0., 0., 2.]), b);
    let o = vfmaq_laneq_f32::<3>(vmulq_laneq_f32::<1>(v([64., -112., 56., -7.]), a), v([0., 16., -20., 5.]), a);
    let o = vfmaq_laneq_f32::<3>(vfmaq_laneq_f32::<1>(o, v([0., 0., 4., -3.]), b), v([0., 0., 0., 1.]), b);
    // T8 - T6 + T4 - T2 at 0
    let c = vuzp1q_f32(a, b);
    let c = vsubq_f32(c, vrev64q_f32(c));
    let c = vaddq_f32(vdupq_laneq_f32::<0>(c), vdupq_laneq_f32::<2>(c));
    [
        c,
        vdupq_laneq_f32::<3>(o),
        vdupq_laneq_f32::<3>(e),
        vdupq_laneq_f32::<2>(o),
        vdupq_laneq_f32::<2>(e),
        vdupq_laneq_f32::<1>(o),
        vdupq_laneq_f32::<1>(e),
        vdupq_laneq_f32::<0>(o),
        vdupq_laneq_f32::<0>(e),
    ]
}

/// Two points or values, of the upper end and of the lower one.
type Pair = (int16x8_t, int16x8_t);
#[inline]
#[target_feature(enable = "neon")]
fn transpose(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let zip = |r: [int16x8_t; 8]| {
        let [a, b, c, d, e, f, g, h] = r;
        [
            vzip1q_s16(a, e),
            vzip2q_s16(a, e),
            vzip1q_s16(b, f),
            vzip2q_s16(b, f),
            vzip1q_s16(c, g),
            vzip2q_s16(c, g),
            vzip1q_s16(d, h),
            vzip2q_s16(d, h),
        ]
    };
    zip(zip(zip(r)))
}
/// The quarters around the root of each row, and the number of the grid point
/// below. `up`: is the series negative at the first point of the row?
#[inline]
#[target_feature(enable = "neon")]
fn narrow(rows: &[&[i16; 16]; 8], c: &[float32x4_t; NC + 1], last: f32, up: uint16x8_t) -> (Pair, int16x8_t) {
    let mut q = [vdupq_n_s16(0); 9];
    let mut end = [vdupq_n_s32(0); 2];
    let mut r = q;
    macro_rules! load {
        ($($i:literal $v:literal $l:literal),*) => { $(
            r[$i] = ld8(at(rows[$i], 0));
            let two: &[i16; 2] = at(rows[$i], LAST - 1);
            // SAFETY: two readable i16; the load needs no alignment.
            end[$v] = unsafe { vld1q_lane_s32::<$l>(two.as_ptr().cast(), end[$v]) };
        )* };
    }
    load!(0 0 0, 1 0 1, 2 0 2, 3 0 3, 4 1 0, 5 1 1, 6 1 2, 7 1 3);
    q[..8].copy_from_slice(&transpose(*r.first_chunk().unwrap()));
    let end = end.map(|v| vreinterpretq_s16_s32(v));
    q[8] = vuzp1q_s16(end[0], end[1]);
    let number = vuzp2q_s16(end[0], end[1]);

    // A value of zero, 0 <= V < 1/4, counts as one of the upper end's side, at the
    // point of the grid in the middle as one of the lower end's.
    let sixteenth = vbslq_f32(vreinterpretq_u32_u16(vzip1q_u16(up, up)), vdupq_n_f32(-1.0 / 16.0), vdupq_n_f32(1.0 / 16.0));
    let c0 = vaddq_f32(c[0], vdupq_n_f32((last - 0.125) / 2.0));
    let (side, middle) = (vaddq_f32(c0, sixteenth), vsubq_f32(c0, sixteenth));
    let cvt = |x: int32x4_t| vcvtq_n_f32_s32::<15>(x);
    let x: [[float32x4_t; 2]; 7] = core::array::from_fn(|k| [cvt(vmovl_s16(vget_low_s16(q[k + 1]))), cvt(vmovl_high_s16(q[k + 1]))]);
    let mut v = x.map(|x| x.map(|x| vfmaq_f32(c[NC - 1], c[NC], x)));
    for &c in c[1..NC - 1].iter().rev() {
        for (v, x) in v.iter_mut().zip(&x) {
            *v = [vfmaq_f32(c, v[0], x[0]), vfmaq_f32(c, v[1], x[1])];
        }
    }
    // set where the lower end's side is
    let low: [uint16x8_t; 7] = core::array::from_fn(|k| {
        let c = if k == 3 { middle } else { side };
        let [l, h] = [0, 1].map(|h| vreinterpretq_s16_f32(vfmaq_f32(c, v[k][h], x[k][h])));
        vcltzq_s16(veorq_s16(vuzp2q_s16(l, h), vreinterpretq_s16_u16(up)))
    });
    let [w1, w2, w3, m, w5, w6, w7] = low;
    let q: [int16x8_t; 5] = core::array::from_fn(|k| vbslq_s16(m, q[k], q[k + 4]));
    let (w1, w2, w3) = (vbslq_u16(m, w1, w5), vbslq_u16(m, w2, w6), vbslq_u16(m, w3, w7));
    let q: [int16x8_t; 3] = core::array::from_fn(|k| vbslq_s16(w2, q[k], q[k + 2]));
    let w = vbslq_u16(w2, w1, w3);
    ((vbslq_s16(w, q[0], q[1]), vbslq_s16(w, q[1], q[2])), vaddq_s16(number, vreinterpretq_s16_u16(m)))
}

/// The coefficients twice as large as `chebyshev` has them, f[8] being `last`.
type Series = [int32x4_t; NC + 1];
#[inline]
#[target_feature(enable = "neon")]
fn series(f: int16x8_t, last: i16) -> Series {
    let (l, h) = (vshll_n_s16::<13>(vget_low_s16(f)), vshll_high_n_s16::<13>(f));
    [
        vdupq_laneq_s32::<0>(l),
        vdupq_laneq_s32::<1>(l),
        vdupq_laneq_s32::<2>(l),
        vdupq_laneq_s32::<3>(l),
        vdupq_laneq_s32::<0>(h),
        vdupq_laneq_s32::<1>(h),
        vdupq_laneq_s32::<2>(h),
        vdupq_laneq_s32::<3>(h),
        vdupq_n_s32((last as i32) << 13),
    ]
}
/// `chebyshev` at `P` times eight points, each of its own series, before its last
/// shift. The b[k] are held times two: what it does to keep them in 31 bits comes
/// for free.
#[inline]
#[target_feature(enable = "neon")]
fn chebyshev8<const P: usize>(x: [int16x8_t; P], f: [&Series; P]) -> [[int32x4_t; 2]; P] {
    let x = x.map(|x| [vshll_n_s16::<15>(vget_low_s16(x)), vshll_high_n_s16::<15>(x)]);
    let mut b2 = f.map(|f| [f[0]; 2]);
    let mut b1: [[int32x4_t; 2]; P] = core::array::from_fn(|p| x[p].map(|x| vaddq_s32(vshlq_n_s32::<2>(vqdmulhq_s32(f[p][0], x)), f[p][1])));
    for k in 2..NC {
        for p in 0..P {
            for h in 0..2 {
                let t = vaddq_s32(vshlq_n_s32::<2>(vqdmulhq_s32(b1[p][h], x[p][h])), vsubq_s32(f[p][k], b2[p][h]));
                (b2[p][h], b1[p][h]) = (b1[p][h], t);
            }
        }
    }
    core::array::from_fn(|p| [0, 1].map(|h| vsubq_s32(vsraq_n_s32::<1>(vshlq_n_s32::<1>(vqdmulhq_s32(b1[p][h], x[p][h])), f[p][NC]), b2[p][h])))
}
/// The last shift.
#[inline]
#[target_feature(enable = "neon")]
fn value([l, h]: [int32x4_t; 2]) -> int16x8_t {
    let v = |t: int32x4_t| vreinterpretq_s16_s32(vqshlq_n_s32::<6>(t));
    vmaxq_s16(vuzp2q_s16(v(l), v(h)), vdupq_n_s16(-32767))
}

/// 16383 * 2^15 / m, rounded down, for m from 2^14 on.
#[inline]
#[target_feature(enable = "neon")]
fn reciprocal(m: int32x4_t) -> int32x4_t {
    let n = 16383 << 15;
    // n and m are exact, the quotient is rounded: it can reach the next integer
    // but not pass it
    let q = vcvtq_s32_f32(vdivq_f32(vdupq_n_f32(n as f32), vcvtq_f32_s32(m)));
    vsraq_n_s32::<31>(q, vmlsq_s32(vdupq_n_s32(n), q, m))
}
/// `interpolate`
#[inline]
#[target_feature(enable = "neon")]
fn interpolate8((xh, xl): Pair, (yh, yl): Pair) -> int16x8_t {
    let x = vsubq_s16(xh, xl);
    let y = vsubq_s16(yh, yl);
    let m = vqabsq_s16(y);
    let exp = vsubq_s16(vclzq_s16(m), vdupq_n_s16(1));
    let m = vshlq_s16(m, exp);
    let sh = vsubq_s16(exp, vdupq_n_s16(19));
    let q = vcombine_s16(
        vmovn_s32(vshlq_s32(vmulq_s32(vmovl_s16(vget_low_s16(x)), reciprocal(vmovl_s16(vget_low_s16(m)))), vmovl_s16(vget_low_s16(sh)))),
        vmovn_s32(vshlq_s32(vmulq_s32(vmovl_high_s16(x), reciprocal(vmovl_high_s16(m))), vmovl_high_s16(sh))),
    );
    let q = vbslq_s16(vcltzq_s16(y), vnegq_s16(q), q);
    let d = vshrn_n_s32::<10>(vmull_s16(vget_low_s16(yl), vget_low_s16(q)));
    let d = vshrn_high_n_s32::<10>(d, vmull_high_s16(yl, q));
    vbslq_s16(vceqzq_s16(y), xl, vqsubq_s16(xl, d))
}

/// `sum_diff`
#[inline]
#[target_feature(enable = "neon")]
fn sum_diff8(a: &[i16; M + 1]) -> [int16x8_t; 2] {
    let (x, y) = (ld8(at(a, 0)), ld8(at(a, NC + 1)));
    let y = vrev64q_s16(vextq_s16::<4>(y, y));
    // the difference, rounded: (x - y - 1) / 2 + 1
    let d = vqaddq_s16(vhaddq_s16(x, vmvnq_s16(y)), vdupq_n_s16(1));
    // each plus the sum two before it
    let more = |s: int16x8_t| vqaddq_s16(d, vextq_s16::<6>(vdupq_n_s16(0), s));
    [vrhaddq_s16(x, y), more(more(more(d)))]
}

/// What the search has found: per series and root the ends of its interval, the
/// number of the grid point below it, the root and whether the ends prove enough.
struct Found {
    series: [Series; 2],
    ends: [Pair; 2],
    number: [int16x8_t; 2],
    x: [int16x8_t; 2],
    weak: [uint16x8_t; 2],
}

/// The proof for weak ends, and the roots right below one of the other series, in
/// order: those are looked for from that root on. `isp` has all 15 as if there were none.
#[inline(never)]
#[target_feature(enable = "neon")]
fn finish(f: &[[i16; NC + 1]; 2], rows: &[[&[i16; 16]; 8]; 2], neg: &[u64; 2], found: &Found, isp: &mut [i16; M]) -> bool {
    let store = |v: [int16x8_t; 2]| {
        let mut a = [[0i16; 8]; 2];
        st8(&mut a[0], v[0]);
        st8(&mut a[1], v[1]);
        a
    };
    let mut number = store(found.number);
    // is root i of a series one where that goes from negative to positive?
    let up = |p: usize, i: usize| (neg[p] ^ i as u64) & 1 != 0;
    if vmaxvq_u16(vorrq_u16(found.weak[0], found.weak[1])) != 0 {
        keep_branch();
        let (weak, high) = (store(found.weak.map(|w| vreinterpretq_s16_u16(w))), store([found.ends[0].0, found.ends[1].0]));
        for i in 0..M - 1 {
            let (p, i) = (i & 1, i / 2);
            if weak[p][i] == 0 {
                continue;
            }
            let r = rows[p][i];
            let Some(k) = r[..8].iter().position(|&x| x == high[p][i]) else { return false };
            let y = |x: i16| {
                let y = chebyshev(x, &f[p], NC - p);
                if up(p, i) {
                    y.saturating_neg()
                } else {
                    y
                }
            };
            let (a, b) = (y(r[k]), y(r[k + 1]));
            // What the reference takes: zero is on the upper side at a point of its
            // bisection, on the lower one at a point of the grid. There it is the
            // root, of the interval above; the signs at every second point do not
            // know that.
            let zero = a == 0 && k & 3 == 0;
            if zero {
                number[p][i] -= 1;
                isp[2 * i + p] = r[k];
            }
            let ends = zero || a >= 0 && (b < 0 || b == 0 && k & 3 == 3);
            let before = if k == 0 { r[BEFORE] } else { r[k - 1] };
            let after = if k == 7 { r[AFTER] } else { r[k + 2] };
            if !ends || y(before) < 2 || y(after) > -2 {
                return false;
            }
            // the intervals are one quarter longer on both sides now: still apart?
            let n = &number[p];
            if i > 0 && n[i] - n[i - 1] < 2 || i < 7 - p && n[i + 1] - n[i] < 2 {
                return false;
            }
        }
    }
    // the interval where the last root was found
    let mut last = number[0][0];
    let mut behind = false;
    for i in 1..M - 1 {
        let (p, xh) = (i & 1, isp[i - 1]);
        let n = number[p][i / 2];
        if n >= last + 2 {
            // nothing is known of this series right behind a root found here
            if behind {
                let y = chebyshev(xh, &f[p], NC - p);
                if y == 0 || (y < 0) != up(p, i / 2) {
                    return false;
                }
            }
            (last, behind) = (n, false);
            continue;
        }
        keep_branch();
        last += 1;
        let Some(&xl) = VOGRID.get(last as usize) else { return false };
        let xm = (xl >> 1) + (xh >> 1);
        let x = [xl, xm, xh, (xl >> 1) + (xm >> 1), (xm >> 1) + (xh >> 1), 0, 0, 0];
        let [y] = chebyshev8([ld8(&x)], [&found.series[p]]);
        let mut v = [0; 8];
        st8(&mut v, value(y));
        if !opposite(v[0], v[2]) {
            return false;
        }
        let at = |k: usize| (x[k], v[k]);
        let (low, mid, high) = if opposite(v[0], v[1]) { (at(0), at(3), at(1)) } else { (at(1), at(4), at(2)) };
        isp[i] = if opposite(low.1, mid.1) { interpolate(low, mid) } else { interpolate(mid, high) };
        behind = true;
    }
    true
}

/// `None` for what this does not find or prove: two roots of a series side by
/// side, or a signal too loud.
#[inline]
#[target_feature(enable = "neon")]
pub fn az_isp(a: &[i16; M + 1]) -> Option<[i16; M]> {
    let v = sum_diff8(a);
    let mut f = [[0i16; NC + 1]; 2];
    f[0][NC] = a[NC];
    for (f, v) in f.iter_mut().zip(v) {
        st8(at_mut(f, 0), v);
    }
    let w = vcombine_u16(vcreate_u16(0x0005_0006_0007_0008), vcreate_u16(0x0001_0002_0003_0004));
    let bound = |v: int16x8_t, w: uint16x8_t| {
        let m = vreinterpretq_u16_s16(vabsq_s16(v));
        vaddvq_u32(vmlal_high_u16(vmull_u16(vget_low_u16(m), vget_low_u16(w)), m, w))
    };
    let loud = bound(v[0], w).max(bound(v[1], vsubq_u16(w, vdupq_n_u16(1)))) >= 1 << 18;

    let last = [f[0][NC] as f32, f[1][NC - 1] as f32];
    let neg = signs(v[0], v[1], last.map(|k| k - 0.125));
    if loud {
        return None;
    }
    // Bit c: a root between the second grid points c - 1 and c. Row 0 where there
    // are too few: it proves nothing. Where there seem to be more, the proof for
    // the first ones is one against the others.
    let rows = neg.map(|neg| {
        let mut m = (neg ^ neg << 1) & ((1 << (2 * HALF + 1)) - 2);
        let mut rows = [&ROWS[0]; 8];
        for r in &mut rows {
            *r = &ROWS[m.trailing_zeros() as usize & 63];
            m &= m.wrapping_sub(1);
        }
        rows
    });
    let [r0, mut r1] = rows;
    // the spare lane is another view of the last root but one: same signs
    r1[7] = r1[5];
    let odd = vreinterpretq_u16_u32(vdupq_n_u32(0xffff_0000));
    let up = neg.map(|neg| veorq_u16(odd, vdupq_n_u16((neg as u16 & 1).wrapping_neg())));
    // the order 7 is the order 8 with a zero in front
    let v = [v[0], vextq_s16::<7>(vdupq_n_s16(0), v[1])];
    let series = [series(v[0], f[0][NC]), series(v[1], f[1][NC - 1])];
    let (e0, n0) = narrow(&r0, &powers(v[0]), last[0], up[0]);
    let (e1, n1) = narrow(&r1, &powers(v[1]), last[1], up[1]);
    let [s0, s1] = &series;
    let t = chebyshev8([e0.0, e0.1, e1.0, e1.1], [s0, s0, s1, s1]);
    let y = t.map(|t| value(t));
    let x = [interpolate8(e0, (y[0], y[1])), interpolate8(e1, (y[2], y[3]))];
    // -61 <= t <= 1084, or the same sign at both ends
    let near = |t: int32x4_t| vcleq_u32(vreinterpretq_u32_s32(vaddq_s32(t, vdupq_n_s32(61))), vdupq_n_u32(1084 + 61));
    let weak = [0, 2].map(|p| {
        let [l, h] = [0, 1].map(|h| {
            let same = vcgezq_s32(veorq_s32(t[p][h], t[p + 1][h]));
            vreinterpretq_u16_u32(vorrq_u32(vorrq_u32(near(t[p][h]), near(t[p + 1][h])), same))
        });
        vuzp1q_u16(l, h)
    });
    let found = Found { series, ends: [e0, e1], number: [n0, n1], x, weak };
    let mut isp = [0i16; M];
    st8(at_mut(&mut isp, 0), vzip1q_s16(found.x[0], found.x[1]));
    st8(at_mut(&mut isp, 8), vzip2q_s16(found.x[0], found.x[1]));

    // The series take turns, and each looks for its root from the last one of the
    // other on. If an interval of the grid lies between that one and its own,
    // nothing depends on it: in a quarter of an interval V changes by less than
    // 2^13, so no difference of two values leaves 16 bits, and `interpolate` stays
    // within the quarter or, where its quotient does leave them (m <= x / 32,
    // |ylow| <= m, so a step below 32 * m), at most as much below it.
    let far = vdupq_n_s16(1000);
    let number = [found.number[0], vsetq_lane_s16::<7>(1000, found.number[1])];
    let (n0, n1) = (vzip1q_s16(number[0], number[1]), vzip2q_s16(number[0], number[1]));
    let two = vdupq_n_s16(2);
    let close =
        vorrq_u16(vcgtq_s16(vaddq_s16(n0, two), vextq_s16::<1>(n0, n1)), vcgtq_s16(vaddq_s16(n1, two), vextq_s16::<1>(n1, vaddq_s16(far, two))));
    let weak = vorrq_u16(found.weak[0], found.weak[1]);
    if vmaxvq_u16(vorrq_u16(close, weak)) != 0 && !finish(&f, &rows, &neg, &found, &mut isp) {
        return None;
    }
    isp[M - 1] = a[M] << 3;
    Some(isp)
}

#[cfg(test)]
mod tests {
    use super::super::lpc::tests::every_divisor;
    use super::*;

    /// The quotient rounds up to the next integer for some of the divisors: random polynomials do
    /// not show if that is put right.
    #[test]
    fn interpolate8_is_interpolate_for_every_divisor() {
        every_divisor(|p| {
            let get = |f: fn(&[(i16, i16); 2]) -> i16| p.each_ref().map(f);
            let ([xl, yl], [xh, yh]) = ([get(|p| p[0].0), get(|p| p[0].1)], [get(|p| p[1].0), get(|p| p[1].1)]);
            let mut got = [0; 8];
            // SAFETY: every aarch64 CPU this is tested on has NEON.
            unsafe { st8(&mut got, interpolate8((ld8(&xh), ld8(&xl)), (ld8(&yh), ld8(&yl)))) };
            assert_eq!(got, p.map(|[low, high]| interpolate(low, high)), "{p:?}");
        });
    }
}
