//! NEON versions of the kernels on the way from the bits to the excitation.

use super::code::Track;
use super::dtx::L_FRAME;
use super::kernels::*;
use super::lpc::{reorder_isf, ISF_GAP, L_MEANBUF, MU, SUMS_FIT};
use super::ops::sat16;
use super::{Order, Packed, STORAGE_MAX};
use crate::neon::*;
use crate::simd::Sve;
use crate::tables::{INTER4_2, INTERPOL_FRAC, MEAN_ISF};
use core::arch::aarch64::*;
use core::hint::black_box;

/// The polynomials of `lpc::isp_pol` for the four subframes at once: c[i] = ISP
/// `2 * i` or `2 * i + 1` of each, shifted left by 15. Of order 16 for `N` = 8 and
/// 7, of order 20 for 10 and 9.
#[inline]
#[target_feature(enable = "neon")]
fn isp_pol4<const N: usize>(c: [int32x4_t; N]) -> [int32x4_t; 11] {
    // << 9 for order 16, << 7 for order 20
    let unit = |c| if N > 8 { vshrq_n_s32::<8>(c) } else { vshrq_n_s32::<6>(c) };
    let mut f = [vdupq_n_s32(0); 11];
    f[0] = vdupq_n_s32(if N > 8 { 1 << 21 } else { 1 << 23 });
    f[1] = vnegq_s32(unit(c[0]));
    // written out: in a loop the compiler keeps f[] in memory
    macro_rules! step {
        ($i:literal: $($k:literal)*) => {
            let c = c[$i - 1];
            // the doubling product has the bits of (f * isp) >> 16, and |c| <= 2^30
            // keeps it from saturating
            let t = |f| vqshlq_n_s32::<2>(vqdmulhq_s32(f, c));
            f[$i] = vsubq_s32(vaddq_s32(f[$i - 2], f[$i - 2]), t(f[$i - 1]));
            $( f[$k] = vaddq_s32(vsubq_s32(f[$k], t(f[$k - 1])), f[$k - 2]); )*
            f[1] = vsubq_s32(f[1], unit(c));
        };
    }
    step!(2:);
    step!(3: 2);
    step!(4: 3 2);
    step!(5: 4 3 2);
    step!(6: 5 4 3 2);
    step!(7: 6 5 4 3 2);
    if N >= 8 {
        step!(8: 7 6 5 4 3 2);
    }
    if N >= 9 {
        step!(9: 8 7 6 5 4 3 2);
    }
    if N >= 10 {
        step!(10: 9 8 7 6 5 4 3 2);
    }
    f
}

#[inline]
#[target_feature(enable = "neon")]
fn lanes(v: [i32; 4]) -> int32x4_t {
    let u = |i: usize| v[i] as u32 as u64;
    vcombine_s32(vcreate_s32(u(0) | u(1) << 32), vcreate_s32(u(2) | u(3) << 32))
}

/// Four rows, one lane per subframe, to one vector per subframe.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn columns(a: int16x4_t, b: int16x4_t, c: int16x4_t, d: int16x4_t) -> int16x4x4_t {
    let (ac0, ac1) = (vzip1_s16(a, c), vzip2_s16(a, c));
    let (bd0, bd1) = (vzip1_s16(b, d), vzip2_s16(b, d));
    int16x4x4_t(vzip1_s16(ac0, bd0), vzip2_s16(ac0, bd0), vzip1_s16(ac1, bd1), vzip2_s16(ac1, bd1))
}

/// `lpc::isp_az` of order 20 for the four subframes at once, from ISPs shifted left
/// by 15.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn isp_filter4(c: &[int32x4_t; M16K]) -> [int16x4_t; M16K + 1] {
    let f1 = isp_pol4::<10>(core::array::from_fn(|i| c[2 * i])).map(|f| vqshlq_n_s32::<2>(f));
    let mut f2 = isp_pol4::<9>(core::array::from_fn(|i| c[2 * i + 1])).map(|f| vqshlq_n_s32::<2>(f));
    for i in (2..10).rev() {
        f2[i] = vsubq_s32(f2[i], f2[i - 2]);
    }
    let last = c[M16K - 1];
    let mut a = [vdup_n_s16(4096); M16K + 1];
    for i in 1..10 {
        let p = vaddq_s32(f1[i], vshlq_n_s32::<1>(vqdmulhq_s32(f1[i], last)));
        let q = vsubq_s32(f2[i], vshlq_n_s32::<1>(vqdmulhq_s32(f2[i], last)));
        a[i] = vrshrn_n_s32::<12>(vqaddq_s32(p, q));
        a[M16K - i] = vrshrn_n_s32::<12>(vqsubq_s32(p, q));
    }
    a[10] = vrshrn_n_s32::<12>(vqaddq_s32(f1[10], vshlq_n_s32::<1>(vqdmulhq_s32(f1[10], last))));
    a[M16K] = vmovn_s32(vrshrq_n_s32::<18>(last));
    a
}

/// `lpc::dpisf_46b` and `dpisf_36b` from the residuals.
#[inline]
#[target_feature(enable = "neon")]
pub fn dpisf(r: [int16x8_t; 2], past: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) -> [i16; M] {
    const { SUMS_FIT };
    let store = |x: &mut [i16; M], v: [int16x8_t; 2]| {
        st8(at_mut(x, 0), v[0]);
        st8(at_mut(x, 8), v[1]);
    };
    let q = [0, 1].map(|h| {
        let old = vqdmulhq_n_s16(ld8(at(past, 8 * h)), MU);
        vqaddq_s16(vqaddq_s16(r[h], ld8(at(&MEAN_ISF, 8 * h))), old)
    });
    store(past, r);
    buf[2] = buf[1];
    buf[1] = buf[0];
    store(&mut buf[0], q);
    let mut isf = [0; M];
    store(&mut isf, q);
    // Is each far enough from the one before, or from 0? The last may be anywhere.
    let gap = vdupq_n_s16(ISF_GAP);
    let before = [vextq_s16::<7>(vdupq_n_s16(0), q[0]), vextq_s16::<7>(q[0], q[1])];
    let close = [0, 1].map(|h| vcgtq_s16(vqaddq_s16(before[h], gap), q[h]));
    if vmaxvq_u16(vorrq_u16(close[0], vsetq_lane_u16::<7>(0, close[1]))) != 0 {
        reorder_isf(&mut isf);
    }
    isf
}

/// `lpc::interpolate_isp`: four filters, one per lane.
#[inline]
#[target_feature(enable = "neon")]
pub fn interpolate_isp(old: &[i16; M], new: &[i16; M], az: &mut [[i16; M + 1]; 4]) {
    // the last subframe has the new ISPs: weight 1 << 15
    let w: [i32; 4] = core::array::from_fn(|j| if j < 3 { INTERPOL_FRAC[j] as i32 } else { 1 << 15 });
    let g = w.map(|w| (1 << 15) - w);
    let (w, g) = (lanes(w), lanes(g));
    let isp = |i: usize| vrshrq_n_s32::<15>(vmlaq_n_s32(vmulq_n_s32(g, old[i] as i32), w, new[i] as i32));
    let c = |i: usize| vshlq_n_s32::<15>(isp(i));

    let f1 = isp_pol4([c(0), c(2), c(4), c(6), c(8), c(10), c(12), c(14)]);
    let mut f2 = isp_pol4([c(1), c(3), c(5), c(7), c(9), c(11), c(13)]);
    for i in (2..8).rev() {
        f2[i] = vsubq_s32(f2[i], f2[i - 2]);
    }
    let last = c(M - 1);
    let mut a = [vdup_n_s16(0); M + 1];
    a[0] = vdup_n_s16(4096);
    for i in 1..8 {
        let p = vaddq_s32(f1[i], vshlq_n_s32::<1>(vqdmulhq_s32(f1[i], last)));
        let q = vsubq_s32(f2[i], vshlq_n_s32::<1>(vqdmulhq_s32(f2[i], last)));
        a[i] = vrshrn_n_s32::<12>(vqaddq_s32(p, q));
        a[M - i] = vrshrn_n_s32::<12>(vqsubq_s32(p, q));
    }
    a[8] = vrshrn_n_s32::<12>(vqaddq_s32(f1[8], vshlq_n_s32::<1>(vqdmulhq_s32(f1[8], last))));
    a[16] = vmovn_s32(vrshrq_n_s32::<18>(last));
    for k in (0..M).step_by(4) {
        let t = columns(a[k], a[k + 1], a[k + 2], a[k + 3]);
        for (az, t) in az.iter_mut().zip([t.0, t.1, t.2, t.3]) {
            st4(at_mut(az, k), t);
        }
    }
    az[0][M] = vget_lane_s16::<0>(a[M]);
    az[1][M] = vget_lane_s16::<1>(a[M]);
    az[2][M] = vget_lane_s16::<2>(a[M]);
    az[3][M] = vget_lane_s16::<3>(a[M]);
}

#[inline]
#[target_feature(enable = "neon")]
fn ld16(x: &[u8], o: usize) -> uint8x16_t {
    let x: &[u8; 16] = x[o..o + 16].first_chunk().unwrap();
    // SAFETY: `x` points to 16 readable octets.
    unsafe { vld1q_u8(x.as_ptr()) }
}

/// 128 bits at a time.
#[inline]
#[target_feature(enable = "neon")]
pub fn unpack(o: &Order, frame: &[u8; STORAGE_MAX], bits: &mut Packed) {
    let f = uint8x16x4_t(ld16(frame, 0), ld16(frame, 16), ld16(frame, 32), ld16(frame, 45));
    let weight = vreinterpretq_u8_u64(vdupq_n_u64(0x0102_0408_1020_4080));
    let blocks = o.from.chunks_exact(128).zip(o.mask.chunks_exact(128)).zip(bits.chunks_exact_mut(16));
    for (i, ((from, mask), bits)) in blocks.enumerate().take(o.len.div_ceil(128)) {
        let b = |k: usize| vandq_u8(vtstq_u8(vqtbl4q_u8(f, ld16(from, 16 * k)), ld16(mask, 16 * k)), weight);
        let p = |k: usize| vpaddq_u8(b(k), b(k + 1));
        let mut v = vpaddq_u8(vpaddq_u8(p(0), p(2)), vpaddq_u8(p(4), p(6)));
        let n = o.len - 128 * i;
        if n < 128 {
            let keep = (u128::MAX >> n).to_be_bytes();
            v = vorrq_u8(v, vandq_u8(ld16(&keep, 0), ld16(bits, 0)));
        }
        let bits: &mut [u8; 16] = bits.first_chunk_mut().unwrap();
        // SAFETY: `bits` points to 16 writable octets.
        unsafe { vst1q_u8(bits.as_mut_ptr(), v) };
    }
}

/// Taps of the interpolators with a symmetric half: the integer lag (31 taps
/// around the middle one) and the half sample.
static FOLD: [[i32; 16]; 2] = {
    let mut f = [[0; 16]; 2];
    let mut k = 0;
    while k < 16 {
        f[0][k] = INTER4_2[3][k] as i32;
        f[1][k] = INTER4_2[1][k] as i32;
        assert!(k == 15 || INTER4_2[3][k] == INTER4_2[3][30 - k]);
        assert!(INTER4_2[1][k] == INTER4_2[1][31 - k]);
        k += 1;
    }
    assert!(INTER4_2[3][31] == 0);
    f
};
/// The quarter-sample ones in halves: even taps, odd taps, and their sums.
struct Halves {
    even: [i16; 16],
    odd: [i16; 16],
    sum: [i32; 16],
}
const fn halves(c: &[i16; 32]) -> Halves {
    let mut h = Halves { even: [0; 16], odd: [0; 16], sum: [0; 16] };
    let mut k = 0;
    while k < 16 {
        h.even[k] = c[2 * k];
        h.odd[k] = c[2 * k + 1];
        h.sum[k] = c[2 * k] as i32 + c[2 * k + 1] as i32;
        k += 1;
    }
    h
}
static QUARTER: [Halves; 2] = [halves(&INTER4_2[0]), halves(&INTER4_2[2])];

#[inline]
#[target_feature(enable = "neon")]
fn ld4w(x: &[i32], o: usize) -> int32x4_t {
    let x: &[i32; 4] = x[o..o + 4].first_chunk().unwrap();
    // SAFETY: `x` points to 4 readable i32.
    unsafe { vld1q_s32(x.as_ptr()) }
}
/// Eight pairs, one vector per position.
#[inline]
#[target_feature(enable = "neon")]
fn ld8x2(x: &[i16; 16]) -> int16x8x2_t {
    // SAFETY: `x` points to 16 readable i16.
    unsafe { vld2q_s16(x.as_ptr()) }
}
/// Sum of the 16 products.
#[inline]
#[target_feature(enable = "neon")]
fn dot16(x0: int16x8_t, x1: int16x8_t, c: &[int16x8_t; 2]) -> i32 {
    let s = vmlal_high_s16(vmull_s16(vget_low_s16(x0), vget_low_s16(c[0])), x0, c[0]);
    vaddvq_s32(vmlal_high_s16(vmlal_s16(s, vget_low_s16(x1), vget_low_s16(c[1])), x1, c[1]))
}
/// Repeats a statement with a constant `$k` in 0..16.
macro_rules! taps16 {
    ($k:ident => $e:expr) => {
        taps16!($k => $e; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    ($k:ident => $e:expr; $($n:literal)*) => { $( { const $k: usize = $n; $e; } )* };
}

/// Long-term prediction. The compiler must not see the taps: it would turn
/// (a + b) * TAP back into two multiplications. A block of 16 never needs its own output: the lag is
/// 34 or more. All sums are taken modulo 2^32, so that the ways to save
/// multiplications below change nothing.
#[inline]
#[target_feature(enable = "neon")]
pub fn pred_lt4(exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
    match phase & 3 {
        1 => pred_fold::<31>(exc, src, black_box(&FOLD[1]), &INTER4_2[1]),
        3 => pred_fold::<30>(exc, src, black_box(&FOLD[0]), &INTER4_2[3]),
        p => pred_quarter(exc, src, black_box(&QUARTER[p / 2])),
    }
}
/// Symmetric taps: k and LAST - k share a multiplication.
#[inline]
#[target_feature(enable = "neon")]
fn pred_fold<const LAST: usize>(exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, c: &[i32; 16], t: &[i16; 32]) {
    let t = ld32(t);
    let c = [ld4w(c, 0), ld4w(c, 4), ld4w(c, 8), ld4w(c, 12)];
    let block = |x: &[i16; 39]| {
        let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
        taps16!(K => {
            let a = ld8(at(x, K));
            let (l, h) = if K == LAST - K {
                (vmovl_s16(vget_low_s16(a)), vmovl_high_s16(a))
            } else {
                let b = ld8(at(x, LAST - K));
                (vaddl_s16(vget_low_s16(a), vget_low_s16(b)), vaddl_high_s16(a, b))
            };
            lo = vmlaq_laneq_s32::<{ (K % 4) as i32 }>(lo, l, c[K / 4]);
            hi = vmlaq_laneq_s32::<{ (K % 4) as i32 }>(hi, h, c[K / 4]);
        });
        vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(lo), hi)
    };
    for j in (0..L_SUBFR).step_by(8) {
        let y = block(at(exc, src + j));
        st8(at_mut(exc, EXC_PAST + j), y);
    }
    let x: &[i16; 32] = at(exc, src + L_SUBFR);
    let s = dot16(ld8(at(x, 0)), ld8(at(x, 8)), &[t[0], t[1]]).wrapping_add(dot16(ld8(at(x, 16)), ld8(at(x, 24)), &[t[2], t[3]]));
    exc[EXC_PAST + L_SUBFR] = sat16(s.wrapping_add(0x2000) >> 14);
}
/// Taps without a symmetry: with even and odd samples (e, o) and taps (E, O),
/// y[2m] = E*e(m) + O*o(m) and y[2m + 1] = E*o(m) + O*e(m + 1), and the latter is
/// (E + O)*(o(m) + e(m + 1)) - E*e(m + 1) - O*o(m): three filters, not four.
#[inline]
#[target_feature(enable = "neon")]
fn pred_quarter(exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, h: &Halves) {
    let (ce, co) = ([ld8(at(&h.even, 0)), ld8(at(&h.even, 8))], [ld8(at(&h.odd, 0)), ld8(at(&h.odd, 8))]);
    let cs = [ld4w(&h.sum, 0), ld4w(&h.sum, 4), ld4w(&h.sum, 8), ld4w(&h.sum, 12)];
    // E*e(0), then E*e(m) for the last m of a block
    let first = {
        let (a, b) = (ld8x2(at(exc, src)), ld8x2(at(exc, src + 16)));
        dot16(a.0, b.0, &ce)
    };
    let mut last = vdupq_n_s32(first);
    for j in (0..L_SUBFR).step_by(16) {
        let x: &[i16; 47] = at(exc, src + j);
        let zero = vdupq_n_s32(0);
        let (mut e, mut o, mut s) = ((zero, zero), (zero, zero), (zero, zero));
        taps16!(K => {
            // o(m + K), e(m + 1 + K)
            let v = ld8x2(at(x, 2 * K + 1));
            e = mla8::<{ (K % 8) as i32 }>(e, v.1, ce[K / 8]);
            o = mla8::<{ (K % 8) as i32 }>(o, v.0, co[K / 8]);
            let (l, h) = (vaddl_s16(vget_low_s16(v.0), vget_low_s16(v.1)), vaddl_high_s16(v.0, v.1));
            s.0 = vmlaq_laneq_s32::<{ (K % 4) as i32 }>(s.0, l, cs[K / 4]);
            s.1 = vmlaq_laneq_s32::<{ (K % 4) as i32 }>(s.1, h, cs[K / 4]);
        });
        let even = (vaddq_s32(vextq_s32::<3>(last, e.0), o.0), vaddq_s32(vextq_s32::<3>(e.0, e.1), o.1));
        let odd = (vsubq_s32(s.0, vaddq_s32(e.0, o.0)), vsubq_s32(s.1, vaddq_s32(e.1, o.1)));
        last = e.1;
        let even = vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(even.0), even.1);
        let odd = vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(odd.0), odd.1);
        st8(at_mut(exc, EXC_PAST + j), vzip1q_s16(even, odd));
        st8(at_mut(exc, EXC_PAST + j + 8), vzip2q_s16(even, odd));
    }
    let (a, b) = (ld8x2(at(exc, src + L_SUBFR)), ld8x2(at(exc, src + L_SUBFR + 16)));
    let l = vgetq_lane_s32::<3>(last).wrapping_add(dot16(a.1, b.1, &co));
    exc[EXC_PAST + L_SUBFR] = sat16(l.wrapping_add(0x2000) >> 14);
}

/// Only aligned blocks are read: those that `pred_lt4` has just written.
#[inline]
#[target_feature(enable = "neon")]
pub fn ltp_filter(exc: &mut [i16; EXC_PAST + L_SUBFR + 1]) {
    let mut prev = vdupq_n_s16(exc[EXC_PAST - 1]);
    let mut v = ld8(at(exc, EXC_PAST));
    for j in (0..L_SUBFR).step_by(8) {
        let next = if j + 8 < L_SUBFR { ld8(at(exc, EXC_PAST + j + 8)) } else { vdupq_n_s16(exc[EXC_PAST + L_SUBFR]) };
        let (a, b) = (vextq_s16::<7>(prev, v), vextq_s16::<1>(v, next));
        let lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(v), 20972), vget_low_s16(a), 5898);
        let hi = vmlal_high_n_s16(vmull_high_n_s16(v, 20972), a, 5898);
        let (lo, hi) = (vmlal_n_s16(lo, vget_low_s16(b), 5898), vmlal_high_n_s16(hi, b, 5898));
        st8(at_mut(exc, EXC_PAST + j), vrshrn_high_n_s32::<15>(vrshrn_n_s32::<15>(lo), hi));
        prev = v;
        v = next;
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn spread(tracks: &[Track; 4], code: &mut [i16; L_SUBFR]) {
    let [a, b, c, d] = tracks.map(|t| vcreate_u8(t));
    // groups of four octets, one per track; each has an even position in its low
    // half and the odd one after it in its high half
    let (ab, cd) = (vzip_u8(a, b), vzip_u8(c, d));
    let ab = vreinterpretq_u16_u8(vcombine_u8(ab.0, ab.1));
    let cd = vreinterpretq_u16_u8(vcombine_u8(cd.0, cd.1));
    for (v, code) in [vzip1q_u16(ab, cd), vzip2q_u16(ab, cd)].into_iter().zip(code.chunks_exact_mut(32)) {
        let v = vreinterpretq_u8_u16(v);
        let even = vreinterpretq_u32_u8(vandq_u8(v, vdupq_n_u8(15)));
        let odd = vreinterpretq_u32_u8(vshrq_n_u8::<4>(v));
        for (v, code) in [vzip1q_u32(even, odd), vzip2q_u32(even, odd)].into_iter().zip(code.chunks_exact_mut(16)) {
            let v = vsubq_s8(vreinterpretq_s8_u32(v), vdupq_n_s8(8));
            // 512 = 4 << 7
            let v = vshlq_n_s8::<2>(v);
            st8(at_mut(code, 0), vshll_n_s8::<7>(vget_low_s8(v)));
            st8(at_mut(code, 8), vshll_high_n_s8::<7>(v));
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn energy_eighth(x: &[i16; L_SUBFR]) -> i32 {
    let mut s = [vdupq_n_s32(0); 4];
    for x in x.chunks_exact(16) {
        let (a, b) = (vrshrq_n_s16::<3>(ld8(at(x, 0))), vrshrq_n_s16::<3>(ld8(at(x, 8))));
        s[0] = vmlal_s16(s[0], vget_low_s16(a), vget_low_s16(a));
        s[1] = vmlal_high_s16(s[1], a, a);
        s[2] = vmlal_s16(s[2], vget_low_s16(b), vget_low_s16(b));
        s[3] = vmlal_high_s16(s[3], b, b);
    }
    vaddvq_s32(vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3])))
}

/// The last vector is shifted by one with a zero behind it.
#[inline]
#[target_feature(enable = "neon")]
pub fn lag1(x: &[i16; L_SUBFR]) -> i64 {
    let (mut s0, mut s1) = (vdupq_n_s64(0), vdupq_n_s64(0));
    let mut v = ld8(at(x, 0));
    for i in 1..=L_SUBFR / 8 {
        let next = if i < L_SUBFR / 8 { ld8(at(x, 8 * i)) } else { vdupq_n_s16(0) };
        let d = vextq_s16::<1>(v, next);
        s0 = vpadalq_s32(s0, vmull_s16(vget_low_s16(v), vget_low_s16(d)));
        s1 = vpadalq_s32(s1, vmull_high_s16(v, d));
        v = next;
    }
    vaddvq_s64(vaddq_s64(s0, s1))
}

/// One instruction shifts both ways: left with saturation, right with rounding.
#[inline]
#[target_feature(enable = "neon")]
pub fn scale_exc(x: &mut [i16; L_SCALE], exp: i16) {
    if exp == 0 {
        return;
    }
    let e = vdupq_n_s16(exp);
    for x in x.chunks_exact_mut(32) {
        for o in [0, 8, 16, 24] {
            let x = at_mut(x, o);
            st8(x, vqrshlq_s16(ld8(x), e));
        }
    }
}
#[inline]
#[target_feature(enable = "neon")]
pub fn energy_scaled(sve: Option<Sve>, x: &[i16; L_FRAME], q: i16) -> i64 {
    let e = vdupq_n_s16(-q);
    let mut s = [vdupq_n_s64(0); 4];
    if let Some(k) = sve {
        for x in x.chunks_exact(32) {
            for (i, s) in s.iter_mut().enumerate() {
                let v = vrshlq_s16(ld8(at(x, 8 * i)), e);
                *s = k.sdot(*s, v, v);
            }
        }
        return vaddvq_s64(vaddq_s64(vaddq_s64(s[0], s[1]), vaddq_s64(s[2], s[3])));
    }
    for x in x.chunks_exact(16) {
        let (a, b) = (vrshlq_s16(ld8(at(x, 0)), e), vrshlq_s16(ld8(at(x, 8)), e));
        s[0] = vpadalq_s32(s[0], vmull_s16(vget_low_s16(a), vget_low_s16(a)));
        s[1] = vpadalq_s32(s[1], vmull_high_s16(a, a));
        s[2] = vpadalq_s32(s[2], vmull_s16(vget_low_s16(b), vget_low_s16(b)));
        s[3] = vpadalq_s32(s[3], vmull_high_s16(b, b));
    }
    vaddvq_s64(vaddq_s64(vaddq_s64(s[0], s[1]), vaddq_s64(s[2], s[3])))
}
const _: () = assert!(L_SCALE % 32 == 0);
