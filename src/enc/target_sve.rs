//! `Target::start` with SVE's dot product (../sve.rs): the impulse responses wait for
//! their own outputs, and the residual of the speech fills the time.

use super::kernels::GAMMA_POWERS;
use super::neon::{l1, peak, QUIET_FIR};
use super::sve::{fir_taps, Fir};
use super::synth_neon::first as in_order;
use crate::dec::kernels::{L_SUBFR, M};
use crate::neon::*;
use crate::simd::Sve;
use crate::sve::*;
use core::arch::aarch64::*;

/// `None` if a residual could leave the 32 bits of its sums.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) fn start(
    k: Sve,
    a: &[[i16; M + 1]; 4],
    aq: &[[i16; M + 1]; 4],
    speech: &[i16; M + 4 * L_SUBFR],
    h: &mut [[i16; L_SUBFR]; 4],
    res: &mut [[i16; L_SUBFR]; 4],
) -> Option<[[i16; M + 1]; 4]> {
    let most = peak(speech);
    if aq.iter().any(|a| (l1(&a[..16]) + a[16].unsigned_abs() as i64) * most >= QUIET_FIR) {
        return None;
    }
    let mut ap = *a;
    // A(z / 0.92) by row, the four subframes in the lanes
    let mut x = [[0i16; 4]; M + 4];
    let first = vset_lane_s16::<1>(a[1][0], vdup_n_s16(a[0][0]));
    st4(&mut x[0], vset_lane_s16::<3>(a[3][0], vset_lane_s16::<2>(a[2][0], first)));
    for i in 0..2 {
        let g = ld8(at(&GAMMA_POWERS, 8 * i));
        // the factor is positive: this saturates like the scalar product
        let v = a.each_ref().map(|a| vqrdmulhq_s16(ld8(at(a, 1 + 8 * i)), g));
        for (ap, v) in ap.iter_mut().zip(v) {
            st8(at_mut(ap, 1 + 8 * i), v);
        }
        let x: &mut [[i16; 4]; 8] = x[1 + 8 * i..][..8].first_chunk_mut().unwrap();
        // SAFETY: `x` has 32 writable i16.
        unsafe { vst4q_s16(x.as_mut_ptr().cast(), int16x8x4_t(v[0], v[1], v[2], v[3])) }
    }
    // Row r of a block meets tap r + 4 (j + 1) - i of sample i of the block j + 1 blocks
    // back: the taps backwards, from r on, with zeros for those past the last one.
    let z8 = vdupq_n_s16(0);
    let back = |a: &[i16; 8]| {
        let v = vrev64q_s16(ld8(a));
        vextq_s16::<4>(v, v)
    };
    let shifted = aq.each_ref().map(|a| {
        let (old, new) = (back(at(a, 9)), back(at(a, 1)));
        [
            [new, old],
            [vextq_s16::<7>(old, new), vextq_s16::<7>(z8, old)],
            [vextq_s16::<6>(old, new), vextq_s16::<6>(z8, old)],
            [vextq_s16::<5>(old, new), vextq_s16::<5>(z8, old)],
        ]
    });
    // by row and j, for two subframes each
    let taps: [[[int16x8_t; 2]; 4]; 4] = core::array::from_fn(|r| {
        core::array::from_fn(|j| {
            core::array::from_fn(|f| {
                let (u, v) = (vreinterpretq_s64_s16(shifted[2 * f][r][j / 2]), vreinterpretq_s64_s16(shifted[2 * f + 1][r][j / 2]));
                vreinterpretq_s16_s64(if j % 2 == 0 { vzip2q_s64(u, v) } else { vzip1q_s64(u, v) })
            })
        })
    });
    // taps 1 to 8 by row
    let mut near = [[0i16; 4]; 8];
    let v = aq.each_ref().map(|a| ld8(at(a, 1)));
    // SAFETY: `near` has 32 writable i16.
    unsafe { vst4q_s16(near.as_mut_ptr().cast(), int16x8x4_t(v[0], v[1], v[2], v[3])) }
    let near: [int16x4_t; 3] = core::array::from_fn(|i| ld4(&near[i]));
    let fir_taps = aq.each_ref().map(|a| fir_taps(a));

    let mut fir = Fir::new(at(speech, 0));
    let zero = vdup_n_s16(0);
    // the outputs by subframe, of block b in b % 4
    let mut past = [[z8; 2]; 4];
    let mut last = zero;
    let mut z = [[0i16; 4]; L_SUBFR];
    // $far: how many blocks there are to look back at
    macro_rules! block {
        ($f:ident, $b:literal, $far:literal, $x:expr) => {
            let n = 16 * $f + 4 * $b;
            // the input less what comes from the last blocks
            let start = |r: usize| {
                let mut s = [vdupq_n_s64(0); 2];
                for j in (0..$far).rev() {
                    let y = past[($b + 3 - j) % 4];
                    s = [k.sdot(s[0], y[0], taps[r][j][0]), k.sdot(s[1], y[1], taps[r][j][1])];
                }
                let x = $x(n + r);
                if $far > 0 {
                    in_order(vsubq_s32(x, low32(s[0], s[1])))
                } else {
                    x
                }
            };
            let less = |s, y, i: usize| in_order(vmlsl_s16(s, y, near[i - 1]));
            let mut out = |r: usize, s| {
                let y = vqrshrn_n_s32::<12>(s);
                last = vqrshrn_n_s32::<15>(vmlal_n_s16(vshll_n_s16::<14>(y), last, 22282));
                st4(&mut z[n + r], last);
                y
            };
            let (sx, sy): (&[i16; 16], &mut [i16; 16]) = (at(speech, M + 4 * n), at_mut(res.as_flattened_mut(), 4 * n));
            fir.eight(2 * $b, k, &fir_taps[$f], aq[$f][16], at(sx, 0), at_mut(sy, 0));
            let y0 = out(0, start(0));
            let y1 = out(1, less(start(1), y0, 1));
            fir.eight(2 * $b + 1, k, &fir_taps[$f], aq[$f][16], at(sx, 8), at_mut(sy, 8));
            let y2 = out(2, less(less(start(2), y0, 2), y1, 1));
            let y3 = out(3, less(less(less(start(3), y0, 3), y1, 2), y2, 1));
            let long = |v| vcombine_s16(v, zero);
            let (even, odd) = (vzip1q_s16(long(y0), long(y2)), vzip1q_s16(long(y1), long(y3)));
            past[$b] = [vzip1q_s16(even, odd), vzip2q_s16(even, odd)];
        };
    }
    let input = |n: usize| if n < M + 4 { vshll_n_s16::<14>(ld4(&x[n])) } else { vdupq_n_s32(0) };
    let f = 0;
    block!(f, 0, 0, input);
    block!(f, 1, 1, input);
    block!(f, 2, 2, input);
    block!(f, 3, 3, input);
    for f in 1..4 {
        block!(f, 0, 4, input);
        block!(f, 1, 4, input);
        block!(f, 2, 4, input);
        block!(f, 3, 4, input);
    }
    let [h0, h1, h2, h3] = h;
    for (n, z) in z.as_flattened().chunks_exact(32).enumerate() {
        let v = ld8x4(at(z, 0));
        st8(at_mut(h0, 8 * n), v.0);
        st8(at_mut(h1, 8 * n), v.1);
        st8(at_mut(h2, 8 * n), v.2);
        st8(at_mut(h3, 8 * n), v.3);
    }
    Some(ap)
}
