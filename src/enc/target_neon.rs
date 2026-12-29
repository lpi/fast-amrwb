//! NEON versions of the kernels in target.rs.

use super::kernels::GAMMA_POWERS;
use super::synth_neon::first as in_order;
use super::target::*;
use crate::dec::kernels::{L_SUBFR, M};
use crate::neon::*;
use crate::simd::Neon;
use core::arch::aarch64::*;

impl Target for Neon {
    #[inline(always)]
    fn responses(self, a: &[[i16; M + 1]; 4], aq: &[[i16; M + 1]; 4], h: &mut [[i16; L_SUBFR]; 4]) -> [[i16; M + 1]; 4] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { responses(a, aq, h) }
    }
}

/// The four subframes in the four lanes.
type Row = [i16; 4];

/// Eight samples of each subframe, by sample.
#[inline]
#[target_feature(enable = "neon")]
fn st8x4(x: &mut [Row; 8], v: int16x8x4_t) {
    // SAFETY: `x` points to 32 writable i16.
    unsafe { vst4q_s16(x.as_mut_ptr().cast(), v) }
}

/// All four subframes at once: a recursion waits for its last output, and three
/// others fit in between. The sums wrap in 32 bits as those of the scalar version,
/// so any order gives the same.
#[inline(never)]
#[target_feature(enable = "neon")]
fn responses(a: &[[i16; M + 1]; 4], aq: &[[i16; M + 1]; 4], h: &mut [[i16; L_SUBFR]; 4]) -> [[i16; M + 1]; 4] {
    let mut ap = *a;
    // by row: taps 1..=16 of Aq, and A(z / 0.92)
    let (mut t, mut x) = ([[0i16; 4]; M], [[0i16; 4]; M + 4]);
    x[0] = a.each_ref().map(|a| a[0]);
    for (i, t) in t.chunks_exact_mut(8).enumerate() {
        let g = ld8(at(&GAMMA_POWERS, 8 * i));
        // the factor is positive: this saturates like the scalar product
        let v = a.each_ref().map(|a| vqrdmulhq_s16(ld8(at(a, 1 + 8 * i)), g));
        for (ap, v) in ap.iter_mut().zip(v) {
            st8(at_mut(ap, 1 + 8 * i), v);
        }
        st8x4(x[1 + 8 * i..][..8].first_chunk_mut().unwrap(), int16x8x4_t(v[0], v[1], v[2], v[3]));
        let v = aq.each_ref().map(|a| ld8(at(a, 1 + 8 * i)));
        st8x4(t.first_chunk_mut().unwrap(), int16x8x4_t(v[0], v[1], v[2], v[3]));
    }
    // taps 16 down to 1 for outputs in the order of time
    let t: [int16x4_t; M] = core::array::from_fn(|i| ld4(&t[M - 1 - i]));

    // y with four outputs of rest in front
    let (mut y, mut z) = ([[0i16; 4]; 4 + L_SUBFR], [[0i16; 4]; L_SUBFR]);
    let zero = vdup_n_s16(0);
    let (mut y1, mut y2, mut y3, mut y4, mut last) = (zero, zero, zero, zero, zero);
    // $far: how many of the taps 16 to 5 meet outputs that are not zero
    macro_rules! one {
        ($n:expr, $far:literal, $s:expr, $y1:ident $y2:ident $y3:ident $y4:ident) => {
            let n = $n;
            let mut s: int32x4_t = $s;
            if $far > 0 {
                let past: &[Row; $far] = y[n - $far..][..$far].first_chunk().unwrap();
                for (y, t) in past.iter().zip(&t[12 - $far..12]) {
                    s = in_order(vmlsl_s16(s, ld4(y), *t));
                }
            }
            for (y, t) in [$y4, $y3, $y2, $y1].iter().zip(&t[12..]) {
                s = in_order(vmlsl_s16(s, *y, *t));
            }
            // takes the place of the oldest
            $y4 = vqrshrn_n_s32::<12>(s);
            st4(&mut y[4 + n], $y4);
            last = vqrshrn_n_s32::<15>(vmlal_n_s16(vshll_n_s16::<14>($y4), last, 22282));
            st4(&mut z[n], last);
        };
    }
    macro_rules! four {
        ($n:expr, $far:literal, $s:expr) => {
            let (n, s) = ($n, $s);
            one!(n, $far, s(n), y1 y2 y3 y4);
            one!(n + 1, $far, s(n + 1), y4 y1 y2 y3);
            one!(n + 2, $far, s(n + 2), y3 y4 y1 y2);
            one!(n + 3, $far, s(n + 3), y2 y3 y4 y1);
        };
    }
    let input = |n: usize| vshll_n_s16::<14>(ld4(&x[n]));
    four!(0, 0, input);
    four!(4, 4, input);
    four!(8, 8, input);
    four!(12, 12, input);
    four!(16, 12, input);
    for n in (M + 4..L_SUBFR).step_by(4) {
        four!(n, 12, |_| vdupq_n_s32(0));
    }
    let [h0, h1, h2, h3] = h;
    for (n, z) in z.chunks_exact(8).enumerate() {
        let v = ld8x4(at(z.as_flattened(), 0));
        st8(at_mut(h0, 8 * n), v.0);
        st8(at_mut(h1, 8 * n), v.1);
        st8(at_mut(h2, 8 * n), v.2);
        st8(at_mut(h3, 8 * n), v.3);
    }
    ap
}
