//! Kernels of the target of a subframe. Every default method is the scalar
//! reference; `Neon` overrides them with the same results
//! (lab/src/bin/fuzz_kernels.rs).

use super::codebook::Codebook;
use super::filter::deemph2;
use super::lpc::weight_a;
use crate::dec::kernels::{L_SUBFR, M};
use crate::simd::Scalar;

/// 0.92 in Q15, the weighting of the error.
pub const GAMMA1: i16 = 30147;

pub trait Target: Codebook {
    /// Per subframe: A(z / 0.92), and in h the impulse response of A(z / 0.92) /
    /// Aq(z) behind the de-emphasis.
    #[inline(always)]
    fn responses(self, a: &[[i16; M + 1]; 4], aq: &[[i16; M + 1]; 4], h: &mut [[i16; L_SUBFR]; 4]) -> [[i16; M + 1]; 4] {
        let ap = a.each_ref().map(|a| weight_a(a, GAMMA1));
        for ((ap, aq), h) in ap.iter().zip(aq).zip(h) {
            *h = [0; L_SUBFR];
            h[..=M].copy_from_slice(ap);
            self.impulse(aq, h);
            deemph2(h, &mut 0);
        }
        ap
    }
}

impl Target for Scalar {}
