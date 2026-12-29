//! Kernels that choose among the lags of the closed-loop pitch search. The
//! default methods are the scalar reference; `Neon` overrides them with the same
//! results (lab/src/bin/fuzz_kernels.rs).

use super::ops::*;
use crate::simd::Scalar;
use crate::tables::INTER4_1;

/// `Interpol_4` at x[at], in quarters.
#[inline(always)]
fn interpol_4(x: &[i16; 24], at: usize, frac: i32) -> i16 {
    let (at, frac) = if frac < 0 { (at - 1, frac + 4) } else { (at, frac) };
    let x = &x[at - 3..at + 5];
    let l = x.iter().zip(&INTER4_1[(3 - frac) as usize & 3]).fold(0i32, |l, (&x, &c)| l.wrapping_add(x as i32 * c as i32));
    round(shl32(l, 2))
}

/// The correlations of the 16 lags of a search, and those of the four lags before and behind it.
#[derive(Clone, Copy)]
pub struct Near {
    pub mid: [i16; 16],
    pub ends: [[i16; 4]; 2],
}
impl Near {
    /// In order.
    #[inline(always)]
    pub fn row(&self) -> [i16; 24] {
        let mut x = [0; 24];
        x[..4].copy_from_slice(&self.ends[0]);
        x[4..20].copy_from_slice(&self.mid);
        x[20..].copy_from_slice(&self.ends[1]);
        x
    }
}

pub trait Lags: Copy {
    /// Where the largest value is, the last one on a tie.
    #[inline(always)]
    fn last_max(self, x: &[i16; 16]) -> usize {
        (0..16).fold(0, |m, i| if x[i] >= x[m] { i } else { m })
    }
    /// The quarter around x.mid[at], out of `first` (-3, -2 or 0), `first + step`, ...
    /// up to 3, with the largest interpolated value; the first one on a tie.
    #[inline(always)]
    fn best_quarter(self, x: &Near, at: usize, first: i32, step: i32) -> i32 {
        let (x, at) = (&x.row(), at + 4);
        let (mut best, mut max) = (first, i32::MIN);
        for i in (first..=3).step_by(step as usize) {
            let v = interpol_4(x, at, i) as i32;
            if v > max {
                (best, max) = (i, v);
            }
        }
        best
    }
}
impl Lags for Scalar {}
