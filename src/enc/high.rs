//! Kernels of the high-band gain of 23.85. Every default method is the scalar
//! reference; `Neon` overrides them with the same results
//! (lab/src/bin/fuzz_kernels.rs).

use super::filter::{deemph_32, last16, HighPass};
use super::lpc::weight_a;
use super::ops::{l_mult, mult};
use crate::dec::kernels::{Kernels as Common, L_SUBFR, L_SUBFR16K, M};
use crate::simd::Scalar;

/// Memory of the filters from the excitation to the synthesis without its
/// lowest 400 Hz.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Low {
    /// The last outputs of 1/A(z): the upper 16 bits, the 12 below.
    pub syn_hi: [i16; M],
    pub syn_lo: [i16; M],
    pub deemph: i16,
    pub hp50: HighPass,
    pub hp400: HighPass,
}
impl Low {
    pub const INIT: Self = Self { syn_hi: [0; M], syn_lo: [0; M], deemph: 0, hp50: HighPass::INIT, hp400: HighPass::INIT };
}

/// 0.6
const GAMMA_HF: i16 = 19661;
/// 0.6^1 ..= 0.6^16 as `weight_a` makes them.
pub static HF_POWERS: [i16; M] = {
    let mut t = [GAMMA_HF; M];
    let mut i = 1;
    while i < M {
        t[i] = ((2 * t[i - 1] as i32 * GAMMA_HF as i32 + 0x8000) >> 16) as i16;
        i += 1;
    }
    t
};

/// The input of `low_band_enc`: `x` times a[0] / 2^q.
#[inline(always)]
pub fn low_input(a: &[i16; M + 1], x: &[i16; L_SUBFR], q: i16) -> [i32; L_SUBFR] {
    let a0 = a[0] >> q;
    x.map(|v| l_mult(v, a0))
}

#[inline(always)]
pub fn low_band<K: Common>(k: K, a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut Low) -> [i16; L_SUBFR] {
    let (mut hi, mut lo) = ([0i16; M + L_SUBFR], [0i16; M + L_SUBFR]);
    hi[..M].copy_from_slice(&m.syn_hi);
    lo[..M].copy_from_slice(&m.syn_lo);
    k.syn_filt_32(a, e, &mut hi, &mut lo);
    m.syn_hi = last16(&hi);
    m.syn_lo = last16(&lo);
    let mut y = [0i16; L_SUBFR];
    deemph_32(&hi[M..], &lo[M..], &mut y, &mut m.deemph);
    m.hp50.hp50(&mut y);
    m.hp400.hp400(&mut y);
    y
}

pub trait HighBand: Common {
    /// 1/A(z) in double precision, de-emphasis, 50 Hz and 400 Hz high pass.
    #[inline(always)]
    fn low_band_enc(self, a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut Low) -> [i16; L_SUBFR] {
        low_band(self, a, e, m)
    }
    /// The noise times its gain, and A(z / 0.6) from A(z).
    #[inline(always)]
    fn colour(self, hf: &mut [i16; L_SUBFR16K], g: i16, a: &[i16; M + 1]) -> [i16; M + 1] {
        for v in hf {
            *v = mult(*v, g);
        }
        weight_a(a, GAMMA_HF)
    }
    /// The memory after `low_band_enc` for four subframes with `low_input`.
    #[inline(always)]
    fn low_band_frame(self, a: &[[i16; M + 1]; 4], x: &[[i16; L_SUBFR]; 4], q: i16, m: &mut Low) {
        for (a, x) in a.iter().zip(x) {
            self.low_band_enc(a, &low_input(a, x, q), m);
        }
    }
}

impl HighBand for Scalar {}
