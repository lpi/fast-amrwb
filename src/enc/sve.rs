//! The encoder's sums of products with SVE's dot product (../sve.rs). Same results
//! as the NEON kernels they stand in for, and the same limits: a kernel that returns
//! `false` has seen a signal too loud for it.

use super::filter::deemph2_quiet;
use super::kernels::*;
use super::neon::{l1, peak, QUIET_FIR};
use crate::neon::*;
use crate::simd::Sve;
use crate::sve::*;
use crate::tables::ENC_FIR_6K_7K;
use core::arch::aarch64::*;

/// A(z), eight samples at a time. Its histories turn
/// with the number of the call, `C`: unrolled four times, nothing moves.
pub(super) struct Fir {
    w: Windows,
    /// The windows of the last calls, by C % 4: the samples from 2i + 1 on.
    t: [[int16x8_t; 4]; 4],
    /// The samples of the last calls.
    x: [int16x8_t; 4],
}
impl Fir {
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn new(x: &[i16; M]) -> Self {
        let w = Windows::new();
        let z = vdupq_n_s16(0);
        let (old, last) = (ld8(at(x, 0)), ld8(at(x, 8)));
        Fir { w, t: [[z; 4], [z; 4], w.late(z, old), w.late(old, last)], x: [z, z, old, last] }
    }
    /// `taps`: 3, 2, 1, 0, 7, 6, 5, 4 and the same from 8 on.
    #[inline(always)]
    pub(super) fn eight(&mut self, c: usize, k: Sve, taps: &[int16x8_t; 2], a16: i16, x: &[i16; 8], y: &mut [i16; 8]) {
        // SAFETY: an `Sve` exists only on a CPU with SVE, which implies NEON.
        unsafe {
            let (c, c1, c2, [a0, a8]) = (c % 4, (c + 3) % 4, (c + 2) % 4, *taps);
            let (v, old) = (ld8(x), self.x[c2]);
            self.t[c] = self.w.late(self.x[c1], v);
            self.x[c] = v;
            let t = |i: usize| {
                if i < 2 {
                    self.t[c2][i + 2]
                } else if i < 6 {
                    self.t[c1][i - 2]
                } else {
                    self.t[c][i - 6]
                }
            };
            let s = |i: usize| {
                let s = k.sdot_half::<1>(vdupq_n_s64(0), t(i), a8);
                let s = k.sdot_half::<0>(s, t(i + 2), a8);
                let s = k.sdot_half::<1>(s, t(i + 4), a0);
                k.sdot_half::<0>(s, t(i + 6), a0)
            };
            let lo = vmlal_n_s16(low32(s(0), s(1)), vget_low_s16(old), a16);
            let hi = vmlal_high_n_s16(low32(s(2), s(3)), old, a16);
            st8(y, vqrshrn_high_n_s32::<11>(vqrshrn_n_s32::<11>(lo), hi));
        }
    }
}

/// Taps 3, 2, 1, 0, 7, 6, 5, 4 and the same from 8 on.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn fir_taps(a: &[i16; M + 1]) -> [int16x8_t; 2] {
    [vrev64q_s16(ld8(at(a, 0))), vrev64q_s16(ld8(at(a, 8)))]
}

/// `residu` with `then` for each eight samples as they are done. No limits looked at:
/// the sizes of the products together have to stay below `QUIET_FIR`.
#[inline]
#[target_feature(enable = "neon")]
fn residual(k: Sve, a: &[i16; M + 1], x: &[i16], y: &mut [i16], mut then: impl FnMut(&mut [i16; 8])) {
    let taps = fir_taps(a);
    let mut fir = Fir::new(at(x, 0));
    for (y, x) in y.chunks_exact_mut(32).zip(x[M..].chunks_exact(32)) {
        macro_rules! four {
            ($($c:literal)*) => { $(
                fir.eight($c, k, &taps, a[16], at(x, 8 * $c), at_mut(y, 8 * $c));
                then(at_mut(y, 8 * $c));
            )* };
        }
        four!(0 1 2 3);
    }
}
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn residu_then(k: Sve, a: &[i16; M + 1], x: &[i16], y: &mut [i16], then: impl FnMut(&mut [i16; 8])) -> bool {
    if y.len() % 32 != 0 || (l1(&a[..16]) + a[16].unsigned_abs() as i64) * peak(x) >= QUIET_FIR {
        return false;
    }
    residual(k, a, x, y, then);
    true
}
/// As `neon::weigh`.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn weigh(k: Sve, a: &[i16; M + 1], x: &[i16; M + L_SUBFR], y: &mut Block, mem: &mut i16) -> bool {
    let (mut m, mut large) = (*mem as i32, 0);
    if !residu_then(k, a, x, y, |y| deemph2_quiet(y, &mut m, &mut large)) || large >> 16 != 0 {
        return false;
    }
    *mem = m as i16;
    true
}

/// Octets `up` and up of a vector, and those two further on.
const fn octets(up: usize) -> [u8; 16] {
    let mut t = [0; 16];
    let mut n = 0;
    while n < 16 {
        t[n] = (up + n % 8 + n / 8 * 2) as u8;
        n += 1;
    }
    t
}
/// The taps of the band pass, for an output and for the next one, in blocks of eight:
/// 256 * the first four plus the last four.
static BAND: [[i8; 16]; 8] = {
    let mut t = [[0; 16]; 8];
    let mut i = 0;
    while i < 31 {
        let c = ENC_FIR_6K_7K[i] as i32;
        let l = c as i8;
        let h = (c - l as i32) >> 8;
        assert!(h == h as i8 as i32);
        // tap i of the first output, and of the second, which starts one sample later
        t[i / 8][i % 8] = h as i8;
        t[4 + i / 8][i % 8] = l;
        t[(i + 1) / 8][8 + (i + 1) % 8] = h as i8;
        t[4 + (i + 1) / 8][8 + (i + 1) % 8] = l;
        i += 1;
    }
    t
};

/// The tables of `band_block`, each loaded right where it is used.
#[repr(C)]
struct Tables {
    /// From the octets of 16 samples, the windows of the first four outputs and of the
    /// second four.
    first: [u8; 16],
    second: [u8; 16],
    /// * 256 in 32 bits: a table lookup costs half a shift.
    up: [u8; 16],
    shift: [i16; 8],
}

/// Eight outputs. The windows of the newest eight samples replace the oldest, $h3 to
/// $m3; $p and $n are the last eight samples and the new ones. v30 are the outputs, v31
/// is the energy: Rust has no name for an operand as an SVE register.
macro_rules! band_block {
    ($x:literal, $p:literal $n:literal, $h0:literal $h1:literal $h2:literal $h3:literal, $g0:literal $g1:literal $g2:literal $g3:literal,
     $l0:literal $l1:literal $l2:literal $l3:literal, $m0:literal $m1:literal $m2:literal $m3:literal) => {
        concat!(
            "ldr {", $n, ":q}, [{x}, #", $x, "]\n",
            "sshr {", $n, ":v}.8h, {", $n, ":v}.8h, #2\n",
            "ldr {a:q}, [{k}]\n",
            "ldr {b:q}, [{k}, #16]\n",
            "uzp2 {d:v}.16b, {", $p, ":v}.16b, {", $n, ":v}.16b\n",
            "uzp1 {t:v}.16b, {", $p, ":v}.16b, {", $n, ":v}.16b\n",
            "tbl {", $h3, ":v}.16b, {{{d:v}.16b}}, {a:v}.16b\n",
            "tbl {", $g3, ":v}.16b, {{{d:v}.16b}}, {b:v}.16b\n",
            "tbl {", $l3, ":v}.16b, {{{t:v}.16b}}, {a:v}.16b\n",
            "tbl {", $m3, ":v}.16b, {{{t:v}.16b}}, {b:v}.16b\n",
            band_block!(@ $h0 $h1 $h2 $h3, $l0 $l1 $l2 $l3),
            // `rshrn` by 15 at half its cost
            "raddhn v30.4h, {a:v}.4s, {a:v}.4s\n",
            band_block!(@ $g0 $g1 $g2 $g3, $m0 $m1 $m2 $m3),
            "raddhn2 v30.8h, {a:v}.4s, {a:v}.4s\n",
            "ldr {t:q}, [{k}, #48]\n",
            "srshl v30.8h, v30.8h, {t:v}.8h\n",
            "sdot z31.d, z30.h, z30.h\n",
        )
    };
    // four outputs: a * 2^16 + b * 2^8 + d
    (@ $h0:literal $h1:literal $h2:literal $h3:literal, $l0:literal $l1:literal $l2:literal $l3:literal) => {
        concat!(
            "movi {a:v}.2d, #0\n", "movi {b:v}.2d, #0\n", "movi {d:v}.2d, #0\n",
            band_block!(@ $h0 $l0 "c0" "c4"), band_block!(@ $h1 $l1 "c1" "c5"),
            band_block!(@ $h2 $l2 "c2" "c6"), band_block!(@ $h3 $l3 "c3" "c7"),
            "ldr {t:q}, [{k}, #32]\n",
            "tbl {a:v}.16b, {{{a:v}.16b}}, {t:v}.16b\n",
            "add {a:v}.4s, {a:v}.4s, {b:v}.4s\n",
            "tbl {a:v}.16b, {{{a:v}.16b}}, {t:v}.16b\n",
            "add {a:v}.4s, {a:v}.4s, {d:v}.4s\n",
        )
    };
    (@ $h:literal $l:literal $ch:literal $cl:literal) => {
        concat!(
            "smmla {a:v}.4s, {", $h, ":v}.16b, {", $ch, ":v}.16b\n",
            "smmla {b:v}.4s, {", $h, ":v}.16b, {", $cl, ":v}.16b\n",
            "usmmla {b:v}.4s, {", $l, ":v}.16b, {", $ch, ":v}.16b\n",
            "usmmla {d:v}.4s, {", $l, ":v}.16b, {", $cl, ":v}.16b\n",
        )
    };
}

/// `band_energy` with matrix products of octets, 32 products in one instruction of the
/// cheapest kind. A sample is 256 * h + l with l from 0 on, a tap the same with a signed
/// l. The lanes of a product are four outputs in a row: two windows of eight samples, two
/// apart, by the taps for an output and those for the next. All sums are modulo 2^32, as
/// those of the C.
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
pub(super) fn band_energy(_: Sve, x: &[i16; L_SUBFR16K], mem: &mut [i16; 30], half: bool) -> i64 {
    let t =
        Tables { first: octets(2), second: octets(6), up: [255, 0, 1, 2, 255, 4, 5, 6, 255, 8, 9, 10, 255, 12, 13, 14], shift: [-(half as i16); 8] };
    // SAFETY: 16 readable octets each.
    let c = BAND.each_ref().map(|c| unsafe { vld1q_s8(c.as_ptr()) });
    // SAFETY: as above.
    let (first, second) = unsafe { (vld1q_u8(t.first.as_ptr()), vld1q_u8(t.second.as_ptr())) };
    // the windows of the past, from the samples 0, 8 and 16 of `mem` on
    let cut = |u: int16x8_t, v: int16x8_t| {
        let (u, v) = (vreinterpretq_s8_s16(u), vreinterpretq_s8_s16(v));
        let (h, l) = (vuzp2q_s8(u, v), vuzp1q_s8(u, v));
        [vqtbl1q_s8(h, first), vqtbl1q_s8(h, second), vqtbl1q_s8(l, first), vqtbl1q_s8(l, second)]
    };
    let (p, q, r) = (ld8(at(mem, 6)), ld8(at(mem, 14)), ld8(at(mem, 22)));
    // two samples before the first one, which no window reaches
    let o = vextq_s16::<6>(p, ld8(at(mem, 0)));
    let ([h0, g0, l0, m0], [h1, g1, l1, m1], [h2, g2, l2, m2]) = (cut(o, p), cut(p, q), cut(q, r));
    let mut e = vdupq_n_s64(0);
    // SAFETY: reads the 160 octets of `x` and the 64 of `t`. A `Sve` exists only on a CPU
    // with SVE, and this function wants FEAT_I8MM.
    unsafe {
        core::arch::asm!(
            ".arch_extension i8mm",
            ".arch_extension sve",
            band_block!("0", "p" "n", "h0" "h1" "h2" "h3", "g0" "g1" "g2" "g3", "l0" "l1" "l2" "l3", "m0" "m1" "m2" "m3"),
            band_block!("16", "n" "p", "h1" "h2" "h3" "h0", "g1" "g2" "g3" "g0", "l1" "l2" "l3" "l0", "m1" "m2" "m3" "m0"),
            band_block!("32", "p" "n", "h2" "h3" "h0" "h1", "g2" "g3" "g0" "g1", "l2" "l3" "l0" "l1", "m2" "m3" "m0" "m1"),
            band_block!("48", "n" "p", "h3" "h0" "h1" "h2", "g3" "g0" "g1" "g2", "l3" "l0" "l1" "l2", "m3" "m0" "m1" "m2"),
            band_block!("64", "p" "n", "h0" "h1" "h2" "h3", "g0" "g1" "g2" "g3", "l0" "l1" "l2" "l3", "m0" "m1" "m2" "m3"),
            band_block!("80", "n" "p", "h1" "h2" "h3" "h0", "g1" "g2" "g3" "g0", "l1" "l2" "l3" "l0", "m1" "m2" "m3" "m0"),
            band_block!("96", "p" "n", "h2" "h3" "h0" "h1", "g2" "g3" "g0" "g1", "l2" "l3" "l0" "l1", "m2" "m3" "m0" "m1"),
            band_block!("112", "n" "p", "h3" "h0" "h1" "h2", "g3" "g0" "g1" "g2", "l3" "l0" "l1" "l2", "m3" "m0" "m1" "m2"),
            band_block!("128", "p" "n", "h0" "h1" "h2" "h3", "g0" "g1" "g2" "g3", "l0" "l1" "l2" "l3", "m0" "m1" "m2" "m3"),
            band_block!("144", "n" "p", "h1" "h2" "h3" "h0", "g1" "g2" "g3" "g0", "l1" "l2" "l3" "l0", "m1" "m2" "m3" "m0"),
            x = in(reg) x.as_ptr(), k = in(reg) &t,
            h0 = inout(vreg) h0 => _, h1 = inout(vreg) h1 => _, h2 = inout(vreg) h2 => _, h3 = out(vreg) _,
            g0 = inout(vreg) g0 => _, g1 = inout(vreg) g1 => _, g2 = inout(vreg) g2 => _, g3 = out(vreg) _,
            l0 = inout(vreg) l0 => _, l1 = inout(vreg) l1 => _, l2 = inout(vreg) l2 => _, l3 = out(vreg) _,
            m0 = inout(vreg) m0 => _, m1 = inout(vreg) m1 => _, m2 = inout(vreg) m2 => _, m3 = out(vreg) _,
            c0 = in(vreg) c[0], c1 = in(vreg) c[1], c2 = in(vreg) c[2], c3 = in(vreg) c[3],
            c4 = in(vreg) c[4], c5 = in(vreg) c[5], c6 = in(vreg) c[6], c7 = in(vreg) c[7],
            p = inout(vreg) r => _, n = out(vreg) _, a = out(vreg) _, b = out(vreg) _, d = out(vreg) _, t = out(vreg) _, out("v30") _,
            inout("v31") e,
            options(readonly, nostack, preserves_flags)
        )
    }
    for i in [0, 8, 16, 22] {
        st8(at_mut(mem, i), vshrq_n_s16::<2>(ld8(at(x, 50 + i))));
    }
    vaddvq_s64(e)
}
