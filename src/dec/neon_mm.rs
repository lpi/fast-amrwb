//! FIR filters with the 8-bit matrix products of FEAT_I8MM, for CPUs that have
//! them (`Neon::i8mm`); each has a plain NEON version.
//!
//! One of them adds up 32 products, and there are four per cycle: for products of
//! 16 bits, which take four, that is four times as much as with `smlal`. A tap is
//! 256 * h + l with both signed, a sample 256 * h + l with l unsigned.

use super::kernels::*;
use super::ops::sat16;
use super::FRAME;
use crate::neon::*;
use crate::simd::Sve;
use crate::tables::{DEC_FIR_6K_7K, FIR_7K, INTER4_2};
use core::arch::aarch64::*;
use core::arch::asm;
use core::mem::MaybeUninit;

// Neither is `pure`, or it may run in front of the look at whether the CPU has it: see sve.rs.

/// s += products of the rows of `w` with those of `c`: w0 c0, w0 c1, w1 c0, w1 c1.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub fn smmla(mut s: int32x4_t, w: uint8x16_t, c: int8x16_t) -> int32x4_t {
    // SAFETY: FEAT_I8MM is enabled; registers only.
    unsafe { asm!("smmla {:v}.4s, {:v}.16b, {:v}.16b", inout(vreg) s, in(vreg) w, in(vreg) c, options(nomem, nostack, preserves_flags)) }
    s
}
/// The same with `w` unsigned.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn usmmla(mut s: int32x4_t, w: uint8x16_t, c: int8x16_t) -> int32x4_t {
    // SAFETY: FEAT_I8MM is enabled; registers only.
    unsafe { asm!("usmmla {:v}.4s, {:v}.16b, {:v}.16b", inout(vreg) s, in(vreg) w, in(vreg) c, options(nomem, nostack, preserves_flags)) }
    s
}

/// 32 taps by eights: the upper halves, then the lower ones.
pub type Taps = [[i8; 16]; 4];
/// Taps below 32640.
pub const fn taps<const N: usize>(c: &[i16; N]) -> Taps {
    let mut t = [[0; 16]; 4];
    let mut i = 0;
    while i < N {
        let h = (c[i] + 128) >> 8;
        assert!(h < 128);
        t[i / 8][i % 8] = h as i8;
        t[i / 8][i % 8 + 8] = (c[i] - (h << 8)) as i8;
        i += 1;
    }
    t
}

/// The octets for the outputs 2i and 2i + 1: from 2i on, and from 2i + 1 on.
static PAIRS: [[u8; 16]; 4] = {
    let mut t = [[0; 16]; 4];
    let mut i = 0;
    while i < 64 {
        t[i / 16][i % 16] = (2 * (i / 16) + i % 16 / 8 + i % 8) as u8;
        i += 1;
    }
    t
};

/// The samples of eight and the next eight for four pairs of outputs: upper octets,
/// lower octets.
type Windows = [[uint8x16_t; 4]; 2];
struct Fir {
    pairs: [uint8x16_t; 4],
    c: [int8x16_t; 4],
}
impl Fir {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new(t: &Taps) -> Self {
        // SAFETY: 16 readable octets each.
        unsafe { Self { pairs: PAIRS.each_ref().map(|p| vld1q_u8(p.as_ptr())), c: t.each_ref().map(|t| vld1q_s8(t.as_ptr())) } }
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn windows(&self, a: int16x8_t, b: int16x8_t) -> Windows {
        let (a, b) = (vreinterpretq_u8_s16(a), vreinterpretq_u8_s16(b));
        [vuzp2q_u8(a, b), vuzp1q_u8(a, b)].map(|x| self.pairs.map(|p| vqtbl1q_u8(x, p)))
    }
    /// Eight sums modulo 2^32. `w` is a ring, the oldest at `R`. `SMALL`: the samples are
    /// the lower octets, signed.
    #[inline]
    #[target_feature(enable = "neon,i8mm")]
    fn sums<const SMALL: bool, const R: usize>(&self, w: &[Windows; 4]) -> (int32x4_t, int32x4_t) {
        // of a pair, each output with the upper and with the lower halves of the taps
        let s: [int32x4_t; 4] = core::array::from_fn(|i| {
            let (mut h, mut l) = (vdupq_n_s32(0), vdupq_n_s32(0));
            for (g, &c) in self.c.iter().enumerate() {
                let w = &w[(R + g) % 4];
                if SMALL {
                    l = smmla(l, w[1][i], c);
                } else {
                    h = smmla(h, w[0][i], c);
                    l = usmmla(l, w[1][i], c);
                }
            }
            if SMALL {
                l
            } else {
                vaddq_s32(vshlq_n_s32::<8>(h), l)
            }
        });
        let four = |a, b| vaddq_s32(vshlq_n_s32::<8>(vuzp1q_s32(a, b)), vuzp2q_s32(a, b));
        (four(s[0], s[1]), four(s[2], s[3]))
    }
}

/// 32 taps: the sums of x[i + k] * t[k] for 8 * `blocks` outputs, `blocks` a multiple of
/// four. `x(b)` gives the samples 8b..8b + 8, `y(b)` takes as many sums, modulo 2^32.
/// Before y(b) all up to x(b + 4) are read. `SMALL`: no sample needs more than 8 bits.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn fir<const SMALL: bool, B>(
    blocks: usize,
    t: &Taps,
    buf: &mut B,
    x: impl Fn(&B, usize) -> int16x8_t,
    mut y: impl FnMut(&mut B, usize, (int32x4_t, int32x4_t)),
) {
    let f = Fir::new(t);
    let mut last = x(buf, 0);
    let mut w: [Windows; 4] = [[[vdupq_n_u8(0); 4]; 2]; 4];
    macro_rules! read {
        ($b:expr) => {
            let v = x(buf, $b + 1);
            w[$b % 4] = f.windows(last, v);
            last = v;
        };
    }
    read!(0);
    read!(1);
    read!(2);
    for b in (0..blocks).step_by(4) {
        macro_rules! block {
            ($($r:literal)*) => { $(
                read!(b + $r + 3);
                y(buf, b + $r, f.sums::<SMALL, $r>(&w));
            )* };
        }
        block!(0 1 2 3);
    }
}

/// `fir` over a line whose samples need no more than 8 bits, with rounding and a shift by
/// 15. Each window goes at once into the sums of the four blocks that it is for: 16 sums
/// are all there is to keep.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn small_fir(t: &Taps, x: &[i16; LINE], mut y: impl FnMut(usize, int16x8_t)) {
    let f = Fir::new(t);
    let x = |b: usize| vreinterpretq_u8_s16(ld8(at(x, 8 * b)));
    let mut last = x(0);
    // of a pair of outputs, each with the upper and with the lower halves of the taps
    let mut s = [[vdupq_n_s32(0); 4]; 4];
    macro_rules! read {
        ($b:expr, $r:expr) => {
            let v = x($b + 1);
            let w = vuzp1q_u8(last, v);
            last = v;
            s[$r % 4] = [vdupq_n_s32(0); 4];
            for i in 0..4 {
                let w = vqtbl1q_u8(w, f.pairs[i]);
                for (g, &c) in f.c.iter().enumerate() {
                    let s = &mut s[($r + 4 - g) % 4][i];
                    *s = smmla(*s, w, c);
                }
            }
        };
    }
    read!(0, 0);
    read!(1, 1);
    read!(2, 2);
    for b in (0..FRAME / 8).step_by(4) {
        macro_rules! block {
            ($($r:literal)*) => { $(
                read!(b + $r + 3, ($r + 3));
                let o = &s[$r];
                // (256 * h + l + 2^14) >> 15
                let four = |a, b| vsraq_n_s32::<8>(vuzp1q_s32(a, b), vuzp2q_s32(a, b));
                y(b + $r, vrshrn_high_n_s32::<7>(vrshrn_n_s32::<7>(four(o[0], o[1])), four(o[2], o[3])));
            )* };
        }
        block!(0 1 2 3);
    }
}

/// A filter of 31 taps, the middle one even: all of them, and the first half of it for
/// sums of two samples.
struct Symmetric {
    taps: Taps,
    half: [i16; 16],
}
const fn symmetric(c: &[i16; 31]) -> Symmetric {
    let mut half = [0; 16];
    let mut i = 0;
    while i < 15 {
        assert!(c[i] == c[30 - i]);
        half[i] = c[i];
        i += 1;
    }
    assert!(c[15] % 2 == 0);
    half[15] = c[15] / 2;
    Symmetric { taps: taps(c), half }
}
static BAND: Symmetric = {
    // the table leaves the last one out
    let mut c = [DEC_FIR_6K_7K[0]; 31];
    let mut i = 0;
    while i < 30 {
        c[i] = DEC_FIR_6K_7K[i];
        i += 1;
    }
    symmetric(&c)
};
static LOW: Symmetric = symmetric(&FIR_7K);
static QUARTERS: [Taps; 4] = [taps(&INTER4_2[0]), taps(&INTER4_2[1]), taps(&INTER4_2[2]), taps(&INTER4_2[3])];

/// Zero in the upper octets if x fits into 8 bits.
#[inline]
#[target_feature(enable = "neon")]
pub fn past8(x: int16x8_t) -> uint16x8_t {
    vreinterpretq_u16_s16(vaddq_s16(x, vdupq_n_s16(128)))
}
/// `line` with SVE's dot product of 16 bits: the two samples of a tap are added first.
/// 42 instead of 64 vector instructions for eight outputs.
#[inline]
#[target_feature(enable = "neon")]
fn folded(k: Sve, t: &[i16; 16], x: &[i16; LINE], mut y: impl FnMut(usize, int16x8_t)) {
    let f = [ld8(at(t, 0)), ld8(at(t, 8))];
    // x backwards
    let mut r = MaybeUninit::<[i16; LINE]>::uninit();
    let to = r.as_mut_ptr().cast::<i16>();
    for i in 0..LINE / 8 {
        let v = vrev64q_s16(ld8(at(x, LINE - 8 - 8 * i)));
        // SAFETY: inside of the array.
        unsafe { vst1q_s16(to.add(8 * i), vextq_s16::<4>(v, v)) };
    }
    // SAFETY: `LINE` is a multiple of eight: that was all of it.
    let r = unsafe { r.assume_init_ref() };
    // from `from` on, from the next one on, ...
    let rows = |x: &[i16; LINE], from: usize| -> [int16x8_t; 8] {
        let x: &[i16; 15] = at(x, from);
        core::array::from_fn(|i| ld8(at(x, i)))
    };
    // taps 0 to 7 meet the samples `a` and, 30 to 23 after them, `c`; taps 8 to 15 those
    // that are `a` in the next block and were `c` in the last one
    let c = |b: usize| rows(r, LINE - 31 - 7 + 8 - 8 * b);
    let (mut a0, mut c1) = (rows(x, 0), c(0));
    let half = vdupq_n_s32(0x4000);
    for b in 0..FRAME / 8 {
        let (a1, c0) = (rows(x, 8 * b + 8), c(b + 1));
        let one = |i: usize| {
            let s = k.sdot(vdupq_n_s64(0), vaddq_s16(a0[i], c0[7 - i]), f[0]);
            k.sdot(s, vaddq_s16(a1[i], c1[7 - i]), f[1])
        };
        let two = |i: usize| vreinterpretq_s32_s64(vpaddq_s64(one(i), one(i + 1)));
        let four = |i: usize| vaddq_s32(vuzp1q_s32(two(i), two(i + 2)), half);
        y(b, vshrn_high_n_s32::<15>(vshrn_n_s32::<15>(four(0)), four(4)));
        (a0, c1) = (a1, c0);
    }
}

/// A frame through one of the filters behind the high band, which have a gain of 2^15.
/// No sample needs more than 15 bits; `small`: than 8.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn line(sve: Option<Sve>, t: &Symmetric, small: bool, x: &[i16; LINE], mut y: impl FnMut(usize, int16x8_t)) {
    let from = |_: &(), b: usize| ld8(at(x, 8 * b));
    let to = |_: &mut (), b: usize, s: (int32x4_t, int32x4_t)| y(b, vrshrn_high_n_s32::<15>(vrshrn_n_s32::<15>(s.0), s.1));
    match sve {
        _ if small => small_fir(&t.taps, x, y),
        Some(k) => folded(k, &t.half, x, y),
        None => fir::<false, _>(FRAME / 8, &t.taps, &mut (), from, to),
    }
}

/// The first 30 samples of a line and what is behind its last one. Returns `past8` of them.
#[inline]
#[target_feature(enable = "neon")]
pub fn start(x: &mut MaybeUninit<[i16; LINE]>, mem: &[i16; 30]) -> uint16x8_t {
    let to = x.as_mut_ptr().cast::<i16>();
    let mut size = vdupq_n_u16(0);
    for i in [0, 8, 16, 22] {
        let v = ld8(at(mem, i));
        size = vorrq_u16(size, past8(v));
        // SAFETY: inside of the array.
        unsafe { vst1q_s16(to.add(i), v) };
    }
    // SAFETY: as above.
    unsafe { vst1_s16(to.add(LINE - 4), vdup_n_s16(0)) };
    size
}

/// `Kernels::high_add`.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub fn high_add(sve: Option<Sve>, hf: &[[i16; L_SUBFR16K]; 4], mem: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
    let mut x = MaybeUninit::uninit();
    let mut size = start(&mut x, &mem.band);
    let to = x.as_mut_ptr().cast::<i16>();
    for (b, h) in hf.as_flattened().chunks_exact(8).enumerate() {
        let h = vshrq_n_s16::<2>(ld8(at(h, 0)));
        size = vorrq_u16(size, past8(h));
        // SAFETY: `b` is below FRAME / 8: inside of the array.
        unsafe { vst1q_s16(to.add(30 + 8 * b), h) };
    }
    // SAFETY: `start` has filled the first 30 and the last ones, the loop those between.
    high_add_line(sve, unsafe { x.assume_init_ref() }, size, mem, low_pass, out)
}
/// The same from the band pass's input on, with the last 30 of `mem.band` in front.
/// `size`: `past8` of all of it.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub fn high_add_line(sve: Option<Sve>, x: &[i16; LINE], size: uint16x8_t, mem: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
    let small = |s: uint16x8_t| vmaxvq_u16(s) < 256;
    let mut add = |b: usize, y: int16x8_t| {
        let out = at_mut(out, 8 * b);
        st8(out, vqaddq_s16(ld8(out), y));
    };
    mem.band.copy_from_slice(&x[FRAME..FRAME + 30]);
    if !low_pass {
        return line(sve, &BAND, small(size), x, add);
    }
    let mut z = MaybeUninit::uninit();
    let mut size8 = start(&mut z, &mem.low);
    let mut size15 = vdupq_n_u16(0);
    for i in [0, 8, 16, 22] {
        // unsigned: the magnitude of -32768 is 32768
        size15 = vmaxq_u16(size15, vreinterpretq_u16_s16(vabsq_s16(ld8(at(&mem.low, i)))));
    }
    let to = z.as_mut_ptr().cast::<i16>();
    line(sve, &BAND, small(size), x, |b, y| {
        assert!(b < FRAME / 8);
        size8 = vorrq_u16(size8, past8(y));
        size15 = vmaxq_u16(size15, vreinterpretq_u16_s16(vabsq_s16(y)));
        // SAFETY: inside of the array.
        unsafe { vst1q_s16(to.add(30 + 8 * b), y) };
    });
    // SAFETY: as for `x`: `line` gives each of its blocks once.
    let z: &[i16; LINE] = unsafe { z.assume_init_ref() };
    mem.low.copy_from_slice(&z[FRAME..FRAME + 30]);
    if vmaxvq_u16(size15) < 0x4000 {
        return line(sve, &LOW, small(size8), z, add);
    }
    // the C adds the outer two samples in 16 bits: here that can matter
    let mut y = [0; L_SUBFR16K];
    for i in 0..4 {
        super::neon_synth::low_pass_7k(&mut y, at(z, i * L_SUBFR16K));
        for (b, y) in y.chunks_exact(8).enumerate() {
            add(10 * i + b, ld8(at(y, 0)));
        }
    }
}
/// A frame with 30 samples in front, and up to a multiple of eight.
pub const LINE: usize = 30 + FRAME + 2;
const _: () = assert!(LINE % 8 == 0);

/// `Kernels::pred_lt4`: the source is 40 samples or more in front.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub fn pred_lt4(exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
    fir::<false, _>(
        L_SUBFR / 8,
        &QUARTERS[phase & 3],
        exc,
        |exc, b| ld8(at(exc, src + 8 * b)),
        |exc, b, s| {
            st8(at_mut(exc, EXC_PAST + 8 * b), vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(s.0), s.1));
        },
    );
    let s = dot64(&exc[src + L_SUBFR..src + L_SUBFR + 32], &INTER4_2[phase & 3]) as i32;
    exc[EXC_PAST + L_SUBFR] = sat16(s.wrapping_add(0x2000) >> 14);
}
