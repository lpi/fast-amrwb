//! The short recursive filters and the second decimator.
//!
//! The C keeps an output y as hi:lo and multiplies each half; with
//! Y = y >> 1 = hi * 2^15 + lo both products are one 64-bit multiply. Near full
//! scale the C saturates between the terms: then they are added one by one.

use super::kernels::{Kernels, L_SUBFR, L_SUBFR16K, M};
use super::ops::*;
use crate::simd::keep_branch;
use crate::tables::*;

pub(super) const TILT_FAC: i64 = 22282;

/// Is |y| at or past lim * 2^15?
#[inline(always)]
fn loud(y: i32, lim: i32) -> bool {
    y.wrapping_add(lim << 15) as u32 > (lim as u32) << 16
}
#[inline(always)]
fn any_above(x: &[i16], lim: i32) -> bool {
    x.iter().fold(0, |m, &v| m.max((v as i32).abs())) > lim
}
#[inline(always)]
fn sat16l(t: i64) -> i64 {
    if t != t as i16 as i64 {
        keep_branch();
        return if t < 0 { -32768 } else { 32767 };
    }
    t
}
#[inline(always)]
fn shl_sat(v: i32, n: u32) -> i32 {
    let r = v.wrapping_shl(n);
    if r >> n != v {
        keep_branch();
        return if v < 0 { i32::MIN } else { i32::MAX };
    }
    r
}
/// round(v << 1) to 16 bits.
#[inline(always)]
fn shl1_round(v: i32) -> i16 {
    sat16((v >> 15) + ((v >> 14) & 1))
}

/// Second-order high pass; Q50 and Q400 below are the two in use.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HighPass {
    pub y1: i32,
    pub y2: i32,
    pub x0: i16,
    pub x1: i16,
}
impl HighPass {
    pub const INIT: Self = Self { y1: 0, y2: 0, x0: 0, x1: 0 };
    /// Inputs up to these, and y below 2^15 times as much, do not saturate.
    pub const LIM50: i32 = 26000;
    pub const LIM400: i32 = 22000;

    /// Is the memory within the limit?
    #[inline(always)]
    pub fn quiet(&self, lim: i32) -> bool {
        !(any_above(&[self.x0, self.x1], lim) | loud(self.y1, lim) | loud(self.y2, lim))
    }

    #[inline(always)]
    fn run<const LIM: i32, const SHIFT: u32>(&mut self, x: &mut [i16], a: &[i16; 3], b: &[i16; 3], out: impl Fn(i32) -> i16) {
        let mut m = *self;
        let hot = any_above(x, LIM) || any_above(&[m.x0, m.x1], LIM);
        for v in x {
            let x2 = m.x1;
            m.x1 = m.x0;
            m.x0 = *v;
            let l = if hot | loud(m.y1, LIM) | loud(m.y2, LIM) {
                keep_branch();
                let l = (m.y1 & 0x7fff) * a[1] as i32 + (m.y2 & 0x7fff) * a[2] as i32 + 8192;
                let l = l_mac(l >> 14, (m.y1 >> 15) as i16, a[1]);
                let l = l_mac(l, (m.y2 >> 15) as i16, a[2]);
                l_mac(l_mac(l_mac(l, m.x0, b[0]), m.x1, b[1]), x2, b[2])
            } else {
                let l = (8192 + m.y1 as i64 * a[1] as i64 + m.y2 as i64 * a[2] as i64) >> 14;
                let f = m.x0 as i32 * b[0] as i32 + m.x1 as i32 * b[1] as i32 + x2 as i32 * b[2] as i32;
                (l as i32).wrapping_add(f.wrapping_mul(2))
            };
            let l = shl_sat(l, SHIFT);
            m.y2 = m.y1;
            m.y1 = l >> 1;
            *v = out(l);
        }
        *self = m;
    }
    /// `HP50_12k8`
    pub fn hp50(&mut self, x: &mut [i16]) {
        self.run::<{ Self::LIM50 }, 2>(x, &HP50_A, &HP50_B, shl1_round);
    }
    /// `HP400_12k8`; the rounding of the output wraps.
    pub fn hp400(&mut self, x: &mut [i16]) {
        self.run::<{ Self::LIM400 }, 1>(x, &HP400_A, &HP400_B, |l| hi(l.wrapping_add(0x8000)));
    }
}

/// `Hp_wsp`: third-order high pass of the weighted speech.
#[derive(Clone, Copy)]
pub struct HpWsp {
    pub(super) y: [i32; 3],
    pub(super) x: [i16; 3],
}
impl HpWsp {
    pub(super) const LIM: i32 = 14000;
    pub const INIT: Self = Self { y: [0; 3], x: [0; 3] };
    /// `scale_mem_Hp_wsp`
    pub fn scale(&mut self, exp: i16) {
        for y in &mut self.y {
            *y = shl32(y.wrapping_shl(1), exp) >> 1;
        }
        for x in &mut self.x {
            *x = round(shl32(deposit_h(*x), exp));
        }
    }
    pub fn run(&mut self, x: &[i16], out: &mut [i16]) {
        for (x, out) in x.chunks(L_SUBFR).zip(out.chunks_mut(L_SUBFR)) {
            if !self.run_quiet(x, out) {
                self.run_any(x, out);
            }
        }
    }
    /// If `run_quiet` can start from here.
    #[inline(always)]
    pub(super) fn is_quiet(&self) -> bool {
        !(any_above(&self.x, Self::LIM) || self.y.iter().any(|&y| loud(y, Self::LIM)))
    }
    /// The same for 64 samples, with one multiply-add and one shift from output
    /// to output: the sums for the next three outputs are kept, in halves of
    /// what `run_any` adds up. Every y but those of the state at the start is
    /// even, so only there a half can be lost, and it is below the last bit.
    /// `false`, with nothing changed but `out`, unless all inputs and outputs
    /// are below `LIM`; then no sum of `run_any` wraps or saturates.
    #[inline(always)]
    fn run_quiet(&mut self, x: &[i16], out: &mut [i16]) -> bool {
        let (a, b) = (HP_WSP_A.map(i64::from), HP_WSP_B.map(i32::from));
        let (Some(x), Some(out)) = (x.first_chunk::<L_SUBFR>(), out.first_chunk_mut::<L_SUBFR>()) else { return false };
        if any_above(x, Self::LIM) || !self.is_quiet() {
            return false;
        }
        // the input's part, for three samples more than there are
        let fir = |x0: i16, x1: i16, x2: i16, x3: i16| x0 as i32 * b[0] + x1 as i32 * b[1] + x2 as i32 * b[2] + x3 as i32 * b[3];
        let [p1, p2, p3] = self.x;
        let mut f = [0i32; L_SUBFR + 3];
        f[0] = fir(x[0], p1, p2, p3);
        f[1] = fir(x[1], x[0], p1, p2);
        f[2] = fir(x[2], x[1], x[0], p1);
        for (f, x) in f[3..].iter_mut().zip(x.windows(4)) {
            *f = fir(x[3], x[2], x[1], x[0]);
        }
        let own = |f: i32| 4096 + ((f as i64) << 14);
        let [y1, y2, y3] = self.y.map(i64::from);
        let mut s1 = own(f[0]) + ((y1 * a[1] + y2 * a[2] + y3 * a[3]) >> 1);
        let mut s2 = own(f[1]) + ((y1 * a[2] + y2 * a[3]) >> 1);
        let mut s3 = own(f[2]) + ((y1 * a[3]) >> 1);
        let (mut l1, mut l2, mut l3) = (0i32, 0i32, 0i32);
        let mut hot = false;
        for (o, &f) in out.iter_mut().zip(&f[3..]) {
            l3 = l2;
            l2 = l1;
            // the first one past LIM fits in 32 bits, and after it nothing here
            // is used
            l1 = (s1 >> 13) as i32;
            s1 = s2 + l1 as i64 * a[1];
            s2 = s3 + l1 as i64 * a[2];
            s3 = own(f) + l1 as i64 * a[3];
            // `loud` for y = 2 * l1
            hot |= l1.wrapping_add(Self::LIM << 14) as u32 > (Self::LIM as u32) << 15;
            *o = (l1.wrapping_add(4096) >> 13) as i16;
        }
        if hot {
            return false;
        }
        self.y = [l1, l2, l3].map(|l| l << 1);
        self.x = [x[L_SUBFR - 1], x[L_SUBFR - 2], x[L_SUBFR - 3]];
        true
    }
    #[inline(never)]
    pub(super) fn run_any(&mut self, x: &[i16], out: &mut [i16]) {
        const LIM: i32 = HpWsp::LIM;
        let (a, b) = (&HP_WSP_A, &HP_WSP_B);
        let [mut y1, mut y2, mut y3] = self.y;
        let [mut x0, mut x1, mut x2] = self.x;
        let hot = any_above(x, LIM) || any_above(&self.x, LIM);
        for (&v, o) in x.iter().zip(out) {
            let x3 = x2;
            x2 = x1;
            x1 = x0;
            x0 = v;
            let l = if hot | loud(y1, LIM) | loud(y2, LIM) | loud(y3, LIM) {
                keep_branch();
                let lo = |y: i32| (y & 0x7fff) as i16;
                let up = |y: i32| (y >> 15) as i16;
                let l = l_mac(l_mac(l_mac(16384, lo(y1), a[1]), lo(y2), a[2]), lo(y3), a[3]);
                let l = l_mac(l_mac(l_mac(l >> 15, up(y1), a[1]), up(y2), a[2]), up(y3), a[3]);
                l_mac(l_mac(l_mac(l_mac(l, x0, b[0]), x1, b[1]), x2, b[2]), x3, b[3])
            } else {
                let l = (8192 + y1 as i64 * a[1] as i64 + y2 as i64 * a[2] as i64 + y3 as i64 * a[3] as i64) >> 14;
                let f = x0 as i32 * b[0] as i32 + x1 as i32 * b[1] as i32 + x2 as i32 * b[2] as i32 + x3 as i32 * b[3] as i32;
                (l as i32).wrapping_add(f.wrapping_mul(2))
            };
            let l = shl_sat(l, 2);
            y3 = y2;
            y2 = y1;
            y1 = l >> 1;
            *o = shl1_round(l);
        }
        self.y = [y1, y2, y3];
        self.x = [x0, x1, x2];
    }
}

/// `v`, worked out before what follows: the compiler may not merge the sum into
/// the recursion, where each more step costs its latency per sample.
#[inline(always)]
fn ahead(v: i32) -> i32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let mut v = v;
        // SAFETY: an empty instruction sequence; hands `v` back as it is.
        #[allow(asm_sub_register)]
        unsafe {
            core::arch::asm!("/* {0} */", inout(reg) v, options(pure, nomem, nostack, preserves_flags))
        }
        return v;
    }
    #[allow(unreachable_code)]
    v
}
/// One step of `deemph2`; both terms together are below 2^31.
#[inline(always)]
fn deemph2_step(x: &mut i16, y: i32) -> i32 {
    let y = (ahead(((*x as i32) << 14) + 0x4000) + y * TILT_FAC as i32) >> 15;
    let y = if y != y as i16 as i32 {
        keep_branch();
        if y < 0 {
            -32768
        } else {
            32767
        }
    } else {
        y
    };
    *x = y as i16;
    y
}
/// `Deemph2`: y[i] = x[i] / 2 + 0.68 * y[i - 1]
pub fn deemph2(x: &mut [i16], mem: &mut i16) {
    let mut y = *mem as i32;
    for x in x {
        y = deemph2_step(x, y);
    }
    *mem = y as i16;
}
/// `deemph2` as long as nothing saturates: a clamp in every step costs a cycle per
/// sample. Outputs that do not fit 16 bits set bits 16 and up of `large`, and what
/// follows the first of them is wrong.
#[inline(always)]
pub fn deemph2_quiet(x: &mut [i16; 8], mem: &mut i32, large: &mut i32) {
    for x in x {
        *mem = ahead(((*x as i32) << 14) + 0x4000).wrapping_add(mem.wrapping_mul(TILT_FAC as i32)) >> 15;
        *x = *mem as i16;
        *large |= *mem + 32768;
    }
}

/// `Deemph_32` behind the double-precision synthesis.
pub fn deemph_32(h: &[i16], l: &[i16], y: &mut [i16; L_SUBFR], mem: &mut i16) {
    let mut y1 = *mem as i64;
    for ((y, &h), &l) in y.iter_mut().zip(h).zip(l) {
        let v = shl_sat(deposit_h(h).wrapping_add(l as i32 * 16), 3);
        y1 = sat16l((v as i64 + 0x4000 + y1 * TILT_FAC) >> 15);
        *y = y1 as i16;
    }
    *mem = y1 as i16;
}

/// `LP_Decim2`: low pass, every other sample; `wsp` keeps 128 of its 256.
pub fn lp_decim2(wsp: &mut [i16; 256], mem: &mut [i16; 3]) {
    let mut x = [0i16; 256 + 3];
    x[..3].copy_from_slice(mem);
    x[3..].copy_from_slice(wsp);
    mem.copy_from_slice(&x[256..]);
    for (o, x) in wsp.iter_mut().zip(x.windows(5).step_by(2)) {
        let l = x.iter().zip(&H_FIR).fold(0x4000i32, |l, (&x, &h)| l.wrapping_add(x as i32 * h as i32));
        *o = (l >> 15) as i16;
    }
}

/// `Filt_6k_7k`
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn band_pass<K: Kernels>(k: K, x: &mut [i16; L_SUBFR16K], mem: &mut [i16; 30]) {
    let mut b = [0i16; 30 + L_SUBFR16K];
    b[..30].copy_from_slice(mem);
    for (b, &x) in b[30..].iter_mut().zip(x.iter()) {
        *b = x >> 2;
    }
    k.band_pass_enc(x, &b);
    mem.copy_from_slice(&b[L_SUBFR16K..]);
}

/// The last 16 of a subframe: the memory of the next synthesis.
#[inline(always)]
pub fn last16(x: &[i16]) -> [i16; M] {
    *x.last_chunk().unwrap()
}
