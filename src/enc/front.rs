//! Kernels of the encoder's front end: input filters, VAD, LP analysis and ISF
//! quantisation. Every default method is the scalar reference; `Neon`
//! overrides them with the same results (lab/src/bin/fuzz_kernels.rs).

use super::filter::HighPass;
use super::isf;
use super::kernels::Kernels;
use super::lpc::{self, Az4, L_WINDOW};
use super::ops::*;
use super::vad::{self, Bank, BANDS, FRAME_LEN};
use super::vq::{Padded, Part, Second};
use super::vq_first::First;
use crate::dec::kernels::{Kernels as Common, M};
use crate::simd::Scalar;
use crate::tables::FIR_DOWN1;

/// A codebook of `N` values per entry, `LEN` in all; the number of entries is
/// a multiple of eight and at most 256.
pub struct Book<const N: usize, const LEN: usize> {
    pub rows: &'static [i16; LEN],
    /// Eight entries at a time: their first values, then their second, ...
    pub cols: [i16; LEN],
    /// Largest magnitude.
    pub peak: i32,
}
impl<const N: usize, const LEN: usize> Book<N, LEN> {
    pub const fn new(rows: &'static [i16; LEN]) -> Self {
        assert!(LEN % (8 * N) == 0 && LEN <= 256 * N);
        let (mut cols, mut peak) = ([0; LEN], 0);
        let mut i = 0;
        while i < LEN {
            let (entry, k) = (i / N, i % N);
            cols[(entry / 8 * N + k) * 8 + entry % 8] = rows[i];
            let v = (rows[i] as i32).abs();
            if v > peak {
                peak = v;
            }
            i += 1;
        }
        Self { rows, cols, peak }
    }
}

/// A frame at 12.8 kHz and the samples behind it that the last filters give
/// for silence.
pub const L_NEW: usize = 256 + 12;
pub const PREEMPH_FAC: i32 = 22282;
pub const Q_MAX: i16 = 8;

/// Entries that the first stage of the ISF quantiser keeps.
pub const SURVIVORS: usize = 4;

pub trait Front: Common {
    /// `Decim_12k8` and `HP50_12k8`: a frame down to 12.8 kHz, without what is
    /// below 50 Hz. The memories stay at the frame's end. `pcm` has its two low
    /// bits clear.
    #[inline(always)]
    fn input(self, pcm: &[i16; 320], mem: &mut [i16; 30], hp: &mut HighPass) -> [i16; L_NEW] {
        let mut x = [0i16; 30 + 320 + 15];
        x[..30].copy_from_slice(mem);
        x[30..350].copy_from_slice(pcm);
        mem.copy_from_slice(&x[320..350]);
        let mut y = [0i16; L_NEW];
        decim(&x, &mut y);
        hp.hp50(&mut y[..256]);
        { *hp }.hp50(&mut y[256..]);
        y
    }
    /// Nearest entry by squared distance, the first one on a tie: index and
    /// distance.
    #[inline(always)]
    fn nearest<const N: usize, const LEN: usize>(self, x: &[i16; N], book: &'static Book<N, LEN>) -> (usize, i32) {
        nearest(x, book.rows)
    }
    /// `VQ_stage1`: the four nearest entries, in any order.
    #[inline(always)]
    fn survivors<const N: usize>(self, x: &Padded, book: &First<N>) -> [i16; SURVIVORS] {
        book.nearest4(x)
    }
    /// The same for the two halves of a set of ISFs.
    #[inline(always)]
    fn survivors2(self, x: &[Padded; 2], a: &First<9>, b: &First<7>) -> [[i16; SURVIVORS]; 2] {
        [self.survivors(&x[0], a), self.survivors(&x[1], b)]
    }
    /// The second stage behind it: the entry kept and the indices that go with it. On a tie
    /// between entries kept, the one nearer to x, then the one with the smaller index.
    #[inline(always)]
    fn second<const N: usize, A: Part, B: Part, C: Part>(self, s: &Second<N, A, B, C>, x: &Padded, kept: &[i16; SURVIVORS]) -> [i16; 4] {
        s.best(x, kept)
    }
    /// The filter bank of the voice activity detector: the level per band.
    #[inline(always)]
    fn filter_bank(self, x: &[i16; 256], bank: &mut Bank) -> [i16; BANDS] {
        bank.run(x)
    }
    /// The sums of `autocorr`.
    #[inline(always)]
    fn lag_sums(self, x: &[i16; L_WINDOW]) -> [i32; M + 1] {
        lpc::lag_sums(x)
    }
    /// `Isp_isf`
    #[inline(always)]
    fn isp_isf(self, isp: &[i16; M]) -> [i16; M] {
        lpc::isp_isf(isp)
    }
    /// `Isf_isp`
    #[inline(always)]
    fn isf_isp(self, isf: &[i16; M]) -> [i16; M] {
        lpc::isf_isp(isf)
    }
    /// The ISFs of the indices, and their residual for the next frame.
    #[inline(always)]
    fn dequant_46b(self, ind: &[i16; 7], isf: &mut [i16; M], past: &mut [i16; M]) {
        isf::dequant_46b(ind, isf, past)
    }
    #[inline(always)]
    fn dequant_36b(self, ind: &[i16; 5], isf: &mut [i16; M], past: &mut [i16; M]) {
        isf::dequant_36b(ind, isf, past)
    }
    /// The loops of the voice activity detection over its bands.
    #[inline(always)]
    fn snr(self, noise: &[i16; BANDS], level: &[i16; BANDS]) -> i32 {
        vad::snr(noise, level)
    }
    #[inline(always)]
    fn change(self, level: &[i16; BANDS], ave: &[i16; BANDS]) -> i16 {
        vad::change(level, ave)
    }
    #[inline(always)]
    fn approach(self, ave: &mut [i16; BANDS], level: &[i16; BANDS], alpha: i16) {
        vad::approach(ave, level, alpha)
    }
    #[inline(always)]
    fn follow(self, noise: &mut [i16; BANDS], old: &[i16; BANDS], up: i16, down: i16, step: i16) {
        vad::follow(noise, old, up, down, step)
    }
    /// `Lag_window` after the shift that normalises the sums.
    #[inline(always)]
    fn lag_window(self, sums: &[i32; M], norm: u32, r: &mut [(i16, i16); M]) {
        lpc::lag_window(sums, norm, r)
    }
    /// `Levinson`: A(z), or `None` if it is unstable.
    #[inline(always)]
    fn levinson(self, r: &[(i16, i16); M + 1]) -> Option<[i16; M + 1]> {
        lpc::levinson(r)
    }
    /// Both.
    #[inline(always)]
    fn bank_and_levinson(self, x: &[i16; 256], bank: &mut Bank, r: &[(i16, i16); M + 1]) -> ([i16; BANDS], Option<[i16; M + 1]>) {
        (self.filter_bank(x, bank), self.levinson(r))
    }
    /// `input` and `preemph_frame` of it; `prev` is the sample before the frame, then its last.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn input_preemph(
        self,
        pcm: &[i16; 320],
        mem: &mut [i16; 30],
        hp: &mut HighPass,
        prev: &mut i16,
        most: i16,
        y: &mut [i16; L_NEW],
        z: &mut [i16; FRAME_LEN],
    ) -> (i16, i16, i64)
    where
        Self: Kernels,
    {
        let x = self.input(pcm, mem, hp);
        let first = core::mem::replace(prev, x[FRAME_LEN - 1]);
        self.preemph_frame(&x, first, most, y, z)
    }
    /// The pre-emphasis of x, `prev` in front of it: y, times 2^q for the first of the two
    /// results, the most this frame allows, and the q taken, `most` or less. z: y / 2^(q - 1), and
    /// the third its energy.
    #[inline(always)]
    fn preemph_frame(self, x: &[i16; L_NEW], prev: i16, most: i16, y: &mut [i16; L_NEW], z: &mut [i16; FRAME_LEN]) -> (i16, i16, i64)
    where
        Self: Kernels,
    {
        let (shift, q) = preemph_frame(x, prev, most, y);
        crate::simd::copy(z, y.first_chunk().unwrap());
        self.scale(&mut z[..], 1 - q);
        (shift, q, self.energy(&z[..]))
    }
    /// `Az_isp`
    #[inline(always)]
    fn az_isp(self, a: &[i16; M + 1], old: &[i16; M]) -> [i16; M] {
        lpc::az_isp(a, old)
    }
    /// `Int_isp`: A(z) per subframe from the ISPs of two frames.
    #[inline(always)]
    fn int_isp(self, old: &[i16; M], new: &[i16; M]) -> Az4 {
        lpc::int_isp(old, new)
    }
}
impl Front for Scalar {}

#[inline(always)]
fn preemph_frame(x: &[i16; L_NEW], mut prev: i16, most: i16, y: &mut [i16; L_NEW]) -> (i16, i16) {
    let mut e = [crate::simd::zero() as i32; L_NEW];
    let mut max = 0;
    for (e, &x) in e.iter_mut().zip(x) {
        *e = ((x as i32) << 15) - prev as i32 * PREEMPH_FAC;
        max = max.max(e.abs());
        prev = x;
    }
    let shift = match hi(max) {
        0 => Q_MAX,
        m => (norm16(m) - 1).clamp(0, Q_MAX),
    };
    let q = shift.min(most);
    for (y, &e) in y.iter_mut().zip(&e) {
        *y = round(e << q);
    }
    (shift, q)
}

/// `Decim_12k8`: 16 -> 12.8 kHz, 30 samples of history in front of x.
fn decim(x: &[i16], y: &mut [i16]) {
    for (j, y) in y.iter_mut().enumerate() {
        let p = 5 * j;
        let l = x[p / 4 + 1..].iter().zip(&FIR_DOWN1[p % 4]).fold(0i32, |l, (&x, &c)| l.wrapping_add(x as i32 * c as i32));
        *y = round(shl32(l, 2));
    }
}

#[inline(always)]
pub fn nearest<const N: usize>(x: &[i16; N], rows: &[i16]) -> (usize, i32) {
    let mut best = (0, MAX_32);
    for (i, d) in rows.chunks_exact(N).enumerate() {
        let dist = distance(x, d);
        if dist < best.1 {
            best = (i, dist);
        }
    }
    best
}
#[inline(always)]
fn distance<const N: usize>(x: &[i16; N], d: &[i16]) -> i32 {
    x.iter().zip(d).fold(0i32, |l, (&x, &d)| {
        let t = x.wrapping_sub(d) as i32;
        l.wrapping_add((t * t).wrapping_shl(1))
    })
}

/// The nearest entries so far, nearest first, earlier ones first on a tie: each
/// the distance, moved up to be unsigned, and the index in the low eight bits.
pub struct Best([u64; SURVIVORS]);
impl Best {
    const LAST: u64 = 0xffff_ffff << 8;
    /// Every entry is nearer than these: a distance is even, never `MAX_32`.
    pub const NONE: Self = Self([Self::LAST, Self::LAST | 1, Self::LAST | 2, Self::LAST | 3]);
    #[inline(always)]
    fn key(dist: i32, i: usize) -> u64 {
        ((dist as u32 ^ 1 << 31) as u64) << 8 | i as u64
    }
    #[inline(always)]
    pub fn takes(&self, dist: i32, i: usize) -> bool {
        Self::key(dist, i) < self.0[SURVIVORS - 1]
    }
    #[inline(always)]
    pub fn insert(&mut self, dist: i32, i: usize) {
        let mut v = Self::key(dist, i);
        for b in &mut self.0 {
            (*b, v) = (v.min(*b), v.max(*b));
        }
    }
    #[inline(always)]
    pub fn index(self) -> [i16; SURVIVORS] {
        self.0.map(|v| v as i16 & 255)
    }
}
