//! NEON versions of the front end's kernels. A kernel that returns `None` or
//! `false` has seen a signal too loud for it: the scalar one takes over.

use super::autocorr_mm::lag_sums_mm;
use super::filter::HighPass;
use super::front::*;
use super::grid_neon::az_isp;
use super::isf_neon;
use super::kernels::Kernels;
use super::levinson_neon::Rows;
use super::lpc::{Az4, L_WINDOW, NC};
use super::ops::norm32;
use super::preemph_neon::{preemph, Levels};
use super::vad::{Bank, BANDS, COEFF3, COEFF5_1, COEFF5_2, FRAME_LEN};
use super::vad_neon;
use super::vq::{Padded, Part, Second};
use super::vq_first::{First, Rough, BLOCKS};
use super::{input_mm, input_sve};
use crate::dec::kernels::M;
use crate::neon::*;
use crate::simd::{seal64, Neon, Scalar, Sve};
use crate::tables::{FIR_DOWN1, HP50_A, HP50_B, INTERPOL_FRAC, VOLAG_H, VOLAG_L, VO_WINDOW};
use core::arch::aarch64::*;

impl Front for Neon {
    #[inline(always)]
    fn input(self, pcm: &[i16; 320], mem: &mut [i16; 30], hp: &mut HighPass) -> [i16; L_NEW] {
        let mut out = [0; L_NEW];
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs), and `i8mm`
        // is true only on one with that.
        if !unsafe { input(self.sve(), self.i8mm(), pcm, mem, hp, &mut out, &mut Levels::new(0)) } {
            out = Scalar.input(pcm, mem, hp);
        }
        out
    }
    #[inline(always)]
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
        let mut x = [0; L_NEW];
        // SAFETY: as above.
        unsafe {
            let mut l = Levels::new(*prev);
            let known = input(self.sve(), self.i8mm(), pcm, mem, hp, &mut x, &mut l);
            if !known {
                x = Scalar.input(pcm, mem, hp);
            }
            let first = core::mem::replace(prev, x[FRAME_LEN - 1]);
            match preemph(self.sve(), &x, known.then_some(&l), first, most, y, z) {
                Some(r) => r,
                None => Scalar.preemph_frame(&x, first, most, y, z),
            }
        }
    }
    #[inline(always)]
    fn preemph_frame(self, x: &[i16; L_NEW], prev: i16, most: i16, y: &mut [i16; L_NEW], z: &mut [i16; FRAME_LEN]) -> (i16, i16, i64)
    where
        Self: Kernels,
    {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        match unsafe { preemph(self.sve(), x, None, prev, most, y, z) } {
            Some(r) => r,
            None => Scalar.preemph_frame(x, prev, most, y, z),
        }
    }
    #[inline(always)]
    fn nearest<const N: usize, const LEN: usize>(self, x: &[i16; N], book: &'static Book<N, LEN>) -> (usize, i32) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { nearest_neon(x, book) }.unwrap_or_else(|| Scalar.nearest(x, book))
    }
    #[inline(always)]
    fn survivors<const N: usize>(self, x: &Padded, book: &First<N>) -> [i16; SURVIVORS] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { book.nearest4_neon(self.sve(), x) }.unwrap_or_else(|| book.nearest4(x))
    }
    #[inline(always)]
    fn survivors2(self, x: &[Padded; 2], a: &First<9>, b: &First<7>) -> [[i16; SURVIVORS]; 2] {
        // what comes out of the first halves takes long: the second halves wait together
        let mut r = [const { Rough { dist: [[0; 8]; BLOCKS], least: [[0; 8]; 4] } }; 2];
        let (sve, [r0, r1]) = (self.sve(), &mut r);
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            let ok = [a.rough(sve, &x[0], r0), b.rough(sve, &x[1], r1)];
            [
                (if ok[0] { a.four(&x[0], r0) } else { None }).unwrap_or_else(|| a.nearest4(&x[0])),
                (if ok[1] { b.four(&x[1], r1) } else { None }).unwrap_or_else(|| b.nearest4(&x[1])),
            ]
        }
    }
    #[inline(always)]
    fn second<const N: usize, A: Part, B: Part, C: Part>(self, s: &Second<N, A, B, C>, x: &Padded, kept: &[i16; SURVIVORS]) -> [i16; 4] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { s.best_neon(self.sve(), x, kept) }.unwrap_or_else(|| s.best(x, kept))
    }
    #[inline(always)]
    fn filter_bank(self, x: &[i16; 256], bank: &mut Bank) -> [i16; BANDS] {
        self.bank_and_levinson(x, bank, &[(0, 0); M + 1]).0
    }
    #[inline(always)]
    fn lag_sums(self, x: &[i16; L_WINDOW]) -> [i32; M + 1] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        if self.i8mm() {
            // SAFETY: as above, and one with FEAT_I8MM.
            unsafe { lag_sums_mm(self.sve(), x) }
        } else {
            // SAFETY: as above.
            unsafe { lag_sums(x) }.unwrap_or_else(|| Scalar.lag_sums(x))
        }
    }
    #[inline(always)]
    fn isp_isf(self, isp: &[i16; M]) -> [i16; M] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, here and below.
        unsafe { isf_neon::isp_isf(isp) }.unwrap_or_else(|| Scalar.isp_isf(isp))
    }
    #[inline(always)]
    fn isf_isp(self, isf: &[i16; M]) -> [i16; M] {
        // SAFETY: as above.
        unsafe { isf_neon::isf_isp(isf) }
    }
    #[inline(always)]
    fn dequant_46b(self, ind: &[i16; 7], isf: &mut [i16; M], past: &mut [i16; M]) {
        // SAFETY: as above.
        unsafe { isf_neon::dequant_46b(ind, isf, past) }
    }
    #[inline(always)]
    fn dequant_36b(self, ind: &[i16; 5], isf: &mut [i16; M], past: &mut [i16; M]) {
        // SAFETY: as above.
        unsafe { isf_neon::dequant_36b(ind, isf, past) }
    }
    #[inline(always)]
    fn snr(self, noise: &[i16; BANDS], level: &[i16; BANDS]) -> i32 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, here and below.
        unsafe { vad_neon::snr(noise, level) }
    }
    #[inline(always)]
    fn change(self, level: &[i16; BANDS], ave: &[i16; BANDS]) -> i16 {
        // SAFETY: as above.
        unsafe { vad_neon::change(level, ave) }
    }
    #[inline(always)]
    fn approach(self, ave: &mut [i16; BANDS], level: &[i16; BANDS], alpha: i16) {
        // SAFETY: as above.
        unsafe { vad_neon::approach(ave, level, alpha) }
    }
    #[inline(always)]
    fn follow(self, noise: &mut [i16; BANDS], old: &[i16; BANDS], up: i16, down: i16, step: i16) {
        // SAFETY: as above.
        unsafe { vad_neon::follow(noise, old, up, down, step) }
    }
    #[inline(always)]
    fn lag_window(self, sums: &[i32; M], norm: u32, r: &mut [(i16, i16); M]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { lag_window(sums, norm, r) }
    }
    #[inline(always)]
    fn levinson(self, r: &[(i16, i16); M + 1]) -> Option<[i16; M + 1]> {
        self.bank_and_levinson(&[0; 256], &mut { Bank::INIT }, r).1
    }
    #[inline(always)]
    fn bank_and_levinson(self, x: &[i16; 256], bank: &mut Bank, r: &[(i16, i16); M + 1]) -> ([i16; BANDS], Option<[i16; M + 1]>) {
        let filter = |a: Option<Option<_>>| a.unwrap_or_else(|| Scalar.levinson(r));
        let (mut known, mut left) = (None, r);
        if self.sve().is_some() || self.i8mm() {
            let mut b = *bank;
            // SAFETY: a `Neon` value exists only on a CPU with NEON, and SVE and FEAT_I8MM
            // only on one with ARMv8.1, which has FEAT_RDM.
            let (levels, a, quiet) = unsafe { bank_and_levinson::<true>(x, &mut b, r) };
            if quiet {
                *bank = b;
                return (levels, filter(a));
            }
            keep_branch();
            // the bank once more, and next to nothing for a filter of zeros
            (known, left) = (Some(a), &[(0, 0); M + 1]);
        }
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        let (levels, a, _) = unsafe { bank_and_levinson::<false>(x, bank, left) };
        (levels, filter(known.unwrap_or(a)))
    }
    #[inline(always)]
    fn az_isp(self, a: &[i16; M + 1], old: &[i16; M]) -> [i16; M] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { az_isp(a) }.unwrap_or_else(|| Scalar.az_isp(a, old))
    }
    #[inline(always)]
    fn int_isp(self, old: &[i16; M], new: &[i16; M]) -> Az4 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { int_isp(old, new) }
    }
}

/// The first four of `x`.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn ld32x4(x: &[i32]) -> int32x4_t {
    let x: &[i32; 4] = x.first_chunk().unwrap();
    // SAFETY: `x` points to 4 readable i32.
    unsafe { vld1q_s32(x.as_ptr()) }
}

/// The lag window, h * 2^16 and l.
static LAGS: [[i32; M]; 2] = {
    let mut t = [[0; M]; 2];
    let mut i = 0;
    while i < M {
        t[0][i] = (VOLAG_H[i] as i32) << 16;
        t[1][i] = VOLAG_L[i] as i32;
        i += 1;
    }
    t
};
/// The scalar version with whole numbers for the sums: for x = h * 2^15 + l,
/// h * y + floor(l * y / 2^15) = floor(x * y / 2^15).
#[inline]
#[target_feature(enable = "neon")]
fn lag_window(sums: &[i32; M], norm: u32, r: &mut [(i16, i16); M]) {
    // one bit more goes out: h has 16
    let (up, high) = (vdupq_n_s32(norm as i32 + 1), vdupq_n_s32(-1 << 16));
    let half = vreinterpretq_s16_s32(vdupq_n_s32(-1 << 16));
    for (i, (r, sums)) in r.chunks_exact_mut(4).zip(sums.chunks_exact(4)).enumerate() {
        let x = vshlq_s32(ld32x4(sums), up);
        let p = vqdmulhq_s32(vshrq_n_s32::<1>(x), ld32x4(&LAGS[0][4 * i..]));
        let q = vqdmulhq_s32(vandq_s32(x, high), ld32x4(&LAGS[1][4 * i..]));
        let t = vshlq_n_s32::<1>(vaddq_s32(p, q));
        // as pairs in memory: the upper half first, and the lower over 2
        let t = vshlq_u16(vrev32q_u16(vreinterpretq_u16_s32(t)), half);
        let mut m = [0; 8];
        st8(&mut m, vreinterpretq_s16_u16(t));
        for (r, m) in r.iter_mut().zip(m.chunks_exact(2)) {
            *r = (m[0], m[1]);
        }
    }
}

/// Do all sums of squared differences to `book` stay below 2^30?
#[inline(always)]
fn near<const N: usize, const LEN: usize>(x: &[i16; N], book: &Book<N, LEN>) -> bool {
    let d = x.iter().fold(0, |m, &v| m.max((v as i32).abs())) as i64 + book.peak as i64;
    N as i64 * d * d < 1 << 30
}
/// Half the distances of x (one value per vector) to eight entries.
#[inline]
#[target_feature(enable = "neon")]
fn distance8<const N: usize>(q: &[int16x8_t; N], cols: &[i16]) -> (int32x4_t, int32x4_t) {
    let mut s = (vdupq_n_s32(0), vdupq_n_s32(0));
    for (&q, d) in q.iter().zip(cols.chunks_exact(8)) {
        let t = vsubq_s16(q, ld8(at(d, 0)));
        s.0 = vmlal_s16(s.0, vget_low_s16(t), vget_low_s16(t));
        s.1 = vmlal_high_s16(s.1, t, t);
    }
    s
}

#[inline]
#[target_feature(enable = "neon")]
fn nearest_neon<const N: usize, const LEN: usize>(x: &[i16; N], book: &Book<N, LEN>) -> Option<(usize, i32)> {
    if !near(x, book) {
        return None;
    }
    let q = x.map(|v| vdupq_n_s16(v));
    // per lane the smallest distance and the first block that has it
    let mut m = (vdupq_n_s32(i32::MAX), vdupq_n_s32(i32::MAX));
    let mut at_block = (vdupq_n_u32(0), vdupq_n_u32(0));
    let (mut block, eight) = (vdupq_n_u32(0), vdupq_n_u32(8));
    for cols in book.cols.chunks_exact(8 * N) {
        let d = distance8(&q, cols);
        at_block.0 = vbslq_u32(vcltq_s32(d.0, m.0), block, at_block.0);
        at_block.1 = vbslq_u32(vcltq_s32(d.1, m.1), block, at_block.1);
        m = (vminq_s32(d.0, m.0), vminq_s32(d.1, m.1));
        block = vaddq_u32(block, eight);
    }
    let min = vminvq_s32(vminq_s32(m.0, m.1));
    let v = vdupq_n_s32(min);
    let lane = vcombine_u32(vcreate_u32(1 << 32), vcreate_u32(3 << 32 | 2));
    let a = vornq_u32(vaddq_u32(at_block.0, lane), vceqq_s32(m.0, v));
    let b = vornq_u32(vaddq_u32(at_block.1, vaddq_u32(lane, vdupq_n_u32(4))), vceqq_s32(m.1, v));
    Some((vminvq_u32(vminq_u32(a, b)) as usize, 2 * min))
}

/// No instruction, but all before it that make `t`, `a` and `b` stay before all
/// after it that use them: the compiler would sort them.
#[inline]
#[target_feature(enable = "neon")]
fn in_turn(t: &mut int16x4_t, a: &mut int16x4_t, b: &mut int16x8_t) {
    // SAFETY: no instruction.
    unsafe {
        core::arch::asm!(
            "/* {0:v} {1:v} {2:v} */",
            inlateout(vreg) * t,
            inlateout(vreg) * a,
            inlateout(vreg) * b,
            options(pure, nomem, nostack, preserves_flags)
        )
    }
}
/// Lanes of |x| += those of v, at half the width.
#[inline]
#[target_feature(enable = "neon")]
fn abs_low(s: uint32x4_t, v: int16x8_t) -> uint32x4_t {
    vaddw_u16(s, vget_low_u16(vreinterpretq_u16_s16(vqabsq_s16(v))))
}
#[inline]
#[target_feature(enable = "neon")]
fn abs_high(s: uint32x4_t, v: int16x8_t) -> uint32x4_t {
    vaddw_high_u16(s, vreinterpretq_u16_s16(vqabsq_s16(v)))
}
/// One step of all-pass filters side by side: the outputs, and in `t` the
/// memory of each.
#[inline]
#[target_feature(enable = "neon")]
fn allpass(x: int16x8_t, t: &mut int16x8_t, c: int16x8_t) -> int16x8_t {
    let old = *t;
    *t = vqsubq_s16(x, vqdmulhq_s16(old, c));
    vqaddq_s16(old, vqdmulhq_s16(*t, c))
}
#[inline]
#[target_feature(enable = "neon")]
fn trn1d(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b)))
}
#[inline]
#[target_feature(enable = "neon")]
fn trn2d(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b)))
}

/// The recursion of stage 1, y = x - floor(c * y' / 2^15) with the last output y', wants
/// a rounding down. `sqrdmlsh` does all of it at once, a - round(b * c / 2^15), but rounds
/// to the nearest. So `SHIFT` more than y goes round: c * `SHIFT` is a whole number of
/// 2^15 and less than half of one, by just as much as makes the one of the other.
/// Per filter it and twice what x needs on top.
///
/// Filter 1 never leaves 16 bits with that, its |y| is below 2^14 / (1 - c) + 1. If filter 0
/// does, y comes out as `LOUD` or, once round, more; so it does below -2^15.
const SHIFT: [[i16; 2]; 2] = {
    let c = [COEFF5_1 as i32, COEFF5_2 as i32];
    let (mut shift, mut more) = ([0; 2], [0; 2]);
    let mut f = 0;
    while f < 2 {
        // c * y goes in steps of 1, or of 2
        let half = (1 << 14) - if c[f] % 2 == 0 { 2 } else { 1 };
        while (c[f] * shift[f] + half) % (1 << 15) != 0 {
            shift[f] += 1;
        }
        more[f] = 2 * (shift[f] + (c[f] * shift[f] + half) / (1 << 15));
        f += 1;
    }
    assert!((1 << 14) * (1 << 15) / ((1 << 15) - c[1]) + 1 + shift[1] < 1 << 15);
    [[shift[0] as i16, shift[1] as i16], [more[0] as i16, more[1] as i16]]
};
const LOUD: i16 = i16::MAX - SHIFT[0][0];
/// a - b * c / 2^15, to the nearest.
///
/// # Safety
/// For a CPU with FEAT_RDM.
#[inline(always)]
unsafe fn sqrdmlsh(mut a: int16x4_t, b: int16x4_t, c: int16x4_t) -> int16x4_t {
    // Not `pure`, or it may run in front of the look at whether the CPU has it: see sve.rs.
    // SAFETY: as above; registers only.
    unsafe {
        core::arch::asm!(
            ".arch_extension rdma",
            "sqrdmlsh {:v}.4h, {:v}.4h, {:v}.4h",
            inout(vreg) a, in(vreg) b, in(vreg) c, options(nomem, nostack, preserves_flags)
        )
    }
    a
}

/// Sample n of the scalar version, where every filter halves its band's rate in
/// place, is in lane n mod 4 from the second stage on, n mod 8 from the third:
/// the filters of a stage are the lanes of one vector. The first stage has only
/// two filters: its recursion takes one sample of each at a time.
///
/// Every stage waits for itself all the time. So each works on another step of
/// 16 samples: the first on step n, the second on n - 1, the others on n - 2.
///
/// And in between the rows of `levinson`, which has nothing to do with it: a row
/// mostly waits for the one before, a step hardly ever, so that they take little
/// more time together than the steps alone. The sum of a row goes early into a step and
/// the rest late: that leaves both waits the most room.
///
/// The last value is false if stage 1 has left 16 bits, which only `RDM` cannot do: then
/// `bank` and the levels are wrong. `RDM` wants a CPU with FEAT_RDM.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unused_assignments, unused_variables)] // what the last two steps leave behind
fn bank_and_levinson<const RDM: bool>(
    x: &[i16; 256],
    bank: &mut Bank,
    r: &[(i16, i16); M + 1],
) -> ([i16; BANDS], Option<Option<[i16; M + 1]>>, bool) {
    let mut rows = Rows::new(r);
    let Bank { sub_level, data5: d5, data3: d3 } = bank;
    // the lanes: filter 0, filter 1, and again
    let c1 = ld4(&[COEFF5_1, COEFF5_2, COEFF5_1, COEFF5_2]);
    let c11 = vcombine_s16(c1, c1);
    let t = ld4(&[d5[0][0], d5[0][1], 0, 0]);
    // the outputs before, the last ones in the last lanes
    let mut before = vcombine_s16(t, vreinterpret_s16_s32(vdup_lane_s32::<0>(vreinterpret_s32_s16(t))));
    let twice = |x: [i16; 2]| ld8(&[x[0], x[1], x[0], x[1], x[0], x[1], x[0], x[1]]);
    let (shift, more) = (twice(SHIFT[0]), twice(SHIFT[1]));
    let mut t = if RDM { vqadd_s16(t, vget_low_s16(shift)) } else { t };
    let fits = vmaxv_s16(t) < i16::MAX;
    // the largest outputs
    let mut most = vdupq_n_s16(0);
    let c2 = ld4(&[COEFF5_1, COEFF5_1, COEFF5_2, COEFF5_2]);
    let c22 = vcombine_s16(c2, c2);
    let mut m2 = ld4(&[d5[1][0], d5[2][0], d5[1][1], d5[2][1]]);
    // the lanes with 0 are finished; lane 3 is the branch without a filter
    let c3 = ld8(&[COEFF5_1, 0, COEFF5_1, 0, COEFF5_2, 0, COEFF5_2, COEFF3]);
    let mut m3 = ld8(&[d5[3][0], 0, d5[4][0], 0, d5[3][1], 0, d5[4][1], d3[0]]);
    let plain = vreinterpretq_u16_s16(ld8(&[0, 0, 0, -1, 0, 0, 0, 0]));
    // from here on only the lanes 0, 4 and 6 count, then 0 and 1
    let c45 = vdupq_n_s16(COEFF3);
    let mut m4 = ld8(&[d3[1], 0, 0, 0, d3[2], 0, d3[3], 0]);
    let mut m5 = ld8(&[d3[4], d3[5], 0, 0, 0, 0, 0, 0]);
    // sums of |x|: every fourth sample from 1, every eighth from 0..4 and 4..8,
    // every 16th from 4..8 and 12..16, every 32nd from 0 and 8, from 16 and 24
    let mut sum = [vdupq_n_u32(0); 7];
    let mut first = sum;

    // One step: the recursive half of stage 1 on the 16 samples $x, stage 2 on
    // $t, the outputs of the last step, and stages 3 and 4 on $u, those of stage 2.
    // Quarter by quarter in turn, as they can run: in one piece each, those that
    // wait would fill the queues of the CPU.
    macro_rules! step {
        ($x:expr, $t:expr, $u:expr, $early:expr, $late:expr) => {{
            let (x, t1, [u0, u1]): (&[i16; 16], [int16x8_t; 2], [int16x8_t; 2]) = ($x, $t, $u);
            let e = [ld8(at(x, 0)), ld8(at(x, 8))].map(|x| if RDM { vhaddq_s16(x, more) } else { vshrq_n_s16::<1>(x) });
            let e = e.map(|e| vreinterpretq_s32_s16(e));
            // two samples of each filter
            macro_rules! poles {
                ($a:expr, $b:expr) => {{
                    let step = |x: int32x2_t, t| {
                        let x = vreinterpret_s16_s32(x);
                        if RDM {
                            // SAFETY: with `RDM` the CPU has FEAT_RDM.
                            unsafe { sqrdmlsh(x, t, c1) }
                        } else {
                            vqsub_s16(x, vqdmulh_s16(t, c1))
                        }
                    };
                    let p = step($a, t);
                    t = step($b, p);
                    vzip1_s32(vreinterpret_s32_s16(p), vreinterpret_s32_s16(t))
                }};
            }

            // the rest of stage 1, in order as stage 2 wants it, four a time
            let old = [vextq_s16::<6>(before, t1[0]), vextq_s16::<6>(t1[0], t1[1])];
            before = t1[1];
            let y = [0, 1].map(|i| vqaddq_s16(old[i], vqdmulhq_s16(t1[i], c11)));
            let (a, b) = (vuzp1q_s16(y[0], y[1]), vuzp2q_s16(y[0], y[1]));
            let (l, h) = (vhaddq_s16(a, b), vhsubq_s16(a, b));
            let (z, y) = (vzip1q_s16(l, h), vzip2q_s16(l, h));

            let out0 = poles!(vget_low_s32(e[0]), vdup_laneq_s32::<1>(e[0]));
            let mut t0 = vqsub_s16(vget_low_s16(z), vqdmulh_s16(m2, c2));
            let y0 = vbslq_s16(plain, u0, allpass(u0, &mut m3, c3));
            in_turn(&mut t, &mut t0, &mut m3);
            $early;

            let out1 = poles!(vget_high_s32(e[0]), vdup_laneq_s32::<3>(e[0]));
            let mut t1 = vqsub_s16(vget_high_s16(z), vqdmulh_s16(t0, c2));
            let a = vqaddq_s16(vcombine_s16(m2, t0), vqdmulhq_s16(vcombine_s16(t0, t1), c22));
            let y1 = vbslq_s16(plain, u1, allpass(u1, &mut m3, c3));
            in_turn(&mut t, &mut t1, &mut m3);

            let out2 = poles!(vget_low_s32(e[1]), vdup_laneq_s32::<1>(e[1]));
            let mut t2 = vqsub_s16(vget_low_s16(y), vqdmulh_s16(t1, c2));
            let (l, h) = (trn1d(y0, y1), trn2d(y0, y1));
            let (mut l, h) = (vhaddq_s16(l, h), vhsubq_s16(l, h));
            in_turn(&mut t, &mut t2, &mut l);
            sum[1] = abs_high(abs_low(sum[1], l), l);
            sum[2] = abs_high(abs_low(sum[2], h), h);

            let out3 = poles!(vget_high_s32(e[1]), vdup_laneq_s32::<3>(e[1]));
            m2 = vqsub_s16(vget_high_s16(y), vqdmulh_s16(t2, c2));
            $late;
            let b = vqaddq_s16(vcombine_s16(t1, t2), vqdmulhq_s16(vcombine_s16(t2, m2), c22));
            let (l, h) = (trn1d(l, h), allpass(trn2d(l, h), &mut m4, c45));
            let (l, h) = (vhaddq_s16(l, h), vhsubq_s16(l, h));
            sum[3] = abs_high(sum[3], l);
            sum[4] = abs_high(sum[4], h);
            let four = vzip1q_s16(l, h);

            // the lanes 0 and 1 of the quarters with their lanes 2 and 3
            let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
            let (l, h) = (vreinterpretq_s16_s32(vuzp1q_s32(a, b)), vreinterpretq_s16_s32(vuzp2q_s32(a, b)));
            let (l, h) = (vhaddq_s16(l, h), vhsubq_s16(l, h));
            sum[0] = vsraq_n_u32::<16>(sum[0], vreinterpretq_u32_s16(vqabsq_s16(l)));
            let (l, h) = (vreinterpretq_s32_s16(l), vreinterpretq_s32_s16(h));
            let two = [vreinterpretq_s16_s32(vzip1q_s32(l, h)), vreinterpretq_s16_s32(vzip2q_s32(l, h))];
            let mut out = [vcombine_s32(out0, out1), vcombine_s32(out2, out3)].map(|t| vreinterpretq_s16_s32(t));
            if RDM {
                out = out.map(|t| vsubq_s16(t, shift));
                most = vmaxq_s16(vmaxq_s16(most, out[0]), out[1]);
            }
            (out, two, four)
        }};
    }
    // two of stage 4 make one of stage 5
    macro_rules! last {
        ($l:expr, $h:expr) => {{
            let h = allpass($h, &mut m5, c45);
            sum[5] = abs_low(sum[5], vhaddq_s16($l, h));
            sum[6] = abs_low(sum[6], vhsubq_s16($l, h));
        }};
    }
    // The stages start one after another and end so. Until its first input, and
    // after its last, a stage works on zeros, and what it did is taken back.
    let none = [vdupq_n_s16(0); 2];
    let start = (before, m2, m3, m4, sum);
    let (t0, ..) = step!(at(x, 0), none, none, (), ());
    (before, m2, m3, m4, sum) = start;
    let (mut t1, mut u0, _) = step!(at(x, 16), t0, none, (), ());
    (m3, m4) = (start.2, start.3);
    sum[1..].copy_from_slice(&start.4[1..]);
    // SAFETY: this function wants NEON too.
    unsafe {
        let sum = rows.product::<1>(2);
        let k = rows.coefficient(sum);
        rows.update::<1>(2, k);
    }
    let (mut sum_r, mut k) = (0, [0; 2]);
    macro_rules! steps {
        ($($n:literal: $($at:literal)*;)*) => { $( $( {
            let n: usize = $at;
            // SAFETY of the rows: this function wants NEON too.
            let (t0, u1, l) = step!(at(x, 16 * n), t1, u0, sum_r = {
                // SAFETY: as above.
                unsafe { rows.product::<$n>(n + 1) }
            }, {
                k = rows.coefficient(sum_r);
                // SAFETY: as above.
                unsafe { rows.update::<$n>(n + 1, k) }
            });
            // the levels want the first quarter of the frame, four steps, apart
            if n == 4 {
                first[0] = sum[0];
            }
            let h;
            (t1, u0, h) = step!(at(x, 16 * n + 16), t0, u1, sum_r = {
                // SAFETY: as above.
                unsafe { rows.product::<$n>(n + 2) }
            }, {
                k = rows.coefficient(sum_r);
                // SAFETY: as above.
                unsafe { rows.update::<$n>(n + 2, k) }
            });
            last!(l, h);
            if n == 4 {
                first[1..].copy_from_slice(&sum[1..]);
            }
        } )* )* };
    }
    steps! {
        1: 2;
        2: 4 6;
        3: 8 10;
        4: 12 14;
    }
    let quiet = fits && vmaxvq_s16(most) < LOUD;
    let end = if RDM { vsub_s16(t, vget_low_s16(shift)) } else { t };
    let (_, u1, l) = step!(&[0; 16], t1, u0, (), ());
    let (all, m2_end) = (sum[0], m2);
    let (_, _, h) = step!(&[0; 16], none, u1, (), ());
    last!(l, h);
    (t, sum[0], m2) = (end, all, m2_end);
    let mut m = [0i16; 8];
    st4(&mut *m.first_chunk_mut().unwrap(), t);
    [d5[0][0], d5[0][1], ..] = m;
    st4(&mut *m.first_chunk_mut().unwrap(), m2);
    [d5[1][0], d5[2][0], d5[1][1], d5[2][1], ..] = m;
    st8(&mut m, m3);
    [d5[3][0], _, d5[4][0], _, d5[3][1], _, d5[4][1], d3[0]] = m;
    st8(&mut m, m4);
    [d3[1], _, _, _, d3[2], _, d3[3], _] = m;
    st8(&mut m, m5);
    [d3[4], d3[5], ..] = m;

    (vad_neon::levels(first, sum, sub_level), rows.end(), quiet)
}

/// The four subframes side by side.
#[inline]
#[target_feature(enable = "neon")]
fn int_isp(old: &[i16; M], new: &[i16; M]) -> Az4 {
    // isp[i]: the ISP i of each subframe, times 2^16
    let mut isp = [vdupq_n_s32(0); M];
    for (i, isp) in isp.chunks_exact_mut(8).enumerate() {
        let (o, n) = (ld8(at(old, 8 * i)), ld8(at(new, 8 * i)));
        let mix = |fac: i16| {
            let fo = 32767 - fac + 1;
            let l = vmlal_n_s16(vmull_n_s16(vget_low_s16(o), fo), vget_low_s16(n), fac);
            let h = vmlal_high_n_s16(vmull_high_n_s16(o, fo), n, fac);
            vrshrn_high_n_s32::<15>(vrshrn_n_s32::<15>(l), h)
        };
        let [a, b, c] = [mix(INTERPOL_FRAC[0]), mix(INTERPOL_FRAC[1]), mix(INTERPOL_FRAC[2])];
        let (ac, bd) = ((vzip1q_s16(a, c), vzip2q_s16(a, c)), (vzip1q_s16(b, n), vzip2q_s16(b, n)));
        let v = [vzip1q_s16(ac.0, bd.0), vzip2q_s16(ac.0, bd.0), vzip1q_s16(ac.1, bd.1), vzip2q_s16(ac.1, bd.1)];
        for (isp, v) in isp.chunks_exact_mut(2).zip(v) {
            isp[0] = vshll_n_s16::<16>(vget_low_s16(v));
            isp[1] = vshll_high_n_s16::<16>(v);
        }
    }
    /// `mul_32by16` before its doubling: one doubling less is one for all.
    #[inline]
    #[target_feature(enable = "neon")]
    fn mul(l: int32x4_t, c: int32x4_t) -> int32x4_t {
        vqdmulhq_s32(vshrq_n_s32::<1>(l), c)
    }
    // `isp_pol` of the even ISPs and of the odd ones, a step of each in turn. Written out: as
    // loops they would keep the polynomials in memory.
    let one = vdupq_n_s32(4096 * 1024 * 2);
    let (mut f1, mut f2) = ([one; NC + 1], [one; NC + 1]);
    f1[1] = vnegq_s32(vshrq_n_s32::<7>(isp[0]));
    f2[1] = vnegq_s32(vshrq_n_s32::<7>(isp[1]));
    macro_rules! step {
        ($f:ident, $i:literal, $c:expr, $($k:literal)*) => {
            let c = $c;
            $f[$i] = $f[$i - 2];
            $( $f[$k] = vqaddq_s32(vqsubq_s32($f[$k], vshlq_n_s32::<2>(mul($f[$k - 1], c))), $f[$k - 2]); )*
            $f[1] = vsubq_s32($f[1], vshrq_n_s32::<7>(c));
        };
    }
    step!(f1, 2, isp[2], 2);
    step!(f2, 2, isp[3], 2);
    step!(f1, 3, isp[4], 3 2);
    step!(f2, 3, isp[5], 3 2);
    step!(f1, 4, isp[6], 4 3 2);
    step!(f2, 4, isp[7], 4 3 2);
    step!(f1, 5, isp[8], 5 4 3 2);
    step!(f2, 5, isp[9], 5 4 3 2);
    step!(f1, 6, isp[10], 6 5 4 3 2);
    step!(f2, 6, isp[11], 6 5 4 3 2);
    step!(f1, 7, isp[12], 7 6 5 4 3 2);
    step!(f2, 7, isp[13], 7 6 5 4 3 2);
    step!(f1, 8, isp[14], 8 7 6 5 4 3 2);
    for i in (2..NC).rev() {
        f2[i] = vqsubq_s32(f2[i], f2[i - 2]);
    }
    let last = isp[M - 1];
    let part = |l: int32x4_t| vshlq_n_s32::<1>(mul(l, last));
    let mut a = [vdup_n_s16(4096); M];
    for i in 1..NC {
        let x = vqaddq_s32(f1[i], part(f1[i]));
        let y = vqsubq_s32(f2[i], part(f2[i]));
        a[i] = vrshrn_n_s32::<12>(vqaddq_s32(x, y));
        a[M - i] = vrshrn_n_s32::<12>(vqsubq_s32(x, y));
    }
    f1[NC] = vqaddq_s32(f1[NC], part(f1[NC]));
    a[NC] = vrshrn_n_s32::<12>(f1[NC]);

    let mut az = [[0i16; M + 1]; 4];
    for (i, a) in a.chunks_exact(8).enumerate() {
        let r = |i: usize| vcombine_s16(a[2 * i], a[2 * i + 1]);
        let (e0, o0) = (vuzp1q_s16(r(0), r(1)), vuzp2q_s16(r(0), r(1)));
        let (e1, o1) = (vuzp1q_s16(r(2), r(3)), vuzp2q_s16(r(2), r(3)));
        st8(at_mut(&mut az[0], 8 * i), vuzp1q_s16(e0, e1));
        st8(at_mut(&mut az[1], 8 * i), vuzp1q_s16(o0, o1));
        st8(at_mut(&mut az[2], 8 * i), vuzp2q_s16(e0, e1));
        st8(at_mut(&mut az[3], 8 * i), vuzp2q_s16(o0, o1));
    }
    let mut l = [0i16; 4];
    st4(&mut l, vrshrn_n_s32::<16>(vrshrq_n_s32::<3>(last)));
    for (az, l) in az.iter_mut().zip(l) {
        az[M] = l;
    }
    az
}

/// Taps of the decimator that count. Phase f takes the input samples t = f + 1
/// to f + 30; those at multiples of five have no weight but for the middle one
/// of phase 0. The phases 0 and 2 are symmetric, 3 is 1 backwards.
struct Taps5 {
    /// Phase 0 at t = 1..15, phase 2 at t = 3..18: the first of each pair.
    even: [[i16; 16]; 2],
    middle: i16,
    /// Phase 1 at t = 2..32.
    odd: [i16; 24],
}
static TAPS5: Taps5 = {
    let mut c = Taps5 { even: [[0; 16]; 2], middle: FIR_DOWN1[0][14], odd: [0; 24] };
    let mut f = 0;
    while f < 4 {
        let (mut i, mut k) = (0, 0);
        while i < 30 {
            let v = FIR_DOWN1[f][i];
            if (f + 1 + i) % 5 == 0 {
                assert!(v == 0 || (f == 0 && i == 14));
            } else if f % 2 == 0 {
                // the last tap of phase 0 is missing
                assert!(
                    v == if f == 2 {
                        FIR_DOWN1[f][29 - i]
                    } else if i < 29 {
                        FIR_DOWN1[f][28 - i]
                    } else {
                        0
                    }
                );
                if k < 12 {
                    c.even[f / 2][k] = v;
                }
                k += 1;
            } else {
                assert!(v == FIR_DOWN1[4 - f][29 - i]);
                if f == 1 {
                    c.odd[k] = v;
                }
                k += 1;
            }
            i += 1;
        }
        f += 1;
    }
    c
};
/// The samples 5 * i + r of 40, for r = 0..5.
#[inline]
#[target_feature(enable = "neon")]
fn deal5(x: &[i16; 40], out: &mut [[i16; 88]; 5], o: usize) {
    static PICK: [[u8; 16]; 5] = {
        let mut p = [[0; 16]; 5];
        let mut i = 0;
        while i < 80 {
            p[i / 2 % 5][i / 10 * 2 + i % 2] = i as u8;
            i += 1;
        }
        p
    };
    let v: [uint8x16_t; 5] = core::array::from_fn(|i| vreinterpretq_u8_s16(ld8(at(x, 8 * i))));
    let t = uint8x16x4_t(v[0], v[1], v[2], v[3]);
    for (p, out) in PICK.iter().zip(out) {
        // SAFETY: 16 readable octets.
        let p = unsafe { vld1q_u8(p.as_ptr()) };
        let r = vqtbx1q_u8(vqtbl4q_u8(t, p), v[4], vsubq_u8(p, vdupq_n_u8(64)));
        st8(at_mut(out, o), vreinterpretq_s16_u8(r));
    }
}

/// What eight outputs of each phase of the decimator read: t from 0 to 34 of
/// the samples 5 * i + t is i + t / 5 of the row t % 5.
type By5<'a> = [&'a [i16; 14]; 5];
/// Eight outputs of a symmetric phase: the taps t and `SUM` - t are alike. Functions of their own, or the
/// compiler has all the loads of a block first and runs out of registers.
#[inline(never)]
#[target_feature(enable = "neon")]
fn decim_even<const SUM: usize>(x: &By5, c: &[i16; 16], middle: i16) -> int16x8_t {
    let x = |t: usize| ld8(at(x[t % 5], t / 5));
    let (c0, c1) = (ld8(at(c, 0)), ld8(at(c, 8)));
    // half the sum of two even numbers
    let mid = vshrq_n_s16::<1>(x(15));
    let mut s = (vmull_n_s16(vget_low_s16(mid), middle), vmull_high_n_s16(mid, middle));
    macro_rules! taps {
        ($($c:ident: $($k:literal $t:literal),*);*) => {
            $($( s = mla8::<$k>(s, vhaddq_s16(x($t), x(SUM - $t)), $c); )*)*
        };
    }
    if SUM == 30 {
        taps!(c0: 0 1, 1 2, 2 3, 3 4, 4 6, 5 7, 6 8, 7 9; c1: 0 11, 1 12, 2 13, 3 14);
    } else {
        taps!(c0: 0 3, 1 4, 2 6, 3 7, 4 8, 5 9, 6 11, 7 12; c1: 0 13, 1 14, 2 16, 3 17);
    }
    vqrshrn_high_n_s32::<13>(vqrshrn_n_s32::<13>(s.0), s.1)
}
/// The same of phase 1, or of 3, its reverse.
#[inline(never)]
#[target_feature(enable = "neon")]
fn decim_odd<const REVERSE: bool>(x: &By5, c: &[i16; 24]) -> int16x8_t {
    let x = |t: usize| {
        let t = if REVERSE { 35 - t } else { t };
        ld8(at(x[t % 5], t / 5))
    };
    let mut s = (vdupq_n_s32(0), vdupq_n_s32(0));
    let c = [ld8(at(c, 0)), ld8(at(c, 8)), ld8(at(c, 16))];
    for (j, c) in c.into_iter().enumerate() {
        let x = |t: usize| x(10 * j + t);
        s = mla8::<0>(s, x(2), c);
        s = mla8::<1>(s, x(3), c);
        s = mla8::<2>(s, x(4), c);
        s = mla8::<3>(s, x(6), c);
        s = mla8::<4>(s, x(7), c);
        s = mla8::<5>(s, x(8), c);
        s = mla8::<6>(s, x(9), c);
        s = mla8::<7>(s, x(11), c);
    }
    vqrshrn_high_n_s32::<14>(vqrshrn_n_s32::<14>(s.0), s.1)
}

/// Where the recursion of the high pass stands: its last output y1 as d = y1 - y2,
/// y1 and y2.
type HighPassAt = (i64, i64, i64);
/// Steps of it: y = floor((f + a1 * y1 + a2 * y2) / 2^13), and with
/// 2^13 * y1 taken off inside,
/// y - y1 = floor((f + (a1 - 2^13) * d + (a1 + a2 - 2^13) * y2) / 2^13).
/// The last factor is -2, so all but one multiply and one shift is ready before d is.
#[inline(always)]
fn recurse<'a>((mut d, mut y1, mut y2): HighPassAt, steps: impl Iterator<Item = (&'a i64, &'a mut i32)>) -> HighPassAt {
    const A: i64 = HP50_A[1] as i64 - (1 << 13);
    const { assert!(A + HP50_A[2] as i64 == -2) };
    for (f, y) in steps {
        d = (seal64(f - 2 * y2) + A * d) >> 13;
        (y1, y2) = (y1 + d, y1);
        *y = y1 as i32;
    }
    (d, y1, y2)
}
/// The next two, if there are any.
#[inline(always)]
fn two<'a>(at: HighPassAt, steps: &mut impl Iterator<Item = (&'a i64, &'a mut i32)>) -> HighPassAt {
    recurse(at, steps.take(2))
}
/// No instruction, but what makes the state and `v` stays before all that uses
/// them after it: the compiler would sort scalars and vectors.
#[inline]
#[target_feature(enable = "neon")]
fn in_order((d, y1, _): &mut HighPassAt, v: int16x8_t) -> int16x8_t {
    let mut v = v;
    // SAFETY: no instruction.
    unsafe {
        core::arch::asm!("/* {0:x} {1:x} {2:v} */", inlateout(reg) *d, inlateout(reg) *y1, inlateout(vreg) v, options(pure, nomem, nostack, preserves_flags))
    }
    v
}

/// Samples in front of `pcm`, and what a block of the decimator reads: 40 more
/// than the one before.
const BEFORE: usize = 30;
pub(super) type Window = [i16; 70];

/// Blocks of 32 outputs, eight of each phase, whose input samples are five
/// apart. The recursion of the high pass runs on y / 2 and has the rest of its
/// sum ready: a sample is one multiply and one shift behind the last. It waits for
/// itself all the time and leaves the vector units idle, so it runs a block
/// behind the decimator, and the rounding one more, a quarter of each in turn.
///
/// `false`, and nothing changed but `out`, where the scalar high pass would
/// saturate. That is where a sum l, y / 2, is not below 2^29 in size: with
/// y1 and y2 below 2^30 their terms add up to less than 1.5 * 2^30, and the sums
/// after that are l less the terms still to come, at most 0.75 * 2^30.
///
/// # Safety
/// With `mm` the CPU has to have FEAT_I8MM.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn input(
    sve: Option<Sve>,
    mm: bool,
    pcm: &[i16; 320],
    mem: &mut [i16; BEFORE],
    hp: &mut HighPass,
    out: &mut [i16; L_NEW],
    levels: &mut Levels,
) -> bool {
    const LIM: i32 = 1 << 29;
    // the state in halves; what did not saturate is even
    if hp.y1.unsigned_abs().max(hp.y2.unsigned_abs()) >= 1 << 30 || (hp.y1 | hp.y2) & 1 != 0 {
        return false;
    }
    let (mut head, mut tail) = ([0; 70], [0; 70]);
    head[..BEFORE].copy_from_slice(mem);
    head[BEFORE..].copy_from_slice(&pcm[..40]);
    tail[..BEFORE].copy_from_slice(&pcm[320 - BEFORE..]);
    let window = |m: usize| -> &Window {
        match m {
            0 => &head,
            8 => &tail,
            _ => at(pcm, 40 * m - BEFORE),
        }
    };
    let mut top = vdupq_n_s32(0);
    let mut l = *levels;
    // the last eight samples, and the last four differences
    let mut last = ld8(&[0, 0, 0, 0, 0, 0, 0, hp.x0]);
    let mut slope = vdupq_n_s32(hp.x0 as i32 - hp.x1 as i32);
    let mut x_end = last;
    let (y1, y2) = ((hp.y1 >> 1) as i64, (hp.y2 >> 1) as i64);
    let mut state = (y1 - y2, y1, y2);
    // of the even and the odd blocks: the feed-forward part of each output times
    // 2^13, with 1/2 for the rounding, and the outputs
    let mut f = [[[0i64; 8]; 4]; 2];
    let mut y = [[[0i32; 8]; 4]; 2];
    macro_rules! round {
        ($m:expr, $q:expr) => {{
            let y = &y[$m & 1][$q];
            let (l, h) = (ld32x4(y), ld32x4(&y[4..]));
            top = vmaxq_s32(top, vmaxq_s32(vqabsq_s32(l), vqabsq_s32(h)));
            vqrshrn_high_n_s32::<13>(vqrshrn_n_s32::<13>(l), h)
        }};
    }
    // eight outputs of the decimator: x - 2 * x1 + x2 for the high pass
    const { assert!(HP50_B[0] == HP50_B[2] && HP50_B[1] == -2 * HP50_B[0]) };
    let b0 = vdup_n_s32((HP50_B[0] as i32) << 14);
    let half = vdupq_n_s64(1 << 12);
    macro_rules! feed {
        ($v:expr, $m:expr, $q:expr) => {
            let v: int16x8_t = $v;
            let x1 = vextq_s16::<7>(last, v);
            let (l, h) = (vsubl_s16(vget_low_s16(v), vget_low_s16(x1)), vsubl_high_s16(v, x1));
            let (a, b) = (vsubq_s32(l, vextq_s32::<3>(slope, l)), vsubq_s32(h, vextq_s32::<3>(l, h)));
            (last, slope) = (v, h);
            let v = [
                vmlal_lane_s32::<0>(half, vget_low_s32(a), b0),
                vmlal_high_lane_s32::<0>(half, a, b0),
                vmlal_lane_s32::<0>(half, vget_low_s32(b), b0),
                vmlal_high_lane_s32::<0>(half, b, b0),
            ];
            for (f, v) in f[$m & 1][($q) & 3].chunks_exact_mut(2).zip(v) {
                // SAFETY: two writable i64.
                unsafe { vst1q_s64(f.as_mut_ptr(), v) };
            }
        };
    }
    // $quarter: what the decimator does in quarter q of block m; $deal: from the
    // four of them the outputs in order
    macro_rules! blocks {
        ($quarter:ident, $deal:ident) => {
            let mut none = [].iter().zip([].iter_mut());
            let v = $deal!([$quarter!(0, 0, &mut none), $quarter!(0, 1, &mut none), $quarter!(0, 2, &mut none), $quarter!(0, 3, &mut none)]);
            feed!(v[0], 0, 0);
            feed!(v[1], 0, 1);
            // the other two in the first turns of the next block
            let mut late = [v[2], v[3]];
            for m in 1..9 {
                // at first there is nothing to round, only zeros
                let to: &mut [i16; 32] = if m > 1 { at_mut(out, 32 * (m - 2)) } else { &mut [0; 32] };
                macro_rules! turn {
                    ($q:literal) => {{
                        let (f, y) = (&f[(m - 1) & 1][$q], &mut y[(m - 1) & 1][$q]);
                        let mut steps = f.iter().zip(y.iter_mut());
                        let d = $quarter!(m, $q, &mut steps);
                        state = recurse(state, &mut steps);
                        let x = round!(m, $q);
                        st8(at_mut(to, 8 * $q), x);
                        if m > 1 {
                            l.take(x, true);
                        }
                        if $q < 2 {
                            feed!(late[$q & 1], m - 1, 2 + $q);
                        }
                        d
                    }};
                }
                let d = [turn!(0), turn!(1), turn!(2), turn!(3)];
                let v = $deal!(d);
                feed!(v[0], m, 0);
                feed!(v[1], m, 1);
                late = [v[2], v[3]];
                if m == 7 {
                    x_end = v[3];
                }
            }
        };
    }
    if let Some(sve) = sve {
        use input_sve::*;
        let c = taps();
        let mut v = first(&head);
        macro_rules! quarter {
            ($m:expr, $q:literal, $steps:expr) => {{
                let x = window($m);
                v = if $q > 0 {
                    next(x, &v, $q)
                } else if $m > 0 {
                    next_block(x, &v)
                } else {
                    v
                };
                v[0] = in_order(&mut state, v[0]);
                let [a, b] = four(sve, x, &v, $q, &c, |s| {
                    let s = in_order(&mut state, s);
                    state = two(state, $steps);
                    in_order(&mut state, s)
                });
                [vreinterpretq_s32_s16(in_order(&mut state, vreinterpretq_s16_s32(a))), b]
            }};
        }
        macro_rules! deal {
            ($d:expr) => {{
                let d = $d;
                [rounded(d[0][0], d[1][0]), rounded(d[2][0], d[3][0]), rounded(d[0][1], d[1][1]), rounded(d[2][1], d[3][1])]
            }};
        }
        blocks!(quarter, deal);
    } else if mm {
        use input_mm::*;
        let (mut head, mut tail) = ([0; 80], [0; 120]);
        head[..BEFORE].copy_from_slice(mem);
        head[BEFORE..].copy_from_slice(&pcm[..50]);
        tail[..70].copy_from_slice(&pcm[250..]);
        let window = |m: usize| -> &input_mm::Window {
            match m {
                0 => &head,
                7 | 8 => at(&tail, 40 * (m - 7)),
                _ => at(pcm, 40 * m - BEFORE),
            }
        };
        let mut v = before(&head);
        macro_rules! quarter {
            ($m:expr, $q:literal, $steps:expr) => {{
                let x = window($m);
                v = next(x, &v, 2 * $q);
                v[3].0 = vreinterpretq_s8_s16(in_order(&mut state, vreinterpretq_s16_s8(v[3].0)));
                // SAFETY: with `mm` the CPU has FEAT_I8MM.
                let a = unsafe { four::<0>(x, &v, 2 * $q) };
                let a = vreinterpretq_s32_s16(in_order(&mut state, vreinterpretq_s16_s32(a)));
                state = two(state, $steps);
                let a = vreinterpretq_s32_s16(in_order(&mut state, vreinterpretq_s16_s32(a)));
                // SAFETY: as above.
                rounded(a, unsafe { four::<1>(x, &v, 2 * $q) })
            }};
        }
        macro_rules! deal {
            ($d:expr) => {
                $d
            };
        }
        blocks!(quarter, deal);
    } else {
        let mut by5 = [[0i16; 88]; 5];
        for m in 0..9 {
            deal5(at(window(m), 0), &mut by5, 8 * m);
        }
        // seen through, every tap would be made into a vector of its own
        let taps = core::hint::black_box(&TAPS5);
        macro_rules! quarter {
            ($m:expr, $q:literal, $steps:expr) => {{
                state = two(state, $steps);
                let by: By5 = by5.each_ref().map(|x| at(x, 8 * $m));
                match $q {
                    0 => decim_even::<30>(&by, &taps.even[0], taps.middle),
                    1 => decim_odd::<false>(&by, &taps.odd),
                    2 => decim_even::<35>(&by, &taps.even[1], 0),
                    _ => decim_odd::<true>(&by, &taps.odd),
                }
            }};
        }
        macro_rules! deal {
            ($d:expr) => {{
                let d = $d;
                let (a, b) = ((vzip1q_s16(d[0], d[2]), vzip2q_s16(d[0], d[2])), (vzip1q_s16(d[1], d[3]), vzip2q_s16(d[1], d[3])));
                [vzip1q_s16(a.0, b.0), vzip2q_s16(a.0, b.0), vzip1q_s16(a.1, b.1), vzip2q_s16(a.1, b.1)]
            }};
        }
        blocks!(quarter, deal);
    }
    let [.., y2, y1] = y[1][3];
    for q in 0..4 {
        let x = round!(1, q);
        st8(at_mut(out, 224 + 8 * q), x);
        l.take(x, true);
    }
    state = recurse(state, f[0][0].iter().zip(&mut y[0][0]));
    recurse(state, f[0][1][..4].iter().zip(&mut y[0][1]));
    let (x, x_last) = (round!(0, 0), round!(0, 1));
    st8(at_mut(out, 256), x);
    st4(at_mut(out, 264), vget_low_s16(x_last));
    l.take(x, true);
    l.take(x_last, false);
    *levels = l;
    // The first sum past the limit is seen: it is below 2^32 - 2^29 in size and
    // cannot wrap to a small one.
    if vmaxvq_s32(top) >= LIM {
        return false;
    }
    *hp = HighPass { y1: 2 * y1, y2: 2 * y2, x0: vgetq_lane_s16::<7>(x_end), x1: vgetq_lane_s16::<6>(x_end) };
    mem.copy_from_slice(&pcm[320 - BEFORE..]);
    true
}

#[inline]
#[target_feature(enable = "neon")]
fn mla16(s: (int32x4_t, int32x4_t), a: int16x8_t, b: int16x8_t) -> (int32x4_t, int32x4_t) {
    (vmlal_s16(s.0, vget_low_s16(a), vget_low_s16(b)), vmlal_high_s16(s.1, a, b))
}
/// For two lags at once: sum of p[i] * (q[later + i] + q[earlier + i]). A single
/// one would be a chain of additions, and the multipliers half idle. Not
/// inlined, or the compiler unrolls it all and runs out of registers.
#[inline(never)]
#[target_feature(enable = "neon")]
fn folded(p: &[i16], q: [&[i16]; 4]) -> [i32; 2] {
    let zero = vdupq_n_s32(0);
    let (mut s, mut t) = ((zero, zero), (zero, zero));
    let [a, b, c, d] = q.map(|q| q.chunks_exact(16));
    for ((((p, a), b), c), d) in p.chunks_exact(16).zip(a).zip(b).zip(c).zip(d) {
        for i in [0, 8] {
            let p = ld8(at(p, i));
            s = mla16(s, p, vaddq_s16(ld8(at(a, i)), ld8(at(b, i))));
            t = mla16(t, p, vaddq_s16(ld8(at(c, i)), ld8(at(d, i))));
        }
    }
    [vaddvq_s32(vaddq_s32(s.0, s.1)), vaddvq_s32(vaddq_s32(t.0, t.1))]
}
/// Lag k = (2m + 1) * b, b a power of two: cut y into blocks of b samples, the
/// even ones in p and the odd ones in q. Each product of the lag has one factor
/// in p, and the other is in q, m blocks later or m + 1 earlier: half the
/// multiplies. `None` where such a sum of two may not fit in 16 bits.
#[inline]
#[target_feature(enable = "neon")]
fn lag_sums(x: &[i16; L_WINDOW]) -> Option<[i32; M + 1]> {
    let zero = vdupq_n_s16(0);
    let mut y = [0i16; L_WINDOW];
    let mut sum = vdupq_n_s32(0);
    for ((y, x), w) in y.chunks_exact_mut(8).zip(x.chunks_exact(8)).zip(VO_WINDOW.chunks_exact(8)) {
        let v = vqrdmulhq_s16(ld8(at(x, 0)), ld8(at(w, 0)));
        st8(at_mut(y, 0), v);
        sum = vsraq_n_s32::<7>(sum, vmull_s16(vget_low_s16(v), vget_low_s16(v)));
        sum = vsraq_n_s32::<7>(sum, vmull_high_s16(v, v));
    }
    let shift = 4 - (norm32((16i32 << 16).wrapping_add(vaddvq_s32(sum))) >> 1);
    let down = vdupq_n_s16(-shift.max(0));

    // blocks of 1, 2 and 4 samples
    let mut p = [[0i16; L_WINDOW / 2]; 3];
    let mut q = [[0i16; L_WINDOW / 2 + 2 * M]; 3];
    let mut peak = zero;
    let mut s = [(vdupq_n_s32(0), vdupq_n_s32(0)); 3];
    let mut before = (zero, zero);
    for (i, y) in y.chunks_exact(32).enumerate() {
        let v: [int16x8_t; 4] = core::array::from_fn(|j| vrshlq_s16(ld8(at(y, 8 * j)), down));
        for (j, w) in v.chunks_exact(2).enumerate() {
            peak = vmaxq_s16(peak, vmaxq_s16(vqabsq_s16(w[0]), vqabsq_s16(w[1])));
            s[0] = mla16(mla16(s[0], w[0], w[0]), w[1], w[1]);
            let o = 16 * i + 8 * j;
            st8(at_mut(&mut p[0], o), vuzp1q_s16(w[0], w[1]));
            st8(at_mut(&mut q[0], M + o), vuzp2q_s16(w[0], w[1]));
            let w = [vreinterpretq_s32_s16(w[0]), vreinterpretq_s32_s16(w[1])];
            st8(at_mut(&mut p[1], o), vreinterpretq_s16_s32(vuzp1q_s32(w[0], w[1])));
            st8(at_mut(&mut q[1], M + o), vreinterpretq_s16_s32(vuzp2q_s32(w[0], w[1])));
            let w = [vreinterpretq_s64_s32(w[0]), vreinterpretq_s64_s32(w[1])];
            st8(at_mut(&mut p[2], o), vreinterpretq_s16_s64(vuzp1q_s64(w[0], w[1])));
            st8(at_mut(&mut q[2], M + o), vreinterpretq_s16_s64(vuzp2q_s64(w[0], w[1])));
        }
        // lags 8 and 16: whole vectors
        s[1] = mla16(mla16(s[1], v[0], vaddq_s16(before.1, v[1])), v[2], vaddq_s16(v[1], v[3]));
        s[2] = mla16(mla16(s[2], v[0], vaddq_s16(before.0, v[2])), v[1], vaddq_s16(before.1, v[3]));
        before = (v[2], v[3]);
    }
    if vmaxvq_s16(peak) > i16::MAX / 2 {
        return None;
    }
    let mut r = [0; M + 1];
    for (k, s) in [0, 8, 16].into_iter().zip(s) {
        r[k] = vaddvq_s32(vaddq_s32(s.0, s.1));
    }
    let len = core::hint::black_box(L_WINDOW / 2);
    for (i, (p, q)) in p.iter().zip(&q).enumerate() {
        let b = 1 << i;
        for m in (0..8 / b).step_by(2) {
            let q = |o: usize| &q[o..][..len];
            let o = M + b * m;
            let e = M - b * m - b;
            [r[(2 * m + 1) * b], r[(2 * m + 3) * b]] = folded(&p[..len], [q(o), q(e), q(o + b), q(e - b)]);
        }
    }
    Some(r)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    /// `SHIFT` makes a rounding down of a rounding to the nearest, for every y.
    #[test]
    fn shifted_recursion_rounds_down() {
        for (f, c) in [COEFF5_1 as i32, COEFF5_2 as i32].into_iter().enumerate() {
            let (shift, more) = (SHIFT[0][f] as i32, SHIFT[1][f] as i32);
            for y in -32768..=32767 {
                let round = (c * (y + shift) + (1 << 14) - 1) >> 15;
                assert_eq!(more / 2 - round - shift, -((c * y) >> 15), "c {c} y {y}");
            }
        }
    }
}
