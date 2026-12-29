//! AVX2 versions of the encoder kernels. A kernel that returns `false` or `None`
//! has seen a signal too loud for its 32-bit sums: the scalar one takes over.

use super::avx2_open::{deemph_wsp, normalised_corr4, ol_quiet, weighted_half};
use super::filter::{HighPass, HpWsp};
use super::high::{HighBand, Low, HF_POWERS};
use super::kernels::*;
use super::lags::{Lags, Near};
use super::ops::sat32;
use super::{avx2_loud, avx2_target, Prm, State, FRAME};
use crate::avx2::*;
use crate::avx2_iir::{room, Iir, Pairs};
use crate::dec::{
    avx2_synth::{low_band_within, Exc},
    kernels::{Hp, LowBand},
};
use crate::simd::{Avx2, Scalar};
use crate::tables::INTER4_1;
use core::arch::x86_64::*;

/// `State::encode`, compiled for a CPU with all that an `Avx2` value stands for.
#[inline(always)]
pub(super) fn encode(k: Avx2, st: &mut State, mode: usize, dtx: bool, speech16k: &[i16; FRAME], prm: &mut Prm) -> usize {
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,fma,lzcnt,movbe,popcnt")]
    fn run(k: Avx2, st: &mut State, mode: usize, dtx: bool, speech16k: &[i16; FRAME], prm: &mut Prm) -> usize {
        st.encode(k, mode, dtx, speech16k, prm)
    }
    // SAFETY: an `Avx2` value exists only on a CPU with all of these (simd.rs).
    unsafe { run(k, st, mode, dtx, speech16k, prm) }
}

// SAFETY of every call below: an `Avx2` value exists only on a CPU with AVX2 (simd.rs).
impl Kernels for Avx2 {
    #[inline(always)]
    fn dot(self, x: &[i16], y: &[i16]) -> i64 {
        // SAFETY: as above.
        unsafe { dot64(x, y) }
    }
    #[inline(always)]
    fn convolve(self, x: &Block, h: &Block, y: &mut Block) {
        // SAFETY: as above.
        if !unsafe { convolve_all([x], h, core::array::from_mut(y)) } {
            Scalar.convolve(x, h, y);
        }
    }
    #[inline(always)]
    fn convolve2(self, x: &[&Block; 2], h: &Block, y: &mut [Block; 2]) {
        // SAFETY: as above.
        if !unsafe { convolve_all(*x, h, y) } {
            Scalar.convolve2(x, h, y);
        }
    }
    #[inline(always)]
    fn residu(self, a: &[i16; M + 1], x: &[i16], y: &mut [i16]) {
        // SAFETY: as above.
        if !unsafe { residu(a, x, y) } {
            Scalar.residu(a, x, y);
        }
    }
    #[inline(always)]
    fn targets(
        self,
        ap: &[i16; M + 1],
        aq: &[i16; M + 1],
        res: &[i16; L_SUBFR],
        mem: &[i16; M],
        mem_w0: &mut i16,
        xn: &mut [i16; L_SUBFR],
        cn: &mut [i16; L_SUBFR],
    ) {
        // SAFETY: as above.
        if !unsafe { avx2_target::targets(ap, aq, res, mem, mem_w0, xn, cn) } {
            Scalar.targets(ap, aq, res, mem, mem_w0, xn, cn);
        }
    }
    #[inline(always)]
    fn syn_filt(self, a: &[i16; M + 1], x: &mut [i16], mem: &[i16; M]) {
        // SAFETY: as above.
        unsafe {
            if !syn_filt(a, x, mem) {
                syn_filt_loud(a, x, mem)
            }
        }
    }
    #[inline(always)]
    fn syn_filt2(self, a: [&[i16; M + 1]; 2], x: [&mut [i16]; 2], mem: [&[i16; M]; 2]) {
        let [x0, x1] = x;
        // SAFETY: as above.
        let done = unsafe { syn_filt2(a, [&mut *x0, &mut *x1], mem) };
        // SAFETY: as above.
        unsafe {
            if !done[0] {
                syn_filt_loud(a[0], x0, mem[0])
            }
            if !done[1] {
                syn_filt_loud(a[1], x1, mem[1])
            }
        }
    }
    #[inline(always)]
    fn scale(self, x: &mut [i16], exp: i16) {
        // SAFETY: as above.
        let done = unsafe { scale(x, exp) };
        Scalar.scale(&mut x[done..], exp)
    }
    #[inline(always)]
    fn preemph2(self, x: &mut [i16; L_SUBFR / 2], mu: i16) {
        // SAFETY: as above.
        unsafe { preemph2(x, mu) }
    }
    #[inline(always)]
    fn updt_tar(self, x: &Block, y: &Block, gain: i16) -> Block {
        if gain == i16::MIN {
            return Scalar.updt_tar(x, y, gain);
        }
        // SAFETY: as above.
        unsafe { updt_tar(x, y, gain) }
    }
    #[inline(always)]
    fn band_pass_enc(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        // SAFETY: as above.
        unsafe { band_pass(out, x) }
    }
    #[inline(always)]
    fn weight_wsp(self, a: &[i16; M + 1]) -> [i16; M + 1] {
        // SAFETY: as above.
        unsafe { weight_wsp(a) }
    }
    #[inline(always)]
    fn deemph_wsp(self, x: &mut [i16; 4 * L_SUBFR], mem: &mut i16) {
        // SAFETY: as above.
        unsafe { deemph_wsp(x, mem) }
    }
    #[inline(always)]
    fn weighted_half(self, x: &mut [i16; 4 * L_SUBFR], mem: &mut i16, past: &mut [i16; 3]) -> i16 {
        // SAFETY: as above.
        unsafe { weighted_half(x, mem, past) }
    }
    #[inline(always)]
    fn normalised_corr<const N: usize>(self, s: &[Sums4; N], scale: i32) -> [[i16; 4]; N] {
        // SAFETY: as above.
        s.each_ref().map(|s| unsafe { normalised_corr4(s, scale) })
    }
    #[inline(always)]
    fn ol_corr(self, w: &[i16], r: &mut [i32; OL_LAGS]) {
        // SAFETY: as above.
        unsafe { ol_corr(w, r) }
    }
    #[inline(always)]
    fn ol_corr_quiet(self, w: &[i16], r: &mut [i32; OL_LAGS]) {
        // SAFETY: as above.
        unsafe { ol_corr_quiet(w, r) }
    }
    #[inline(always)]
    fn ol_quiet(self, w: &[i16], r: &mut [i32; OL_LAGS], hp: &mut HpWsp, out: &mut [i16]) {
        // SAFETY: as above.
        unsafe { ol_quiet(w, r, hp, out) }
    }
    #[inline(always)]
    fn ol_best(self, r: &[i32; OL_LAGS], w1: &[i32; OL_LAGS], w2: Option<&[i32; OL_LAGS]>) -> usize {
        // SAFETY: as above.
        unsafe { ol_best(r, w1, w2) }
    }
    #[inline(always)]
    fn norm_corr_4<const SUMS: bool>(self, f: &Block, to: &mut Block, xn: &Block, h: &Block, next: &[i16; 4], s: &mut Sums4) {
        // SAFETY: as above.
        unsafe {
            if next.iter().all(|v| (-1 << 14..1 << 14).contains(v)) {
                norm_corr_4::<SUMS, false>(f, to, xn, h, next, s)
            } else {
                norm_corr_4_large::<SUMS>(f, to, xn, h, next, s)
            }
        }
    }
    #[inline(always)]
    fn pitch_gains_below(self, pairs: &[i16], gain: i16) -> usize {
        // SAFETY: as above.
        unsafe { pitch_gains_below(pairs, gain) }
    }
    #[inline(always)]
    fn gain_search(self, pairs: &[i16], c: &[(i16, i16); 5], gcode0: i16) -> usize {
        // SAFETY: as above.
        unsafe { gain_search(pairs, c, gcode0) }
    }
}

impl HighBand for Avx2 {
    #[inline(always)]
    fn low_band_enc(self, a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut Low) -> Block {
        // SAFETY: as above.
        unsafe { low_band_quiet(a, e, m).unwrap_or_else(|| avx2_loud::low_band(a, e, m)) }
    }
    #[inline(always)]
    fn colour(self, hf: &mut [i16; L_SUBFR16K], g: i16, a: &[i16; M + 1]) -> [i16; M + 1] {
        // SAFETY: as above.
        unsafe { colour(hf, g, a) }
    }
}
/// `HighBand::colour`
#[inline]
#[target_feature(enable = "avx2")]
fn colour(hf: &mut [i16; L_SUBFR16K], g: i16, a: &[i16; M + 1]) -> [i16; M + 1] {
    // v * g >> 15 = v * c >> 16 with c = 2 * g, and v on top of it or off where c wraps
    let (c, wrap) = (_mm256_set1_epi16(g.wrapping_mul(2)), _mm256_set1_epi16((g >= 1 << 14) as i16 - (g < -(1 << 14)) as i16));
    // -32768 * -32768 is the one product that saturates: to what -32767 gives
    let least = _mm256_set1_epi16(if g == i16::MIN { -i16::MAX } else { i16::MIN });
    for x in hf.chunks_exact_mut(16) {
        let x = at_mut(x, 0);
        let v = _mm256_max_epi16(ld16(x), least);
        st16(x, _mm256_add_epi16(_mm256_mulhi_epi16(v, c), _mm256_mullo_epi16(v, wrap)));
    }
    let mut r = [a[0]; M + 1];
    // the factors are positive: this does not saturate
    st16(at_mut(&mut r, 1), _mm256_mulhrs_epi16(ld16(at(a, 1)), ld16(&HF_POWERS)));
    r
}
/// `low_band_enc` as long as no output saturates: there the filters are those of the
/// decoder. `None`, and `m` as it was, elsewhere.
///
/// `HighPass::run` adds the terms of a loud sample one by one, saturated, but the exact
/// sum gives the same y. With |y| <= 2^30 the first sums that can leave 32 bits are, in
/// units of 2^31, the fourth at 50 Hz (1.11) and the second at 400 Hz (1.33). What is
/// added after a stop at the rail is less than 0.50 and 0.12: both the sum with the stop
/// and the exact one are past 0.25 and 0.5, from where on the shift that follows
/// saturates y anyway.
#[inline]
#[target_feature(enable = "avx2")]
fn low_band_quiet(a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut Low) -> Option<Block> {
    let hp = |h: &HighPass| Hp { y1: h.y1, y2: h.y2, x0: h.x0, x1: h.x1 };
    let syn = core::array::from_fn(|i| ((m.syn_hi[i] as i32) << 12) + m.syn_lo[i] as i32);
    let mut n = LowBand { syn, deemph: m.deemph, hp50: hp(&m.hp50), hp400: hp(&m.hp400) };
    let (mut o50, mut out) = ([0i16; L_SUBFR], [0i16; L_SUBFR]);
    if !low_band_within([a], Exc::Wide(core::array::from_ref(e)), &mut n, &mut [0; M + L_SUBFR], &mut o50, &mut out) {
        return None;
    }
    m.syn_hi = n.syn.map(|y| (y >> 12) as i16);
    m.syn_lo = n.syn.map(|y| (y & 0xfff) as i16);
    m.deemph = n.deemph;
    let hp = |h: &Hp| HighPass { y1: h.y1, y2: h.y2, x0: h.x0, x1: h.x1 };
    (m.hp50, m.hp400) = (hp(&n.hp50), hp(&n.hp400));
    Some(out)
}

impl Lags for Avx2 {
    #[inline(always)]
    fn last_max(self, x: &[i16; 16]) -> usize {
        // SAFETY: as above.
        unsafe { last_max(x) }
    }
    #[inline(always)]
    fn best_quarter(self, x: &Near, at: usize, first: i32, step: i32) -> i32 {
        // SAFETY: as above.
        unsafe { best_quarter(&x.row(), at + 4, first, step) }
    }
}
#[inline]
#[target_feature(enable = "avx2")]
fn last_max(x: &[i16; 16]) -> usize {
    let v = ld16(x);
    // unsigned, order kept
    let u = _mm256_xor_si256(v, _mm256_set1_epi16(i16::MIN));
    let m = _mm256_set1_epi16(max16u(u) as i16);
    let bits = _mm256_movemask_epi8(_mm256_cmpeq_epi16(u, m)) as u32;
    (31 - bits.leading_zeros() as usize) >> 1
}
/// The quarters -3..=3 at once; the wanted ones in order.
#[inline]
#[target_feature(enable = "avx2")]
fn best_quarter(x: &[i16; 24], i0: usize, first: i32, step: i32) -> i32 {
    // the samples from i0 - 4 for -3..=-1, from i0 - 3 for 0..=3
    let (u, v) = (ld8(at(x, i0 - 4)), ld8(at(x, i0 - 3)));
    let c = |frac: usize| ld8(&INTER4_1[3 - frac]);
    // each filter on both: -3 and 1, -2 and 2, -1 and 3, then 0 from the second
    let w = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(u), v);
    let p = |a: usize| _mm256_madd_epi16(w, _mm256_broadcastsi128_si256(c(a)));
    let s = _mm256_hadd_epi32(_mm256_hadd_epi32(p(1), p(2)), _mm256_hadd_epi32(p(3), p(0)));
    let mut l = [0i32; 8];
    st8w(&mut l, s);
    // lanes of the quarters -3..=3
    const WHERE: [usize; 8] = [0, 1, 2, 7, 4, 5, 6, 7];
    // round(shl32(l, 2)): the sums are below 2^30
    let value = |i: i32| (l[WHERE[(i + 3) as usize & 7]].wrapping_add(0x2000) >> 14).clamp(-32768, 32767);
    let (mut best, mut max) = (first, i32::MIN);
    let mut i = first;
    while i <= 3 {
        let v = value(i);
        if v > max {
            (best, max) = (i, v);
        }
        i += step;
    }
    best
}

/// Products summed below this neither overflow nor saturate.
pub(super) const QUIET: i64 = 0x4000_0000;

/// Largest |x[i]|, with -32768 counted as 32768.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn peak(x: &[i16]) -> i64 {
    let mut m = _mm256_setzero_si256();
    let c = x.chunks_exact(16);
    let tail = c.remainder().iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    for x in c {
        m = _mm256_max_epu16(m, _mm256_abs_epi16(ld16(at(x, 0))));
    }
    max16u(m).max(tail) as i64
}
/// Sum of |x[i]| over at most 2^16 samples.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn l1(x: &[i16]) -> i64 {
    let mut s = _mm256_setzero_si256();
    let c = x.chunks_exact(16);
    let tail: i64 = c.remainder().iter().map(|v| v.unsigned_abs() as i64).sum();
    for x in c {
        // -32768 becomes 32768, unsigned: by halves
        let v = _mm256_abs_epi16(ld16(at(x, 0)));
        let low = _mm256_and_si256(v, _mm256_set1_epi32(0xffff));
        s = _mm256_add_epi32(s, _mm256_add_epi32(low, _mm256_srli_epi32::<16>(v)));
    }
    sum8(s) as u32 as i64 + tail
}

/// Output n is the sum of x[i] * h[n - i]: sixteen at a time, pairs of x with pairs
/// of h, which lie at n - i - 1 and n - i.
#[inline]
#[target_feature(enable = "avx2")]
fn convolve_all<const S: usize>(x: [&Block; S], h: &Block, y: &mut [Block; S]) -> bool {
    let p = x.iter().fold(0, |p, x| p.max(peak(&x[..])));
    if l1(h) * p >= QUIET {
        return false;
    }
    // zeros in front, more than are read
    let mut hz = [0i16; 16 + L_SUBFR];
    hz[16..].copy_from_slice(h);
    for (x, y) in x.into_iter().zip(y) {
        // the samples of each pair the other way round
        let mut xs = [0i32; L_SUBFR / 2];
        for i in 0..4 {
            let v = ld16(at(x, 16 * i));
            st8w(at_mut(&mut xs, 8 * i), _mm256_or_si256(_mm256_srli_epi32::<16>(v), _mm256_slli_epi32::<16>(v)));
        }
        for b in 0..4 {
            let half = _mm256_set1_epi32(1 << 14);
            let (mut e, mut o) = (half, half);
            for (j, &x) in xs[..8 * b + 8].iter().enumerate() {
                let x = _mm256_set1_epi32(x);
                let h: &[i16; 17] = at(&hz, 15 + 16 * b - 2 * j);
                e = _mm256_add_epi32(e, _mm256_madd_epi16(ld16(at(h, 0)), x));
                o = _mm256_add_epi32(o, _mm256_madd_epi16(ld16(at(h, 1)), x));
            }
            st16(at_mut(y, 16 * b), weave(_mm256_srai_epi32::<15>(e), _mm256_srai_epi32::<15>(o)));
        }
    }
    true
}

#[inline]
#[target_feature(enable = "avx2")]
fn residu(a: &[i16; M + 1], x: &[i16], y: &mut [i16]) -> bool {
    if y.len() % 16 != 0 || l1(a) * peak(x) >= QUIET {
        return false;
    }
    // the last tap alone, the others in pairs
    let (first, second) = (_mm256_set1_epi32(two(a[16], 0)), _mm256_set1_epi32(two(0, a[16])));
    let c: [__m256i; 8] = core::array::from_fn(|j| _mm256_set1_epi32(two(a[15 - 2 * j], a[14 - 2 * j])));
    for (b, y) in y.chunks_exact_mut(16).enumerate() {
        let x: &[i16; 32] = at(x, 16 * b);
        let (e, o) = fir16!(_mm256_set1_epi32(1 << 10), x, 0,
            1 c[0], 3 c[1], 5 c[2], 7 c[3], 9 c[4], 11 c[5], 13 c[6], 15 c[7]);
        let v = ld16(at(x, 0));
        let e = _mm256_add_epi32(e, _mm256_madd_epi16(v, first));
        let o = _mm256_add_epi32(o, _mm256_madd_epi16(v, second));
        st16(at_mut(y, 0), weave(_mm256_srai_epi32::<11>(e), _mm256_srai_epi32::<11>(o)));
    }
    true
}

/// `Iir` for x with `y` as its room, and what the sums are at most but for the outputs. `None` if input
/// or memory are too large: the scalar sums saturate at 2^31 after doubling.
#[inline]
#[target_feature(enable = "avx2")]
fn synth<'a>(a: &[i16; M + 1], x: &[i16], mem: &[i16; M], y: &'a mut Pairs) -> Option<(Iir<'a, 16>, i64, i64)> {
    if x.len() % 16 != 0 || x.is_empty() || x.len() > L_SUBFR16K || a[1..].contains(&i16::MIN) {
        return None;
    }
    let a0 = a[0] >> 1;
    let size = l1(&a[1..]);
    let input = a0.unsigned_abs() as i64 * peak(x);
    if size * peak(mem) + input >= QUIET {
        return None;
    }
    let mut f = Iir::new(a, a0, mem, y);
    f.start(at(x, 0));
    Some((f, size, input))
}
/// Whether all outputs were right, and then stores them. Too large an output, or sums
/// that overflowed, show: had the outputs before the first wrong one been small, it
/// would be right.
#[inline]
#[target_feature(enable = "avx2")]
fn finish((f, size, input): &(Iir<16>, i64, i64), x: &mut [i16]) -> bool {
    let right = f.fits() && size * f.peak(x.len()) + input < QUIET;
    if right {
        f.store(x);
    }
    right
}
#[inline]
#[target_feature(enable = "avx2")]
fn syn_filt(a: &[i16; M + 1], x: &mut [i16], mem: &[i16; M]) -> bool {
    let y = &mut room();
    let Some(mut f) = synth(a, x, mem, y) else { return false };
    // the lengths are known where this is inlined, and then only one of the two is left
    if x.len() == L_SUBFR / 2 {
        f.0.run::<{ L_SUBFR / 2 }>(x);
    } else {
        f.0.run::<L_SUBFR>(x);
    }
    finish(&f, x)
}
/// Two of these filters in turns: each waits for its own last output most of the
/// time, and the other one fits in between. x[1] may be the longer one. Says which of them came out right, the others
/// are left as they were.
#[inline]
#[target_feature(enable = "avx2")]
fn syn_filt2(a: [&[i16; M + 1]; 2], x: [&mut [i16]; 2], mem: [&[i16; M]; 2]) -> [bool; 2] {
    let [x0, x1] = x;
    if x0.len() > x1.len() {
        return [false; 2];
    }
    let (y0, y1) = (&mut room(), &mut room());
    match (synth(a[0], x0, mem[0], y0), synth(a[1], x1, mem[1], y1)) {
        (Some(mut f), Some(mut g)) => {
            let next = |x: &[i16], p: usize| if 8 * p + 16 <= x.len() { Some(*at::<8, _>(x, 8 * p + 8)) } else { None };
            for p in 0..x0.len() / 8 {
                f.0.step::<101, false>(2 * p, None);
                g.0.step::<102, false>(2 * p, None);
                f.0.step::<101, true>(2 * p + 1, next(x0, p).as_ref());
                g.0.step::<102, true>(2 * p + 1, next(x1, p).as_ref());
            }
            for p in x0.len() / 8..x1.len() / 8 {
                g.0.step::<103, false>(2 * p, None);
                g.0.step::<103, true>(2 * p + 1, next(x1, p).as_ref());
            }
            [finish(&f, x0), finish(&g, x1)]
        }
        (f, g) => {
            let alone = |f: Option<(Iir<16>, i64, i64)>, x: &mut [i16]| {
                let Some(mut f) = f else { return false };
                f.0.run::<1>(x);
                finish(&f, x)
            };
            [alone(f, x0), alone(g, x1)]
        }
    }
}
/// `syn_filt` for what is too loud for the others: each output has its own bound,
/// the sum of the sizes of its products. Below 2^30 no sum on the way saturates
/// and exact sums will do; else that one output is done step by step. The products
/// with all but the last output are summed one output ahead.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn syn_filt_loud(a: &[i16; M + 1], x: &mut [i16], mem: &[i16; M]) {
    // taps 2.. and the outputs they meet, the newest first
    let taps: [i16; 16] = core::array::from_fn(|i| if i < 15 { a[i + 2] } else { 0 });
    let back: [i16; 16] = core::array::from_fn(|i| if i < 15 { mem[M - 2 - i] } else { 0 });
    let (t, mut u) = (ld16(&taps), ld16(&back));
    // sizes, 32768 as 32767: what that leaves out is added
    let size = |v: __m256i| _mm256_min_epu16(_mm256_abs_epi16(v), _mm256_set1_epi16(i16::MAX));
    let ts = size(t);
    let left_out = l1(&taps) + 16 * 32768;
    let mut y = mem[M - 1] as i64;
    for n in 0..x.len() {
        let sum = sum8(_mm256_madd_epi16(t, u)) as i64;
        // pairs are below 2^31, a sixteenth of eight of them below 2^30
        let s = _mm256_srli_epi32::<4>(_mm256_madd_epi16(ts, size(u)));
        let sizes = (sum8(s) as i64 + 8) * 16 + left_out;
        let input = x[n] as i64 * (a[0] >> 1) as i64;
        let last = a[1] as i64 * y;
        // the next output's history: this one's last output comes in
        u = later1(_mm256_set1_epi16(y as i16), u);
        y = if input.abs() + last.abs() + sizes < QUIET {
            (input - sum - last + 0x800 >> 12).clamp(-32768, 32767)
        } else {
            syn_filt_at(n, a, x, mem) as i64
        };
        x[n] = y as i16;
    }
}

/// Returns how many samples are done: a multiple of 16.
#[inline]
#[target_feature(enable = "avx2")]
fn scale(x: &mut [i16], exp: i16) -> usize {
    let s = Scale::new(exp);
    let n = x.len();
    for x in x.chunks_exact_mut(16) {
        let x = at_mut(x, 0);
        st16(x, s.run(ld16(x)));
    }
    n / 16 * 16
}

/// 2 (x - mu p) = (x * 2^15 - mu * p) / 2^14: the factor of x is taken negative to fit.
/// With all four -32768 the sum of both products wraps, and the difference wraps
/// back. The scalar product saturates where mu and p are both -32768: one unit of 2^16
/// less, which the rounding does not see.
#[inline]
#[target_feature(enable = "avx2")]
fn preemph2(x: &mut [i16; L_SUBFR / 2], mu: i16) {
    let mut p = _mm256_setzero_si256();
    for i in 0..2 {
        let x = at_mut(x, 16 * i);
        let v = ld16(x);
        st16(x, preemph2_16(p, v, mu));
        p = v;
    }
}
/// Sixteen samples of it, behind those in `p`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn preemph2_16(p: __m256i, v: __m256i, mu: i16) -> __m256i {
    let c = _mm256_set1_epi32(two(mu, i16::MIN));
    let half = _mm256_set1_epi32(1 << 13);
    let out = |pairs| _mm256_srai_epi32::<14>(_mm256_sub_epi32(half, _mm256_madd_epi16(pairs, c)));
    weave(out(later1(p, v)), out(v))
}

/// x - gain * y / 2^14, rounded down, saturated.
#[inline]
#[target_feature(enable = "avx2")]
fn updt_tar(x: &Block, y: &Block, gain: i16) -> Block {
    let c = _mm256_set1_epi32(two(1 << 14, -gain));
    let mut r = [0i16; L_SUBFR];
    for i in 0..4 {
        let (u, v) = (ld16(at(x, 16 * i)), ld16(at(y, 16 * i)));
        let out = |pairs| _mm256_srai_epi32::<14>(_mm256_madd_epi16(pairs, c));
        st16(at_mut(&mut r, 16 * i), _mm256_packs_epi32(out(_mm256_unpacklo_epi16(u, v)), out(_mm256_unpackhi_epi16(u, v))));
    }
    r
}

#[inline]
#[target_feature(enable = "avx2")]
fn weight_wsp(a: &[i16; M + 1]) -> [i16; M + 1] {
    let mut r = *a;
    // the factors are positive: nothing saturates
    st16(at_mut(&mut r, 1), _mm256_mulhrs_epi16(ld16(at(a, 1)), ld16(&GAMMA_POWERS)));
    r
}

#[inline]
#[target_feature(enable = "avx2")]
fn ol_corr(w: &[i16], r: &mut [i32; OL_LAGS]) {
    let cur = &w[OL_MAX..];
    for (j, r) in r.iter_mut().enumerate() {
        *r = sat32(dot64(cur, &w[j..][..cur.len()]) * 2);
    }
}
/// Four sums of eight lanes each.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn four_sums(s: [__m256i; 4]) -> __m128i {
    let v = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
    let (a, b) = halves(v);
    _mm_add_epi32(a, b)
}
/// The samples are at most 4095: 128 products fit in 32 bits. Their double may not.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn ol_corr_quiet(w: &[i16], r: &mut [i32; OL_LAGS]) {
    let cur = &w[OL_MAX..];
    // the last two lags once more with the two before them
    for j in (0..OL_LAGS - 4).step_by(4).chain([OL_LAGS - 4]) {
        let mut s = [_mm256_setzero_si256(); 4];
        for (i, c) in cur.chunks_exact(16).enumerate() {
            let c = ld16(at(c, 0));
            let w: &[i16; 19] = at(w, j + 16 * i);
            for (k, s) in s.iter_mut().enumerate() {
                *s = _mm256_add_epi32(*s, _mm256_madd_epi16(c, ld16(at(w, k))));
            }
        }
        let s = _mm256_castsi128_si256(four_sums(s));
        st4w(at_mut(r, j), _mm256_castsi256_si128(adds32(s, s)));
    }
}

/// Both weights are factors on l >> 1, which takes one multiply each.
#[inline]
#[target_feature(enable = "avx2")]
fn ol_best(r: &[i32; OL_LAGS], w1: &[i32; OL_LAGS], w2: Option<&[i32; OL_LAGS]>) -> usize {
    // (l * w) >> 15 in 32 bits
    #[inline]
    #[target_feature(enable = "avx2")]
    fn weigh(l: __m256i, w: &[i32; 8]) -> __m256i {
        let w = _mm256_srli_epi32::<15>(ld8w(w));
        let even = _mm256_srli_epi64::<15>(_mm256_mul_epi32(l, w));
        let odd = _mm256_mul_epi32(_mm256_srli_epi64::<32>(l), _mm256_srli_epi64::<32>(w));
        _mm256_blend_epi32::<0b1010_1010>(even, _mm256_slli_epi64::<17>(odd))
    }
    let mut v = [0i32; OL_LAGS];
    let mut best = _mm256_set1_epi32(i32::MIN);
    for j in (0..96).step_by(8).chain([OL_LAGS - 8]) {
        let mut l = weigh(_mm256_srai_epi32::<1>(ld8w(at(r, j))), at(w1, j));
        if let Some(w2) = w2 {
            l = weigh(l, at(w2, j));
        }
        best = _mm256_max_epi32(best, l);
        st8w(at_mut(&mut v, j), l);
    }
    let m = _mm256_max_epi32(best, _mm256_permute2x128_si256::<1>(best, best));
    let m = _mm256_max_epi32(m, _mm256_shuffle_epi32::<0b01_00_11_10>(m));
    let m = _mm256_max_epi32(m, _mm256_shuffle_epi32::<0b10_11_00_01>(m));
    // the last of equal ones
    let mut j = OL_LAGS - 8;
    loop {
        let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(ld8w(at(&v, j)), m))) as u32;
        if eq != 0 {
            return j + (31 - eq.leading_zeros() as usize);
        }
        if j == 0 {
            return 0;
        }
        j = j.saturating_sub(8);
    }
}

/// `norm_corr_4` for any `next`.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn norm_corr_4_large<const SUMS: bool>(f: &Block, to: &mut Block, xn: &Block, h: &Block, next: &[i16; 4], s: &mut Sums4) {
    norm_corr_4::<SUMS, true>(f, to, xn, h, next, s)
}
/// Four lags in one pass: block by block each excitation is made from the one
/// before without going through memory. Unless `LARGE`, all of `next` are in
/// -2^14..2^14, as nearly always.
#[inline]
#[target_feature(enable = "avx2")]
fn norm_corr_4<const SUMS: bool, const LARGE: bool>(f: &Block, to: &mut Block, xn: &Block, h: &Block, next: &[i16; 4], s: &mut Sums4) {
    let z = _mm256_setzero_si256();
    let (mut xy, mut yy, mut e) = ([z; 4], [z; 4], [z; 4]);
    // (h * g) >> 15 = (h * c) >> 16 + s * h with 2 * g = c + 2^16 * s, |c| <= 2^15
    let c = next.map(|v| _mm256_set1_epi16(v.wrapping_mul(2)));
    let s1 = next.map(|v| _mm256_set1_epi16((v >= 1 << 14) as i16 - (v < -(1 << 14)) as i16));
    // -32768 * -32768 is the one product that saturates: to what -32767 gives
    let least = next.map(|v| _mm256_set1_epi16(if v == i16::MIN { -i16::MAX } else { i16::MIN }));
    for i in 0..4 {
        let (x, h) = (ld16(at(xn, 16 * i)), ld16(at(h, 16 * i)));
        let mut v = ld16(at(f, 16 * i));
        for k in 0..4 {
            if SUMS {
                xy[k] = _mm256_add_epi32(xy[k], _mm256_madd_epi16(x, v));
                yy[k] = add_unsigned(yy[k], _mm256_madd_epi16(v, v));
            }
            let p = if LARGE {
                let h = _mm256_max_epi16(h, least[k]);
                _mm256_add_epi16(_mm256_mulhi_epi16(h, c[k]), _mm256_sign_epi16(h, s1[k]))
            } else {
                _mm256_mulhi_epi16(h, c[k])
            };
            let w = _mm256_adds_epi16(p, later1(e[k], v));
            e[k] = v;
            v = w;
        }
        st16(at_mut(to, 16 * i), v);
    }
    if SUMS {
        let l = four_sums(xy);
        st4w(&mut s.0, _mm_add_epi32(_mm_add_epi32(l, l), _mm_set1_epi32(1)));
        s.1 = yy.map(|y| sum4q(y));
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn pitch_gains_below(pairs: &[i16], gain: i16) -> usize {
    let g = _mm256_set1_epi32((gain as i32) << 16);
    let c = pairs.chunks_exact(16);
    let tail = c.remainder().iter().step_by(2).filter(|&&p| gain > p).count();
    let mut n = _mm256_setzero_si256();
    for p in c {
        n = _mm256_sub_epi32(n, _mm256_cmpgt_epi32(g, _mm256_slli_epi32::<16>(ld16(at(p, 0)))));
    }
    sum8(n) as usize + tail
}

/// Eight pairs at a time. Every factor has 16 bits; the 32-bit sums wrap, like
/// those of the scalar version, so the order of the terms is free.
#[inline]
#[target_feature(enable = "avx2")]
fn gain_search(pairs: &[i16], c: &[(i16, i16); 5], gcode0: i16) -> usize {
    let pair = |a: i16, b: i16| _mm256_set1_epi32(two(a, b));
    // factors of (gp, gc), (gp^2, gp gc) and gc^2 in two parts
    let (ah, bh, ch) = (pair(c[1].0, c[3].0), pair(c[0].0, c[4].0), pair(c[2].0, 0));
    let (al, bl, cl) = (pair(c[1].1, c[3].1), pair(c[0].1, c[4].1), pair(c[2].1, 0));
    let ct = pair(0, c[2].0);
    let g = _mm256_set1_epi16(gcode0);
    let mut min = _mm256_set1_epi32(i32::MAX);
    let mut idx = _mm256_setzero_si256();
    let mut i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let twice = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13));
    for p in pairs.chunks_exact(16) {
        let p = ld16(at(p, 0));
        let a = _mm256_blend_epi16::<0b1010_1010>(p, _mm256_mulhrs_epi16(p, g));
        let b = _mm256_mulhrs_epi16(a, _mm256_shuffle_epi8(a, twice));
        let sq = _mm256_madd_epi16(a, _mm256_blend_epi16::<0b1010_1010>(_mm256_setzero_si256(), a));
        let c = _mm256_or_si256(_mm256_srli_epi32::<15>(sq), _mm256_srli_epi32::<1>(_mm256_slli_epi32::<17>(sq)));
        let sum = |x: __m256i, y: __m256i, z: __m256i| {
            let s = _mm256_add_epi32(_mm256_madd_epi16(a, x), _mm256_madd_epi16(b, y));
            _mm256_slli_epi32::<1>(_mm256_add_epi32(s, _mm256_madd_epi16(c, z)))
        };
        let t = _mm256_srai_epi32::<3>(_mm256_slli_epi32::<1>(_mm256_madd_epi16(c, ct)));
        let l = _mm256_srai_epi32::<12>(_mm256_add_epi32(t, sum(al, bl, cl)));
        let e = _mm256_add_epi32(l, sum(ah, bh, ch));
        let w = _mm256_cmpgt_epi32(min, e);
        idx = _mm256_blendv_epi8(idx, i, w);
        min = _mm256_min_epi32(min, e);
        i = _mm256_add_epi32(i, _mm256_set1_epi32(8));
    }
    // the first of the lanes that hold the least error; from signed to unsigned
    let min = _mm256_xor_si256(min, _mm256_set1_epi32(i32::MIN));
    let least = _mm256_cmpeq_epi32(min, _mm256_set1_epi32(min8u(min) as i32));
    min8u(_mm256_or_si256(idx, _mm256_xor_si256(least, _mm256_set1_epi32(-1)))) as usize
}
