//! `Levinson` in NEON. A row waits for the reflection coefficient k of the row
//! before in two ways, through the coefficients and through the prediction
//! error, so both are written for few steps from k to k.

use super::front_neon::ld32x4;
use super::lpc::K_MAX;
use crate::dec::kernels::M;
use crate::neon::*;
use crate::simd::keep_branch;
use core::arch::aarch64::*;

/// `lpc::Residual` with whole numbers for its hi:lo pairs: for x = xh * 2^15 + xl
/// and any y, xh * y + floor(xl * y / 2^15) = floor(x * y / 2^15). A quotient that
/// saturates or wraps there clears `sound`.
struct Residual {
    /// The prediction error over 2, from 2^29 to 2^30.
    alpha: u64,
    /// About 2^58 / alpha, as `div_32` has it before its last product.
    inverse: u64,
    /// By how much to shift a quotient: 2 and how far alpha has been normalised.
    shift: u32,
    sound: bool,
}
impl Residual {
    #[inline(always)]
    fn new(alpha: u64, shift: u32, sound: bool) -> Self {
        // `alpha` has that bit
        let n = (0x3fff << 15) / ((alpha >> 15) as u32 | 0x4000);
        let e = ((1 << 30) - 1u64).wrapping_sub((alpha * n as u64) >> 15);
        Self { alpha, inverse: e.wrapping_mul(n as u64) >> 15, shift, sound }
    }
    /// The reflection coefficient -t / alpha, for an even t: takes t / 2, and
    /// gives k and k / 2, each for what it is one step to.
    #[inline(always)]
    fn reflection(&mut self, t: i64) -> [i32; 2] {
        let n = t.unsigned_abs();
        let q = (n.wrapping_mul(self.inverse >> 15) >> 15) + (((n >> 15) * (self.inverse & 0x7fff)) >> 15);
        // Below 1. So q is 0 where the shift is past 30, and where t / 2 is past 2^30
        // k is past `K_MAX`, here as there.
        self.sound &= q >> (30 - self.shift.min(30)) == 0;
        let q = if t > 0 { q.wrapping_neg() } else { q } as i32;
        [q.wrapping_shl(self.shift + 1), q.wrapping_shl(self.shift)]
    }
    /// alpha * (1 - k^2), for a k up to `K_MAX`: that leaves more than 0
    #[inline(always)]
    fn shrink(&self, [k, half]: [i32; 2]) -> Self {
        let (h, l) = (k >> 16, half & 0x7fff);
        let mut u = (1 << 30) - 1 - h * h - 2 * ((h * l) >> 15);
        if h == -1 {
            // the only h with a square, as `mul_32` has it, that may be negative
            keep_branch();
            u = (1 << 30) - 1 - (1 + 2 * ((-l) >> 15)).abs();
        }
        let u = u as u32 as u64;
        let t = ((self.alpha * (u >> 15)) >> 15) + (((self.alpha >> 15) * (u & 0x7fff)) >> 15);
        let zeros = (t as u32).leading_zeros();
        Self::new((((t as u32) << (zeros & 31)) >> 2) as u64, self.shift + zeros.wrapping_sub(2), self.sound)
    }
}

/// Half of `mul_32` of (h:l) with both halves of v: h and l stand in the upper
/// halves of their lanes, v is h * 2^15 + l.
#[inline]
#[target_feature(enable = "neon")]
fn half_mul(h: int32x4_t, l: int32x4_t, v: int32x4_t) -> [int32x4_t; 2] {
    [vqdmulhq_s32(h, v), vqdmulhq_s32(l, vshrq_n_s32::<15>(v))]
}
#[inline]
#[target_feature(enable = "neon")]
fn backwards(x: int32x4_t) -> int32x4_t {
    let x = vrev64q_s32(x);
    vextq_s32::<2>(x, x)
}
#[inline(always)]
fn half(r: (i16, i16)) -> i64 {
    ((r.0 as i64) << 15) + r.1 as i64
}
/// The scalar recursion, a row at a time. Coefficients are kept halved, which
/// drops the bit that is always 0.
pub(super) struct Rows<'a> {
    r: &'a [(i16, i16); M + 1],
    /// r[1..] backwards; what is behind r[1] meets zeros.
    rh: [i32; 2 * M],
    rl: [i32; 2 * M],
    rest: Residual,
    /// a[1..]
    a: [int32x4_t; 4],
    top: int32x4_t,
    worst: int32x4_t,
    state: State,
}
#[derive(PartialEq)]
enum State {
    Going,
    /// An unstable filter, if the sums so far are true.
    Unstable,
    Unfit,
}
impl<'a> Rows<'a> {
    /// With the first row done.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn new(r: &'a [(i16, i16); M + 1]) -> Self {
        let (mut rh, mut rl) = ([0i32; 2 * M], [0i32; 2 * M]);
        for (j, r) in r[1..].iter().enumerate() {
            rh[M - 1 - j] = (r.0 as i32) << 16;
            rl[M - 1 - j] = (r.1 as i32) << 16;
        }
        let zero = vdupq_n_s32(0);
        let fit = r[0].0 >= 0x4000;
        let mut rest = Residual::new(if fit { half(r[0]) as u64 } else { 1 << 29 }, 2, true);
        let k = rest.reflection(if fit { half(r[1]) } else { 0 });
        rest = rest.shrink(k);
        let a = [vsetq_lane_s32::<0>(k[0] >> 5, zero), zero, zero, zero];
        Self { r, rh, rl, rest, a, top: zero, worst: zero, state: if fit { State::Going } else { State::Unfit } }
    }
    /// Row i, 2 to 16, in three parts; its coefficients fill `N` vectors. The first: a[1..]
    /// with r[i - 1], r[i - 2], ...
    ///
    /// # Safety
    /// For a CPU with NEON, all three. Not declared so, as then they could not always be
    /// inlined: a call among the steps of the filter bank would store all these work on.
    #[inline(always)]
    pub(super) unsafe fn product<const N: usize>(&mut self, i: usize) -> i64 {
        if self.state != State::Going {
            return 0;
        }
        let (rh, rl): (&[i32; 16], &[i32; 16]) =
            (self.rh[M + 1 - i..][..16].first_chunk().unwrap(), self.rl[M + 1 - i..][..16].first_chunk().unwrap());
        // SAFETY: as above.
        unsafe {
            let p: [_; N] = core::array::from_fn(|v| half_mul(ld32x4(&rh[4 * v..]), ld32x4(&rl[4 * v..]), self.a[v]));
            let p = p.map(|[p, q]| vaddq_s32(p, q));
            let (mut sum, mut size) = (p[0], vshrq_n_s32::<4>(vabsq_s32(p[0])));
            if N > 1 {
                sum = vaddq_s32(sum, p[1 % N]);
            }
            if N == 3 {
                sum = vaddq_s32(sum, p[2 % N]);
            }
            if N == 4 {
                sum = vaddq_s32(sum, vaddq_s32(p[2 % N], p[3 % N]));
            }
            for &p in &p[1..] {
                size = vsraq_n_s32::<4>(size, vabsq_s32(p));
            }
            self.worst = vmaxq_s32(self.worst, vpaddq_s32(size, size));
            (vaddlvq_s32(sum) << 4) + half(self.r[i])
        }
    }
    /// The second: from the sum the reflection coefficient.
    #[inline(always)]
    pub(super) fn coefficient(&mut self, sum: i64) -> [i32; 2] {
        if self.state != State::Going {
            return [0; 2];
        }
        let k = self.rest.reflection(sum);
        if (k[0] >> 16).abs() > K_MAX as i32 {
            self.state = State::Unstable;
            return k;
        }
        self.rest = self.rest.shrink(k);
        k
    }
    /// The third: the new coefficients, a[j] + k * a[i - j]. With a[0] = 1 the last one,
    /// where there was none before, is k. `i` should be known when this is compiled.
    ///
    /// # Safety
    /// As for the first.
    #[inline(always)]
    pub(super) unsafe fn update<const N: usize>(&mut self, i: usize, k: [i32; 2]) {
        if self.state != State::Going {
            return;
        }
        // SAFETY: as above.
        unsafe {
            let (kh, kl) = (vdupq_n_s32(k[0] & -1 << 16), vdupq_n_s32((k[1] & 0x7fff) << 16));
            // a[4 w - 4..4 w] backwards, but for w = 0: a[0] and zeros
            let one = vsetq_lane_s32::<0>(1 << 26, vdupq_n_s32(0));
            let back: [_; N] = core::array::from_fn(|w| if w == 0 { one } else { backwards(self.a[w - 1]) });
            let last = backwards(self.a[N - 1]);
            let up = |w: usize| if w < N { back[w] } else { last };
            for v in 0..N {
                let w = N - 1 - v;
                let y = match i % 4 {
                    1 => up(w),
                    2 => vextq_s32::<3>(up(w + 1), up(w)),
                    3 => vextq_s32::<2>(up(w + 1), up(w)),
                    _ => vextq_s32::<1>(up(w + 1), up(w)),
                };
                let [p, q] = half_mul(kh, kl, y);
                self.a[v] = vaddq_s32(vaddq_s32(self.a[v], p), q);
                self.top = vmaxq_s32(self.top, vabsq_s32(self.a[v]));
            }
        }
    }
    /// `lpc::levinson`; `None` if a sum could have saturated.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn end(self) -> Option<Option<[i16; M + 1]>> {
        if self.state == State::Unfit || !(self.rest.sound && quiet(self.worst, self.top)) {
            return None;
        }
        if self.state == State::Unstable {
            return Some(None);
        }
        let mut out = [4096; M + 1];
        let [a0, a1, a2, a3] = self.a.map(|a| vshlq_n_s32::<2>(a));
        st8(at_mut(&mut out, 1), vqrshrn_high_n_s32::<16>(vqrshrn_n_s32::<16>(a0), a1));
        st8(at_mut(&mut out, 9), vqrshrn_high_n_s32::<16>(vqrshrn_n_s32::<16>(a2), a3));
        Some(Some(out))
    }
}
/// Did no sum of `levinson` leave 32 bits? Two lanes of `worst`: the largest sums
/// of half the |p| / 16 each, each rounded down; twice the sum of all |p| has to
/// stay below 2^31. `top`: the largest halved coefficient, below 2^30.
#[inline]
#[target_feature(enable = "neon")]
fn quiet(worst: int32x4_t, top: int32x4_t) -> bool {
    vgetq_lane_s32::<0>(worst) as i64 + vgetq_lane_s32::<1>(worst) as i64 <= (1 << 26) - 16 && vmaxvq_s32(top) < 1 << 30
}
