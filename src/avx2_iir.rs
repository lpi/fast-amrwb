//! 1/A(z) with 16-bit outputs in AVX2, for both codecs.

use crate::avx2::*;
use core::arch::x86_64::*;

/// Samples the longest signal has, and those before it that the filter reads.
const MAX: usize = 80;
const PAST: usize = 20;
/// Room for pairs of samples as one number each, those before the signal first.
pub type Pairs = [i32; (PAST + MAX) / 2];
#[inline(always)]
pub fn room() -> Pairs {
    [0; (PAST + MAX) / 2]
}

/// For the pair p + 1 before a block of four outputs: what its samples are worth to
/// each of them, b[i + 2p + 2] and b[i + 2p + 1] for output i.
#[inline]
#[target_feature(enable = "avx2")]
pub fn pair_columns<const P: usize>(b: &[i16; 32]) -> [__m128i; P] {
    core::array::from_fn(|p| {
        let c: [i16; 8] = core::array::from_fn(|i| b[i / 2 + 2 * p + 2 - i % 2]);
        ld8(&c)
    })
}
/// -a[1..=n], zeros around.
#[inline(always)]
pub fn negated(a: &[i16], n: usize) -> [i16; 32] {
    core::array::from_fn(|k| if k > 0 && k <= n { a[k].wrapping_neg() } else { 0 })
}

/// y[n] = (S + 2^11) >> 12 with S = x[n] * a0 - sum of a[k] * y[n - k], k = 1..=`N`
/// (16 or 20), four outputs a step, as long as no output leaves 16 bits. Every S,
/// the rounding in, has to be below 2^31 in size; what is in between may wrap.
///
/// The outputs 0 and 1 of a block have their sums in one 64-bit register, 2 and 3 in
/// another, so that one multiplication serves two taps. The lower sum is kept 2^31
/// too large: never negative, it takes nothing from the upper one. What the outputs
/// 5 and more before a block add comes from vectors, a block ahead: for a pair of blocks
/// at once, and for the second one the rest a block later.
pub struct Iir<'a, const N: usize> {
    /// Pairs of outputs from 5 to `N` back, and those from 9 back for the next block.
    t: [__m256i; 8],
    /// Taps k and k + 1; no tap 0.
    q: [i64; 7],
    k: [i64; 2],
    a0: __m256i,
    /// The sums of the next block to come, and part of those of the one after.
    s: __m128i,
    then: __m128i,
    /// The last four outputs.
    p: [i64; 4],
    bad: i64,
    // not in here, so that the filter can be handed on without a copy
    y: &'a mut Pairs,
}
/// What the lower outputs, taken from the sums as they are, have too much.
const OVER: i64 = 1 << (31 - 12);

impl<'a, const N: usize> Iir<'a, N> {
    /// `mem`: the last outputs. `start` has to follow. No tap is -32768. `y` may
    /// hold anything.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn new(a: &[i16], a0: i16, mem: &[i16; N], y: &'a mut Pairs) -> Self {
        const { assert!(N == 16 || N == 20) };
        let t: [__m128i; 10] = pair_columns(&negated(a, N));
        let c = |k: usize| if k > 0 { -(a[k] as i64) } else { 0 };
        let q: [i64; 7] = core::array::from_fn(|k| c(k) + (c(k + 1) << 32));
        let mut p: [i64; 4] = core::array::from_fn(|i| mem[N - 4 + i] as i64);
        (p[0], p[2]) = (p[0] + OVER, p[2] + OVER);
        for (y, m) in y[(PAST - N) / 2..].iter_mut().zip(mem.chunks_exact(2)) {
            *y = two(m[0], m[1]);
        }
        Self {
            t: core::array::from_fn(|i| _mm256_set_m128i(if i < 6 { t[i + 4] } else { _mm_setzero_si128() }, t[i + 2])),
            q,
            k: [q[4] + q[2] + q[0], q[6] + q[4] + q[2] + q[0]].map(|q| q.wrapping_mul(-OVER)),
            a0: _mm256_set1_epi32(a0 as u16 as i32),
            s: _mm_setzero_si128(),
            then: _mm_setzero_si128(),
            p,
            bad: 0,
            y,
        }
    }
    /// `x`: the first eight inputs.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn start(&mut self, x: &[i16; 8]) {
        (self.s, self.then) = halves(self.past(0, x));
    }
    /// What the outputs up to the fifth before block b, and the inputs, give to it and
    /// to the block after it.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn past(&self, b: usize, x: &[i16; 8]) -> __m256i {
        let y: &[i32; 8] = at(&self.y[..], 2 * b);
        // rounding, and 2^31 on the lower sums
        let round = _mm256_set1_epi64x(0x800_8000_0800);
        let mut s = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu16_epi32(ld8(x)), self.a0), round);
        for p in (0..N / 2 - 2).rev() {
            s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_set1_epi32(y[7 - p]), self.t[p]));
        }
        s
    }
    /// The rest for block b, the second of a pair: the outputs 5 to 8 before it.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn rest(&self, b: usize) -> __m128i {
        let y: &[i32; 2] = at(&self.y[..], 2 * b + 6);
        let part = |p: usize| _mm_madd_epi16(_mm_set1_epi32(y[1 - p]), _mm256_castsi256_si128(self.t[p]));
        _mm_add_epi32(_mm_add_epi32(self.then, part(1)), part(0))
    }
    /// Block b, with `ODD` the second of a pair; `x`: the inputs of the pair after it, if
    /// there is one. `SITE` is another
    /// number for each call in the source: a function with a single call is always inlined,
    /// and this one has to be, or its state goes through memory at every step.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn step<const SITE: usize, const ODD: bool>(&mut self, b: usize, x: Option<&[i16; 8]>) {
        let r = [_mm_cvtsi128_si64(self.s), _mm_extract_epi64::<1>(self.s)];
        if !ODD {
            self.s = self.rest(b + 1);
        } else if let Some(x) = x {
            (self.s, self.then) = halves(self.past(b + 1, x));
        }
        let (q, k, p) = (&self.q, &self.k, self.p);
        // the newest output last: each waits for the one before
        let mac = |s: i64, k: usize, y: i64| ahead(s.wrapping_add(q[k].wrapping_mul(y)));
        let lower = |r: i64| (r as u32 >> 12) as i64;
        // two outputs, next to each other
        let pair = |r: i64| (r as u64 >> 12 & 0xffff | r as u64 >> 28 & 0xffff_0000) as i32;
        let r0 = mac(mac(mac(mac(r[0].wrapping_add(k[0]), 4, p[0]), 3, p[1]), 2, p[2]), 1, p[3]);
        let y0 = lower(r0);
        let r0 = mac(r0, 0, y0);
        let y1 = r0 >> 44;
        let r2 = mac(mac(mac(r[1].wrapping_add(k[1]), 6, p[0]), 5, p[1]), 4, p[2]);
        let r2 = mac(mac(mac(r2, 3, p[3]), 2, y0), 1, y1);
        let y2 = lower(r2);
        let r2 = mac(r2, 0, y2);
        self.p = [y0, y1, y2, r2 >> 44];
        // 28 bits or out of range. The lower sum carries when it is right
        const RANGE: i64 = 0x7ff_ffff_8800_0000;
        self.bad |= r0.wrapping_add(RANGE) | r2.wrapping_add(RANGE);
        (self.y[PAST / 2 + 2 * b], self.y[PAST / 2 + 2 * b + 1]) = (pair(r0), pair(r2));
    }
    /// All steps for x, whose length is a multiple of eight. `LEN`: as `SITE`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn run<const LEN: usize>(&mut self, x: &[i16]) {
        let pairs = x.len() / 8;
        for p in 0..pairs {
            self.step::<LEN, false>(2 * p, None);
            self.step::<LEN, true>(2 * p + 1, if p + 1 < pairs { Some(at(x, 8 * p + 8)) } else { None });
        }
    }
    /// Did all outputs fit in 16 bits?
    #[inline(always)]
    pub fn fits(&self) -> bool {
        self.bad as u64 & 0xf000_0000_f000_0000 == 0
    }
    /// The outputs from 16 i on.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn sixteen(&self, i: usize) -> __m256i {
        ld8w(at(&self.y[..], PAST / 2 + 8 * i))
    }
    /// The first outputs, a multiple of 16.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn store(&self, x: &mut [i16]) {
        for (i, x) in x.chunks_exact_mut(16).enumerate() {
            st16(at_mut(x, 0), self.sixteen(i));
        }
    }
    /// The largest of the first n outputs, a multiple of 16.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn peak(&self, n: usize) -> i64 {
        let mut m = _mm256_setzero_si256();
        for i in 0..n / 16 {
            m = _mm256_max_epu16(m, _mm256_abs_epi16(self.sixteen(i)));
        }
        max16u(m) as i64
    }
}
