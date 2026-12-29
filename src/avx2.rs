//! AVX2 helpers shared by both codecs. The only pointer-based intrinsics of
//! the crate on x86_64 are the loads and stores here, on array references.

pub(crate) use crate::simd::keep_branch;
use core::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
pub fn ld16(x: &[i16; 16]) -> __m256i {
    // SAFETY: `x` points to 32 readable octets; the load needs no alignment.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld8(x: &[i16; 8]) -> __m128i {
    // SAFETY: `x` points to 16 readable octets.
    unsafe { _mm_loadu_si128(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld4(x: &[i16; 4]) -> __m128i {
    // SAFETY: `x` points to 8 readable octets.
    unsafe { _mm_loadl_epi64(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn st16(x: &mut [i16; 16], v: __m256i) {
    // SAFETY: `x` points to 32 writable octets.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn st8(x: &mut [i16; 8], v: __m128i) {
    // SAFETY: `x` points to 16 writable octets.
    unsafe { _mm_storeu_si128(x.as_mut_ptr().cast(), v) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn st4(x: &mut [i16; 4], v: __m128i) {
    // SAFETY: `x` points to 8 writable octets.
    unsafe { _mm_storel_epi64(x.as_mut_ptr().cast(), v) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld8w(x: &[i32; 8]) -> __m256i {
    // SAFETY: `x` points to 32 readable octets.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld2w(x: &[i32; 2]) -> __m128i {
    // SAFETY: `x` points to 8 readable octets.
    unsafe { _mm_loadl_epi64(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld4w(x: &[i32; 4]) -> __m128i {
    // SAFETY: `x` points to 16 readable octets.
    unsafe { _mm_loadu_si128(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn st8w(x: &mut [i32; 8], v: __m256i) {
    // SAFETY: `x` points to 32 writable octets.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn st4w(x: &mut [i32; 4], v: __m128i) {
    // SAFETY: `x` points to 16 writable octets.
    unsafe { _mm_storeu_si128(x.as_mut_ptr().cast(), v) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld4q(x: &[i64; 4]) -> __m256i {
    // SAFETY: `x` points to 32 readable octets.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn st4q(x: &mut [i64; 4], v: __m256i) {
    // SAFETY: `x` points to 32 writable octets.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld32b(x: &[u8; 32]) -> __m256i {
    // SAFETY: `x` points to 32 readable octets.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn ld16b(x: &[u8; 16]) -> __m128i {
    // SAFETY: `x` points to 16 readable octets.
    unsafe { _mm_loadu_si128(x.as_ptr().cast()) }
}

/// Two values in every lane.
#[inline]
#[target_feature(enable = "avx2")]
pub fn pair_of(x: &[i16; 2]) -> __m256i {
    // SAFETY: `x` points to 4 readable octets; the read needs no alignment.
    _mm256_set1_epi32(unsafe { x.as_ptr().cast::<i32>().read_unaligned() })
}

/// `N` elements of `x` from `o` on.
#[inline(always)]
pub fn at<const N: usize, T>(x: &[T], o: usize) -> &[T; N] {
    x[o..o + N].first_chunk().unwrap()
}
#[inline(always)]
pub fn at_mut<const N: usize, T>(x: &mut [T], o: usize) -> &mut [T; N] {
    x[o..o + N].first_chunk_mut().unwrap()
}

/// Zeros. Of `[0; N]` LLVM makes a call of `memset` from about 500 octets on, which starts so
/// slowly that these stores are done before.
#[inline]
#[target_feature(enable = "avx2")]
pub fn zeros8w<const N: usize>() -> [[i32; 8]; N] {
    let z = ahead4(_mm256_setzero_si256());
    core::array::from_fn(|_| {
        let mut r = [0; 8];
        st8w(&mut r, z);
        r
    })
}
/// The same in 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
pub fn zeros16<const N: usize>() -> [[i16; 16]; N] {
    let z = ahead4(_mm256_setzero_si256());
    core::array::from_fn(|_| {
        let mut r = [0; 16];
        st16(&mut r, z);
        r
    })
}
/// The same in 64 bits.
#[inline]
#[target_feature(enable = "avx2")]
pub fn zeros4q<const N: usize>() -> [[i64; 4]; N] {
    let z = ahead4(_mm256_setzero_si256());
    core::array::from_fn(|_| {
        let mut r = [0; 4];
        st4q(&mut r, z);
        r
    })
}
/// `from` to `to`, likewise without a call of `memcpy`. Their length is a multiple of 16.
#[inline]
#[target_feature(enable = "avx2")]
pub fn copy16(to: &mut [i16], from: &[i16]) {
    for (to, from) in to.chunks_exact_mut(16).zip(from.chunks_exact(16)) {
        st16(at_mut(to, 0), ahead4(ld16(at(from, 0))));
    }
}

/// Two taps side by side, as `madd` wants them.
#[inline(always)]
pub const fn two(a: i16, b: i16) -> i32 {
    a as u16 as i32 | (b as i32) << 16
}

#[inline]
#[target_feature(enable = "avx2")]
pub fn halves(v: __m256i) -> (__m128i, __m128i) {
    (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}
/// Sum of the lanes, wrapping.
#[inline]
#[target_feature(enable = "avx2")]
pub fn sum4(v: __m128i) -> i32 {
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v)))
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn sum8(v: __m256i) -> i32 {
    let (a, b) = halves(v);
    sum4(_mm_add_epi32(a, b))
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn sum4q(v: __m256i) -> i64 {
    let (a, b) = halves(v);
    let v = _mm_add_epi64(a, b);
    _mm_cvtsi128_si64(_mm_add_epi64(v, _mm_unpackhi_epi64(v, v)))
}
/// s + the eight lanes of v as unsigned numbers, in 64 bits.
#[inline]
#[target_feature(enable = "avx2")]
pub fn add_unsigned(s: __m256i, v: __m256i) -> __m256i {
    let even = _mm256_blend_epi32::<0b1010_1010>(v, _mm256_setzero_si256());
    _mm256_add_epi64(s, _mm256_add_epi64(even, _mm256_srli_epi64::<32>(v)))
}
/// Smallest lane, unsigned.
#[inline]
#[target_feature(enable = "avx2")]
pub fn min8u(v: __m256i) -> u32 {
    let (a, b) = halves(v);
    let m = _mm_min_epu32(a, b);
    let m = _mm_min_epu32(m, _mm_shuffle_epi32::<0b01_00_11_10>(m));
    _mm_cvtsi128_si32(_mm_min_epu32(m, _mm_shuffle_epi32::<0b10_11_00_01>(m))) as u32
}
/// Largest lane, unsigned.
#[inline]
#[target_feature(enable = "avx2")]
pub fn max16u(v: __m256i) -> u16 {
    let (a, b) = halves(v);
    // the smallest of the complements
    let m = _mm_xor_si128(_mm_max_epu16(a, b), _mm_set1_epi16(-1));
    !(_mm_cvtsi128_si32(_mm_minpos_epu16(m)) as u16)
}

/// Sum of x[i]^2, exact.
#[inline]
#[target_feature(enable = "avx2")]
pub fn energy(x: &[i16]) -> i64 {
    let mut s = _mm256_setzero_si256();
    let c = x.chunks_exact(16);
    let tail: i64 = c.remainder().iter().map(|&v| (v as i32 * v as i32) as i64).sum();
    for x in c {
        let v = ld16(at(x, 0));
        // two squares: at most 2^31, right as an unsigned number
        s = add_unsigned(s, _mm256_madd_epi16(v, v));
    }
    sum4q(s) + tail
}

/// Sum of x[i] * y[i], exact; both of the same length.
#[inline]
#[target_feature(enable = "avx2")]
pub fn dot64(x: &[i16], y: &[i16]) -> i64 {
    let mut s = _mm256_setzero_si256();
    let (cx, cy) = (x.chunks_exact(16), y.chunks_exact(16));
    let n = cx.len().min(cy.len()) as i64;
    let tail: i64 = cx.remainder().iter().zip(cy.remainder()).map(|(&a, &b)| (a as i32 * b as i32) as i64).sum();
    // two products are in -2^31 + 2^16 ..= 2^31: with this added they are
    // unsigned numbers of 32 bits
    const UP: i32 = i32::MAX;
    for (a, b) in cx.zip(cy) {
        let p = _mm256_madd_epi16(ld16(at(a, 0)), ld16(at(b, 0)));
        s = add_unsigned(s, _mm256_add_epi32(p, _mm256_set1_epi32(UP)));
    }
    sum4q(s) - 8 * n * UP as i64 + tail
}

/// Sixteen outputs from the sums of the even and of the odd ones, which are
/// right shifted by now; saturated.
#[inline]
#[target_feature(enable = "avx2")]
pub fn weave(even: __m256i, odd: __m256i) -> __m256i {
    let v = _mm256_packs_epi32(even, odd);
    // per half: e e e e o o o o -> e o e o e o e o
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
    _mm256_shuffle_epi8(v, order)
}

/// x, moved by one sample towards later ones: sample -1 comes from the top of
/// `before`.
#[inline]
#[target_feature(enable = "avx2")]
pub fn later1(before: __m256i, x: __m256i) -> __m256i {
    _mm256_alignr_epi8::<14>(x, _mm256_permute2x128_si256::<0x21>(before, x))
}
/// x, moved by one towards earlier ones: sample 16 is the first of `after`.
#[inline]
#[target_feature(enable = "avx2")]
pub fn earlier1(x: __m256i, after: __m256i) -> __m256i {
    _mm256_alignr_epi8::<2>(_mm256_permute2x128_si256::<0x21>(x, after), x)
}
/// The products x * c in 32 bits: lanes 0..4 and 8..12, then the others, as
/// `packs` puts them back in order.
#[inline]
#[target_feature(enable = "avx2")]
pub fn wide_mul(x: __m256i, c: __m256i) -> (__m256i, __m256i) {
    let (l, h) = (_mm256_mullo_epi16(x, c), _mm256_mulhi_epi16(x, c));
    (_mm256_unpacklo_epi16(l, h), _mm256_unpackhi_epi16(l, h))
}
/// `x`, worked out before what is done with it: a sum in a recursion stays in the
/// order written.
#[inline(always)]
pub fn ahead(mut x: i64) -> i64 {
    // SAFETY: an empty instruction sequence; `x` stays as it is.
    unsafe { core::arch::asm!("/* {0:r} */", inlateout(reg) x, options(pure, nomem, nostack, preserves_flags)) }
    x
}
/// The same for a vector.
#[inline]
#[target_feature(enable = "avx2")]
pub fn ahead4(mut x: __m256i) -> __m256i {
    // SAFETY: as above.
    unsafe { core::arch::asm!("/* {0} */", inlateout(ymm_reg) x, options(pure, nomem, nostack, preserves_flags)) }
    x
}
/// `v`, as something the compiler knows nothing about.
#[inline]
#[target_feature(enable = "avx2")]
pub fn first(mut v: __m128i) -> __m128i {
    // SAFETY: an empty instruction sequence; hands `v` back as it is.
    unsafe { core::arch::asm!("/* {0} */", inout(xmm_reg) v, options(pure, nomem, nostack, preserves_flags)) }
    v
}
/// x + y, saturated.
#[inline]
#[target_feature(enable = "avx2")]
pub fn adds32(x: __m256i, y: __m256i) -> __m256i {
    let s = _mm256_add_epi32(x, y);
    // both of one sign and the sum of the other
    let over = _mm256_andnot_si256(_mm256_xor_si256(x, y), _mm256_xor_si256(x, s));
    let rail = _mm256_xor_si256(_mm256_srai_epi32::<31>(x), _mm256_set1_epi32(i32::MAX));
    pick32(over, rail, s)
}
/// x - y, saturated.
#[inline]
#[target_feature(enable = "avx2")]
pub fn subs32(x: __m256i, y: __m256i) -> __m256i {
    let s = _mm256_sub_epi32(x, y);
    let over = _mm256_and_si256(_mm256_xor_si256(x, y), _mm256_xor_si256(x, s));
    let rail = _mm256_xor_si256(_mm256_srai_epi32::<31>(x), _mm256_set1_epi32(i32::MAX));
    pick32(over, rail, s)
}
/// a where the lane of m is negative, else b.
#[inline]
#[target_feature(enable = "avx2")]
pub fn pick32(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
    _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(b), _mm256_castsi256_ps(a), _mm256_castsi256_ps(m)))
}
/// x * 2^exp, rounded and saturated, for `exp` in -16..=15: how to multiply or
/// shift.
#[derive(Clone, Copy)]
pub struct Scale {
    left: bool,
    n: __m128i,
    c: __m256i,
}
impl Scale {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn new(exp: i16) -> Self {
        let right = (-exp).clamp(1, 16) as u32;
        // 2^15 / 2^right; nothing is left after 16
        let c = _mm256_set1_epi16(((1i32 << 15) >> right) as i16);
        Self { left: exp >= 0, n: _mm_cvtsi32_si128(exp.clamp(0, 15) as i32), c }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn run(&self, x: __m256i) -> __m256i {
        if self.left {
            let r = _mm256_sll_epi16(x, self.n);
            let same = _mm256_cmpeq_epi16(_mm256_sra_epi16(r, self.n), x);
            let rail = _mm256_xor_si256(_mm256_srai_epi16::<15>(x), _mm256_set1_epi16(i16::MAX));
            _mm256_blendv_epi8(rail, r, same)
        } else {
            _mm256_mulhrs_epi16(x, self.c)
        }
    }
}

/// code * gain_code + e * gain_pit, rounded, as `mix_exc` makes it: the first
/// product, times 64, saturates by itself, and so does the sum. `gain_pit` is not
/// -32768.
#[derive(Clone, Copy)]
pub struct Mix {
    code: __m256i,
    pit: __m256i,
}
impl Mix {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn new(gain_code: i16, gain_pit: i16) -> Self {
        Self { code: _mm256_set1_epi16(gain_code), pit: _mm256_set1_epi16(gain_pit) }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn run(&self, e: __m256i, c: __m256i) -> __m256i {
        let (cl, ch) = wide_mul(c, self.code);
        let (el, eh) = wide_mul(e, self.pit);
        // all in halves, so that the sum, two numbers up to 2^30, fits. The
        // positive rail 2^31 - 1 is half a unit less than 2^30: with the
        // rounding the same as a whole one.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn half(c: __m256i, e: __m256i) -> __m256i {
            const LIM: i32 = 1 << 25;
            let railed = _mm256_cmpgt_epi32(c, _mm256_set1_epi32(LIM - 1));
            let c = _mm256_max_epi32(_mm256_min_epi32(c, _mm256_set1_epi32(LIM)), _mm256_set1_epi32(-LIM));
            let s = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32::<5>(c), railed), e);
            _mm256_srai_epi32::<14>(_mm256_add_epi32(s, _mm256_set1_epi32(1 << 13)))
        }
        _mm256_packs_epi32(half(cl, el), half(ch, eh))
    }
}

/// exc = code * gain_code + exc * gain_pit; returns the OR of the magnitudes.
#[inline]
#[target_feature(enable = "avx2")]
pub fn mix_exc(exc: &mut [i16; 64], code: &[i16; 64], gain_code: i16, gain_pit: i16) -> i32 {
    let g = Mix::new(gain_code, gain_pit);
    let mut m = _mm256_setzero_si256();
    for i in 0..4 {
        let e = at_mut(exc, 16 * i);
        let v = g.run(ld16(e), ld16(at(code, 16 * i)));
        st16(e, v);
        // |-32768| counts as 32767
        m = _mm256_or_si256(m, _mm256_min_epu16(_mm256_abs_epi16(v), _mm256_set1_epi16(i16::MAX)));
    }
    or16(m)
}
/// OR of the lanes.
#[inline]
#[target_feature(enable = "avx2")]
pub fn or16(m: __m256i) -> i32 {
    let (a, b) = halves(m);
    let m = _mm_or_si128(a, b);
    let w = _mm_cvtsi128_si64(_mm_or_si128(m, _mm_unpackhi_epi64(m, m))) as u64;
    let w = w | w >> 32;
    ((w | w >> 16) & 0xffff) as i32
}

/// x[i] -= mu * x[i - 1], from `x[-1]` = 0; `mu` is not -32768.
#[inline]
#[target_feature(enable = "avx2")]
pub fn preemph(x: &mut [i16; 64], mu: i16) {
    // round(x * 2^16 - 2 mu p) = x + round(-mu p / 2^15), saturated
    let mu = _mm256_set1_epi16(-mu);
    let mut p = _mm256_setzero_si256();
    for i in 0..4 {
        let x = at_mut(x, 16 * i);
        let v = ld16(x);
        st16(x, _mm256_adds_epi16(v, _mm256_mulhrs_epi16(later1(p, v), mu)));
        p = v;
    }
}

/// Even and odd outputs of a FIR over sixteen places: `$k` and `$k + 1` are the
/// taps of a pair, `$c` its factors. `$x` is a slice, `$o` where output 0 starts.
macro_rules! fir16 {
    ($start:expr, $x:expr, $o:expr, $($k:literal $c:expr),*) => {{
        let (mut even, mut odd) = ($start, $start);
        $(
            let c = $c;
            even = _mm256_add_epi32(even, _mm256_madd_epi16(ld16(at($x, $o + $k)), c));
            odd = _mm256_add_epi32(odd, _mm256_madd_epi16(ld16(at($x, $o + $k + 1)), c));
        )*
        (even, odd)
    }};
}
pub(crate) use fir16;

/// Sixteen samples from each place in `lo` and `hi` on, one after the other: from
/// 2i + `ODD` on in `[i][0]`, and from the next one in `[i][1]`. Loads from an array just
/// written would do too, but each that takes in two of its stores waits until both are
/// in the cache.
#[inline]
#[target_feature(enable = "avx2")]
pub fn windows<const ODD: bool>(lo: __m256i, hi: __m256i) -> [[__m256i; 2]; 8] {
    let mid = _mm256_permute2x128_si256::<0x21>(lo, hi);
    macro_rules! at {
        ($($o:literal)*) => { [$( {
            if $o < 16 { _mm256_alignr_epi8::<{ $o % 16 }>(mid, lo) } else if $o < 32 { _mm256_alignr_epi8::<{ $o % 16 }>(hi, mid) } else { hi }
        } ),*] };
    }
    if ODD {
        [at!(2 4), at!(6 8), at!(10 12), at!(14 16), at!(18 20), at!(22 24), at!(26 28), at!(30 32)]
    } else {
        [at!(0 2), at!(4 6), at!(8 10), at!(12 14), at!(16 18), at!(20 22), at!(24 26), at!(28 30)]
    }
}

/// The 31-tap band pass 6-7 kHz, 30 samples of history in x.
#[inline]
#[target_feature(enable = "avx2")]
pub fn band_pass(out: &mut [i16; 80], x: &[i16; 110]) {
    for i in 0..5 {
        st16(at_mut(out, 16 * i), band_pass16(at(x, 16 * i)));
    }
}
/// Sixteen outputs of it. Taps 7 and 23 are zero, which makes pairs out of the others.
#[inline]
#[target_feature(enable = "avx2")]
pub fn band_pass16(x: &[i16; 46]) -> __m256i {
    use crate::tables::ENC_FIR_6K_7K as F;
    const { assert!(F[7] == 0 && F[23] == 0) };
    let c: [__m256i; 16] = core::array::from_fn(|i| {
        let k = PAIRS[i];
        _mm256_set1_epi32(two(F[k], F[k + 1]))
    });
    /// First taps of the pairs: 7 is in the fourth, 23 in the last two of its kind.
    const PAIRS: [usize; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 23, 25, 27, 29];
    let (e, o) = fir16!(_mm256_set1_epi32(0x4000), x, 0,
        0 c[0], 2 c[1], 4 c[2], 6 c[3], 8 c[4], 10 c[5], 12 c[6], 14 c[7], 16 c[8], 18 c[9], 20 c[10], 22 c[11],
        23 c[12], 25 c[13], 27 c[14], 29 c[15]);
    // truncated to 16 bits, as in the C
    weave15(e, o)
}
/// The bits 15 to 30 of the sums of the even and of the odd outputs.
#[inline]
#[target_feature(enable = "avx2")]
pub fn weave15(even: __m256i, odd: __m256i) -> __m256i {
    _mm256_blend_epi16::<0b1010_1010>(_mm256_srli_epi32::<15>(even), _mm256_slli_epi32::<1>(odd))
}

/// Largest lane, unsigned.
#[inline]
#[target_feature(enable = "avx2")]
pub fn max8u(v: __m256i) -> u32 {
    !min8u(_mm256_xor_si256(v, _mm256_set1_epi32(-1)))
}
/// Eight steps of y = (f + `A1` * y1 + `A2` * y2) >> 13, f with the rounding. State:
/// y1 and `A2` * y2.
#[inline(always)]
pub fn recurse<const A1: i64, const A2: i64>((mut y1, mut known): (i64, i64), f: &[i64; 8], y: &mut [i32; 8]) -> (i64, i64) {
    for (f, y) in f.iter().zip(y) {
        let l = (known.wrapping_add(*f)).wrapping_add(y1.wrapping_mul(A1)) >> 13;
        known = y1.wrapping_mul(A2);
        y1 = l;
        *y = l as i32;
    }
    (y1, known)
}
