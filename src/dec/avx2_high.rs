//! `wb_syn_filt` for the four subframes of a frame at once, one lane each, in AVX2.
//!
//! A subframe starts from the last outputs of the one before it, which are not
//! there yet. But the filter forgets: the taps are weighted by 0.6^k (0.9^k for 6.60), and two runs
//! over the same input soon round to the same outputs, whatever they started from.
//! From as many equal outputs in a row as there are taps on they are the same for good. So all four start
//! from what the last frame left, and again from the ends that this gave, until
//! nothing changes any more. After pass n the first n subframes are right in any
//! case. (The idea is that of neon_high.rs.)

use super::avx2_synth::low_pass16;
use super::kernels::*;
use super::FRAME;
use crate::avx2::*;
use core::arch::x86_64::*;

/// Pairs of outputs, and those before the first.
const PAIRS: usize = L_SUBFR16K / 2;
const PAST: usize = M16K / 2;

/// `v`, worked out before what follows: the compiler may not change the order of a
/// sum, where what is known last comes last.
#[inline]
#[target_feature(enable = "avx2")]
fn first(mut v: __m128i) -> __m128i {
    // SAFETY: an empty instruction sequence; hands `v` back as it is.
    unsafe { core::arch::asm!("/* {0} */", inout(xmm_reg) v, options(pure, nomem, nostack, preserves_flags)) }
    v
}
/// Pairs of samples: four rows of eight to columns, 0 and 4, 1 and 5, ... in one.
#[inline]
#[target_feature(enable = "avx2")]
fn columns(x: [__m256i; 4]) -> [__m256i; 4] {
    let (a, b) = (_mm256_unpacklo_epi32(x[0], x[1]), _mm256_unpackhi_epi32(x[0], x[1]));
    let (c, d) = (_mm256_unpacklo_epi32(x[2], x[3]), _mm256_unpackhi_epi32(x[2], x[3]));
    [_mm256_unpacklo_epi64(a, c), _mm256_unpackhi_epi64(a, c), _mm256_unpacklo_epi64(b, d), _mm256_unpackhi_epi64(b, d)]
}

/// `Kernels::high_add` with the frame as one signal: what the filters read is in the
/// cache by then, but for the first samples. (Loads across two stores have to wait
/// for that.)
#[inline]
#[target_feature(enable = "avx2")]
pub fn high_add(hf: &[[i16; L_SUBFR16K]; 4], mem: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
    let mut x = zeros16::<{ (30 + FRAME).div_ceil(16) }>();
    let x: &mut [i16; 30 + FRAME] = x.as_flattened_mut().first_chunk_mut().unwrap();
    x[..30].copy_from_slice(&mem.band);
    for (x, v) in x[30..].chunks_exact_mut(16).zip(hf.as_flattened().chunks_exact(16)) {
        st16(at_mut(x, 0), _mm256_srai_epi16::<2>(ld16(at(v, 0))));
    }
    mem.band.copy_from_slice(&x[FRAME..]);
    let add = |out: &mut [i16; 16], v| st16(out, _mm256_adds_epi16(ld16(out), v));
    if !low_pass {
        for i in 0..FRAME / 16 {
            add(at_mut(out, 16 * i), band_pass16(at(x, 16 * i)));
        }
        return;
    }
    let mut y = zeros16::<{ (30 + FRAME).div_ceil(16) }>();
    let y: &mut [i16; 30 + FRAME] = y.as_flattened_mut().first_chunk_mut().unwrap();
    y[..30].copy_from_slice(&mem.low);
    for i in 0..FRAME / 16 {
        st16(at_mut(y, 30 + 16 * i), band_pass16(at(x, 16 * i)));
    }
    mem.low.copy_from_slice(&y[FRAME..]);
    for i in 0..FRAME / 16 {
        add(at_mut(out, 16 * i), low_pass16(at(y, 16 * i)));
    }
}

/// Taps 17 to 20 for `wb_syn4`, in the same pairs.
#[inline]
#[target_feature(enable = "avx2")]
fn last_columns(a: &[[i16; M16K + 1]; 4]) -> [__m256i; 2] {
    let row = |j: usize| {
        let v = ld4(at(&a[j], 17));
        _mm256_shufflelo_epi16::<0b10_11_00_01>(_mm256_setr_m128i(v, _mm_srli_epi64::<16>(v)))
    };
    let (a, b) = (_mm256_unpacklo_epi32(row(0), row(1)), _mm256_unpacklo_epi32(row(2), row(3)));
    [_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b)]
}

/// `wb_syn_filt` of order `N`, 16 or 20, for a frame. Returns false, with nothing done, if an output or a sum could saturate.
#[inline]
#[target_feature(enable = "avx2")]
pub fn wb_syn4<const N: usize>(a: &[[i16; M16K + 1]; 4], x: &mut [[i16; L_SUBFR16K]; 4], mem: &mut [i16; M16K]) -> bool {
    // no sum may leave 32 bits: 2^26 + 2^11 + 2^15 * this
    if a.iter().any(|a| a[1..=N].iter().map(|v| v.unsigned_abs() as u32).sum::<u32>() >= 65536 - 2048 - 1) {
        return false;
    }
    // Taps 2p + 2 and 2p + 1 for the first of two outputs, 2p + 3 and 2p + 2 for the
    // second one, against the pairs of outputs p + 1 before them. No tap N + 1
    let swap = _mm256_set1_epi32(0x0100_0302);
    let swap = _mm256_or_si256(swap, _mm256_broadcastsi128_si256(_mm_setr_epi32(0, 0x0404_0404, 0x0808_0808, 0x0c0c_0c0c)));
    let row = |o: usize| columns(core::array::from_fn(|j| _mm256_shuffle_epi8(ld16(at(&a[j], o)), swap)));
    let (even, mut odd) = (row(1), row(2));
    let mut more = [_mm256_setzero_si256(); 2];
    if N == M16K {
        more = last_columns(a);
    } else {
        odd[3] = _mm256_and_si256(odd[3], _mm256_setr_epi32(-1, -1, -1, -1, -65536, -65536, -65536, -65536));
    }
    let t: [__m256i; PAST] = core::array::from_fn(|p| {
        let (e, o) = (even[p % 4], odd[p % 4]);
        match p {
            0..4 => _mm256_permute2x128_si256::<0x20>(e, o),
            4..8 => _mm256_permute2x128_si256::<0x31>(e, o),
            _ => more[p - 8],
        }
    });
    // the first three on their own, in the lower half of a lane
    let (e, o) = halves(t[0]);
    let (a1, a2, a3) = (_mm_srli_epi32::<16>(e), _mm_srli_epi32::<16>(o), _mm_and_si128(o, _mm_set1_epi32(0xffff)));

    // the inputs by pairs
    let input: [[__m128i; 8]; PAIRS / 8] = core::array::from_fn(|i| {
        let v = columns(core::array::from_fn(|j| ld16(at(&x[j], 16 * i)))).map(|v| halves(v));
        [v[0].0, v[1].0, v[2].0, v[3].0, v[0].1, v[1].1, v[2].1, v[3].1]
    });

    // pairs of outputs, saturated: that is seen at the end
    let mut y = [[0i32; 4]; PAST + PAIRS];
    let old: [i32; PAST] = core::array::from_fn(|i| two(mem[2 * i], mem[2 * i + 1]));
    for (y, m) in y.iter_mut().zip(old) {
        st4w(y, _mm_set1_epi32(m));
    }
    let scale = _mm256_setr_epi32(2048, 2048, 2048, 2048, 2048 << 16, 2048 << 16, 2048 << 16, 2048 << 16);
    let wide = |y: &[i32; 4]| _mm256_broadcastsi128_si256(ld4w(y));
    for pass in 0..4 {
        if pass > 0 {
            // from the end of the last pass, one lane on
            for (i, m) in old.into_iter().enumerate() {
                let v = _mm_alignr_epi8::<12>(ld4w(&y[PAIRS + i]), _mm_set1_epi32(m));
                st4w(&mut y[i], v);
            }
        }
        // the last two outputs
        let v = ld4w(&y[PAST - 1]);
        let (mut e1, mut o1) = (_mm_srai_epi32::<16>(_mm_slli_epi32::<16>(v)), _mm_srai_epi32::<16>(v));
        let mut same = 0;
        for (m, &input) in input.as_flattened().iter().enumerate() {
            let y: &mut [[i32; 4]; PAST + 1] = at_mut(&mut y, m);
            let mut s = _mm256_add_epi32(_mm256_madd_epi16(_mm256_broadcastsi128_si256(input), scale), _mm256_set1_epi32(0x800));
            for p in 1..N / 2 {
                s = _mm256_sub_epi32(s, _mm256_madd_epi16(wide(&y[PAST - 1 - p]), t[p]));
            }
            let (e, o) = halves(s);
            let less = |s, y, a| _mm_sub_epi32(s, _mm_madd_epi16(y, a));
            // the newest output last: each waits for the one before
            let e = _mm_srai_epi32::<12>(less(first(less(e, e1, a2)), o1, a1));
            let o = _mm_srai_epi32::<12>(less(first(less(less(o, e1, a3), o1, a2)), e, a1));
            (e1, o1) = (e, o);
            let v = _mm_packs_epi32(e, o);
            let v = _mm_shuffle_epi8(v, _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
            let equal = _mm_movemask_epi8(_mm_cmpeq_epi32(v, ld4w(&y[PAST]))) == 0xffff;
            st4w(&mut y[PAST], v);
            same = if equal { same + 1 } else { 0 };
            if pass > 0 && same == N / 2 {
                break;
            }
        }
        if pass > 0 && same >= N / 2 {
            break;
        }
    }

    // on neither rail
    let y = &y[PAST..];
    let (mut most, mut least) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    for y in y.as_flattened().chunks_exact(8) {
        let v = ld8w(at(y, 0));
        (most, least) = (_mm256_max_epi16(most, v), _mm256_min_epi16(least, v));
    }
    let size = _mm256_max_epi16(most, _mm256_xor_si256(least, _mm256_set1_epi16(-1)));
    if _mm256_movemask_epi8(_mm256_cmpeq_epi16(size, _mm256_set1_epi16(i16::MAX))) != 0 {
        return false;
    }
    for (i, y) in y.as_flattened().chunks_exact(32).enumerate() {
        let r = |k: usize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld4w(at(y, 4 * k))), ld4w(at(y, 4 * k + 16)));
        for (x, r) in x.iter_mut().zip(columns([r(0), r(1), r(2), r(3)])) {
            st16(at_mut(x, 16 * i), r);
        }
    }
    mem[M16K - N..].copy_from_slice(&x[3][L_SUBFR16K - N..]);
    true
}

/// The noise generator goes from s to a * s + c in 1 to 16 steps.
static STEPS: [[i16; 16]; 2] = {
    let mut t = [[0; 16]; 2];
    let (mut a, mut c, mut i) = (1u16, 0u16, 0);
    while i < 16 {
        a = a.wrapping_mul(31821);
        c = c.wrapping_mul(31821).wrapping_add(13849);
        (t[0][i], t[1][i]) = (a as i16, c as i16);
        i += 1;
    }
    t
};
/// `Kernels::noise_fill`
#[inline]
#[target_feature(enable = "avx2")]
pub fn noise_fill(x: &mut [i16; L_SUBFR16K], seed: &mut i16) {
    let (a, c) = (_mm256_set1_epi16(STEPS[0][15]), _mm256_set1_epi16(STEPS[1][15]));
    let mut last = _mm256_set1_epi16(*seed);
    let mut w = _mm256_add_epi16(_mm256_mullo_epi16(ld16(&STEPS[0]), last), ld16(&STEPS[1]));
    for x in x.chunks_exact_mut(16) {
        st16(at_mut(x, 0), _mm256_srai_epi16::<3>(w));
        last = w;
        w = _mm256_add_epi16(_mm256_mullo_epi16(w, a), c);
    }
    *seed = _mm256_extract_epi16::<15>(last) as i16;
}
/// `Kernels::high_noise`
#[inline]
#[target_feature(enable = "avx2")]
pub fn high_noise(exc: &[[i16; L_SUBFR]; 4], hf: &mut [[i16; L_SUBFR16K]; 4], seed: &mut i16) -> [[i32; 2]; 4] {
    let (a, c) = (_mm256_set1_epi16(STEPS[0][15]), _mm256_set1_epi16(STEPS[1][15]));
    let mut w = _mm256_add_epi16(_mm256_mullo_epi16(ld16(&STEPS[0]), _mm256_set1_epi16(*seed)), ld16(&STEPS[1]));
    let (mut e, mut last) = ([[0; 2]; 4], w);
    for ((hf, exc), e) in hf.iter_mut().zip(exc).zip(&mut e) {
        // 80 squares of 2^24 at most, and 64
        let (mut s, mut t) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for hf in hf.chunks_exact_mut(16) {
            let v = _mm256_srai_epi16::<3>(w);
            st16(at_mut(hf, 0), v);
            s = _mm256_add_epi32(s, _mm256_madd_epi16(v, v));
            last = w;
            w = _mm256_add_epi16(_mm256_mullo_epi16(w, a), c);
        }
        for x in exc.chunks_exact(16) {
            let v = _mm256_mulhrs_epi16(ld16(at(x, 0)), _mm256_set1_epi16(1 << 12));
            t = _mm256_add_epi32(t, _mm256_madd_epi16(v, v));
        }
        let v = _mm256_hadd_epi32(s, t);
        let (l, h) = halves(_mm256_hadd_epi32(v, v));
        let v = _mm_cvtsi128_si64(_mm_add_epi32(l, h));
        *e = [v as i32, (v >> 32) as i32];
    }
    *seed = _mm256_extract_epi16::<15>(last) as i16;
    e
}
/// `Kernels::high_gains`
#[inline]
#[target_feature(enable = "avx2")]
pub fn high_gains(hf: &mut [[i16; L_SUBFR16K]; 4], g: &[[i16; 2]; 4], double: [bool; 4]) {
    for ((hf, g), double) in hf.iter_mut().zip(g).zip(double) {
        // v * g >> 15 = v * c >> 16, and v on top of it if 2 * g = c + 2^16
        let c = g.map(|g| _mm256_set1_epi16(g.wrapping_mul(2)));
        let more = g.map(|g| _mm256_set1_epi16(-((g >= 1 << 14) as i16)));
        let double = _mm256_set1_epi16(-(double as i16));
        for x in hf.chunks_exact_mut(16) {
            let x = at_mut(x, 0);
            let mut v = ld16(x);
            for i in 0..2 {
                v = _mm256_add_epi16(_mm256_mulhi_epi16(v, c[i]), _mm256_and_si256(v, more[i]));
            }
            st16(x, _mm256_adds_epi16(v, _mm256_and_si256(v, double)));
        }
    }
}
