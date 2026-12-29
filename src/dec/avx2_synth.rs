//! AVX2 versions of the synthesis kernels: excitation to 12.8 kHz speech, the
//! high band, and the filters between the sampling rates.

use super::kernels::*;
use crate::avx2::*;
use crate::avx2_iir::{negated, pair_columns, room, Iir};
use crate::tables::{FIR_7K, FIR_UP, HP400_A, HP400_B, HP50_A, HP50_B};
use core::arch::x86_64::*;

/// Taps of 1/A(z) for four outputs at once: lane i of `t[j]` is -a[i + j + 1], what
/// the output j + 1 before the block is worth to output i of it.
#[inline]
#[target_feature(enable = "avx2")]
fn columns(a: &[i16; M + 1]) -> [__m256i; M] {
    let mut t = [_mm256_setzero_si256(); M];
    fill(a, &mut t);
    t
}
#[inline]
#[target_feature(enable = "avx2")]
fn fill(a: &[i16; M + 1], t: &mut [__m256i; M]) {
    let less = |v| _mm256_sub_epi64(_mm256_setzero_si256(), _mm256_cvtepi16_epi64(v));
    for (t, a) in t.iter_mut().zip(a[1..].windows(4)) {
        *t = less(ld4(at(a, 0)));
    }
    // zeros behind the last tap
    let last = ld4(at(a, M - 3));
    (t[M - 3], t[M - 2], t[M - 1]) = (less(_mm_srli_epi64::<16>(last)), less(_mm_srli_epi64::<32>(last)), less(_mm_srli_epi64::<48>(last)));
}
/// s += y * t, 32 by 32 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn mac4(s: __m256i, y: i32, t: __m256i) -> __m256i {
    _mm256_add_epi64(s, _mm256_mul_epi32(_mm256_set1_epi32(y), t))
}
/// The excitation of `low_band_within`: 32-bit numbers, or 16-bit ones and by how
/// much to shift them to the left, for each subframe.
#[derive(Clone, Copy)]
pub enum Exc<'a, const S: usize> {
    Wide(&'a [[i32; L_SUBFR]; S]),
    Shifted(&'a [[i16; L_SUBFR]; S], [u32; S]),
}
impl<const S: usize> Exc<'_, S> {
    /// `input4` for block n.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn block(&self, n: usize) -> __m256i {
        match self {
            Exc::Wide(e) => input4(at(e.as_flattened(), 4 * n)),
            Exc::Shifted(e, q) => {
                let v = _mm256_cvtepi16_epi64(ld4(at(e.as_flattened(), 4 * n)));
                _mm256_sll_epi64(v, _mm_cvtsi32_si128(q[n / BLOCKS] as i32 + 11))
            }
        }
    }
}
#[inline]
#[target_feature(enable = "avx2")]
fn input4(e: &[i32; 4]) -> __m256i {
    _mm256_slli_epi64::<11>(_mm256_cvtepi32_epi64(ld4w(e)))
}
/// The lanes, in general registers.
#[inline]
#[target_feature(enable = "avx2")]
fn lanes(v: __m256i) -> [i64; 4] {
    let (a, b) = halves(v);
    [_mm_cvtsi128_si64(a), _mm_extract_epi64::<1>(a), _mm_cvtsi128_si64(b), _mm_extract_epi64::<1>(b)]
}

/// One output of 1/A(z) from t = (e << 11) - sum(a[k] * Y[n - k]): the C's
/// `shl32(s, 3) >> 4` with s = t >> 11 in 32 bits.
#[inline(always)]
fn syn_out(t: i64) -> i32 {
    let s = (t >> 11) as i32;
    if s.wrapping_shl(3) >> 3 != s {
        keep_branch();
        return if s < 0 { i32::MIN >> 4 } else { i32::MAX >> 4 };
    }
    s >> 1
}

const BLOCKS: usize = L_SUBFR / 4;

/// 1/A(z) in 28 bits for any signal, each output handed to `out`: four at a time, what
/// the 16 before them add in vectors, the rest one by one. `syn`: the last 16.
#[inline]
#[target_feature(enable = "avx2")]
pub fn syn_28(a: &[i16; M + 1], e: &[i32; L_SUBFR], syn: &mut [i32; M], mut out: impl FnMut(usize, i32)) {
    let t = columns(a);
    let c: [i64; 4] = core::array::from_fn(|k| -(a[k] as i64));
    let mut y = [0i32; M + L_SUBFR];
    y[..M].copy_from_slice(syn);
    for n in (0..L_SUBFR).step_by(4) {
        let mut s = input4(at(e, n));
        for (j, &t) in t.iter().enumerate().rev() {
            s = mac4(s, y[M + n - 1 - j], t);
        }
        let s = lanes(s);
        let y0 = syn_out(s[0]);
        let y1 = syn_out(s[1] + c[1] * y0 as i64);
        let y2 = syn_out(s[2] + c[2] * y0 as i64 + c[1] * y1 as i64);
        let y3 = syn_out(s[3] + c[3] * y0 as i64 + c[2] * y1 as i64 + c[1] * y2 as i64);
        for (i, v) in [y0, y1, y2, y3].into_iter().enumerate() {
            y[M + n + i] = v;
            out(n + i, v);
        }
    }
    syn.copy_from_slice(&y[L_SUBFR..]);
}
/// `Kernels::low_band` without `up_samp` for any signal.
#[inline]
#[target_feature(enable = "avx2")]
pub fn low_band(a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut LowBand, o50: &mut [i16; L_SUBFR], o400: &mut [i16; L_SUBFR]) {
    let mut tail = LowTail::new(m);
    syn_28(a, e, &mut m.syn, |n, v| (o50[n], o400[n]) = tail.step(v));
    tail.save(m);
}
/// `Kernels::low_frame` without `up_samp` after `low_band_within` has failed for the
/// frame. What that left in `o50` is wrong from the first stop at a rail on, but tells
/// which subframes most likely have one: these need not be tried again.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub fn low_frame_loud(
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o50: &mut [[i16; L_SUBFR]; 4],
    o400: &mut [[i16; L_SUBFR]; 4],
) {
    for i in 0..4 {
        let e = exc[i].map(|v| (v as i32).wrapping_shl(9 - q[i] as u32));
        let (a, o50, o400) = (&a[i], &mut o50[i], &mut o400[i]);
        let stops = o50.iter().fold(false, |s, &v| s | (v == i16::MAX) | (v == i16::MIN));
        if stops || !low_band_within([a], Exc::Wide(core::array::from_ref(&e)), m, &mut [0; M + L_SUBFR], o50, o400) {
            low_band(a, &e, m, o50, o400);
        }
    }
}

/// Largest sizes of the outputs and y in `low_band_within` for which nothing in `low_band`
/// saturates; one less than that where the range has one more negative number.
const NO_SATURATION: [i64; 3] = [i16::MAX as i64, (1 << 28) - 0x1001, (1 << 30) - 1];
/// Blocks from one filter to the next: its inputs' parts take about a block.
const LAG: usize = 2;
/// Bits in the lower half of an output of 1/A(z), of 28.
const LOW: i32 = 13;
/// The upper halves are 2^14 at most, the lower ones less.
const PAIRS_MAX: i32 = 1 << (31 - (27 - LOW));
/// The upper halves of two outputs, their lower halves, and both again for the next two.
#[inline]
#[target_feature(enable = "avx2")]
fn split(y: __m128i) -> __m128i {
    let v = _mm_packs_epi32(_mm_srai_epi32::<LOW>(y), _mm_and_si128(y, _mm_set1_epi32((1 << LOW) - 1)));
    _mm_shuffle_epi32::<0b11_01_10_00>(v)
}
#[inline]
#[target_feature(enable = "avx2")]
fn unsplit(v: __m128i) -> __m128i {
    // lower and upper half side by side
    let v = _mm_shuffle_epi8(v, _mm_setr_epi8(4, 5, 0, 1, 6, 7, 2, 3, 12, 13, 8, 9, 14, 15, 10, 11));
    _mm_madd_epi16(v, _mm_set1_epi32(two(1, 1 << LOW)))
}
/// The taps for `split`: in the 64-bit lane i of `t[p]` twice what the outputs 2p + 2 and
/// 2p + 1 before a block are worth to output i of it.
#[inline]
#[target_feature(enable = "avx2")]
fn pairs(a: &[i16; M + 1]) -> [__m256i; M / 2] {
    /// Two taps of eight, from `2 * i` on; zeros behind the last.
    static PLACE: [[u8; 32]; 4] = {
        let mut t = [[0x80; 32]; 4];
        let mut i = 0;
        while i < 4 * 32 {
            let (k, o) = (2 * (i / 32) + i % 32 / 8 + 1 - i % 4 / 2, i % 2);
            if k < 8 {
                t[i / 32][i % 32] = (2 * k + o) as u8;
            }
            i += 1;
        }
        t
    };
    core::array::from_fn(|p| {
        let (from, place) = if p < 4 { (2 * p + 1, 0) } else { (M - 7, p - 4) };
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ld8(at(a, from))), ld32b(&PLACE[place]))
    })
}
/// No less than the sum of the taps' sizes; 32 bits hold the sums of products with `pairs`
/// if that is below `PAIRS_MAX`.
#[inline]
#[target_feature(enable = "avx2")]
fn tap_sizes(a: &[i16; M + 1]) -> i32 {
    // -32768 counts as 32767
    let v = _mm256_min_epu16(_mm256_abs_epi16(ld16(at(a, 1))), _mm256_set1_epi16(i16::MAX));
    sum8(_mm256_madd_epi16(v, _mm256_set1_epi16(1))) + M as i32
}
/// One in the 64-bit lane k.
#[inline]
#[target_feature(enable = "avx2")]
fn lane(k: usize) -> __m256i {
    ld4q(&core::array::from_fn(|i| -((i == k) as i64)))
}
/// b * (x[n] - 2 x[n - 1] + x[n - 2]) * 2^12 and the rounding: what the inputs `x`, after
/// `last`, add to a high pass.
#[inline]
#[target_feature(enable = "avx2")]
fn feed(x: __m128i, last: __m128i, b: i16) -> __m256i {
    let (x1, x2) = (_mm_alignr_epi8::<12>(x, last), _mm_alignr_epi8::<8>(x, last));
    let d = _mm_sub_epi32(_mm_add_epi32(x, x2), _mm_add_epi32(x1, x1));
    let v = _mm256_mul_epi32(_mm256_cvtepi32_epi64(d), _mm256_set1_epi64x((b as i64) << 12));
    _mm256_add_epi64(v, _mm256_set1_epi64x(1 << 12))
}

/// `low_band` without `up_samp` for `S` subframes on end in which the three filters
/// stay within `NO_SATURATION`; otherwise returns false and leaves
/// `m` alone. `y`: room for the outputs of 1/A(z) behind 16 of history.
///
/// What the 16 outputs before a block of four add to it is two sums of 16-bit products,
/// of the outputs' halves (`split`); what they add to each other is scalar.
///
/// Four samples a turn. De-emphasis, 50 Hz and 400 Hz high pass are three lanes of one
/// vector: y = (f + a1 * y1 + a2 * y2) >> 13 (15 for the first). Each lane runs `LAG`
/// blocks behind the one before it, whose outputs it reads, and the first one as far
/// behind 1/A(z). So no recursion waits for another one. Exact as long as nothing
/// saturates. y of the 50 Hz filter is half of the C's, which is even but for the
/// positive rail.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub fn low_band_within<const S: usize>(a: [&[i16; M + 1]; S], e: Exc<S>, m: &mut LowBand, y: &mut [i32], o50: &mut [i16], o400: &mut [i16]) -> bool {
    let (g, h) = (m.hp50, m.hp400);
    // none is 2^30 or larger; then the first sum that is too large does not look
    // right in its lower 32 bits
    let size = |y: i32| y.wrapping_add(1 << 30) as u32 >= 1 << 31;
    if (g.y1 | g.y2) & 1 != 0 || size(g.y1) | size(g.y2) | size(h.y1) | size(h.y2) {
        return false;
    }
    let blocks = S * BLOCKS;
    assert!(y.len() == M + 4 * blocks && o50.len() == 4 * blocks && o400.len() == 4 * blocks);
    let t: [[__m256i; M / 2]; S] = core::array::from_fn(|i| pairs(a[i]));
    let size_a = a.iter().fold(0, |m, a| m.max(tap_sizes(a)));
    if size_a >= PAIRS_MAX {
        return false;
    }
    let c: [[i64; 4]; S] = a.map(|a| core::array::from_fn(|k| -(a[k] as i64)));
    let mut last = _mm_setzero_si128();
    for i in 0..M / 4 {
        last = split(ld4w(at(&m.syn, 4 * i)));
        st4w(at_mut(y, 4 * i), last);
    }
    // What the outputs 5 to 16 before a block give to it, in each 64-bit lane the sum for
    // the upper halves and the one for the lower, which starts from 2^31.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn past(t: &[__m256i; M / 2], y: &[i32; M - 4]) -> __m256i {
        let mut s = _mm256_set1_epi64x(i64::MIN);
        macro_rules! taps {
            ($($p:literal)*) => { $(
                let v = _mm256_broadcastq_epi64(ld2w(at(y, M - 2 - 2 * $p)));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(v, t[$p]));
            )* };
        }
        taps!(7 6 5 4 3 2);
        s
    }
    let mut s = past(&t[0], at(y, 0));
    // the last two blocks of outputs, the newest one first
    let mut whole = [_mm_setzero_si128(); LAG];

    const { assert!(HP50_A[0] == 1 << 13 && HP400_A[0] == 1 << 14 && HP50_B[1] == -2 * HP50_B[0] && HP400_B[1] == -2 * HP400_B[0]) };
    let a1 = ld4q(&[22282, HP50_A[1] as i64, HP400_A[1] as i64 / 2, 0]);
    let a2 = ld4q(&[0, HP50_A[2] as i64, HP400_A[2] as i64 / 2, 0]);
    let shift = ld4q(&[15, 13, 13, 0]);
    // y1, and a2 * y2; where each lane starts from
    let from = (ld4q(&[m.deemph as i64, g.y1 as i64 >> 1, h.y1 as i64, 0]), _mm256_mul_epi32(ld4q(&[0, g.y2 as i64 >> 1, h.y2 as i64, 0]), a2));
    let zero = _mm256_setzero_si256();
    let (mut y1, mut known) = (zero, zero);
    let none = _mm_setzero_si128();
    // the last three blocks of the inputs of the high passes, the newest one first
    const { assert!(LAG == 2) };
    let mut d = [_mm_setr_epi32(0, 0, g.x1 as i32, g.x0 as i32), none, none];
    let mut z = [_mm_setr_epi32(0, 0, h.x1 as i32, h.x0 as i32), none, none];
    let (mut d_end, mut z_end) = (none, none);
    let (mut y50, mut y400) = (none, none);
    let mut top = [none; 3];

    macro_rules! turn {
        ($n:expr, $all:literal) => {{
            let n: usize = $n;
            let on = |k: usize| $all || (k * LAG..k * LAG + blocks).contains(&n);
            if !$all && n % LAG == 0 && (1..4).contains(&(n / LAG)) {
                let k = lane(n / LAG - 1);
                y1 = _mm256_blendv_epi8(y1, from.0, k);
                known = _mm256_blendv_epi8(known, from.1, k);
            }
            // the inputs' part of four steps of each lane
            let (mut f0, mut f1, mut f2) = (zero, zero, zero);
            if on(1) {
                let x = _mm256_cvtepi32_epi64(whole[1]);
                f0 = _mm256_add_epi64(_mm256_slli_epi64::<7>(x), _mm256_set1_epi64x(1 << 14));
            }
            if on(2) {
                f1 = feed(d[1], d[2], 4 * HP50_B[0]);
            }
            if on(3) {
                f2 = feed(z[1], z[2], 4 * HP400_B[0]);
            }
            let (l0, h0) = (_mm256_unpacklo_epi64(f0, f1), _mm256_unpackhi_epi64(f0, f1));
            let (l1, h1) = (_mm256_unpacklo_epi64(f2, zero), _mm256_unpackhi_epi64(f2, zero));
            let mut step = |f: __m256i| {
                let l = _mm256_add_epi64(_mm256_add_epi64(known, f), _mm256_mul_epi32(y1, a1));
                known = _mm256_mul_epi32(y1, a2);
                // the lower 32 bits are right
                y1 = _mm256_srlv_epi64(l, shift);
                y1
            };
            let (r0, r1, r2, r3);
            if on(0) {
                let (c, near) = (&c[n / BLOCKS], &t[n / BLOCKS]);
                let far = _mm256_madd_epi16(_mm256_broadcastq_epi64(last), near[1]);
                let near = _mm256_madd_epi16(_mm256_permute4x64_epi64::<0b01_01_01_01>(_mm256_castsi128_si256(last)), near[0]);
                let v = _mm256_add_epi32(_mm256_add_epi32(s, far), near);
                let v = _mm256_add_epi64(_mm256_mul_epi32(v, _mm256_set1_epi64x(1 << LOW)), _mm256_srli_epi64::<32>(v));
                let e = ahead4(_mm256_add_epi64(e.block(n), _mm256_set1_epi64x(1 << 31)));
                let r = lanes(_mm256_sub_epi64(e, v));
                if n + 1 < blocks {
                    s = past(&t[(n + 1) / BLOCKS], at(y, 4 * n + 4));
                }
                let mac = |s: i64, k: usize, y: i64| ahead(s.wrapping_add(c[k].wrapping_mul(y)));
                // The first output past 28 bits, where the C saturates, needs no check
                // of its own if it fits 32 (see below): it makes one of the de-emphasis
                // that is past 16.
                let out = |t: i64| t >> 12;
                let y0 = out(r[0]);
                r0 = step(_mm256_permute2x128_si256::<0x20>(l0, l1));
                let y1 = out(mac(r[1], 1, y0));
                r1 = step(_mm256_permute2x128_si256::<0x20>(h0, h1));
                let y2 = out(mac(mac(r[2], 2, y0), 1, y1));
                r2 = step(_mm256_permute2x128_si256::<0x31>(l0, l1));
                let y3 = out(mac(mac(mac(r[3], 3, y0), 2, y1), 1, y2));
                r3 = step(_mm256_permute2x128_si256::<0x31>(h0, h1));
                let new = _mm_setr_epi32(y0 as i32, y1 as i32, y2 as i32, y3 as i32);
                last = split(new);
                st4w(at_mut(y, M + 4 * n), last);
                whole = [new, whole[0]];
            } else {
                whole[1] = whole[0];
                r0 = step(_mm256_permute2x128_si256::<0x20>(l0, l1));
                r1 = step(_mm256_permute2x128_si256::<0x20>(h0, h1));
                r2 = step(_mm256_permute2x128_si256::<0x31>(l0, l1));
                r3 = step(_mm256_permute2x128_si256::<0x31>(h0, h1));
            }
            // the lanes' outputs, four on end
            let even = |a, b| _mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
            let odd = |a, b| _mm256_castps_si256(_mm256_shuffle_ps::<0b11_01_11_01>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)));
            let (l, h) = (even(r0, r1), even(r2, r3));
            let (d_new, y400_new) = halves(even(l, h));
            let mut most = |k: usize, v| top[k] = _mm_max_epu32(top[k], _mm_abs_epi32(v));
            if on(1) {
                d_end = d_new;
                most(0, d_new);
            }
            // also behind the end, where what comes in is not used
            if $all || n >= LAG {
                d = [d_new, d[0], d[1]];
            }
            let y50_new = _mm256_castsi256_si128(odd(l, h));
            let v = _mm_srai_epi32::<13>(_mm_add_epi32(y50_new, _mm_set1_epi32(0x1000)));
            if $all || n >= 2 * LAG {
                z = [v, z[0], z[1]];
            }
            if on(2) {
                (y50, z_end) = (y50_new, v);
                most(1, y50);
                st4(at_mut(o50, 4 * (n - 2 * LAG)), _mm_packs_epi32(v, v));
            }
            if on(3) {
                y400 = y400_new;
                most(2, y400);
                // the rounding of the C wraps
                let v = _mm_slli_epi32::<1>(_mm_add_epi32(y400, _mm_set1_epi32(0x4000)));
                let upper = _mm_setr_epi8(2, 3, 6, 7, 10, 11, 14, 15, 2, 3, 6, 7, 10, 11, 14, 15);
                st4(at_mut(o400, 4 * (n - 3 * LAG)), _mm_shuffle_epi8(v, upper));
            }
        }};
    }
    for n in 0..3 * LAG + 1 {
        turn!(n, false);
    }
    for n in 3 * LAG + 1..blocks {
        turn!(n, true);
    }
    for n in blocks..blocks + 3 * LAG {
        turn!(n, false);
    }

    // An output of 2^31 or more takes a sum of 2^43. The input gives less than half of it,
    // and the taps can give the other half only if they are large.
    if size_a >= 1 << 15 {
        let mut p = zero;
        for y in y.chunks_exact(8) {
            p = _mm256_max_epu16(p, _mm256_abs_epi16(ld8w(at(y, 0))));
        }
        // of the upper halves; the first output that is too large counts, or fits
        let p = max16u(_mm256_and_si256(p, _mm256_set1_epi64x(0xffff_ffff))) as i64 + 1;
        if (p << LOW) * size_a as i64 >= 1 << 42 {
            return false;
        }
    }
    if top.iter().zip(&NO_SATURATION).any(|(&top, &lim)| max8u(_mm256_zextsi128_si256(top)) as i64 > lim) {
        return false;
    }
    for i in 0..M / 4 {
        st4w(at_mut(&mut m.syn, 4 * i), unsplit(ld4w(at(y, 4 * (blocks + i)))));
    }
    let last = |v: __m128i| (_mm_extract_epi32::<3>(v), _mm_extract_epi32::<2>(v));
    let (dl, zl) = (last(d_end), last(z_end));
    m.deemph = dl.0 as i16;
    let (y1, y2) = last(y50);
    m.hp50 = Hp { y1: y1 << 1, y2: y2 << 1, x0: dl.0 as i16, x1: dl.1 as i16 };
    let (y1, y2) = last(y400);
    m.hp400 = Hp { y1, y2, x0: zl.0 as i16, x1: zl.1 as i16 };
    true
}
/// `round(-shl32(l, 4))`: the wrapping negation makes both rails -32768 / 32767
/// as in the C.
#[inline(always)]
fn wb_out(l: u32) -> i16 {
    let r = (l << 4) as i32;
    if r >> 4 != l as i32 {
        keep_branch();
        return -32768;
    }
    let r = r.wrapping_neg();
    if r > i32::MAX - 0x8000 {
        keep_branch();
        return 32767;
    }
    ((r + 0x8000) >> 16) as i16
}

/// Pairs of samples as one number each.
type Pairs = [i32; (M16K + L_SUBFR16K) / 2];
/// `Kernels::wb_syn_filt` of order `N` for any signal but a tap of -32768.
#[inline]
#[target_feature(enable = "avx2")]
fn wb_syn_filt<const N: usize>(a: &[i16; M16K + 1], x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
    let t: [__m128i; M16K / 2] = pair_columns(&negated(a, N));
    let (a1, a2, a3) = (a[1] as i32, a[2] as i32, a[3] as i32);
    let mut y: Pairs = [0; (M16K + L_SUBFR16K) / 2];
    for (y, m) in y.iter_mut().zip(mem.chunks_exact(2)) {
        *y = two(m[0], m[1]);
    }
    for b in 0..L_SUBFR16K / 4 {
        let past: &[i32; M16K / 2] = at(&y, 2 * b);
        let mut s = _mm_setzero_si128();
        for p in (0..N / 2).rev() {
            s = _mm_add_epi32(s, _mm_madd_epi16(_mm_set1_epi32(past[M16K / 2 - 1 - p]), t[p]));
        }
        let x: &mut [i16; 4] = at_mut(x, 4 * b);
        // the sum of the C, negated
        let s = _mm_sub_epi32(_mm_slli_epi32::<11>(_mm_cvtepi16_epi32(ld4(x))), _mm_sub_epi32(_mm_setzero_si128(), s));
        let mut v = [0i32; 4];
        st4w(&mut v, _mm_sub_epi32(_mm_setzero_si128(), s));
        let mul = |a: i32, y: i16| a.wrapping_mul(y as i32);
        let y0 = wb_out(v[0] as u32);
        let y1 = wb_out(v[1].wrapping_add(mul(a1, y0)) as u32);
        let y2 = wb_out(v[2].wrapping_add(mul(a2, y0)).wrapping_add(mul(a1, y1)) as u32);
        let y3 = wb_out(v[3].wrapping_add(mul(a3, y0)).wrapping_add(mul(a2, y1)).wrapping_add(mul(a1, y2)) as u32);
        *x = [y0, y1, y2, y3];
        (y[M16K / 2 + 2 * b], y[M16K / 2 + 2 * b + 1]) = (two(y0, y1), two(y2, y3));
    }
    let keep = M16K - N;
    mem[keep..].copy_from_slice(&x[L_SUBFR16K - N..]);
}

/// `wb_syn_filt` of order `N`, by `Iir` as long as no output saturates.
#[inline]
#[target_feature(enable = "avx2")]
pub fn wb_syn<const N: usize>(a: &[i16; M16K + 1], x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
    if a[1..=N].contains(&i16::MIN) {
        return wb_syn_filt_scaled(a, 0, N, x, mem);
    }
    // no sum may leave 32 bits: 2^26 + 2^11 + 2^15 * this
    if a[1..=N].iter().map(|v| v.unsigned_abs() as u32).sum::<u32>() >= 65536 - 2048 - 1 {
        return wb_syn_filt::<N>(a, x, mem);
    }
    let y = &mut room();
    let mut f = Iir::<N>::new(a, 1 << 11, mem.last_chunk().unwrap(), y);
    f.start(at(x, 0));
    f.run::<0>(x);
    if !f.fits() {
        return wb_syn_filt::<N>(a, x, mem);
    }
    f.store(x);
    mem[M16K - N..].copy_from_slice(&x[L_SUBFR16K - N..]);
}

#[inline]
#[target_feature(enable = "avx2")]
pub fn low_pass_7k(out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
    for i in 0..5 {
        st16(at_mut(out, 16 * i), low_pass16(at(x, 16 * i)));
    }
}
/// Sixteen outputs of it. The outer pair is added in 16 bits, as in the C. Taps 7 and 23
/// are zero.
#[inline]
#[target_feature(enable = "avx2")]
pub fn low_pass16(x: &[i16; 46]) -> __m256i {
    const F: [i16; 31] = FIR_7K;
    const { assert!(F[7] == 0 && F[23] == 0) };
    const PAIRS: [usize; 14] = [1, 3, 5, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28];
    let c: [__m256i; 14] = core::array::from_fn(|i| _mm256_set1_epi32(two(F[PAIRS[i]], F[PAIRS[i] + 1])));
    let (first, second) = (_mm256_set1_epi32(two(F[0], 0)), _mm256_set1_epi32(two(0, F[0])));
    let (e, o) = fir16!(_mm256_set1_epi32(0x4000), x, 0,
        1 c[0], 3 c[1], 5 c[2], 8 c[3], 10 c[4], 12 c[5], 14 c[6], 16 c[7], 18 c[8], 20 c[9], 22 c[10],
        24 c[11], 26 c[12], 28 c[13]);
    let v = _mm256_add_epi16(ld16(at(x, 0)), ld16(at(x, 30)));
    let e = _mm256_add_epi32(e, _mm256_madd_epi16(v, first));
    let o = _mm256_add_epi32(o, _mm256_madd_epi16(v, second));
    weave15(e, o)
}

/// Tap 2k of filter f and the next, for all lanes.
static UP: [[[i32; 8]; 12]; 4] = {
    let mut t = [[[0; 8]; 12]; 4];
    let mut i = 0;
    while i < 4 * 12 * 8 {
        let (f, k) = (i / 96, i / 8 % 12);
        t[f][k][i % 8] = two(FIR_UP[f][2 * k], FIR_UP[f][2 * k + 1]);
        i += 1;
    }
    t
};

/// Eight groups of four inputs at a time: each of the four filters meets the pairs
/// of samples at the same place of all groups in one vector.
#[inline]
#[target_feature(enable = "avx2")]
pub fn up_samp(out: &mut [i16; L_SUBFR16K], x: &[i16; 24 + L_SUBFR]) {
    // the pairs of the groups 0 to 7, 8 to 15 and 16 to 21, zeros behind the end
    let v = |o: usize| ld16(at(x, o));
    let end = ld8(at(x, 80));
    let end = [_mm_srli_si128::<2>(end), _mm_srli_si128::<4>(end)].map(|v| _mm256_zextsi128_si256(v));
    let (a, b) = (split_pairs([v(1), v(17)], [v(2), v(18)]), split_pairs([v(33), v(49)], [v(34), v(50)]));
    let c = split_pairs([v(65), end[0]], [v(66), end[1]]);
    up_half::<0>(out, x, &a, &b);
    up_half::<8>(out, x, &b, &c);
}
/// The groups from `J` on; `p`, `q`: the pairs of these eight and of the next. What later
/// taps meet is put together from both in registers: a load that takes in two stores
/// waits until both are in the cache.
#[inline]
#[target_feature(enable = "avx2")]
fn up_half<const J: usize>(out: &mut [i16; L_SUBFR16K], x: &[i16; 24 + L_SUBFR], p: &[__m256i; 4], q: &[__m256i; 4]) {
    let half = _mm256_set1_epi32(0x2000);
    // tap 2k of filter f meets sample 4j + 1 + f + 2k; so what tap 2k of the filters
    // 0 and 1 meets is for tap 2k - 2 of the filters 2 and 3
    let mid: [__m256i; 4] = core::array::from_fn(|i| _mm256_permute2x128_si256::<0x21>(p[i], q[i]));
    // the pairs of kind `$i` from the group J + `$m` on
    macro_rules! pairs {
        ($i:expr, $m:expr) => {
            if $m < 4 {
                _mm256_alignr_epi8::<{ $m % 4 * 4 }>(mid[$i], p[$i])
            } else {
                _mm256_alignr_epi8::<{ $m % 4 * 4 }>(q[$i], mid[$i])
            }
        };
    }
    let mac = |s, v, f: usize, k: usize| _mm256_add_epi32(s, _mm256_madd_epi16(v, ld8w(&UP[f][k])));
    let (mut y0, mut y1) = (mac(half, p[0], 0, 0), mac(half, p[1], 1, 0));
    let (mut y2, mut y3) = (half, half);
    macro_rules! taps {
        ($($k:literal)*) => { $(
            let v = pairs!(2 * $k % 4, $k / 2);
            (y0, y2) = (mac(y0, v, 0, $k), mac(y2, v, 2, $k - 1));
            let v = pairs!(2 * $k % 4 + 1, $k / 2);
            (y1, y3) = (mac(y1, v, 1, $k), mac(y3, v, 3, $k - 1));
        )* };
    }
    taps!(1 2 3 4 5 6 7 8 9 10 11);
    (y2, y3) = (mac(y2, pairs!(0, 6), 2, 11), mac(y3, pairs!(1, 6), 3, 11));
    let r = |v| _mm256_srai_epi32::<14>(v);
    // four outputs per group
    let (a, b) = (_mm256_packs_epi32(r(y0), r(y1)), _mm256_packs_epi32(r(y2), r(y3)));
    let (lo, hi) = (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b));
    let (g01, g23) = (_mm256_unpacklo_epi16(lo, hi), _mm256_unpackhi_epi16(lo, hi));
    let ((a, c), (b, d)) = (halves(g01), halves(g23));
    let up = |v| _mm_unpackhi_epi64(v, v);
    let y: &[__m128i; 8] = &[a, up(a), b, up(b), c, up(c), d, up(d)];
    let out: &mut [i16; 40] = at_mut(out, 5 * J);
    macro_rules! groups {
        ($($i:literal)*) => { $(
            out[5 * $i] = x[4 * (J + $i) + 12];
            st4(at_mut(out, 5 * $i + 1), y[$i]);
        )* };
    }
    groups!(0 1 2 3 4 5 6 7);
}
/// For r from 0 to 3 the samples 4m + r of x and the next, as one number, m from 0 to 7.
/// `x1`: x from its second sample on.
#[inline]
#[target_feature(enable = "avx2")]
fn split_pairs(x: [__m256i; 2], x1: [__m256i; 2]) -> [__m256i; 4] {
    let two = |v: [__m256i; 2]| {
        let [a, b] = v.map(|v| _mm256_castsi256_ps(v));
        let order = |v| _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(v));
        (order(_mm256_shuffle_ps::<0b10_00_10_00>(a, b)), order(_mm256_shuffle_ps::<0b11_01_11_01>(a, b)))
    };
    let ((a, c), (b, d)) = (two(x), two(x1));
    [a, b, c, d]
}
