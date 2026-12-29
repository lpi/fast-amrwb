//! AVX2 versions of the kernels on the way from the bits to the excitation.

use super::code::Track;
use super::dtx::L_FRAME;
use super::kernels::*;
use super::ops::sat16;
use super::{Order, Packed, STORAGE_MAX};
use crate::avx2::*;
use crate::tables::{INTER4_2, INTERPOL_FRAC};
use core::arch::x86_64::*;

/// 32 bits at a time: octets from four tables of 16.
#[inline]
#[target_feature(enable = "avx2")]
pub fn unpack(o: &Order, frame: &[u8; STORAGE_MAX], bits: &mut Packed) {
    let table = |at: usize| _mm256_broadcastsi128_si256(ld16b(frame[at..at + 16].first_chunk().unwrap()));
    let t = [table(0), table(16), table(32), table(45)];
    // the first of eight bits is the upper one
    let first_up = _mm256_broadcastsi128_si256(_mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8));
    let blocks = o.from.chunks_exact(32).zip(o.mask.chunks_exact(32)).zip(bits.chunks_exact_mut(4));
    for (i, ((from, mask), bits)) in blocks.enumerate().take(o.len.div_ceil(32)) {
        let (from, mask) = (ld32b(from.first_chunk().unwrap()), ld32b(mask.first_chunk().unwrap()));
        // the shuffle gives zero where bit 7 is set, here wherever bits 4 to 7 of
        // the number are not those of the table
        let pick = |k: usize| {
            let i = _mm256_xor_si256(from, _mm256_set1_epi8(16 * k as i8));
            _mm256_shuffle_epi8(t[k], _mm256_adds_epu8(i, _mm256_set1_epi8(0x70)))
        };
        let v = _mm256_or_si256(_mm256_or_si256(pick(0), pick(1)), _mm256_or_si256(pick(2), pick(3)));
        let set = _mm256_cmpeq_epi8(_mm256_and_si256(v, mask), mask);
        let v = (_mm256_movemask_epi8(_mm256_shuffle_epi8(set, first_up)) as u32).swap_bytes();
        let n = o.len - 32 * i;
        // the first n bits
        let new = if n < 32 { !(u32::MAX >> n) } else { u32::MAX };
        let bits: &mut [u8; 4] = bits.first_chunk_mut().unwrap();
        *bits = (v & new | u32::from_be_bytes(*bits) & !new).to_be_bytes();
    }
}

/// The polynomials of `lpc::isp_pol` (`N` up to 8: order 16, else 20) for the four subframes at once,
/// one per 64-bit lane. Only the lower 32 bits of a lane count: that is all the
/// multiplication reads, and a logical shift of the product leaves them right.
/// c[i] = ISP `2 * i` or `2 * i + 1` of each. Bits 30 or 31 of `bad` are set if the
/// scalar code saturates; with `SUMS` that of the encoder, which does it in all its
/// sums: none of three terms of 2^29, 2^30 and 2^29 leaves 32 bits.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn isp_pol4<const SUMS: bool, const N: usize>(c: [__m256i; N], bad: &mut __m256i) -> [__m256i; 11] {
    let mut f = [_mm256_setzero_si256(); 11];
    let unit = |c| if N > 8 { _mm256_slli_epi32::<7>(c) } else { _mm256_slli_epi32::<9>(c) };
    f[0] = _mm256_set1_epi32(if N > 8 { 1 << 21 } else { 1 << 23 });
    f[1] = _mm256_sub_epi32(f[1], unit(c[0]));
    macro_rules! step {
        ($i:literal: $($k:literal)*) => {
            let c = c[$i - 1];
            let mut t = |f| {
                let t = _mm256_srli_epi64::<16>(_mm256_mul_epi32(f, c));
                *bad = _mm256_or_si256(*bad, _mm256_add_epi32(if SUMS { f } else { t }, _mm256_set1_epi32(1 << 29)));
                _mm256_slli_epi32::<2>(t)
            };
            f[$i] = _mm256_sub_epi32(_mm256_add_epi32(f[$i - 2], f[$i - 2]), t(f[$i - 1]));
            $( f[$k] = _mm256_add_epi32(_mm256_sub_epi32(f[$k], t(f[$k - 1])), f[$k - 2]); )*
            f[1] = _mm256_sub_epi32(f[1], unit(c));
        };
    }
    step!(2:);
    step!(3: 2);
    step!(4: 3 2);
    step!(5: 4 3 2);
    step!(6: 5 4 3 2);
    step!(7: 6 5 4 3 2);
    if N >= 8 {
        step!(8: 7 6 5 4 3 2);
    }
    if N >= 9 {
        step!(9: 8 7 6 5 4 3 2);
    }
    if N >= 10 {
        step!(10: 9 8 7 6 5 4 3 2);
    }
    if SUMS {
        for &f in &f[1..=N] {
            *bad = _mm256_or_si256(*bad, _mm256_add_epi32(f, _mm256_set1_epi32(1 << 29)));
        }
    }
    f
}

/// The lower 16 bits of the lanes of `a[k..k + 4]`, those of one lane next to each other.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn four(a: &[__m256i], k: usize) -> __m256i {
    let a: &[__m256i; 4] = at(a, k);
    let lo = _mm256_blend_epi16::<0b1110_1110>(a[0], _mm256_slli_epi64::<16>(a[1]));
    let hi = _mm256_blend_epi16::<0b1110_1110>(a[2], _mm256_slli_epi64::<16>(a[3]));
    _mm256_blend_epi32::<0b1010_1010>(lo, _mm256_slli_epi64::<32>(hi))
}
/// The same of all sixteen, a vector per lane.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn columns(a: &[__m256i; 16]) -> [__m256i; 4] {
    let r = [four(a, 0), four(a, 4), four(a, 8), four(a, 12)];
    let (p, q) = (_mm256_unpacklo_epi64(r[0], r[1]), _mm256_unpackhi_epi64(r[0], r[1]));
    let (s, t) = (_mm256_unpacklo_epi64(r[2], r[3]), _mm256_unpackhi_epi64(r[2], r[3]));
    [
        _mm256_permute2x128_si256::<0x20>(p, s),
        _mm256_permute2x128_si256::<0x20>(q, t),
        _mm256_permute2x128_si256::<0x31>(p, s),
        _mm256_permute2x128_si256::<0x31>(q, t),
    ]
}

/// `lpc::interpolate_isp`: four filters, one per lane. `false` if a product
/// saturates; that takes ISPs no quantiser gives. With `SUMS` it is `Int_isp` of the
/// encoder, whose sums saturate too.
#[inline]
#[target_feature(enable = "avx2")]
pub fn interpolate_isp<const SUMS: bool>(old: &[i16; M], new: &[i16; M], az: &mut [[i16; M + 1]; 4]) -> bool {
    // the last subframe has the new ISPs: weight 1 << 15, blended in
    let w: [i32; 8] = core::array::from_fn(|j| if j < 6 { two((32768 - INTERPOL_FRAC[j / 2] as i32) as i16, INTERPOL_FRAC[j / 2]) } else { 0 });
    let w = ld8w(&w);
    let c = |i: usize| {
        let s = _mm256_madd_epi16(_mm256_set1_epi32(two(old[i], new[i])), w);
        let s = _mm256_srai_epi32::<15>(_mm256_add_epi32(s, _mm256_set1_epi32(0x4000)));
        _mm256_blend_epi32::<0b1100_0000>(s, _mm256_set1_epi32(new[i] as i32))
    };
    let mut bad = _mm256_setzero_si256();
    let f1 = isp_pol4::<SUMS, 8>([c(0), c(2), c(4), c(6), c(8), c(10), c(12), c(14)], &mut bad);
    let mut f2 = isp_pol4::<SUMS, 7>([c(1), c(3), c(5), c(7), c(9), c(11), c(13)], &mut bad);
    if _mm256_testz_si256(bad, _mm256_set1_epi64x(0xc000_0000)) == 0 {
        return false;
    }
    for i in (2..8).rev() {
        f2[i] = _mm256_sub_epi32(f2[i], f2[i - 2]);
    }
    let last = c(M - 1);
    let part = |f| _mm256_slli_epi32::<1>(_mm256_srli_epi64::<16>(_mm256_mul_epi32(f, last)));
    let round = |v| _mm256_srli_epi32::<12>(_mm256_add_epi32(v, _mm256_set1_epi32(1 << 11)));
    // the lower 16 bits of a lane are a coefficient
    let mut a = [_mm256_set1_epi32(4096); M + 1];
    for i in 1..8 {
        let p = _mm256_add_epi32(f1[i], part(f1[i]));
        let q = _mm256_sub_epi32(f2[i], part(f2[i]));
        a[i] = round(adds32(p, q));
        a[M - i] = round(subs32(p, q));
    }
    a[8] = round(adds32(f1[8], part(f1[8])));
    a[M] = _mm256_srai_epi32::<3>(_mm256_add_epi32(last, _mm256_set1_epi32(4)));
    for (az, r) in az.iter_mut().zip(columns(a.first_chunk().unwrap())) {
        st16(at_mut(az, 0), r);
    }
    let mut l = [0i64; 4];
    st4q(&mut l, a[M]);
    for (az, l) in az.iter_mut().zip(l) {
        az[M] = l as i16;
    }
    true
}

/// Long-term prediction, the taps in pairs for the even and for the odd outputs.
/// All sums are taken modulo 2^32. A block of 16 never needs its own output: the
/// lag is 34 or more.
#[inline]
#[target_feature(enable = "avx2")]
pub fn pred_lt4(exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
    let t = &INTER4_2[phase & 3];
    let c: [__m256i; 16] = core::array::from_fn(|i| _mm256_set1_epi32(two(t[2 * i], t[2 * i + 1])));
    for j in (0..L_SUBFR).step_by(16) {
        let x: &[i16; 47] = at(exc, src + j);
        let (e, o) = fir16!(_mm256_set1_epi32(0x2000), x, 0,
            0 c[0], 2 c[1], 4 c[2], 6 c[3], 8 c[4], 10 c[5], 12 c[6], 14 c[7],
            16 c[8], 18 c[9], 20 c[10], 22 c[11], 24 c[12], 26 c[13], 28 c[14], 30 c[15]);
        let y = weave(_mm256_srai_epi32::<14>(e), _mm256_srai_epi32::<14>(o));
        st16(at_mut(exc, EXC_PAST + j), y);
    }
    let x: &[i16; 32] = at(exc, src + L_SUBFR);
    let s = _mm256_add_epi32(_mm256_madd_epi16(ld16(at(x, 0)), ld16(at(t, 0))), _mm256_madd_epi16(ld16(at(x, 16)), ld16(at(t, 16))));
    exc[EXC_PAST + L_SUBFR] = sat16(sum8(s).wrapping_add(0x2000) >> 14);
}

/// Only aligned blocks are read: those that `pred_lt4` has just written.
#[inline]
#[target_feature(enable = "avx2")]
pub fn ltp_filter(exc: &mut [i16; EXC_PAST + L_SUBFR + 1]) {
    let mut prev = _mm256_set1_epi16(exc[EXC_PAST - 1]);
    let mut v = ld16(at(exc, EXC_PAST));
    for j in (0..L_SUBFR).step_by(16) {
        let next = if j + 16 < L_SUBFR { ld16(at(exc, EXC_PAST + j + 16)) } else { _mm256_set1_epi16(exc[EXC_PAST + L_SUBFR]) };
        let (a, b) = (later1(prev, v), earlier1(v, next));
        let half = _mm256_set1_epi32(0x4000);
        let two_taps = _mm256_set1_epi32(two(5898, 20972));
        let even = _mm256_add_epi32(_mm256_madd_epi16(a, two_taps), _mm256_madd_epi16(b, _mm256_set1_epi32(two(5898, 0))));
        let odd = _mm256_add_epi32(_mm256_madd_epi16(v, two_taps), _mm256_madd_epi16(b, _mm256_set1_epi32(two(0, 5898))));
        st16(at_mut(exc, EXC_PAST + j), weave15(_mm256_add_epi32(even, half), _mm256_add_epi32(odd, half)));
        prev = v;
        v = next;
    }
}

/// `mix_exc` after code[i] -= tmp * (code[i - 1] + code[i + 1]); neither `tmp` nor
/// `gain_pit` is -32768.
#[inline]
#[target_feature(enable = "avx2")]
pub fn enhance_exc(exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], tmp: i16, gain_code: i16, gain_pit: i16) {
    let zero = _mm256_setzero_si256();
    let g = Mix::new(gain_code, gain_pit);
    let tmp = _mm256_set1_epi16(-tmp);
    let (mut prev, mut c) = (zero, ld16(at(code, 0)));
    for i in 0..4 {
        let next = if i < 3 { ld16(at(code, 16 * i + 16)) } else { zero };
        let s = _mm256_add_epi16(later1(prev, c), earlier1(c, next));
        // as in `preemph`
        let c2 = _mm256_adds_epi16(c, _mm256_mulhrs_epi16(s, tmp));
        let e = at_mut(exc, 16 * i);
        st16(e, g.run(ld16(e), c2));
        prev = c;
        c = next;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub fn spread(tracks: &[Track; 4], code: &mut [i16; L_SUBFR]) {
    let [a, b, c, d] = tracks.map(|t| _mm_cvtsi64_si128(t as i64));
    // groups of four octets, one per track; each has an even position in its low
    // half and the odd one after it in its high half
    let (ab, cd) = (_mm_unpacklo_epi8(a, b), _mm_unpacklo_epi8(c, d));
    let nibble = _mm_set1_epi8(15);
    for (i, v) in [_mm_unpacklo_epi16(ab, cd), _mm_unpackhi_epi16(ab, cd)].into_iter().enumerate() {
        let even = _mm_and_si128(v, nibble);
        let odd = _mm_and_si128(_mm_srli_epi16::<4>(v), nibble);
        for (k, v) in [_mm_unpacklo_epi32(even, odd), _mm_unpackhi_epi32(even, odd)].into_iter().enumerate() {
            let v = _mm256_cvtepi8_epi16(_mm_sub_epi8(v, _mm_set1_epi8(8)));
            st16(at_mut(code, 32 * i + 16 * k), _mm256_slli_epi16::<9>(v));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub fn energy_eighth(x: &[i16; L_SUBFR]) -> i32 {
    let mut s = _mm256_setzero_si256();
    for i in 0..4 {
        let v = _mm256_mulhrs_epi16(ld16(at(x, 16 * i)), _mm256_set1_epi16(1 << 12));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(v, v));
    }
    sum8(s)
}

/// The last vector is shifted by one with a zero behind it.
#[inline]
#[target_feature(enable = "avx2")]
pub fn lag1(x: &[i16; L_SUBFR]) -> i64 {
    let mut y = [0i16; L_SUBFR];
    st16(at_mut(&mut y, 0), ld16(at(x, 1)));
    st16(at_mut(&mut y, 16), ld16(at(x, 17)));
    st16(at_mut(&mut y, 32), ld16(at(x, 33)));
    st16(at_mut(&mut y, 48), earlier1(ld16(at(x, 48)), _mm256_setzero_si256()));
    dot64(x, &y)
}

#[inline]
#[target_feature(enable = "avx2")]
pub fn scale_exc(x: &mut [i16; L_SCALE], exp: i16) {
    if exp == 0 {
        return;
    }
    let s = Scale::new(exp);
    for i in 0..L_SCALE / 16 {
        let x = at_mut(x, 16 * i);
        st16(x, s.run(ld16(x)));
    }
}
#[inline]
#[target_feature(enable = "avx2")]
pub fn energy_scaled(x: &[i16; L_FRAME], q: i16) -> i64 {
    let s = Scale::new(-q);
    let mut e = _mm256_setzero_si256();
    for i in 0..L_FRAME / 16 {
        let v = s.run(ld16(at(x, 16 * i)));
        e = add_unsigned(e, _mm256_madd_epi16(v, v));
    }
    sum4q(e)
}
const _: () = assert!(L_SCALE % 16 == 0 && L_FRAME % 16 == 0);
