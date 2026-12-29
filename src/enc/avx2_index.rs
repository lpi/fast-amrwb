//! AVX2 version of the indices of four to six pulses per track, all four tracks at
//! once. See index_neon.rs, too.
//!
//! `quant_6p` has seven cases by how many positions are in the lower half, and
//! those have five or six more. In each of them the larger half comes first, then
//! the smaller one, both in their order: so a sort by (half, order) replaces the
//! cases, up to three ways to put the parts together.

use crate::avx2::*;
use core::arch::x86_64::*;

type V = __m128i;

#[inline]
#[target_feature(enable = "avx2")]
fn all(x: i32) -> V {
    _mm_set1_epi32(x)
}
#[inline]
#[target_feature(enable = "avx2")]
fn or(a: V, b: V) -> V {
    _mm_or_si128(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn shl(x: V, n: u32) -> V {
    _mm_sll_epi32(x, _mm_cvtsi32_si128(n as i32))
}
/// `a` where `m` has all bits, `b` where it has none.
#[inline]
#[target_feature(enable = "avx2")]
fn pick(m: V, a: V, b: V) -> V {
    _mm_blendv_epi8(b, a, m)
}
/// All bits where x has the bit n.
#[inline]
#[target_feature(enable = "avx2")]
fn has(x: V, n: u32) -> V {
    _mm_cmpeq_epi32(_mm_and_si128(x, all(1 << n)), all(1 << n))
}
#[inline]
#[target_feature(enable = "avx2")]
fn low(x: V, n: u32) -> V {
    _mm_and_si128(x, all((1 << n) - 1))
}
/// `quant_1p`; no p has a bit above the sign, here and below.
#[inline]
#[target_feature(enable = "avx2")]
fn one(p: V, n: u32) -> V {
    or(low(p, n), shl(_mm_srli_epi32::<4>(p), n))
}
/// `quant_2p`
#[inline]
#[target_feature(enable = "avx2")]
fn two(p: V, q: V, n: u32) -> V {
    let other = has(_mm_xor_si128(p, q), 4);
    // the larger one first if the signs differ, else the smaller one
    let more = pick(other, _mm_cmpgt_epi32(low(p, n), low(q, n)), _mm_cmpgt_epi32(p, q));
    let swap = _mm_xor_si128(more, other);
    let (a, b) = (pick(swap, q, p), pick(swap, p, q));
    or(shl(one(a, n), n), low(b, n))
}
/// Two of three in the same half as `quant_3p` codes them, and the third one.
#[inline]
#[target_feature(enable = "avx2")]
fn pair(p: [V; 3], n: u32) -> (V, V) {
    let (d01, d02) = (has(_mm_xor_si128(p[0], p[1]), n - 1), has(_mm_xor_si128(p[0], p[2]), n - 1));
    let a = pick(_mm_and_si128(d01, d02), p[1], p[0]);
    let b = pick(d01, p[2], p[1]);
    let rest = pick(d01, pick(d02, p[0], p[1]), p[2]);
    (or(two(a, b, n - 1), shl(_mm_and_si128(a, all(1 << (n - 1))), n)), rest)
}
/// `quant_3p`
#[inline]
#[target_feature(enable = "avx2")]
fn three(p: [V; 3], n: u32) -> V {
    let (l, rest) = pair(p, n);
    or(l, shl(one(rest, n), 2 * n))
}
/// The positions in the larger half (the lower one of two equal ones), then the
/// others; how many are in the lower half; and 1 if the larger one is the upper.
#[inline]
#[target_feature(enable = "avx2")]
fn parts<const N: usize>(p: [V; N], n: u32) -> ([V; N], V, V) {
    let mut i = all(N as i32);
    for p in p {
        i = _mm_add_epi32(i, has(p, n - 1));
    }
    let up = _mm_cmpgt_epi32(all(N.div_ceil(2) as i32), i);
    let flip = _mm_and_si128(up, all(1 << (n - 1)));
    let mut k = p;
    for (j, k) in k.iter_mut().enumerate() {
        let far = _mm_slli_epi32::<9>(_mm_and_si128(_mm_xor_si128(*k, flip), all(1 << (n - 1))));
        *k = or(or(*k, far), all((j as i32) << 5));
    }
    macro_rules! order {
        ($($a:literal $b:literal)*) => { $( (k[$a], k[$b]) = (_mm_min_epi32(k[$a], k[$b]), _mm_max_epi32(k[$a], k[$b])); )* };
    }
    match N {
        4 => {
            order!(0 1 2 3 0 2 1 3 1 2);
        }
        5 => {
            order!(0 3 1 4 0 2 1 3 0 1 2 4 1 2 3 4 2 3);
        }
        _ => {
            order!(0 5 1 3 2 4 1 2 3 4 0 3 2 5 0 1 2 3 4 5 1 2 3 4);
        }
    }
    for k in &mut k {
        *k = low(*k, 5);
    }
    (k, i, _mm_srli_epi32::<31>(up))
}
/// `quant_4p`
#[inline]
#[target_feature(enable = "avx2")]
fn four(p: [V; 4], n: u32) -> V {
    let (s, i, up) = parts(p, n);
    let m = n - 1;
    let (l, rest) = pair([s[0], s[1], s[2]], m);
    // all in one half; three and one, which come in the order of the halves
    let same = or(or(l, shl(two(rest, s[3], m), 2 * n - 2)), shl(up, 4 * n - 3));
    let (l, last) = (or(l, shl(one(rest, m), 2 * n - 2)), one(s[3], m));
    let most = pick(has(up, 0), or(shl(last, 3 * n - 2), l), or(shl(l, n), last));
    let equal = or(shl(two(s[0], s[1], m), 2 * n - 1), two(s[2], s[3], m));
    let r = pick(has(i, 0), most, pick(has(i, 1), equal, same));
    or(r, shl(low(i, 2), 4 * n - 2))
}
/// `quant_5p`
#[inline]
#[target_feature(enable = "avx2")]
fn five(p: [V; 5], n: u32) -> V {
    let (s, _, up) = parts(p, n);
    let l = three([s[0], s[1], s[2]], n - 1);
    or(or(shl(up, 5 * n - 1), shl(l, 2 * n + 1)), two(s[3], s[4], n))
}
/// `quant_6p` for n = 4
#[inline]
#[target_feature(enable = "avx2")]
fn six(p: [V; 6]) -> V {
    let (s, i, up) = parts(p, 4);
    let kind = _mm_min_epi32(i, _mm_sub_epi32(all(6), i));
    let up = _mm_slli_epi32::<19>(up);
    let l5 = or(or(up, _mm_slli_epi32::<4>(five([s[0], s[1], s[2], s[3], s[4]], 3))), one(s[5], 3));
    let l4 = or(or(up, _mm_slli_epi32::<7>(four([s[0], s[1], s[2], s[3]], 3))), two(s[4], s[5], 3));
    let l3 = or(_mm_slli_epi32::<10>(three([s[0], s[1], s[2]], 3)), three([s[3], s[4], s[5]], 3));
    let l = pick(has(kind, 1), pick(has(kind, 0), l3, l4), l5);
    or(l, _mm_slli_epi32::<20>(kind))
}
/// The indices of the tracks for 64, 72 or 88 bits.
#[inline]
#[target_feature(enable = "avx2")]
pub fn indices(bits: u8, pos: &[u64; 4]) -> [i32; 4] {
    // by pulses: four from o on
    let from = |o: usize| {
        let v = |t: usize| _mm_cvtepu8_epi16(_mm_cvtsi64_si128((pos[t] >> (8 * o)) as i64));
        let (x, y) = (_mm_unpacklo_epi16(v(0), v(1)), _mm_unpacklo_epi16(v(2), v(3)));
        let (a, b) = (_mm_unpacklo_epi32(x, y), _mm_unpackhi_epi32(x, y));
        [a, _mm_srli_si128::<8>(a), b, _mm_srli_si128::<8>(b)].map(|v| _mm_cvtepi16_epi32(v))
    };
    let [p0, p1, p2, p3] = from(0);
    let last = || {
        let [_, _, p4, p5] = from(2);
        (p4, p5)
    };
    let l = match bits {
        64 => four([p0, p1, p2, p3], 4),
        72 => _mm_blend_epi16::<0b1111_0000>(five([p0, p1, p2, p3, last().0], 4), four([p0, p1, p2, p3], 4)),
        _ => {
            let (p4, p5) = last();
            six([p0, p1, p2, p3, p4, p5])
        }
    };
    let mut r = [0; 4];
    st4w(&mut r, l);
    r
}
