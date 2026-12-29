//! NEON version of the indices of four to six pulses per track, all four tracks at
//! once.
//!
//! `quant_6p` has seven cases by how many positions are in the lower half, and
//! those have five or six more. In each of them the larger half comes first, then
//! the smaller one, both in their order: so a sort by (half, order) replaces the
//! cases, up to three ways to put the parts together.

use core::arch::aarch64::*;

type V = int32x4_t;

#[inline]
#[target_feature(enable = "neon")]
fn shl(x: V, n: i32) -> V {
    vshlq_s32(x, vdupq_n_s32(n))
}
/// All bits where x has the bit n.
#[inline]
#[target_feature(enable = "neon")]
fn has(x: V, n: u32) -> uint32x4_t {
    vtstq_s32(x, vdupq_n_s32(1 << n))
}
#[inline]
#[target_feature(enable = "neon")]
fn low(x: V, n: u32) -> V {
    vandq_s32(x, vdupq_n_s32((1 << n) - 1))
}
/// `quant_1p`; no p has a bit above the sign, here and below.
#[inline]
#[target_feature(enable = "neon")]
fn one(p: V, n: u32) -> V {
    vorrq_s32(low(p, n), shl(vshrq_n_s32::<4>(p), n as i32))
}
/// `quant_2p`
#[inline]
#[target_feature(enable = "neon")]
fn two(p: V, q: V, n: u32) -> V {
    let other = has(veorq_s32(p, q), 4);
    let keep = vbslq_u32(other, vcgtq_s32(low(p, n), low(q, n)), vcleq_s32(p, q));
    let (a, b) = (vbslq_s32(keep, p, q), vbslq_s32(keep, q, p));
    vorrq_s32(shl(one(a, n), n as i32), low(b, n))
}
/// Two of three in the same half as `quant_3p` codes them, and the third one.
#[inline]
#[target_feature(enable = "neon")]
fn pair(p: [V; 3], n: u32) -> (V, V) {
    let (d01, d02) = (has(veorq_s32(p[0], p[1]), n - 1), has(veorq_s32(p[0], p[2]), n - 1));
    let a = vbslq_s32(vandq_u32(d01, d02), p[1], p[0]);
    let b = vbslq_s32(d01, p[2], p[1]);
    let rest = vbslq_s32(d01, vbslq_s32(d02, p[0], p[1]), p[2]);
    (vorrq_s32(two(a, b, n - 1), shl(vandq_s32(a, vdupq_n_s32(1 << (n - 1))), n as i32)), rest)
}
/// `quant_3p`
#[inline]
#[target_feature(enable = "neon")]
fn three(p: [V; 3], n: u32) -> V {
    let (l, rest) = pair(p, n);
    vorrq_s32(l, shl(one(rest, n), 2 * n as i32))
}
/// The positions in the larger half (the lower one of two equal ones), then the
/// others; how many are in the lower half; and 1 if the larger one is the upper.
#[inline]
#[target_feature(enable = "neon")]
fn parts<const N: usize>(p: [V; N], n: u32) -> ([V; N], V, V) {
    let mut i = vdupq_n_s32(N as i32);
    for p in p {
        i = vaddq_s32(i, vreinterpretq_s32_u32(has(p, n - 1)));
    }
    let up = vcltq_s32(i, vdupq_n_s32(N.div_ceil(2) as i32));
    let flip = vandq_s32(vreinterpretq_s32_u32(up), vdupq_n_s32(1 << (n - 1)));
    let mut k = p;
    for (j, k) in k.iter_mut().enumerate() {
        let far = shl(vandq_s32(veorq_s32(*k, flip), vdupq_n_s32(1 << (n - 1))), 9);
        *k = vorrq_s32(vorrq_s32(*k, far), vdupq_n_s32((j as i32) << 5));
    }
    macro_rules! order {
        ($($a:literal $b:literal)*) => { $( (k[$a], k[$b]) = (vminq_s32(k[$a], k[$b]), vmaxq_s32(k[$a], k[$b])); )* };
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
    (k, i, vreinterpretq_s32_u32(vshrq_n_u32::<31>(up)))
}
/// `quant_4p`
#[inline]
#[target_feature(enable = "neon")]
fn four(p: [V; 4], n: u32) -> V {
    let (s, i, up) = parts(p, n);
    let (m, by) = (n - 1, n as i32);
    let (l, rest) = pair([s[0], s[1], s[2]], m);
    // all in one half; three and one, which come in the order of the halves
    let all = vorrq_s32(vorrq_s32(l, shl(two(rest, s[3], m), 2 * by - 2)), shl(up, 4 * by - 3));
    let (l, last) = (vorrq_s32(l, shl(one(rest, m), 2 * by - 2)), one(s[3], m));
    let most = vbslq_s32(vceqzq_s32(up), vorrq_s32(shl(l, by), last), vorrq_s32(shl(last, 3 * by - 2), l));
    let equal = vorrq_s32(shl(two(s[0], s[1], m), 2 * by - 1), two(s[2], s[3], m));
    let r = vbslq_s32(vtstq_s32(i, vdupq_n_s32(1)), most, vbslq_s32(vtstq_s32(i, vdupq_n_s32(2)), equal, all));
    vorrq_s32(r, shl(low(i, 2), 4 * by - 2))
}
/// `quant_5p`
#[inline]
#[target_feature(enable = "neon")]
fn five(p: [V; 5], n: u32) -> V {
    let (s, _, up) = parts(p, n);
    let (l, by) = (three([s[0], s[1], s[2]], n - 1), n as i32);
    vorrq_s32(vorrq_s32(shl(up, 5 * by - 1), shl(l, 2 * by + 1)), two(s[3], s[4], n))
}
/// Six pulses of a track by tables: the positions are put in the order in which their
/// index names them in three rounds, one per bit from the top: in each the bits of all six
/// say which permutation comes. Then every two next to each other are looked up.
struct Six {
    /// Round 1, by bit 3: the larger half first (the lower one of two equal ones).
    halves: [[u8; 8]; 64],
    /// What this adds to the index; in the low bits where round 2 goes on in `quarters`.
    kind: [u32; 64],
    /// Round 2, by bit 2: for halves of six or five; of four; of three each.
    quarters: [[u8; 8]; 192],
    /// What this adds to the index; in the low bits the place in `parts`, times 8.
    form: [u32; 192],
    /// Round 3, by bit 1 of the first three, by form: the two that are the same first.
    eighths: [[u8; 8]; 48],
    /// By two positions, 3 bits and the sign each: `half_pair` for n = 2 and for n = 3,
    /// `quant_2p` for n = 2 and for n = 3.
    pairs: [u8; 1024],
    /// `quant_1p` for n = 3 and for n = 2.
    one: [u8; 32],
}
/// How an index is put together. A part with the shift NONE is not in it.
struct Parts {
    /// The table of each of the three pairs, in bits 8, 24 and 40.
    tables: u64,
    /// Where the pairs go.
    pair: [u8; 3],
    /// Where the third and the fourth position go if they stand alone, and 16 if with n = 2.
    alone: [(u8, u8); 2],
}
const NONE: u8 = 40;
static PARTS: [Parts; 6] = {
    const fn p(t: [u64; 3], pair: [u8; 3], alone: [(u8, u8); 2]) -> Parts {
        Parts { tables: t[0] << 8 | t[1] << 24 | t[2] << 40, pair, alone }
    }
    [
        // `quant_5p` and one more
        p([0, 0, 3], [11, NONE, 4], [(15, 16), (0, 0)]),
        // `quant_4p` and `quant_2p`: four in a quarter, three in the first one, in the second, two each
        p([0, 2, 3], [7, 11, 0], [(NONE, 0), (NONE, 0)]),
        p([0, 0, 3], [10, NONE, 0], [(14, 16), (7, 16)]),
        p([0, 0, 3], [7, NONE, 0], [(11, 16), (14, 16)]),
        p([2, 2, 3], [12, 7, 0], [(NONE, 0), (NONE, 0)]),
        // `quant_3p` twice
        p([1, 0, 1], [10, NONE, 0], [(16, 0), (6, 0)]),
    ]
};
/// Is the bit of position i set in what `gather` returns?
const fn is_set(m: usize, i: usize) -> bool {
    m >> i & 1 != 0
}
/// The first n positions, those of the larger half first; how many are in the lower one.
const fn split(m: usize, n: usize) -> ([u8; 8], usize) {
    let (mut o, mut low, mut i) = ([0, 1, 2, 3, 4, 5, 6, 7], 0, 0);
    while i < n {
        low += !is_set(m, i) as usize;
        i += 1;
    }
    let up = low < n.div_ceil(2);
    let (mut to, mut half) = (0, 0);
    while half < 2 {
        i = 0;
        while i < n {
            if (is_set(m, i) == up) == (half == 0) {
                o[to] = i as u8;
                to += 1;
            }
            i += 1;
        }
        half += 1;
    }
    (o, low)
}
/// `pair_up` for the positions i, i + 1 and i + 2.
const fn pair_of(m: usize, i: usize) -> [u8; 3] {
    let (a, b, c) = (i as u8, i as u8 + 1, i as u8 + 2);
    if is_set(m, i) == is_set(m, i + 1) {
        [a, b, c]
    } else if is_set(m, i) == is_set(m, i + 2) {
        [a, c, b]
    } else {
        [b, c, a]
    }
}
static SIX: Six = {
    let mut t =
        Six { halves: [[0; 8]; 64], kind: [0; 64], quarters: [[0; 8]; 192], form: [0; 192], eighths: [[0; 8]; 48], pairs: [0; 1024], one: [0; 32] };
    let mut m = 0;
    while m < 64 {
        let (o, low) = split(m, 6);
        let kind = if low < 6 - low { low } else { 6 - low };
        t.halves[m] = o;
        t.kind[m] = ((low < 3) as u32) << 19 | (kind as u32) << 20 | [0, 0, 64, 128][kind];

        let (o, low) = split(m, 5);
        t.quarters[m] = [o[0], o[1], o[2], 5, o[3], o[4], 6, 7];
        t.form[m] = ((low < 3) as u32) << 18;

        let (o, low) = split(m, 4);
        t.quarters[64 + m] = o;
        t.form[64 + m] = (low as u32 & 3) << 17 | ((low == 0) as u32) << 16 | 8 * [1, 3, 4, 2, 1][low];

        let (a, b) = (pair_of(m, 0), pair_of(m, 3));
        t.quarters[128 + m] = [a[0], a[1], a[2], b[2], b[0], b[1], 6, 7];
        t.form[128 + m] = 8 * 5;
        m += 1;
    }
    m = 0;
    while m < 48 {
        let p = if m / 8 < 4 { pair_of(m % 8, 0) } else { [0, 1, 2] };
        t.eighths[m] = [p[0], p[1], p[2], 3, 4, 5, 6, 7];
        m += 1;
    }
    m = 0;
    while m < 256 {
        let (a, b) = ((m & 7 | (m & 8) << 1) as i16, (m >> 4 & 7 | (m >> 4 & 8) << 1) as i16);
        t.pairs[m] = super::code::half_pair(a, b, 2) as u8;
        t.pairs[256 + m] = super::code::half_pair(a, b, 3) as u8;
        t.pairs[512 + m] = super::code::quant_2p(a, b, 2) as u8;
        t.pairs[768 + m] = super::code::quant_2p(a, b, 3) as u8;
        m += 1;
    }
    m = 0;
    while m < 16 {
        t.one[m] = m as u8;
        t.one[16 + m] = (m & 3 | m >> 3 << 2) as u8;
        m += 1;
    }
    t
};
/// The bit b of the six octets, that of the first one in bit 0.
#[inline(always)]
fn gather(w: u64, b: u32) -> usize {
    ((w >> b & 0x0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as usize
}
#[inline]
#[target_feature(enable = "neon")]
fn order(v: uint8x8_t, by: &[u8; 8]) -> uint8x8_t {
    vqtbl1_u8(vcombine_u8(v, vdup_n_u8(0)), vcreate_u8(u64::from_le_bytes(*by)))
}
/// `quant_6p` for n = 4; an octet per position.
#[inline]
#[target_feature(enable = "neon")]
fn six(p: u64) -> i32 {
    let word = |v: uint8x8_t| vget_lane_u64::<0>(vreinterpret_u64_u8(v));
    let m = gather(p, 3) & 63;
    let (v, kind) = (order(vcreate_u8(p), &SIX.halves[m]), SIX.kind[m]);
    let m = ((gather(word(v), 2) & 63) + (kind as usize & 192)).min(191);
    let (v, form) = (order(v, &SIX.quarters[m]), SIX.form[m]);
    let f = form as usize & 56;
    let w = word(order(v, &SIX.eighths[(f + (gather(word(v), 1) & 7)).min(47)]));
    let parts = &PARTS[(f >> 3).min(5)];
    // two positions of four bits each in the octets 0, 2 and 4
    let w = w & 0x0707_0707_0707 | w >> 1 & 0x0808_0808_0808;
    let w = (w | w >> 4) & 0x00ff_00ff_00ff;
    let t = w | parts.tables;
    let pair = |i: usize| (SIX.pairs[(t >> (16 * i)) as usize & 1023] as u64) << (parts.pair[i] & 63);
    let alone = |i: usize| (SIX.one[(w >> (16 + 4 * i)) as usize & 15 | parts.alone[i].1 as usize & 16] as u64) << (parts.alone[i].0 & 63);
    let l = pair(0) | pair(1) | pair(2) | alone(0) | alone(1);
    (l as u32 | (kind | form) & !0xffff) as i32
}
/// The indices of the tracks for 64, 72 or 88 bits.
#[inline(never)]
#[target_feature(enable = "neon")]
pub fn indices(bits: u8, pos: &[u64; 4]) -> [i32; 4] {
    if bits == 88 {
        return [six(pos[0]), six(pos[1]), six(pos[2]), six(pos[3])];
    }
    // by pulses
    let v = |t: usize| {
        let v = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(pos[t])));
        (vget_low_s16(v), vget_high_s16(v))
    };
    let (a, b, c, d) = (v(0), v(1), v(2), v(3));
    let zip = |a: int16x4_t, b: int16x4_t, c: int16x4_t, d: int16x4_t| {
        let (x, y) = (vzip1_s16(a, b), vzip1_s16(c, d));
        let (z, w) = (vzip2_s16(a, b), vzip2_s16(c, d));
        let two = |x: int16x4_t, y: int16x4_t| {
            let v = vzipq_s32(vreinterpretq_s32_s16(vcombine_s16(x, x)), vreinterpretq_s32_s16(vcombine_s16(y, y))).0;
            (vmovl_s16(vget_low_s16(vreinterpretq_s16_s32(v))), vmovl_high_s16(vreinterpretq_s16_s32(v)))
        };
        (two(x, y), two(z, w))
    };
    let ((p0, p1), (p2, p3)) = zip(a.0, b.0, c.0, d.0);
    let ((p4, _), _) = zip(a.1, b.1, c.1, d.1);
    let l = match bits {
        64 => four([p0, p1, p2, p3], 4),
        _ => {
            let (l4, l5) = (four([p0, p1, p2, p3], 4), five([p0, p1, p2, p3, p4], 4));
            vcombine_s32(vget_low_s32(l5), vget_high_s32(l4))
        }
    };
    let mut r = [0; 4];
    // SAFETY: 4 writable i32.
    unsafe { vst1q_s32(r.as_mut_ptr(), l) };
    r
}
