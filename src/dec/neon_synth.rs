//! NEON versions of the synthesis kernels: excitation to 12.8 kHz speech, the
//! high band, and the filters between the sampling rates.

use super::kernels::*;
use crate::neon::*;
use crate::simd::seal64;
use crate::tables::{FIR_7K, FIR_UP};
use core::arch::aarch64::*;

/// Two 32-bit values in one register, by way of a general register: one move.
#[inline]
#[target_feature(enable = "neon")]
fn pair(a: i64, b: i64) -> int32x2_t {
    vcreate_s32(seal64(a & 0xffff_ffff | b << 32) as u64)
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

/// Four outputs of 1/A(z) at a time: the part of the 16 before them in vectors,
/// 64-bit sums, the part they have in each other one by one.
#[inline]
#[target_feature(enable = "neon")]
pub fn low_band(a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut LowBand, o50: &mut [i16; L_SUBFR], o400: &mut [i16; L_SUBFR]) {
    // t[k] holds a[k + 1], a[k + 2]; zeros past the end
    let mut t = [vdup_n_s32(0); M + 2];
    for k in 0..M {
        t[k] = pair(a[k + 1] as i64, if k + 2 <= M { a[k + 2] as i64 } else { 0 });
    }
    // h[i]: the outputs 16 - 2i and 15 - 2i before the next
    let mut h: [int32x2_t; 8] = core::array::from_fn(|i| pair(m.syn[2 * i] as i64, m.syn[2 * i + 1] as i64));
    let (a1, a2, a3) = (a[1] as i64, a[2] as i64, a[3] as i64);
    let mut tail = LowTail::new(m);
    for ((e, o50), o400) in e.chunks_exact(4).zip(o50.chunks_exact_mut(4)).zip(o400.chunks_exact_mut(4)) {
        let mut s0 = vshll_n_s32::<11>(vcreate_s32(e[0] as u32 as u64 | (e[1] as u32 as u64) << 32));
        let mut s1 = vshll_n_s32::<11>(vcreate_s32(e[2] as u32 as u64 | (e[3] as u32 as u64) << 32));
        for i in 0..8 {
            s0 = vmlsl_lane_s32::<0>(s0, t[15 - 2 * i], h[i]);
            s0 = vmlsl_lane_s32::<1>(s0, t[14 - 2 * i], h[i]);
            s1 = vmlsl_lane_s32::<0>(s1, t[17 - 2 * i], h[i]);
            s1 = vmlsl_lane_s32::<1>(s1, t[16 - 2 * i], h[i]);
        }
        let y0 = syn_out(vgetq_lane_s64::<0>(s0));
        let y1 = syn_out(vgetq_lane_s64::<1>(s0) - a1 * y0 as i64);
        let y2 = syn_out(vgetq_lane_s64::<0>(s1) - a2 * y0 as i64 - a1 * y1 as i64);
        let y3 = syn_out(vgetq_lane_s64::<1>(s1) - a3 * y0 as i64 - a2 * y1 as i64 - a1 * y2 as i64);
        h = [h[2], h[3], h[4], h[5], h[6], h[7], pair(y0 as i64, y1 as i64), pair(y2 as i64, y3 as i64)];
        (o50[0], o400[0]) = tail.step(y0);
        (o50[1], o400[1]) = tail.step(y1);
        (o50[2], o400[2]) = tail.step(y2);
        (o50[3], o400[3]) = tail.step(y3);
    }
    tail.save(m);
    for (m, h) in m.syn.chunks_exact_mut(2).zip(h) {
        (m[0], m[1]) = (vget_lane_s32::<0>(h), vget_lane_s32::<1>(h));
    }
}

const BLOCKS: usize = L_SUBFR / 4;

/// `low_band` for a subframe in which nothing saturates; otherwise returns
/// false and leaves `m` alone.
#[inline]
#[target_feature(enable = "neon")]
pub fn low_band_fast(
    a: &[i16; M + 1],
    e: &[i32; L_SUBFR],
    m: &mut LowBand,
    o50: &mut [i16; 24 + L_SUBFR],
    o400: &mut [i16; L_SUBFR],
    out: &mut [i16; L_SUBFR16K],
) -> bool {
    // the 50 Hz filter runs on half of the C's outputs, exact for even ones:
    // all but the positive rail
    if (m.hp50.y1 | m.hp50.y2) & 1 != 0 {
        return false;
    }
    let mut n = *m;
    let mut y = [[0i32; 4]; 4 + BLOCKS];
    y[..4].as_flattened_mut().copy_from_slice(&m.syn);
    let ok = syn_fast(a, e, &mut y) && tail_fast(y.last_chunk().unwrap(), &mut n, o50, o400, out);
    if ok {
        n.syn.copy_from_slice(y[BLOCKS..].as_flattened());
        *m = n;
    }
    ok
}

/// 1/A(z), four outputs at a time, behind the 16 before them in `y`. What the
/// last seven outputs add to the next is scalar: vectors would have to get them
/// from the general registers and the sums back, within the recursion. The nine
/// or more before them have the time, even by way of the memory.
#[inline]
#[target_feature(enable = "neon")]
fn syn_fast(a: &[i16; M + 1], e: &[i32; L_SUBFR], y: &mut [[i32; 4]; 4 + BLOCKS]) -> bool {
    let c = |k: usize| if k <= M { -(a[k] as i64) } else { 0 };
    // t[k] holds -a[k + 5], -a[k + 6]; zeros past the end
    let t: [int32x2_t; 14] = core::array::from_fn(|k| pair(c(k + 5), c(k + 6)));
    let c: [i64; 8] = core::array::from_fn(c);
    // what the outputs before block b - 1 give to block b
    let past = |y: &[[i32; 4]; 3], e: &[i32; 4]| {
        let e = ld4x32(e);
        let mut s0 = vshll_n_s32::<11>(vget_low_s32(e));
        let mut s1 = vshll_high_n_s32::<11>(e);
        macro_rules! taps {
            ($h:ident, $($k:literal $l:literal),*) => { $(
                s0 = vmlal_laneq_s32::<$l>(s0, t[$k], $h);
                s1 = vmlal_laneq_s32::<$l>(s1, t[$k + 2], $h);
            )* };
        }
        let h = ld4x32(&y[0]);
        taps!(h, 11 0, 10 1, 9 2, 8 3);
        let h = ld4x32(&y[1]);
        taps!(h, 7 0, 6 1, 5 2, 4 3);
        let h = ld4x32(&y[2]);
        taps!(h, 3 0, 2 1, 1 2, 0 3);
        (s0, s1)
    };
    let mut p = y[3].map(|v| v as i64);
    let mut bad = 0u64;
    let mut s = past(y[..3].first_chunk().unwrap(), e[..4].first_chunk().unwrap());
    for b in 0..BLOCKS {
        // a block ahead: the multiplications below, all waiting for each other,
        // keep the CPU from looking far beyond them
        let (s0, s1) = s;
        if b + 1 < BLOCKS {
            s = past(y[b + 1..].first_chunk().unwrap(), e[4 * b + 4..].first_chunk().unwrap());
        }
        let s = [vgetq_lane_s64::<0>(s0), vgetq_lane_s64::<1>(s0), vgetq_lane_s64::<0>(s1), vgetq_lane_s64::<1>(s1)];
        // the oldest first: the newest, just made, goes in last
        let r0 = mac(mac(c[4].wrapping_mul(p[0]), c[3], p[1]), c[2], p[2]).wrapping_add(s[0]);
        let r1 = mac(mac(c[5].wrapping_mul(p[0]), c[4], p[1]), c[3], p[2]).wrapping_add(s[1]);
        let r2 = mac(mac(c[6].wrapping_mul(p[0]), c[5], p[1]), c[4], p[2]).wrapping_add(s[2]);
        let r3 = mac(mac(c[7].wrapping_mul(p[0]), c[6], p[1]), c[5], p[2]).wrapping_add(s[3]);
        let mut out = |t: i64| {
            bad |= t.wrapping_add(1 << 39) as u64;
            t >> 12
        };
        let y0 = out(mac(r0, c[1], p[3]));
        let y1 = out(mac(mac(r1, c[2], p[3]), c[1], y0));
        let y2 = out(mac(mac(mac(r2, c[3], p[3]), c[2], y0), c[1], y1));
        let y3 = out(mac(mac(mac(mac(r3, c[4], p[3]), c[3], y0), c[2], y1), c[1], y2));
        p = [y0, y1, y2, y3];
        y[b + 4] = p.map(|v| v as i32);
    }
    bad >> 40 == 0
}

#[inline(always)]
fn mac(s: i64, c: i64, y: i64) -> i64 {
    seal64(s.wrapping_add(c.wrapping_mul(y)))
}

/// One of the high passes, l = r + c * (x - 2 x1 + x2) + a1 * y1 - a2 * y2 with
/// y = l >> shift, one multiplication for the three inputs.
#[derive(Clone, Copy)]
struct Pass {
    /// What the inputs so far give to the next output, and to the one after.
    v1: i64,
    v2: i64,
    y1: i64,
    y2: i64,
}
impl Pass {
    #[inline(always)]
    fn new(c: i64, x0: i16, x1: i16, y1: i64, y2: i64) -> Self {
        Self { v1: 8192 + c * (x1 as i64 - 2 * x0 as i64), v2: 8192 + c * x0 as i64, y1, y2 }
    }
    /// The sum for input x; the caller makes the output of it.
    #[inline(always)]
    fn sum(&mut self, c: i64, a1: i64, a2: i64, x: i64) -> i64 {
        let u = seal64(x.wrapping_mul(c));
        let v = seal64(self.v1.wrapping_add(u));
        self.v1 = seal64(self.v2.wrapping_sub(u << 1));
        self.v2 = seal64(u.wrapping_add(8192));
        mac(mac(v, self.y2, -a2), self.y1, a1)
    }
    #[inline(always)]
    fn put(&mut self, y: i64) {
        (self.y1, self.y2) = (y, self.y1);
    }
}

/// De-emphasis and both high passes, sample by sample, and `up_samp` for the
/// vector units, which have nothing to do meanwhile.
#[inline]
#[target_feature(enable = "neon")]
fn tail_fast(
    syn: &[[i32; 4]; BLOCKS],
    m: &mut LowBand,
    o50: &mut [i16; 24 + L_SUBFR],
    o400: &mut [i16; L_SUBFR],
    out: &mut [i16; L_SUBFR16K],
) -> bool {
    let mut x = [[0i64; 4]; BLOCKS];
    for (x, s) in x.iter_mut().zip(syn) {
        let (s, half) = (ld4x32(s), vdupq_n_s64(0x4000));
        let (l, u) = (vshll_n_s32::<7>(vget_low_s32(s)), vshll_high_n_s32::<7>(s));
        st2x64(x, (vaddq_s64(l, half), vaddq_s64(u, half)));
    }
    let mut de = m.deemph as i64;
    let mut g = Pass::new(8106 << 14, m.hp50.x0, m.hp50.x1, m.hp50.y1 as i64 >> 1, m.hp50.y2 as i64 >> 1);
    let mut h = Pass::new(3660 << 13, m.hp400.x0, m.hp400.x1, m.hp400.y1 as i64, m.hp400.y2 as i64);
    let (mut y_de, mut y_50, mut y_400) = ([[0i32; 4]; BLOCKS], [[0i32; 4]; BLOCKS], [[0i32; 4]; BLOCKS]);
    // the history of `up_samp`
    let mut w = [vdupq_n_s16(0); 4 + BLOCKS];
    for i in 0..4 {
        w[i] = ld8(at(o50, 4 * i + 1));
    }
    let mut new8 = ld8(at(o50, 16));
    // the bits that must be zero
    let mut bad = vdupq_n_s32(0);
    let mut vectors = |b: usize, d: &[i32; 4], l: &[i32; 4], q: &[i32; 4]| {
        let (d, l, q) = (ld4x32(d), ld4x32(l), ld4x32(q));
        bad = vorrq_s32(bad, veorq_s32(d, vmovl_s16(vmovn_s32(d))));
        // the output is within 16 bits, more than what the C asks for
        let o = vaddq_s32(l, vdupq_n_s32(0x1000));
        bad = vorrq_s32(bad, veorq_s32(o, vshrq_n_s32::<3>(vshlq_n_s32::<3>(o))));
        let new = vshrn_n_s32::<13>(o);
        st4(at_mut(o50, 24 + 4 * b), new);
        st4(at_mut(o400, 4 * b), vrshrn_n_s32::<15>(q));
        // 17 to 24 and 20 to 27 of this group's inputs; 1 to 8 and 9 to 16 were
        // 17 to 24 of earlier ones
        let old = new8;
        new8 = vcombine_s16(vget_high_s16(old), new);
        w[b + 4] = vextq_s16::<1>(old, vcombine_s16(new, new));
        up4_of(out[5 * b..5 * b + 5].first_chunk_mut().unwrap(), w[b], w[b + 2], w[b + 4], new8);
    };
    for b in 0..BLOCKS {
        if b > 0 {
            vectors(b - 1, &y_de[b - 1], &y_50[b - 1], &y_400[b - 1]);
        }
        macro_rules! step {
            ($($i:literal),*) => { $(
                de = mac(x[b][$i], de, 22282) >> 15;
                y_de[b][$i] = de as i32;
                let l = g.sum(8106 << 14, 32422, 16042, de) >> 14;
                g.put(l);
                y_50[b][$i] = l as i32;
                let l = h.sum(3660 << 13, 29280, 14160, (l + 0x1000) >> 13);
                // l >> 13 in 32 bits, half of that
                h.put((l << 19) >> 33);
                y_400[b][$i] = h.y1 as i32;
            )* };
        }
        step!(0, 1, 2, 3);
    }
    vectors(BLOCKS - 1, &y_de[BLOCKS - 1], &y_50[BLOCKS - 1], &y_400[BLOCKS - 1]);
    let d = &y_de[BLOCKS - 1];
    m.deemph = d[3] as i16;
    // twice the outputs, as the C has them
    m.hp50 = Hp { y1: (g.y1 << 1) as i32, y2: (g.y2 << 1) as i32, x0: d[3] as i16, x1: d[2] as i16 };
    m.hp400 = Hp { y1: h.y1 as i32, y2: h.y2 as i32, x0: o50[24 + L_SUBFR - 1], x1: o50[24 + L_SUBFR - 2] };
    vmaxvq_u32(vreinterpretq_u32_s32(bad)) == 0
}

#[inline]
#[target_feature(enable = "neon")]
fn ld4x32(x: &[i32; 4]) -> int32x4_t {
    // SAFETY: `x` points to 4 readable i32.
    unsafe { vld1q_s32(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn st2x64(x: &mut [i64; 4], v: (int64x2_t, int64x2_t)) {
    let (a, b) = x.split_at_mut(2);
    // SAFETY: `a` and `b` point to 2 writable i64 each.
    unsafe {
        vst1q_s64(a.as_mut_ptr(), v.0);
        vst1q_s64(b.as_mut_ptr(), v.1);
    }
}

/// `round(-shl32(l, 4))`: the wrapping negation makes both rails -32768 / 32767
/// as in the C.
#[inline(always)]
fn wb_out(l: u32) -> u32 {
    let r = (l << 4) as i32;
    if r >> 4 != l as i32 {
        keep_branch();
        return -32768i32 as u32;
    }
    let r = r.wrapping_neg();
    if r > i32::MAX - 0x8000 {
        keep_branch();
        return 32767;
    }
    ((r + 0x8000) >> 16) as u32
}

#[inline]
#[target_feature(enable = "neon")]
fn wb_syn_filt<const N: usize>(a: &[i16; M16K + 1], x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
    let t: Taps<N> = taps(a);
    let (a1, a2, a3) = (a[1] as u32, a[2] as u32, a[3] as u32);
    let mut g = ld4(at(mem, 0));
    let (mut h0, mut h1) = (ld8(at(mem, 4)), ld8(at(mem, 12)));
    for x in x.chunks_exact_mut(4) {
        let x = at_mut(x, 0);
        let mut s = vshll_n_s16::<11>(ld4(x));
        if N == 20 {
            s = vmlsl_lane_s16::<0>(s, t[N - 1], g);
            s = vmlsl_lane_s16::<1>(s, t[N - 2], g);
            s = vmlsl_lane_s16::<2>(s, t[N - 3], g);
            s = vmlsl_lane_s16::<3>(s, t[N - 4], g);
            g = vget_low_s16(h0);
        }
        let s = lanes_u32(vnegq_s32(iir4_hist(s, &t, h0, h1)));
        let y0 = wb_out(s[0]);
        let y1 = wb_out(s[1].wrapping_add(a1.wrapping_mul(y0)));
        let y2 = wb_out(s[2].wrapping_add(a2.wrapping_mul(y0)).wrapping_add(a1.wrapping_mul(y1)));
        let y3 = wb_out(s[3].wrapping_add(a3.wrapping_mul(y0)).wrapping_add(a2.wrapping_mul(y1)).wrapping_add(a1.wrapping_mul(y2)));
        let v = pack4([y0 as i32, y1 as i32, y2 as i32, y3 as i32]);
        st4(x, v);
        h0 = vextq_s16::<4>(h0, h1);
        h1 = vcombine_s16(vget_high_s16(h1), v);
    }
    if N == 20 {
        st4(at_mut(mem, 0), g);
    }
    st8(at_mut(mem, 4), h0);
    st8(at_mut(mem, 12), h1);
}

#[inline]
#[target_feature(enable = "neon")]
pub fn wb_syn<const N: usize, const H: usize>(a: &[i16; M16K + 1], x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
    let Some(mut f) = High::<H>::new::<N>(a, mem, &x[..4]) else { return wb_syn_filt::<N>(a, x, mem) };
    let mut y = [0i16; L_SUBFR16K];
    for (b, y) in y.chunks_exact_mut(4).enumerate() {
        f.block(&x[(4 * b + 4).min(L_SUBFR16K - 4)..], y);
    }
    if !f.ok() {
        return wb_syn_filt::<N>(a, x, mem);
    }
    *x = y;
    mem[M16K - N..].copy_from_slice(&y[L_SUBFR16K - N..]);
}

/// `wb_syn_filt` for as long as no output saturates, four outputs at a time.
/// What the last seven add to the next is scalar, as in `Syn`. The `4 * H`
/// before them have the time to go through vectors.
///
/// Outputs 0 and 1 of a block have their sums in one 64-bit register, 2 and 3 in
/// another, so that one multiplication serves two taps. The lower sum is kept
/// 2^31 too large: never negative, it takes nothing from the upper one.
struct High<const H: usize> {
    /// t[m][i]: the taps for output i of the block m + 2 before; zeros past the end
    t: [[int16x4_t; 4]; H],
    /// q[k]: taps k and k + 1; no tap 0
    q: [i64; 7],
    k: [i64; 2],
    /// what the blocks before the last give to the next: a block ahead, as in `syn_fast`
    s: int32x4_t,
    /// h[m]: the block m + 1 before the next
    h: [int16x4_t; H],
    /// the two halves of the last block
    last: [int16x4_t; 2],
    p: [i64; 4],
    bad: int32x4_t,
}
/// The lower halves of two, in one.
#[inline]
#[target_feature(enable = "neon")]
fn whole(v: [int16x4_t; 2]) -> int16x4_t {
    vreinterpret_s16_s32(vzip1_s32(vreinterpret_s32_s16(v[0]), vreinterpret_s32_s16(v[1])))
}
/// What the lower outputs of `High`, taken from the sums as they are, have too much.
const OVER: i64 = 1 << (31 - 12);
impl<const H: usize> High<H> {
    /// `x`: the first four inputs. None if a sum, whole or in part, could leave 32 bits.
    #[inline]
    #[target_feature(enable = "neon")]
    fn new<const N: usize>(a: &[i16; M16K + 1], mem: &[i16; M16K], x: &[i16]) -> Option<Self> {
        // 2^26 + 2^11 + 2^15 * this
        if a[1..=N].iter().map(|v| v.unsigned_abs() as u32).sum::<u32>() >= 65536 - 2048 - 1 || a.contains(&i16::MIN) {
            return None;
        }
        let mut b = [0i16; 32];
        for (b, a) in b[..=N].iter_mut().zip(a) {
            *b = -a;
        }
        let c = |k: usize| if k > 0 { -(a[k] as i64) } else { 0 };
        let q: [i64; 7] = core::array::from_fn(|k| c(k) + (c(k + 1) << 32));
        let p: [i64; 4] = core::array::from_fn(|i| mem[16 + i] as i64);
        let halves = |v: int16x4_t| [v, vext_s16::<2>(v, v)];
        let mut f = Self {
            t: core::array::from_fn(|m| core::array::from_fn(|i| ld4(at(&b, 8 + 4 * m - i)))),
            q,
            k: [q[4] + q[2] + q[0], q[6] + q[4] + q[2] + q[0]].map(|q| q.wrapping_mul(-OVER)),
            s: vdupq_n_s32(0),
            h: core::array::from_fn(|m| ld4(at(mem, 12 - 4 * m))),
            last: halves(ld4(at(mem, 12))),
            p: [p[0] + OVER, p[1], p[2] + OVER, p[3]],
            bad: vdupq_n_s32(0),
        };
        f.s = f.past(x);
        f.last = halves(ld4(at(mem, 16)));
        Some(f)
    }
    /// What all but the block to come give to the block after it, input `x`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn past(&mut self, x: &[i16]) -> int32x4_t {
        let (t, h, last) = (&self.t, &mut self.h, self.last);
        // the rounding is in, a shift is left
        let round = vreinterpretq_s32_u64(vdupq_n_u64(0x800_8000_0800));
        let mut s = vaddq_s32(vshll_n_s16::<11>(ld4(at(x, 0))), round);
        for m in (1..H).rev() {
            s = vmlal_lane_s16::<0>(s, t[m][0], h[m]);
            s = vmlal_lane_s16::<1>(s, t[m][1], h[m]);
            s = vmlal_lane_s16::<2>(s, t[m][2], h[m]);
            s = vmlal_lane_s16::<3>(s, t[m][3], h[m]);
        }
        s = vmlal_lane_s16::<0>(s, t[0][0], last[0]);
        s = vmlal_lane_s16::<1>(s, t[0][1], last[0]);
        s = vmlal_lane_s16::<0>(s, t[0][2], last[1]);
        s = vmlal_lane_s16::<1>(s, t[0][3], last[1]);
        for m in (2..H).rev() {
            h[m] = h[m - 1];
        }
        h[1] = whole(last);
        s
    }
    /// The next four outputs; `x`: the input of the four after them.
    #[inline]
    #[target_feature(enable = "neon")]
    fn block(&mut self, x: &[i16], y: &mut [i16]) {
        let s = vreinterpretq_s64_s32(self.s);
        self.s = self.past(x);
        let (q, k, p) = (&self.q, &self.k, &self.p);
        let r0 = mac(mac(mac(k[0], q[4], p[0]), q[3], p[1]), q[2], p[2]).wrapping_add(vgetq_lane_s64::<0>(s));
        let r2 = mac(mac(mac(k[1], q[6], p[0]), q[5], p[1]), q[4], p[2]).wrapping_add(vgetq_lane_s64::<1>(s));
        let lower = |r: i64| (r as u32 >> 12) as i64;
        let r0 = mac(r0, q[1], p[3]);
        let y0 = lower(r0);
        let r0 = mac(r0, q[0], y0);
        let y1 = r0 >> 44;
        let r2 = mac(mac(mac(r2, q[3], p[3]), q[2], y0), q[1], y1);
        let y2 = lower(r2);
        let r2 = mac(r2, q[0], y2);
        self.p = [y0, y1, y2, r2 >> 44];
        let r = [r0, r2].map(|r| vreinterpretq_s32_s64(vcombine_s64(vcreate_s64(r as u64), vdup_n_s64(0))));
        // 28 bits or saturated
        let over = vreinterpretq_s32_u64(vdupq_n_u64(0x800_0000_8800_0000));
        self.bad = vorrq_s32(self.bad, vorrq_s32(vaddq_s32(r[0], over), vaddq_s32(r[1], over)));
        self.last = r.map(|r| vshrn_n_s32::<12>(r));
        st4(at_mut(y, 0), whole(self.last));
    }
    /// No output so far saturates.
    #[inline]
    #[target_feature(enable = "neon")]
    fn ok(&self) -> bool {
        vmaxv_u32(vreinterpret_u32_s32(vget_low_s32(self.bad))) >> 28 == 0
    }
}

/// Symmetric FIR: samples at the same distance from the middle are added first.
/// In 16 bits, if none is past half of the range.
#[inline]
#[target_feature(enable = "neon")]
pub fn low_pass_7k(out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
    // unsigned: the magnitude of -32768 is 32768
    let size = |x: int16x8_t| vreinterpretq_u16_s16(vabsq_s16(x));
    let mut m = size(ld8(at(x, 102)));
    for x in x.chunks_exact(8) {
        m = vmaxq_u16(m, size(ld8(at(x, 0))));
    }
    if vmaxvq_u16(m) >= 0x4000 {
        return low_pass_7k_loud(out, x);
    }
    band_pass(out, x, at(&FIR_7K, 0));
}
#[inline]
#[target_feature(enable = "neon")]
fn low_pass_7k_loud(out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
    let f = &FIR_7K;
    for (i, out) in out.chunks_exact_mut(8).enumerate() {
        let x: &[i16; 38] = at(x, 8 * i);
        // the outer pair wraps in 16 bits, the others do not
        let v = vaddq_s16(ld8(at(x, 0)), ld8(at(x, 30)));
        let mut lo = vmlal_n_s16(vdupq_n_s32(0x4000), vget_low_s16(v), f[0]);
        let mut hi = vmlal_high_n_s16(vdupq_n_s32(0x4000), v, f[0]);
        let c = ld8(at(x, 15));
        lo = vmlal_n_s16(lo, vget_low_s16(c), f[15]);
        hi = vmlal_high_n_s16(hi, c, f[15]);
        for k in 1..15 {
            if k == 7 {
                continue; // zero tap
            }
            let (p, q) = (ld8(at(x, k)), ld8(at(x, 30 - k)));
            lo = vmlaq_n_s32(lo, vaddl_s16(vget_low_s16(p), vget_low_s16(q)), f[k] as i32);
            hi = vmlaq_n_s32(hi, vaddl_high_s16(p, q), f[k] as i32);
        }
        st8(at_mut(out, 0), vshrn_high_n_s32::<15>(vshrn_n_s32::<15>(lo), hi));
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn up_samp(out: &mut [i16; L_SUBFR16K], x: &[i16; 24 + L_SUBFR]) {
    for (j, out) in out.chunks_exact_mut(5).enumerate() {
        up4(out.first_chunk_mut().unwrap(), at(x, 4 * j + 1));
    }
}
/// Column i: what input i of a group of 27 is worth to each of its four outputs.
static UP_COLUMNS: [[i16; 4]; 28] = {
    let mut t = [[0; 4]; 28];
    let mut i = 0;
    while i < 4 * 24 {
        t[i / 24 + i % 24][i / 24] = FIR_UP[i / 24][i % 24];
        i += 1;
    }
    t
};
/// Five outputs of `up_samp` for four inputs: the input itself and one from each
/// of the four filters.
#[inline]
#[target_feature(enable = "neon")]
fn up4(out: &mut [i16; 5], x: &[i16; 27]) {
    up4_of(out, ld8(at(x, 0)), ld8(at(x, 8)), ld8(at(x, 16)), ld8(at(x, 19)))
}
/// `up4` of 24 inputs in `x0` to `x2` and three more at the end of `x3`.
#[inline]
#[target_feature(enable = "neon")]
fn up4_of(out: &mut [i16; 5], x0: int16x8_t, x1: int16x8_t, x2: int16x8_t, x3: int16x8_t) {
    let c = &UP_COLUMNS;
    let mut s = vdupq_n_s32(0x2000);
    let mut u = vmull_laneq_s16::<0>(ld4(&c[8]), x1);
    macro_rules! mac {
        ($s:ident, $x:ident, $($i:literal $l:literal),*) => { $( $s = vmlal_laneq_s16::<$l>($s, ld4(&c[$i]), $x); )* };
    }
    mac!(s, x0, 0 0, 1 1, 2 2, 3 3, 4 4, 5 5, 6 6, 7 7);
    mac!(u, x1, 9 1, 10 2, 11 3, 12 4, 13 5, 14 6, 15 7);
    mac!(s, x2, 16 0, 17 1, 18 2, 19 3, 20 4, 21 5);
    mac!(u, x2, 22 6, 23 7);
    mac!(u, x3, 24 5, 25 6, 26 7);
    // SAFETY: `out` points to 5 writable i16.
    unsafe { vst1q_lane_s16::<3>(out.as_mut_ptr(), x1) };
    st4(at_mut(out, 1), vqshrn_n_s32::<14>(vaddq_s32(s, u)));
}
