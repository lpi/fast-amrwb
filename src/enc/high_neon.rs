//! NEON versions of the high band's kernels. A kernel that returns `None` has
//! seen a signal too loud for it: the scalar one takes over.

use super::filter::HighPass;
use super::high::*;
use super::neon::in_gpr;
use crate::dec::kernels::{L_SUBFR, L_SUBFR16K, M};
use crate::neon::*;
use crate::simd::Neon;
use core::arch::aarch64::*;

impl HighBand for Neon {
    #[inline(always)]
    fn low_band_enc(self, a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut Low) -> [i16; L_SUBFR] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { low_band_quiet(&[*a], &[*e], m) }.unwrap_or_else(|| low_band(self, a, e, m))
    }
    #[inline(always)]
    fn colour(self, hf: &mut [i16; L_SUBFR16K], g: i16, a: &[i16; M + 1]) -> [i16; M + 1] {
        // SAFETY: as above.
        unsafe { colour(hf, g, a) }
    }
    #[inline(always)]
    fn low_band_frame(self, a: &[[i16; M + 1]; 4], x: &[[i16; L_SUBFR]; 4], q: i16, m: &mut Low) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { low_band_frame(self, a, x, q, m) }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn colour(hf: &mut [i16; L_SUBFR16K], g: i16, a: &[i16; M + 1]) -> [i16; M + 1] {
    for x in hf.as_chunks_mut::<8>().0 {
        st8(x, vqdmulhq_n_s16(ld8(x), g));
    }
    let mut r = [a[0]; M + 1];
    for i in [1, 9] {
        // the factor is positive: this saturates like the scalar product
        st8(at_mut(&mut r, i), vqrdmulhq_s16(ld8(at(a, i)), ld8(at(&HF_POWERS, i - 1))));
    }
    r
}

#[inline]
#[target_feature(enable = "neon")]
fn low_band_frame(k: Neon, a: &[[i16; M + 1]; 4], x: &[[i16; L_SUBFR]; 4], q: i16, m: &mut Low) {
    // `low_input`
    let mut e = [[0i32; L_SUBFR]; 4];
    let mut most = vdupq_n_s32(0);
    for ((a, x), e) in a.iter().zip(x).zip(&mut e) {
        let a0 = vdupq_n_s16(a[0] >> q);
        for (x, e) in x.as_chunks::<8>().0.iter().zip(e.as_chunks_mut::<8>().0) {
            let x = ld8(x);
            let (u, v) = (vqdmull_s16(vget_low_s16(x), vget_low_s16(a0)), vqdmull_high_s16(x, a0));
            most = vmaxq_s32(most, vmaxq_s32(vqabsq_s32(u), vqabsq_s32(v)));
            // SAFETY: `e` has room for 8 i32.
            unsafe { vst1q_s32_x2(e.as_mut_ptr(), int32x4x2_t(u, v)) }
        }
    }
    // One subframe that is too loud makes the work on all four useless. So this
    // guesses first, with limits found on loud speech; `low_band_quiet` checks.
    let past = [m.deemph, m.hp400.x0, m.hp400.x1, m.hp50.x0];
    let quiet = past.iter().all(|v| v.unsigned_abs() < 16000) && vmaxvq_s32(most) < 3500 << 12;
    if !quiet || low_band_quiet(a, &e, m).is_none() {
        for (a, e) in a.iter().zip(&e) {
            k.low_band_enc(a, e, m);
        }
    }
}

/// 1.5 * 2^52: added to an integer below 2^51 in size, it puts the integer into
/// the low bits of the double.
const MAGIC: f64 = 6755399441055744.0;
/// Blocks in a subframe.
const BLOCKS: usize = L_SUBFR / 4;

/// The first four of `x`.
#[inline]
#[target_feature(enable = "neon")]
fn ld4s(x: &[i32; 4]) -> int32x4_t {
    // SAFETY: `x` points to 4 readable i32.
    unsafe { vld1q_s32(x.as_ptr()) }
}
#[inline]
#[target_feature(enable = "neon")]
fn ld2f(x: &[f64; M], o: usize) -> float64x2_t {
    let x: &[f64; 2] = x[o..o + 2].first_chunk().unwrap();
    // SAFETY: `x` points to 2 readable f64.
    unsafe { vld1q_f64(x.as_ptr()) }
}

/// Two 32-bit values in one register.
#[inline]
#[target_feature(enable = "neon")]
fn pair(a: i64, b: i64) -> int32x2_t {
    vcreate_s32(in_gpr(a & 0xffff_ffff | b << 32) as u64)
}

/// `v`, worked out before what follows.
#[inline]
#[target_feature(enable = "neon")]
fn first(mut v: int64x2_t) -> int64x2_t {
    // SAFETY: an empty instruction sequence; hands `v` back as it is.
    unsafe { core::arch::asm!("/* {0:v} */", inlateout(vreg) v, options(pure, nomem, nostack, preserves_flags)) }
    v
}

/// An empty instruction sequence that takes a value of each stage: what makes
/// them comes before it, what uses them after it. As in dec/neon_low.rs, against
/// the compiler putting one stage behind the other.
macro_rules! meet {
    ($r:expr; $($v:expr),*) => {
        // SAFETY: an empty instruction sequence; the registers stay as they are.
        unsafe { core::arch::asm!("/* {:x} */", $(meet!(@ $v)),*, inlateout(reg) $r, $(inlateout(vreg) $v),*, options(pure, nomem, nostack, preserves_flags)) }
    };
    (@ $x:expr) => { "/* {:v} */" };
}

/// The four recursions of `low_band_enc` in one loop, so that they overlap,
/// without any of the saturations: `None`, and `m` as it was, when one of them
/// could have mattered. The scheme is that of the decoder's `low_frame`
/// (dec/neon_low.rs): 1/A(z) and the de-emphasis in general registers, both high
/// passes in the two lanes of a vector, each stage on a block of four samples that
/// the one before it has finished in an earlier turn.
///
/// An output hi:lo of 1/A(z) is one number of 28 bits, Y = hi * 4096 + lo, and
/// the two sums of the double precision are one exact sum T: the output is T >> 12
/// where the C neither wraps nor saturates. In the same way the high passes are
/// exact 64-bit sums. That is checked at the end: all sums up to the first one out
/// of range are exact, so the first one is seen as such.
///
/// `N` subframes in one go. Of several, only the memory is wanted, and loud ones are
/// rare: an output of 1/A(z) out of range shows in the de-emphasis, which must not
/// saturate. Of one, this returns the outputs. It is what loud speech gets, so there
/// the de-emphasis saturates as in the C, and 1/A(z) has a check of its own. (The C
/// also saturates the input of the de-emphasis, to 32 bits. Where that does anything,
/// the output is past 16 bits with or without it.)
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(unused_assignments)]
fn low_band_quiet<const N: usize>(a: &[[i16; M + 1]; N], e: &[[i32; L_SUBFR]; N], m: &mut Low) -> Option<[i16; L_SUBFR]> {
    // the 50 Hz filter runs on half of the C's outputs: the filter leaves only even
    // numbers in y but where it saturated
    if (m.hp50.y1 | m.hp50.y2) & 1 != 0 {
        return None;
    }
    // -a[k]: doubles, and those of the newest outputs as integers
    let tf: [[f64; M]; N] = a.each_ref().map(|a| core::array::from_fn(|k| if k + 2 <= M { -(a[k + 2] as f64) } else { 0.0 }));
    let tis: [[i64; 8]; N] = a.each_ref().map(|a| core::array::from_fn(|k| -(a[k] as i64)));
    let mut ti = &tis[0];
    let (mut c5, mut c7, mut c9) = (ld2f(&tf[0], 3), ld2f(&tf[0], 5), ld2f(&tf[0], 7));
    let (mut c11, mut c13, mut c15) = (ld2f(&tf[0], 9), ld2f(&tf[0], 11), ld2f(&tf[0], 13));
    let e = e.as_flattened();
    let blocks = N * BLOCKS;
    // 1/A(z): the outputs behind 16 of history; the last five; for the next block
    // what the outputs before those five give to it. That is worked out a block
    // ahead: it takes a while.
    let past: [i64; M] = core::array::from_fn(|i| (m.syn_hi[i] as i64) << 12 | m.syn_lo[i] as i64);
    let mut y = [0f64; M + 4 * L_SUBFR];
    for (y, &m) in y.iter_mut().zip(&past) {
        *y = m as f64;
    }
    let mut p: [i64; 5] = core::array::from_fn(|i| past[11 + i]);
    let mut s = [0i64; 4];
    // de-emphasis: the last output, the last block
    let mut d = m.deemph as i64;
    let mut dq = vdupq_n_s32(0);

    // the high passes, [50 Hz, 400 Hz], the latter two blocks behind: with one, its
    // input would wait for the end of the last block. Their inputs take turns in
    // `x`, the differences of two of them in `df`.
    // the rounding: `rshrn` would do without, but is slower by two cycles
    let k = vdupq_n_s64(8192);
    let (a1, a2) = (pair(32422, 29280), pair(-16042, -14160));
    let c = vcombine_s32(pair(8106 << 14, 3660 << 13), pair(8106 << 14, 3660 << 13));
    let (mut y1, mut y2) = (pair(m.hp50.y1 as i64 >> 1, 0), pair(m.hp50.y2 as i64 >> 1, 0));
    let mut x = vcombine_s16(vdup_n_s16(0), vcreate_s16((m.hp50.x1 as u16 as u64) | (m.hp50.x0 as u16 as u64) << 32));
    let mut df = vdupq_n_s32(m.hp50.x0 as i32 - m.hp50.x1 as i32);
    // the last two blocks of 50 Hz outputs
    let mut o = [vdup_n_s16(0); 2];
    // bits 16 and up of the first, 30 and up of the second and 31 of the third must stay zero
    let (mut bad, mut bad_x, mut bad_y) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
    // the same for 1/A(z): bits 28 and up
    let mut bad_syn = 0;
    let mut out = [0i16; L_SUBFR];

    // One turn: 1/A(z) and de-emphasis of block g, if `$syn`; the high passes of
    // the blocks g - 1 and g - 3, if `$hp`. With `$syn` off, what the past gives to
    // block 0 is all there is of it, if `$ahead`.
    macro_rules! turn {
        ($g:expr, $syn:expr, $ahead:expr, $hp:expr) => {{
            let g: usize = $g;
            // -- 1/A(z): products of their own: chained multiply-adds would all
            // go to one multiplier. The newest output goes in last.
            let mul = |k: usize, y: i64| in_gpr(ti[k].wrapping_mul(y));
            let add = |a: i64, b: i64| a.wrapping_add(b);
            // MAGIC's own bits are above these 39
            let cut = |t: i64| t << 13 >> 25;
            let last = |r: i64, y: i64| cut(in_gpr(r.wrapping_add(ti[1].wrapping_mul(y))));
            let deemph = |y: i64, de: i64| {
                let d = in_gpr(in_gpr(0x4000).wrapping_add(in_gpr(y << 7)).wrapping_add(de.wrapping_mul(22282))) >> 15;
                if N > 1 || d == d as i16 as i64 {
                    d
                } else {
                    d >> 63 ^ 0x7fff
                }
            };
            let (mut n0, mut n1, mut n2, mut n3) = (0i64, 0i64, 0i64, 0i64);
            let (mut d0, mut d1, mut d2) = (0i64, 0i64, 0i64);

            // -- what the outputs before block g give to block g + 1: `h` starts
            // 16 before that. Two sums each: in one, each step would wait for the
            // one before
            let t = if $syn { g + 1 } else { 0 };
            let h: &[f64; M] = y[4 * t..].first_chunk().unwrap();
            macro_rules! tap {
                ($s:ident, $o:literal, $c:ident $l:literal) => {
                    if $ahead {
                        $s = vfmaq_laneq_f64::<$l>($s, ld2f(h, $o), $c)
                    }
                };
            }

            // -- the high passes
            macro_rules! step {
                ($u:expr) => {{
                    let t = first(vmlal_s32($u, y2, a2));
                    y2 = y1;
                    let l = first(vmlal_s32(t, y1, a1));
                    y1 = vshrn_n_s64::<14>(l);
                }};
            }

            // -- first quarter
            if $syn {
                n0 = last(add(add(add(s[0], mul(5, p[0])), add(mul(4, p[1]), mul(3, p[2]))), mul(2, p[3])), p[4]);
                d0 = deemph(n0, d);
            }
            let (mut v0, mut v1, mut v2, mut v3) = (k, k, k, k);
            if $hp {
                bad = vorrq_s32(bad, vaddq_s32(dq, vdupq_n_s32(0x8000)));
                let nx = vreinterpretq_s16_s32(vreinterpretq_s32_s16(vzip1q_s16(
                    vcombine_s16(vmovn_s32(dq), vdup_n_s16(0)),
                    vcombine_s16(o[0], vdup_n_s16(0)),
                )));
                let x1 = vextq_s16::<6>(x, nx);
                let (e0, e1) = (vsubl_s16(vget_low_s16(nx), vget_low_s16(x1)), vsubl_high_s16(nx, x1));
                let (f0, f1) = (vsubq_s32(e0, vextq_s32::<2>(df, e0)), vsubq_s32(e1, vextq_s32::<2>(e0, e1)));
                (x, df) = (nx, e1);
                v0 = vmlal_s32(k, vget_low_s32(f0), vget_low_s32(c));
                v1 = vmlal_high_s32(k, f0, c);
                v2 = vmlal_s32(k, vget_low_s32(f1), vget_low_s32(c));
                v3 = vmlal_high_s32(k, f1, c);
                step!(v0);
            }
            let (mut s0, mut s1) = (vdupq_n_f64(MAGIC), vdupq_n_f64(MAGIC));
            let (mut t0, mut t1) = (s0, s1);
            if $ahead {
                (t0, t1) = (vmulq_laneq_f64::<0>(ld2f(h, 1), c15), vmulq_laneq_f64::<0>(ld2f(h, 3), c15));
            }
            tap!(s0, 0, c15 1);
            tap!(s1, 2, c15 1);
            meet!(n0; y1, s0, t0, s1);
            // not before `meet`: that would need a register copy in the recursion
            let l0 = y1;

            // -- second quarter
            if $syn {
                n1 = last(add(add(add(s[1], mul(5, p[1])), add(mul(4, p[2]), mul(3, p[3]))), mul(2, p[4])), n0);
                d1 = deemph(n1, d0);
            }
            if $hp {
                step!(v1);
            }
            tap!(s0, 2, c13 1);
            tap!(t0, 3, c13 0);
            tap!(s1, 4, c13 1);
            tap!(t1, 5, c13 0);
            meet!(n1; y1, s0, t0, s1);
            let l1 = y1;

            // -- third quarter
            if $syn {
                let r = add(add(s[2], mul(7, p[0])), add(mul(6, p[1]), mul(5, p[2])));
                n2 = last(add(add(r, add(mul(4, p[3]), mul(3, p[4]))), mul(2, n0)), n1);
                d2 = deemph(n2, d1);
            }
            if $hp {
                step!(v2);
            }
            tap!(s0, 4, c11 1);
            tap!(t0, 5, c11 0);
            tap!(s1, 6, c11 1);
            tap!(t1, 7, c11 0);
            tap!(s0, 6, c9 1);
            tap!(t0, 7, c9 0);
            meet!(n2; y1, s0, t0, s1);
            let l2 = y1;

            // -- last quarter
            if $syn {
                let r = add(add(s[3], mul(7, p[1])), add(mul(6, p[2]), mul(5, p[3])));
                n3 = last(add(add(r, add(mul(4, p[4]), mul(3, n0))), mul(2, n1)), n2);
                d = deemph(n3, d2);
            }
            if $hp {
                step!(v3);
            }
            tap!(s1, 8, c9 1);
            tap!(t1, 9, c9 0);
            tap!(s0, 8, c7 1);
            tap!(t0, 9, c7 0);
            tap!(s1, 10, c7 1);
            tap!(s0, 10, c5 1);
            meet!(n3; y1, s0, t0, s1, t1);
            let l3 = y1;

            // -- ends
            if $ahead {
                let e = ld4s(e[4 * t..].first_chunk().unwrap());
                let s0 = vaddq_s64(vreinterpretq_s64_f64(vaddq_f64(s0, t0)), vshll_n_s32::<11>(vget_low_s32(e)));
                let s1 = vaddq_s64(vreinterpretq_s64_f64(vaddq_f64(s1, t1)), vshll_high_n_s32::<11>(e));
                s = [vgetq_lane_s64::<0>(s0), vgetq_lane_s64::<1>(s0), vgetq_lane_s64::<0>(s1), vgetq_lane_s64::<1>(s1)];
            }
            if $syn {
                p = [p[4], n0, n1, n2, n3];
                if N == 1 {
                    let past = |y: i64| y.wrapping_add(1 << 27);
                    bad_syn |= past(n0) | past(n1) | past(n2) | past(n3);
                }
                let to: &mut [f64; 4] = y[M + 4 * g..].first_chunk_mut().unwrap();
                *to = [n0 as f64, n1 as f64, n2 as f64, n3 as f64];
                dq = vcombine_s32(pair(d0, d1), pair(d2, d));
            }
            if $hp {
                let all = |v| vcombine_s32(v, vdup_n_s32(0));
                let (l01, l23) = (vzip1q_s32(all(l0), all(l1)), vzip1q_s32(all(l2), all(l3)));
                let (l01, l23) = (vreinterpretq_s64_s32(l01), vreinterpretq_s64_s32(l23));
                let l50 = vreinterpretq_s32_s64(vzip1q_s64(l01, l23));
                let l400 = vreinterpretq_s32_s64(vzip2q_s64(l01, l23));
                // The C saturates these at 2^29 and 2^30 in size. Past 32 bits they have the wrong sign here and are out
                // of range just as well.
                bad_x = vorrq_s32(bad_x, vaddq_s32(l50, vdupq_n_s32(1 << 29)));
                bad_y = vorrq_s32(bad_y, vaddq_s32(l400, vdupq_n_s32(1 << 30)));
                o = [o[1], vqrshrn_n_s32::<13>(l50)];
                if N == 1 && g >= 3 {
                    st4(at_mut(&mut out, 4 * (g - 3)), vraddhn_s32(l400, l400));
                }
            }
        }};
    }
    turn!(0, false, true, false);
    turn!(0, true, true, false);
    turn!(1, true, true, true);
    turn!(2, true, true, true);
    // the second lane has had nothing to do yet
    y1 = vset_lane_s32::<1>(m.hp400.y1, y1);
    y2 = vset_lane_s32::<1>(m.hp400.y2, y2);
    x = vsetq_lane_s16::<7>(m.hp400.x0, vsetq_lane_s16::<5>(m.hp400.x1, x));
    df = vsetq_lane_s32::<3>(m.hp400.x0 as i32 - m.hp400.x1 as i32, df);
    bad_y = vdupq_n_s32(0);
    for g in 3..blocks - 1 {
        // what the past gives to block g + 1 is for the next subframe already
        if N > 1 && g % BLOCKS == BLOCKS - 1 {
            let tf = &tf[(g + 1) / BLOCKS % N];
            (c5, c7, c9) = (ld2f(tf, 3), ld2f(tf, 5), ld2f(tf, 7));
            (c11, c13, c15) = (ld2f(tf, 9), ld2f(tf, 11), ld2f(tf, 13));
        }
        if N > 1 && g % BLOCKS == 0 {
            ti = &tis[g / BLOCKS % N];
        }
        turn!(g, true, true, true);
    }
    turn!(blocks - 1, true, false, true);
    turn!(blocks, false, false, true);
    // the 50 Hz filter is done; the other one gets there two turns later
    let (end1, end2, end_x, end_bad) = (y1, y2, x, vorrq_s32(vshrq_n_s32::<16>(bad), vshrq_n_s32::<30>(bad_x)));
    turn!(blocks + 1, false, false, true);
    let last50 = o[0];
    turn!(blocks + 2, false, false, true);
    let bad = vorrq_s32(end_bad, vshrq_n_s32::<31>(bad_y));
    if vmaxvq_u32(vreinterpretq_u32_s32(bad)) != 0 || bad_syn >> 28 != 0 {
        return None;
    }
    let y: &[f64; M] = y[N * L_SUBFR..].first_chunk().unwrap();
    m.syn_hi = y.map(|y| (y as i32 >> 12) as i16);
    m.syn_lo = y.map(|y| (y as i32 & 0xfff) as i16);
    m.deemph = d as i16;
    // twice the outputs, as the C has them
    let (h1, h2) = (vget_lane_s32::<0>(end1) << 1, vget_lane_s32::<0>(end2) << 1);
    m.hp50 = HighPass { y1: h1, y2: h2, x0: vgetq_lane_s16::<6>(end_x), x1: vgetq_lane_s16::<4>(end_x) };
    let (x0, x1) = (vget_lane_s16::<3>(last50), vget_lane_s16::<2>(last50));
    m.hp400 = HighPass { y1: vget_lane_s32::<1>(y1), y2: vget_lane_s32::<1>(y2), x0, x1 };
    Some(out)
}
