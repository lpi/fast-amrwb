//! The low band of a whole frame in one loop: excitation to 12.8 kHz speech and
//! on to 16 kHz. Every stage works on a block of four samples that the one
//! before it has finished in an earlier turn, so that the recursions overlap.
//!
//! What saturates, or could, is only noticed: the caller goes on with the
//! subframe versions from the subframe in which it happens.

use super::dtx::L_FRAME;
use super::kernels::*;
use super::FRAME;
use crate::neon::*;
use crate::simd::seal64;
use core::arch::aarch64::*;

const BLOCKS: usize = L_FRAME / 4;
const SUB: usize = L_SUBFR / 4;

/// 1.5 * 2^52: added to an integer below 2^51 in size, it puts the integer into
/// the low bits of the double.
const MAGIC: f64 = 6755399441055744.0;

#[inline]
#[target_feature(enable = "neon")]
fn ld2f(x: &[f64; M], o: usize) -> float64x2_t {
    let x: &[f64; 2] = x[o..o + 2].first_chunk().unwrap();
    // SAFETY: `x` points to 2 readable f64.
    unsafe { vld1q_f64(x.as_ptr()) }
}
#[inline]
#[target_feature(enable = "neon")]
fn pack2(a: i64, b: i64) -> int32x2_t {
    vcreate_s32(seal64(a & 0xffff_ffff | b << 32) as u64)
}
#[inline]
#[target_feature(enable = "neon")]
fn two(a: i32, b: i32) -> int32x2_t {
    pack2(a as i64, b as i64)
}
/// Two of these after one another, in the order written.
macro_rules! seal {
    ($($x:expr),*) => {
        // SAFETY: an empty instruction sequence; the registers stay as they are.
        unsafe { core::arch::asm!($(seal!(@ $x)),*, $(inlateout(vreg) $x),*, options(pure, nomem, nostack, preserves_flags)) }
    };
    (@ $x:expr) => { "/* {:v} */" };
}
/// An empty instruction sequence that takes a value of each stage: what makes
/// them comes before it, what uses them after it. Without that the compiler puts
/// one stage behind the other. The CPU then has its queues full of vector
/// instructions waiting for each other when it could run the scalar ones, and
/// the other way round.
macro_rules! meet {
    ($r:expr; $($v:expr),*) => {
        // SAFETY: an empty instruction sequence; the registers stay as they are.
        unsafe { core::arch::asm!("/* {:x} */", $(seal!(@ $v)),*, inlateout(reg) $r, $(inlateout(vreg) $v),*, options(pure, nomem, nostack, preserves_flags)) }
    };
}

/// Columns of `up_samp`: what input i of a group of 27 is worth to each of its
/// four outputs, two columns in a row.
static UP: [[i16; 8]; 14] = {
    let mut t = [[0; 8]; 14];
    let mut i = 0;
    while i < 4 * 24 {
        let (f, c) = (i / 24, i / 24 + i % 24);
        t[c / 2][c % 2 * 4 + f] = crate::tables::FIR_UP[f][i % 24];
        i += 1;
    }
    t
};

/// `$s` += inputs `$l`, `$h` of `$x` times their columns, `$t[$i]`.
macro_rules! cols {
    ($t:ident, $s:ident, $x:expr, $($i:literal $l:literal $h:literal),*) => { $(
        let k = ld8(&$t[$i]);
        $s = vmlal_laneq_s16::<$l>($s, vget_low_s16(k), $x);
        $s = vmlal_high_laneq_s16::<$h>($s, k, $x);
    )* };
}

/// The taps of a subframe, -a[k]: doubles, and those of the newest outputs as
/// integers.
struct Taps {
    f: [f64; 18],
    i: [i64; 8],
}

/// De-emphasis: y + 0.68 * the last output, rounded.
#[inline(always)]
fn deemph(y: i64, de: i64) -> i64 {
    seal64(seal64(0x4000).wrapping_add(y << 7).wrapping_add(de.wrapping_mul(22282))) >> 15
}

/// The high passes at the end of a subframe.
#[derive(Clone, Copy)]
struct Passes {
    y1: int32x2_t,
    y2: int32x2_t,
    x: int16x8_t,
    bad: int32x4_t,
}

/// `Kernels::low_frame` up to the first subframe in which something saturates.
/// Returns how many it has done; `m` is then as they leave it.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub fn low_frame(
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o50: &mut [i16; 24 + L_FRAME],
    o400: &mut [[i16; L_SUBFR]; 4],
    out: &mut [i16; FRAME],
) -> usize {
    // the 50 Hz filter runs on half of the C's outputs, exact for even ones:
    // all but the positive rail
    if (m.hp50.y1 | m.hp50.y2) & 1 != 0 {
        return 0;
    }
    let taps: [Taps; 4] = core::array::from_fn(|j| Taps {
        f: core::array::from_fn(|k| if (1..=M).contains(&k) { -(a[j][k] as f64) } else { 0.0 }),
        i: core::array::from_fn(|k| if k > 0 { -(a[j][k] as i64) } else { 0 }),
    });
    // 1/A(z): the outputs behind 16 of history; the last five; for the next block
    // what the outputs before those five give to it. That is worked out a block
    // ahead: it takes a while.
    let mut y = [0f64; M + L_FRAME];
    for (y, &m) in y.iter_mut().zip(&m.syn) {
        *y = m as f64;
    }
    let mut p: [i64; 5] = core::array::from_fn(|i| m.syn[11 + i] as i64);
    let mut s = [0i64; 4];
    // de-emphasis: the last output, the last block
    let mut d = m.deemph as i64;
    let mut dq = vdupq_n_s32(0);

    // both high passes, one lane each: [50 Hz, 400 Hz], the latter two blocks
    // behind: with one, its input would wait for the end of the last block. Their
    // inputs take turns in `x`, the differences of two of them in `df`.
    let (a1, a2) = (two(32422, 29280), two(-16042, -14160));
    let c = vcombine_s32(two(8106 << 14, 3660 << 13), two(8106 << 14, 3660 << 13));
    let k = vdupq_n_s64(8192);
    let (mut y1, mut y2) = (two(m.hp50.y1 >> 1, 0), two(m.hp50.y2 >> 1, 0));
    let mut x = vcombine_s16(vdup_n_s16(0), vcreate_s16((m.hp50.x1 as u16 as u64) | (m.hp50.x0 as u16 as u64) << 32));
    let mut df = vdupq_n_s32(m.hp50.x0 as i32 - m.hp50.x1 as i32);
    // the last two 50 Hz outputs
    let mut o = [vdup_n_s16(0); 2];
    // bits 16 and up of the first, bit 31 of the second must stay zero
    let (mut bad, mut bad_y) = (vdupq_n_s32(0), vdupq_n_s32(0));

    // `up_samp`: w[b] and on are the inputs of group b, in steps of eight
    let table = core::hint::black_box(&UP);
    let mut w = [vdupq_n_s16(0); 4 + BLOCKS];
    for i in 0..4 {
        w[i] = ld8(at(o50, 4 * i + 1));
    }
    let mut new8 = ld8(at(o50, 16));
    let o400 = o400.as_flattened_mut();

    // One turn: 1/A(z) and de-emphasis of block g, if `$syn`; the high passes of
    // the blocks g - 1 and g - 3, if `$hp`; up-sampling of block g - 2, if `$up`.
    // With `$syn` off, `past` for block 0 is all there is of it.
    macro_rules! turn {
        ($g:expr, $syn:expr, $hp:expr, $up:expr) => {{
            let g: usize = $g;
            // -- 1/A(z): products of their own: chained multiply-adds would all
            // go to one multiplier. The newest output goes in last.
            let ti = &taps[(g / SUB).min(3)].i;
            let mul = |k: usize, y: i64| seal64(ti[k].wrapping_mul(y));
            let add = |a: i64, b: i64| a.wrapping_add(b);
            // MAGIC's own bits are above these 39
            let cut = |t: i64| t << 13 >> 25;
            let last = |r: i64, y: i64| cut(seal64(r.wrapping_add(ti[1].wrapping_mul(y))));
            let (mut n0, mut n1, mut n2, mut n3) = (0i64, 0i64, 0i64, 0i64);
            let (mut d0, mut d1, mut d2) = (0i64, 0i64, 0i64);

            // -- what the outputs before block g give to block g + 1: `h` starts
            // 16 before that. Two sums each: in one, each step would wait for the
            // one before
            let t = if $syn { g + 1 } else { 0 };
            let (sf, b) = (t / SUB % 4, t % SUB);
            let h: &[f64; M] = y[4 * t..].first_chunk().unwrap();
            let tf: &[f64; M] = taps[sf].f[2..].first_chunk().unwrap();
            let (c5, c7, c9) = (ld2f(tf, 3), ld2f(tf, 5), ld2f(tf, 7));
            let (c11, c13, c15) = (ld2f(tf, 9), ld2f(tf, 11), ld2f(tf, 13));
            macro_rules! tap {
                ($s:ident, $o:literal, $c:ident $l:literal) => {
                    $s = vfmaq_laneq_f64::<$l>($s, ld2f(h, $o), $c)
                };
            }

            // -- the group of `up_samp`: four sums
            let u: [int16x8_t; 4] = if $up { [w[g - 2], w[g], w[g + 2], new8] } else { [new8; 4] };
            let zero = vdupq_n_s32(0);
            let (mut u0, mut u1, mut u2, mut u3) = (vdupq_n_s32(0x2000), zero, zero, zero);

            // -- the high passes
            let mut l0 = y1;
            macro_rules! step {
                ($u:expr) => {{
                    let mut t = vmlal_s32($u, y2, a2);
                    seal!(t);
                    y2 = y1;
                    y1 = vshrn_n_s64::<14>(vmlal_s32(t, y1, a1));
                    y1
                }};
            }

            // -- first quarter
            if $syn {
                n0 = last(add(add(add(s[0], mul(5, p[0])), add(mul(4, p[1]), mul(3, p[2]))), mul(2, p[3])), p[4]);
                d0 = deemph(n0, d);
            }
            let (mut v0, mut v1) = (k, k);
            let (mut v2, mut v3) = (k, k);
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
                l0 = step!(v0);
            }
            let mut s0 = vfmaq_laneq_f64::<1>(vdupq_n_f64(MAGIC), ld2f(h, 0), c15);
            let mut t0 = vmulq_laneq_f64::<0>(ld2f(h, 1), c15);
            let mut s1 = vfmaq_laneq_f64::<1>(vdupq_n_f64(MAGIC), ld2f(h, 2), c15);
            let mut t1 = vmulq_laneq_f64::<0>(ld2f(h, 3), c15);
            if $up {
                cols!(table, u0, u[0], 0 0 1, 1 2 3, 2 4 5, 3 6 7);
            }
            meet!(n0; y1, s0, t0, s1, u0);

            // -- second quarter
            if $syn {
                n1 = last(add(add(add(s[1], mul(5, p[1])), add(mul(4, p[2]), mul(3, p[3]))), mul(2, p[4])), n0);
                d1 = deemph(n1, d0);
            }
            let l1 = if $hp { step!(v1) } else { y1 };
            tap!(s0, 2, c13 1);
            tap!(t0, 3, c13 0);
            tap!(s1, 4, c13 1);
            tap!(t1, 5, c13 0);
            if $up {
                cols!(table, u1, u[1], 4 0 1, 5 2 3, 6 4 5, 7 6 7);
            }
            meet!(n1; y1, s0, t0, s1, u1);

            // -- third quarter
            if $syn {
                let r = add(add(s[2], mul(7, p[0])), add(mul(6, p[1]), mul(5, p[2])));
                n2 = last(add(add(r, add(mul(4, p[3]), mul(3, p[4]))), mul(2, n0)), n1);
                d2 = deemph(n2, d1);
            }
            let l2 = if $hp { step!(v2) } else { y1 };
            tap!(s0, 4, c11 1);
            tap!(t0, 5, c11 0);
            tap!(s1, 6, c11 1);
            tap!(t1, 7, c11 0);
            tap!(s0, 6, c9 1);
            tap!(t0, 7, c9 0);
            if $up {
                cols!(table, u2, u[2], 8 0 1, 9 2 3, 10 4 5, 11 6 7);
            }
            meet!(n2; y1, s0, t0, s1, u2);

            // -- last quarter
            if $syn {
                let r = add(add(s[3], mul(7, p[1])), add(mul(6, p[2]), mul(5, p[3])));
                n3 = last(add(add(r, add(mul(4, p[4]), mul(3, n0))), mul(2, n1)), n2);
                d = deemph(n3, d2);
            }
            let l3 = if $hp { step!(v3) } else { y1 };
            tap!(s1, 8, c9 1);
            tap!(t1, 9, c9 0);
            tap!(s0, 8, c7 1);
            tap!(t0, 9, c7 0);
            tap!(s1, 10, c7 1);
            tap!(s0, 10, c5 1);
            if $up {
                let k = ld8(&table[12]);
                u3 = vmlal_high_laneq_s16::<6>(u3, k, u[3]);
                u3 = vmlal_laneq_s16::<5>(u3, vget_low_s16(k), u[3]);
                u3 = vmlal_laneq_s16::<7>(u3, ld4(at(&table[13], 0)), u[3]);
                seal!(u0, u1, u2, u3);
                let sum = vaddq_s32(vaddq_s32(u0, u1), vaddq_s32(u2, u3));
                // the group's own input, then the four between it and the next
                let j = 5 * (g - 2);
                // SAFETY: `at_mut` gives 5 writable i16.
                unsafe { vst1q_lane_s16::<3>(at_mut::<5>(&mut out[..], j).as_mut_ptr(), u[1]) };
                st4(at_mut(out, j + 1), vqshrn_n_s32::<14>(sum));
            }
            meet!(n3; y1, s0, t0, s1, t1);

            // -- ends
            let e = vmull_n_s16(ld4(at(&exc[sf], 4 * b)), 1 << (9 - q[sf]));
            let s0 = vaddq_s64(vreinterpretq_s64_f64(vaddq_f64(s0, t0)), vshll_n_s32::<11>(vget_low_s32(e)));
            let s1 = vaddq_s64(vreinterpretq_s64_f64(vaddq_f64(s1, t1)), vshll_high_n_s32::<11>(e));
            s = [vgetq_lane_s64::<0>(s0), vgetq_lane_s64::<1>(s0), vgetq_lane_s64::<0>(s1), vgetq_lane_s64::<1>(s1)];
            if $syn {
                p = [p[4], n0, n1, n2, n3];
                let to: &mut [f64; 4] = y[M + 4 * g..].first_chunk_mut().unwrap();
                *to = [n0 as f64, n1 as f64, n2 as f64, n3 as f64];
                dq = vcombine_s32(pack2(d0, d1), pack2(d2, d));
            }
            if $hp {
                let (l01, l23) = (vcombine_s32(l0, l1), vcombine_s32(l2, l3));
                let (l50, l400) = (vuzp1q_s32(l01, l23), vuzp2q_s32(l01, l23));
                // The C keeps 30 and 31 bits of these. Past 31 they have the wrong
                // sign here and are out of range just as well.
                bad = vorrq_s32(bad, vshrq_n_s32::<13>(vaddq_s32(l50, vdupq_n_s32(1 << 28))));
                bad_y = vorrq_s32(bad_y, vaddq_s32(l400, vdupq_n_s32(1 << 30)));
                let new = vqrshrn_n_s32::<13>(l50);
                o = [o[1], new];
                if g <= BLOCKS {
                    st4(at_mut(o50, 24 + 4 * (g - 1)), new);
                    let new = vcombine_s16(new, new);
                    w[g + 3] = vextq_s16::<1>(new8, new);
                    new8 = vextq_s16::<4>(new8, new);
                }
                if g >= 3 {
                    st4(at_mut(o400, 4 * (g - 3)), vrshrn_n_s32::<15>(l400));
                }
            }
        }};
    }
    turn!(0, false, false, false);
    turn!(0, true, false, false);
    turn!(1, true, true, false);
    turn!(2, true, true, true);
    // the second lane has had nothing to do yet
    y1 = vset_lane_s32::<1>(m.hp400.y1, y1);
    y2 = vset_lane_s32::<1>(m.hp400.y2, y2);
    x = vsetq_lane_s16::<7>(m.hp400.x0, vsetq_lane_s16::<5>(m.hp400.x1, x));
    df = vsetq_lane_s32::<3>(m.hp400.x0 as i32 - m.hp400.x1 as i32, df);
    bad_y = vdupq_n_s32(0);
    // the 50 Hz filter at the end of a subframe; the other one gets there two
    // turns later
    let mut end = Passes { y1, y2, x, bad };
    let mut done = 0;
    macro_rules! end_of_subframe {
        () => {{
            let bad = vorrq_s32(vshrq_n_s32::<16>(end.bad), vshrq_n_s32::<31>(bad_y));
            if vmaxvq_u32(vreinterpretq_u32_s32(bad)) == 0 {
                done += 1;
                m.hp50 = Hp {
                    // twice the outputs, as the C has them
                    y1: vget_lane_s32::<0>(end.y1) << 1,
                    y2: vget_lane_s32::<0>(end.y2) << 1,
                    x0: vgetq_lane_s16::<6>(end.x),
                    x1: vgetq_lane_s16::<4>(end.x),
                };
                m.hp400.y1 = vget_lane_s32::<1>(y1);
                m.hp400.y2 = vget_lane_s32::<1>(y2);
                true
            } else {
                false
            }
        }};
    }
    let mut ok = true;
    for g in 3..BLOCKS {
        turn!(g, true, true, true);
        if g % SUB == 0 {
            end = Passes { y1, y2, x, bad };
        } else if g % SUB == 2 {
            ok = end_of_subframe!();
            if !ok {
                break;
            }
        }
    }
    if ok {
        turn!(BLOCKS, false, true, true);
        end = Passes { y1, y2, x, bad };
        turn!(BLOCKS + 1, false, true, true);
        turn!(BLOCKS + 2, false, true, false);
        end_of_subframe!();
    }
    if done > 0 {
        let n = done * L_SUBFR;
        m.syn = core::array::from_fn(|i| y[n + i] as i32);
        m.deemph = m.hp50.x0;
        (m.hp400.x0, m.hp400.x1) = (o50[24 + n - 1], o50[24 + n - 2]);
    }
    done
}
