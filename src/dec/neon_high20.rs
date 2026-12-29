//! `wb_syn_filt` of order 20 (6.60 kbit/s) for a frame, as long as no output
//! saturates; `neon_high` is no use here, as this filter does not forget.
//!
//! Four outputs at a time. What the last seven add to the next is scalar. The 16
//! before them have the time to go through vectors. Outputs 0 and 1 of a block have
//! their sums in one 64-bit register, 2 and 3 in another, so that one multiplication
//! serves two taps. The lower sum is kept 2^31 too large: never negative, it takes
//! nothing from the upper one.
//!
//! A turn works on the outputs of block g, and on what all blocks up to g - 1 give
//! to block g + 1, which can be of the next subframe. The outputs' sums go to the
//! vector part by way of memory. That is where they are checked in the end.

use super::kernels::*;
use super::FRAME;
use crate::neon::*;
use core::arch::aarch64::*;

const N: usize = L_SUBFR16K;
/// What the lower outputs, taken from the sums as they are, have too much.
const OVER: i64 = 1 << (31 - 12);
/// The rounding, and the 2^31.
static ROUND: [i32; 4] = [0x800 + i32::MIN, 0x800, 0x800 + i32::MIN, 0x800];

struct Filter {
    /// 4 * m + i: the taps for output i of the block m + 2 before; zeros past the end
    far: [int16x4_t; 16],
    /// q[k]: taps k and k + 1; no tap 0
    q: [i64; 7],
    /// takes `OVER` out of the sums again
    k: [i64; 2],
}

/// Returns how many subframes are done. On its own: its stack would cost the other modes.
#[inline(never)]
#[target_feature(enable = "neon")]
pub fn wb_syn20(a: &[[i16; M16K + 1]; 4], x: &mut [[i16; N]; 4], mem: &mut [i16; M16K]) -> usize {
    for a in a {
        // unsigned: the magnitude of -32768 is 32768
        let [l, m] = [1, 9].map(|i| vreinterpretq_u16_s16(vabsq_s16(ld8(at(a, i)))));
        let h = vreinterpret_u16_s16(vabs_s16(ld4(at(a, 17))));
        // 2^26 + 2^11 + 2^15 * this: no sum, whole or in part, leaves 32 bits
        let sum = vaddlvq_u16(l) + vaddlvq_u16(m) + vaddlv_u16(h);
        // -(-32768) does not fit
        if sum >= 65536 - 2048 - 1 || vmaxvq_u16(vmaxq_u16(vmaxq_u16(l, m), vcombine_u16(h, h))) > 32767 {
            return 0;
        }
    }
    let filters: [Filter; 4] = core::array::from_fn(|j| {
        let a = &a[j];
        let mut b = [0i16; 32];
        for i in [0, 8] {
            st8(at_mut(&mut b, i), vnegq_s16(ld8(at(a, i))));
        }
        st4(at_mut(&mut b, 16), vneg_s16(ld4(at(a, 16))));
        b[20] = -a[20];
        let c = |k: usize| if k > 0 { -(a[k] as i64) } else { 0 };
        let q: [i64; 7] = core::array::from_fn(|k| c(k) + (c(k + 1) << 32));
        Filter {
            far: core::array::from_fn(|i| ld4(at(&b, 8 + 4 * (i / 4) - i % 4))),
            q,
            k: [q[4] + q[2] + q[0], q[6] + q[4] + q[2] + q[0]].map(|q| q.wrapping_mul(-OVER)),
        }
    });
    // SAFETY: 16 readable bytes.
    let round = unsafe { vld1q_s32(ROUND.as_ptr()) };

    // sums[g]: those of block g - 1, the outputs from bit 12 on
    let mut sums = [[0i32; 4]; FRAME / 4 + 1];
    sums[0] = core::array::from_fn(|i| (mem[16 + i] as i32) << 12);
    let block = |i: usize| ld4(at(mem, 4 * i));
    // the last four blocks
    let (mut h, mut h1) = (vcombine_s16(block(1), block(2)), block(3));
    // what the turn before the first one would have left
    let mut s = vaddq_s32(vshll_n_s16::<11>(ld4(at(&x[0], 0))), round);
    for m in 0..4 {
        let t: &[int16x4_t; 4] = filters[0].far[4 * m..].first_chunk().unwrap();
        s = vmlal_lane_s16::<0>(s, t[0], block(3 - m));
        s = vmlal_lane_s16::<1>(s, t[1], block(3 - m));
        s = vmlal_lane_s16::<2>(s, t[2], block(3 - m));
        s = vmlal_lane_s16::<3>(s, t[3], block(3 - m));
    }
    let [mut p0, mut p1, mut p2, mut p3]: [i64; 4] = core::array::from_fn(|i| mem[16 + i] as i64 + if i % 2 == 0 { OVER } else { 0 });

    let input = x.as_flattened();
    let nothing = [0i16; 4];
    let mut pw = sums.as_mut_ptr().cast::<i32>();
    for part in 0..8 {
        // all blocks of a subframe but the last, or the last one, which prepares the next
        let (j, last) = (part / 2, part % 2);
        let (turns, from) = if last == 0 { (N / 4 - 1, N * j + 4) } else { (1, N * j + N) };
        let (f, near) = (&filters[(j + last).min(3)].far, &filters[j]);
        let px = if from < FRAME { input[from..from + 4 * turns].as_ptr() } else { nothing.as_ptr() };
        // SAFETY: a turn reads four samples at `px`, which goes on by as many, and one
        // element of `sums`, and writes the next one: there are FRAME / 4 turns.
        unsafe {
            core::arch::asm!(
                "2:",
                // turn:
            "madd {r0}, {q6}, {p0}, {k1}",
            "smull {t0:v}.4s, {f31:v}.4h, {a:v}.h[1]",
            "ldr {t1:d}, [{px}], #8",
            "smlal {t0:v}.4s, {f33:v}.4h, {a:v}.h[3]",
            "smlal {t0:v}.4s, {f21:v}.4h, {a:v}.h[5]",
            "sshll {t1:v}.4s, {t1:v}.4h, #11",
            "add {t1:v}.4s, {t1:v}.4s, {round:v}.4s",
            "smlal {t1:v}.4s, {f30:v}.4h, {a:v}.h[0]",
            "madd {r1}, {q4}, {p0}, {k0}",
            "smlal {t1:v}.4s, {f32:v}.4h, {a:v}.h[2]",
            "ldr {t2:q}, [{w}, #0]",
            "smlal {t1:v}.4s, {f20:v}.4h, {a:v}.h[4]",
            "smlal {t1:v}.4s, {f22:v}.4h, {a:v}.h[6]",
            "smlal {t0:v}.4s, {f23:v}.4h, {a:v}.h[7]",
            "smlal {t1:v}.4s, {f10:v}.4h, {h1:v}.h[0]",
            "fmov {r2}, {s:d}",
            "madd {r0}, {q5}, {p1}, {r0}",
            "madd {r0}, {q4}, {p2}, {r0}",
            "smlal {t0:v}.4s, {f11:v}.4h, {h1:v}.h[1]",
            "smlal {t0:v}.4s, {f13:v}.4h, {h1:v}.h[3]",
            "mov {r3}, {s:v}.d[1]",
            "madd {r1}, {q3}, {p1}, {r1}",
            "madd {r1}, {q2}, {p2}, {r1}",
            "add {r1}, {r1}, {r2}",
            "madd {r1}, {q1}, {p3}, {r1}",
            "ubfx {p0}, {r1}, #12, #20",
            "add {r0}, {r0}, {r3}",
            "madd {r0}, {q3}, {p3}, {r0}",
            "shrn {t3:v}.4h, {t2:v}.4s, #12",
            "smlal {t0:v}.4s, {f01:v}.4h, {t3:v}.h[1]",
            "smlal {t0:v}.4s, {f03:v}.4h, {t3:v}.h[3]",
            "smlal {t1:v}.4s, {f12:v}.4h, {h1:v}.h[2]",
            "smlal {t1:v}.4s, {f00:v}.4h, {t3:v}.h[0]",
            "madd {r1}, {q0}, {p0}, {r1}",
            "asr {p1}, {r1}, #44",
            "smlal {t1:v}.4s, {f02:v}.4h, {t3:v}.h[2]",
            "ext {a:v}.16b, {a:v}.16b, {h1:v}.16b, #8",
            "add {s:v}.4s, {t1:v}.4s, {t0:v}.4s",
            "madd {r0}, {q2}, {p0}, {r0}",
            "madd {r0}, {q1}, {p1}, {r0}",
            "ubfx {p2}, {r0}, #12, #20",
            "madd {r0}, {q0}, {p2}, {r0}",
            "stp {r1}, {r0}, [{w}, #16]",
            "asr {p3}, {r0}, #44",
            "mov {h1:v}.16b, {t3:v}.16b",
            "add {w}, {w}, #16",
            // :turn
                "subs {n}, {n}, #1",
                "b.ne 2b",
                // operands:
            k0 = in(reg) near.k[0], k1 = in(reg) near.k[1], q0 = in(reg) near.q[0], q1 = in(reg) near.q[1], q2 = in(reg) near.q[2], q3 = in(reg) near.q[3],
            q4 = in(reg) near.q[4], q5 = in(reg) near.q[5], q6 = in(reg) near.q[6], f00 = in(vreg) f[0], f01 = in(vreg) f[1],
            f02 = in(vreg) f[2], f03 = in(vreg) f[3], f10 = in(vreg) f[4], f11 = in(vreg) f[5], f12 = in(vreg) f[6],
            f13 = in(vreg) f[7], f20 = in(vreg) f[8], f21 = in(vreg) f[9], f22 = in(vreg) f[10], f23 = in(vreg) f[11],
            f30 = in(vreg) f[12], f31 = in(vreg) f[13], f32 = in(vreg) f[14], f33 = in(vreg) f[15], round = in(vreg) round,
            p0 = inout(reg) p0, p1 = inout(reg) p1, p2 = inout(reg) p2, p3 = inout(reg) p3, w = inout(reg) pw,
            a = inout(vreg_low16) h, h1 = inout(vreg_low16) h1, s = inout(vreg) s, n = inout(reg) turns => _, px = inout(reg) px => _,
            r0 = out(reg) _, r1 = out(reg) _, r2 = out(reg) _, r3 = out(reg) _,
            t0 = out(vreg) _, t1 = out(vreg) _, t2 = out(vreg) _, t3 = out(vreg_low16) _,
            // :operands
                options(nostack),
            );
        }
    }
    let _ = (p0, p1, p2, p3, h, h1, s, pw);

    let mut done = 0;
    for (x, r) in x.iter_mut().zip(sums[1..].chunks_exact(N / 4)) {
        // 28 bits or saturated
        // SAFETY: 16 readable bytes.
        let over = unsafe { vld1q_s32([0x8800_0000u32 as i32, 0x800_0000, 0x8800_0000u32 as i32, 0x800_0000].as_ptr()) };
        let mut bad = vdupq_n_s32(0);
        let mut y = [0i16; N];
        for (y, r) in y.chunks_exact_mut(8).zip(r.chunks_exact(2)) {
            // SAFETY: 16 readable bytes each.
            let (r0, r1) = unsafe { (vld1q_s32(r[0].as_ptr()), vld1q_s32(r[1].as_ptr())) };
            bad = vorrq_s32(bad, vorrq_s32(vaddq_s32(r0, over), vaddq_s32(r1, over)));
            st8(at_mut(y, 0), vshrn_high_n_s32::<12>(vshrn_n_s32::<12>(r0), r1));
        }
        if vmaxvq_u32(vreinterpretq_u32_s32(bad)) >> 28 != 0 {
            break;
        }
        *x = y;
        done += 1;
    }
    if done > 0 {
        mem.copy_from_slice(&x[done - 1][N - M16K..]);
    }
    done
}
