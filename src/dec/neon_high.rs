//! `wb_syn_filt` of order 16 for the four subframes of a frame at once, one lane
//! each.
//!
//! A subframe starts from the last outputs of the one before it, which are not
//! there yet. But the filter forgets: the taps are weighted by 0.6^k, and two runs
//! over the same input soon round to the same outputs, whatever they started
//! from. From 16 equal outputs in a row on they are the same for good. So all
//! four start from what the last frame left (the best guess for quiet ones, which
//! end in limit cycles), and again from the ends that this gave, until nothing
//! changes any more. After pass n the first n subframes are right in any case.
//!
//! Two outputs at a time, y[2m] and y[2m + 1]. With O(i) the tap 2i + 1 and E(i) the
//! tap 2i + 2, what taps 3 to 16 give to them is
//!   sum O(i) y[2m - 2i - 1] + sum E(i) y[2m - 2i - 2]
//!   sum O(i) y[2m - 2i] + sum E(i) y[2m - 2i - 1]
//! where the first sum is `ou`, the second one the `ev` of the pair before, and
//! the last two together are sum (O(i) + E(i)) (y[2m - 2i] + y[2m - 2i - 1]) - ou - ev:
//! three sums for four.

use super::kernels::*;
use super::neon_mm::{high_add_line, past8, start as start_line};
use super::FRAME;
use crate::neon::*;
use crate::simd::Neon;
use core::arch::aarch64::*;
use core::mem::MaybeUninit;

const N: usize = L_SUBFR16K;
/// Pairs of outputs, and those before the first.
const PAIRS: usize = N / 2;
const PAST: usize = M / 2;
type Lanes = [i16; 4];

#[inline]
#[target_feature(enable = "neon")]
fn ld2x4(x: &[Lanes]) -> int16x8_t {
    ld8(x[..2].as_flattened().first_chunk().unwrap())
}

#[inline]
#[target_feature(enable = "neon")]
fn st4x32(x: &mut [i32; 4], v: int32x4_t) {
    // SAFETY: `x` points to 4 writable i32.
    unsafe { vst1q_s32(x.as_mut_ptr(), v) }
}

/// Something for each pair of outputs.
type Pairs = [Lanes; PAST + PAIRS];
/// The outputs of even and odd number.
type Out = [Pairs; 2];

/// Four rows to columns, two in each.
#[inline]
#[target_feature(enable = "neon")]
fn columns(x: [int16x8_t; 4]) -> [int16x8_t; 4] {
    let (l, h) = (vzip1q_s16(x[0], x[2]), vzip2q_s16(x[0], x[2]));
    let (m, k) = (vzip1q_s16(x[1], x[3]), vzip2q_s16(x[1], x[3]));
    [vzip1q_s16(l, m), vzip2q_s16(l, m), vzip1q_s16(h, k), vzip2q_s16(h, k)]
}

/// Eight outputs of each subframe. The columns are those of 0 and 1, 2 and 3 of the even
/// ones and of the odd ones.
#[inline]
#[target_feature(enable = "neon")]
fn rows(e: [int16x8_t; 2], o: [int16x8_t; 2]) -> [int16x8_t; 4] {
    let v = |a: int16x8_t, b: int16x8_t| (vzip1q_s16(a, b), vzip2q_s16(a, b));
    // lanes 0 and 1: e0 o0 e0' o0' ...
    let ((a0, a1), (b0, b1)) = (v(e[0], o[0]), v(e[1], o[1]));
    let q = [a0, a1, b0, b1].map(|v| vreinterpretq_s32_s16(v));
    let (l, h) = ((vzip1q_s32(q[0], q[1]), vzip2q_s32(q[0], q[1])), (vzip1q_s32(q[2], q[3]), vzip2q_s32(q[2], q[3])));
    let pair = |a: int32x4_t, b: int32x4_t| {
        let (a, b) = (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b));
        (vreinterpretq_s16_s64(vzip1q_s64(a, b)), vreinterpretq_s16_s64(vzip2q_s64(a, b)))
    };
    let ((r0, r1), (r2, r3)) = (pair(l.0, h.0), pair(l.1, h.1));
    [r0, r1, r2, r3]
}

/// The taps by pairs before the output: 7 and 6, 5 and 4, 3 and 2, and the last pair.
struct Taps {
    o: [int16x8_t; 3],
    e: [int16x8_t; 3],
    /// the sums of the two
    c: [int16x8_t; 3],
    last: [int16x4_t; 3],
    a1: int16x4_t,
    a2: int16x4_t,
}
/// What goes from one turn to the next: y[2m - 1], y[2m - 2], y[2m - 3], the sum of the
/// last two, and `ev` of the pair before.
#[derive(Clone, Copy)]
struct Last {
    p1: int16x4_t,
    p2: int16x4_t,
    p3: int16x4_t,
    w1: int16x4_t,
    ev: int32x4_t,
}

/// Two pairs of outputs, from pair `i` on, behind `PAST`. What is kept is saturated: that is seen
/// at the end.
///
/// The order is from a search on the CPU (Neoverse V2): 31 cycles, 28 of which are
/// the four multiplications and shifts that wait for each other. The compiler's own
/// took 51.
///
/// # Safety
/// The eight pairs in front of these have to be there, but for w[0].
#[inline]
#[target_feature(enable = "neon")]
unsafe fn turn(t: &Taps, l: &mut Last, y: &mut MaybeUninit<Out>, w: &mut MaybeUninit<Pairs>, i: usize, x: &[[i32; 4]; 4]) {
    assert!(i <= PAIRS - 2);
    let (pe, po) = (row(y, 0, PAST + i), row(y, 1, PAST + i));
    // SAFETY: inside of the array.
    let pw = unsafe { w.as_mut_ptr().cast::<Lanes>().add(PAST + i) };
    // SAFETY: reads and writes the eight pairs in front of the three pointers and the
    // two behind them, which are inside, and reads the 64 bytes of `x`.
    unsafe {
        core::arch::asm!(
            "ldr {t0:q}, [{px}, #16]",
            "ldur {t1:q}, [{pe}, #-56]",
            "ldur {t2:q}, [{po}, #-64]",
            "ldur {t3:q}, [{pw}, #-56]",
            "smull {t4:v}.4s, {t2:v}.4h, {o0:v}.4h",
            "ldur {t5:q}, [{po}, #-48]",
            "ldur {t6:q}, [{pe}, #-48]",
            "ldur {t7:q}, [{pw}, #-40]",
            "smlal {t0:v}.4s, {t3:v}.4h, {c0:v}.4h",
            "ldur {t8:q}, [{pe}, #-40]",
            "smull {t9:v}.4s, {t1:v}.4h, {e0:v}.4h",
            "smlal2 {t0:v}.4s, {t3:v}.8h, {c0:v}.8h",
            "smlal2 {t4:v}.4s, {t2:v}.8h, {o0:v}.8h",
            "ldur {t2:q}, [{po}, #-32]",
            "smlal2 {t9:v}.4s, {t1:v}.8h, {e0:v}.8h",
            "ldur {t1:q}, [{po}, #-56]",
            "smlal {t4:v}.4s, {t5:v}.4h, {o1:v}.4h",
            "smlal {t0:v}.4s, {t7:v}.4h, {c1:v}.4h",
            "smlal2 {t4:v}.4s, {t5:v}.8h, {o1:v}.8h",
            "ldur {t3:q}, [{pw}, #-48]",
            "ldr {t5:q}, [{px}, #48]",
            "ldur {t10:q}, [{pw}, #-32]",
            "ldur {t11:q}, [{pw}, #-24]",
            "smull {t12:v}.4s, {t1:v}.4h, {o0:v}.4h",
            "smlal {t4:v}.4s, {t2:v}.4h, {o2:v}.4h",
            "smlal2 {t0:v}.4s, {t7:v}.8h, {c1:v}.8h",
            "smlal {t9:v}.4s, {t8:v}.4h, {e1:v}.4h",
            "smlal2 {t9:v}.4s, {t8:v}.8h, {e1:v}.8h",
            "ldur {t7:q}, [{pe}, #-24]",
            "smlal {t5:v}.4s, {t3:v}.4h, {c0:v}.4h",
            "ldur {t8:q}, [{po}, #-40]",
            "smlal2 {t12:v}.4s, {t1:v}.8h, {o0:v}.8h",
            "smlal2 {t4:v}.4s, {t2:v}.8h, {o2:v}.8h",
            "smull {t1:v}.4s, {t6:v}.4h, {e0:v}.4h",
            "smlal {t12:v}.4s, {t8:v}.4h, {o1:v}.4h",
            "smlal {t0:v}.4s, {t11:v}.4h, {c2:v}.4h",
            "smlal {t4:v}.4s, {p3:v}.4h, {o3:v}.4h",
            "smlal2 {t0:v}.4s, {t11:v}.8h, {c2:v}.8h",
            "smlal2 {t5:v}.4s, {t3:v}.8h, {c0:v}.8h",
            "smlal {t5:v}.4s, {t10:v}.4h, {c1:v}.4h",
            "smlal {t9:v}.4s, {t7:v}.4h, {e2:v}.4h",
            "ldr {t2:q}, [{px}, #0]",
            "ldur {t3:q}, [{pe}, #-32]",
            "smlal2 {t1:v}.4s, {t6:v}.8h, {e0:v}.8h",
            "smlal {t1:v}.4s, {t3:v}.4h, {e1:v}.4h",
            "smlal2 {t1:v}.4s, {t3:v}.8h, {e1:v}.8h",
            "smlal2 {t12:v}.4s, {t8:v}.8h, {o1:v}.8h",
            "add {t2:v}.4s, {t2:v}.4s, {ev:v}.4s",
            "smlal2 {t5:v}.4s, {t10:v}.8h, {c1:v}.8h",
            "ldur {t3:q}, [{po}, #-24]",
            "ldur {t6:q}, [{pw}, #-16]",
            "smlal2 {t9:v}.4s, {t7:v}.8h, {e2:v}.8h",
            "smlal {t0:v}.4s, {w1:v}.4h, {c3:v}.4h",
            "smlal {t12:v}.4s, {t3:v}.4h, {o2:v}.4h",
            "add {t2:v}.4s, {t2:v}.4s, {t4:v}.4s",
            "ldur {t7:q}, [{pe}, #-16]",
            "smlal {t2:v}.4s, {p2:v}.4h, {a2:v}.4h",
            "smlal {t9:v}.4s, {p2:v}.4h, {e3:v}.4h",
            "smlal {t5:v}.4s, {t6:v}.4h, {c2:v}.4h",
            "smlal2 {t12:v}.4s, {t3:v}.8h, {o2:v}.8h",
            "smlal {t2:v}.4s, {p1:v}.4h, {a1:v}.4h",
            "sub {t0:v}.4s, {t0:v}.4s, {t4:v}.4s",
            "smlal {t12:v}.4s, {p1:v}.4h, {o3:v}.4h",
            "ldr {t3:q}, [{px}, #32]",
            "sub {t0:v}.4s, {t0:v}.4s, {t9:v}.4s",
            "smlal {t1:v}.4s, {t7:v}.4h, {e2:v}.4h",
            "smlal2 {t5:v}.4s, {t6:v}.8h, {c2:v}.8h",
            "shrn {t4:v}.4h, {t2:v}.4s, #12",
            "add {t3:v}.4s, {t3:v}.4s, {t9:v}.4s",
            "smlal {t0:v}.4s, {p1:v}.4h, {a2:v}.4h",
            "smlal {t0:v}.4s, {t4:v}.4h, {a1:v}.4h",
            "add {t3:v}.4s, {t3:v}.4s, {t12:v}.4s",
            "add {t6:v}.4h, {t4:v}.4h, {p1:v}.4h",
            "smlal2 {t1:v}.4s, {t7:v}.8h, {e2:v}.8h",
            "shrn {p3:v}.4h, {t0:v}.4s, #12",
            "smlal {t5:v}.4s, {t6:v}.4h, {c3:v}.4h",
            "smlal {t1:v}.4s, {t4:v}.4h, {e3:v}.4h",
            "sub {t5:v}.4s, {t5:v}.4s, {t12:v}.4s",
            "smlal {t3:v}.4s, {t4:v}.4h, {a2:v}.4h",
            "sub {t4:v}.4s, {t5:v}.4s, {t1:v}.4s",
            "smlal {t3:v}.4s, {p3:v}.4h, {a1:v}.4h",
            "sqshrn {t2:v}.4h, {t2:v}.4s, #12",
            "sqshrn {t0:v}.4h, {t0:v}.4s, #12",
            "shrn {p2:v}.4h, {t3:v}.4s, #12",
            "smlal {t4:v}.4s, {p3:v}.4h, {a2:v}.4h",
            "smlal {t4:v}.4s, {p2:v}.4h, {a1:v}.4h",
            "str {t0:d}, [{po}, #0]",
            "str {t2:d}, [{pe}, #0]",
            "shrn {p1:v}.4h, {t4:v}.4s, #12",
            "sqshrn {t0:v}.4h, {t3:v}.4s, #12",
            "sqshrn {t2:v}.4h, {t4:v}.4s, #12",
            "add {w1:v}.4h, {p2:v}.4h, {p3:v}.4h",
            "str {w1:d}, [{pw}, #8]",
            "str {t0:d}, [{pe}, #8]",
            "str {t2:d}, [{po}, #8]",
            "str {t6:d}, [{pw}, #0]",
            "mov {ev:v}.16b, {t1:v}.16b",
            pe = in(reg) pe, po = in(reg) po, pw = in(reg) pw, px = in(reg) x.as_ptr(),
            o0 = in(vreg) t.o[0], o1 = in(vreg) t.o[1], o2 = in(vreg) t.o[2], o3 = in(vreg) t.last[0],
            e0 = in(vreg) t.e[0], e1 = in(vreg) t.e[1], e2 = in(vreg) t.e[2], e3 = in(vreg) t.last[1],
            c0 = in(vreg) t.c[0], c1 = in(vreg) t.c[1], c2 = in(vreg) t.c[2], c3 = in(vreg) t.last[2],
            a1 = in(vreg) t.a1, a2 = in(vreg) t.a2,
            p1 = inout(vreg) l.p1, p2 = inout(vreg) l.p2, p3 = inout(vreg) l.p3, w1 = inout(vreg) l.w1, ev = inout(vreg) l.ev,
            t0 = out(vreg) _, t1 = out(vreg) _, t2 = out(vreg) _, t3 = out(vreg) _, t4 = out(vreg) _, t5 = out(vreg) _,
            t6 = out(vreg) _, t7 = out(vreg) _, t8 = out(vreg) _, t9 = out(vreg) _, t10 = out(vreg) _, t11 = out(vreg) _,
            t12 = out(vreg) _,
            options(nostack, preserves_flags),
        )
    }
}

/// Row `i` of the even (`k` = 0) or odd ones.
#[inline]
fn row(y: &mut MaybeUninit<Out>, k: usize, i: usize) -> *mut i16 {
    assert!(k < 2 && i < PAST + PAIRS);
    // SAFETY: inside of the array.
    unsafe { y.as_mut_ptr().cast::<Lanes>().add(k * (PAST + PAIRS) + i).cast() }
}

/// What `turn` needs for the first pair, from the 16 outputs in front of it.
///
/// # Safety
/// These have to be there: rows 0 to `PAST` - 1.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn start(t: &Taps, y: &mut MaybeUninit<Out>, w: &mut MaybeUninit<Pairs>) -> Last {
    let w = w.as_mut_ptr().cast::<Lanes>();
    // SAFETY: rows the caller has filled, and w[1] to w[PAST - 1].
    unsafe {
        let mut at = |k: usize, i: usize| vld1_s16(row(y, k, i));
        for i in 1..PAST {
            vst1_s16(w.add(i).cast(), vadd_s16(at(0, i), at(1, i - 1)));
        }
        let mut ev = vmull_s16(at(0, PAST - 2), t.last[1]);
        for (i, t) in t.e.iter().enumerate() {
            ev = vmlal_s16(ev, at(0, 2 * i), vget_low_s16(*t));
            ev = vmlal_s16(ev, at(0, 2 * i + 1), vget_high_s16(*t));
        }
        let (p1, p2, p3) = (at(1, PAST - 1), at(0, PAST - 1), at(1, PAST - 2));
        Last { p1, p2, p3, w1: vadd_s16(p2, p3), ev }
    }
}

/// The filters by lanes. None if a sum could saturate.
#[inline]
#[target_feature(enable = "neon")]
fn filters(a: &[[i16; M16K + 1]; 4]) -> Option<Taps> {
    let mut two = vdupq_n_u16(0);
    let mut sum = 0;
    for a in a {
        // unsigned: the magnitude of -32768 is 32768
        let [l, h] = [1, 9].map(|i| vreinterpretq_u16_s16(vabsq_s16(ld8(at(a, i)))));
        sum = sum.max(vaddlvq_u16(l) + vaddlvq_u16(h));
        two = vmaxq_u16(two, vpaddq_u16(l, h));
    }
    // 2^26 + 2^11 + 2^15 * this; and the sums of two taps within 16 bits
    if sum >= 65536 - 2048 - 1 || vmaxvq_u16(two) > 32767 {
        return None;
    }
    // -a: 1 and 2, 3 and 4, ...
    let [b, d] = [1, 9].map(|i| columns(core::array::from_fn(|j| vnegq_s16(ld8(at(&a[j], i))))));
    let b = [b[0], b[1], b[2], b[3], d[0], d[1], d[2], d[3]];
    let wide = |v: int16x8_t| vreinterpretq_s64_s16(v);
    let o: [int16x8_t; 3] = core::array::from_fn(|i| vreinterpretq_s16_s64(vzip1q_s64(wide(b[7 - 2 * i]), wide(b[6 - 2 * i]))));
    let e: [int16x8_t; 3] = core::array::from_fn(|i| vreinterpretq_s16_s64(vzip2q_s64(wide(b[7 - 2 * i]), wide(b[6 - 2 * i]))));
    let (o1, e1) = (vget_low_s16(b[1]), vget_high_s16(b[1]));
    Some(Taps {
        o,
        e,
        c: core::array::from_fn(|i| vaddq_s16(o[i], e[i])),
        last: [o1, e1, vadd_s16(o1, e1)],
        a1: vget_low_s16(b[0]),
        a2: vget_high_s16(b[0]),
    })
}

/// The outputs, behind the 16 in front of each subframe; `input`: * 2^11, rounding included.
#[inline]
#[target_feature(enable = "neon")]
fn run<'a>(t: &Taps, input: &[[i32; 4]; N], mem16: &[i16; M], y: &'a mut MaybeUninit<Out>) -> &'a Out {
    // y[2m] and y[2m - 1], added; and the outputs of another pass
    let (mut w, mut z) = (MaybeUninit::<Pairs>::uninit(), MaybeUninit::<Out>::uninit());
    // SAFETY: each has filled the first `PAST` of `y` or `z` before `start` and `turn`
    // read them, and a turn reads what it or those before it have filled.
    unsafe {
        for (i, m) in mem16.chunks_exact(2).enumerate() {
            for (k, &m) in m.iter().enumerate() {
                vst1_s16(row(&mut *y, k, i), vdup_n_s16(m));
            }
        }
        let mut l = start(t, y, &mut w);
        for i in (0..PAIRS).step_by(2) {
            turn(t, &mut l, y, &mut w, i, input[2 * i..].first_chunk().unwrap());
        }
        let y = y.assume_init_mut();
        for _ in 1..4 {
            // from the end of the last pass, one lane on
            for (i, m) in mem16.chunks_exact(2).enumerate() {
                for (k, &m) in m.iter().enumerate() {
                    vst1_s16(row(&mut z, k, i), vext_s16::<3>(vdup_n_s16(m), ld4(&y[k][PAIRS + i])));
                }
            }
            let mut l = start(t, &mut z, &mut w);
            let mut same = 0;
            for i in (0..PAIRS).step_by(2) {
                turn(t, &mut l, &mut z, &mut w, i, input[2 * i..].first_chunk().unwrap());
                let mut diff = vdupq_n_s16(0);
                for (k, y) in y.iter_mut().enumerate() {
                    let v = vld1q_s16(row(&mut z, k, PAST + i));
                    diff = vorrq_s16(diff, veorq_s16(v, ld2x4(&y[PAST + i..])));
                    st8(y[PAST + i..PAST + i + 2].as_flattened_mut().first_chunk_mut().unwrap(), v);
                }
                same = if vmaxvq_u32(vreinterpretq_u32_s16(diff)) == 0 { same + 4 } else { 0 };
                if same == M {
                    break;
                }
            }
            if same == M {
                break;
            }
        }
        y
    }
}

/// Returns false, with nothing done, if an output or a sum could saturate.
#[inline]
#[target_feature(enable = "neon")]
pub fn wb_syn4(a: &[[i16; M16K + 1]; 4], x: &mut [[i16; N]; 4], mem: &mut [i16; M16K]) -> bool {
    let Some(t) = filters(a) else { return false };
    // the inputs * 2^11, rounding included
    let mut input = [[0i32; 4]; N];
    for (i, to) in input.chunks_exact_mut(8).enumerate() {
        let v = columns(core::array::from_fn(|j| ld8(at(&x[j], 8 * i))));
        for (to, v) in to.chunks_exact_mut(2).zip(v) {
            let round = vdupq_n_s32(0x800);
            st4x32(&mut to[0], vaddq_s32(vshll_n_s16::<11>(vget_low_s16(v)), round));
            st4x32(&mut to[1], vaddq_s32(vshll_high_n_s16::<11>(v), round));
        }
    }

    let mem16: &mut [i16; M] = mem.last_chunk_mut().unwrap();
    let mut y = MaybeUninit::uninit();
    let y = run(&t, &input, mem16, &mut y);

    // the outputs and those before the frame within 15 bits: none has saturated and
    // no sum of two has left 16 bits
    let mut size = vdupq_n_u16(0);
    for y in y.as_flattened().chunks_exact(2) {
        size = vmaxq_u16(size, vreinterpretq_u16_s16(vaddq_s16(ld2x4(y), vdupq_n_s16(0x4000))));
    }
    if vmaxvq_u16(size) >= 0x8000 {
        return false;
    }
    for i in 0..N / 8 {
        let [e, o] = [0, 1].map(|k| [0, 2].map(|j| ld2x4(&y[k][PAST + 4 * i + j..])));
        for (x, r) in x.iter_mut().zip(rows(e, o)) {
            st8(at_mut(x, 8 * i), r);
        }
    }
    for (i, m) in mem16.chunks_exact_mut(2).enumerate() {
        (m[0], m[1]) = (y[0][PAIRS + i][3], y[1][PAIRS + i][3]);
    }
    true
}

/// Vectors of noise made at a time, each from itself.
const W: usize = 4;
const _: () = assert!(N / 2 % W == 0);
/// The noise generator goes from s to a * s + c in one step: in as many as it takes from
/// the end of the last frame to samples n and n + 1 of the four subframes.
static STEPS: [[[i16; 8]; W]; 2] = {
    let mut t = [[[0; 8]; W]; 2];
    let (mut a, mut c, mut k) = (1u16, 0u16, 0);
    while k < 4 * N {
        a = a.wrapping_mul(31821);
        c = c.wrapping_mul(31821).wrapping_add(13849);
        let (j, n) = (k / N, k % N);
        if n < 2 * W {
            (t[0][n / 2][n % 2 * 4 + j], t[1][n / 2][n % 2 * 4 + j]) = (a as i16, c as i16);
        }
        k += 1;
    }
    t
};
/// The same for 2 * W steps.
const STEP: [i16; 2] = [STEPS[0][W - 1][4], STEPS[1][W - 1][4]];

/// `Kernels::high_frame`: the four subframes are side by side from the noise on.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub fn high_frame(
    k: Neon,
    exc: &[[i16; L_SUBFR]; 4],
    seed: &mut i16,
    gains: impl FnOnce([[i32; 2]; 4]) -> ([[i16; 2]; 4], [bool; 4]),
    a: &[[i16; M16K + 1]; 4],
    mem: &mut [i16; M16K],
    add: &mut HighMem,
    low_pass: bool,
    out: &mut [i16; FRAME],
) {
    let zero = vdupq_n_s32(0);
    let (a8, c8) = (STEP[0], vdupq_n_s16(STEP[1]));
    let mut w: [int16x8_t; W] = core::array::from_fn(|i| vmlaq_n_s16(ld8(&STEPS[1][i]), ld8(&STEPS[0][i]), *seed));
    let mut noise = [MaybeUninit::<int16x8_t>::uninit(); N / 2];
    // 80 squares of 2^24 at most
    let mut s = [[zero; 2]; 2];
    let mut last = w[W - 1];
    for noise in noise.chunks_exact_mut(W) {
        last = w[W - 1];
        for (i, (to, w)) in noise.iter_mut().zip(&mut w).enumerate() {
            let v = vshrq_n_s16::<3>(*w);
            to.write(v);
            let s = &mut s[i % 2];
            s[0] = vmlal_s16(s[0], vget_low_s16(v), vget_low_s16(v));
            s[1] = vmlal_high_s16(s[1], v, v);
            *w = vmlaq_n_s16(c8, *w, a8);
        }
    }
    *seed = vgetq_lane_s16::<7>(last);
    let mut e = [0; 4];
    st4x32(&mut e, vaddq_s32(vaddq_s32(s[0][0], s[0][1]), vaddq_s32(s[1][0], s[1][1])));
    let (g, double) = gains(core::array::from_fn(|i| [e[i], k.energy_eighth(&exc[i])]));

    // the inputs * 2^11, rounding included: that is one more, and none is past 14 bits
    let all = |f: &dyn Fn(usize) -> i16| -> int16x8_t {
        let v = ld4(&core::array::from_fn(f));
        vcombine_s16(v, v)
    };
    let (g0, g1, double8) = (all(&|i| g[i][0]), all(&|i| g[i][1]), all(&|i| double[i] as i16));
    let mut input = MaybeUninit::<[[i32; 4]; N]>::uninit();
    let to = input.as_mut_ptr().cast::<int32x4_t>();
    for (i, v) in noise.iter().enumerate() {
        // SAFETY: the loop above has filled all of them: `W` divides N / 2.
        let v = unsafe { v.assume_init() };
        let v = vshlq_s16(vqdmulhq_s16(vqdmulhq_s16(v, g0), g1), double8);
        let v = vaddq_s16(v, vdupq_n_s16(1));
        // SAFETY: 2 * i + 1 < N: inside of the array.
        unsafe {
            to.add(2 * i).write_unaligned(vshll_n_s16::<11>(vget_low_s16(v)));
            to.add(2 * i + 1).write_unaligned(vshll_high_n_s16::<11>(v));
        }
    }
    // SAFETY: the loop has filled it.
    let input = unsafe { input.assume_init_ref() };

    let mem16: &mut [i16; M] = mem.last_chunk_mut().unwrap();
    if let Some(t) = filters(a) {
        let mut y = MaybeUninit::uninit();
        let y = run(&t, input, mem16, &mut y);
        // to rows, a quarter of it, behind the band pass's memory
        let mut x = MaybeUninit::uninit();
        let size = start_line(&mut x, &add.band);
        let to = x.as_mut_ptr().cast::<i16>();
        // the outputs and those before the frame
        let m = [ld8(at(mem16, 0)), ld8(at(mem16, 8))];
        let (mut max, mut min) = (vmaxq_s16(m[0], m[1]), vminq_s16(m[0], m[1]));
        let (mut max2, mut min2) = (vdupq_n_s16(0), vdupq_n_s16(0));
        for i in 0..N / 8 {
            let [e, o] = [0, 1].map(|k| [0, 2].map(|j| ld2x4(&y[k][PAST + 4 * i + j..])));
            max = vmaxq_s16(max, vmaxq_s16(e[0], o[0]));
            min = vminq_s16(min, vminq_s16(e[0], o[0]));
            max2 = vmaxq_s16(max2, vmaxq_s16(e[1], o[1]));
            min2 = vminq_s16(min2, vminq_s16(e[1], o[1]));
            let q = |v: int16x8_t| vshrq_n_s16::<2>(v);
            for (j, r) in rows([q(e[0]), q(e[1])], [q(o[0]), q(o[1])]).into_iter().enumerate() {
                // SAFETY: below 30 + FRAME: inside of the array.
                unsafe { vst1q_s16(to.add(30 + N * j + 8 * i), r) };
            }
        }
        let (max, min) = (vmaxq_s16(max, max2), vminq_s16(min, min2));
        // within 15 bits: none has saturated and no sum of two has left 16 bits
        if vmaxvq_s16(vmaxq_s16(max, vmvnq_s16(min))) < 0x4000 {
            for (i, m) in mem16.chunks_exact_mut(2).enumerate() {
                (m[0], m[1]) = (y[0][PAIRS + i][3], y[1][PAIRS + i][3]);
            }
            let past8 = |v: int16x8_t| past8(vshrq_n_s16::<2>(v));
            // the memory of the filter among them does no harm
            let size = vorrq_u16(size, vorrq_u16(past8(max), past8(min)));
            // SAFETY: `start` has filled the first 30 and the last ones, the loop those between.
            return high_add_line(k.sve(), unsafe { x.assume_init_ref() }, size, add, low_pass, out);
        }
    }
    loud(k, input, a, mem, add, low_pass, out)
}
/// The end of `high_frame`, step by step.
#[inline(never)]
fn loud(k: Neon, input: &[[i32; 4]; N], a: &[[i16; M16K + 1]; 4], mem: &mut [i16; M16K], add: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
    let mut hf = [[0i16; N]; 4];
    for (n, x) in input.iter().enumerate() {
        for (hf, x) in hf.iter_mut().zip(x) {
            hf[n] = ((x >> 11) - 1) as i16;
        }
    }
    for (a, x) in a.iter().zip(&mut hf) {
        k.wb_syn_filt(a, M, x, mem);
    }
    k.high_add(&hf, add, low_pass, out);
}
