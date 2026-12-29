//! `neon_low` for CPUs with FEAT_I8MM: the up-sampling by 8-bit matrix products
//! (see neon_mm), and one turn of the loop in assembly, in an order from a search
//! on the CPU (Neoverse V2). The compiler's order takes half as long again: as
//! many vector instructions as here only get through if few of them wait.
//!
//! Turn g works on
//!   1/A(z) and de-emphasis of block g, and what the blocks before g give to g + 1
//!   high passes: the inputs of block g - 1, the recursion of g - 2, the output of
//!     g - 3. The 400 Hz filter, in the second lanes, is two blocks behind
//!   up-sampling of group g - 4.
//! Every turn does all of that. At the start and at the end some of it is for
//! nothing: it goes to `spare`, and its state is replaced before it counts.
//! Whether something saturates is seen in a flag of the CPU's: each value that matters goes
//! through a saturating instruction (FPSR.QC). For frames where the de-emphasis does, there
//! is a second loop that clamps it, two instructions a sample.
//!
//! The up-sampling needs the upper halves of the taps for 16 inputs only: see `TWICE`.

use super::dtx::L_FRAME;
use super::kernels::*;
use super::neon_mm::smmla;
use super::FRAME;
use crate::neon::*;
use crate::tables::FIR_UP;
use core::arch::aarch64::*;
use core::mem::MaybeUninit;
use core::ops::Range;

const BLOCKS: usize = L_FRAME / 4;
const SUB: usize = L_SUBFR / 4;
/// Octets from a turn's outputs of the 50 Hz filter, block g - 3, to those of the 400 Hz
/// filter, block g - 5.
const O400: usize = core::mem::offset_of!(LowOut, o400) - 2 * (24 + 8);
const _: () = assert!(O400 == 496);
/// Of FPSR: something has saturated.
const QC: u64 = 1 << 27;
/// What the memory of the 400 Hz filter may have for its outputs y to stay within 30 bits
/// whatever its input: |y| < 4.93 times the memory + 440e6. No speech gets there. An output
/// just past -2^30 would still round to -32768, without a sign of it in `QC`.
const MAX400: u32 = 128_000_000;
/// The last thing is the recursion of the 400 Hz filter.
const TURNS: usize = BLOCKS + 4;

/// Constants, at the offsets that the turn has.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Table {
    /// of the sums of the upper halves of the taps, rows of 4 * sum: a part of the rounding, and
    /// of what taking 128 off the lower halves of the samples takes away; `last` has the rest
    start: [[i32; 4]; 2],
    /// upper halves of the taps for the inputs 4 + 8p.. of a group, for two outputs each:
    /// outputs 0 and 1, 2 and 3. All others are zero, those of `TWICE` by adding their
    /// samples more than once
    upper: [[[i8; 16]; 2]; 2],
    /// lower halves, for the inputs 8p..
    lower: [[[i8; 16]; 2]; 3],
    /// for what `split[1]` picks
    last: [[i8; 16]; 2],
    /// for the offsets of those below
    unused: [i64; 4],
    magic: [f64; 4],
    round: [i64; 4],
    /// upper and lower octets of eight samples; of the last three, of those of `TWICE`, and
    /// two constants
    split: [[u8; 16]; 2],
    bias: [i16; 4],
}
/// Inputs again, beside the last three: their taps are up to 338, without upper halves.
const TWICE: [usize; 3] = [20, 20, 21];
static TABLE: Table = {
    let mut t = Table {
        start: [[0; 4]; 2],
        upper: [[[0; 16]; 2]; 2],
        lower: [[[0; 16]; 2]; 3],
        last: [[0; 16]; 2],
        unused: [0; 4],
        magic: [6755399441055744.0; 4], // 1.5 * 2^52: see neon_low
        round: [8192; 4],
        split: [[1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14], [255; 16]],
        bias: [128; 4],
    };
    let mut f = 0;
    while f < 4 {
        let (row, o) = (f / 2, f % 2 * 8);
        let (mut i, mut sum) = (0, 0);
        while i < 24 {
            let (c, tap) = (f + i, FIR_UP[f][i] as i32);
            sum += tap;
            let h = if c >= 4 && c < 20 { (tap + 128) >> 8 } else { 0 };
            if h != 0 {
                t.upper[(c - 4) / 8][row][o + (c - 4) % 8] = h as i8;
            }
            let mut left = tap - (h << 8);
            let l = octet(left);
            if c < 24 {
                t.lower[c / 8][row][o + c % 8] = l;
            } else {
                t.last[row][o + c - 24] = l;
            }
            left -= l as i32;
            let mut k = 0;
            while k < TWICE.len() {
                if TWICE[k] == c {
                    let l = octet(left);
                    t.last[row][o + 3 + k] = l;
                    left -= l as i32;
                }
                k += 1;
            }
            assert!(left == 0);
            i += 1;
        }
        // 256ths of the rounding and of 128 * sum; the rest by constants in the place of samples
        let start = 128 * sum + 0x2000;
        let rest = (start & 255) / 64;
        assert!(rest * 64 == start & 255 && rest % 2 == 0);
        t.start[row][2 + f % 2] = start >> 8;
        t.start[row][f % 2] = rest / 2;
        t.last[row][o + 6] = rest as i8;
        f += 1;
    }
    // `last`, of the samples 19 to 26
    let (from, mut i) = ([24, 25, 26, TWICE[0], TWICE[1], TWICE[2]], 0);
    while i < from.len() {
        t.split[1][i] = 2 * (from[i] - 19) as u8 + 1;
        t.split[1][i + 8] = 2 * (from[i] - 19) as u8;
        i += 1;
    }
    // no octets of the samples: `tbx` leaves them as they are, -128 and 64
    (t.split[1][6], t.split[1][14]) = (128, 64);
    t
};
/// `x`, or what of it fits.
const fn octet(x: i32) -> i8 {
    if x > 127 {
        127
    } else if x < -128 {
        -128
    } else {
        x as i8
    }
}

/// The filter of a subframe.
#[repr(C, align(64))]
struct Filter {
    /// for the outputs before the last block: taps 5 to 16
    far: [[float64x2_t; 2]; 3],
    /// 2^(20 - q), for the excitation
    k: int32x4_t,
    /// for the newest outputs: taps 0 to 7
    near: [int32x4_t; 2],
    // what the assembly has no registers for
    next: *const Stretch,
    /// not 0: an output of the de-emphasis has been clamped, this was the last one
    clamped: i64,
}
const NEAR: usize = core::mem::offset_of!(Filter, near);
const NEXT: usize = core::mem::offset_of!(Filter, next);
const _: () = assert!(core::mem::offset_of!(Filter, clamped) == 152);
/// Turns with the same filters; all but the first number in octets.
#[repr(C)]
struct Stretch {
    /// 0: the end
    turns: i32,
    /// from the last filter for what goes to the next block to that of these turns
    far: i32,
    /// from there to the filter for the block itself
    near: i32,
    /// for the excitation of the next block
    exc: i32,
}
const fn stretch(turns: usize, filter: usize, exc: i32) -> Stretch {
    let f = (filter * core::mem::size_of::<Filter>()) as i32;
    Stretch { turns: turns as i32, far: f, near: -f, exc }
}
/// One turn; and all from the fifth one on. The first block of a subframe follows a turn that
/// has two filters. At the end there is no excitation: turns that count for nothing take the last
/// one again.
static ONE: [Stretch; 2] = [stretch(1, 0, 0), stretch(0, 0, 0)];
static REST: [Stretch; 9] = [
    stretch(SUB - 5, 0, 0),
    stretch(1, 1, 0),
    stretch(SUB - 1, 0, 0),
    stretch(1, 1, 0),
    stretch(SUB - 1, 0, 0),
    stretch(1, 1, 0),
    stretch(SUB - 1, 0, 0),
    stretch(TURNS + 1 - BLOCKS, 0, -8 * (TURNS + 1 - BLOCKS) as i32),
    stretch(0, 0, 0),
];

/// What turns leave in memory.
#[derive(Clone, Copy)]
#[repr(C)]
struct Kept {
    /// for the up-sampling: inputs of group k and on, eight samples split into octets
    split: uint8x16_t,
    /// the outputs of the de-emphasis in block k - 4
    d: int32x4_t,
    /// the last four outputs of the high passes before turn k, 50 Hz in the first halves:
    /// block k - 3, and block k - 5 of the 400 Hz filter
    y: [int32x4_t; 2],
}

#[inline]
#[target_feature(enable = "neon")]
fn ld2(x: &[i32; M], o: usize) -> int32x2_t {
    let x: &[i32; 2] = x[o..o + 2].first_chunk().unwrap();
    // SAFETY: `x` points to 2 readable i32.
    unsafe { vld1_s32(x.as_ptr()) }
}

/// Frames that `turns` clamps after one in which something was at a limit. Clamping costs 1%
/// of a frame, doing one again 30%: this way that is 1 in 20 of those with something to clamp.
const LOUD: u8 = 50;
/// `Kernels::low_frame` up to the first subframe in which 1/A(z) saturates; or nothing of it.
/// Returns how many it has done; `m` is then as they leave it. `loud`: see `LOUD`.
#[inline]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments)]
pub fn low_frame(
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o: &mut LowOut,
    out: &mut [i16; FRAME],
    loud: &mut u8,
) -> usize {
    if (m.hp50.y1 | m.hp50.y2) & 1 != 0 || m.hp400.y1.unsigned_abs().max(m.hp400.y2.unsigned_abs()) > MAX400 {
        return 0;
    }
    if *loud == 0 {
        if let Some(done) = turns::<false>(a, exc, q, m, o, out, loud) {
            return done;
        }
    }
    clamped(a, exc, q, m, o, out, loud)
}
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments)]
fn clamped(
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o: &mut LowOut,
    out: &mut [i16; FRAME],
    loud: &mut u8,
) -> usize {
    turns::<true>(a, exc, q, m, o, out, loud).unwrap_or(0)
}

/// `low_frame`, with outputs of the de-emphasis clamped to 16 bits, or not: then None, with
/// `m` as it was, if one is outside.
#[inline]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments)]
fn turns<const CLAMP: bool>(
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o: &mut LowOut,
    out: &mut [i16; FRAME],
    loud: &mut u8,
) -> Option<usize> {
    let mut filters: [Filter; 4] = core::array::from_fn(|j| {
        let near = ld8(at(&a[j], 0));
        let far = [vmovl_s16(ld4(at(&a[j], 5))), vmovl_s16(ld4(at(&a[j], 9))), vmovl_s16(ld4(at(&a[j], 13)))];
        Filter {
            far: far.map(|t| [vcvtq_f64_s64(vmovl_s32(vget_low_s32(t))), vcvtq_f64_s64(vmovl_high_s32(t))]),
            k: vdupq_n_s32(1 << (20 - q[j])),
            near: [vmovl_s16(vget_low_s16(near)), vmovl_high_s16(near)],
            next: core::ptr::null(),
            clamped: 0,
        }
    });
    let two = |a: i32, b: i32| vset_lane_s32::<1>(b, vdup_n_s32(a));
    let (zero, zero64) = (vdupq_n_s32(0), vdupq_n_s64(0));

    // 1/A(z): the outputs, behind 16 of history. The last four are still integers:
    // the next turn converts them.
    let mut y = MaybeUninit::<[f64; M + 4 * TURNS]>::uninit();
    let past = y.as_mut_ptr().cast::<float64x2_t>();
    for i in 0..M / 2 {
        let v = vmovl_s32(ld2(&m.syn, 2 * i));
        // SAFETY: the first 16 of the array.
        unsafe { past.add(i).write(if i < M / 2 - 2 { vcvtq_f64_s64(v) } else { vreinterpretq_f64_s64(v) }) };
    }
    let [mut p0, mut p1, mut p2, mut p3, mut p4]: [i64; 5] = core::array::from_fn(|i| m.syn[11 + i] as i64);
    let mut d = m.deemph as i64;
    // what turn -1 would have done for block 0
    let (e, k) = (vmovl_s16(ld4(at(&exc[0], 0))), filters[0].k);
    let (mut s0, mut s1) = (vmull_s32(vget_low_s32(e), vget_low_s32(k)), vmull_high_s32(e, k));
    let t: [int32x4_t; 3] = core::array::from_fn(|i| vmovl_s16(ld4(at(&a[0], 5 + 4 * i))));
    macro_rules! older {
        ($($i:literal $lane:literal)*) => { $(
            let k = 5 + 4 * $i + $lane;
            s0 = vmlsl_laneq_s32::<$lane>(s0, ld2(&m.syn, M - k), t[$i]);
            if k >= 8 {
                s1 = vmlsl_laneq_s32::<$lane>(s1, ld2(&m.syn, M + 2 - k), t[$i]);
            }
        )* };
    }
    older!(0 1 0 2 0 3 1 0 1 1 1 2 1 3 2 0 2 1 2 2 2 3);

    // the high passes: see neon_low
    let (ca1, ca2) = (two(32422, 29280), two(-16042, -14160));
    let cc = vcombine_s32(two(8106 << 14, 3660 << 13), two(8106 << 14, 3660 << 13));
    let mut x = vdupq_n_s16(0);
    let (mut y1, mut y2) = (vdup_n_s32(0), vdup_n_s32(0));
    let (mut m0, mut v0, mut v1, mut v2, mut v3) = (zero, zero64, zero64, zero64, zero64);

    // up-sampling: the last eight samples, and those from one after them on
    let bias = |v: int16x8_t| veorq_s16(v, vdupq_n_s16(128));
    let (mut n8, mut w2) = (zero, zero);
    let mut w = MaybeUninit::<[Kept; TURNS + 4]>::uninit();
    let pw_ = w.as_mut_ptr().cast::<Kept>();
    for i in 0..4 {
        // what no turn writes: the first four are read
        // SAFETY: elements of the array.
        unsafe {
            (*pw_.add(i)).split = vdupq_n_u8(0);
            (*pw_.add(i)).d = zero;
            (*pw_.add(TURNS + i)).y = [zero; 2];
        }
    }

    // for the first three turns and the first four, whose outputs are nothing: as far as they
    // read and write from there
    let (mut spare, mut spare5) = (MaybeUninit::<[i16; 16 + O400 / 2 + 3 * 4]>::uninit(), MaybeUninit::<[i16; 4 * 5]>::uninit());
    // SAFETY: inside of the arrays.
    let (mut to50, mut to16) = unsafe { (spare.as_mut_ptr().cast::<i16>().add(16), spare5.as_mut_ptr().cast::<i16>().add(1)) };
    // the excitation of block 1
    let mut from = exc.as_flattened()[4..].as_ptr();
    let (mut filter, mut next) = (filters.as_mut_ptr(), ONE.as_ptr());
    let tu: *const Table = &TABLE;
    // SAFETY: inside of the array.
    let (mut h, mut pw) = (unsafe { y.as_mut_ptr().cast::<f64>().add(4) }, pw_);
    // SAFETY: clears the flag; nothing but `sqxtn` and the like looks at it or sets it.
    unsafe { core::arch::asm!("msr fpsr, xzr", options(nomem, nostack)) };
    macro_rules! turns {
        ($clamp0:literal, $clamp1:literal, $clamp2:literal, $clamp3:literal, $fix:literal) => {
            core::arch::asm!(
                "3:",
                "ldpsw {n}, {r1}, [{r0}], #8",
                "ldpsw {r2}, {r3}, [{r0}], #8",
                "add {tf}, {tf}, {r1}",
                "add {r1}, {tf}, {r2}",
                "add {ex}, {ex}, {r3}",
                "str {r0}, [{tf}, #{NEXT}]",
                "ldrsw {a1}, [{r1}, #{NEAR} + 4]",
                "ldpsw {a2}, {a3}, [{r1}, #{NEAR} + 8]",
                "ldpsw {a4}, {a5}, [{r1}, #{NEAR} + 16]",
                "ldpsw {a6}, {a7}, [{r1}, #{NEAR} + 24]",
                "2:",
            // turn:
            "ldp {t0:q}, {t1:q}, [{tu}, #256]",
            "ldp {t2:q}, {t3:q}, [{h}, #64]",
            "ldp {t4:q}, {t5:q}, [{h}, #0]",
            "ldp {t6:q}, {t7:q}, [{tf}, #32]",
            "ldur {t8:q}, [{h}, #8]",
            "ldur {t9:q}, [{h}, #24]",
            "ldr {t10:q}, [{w}, #0]",
            "ldp {t11:q}, {t12:q}, [{tf}, #64]",
            "fmls {t0:v}.2d, {t4:v}.2d, {t12:v}.d[1]",
            "smlal {v0:v}.2d, {y2:v}.2s, {ca2:v}.2s",
            "smlal {v0:v}.2d, {y1:v}.2s, {ca1:v}.2s",
            "fmls {t0:v}.2d, {t8:v}.2d, {t12:v}.d[0]",
            "ldr {t4:q}, [{w}, #128]",
            "fmls {t0:v}.2d, {t5:v}.2d, {t11:v}.d[1]",
            "ldp {t8:q}, {t13:q}, [{h}, #32]",
            "ldur {t14:q}, [{h}, #40]",
            "fmov {r0}, {s0:d}",
            "mov {r1}, {s0:v}.d[1]",
            "fmls {t1:v}.2d, {t5:v}.2d, {t12:v}.d[1]",
            "fmls {t1:v}.2d, {t9:v}.2d, {t12:v}.d[0]",
            "fmov {r2}, {s1:d}",
            "msub {r3}, {a3}, {p2}, {r0}",
            "msub {r4}, {a2}, {p3}, {r3}",
            "ldr {t5:q}, [{w}, #208]",
            "fmls {t1:v}.2d, {t8:v}.2d, {t11:v}.d[1]",
            "scvtf {t2:v}.2d, {t2:v}.2d",
            "mul {r0}, {a5}, {p0}",
            "msub {r3}, {a3}, {p3}, {r1}",
            "madd {r1}, {a4}, {p1}, {r0}",
            "mul {r0}, {a7}, {p0}",
            "smlal {v1:v}.2d, {y1:v}.2s, {ca2:v}.2s",
            "sub {r1}, {r4}, {r1}",
            "mul {r4}, {a5}, {p1}",
            "msub {r1}, {a1}, {p4}, {r1}",
            "msub {r2}, {a4}, {p3}, {r2}",
            "fmls {t0:v}.2d, {t9:v}.2d, {t11:v}.d[0]",
            "zip1 {t9:v}.4s, {y2:v}.4s, {y1:v}.4s",
            "fmls {t0:v}.2d, {t8:v}.2d, {t7:v}.d[1]",
            "rshrn {t8:v}.2s, {v0:v}.2d, #14",
            "msub {r3}, {a2}, {p4}, {r3}",
            "madd {r4}, {a4}, {p2}, {r4}",
            "fmls {t0:v}.2d, {t14:v}.2d, {t7:v}.d[0]",
            "fmls {t0:v}.2d, {t13:v}.2d, {t6:v}.d[1]",
            "ldr {t12:q}, [{w}, #64]",
            "smlal {v1:v}.2d, {t8:v}.2s, {ca1:v}.2s",
            "fmls {t1:v}.2d, {t14:v}.2d, {t11:v}.d[0]",
            "ldp {t11:q}, {t14:q}, [{tu}, #32]",
            "ldp {t15:q}, {s0:q}, [{tu}, #64]",
            "sbfx {r1}, {r1}, #12, #39",
            "ldp {y2:q}, {y1:q}, [{tu}, #0]",
            "smmla {y2:v}.4s, {t12:v}.16b, {t11:v}.16b",
            "scvtf {t3:v}.2d, {t3:v}.2d",
            "msub {r2}, {a3}, {p4}, {r2}",
            "ldr {t11:q}, [{w}, #192]",
            "smmla {y1:v}.4s, {t12:v}.16b, {t14:v}.16b",
            "smmla {y1:v}.4s, {t11:v}.16b, {s0:v}.16b",
            "smmla {y2:v}.4s, {t11:v}.16b, {t15:v}.16b",
            "madd {r0}, {a6}, {p1}, {r0}",
            "ldp {t11:q}, {t12:q}, [{tu}, #96]",
            "smlal {v2:v}.2d, {t8:v}.2s, {ca2:v}.2s",
            "ldp {t14:q}, {t15:q}, [{tu}, #320]",
            "sub {r4}, {r3}, {r4}",
            "mov {r3}, {s1:v}.d[1]",
            "msub {r3}, {a4}, {p4}, {r3}",
            "msub {r4}, {a1}, {r1}, {r4}",
            "tbl {t14:v}.16b, {{{w2:v}.16b}}, {t14:v}.16b",
            "msub {r3}, {a3}, {r1}, {r3}",
            "ext {s0:v}.16b, {t13:v}.16b, {t2:v}.16b, #8",
            "mul {p0}, {a7}, {p1}",
            "rshrn {s1:v}.2s, {v1:v}.2d, #14",
            "fmls {t1:v}.2d, {t13:v}.2d, {t7:v}.d[1]",
            "zip1 {t13:v}.2d, {m0:v}.2d, {t9:v}.2d",
            "msub {r2}, {a2}, {r1}, {r2}",
            "sqxtn {t5:v}.4h, {t5:v}.4s",
            "fmls {t1:v}.2d, {s0:v}.2d, {t7:v}.d[0]",
            "sqrshrn {t7:v}.4h, {t13:v}.4s, #13",
            "ldp {t13:q}, {v0:q}, [{tu}, #128]",
            "sbfx {r4}, {r4}, #12, #39",
            "madd {p1}, {a6}, {p2}, {p0}",
            "add {p0}, {k}, {r4}, lsl #7",
            "madd {r0}, {a5}, {p2}, {r0}",
            "add {p2}, {k}, {r1}, lsl #7",
            "madd {d}, {d}, {c}, {p2}",
            "asr {p2}, {d}, #15",
            $clamp0,
            "fmls {t0:v}.2d, {s0:v}.2d, {t6:v}.d[0]",
            "ldp {s0:q}, {v1:q}, [{tu}, #160]",
            "fmls {t1:v}.2d, {t2:v}.2d, {t6:v}.d[1]",
            "msub {r3}, {a2}, {r4}, {r3}",
            "sub {r2}, {r2}, {r0}",
            "msub {r0}, {a1}, {r4}, {r2}",
            "tbx {t15:v}.16b, {{{n8:v}.16b}}, {t15:v}.16b",
            "madd {r2}, {p2}, {c}, {p0}",
            "zip1 {t5:v}.8h, {t5:v}.8h, {t7:v}.8h",
            "madd {d}, {a5}, {p3}, {p1}",
            "smlal {v2:v}.2d, {s1:v}.2s, {ca1:v}.2s",
            "sbfx {p3}, {r0}, #12, #39",
            "add {r0}, {k}, {p3}, lsl #7",
            "shl {y2:v}.4s, {y2:v}.4s, #8",
            "smmla {y2:v}.4s, {t10:v}.16b, {t11:v}.16b",
            "ldr {t11:d}, [{ex}], #8",
            "sub {r3}, {r3}, {d}",
            "smmla {y2:v}.4s, {t4:v}.16b, {t13:v}.16b",
            "ext {t13:v}.16b, {x:v}.16b, {t5:v}.16b, #12",
            "ext {x:v}.16b, {x:v}.16b, {t5:v}.16b, #8",
            "smmla {y2:v}.4s, {t14:v}.16b, {s0:v}.16b",
            "asr {r2}, {r2}, #15",
            $clamp1,
            "madd {r0}, {r2}, {c}, {r0}",
            "shl {s0:v}.4s, {y1:v}.4s, #8",
            "smmla {s0:v}.4s, {t10:v}.16b, {t12:v}.16b",
            "ldp {t10:q}, {t12:q}, [{tu}, #192]",
            "ext {y1:v}.16b, {t2:v}.16b, {t3:v}.16b, #8",
            "smmla {y2:v}.4s, {t15:v}.16b, {t10:v}.16b",
            "ldp {t10:q}, {w2:q}, [{tf}, #0]",
            "smmla {s0:v}.4s, {t4:v}.16b, {v0:v}.16b",
            "smmla {s0:v}.4s, {t14:v}.16b, {v1:v}.16b",
            "smmla {s0:v}.4s, {t15:v}.16b, {t12:v}.16b",
            "ldr {t4:q}, [{tf}, #96]",
            "saddl {t12:v}.4s, {t5:v}.4h, {x:v}.4h",
            "saddl2 {t15:v}.4s, {t5:v}.8h, {x:v}.8h",
            "fmls {t1:v}.2d, {y1:v}.2d, {t6:v}.d[0]",
            "msub {r3}, {a1}, {p3}, {r3}",
            "fmls {t1:v}.2d, {t3:v}.2d, {w2:v}.d[1]",
            "fmls {t0:v}.2d, {t2:v}.2d, {w2:v}.d[1]",
            "smlal {v3:v}.2d, {s1:v}.2s, {ca2:v}.2s",
            "ldr {t6:d}, [{tu}, #352]",
            "fmls {t0:v}.2d, {y1:v}.2d, {w2:v}.d[0]",
            "zip1 {x:v}.2d, {y2:v}.2d, {s0:v}.2d",
            "fmls {t0:v}.2d, {t3:v}.2d, {t10:v}.d[1]",
            "asr {r0}, {r0}, #15",
            $clamp2,
            "sbfx {r3}, {r3}, #12, #39",
            "zip2 {t10:v}.2d, {y2:v}.2d, {s0:v}.2d",
            "smlsl2 {t15:v}.4s, {t13:v}.8h, {two:v}.8h",
            "add {p0}, {k}, {r3}, lsl #7",
            "madd {p1}, {r0}, {c}, {p0}",
            "smlsl {t12:v}.4s, {t13:v}.4h, {two:v}.4h",
            "sshll {t11:v}.4s, {t11:v}.4h, #0",
            "ssra {x:v}.4s, {t10:v}.4s, #8",
            "stp {m0:q}, {t9:q}, [{w}, #32]",
            "smlal2 {t1:v}.2d, {t11:v}.4s, {t4:v}.4s",
            "shrn {y2:v}.2s, {v2:v}.2d, #14",
            "zip2 {t9:v}.2d, {m0:v}.2d, {t9:v}.2d",
            "ldp {t10:q}, {t13:q}, [{tu}, #288]",
            "smlal {v3:v}.2d, {y2:v}.2s, {ca1:v}.2s",
            "smlal {t0:v}.2d, {t11:v}.2s, {t4:v}.2s",
            "asr {d}, {p1}, #15",
            $clamp3,
            "smlal {t10:v}.2d, {t15:v}.2s, {cc:v}.2s",
            "stp {t2:q}, {t3:q}, [{h}, #64]",
            "str {t14:q}, [{w}, #256]",
            "eor {t2:v}.8b, {t7:v}.8b, {t6:v}.8b",
            "stp {p3}, {r3}, [{h}, #112]",
            "bfi {p2}, {r2}, #32, #32",
            "ext {w2:v}.16b, {n8:v}.16b, {t2:v}.16b, #2",
            "smull {v0:v}.2d, {t12:v}.2s, {cc:v}.2s",
            "sqrshrn {t3:v}.4h, {t9:v}.4s, #15",
            "stp {r1}, {r4}, [{h}, #96]",
            "ldurh {r2:w}, [{o5}, #-32]",
            "bfi {r0}, {d}, #32, #32",
            "shrn {y1:v}.2s, {v3:v}.2d, #14",
            "sqshrn {t4:v}.4h, {x:v}.4s, #6",
            "stp {p2}, {r0}, [{w}, #272]",
            "zip1 {m0:v}.4s, {t8:v}.4s, {s1:v}.4s",
            "ext {n8:v}.16b, {n8:v}.16b, {t2:v}.16b, #8",
            "smull2 {v1:v}.2d, {t12:v}.4s, {cc:v}.4s",
            "str {t7:d}, [{o5}]",
            "sturh {r2:w}, [{out}, #-2]",
            "str {t3:d}, [{o5}, #496]",
            "smlal2 {t13:v}.2d, {t15:v}.4s, {cc:v}.4s",
            "str {t4:d}, [{out}]",
            "mov {p0}, {p4}",
            "mov {p1}, {r1}",
            "mov {p2}, {r4}",
            "mov {p4}, {r3}",
            "mov {s0:v}.16b, {t0:v}.16b",
            "mov {s1:v}.16b, {t1:v}.16b",
            "mov {x:v}.16b, {t5:v}.16b",
            "mov {v2:v}.16b, {t10:v}.16b",
            "mov {v3:v}.16b, {t13:v}.16b",
            "add {h}, {h}, #32",
            "add {w}, {w}, #64",
            "add {o5}, {o5}, #8",
            "add {out}, {out}, #10",
            // :turn
                "subs {n}, {n}, #1",
                "b.ne 2b",
                "ldr {r0}, [{tf}, #{NEXT}]",
                "ldr {n:w}, [{r0}]",
                "cbnz {n:w}, 3b",
                $fix,
                NEXT = const NEXT, NEAR = const NEAR,
            // operands:
            c = in(reg) 22282i64, k = in(reg) 0x4000i64, tu = in(reg) tu, ca1 = in(vreg) ca1, ca2 = in(vreg) ca2,
            cc = in(vreg) cc, two = in(vreg) vdupq_n_s16(2), d = inout(reg) d, ex = inout(reg) from, h = inout(reg) h,
            o5 = inout(reg) to50, out = inout(reg) to16, p0 = inout(reg) p0, p1 = inout(reg) p1, p2 = inout(reg) p2,
            p3 = inout(reg) p3, p4 = inout(reg) p4, r0 = inout(reg) next => _, tf = inout(reg) filter,
            w = inout(reg) pw, m0 = inout(vreg) m0, n8 = inout(vreg) n8, s0 = inout(vreg) s0, s1 = inout(vreg) s1,
            v0 = inout(vreg) v0, v1 = inout(vreg) v1, v2 = inout(vreg) v2, v3 = inout(vreg) v3, w2 = inout(vreg) w2,
            x = inout(vreg) x, y1 = inout(vreg) y1, y2 = inout(vreg) y2, a1 = out(reg) _, a2 = out(reg) _,
            a3 = out(reg) _, a4 = out(reg) _, a5 = out(reg) _, a6 = out(reg) _, a7 = out(reg) _, n = out(reg) _,
            r1 = out(reg) _, r2 = out(reg) _, r3 = out(reg) _, r4 = out(reg) _, t0 = out(vreg) _, t1 = out(vreg) _,
            t10 = out(vreg) _, t11 = out(vreg) _, t12 = out(vreg) _, t13 = out(vreg) _, t14 = out(vreg) _,
            t15 = out(vreg) _, t2 = out(vreg) _, t3 = out(vreg) _, t4 = out(vreg) _, t5 = out(vreg) _,
            t6 = out(vreg) _, t7 = out(vreg) _, t8 = out(vreg) _, t9 = out(vreg) _,
            // :operands
                options(nostack),
            )
        };
    }
    for g in 0..5 {
        match g {
            1 => {
                x = vsetq_lane_s16::<6>(m.hp50.x0, vsetq_lane_s16::<4>(m.hp50.x1, x));
            }
            2 => {
                y1 = vset_lane_s32::<0>(m.hp50.y1 >> 1, y1);
                y2 = vset_lane_s32::<0>(m.hp50.y2 >> 1, y2);
            }
            3 => {
                // SAFETY: inside of `o`, behind 24 samples.
                to50 = unsafe { (o as *mut LowOut).cast::<i16>().add(24) };
                x = vsetq_lane_s16::<7>(m.hp400.x0, vsetq_lane_s16::<5>(m.hp400.x1, x));
                n8 = vreinterpretq_s32_s16(bias(ld8(at(&o.o50, 16))));
            }
            4 => {
                next = REST.as_ptr();
                // the first one is an input
                to16 = out.as_mut_ptr().wrapping_add(1);
                y1 = vset_lane_s32::<1>(m.hp400.y1, y1);
                y2 = vset_lane_s32::<1>(m.hp400.y2, y2);
                // SAFETY: 16 readable octets.
                let split = unsafe { vld1q_u8(TABLE.split[0].as_ptr()) };
                for i in 0..4 {
                    // SAFETY: the array has `TURNS` + 4 elements.
                    unsafe { (*pw_.add(4 + i)).split = vqtbl1q_u8(vreinterpretq_u8_s16(bias(ld8(at(&o.o50, 4 * i + 1)))), split) };
                }
            }
            _ => {}
        }
        // SAFETY: turn g reads or writes only
        //   y: the 16 values from 4 * g + 4 on
        //   w: elements g, g + 2, g + 3 and g + 4
        //   the tables and the filters, whose layouts are fixed: stretches go from one filter to
        //   the next at turns 15, 31 and 47
        //   four samples each of the excitation and of the three outputs, which then go on by
        //   4, 4 and 5: block g + 1 of the excitation, or g - 4 of it from turn 63 on; `spare`
        //   and `spare5`, or blocks g - 3 of the 50 Hz filter, up to the first one of `o400`,
        //   and g - 5 of the other, up to the last one, and g - 4 of 5
        //   one input of the up-sampling, 16 in front of the 50 Hz filter's block
        // and all of that is there for g < TURNS. The CPU has NEON and FEAT_I8MM.
        unsafe {
            if CLAMP {
                // out of 16 bits: to the limit, by way of the end of the loop
                turns!(
                // clamps:
                "cmp {p2}, {p2:w}, sxth\nb.ne 20f\n30:",
                "cmp {r2}, {r2:w}, sxth\nb.ne 21f\n31:",
                "cmp {r0}, {r0:w}, sxth\nb.ne 22f\n32:",
                "cmp {d}, {d:w}, sxth\nb.ne 23f\n33:",
                "b 4f\n20: asr {p2}, {p2}, #63\neor {p2}, {p2}, #0x7fff\nstr {p2}, [{tf}, #152]\nb 30b\n21: asr {r2}, {r2}, #63\neor {r2}, {r2}, #0x7fff\nstr {r2}, [{tf}, #152]\nb 31b\n22: asr {r0}, {r0}, #63\neor {r0}, {r0}, #0x7fff\nstr {r0}, [{tf}, #152]\nb 32b\n23: asr {d}, {d}, #63\neor {d}, {d}, #0x7fff\nstr {d}, [{tf}, #152]\nb 33b\n4:"
                // :clamps
                );
            } else {
                turns!("", "", "", "", "");
            }
        }
    }
    let _ = (from, to50, to16, filter, p0, p1, p2, p3, p4, d, s0, s1, x, v0, v1, v2, v3, n8, w2, h, pw);
    // SAFETY: turn g has filled y from 16 + 4 * g on, w[g].y and the rest of w[g + 4].
    let (y, w) = unsafe { (y.assume_init_ref(), w.assume_init_mut()) };
    w[TURNS].y = [m0, vcombine_s32(vzip1_s32(y2, y1), vzip2_s32(y2, y1))];
    // the 400 Hz filter's block 63, and block 0, where turn 67 has put something else
    let four = |k: usize| vcombine_s32(vget_high_s32(w[k].y[0]), vget_high_s32(w[k].y[1]));
    st4(at_mut(&mut o.o400[0], 0), vqrshrn_n_s32::<15>(four(5)));
    st4(at_mut(&mut o.o400[3], L_SUBFR - 4), vqrshrn_n_s32::<15>(four(TURNS)));
    let limit = saturated() || CLAMP && filters.iter().any(|f| f.clamped != 0);
    if CLAMP {
        *loud = if limit { LOUD } else { loud.saturating_sub(1) };
    }
    let mut done = 4;
    if limit {
        if !CLAMP && outside(w) {
            *loud = LOUD;
            return None;
        }
        // An output of the 50 Hz filter may be at its limit: that is the same here. Not so
        // that filter's memory and 1/A(z), but with those something has saturated behind them.
        done = within(y, w);
    }
    after(done, y, w, m, &o.o50);
    Some(done)
}

/// Whether something has saturated since the flags were cleared. This takes about five
/// cycles.
#[inline(always)]
fn saturated() -> bool {
    let flags: u64;
    // SAFETY: reads the flags.
    unsafe { core::arch::asm!("mrs {}, fpsr", out(reg) flags, options(nomem, nostack, preserves_flags)) };
    flags & QC != 0
}

/// Whether an output of the de-emphasis is outside of 16 bits.
#[inline(never)]
#[target_feature(enable = "neon")]
fn outside(w: &[Kept; TURNS + 4]) -> bool {
    let bad = w[4..4 + BLOCKS].iter().fold(vdupq_n_s32(0), |bad, w| vorrq_s32(bad, vaddq_s32(w.d, vdupq_n_s32(0x8000))));
    vmaxvq_u32(vreinterpretq_u32_s32(bad)) > 0xffff
}

/// The memories after `done` subframes in which nothing has saturated.
#[inline]
#[target_feature(enable = "neon")]
fn after(done: usize, y: &[f64; M + 4 * TURNS], w: &[Kept; TURNS + 4], m: &mut LowBand, o50: &[i16; 24 + L_FRAME]) {
    if done == 0 {
        return;
    }
    let b = done * SUB;
    m.syn = core::array::from_fn(|i| y[4 * b + i] as i32);
    // block b - 1 was the last one
    let (d, l) = (w[b + 3].d, w[b + 2].y[1]);
    m.hp50 =
        Hp { y1: vgetq_lane_s32::<1>(l) << 1, y2: vgetq_lane_s32::<0>(l) << 1, x0: vgetq_lane_s32::<3>(d) as i16, x1: vgetq_lane_s32::<2>(d) as i16 };
    m.deemph = m.hp50.x0;
    let l = w[b + 4].y[1];
    m.hp400 = Hp { y1: vgetq_lane_s32::<3>(l), y2: vgetq_lane_s32::<2>(l), x0: o50[24 + 4 * b - 1], x1: o50[24 + 4 * b - 2] };
}

/// The subframes before one in which the memory of the 50 Hz filter leaves its 30 bits, or
/// 1/A(z) its 28.
#[inline(never)]
#[target_feature(enable = "neon")]
fn within(y: &[f64; M + 4 * TURNS], w: &[Kept; TURNS + 4]) -> usize {
    (0..4)
        .take_while(|sf| {
            let mut bad = vdupq_n_s32(0);
            for w in &w[SUB * sf + 3..SUB * sf + 3 + SUB] {
                let l = vcombine_s32(vget_low_s32(w.y[0]), vget_low_s32(w.y[1]));
                bad = vorrq_s32(bad, vshrq_n_s32::<30>(vaddq_s32(l, vdupq_n_s32(1 << 29))));
            }
            let y = &y[M + L_SUBFR * sf..][..L_SUBFR];
            vmaxvq_u32(vreinterpretq_u32_s32(bad)) == 0 && y.iter().fold(true, |ok, y| ok & (-134217728.0..134217728.0).contains(y))
        })
        .count()
}

/// The up-sampling alone, of these groups of four inputs.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub fn up_samp(out: &mut [i16; FRAME], x: &[i16; 24 + L_FRAME], groups: Range<usize>) {
    let t = &TABLE;
    // SAFETY: 16 readable octets each.
    let (index, start) = unsafe { (t.split.each_ref().map(|i| vld1q_u8(i.as_ptr())), t.start.each_ref().map(|s| vld1q_s32(s.as_ptr()))) };
    // SAFETY: as above.
    let row = |t: &[i8; 16]| unsafe { vld1q_s8(t.as_ptr()) };
    let rows = |t: &[[i8; 16]; 2]| t.each_ref().map(row);
    let (upper, lower, last) = (t.upper.each_ref().map(rows), t.lower.each_ref().map(rows), rows(&t.last));
    let eight = |o: usize| vreinterpretq_u8_s16(veorq_s16(ld8(at(x, o)), vdupq_n_s16(128)));
    let split = |o: usize| vqtbl1q_u8(eight(o), index[0]);
    let mut w: [uint8x16_t; 4] = core::array::from_fn(|i| split(4 * (groups.start + i) + 1));
    for (g, out) in out.chunks_exact_mut(5).enumerate().take(groups.end).skip(groups.start) {
        let new = split(4 * g + 17);
        let s: [int32x4_t; 2] = core::array::from_fn(|i| {
            let u = smmla(smmla(start[i], w[1], upper[0][i]), w[3], upper[1][i]);
            let l = [w[0], w[2], new].into_iter().zip(lower).fold(vshlq_n_s32::<8>(u), |s, (w, t)| smmla(s, w, t[i]));
            smmla(l, vqtbx1q_u8(index[1], eight(4 * g + 20), index[1]), last[i])
        });
        // the sums of the upper octets of the samples, and of the lower ones
        let s = s.map(|s| vreinterpretq_s64_s32(s));
        let (h, l) = (vreinterpretq_s32_s64(vzip1q_s64(s[0], s[1])), vreinterpretq_s32_s64(vzip2q_s64(s[0], s[1])));
        out[0] = x[4 * g + 12];
        st4(at_mut(out, 1), vqshrn_n_s32::<6>(vsraq_n_s32::<8>(h, l)));
        w = [w[1], w[2], w[3], new];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::Simd;

    /// The caller does over what is not done: only this shows if that is always the case.
    #[test]
    fn quiet_frames_take_one_pass() {
        let Simd::Neon(k) = Simd::detect() else { return };
        if !k.i8mm() {
            return;
        }
        let mut a = [0; M + 1];
        (a[0], a[1]) = (4096, -2000);
        let exc = core::array::from_fn(|i| core::array::from_fn(|j| ((i * 64 + j) * 7919 % 401) as i16 - 200));
        let mut m = LowBand::INIT;
        for _ in 0..3 {
            let (mut o, mut out) = (LowOut::ZERO, [0; FRAME]);
            // SAFETY: the CPU has NEON and FEAT_I8MM.
            let done = unsafe { low_frame(&[a; 4], &exc, &[2; 4], &mut m, &mut o, &mut out, &mut 0) };
            assert_eq!(done, 4);
        }
    }
}
