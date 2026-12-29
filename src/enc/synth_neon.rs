//! NEON versions of the synthesis filters 1/A(z). A kernel that says `false` has
//! seen a signal too loud for its 32-bit sums and left it as it was.

use super::kernels::M;
use super::neon::{in_gpr, l1};
use crate::neon::*;
use core::arch::aarch64::*;
use core::arch::asm;

/// Sums are kept as sum + 2^31 and outputs y as y + 2^19, numbers without a sign:
/// two of them fit one register and none borrows from the other. What this adds to
/// the sums is a constant per filter.
const UP: i64 = 1 << 19;

/// The products of an output, their sizes added up, must stay below this. The doubled sums
/// of the scalar version saturate where one on the way reaches 2^30, and that may be half
/// of all sizes: the output fits 16 bits (`right`), so the whole sum is below 2^27, and
/// what goes up to P comes down again to there. P <= (sizes + 2^27) / 2 < 2^30.
const FITS: i64 = (1 << 31) - (1 << 27);

/// `v`, worked out before what follows: the compiler may not change the order of a
/// sum, where what is known last comes last.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn first(mut v: int32x4_t) -> int32x4_t {
    // SAFETY: an empty instruction sequence; hands `v` back as it is.
    unsafe { asm!("/* {0:v} */", inout(vreg) v, options(pure, nomem, nostack, preserves_flags)) }
    v
}

/// `x`, at an address that the compiler does not know: what is read from there comes from
/// memory, three numbers a cycle, and not one a cycle out of a vector it has loaded.
#[inline(always)]
fn from_memory<T>(x: &T) -> &T {
    let mut p: *const T = x;
    // SAFETY: an empty instruction sequence hands the address back as it is, and `x` is
    // borrowed for as long as the result.
    unsafe {
        asm!("/* {0} */", inout(reg) p, options(pure, nomem, nostack, preserves_flags));
        &*p
    }
}

/// 1/A(z) ready for `four_steps`.
struct Synth {
    /// Taps k + 1 ..= k + 4 for k from 6 on, two of these to a vector.
    t: [int16x8_t; 5],
    /// Taps k and k + 1 in one number, a[k] + a[k + 1] * 2^32.
    c: [i64; 9],
    /// Tap 1 for the upper sum alone.
    up1: i64,
    /// What UP adds to the sums in general registers.
    k: int64x2_t,
    /// The rounding and 2^31.
    half: int32x4_t,
    /// What the input is multiplied by, and the sizes of the taps.
    a0: int16x4_t,
    l1: i64,
}

/// The outputs so far.
struct Past {
    /// Those of the last four blocks, two to a vector (lanes 0 and 2), the oldest first.
    h: [int16x4_t; 8],
    /// Those of the last two blocks, plus UP, p the newer one.
    q: [i64; 4],
    p: [i64; 4],
    /// The largest and the smallest of their sums.
    most: uint32x4_t,
    least: uint32x4_t,
}

/// The input.
#[repr(C)]
struct Input<const N: usize> {
    x: [[i16; 16]; N],
    /// Read as the block after the last, and not used.
    none: [i16; 4],
}

/// One block of four outputs. Each output waits for the one before, a multiplication
/// and a shift; the rest has to fit around these twelve cycles. The compiler's order
/// takes 18 to 20 (Neoverse V3), this one 14 (V2): found by timing changes of it on V2
/// and V3 together, as an order made for one of them can be slow on the other.
/// What NEON has summed arrives last, as it waits for outputs of the block before. So
/// the products in general registers are summed on their own and join it in one go.
///
/// A sum for output i + 1 sits 32 bits above the one for output i, and one multiply
/// serves both: as numbers, sum[i] + sum[i + 1] * 2^32. What depends on outputs six
/// or more back is summed by NEON a block ahead of time: $v for this step, $n for the
/// next. $q takes the new outputs in place of those of the block before last.
macro_rules! step {
    ($v:literal $n:literal, $in:literal $out:literal, $q0:literal $q1:literal $q2:literal $q3:literal, $p0:literal $p1:literal $p2:literal $p3:literal,
     $h0:literal $h1:literal $h2:literal $h3:literal $h4:literal $h6:literal $h7:literal) => {
        concat!(
            "mul {t0}, {c4}, {", $p2, "}\n",
            "mul {t1}, {c5}, {", $q3, "}\n",
            "mul {t2}, {c6}, {", $q2, "}\n",
            "add {t2}, {t2}, {t1}\n",
            "mul {t3}, {c8}, {", $q2, "}\n",
            "mul {t4}, {c7}, {", $q3, "}\n",
            "mul {t5}, {c3}, {", $p1, "}\n",
            "mul {t1}, {c4}, {", $p0, "}\n",
            "add {t2}, {t2}, {t1}\n",
            "add {t3}, {t3}, {t4}\n",
            "mul {t1}, {c6}, {", $p0, "}\n",
            "add {t2}, {t2}, {t5}\n",
            "fmov {u}, {", $v, ":d}\n",
            "mov {v}, {", $v, ":v}.d[1]\n",
            "msub {u}, {c1}, {", $p3, "}, {u}\n",
            "add {t3}, {t3}, {t1}\n",
            "mul {t4}, {c5}, {", $p1, "}\n",
            "mul {t5}, {c3}, {", $p3, "}\n",
            "mul {t1}, {c2}, {", $p2, "}\n",
            "add {t2}, {t2}, {t1}\n",
            "sub {u}, {u}, {t2}\n",
            "add {t3}, {t3}, {t4}\n",
            "add {t3}, {t3}, {t5}\n",
            "lsr {", $q0, ":w}, {u:w}, #12\n",
            "msub {u}, {up}, {", $q0, "}, {u}\n",
            "lsr {", $q1, "}, {u}, #44\n",
            "add {t3}, {t3}, {t0}\n",
            "sub {v}, {v}, {t3}\n",
            "msub {v}, {c2}, {", $q0, "}, {v}\n",
            "msub {v}, {c1}, {", $q1, "}, {v}\n",
            "fmov {ru:d}, {u}\n",
            "lsr {", $q2, ":w}, {v:w}, #12\n",
            "ldr {in4:d}, [{x}, #", $in, "]\n",
            "ushr {", $h6, ":d}, {ru:d}, #12\n",
            "msub {v}, {up}, {", $q2, "}, {v}\n",
            "fmov {rv:d}, {v}\n",
            "ushr {", $h7, ":d}, {rv:d}, #12\n",
            "lsr {", $q3, "}, {v}, #44\n",
            "uzp1 {out:v}.4h, {", $h6, ":v}.4h, {", $h7, ":v}.4h\n",
            "mov {", $n, ":v}.16b, {half:v}.16b\n",
            "str {out:d}, [{y}, #", $out, "]\n",
            "zip1 {rv:v}.2d, {ru:v}.2d, {rv:v}.2d\n",
            "smlal {", $n, ":v}.4s, {in4:v}.4h, {a0:v}.4h\n",
            "umax {most:v}.4s, {most:v}.4s, {rv:v}.4s\n",
            "smlsl2 {", $n, ":v}.4s, {a5:v}.8h, {", $h0, ":v}.h[0]\n",
            "smlsl {", $n, ":v}.4s, {a5:v}.4h, {", $h0, ":v}.h[2]\n",
            "smlsl2 {", $n, ":v}.4s, {a4:v}.8h, {", $h1, ":v}.h[0]\n",
            "smlsl {", $n, ":v}.4s, {a4:v}.4h, {", $h1, ":v}.h[2]\n",
            "umin {least:v}.4s, {least:v}.4s, {rv:v}.4s\n",
            "smlsl2 {", $n, ":v}.4s, {a3:v}.8h, {", $h2, ":v}.h[0]\n",
            "smlsl {", $n, ":v}.4s, {a3:v}.4h, {", $h2, ":v}.h[2]\n",
            "smlsl2 {", $n, ":v}.4s, {a2:v}.8h, {", $h3, ":v}.h[0]\n",
            "smlsl {", $n, ":v}.4s, {a2:v}.4h, {", $h3, ":v}.h[2]\n",
            "smlsl2 {", $n, ":v}.4s, {a1:v}.8h, {", $h4, ":v}.h[0]\n",
            "smlsl {", $n, ":v}.4s, {a1:v}.4h, {", $h4, ":v}.h[2]\n",
            "add {", $n, ":v}.2d, {", $n, ":v}.2d, {k:v}.2d\n",
        )
    };
}

impl Synth {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new(a: &[i16; M + 1]) -> Self {
        let one = from_memory(a);
        let c = core::array::from_fn(|k| one[k] as i64 + ((one[k + 1] as i64) << 32));
        let (v, z) = (ld8(at(a, 9)), vdupq_n_s16(0));
        // a[k + 1..] and a[k + 2..], four each
        let two = |u, v| vcombine_s16(vget_low_s16(u), vget_low_s16(v));
        let t = [
            two(ld8(at(a, 7)), ld8(at(a, 8))),
            two(v, vextq_s16::<1>(v, z)),
            two(vextq_s16::<2>(v, z), vextq_s16::<3>(v, z)),
            two(vextq_s16::<4>(v, z), vextq_s16::<5>(v, z)),
            two(vextq_s16::<6>(v, z), vextq_s16::<7>(v, z)),
        ];
        // output i of a block has its taps up to 6 + i in general registers
        let [t1, t2, t3, t4, t5, t6, t7, t8, t9] = core::array::from_fn(|i| in_gpr(one[i + 1] as i64));
        let s6 = in_gpr(in_gpr(t1 + t2) + in_gpr(t3 + t4)) + in_gpr(t5 + t6);
        let (s7, s8) = (in_gpr(s6 + t7), in_gpr(in_gpr(s6 + t7) + t8));
        let two = |s: i64, t: i64| vcreate_s64((in_gpr(s + (t << 32)) as u64).wrapping_mul(UP as u64));
        let k = vcombine_s64(two(s6, s7), two(s8, s8 + t9));
        Synth { t, c, up1: (one[1] as i64) << 32, k, half: vdupq_n_s32(i32::MIN + 0x800), a0: vdup_n_s16(a[0] >> 1), l1: l1(&a[1..]) }
    }
    /// The outputs before the first; `None` if input or memory are too large for
    /// `four_steps`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn past(&self, mem: &[i16; M], input: i64) -> Option<Past> {
        let (u, v) = (ld8(at(mem, 0)), ld8(at(mem, 8)));
        let m = vmaxq_s16(vqabsq_s16(u), vqabsq_s16(v));
        if self.l1 * (vmaxvq_s16(m) as i64 + 1) + input >= FITS {
            return None;
        }
        let (lo, hi) = (vzip1q_s16(u, u), vzip2q_s16(u, u));
        let (lo2, hi2) = (vzip1q_s16(v, v), vzip2q_s16(v, v));
        let one = from_memory(mem);
        let h = [lo, hi, lo2, hi2].map(|v| [vget_low_s16(v), vget_high_s16(v)]);
        Some(Past {
            h: [h[0][0], h[0][1], h[1][0], h[1][1], h[2][0], h[2][1], h[3][0], h[3][1]],
            q: core::array::from_fn(|i| one[8 + i] as i64 + UP),
            p: core::array::from_fn(|i| one[12 + i] as i64 + UP),
            most: vdupq_n_u32(0),
            least: vdupq_n_u32(u32::MAX),
        })
    }
    /// The most that x adds to a sum. |-32768| counts as 32767 here.
    #[inline]
    #[target_feature(enable = "neon")]
    fn input<const N: usize>(&self, x: &[[i16; 16]; N]) -> i64 {
        let mut m = vdupq_n_s16(0);
        for x in x {
            m = vmaxq_s16(m, vmaxq_s16(vqabsq_s16(ld8(at(x, 0))), vqabsq_s16(ld8(at(x, 8)))));
        }
        vget_lane_s16::<0>(self.a0).unsigned_abs() as i64 * (vmaxvq_s16(m) as i64 + 1)
    }
    /// The sums of the first block, as far as `four_steps` wants them.
    #[inline]
    #[target_feature(enable = "neon")]
    fn ahead(&self, x: &[i16; 16], past: &Past) -> int64x2_t {
        let less = |s, i: usize| {
            let (h, t) = (past.h[i], self.t[4 - i]);
            first(vmlsl_lane_s16::<2>(first(vmlsl_lane_s16::<0>(s, vget_high_s16(t), h)), vget_low_s16(t), h))
        };
        let s = vmlal_s16(self.half, ld4(at(x, 0)), self.a0);
        // two chains instead of one: here is nothing else to do meanwhile
        let s = vaddq_s32(less(less(s, 0), 1), less(less(less(vdupq_n_s32(0), 2), 3), 4));
        vaddq_s64(vreinterpretq_s64_s32(s), self.k)
    }
    /// Sixteen outputs, for `s.x[i]`. `ahead` has what the first four want from
    /// `ahead`, then the same for the four after.
    #[inline]
    #[target_feature(enable = "neon")]
    fn four_steps<const N: usize>(&self, s: &Input<N>, i: usize, y: &mut [i16; 16], past: &mut Past, ahead: &mut int64x2_t) {
        assert!(i < N);
        let (c, a) = (&self.c, &self.t);
        let Past { h, q, p, most, least } = past;
        // SAFETY: writes the 32 octets of `y` and reads 32 of `s` from 8 behind
        // `s.x[i]` on, at most up to the end of `s.none`, which comes right behind x
        // (repr(C)). NEON is there.
        unsafe {
            asm!(
                step!("s" "s1", "8" "0", "q0" "q1" "q2" "q3", "p0" "p1" "p2" "p3", "h2" "h3" "h4" "h5" "h6" "h0" "h1"),
                step!("s1" "s", "16" "8", "p0" "p1" "p2" "p3", "q0" "q1" "q2" "q3", "h4" "h5" "h6" "h7" "h0" "h2" "h3"),
                step!("s" "s1", "24" "16", "q0" "q1" "q2" "q3", "p0" "p1" "p2" "p3", "h6" "h7" "h0" "h1" "h2" "h4" "h5"),
                step!("s1" "s", "32" "24", "p0" "p1" "p2" "p3", "q0" "q1" "q2" "q3", "h0" "h1" "h2" "h3" "h4" "h6" "h7"),
                x = in(reg) (s as *const Input<N>).cast::<[i16; 16]>().add(i), y = in(reg) y.as_mut_ptr(),
                c1 = in(reg) c[1], c2 = in(reg) c[2], c3 = in(reg) c[3], c4 = in(reg) c[4],
                c5 = in(reg) c[5], c6 = in(reg) c[6], c7 = in(reg) c[7], c8 = in(reg) c[8], up = in(reg) self.up1,
                q0 = inout(reg) q[0], q1 = inout(reg) q[1], q2 = inout(reg) q[2], q3 = inout(reg) q[3],
                p0 = inout(reg) p[0], p1 = inout(reg) p[1], p2 = inout(reg) p[2], p3 = inout(reg) p[3],
                u = out(reg) _, v = out(reg) _, t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _, t4 = out(reg) _, t5 = out(reg) _,
                s = inout(vreg) *ahead, s1 = out(vreg) _, k = in(vreg) self.k,
                a0 = in(vreg) self.a0, a1 = in(vreg) a[0], a2 = in(vreg) a[1], a3 = in(vreg) a[2], a4 = in(vreg) a[3], a5 = in(vreg) a[4],
                half = in(vreg) self.half, most = inout(vreg) *most, least = inout(vreg) *least,
                ru = out(vreg) _, rv = out(vreg) _, out = out(vreg) _, in4 = out(vreg) _,
                h0 = inout(vreg_low16) h[0], h1 = inout(vreg_low16) h[1], h2 = inout(vreg_low16) h[2], h3 = inout(vreg_low16) h[3],
                h4 = inout(vreg_low16) h[4], h5 = inout(vreg_low16) h[5], h6 = inout(vreg_low16) h[6], h7 = inout(vreg_low16) h[7],
                options(nostack, preserves_flags)
            )
        }
    }
    /// Whether all outputs were small enough to be right. One before which all were
    /// small is right, and shows here if it does not fit 16 bits.
    #[inline]
    #[target_feature(enable = "neon")]
    fn right(&self, past: &Past, input: i64) -> bool {
        let y = |s: u32| (s >> 12) as i64 - UP;
        let m = y(vmaxvq_u32(past.most)).max(-y(vminvq_u32(past.least)));
        m < 32767 && self.l1 * (m + 1) + input < FITS
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn syn_filt(a: &[i16; M + 1], x: &mut [i16], mem: &[i16; M]) -> bool {
    match x.len() {
        32 => synth::<2>(a, at_mut16(x), mem),
        64 => synth::<4>(a, at_mut16(x), mem),
        80 => synth::<5>(a, at_mut16(x), mem),
        _ => false,
    }
}
fn at_mut16<const N: usize>(x: &mut [i16]) -> &mut [[i16; 16]; N] {
    x.as_chunks_mut().0.first_chunk_mut().unwrap()
}
#[inline]
#[target_feature(enable = "neon")]
fn synth<const N: usize>(a: &[i16; M + 1], x: &mut [[i16; 16]; N], mem: &[i16; M]) -> bool {
    let f = Synth::new(a);
    let input = f.input(x);
    let Some(mut past) = f.past(mem, input) else { return false };
    // by the block: `x: *x` is copied twice
    let mut s = Input { x: [[0; 16]; N], none: [0; 4] };
    for (s, x) in s.x.iter_mut().zip(&*x) {
        st8(at_mut(s, 0), ld8(at(x, 0)));
        st8(at_mut(s, 8), ld8(at(x, 8)));
    }
    let mut ahead = f.ahead(&x[0], &past);
    for (i, y) in x.iter_mut().enumerate() {
        f.four_steps(&s, i, y, &mut past, &mut ahead);
    }
    let right = f.right(&past, input);
    if !right {
        *x = s.x;
    }
    right
}
