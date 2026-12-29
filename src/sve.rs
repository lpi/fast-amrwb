//! SVE's dot product of 16-bit numbers: four products and their sum per 64-bit
//! lane in one instruction, where NEON multiplies half as many and then adds up.
//! Only the lower 128 bits are used, whatever the CPU's vector length: a NEON load
//! or operation clears the rest, and zeros add nothing.
//!
//! Stable Rust has neither the intrinsics nor a name for the registers in `asm!`,
//! hence the encoded instruction. The rest of the kernels is NEON.

use crate::neon::*;
use crate::simd::Sve;
use core::arch::aarch64::*;
use core::arch::asm;

/// `$code` with the numbers of the registers `$d`, `$n` and `$m` filled in: NAME.Lvn
/// is a constant for the register that the compiler writes as vn.
///
/// Not `pure`: such a block may run where its result is not needed, so also in front of
/// the look at whether the CPU has the instruction. The same goes for every block with one
/// that not all CPUs have.
macro_rules! encoded {
    ($code:literal, $($operand:tt)*) => {
        asm!(
            ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31",
            ".set .Lamrwb_v\\n, \\n",
            ".endr",
            concat!(".inst ", $code, " | .Lamrwb_{d:v} | .Lamrwb_{n:v} << 5 | .Lamrwb_{m:v} << 16"),
            $($operand)*
            options(nomem, nostack, preserves_flags)
        )
    };
}

impl Sve {
    /// s[i] += the sum of a[4i + j] * b[4i + j] over j = 0..4.
    #[inline(always)]
    pub(crate) fn sdot(self, mut s: int64x2_t, a: int16x8_t, b: int16x8_t) -> int64x2_t {
        // SAFETY: `sdot s.d, a.h, b.h`; an `Sve` exists only on a CPU with SVE
        // (simd.rs). Registers only.
        unsafe { encoded!("0x44c00000", d = inout(vreg) s, n = in(vreg) a, m = in(vreg) b,) }
        s
    }
    /// s[i] += the sum of a[4i + j] * b[4 * HALF + j] over j = 0..4.
    #[inline(always)]
    pub(crate) fn sdot_half<const HALF: usize>(self, mut s: int64x2_t, a: int16x8_t, b: int16x8_t) -> int64x2_t {
        // SAFETY: `sdot s.d, a.h, b.h[HALF]`, b in one of the lower 16 registers; as above.
        unsafe {
            if HALF == 0 {
                encoded!("0x44e00000", d = inout(vreg) s, n = in(vreg) a, m = in(vreg_low16) b,)
            } else {
                encoded!("0x44f00000", d = inout(vreg) s, n = in(vreg) a, m = in(vreg_low16) b,)
            }
        }
        s
    }
}
/// The octets of the samples j..j + 4 and j + 1..j + 5, for j = 0, 1, 3.
static PAIRS: [[u8; 16]; 3] = {
    let mut t = [[0; 16]; 3];
    let mut i = 0;
    while i < 48 {
        t[i / 16][i % 16] = (2 * ([0, 1, 3][i / 16] + i % 16 / 8 + i % 8 / 2) + i % 2) as u8;
        i += 1;
    }
    t
};
/// A FIR gives two outputs per dot product, from four taps: it wants its samples as
/// windows, those for one output and those for the next, one sample on, in a vector.
#[derive(Clone, Copy)]
pub(crate) struct Windows([uint8x16_t; 3]);
impl Windows {
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn new() -> Self {
        // SAFETY: 16 readable octets each.
        Self(core::array::from_fn(|i| unsafe { vld1q_u8(PAIRS[i].as_ptr()) }))
    }
    /// From the samples 5, 7, 9 and 11 on. `tbl` of one vector takes half the time of that
    /// of two, and wants no pair of registers next to each other.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn late(&self, a: int16x8_t, b: int16x8_t) -> [int16x8_t; 4] {
        let cut = |v, i: usize| vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(v), self.0[i]));
        [cut(vextq_s16::<5>(a, b), 0), cut(vextq_s16::<7>(a, b), 0), cut(b, 1), cut(b, 2)]
    }
}
/// The lower halves of the lanes: four sums known to fit, or wanted modulo 2^32.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn low32(a: int64x2_t, b: int64x2_t) -> int32x4_t {
    vuzp1q_s32(vreinterpretq_s32_s64(a), vreinterpretq_s32_s64(b))
}
/// x backwards.
#[inline]
#[target_feature(enable = "neon")]
fn reverse(v: int16x8_t) -> int16x8_t {
    let v = vrev64q_s16(v);
    vextq_s16::<4>(v, v)
}

/// Symmetric 31-tap FIR with the taps f[0..=15], the middle one even; 30 samples of
/// history in front of x. The two samples of a tap are added first, in 16 bits as in
/// `neon::band_pass`: for that one half of the taps meets x backwards.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(crate) fn band_pass(k: Sve, out: &mut [i16; 80], x: &[i16; 110], f: &[i16; 16]) {
    debug_assert!(f[15] % 2 == 0);
    let (f0, f8) = (ld8(at(f, 0)), vsetq_lane_s16::<7>(f[15] / 2, ld8(at(f, 8))));
    // y[i] = x[109 - i], two samples of nothing behind
    let mut y = [0i16; 112];
    for (i, y) in y[..104].chunks_exact_mut(8).enumerate() {
        st8(at_mut(y, 0), reverse(ld8(at(x, 102 - 8 * i))));
    }
    st8(at_mut(&mut y, 102), reverse(ld8(at(x, 0))));
    let half = vdupq_n_s32(0x4000);
    for (n, out) in out.chunks_exact_mut(8).enumerate() {
        let (x, y): (&[i16; 23], &[i16; 23]) = (at(x, 8 * n), at(&y, 72 - 8 * n));
        let one = |i: usize| {
            let s = k.sdot(vdupq_n_s64(0), vaddq_s16(ld8(at(x, i)), ld8(at(y, 7 - i))), f0);
            k.sdot(s, vaddq_s16(ld8(at(x, i + 8)), ld8(at(y, 15 - i))), f8)
        };
        let two = |i: usize| vpaddq_s64(one(i), one(i + 1));
        let (a, b) = (low32(two(0), two(2)), low32(two(4), two(6)));
        st8(at_mut(out, 0), vshrn_high_n_s32::<15>(vshrn_n_s32::<15>(vaddq_s32(a, half)), vaddq_s32(b, half)));
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::neon::*;
    use crate::simd::Simd;
    use core::arch::aarch64::*;

    /// The encodings, in every pair of lanes and with several registers in use.
    #[test]
    fn sdot_is_the_sum_of_four_products() {
        let Simd::Neon(k) = Simd::detect() else { return };
        let Some(k) = k.sve() else { return };
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if seed >> 28 == 0 {
                i16::MIN
            } else {
                (seed >> 16) as i16
            }
        };
        for _ in 0..10000 {
            let (a, b): ([[i16; 8]; 20], [[i16; 8]; 20]) =
                core::array::from_fn::<_, 2, _>(|_| core::array::from_fn(|_| core::array::from_fn(|_| next()))).into();
            // SAFETY: SVE implies NEON.
            let got = unsafe {
                let (va, vb) = (a.map(|a| ld8(&a)), b.map(|b| ld8(&b)));
                let mut s = [vdupq_n_s64(7); 3];
                for i in 0..20 {
                    s[0] = k.sdot(s[0], va[i], vb[i]);
                }
                for i in 0..20 {
                    s[1] = k.sdot_half::<0>(s[1], va[i], vb[i]);
                    s[2] = k.sdot_half::<1>(s[2], va[i], vb[i]);
                }
                s.map(|s| [vgetq_lane_s64::<0>(s), vgetq_lane_s64::<1>(s)])
            };
            let sum = |lane: usize, from: &dyn Fn(usize) -> usize| {
                7 + (0..20).map(|i| (0..4).map(|j| a[i][4 * lane + j] as i64 * b[i][from(lane) + j] as i64).sum::<i64>()).sum::<i64>()
            };
            let want = [[0, 1].map(|l| sum(l, &|l| 4 * l)), [0, 1].map(|l| sum(l, &|_| 0)), [0, 1].map(|l| sum(l, &|_| 4))];
            assert_eq!(want, got);
        }
    }
}
