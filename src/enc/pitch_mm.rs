//! Kernels of the pitch search with the 8-bit matrix products of FEAT_I8MM, for
//! CPUs that have them (`Neon::i8mm`); each has a plain NEON version.
//!
//! One `smmla` adds up 32 products of 8 bits, and the CPU does four of them per
//! cycle against two `smlal` with four products of 16 bits. A 16-bit product takes
//! four of 8 bits, so this is up to four times as much per cycle.

use super::filter::HpWsp;
use super::kernels::{Block, Response, OL_LAGS, OL_MAX};
use super::mm::{smmla, usmmla};
use super::neon::{ld4_s32, st4_s32, QUIET};
use super::ops::norm32;
use crate::dec::kernels::L_SUBFR;
use crate::neon::*;
use crate::tables::{HP_WSP_A, HP_WSP_B};
use core::arch::aarch64::*;
use core::mem::MaybeUninit;

#[inline]
#[target_feature(enable = "neon")]
fn st16(x: &mut [i8], o: usize, v: int8x16_t) {
    let x: &mut [i8; 16] = x[o..o + 16].first_chunk_mut().unwrap();
    // SAFETY: `x` points to 16 writable octets.
    unsafe { vst1q_s8(x.as_mut_ptr(), v) }
}

/// Samples up to this have an upper octet once it is rounded: g = 256 * hi + lo,
/// both of them signed.
pub(super) const SPLIT_MAX: u16 = 32639;
/// Samples in octets, both signed.
pub(super) struct Octets<const N: usize> {
    pub(super) hi: [i8; N],
    pub(super) lo: [i8; N],
}
impl<const N: usize> Octets<N> {
    /// The sixteen samples u, v at o.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn put(&mut self, o: usize, u: int16x8_t, v: int16x8_t) {
        put16(&mut self.hi, &mut self.lo, o, u, v);
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn put16(hi: &mut [i8], lo: &mut [i8], o: usize, u: int16x8_t, v: int16x8_t) {
    st16(hi, o, vrshrn_high_n_s16::<8>(vrshrn_n_s16::<8>(u), v));
    st16(lo, o, vuzp1q_s8(vreinterpretq_s8_s16(u), vreinterpretq_s8_s16(v)));
}
type Halves = ([int8x16_t; 4], [uint8x16_t; 4]);
/// The other factor in octets, the lower ones unsigned.
#[inline]
#[target_feature(enable = "neon")]
fn halves_of(c: [int16x8_t; 8]) -> Halves {
    let (mut ch, mut cl) = ([vdupq_n_s8(0); 4], [vdupq_n_u8(0); 4]);
    for m in 0..4 {
        let (u, v) = (vreinterpretq_s8_s16(c[2 * m]), vreinterpretq_s8_s16(c[2 * m + 1]));
        ch[m] = vuzp2q_s8(u, v);
        cl[m] = vreinterpretq_u8_s8(vuzp1q_s8(u, v));
    }
    (ch, cl)
}

/// For `tbl`: 32-bit lanes shifted up by 8 bits. All vector pipes of the Neoverse V2 can do
/// that, but only two of them a shift.
#[inline]
#[target_feature(enable = "neon")]
fn up() -> uint8x16_t {
    static UP: [u8; 16] = [255, 0, 1, 2, 255, 4, 5, 6, 255, 8, 9, 10, 255, 12, 13, 14];
    // SAFETY: 16 readable octets.
    unsafe { vld1q_u8(UP.as_ptr()) }
}
/// The other factor: two rows of eight octets, the samples from 8 m on and
/// those from 8 m - 1 on, for m in 0..8; upper octets, and lower ones, unsigned.
struct Pairs {
    hi: [int8x16_t; 8],
    lo: [uint8x16_t; 8],
}
#[inline]
#[target_feature(enable = "neon")]
fn pairs(c: &Block) -> Pairs {
    pairs_of([0, 8, 16, 24, 32, 40, 48, 56].map(|i| ld8(at(c, i))))
}
#[inline]
#[target_feature(enable = "neon")]
fn pairs_of(c: [int16x8_t; 8]) -> Pairs {
    #[inline]
    #[target_feature(enable = "neon")]
    fn rows(c: [int8x16_t; 4]) -> [int8x16_t; 8] {
        let mut r = [vdupq_n_s8(0); 8];
        let mut before = r[0];
        for m in 0..4 {
            let (u, v) = (vreinterpretq_s64_s8(c[m]), vreinterpretq_s64_s8(vextq_s8::<15>(before, c[m])));
            r[2 * m] = vreinterpretq_s8_s64(vzip1q_s64(u, v));
            r[2 * m + 1] = vreinterpretq_s8_s64(vzip2q_s64(u, v));
            before = c[m];
        }
        r
    }
    let (h, l) = halves_of(c);
    Pairs { hi: rows(h), lo: rows(l.map(|l| vreinterpretq_s8_u8(l))).map(|l| vreinterpretq_u8_s8(l)) }
}

/// r[j] = the sum of c[i] * g[i + j] over i < 64 - j, modulo 2^32. `g` is zero from 64 on.
///
/// The octets of g from j + 8 m on, sixteen, and those of c from 8 m and from 8 m - 1 on make
/// one matrix product, which adds to r[j], r[j + 8], r[j + 1] and r[j + 9]: four sums in a
/// register, and none of them in parts. c[-1] = 0, and c[63] meets nothing but r[0].
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub(super) fn triangle(c: &Block, g: &Octets<80>) -> [Two; 8] {
    let s = triangle_of(&pairs(c), (&g.hi, &g.lo));
    core::array::from_fn(|i| {
        let ([a, b, c, d], odd) = (s[i / 2], i % 2 == 1);
        if odd {
            (vuzp2q_s32(a, b), vuzp2q_s32(c, d))
        } else {
            (vuzp1q_s32(a, b), vuzp1q_s32(c, d))
        }
    })
}
/// Sixteen sums as they come: those of j, j + 8, j + 1 and j + 9 for j = 0, 2, 4 and 6 from 16 k on.
type Sums = [int32x4_t; 4];
/// The assembly of `triangle_of`, all of it in the registers it names: the compiler has none
/// left for what is around the products and puts it on the stack. The sums of j = 2 p + 16 k
/// are in p of the letter k, a to d, and go with c from 8 m and g from 2 p + 8 n on, n = 2 k + m.
macro_rules! rows {
    // one of the four passes: the four loads of a row, then their products
    ($op:literal $g:literal) => {
        concat!(
            rows!(load $g "0"), rows!(four $op "a" "0"),
            rows!(load $g "8"), rows!(four $op "a" "1"),
            rows!(load $g "16"), rows!(four $op "a" "2"), rows!(four $op "b" "0"),
            rows!(load $g "24"), rows!(four $op "a" "3"), rows!(four $op "b" "1"),
            rows!(load $g "32"), rows!(four $op "a" "4"), rows!(four $op "b" "2"), rows!(four $op "c" "0"),
            rows!(load $g "40"), rows!(four $op "a" "5"), rows!(four $op "b" "3"), rows!(four $op "c" "1"),
            rows!(load $g "48"), rows!(four $op "a" "6"), rows!(four $op "b" "4"), rows!(four $op "c" "2"), rows!(four $op "d" "0"),
            rows!(load $g "56"), rows!(four $op "a" "7"), rows!(four $op "b" "5"), rows!(four $op "c" "3"), rows!(four $op "d" "1"),
        )
    };
    (load $g:literal $o:literal) => {
        concat!(
            "ldur {g0:q}, [{", $g, "}, #", $o, "]\n", "ldur {g1:q}, [{", $g, "}, #", $o, " + 2]\n",
            "ldur {g2:q}, [{", $g, "}, #", $o, " + 4]\n", "ldur {g3:q}, [{", $g, "}, #", $o, " + 6]\n",
        )
    };
    (four $op:literal $t:literal $m:literal) => {
        concat!(
            $op, " {", $t, "0:v}.4s, {x", $m, ":v}.16b, {g0:v}.16b\n", $op, " {", $t, "1:v}.4s, {x", $m, ":v}.16b, {g1:v}.16b\n",
            $op, " {", $t, "2:v}.4s, {x", $m, ":v}.16b, {g2:v}.16b\n", $op, " {", $t, "3:v}.4s, {x", $m, ":v}.16b, {g3:v}.16b\n",
        )
    };
    (zero $t:literal) => {
        concat!("movi {", $t, "0:v}.2d, #0\n", "movi {", $t, "1:v}.2d, #0\n", "movi {", $t, "2:v}.2d, #0\n", "movi {", $t, "3:v}.2d, #0\n")
    };
    // 8 bits up
    (up $t:literal) => {
        concat!(
            "tbl {", $t, "0:v}.16b, {{{", $t, "0:v}.16b}}, {up:v}.16b\n", "tbl {", $t, "1:v}.16b, {{{", $t, "1:v}.16b}}, {up:v}.16b\n",
            "tbl {", $t, "2:v}.16b, {{{", $t, "2:v}.16b}}, {up:v}.16b\n", "tbl {", $t, "3:v}.16b, {{{", $t, "3:v}.16b}}, {up:v}.16b\n",
        )
    };
}
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn triangle_of(c: &Pairs, g: (&[i8; 80], &[i8; 80])) -> [Sums; 4] {
    // the last load: p = 3 of row 7
    const { assert!(6 + 56 + 16 <= 80) };
    let h = &c.hi;
    let [mut a, mut b, mut third, mut d] = [[vdupq_n_s32(0); 4]; 4];
    // SAFETY: FEAT_I8MM is enabled. Reads 16 octets at a time of the two arrays of `g`, inside of
    // them as asserted above, and the eight vectors of `c.lo`.
    unsafe {
        core::arch::asm!(
            rows!(zero "a"), rows!(zero "b"), rows!(zero "c"), rows!(zero "d"),
            rows!("smmla" "hi"),
            rows!(up "a"), rows!(up "b"), rows!(up "c"), rows!(up "d"),
            rows!("smmla" "lo"),
            "ldp {x0:q}, {x1:q}, [{l}]", "ldp {x2:q}, {x3:q}, [{l}, #32]", "ldp {x4:q}, {x5:q}, [{l}, #64]", "ldp {x6:q}, {x7:q}, [{l}, #96]",
            rows!("usmmla" "hi"),
            rows!(up "a"), rows!(up "b"), rows!(up "c"), rows!(up "d"),
            rows!("usmmla" "lo"),
            hi = in(reg) g.0.as_ptr(), lo = in(reg) g.1.as_ptr(), l = in(reg) c.lo.as_ptr(), up = in(vreg) up(),
            x0 = inout(vreg) h[0] => _, x1 = inout(vreg) h[1] => _, x2 = inout(vreg) h[2] => _, x3 = inout(vreg) h[3] => _,
            x4 = inout(vreg) h[4] => _, x5 = inout(vreg) h[5] => _, x6 = inout(vreg) h[6] => _, x7 = inout(vreg) h[7] => _,
            a0 = out(vreg) a[0], a1 = out(vreg) a[1], a2 = out(vreg) a[2], a3 = out(vreg) a[3],
            b0 = out(vreg) b[0], b1 = out(vreg) b[1], b2 = out(vreg) b[2], b3 = out(vreg) b[3],
            c0 = out(vreg) third[0], c1 = out(vreg) third[1], c2 = out(vreg) third[2], c3 = out(vreg) third[3],
            d0 = out(vreg) d[0], d1 = out(vreg) d[1], d2 = out(vreg) d[2], d3 = out(vreg) d[3],
            g0 = out(vreg) _, g1 = out(vreg) _, g2 = out(vreg) _, g3 = out(vreg) _,
            options(nostack, preserves_flags, readonly)
        );
    }
    [a, b, third, d]
}

pub(super) type Two = (int32x4_t, int32x4_t);
/// `HpWsp::run_quiet` for 64 samples in steps that can be woven into something else: it
/// waits for its own last output nearly all the time, and `lags!` keeps only the
/// vector pipes busy.
struct Hp {
    /// The input's part for the output n + 3, over 2^14; each step puts half its output in the
    /// place of the one it takes, unrounded.
    f: [i32; 64],
    /// What the next three outputs have so far, the third with the rounding of its own; `next`
    /// is the input's part of that.
    s: [i64; 3],
    next: i64,
}
impl Hp {
    const NEW: Self = Self { f: [0; 64], s: [0; 3], next: 0 };
    const LIM: i32 = HpWsp::LIM << 14;
    const ROUND: i64 = 4096;
    /// `false` if the filter is not quiet: the steps mean nothing then. The inputs are at
    /// most 4095.
    #[inline]
    #[target_feature(enable = "neon")]
    fn start(&mut self, hp: &HpWsp, x: &Block) -> bool {
        if !hp.is_quiet() {
            return false;
        }
        let (a, b) = (HP_WSP_A.map(i64::from), HP_WSP_B);
        debug_assert!(b[0] == -b[3] && b[1] == -b[2]);
        for (o, f) in (0..56).step_by(8).zip(self.f.chunks_exact_mut(8)) {
            let v = |i: usize| ld8(at(x, o + i));
            let (d0, d1) = (vsubq_s16(v(3), v(0)), vsubq_s16(v(2), v(1)));
            let (lo, hi) = f.split_first_chunk_mut().unwrap();
            st4_s32(lo, vmlal_n_s16(vmull_n_s16(vget_low_s16(d0), b[0]), vget_low_s16(d1), b[1]));
            st4_s32(hi.first_chunk_mut().unwrap(), vmlal_high_n_s16(vmull_high_n_s16(d0, b[0]), d1, b[1]));
        }
        let own = |x: [i16; 4]| x.iter().zip(&b).map(|(&x, &b)| x as i32 * b as i32).sum::<i32>();
        for n in 56..61 {
            self.f[n] = own([x[n + 3], x[n + 2], x[n + 1], x[n]]);
        }
        let own = |x: [i16; 4]| (own(x) as i64) << 14;
        let ([p1, p2, p3], [y1, y2, y3]) = (hp.x, hp.y.map(i64::from));
        self.s = [
            own([x[0], p1, p2, p3]) + Self::ROUND + ((y1 * a[1] + y2 * a[2] + y3 * a[3]) >> 1),
            own([x[1], x[0], p1, p2]) + Self::ROUND + ((y1 * a[2] + y2 * a[3]) >> 1),
            Self::ROUND + ((y1 * a[3]) >> 1),
        ];
        self.next = own([x[2], x[1], x[0], p1]);
        true
    }
    /// The outputs, and the state after them. `false`, with nothing changed but `out`, if
    /// one is above `LIM`: that one still fits in 32 bits, and what follows is not used.
    #[inline]
    #[target_feature(enable = "neon")]
    fn finish(&self, hp: &mut HpWsp, x: &Block, out: &mut Block) -> bool {
        let mut most = vdupq_n_s32(0);
        for (y, out) in self.f.chunks_exact(8).zip(out.chunks_exact_mut(8)) {
            let (a, b) = (ld4_s32(y.first_chunk().unwrap()), ld4_s32(y.last_chunk().unwrap()));
            most = vmaxq_s32(most, vmaxq_s32(vqabsq_s32(a), vqabsq_s32(b)));
            st8(at_mut(out, 0), vrshrn_high_n_s32::<13>(vrshrn_n_s32::<13>(a), b));
        }
        if vmaxvq_s32(most) > Self::LIM {
            return false;
        }
        hp.y = [self.f[63], self.f[62], self.f[61]].map(|y| y << 1);
        hp.x = [x[63], x[62], x[61]];
        true
    }
}
/// The assembly of `open_lags`: the sums of j = p + 16 k for one p of 0, 2, 4 and 6 and k from 0
/// to 5. They go with c from 8 m and g from p + 8 n on, n = 2 k + m up to 17. With both octets of
/// c at hand each load of g serves two products, as it is the loads across 16 octets that the
/// Neoverse V2 is short of; for that each sum has two parts, s 256 times as much as t.
/// In between, 16 steps of `Hp`, which waits for its own last output nearly all the time.
macro_rules! lags {
    (half $g:literal) => {
        concat!(
            lags!(row $g "0" "0" "0"), lags!(row $g "8" "0" "1"), lags!(row $g "16" "0" "2" "1" "0"),
            lags!(row $g "24" "0" "3" "1" "1"), lags!(then),
            lags!(row $g "32" "0" "4" "1" "2" "2" "0"), lags!(row $g "40" "0" "5" "1" "3" "2" "1"), lags!(then),
            lags!(row $g "48" "0" "6" "1" "4" "2" "2" "3" "0"), lags!(row $g "56" "0" "7" "1" "5" "2" "3" "3" "1"), lags!(then),
            lags!(row $g "64" "1" "6" "2" "4" "3" "2" "4" "0"), lags!(then),
            lags!(row $g "72" "1" "7" "2" "5" "3" "3" "4" "1"), lags!(row $g "80" "2" "6" "3" "4" "4" "2" "5" "0"), lags!(then),
            lags!(row $g "88" "2" "7" "3" "5" "4" "3" "5" "1"), lags!(then),
            lags!(row $g "96" "3" "6" "4" "4" "5" "2"), lags!(row $g "104" "3" "7" "4" "5" "5" "3"), lags!(then),
            lags!(row $g "112" "4" "6" "5" "4"), lags!(row $g "120" "4" "7" "5" "5"), lags!(row $g "128" "5" "6"), lags!(row $g "136" "5" "7"), lags!(then),
        )
    };
    // the load of g, and its products with both octets of c
    (row $g:literal $o:literal $($k:literal $m:literal)*) => {
        concat!(
            "ldur {g:q}, [{", $g, "}, #", $o, "]\n",
            $("smmla {s", $k, ":v}.4s, {h", $m, ":v}.16b, {g:v}.16b\n", "usmmla {t", $k, ":v}.4s, {l", $m, ":v}.16b, {g:v}.16b\n",)*
        )
    };
    // y = s1 >> 13; s1 = s2 + k1 y; s2 = f + s3 + k2 y; s3 = k3 y + 2^12; the next f. The two
    // sums and the product in this order: 3 cycles per step, 4 in any other. Beside that,
    // y into the place of f.
    (then) => {
        concat!(
            "lsr {y}, {y1}, #13\n", "smaddl {y1}, {y:w}, {k1:w}, {y2}\n", "add {y2}, {f}, {y3}\n",
            "ldrsw {f}, [{at}]\n", "str {y:w}, [{at}], #4\n",
            "smaddl {y3}, {y:w}, {k3:w}, {round}\n", "smaddl {y2}, {y:w}, {k2:w}, {y2}\n",
            "lsl {f}, {f}, #14\n",
        )
    };
    ($what:ident $s:literal) => {
        concat!(lags!($what $s "0"), lags!($what $s "1"), lags!($what $s "2"), lags!($what $s "3"), lags!($what $s "4"), lags!($what $s "5"))
    };
    (zero $s:literal $k:literal) => { concat!("movi {", $s, $k, ":v}.2d, #0\n") };
    // s = 256 s + t
    (up $s:literal $k:literal) => {
        concat!("tbl {", $s, $k, ":v}.16b, {{{", $s, $k, ":v}.16b}}, {up:v}.16b\n", "add {", $s, $k, ":v}.4s, {", $s, $k, ":v}.4s, {t", $k, ":v}.4s\n")
    };
}
const OL_SIZE: usize = 176;
/// Twice the sums over all 64 i in r[j], or added to it for `MORE`.
///
/// As in `triangle`, a matrix product adds to the lags j, j + 8, j + 1 and j + 9. But here c[63]
/// is missing for the odd ones, where c is taken from 8 m - 1 on. With all 64 steps of `Hp`.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn open_lags<const MORE: bool>(w: &[i16; OL_MAX + 64], c: &Pairs, g: &Octets<OL_SIZE>, r: &mut [i32; OL_LAGS], hp: &mut Hp) {
    // the last loads: p = 6, n = 17, and those for the lag 97
    const { assert!(6 + 136 + 16 <= OL_SIZE && 96 + 56 + 16 <= OL_SIZE) };
    let (h, l, a) = (&c.hi, &c.lo, HP_WSP_A.map(i32::from));
    let ([y1, y2, y3], next) = (hp.s, hp.next);
    let mut s = MaybeUninit::<[[int32x4_t; 6]; 4]>::uninit();
    // SAFETY: FEAT_I8MM is enabled. Reads 16 octets at a time of the two arrays of `g`, inside of
    // them as asserted above; writes the six vectors of `s` for p = 0, 2, 4 and 6 in turn. The
    // steps, 64 in all: read and write f[n].
    let s = unsafe {
        core::arch::asm!(
            "2:",
            lags!(zero "s"), lags!(zero "t"),
            lags!(half "hi"),
            lags!(up "s"), lags!(zero "t"),
            lags!(half "lo"),
            lags!(up "s"),
            "stp {s0:q}, {s1:q}, [{to}], #32", "stp {s2:q}, {s3:q}, [{to}], #32", "stp {s4:q}, {s5:q}, [{to}], #32",
            "add {hi}, {hi}, #2", "add {lo}, {lo}, #2", "sub {n:w}, {n:w}, #1", "cbnz {n:w}, 2b",
            hi = inout(reg) g.hi.as_ptr() => _, lo = inout(reg) g.lo.as_ptr() => _, to = inout(reg) s.as_mut_ptr() => _, n = inout(reg) 4 => _,
            up = in(vreg) up(), g = out(vreg) _,
            h0 = in(vreg) h[0], h1 = in(vreg) h[1], h2 = in(vreg) h[2], h3 = in(vreg) h[3],
            h4 = in(vreg) h[4], h5 = in(vreg) h[5], h6 = in(vreg) h[6], h7 = in(vreg) h[7],
            l0 = in(vreg) l[0], l1 = in(vreg) l[1], l2 = in(vreg) l[2], l3 = in(vreg) l[3],
            l4 = in(vreg) l[4], l5 = in(vreg) l[5], l6 = in(vreg) l[6], l7 = in(vreg) l[7],
            s0 = out(vreg) _, s1 = out(vreg) _, s2 = out(vreg) _, s3 = out(vreg) _, s4 = out(vreg) _, s5 = out(vreg) _,
            t0 = out(vreg) _, t1 = out(vreg) _, t2 = out(vreg) _, t3 = out(vreg) _, t4 = out(vreg) _, t5 = out(vreg) _,
            at = inout(reg) hp.f.as_mut_ptr() => _, y = out(reg) _, round = in(reg) Hp::ROUND,
            y1 = inout(reg) y1 => _, y2 = inout(reg) y2 => _, y3 = inout(reg) y3 => _, f = inout(reg) next => _,
            k1 = in(reg) a[1], k2 = in(reg) a[2], k3 = in(reg) a[3],
            options(nostack, preserves_flags)
        );
        s.assume_init_ref()
    };
    // c[63] for the odd lags
    let end = vreinterpret_s16_s32(vshl_n_s32::<16>(vdup_n_s32(w[OL_MAX + 63] as i32)));
    let twice = |v, j: usize| {
        let v = vmlal_s16(v, ld4(at(w, j + 63)), end);
        vaddq_s32(v, v)
    };
    let mut put = |j: usize, v| {
        let v = twice(v, j);
        let r: &mut [i32; 4] = r[j..].first_chunk_mut().unwrap();
        st4_s32(r, if MORE { vqaddq_s32(ld4_s32(r), v) } else { v });
    };
    for k in 0..6 {
        for p in [0, 2] {
            put(16 * k + 2 * p, vuzp1q_s32(s[p][k], s[p + 1][k]));
            put(16 * k + 2 * p + 8, vuzp2q_s32(s[p][k], s[p + 1][k]));
        }
    }
    // the lags 19 and 18
    let mut v = vdupq_n_s32(0);
    for g in [&g.hi, &g.lo] {
        let mut t = vdupq_n_s32(0);
        for m in 0..8 {
            let g: &[i8; 16] = g[96 + 8 * m..].first_chunk().unwrap();
            // SAFETY: 16 readable octets; FEAT_I8MM is enabled.
            unsafe {
                let g = vld1q_s8(g.as_ptr());
                (v, t) = (smmla(v, h[m], g), usmmla(t, l[m], g));
            }
        }
        v = vaddq_s32(vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(v), up())), t);
    }
    let v = twice(vuzp1q_s32(v, v), 96);
    let v = [vgetq_lane_s32::<0>(v), vgetq_lane_s32::<1>(v)];
    for (r, v) in r[96..].iter_mut().zip(v) {
        *r = if MORE { r.saturating_add(v) } else { v };
    }
}

/// `Kernels::ol_quiet`: r[j] = 2 * the sum of w[115 + i] * w[i + j], as in `triangle`,
/// but over all 64 i for each of the 98 lags. Twice a sum of 64 fits in 32 bits; with the
/// second 64 it may saturate. In between, the high pass of the same 64 samples.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub(super) fn ol_quiet_mm(w: &[i16], r: &mut [i32; OL_LAGS], hp: &mut HpWsp, out: &mut [i16]) {
    let mut steps = Hp::NEW;
    open_block::<false>(w, r, &mut steps, hp, at_mut(out, 0));
    if w.len() >= OL_MAX + 128 {
        open_block::<true>(&w[64..], r, &mut steps, hp, at_mut(out, 64));
    }
}
/// The first 64 samples of `ol_quiet_mm`.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn open_block<const MORE: bool>(w: &[i16], r: &mut [i32; OL_LAGS], steps: &mut Hp, hp: &mut HpWsp, out: &mut Block) {
    let w: &[i16; OL_MAX + 64] = w.first_chunk().unwrap();
    let x: &Block = at(w, OL_MAX);
    let quiet = steps.start(hp, x);
    let mut g = Octets { hi: [0; OL_SIZE], lo: [0; OL_SIZE] };
    for i in (0..OL_SIZE).step_by(16) {
        g.put(i, ld8(at(w, i)), ld8(at(w, i + 8)));
    }
    open_lags::<MORE>(w, &pairs(x), &g, r, steps);
    if !(quiet && steps.finish(hp, x, out)) {
        hp.run_any(x, out);
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn reversed(v: int16x8_t) -> int16x8_t {
    static BACK: [u8; 16] = [14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1];
    // SAFETY: 16 readable octets.
    vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(v), unsafe { vld1q_u8(BACK.as_ptr()) }))
}
/// Sums number j + 7 to j of the sixteen in the order of `Sums`, j = 8 `k`.
#[inline]
#[target_feature(enable = "neon")]
fn back(v: uint8x16x2_t, k: usize) -> int16x8_t {
    static BACK: [[u8; 16]; 2] =
        [[28, 29, 24, 25, 20, 21, 16, 17, 12, 13, 8, 9, 4, 5, 0, 1], [30, 31, 26, 27, 22, 23, 18, 19, 14, 15, 10, 11, 6, 7, 2, 3]];
    // SAFETY: 16 readable octets.
    vreinterpretq_s16_u8(vqtbl2q_u8(v, unsafe { vld1q_u8(BACK[k].as_ptr()) }))
}
/// `Kernels::response`
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn response(r: &mut Response) {
    let (mut l1, mut most) = (vdupq_n_u32(0), vdupq_n_u16(0));
    for i in (0..L_SUBFR).step_by(16) {
        let (u, v) = (reversed(ld8(at(&r.h, 56 - i))), reversed(ld8(at(&r.h, 48 - i))));
        l1 = vpadalq_u16(vpadalq_u16(l1, abs(u)), abs(v));
        most = vmaxq_u16(most, vmaxq_u16(abs(u), abs(v)));
        put16(&mut r.hi, &mut r.lo, i, u, v);
    }
    r.sum = if vmaxvq_u16(most) <= SPLIT_MAX { vaddvq_u32(l1) as i64 } else { i64::MAX };
}
#[inline]
#[target_feature(enable = "neon")]
fn abs(v: int16x8_t) -> uint16x8_t {
    vreinterpretq_u16_s16(vabsq_s16(v))
}
/// The sums of `triangle` over x, with h backwards. `None` if one may reach `QUIET` - 2^14, or
/// there are no octets.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn with_response(x: [int16x8_t; 8], h: &Response) -> Option<[Sums; 4]> {
    let most = vmaxvq_u16(x.iter().fold(vdupq_n_u16(0), |m, &x| vmaxq_u16(m, abs(x))));
    (h.sum.saturating_mul(most.max(1) as i64) < QUIET - (1 << 14)).then(|| triangle_of(&pairs_of(x), (&h.hi, &h.lo)))
}

/// `Kernels::convolve_exc`: y[n] is the sum number 63 - n.
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub(super) fn convolve_mm(x: &Block, h: &Response, y: &mut Block) -> bool {
    let Some(r) = with_response([0, 8, 16, 24, 32, 40, 48, 56].map(|i| ld8(at(x, i))), h) else { return false };
    for (y, r) in y.chunks_exact_mut(16).rev().zip(&r) {
        // (r + 2^14) >> 15, below 2^15 by the limit of `with_response`
        let n = |a, b| vreinterpretq_u8_s16(vraddhn_high_s32(vraddhn_s32(a, a), b, b));
        let n = uint8x16x2_t(n(r[0], r[1]), n(r[2], r[3]));
        st8(at_mut(y, 8), back(n, 0));
        st8(at_mut(y, 0), back(n, 1));
    }
    true
}

/// `Codebook::cor_h_x`
#[inline]
#[target_feature(enable = "neon,i8mm")]
pub(super) fn cor_h_x_mm(h: &Response, x: &Block, dn: &mut Block) -> bool {
    // the sum of h[i] x[i + j] is that of the two backwards
    let x = [56, 48, 40, 32, 24, 16, 8, 0].map(|i| reversed(ld8(at(x, i))));
    let Some(y) = with_response(x, h) else { return false };
    let y = y.map(|y| y.map(|y| vsliq_n_s32::<1>(vdupq_n_s32(1), y)));
    // the choice of the pulses waits for this: in pairs. Lanes 0, 1 and 2, 3 of the sums from 0 and
    // 4 on are for the tracks 0 and 1, of those from 2 and 6 on for 2 and 3.
    let max = |a, b| vmaxq_s32(a, b);
    let m = y.map(|y| {
        let y = y.map(|y| vabsq_s32(y));
        [max(y[0], y[2]), max(y[1], y[3])]
    });
    let m = [0, 1].map(|i| max(max(m[0][i], m[1][i]), max(m[2][i], m[3][i])));
    let m = vshrq_n_s32::<2>(max(vuzp1q_s32(m[0], m[1]), vuzp2q_s32(m[0], m[1])));
    // no term is negative: one that saturates ends at the same limit in any order
    let tot = (1 + vaddlvq_s32(vsraq_n_s32::<1>(m, m))).min(i32::MAX as i64) as i32;
    // |y| <= 4 m + 3 and tot > 3 m / 2 - 1 for the largest m: |y << sh| < 2^29, nothing saturates
    let sh = vdupq_n_s32(norm32(tot) as i32 - 4);
    let z = vdupq_n_s32(0);
    for (d, y) in dn.chunks_exact_mut(16).zip(&y) {
        let n = |a, b| vraddhn_high_s32(vraddhn_s32(vshlq_s32(a, sh), z), vshlq_s32(b, sh), z);
        let (u, v) = (n(y[0], y[1]), n(y[2], y[3]));
        st8(at_mut(d, 0), vuzp1q_s16(u, v));
        st8(at_mut(d, 8), vuzp2q_s16(u, v));
    }
    true
}
