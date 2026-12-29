//! Second stage of the split quantisers of the ISFs: which of the entries that
//! the first stage kept is best together with one entry of each second codebook.
//!
//! For y = x - entry, |y - c|^2 = |y|^2 + (|c|^2 - 2 * y * c), and the sum of the |y|^2 of
//! the parts is the distance of the first stage. The bracket times 128 leaves
//! room for the index of c: the smallest key is that of the nearest c, the first
//! one on a tie.

use super::front::{nearest, SURVIVORS};
#[cfg(target_arch = "aarch64")]
use super::near::{FULL, NEAR};
use super::ops::{l_add, sub, MAX_32};
#[cfg(target_arch = "x86_64")]
use crate::avx2::*;
#[cfg(target_arch = "aarch64")]
use crate::neon::*;
#[cfg(target_arch = "aarch64")]
use crate::simd::Sve;
#[cfg(target_arch = "aarch64")]
use crate::sve::low32;
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// A vector to be quantised, or an entry of a first codebook, zeros behind it.
pub type Padded = [i16; 16];

#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
/// With |y| up to this 8 * y fits in 16 bits, and every key in 32.
const LIM: i32 = 4095;
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
/// Eight entries of a second codebook: 128 * |c|^2 + index, and 32 * c.
#[repr(C)]
struct Block<const N: usize> {
    key: [i32; 8],
    c: [[i16; 8]; N],
}
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
/// The same as `vpmaddwd` wants it: 32 * c two values at a time, a zero behind an
/// odd number of them.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Pairs {
    key: [i32; 8],
    c: [[i16; 16]; 4],
}
/// The same for the dot product of SVE: the first four values of two entries in a
/// vector, a zero behind three.
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct Fours {
    key: [[i64; 2]; 4],
    c: [[i16; 8]; 4],
}
/// A second codebook of `B` times eight entries for the values y[O..O + N].
pub struct Sub<const N: usize, const B: usize, const O: usize> {
    pub rows: &'static [i16],
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    blocks: [Block<N>; B],
    #[cfg(target_arch = "aarch64")]
    fours: [Fours; B],
    #[cfg(target_arch = "x86_64")]
    pairs: [Pairs; B],
}
impl<const N: usize, const B: usize, const O: usize> Sub<N, B, O> {
    pub const fn new(rows: &'static [i16]) -> Self {
        assert!(rows.len() == 8 * B * N && B <= 16 && N < 8 && N + O <= 9);
        let mut blocks = [const { Block { key: [0; 8], c: [[0; 8]; N] } }; B];
        let mut i = 0;
        while i < 8 * B {
            let (mut sum, mut size, mut k) = (0i64, 0, 0);
            while k < N {
                let c = rows[i * N + k] as i64;
                assert!(c.abs() < 1024);
                blocks[i / 8].c[k][i % 8] = 32 * c as i16;
                sum += c * c;
                size += c.abs();
                k += 1;
            }
            blocks[i / 8].key[i % 8] = (128 * sum) as i32 + i as i32;
            assert!(128 * (sum + 2 * LIM as i64 * size) + 127 <= i32::MAX as i64);
            i += 1;
        }
        #[cfg(target_arch = "x86_64")]
        let pairs = {
            let mut pairs = [const { Pairs { key: [0; 8], c: [[0; 16]; 4] } }; B];
            let mut i = 0;
            while i < 8 * B {
                pairs[i / 8].key[i % 8] = blocks[i / 8].key[i % 8];
                let mut k = 0;
                while k < N {
                    pairs[i / 8].c[k / 2][i % 8 * 2 + k % 2] = blocks[i / 8].c[k][i % 8];
                    k += 1;
                }
                i += 1;
            }
            pairs
        };
        #[cfg(target_arch = "aarch64")]
        let fours = {
            let mut fours = [const { Fours { key: [[0; 2]; 4], c: [[0; 8]; 4] } }; B];
            let mut i = 0;
            while i < 8 * B {
                let (b, e) = (i / 8, i % 8);
                fours[b].key[e / 2][e % 2] = blocks[b].key[e] as i64;
                let mut k = 0;
                while k < N && k < 4 {
                    fours[b].c[e / 2][e % 2 * 4 + k] = blocks[b].c[k][e];
                    k += 1;
                }
                i += 1;
            }
            fours
        };
        Self {
            rows,
            blocks,
            #[cfg(target_arch = "aarch64")]
            fours,
            #[cfg(target_arch = "x86_64")]
            pairs,
        }
    }
}

/// `x`, but the compiler does not know that it is the same (without `pure`, or it would
/// do this once for all).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn again<T>(x: &T) -> &T {
    let mut p: *const T = x;
    // SAFETY: an empty instruction sequence; `p` stays as it is.
    unsafe {
        core::arch::asm!("/* {0:x} */", inlateout(reg) p, options(nomem, nostack, preserves_flags));
        &*p
    }
}

/// A second codebook, or none.
pub trait Part {
    /// One of the two codebooks in `NEAR`?
    #[cfg(target_arch = "aarch64")]
    const LISTED: bool = false;
    /// Index and distance (doubled) of the nearest entry.
    fn nearest(&self, y: &Padded) -> (i16, i32);
    /// The smallest key, in one of the lanes, for y / -8.
    ///
    /// # Safety
    /// For a CPU with NEON.
    #[cfg(target_arch = "aarch64")]
    unsafe fn keys(&self, y: (int16x8_t, int16x8_t)) -> int32x4_t;
    /// The same for four y at once.
    ///
    /// # Safety
    /// For a CPU with NEON.
    #[cfg(target_arch = "aarch64")]
    #[allow(private_interfaces)]
    unsafe fn keys4(&self, sve: Sve, y: &[(int16x8_t, int16x8_t); SURVIVORS]) -> [int32x4_t; SURVIVORS];
    /// The same.
    ///
    /// # Safety
    /// For a CPU with AVX2.
    #[cfg(target_arch = "x86_64")]
    unsafe fn keys_avx2(&self, y: &Padded) -> __m128i;
}
impl Part for () {
    fn nearest(&self, _: &Padded) -> (i16, i32) {
        (0, 0)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn keys(&self, _: (int16x8_t, int16x8_t)) -> int32x4_t {
        vdupq_n_s32(0)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(private_interfaces)]
    unsafe fn keys4(&self, _: Sve, _: &[(int16x8_t, int16x8_t); SURVIVORS]) -> [int32x4_t; SURVIVORS] {
        [vdupq_n_s32(0); SURVIVORS]
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn keys_avx2(&self, _: &Padded) -> __m128i {
        _mm_setzero_si128()
    }
}
impl<const N: usize, const B: usize, const O: usize> Part for Sub<N, B, O> {
    #[cfg(target_arch = "aarch64")]
    const LISTED: bool = N == 3 && B == 16;
    fn nearest(&self, y: &Padded) -> (i16, i32) {
        let y: &[i16; N] = y[O..O + N].first_chunk().unwrap();
        let (i, d) = nearest(y, self.rows);
        (i as i16, d)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn keys(&self, y: (int16x8_t, int16x8_t)) -> int32x4_t {
        let y = Self::values(y);
        let mut m = (vdupq_n_s32(i32::MAX), vdupq_n_s32(i32::MAX));
        for b in &self.blocks {
            // SAFETY: eight readable i32.
            let mut s = unsafe { (vld1q_s32(b.key.as_ptr()), vld1q_s32(b.key.as_ptr().add(4))) };
            macro_rules! dims {
                ($($k:literal)*) => { $( if $k < N { s = mla8::<$k>(s, ld8(&b.c[$k % N]), y); } )* };
            }
            dims!(0 1 2 3 4 5 6);
            m = (vminq_s32(m.0, s.0), vminq_s32(m.1, s.1));
        }
        vminq_s32(m.0, m.1)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(private_interfaces)]
    unsafe fn keys4(&self, sve: Sve, y: &[(int16x8_t, int16x8_t); SURVIVORS]) -> [int32x4_t; SURVIVORS] {
        let mut m = [vdupq_n_s32(i32::MAX); SURVIVORS];
        let y = [Self::values(y[0]), Self::values(y[1]), Self::values(y[2]), Self::values(y[3])];
        for (f, b) in self.fours.iter().zip(&self.blocks) {
            let c = [ld8(&f.c[0]), ld8(&f.c[1]), ld8(&f.c[2]), ld8(&f.c[3])];
            for (m, &y) in m.iter_mut().zip(&y) {
                // loaded for each y: a copy takes one of the pipes that add
                let key = again(&f.key);
                // SAFETY: two readable i64.
                let sum = |i: usize| sve.sdot_half::<0>(unsafe { vld1q_s64(key[i].as_ptr()) }, c[i], y);
                let mut s = (low32(sum(0), sum(1)), low32(sum(2), sum(3)));
                macro_rules! dims {
                    ($($k:literal)*) => { $( if $k < N { s = mla8::<$k>(s, ld8(&b.c[$k % N]), y); } )* };
                }
                dims!(4 5 6);
                *m = vminq_s32(vminq_s32(*m, s.0), s.1);
            }
        }
        m
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn keys_avx2(&self, y: &Padded) -> __m128i {
        let y: [__m256i; 4] = core::array::from_fn(|k| if 2 * k < N { pair_of(at(y, O + 2 * k)) } else { _mm256_setzero_si256() });
        let mut m = _mm256_set1_epi32(i32::MAX);
        for b in &self.pairs {
            let mut s = ld8w(&b.key);
            macro_rules! pairs {
                ($($k:literal)*) => { $( if 2 * $k < N { s = _mm256_add_epi32(s, _mm256_madd_epi16(y[$k], ld16(&b.c[$k]))); } )* };
            }
            pairs!(0 1 2 3);
            m = _mm256_min_epi32(m, s);
        }
        let (a, b) = halves(m);
        _mm_min_epi32(a, b)
    }
}

#[cfg(target_arch = "aarch64")]
impl<const N: usize, const B: usize, const O: usize> Sub<N, B, O> {
    /// Those of `y` that belong to this codebook, in front.
    #[inline]
    #[target_feature(enable = "neon")]
    fn values(y: (int16x8_t, int16x8_t)) -> int16x8_t {
        match O {
            0 => y.0,
            3 => vextq_s16::<3>(y.0, y.1),
            5 => vextq_s16::<5>(y.0, y.1),
            6 => vextq_s16::<6>(y.0, y.1),
            _ => unreachable!(),
        }
    }
}

/// For four y, times -8, the distances to the nearest entries of the codebooks in `NEAR`,
/// for y[3..6] and y[6..9], and what their indices are. `None` without a list for one of them.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn listed(sve: Option<Sve>, y: &[(int16x8_t, int16x8_t); SURVIVORS]) -> Option<([int32x4_t; 2], impl Fn(usize, usize) -> i16)> {
    let [a, b] = &NEAR;
    let both = |a: &[i16; 4], b: &[i16; 4]| vcombine_s16(ld4(a), ld4(b));
    let (off, mul) = (both(&a.off, &b.off), both(&a.mul, &b.mul));
    let (last, step) = (both(&[7, 15, 7, 0], &[7, 15, 7, 0]), both(&[1, 8, 128, 0], &[1, 8, 128, 0]));
    // three values and a zero for each codebook, times 4
    let split = vcombine_u8(vcreate_u8(0xffff_0504_0302_0100), vcreate_u8(0xffff_0b0a_0908_0706));
    let y = y.map(|y| {
        let y = vreinterpretq_u8_s16(vextq_s16::<3>(y.0, y.1));
        vnegq_s16(vshrq_n_s16::<1>(vreinterpretq_s16_u8(vqtbl1q_u8(y, split))))
    });
    let cell = y.map(|y| {
        let g = vqdmulhq_s16(vaddq_s16(y, off), mul);
        vmulq_s16(vminq_s16(vmaxq_s16(g, vdupq_n_s16(0)), last), step)
    });
    let cell = vreinterpretq_u64_s16(vpaddq_s16(vpaddq_s16(cell[0], cell[1]), vpaddq_s16(cell[2], cell[3])));
    let cell = [vgetq_lane_u64::<0>(cell), vgetq_lane_u64::<1>(cell)];
    let list = |j: usize, b: usize| &NEAR[b].lists[(cell[j / 2] >> (32 * (j % 2) + 16 * b)) as usize & 1023];

    let mut full = 0;
    let mut keys = |b: usize| {
        let m: [int32x4_t; 4] = core::array::from_fn(|j| {
            let (l, e) = (list(j, b), &NEAR[b].entries);
            full |= l[0];
            let y = vreinterpretq_s16_s64(if b == 0 {
                vdupq_laneq_s64::<0>(vreinterpretq_s64_s16(y[j]))
            } else {
                vdupq_laneq_s64::<1>(vreinterpretq_s64_s16(y[j]))
            });
            // 16 times the distance and the place in the list, of two entries and of four
            let two = |i: usize| vsubq_s16(y, both(&e[l[i] as usize], &e[l[i + 1] as usize]));
            let four = |a: int16x8_t, b: int16x8_t, i: i32| match sve {
                Some(sve) => {
                    let at = |i: i32| vcombine_s64(vcreate_s64(i as u64), vcreate_s64(i as u64 + 1));
                    low32(sve.sdot(at(i), a, a), sve.sdot(at(i + 2), b, b))
                }
                None => {
                    let s = |d: int16x8_t| vpaddq_s32(vmull_s16(vget_low_s16(d), vget_low_s16(d)), vmull_high_s16(d, d));
                    let i = vcombine_s32(vcreate_s32(i as u64 | (i as u64 + 1) << 32), vcreate_s32(i as u64 + 2 | (i as u64 + 3) << 32));
                    vaddq_s32(vpaddq_s32(s(a), s(b)), i)
                }
            };
            let last = two(8);
            vminq_s32(vminq_s32(four(two(0), two(2), 0), four(two(4), two(6), 4)), four(last, last, 8))
        });
        vpminq_s32(vpminq_s32(m[0], m[1]), vpminq_s32(m[2], m[3]))
    };
    let keys = [keys(0), keys(1)];
    if full & FULL != 0 {
        return None;
    }
    let mut place = [[0i32; 4]; 2];
    for (p, k) in place.iter_mut().zip(keys) {
        // SAFETY: four writable i32.
        unsafe { vst1q_s32(p.as_mut_ptr(), k) };
    }
    Some((keys.map(|k| vshrq_n_s32::<4>(k)), move |j: usize, b: usize| {
        let cell = (cell[j / 2] >> (32 * (j % 2) + 16 * b)) as usize & 1023;
        NEAR[b].lists[cell][(place[b][j] & 15) as usize % 10] as i16
    }))
}

/// The second codebooks behind one of the first, whose entries have `N` values.
pub struct Second<const N: usize, P0, P1, P2> {
    pub first: &'static [i16],
    pub parts: (P0, P1, P2),
}
impl<const N: usize, P0: Part, P1: Part, P2: Part> Second<N, P0, P1, P2> {
    #[inline(always)]
    fn entry(&self, s: i16) -> Padded {
        let mut d = [0; 16];
        d[..N].copy_from_slice(&self.first[s as usize * N..][..N]);
        d
    }
    /// Smaller for what the first stage puts first: distance, then index.
    fn rank(&self, x: &Padded, s: i16) -> (i32, i16) {
        let d = &self.first[s as usize * N..][..N];
        (
            x.iter().zip(d).fold(0i32, |l, (&x, &d)| {
                let t = x.wrapping_sub(d) as i32;
                l.wrapping_add((t * t).wrapping_shl(1))
            }),
            s,
        )
    }
    /// The best of the entries `kept` and the indices of what goes with it.
    pub fn best(&self, x: &Padded, kept: &[i16; SURVIVORS]) -> [i16; 4] {
        let (mut best, mut ind) = ((MAX_32, (i32::MIN, 0)), [0; 4]);
        for &s in kept {
            let d = self.entry(s);
            let y = core::array::from_fn(|k| sub(x[k], d[k]));
            let (a, da) = self.parts.0.nearest(&y);
            let (b, db) = self.parts.1.nearest(&y);
            let (c, dc) = self.parts.2.nearest(&y);
            let d = l_add(l_add(da, db), dc);
            let d = (d, self.rank(x, s));
            if d < best {
                (best, ind) = (d, [s, a, b, c]);
            }
        }
        ind
    }
    /// The same; `None` for values too large for it.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn best_neon(&self, sve: Option<Sve>, x: &Padded, kept: &[i16; SURVIVORS]) -> Option<[i16; 4]> {
        if P1::LISTED && P2::LISTED {
            if let Some(i) = self.best_of::<true>(sve, x, kept) {
                return Some(i);
            }
            return self.best_of_all(sve, x, kept);
        }
        self.best_of::<false>(sve, x, kept)
    }
    #[cfg(target_arch = "aarch64")]
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "neon")]
    fn best_of_all(&self, sve: Option<Sve>, x: &Padded, kept: &[i16; SURVIVORS]) -> Option<[i16; 4]> {
        self.best_of::<false>(sve, x, kept)
    }
    /// `LISTS`: of the two codebooks in `NEAR` only the entries listed; `None` for a list
    /// that is not there, too.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    fn best_of<const LISTS: bool>(&self, sve: Option<Sve>, x: &Padded, kept: &[i16; SURVIVORS]) -> Option<[i16; 4]> {
        let zero = vdupq_n_s16(0);
        let xv = (ld8(at(x, 0)), ld8(at(x, 8)));
        let mut peak = zero;
        // per entry kept: |y|^2, and the smallest keys
        let mut v = [[vdupq_n_s32(0); SURVIVORS]; 4];
        let mut ys = [(zero, zero); SURVIVORS];
        for (j, &s) in kept.iter().enumerate() {
            let d: &[i16] = &self.first[s as usize * N..][..N];
            let d = if N == 7 {
                // the values 3 to 6, moved down by one: a zero in the last lane
                let h = vshr_n_u64::<16>(vreinterpret_u64_s16(ld4(at(d, 3))));
                (vcombine_s16(ld4(at(d, 0)), vreinterpret_s16_u64(h)), zero)
            } else {
                (ld8(at(d, 0)), vsetq_lane_s16::<0>(d[8], zero))
            };
            let y = (vqsubq_s16(xv.0, d.0), vqsubq_s16(xv.1, d.1));
            peak = vmaxq_s16(peak, vmaxq_s16(vqabsq_s16(y.0), vqabsq_s16(y.1)));
            if LISTS {
                // the other values are in the distances of the other parts
                let y = vset_lane_s16::<3>(0, vget_low_s16(y.0));
                v[0][j] = vmull_s16(y, y);
            } else {
                let q = vmlal_high_s16(vmull_s16(vget_low_s16(y.0), vget_low_s16(y.0)), y.0, y.0);
                v[0][j] = vmlal_s16(q, vget_low_s16(y.1), vget_low_s16(y.1));
            }
            ys[j] = (vnegq_s16(vshlq_n_s16::<3>(y.0)), vnegq_s16(vshlq_n_s16::<3>(y.1)));
        }
        if LISTS {
            // SAFETY: this function wants NEON too.
            let k = unsafe {
                match sve {
                    Some(sve) => self.parts.0.keys4(sve, &ys),
                    None => ys.map(|y| self.parts.0.keys(y)),
                }
            };
            let (d, i) = listed(sve, &ys)?;
            if vmaxvq_s16(peak) as i32 > LIM {
                return None;
            }
            let k = vpminq_s32(vpminq_s32(k[0], k[1]), vpminq_s32(k[2], k[3]));
            let d0 = vpaddq_s32(vpaddq_s32(v[0][0], v[0][1]), vpaddq_s32(v[0][2], v[0][3]));
            let j = self.nearest_kept(vaddq_s32(vsraq_n_s32::<7>(d0, k), vaddq_s32(d[0], d[1])), x, kept);
            let mut a = [0i32; 4];
            // SAFETY: four writable i32.
            unsafe { vst1q_s32(a.as_mut_ptr(), k) };
            return Some([kept[j], (a[j] & 127) as i16, i(j, 0), i(j, 1)]);
        }
        // SAFETY: as above.
        unsafe {
            if let Some(sve) = sve {
                v[1] = self.parts.0.keys4(sve, &ys);
                v[2] = self.parts.1.keys4(sve, &ys);
                v[3] = self.parts.2.keys4(sve, &ys);
            } else {
                for (j, &y) in ys.iter().enumerate() {
                    v[1][j] = self.parts.0.keys(y);
                    v[2][j] = self.parts.1.keys(y);
                    v[3][j] = self.parts.2.keys(y);
                }
            }
        }
        if vmaxvq_s16(peak) as i32 > LIM {
            return None;
        }
        let least = |v: &[int32x4_t; 4]| vpminq_s32(vpminq_s32(v[0], v[1]), vpminq_s32(v[2], v[3]));
        let k = [least(&v[1]), least(&v[2]), least(&v[3])];
        let mut d = vpaddq_s32(vpaddq_s32(v[0][0], v[0][1]), vpaddq_s32(v[0][2], v[0][3]));
        for k in k {
            d = vsraq_n_s32::<7>(d, k);
        }
        let j = self.nearest_kept(d, x, kept);
        let mut i = [[0i32; 4]; 3];
        for (i, k) in i.iter_mut().zip(k) {
            // SAFETY: four writable i32.
            unsafe { vst1q_s32(i.as_mut_ptr(), vandq_s32(k, vdupq_n_s32(127))) };
        }
        Some([kept[j], i[0][j] as i16, i[1][j] as i16, i[2][j] as i16])
    }
    /// The smallest distance; of several, the one the first stage puts first.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    fn nearest_kept(&self, d: int32x4_t, x: &Padded, kept: &[i16; SURVIVORS]) -> usize {
        let same = vmovn_u32(vceqq_s32(d, vdupq_n_s32(vminvq_s32(d))));
        let same = vget_lane_u64::<0>(vreinterpret_u64_u16(same));
        let mut j = (same.trailing_zeros() >> 4) as usize & 3;
        if same.count_ones() > 16 {
            for i in j + 1..SURVIVORS {
                if same >> (16 * i) & 1 != 0 && self.rank(x, kept[i]) < self.rank(x, kept[j]) {
                    j = i;
                }
            }
        }
        j
    }
    /// The same.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn best_avx2(&self, x: &Padded, kept: &[i16; SURVIVORS]) -> Option<[i16; 4]> {
        const { assert!(N == 7 || N == 9) };
        let vx = ld16(x);
        let mut peak = _mm256_setzero_si256();
        // per entry kept: |y|^2, and the smallest keys
        let mut v = [[_mm_setzero_si128(); SURVIVORS]; 4];
        for (j, &s) in kept.iter().enumerate() {
            let d: &[i16] = &self.first[s as usize * N..][..N];
            let d = if N == 7 {
                // the values 3 to 6, moved down by one: a zero in the last lane
                let h = _mm_srli_epi64::<16>(ld4(at(d, 3)));
                _mm256_zextsi128_si256(_mm_unpacklo_epi64(ld4(at(d, 0)), h))
            } else {
                _mm256_setr_m128i(ld8(at(d, 0)), _mm_cvtsi32_si128(d[8] as u16 as i32))
            };
            let y = _mm256_subs_epi16(vx, d);
            // |-32768| is the largest too
            peak = _mm256_max_epu16(peak, _mm256_abs_epi16(y));
            let (a, b) = halves(_mm256_madd_epi16(y, y));
            v[0][j] = _mm_add_epi32(a, b);
            let mut t = [0; 16];
            st16(&mut t, _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_slli_epi16::<3>(y)));
            // SAFETY: this function wants AVX2 too.
            unsafe {
                v[1][j] = self.parts.0.keys_avx2(&t);
                v[2][j] = self.parts.1.keys_avx2(&t);
                v[3][j] = self.parts.2.keys_avx2(&t);
            }
        }
        if max16u(peak) as i32 > LIM {
            return None;
        }
        // the smallest lane of each of four
        let least = |v: &[__m128i; 4]| {
            let two = |a, b| _mm_min_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
            let (a, b) = (two(v[0], v[1]), two(v[2], v[3]));
            _mm_min_epi32(_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b))
        };
        let k = [least(&v[1]), least(&v[2]), least(&v[3])];
        let mut d = _mm_hadd_epi32(_mm_hadd_epi32(v[0][0], v[0][1]), _mm_hadd_epi32(v[0][2], v[0][3]));
        for k in k {
            d = _mm_add_epi32(d, _mm_srai_epi32::<7>(k));
        }
        // the smallest; of several, the one the first stage puts first
        let m = _mm_min_epi32(d, _mm_shuffle_epi32::<0b01_00_11_10>(d));
        let m = _mm_min_epi32(m, _mm_shuffle_epi32::<0b10_11_00_01>(m));
        let same = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(d, m)));
        let mut j = same.trailing_zeros() as usize & 3;
        if same & (same - 1) != 0 {
            for i in j + 1..SURVIVORS {
                if same >> i & 1 != 0 && self.rank(x, kept[i]) < self.rank(x, kept[j]) {
                    j = i;
                }
            }
        }
        let i = k.map(|k| {
            let mut i = [0; 4];
            st4w(&mut i, k);
            (i[j] & 127) as i16
        });
        Some([kept[j], i[0], i[1], i[2]])
    }
}
