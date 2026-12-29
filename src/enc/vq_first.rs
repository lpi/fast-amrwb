//! First stage of the split quantisers of the ISFs: the four nearest of 256
//! entries.

use super::front::{Best, SURVIVORS};
use super::vq::Padded;
#[cfg(target_arch = "x86_64")]
use crate::avx2::*;
#[cfg(target_arch = "aarch64")]
use crate::neon::*;
#[cfg(target_arch = "aarch64")]
use crate::simd::Sve;
use crate::tables::{DICO1_ISF, DICO2_ISF};
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub(crate) const BLOCKS: usize = 32;

/// A first codebook with `N` values an entry.
pub struct First<const N: usize> {
    pub rows: &'static [i16],
    /// Per block its entries, times 8: their first values, then their second, ...
    #[cfg(target_arch = "aarch64")]
    cols: [[[i16; 8]; N]; BLOCKS],
    #[cfg(target_arch = "aarch64")]
    /// The entry in block 16 * h + b, lane l at 128 * h + 16 * l + b.
    index: [u8; 8 * BLOCKS],
    /// Largest magnitude.
    #[cfg(target_arch = "x86_64")]
    peak: i32,
    /// Per block its entries: two values of each next to each other, then the next two; a
    /// zero behind an odd number of them.
    #[cfg(target_arch = "x86_64")]
    pairs: [[[i16; 16]; 5]; BLOCKS],
    /// The entries, block by block.
    #[cfg(target_arch = "x86_64")]
    order: [u8; 8 * BLOCKS],
}
impl<const N: usize> First<N> {
    /// `order`: the entries block by block. Any order gives the same results.
    pub const fn new(rows: &'static [i16], order: &[u8; 8 * BLOCKS]) -> Self {
        assert!(rows.len() == 8 * BLOCKS * N && N < 16);
        #[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(unused_mut))]
        let mut b = Self {
            rows,
            #[cfg(target_arch = "aarch64")]
            cols: [[[0; 8]; N]; BLOCKS],
            #[cfg(target_arch = "aarch64")]
            index: [0; 8 * BLOCKS],
            #[cfg(target_arch = "x86_64")]
            peak: 0,
            #[cfg(target_arch = "x86_64")]
            pairs: [[[0; 16]; 5]; BLOCKS],
            #[cfg(target_arch = "x86_64")]
            order: *order,
        };
        let (mut seen, mut i) = ([false; 8 * BLOCKS], 0);
        while i < 8 * BLOCKS {
            let e = order[i] as usize;
            assert!(!seen[e]);
            seen[e] = true;
            #[cfg(target_arch = "aarch64")]
            {
                b.index[i / 128 * 128 + i % 8 * 16 + i / 8 % 16] = order[i];
            }
            let mut k = 0;
            while k < N {
                #[cfg(target_arch = "aarch64")]
                {
                    let v = rows[e * N + k];
                    assert!(-4096 < v && v < 4096);
                    b.cols[i / 8][k][i % 8] = 8 * v;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    assert!(N <= 10);
                    let v = rows[e * N + k];
                    b.pairs[i / 8][k / 2][i % 8 * 2 + k % 2] = v;
                    let v = (v as i32).abs();
                    b.peak = if v > b.peak { v } else { b.peak };
                }
                k += 1;
            }
            i += 1;
        }
        b
    }

    /// `VQ_stage1`: the four nearest entries, nearest first.
    pub fn nearest4(&self, x: &Padded) -> [i16; SURVIVORS] {
        let mut best = Best::NONE;
        for (i, d) in self.rows.chunks_exact(N).enumerate() {
            let dist = x.iter().zip(d).fold(0i32, |l, (&x, &d)| {
                let t = x.wrapping_sub(d) as i32;
                l.wrapping_add((t * t).wrapping_shl(1))
            });
            if best.takes(dist, i) {
                best.insert(dist, i);
            }
        }
        best.index()
    }

    /// The same in any order; `None` where a sum may not stay below 2^30. All 256
    /// distances: with eight in one vector that takes less than to find out which ones
    /// count.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn nearest4_avx2(&self, x: &Padded) -> Option<[i16; SURVIVORS]> {
        let far = max16u(_mm256_abs_epi16(ld16(x))) as i64 + self.peak as i64;
        if N as i64 * far * far >= 1 << 30 {
            return None;
        }
        let q: [__m256i; 5] = core::array::from_fn(|k| match N as isize - 2 * k as isize {
            ..=0 => _mm256_setzero_si256(),
            1 => _mm256_set1_epi32(x[2 * k] as u16 as i32),
            _ => pair_of(at(x, 2 * k)),
        });
        // half the distances, and the smallest per lane over the blocks b, b + 4, ...
        let mut dist = zeros8w::<BLOCKS>();
        let mut least = [_mm256_set1_epi32(i32::MAX); 4];
        for (dist, b) in dist.chunks_exact_mut(4).zip(self.pairs.chunks_exact(4)) {
            macro_rules! blocks {
                ($d:tt $($i:literal)*) => { $(
                    let mut s = _mm256_setzero_si256();
                    macro_rules! pairs {
                        ($d($d k:literal)*) => { $d( if 2 * $d k < N {
                            let t = _mm256_sub_epi16(q[$d k], ld16(&b[$i][$d k]));
                            s = _mm256_add_epi32(s, _mm256_madd_epi16(t, t));
                        } )* };
                    }
                    pairs!(0 1 2 3 4);
                    st8w(&mut dist[$i], s);
                    least[$i] = _mm256_min_epi32(least[$i], s);
                )* };
            }
            blocks!($ 0 1 2 3);
        }
        // Four entries are no farther than the fourth smallest of these 32, and seldom
        // more: one bit for each that is not farther.
        let lim = _mm256_set1_epi32(fourth(least));
        let mut near = [0u32; 8];
        for (near, d) in near.iter_mut().zip(dist.chunks_exact(4)) {
            let far = |k: usize| _mm256_cmpgt_epi32(ld8w(&d[k]), lim);
            let v = _mm256_packs_epi16(_mm256_packs_epi32(far(0), far(1)), _mm256_packs_epi32(far(2), far(3)));
            let v = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            *near = !_mm256_movemask_epi8(v) as u32;
        }
        let wide = |w: &[u32; 4]| w.iter().rev().fold(0, |s, &w| s << 32 | w as u128);
        let mut w = (wide(at(&near, 0)), wide(at(&near, 4)));
        let mut next = || {
            let first = w.0 != 0;
            let t = if first { w.0 } else { w.1 };
            let j = t.trailing_zeros() as usize + if first { 0 } else { 128 };
            let t = t & t.wrapping_sub(1);
            w = if first { (t, w.1) } else { (w.0, t) };
            (j & 255, w != (0, 0))
        };
        let four = [next(), next(), next(), next()];
        let entry = |i: usize| self.order[i & 255];
        if !four[3].1 {
            return Some(four.map(|(i, _)| entry(i) as i16));
        }
        let mut best = Best::NONE;
        let mut take = |i: usize| best.insert(2 * dist.as_flattened()[i], entry(i) as usize);
        let _ = four.map(|(i, _)| take(i));
        loop {
            let (i, more) = next();
            take(i);
            if !more {
                return Some(best.index());
            }
        }
    }

    /// The same in any order; `None` for values or distances too large for it.
    ///
    /// First all distances in units of 2^9, one rounding per value: with r = N / 2 they are
    /// off by r at most. Four entries are no farther than the fourth smallest of these, `l`,
    /// says: at most l + r in truth, and what is no farther than that has at most l + 2 * r.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn nearest4_neon(&self, sve: Option<Sve>, x: &Padded) -> Option<[i16; SURVIVORS]> {
        let mut rough = Rough { dist: [[0; 8]; BLOCKS], least: [[0; 8]; 4] };
        if self.rough(sve, x, &mut rough) {
            self.four(x, &rough)
        } else {
            None
        }
    }
    /// The first half of it.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn rough(&self, sve: Option<Sve>, x: &Padded, r: &mut Rough) -> bool {
        let v = (ld8(at(x, 0)), ld8(at(x, 8)));
        if vmaxvq_u16(vreinterpretq_u16_s16(vmaxq_s16(vqabsq_s16(v.0), vqabsq_s16(v.1)))) > 4095 {
            return false;
        }
        match sve {
            // SAFETY: a CPU with SVE has what ARMv8.1 has.
            Some(_) => unsafe { self.distances_rdm(x, r) },
            None => self.distances(x, r),
        }
        true
    }
    /// The second half.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn four(&self, x: &Padded, Rough { dist, least }: &Rough) -> Option<[i16; SURVIVORS]> {
        let v = (ld8(at(x, 0)), ld8(at(x, 8)));
        let lim = fourth([ld8(&least[0]), ld8(&least[1]), ld8(&least[2]), ld8(&least[3])]);
        // A sum that saturates is 32767, out of reach of a smaller `lim` in truth too. A difference
        // that does makes it 32766 at least: with one among the four, `lim` does not fit.
        let lim = lim as usize + N;
        if lim > i16::MAX as usize {
            return None;
        }

        // one bit per entry that may be among the four: first the lanes, then the blocks
        let lim = vdupq_n_s16(lim as i16);
        let near = |d: &[[i16; 8]; BLOCKS], i: usize| vcleq_s16(ld8(&d[i % BLOCKS]), lim);
        macro_rules! word {
            ($o:literal) => {{
                let w = |i: usize| vsliq_n_u16::<1>(near(dist, $o + i), near(dist, $o + i + 1));
                let w = |i: usize| vsliq_n_u16::<2>(w(i), w(i + 2));
                let w = |i: usize| vsliq_n_u16::<4>(w(i), w(i + 4));
                vsliq_n_u16::<8>(w(0), w(8))
            }};
        }
        let (a, b) = (word!(0), word!(16));
        let count = vaddlvq_u8(vaddq_u8(vcntq_u8(vreinterpretq_u8_u16(a)), vcntq_u8(vreinterpretq_u8_u16(b))));
        let wide = |w: uint16x8_t| {
            let w = vreinterpretq_u64_u16(w);
            vgetq_lane_u64::<0>(w) as u128 | (vgetq_lane_u64::<1>(w) as u128) << 64
        };
        let mut w = (wide(a), wide(b));
        let mut next = || {
            let first = w.0 != 0;
            let t = if first { w.0 } else { w.1 };
            let j = t.trailing_zeros() as usize + if first { 0 } else { 128 };
            let t = t & t.wrapping_sub(1);
            w = if first { (t, w.1) } else { (w.0, t) };
            self.index[j & 255]
        };
        let four = [next(), next(), next(), next()];
        if count == 4 {
            return Some(four.map(|e| e as i16));
        }
        let mut best = Best::NONE;
        let mut take = |e: u8| best.insert(2 * self.distance(v, e as usize), e as usize);
        four.map(&mut take);
        for _ in 4..count {
            take(next());
        }
        Some(best.index())
    }
    /// |x - entry|^2
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    fn distance(&self, x: (int16x8_t, int16x8_t), e: usize) -> i32 {
        let d: &[i16] = &self.rows[e * N..][..N];
        let (a, b) = if N == 7 {
            // the values 3 to 6, moved down by one: a zero in the last lane
            let h = vshr_n_u64::<16>(vreinterpret_u64_s16(ld4(at(d, 3))));
            (vcombine_s16(ld4(at(d, 0)), vreinterpret_s16_u64(h)), vdupq_n_s16(0))
        } else {
            (ld8(at(d, 0)), vsetq_lane_s16::<0>(d[8], vdupq_n_s16(0)))
        };
        let (a, b) = (vsubq_s16(x.0, a), vget_low_s16(vsubq_s16(x.1, b)));
        let s = vmlal_high_s16(vmull_s16(vget_low_s16(a), vget_low_s16(a)), a, a);
        vaddvq_s32(if N > 8 { vmlal_s16(s, b, b) } else { s })
    }
}
/// All distances as they are looked at first, and the smallest per lane, over the blocks
/// b, b + 4, ....
#[cfg(target_arch = "aarch64")]
pub(crate) struct Rough {
    pub dist: [[i16; 8]; BLOCKS],
    pub least: [[i16; 8]; 4],
}
/// `First::$name`: |x - entry|^2 in units of 2^9 for all entries. Four
/// blocks in turn: their sums wait for each other.
#[cfg(target_arch = "aarch64")]
macro_rules! distances {
    ($name:ident, $features:literal, |$s:ident, $t:ident| $add:expr) => {
        impl<const N: usize> First<N> {
            #[inline]
            #[target_feature(enable = $features)]
            fn $name(&self, x: &Padded, Rough { dist, least }: &mut Rough) {
                let q: [int16x8_t; N] = core::array::from_fn(|k| vdupq_n_s16(x[k & 15] << 3));
                let mut m = [vdupq_n_s16(i16::MAX); 4];
                for (dist, cols) in dist.chunks_exact_mut(4).zip(self.cols.chunks_exact(4)) {
                    let mut s = [vdupq_n_s16(0); 4];
                    for (k, &q) in q.iter().enumerate() {
                        for (s, c) in s.iter_mut().zip(cols) {
                            let ($s, $t) = (*s, vqsubq_s16(q, ld8(&c[k])));
                            *s = $add;
                        }
                    }
                    for i in 0..4 {
                        st8(&mut dist[i], s[i]);
                        m[i] = vminq_s16(m[i], s[i]);
                    }
                }
                for (least, m) in least.iter_mut().zip(m) {
                    st8(least, m);
                }
            }
        }
    };
}
#[cfg(target_arch = "aarch64")]
distances!(distances, "neon", |s, t| vqaddq_s16(s, vqrdmulhq_s16(t, t)));
#[cfg(target_arch = "aarch64")]
distances!(distances_rdm, "neon,rdm", |s, t| vqrdmlahq_s16(s, t, t));

/// The fourth smallest of 32 values.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn fourth(mut v: [int16x8_t; 4]) -> i16 {
    // Per lane the four smallest seen, in order; then those of two lanes, `$n` lanes from each
    // other: the smallest of the one next to the largest of the other.
    macro_rules! both {
        ($n:literal) => {
            let sort = |v: &mut [int16x8_t; 4], i: usize, j: usize| (v[i], v[j]) = (vminq_s16(v[i], v[j]), vmaxq_s16(v[i], v[j]));
            sort(&mut v, 0, 1);
            sort(&mut v, 2, 3);
            sort(&mut v, 0, 2);
            sort(&mut v, 1, 3);
            sort(&mut v, 1, 2);
            let r = v.map(|v| vextq_s16::<$n>(v, v));
            v = [vminq_s16(v[0], r[3]), vminq_s16(v[1], r[2]), vminq_s16(v[2], r[1]), vminq_s16(v[3], r[0])];
        };
    }
    both!(4);
    both!(2);
    both!(1);
    vgetq_lane_s16::<0>(vmaxq_s16(vmaxq_s16(v[0], v[1]), vmaxq_s16(v[2], v[3])))
}

/// The fourth smallest of 32 values.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn fourth(mut v: [__m256i; 4]) -> i32 {
    // Per lane the four smallest seen, in order; then those of two lanes, one the mirror
    // of the other: the smallest of the one next to the largest of the other.
    macro_rules! both {
        ($swap:expr) => {
            let sort = |v: &mut [__m256i; 4], i: usize, j: usize| (v[i], v[j]) = (_mm256_min_epi32(v[i], v[j]), _mm256_max_epi32(v[i], v[j]));
            sort(&mut v, 0, 1);
            sort(&mut v, 2, 3);
            sort(&mut v, 0, 2);
            sort(&mut v, 1, 3);
            sort(&mut v, 1, 2);
            let r = v.map($swap);
            v = [_mm256_min_epi32(v[0], r[3]), _mm256_min_epi32(v[1], r[2]), _mm256_min_epi32(v[2], r[1]), _mm256_min_epi32(v[3], r[0])];
        };
    }
    both!(|v| _mm256_permute2x128_si256::<1>(v, v));
    both!(|v| _mm256_shuffle_epi32::<0b01_00_11_10>(v));
    both!(|v| _mm256_shuffle_epi32::<0b10_11_00_01>(v));
    _mm256_cvtsi256_si32(_mm256_max_epi32(_mm256_max_epi32(v[0], v[1]), _mm256_max_epi32(v[2], v[3])))
}

pub static FIRST_1: First<9> = First::new(&DICO1_ISF, &ORDER_1);
pub static FIRST_2: First<7> = First::new(&DICO2_ISF, &ORDER_2);

// Entries that are often among the same four in speech differ in the lane or in
// the block modulo 4: `fourth` sees all four then.
static ORDER_1: [u8; 256] = [
    4, 2, 21, 9, 45, 1, 15, 7, 40, 26, 16, 36, 57, 28, 5, 10, 29, 19, 3, 87, 51, 25, 93, 44, 6, 52, 32, 81, 12, 35, 0, 8, 14, 39, 38, 24, 55, 41, 17,
    125, 62, 139, 31, 60, 65, 53, 11, 33, 48, 30, 13, 92, 63, 46, 99, 68, 43, 75, 61, 104, 37, 58, 20, 82, 18, 49, 67, 109, 72, 42, 22, 148, 74, 150,
    91, 70, 106, 105, 23, 47, 54, 34, 27, 96, 69, 84, 116, 102, 64, 121, 71, 133, 66, 77, 50, 89, 80, 59, 110, 118, 124, 112, 56, 186, 128, 156, 167,
    79, 152, 132, 103, 100, 73, 90, 86, 159, 98, 101, 131, 136, 113, 155, 83, 137, 114, 78, 94, 117, 95, 76, 115, 119, 134, 178, 85, 193, 151, 189,
    170, 203, 162, 147, 120, 122, 111, 164, 126, 182, 107, 171, 140, 157, 127, 160, 88, 142, 149, 169, 129, 141, 97, 158, 144, 145, 154, 206, 138,
    211, 165, 197, 204, 209, 176, 168, 123, 146, 199, 213, 184, 201, 130, 172, 143, 161, 135, 163, 108, 195, 174, 177, 173, 181, 232, 224, 200, 202,
    191, 237, 196, 216, 166, 231, 240, 243, 180, 226, 190, 207, 219, 217, 192, 228, 153, 179, 187, 183, 205, 175, 225, 247, 210, 198, 185, 222, 245,
    234, 251, 242, 208, 255, 220, 230, 212, 241, 252, 244, 221, 246, 194, 214, 248, 236, 229, 235, 188, 239, 215, 250, 218, 238, 254, 253, 233, 223,
    249, 227,
];
static ORDER_2: [u8; 256] = [
    23, 7, 18, 4, 47, 40, 10, 59, 60, 62, 28, 16, 41, 2, 17, 13, 91, 12, 0, 36, 103, 94, 11, 1, 3, 38, 33, 54, 6, 22, 52, 19, 29, 45, 39, 14, 49, 99,
    34, 68, 121, 79, 32, 74, 85, 15, 31, 53, 131, 21, 5, 43, 113, 101, 35, 8, 9, 72, 58, 61, 20, 51, 67, 30, 37, 56, 88, 24, 141, 111, 70, 78, 164,
    80, 69, 92, 90, 25, 50, 89, 133, 57, 55, 48, 153, 102, 42, 46, 27, 117, 109, 71, 26, 75, 147, 64, 114, 140, 100, 130, 150, 148, 83, 129, 168, 82,
    110, 115, 97, 108, 106, 95, 139, 65, 105, 126, 160, 128, 44, 66, 87, 138, 155, 77, 63, 76, 187, 149, 123, 175, 107, 183, 185, 158, 86, 136, 177,
    116, 118, 132, 119, 159, 165, 98, 142, 73, 120, 179, 169, 151, 154, 127, 189, 144, 167, 84, 81, 96, 220, 197, 124, 194, 174, 208, 186, 199, 122,
    166, 195, 156, 137, 152, 134, 215, 212, 104, 178, 146, 157, 209, 182, 225, 181, 213, 192, 190, 172, 161, 93, 196, 223, 198, 162, 240, 193, 235,
    231, 210, 125, 188, 200, 211, 143, 207, 145, 226, 233, 112, 180, 170, 163, 222, 204, 234, 205, 221, 202, 214, 217, 171, 176, 201, 239, 219, 191,
    246, 218, 252, 248, 224, 173, 228, 206, 237, 241, 251, 236, 229, 254, 135, 216, 230, 184, 232, 250, 249, 255, 247, 242, 227, 245, 243, 203, 238,
    244, 253,
];
