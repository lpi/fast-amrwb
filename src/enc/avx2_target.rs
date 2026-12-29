//! AVX2 versions of the kernels in target.rs.

use super::avx2::{l1, peak, preemph2_16, QUIET};
use super::avx2_codebook::by_track;
use super::filter::TILT_FAC;
use super::kernels::GAMMA_POWERS;
use super::target::*;
use crate::avx2::*;
use crate::avx2_iir::{room, Iir};
use crate::dec::kernels::{L_SUBFR, M};
use crate::simd::{Avx2, Scalar};
use core::arch::x86_64::*;

impl Target for Avx2 {
    #[inline(always)]
    fn responses(self, a: &[[i16; M + 1]; 4], aq: &[[i16; M + 1]; 4], h: &mut [[i16; L_SUBFR]; 4]) -> [[i16; M + 1]; 4] {
        // SAFETY: an `Avx2` value exists only on a CPU with AVX2 (simd.rs).
        unsafe { responses(a, aq, h) }.unwrap_or_else(|| Scalar.responses(a, aq, h))
    }
}

/// Eight pairs of values of four subframes, by pair: the four lanes of each.
#[inline]
#[target_feature(enable = "avx2")]
fn by_pair(v: [__m256i; 4]) -> [__m128i; 8] {
    let (a, b) = (_mm256_unpacklo_epi32(v[0], v[1]), _mm256_unpackhi_epi32(v[0], v[1]));
    let (c, d) = (_mm256_unpacklo_epi32(v[2], v[3]), _mm256_unpackhi_epi32(v[2], v[3]));
    let r = [_mm256_unpacklo_epi64(a, c), _mm256_unpackhi_epi64(a, c), _mm256_unpacklo_epi64(b, d), _mm256_unpackhi_epi64(b, d)];
    let [p, q, r, s] = r.map(|v| halves(v));
    [p.0, q.0, r.0, s.0, p.1, q.1, r.1, s.1]
}

/// All four subframes at once, one per lane. The sums wrap in 32 bits as those of
/// the scalar version, so any order gives the same. `None` where the rounding
/// would wrap too.
#[inline]
#[target_feature(enable = "avx2")]
fn responses(a: &[[i16; M + 1]; 4], aq: &[[i16; M + 1]; 4], h: &mut [[i16; L_SUBFR]; 4]) -> Option<[[i16; M + 1]; 4]> {
    let mut ap = *a;
    let g = ld16(&GAMMA_POWERS);
    // the factors are positive: this does not saturate
    let v: [__m256i; 4] = core::array::from_fn(|i| _mm256_mulhrs_epi16(ld16(at(&a[i], 1)), g));
    for (ap, &v) in ap.iter_mut().zip(&v) {
        st16(at_mut(ap, 1), v);
    }
    // the inputs times 2^14, with the rounding of the output
    let half = _mm_set1_epi32(1 << 11);
    let mut x: [__m128i; L_SUBFR] = core::array::from_fn(|_| first(half));
    x[0] = _mm_add_epi32(half, _mm_setr_epi32((a[0][0] as i32) << 14, (a[1][0] as i32) << 14, (a[2][0] as i32) << 14, (a[3][0] as i32) << 14));
    for (x, v) in x[1..=M].chunks_exact_mut(2).zip(by_pair(v)) {
        x[0] = _mm_add_epi32(half, _mm_srai_epi32::<2>(_mm_slli_epi32::<16>(v)));
        x[1] = _mm_add_epi32(half, _mm_srai_epi32::<2>(_mm_and_si128(v, _mm_set1_epi32(!0xffff))));
    }
    // the taps 2j + 1 and 2j + 2
    let t = by_pair(core::array::from_fn(|i| ld16(at(&aq[i], 1))));

    // p[15 + n]: the outputs n and n - 1
    let none = first(_mm_setzero_si128());
    let mut p: [__m128i; 15 + L_SUBFR] = core::array::from_fn(|_| none);
    let mut z = [0i16; 4 * L_SUBFR];
    let zero = _mm_setzero_si128();
    let (mut pair, mut y, mut last, mut bad) = (zero, zero, zero, zero);
    let tilt = _mm_set1_epi32(two(1 << 14, 22282));
    for n in 0..L_SUBFR {
        let past: &[__m128i; 15] = at(&p, n);
        // all but the newest pair first: it is the one to wait for
        let mut far = _mm_madd_epi16(past[0], t[7]);
        macro_rules! taps {
            ($($j:literal)*) => { $( far = _mm_add_epi32(far, _mm_madd_epi16(past[14 - 2 * $j], t[$j])); )* };
        }
        taps!(6 5 4 3 2 1);
        let s = _mm_sub_epi32(_mm_sub_epi32(x[n], far), _mm_madd_epi16(pair, t[0]));
        let l = _mm_srai_epi32::<12>(s);
        // less than what any sum gives that did not wrap with the rounding
        bad = _mm_or_si128(bad, _mm_cmpeq_epi32(l, _mm_set1_epi32(i32::MIN >> 12)));
        let new = _mm_packs_epi32(l, l);
        pair = _mm_unpacklo_epi16(new, y);
        y = new;
        p[15 + n] = pair;
        // de-emphasis, whose sum is below 2^31
        let s = _mm_madd_epi16(_mm_unpacklo_epi16(y, last), tilt);
        let l = _mm_srai_epi32::<15>(_mm_add_epi32(s, _mm_set1_epi32(0x4000)));
        last = _mm_packs_epi32(l, l);
        st4(at_mut(&mut z, 4 * n), last);
    }
    if _mm_movemask_epi8(bad) != 0 {
        return None;
    }
    for (i, z) in z.chunks_exact(64).enumerate() {
        for (h, z) in h.iter_mut().zip(by_track(at(z, 0))) {
            *at_mut(h, 16 * i) = z;
        }
    }
    Some(ap)
}

/// The taps of `Kernels::residu`: those of x[-16] for the even and the odd outputs, and the
/// others in pairs.
struct Taps([__m256i; 2], [__m256i; 8]);
impl Taps {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(a: &[i16; M + 1]) -> Self {
        let last = [two(a[16], 0), two(0, a[16])].map(|t| _mm256_set1_epi32(t));
        Self(last, core::array::from_fn(|j| _mm256_set1_epi32(two(a[15 - 2 * j], a[14 - 2 * j]))))
    }
    /// Sixteen outputs for `x`, `p` before it.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn residu(&self, p: __m256i, x: __m256i) -> __m256i {
        let start = |t| _mm256_add_epi32(_mm256_set1_epi32(1 << 10), _mm256_madd_epi16(p, t));
        let mut s = self.0.map(start);
        for (w, &c) in windows::<true>(p, x).iter().zip(&self.1) {
            s = [_mm256_add_epi32(s[0], _mm256_madd_epi16(w[0], c)), _mm256_add_epi32(s[1], _mm256_madd_epi16(w[1], c))];
        }
        weave(_mm256_srai_epi32::<11>(s[0]), _mm256_srai_epi32::<11>(s[1]))
    }
}

/// `Kernels::targets`. Three recursions, each fed by the one before: 1/A(z) of `aq`, the
/// de-emphasis, 1/A(z) of `ap`. Each runs 16 or 32 samples behind the one it reads, so that they
/// wait for their last outputs side by side and not one after the other. `false`, with
/// `mem_w0` as it was, if one of them is too loud for this: the guards are those of the
/// kernels one by one, but seen at the end. A signal after one that failed may be
/// anything, but not before it.
#[inline]
#[target_feature(enable = "avx2")]
// the last round's state is not used
#[allow(clippy::too_many_arguments, unused_assignments)]
pub(super) fn targets(
    ap: &[i16; M + 1],
    aq: &[i16; M + 1],
    res: &[i16; L_SUBFR],
    mem: &[i16; M],
    mem_w0: &mut i16,
    xn: &mut [i16; L_SUBFR],
    cn: &mut [i16; L_SUBFR],
) -> bool {
    if ap[1..].contains(&i16::MIN) || aq[1..].contains(&i16::MIN) {
        return false;
    }
    // what a sum may be at most: the taps' part and the input's
    let (size_p, size_q) = (l1(&ap[1..]), l1(&aq[1..]));
    let (p0, q0) = (ap[0] >> 1, aq[0] >> 1);
    let input_q = q0.unsigned_abs() as i64 * peak(res);
    let peak_mem = peak(mem);
    if size_q * peak_mem + input_q >= QUIET {
        return false;
    }
    let (yf, yg) = (&mut room(), &mut room());
    let mut f = Iir::<M>::new(aq, q0, mem, yf);
    f.start(at(res, 0));
    let mut g = Iir::<M>::new(ap, p0, &[0; M], yg);
    let weight = Taps::new(ap);

    let largest = |m, v| _mm256_max_epu16(m, _mm256_abs_epi16(v));
    let zero = _mm256_setzero_si256();
    let (mut peak_e, mut peak_x, mut large) = (zero, zero, zero);
    let (mut e, mut w, mut m) = (ld16(mem), zero, *mem_w0 as i32);
    let mut x = [0i16; L_SUBFR / 2];
    // Round $t of 16 samples each: which of the three are on. Four samples of each in turns: of
    // 16 the CPU would not see the next one's. `$site`: see `Iir::step`
    macro_rules! round {
        ($t:expr, $f:literal, $m:literal, $g:literal, $site:literal) => {{
            let t: usize = $t;
            let mut d = [0i32; 16];
            if $m {
                let new = f.sixteen(t - 1);
                peak_e = largest(peak_e, new);
                let r = weight.residu(e, new);
                e = new;
                // as `weigh`
                let (l, h) = halves(r);
                for (d, v) in d.as_chunks_mut().0.iter_mut().zip([l, h]) {
                    st8w(d, _mm256_add_epi32(_mm256_slli_epi32::<14>(_mm256_cvtepi16_epi32(v)), _mm256_set1_epi32(1 << 14)));
                }
            }
            for (b, d) in d.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let (d0, d1) = d.split_at_mut(4);
                let mut four = |d: &mut [i32]| {
                    for d in d {
                        m = d.wrapping_add(m.wrapping_mul(TILT_FAC as i32)) >> 15;
                        *d = m;
                    }
                };
                let p = 2 * t + b;
                if $f {
                    f.step::<{ $site }, false>(2 * p, None);
                }
                if $m {
                    four(d0);
                }
                if $g {
                    g.step::<{ $site + 1 }, false>(2 * (p - 6), None);
                }
                if $f {
                    f.step::<{ $site }, true>(2 * p + 1, if p < 7 { Some(at(res, 8 * p + 8)) } else { None });
                }
                if $m {
                    four(d1);
                }
                if $g {
                    g.step::<{ $site + 1 }, true>(2 * (p - 6) + 1, if p < 9 { Some(at(&x, 8 * (p - 6) + 8)) } else { None });
                }
            }
            if $m {
                let i = t - 1;
                let v = [ld8w(at(&d, 0)), ld8w(at(&d, 8))];
                for v in v {
                    large = _mm256_or_si256(large, _mm256_add_epi32(v, _mm256_set1_epi32(1 << 15)));
                }
                let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(v[0], v[1]));
                st16(at_mut(xn, 16 * i), v);
                if i < 2 {
                    let v2 = preemph2_16(w, v, TILT_FAC as i16);
                    w = v;
                    peak_x = largest(peak_x, v2);
                    st16(at_mut(&mut x, 16 * i), v2);
                }
            }
        }};
    }
    round!(0, true, false, false, 210);
    round!(1, true, true, false, 220);
    round!(2, true, true, false, 230);
    g.start(at(&x, 0));
    round!(3, true, true, true, 240);
    round!(4, false, true, true, 250);
    let (peak_e, peak_c) = (max16u(peak_e) as i64, g.peak(L_SUBFR / 2));
    let input_p = p0.unsigned_abs() as i64 * max16u(peak_x) as i64;
    let right = f.fits()
        && size_q * peak_e + input_q < QUIET
        && (size_p + ap[0].unsigned_abs() as i64) * peak_e.max(peak_mem) < QUIET
        && _mm256_testz_si256(large, _mm256_set1_epi32(-65536)) != 0
        && g.fits()
        && size_p * peak_c + input_p < QUIET
        && (size_q + aq[0].unsigned_abs() as i64) * peak_c < QUIET;
    if !right {
        return false;
    }
    let back = Taps::new(aq);
    let c = [g.sixteen(0), g.sixteen(1)];
    st16(at_mut(cn, 0), back.residu(zero, c[0]));
    st16(at_mut(cn, 16), back.residu(c[0], c[1]));
    cn[L_SUBFR / 2..].copy_from_slice(&res[L_SUBFR / 2..]);
    *mem_w0 = m as i16;
    true
}
