//! NEON versions of the decoder kernels.

use super::code::Track;
use super::dtx::L_FRAME;
use super::kernels::*;
use super::lpc::L_MEANBUF;
use super::{neon_exc, neon_ext, neon_high, neon_high20, neon_low, neon_low_mm, neon_mm, neon_noise, neon_synth};
use super::{Order, Packed, FRAME, STORAGE_MAX};
use crate::enc::{isf_neon, pitch_sve::pred_lt4_sve};
use crate::neon::*;
use crate::simd::Neon;
use crate::sve;
use crate::tables::DEC_FIR_6K_7K;
use core::arch::aarch64::*;

/// The subframes in which something saturates, and those after them.
#[inline(never)]
fn wb_syn_rest(k: Neon, a: &[[i16; M16K + 1]], m: usize, x: &mut [[i16; L_SUBFR16K]], mem: &mut [i16; M16K]) {
    for (a, x) in a.iter().zip(x) {
        k.wb_syn_filt(a, m, x, mem);
    }
}

/// The subframes from `done` on, of a frame in which something saturates; without FEAT_I8MM
/// the whole frame.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn low_frame_rest(
    k: Neon,
    mut done: usize,
    a: &[[i16; M + 1]; 4],
    exc: &[[i16; L_SUBFR]; 4],
    q: &[i16; 4],
    m: &mut LowBand,
    o: &mut LowOut,
    out: &mut [i16; FRAME],
) {
    if !k.i8mm() {
        // SAFETY: every aarch64 CPU this is called on has NEON: `Neon` exists.
        done = unsafe { neon_low::low_frame(a, exc, q, m, &mut o.o50, &mut o.o400, out) };
    }
    for i in done..4 {
        // SAFETY: as above.
        subframe(i, a, exc, q, m, &mut o.o50, &mut o.o400, out, |a, e, m, o50, o400, out| unsafe {
            neon_synth::low_band(a, e, m, o50.last_chunk_mut().unwrap(), o400);
            if !k.i8mm() {
                neon_synth::up_samp(out, o50)
            }
        });
    }
    if k.i8mm() {
        // SAFETY: as above, and the CPU has FEAT_I8MM.
        unsafe { neon_low_mm::up_samp(out, &o.o50, done * L_SUBFR / 4..L_FRAME / 4) }
    }
}

impl Kernels for Neon {
    #[inline(always)]
    fn unpack(self, o: &Order, frame: &[u8; STORAGE_MAX], bits: &mut Packed) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_exc::unpack(o, frame, bits) }
    }
    #[inline(always)]
    fn dpisf_46b(self, ind: &[i16; 7], past: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) -> [i16; M] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_exc::dpisf(isf_neon::residuals_46b(ind), past, buf) }
    }
    #[inline(always)]
    fn dpisf_36b(self, ind: &[i16; 5], past: &mut [i16; M], buf: &mut [[i16; M]; L_MEANBUF]) -> [i16; M] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_exc::dpisf(isf_neon::residuals_36b(ind), past, buf) }
    }
    #[inline(always)]
    fn isps_of(self, isf: &[i16; M]) -> [i16; M] {
        // the encoder's does not saturate when it doubles the last one
        if !(-0x4000..0x4000).contains(&isf[M - 1]) {
            return crate::simd::Scalar.isps_of(isf);
        }
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { isf_neon::isf_isp(isf) }
    }
    #[inline(always)]
    fn interpolate_isp(self, old: &[i16; M], new: &[i16; M], az: &mut [[i16; M + 1]; 4]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_exc::interpolate_isp(old, new, az) }
    }
    #[inline(always)]
    fn high_filters(self, old: &[i16; M], new: &[i16; M], ap: &mut [[i16; M16K + 1]; 4]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_ext::high_filters(old, new, ap) }
    }
    #[inline(always)]
    fn spread(self, tracks: &[Track; 4], code: &mut [i16; L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_exc::spread(tracks, code) }
    }
    #[inline(always)]
    fn disperse(self, code: &mut [i16; L_SUBFR], much: bool) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_ext::disperse(code, much) }
    }
    #[inline(always)]
    fn energy_quarter(self, x: &[i16; L_SUBFR]) -> i64 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_ext::energy_quarter(x) }
    }
    #[inline(always)]
    fn add_energies(self, x: &mut [i16; L_SUBFR], y: &[i16; L_SUBFR]) -> [i64; 2] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_ext::add_energies(x, y) }
    }
    #[inline(always)]
    fn sharpen_pitch(self, x: &[i16; L_SUBFR], sharp: i16, gain: i16) -> [i16; L_SUBFR] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_ext::sharpen_pitch(x, sharp, gain) }
    }
    #[inline(always)]
    fn scale_by(self, x: &mut [i16; L_SUBFR], g: i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe { neon_ext::scale_by(x, g) }
    }
    #[inline(always)]
    fn energy(self, x: &[i16]) -> i64 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON (simd.rs).
        unsafe {
            match self.sve() {
                Some(k) => energy_sve(k, x),
                None => dot64(x, x),
            }
        }
    }
    #[inline(always)]
    fn energy_eighth(self, x: &[i16; L_SUBFR]) -> i32 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            match self.sve() {
                Some(k) => neon_noise::energy_eighth_sve(k, x),
                None => neon_exc::energy_eighth(x),
            }
        }
    }
    #[inline(always)]
    fn scale_exc(self, x: &mut [i16; L_SCALE], exp: i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_exc::scale_exc(x, exp) }
    }
    #[inline(always)]
    fn energy_scaled(self, x: &[i16; L_FRAME], q: i16) -> i64 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_exc::energy_scaled(self.sve(), x, q) }
    }
    #[inline(always)]
    fn lag1(self, x: &[i16; L_SUBFR]) -> i64 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_exc::lag1(x) }
    }
    #[inline(always)]
    fn syn_filt_32(self, a: &[i16; M + 1], e: &[i32; L_SUBFR], hi: &mut [i16; M + L_SUBFR], lo: &mut [i16; M + L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { syn_filt_32(a, e, hi, lo) }
    }
    #[inline(always)]
    fn low_band(
        self,
        a: &[i16; M + 1],
        e: &[i32; L_SUBFR],
        m: &mut LowBand,
        o50: &mut [i16; 24 + L_SUBFR],
        o400: &mut [i16; L_SUBFR],
        out: &mut [i16; L_SUBFR16K],
    ) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            if !neon_synth::low_band_fast(a, e, m, o50, o400, out) {
                neon_synth::low_band(a, e, m, o50.last_chunk_mut().unwrap(), o400);
                neon_synth::up_samp(out, o50)
            }
        }
    }
    #[inline(always)]
    fn low_frame(
        self,
        a: &[[i16; M + 1]; 4],
        exc: &[[i16; L_SUBFR]; 4],
        q: &[i16; 4],
        m: &mut LowBand,
        o: &mut LowOut,
        out: &mut [i16; FRAME],
        loud: &mut u8,
    ) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON, and this one has FEAT_I8MM.
        let done = if self.i8mm() { unsafe { neon_low_mm::low_frame(a, exc, q, m, o, out, loud) } } else { 0 };
        if done < 4 {
            low_frame_rest(self, done, a, exc, q, m, o, out);
        }
    }
    #[inline(always)]
    fn pred_lt4(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            if let Some(v) = self.sve() {
                pred_lt4_sve(v, exc, src, phase)
            } else if self.i8mm() {
                // SAFETY: as above, and the CPU has FEAT_I8MM.
                neon_mm::pred_lt4(exc, src, phase)
            } else {
                neon_exc::pred_lt4(exc, src, phase)
            }
        }
    }
    #[inline(always)]
    fn ltp_filter(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_exc::ltp_filter(exc) }
    }
    #[inline(always)]
    fn mix_exc(self, exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], gain_code: i16, gain_pit: i16) -> i32 {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { mix_exc(exc, code, gain_code, gain_pit) }
    }
    #[inline(always)]
    fn enhance_exc(self, exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], tmp: i16, gain_code: i16, gain_pit: i16) {
        // it needs -tmp; the callers have 0..8192
        if tmp == i16::MIN {
            return crate::simd::Scalar.enhance_exc(exc, code, tmp, gain_code, gain_pit);
        }
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { enhance_exc(exc, code, tmp, gain_code, gain_pit) }
    }
    #[inline(always)]
    fn preemph(self, x: &mut [i16; L_SUBFR], mu: i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            if mu == i16::MIN {
                preemph::<false>(x, mu, 0);
            } else {
                preemph_code(x, mu);
            }
        }
    }
    #[inline(always)]
    fn shape_code(self, x: &mut [i16; L_SUBFR], mu: i16, lag: usize) -> i64 {
        if mu == i16::MIN || lag < 32 {
            return crate::simd::Scalar.shape_code(x, mu, lag);
        }
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_ext::shape_code(self.sve(), x, mu, lag) }
    }
    #[inline(always)]
    fn wb_syn_filt(self, a: &[i16; M16K + 1], m: usize, x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            if m == M16K {
                neon_synth::wb_syn::<20, 4>(a, x, mem)
            } else {
                neon_synth::wb_syn::<16, 3>(a, x, mem)
            }
        }
    }
    #[inline(always)]
    fn wb_syn_frame(self, a: &[[i16; M16K + 1]; 4], m: usize, x: &mut [[i16; L_SUBFR16K]; 4], mem: &mut [i16; M16K]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        let done = unsafe {
            if m == M16K {
                neon_high20::wb_syn20(a, x, mem)
            } else {
                4 * neon_high::wb_syn4(a, x, mem) as usize
            }
        };
        if done < 4 {
            wb_syn_rest(self, &a[done..], m, &mut x[done..], mem);
        }
    }
    #[inline(always)]
    fn high_add(self, hf: &[[i16; L_SUBFR16K]; 4], mem: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
        if self.i8mm() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON, and this one has
            // FEAT_I8MM.
            unsafe { neon_mm::high_add(self.sve(), hf, mem, low_pass, out) }
        } else {
            high_add(self, hf, mem, low_pass, out)
        }
    }
    #[inline(always)]
    fn band_pass(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            match self.sve() {
                Some(k) => sve::band_pass(k, out, x, at(&DEC_FIR_6K_7K, 0)),
                None => band_pass(out, x, at(&DEC_FIR_6K_7K, 0)),
            }
        }
    }
    #[inline(always)]
    fn low_pass_7k(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_synth::low_pass_7k(out, x) }
    }
    #[inline(always)]
    fn up_samp(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 24 + L_SUBFR]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_synth::up_samp(out, x) }
    }
    #[inline(always)]
    fn noise_fill(self, x: &mut [i16; L_SUBFR16K], seed: &mut i16) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { noise_fill(x, seed) }
    }
    #[inline(always)]
    fn high_noise(self, exc: &[[i16; L_SUBFR]; 4], hf: &mut [[i16; L_SUBFR16K]; 4], seed: &mut i16) -> [[i32; 2]; 4] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_noise::high_noise(exc, hf, seed) }
    }
    #[inline(always)]
    fn tilts(self, x: &[[i16; L_SUBFR]; 4]) -> [[i32; 2]; 4] {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe {
            match self.sve() {
                Some(k) => neon_noise::tilts_sve(k, x),
                None => neon_noise::tilts(x),
            }
        }
    }
    #[inline(always)]
    fn high_frame(
        self,
        exc: &[[i16; L_SUBFR]; 4],
        seed: &mut i16,
        gains: impl FnOnce([[i32; 2]; 4]) -> ([[i16; 2]; 4], [bool; 4]),
        a: &[[i16; M16K + 1]; 4],
        mem: &mut [i16; M16K],
        add: &mut HighMem,
        low_pass: bool,
        out: &mut [i16; FRAME],
    ) {
        if self.i8mm() {
            // SAFETY: a `Neon` value exists only on a CPU with NEON, and this one has
            // FEAT_I8MM.
            unsafe { neon_high::high_frame(self, exc, seed, gains, a, mem, add, low_pass, out) }
        } else {
            high_frame(self, exc, seed, gains, a, mem, add, low_pass, out)
        }
    }
    #[inline(always)]
    fn high_gains(self, hf: &mut [[i16; L_SUBFR16K]; 4], g: &[[i16; 2]; 4], double: [bool; 4]) {
        // SAFETY: a `Neon` value exists only on a CPU with NEON.
        unsafe { neon_noise::high_gains(hf, g, double) }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn enhance_exc(exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], tmp: i16, gain_code: i16, gain_pit: i16) {
    debug_assert!(tmp != i16::MIN);
    let zero = vdupq_n_s16(0);
    let (mut prev, mut c) = (zero, ld8(at(code, 0)));
    for (i, e) in exc.chunks_exact_mut(8).enumerate() {
        let next = if i < 7 { ld8(at(code, 8 * i + 8)) } else { zero };
        let s = vaddq_s16(vextq_s16::<7>(prev, c), vextq_s16::<1>(c, next));
        // c has no bits below the rounding, so it may be added after it
        let c2 = vqaddq_s16(c, vqrdmulhq_n_s16(s, -tmp));
        let e = at_mut(e, 0);
        st8(e, mix8(ld8(e), c2, gain_code, gain_pit));
        prev = c;
        c = next;
    }
}
