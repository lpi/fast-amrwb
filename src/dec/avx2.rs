//! AVX2 versions of the decoder kernels.

use super::code::Track;
use super::dtx::L_FRAME;
use super::kernels::*;
use super::{avx2_exc as exc2, avx2_ext as ext, avx2_high as high, avx2_synth as synth};
use super::{Order, Packed, RxType, State, FRAME, STORAGE_MAX};
use crate::avx2;
use crate::simd::{Avx2, Scalar};

/// `State::decode`, compiled for a CPU with all that an `Avx2` value stands for.
#[inline(always)]
pub(super) fn decode(k: Avx2, st: &mut State, mode: u8, ft: RxType, bits: &Packed, out: &mut [i16; FRAME]) {
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,fma,lzcnt,movbe,popcnt")]
    fn run(k: Avx2, st: &mut State, mode: u8, ft: RxType, bits: &Packed, out: &mut [i16; FRAME]) {
        st.decode(k, mode, ft, bits, out)
    }
    // SAFETY: an `Avx2` value exists only on a CPU with all of these (simd.rs).
    unsafe { run(k, st, mode, ft, bits, out) }
}

// SAFETY of every call below: an `Avx2` value exists only on a CPU with AVX2 (simd.rs).
impl Kernels for Avx2 {
    #[inline(always)]
    fn unpack(self, o: &Order, frame: &[u8; STORAGE_MAX], bits: &mut Packed) {
        // SAFETY: as above.
        unsafe { exc2::unpack(o, frame, bits) }
    }
    #[inline(always)]
    fn interpolate_isp(self, old: &[i16; M], new: &[i16; M], az: &mut [[i16; M + 1]; 4]) {
        // SAFETY: as above.
        if !unsafe { exc2::interpolate_isp::<false>(old, new, az) } {
            Scalar.interpolate_isp(old, new, az)
        }
    }
    #[inline(always)]
    fn spread(self, tracks: &[Track; 4], code: &mut [i16; L_SUBFR]) {
        // SAFETY: as above.
        unsafe { exc2::spread(tracks, code) }
    }
    #[inline(always)]
    fn energy(self, x: &[i16]) -> i64 {
        // SAFETY: as above.
        unsafe { avx2::energy(x) }
    }
    #[inline(always)]
    fn energy_eighth(self, x: &[i16; L_SUBFR]) -> i32 {
        // SAFETY: as above.
        unsafe { exc2::energy_eighth(x) }
    }
    #[inline(always)]
    fn scale_exc(self, x: &mut [i16; L_SCALE], exp: i16) {
        // SAFETY: as above.
        unsafe { exc2::scale_exc(x, exp) }
    }
    #[inline(always)]
    fn energy_scaled(self, x: &[i16; L_FRAME], q: i16) -> i64 {
        // SAFETY: as above.
        unsafe { exc2::energy_scaled(x, q) }
    }
    #[inline(always)]
    fn lag1(self, x: &[i16; L_SUBFR]) -> i64 {
        // SAFETY: as above.
        unsafe { exc2::lag1(x) }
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
        let new: &mut [i16; L_SUBFR] = o50.last_chunk_mut().unwrap();
        // SAFETY: as above.
        unsafe {
            let y = &mut [0; M + L_SUBFR];
            if !synth::low_band_within([a], synth::Exc::Wide(core::array::from_ref(e)), m, y, new, o400) {
                synth::low_band(a, e, m, new, o400);
            }
            synth::up_samp(out, o50)
        }
    }
    #[inline(always)]
    fn low_frame(
        self,
        a: &[[i16; M + 1]; 4],
        exc: &[[i16; L_SUBFR]; 4],
        q: &[i16; 4],
        m: &mut LowBand,
        LowOut { o50, o400 }: &mut LowOut,
        out: &mut [i16; FRAME],
        _loud: &mut u8,
    ) {
        // SAFETY: as above.
        unsafe {
            let mut y = avx2::zeros8w::<{ (M + L_FRAME) / 8 }>();
            if !synth::low_band_within(
                a.each_ref(),
                synth::Exc::Shifted(exc, q.map(|q| 9 - q as u32)),
                m,
                y.as_flattened_mut(),
                &mut o50[24..],
                o400.as_flattened_mut(),
            ) {
                synth::low_frame_loud(a, exc, q, m, o50[24..].as_chunks_mut().0.first_chunk_mut().unwrap(), o400);
            }
            for i in 0..4 {
                synth::up_samp(avx2::at_mut(out, i * L_SUBFR16K), avx2::at(o50, i * L_SUBFR));
            }
        }
    }
    #[inline(always)]
    fn pred_lt4(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1], src: usize, phase: usize) {
        // SAFETY: as above.
        unsafe { exc2::pred_lt4(exc, src, phase) }
    }
    #[inline(always)]
    fn ltp_filter(self, exc: &mut [i16; EXC_PAST + L_SUBFR + 1]) {
        // SAFETY: as above.
        unsafe { exc2::ltp_filter(exc) }
    }
    #[inline(always)]
    fn mix_exc(self, exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], gain_code: i16, gain_pit: i16) -> i32 {
        if gain_pit == i16::MIN {
            return Scalar.mix_exc(exc, code, gain_code, gain_pit);
        }
        // SAFETY: as above.
        unsafe { avx2::mix_exc(exc, code, gain_code, gain_pit) }
    }
    #[inline(always)]
    fn enhance_exc(self, exc: &mut [i16; L_SUBFR], code: &[i16; L_SUBFR], tmp: i16, gain_code: i16, gain_pit: i16) {
        if tmp == i16::MIN || gain_pit == i16::MIN {
            return Scalar.enhance_exc(exc, code, tmp, gain_code, gain_pit);
        }
        // SAFETY: as above.
        unsafe { exc2::enhance_exc(exc, code, tmp, gain_code, gain_pit) }
    }
    #[inline(always)]
    fn preemph(self, x: &mut [i16; L_SUBFR], mu: i16) {
        if mu == i16::MIN {
            return Scalar.preemph(x, mu);
        }
        // SAFETY: as above.
        unsafe { avx2::preemph(x, mu) }
    }
    #[inline(always)]
    fn wb_syn_filt(self, a: &[i16; M16K + 1], m: usize, x: &mut [i16; L_SUBFR16K], mem: &mut [i16; M16K]) {
        // SAFETY: as above.
        unsafe {
            if m == M16K {
                synth::wb_syn::<20>(a, x, mem)
            } else {
                synth::wb_syn::<16>(a, x, mem)
            }
        }
    }
    #[inline(always)]
    fn high_filters(self, old: &[i16; M], new: &[i16; M], ap: &mut [[i16; M16K + 1]; 4]) {
        // SAFETY: as above.
        if !unsafe { ext::high_filters(old, new, ap) } {
            super::lpc::high_filters(old, new, ap)
        }
    }
    #[inline(always)]
    fn sharpen_pitch(self, x: &[i16; L_SUBFR], sharp: i16, gain: i16) -> [i16; L_SUBFR] {
        // SAFETY: as above.
        unsafe { ext::sharpen_pitch(x, sharp, gain) }
    }
    #[inline(always)]
    fn disperse(self, code: &mut [i16; L_SUBFR], much: bool) {
        // SAFETY: as above.
        if !unsafe { ext::disperse(code, much) } {
            super::code::disperse(code, much)
        }
    }
    #[inline(always)]
    fn energy_quarter(self, x: &[i16; L_SUBFR]) -> i64 {
        // SAFETY: as above.
        unsafe { ext::energy_quarter(x) }
    }
    #[inline(always)]
    fn scale_by(self, x: &mut [i16; L_SUBFR], g: i16) {
        // SAFETY: as above.
        unsafe { ext::scale_by(x, g) }
    }
    #[inline(always)]
    fn wb_syn_frame(self, a: &[[i16; M16K + 1]; 4], m: usize, x: &mut [[i16; L_SUBFR16K]; 4], mem: &mut [i16; M16K]) {
        // SAFETY: as above.
        if !unsafe {
            if m == M16K {
                high::wb_syn4::<M16K>(a, x, mem)
            } else {
                high::wb_syn4::<M>(a, x, mem)
            }
        } {
            for (a, x) in a.iter().zip(x) {
                self.wb_syn_filt(a, m, x, mem);
            }
        }
    }
    #[inline(always)]
    fn high_add(self, hf: &[[i16; L_SUBFR16K]; 4], mem: &mut HighMem, low_pass: bool, out: &mut [i16; FRAME]) {
        // SAFETY: as above.
        unsafe { high::high_add(hf, mem, low_pass, out) }
    }
    #[inline(always)]
    fn band_pass(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        // SAFETY: as above.
        unsafe { avx2::band_pass(out, x) }
    }
    #[inline(always)]
    fn low_pass_7k(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 30 + L_SUBFR16K]) {
        // SAFETY: as above.
        unsafe { synth::low_pass_7k(out, x) }
    }
    #[inline(always)]
    fn up_samp(self, out: &mut [i16; L_SUBFR16K], x: &[i16; 24 + L_SUBFR]) {
        // SAFETY: as above.
        unsafe { synth::up_samp(out, x) }
    }
    #[inline(always)]
    fn noise_fill(self, x: &mut [i16; L_SUBFR16K], seed: &mut i16) {
        // SAFETY: as above.
        unsafe { high::noise_fill(x, seed) }
    }
    #[inline(always)]
    fn high_noise(self, exc: &[[i16; L_SUBFR]; 4], hf: &mut [[i16; L_SUBFR16K]; 4], seed: &mut i16) -> [[i32; 2]; 4] {
        // SAFETY: as above.
        unsafe { high::high_noise(exc, hf, seed) }
    }
    #[inline(always)]
    fn high_gains(self, hf: &mut [[i16; L_SUBFR16K]; 4], g: &[[i16; 2]; 4], double: [bool; 4]) {
        // SAFETY: as above.
        unsafe { high::high_gains(hf, g, double) }
    }
}
