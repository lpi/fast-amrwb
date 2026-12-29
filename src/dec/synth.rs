//! `synthesis_amr_wb`: excitation to 16 kHz speech, one frame at a time.

use super::dtx::L_FRAME;
use super::kernels::*;
use super::lpc::weight_lpc;
use super::ops::*;
use super::FRAME;
use crate::tables::HP_GAIN;

#[derive(Clone, Copy)]
pub struct Synth {
    low: LowBand,
    /// For `Kernels::low_frame`.
    loud: u8,
    mem_oversamp: [i16; 24],
    mem_syn_hf: [i16; M16K],
    mem_hf: HighMem,
    seed2: i16,
}

impl Synth {
    pub const INIT: Self = Self { low: LowBand::INIT, loud: 0, mem_oversamp: [0; 24], mem_syn_hf: [0; M16K], mem_hf: HighMem::INIT, seed2: 21845 };

    /// The four oldest outputs only the order-20 filter of 6.60 uses.
    pub fn clear_hf_order20(&mut self) {
        self.mem_syn_hf[..M16K - M].fill(0);
    }

    /// The four subframes of a frame. For 23.85: `high`, the indices of the transmitted
    /// gains, and one more `low_pass` for the high band. `isfs`, for 6.60 speech: those of the last frame
    /// and of this one, to extrapolate to 16 kHz. Excitation `exc` with the exponents `q_new`
    /// through the filters `aq`. Nothing here goes back into the excitation, so
    /// that each step can take the frame as a whole.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub fn frame<K: Kernels>(
        &mut self,
        k: K,
        aq: &[[i16; M + 1]; 4],
        exc: &[[i16; L_SUBFR]; 4],
        q_new: &[i16; 4],
        out: &mut [i16; FRAME],
        high: [Option<i16>; 4],
        low_pass: bool,
        isfs: Option<(&[i16; M], &[i16; M])>,
        vad_hist: i16,
    ) {
        // 12.8 kHz synthesis, de-emphasis and both high passes, and to 16 kHz
        // how often a[] was halved: comfort noise only, with q_new = 0
        let scale = aq.map(|a| norm16(a[0]) - 2);
        let mut low = LowOut::ZERO;
        low.o50[..24].copy_from_slice(&self.mem_oversamp);
        if scale == [0; 4] {
            k.low_frame(aq, exc, q_new, &mut self.low, &mut low, out, &mut self.loud);
        } else {
            let LowOut { o50, o400 } = &mut low;
            for i in 0..4 {
                let o50: &mut [i16; 24 + L_SUBFR] = o50[i * L_SUBFR..].first_chunk_mut().unwrap();
                let e = exc[i].map(|v| (v as i32).wrapping_shl((9 - q_new[i] - scale[i]) as u32));
                low_band_scaled(&aq[i], scale[i], &e, &mut self.low, o50.last_chunk_mut().unwrap(), &mut o400[i]);
                k.up_samp(out[i * L_SUBFR16K..].first_chunk_mut().unwrap(), o50);
            }
        }
        self.mem_oversamp.copy_from_slice(&low.o50[L_FRAME..]);
        let gains = |e| high_gains(k, e, q_new, &low.o400, high, vad_hist);
        if isfs.is_none() && scale == [0; 4] {
            let ap = weighted(aq);
            return k.high_frame(exc, &mut self.seed2, gains, &ap, &mut self.mem_syn_hf, &mut self.mem_hf, low_pass, out);
        }
        let mut hf = [[0i16; L_SUBFR16K]; 4];
        let (g, double) = gains(k.high_noise(exc, &mut hf, &mut self.seed2));
        k.high_gains(&mut hf, &g, double);
        let mem = &mut self.mem_syn_hf;
        if let Some((old, new)) = isfs {
            let mut ap = [[0i16; M16K + 1]; 4];
            k.high_filters(old, new, &mut ap);
            k.wb_syn_frame(&ap, M16K, &mut hf, mem);
        } else {
            let ap = weighted(aq);
            for i in 0..4 {
                wb_syn_filt_scaled(&ap[i], scale[i], M, &mut hf[i], mem);
            }
        }
        k.high_add(&hf, &mut self.mem_hf, low_pass, out);
    }
}

/// The filters of the high band, from those of the low band.
#[inline(always)]
fn weighted(aq: &[[i16; M + 1]; 4]) -> [[i16; M16K + 1]; 4] {
    let mut ap = [[0i16; M16K + 1]; 4];
    for (ap, aq) in ap.iter_mut().zip(aq) {
        weight_lpc(aq, ap, 19661);
    }
    ap
}

/// The gains of the high band's noise: to the level of the excitation of the low band,
/// and shaped by the tilt of the synthesis or by the transmitted gain. `energies`: see
/// `Kernels::high_noise`.
#[inline(always)]
fn high_gains<K: Kernels>(
    k: K,
    energies: [[i32; 2]; 4],
    q_new: &[i16; 4],
    synth400: &[[i16; L_SUBFR]; 4],
    high: [Option<i16>; 4],
    vad_hist: i16,
) -> ([[i16; 2]; 4], [bool; 4]) {
    let tilts = if high.contains(&None) { k.tilts(synth400) } else { [[0; 2]; 4] };
    let g = core::array::from_fn(|i| {
        let (l, e) = energy12(energies[i][1] as i64);
        let ener = hi(l);
        let exp_ener = e.wrapping_sub((q_new[i] - 3) << 1);
        let (l, mut e) = energy12(energies[i][0] as i64);
        let mut t = hi(l);
        if t > ener {
            t >>= 1;
            e += 1;
        }
        let (l, e) = isqrt_norm(deposit_h(div(t, ener)), e.wrapping_sub(exp_ener));
        let second = match high[i] {
            Some(i) => HP_GAIN[hp_gain_index(i)],
            None => tilt_gain(tilts[i], &synth400[i], vad_hist),
        };
        [hi(shl32(l, e.wrapping_add(1))), second]
    });
    (g, high.map(|h| h.is_some()))
}

/// Position in the table of transmitted high-band gains (4 bits).
#[inline(always)]
pub fn hp_gain_index(i: i16) -> usize {
    (i & 15) as usize
}

/// High-band gain from the spectral tilt: 1 - tilt, more for noise.
#[inline(always)]
fn tilt_gain([e0, l1]: [i32; 2], synth: &[i16; L_SUBFR], vad_hist: i16) -> i16 {
    // at the limit the lag-1 sum may saturate on the way: term by term
    let l1 = if e0 < MAX_32 { l1 } else { synth.windows(2).fold(1, |l, w| l_mac(l, w[1], w[0])) };
    let e = norm32(e0) as u32;
    let ener = hi(e0 << e);
    let t = hi(l1.wrapping_shl(e));
    let fac = if t > 0 { div(t, ener) } else { 0 };
    let g1 = 32767 - fac;
    let g = if vad_hist > 0 { shl16(mult(g1, 20480), 1) } else { g1 };
    // the C subtracts one and adds it back unless that gives zero
    let g = if g == 1 { 0 } else { g };
    g.max(3277)
}
