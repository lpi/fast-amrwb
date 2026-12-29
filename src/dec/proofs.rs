//! Kani: whatever the bits are, every table index they make is in bounds, and
//! nothing on the way overflows. (Kani reports any panic as a failure, so the
//! harnesses only have to make the calls.) Run with lab/kani/prove.sh.
use super::*;

/// What `Bits::get(n)` can return.
fn field(n: u32) -> i16 {
    let v: i16 = kani::any();
    kani::assume(v >= 0 && (v as i32) < 1 << n);
    v
}

/// n bits give 0..2^n, from any position of any frame.
#[kani::proof]
#[kani::unwind(17)]
fn a_field_of_n_bits_is_below_2_to_the_n() {
    let b: Packed = kani::any();
    let (pos, n): (usize, usize) = (kani::any(), kani::any());
    kani::assume(n <= 15 && pos <= 2 * BITS_LEN);
    let v = Bits { b: &b, pos }.get(n);
    assert!(v >= 0 && (v as i32) < 1 << n);
}

#[kani::proof]
#[kani::unwind(17)]
fn isf_codebooks_46_bits() {
    let ind = [field(8), field(8), field(6), field(7), field(7), field(5), field(5)];
    row::<9>(&DICO1_ISF, ind[0]);
    row::<7>(&DICO2_ISF, ind[1]);
    row::<3>(&DICO21_ISF, ind[2]);
    row::<3>(&DICO22_ISF, ind[3]);
    row::<3>(&DICO23_ISF, ind[4]);
    row::<3>(&DICO24_ISF, ind[5]);
    row::<4>(&DICO25_ISF, ind[6]);
}
#[kani::proof]
#[kani::unwind(17)]
fn isf_codebooks_36_bits() {
    row::<9>(&DICO1_ISF, field(8));
    row::<7>(&DICO2_ISF, field(8));
    row::<5>(&DICO21_ISF_36B, field(7));
    row::<4>(&DICO22_ISF_36B, field(7));
    row::<7>(&DICO23_ISF_36B, field(6));
}
#[kani::proof]
#[kani::unwind(17)]
fn isf_codebooks_comfort_noise() {
    row::<2>(&DICO1_ISF_NOISE, field(6));
    row::<3>(&DICO2_ISF_NOISE, field(6));
    row::<3>(&DICO3_ISF_NOISE, field(6));
    row::<4>(&DICO4_ISF_NOISE, field(5));
    row::<4>(&DICO5_ISF_NOISE, field(5));
}
#[kani::proof]
fn gain_codebooks() {
    row::<2>(&T_QUA_GAIN6B, field(6));
    row::<2>(&T_QUA_GAIN7B, field(7));
}
#[kani::proof]
fn high_band_gain() {
    let _ = HP_GAIN[synth::hp_gain_index(kani::any())];
}

#[kani::proof]
#[kani::unwind(65)]
fn two_pulse_codebook() {
    dec_acelp_2t(field(12), &mut [0; L_SUBFR]);
}
/// A track of n pulses, any index of its size: the counts do not run into each
/// other (they add up to a number of the parity of n, at most n).
macro_rules! track {
    ($($name:ident, $n:expr, $bits:expr;)*) => { $(
        #[kani::proof]
        #[kani::unwind(17)]
        fn $name() {
            let index: i32 = kani::any();
            kani::assume((0..1 << $bits).contains(&index));
            let t = dec_track(index, $n);
            let (mut sum, mut size) = (0, 0);
            for p in 0..16 {
                let c = ((t >> (4 * p)) & 15) as i32 - 8;
                sum += c;
                size += c.abs();
            }
            assert!(size <= $n && (sum - $n) % 2 == 0);
        }
    )* };
}
track! {
    track_of_1, 1, 5;
    track_of_2, 2, 9;
    track_of_3, 3, 13;
    track_of_4, 4, 16;
    track_of_5, 5, 20;
    track_of_6, 6, 22;
}

/// An absolute lag of 8 or 9 bits stays in the excitation buffer, and so does
/// whatever else gets to `ltp_position`.
#[kani::proof]
fn lags() {
    let mode: u8 = kani::any();
    kani::assume(mode <= 8);
    let (t0, frac) = abs_lag(field(if mode <= 1 { 8 } else { 9 }), mode);
    assert!(t0 >= PIT_MIN && t0 <= PIT_MAX + 1 && (0..4).contains(&frac));
}
#[kani::proof]
fn long_term_prediction_reads_the_buffer() {
    let (at, phase) = ltp_position(kani::any(), kani::any());
    // 65 outputs of a 32-tap filter
    assert!(at + 65 + 31 <= EXC_PAST + L_SUBFR + 1 && phase < 4);
}

/// The octets the scalar `unpack` reads. (That ORDER is made of permutations is
/// checked when it is compiled.)
#[kani::proof]
fn sorted_bits_come_from_the_frame() {
    let (m, i): (usize, usize) = (kani::any(), kani::any());
    kani::assume(m < 10 && i < ORDER[m].len);
    let f = ORDER[m].from[i] as usize;
    assert!(f < 48 || (51..64).contains(&f));
}
/// 1/sqrt, 2^x, log2 and cosine: every argument there is.
#[kani::proof]
fn math_tables() {
    isqrt_norm(kani::any(), kani::any());
    isqrt(kani::any());
    pow2(kani::any(), kani::any());
    log2(kani::any());
    let i = cos_index(kani::any());
    assert!(i < ISF_COS.len() && i < ISF_SLOPE.len() + 1);
}

/// `headroom` is the loop it replaced, for every gain that is not negative.
#[kani::proof]
#[kani::unwind(10)]
fn headroom_is_the_loop() {
    let (gain, lim): (i32, i16) = (kani::any(), kani::any());
    kani::assume(gain >= 0 && (-1..=Q_MAX).contains(&lim));
    let (mut l, mut q) = (gain, 0);
    while l < 0x0800_0000 && q < lim {
        l = l.wrapping_shl(1);
        q += 1;
    }
    assert!(headroom(gain, lim) == q && gain << q == l);
}
