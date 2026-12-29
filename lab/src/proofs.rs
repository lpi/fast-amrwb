//! The operators against those of the 3GPP TS 26.173 reference, for every
//! input. Bounded model checking of both sides at once: the C is the reference's
//! own source (kani/ops.c). Run with kani/prove.sh. The divisions are in
//! tests/div.rs. What the encoder takes over from the decoder is proved once.
//!
//! A condition behind an operator says where it is the reference's. Outside it
//! some differ, as the C this started from did: a normalisation of a negative
//! value, -1 * -1, a rounding past the top. No output of the codec has been seen
//! to differ for that (bin/ref3gpp.rs compares whole frames). The reference's
//! shifts loop once per place: compared up to 40, where only 0 has not saturated.
use fast_amrwb::dec::ops as d;
use fast_amrwb::enc::ops as e;

macro_rules! same {
    ($($name:ident, $c:ident ( $($a:ident : $t:ty),* ) -> $r:ty, $rust:expr $(, if $pre:expr)?;)*) => {
        $(
            #[kani::proof]
            #[kani::unwind(42)]
            #[kani::solver(kissat)]
            fn $name() {
                extern "C" { fn $c($($a: $t),*) -> $r; }
                $(let $a: $t = kani::any();)*
                $(kani::assume($pre);)?
                // SAFETY: a function of its arguments (and of an overflow flag
                // that nothing here reads).
                let c = unsafe { $c($($a),*) };
                assert!(c == $rust);
            }
        )*
    };
}
/// Two halves in one word, as kani/ops.c returns them.
fn both((h, l): (i16, i16)) -> i32 {
    ((h as u16 as u32) << 16 | l as u16 as u32) as i32
}

same! {
    dec_add, add(a: i16, b: i16) -> i16, d::add(a, b);
    dec_sub, sub(a: i16, b: i16) -> i16, d::sub(a, b);
    dec_mult, mult(a: i16, b: i16) -> i16, d::mult(a, b);
    dec_mult_r, mult_r(a: i16, b: i16) -> i16, d::mult_r(a, b);
    dec_negate, negate(a: i16) -> i16, d::negate(a);
    dec_l_add, L_add(a: i32, b: i32) -> i32, d::l_add(a, b);
    dec_l_sub, L_sub(a: i32, b: i32) -> i32, d::l_sub(a, b);
    dec_l_mult, L_mult(a: i16, b: i16) -> i32, d::l_mult(a, b);
    dec_l_mac, L_mac(l: i32, a: i16, b: i16) -> i32, d::l_mac(l, a, b);
    dec_l_msu, L_msu(l: i32, a: i16, b: i16) -> i32, d::l_msu(l, a, b);
    dec_round, g3_round(l: i32) -> i16, d::round(l);
    dec_shl16, shl(a: i16, n: i16) -> i16, d::shl16(a, n), if n > -32768;
    dec_shl32, L_shl(a: i32, n: i16) -> i32, d::shl32(a, n), if n > -32768 && n <= 40;
    dec_shr32, L_shr(a: i32, n: i16) -> i32, d::shr32(a, n), if n >= -40;
    dec_shr_rnd, shr_r(a: i16, n: i16) -> i16, d::shr_rnd(a, n), if (0..16).contains(&n);
    dec_norm32, norm_l(l: i32) -> i16, d::norm32(l), if l >= 0;
    dec_mul_32by16, Mpy_32_16(h: i16, l: i16, n: i16) -> i32, d::mul_32by16(h, l, n), if l >= 0 && (h > -32768 || n > -32768);
    dec_dpf, g3_split(l: i32) -> i32, both(d::dpf(l));
    dec_mpy_dpf, Mpy_32(a: i16, b: i16, c: i16, x: i16) -> i32, d::mpy_dpf(a, b, c, x);
    dec_isqrt, Isqrt(l: i32) -> i32, d::isqrt(l), if l >= 0;
    dec_pow2, Pow2(x: i16, f: i16) -> i32, d::pow2(x, f), if (-2..=29).contains(&x) && f >= 0;
    dec_log2, g3_log2(l: i32) -> i32, both(d::log2(l));

    enc_shr16, shr(a: i16, n: i16) -> i16, e::shr16(a, n), if n > -32768;
    enc_shl32, L_shl(l: i32, n: i16) -> i32, e::shl32(l, n), if n > -32 && n <= 40;
    enc_shl32_pos, L_shl(l: i32, n: i16) -> i32, e::shl32_pos(l, n), if (1..=40).contains(&n);
    enc_shr_round, L_shr_r(l: i32, n: i16) -> i32, e::shr_round(l, n as i32), if (1..32).contains(&n) && l <= i32::MAX - (1 << (n - 1));
    enc_norm32, norm_l(l: i32) -> i16, e::norm32(l);
    enc_norm16, norm_s(a: i16) -> i16, e::norm16(a);
    enc_mul_32, Mpy_32(a: i16, b: i16, c: i16, x: i16) -> i32, e::mul_32(a, b, c, x), if b >= 0 && x >= 0 && (a > -32768 || c > -32768);
    enc_pow2, Pow2(x: i16, f: i16) -> i32, e::pow2(x, f), if (14..30).contains(&x) && f >= 0;
}

/// Two the reference has no function for: a step of its own, and a product with
/// a wider factor than `Mpy_32_16` takes.
#[kani::proof]
#[kani::unwind(42)]
#[kani::solver(kissat)]
fn dec_shl1_round() {
    extern "C" {
        fn g3_round(l: i32) -> i16;
        fn L_shl(l: i32, n: i16) -> i32;
    }
    let l = kani::any();
    // SAFETY: as above.
    let c = unsafe { g3_round(L_shl(l, 1)) };
    assert!(c == d::shl1_round(l));
}
/// For `isp_az`, which keeps 16 bits, the rounding past the top is no matter.
#[kani::proof]
#[kani::unwind(42)]
#[kani::solver(kissat)]
fn enc_shr_round_low_half() {
    extern "C" {
        fn L_shr_r(l: i32, n: i16) -> i32;
    }
    let l = kani::any();
    // SAFETY: as above.
    let c = unsafe { L_shr_r(l, 12) };
    assert!(c as i16 == e::shr_round(l, 12) as i16);
}
#[kani::proof]
#[kani::solver(kissat)]
fn dec_mul32_16b() {
    let (l, n): (i32, i32) = (kani::any(), kani::any());
    assert!(d::mul32_16b(l, n) as i64 == (l as i64 * n as i16 as i64) >> 16);
}
