//! The two divisions for all 2^32 arguments: the one kind of operator the solver
//! behind src/proofs.rs cannot do. For 0 <= a < b both are the quotient in Q15,
//! as `div_s` of 3GPP TS 26.173 defines it. The reference stops on everything
//! else but a = b; there each side has the value its callers count on.
use fast_amrwb::{dec, enc};

#[test]
fn divisions_are_the_q15_quotient_for_every_argument() {
    std::thread::scope(|s| {
        for t in 0..8i32 {
            s.spawn(move || {
                for a in (-32768 + t..32768).step_by(8).map(|a| a as i16) {
                    for b in i16::MIN..=i16::MAX {
                        let (d, e) = (dec::ops::div(a, b), enc::ops::div(a, b));
                        if 0 <= a && a < b {
                            let (n, b, q) = ((a as i64) << 15, b as i64, d as i64);
                            assert!(d == e && q * b <= n && n < (q + 1) * b, "{a} / {b}: decoder {d}, encoder {e}");
                        } else {
                            assert_eq!(d, if a == b && a > 0 { 32767 } else { 0 }, "decoder {a} / {b}");
                            assert_eq!(e, 32767, "encoder {a} / {b}");
                        }
                    }
                }
            });
        }
    });
}
