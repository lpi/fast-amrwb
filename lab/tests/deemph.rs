//! One step of the encoder's de-emphasis for all 2^32 pairs of sample and
//! memory, against the definition.
#![allow(clippy::precedence)]
use fast_amrwb::enc::filter::deemph2;

#[test]
fn a_step_is_the_definition_for_every_argument() {
    std::thread::scope(|s| {
        for t in 0..8i32 {
            s.spawn(move || {
                for y in (-32768 + t..32768).step_by(8) {
                    for x in -32768..32768i32 {
                        let want = (((x as i64) << 15) + 0x8000 + y as i64 * 44564 >> 16).clamp(-32768, 32767) as i16;
                        let (mut v, mut mem) = ([x as i16], y as i16);
                        deemph2(&mut v, &mut mem);
                        assert!(v[0] == want && mem == want, "x {x}, memory {y}: {} not {want}", v[0]);
                    }
                }
            });
        }
    });
}
