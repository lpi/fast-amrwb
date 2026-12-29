//! Any calls into the decoder: no panic, no overflow, and the SIMD kernels
//! give what the scalar ones give.
//!
//! One command per call:
//!   0ppqffff + data   storage frame of type ffff, Q = q; data as long as the
//!                     type has it, zeros if the input ends
//!   10tttttx          a lost frame, inside DTX if x; ttttt = 1, 2: a serial
//!                     frame of the type and mode in the next two octets
//!   110....x reset    111....x resume on or off
#![no_main]
use fast_amrwb::dec::{Decoder, RxType, FRAME, STORAGE_MAX};
use fast_amrwb::simd::Simd;
use libfuzzer_sys::fuzz_target;

const OCTETS: [usize; 16] = [17, 23, 32, 36, 40, 46, 50, 58, 60, 5, 0, 0, 0, 0, 0, 0];

fuzz_target!(|data: &[u8]| {
    let mut d = [Simd::detect(), Simd::scalar()].map(Decoder::with_simd);
    let mut out = [[0i16; FRAME]; 2];
    let mut p = data;
    let mut take = |n: usize| {
        let (a, b) = p.split_at(n.min(p.len()));
        p = b;
        a
    };
    for _ in 0..400 {
        let &[c] = take(1) else { break };
        match c >> 5 {
            0..=3 => {
                let ft = c & 15;
                let mut f = [0u8; STORAGE_MAX];
                f[0] = ft << 3 | (c >> 4 & 1) << 2 | (c & 0x40) << 1 | (c >> 5 & 3);
                let b = take(OCTETS[ft as usize]);
                f[1..1 + b.len()].copy_from_slice(b);
                let t = [0, 1].map(|i| d[i].decode(&f, &mut out[i]));
                assert_eq!(t[0], t[1]);
            }
            4 | 5 if c >> 1 & 31 == 1 || c >> 1 & 31 == 2 => {
                let &[ft, mode] = take(2) else { break };
                let bits: Vec<i16> = take(60).iter().flat_map(|b| (0..8).map(move |i| if b >> i & 1 == 1 { 127 } else { -127 })).collect();
                // -1..=8: one below and one above the range too
                let Some(ft) = RxType::from_code(ft as i32 % 10 - 1) else { continue };
                let t = [0, 1].map(|i| d[i].decode_serial(ft, mode % 12, &bits, &mut out[i]));
                assert!(t[0] == t[1] && t[0].is_ok() == (mode % 12 <= 9));
            }
            4 | 5 => {
                let t = [0, 1].map(|i| d[i].lost(c & 1 == 1, &mut out[i]));
                assert_eq!(t[0], t[1]);
            }
            6 => d.iter_mut().for_each(|d| d.reset()),
            _ => d.iter_mut().for_each(|d| d.set_resume(c & 1 == 1)),
        }
        assert_eq!(out[0], out[1]);
    }
});
