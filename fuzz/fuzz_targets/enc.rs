//! Any PCM, mode and DTX switch into the encoder: no panic, no overflow, the
//! SIMD kernels give what the scalar ones give, and the decoder plays it.
//!
//! Octet 0: bit 0 = DTX, bit 1 = serial format. Then a command per frame,
//! `pppp mmmm`: mode min(mmmm, 8), or 15 = reset; and a pattern.
#![no_main]
use fast_amrwb::dec::{Decoder, FRAME, STORAGE_MAX};
use fast_amrwb::enc::{Encoder, Format, OUT_MAX};
use fast_amrwb::simd::Simd;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&head, mut p)) = data.split_first() else { return };
    let serial = head & 2 != 0;
    let format = if serial { Format::Serial } else { Format::Storage };
    let mut e = [Simd::detect(), Simd::scalar()].map(|s| Encoder::with_simd(format, s));
    let mut d = Decoder::new();
    let mut x = [0i16; FRAME];
    let mut take = |n: usize| {
        let (a, b) = p.split_at(n.min(p.len()));
        p = b;
        a
    };
    for _ in 0..100 {
        let &[c] = take(1) else { break };
        if c & 15 == 15 {
            e.iter_mut().for_each(|e| e.reset());
        }
        let pat = c >> 4;
        let a = if matches!(pat, 4 | 5 | 8 | 9 | 11) { take(1).first().map_or(0, |&v| v as usize) } else { 0 };
        let rail = |up: bool| if up { 32767 } else { -32768 };
        match pat {
            1 | 2 => x.fill(rail(pat == 1)),
            3 => x.iter_mut().enumerate().for_each(|(i, x)| *x = rail(i & 1 == 0)),
            4 | 5 => x.iter_mut().enumerate().for_each(|(i, x)| *x = rail(i / (a + 1) & 1 == 0)),
            6 => x.fill(0),
            7 => {}
            8 => {
                let mut s = (a << 8) as u32 | take(1).first().map_or(0, |&v| v as u32) | 0x10000;
                for x in &mut x {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    *x = (s >> 16) as i16;
                }
            }
            9 => {
                x.fill(0);
                x[a] = rail(a & 1 == 0);
            }
            10 => {
                let b = take(40);
                x.iter_mut().enumerate().for_each(|(i, x)| *x = rail(b.get(i / 8).is_some_and(|v| v >> (i & 7) & 1 == 1)));
            }
            11 => x.iter_mut().enumerate().for_each(|(i, x)| *x = (0x8000 + i * (a * 256 + 1)) as i16),
            _ => {
                let b = take(2 * FRAME);
                let sh = if pat >= 12 { pat as u32 - 11 } else { 0 };
                for (i, x) in x.iter_mut().enumerate() {
                    let v = b.get(2 * i..2 * i + 2).map_or(0, |b| i16::from_le_bytes([b[0], b[1]]));
                    *x = ((v as i32) << sh).clamp(-32768, 32767) as i16;
                }
            }
        }
        let mut o = [[0u8; OUT_MAX]; 2];
        let n = [0, 1].map(|i| e[i].encode(c & 15, head & 1 == 1, &x, &mut o[i]));
        assert!(n[0] == n[1] && o[0][..n[0]] == o[1][..n[1]]);
        if !serial {
            let mut f = [0u8; STORAGE_MAX];
            f[..n[0]].copy_from_slice(&o[0][..n[0]]);
            d.decode(&f, &mut [0; FRAME]);
        }
    }
});
