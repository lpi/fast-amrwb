//! The fused low-band filters of the decoder against the C's formulas, one
//! filter after the other, on signals and memories that saturate everywhere.
use fast_amrwb::dec::kernels::*;
use fast_amrwb::dec::ops::*;
use fast_amrwb::simd::{Scalar, Simd};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as u32
    }
    fn i16(&mut self, sh: u32) -> i16 {
        self.next() as i16 >> sh
    }
}

fn deemphasis_32(hi: &[i16], lo: &[i16], y: &mut [i16; 64], mem: &mut i16) {
    let mut y1 = *mem as i64;
    for i in 0..64 {
        let x = shl32(deposit_h(hi[i]).wrapping_add((lo[i] as i32) << 4), 3);
        y1 = ((x as i64 + 0x4000 + y1 * 2 * (22282 >> 1)) >> 15).clamp(-32768, 32767);
        y[i] = y1 as i16;
    }
    *mem = y1 as i16;
}
fn highpass(x: &mut [i16; 64], m: &mut Hp, a: [i64; 2], b: i32, sh: u32, out: impl Fn(i32) -> (i32, i16)) {
    for v in x {
        let x2 = m.x1;
        m.x1 = m.x0;
        m.x0 = *v;
        let l = ((8192 + a[0] * m.y1 as i64 - a[1] * m.y2 as i64) >> sh) as i32;
        let l = l.wrapping_add(b * (m.x0 as i32 - 2 * m.x1 as i32 + x2 as i32));
        m.y2 = m.y1;
        (m.y1, *v) = out(l);
    }
}
fn reference(a: &[i16; 17], e: &[i32; 64], m: &mut LowBand) -> ([i16; 64], [i16; 64]) {
    let (mut hi, mut lo) = ([0i16; 80], [0i16; 80]);
    for i in 0..16 {
        (hi[i], lo[i]) = ((m.syn[i] >> 12) as i16, (m.syn[i] & 0xfff) as i16);
    }
    syn_filt_32_scaled(a, 0, e, &mut hi, &mut lo);
    m.syn = core::array::from_fn(|i| (hi[64 + i] as i32) << 12 | lo[64 + i] as i32);
    let mut y = [0i16; 64];
    deemphasis_32(&hi[16..], &lo[16..], &mut y, &mut m.deemph);
    highpass(&mut y, &mut m.hp50, [16211, 8021], 8106, 14, |l| {
        let l = shl32(l, 2);
        (l >> 1, shl1_round(l))
    });
    let mut z = y;
    highpass(&mut z, &mut m.hp400, [29280, 14160], 3660, 13, |l| (l >> 1, (l.wrapping_add(0x8000) >> 16) as i16));
    (y, z)
}

#[test]
fn low_band_is_the_c_filter_chain() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    for round in 0..20_000 {
        let mut a = [0i16; 17];
        a[0] = 4096;
        let sh = r.next() % 6;
        a[1..].iter_mut().for_each(|v| *v = r.i16(sh));
        // memories: anything the types and the saturations allow
        let hp = |r: &mut Rng| {
            let y = |r: &mut Rng| match r.next() % 4 {
                0 => i32::MAX >> 1,
                1 => i32::MIN >> 1,
                n => (r.next() as i32) >> (r.next() % 16 + n - 1),
            };
            Hp { y1: y(r), y2: y(r), x0: r.i16(0), x1: r.i16(0) }
        };
        let mut want = LowBand { syn: core::array::from_fn(|_| r.next() as i32 >> 4), deemph: r.i16(0), hp50: hp(&mut r), hp400: hp(&mut r) };
        let (mut got, mut simd) = (want, [want; 2]);
        // three subframes on end, so that the memories are also the filters' own
        for _ in 0..3 {
            let (level, q) = (r.next() % 16, r.next() % 10);
            let e: [i32; 64] = core::array::from_fn(|_| (r.i16(level) as i32) << q);
            let out = reference(&a, &e, &mut want);
            // the 24 samples before, and what becomes of all of them at 16 kHz
            let mut x = [0i16; 88];
            x[..24].iter_mut().for_each(|v| *v = r.i16(0));
            let past = x;
            x[24..].copy_from_slice(&out.0);
            let mut up = [0i16; 80];
            Scalar.up_samp(&mut up, &x);
            let out = (x, out.1, up);
            let mut o = (past, [0i16; 64], [0i16; 80]);
            Scalar.low_band(&a, &e, &mut got, &mut o.0, &mut o.1, &mut o.2);
            assert_eq!((want, out), (got, o), "round {round}");
            for (set, simd) in [Simd::detect(), Simd::plain_neon()].into_iter().zip(&mut simd) {
                #[cfg(target_arch = "aarch64")]
                if let Simd::Neon(k) = set {
                    let mut o = (past, [0i16; 64], [0i16; 80]);
                    k.low_band(&a, &e, simd, &mut o.0, &mut o.1, &mut o.2);
                    assert_eq!((want, out), (*simd, o), "round {round}, {}", set.name());
                }
                #[cfg(not(target_arch = "aarch64"))]
                let _ = (set, simd);
            }
        }
    }
}
