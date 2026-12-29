//! Every set of kernels that this CPU has against the scalar one, through the public interface:
//! all modes, DTX, lost, damaged and random frames, quiet and full-scale signals. (lab/ has the
//! same function by function, and with far more input.)
use fast_amrwb::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 24) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// 20 ms of one of several kinds of sound at a level of its own.
fn sound(r: &mut Rng) -> [i16; FRAME_SAMPLES] {
    let (kind, shift, period) = (r.below(6), r.below(12), 2 + r.below(300));
    let (mut phase, mut step, bend) = (r.next(), r.below(1 << 30), r.below(1 << 19));
    core::array::from_fn(|t| {
        let t = t as u32;
        phase = phase.wrapping_add(step);
        step += bend;
        let v = match kind {
            0 => r.next() as i16,
            1 => {
                if t % period < period / 2 {
                    32767
                } else {
                    -32768
                }
            }
            2 => {
                if t % period == 0 {
                    32767
                } else {
                    0
                }
            }
            3 => {
                if r.next() & 1 == 0 {
                    32767
                } else {
                    -32768
                }
            }
            4 => {
                if shift < 6 {
                    0
                } else {
                    i16::MAX
                }
            }
            // a sweep of a triangle
            _ => ((phase >> 15) as i32 - 65536).abs().min(65535).wrapping_sub(32768) as i16,
        };
        v >> shift
    })
}

#[test]
fn every_kernel_set_gives_what_the_scalar_one_gives() {
    let sets: Vec<_> = KernelSet::ALL.into_iter().filter(|&s| s.is_supported() && s != KernelSet::Scalar).collect();
    println!("compared with scalar: {:?}", sets.iter().map(|s| s.name()).collect::<Vec<_>>());
    for stream in 0..180u64 {
        let mut r = Rng((stream + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut encoders: Vec<_> = sets.iter().map(|&s| Encoder::with_kernels(s).unwrap()).collect();
        let mut decoders: Vec<_> = sets.iter().map(|&s| Decoder::with_kernels(s).unwrap()).collect();
        let (mut e, mut d) = (Encoder::with_kernels(KernelSet::Scalar).unwrap(), Decoder::with_kernels(KernelSet::Scalar).unwrap());
        let (mut mode, dtx) = (Mode::ALL[stream as usize % 9], stream / 9 % 2 == 1);
        d.set_resume(stream % 4 == 3);
        decoders.iter_mut().for_each(|d| d.set_resume(stream % 4 == 3));
        let (mut x, mut keep) = ([0; FRAME_SAMPLES], 0);
        for i in 0..120 {
            let at = || format!("stream {stream}, frame {i}, {mode:?}");
            if keep == 0 {
                keep = 1 + r.below(20);
                x = sound(&mut r);
            }
            keep -= 1;
            let mut f = [0; MAX_FRAME_BYTES];
            let n = e.encode(mode, dtx, &x, &mut f);
            for e in &mut encoders {
                let mut g = [0; MAX_FRAME_BYTES];
                assert_eq!((e.encode(mode, dtx, &x, &mut g), g), (n, f), "{}, encoder {}", at(), e.kernels().name());
            }
            let what = r.below(20);
            match what {
                // random speech, SID or anything else
                1 | 2 => {
                    f.iter_mut().for_each(|b| *b = r.next() as u8);
                }
                3 => f[0] &= !4,
                4 => f[1 + r.below(n as u32) as usize % (MAX_FRAME_BYTES - 1)] ^= 1 << r.below(8),
                _ => {}
            }
            let play = |d: &mut Decoder| {
                let mut y = [0; FRAME_SAMPLES];
                (if what == 0 { d.decode_lost(i % 2 == 0, &mut y) } else { d.decode(&f, &mut y).unwrap() }, y)
            };
            let want = play(&mut d);
            for d in &mut decoders {
                assert_eq!(play(d), want, "{}, decoder {}", at(), d.kernels().name());
            }
            if stream % 3 == 2 && r.below(10) == 0 {
                mode = Mode::ALL[r.below(9) as usize];
            }
        }
    }
}
