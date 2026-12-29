//! A fixed corpus of calls to the codec, made from numbers alone: random frames, PCM of many
//! kinds, loud PCM and speech, with losses, damage, DTX and mode switches.
//!
//! Each frame goes through the scalar kernels and through every set that this CPU has. The first
//! difference in octets, samples or return value ends the run. The digest is of what the scalar
//! kernels put out: for the same input it must never change.
use fast_amrwb::simd::Simd;
use fast_amrwb::{dec, enc};
use fast_amrwb_lab::{sweep, Pcm, Rng, OCTETS};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

fn fnv(h: &mut u64, b: &[u8]) {
    for &b in b {
        *h = (*h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
}
fn bytes(x: &[i16]) -> &[u8] {
    // SAFETY: plain integers, twice as many octets.
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, 2 * x.len()) }
}

const SETS: [&str; 3] = ["best", "no sve", "neon"];
fn sets() -> [Simd; 3] {
    [Simd::detect(), Simd::no_sve(), Simd::plain_neon()]
}

/// The scalar decoder and those with kernels.
struct Dec {
    b: dec::Decoder,
    c: [dec::Decoder; 3],
}
type Out = [i16; 320];
impl Dec {
    fn new() -> Box<Self> {
        Box::new(Self { b: dec::Decoder::with_simd(Simd::scalar()), c: sets().map(dec::Decoder::with_simd) })
    }
    fn check(h: &mut u64, rb: String, o: &Out, r: [(String, Out); 3]) -> Result<(), String> {
        fnv(h, bytes(o));
        fnv(h, rb.as_bytes());
        for ((rc, oc), k) in r.iter().zip(SETS) {
            if *rc != rb || oc != o {
                let at = o.iter().zip(oc).position(|(a, b)| a != b);
                return Err(format!("{k}: scalar {rb}, this {rc}, first sample {at:?}"));
            }
        }
        Ok(())
    }
    fn decode(&mut self, h: &mut u64, f: &[u8; 61]) -> Result<(), String> {
        let mut o = [0; 320];
        let r = format!("{:?}", self.b.decode(f, &mut o));
        let c = self.c.each_mut().map(|d| {
            let mut o = [1; 320];
            (format!("{:?}", d.decode(f, &mut o)), o)
        });
        Self::check(h, r, &o, c)
    }
    fn lost(&mut self, h: &mut u64, dtx: bool) -> Result<(), String> {
        let mut o = [0; 320];
        let r = format!("{:?}", self.b.lost(dtx, &mut o));
        let c = self.c.each_mut().map(|d| {
            let mut o = [1; 320];
            (format!("{:?}", d.lost(dtx, &mut o)), o)
        });
        Self::check(h, r, &o, c)
    }
    fn serial(&mut self, h: &mut u64, rx: i32, mode: u8, bits: &[i16]) -> Result<(), String> {
        let mut o = [0; 320];
        let r = format!("{:?}", self.b.decode_serial(dec::RxType::from_code(rx).unwrap(), mode, bits, &mut o));
        let c = self.c.each_mut().map(|d| {
            let mut o = [0; 320];
            (format!("{:?}", d.decode_serial(dec::RxType::from_code(rx).unwrap(), mode, bits, &mut o)), o)
        });
        Self::check(h, r, &o, c)
    }
    fn control(&mut self, reset: bool, resume: bool) {
        if reset {
            self.b.reset();
            self.c.iter_mut().for_each(|d| d.reset());
        } else {
            self.b.set_resume(resume);
            self.c.iter_mut().for_each(|d| d.set_resume(resume));
        }
    }
}

/// Frames of random kind and content, with every way to call the decoder.
fn dec_random(r: &mut Rng, h: &mut u64, n: usize) -> Result<(), (usize, String)> {
    let mut d = Dec::new();
    // some streams stay in one mode, some keep few bits set
    let one_mode = r.one_in(3).then(|| r.below(9) as u8);
    let sparse = r.below(4);
    let bad = [0, 3, 10, 50][r.below(4) as usize];
    for i in 0..n {
        let mut f = [0u8; 61];
        for b in &mut f {
            *b = r.u32() as u8;
            for _ in 0..sparse / 2 {
                *b &= r.u32() as u8;
            }
        }
        let res = match r.below(100) {
            0 => {
                d.control(true, false);
                Ok(())
            }
            1 => {
                d.control(false, r.one_in(2));
                Ok(())
            }
            2..=6 => d.lost(h, r.one_in(2)),
            7..=9 => {
                let bits: Vec<i16> = (0..r.below(500)).map(|_| if r.one_in(2) { 127 } else { -127 }).collect();
                d.serial(h, r.below(8) as i32, r.below(11) as u8, &bits)
            }
            _ => {
                let ft = match one_mode {
                    Some(m) if !r.one_in(20) => m,
                    _ => [r.below(16) as u8, r.below(10) as u8, 9][r.below(3) as usize],
                };
                let q = (r.below(100) >= bad) as u8;
                f[0] = ft << 3 | q << 2 | r.u32() as u8 & 0x83;
                d.decode(h, &f)
            }
        };
        res.map_err(|e| (i, e))?;
    }
    Ok(())
}

/// The encoder on PCM of many kinds, in one mode or switching, and the decoder
/// on what came out, with losses, damage and DTX gaps.
fn speech(r: &mut Rng, h: &mut u64, n: usize, pcm: &mut dyn FnMut(&mut Rng, &mut Out), job: usize) -> Result<(), (usize, String)> {
    let serial = r.one_in(5);
    let format = if serial { enc::Format::Serial } else { enc::Format::Storage };
    let mut b = Box::new(enc::Encoder::with_simd(format, Simd::scalar()));
    let mut c = Box::new(sets().map(|s| enc::Encoder::with_simd(format, s)));
    let mut d = Dec::new();
    // nine modes in turn, DTX every other job, and mode switches in a third
    let mut mode = (job % 9) as u8;
    let mut dtx = job / 9 % 2 == 1;
    let switches = job / 18 % 3 == 2;
    let loss = [0, 0, 5, 20][r.below(4) as usize];
    let damage = [0, 0, 2, 10][r.below(4) as usize];
    d.control(false, r.one_in(2));
    let mut in_dtx = false;
    for i in 0..n {
        if switches && r.one_in(6) {
            mode = r.below(10) as u8;
            dtx ^= r.one_in(8);
        }
        if r.one_in(3000) {
            b.reset();
            c.iter_mut().for_each(|e| e.reset());
        }
        let mut x = [0i16; 320];
        pcm(r, &mut x);
        let mut o = [0u8; enc::OUT_MAX];
        let len = b.encode(mode, dtx, &x, &mut o);
        fnv(h, &o[..len]);
        for (e, k) in c.iter_mut().zip(SETS) {
            let mut oc = [0u8; enc::OUT_MAX];
            let lc = e.encode(mode, dtx, &x, &mut oc);
            if lc != len || oc[..len] != o[..len] {
                let at = o[..len].iter().zip(&oc).position(|(a, b)| a != b);
                return Err((i, format!("encoder {k}: mode {mode} dtx {dtx}, {len} and {lc} octets, first {at:?}")));
            }
        }
        if serial {
            continue;
        }
        let mut f = [0u8; 61];
        f[..len].copy_from_slice(&o[..len]);
        let res = if r.below(100) < loss {
            d.lost(h, in_dtx)
        } else {
            in_dtx = o[0] >> 3 & 15 >= 9;
            if r.below(100) < damage {
                let ft = (f[0] >> 3 & 15) as usize;
                for _ in 0..1 + r.below(8) {
                    let at = 8 + r.below(8 * OCTETS[ft].max(1) as u32) as usize;
                    f[at / 8] ^= 1 << (at % 8);
                }
                f[0] ^= (r.one_in(2) as u8) << 2;
            }
            d.decode(h, &f)
        };
        res.map_err(|e| (i, format!("decoder: mode {mode}, {e}")))?;
    }
    Ok(())
}

/// 216 jobs times `scale`. True if all are the same and the digest is `want`, if one is given.
pub fn run(sp: &[i16], loud: &[i16], scale: usize, threads: usize, want: Option<&str>) -> bool {
    let jobs = 216 * scale;
    let (next, frames, failed, digest) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false), AtomicU64::new(0));
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let j = next.fetch_add(1, Relaxed);
                if j >= jobs || failed.load(Relaxed) {
                    break;
                }
                let mut r = Rng::new(j as u64 + 1);
                let mut h = 0xcbf2_9ce4_8422_2325 ^ j as u64;
                // of four jobs: random decoder frames, PCM of all kinds, loud, speech
                let (n, what, res) = match j % 4 {
                    0 => (1500, "random frames", dec_random(&mut r, &mut h, 1500)),
                    1 => {
                        let mut p = Pcm::new(sp.to_vec());
                        (500, "mixed PCM", speech(&mut r, &mut h, 500, &mut |r, x| p.next(r, x), j / 4))
                    }
                    k => {
                        let src = if k == 2 { loud } else { sp };
                        let mut at = r.below((src.len() - 320 * 501) as u32) as usize;
                        let g = if k == 2 { [1.0, 1.5, 4.0][r.below(3) as usize] } else { [1.0, 1.0, 0.1, 3.0][r.below(4) as usize] };
                        let mut next = |_: &mut Rng, x: &mut Out| {
                            for (x, &v) in x.iter_mut().zip(&src[at..]) {
                                *x = (v as f32 * g) as i16;
                            }
                            at += 320;
                        };
                        (500, if k == 2 { "loud PCM" } else { "speech" }, speech(&mut r, &mut h, 500, &mut next, j / 4))
                    }
                };
                frames.fetch_add(n, Relaxed);
                digest.fetch_add(h, Relaxed);
                if let Err((i, e)) = res {
                    println!("DIFFERENT job {j} ({what}) frame {i}: {e}");
                    failed.store(true, Relaxed);
                }
            });
        }
    });
    let digest = format!("{:016x}", digest.load(Relaxed));
    let same = !failed.load(Relaxed);
    let ok = same && want.is_none_or(|w| w == digest);
    let result = if !same {
        "FAILED"
    } else if !ok {
        "OTHER DIGEST"
    } else {
        "SAME"
    };
    println!(
        "{result}: kernels {}, {jobs} jobs, {} frames, digest {digest}, {:.0} s",
        Simd::detect().name(),
        frames.load(Relaxed),
        t0.elapsed().as_secs_f32()
    );
    ok
}

/// Encoders that start on sweeps of full scale, 200 in each mode: some 3 % of them get to the paths for sums
/// that may saturate (`norm_corr_loud`), which speech does once in ten thousand frames, however loud.
pub fn sweeps(want: Option<&str>) -> bool {
    let (mut h, mut frames) = (0xcbf2_9ce4_8422_2325, 0);
    for j in 0..1800 {
        let mut r = Rng::new(0x10D + j);
        let (mode, x) = ((j % 9) as u8, sweep(&mut r));
        let mut b = Box::new(enc::Encoder::with_simd(enc::Format::Storage, Simd::scalar()));
        let mut c = Box::new(sets().map(|s| enc::Encoder::with_simd(enc::Format::Storage, s)));
        for f in x.as_chunks::<320>().0 {
            let mut o = [0u8; enc::OUT_MAX];
            let n = b.encode(mode, false, f, &mut o);
            fnv(&mut h, &o[..n]);
            frames += 1;
            for (e, k) in c.iter_mut().zip(SETS) {
                let mut oc = [0u8; enc::OUT_MAX];
                if e.encode(mode, false, f, &mut oc) != n || oc != o {
                    println!("DIFFERENT sweep {j}, mode {mode}, encoder {k}");
                    return false;
                }
            }
        }
    }
    let digest = format!("{h:016x}");
    let ok = want.is_none_or(|w| w == digest);
    println!("{}: kernels {}, 1800 sweeps, {frames} frames, digest {digest}", if ok { "SAME" } else { "OTHER DIGEST" }, Simd::detect().name());
    ok
}
