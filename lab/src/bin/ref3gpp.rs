//! Rust against the 3GPP TS 26.173 reference (ref3gpp/build.sh).
//!   ref3gpp cmd FILE...                 *.cmd streams (tests/fixes.rs writes some)
//!   ref3gpp dec SEED FRAMES SPEECH.pcm  random and damaged streams
//!   ref3gpp enc SEED FRAMES SPEECH.pcm  the encoder, any PCM, mode and DTX
//!   ref3gpp pcm MODE DTX FILE.pcm...    the encoder over whole files
//!   ref3gpp golden FILE...              digests of the reference's output, for
//!                                       tests/fixes.rs: of *.cmd, or of *.pcm in
//!                                       nine modes without and with DTX
//! With SAVE=DIR the encoder's input up to a difference is kept there.
//! Goes on after a difference with the next stream; exit status 1 if any.
use fast_amrwb::{dec, enc};
use fast_amrwb_lab::{read_pcm, Pcm, Rng, OCTETS};

extern "C" {
    fn g3s_dec_new() -> *mut u8;
    fn g3s_dec_free(p: *mut u8);
    fn g3s_dec_frame(p: *mut u8, f: *const u8, len: usize, out: *mut i16) -> i32;
    fn g3s_enc_new() -> *mut u8;
    fn g3s_enc_free(p: *mut u8);
    fn g3s_enc_frame(p: *mut u8, mode: i32, dtx: i32, pcm: *const i16, out: *mut u8) -> i32;
}

#[derive(Default)]
struct Tally {
    streams: u64,
    frames: u64,
    differ: u64,
    /// The reference gave up (abort in its division): no oracle from there on.
    gave_up: u64,
}

/// One pair of decoders; false once they differ or the reference gave up.
struct Dec {
    r: *mut u8,
    n: Box<dec::Decoder>,
    k: usize,
}
impl Dec {
    fn new() -> Self {
        // SAFETY: allocates and initialises.
        Self { r: unsafe { g3s_dec_new() }, n: Box::new(dec::Decoder::new()), k: 0 }
    }
    fn frame(&mut self, name: &str, f: &[u8; 61], t: &mut Tally) -> bool {
        let (mut x, mut y) = ([0i16; 320], [0i16; 320]);
        let ft = f[0] >> 3 & 15;
        // SAFETY: the frame has the octets of its type, out 320 samples.
        let a = unsafe { g3s_dec_frame(self.r, f.as_ptr(), 1 + OCTETS[ft as usize], x.as_mut_ptr()) };
        let b = self.n.decode(f, &mut y) as i32;
        self.k += 1;
        t.frames += 1;
        if a < 0 {
            t.gave_up += 1;
            return false;
        }
        if a != b || x != y {
            let d: Vec<i32> = x.iter().zip(&y).map(|(a, b)| (*a as i32 - *b as i32).abs()).filter(|&d| d > 0).collect();
            let e = |v: &[i16]| v.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
            println!(
                "{name}: frame {} type {ft}: rx type 3GPP {a} Rust {b}; {} samples differ, by up to {:?}; energy 3GPP {} Rust {}",
                self.k,
                d.len(),
                d.iter().max(),
                e(&x),
                e(&y)
            );
            t.differ += 1;
            return false;
        }
        true
    }
}
impl Drop for Dec {
    fn drop(&mut self) {
        // SAFETY: made by g3s_dec_new.
        unsafe { g3s_dec_free(self.r) }
    }
}

/// The storage frames of a *.cmd stream: `000qffff` with quality bit and type, then the data.
fn commands(data: &[u8]) -> Vec<[u8; 61]> {
    let (mut v, mut p) = (Vec::new(), 0);
    while p < data.len() {
        let (ft, q) = (data[p] & 15, data[p] >> 4 & 1);
        p += 1;
        let have = OCTETS[ft as usize].min(data.len() - p);
        let mut f = [0u8; 61];
        f[0] = ft << 3 | q << 2;
        f[1..1 + have].copy_from_slice(&data[p..p + have]);
        p += have;
        v.push(f);
    }
    v
}
fn replay(name: &str, data: &[u8], t: &mut Tally) {
    let mut d = Dec::new();
    t.streams += 1;
    for f in commands(data) {
        if !d.frame(name, &f, t) {
            return;
        }
    }
}

fn decode_random(seed: u64, frames: u64, speech: &[i16], t: &mut Tally) {
    while t.frames < frames {
        let s = seed.wrapping_mul(1_000_003).wrapping_add(t.streams);
        let mut r = Rng::new(s);
        let r = &mut r;
        let (mut d, mut e, mut pcm) = (Dec::new(), Box::new(enc::Encoder::new(enc::Format::Storage)), Pcm::new(speech.to_vec()));
        t.streams += 1;
        let mut mode = r.below(9) as u8;
        let dtx = !r.one_in(3);
        let (p_loss, p_hit, p_odd) = ([5, 20, 1000][r.below(3) as usize], [4, 30, 1000][r.below(3) as usize], [6, 40, 1000][r.below(3) as usize]);
        let (mut lost, mut sid) = (0, false);
        let garbage = r.one_in(4);
        for _ in 0..50 + r.below(400) {
            if r.one_in(60) {
                mode = r.below(9) as u8;
            }
            let mut x = [0i16; 320];
            pcm.next(r, &mut x);
            let (mut f, mut b) = ([0u8; 61], [0u8; enc::OUT_MAX]);
            let n = e.encode(mode, dtx, &x, &mut b);
            f[..n].copy_from_slice(&b[..n]);
            if garbage {
                f[1..].iter_mut().for_each(|b| *b = r.u32() as u8);
            }
            if r.one_in(p_loss) {
                let long = r.one_in(20);
                lost = 1 + r.below(if long { 90 } else { 7 });
            }
            if lost > 0 {
                lost -= 1;
                f = [0; 61];
                f[0] = if sid { 15 } else { 14 } << 3 | 4;
            } else if r.one_in(p_odd) {
                f[0] = (r.below(16) as u8) << 3 | (r.one_in(2) as u8) << 2;
                f[1..].iter_mut().for_each(|b| *b = r.u32() as u8);
            } else if r.one_in(p_hit) {
                for _ in 0..1 + r.below(20) {
                    let b = 8 + r.below(480) as usize;
                    f[b / 8] ^= 1 << (b % 8);
                }
                if r.one_in(3) {
                    f[0] &= !4;
                }
            }
            let ft = f[0] >> 3 & 15;
            f[1 + OCTETS[ft as usize]..].fill(0);
            sid = ft == 9 || (sid && ft >= 14);
            if !d.frame(&format!("seed {s}"), &f, t) {
                break;
            }
        }
    }
}

/// FNV-1a over the octets, as in tests/fixes.rs.
fn fnv(h: &mut u64, b: &[u8]) {
    for &b in b {
        *h = (*h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
}
fn golden(name: &str, data: &[u8], dtx: bool) {
    let mut h = 0xcbf2_9ce4_8422_2325;
    let mut n = 0;
    if name.ends_with(".pcm") {
        for mode in 0..9 {
            // SAFETY: as in encode().
            let r = unsafe { g3s_enc_new() };
            for f in data.chunks_exact(640) {
                let x: Vec<i16> = f.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
                let mut b = [0u8; 64];
                // SAFETY: as in encode().
                let l = unsafe { g3s_enc_frame(r, mode, dtx as i32, x.as_ptr(), b.as_mut_ptr()) };
                fnv(&mut h, &b[..l as usize]);
                n += 1;
            }
            // SAFETY: made by g3s_enc_new.
            unsafe { g3s_enc_free(r) };
        }
    } else {
        // SAFETY: as in Dec.
        let r = unsafe { g3s_dec_new() };
        for f in commands(data) {
            let mut x = [0i16; 320];
            // SAFETY: as in Dec::frame.
            assert!(unsafe { g3s_dec_frame(r, f.as_ptr(), 1 + OCTETS[(f[0] >> 3 & 15) as usize], x.as_mut_ptr()) } >= 0);
            x.iter().for_each(|v| fnv(&mut h, &v.to_le_bytes()));
            n += 1;
        }
        // SAFETY: made by g3s_dec_new.
        unsafe { g3s_dec_free(r) };
    }
    println!("{name}{} {n} {h:#018x}", if dtx { " DTX" } else { "" });
}

/// One pair of encoders over `next`; stops at the first difference.
fn encode(name: &str, t: &mut Tally, mut next: impl FnMut(u64, &mut [i16; 320]) -> Option<(u8, bool)>) {
    // SAFETY: allocates and initialises.
    let r = unsafe { g3s_enc_new() };
    let mut n = Box::new(enc::Encoder::new(enc::Format::Storage));
    let (mut pcm, mut a, mut b) = ([0i16; 320], [0u8; 64], [0u8; enc::OUT_MAX]);
    t.streams += 1;
    let mut i = 0;
    let mut heard = Vec::new();
    while let Some((mode, dtx)) = next(i, &mut pcm) {
        // SAFETY: 320 samples in, at most 61 octets out.
        let la = unsafe { g3s_enc_frame(r, mode as i32, dtx as i32, pcm.as_ptr(), a.as_mut_ptr()) };
        let lb = n.encode(mode, dtx, &pcm, &mut b);
        heard.extend(pcm.iter().flat_map(|v| v.to_le_bytes()));
        t.frames += 1;
        if la < 0 {
            t.gave_up += 1;
            break;
        }
        if a[..la as usize] != b[..lb] {
            println!(
                "{name}: frame {i} mode {mode} dtx {dtx}: {la} octets, Rust {lb}, first difference at {:?}\n  3GPP {:02x?}\n  Rust {:02x?}",
                a.iter().zip(&b).position(|(a, b)| a != b),
                &a[..la as usize],
                &b[..lb]
            );
            if let Some(d) = std::env::var_os("SAVE") {
                std::fs::write(std::path::Path::new(&d).join(name.replace([' ', '/'], "_") + ".pcm"), &heard).unwrap();
            }
            t.differ += 1;
            break;
        }
        i += 1;
    }
    // SAFETY: made by g3s_enc_new.
    unsafe { g3s_enc_free(r) }
}

fn encode_random(seed: u64, frames: u64, speech: &[i16], t: &mut Tally) {
    while t.frames < frames {
        let s = seed.wrapping_mul(1_000_003).wrapping_add(t.streams);
        let mut r = Rng::new(s);
        let mut pcm = Pcm::new(speech.to_vec());
        let (mut mode, mut dtx, len) = (r.below(9) as u8, r.one_in(2), 50 + r.below(700) as u64);
        encode(&format!("seed {s}"), t, |i, x| {
            if r.one_in(100) {
                mode = r.below(9) as u8;
            }
            if r.one_in(300) {
                dtx = !dtx;
            }
            pcm.next(&mut r, x);
            (i < len).then_some((mode, dtx))
        });
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut t = Tally::default();
    let num = |i: usize| a[i].parse::<u64>().unwrap();
    match a[0].as_str() {
        "cmd" => a[1..].iter().for_each(|f| replay(f, &std::fs::read(f).unwrap(), &mut t)),
        "golden" => {
            for f in &a[1..] {
                let data = std::fs::read(f).unwrap();
                golden(f, &data, false);
                if f.ends_with(".pcm") {
                    golden(f, &data, true);
                }
            }
            return;
        }
        "dec" => decode_random(num(1), num(2), &read_pcm(&a[3]), &mut t),
        "enc" => encode_random(num(1), num(2), &read_pcm(&a[3]), &mut t),
        _ => {
            for f in &a[3..] {
                let x = read_pcm(f);
                encode(&format!("{f} mode {} dtx {}", a[1], a[2]), &mut t, |i, p| {
                    p.copy_from_slice(x.get(i as usize * 320..)?.get(..320)?);
                    Some((num(1) as u8, num(2) != 0))
                });
            }
        }
    }
    println!("{}: {} streams, {} frames, {} differ from 3GPP, reference gave up in {}", a[0], t.streams, t.frames, t.differ, t.gave_up);
    std::process::exit((t.differ > 0) as i32);
}
