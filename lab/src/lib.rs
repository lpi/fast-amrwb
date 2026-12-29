//! Input for the tools: random numbers and PCM of many kinds.

#[cfg(kani)]
mod proofs;

/// xorshift64*
#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn u32(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        self.u32() % n
    }
    pub fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }
}

/// Octets of a storage-format frame after the ToC, per frame type.
pub const OCTETS: [usize; 16] = [17, 23, 32, 36, 40, 46, 50, 58, 60, 5, 0, 0, 0, 0, 0, 0];

/// sin(2 pi x) for x >= 0, within 1e-6, from sums and products alone: the same bits on every
/// machine, which the sine of the C library does not promise.
pub fn sine(x: f64) -> f64 {
    let x = x % 1.0;
    let (x, sign) = if x < 0.5 { (x, 1.0) } else { (x - 0.5, -1.0) };
    let x = (if x > 0.25 { 0.5 - x } else { x }) * std::f64::consts::TAU;
    let q = x * x;
    sign * x * (1.0 - q / 6.0 * (1.0 - q / 20.0 * (1.0 - q / 42.0 * (1.0 - q / 72.0 * (1.0 - q / 110.0)))))
}

/// PCM of many kinds, 20 ms at a time: speech-like, tones, noise, rails, DC,
/// silence, alternating extremes, bursts.
pub struct Pcm {
    kind: u32,
    left: u32,
    amp: i32,
    ph: [f64; 4],
    fr: [f64; 4],
    speech: Vec<i16>,
    pos: usize,
}
impl Pcm {
    pub fn new(speech: Vec<i16>) -> Self {
        Self { kind: 0, left: 0, amp: 0, ph: [0.0; 4], fr: [0.0; 4], speech, pos: 0 }
    }
    pub fn next(&mut self, r: &mut Rng, out: &mut [i16; 320]) {
        if self.left == 0 {
            let long = r.one_in(4);
            self.left = 1 + r.below(if long { 120 } else { 25 });
            self.kind = r.below(16);
            self.amp = 1i32 << r.below(16);
            for f in &mut self.fr {
                *f = (r.below(7900) + 20) as f64 / 16000.0;
            }
            if self.speech.len() > 320 {
                self.pos = r.below((self.speech.len() - 320) as u32) as usize;
            }
        }
        self.left -= 1;
        let a = self.amp;
        let clip = |v: i32| v.clamp(-32768, 32767) as i16;
        match self.kind {
            0..=5 if !self.speech.is_empty() => {
                for v in out.iter_mut() {
                    *v = self.speech[self.pos];
                    self.pos = (self.pos + 1) % self.speech.len();
                }
                if self.kind >= 4 {
                    // over- or under-driven
                    let g = if self.kind == 4 { 8 } else { 1 };
                    let d = if self.kind == 4 { 1 } else { 64 };
                    out.iter_mut().for_each(|v| *v = clip(*v as i32 * g / d));
                }
            }
            6 | 7 | 0 | 1 => {
                for v in out.iter_mut() {
                    let mut s = 0.0;
                    for (p, f) in self.ph.iter_mut().zip(&self.fr) {
                        *p = (*p + f) % 1.0;
                        s += sine(*p);
                    }
                    *v = clip((s * a as f64 / 2.0) as i32);
                }
            }
            8 | 2 => out.iter_mut().for_each(|v| *v = clip((r.u32() as i16 as i32 * a) >> 14)),
            9 | 3 => out.iter_mut().for_each(|v| *v = if r.u32() & 1 == 0 { 32767 } else { -32768 }),
            10 => out.fill(clip(if r.one_in(8) { -a } else { a })),
            11 => out.fill(if a & 0x5555 != 0 { 32767 } else { -32768 }),
            12 => out.fill(if r.one_in(3) { 8 } else { 0 }), // 8 = encoder homing frame
            13 => {
                let p = 1 + (a as usize & 63);
                out.iter_mut().enumerate().for_each(|(i, v)| *v = if i / p % 2 == 0 { 32767 } else { -32768 })
            }
            14 => out.iter_mut().for_each(|v| *v = if r.one_in(40) { clip(if r.u32() & 1 == 0 { a } else { -a }) } else { 0 }),
            _ => {
                let c = r.below(320) as usize;
                out.iter_mut().enumerate().for_each(|(i, v)| *v = if i < c { 0 } else { r.u32() as i16 })
            }
        }
    }
}

/// `speech` driven far into clipping.
pub fn loud(speech: &[i16]) -> Vec<i16> {
    let peak = speech.iter().map(|v| v.unsigned_abs()).max().unwrap_or(1).max(1);
    speech.iter().map(|&v| (f64::from(v) * 8.0 * 32767.0 / f64::from(peak)) as i16).collect()
}

/// A sweep of full scale, 160 ms, after up to 44 ms of a constant one.
pub fn sweep(r: &mut Rng) -> Vec<i16> {
    let mut x = vec![i16::MAX; r.below(700) as usize];
    let (mut f, up) = (f64::from(300 + r.below(4000)), f64::from(r.below(40_000)) / 16_000.0);
    let mut phase = f64::from(r.below(1000)) / 1000.0;
    while x.len() % 320 != 0 || x.len() < 2560 {
        x.push((32767.0 * sine(phase)) as i16);
        phase += f / 16_000.0;
        f += up;
    }
    x
}

/// 16 kHz mono from .wav files or from raw little-endian samples, one after the other.
pub fn read_pcm(paths: &str) -> Vec<i16> {
    let mut x = Vec::new();
    for p in paths.split(',') {
        let b = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let data = if b.starts_with(b"RIFF") { wav(&b).unwrap_or_else(|| panic!("{p}: no 16-bit data")) } else { &b[..] };
        x.extend(data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])));
    }
    x
}

/// The `data` chunk.
fn wav(b: &[u8]) -> Option<&[u8]> {
    let mut at = 12;
    loop {
        let n = u32::from_le_bytes(b.get(at + 4..at + 8)?.try_into().ok()?) as usize;
        let body = &b[at + 8..b.len().min(at + 8 + n)];
        if &b[at..at + 4] == b"data" {
            return Some(body);
        }
        at += 8 + n + n % 2;
    }
}

/// Something like a voice, `seconds` of it, from numbers alone: pulses of a varying pitch or
/// noise through three resonances that change with every sound, and pauses.
pub fn voice(seed: u64, seconds: usize) -> Vec<i16> {
    let mut r = Rng::new(seed);
    let mut x = Vec::with_capacity(16_000 * seconds);
    let (mut y, mut phase, mut pitch) = ([[0f64; 2]; 3], 0.0, 120.0);
    while x.len() < 16_000 * seconds {
        let len = 800 + r.below(3200);
        // of ten sounds six are voiced, two are noise, two are silent
        let kind = r.below(10);
        let formants = [250 + r.below(600), 800 + r.below(1600), 2300 + r.below(3500)].map(|f| f as f64 / 16_000.0);
        let radius = [0.985, 0.975, 0.95];
        let level = f64::from(300 + r.below(2700));
        let glide = f64::from(r.below(41)) - 20.0;
        for t in 0..len {
            // 10 ms in and out
            let edge = f64::from(t.min(len - t).min(160)) / 160.0;
            let hiss = f64::from(r.u32() as i16) / 32768.0;
            phase += (pitch + glide * f64::from(t) / f64::from(len)) / 16_000.0;
            let pulse = if phase >= 1.0 {
                phase -= 1.0;
                6.0
            } else {
                0.0
            };
            let source = match kind {
                0..=5 => pulse + 0.02 * hiss,
                6 | 7 => 0.3 * hiss,
                _ => 0.0,
            };
            let mut out = 0.0;
            for ((y, f), rad) in y.iter_mut().zip(formants).zip(radius) {
                let v = source + 2.0 * rad * sine(f + 0.25) * y[0] - rad * rad * y[1];
                *y = [v, y[0]];
                out += v;
            }
            x.push((out * edge * level + 4.0 * hiss).clamp(-32768.0, 32767.0) as i16);
        }
        pitch = (pitch + glide + f64::from(r.below(21)) - 10.0).clamp(80.0, 260.0);
    }
    x.truncate(16_000 * seconds);
    x
}
