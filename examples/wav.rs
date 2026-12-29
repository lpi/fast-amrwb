//! Encodes a WAV file, decodes it again and writes what a listener hears.
//!
//!   cargo run --release --example wav -- IN.wav OUT.wav [MODE] [dtx] [KERNELS] [FILE.awb]
//!
//! IN.wav: 16 kHz, mono, 16 bits. MODE: 0 (6.60 kbit/s) to 8 (23.85), 2 if not given. KERNELS:
//! scalar, neon, neon+i8mm, neon+i8mm+sve, avx2; the best if not given. FILE.awb: keeps the
//! encoded frames too, in the file format of RFC 4867 that other players read.
use fast_amrwb::{Decoder, Encoder, KernelSet, Mode, FRAME_SAMPLES, MAX_FRAME_BYTES, SAMPLE_RATE};
use std::error::Error;

/// The samples of a WAV file, if it is of the kind the codec takes.
fn read_wav(path: &str) -> Result<Vec<i16>, Box<dyn Error>> {
    let b = std::fs::read(path)?;
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let (mut at, mut format) = (12, None);
    while let Some(head) = b.get(at..at + 8) {
        let len = u32::from_le_bytes(head[4..].try_into()?) as usize;
        let body = &b[at + 8..b.len().min((at + 8).saturating_add(len))];
        match &head[..4] {
            b"fmt " if body.len() >= 16 => {
                let word = |i| u16::from_le_bytes([body[i], body[i + 1]]);
                format = Some((word(2), u32::from_le_bytes(body[4..8].try_into()?), word(14)));
            }
            b"data" => {
                return match format {
                    Some((1, SAMPLE_RATE, 16)) => Ok(body.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()),
                    f => Err(format!("needs 1 channel, 16000 Hz, 16 bits; this has {f:?}").into()),
                }
            }
            _ => {}
        }
        at = (at + 8).saturating_add(len).saturating_add(len % 2);
    }
    Err("no samples in the file".into())
}
fn write_wav(path: &str, pcm: &[i16]) -> std::io::Result<()> {
    let len = 2 * pcm.len() as u32;
    let mut b = Vec::with_capacity(44 + len as usize);
    b.extend(b"RIFF");
    b.extend((36 + len).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend([1u16, 1].iter().flat_map(|v| v.to_le_bytes()));
    b.extend([SAMPLE_RATE, 2 * SAMPLE_RATE].iter().flat_map(|v| v.to_le_bytes()));
    b.extend([2u16, 16].iter().flat_map(|v| v.to_le_bytes()));
    b.extend(b"data");
    b.extend(len.to_le_bytes());
    b.extend(pcm.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(path, b)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, options @ ..] = &args[..] else {
        return Err("usage: wav IN.wav OUT.wav [MODE] [dtx] [KERNELS] [FILE.awb]".into());
    };
    let (mut mode, mut dtx, mut kernels, mut awb) = (Mode::Kbps12_65, false, KernelSet::detect(), None);
    for o in options {
        if o == "dtx" {
            dtx = true;
        } else if let Some(k) = KernelSet::from_name(o) {
            kernels = k;
        } else if let Some(m) = o.parse().ok().and_then(Mode::from_index) {
            mode = m;
        } else if o.ends_with(".awb") {
            awb = Some(o);
        } else {
            return Err(format!("unknown option {o}").into());
        }
    }
    let no_kernels = || format!("this CPU cannot run the kernels {}", kernels.name());
    let mut encoder = Encoder::with_kernels(kernels).ok_or_else(no_kernels)?;
    let mut decoder = Decoder::with_kernels(kernels).ok_or_else(no_kernels)?;

    let pcm = read_wav(input)?;
    let (mut coded, mut heard) = (b"#!AMR-WB\n".to_vec(), Vec::with_capacity(pcm.len() + FRAME_SAMPLES));
    for part in pcm.chunks(FRAME_SAMPLES) {
        // silence behind the end of the last frame
        let mut frame = [0; FRAME_SAMPLES];
        frame[..part.len()].copy_from_slice(part);
        let mut bits = [0; MAX_FRAME_BYTES];
        let len = encoder.encode(mode, dtx, &frame, &mut bits);
        coded.extend(&bits[..len]);
        decoder.decode(&bits[..len], &mut frame)?;
        heard.extend(frame);
    }
    if let Some(path) = awb {
        std::fs::write(path, &coded)?;
    }
    write_wav(output, &heard)?;
    let seconds = heard.len() as f64 / SAMPLE_RATE as f64;
    println!("{seconds:.2} s, {} bit/s, kernels {}: {} octets", mode.bit_rate(), kernels.name(), coded.len());
    Ok(())
}
