//! The codec, every kernel set that this CPU has against the scalar one (scripts/gate_cpu.sh).
//!
//!   cpugate corpus SPEECH[,SPEECH..]|- SCALE THREADS [DIGEST]    16 kHz mono, .wav or raw; -: synthetic
//!   cpugate sweeps [DIGEST]
mod corpus;
use fast_amrwb_lab::{loud, read_pcm, voice};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| a[i].parse().expect("a number");
    let ok = match a.first().map(String::as_str) {
        Some("corpus") => {
            let speech = if a[1] == "-" { voice(1, 60) } else { read_pcm(&a[1]) };
            corpus::run(&speech, &loud(&speech), n(2), n(3), a.get(4).map(String::as_str))
        }
        Some("sweeps") => corpus::sweeps(a.get(1).map(String::as_str)),
        _ => panic!("cpugate corpus|sweeps ..., see main.rs"),
    };
    std::process::exit(i32::from(!ok));
}
