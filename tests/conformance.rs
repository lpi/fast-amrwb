//! The 3GPP TS 26.174 test sequences, bit-exact, with every set of kernels that this CPU has: every
//! .inp through the encoder against its .cod, every .cod through the decoder against its .out, and
//! the same way in the storage format. All nine modes, mode switching and DTX.
//!
//! The sequences are not in the repository:
//!   scripts/fetch_vectors.sh vectors && AMRWB_VECTORS=$PWD/vectors cargo test --release --test conformance
use fast_amrwb::dec::{Decoder, RxType, MODE_BITS, STORAGE_MAX};
use fast_amrwb::enc::{Encoder, Format, OUT_MAX};
use fast_amrwb::simd::Simd;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

const MODES: [&str; 9] = ["660", "885", "1265", "1425", "1585", "1825", "1985", "2305", "2385"];

/// Every file below `dir`, by lower-case name.
fn index(dir: &Path, m: &mut BTreeMap<String, PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            index(&p, m);
        } else {
            m.insert(p.file_name().unwrap().to_string_lossy().to_lowercase(), p);
        }
    }
}
fn words(p: &Path) -> Vec<i16> {
    std::fs::read(p).unwrap().chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

struct Case {
    name: String,
    pcm: Vec<i16>,
    cod: Vec<i16>,
    out: Vec<i16>,
    modes: Vec<u8>,
    dtx: bool,
}
impl Case {
    fn new(name: &str, m: &BTreeMap<String, PathBuf>) -> Self {
        let (base, modes) = match name.rsplit_once('_') {
            Some((b, rate)) => (b, vec![MODES.iter().position(|x| *x == rate).expect("a mode") as u8]),
            None => (name, std::fs::read_to_string(&m[&format!("{name}.mod")]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect()),
        };
        let file = |n: String| words(&m[&n]);
        Self {
            name: name.into(),
            pcm: file(format!("{base}.inp")),
            cod: file(format!("{name}.cod")),
            out: file(format!("{name}.out")),
            modes,
            dtx: base.starts_with("dtx"),
        }
    }
    /// What is not bit-exact with these kernels.
    fn run(&self, simd: Simd) -> Vec<String> {
        let mut serial = Encoder::with_simd(Format::Serial, simd);
        let mut storage = Encoder::with_simd(Format::Storage, simd);
        let mut dec = Decoder::with_simd(simd);
        let (mut cod, mut played) = (Vec::new(), Vec::new());
        for (i, x) in self.pcm.chunks_exact(320).enumerate() {
            let (mode, x) = (self.modes[i.min(self.modes.len() - 1)], x.try_into().unwrap());
            let mut b = [0; OUT_MAX];
            let n = serial.encode(mode, self.dtx, x, &mut b);
            cod.extend(b[..n].chunks_exact(2).map(|b| i16::from_ne_bytes([b[0], b[1]])));
            let (mut f, mut y) = ([0; STORAGE_MAX], [0; 320]);
            storage.encode_storage(mode, self.dtx, x, &mut f);
            dec.decode(&f, &mut y);
            played.extend(y);
        }
        let (mut dec, mut out, mut i) = (Decoder::with_simd(simd), Vec::new(), 0);
        while i + 3 <= self.cod.len() {
            let (tx, mode) = (self.cod[i + 1] as usize, self.cod[i + 2]);
            let bits = MODE_BITS[if tx == 0 { mode as usize } else { 9 }];
            let rx = [RxType::SpeechGood, RxType::SidFirst, RxType::SidUpdate, RxType::NoData][tx];
            let mut y = [0; 320];
            dec.decode_serial(rx, mode as u8, &self.cod[i + 3..i + 3 + bits], &mut y).unwrap();
            out.extend(y);
            i += 3 + bits;
        }
        [("encoder", cod == self.cod), ("decoder", out == self.out), ("storage format", played == self.out)]
            .into_iter()
            .filter(|r| !r.1)
            .map(|r| format!("{} {}: {}", self.name, simd.name(), r.0))
            .collect()
    }
}

#[test]
fn all_3gpp_sequences_are_bit_exact() {
    let Some(dir) = std::env::var_os("AMRWB_VECTORS") else {
        eprintln!("SKIPPED: AMRWB_VECTORS is not set (scripts/fetch_vectors.sh)");
        return;
    };
    let mut m = BTreeMap::new();
    index(Path::new(&dir), &mut m);
    // sync*: the bit and frame synchronisation of a link, not the codec
    let names: Vec<&str> = m.keys().filter_map(|n| n.strip_suffix(".cod")).filter(|n| !n.starts_with("sync")).collect();
    assert_eq!(names.len(), 221, "sequences in {}", dir.display());
    let mut sets: Vec<Simd> = Vec::new();
    for s in [Simd::scalar(), Simd::plain_neon(), Simd::no_sve(), Simd::detect()] {
        if sets.iter().all(|t| t.name() != s.name()) {
            sets.push(s);
        }
    }
    let (next, frames, bad) = (AtomicUsize::new(0), AtomicUsize::new(0), Mutex::new(Vec::new()));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            s.spawn(|| {
                while let Some(name) = names.get(next.fetch_add(1, Relaxed)) {
                    let case = Case::new(name, &m);
                    frames.fetch_add(case.pcm.len() / 320, Relaxed);
                    for &set in &sets {
                        bad.lock().unwrap().extend(case.run(set));
                    }
                }
            });
        }
    });
    let bad = bad.into_inner().unwrap();
    println!(
        "{} sequences, {} frames, kernels {:?}, {} not bit-exact",
        names.len(),
        frames.into_inner(),
        sets.iter().map(|s| s.name()).collect::<Vec<_>>(),
        bad.len()
    );
    assert!(bad.is_empty(), "{bad:#?}");
}
