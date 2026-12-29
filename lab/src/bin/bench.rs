//! This codec against the C libraries that people install: opencore-amr (decoder) and vo-amrwbenc
//! (encoder), as shared libraries through their own interface. scripts/bench.sh builds and runs it.
//!
//!   bench speed INPUT BUILD... [frames=N] [skip=N] [rounds=N] [modes=0,8] [paced]
//!   bench sequences DIR BUILD
//!
//! INPUT: the directory of the 3GPP sequences (all of T??.inp, one after the other) or files with 16 kHz
//! mono PCM. BUILD: NAME=DECODER.so,ENCODER.so for the C libraries, NAME=LIBRARY.so for this codec through its
//! own C interface, or NAME alone for the codec in this program.
//!
//! `speed`: one instance of each build codes the same frames. The builds take turns, a whole round of
//! all frames each, and another one starts every round. A frame's cost is its median over the rounds;
//! mean, p50 and p99 are over the frames. `paced`: every instance gets one frame every 20 ms and the
//! core sleeps in between. Cycles are those in user mode, from the CPU's own counter.
//!
//! `sequences`: how many of the 221 sequences a build codes and decodes as the reference does.
use fast_amrwb_lab::read_pcm;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

const RATES: [&str; 9] = ["6.60", "8.85", "12.65", "14.25", "15.85", "18.25", "19.85", "23.05", "23.85"];
type Pcm = [i16; 320];
type Frame = [u8; 61];

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
type New = unsafe extern "C" fn() -> *mut c_void;
type Exit = unsafe extern "C" fn(*mut c_void);
type Decode = unsafe extern "C" fn(*mut c_void, *const u8, *mut i16, c_int);
type Encode = unsafe extern "C" fn(*mut c_void, c_int, *const i16, *mut u8, c_int) -> c_int;

fn open(path: &str) -> *mut c_void {
    let name = CString::new(std::fs::canonicalize(path).unwrap_or_else(|e| panic!("{path}: {e}")).to_str().unwrap()).unwrap();
    // SAFETY: a library without anything of note to run when it is loaded; 2 = RTLD_NOW, the
    // names stay its own (RTLD_LOCAL is the default).
    let lib = unsafe { dlopen(name.as_ptr(), 2) };
    // SAFETY: dlerror returns a string after a failure.
    assert!(!lib.is_null(), "{}", unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy());
    lib
}
fn symbol(lib: *mut c_void, name: &CStr) -> *mut c_void {
    // SAFETY: a library that is never closed.
    let p = unsafe { dlsym(lib, name.as_ptr()) };
    assert!(!p.is_null(), "{name:?} is missing");
    p
}

/// The functions of dec_if.h and enc_if.h.
#[derive(Clone, Copy)]
struct C {
    dec: (New, Decode, Exit),
    enc: (New, Encode, Exit),
}
type FastNew = unsafe extern "C" fn(c_int) -> *mut c_void;
type FastDecode = unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut i16) -> c_int;
type FastEncode = unsafe extern "C" fn(*mut c_void, c_int, c_int, *const i16, *mut u8) -> c_int;
/// The functions of fast_amrwb.h.
#[derive(Clone, Copy)]
struct Fast {
    dec: (FastNew, FastDecode, Exit),
    enc: (FastNew, FastEncode, Exit),
}
enum Code {
    C(C),
    Fast(Fast),
    Here,
}
struct Build {
    name: String,
    code: Code,
}
impl Build {
    fn new(arg: &str) -> Self {
        let Some((name, libs)) = arg.split_once('=') else { return Self { name: arg.into(), code: Code::Here } };
        let Some((d, e)) = libs.split_once(',') else {
            let l = open(libs);
            // SAFETY: the types are those of the header.
            let f = unsafe {
                Fast {
                    dec: (
                        std::mem::transmute::<*mut c_void, FastNew>(symbol(l, c"fast_amrwb_decoder_new")),
                        std::mem::transmute::<*mut c_void, FastDecode>(symbol(l, c"fast_amrwb_decode")),
                        std::mem::transmute::<*mut c_void, Exit>(symbol(l, c"fast_amrwb_decoder_free")),
                    ),
                    enc: (
                        std::mem::transmute::<*mut c_void, FastNew>(symbol(l, c"fast_amrwb_encoder_new")),
                        std::mem::transmute::<*mut c_void, FastEncode>(symbol(l, c"fast_amrwb_encode")),
                        std::mem::transmute::<*mut c_void, Exit>(symbol(l, c"fast_amrwb_encoder_free")),
                    ),
                }
            };
            return Self { name: name.into(), code: Code::Fast(f) };
        };
        let (d, e) = (open(d), open(e));
        // SAFETY: the types are those of the libraries' headers.
        let c = unsafe {
            C {
                dec: (
                    std::mem::transmute::<*mut c_void, New>(symbol(d, c"D_IF_init")),
                    std::mem::transmute::<*mut c_void, Decode>(symbol(d, c"D_IF_decode")),
                    std::mem::transmute::<*mut c_void, Exit>(symbol(d, c"D_IF_exit")),
                ),
                enc: (
                    std::mem::transmute::<*mut c_void, New>(symbol(e, c"E_IF_init")),
                    std::mem::transmute::<*mut c_void, Encode>(symbol(e, c"E_IF_encode")),
                    std::mem::transmute::<*mut c_void, Exit>(symbol(e, c"E_IF_exit")),
                ),
            }
        };
        Self { name: name.into(), code: Code::C(c) }
    }
}
enum Encoder {
    C(C, *mut c_void),
    Fast(Fast, *mut c_void),
    Rust(Box<fast_amrwb::Encoder>),
}
impl Encoder {
    fn new(b: &Build) -> Self {
        match b.code {
            // SAFETY: no arguments; the state is freed in `drop`.
            Code::C(c) => Self::C(c, unsafe { c.enc.0() }),
            // SAFETY: 0 = the best kernels.
            Code::Fast(f) => Self::Fast(f, unsafe { f.enc.0(0) }),
            Code::Here => Self::Rust(Box::default()),
        }
    }
    #[inline(always)]
    fn run(&mut self, mode: u8, dtx: bool, x: &Pcm, f: &mut Frame) -> usize {
        match self {
            // SAFETY: 320 samples in, at most 61 octets out.
            Self::C(c, s) => unsafe { c.enc.1(*s, mode.into(), x.as_ptr(), f.as_mut_ptr(), dtx.into()) as usize },
            // SAFETY: as above.
            Self::Fast(c, s) => unsafe { c.enc.1(*s, mode.into(), dtx.into(), x.as_ptr(), f.as_mut_ptr()) as usize },
            Self::Rust(e) => e.encode(fast_amrwb::Mode::ALL[mode as usize], dtx, x, f),
        }
    }
}
impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: made by `new`.
        match self {
            Self::C(c, s) => unsafe { c.enc.2(*s) },
            Self::Fast(c, s) => unsafe { c.enc.2(*s) },
            Self::Rust(_) => {}
        }
    }
}
enum Decoder {
    C(C, *mut c_void),
    Fast(Fast, *mut c_void),
    Rust(Box<fast_amrwb::Decoder>),
}
impl Decoder {
    fn new(b: &Build) -> Self {
        match b.code {
            // SAFETY: as above.
            Code::C(c) => Self::C(c, unsafe { c.dec.0() }),
            // SAFETY: 0 = the best kernels.
            Code::Fast(f) => Self::Fast(f, unsafe { f.dec.0(0) }),
            Code::Here => Self::Rust(Box::default()),
        }
    }
    #[inline(always)]
    fn run(&mut self, f: &Frame, x: &mut Pcm) {
        match self {
            // SAFETY: a whole frame in, 320 samples out; 0 = a good frame.
            Self::C(c, s) => unsafe { c.dec.1(*s, f.as_ptr(), x.as_mut_ptr(), 0) },
            // SAFETY: as above.
            Self::Fast(c, s) => assert!(unsafe { c.dec.1(*s, f.as_ptr(), f.len(), x.as_mut_ptr()) } >= 0),
            Self::Rust(d) => {
                d.decode(f, x).unwrap();
            }
        }
    }
}
impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: made by `new`.
        match self {
            Self::C(c, s) => unsafe { c.dec.2(*s) },
            Self::Fast(c, s) => unsafe { c.dec.2(*s) },
            Self::Rust(_) => {}
        }
    }
}

#[cfg(target_os = "linux")]
mod clock {
    extern "C" {
        fn syscall(n: i64, ...) -> i64;
        fn read(fd: i32, b: *mut u64, n: usize) -> isize;
        fn clock_gettime(id: i32, t: *mut [i64; 2]) -> i32;
        fn clock_nanosleep(id: i32, flags: i32, t: *const [i64; 2], left: *mut [i64; 2]) -> i32;
    }
    /// Counts the cycles of this thread in user mode; -1 if that is not allowed.
    pub fn open() -> i32 {
        // perf_event_attr, 128 octets: type HARDWARE, config CPU_CYCLES, pinned, exclude_kernel, exclude_hv
        let mut a = [0u64; 16];
        a[0] = 128 << 32;
        a[5] = 1 << 2 | 1 << 5 | 1 << 6;
        let nr = if cfg!(target_arch = "aarch64") { 241 } else { 298 };
        // SAFETY: a valid attribute block; this thread, any CPU.
        unsafe { syscall(nr, a.as_ptr(), 0i64, -1i64, -1i64, 0i64) as i32 }
    }
    #[inline(always)]
    pub fn cycles(fd: i32) -> u64 {
        if fd < 0 {
            return 0;
        }
        let mut v = 0;
        // SAFETY: eight octets for the counter's value.
        let n = unsafe { read(fd, &mut v, 8) };
        assert!(n == 8, "the counter could not be scheduled");
        v
    }
    #[inline(always)]
    pub fn ns() -> u64 {
        let mut t = [0i64; 2];
        // SAFETY: a 64-bit timespec; 1 = CLOCK_MONOTONIC.
        unsafe { clock_gettime(1, &mut t) };
        t[0] as u64 * 1_000_000_000 + t[1] as u64
    }
    pub fn sleep_until(ns: u64) {
        let t = [(ns / 1_000_000_000) as i64, (ns % 1_000_000_000) as i64];
        // SAFETY: as above; 1 = TIMER_ABSTIME.
        while unsafe { clock_nanosleep(1, 1, &t, std::ptr::null_mut()) } != 0 {}
    }
}
#[cfg(not(target_os = "linux"))]
mod clock {
    pub fn open() -> i32 {
        -1
    }
    pub fn cycles(_: i32) -> u64 {
        0
    }
    pub fn ns() -> u64 {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
    pub fn sleep_until(t: u64) {
        std::thread::sleep(std::time::Duration::from_nanos(t.saturating_sub(ns())));
    }
}
use clock::{cycles, ns, sleep_until};

fn median(v: &mut [u32]) -> u32 {
    v.sort_unstable();
    v[v.len() / 2]
}
/// The time and the cycles of every frame in every round.
struct Times {
    fd: i32,
    /// What it takes to measure nothing.
    cost: [u32; 2],
    t: [Vec<Vec<u32>>; 2],
}
impl Times {
    fn new(fd: i32, cost: [u32; 2], frames: usize) -> Self {
        Self { fd, cost, t: [vec![Vec::new(); frames], vec![Vec::new(); frames]] }
    }
    #[inline(always)]
    fn take(fd: i32, f: impl FnOnce()) -> [u32; 2] {
        let c0 = cycles(fd);
        let n0 = ns();
        f();
        let n1 = ns();
        [(n1 - n0) as u32, (cycles(fd) - c0) as u32]
    }
    #[inline(always)]
    fn add(&mut self, frame: usize, keep: bool, f: impl FnOnce()) {
        let v = Self::take(self.fd, f);
        if keep {
            self.t[0][frame].push(v[0]);
            self.t[1][frame].push(v[1]);
        }
    }
    /// mean, p50, p99 in µs, mean cycles
    fn result(&mut self) -> [f64; 4] {
        let cost = self.cost;
        let mut m = [0, 1].map(|k| self.t[k].iter_mut().map(|v| median(v).saturating_sub(cost[k])).collect::<Vec<u32>>());
        let mean = |v: &[u32]| v.iter().map(|&v| f64::from(v)).sum::<f64>() / v.len() as f64;
        let (time, cycles) = (mean(&m[0]) / 1e3, mean(&m[1]));
        m[0].sort_unstable();
        let at = |p: usize| f64::from(m[0][m[0].len() * p / 100]) / 1e3;
        [time, at(50), at(99), cycles]
    }
}

fn speed(a: &[String]) {
    let get = |w: &str| a.iter().find_map(|x| x.strip_prefix(w));
    let num = |w: &str, d: usize| get(w).map_or(d, |v| v.parse().unwrap());
    let paced = a.iter().any(|x| x == "paced");
    let option = |x: &&String| ["frames=", "skip=", "rounds=", "modes="].iter().any(|o| x.starts_with(o)) || *x == "paced";
    let builds: Vec<Build> = a[1..].iter().filter(|x| !option(x)).map(|x| Build::new(x)).collect();
    let pcm = if Path::new(&a[0]).is_dir() {
        let mut m = BTreeMap::new();
        index(Path::new(&a[0]), &mut m);
        m.iter().filter(|(n, _)| n.starts_with('t') && n.len() == 7 && n.ends_with(".inp")).flat_map(|(_, p)| words(p)).collect()
    } else {
        read_pcm(&a[0])
    };
    let frames: Vec<&Pcm> = pcm.as_chunks::<320>().0.iter().skip(num("skip=", 0)).take(num("frames=", usize::MAX)).collect();
    let (n, k, rounds) = (frames.len(), builds.len(), num("rounds=", 15));
    let modes: Vec<u8> = get("modes=").map_or((0..9).collect(), |v| v.split(',').map(|m| m.parse().unwrap()).collect());

    let fd = clock::open();
    let mut nothing: Vec<[u32; 2]> = (0..4001).map(|_| Times::take(fd, || ())).collect();
    let cost = [0, 1].map(|i| median(&mut nothing.iter_mut().map(|v| v[i]).collect::<Vec<_>>()));
    println!(
        "{n} frames, {rounds} rounds, {}, kernels {}",
        if paced { "one frame every 20 ms" } else { "back to back" },
        fast_amrwb::KernelSet::detect().name()
    );
    println!("measuring nothing: {} ns, {} cycles (taken off){}", cost[0], cost[1], if fd < 0 { "; no cycle counter here" } else { "" });
    println!("\n| | kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles |\n|---|---|---|---|---|---|---|");
    let mut all: [Vec<Vec<[f64; 4]>>; 2] = [vec![], vec![]];
    for &mode in &modes {
        let mut coder = fast_amrwb::Encoder::new();
        let coded: Vec<Frame> = frames
            .iter()
            .map(|x| {
                let mut f = [0; 61];
                coder.encode(fast_amrwb::Mode::ALL[mode as usize], false, x, &mut f);
                f
            })
            .collect();
        let mut enc: Vec<_> = builds.iter().map(|b| (Encoder::new(b), Times::new(fd, cost, n))).collect();
        let mut dec: Vec<_> = builds.iter().map(|b| (Decoder::new(b), Times::new(fd, cost, n))).collect();
        let (mut f, mut y) = ([0; 61], [0; 320]);
        // the first round is warm-up
        let (mut due, slot) = (ns() + 1_000_000, 20_000_000 / (2 * k as u64));
        for round in 0..=rounds {
            let turn = |i: usize| (round + i) % k;
            if paced {
                for i in 0..n {
                    // one tick of 20 ms: each build has a place of its own for each of the two
                    for j in 0..k {
                        let (e, d) = (&mut enc[turn(j)], &mut dec[turn(j)]);
                        sleep_until(due);
                        e.1.add(i, round > 0, || {
                            std::hint::black_box(e.0.run(mode, false, frames[i], &mut f));
                        });
                        due += slot;
                        sleep_until(due);
                        d.1.add(i, round > 0, || d.0.run(&coded[i], std::hint::black_box(&mut y)));
                        due += slot;
                    }
                }
                continue;
            }
            for j in (0..k).map(turn) {
                let (e, t) = &mut enc[j];
                for (i, x) in frames.iter().enumerate() {
                    t.add(i, round > 0, || {
                        std::hint::black_box(e.run(mode, false, x, &mut f));
                    });
                }
            }
            for j in (0..k).map(turn) {
                let (d, t) = &mut dec[j];
                for (i, x) in coded.iter().enumerate() {
                    t.add(i, round > 0, || d.run(x, std::hint::black_box(&mut y)));
                }
            }
        }
        for (what, all) in all.iter_mut().enumerate() {
            let r: Vec<[f64; 4]> =
                if what == 0 { enc.iter_mut().map(|e| e.1.result()).collect() } else { dec.iter_mut().map(|d| d.1.result()).collect() };
            for (b, r) in builds.iter().zip(&r) {
                println!(
                    "| {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.0} |",
                    ["encode", "decode"][what],
                    RATES[mode as usize],
                    b.name,
                    r[0],
                    r[1],
                    r[2],
                    r[3]
                );
            }
            all.push(r);
        }
    }
    for (what, all) in all.iter().enumerate() {
        for (unit, m, digits) in [("mean µs per frame", 0, 2), ("mean cycles per frame", 3, 0)] {
            if m == 3 && fd < 0 {
                continue;
            }
            println!("\n{}, {unit}, and how many times that of `{}`:\n", ["Encoder", "Decoder"][what], builds[0].name);
            println!(
                "| kbit/s |{}",
                builds
                    .iter()
                    .enumerate()
                    .map(|(i, b)| if i == 0 { format!(" {} |", b.name) } else { format!(" {} | x |", b.name) })
                    .collect::<String>()
            );
            println!("|---|---|{}", "---|---|".repeat(k - 1));
            for (&mode, r) in modes.iter().zip(all) {
                let cells = r.iter().enumerate().map(|(i, v)| {
                    let v = v[m];
                    if i == 0 {
                        format!(" {v:.digits$} |")
                    } else {
                        format!(" {v:.digits$} | {:.3} |", v / r[0][m])
                    }
                });
                println!("| {} |{}", RATES[mode as usize], cells.collect::<String>());
            }
            let geo = (1..k).map(|i| format!(" | {:.3} |", (all.iter().map(|r| (r[i][m] / r[0][m]).ln()).sum::<f64>() / all.len() as f64).exp()));
            println!("| geometric mean | |{}", geo.collect::<String>());
        }
    }
}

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

/// The frames of a sequence in the storage format, from the encoder of this crate, after a look at
/// whether they are those of the reference (in the .cod file, which has the same bits as words).
fn reference(pcm: &[i16], cod: &[i16], modes: &[u8], dtx: bool) -> Vec<(usize, Frame)> {
    use fast_amrwb::enc::{Encoder, Format, OUT_MAX};
    let (mut serial, mut storage) = (Encoder::new(Format::Serial), Encoder::new(Format::Storage));
    let (mut words, mut v) = (Vec::new(), Vec::new());
    for (i, x) in pcm.as_chunks::<320>().0.iter().enumerate() {
        let mode = modes[i.min(modes.len() - 1)];
        let (mut b, mut f) = ([0; OUT_MAX], [0; 61]);
        let n = serial.encode(mode, dtx, x, &mut b);
        words.extend(b[..n].chunks_exact(2).map(|b| i16::from_ne_bytes([b[0], b[1]])));
        v.push((storage.encode_storage(mode, dtx, x, &mut f), f));
    }
    assert!(words == cod, "this encoder is not bit-exact itself");
    v
}
fn sequences(dir: &str, build: &Build) {
    let mut m = BTreeMap::new();
    index(Path::new(dir), &mut m);
    let (mut n, mut enc_bad, mut dec_bad) = (0, Vec::new(), Vec::new());
    for name in m.keys().filter_map(|n| n.strip_suffix(".cod")).filter(|n| !n.starts_with("sync")) {
        n += 1;
        let (base, modes) = match name.rsplit_once('_') {
            Some((b, rate)) => (b, vec![RATES.iter().position(|x| x.replace('.', "") == rate).expect("a mode") as u8]),
            None => (name, std::fs::read_to_string(&m[&format!("{name}.mod")]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect()),
        };
        let dtx = base.starts_with("dtx");
        let (pcm, out) = (words(&m[&format!("{base}.inp")]), words(&m[&format!("{name}.out")]));
        let want = reference(&pcm, &words(&m[&format!("{name}.cod")]), &modes, dtx);
        let (mut e, mut d) = (Encoder::new(build), Decoder::new(build));
        let (mut wrong, mut played) = (0, Vec::new());
        for (i, (x, w)) in pcm.as_chunks::<320>().0.iter().zip(&want).enumerate() {
            let (mut f, mut y) = ([0; 61], [0; 320]);
            let len = e.run(modes[i.min(modes.len() - 1)], dtx, x, &mut f);
            wrong += usize::from((len, f) != *w);
            d.run(&w.1, &mut y);
            played.extend(y);
        }
        if wrong > 0 {
            enc_bad.push(format!("{name} ({wrong} of {} frames)", want.len()));
        }
        if played != out {
            let frames = played.chunks(320).zip(out.chunks(320)).filter(|(a, b)| a != b).count();
            dec_bad.push(format!("{name} ({frames} of {} frames)", want.len()));
        }
    }
    assert_eq!(n, 221, "sequences in {dir}");
    println!("{}: of {n} sequences the encoder fails {}, the decoder {}", build.name, enc_bad.len(), dec_bad.len());
    println!("encoder: {}", enc_bad.join(", "));
    println!("decoder: {}", dec_bad.join(", "));
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("speed") if a.len() > 2 => speed(&a[1..]),
        Some("sequences") if a.len() == 3 => sequences(&a[1], &Build::new(&a[2])),
        _ => panic!("bench speed INPUT BUILD... | bench sequences DIR BUILD; see bench.rs"),
    }
}
