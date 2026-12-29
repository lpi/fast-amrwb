//! Function by function, on inputs that a coded signal hardly ever reaches:
//! every kernel with a SIMD version against its scalar twin, and with the
//! feature `ref3gpp` the recursive filters, which have a fast path for quiet
//! signals and no twin, against the 3GPP reference. fuzz_kernels SEED ROUNDS [nosve]
#![allow(clippy::precedence)]
use fast_amrwb::dec::kernels::{HighMem, Hp, LowBand, LowOut, M16K};
use fast_amrwb::enc::filter::{HighPass, HpWsp};
use fast_amrwb::enc::high::{HighBand as _, Low};
use fast_amrwb::enc::target::*;
use fast_amrwb::enc::vq_first::*;
use fast_amrwb::enc::{code, codebook::*, front::*, gain::*, isf, kernels::*, lags::*, lpc::*, pitch::*, vad::Bank};
use fast_amrwb::simd::{Scalar, Simd};
use fast_amrwb_lab::Rng;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (seed, rounds): (u64, u64) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    // `nosve` behind the rounds: the kernels of a CPU without SVE in place of the best
    let simd = if a.get(3).is_some_and(|a| a == "nosve") { Simd::no_sve() } else { Simd::detect() };
    #[cfg(target_arch = "aarch64")]
    let best = simd.name();
    #[cfg(target_arch = "aarch64")]
    for (i, simd) in [simd, Simd::plain_neon()].into_iter().enumerate() {
        if let Simd::Neon(k) = simd {
            if i == 0 || simd.name() != best {
                let n = kernels(k, seed, rounds);
                println!("{}: {rounds} rounds of {n} functions equal to scalar", simd.name());
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Simd::Avx2(k) = simd {
        let n = kernels(k, seed, rounds);
        println!("{}: {rounds} rounds of {n} functions equal to scalar", simd.name());
    }
    if let Simd::Scalar(_) = simd {
        println!("no SIMD on this CPU: nothing to compare with scalar");
    }
    #[cfg(feature = "ref3gpp")]
    println!("filters: {rounds} rounds of {} functions equal to 3GPP", g3::filters(seed, rounds));
}

/// Values of one kind, `n` of them. Kinds: any size at random, full scale,
/// rails, one size, sparse, constant.
fn sig(r: &mut Rng, x: &mut [i16]) {
    let kind = r.below(9);
    let sh = r.below(15);
    let c = r.u32() as i16;
    for v in x {
        let u = r.u32() as i16;
        *v = match kind {
            0 | 1 => u >> sh,
            2 => u,
            3 => {
                if u & 1 == 0 {
                    32767
                } else {
                    -32768
                }
            }
            4 => {
                if u & 1 == 0 {
                    32767 >> sh
                } else {
                    -(32767 >> sh)
                }
            }
            5 => {
                if u & 31 == 0 {
                    r.u32() as i16
                } else {
                    0
                }
            }
            6 => c,
            7 => u >> (u as u32 & 15),
            _ => (u >> 2) + 24000 * (1 - 2 * (c & 1)).signum() * ((u >> 2) != 0) as i16 / 2,
        };
    }
}
fn arr<const N: usize>(r: &mut Rng) -> [i16; N] {
    let mut x = [0; N];
    sig(r, &mut x);
    x
}
/// Autocorrelations from reflection coefficients, some about 0 or almost 1, or
/// from poles that lie together.
fn corr_of(r: &mut Rng) -> [(i16, i16); 17] {
    let mut k = [0f64; 17];
    if r.one_in(2) {
        let (tiny, wild) = (r.below(20) as i32, r.below(20) as i32);
        k = core::array::from_fn(|_| {
            let v = r.u32() as i32 as f64 / 2f64.powi(31);
            [v, v * 2f64.powi(-tiny), v.signum() * (1.0 - v.abs() * 2f64.powi(-wild))][r.below(3) as usize]
        });
    } else {
        let (n, rho) = (1 + r.below(16) as usize, 1.0 - 2f64.powf(-(r.below(80) as f64) / 10.0));
        let rho = if r.one_in(2) { rho } else { -rho };
        let mut a = [0f64; 17];
        a[0] = 1.0;
        for i in 1..=n {
            for j in (1..=i).rev() {
                a[j] += rho * a[j - 1];
            }
        }
        for i in (1..=n).rev() {
            k[i] = a[i];
            let b = a;
            for j in 1..i {
                a[j] = (b[j] - k[i] * b[i - j]) / (1.0 - k[i] * k[i]);
            }
        }
    }
    if r.one_in(4) {
        // found by search: a sum with r that leaves 32 bits, from coefficients that
        // fit, and the other way round, a coefficient of the last row that does
        let far = [
            [0.9402, -0.8927, 0.8446, -0.8222, 0.8124, -0.3349, 0.0502, -0.3418, 0.7407, -0.8047, 0.7598, -0.3209, 0.375, -0.3448, 0.7875, 0.1049],
            [-0.8932, 0.8678, -0.8971, 0.9576, -0.928, 0.9705, -0.9306, 0.9405, -0.9995, 0.9962, 0.8464, -0.8823, 0.9366, -0.8016, 0.7568, 0.6356],
            [0.897, 0.8919, 0.9044, 0.8917, 0.9033, 0.892, 0.9053, 0.9995, -0.9992, 0.9989, 0.7944, 0.9954, -0.1751, 0.9921, 0.9995, 0.9652],
        ][r.below(3) as usize];
        let (less, flip) = (r.below(1000) as f64 / 10000.0, r.one_in(2));
        for (i, v) in far.iter().enumerate() {
            let v = v * (1.0 - less) + r.below(100) as f64 / 1e6;
            k[i + 1] = if flip && i % 2 == 0 { -v } else { v };
        }
    }
    let (mut a, mut c, mut e) = ([0f64; 17], [0f64; 17], 1.0);
    c[0] = 1.0;
    for i in 1..17 {
        c[i] = -k[i] * e - (1..i).map(|j| a[j] * c[i - j]).sum::<f64>();
        let b = a;
        for j in 1..i {
            a[j] = b[j] + k[i] * b[i - j];
        }
        a[i] = k[i];
        e *= 1.0 - k[i] * k[i];
    }
    let r0 = (0x4000 + r.below(0x4000) as i32) << 16;
    c.map(|c| {
        let v = (c * r0 as f64) as i32;
        ((v >> 16) as i16, ((v & 0xffff) >> 1) as i16)
    })
}
/// Filter taps, sometimes with the usual a[0] and a sum near 2.
fn filt<const N: usize>(r: &mut Rng) -> [i16; N] {
    let mut a: [i16; N] = arr(r);
    if r.one_in(2) {
        a[0] = 4096;
        let sh = r.below(5) + 1;
        a[1..].iter_mut().for_each(|v| *v >>= sh);
    }
    a
}
/// The samples that make the sum over the taps as large as it gets.
fn aligned(r: &mut Rng, a: &[i16], x: &mut [i16]) {
    if r.one_in(3) {
        let n = x.len();
        for (j, &a) in a.iter().enumerate() {
            let flip = r.one_in(12);
            x[n - 1 - j] = if (a < 0) ^ flip { -32768 } else { 32767 };
        }
    }
}
/// Samples of one size with the signs that make one output of the taps `c` as large
/// as it gets: a sum just below, at or above 2^30, half scale, or full scale.
fn at_limit(r: &mut Rng, c: &[i16], x: &mut [i16]) {
    let l1: i32 = c.iter().map(|&c| (c as i32).abs()).sum();
    let size = match r.below(4) {
        0 => 16382 + r.below(4) as i32,
        1 => 32768,
        _ => (1 << 30) / l1.max(1) + r.below(3) as i32 - 1,
    };
    let end = r.below(x.len() as u32) as usize;
    let flip = r.one_in(2);
    for (i, x) in x.iter_mut().enumerate() {
        let c = if end >= i { c.get(end - i).copied().unwrap_or(1) } else { r.u32() as i16 };
        *x = (if (c < 0) ^ flip { -size } else { size }).clamp(-32768, 32767) as i16;
    }
}
/// Values of which two, `step` apart, add up to 32766..=32769 in size.
fn pairs_at_limit<const N: usize>(r: &mut Rng, step: usize) -> [i16; N] {
    let sh = r.below(12);
    let mut x: [i16; N] = core::array::from_fn(|_| r.u32() as i16 >> 2 >> sh);
    let (i, neg) = (r.below((N - step) as u32) as usize, r.one_in(2));
    let (a, sum) = (r.below(32769) as i32, 32766 + r.below(4) as i32);
    for (i, v) in [(i, a), (i + step, (sum - a).max(0))] {
        x[i] = (if neg { -v } else { v }).clamp(-32768, 32767) as i16;
    }
    x
}
fn check<T: PartialEq + std::fmt::Debug>(what: &str, seed: u64, round: u64, want: T, got: T) {
    if want != got {
        println!("MISMATCH {what} seed {seed} round {round}\n want {want:?}\n got  {got:?}");
        std::process::exit(1);
    }
}

/// One codebook of each kind.
struct Books {
    b2: Book<2, 128>,
    b3: Book<3, 384>,
    b4: Book<4, 512>,
    b5: Book<5, 640>,
    b7: Book<7, 448>,
    first7: First<7>,
    first9: First<9>,
}
impl Books {
    fn new(r: &mut Rng) -> Self {
        fn book<const N: usize, const LEN: usize>(r: &mut Rng) -> Book<N, LEN> {
            Book::new(Box::leak(Box::new(arr(r))))
        }
        /// Of values up to 1023, the entries in any order; coarse ones for ties.
        fn first<const N: usize>(r: &mut Rng) -> First<N> {
            let (sh, step) = (6 + r.below(4), r.below(7));
            let rows: Vec<i16> = (0..256 * N).map(|_| r.u32() as i16 >> sh >> step << step).collect();
            let mut order: [u8; 256] = core::array::from_fn(|i| i as u8);
            (1..256).for_each(|i| order.swap(i, r.below(i as u32 + 1) as usize));
            First::new(rows.leak(), &order)
        }
        Self { b2: book(r), b3: book(r), b4: book(r), b5: book(r), b7: book(r), first7: first(r), first9: first(r) }
    }
}

#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
/// 1/A(z) with random pole pairs inside the unit circle, as many as Q12 can hold.
fn near_circle(r: &mut Rng) -> [i16; 17] {
    let mut a = [0f64; 17];
    a[0] = 1.0;
    for _ in 0..8 {
        let (d, w) = (0.5 + r.below(480) as f64 / 1000.0, r.below(3142) as f64 / 1000.0);
        let mut b = a;
        for i in 0..17 {
            b[i] += if i > 0 { -2.0 * d * w.cos() * a[i - 1] } else { 0.0 } + if i > 1 { d * d * a[i - 2] } else { 0.0 };
        }
        if b.iter().any(|v| v.abs() >= 7.99) {
            break;
        }
        a = b;
    }
    a.map(|v| (v * 4096.0).round() as i16)
}

/// A filter whose sum and difference polynomials have chosen roots on the unit
/// circle: in turns, or two of them changed over, so that they are not. Or many
/// that are not three intervals of the search grid apart.
fn from_roots(r: &mut Rng) -> [i16; 17] {
    let mut w: [f64; 15] = core::array::from_fn(|i| (i as f64 + 0.6 + r.below(900) as f64 / 1000.0) / 16.0);
    let mut of = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
    if r.one_in(3) {
        w = core::array::from_fn(|i| (i as f64 + 1.0 + r.below(100) as f64 / 1000.0) / 16.0);
    }
    if r.one_in(3) {
        let mut at = 0.0;
        w = core::array::from_fn(|_| {
            at += if r.one_in(2) { r.below(300) as f64 / 10000.0 } else { 0.03 + r.below(900) as f64 / 10000.0 };
            at
        });
        w = w.map(|w| w * (0.995 / at).min(1.0));
    }
    for _ in 0..r.below(3) {
        of.swap(r.below(15) as usize, r.below(15) as usize);
    }
    let mut f = [[0f64; 17]; 2];
    (f[0][0], f[1][0], f[1][2]) = (1.0, 1.0, -1.0);
    for (w, p) in w.into_iter().zip(of) {
        let (g, c) = (f[p], 2.0 * (std::f64::consts::PI * w).cos());
        for i in 1..17 {
            f[p][i] = g[i] - c * g[i - 1] + if i > 1 { g[i - 2] } else { 0.0 };
        }
    }
    core::array::from_fn(|i| ((f[0][i] + f[1][i]) * 2048.0).round() as i16)
}

/// A filter, a memory at the rail and an excitation with which 1/A(z) in 28 bits gives
/// about 2^32 first. The C goes on with the lower 32 bits. What follows looks harmless
/// if the three outputs behind it are made of the whole number instead.
fn wraps(r: &mut Rng) -> Option<([i16; 17], [i32; 16], [i32; 64])> {
    let mut a = [0i16; 17];
    a[0] = 4096;
    let sign = |r: &mut Rng| 1 - 2 * r.below(2) as i32;
    // three times about 2: 2^32 times these is not far from 0 in the lower 32 bits
    (1..17).for_each(|k| a[k] = (sign(r) * (8180 - r.below(400) as i32 + if k < 4 { 212 } else { 0 })) as i16);
    let up = sign(r);
    let mut y = [0i64; 80];
    (0..16).for_each(|i| y[i] = -(up * a[16 - i].signum() as i32) as i64 * ((1 << 27) - 1 - r.below(1 << 19) as i64));
    let mut e = [0i32; 64];
    for n in 0..64 {
        let rest = -(1..17).map(|k| a[k] as i64 * y[16 + n - k]).sum::<i64>();
        let aim = r.below(1 << 20) as i64 - (1 << 19) + (((rest >> 12) + (1 << 31)) >> 32 << 32);
        e[n] = i32::try_from(((aim << 12) - rest) >> 11).ok()?;
        y[16 + n] = (((e[n] as i64) << 11) + rest) >> 12;
        if n % 4 == 3 {
            y[13 + n..17 + n].iter_mut().for_each(|y| *y = *y as i32 as i64);
        }
    }
    Some((a, core::array::from_fn(|i| y[i] as i32), e))
}

/// For the encoder's low band without a filter: outputs of 1/A(z) on the limit of 2^27 and
/// next to it, a de-emphasis on the limit of 16 bits or past it, and a 50 Hz filter whose
/// first output is on its limit of 2^29.
fn low_rail(r: &mut Rng) -> (Low, [i32; 64]) {
    let mut near = |v: i32| (v + r.below(7) as i32 - 3) * if r.one_in(2) { -1 } else { 1 };
    let hp50 = HighPass { y1: 0, y2: near(1 << 28) & !1, x0: near(16000) as i16, x1: near(16000) as i16 };
    let mut low = Low { deemph: near(16000) as i16, hp50, ..Low::INIT };
    let top = [near(1 << 29), near(1 << 28), near(1 << 24)];
    let kind = r.below(4);
    let e = core::array::from_fn(|_| match kind {
        0 => (r.u32() as i32) >> (6 + r.below(4)),
        // twice the output
        1 if r.one_in(32) => ((1 << 28) + r.below(9) as i32 - 4) * if r.one_in(2) { -1 } else { 1 },
        1 => (r.u32() as i32) >> (3 + r.below(8)),
        // the de-emphasis next to 32768 at once, from a memory of 0
        2 => ((1 << 24) + r.below(2048) as i32 - 1024) * if r.one_in(2) { -1 } else { 1 },
        _ => (r.u32() as i32) >> (8 + r.below(16)),
    });
    if kind == 2 {
        low.deemph = 0;
    }
    // the first input of the 50 Hz filter, and the memory that brings its output to `top`
    let y = (((e[0] as i64 >> 1 << 7) + 0x4000 + low.deemph as i64 * 22282) >> 15).clamp(-32768, 32767);
    let d = y - 2 * low.hp50.x0 as i64 + low.hp50.x1 as i64;
    let y1 = (((top[r.below(3) as usize] as i64 - 8106 * d) << 14) + 8021 * low.hp50.y2 as i64) / 16211;
    low.hp50.y1 = y1.clamp(-(1 << 30), (1 << 30) - 1) as i32 & !1;
    (low, e)
}

type LowFrame<'a> = &'a mut dyn FnMut([[i16; 17]; 4], [[i16; 64]; 4], [i16; 4], LowBand, [i16; 24 + 256]);
/// The low band of a frame: any filters, or stable ones with an excitation that
/// brings a filter memory or an output close to 16 bits, or past them.
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
fn low_frame(r: &mut Rng, run: LowFrame) {
    let mut past = [0i16; 24 + 256];
    sig(r, &mut past[..24]);
    let q: [i16; 4] = core::array::from_fn(|_| r.below(9) as i16);
    let stable = !r.one_in(4);
    let a: [[i16; 17]; 4] = core::array::from_fn(|_| if stable { near_circle(r) } else { filt(r) });
    let mut e = [[0i16; 64]; 4];
    e.iter_mut().for_each(|e| sig(r, e));
    let sh = r.below(16);
    let y = |r: &mut Rng, bits: u32| (r.u32() as i32 >> (32 - bits)) >> sh >> r.below(3);
    let hp = |r: &mut Rng, bits: u32| {
        let odd = r.one_in(20) as i32;
        Hp { y1: y(r, bits) & !1 | odd, y2: y(r, bits) & !1, x0: y(r, 16) as i16, x1: y(r, 16) as i16 }
    };
    let mut m = LowBand { syn: core::array::from_fn(|_| y(r, 28)), deemph: y(r, 16) as i16, hp50: hp(r, 31), hp400: hp(r, 31) };
    if stable && r.one_in(2) {
        // as loud as it gets with everything in range: the memories of the filters
        // themselves, then an input that just about fits (or just about does not)
        m = LowBand::INIT;
        let fits = |sh: u32| {
            let (mut m, mut o) = (m, (LowOut { o50: past, ..LowOut::ZERO }, [0i16; 320]));
            Scalar.low_frame(&a, &e.map(|e| e.map(|v| v >> sh)), &q, &mut m, &mut o.0, &mut o.1, &mut 0);
            !o.0.o50[24..].iter().any(|&v| v == 32767 || v == -32768)
        };
        let sh = (0..16).find(|&sh| fits(sh)).unwrap_or(15);
        e = e.map(|e| e.map(|v| v >> sh.saturating_sub(r.below(2))));
    }
    if r.one_in(4) {
        // the 400 Hz filter alone past its range, or just not
        m.hp400.y1 = ((1 << 30) - 1 - (r.u32() as i32 >> 1 & 0xffff)) * if r.one_in(2) { 1 } else { -1 };
        m.hp400.y2 = (m.hp400.y1 as i64 * (100 - r.below(120) as i64) / 100) as i32;
    }
    run(a, e, q, m, past);

    // One of the three filters behind 1/A(z) right at its limit or next to it with its
    // first output, from a state that makes it so; from there on it decays.
    let mut unit = [0i16; 17];
    unit[0] = 4096;
    let mut e = [[0i16; 64]; 4];
    let mut m = LowBand::INIT;
    let (sign, off) = (1 - 2 * r.below(2) as i64, r.below(7) as i64 - 3);
    let y1 = |r: &mut Rng, t: i64| t - r.below(50) as i64;
    match r.below(3) {
        0 => {
            let (t, d) = (32767 + off, 32767 - r.below(100) as i64);
            e[0][0] = (sign * (((t << 15) - 22282 * d) >> 15)) as i16;
            m.deemph = (sign * d) as i16;
        }
        1 => {
            let t = (1 << 28) - 0x1000 + off;
            let y1 = y1(r, t);
            let y2 = (4096 + 16211 * y1 - (t << 13)) / 8021;
            (m.hp50.y1, m.hp50.y2) = ((2 * sign * y1) as i32, (2 * sign * y2) as i32);
        }
        _ => {
            let t = (1 << 30) - 1 + off;
            let y1 = y1(r, t);
            let y2 = (4096 + 14640 * y1 - (t << 13)) / 7080;
            (m.hp400.y1, m.hp400.y2) = ((sign * y1) as i32, (sign * y2) as i32);
        }
    }
    run([unit; 4], e, [0; 4], m, past);
    if r.one_in(4) {
        // the memory of the 400 Hz filter where the quick path stops, under the most that
        // its input can do to it
        let y = |r: &mut Rng| (128_000_000 + 1 - r.below(3) as i32) * if r.one_in(2) { 1 } else { -1 };
        let rail = |r: &mut Rng| if r.one_in(2) { 32767 } else { -32768 };
        let m = LowBand { hp400: Hp { y1: y(r), y2: y(r), x0: rail(r), x1: rail(r) }, ..LowBand::INIT };
        let (half, by) = (5 + r.below(12) as usize, r.below(24) as usize);
        let v = 10000 + r.below(8000) as i32;
        let d = |n: usize| if (n + by) / half % 2 == 0 { v } else { -v };
        let e = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let n = 64 * i + j;
                (d(n) - if n == 0 { 0 } else { d(n - 1) } * 22282 / 32768) as i16
            })
        });
        run([unit; 4], e, [0; 4], m, past);
        run([unit; 4], late_limit(r), [0; 4], LowBand::INIT, past);
        // the memory of the 50 Hz filter past its limit, twice as far as that of the output,
        // with everything before that in range: a level that the filter has long settled on,
        // then a jump to its negative, anywhere in the frame
        let v = (32500 + r.below(200) as i32) * if r.one_in(3) { -1 } else { 1 };
        let mut m = LowBand::INIT;
        let y = -v.signum() * ((r.u32() >> 4) as i32 & !1);
        (m.deemph, m.hp50) = (v as i16, Hp { y1: 2 * y, y2: 2 * y, x0: v as i16, x1: v as i16 });
        let (at, mut d) = (r.below(250) as usize, v);
        let e = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let to = if 64 * i + j < at { v } else { -v };
                let x = (to - ((d * 22282) >> 15)).clamp(-32768, 32767);
                d = (x * 32768 + 0x4000 + d * 22282) >> 15;
                x as i16
            })
        });
        run([unit; 4], e, [0; 4], m, past)
    }
}

/// An excitation for a filter 1 that takes the 50 Hz filter, from silence, just past -32768
/// once, anywhere in the frame: by so little that the output still rounds to that, or by one
/// or two more.
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
fn late_limit(r: &mut Rng) -> [[i16; 64]; 4] {
    let at = 8 + r.below(248) as usize;
    // the least value of the filter, from first to at + 12, if nothing stops it
    let least = |x: &[i16; 256]| {
        let (mut y, mut h) = (0i64, [0i64; 4]);
        let mut least = i64::MAX;
        for &x in &x[..(at + 12).min(256)] {
            y = (((x as i64) << 15) + 0x4000 + y * 22282) >> 15;
            let l = (8192 + 2 * 16211 * h[0] - 2 * 8021 * h[1] + (y - 2 * h[2] + h[3]) * (8106 << 14)) >> 14;
            h = [l, h[0], y, h[2]];
            least = least.min(l);
        }
        least
    };
    // a level, then a jump to its negative
    let (from, to) = (at - 1 - r.below(at as u32 - 1) as usize, at + 1 + r.below(12) as usize);
    let level = |v: i32| {
        let d = |n: usize| {
            if n < from {
                0
            } else if n < at {
                v
            } else if n < to {
                -v
            } else {
                0
            }
        };
        core::array::from_fn(|n| (d(n) - d(n.wrapping_sub(1).min(n)) * 22282 / 32768).clamp(-32768, 32767) as i16)
    };
    let aim = -(1i64 << 28) - 1 - r.below(3 << 12) as i64;
    let (mut lo, mut hi) = (0, 32767);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if least(&level(mid)) < aim {
            hi = mid
        } else {
            lo = mid
        }
    }
    let mut x: [i16; 256] = level(lo);
    // then sample by sample, where one more or less does less and less
    let mut by: Vec<(i64, usize)> = (at.saturating_sub(60)..=at.min(255))
        .map(|n| {
            let mut y = x;
            y[n] = y[n].saturating_add(1);
            (least(&y) - least(&x), n)
        })
        .collect();
    by.sort_by_key(|b| -b.0.abs());
    for (d, n) in by {
        if d != 0 {
            let old = x[n];
            let rest = aim - least(&x);
            x[n] = (old as i64 + (rest + d.abs() / 2).div_euclid(d.abs()) * d.signum()).clamp(-32768, 32767) as i16;
            if (aim - least(&x)).abs() > rest.abs() {
                x[n] = old;
            }
        }
    }
    core::array::from_fn(|i| *x[64 * i..].first_chunk().unwrap())
}

/// Returns the number of functions compared.
fn kernels<K: Kernels>(k: K, seed: u64, rounds: u64) -> usize {
    let mut r = Rng::new(seed);
    let r = &mut r;
    let dicos: Vec<&'static Books> = (0..64).map(|_| &*Box::leak(Box::new(Books::new(r)))).collect();
    let mut count = 0;
    // never cleared: what is left in it has no effect
    let mut scratch = Scratch::EMPTY;
    for round in 0..rounds {
        // the expression with `$k` bound to either kind of kernels
        macro_rules! same {
            ($name:literal, |$k:ident| $e:expr) => {{
                count += (round == 0) as usize;
                let want = {
                    let $k = Scalar;
                    $e
                };
                let got = {
                    let $k = k;
                    $e
                };
                check($name, seed, round, want, got);
            }};
        }
        // the function on a copy of `$x`, which it changes
        macro_rules! inplace {
            ($name:literal, $x:expr, |$k:ident, $y:ident| $e:expr) => {
                same!($name, |$k| {
                    let mut $y = $x;
                    let r = $e;
                    ($y, r)
                })
            };
        }

        // sums
        let (x, h, c): ([i16; 64], [i16; 64], [i16; 64]) = (arr(r), arr(r), arr(r));
        let e = r.below(41) as i16 - 20;
        let mu = r.u32() as i16;
        let lg = 1 + r.below(64) as usize;
        same!("energy", |k| k.energy(&x[..lg]));
        same!("lag1", |k| k.lag1(&x));
        let w: [i16; 256] = arr(r);
        let exp = r.below(31) as i16 - 15;
        inplace!("scale_exc", w, |k, y| k.scale_exc(&mut y, exp));
        same!("energy_scaled", |k| k.energy_scaled(&w, exp.abs()));
        same!("energy_eighth", |k| k.energy_eighth(&x));
        same!("energy_quarter", |k| k.energy_quarter(&x));
        inplace!("add_energies", x, |k, y| k.add_energies(&mut y, &h));
        inplace!("scale_by", x, |k, y| k.scale_by(&mut y, h[0]));
        // the ends of what the vectors take, and a gain of 1
        let g = [0, 1, 8191, 8192, 8193, 16383, 16384, i16::MIN][r.below(8) as usize];
        inplace!("scale_by, limits", x, |k, y| k.scale_by(&mut y, g));
        // lags around the ends of what the vectors take
        let lag = if r.one_in(2) { 1 + r.below(80) } else { [30, 31, 32, 33, 62, 63, 64, 65, 200][r.below(9) as usize] };
        let by = if r.one_in(8) { i16::MIN } else { mu };
        inplace!("shape_code", x, |k, y| k.shape_code(&mut y, by, lag as usize));
        // a few pulses, or all their size can be before a sum may saturate
        let much = r.one_in(2);
        let imp = fast_amrwb::dec::kernels::impulse(much);
        let mut few = [0i16; 64];
        let (n, most) = (r.below(20), 39990 + r.below(20) as i32);
        let mut left = most;
        for i in 0..n {
            let v = if i + 1 == n && r.one_in(2) { left } else { r.below(1 + left as u32) as i32 };
            let v = v.min(32767);
            left -= v;
            let at = r.below(64) as usize;
            if few[at] == 0 {
                few[at] = if r.one_in(2) { v as i16 } else { -v as i16 };
            }
        }
        inplace!("disperse", few, |k, y| k.disperse(&mut y, much));
        if r.one_in(4) {
            // as long and as large as it gets with every product on the same side
            let to = r.below(64) as usize;
            let size = r.below(700) as i32 + 300;
            few = core::array::from_fn(|i| if imp[(64 + to - i) % 64] < 0 { -size as i16 } else { size as i16 });
        }
        if r.one_in(4) {
            // the least that can: two samples on the largest of the response
            few.fill(0);
            let to = r.below(64) as usize;
            (few[to], few[(to + 63) % 64]) = (32767, 27000 + r.below(300) as i16);
        }
        if r.one_in(20) {
            few[r.below(64) as usize] = -32768;
        }
        inplace!("disperse loud", few, |k, y| k.disperse(&mut y, much));
        same!("dot", |k| k.dot(&x[..lg], &h[..lg]));
        same!("corr", |k| k.corr(1, &x, &h));

        // filters
        let a: [i16; 17] = filt(r);
        let lg = [32usize, 64, 256][r.below(3) as usize];
        let mut s: [i16; 16 + 256] = arr(r);
        aligned(r, &a, &mut s[..16 + lg]);
        inplace!("residu", vec![0i16; lg], |k, y| k.residu(&a, &s[..16 + lg], &mut y));
        let lg = [32usize, 64, 80][r.below(3) as usize];
        let mem: [i16; 16] = arr(r);
        let s1_any: [i16; 80] = core::array::from_fn(|i| s[i]);
        // the products right at the size where the NEON versions give up
        let l1: i64 = a.iter().map(|v| v.unsigned_abs() as i64).sum();
        let edge = ((0x4000_0000 / l1.max(1)).min(32766) as i32 + r.below(5) as i32 - 2).clamp(1, 32768);
        let at_edge = |r: &mut Rng, x: &mut [i16]| x.iter_mut().for_each(|v| *v = if r.one_in(2) { edge.min(32767) as i16 } else { -edge as i16 });
        let mut x_edge = [0i16; 16 + 64];
        at_edge(r, &mut x_edge);
        inplace!("residu at the limit", [0i16; 64], |k, y| k.residu(&a, &x_edge, &mut y));
        inplace!("syn_filt at the limit", x_edge[..64].to_vec(), |k, y| k.syn_filt(&a, &mut y, x_edge.last_chunk().unwrap()));
        let x_edge80 = x_edge;
        let l1: i64 = h.iter().map(|v| v.unsigned_abs() as i64).sum();
        let edge = ((0x4000_0000 / l1.max(1)).min(32766) as i32 + r.below(5) as i32 - 2).clamp(1, 32768);
        let x_edge: [i16; 64] = core::array::from_fn(|_| if r.one_in(2) { edge.min(32767) as i16 } else { -edge as i16 });
        inplace!("convolve at the limit", [0i16; 64], |k, y| k.convolve(&x_edge, &h, &mut y));
        // blocks that just about can be added up, h with and without a factor of 2
        let v = r.below(3);
        let near = |r: &mut Rng, h: i32| (16384 / h + r.below(7) as i32 - 4) * if r.one_in(2) { -1 } else { 1 };
        let hp: [i16; 64] = core::array::from_fn(|i| match (i / 8 == 2 || i / 8 == 5, v) {
            (true, 0) => near(r, 1) as i16,
            (true, _) => (2 * near(r, 1)).clamp(-32768, 32767) as i16 & !1,
            _ => (h[i] >> 9) << 1,
        });
        let xp: [[i16; 64]; 2] = core::array::from_fn(|_| core::array::from_fn(|_| near(r, 1 << v) as i16));
        let (xp, hp) = if r.one_in(2) { (xp.map(|x| x.map(|v| v >> 4)), hp) } else { (xp, hp.map(|v| (v >> 5) << 1)) };
        inplace!("convolve2, sums of blocks at the limit", [[0i16; 64]; 2], |k, y| k.convolve2(&[&xp[0], &xp[1]], &hp, &mut y));
        inplace!("convolve2 at the limit", [[0i16; 64]; 2], |k, y| k.convolve2(&[&x, &x_edge], &h, &mut y));
        inplace!("syn_filt", s[..lg].to_vec(), |k, y| k.syn_filt(&a, &mut y, &mem));
        let x_any: [i16; 80] = core::array::from_fn(|i| s[i]);
        inplace!("weigh", ([0i16; 64], a[5]), |k, y| k.weigh(&a, &x_any, &mut y.0, &mut y.1));
        inplace!("weigh at the limit", ([0i16; 64], a[6]), |k, y| k.weigh(&a, &x_edge80, &mut y.0, &mut y.1));
        // a constant output m, held up by taps whose first half cancels the second:
        // the sums on the way are half as large as the bound on them
        let m = 2100 + r.below(12000) as i64;
        let t = ((1i64 << 30) / (m + 1) - 4096) / 16 + r.below(5) as i64 - 2;
        let t = if r.one_in(4) { 2 * t } else { t }.min(32000);
        let flat: [i16; 17] = core::array::from_fn(|k| [4096, -t - 512, t][k.div_ceil(8)] as i16);
        let m = if r.one_in(2) { m as i16 } else { -m as i16 };
        inplace!("syn_filt, halves cancel", [0i16; 64], |k, y| k.syn_filt(&flat, &mut y, &[m; 16]));
        inplace!("syn_filt2, halves cancel", ([0i16; 64], [0i16; 80]), |k, y| k.syn_filt2(
            [&flat, &flat],
            [&mut y.0, &mut y.1],
            [&[m; 16], &[-m; 16]]
        ));
        // the same where all sizes together reach 2^31 - 2^27: with a large output the sums
        // on the way are at 2^30 then
        let most = [4100 + r.below(28600) as i64, 32700 + r.below(69) as i64][r.below(2) as usize];
        let t = (((1i64 << 31) - (1 << 27)) / (most + 1) - 4096) / 16 + r.below(5) as i64 - 2;
        let flat2: [i16; 17] = core::array::from_fn(|k| [4096, -t - 512, t][k.div_ceil(8)] as i16);
        let most = if r.one_in(2) { most.min(32767) as i16 } else { -most as i16 };
        inplace!("syn_filt, halves cancel at 2^30", [0i16; 64], |k, y| k.syn_filt(&flat2, &mut y, &[most; 16]));
        inplace!("syn_filt2, halves cancel at 2^30", ([0i16; 64], [0i16; 80]), |k, y| k.syn_filt2(
            [&flat2, &flat2],
            [&mut y.0, &mut y.1],
            [&[most; 16], &[most.saturating_neg(); 16]]
        ));
        // each of the three filters of `targets` in turn, the others with a tap 0 alone
        let only = |v: i16| -> [i16; 17] { core::array::from_fn(|k| if k == 0 { v } else { 0 }) };
        let m4 = m >> 2;
        inplace!("targets, halves cancel in 1/A(z)", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(
            &only(2048),
            &flat,
            &[0; 64],
            &[m; 16],
            &mut y.0,
            &mut y.1,
            &mut y.2
        ));
        inplace!("targets, halves cancel in the last filter", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(
            &only(8192),
            &flat,
            &[0; 64],
            &[m4; 16],
            &mut y.0,
            &mut y.1,
            &mut y.2
        ));
        inplace!("targets, halves cancel in the weighting", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(
            &flat,
            &only(8192),
            &[m; 64],
            &[m; 16],
            &mut y.0,
            &mut y.1,
            &mut y.2
        ));
        // where the last filter has ended
        let late: [i16; 64] = core::array::from_fn(|i| if i < 32 { 0 } else { m });
        inplace!("targets, halves cancel late in the weighting", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(
            &flat,
            &only(8192),
            &late,
            &[0; 16],
            &mut y.0,
            &mut y.1,
            &mut y.2
        ));
        let (x_first, x_then): (&[i16; 16], &[i16; 64]) = (x_edge80.first_chunk().unwrap(), x_edge80.last_chunk().unwrap());
        inplace!("targets, weighting at the limit", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(
            &a,
            &only(8192),
            x_then,
            x_first,
            &mut y.0,
            &mut y.1,
            &mut y.2
        ));
        // the weighting meets a loud memory, and a sum that is out by 2^32 looks small
        let mut four_loud = only(4096);
        let from = 1 + r.below(13) as usize;
        four_loud[from..from + 4].fill(if r.one_in(2) { 32767 } else { -32767 });
        let faint = x_then.map(|v| v >> 9);
        inplace!("targets, wrapped by the memory", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(
            &four_loud,
            &only(8192),
            &faint,
            &[-32768; 16],
            &mut y.0,
            &mut y.1,
            &mut y.2
        ));
        // the same with an output that grows to m from half of that or less: only the
        // last sums are too large, input and memory are not
        let m = 24000 + r.below(8700) as i64;
        let t = (1i64 << 30) * 27 / (200 * m) - 512 + r.below(40) as i64 - 10;
        let flat: [i16; 17] = core::array::from_fn(|k| [4096, -t - 512, t][k.div_ceil(8)] as i16);
        let start = m * (38 + r.below(5) as i64) / 100;
        // there after `by` samples, with inputs times `gain`
        let grown = |by: i64, gain: i64| -> [i16; 80] {
            let mut y = [start; 16 + 80];
            core::array::from_fn(|n| {
                let past = (1..17).fold(0i64, |l, k| l.wrapping_add((flat[k] as i64).wrapping_mul(y[16 + n - k])));
                let want = (start + (m - start) * (n as i64 + 1) / by).min(m);
                let x = ((want * 4096).wrapping_add(past) / gain).clamp(-32768, 32767);
                y[16 + n] = (x * gain + 0x800).wrapping_sub(past) >> 12;
                x as i16
            })
        };
        let (grow, grow64) = (grown(74, 2048), grown(58, 4096));
        inplace!("syn_filt, sums grow past the limit", grow, |k, y| k.syn_filt(&flat, &mut y, &[start as i16; 16]));
        let grow64: &[i16; 64] = grow64.first_chunk().unwrap();
        let mut loud = flat;
        loud[0] = 8192;
        inplace!("targets, sums grow past the limit", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(
            &only(1024),
            &loud,
            grow64,
            &[start as i16; 16],
            &mut y.0,
            &mut y.1,
            &mut y.2
        ));
        if r.one_in(3) {
            // sums right at the limit, 2^30: a stable filter with large taps, the
            // signal scaled to fit
            let b = near_circle(r);
            let l1: i64 = b[1..].iter().map(|v| v.unsigned_abs() as i64).sum();
            let shape: [i16; 64] = if r.one_in(2) { x } else { core::array::from_fn(|i| if i < 17 { b[i] } else { 0 }) };
            let scaled = |f: i32| shape.map(|v| (v as i32 * f >> 12).clamp(-32768, 32767) as i16);
            let (mut lo, mut hi) = (0, 32768);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                let mut y = scaled(mid);
                let size = |x: &[i16]| x.iter().map(|v| v.unsigned_abs() as i64 + 1).max().unwrap();
                let input = 2048 * size(&y);
                Scalar.syn_filt(&b, &mut y, &[0; 16]);
                if l1 * size(&y) + input < 1 << 30 {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            let x0 = scaled(lo + r.below(3) as i32);
            inplace!("syn_filt, sums at the limit", x0, |k, y| k.syn_filt(&b, &mut y, &[0; 16]));
            inplace!("syn_filt2, sums at the limit", (x0, s1_any), |k, y| k.syn_filt2([&b, &a], [&mut y.0, &mut y.1], [&[0; 16], &mem]));
        }
        {
            // three filters in a row, the signal scaled so that the first of their limits to
            // be met is just met, or just missed
            let any = |r: &mut Rng| -> [i16; 17] {
                match r.below(5) {
                    0 => near_circle(r),
                    1 => core::array::from_fn(|k| if k == 0 { 4096 } else { 0 }),
                    2 => core::array::from_fn(|k| if k == 0 { 4096 } else { h[k] >> 6 }),
                    3 => flat,
                    _ => a,
                }
            };
            let (ap, aq) = (any(r), any(r));
            let (sr, sm, w) = (r.below(6), r.below(6), r.u32() as i16 >> r.below(8));
            let at_scale = |f: i32| {
                let by = |v: i16, s: u32| ((v as i32 * f >> 12).clamp(-32768, 32767) >> s) as i16;
                (x.map(|v| by(v, sr)), mem.map(|v| by(v, sm)), by(w, 0))
            };
            let quiet = |f: i32| {
                let (res, mem, w) = at_scale(f);
                let size = |x: &[i16]| x.iter().map(|v| v.unsigned_abs() as i64).max().unwrap();
                let taps = |a: &[i16]| a.iter().map(|v| v.unsigned_abs() as i64).sum::<i64>();
                let (mut err, mut w) = ([0i16; 80], w);
                err[..16].copy_from_slice(&mem);
                err[16..].copy_from_slice(&res);
                Scalar.syn_filt(&aq, &mut err[16..], &mem);
                let mut y = [0i16; 64];
                Scalar.weigh(&ap, &err, &mut y, &mut w);
                let mut z: [i16; 32] = *y.first_chunk().unwrap();
                Scalar.preemph2(&mut z, 22282);
                let input = 2048 * size(&z);
                Scalar.syn_filt(&ap, &mut z, &[0; 16]);
                let most = [
                    taps(&aq[1..]) * size(&err) + 2048 * size(&res),
                    taps(&ap) * size(&err),
                    size(&y) << 15,
                    taps(&ap[1..]) * size(&z) + input,
                    taps(&aq) * size(&z),
                ];
                most.into_iter().max().unwrap() < 1 << 30
            };
            let (mut lo, mut hi) = (0, 32768);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if quiet(mid) {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            for f in [lo + r.below(4) as i32 - 1, 1 + r.below(32768) as i32] {
                let (res, mem, w) = at_scale(f);
                inplace!("targets", (w, [0i16; 64], [0i16; 64]), |k, y| k.targets(&ap, &aq, &res, &mem, &mut y.0, &mut y.1, &mut y.2));
            }
        }
        // one of the two too large, or both, or none
        let (v0, v1) = (if r.one_in(2) { 5 } else { 0 }, if r.one_in(2) { 5 } else { 0 });
        let (s0, s1): ([i16; 64], [i16; 80]) = (x.map(|v| v >> v0), core::array::from_fn(|i| s[i] >> v1));
        let (m0, m1) = (mem.map(|v| v >> v0), mem.map(|v| v >> v1));
        let mut b = h.first_chunk::<17>().unwrap().map(|v| v >> 3);
        b[0] = a[0];
        inplace!("syn_filt2", (s0, s1), |k, y| k.syn_filt2([&a, &b], [&mut y.0, &mut y.1], [&m0, &m1]));
        inplace!("syn_filt2 at the limit", (x_edge, s1), |k, y| k.syn_filt2([&a, &b], [&mut y.0, &mut y.1], [&m0, &m1]));
        // four subframes of any kind; the sums wrap and the outputs saturate
        let any = |r: &mut Rng| if r.one_in(3) { near_circle(r) } else { filt(r) };
        let (a4, aq4): ([[i16; 17]; 4], [[i16; 17]; 4]) = (core::array::from_fn(|_| any(r)), core::array::from_fn(|_| any(r)));
        inplace!("responses", [[0i16; 64]; 4], |k, y| k.responses(&a4, &aq4, &mut y));
        let (mut sp, vol): ([i16; 16 + 256], _) = (arr(r), r.below(16));
        sp.iter_mut().for_each(|v| *v >>= vol);
        // one sample of the residual as large as it gets
        if r.one_in(2) {
            let (f, n) = (r.below(4) as usize, r.below(64) as usize);
            at_limit(r, &aq4[f], &mut sp[64 * f + n..][..17]);
        }
        inplace!("start", [[[0i16; 64]; 4]; 2], |k, y| {
            let [h, res] = &mut y;
            k.start(&a4, &aq4, &sp, h, res)
        });
        // a constant signal: the first nine products of an output add up to 2^30, the others
        // go back to 2^26, all sizes together at 2^31 - 2^26
        let (f, v) = (r.below(4) as usize, 16500 + r.below(16269) as i32);
        let (up, down) = ((1 << 30) / v, ((1 << 30) - (1 << 26)) / v);
        let mut turn = [[0i16; 17]; 4];
        turn.iter_mut().for_each(|a| a[0] = 1024);
        turn[f] = core::array::from_fn(|k| if k < 9 { up / 9 } else { -down / 8 } as i16);
        turn[f][8] += (up % 9 + r.below(9) as i32 - 4) as i16;
        turn[f][16] -= (down % 8 + r.below(9) as i32 - 4) as i16;
        let sp = [if r.one_in(2) { v.min(32767) } else { -v } as i16; 16 + 256];
        inplace!("start, sums that turn at 2^30", [[[0i16; 64]; 4]; 2], |k, y| {
            let [h, res] = &mut y;
            k.start(&a4, &turn, &sp, h, res)
        });
        let sp: &[i16; 80] = sp.first_chunk().unwrap();
        inplace!("residu, sums that turn at 2^30", [0i16; 64], |k, y| k.residu(&turn[f], sp, &mut y));
        inplace!("weigh, sums that turn at 2^30", ([0i16; 64], 0i16), |k, y| k.weigh(&turn[f], sp, &mut y.0, &mut y.1));
        let (hi, mut lo): ([i16; 80], [i16; 80]) = (arr(r), arr(r));
        lo.iter_mut().for_each(|v| *v &= 0xfff);
        let q = r.below(9);
        let exc: [i32; 64] = x.map(|v| (v as i32) << (9 - q));
        inplace!("syn_filt_32", (hi, lo), |k, y| k.syn_filt_32(&a, &exc, &mut y.0, &mut y.1));
        // memories as the filters can leave them: 28 bits, 31 bits
        let hp = |i: usize| Hp { y1: (hi[i] as i32) << 15 | lo[i] as i32, y2: (hi[i + 1] as i32) << 15, x0: hi[i + 2], x1: hi[i + 3] };
        let low = LowBand { syn: core::array::from_fn(|i| (hi[i] as i32) << 12 | lo[i] as i32), deemph: hi[16], hp50: hp(17), hp400: hp(21) };
        let past: [i16; 88] = arr(r);
        inplace!("low_band", (low, past, [0i16; 64], [0i16; 80]), |k, y| k.low_band(&a, &exc, &mut y.0, &mut y.1, &mut y.2, &mut y.3));
        low_frame(r, &mut |a, e, q, m, past| {
            let o = LowOut { o50: past, ..LowOut::ZERO };
            inplace!("low_frame", (m, o, [0i16; 320]), |k, y| k.low_frame(&a, &e, &q, &mut y.0, &mut y.1, &mut y.2, &mut 0));
            inplace!("low_frame, loud", (m, o, [0i16; 320]), |k, y| k.low_frame(&a, &e, &q, &mut y.0, &mut y.1, &mut y.2, &mut 1));
            // the same filters in the encoder, a subframe at a time
            let hp = |m: &Hp| HighPass { y1: m.y1, y2: m.y2, x0: m.x0, x1: m.x1 };
            let low = Low {
                syn_hi: m.syn.map(|y| (y >> 12) as i16),
                syn_lo: m.syn.map(|y| (y & 0xfff) as i16),
                deemph: m.deemph,
                hp50: hp(&m.hp50),
                hp400: hp(&m.hp400),
            };
            let x4 = e;
            let e: [[i32; 64]; 4] = core::array::from_fn(|i| e[i].map(|v| (v as i32) << (9 - q[i])));
            inplace!("low_band_frame at the limit", low, |k, y| k.low_band_frame(&a, &x4, 4 + q[0], &mut y));
            inplace!("low_band_enc at the limit", low, |k, y| [0, 1, 2, 3].map(|i| k.low_band_enc(&a[i], &e[i], &mut y)))
        });
        let mut a20: [i16; M16K + 1] = filt(r);
        let m = if r.one_in(2) { 16 } else { M16K };
        let (x80, mut mem): ([i16; 80], [i16; M16K]) = (arr(r), arr(r));
        if r.one_in(3) {
            // the sum of the taps at the limit of the NEON version's fast path,
            // the memory as bad for it as can be
            let mut rest = 63480 + r.below(12) as i32;
            a20[1..].fill(0);
            while rest > 0 {
                let a = &mut a20[1 + r.below(m as u32) as usize];
                let n = rest.min(1 + r.below(9000) as i32).min(32767 - a.unsigned_abs() as i32);
                *a = if *a < 0 || *a == 0 && r.one_in(2) { *a - n as i16 } else { *a + n as i16 };
                rest -= n;
            }
            aligned(r, &a20[1..], &mut mem);
        }
        if r.one_in(50) {
            a20[1 + r.below(m as u32) as usize] = -32768;
        }
        inplace!("wb_syn_filt", (x80, mem), |k, y| k.wb_syn_filt(&a20, m, &mut y.0, &mut y.1));
        // ISFs with gaps as the decoder keeps them, of any size, or of any kind
        let isf = |r: &mut Rng| -> [i16; 16] {
            let any: [i16; 16] = arr(r);
            if r.one_in(3) {
                return any;
            }
            let (top, least) = (1 + r.below(4000), [0, 128, 128][r.below(3) as usize]);
            let mut at = r.below(1000) as i32;
            core::array::from_fn(|_| {
                at += least + r.below(top) as i32;
                at.min(32767) as i16
            })
        };
        let (old, new) = (isf(r), isf(r));
        let old = if r.one_in(4) { new } else { old };
        inplace!("high_filters", [[0i16; M16K + 1]; 4], |k, y| k.high_filters(&old, &new, &mut y));
        // a frame of them: from filters that forget at once to those that hardly do,
        // quiet input (which leaves them in limit cycles), and one of any kind
        let keep = [0.6, 0.6, 0.9, 1.0][r.below(4) as usize];
        let sh = r.below(16);
        let mut a4 = [[0i16; M16K + 1]; 4];
        for a in &mut a4 {
            for (k, (a, v)) in a.iter_mut().zip(near_circle(r)).enumerate() {
                *a = (v as f64 * f64::powi(keep, k as i32)).round() as i16;
            }
        }
        if r.one_in(8) {
            a4[r.below(4) as usize] = a20;
        }
        let x4: [[i16; 80]; 4] = core::array::from_fn(|_| arr::<80>(r).map(|v| v >> sh));
        let mut x4 = x4;
        if r.one_in(6) {
            // taps as large as they come, but nothing for them to work on until
            // shortly before the end of a subframe: outputs still small
            let last = r.below(4) as usize;
            let from = 80 - 1 - r.below(12) as usize;
            let few = 1 + r.below(6);
            for (i, (a, x)) in a4.iter_mut().zip(&mut x4).enumerate() {
                let sh = r.below(3);
                *a = core::array::from_fn(|k| if i > last || k > 16 || !r.one_in(few) { 0 } else { r.u32() as i16 >> sh });
                a[0] = 4096;
                x[..if i == last { from } else { 80 }].fill(0);
                x.iter_mut().for_each(|x| *x = (*x).signum());
            }
            mem.fill(0);
        }
        let mut mem = mem.map(|v| v >> sh);
        if r.one_in(6) {
            // the oldest outputs, which count for little, on the rails
            let rail = if r.one_in(2) { 32767 } else { -32768 };
            mem[4..4 + 2 * (1 + r.below(5) as usize)].fill(rail);
        }
        inplace!("wb_syn_frame", (x4, mem), |k, y| k.wb_syn_frame(&a4, 16, &mut y.0, &mut y.1));
        let mut a5 = a4;
        if r.one_in(2) {
            let sh = r.below(16);
            a5.iter_mut().for_each(|a| a[17..].fill_with(|| r.u32() as i16 >> sh));
        }
        if r.one_in(4) {
            // the sum of the taps on the limit of the quick path, and next to it
            let a = &mut a5[r.below(4) as usize];
            let (k, rest) = (1 + r.below(20) as usize, a[1..].iter().map(|v| v.unsigned_abs() as i32).sum::<i32>());
            let v = (63487 - 2 + r.below(4) as i32 - rest + a[k].unsigned_abs() as i32).clamp(0, 32768);
            a[k] = if r.one_in(2) { -v } else { v.min(32767) } as i16;
        }
        inplace!("wb_syn_frame, order 20", (x4, mem), |k, y| k.wb_syn_frame(&a5, 20, &mut y.0, &mut y.1));
        let (a16, mem20) = (a4, mem);
        // a sum that is out by 2^32, so that the output would look small
        let from = 1 + r.below(17) as usize;
        a4[r.below(4) as usize][from..from + 4].fill(-32768);
        let x4 = x4.map(|x| x.map(|v| v >> 8));
        let a5 = a4.map(|a| a.map(|v| v.max(-32767)));
        inplace!("wb_syn_frame, order 20, wrapped", (x4, [-32768; 20]), |k, y| k.wb_syn_frame(&a5, 20, &mut y.0, &mut y.1));
        inplace!("wb_syn_frame, wrapped", (x4, [-32768; 20]), |k, y| k.wb_syn_frame(&a4, 16, &mut y.0, &mut y.1));
        // three subframes on end: the memories become the filters' own
        let hp = |r: &mut Rng| HighPass {
            y1: r.u32() as i32 >> (1 + r.below(16)),
            y2: r.u32() as i32 >> (1 + r.below(16)),
            x0: r.u32() as i16 >> r.below(16),
            x1: r.u32() as i16 >> r.below(16),
        };
        let mut low = Low::INIT;
        if r.one_in(2) {
            low = Low { syn_hi: *hi.first_chunk().unwrap(), syn_lo: *lo.first_chunk().unwrap(), deemph: mu, hp50: hp(r), hp400: hp(r) };
            if !r.one_in(4) {
                // as the filter leaves them
                (low.hp50.y1, low.hp50.y2) = (low.hp50.y1 & !1, low.hp50.y2 & !1);
            }
        }
        if r.one_in(4) {
            // memories on the limits of the quick path and next to them
            for (m, lim) in [(&mut low.hp50, HighPass::LIM50), (&mut low.hp400, HighPass::LIM400)] {
                let mut near = |v: i32| (v + r.below(5) as i32 - 2) * if r.one_in(2) { -1 } else { 1 };
                (m.y1, m.y2) = (near(lim << 15) & !1, near(lim << 15) & !1);
                (m.x0, m.x1) = (near(lim) as i16, if near(1) == 0 { -32768 } else { near(lim) as i16 });
            }
        }
        let vol = r.below(12);
        let e3: [[i32; 64]; 3] = [x, h, c].map(|x| x.map(|v| (v as i32 >> vol) << (9 - q)));
        let af = core::array::from_fn(|i| if i % 2 == 0 { a } else { filt(r) });
        inplace!("low_band_frame", low, |k, y| k.low_band_frame(&af, &[x, h, c, x].map(|x| x.map(|v| v >> vol)), 4 + q as i16, &mut y));
        inplace!("low_band_enc", low, |k, y| e3.map(|e| k.low_band_enc(&a, &e, &mut y)));
        if let Some((a, syn, e)) = wraps(r) {
            let low = Low { syn_hi: syn.map(|y| (y >> 12) as i16), syn_lo: syn.map(|y| (y & 0xfff) as i16), ..Low::INIT };
            inplace!("low_band_enc, past 32 bits", low, |k, y| k.low_band_enc(&a, &e, &mut y));
        }
        let (rail, loud) = low_rail(r);
        let none = core::array::from_fn(|i| if i == 0 { 4096 } else { 0 });
        inplace!("low_band_enc, at the rail", rail, |k, y| k.low_band_enc(&none, &loud, &mut y));
        inplace!("impulse", x, |k, y| k.impulse(&a, &mut y));
        inplace!("convolve", [0i16; 64], |k, y| k.convolve(&x, &h, &mut y));
        inplace!("convolve2", [[0i16; 64]; 2], |k, y| k.convolve2(&[&x, &c], &h, &mut y));
        inplace!("cor_h_x", [0i16; 64], |k, y| k.cor_h_x(&h, &x, &mut y));
        inplace!("cor_h", [0i16; 64], |k, y| k.cor_h(&Response::new(k, &h), &x, &mut y));
        let lg = 1 + r.below(64) as usize;
        inplace!("scale", x, |k, y| k.scale(&mut y[..lg], e));
        inplace!("preemph", x, |k, y| k.preemph(&mut y, mu));
        inplace!("preemph2", *x.first_chunk::<32>().unwrap(), |k, y| k.preemph2(&mut y, mu));
        same!("updt_tar", |k| k.updt_tar(&x, &h, mu));
        same!("updt_tar2", |k| k.updt_tar2(&x, [&h, &c], [mu.unsigned_abs().min(i16::MAX as u16) as i16, 1 << (mu & 15).min(14)]));
        // where the NEON version splits the gain, and samples at the rails with others
        let g = [0, 1, 8192, 16383, 16384, 16385, 19661, 32767][r.below(8) as usize];
        let rail = |r: &mut Rng, x: &[i16; 64]| {
            x.map(|v| match r.below(6) {
                0 => 32767,
                1 => -32768,
                2 => 0,
                _ => v,
            })
        };
        let (u, v) = (rail(r, &x), rail(r, &h));
        same!("updt_tar, at the rails", |k| k.updt_tar(&u, &v, g));
        inplace!("add2", x, |k, y| k.add2(&mut y, &h, &c));
        let mut resp = code::Signed::EMPTY;
        resp.set(&h);
        let pulses: [usize; 24] = core::array::from_fn(|_| r.below(64) as usize);
        let n = 2 * r.below(13) as usize;
        inplace!("eighth", x, |k, y| k.eighth(&pulses[..n], &resp, &c, &mut y));
        // the band passes work on samples divided by 4
        let mut b: [i16; 110] = arr(r);
        // the largest sum of the filter is above 2^30, where its output wraps; its taps
        // have these signs
        let half = [-1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, 1];
        let signs: [i16; 31] = core::array::from_fn(|i| half[i.min(30 - i)]);
        let n = 31 + r.below(80) as usize;
        aligned(r, &signs, &mut b[..n]);
        let b4 = b.map(|v| v >> 2);
        inplace!("band_pass_enc", [0i16; 80], |k, y| k.band_pass_enc(&mut y, &b4));
        inplace!("band_pass", [0i16; 80], |k, y| k.band_pass(&mut y, &b4));
        // its input as it comes; the memory is of samples divided by 4 too
        let (x80, m30): (&[i16; 80], [i16; 30]) = (b[30..].first_chunk().unwrap(), core::array::from_fn(|i| b4[i]));
        inplace!("band_energy", m30, |k, y| k.band_energy(x80, &mut y, false));
        inplace!("band_energy, half", m30, |k, y| k.band_energy(x80, &mut y, true));
        let hf: [[i16; 80]; 4] = core::array::from_fn(|_| arr(r));
        let mem = HighMem { band: core::array::from_fn(|i| b4[i]), low: core::array::from_fn(|i| b[30 + i]) };
        let to: [i16; 320] = arr(r);
        // loud enough for the low pass to go wrong in 16 bits, or not; or about as
        // large as 8 bits can hold after the division by 4
        let (sh, low) = (r.below(6), r.one_in(2));
        let small = r.one_in(2);
        let limit = |r: &mut Rng, v: i16, rest: i16| if r.one_in(300) { v.signum() * 128 + rest } else { (v >> 8).clamp(-128, 127) };
        let hf = hf.map(|hf| hf.map(|v| if small { limit(r, v, 0) * 4 + r.below(4) as i16 } else { v >> sh }));
        let mem = if small { HighMem { band: mem.band.map(|v| limit(r, v, 0)), low: mem.low.map(|v| limit(r, v, -1)) } } else { mem };
        inplace!("high_add", (mem, to), |k, y| k.high_add(&hf, &mut y.0, low, &mut y.1));
        inplace!("low_pass_7k", [0i16; 80], |k, y| k.low_pass_7k(&mut y, &b));
        // the same with a peak at the limit of the 16-bit sums
        let mut b2 = b4;
        b2[r.below(110) as usize] = [16383, 16384, -16383, -16384, -16385, -32768, 32767][r.below(7) as usize];
        inplace!("low_pass_7k peak", [0i16; 80], |k, y| k.low_pass_7k(&mut y, &b2));
        inplace!("colour", *x80, |k, y| k.colour(&mut y, mu, &a));
        // gains where twice the gain leaves 16 bits, and the product that saturates
        let g = [-32768, -32767, -16385, -16384, 16383, 16384, 32767][r.below(7) as usize];
        let ends = x80.map(|v| match r.below(4) {
            0 => i16::MIN,
            1 => i16::MAX,
            _ => v,
        });
        inplace!("colour at its limits", ends, |k, y| k.colour(&mut y, g, &a));
        inplace!("up_samp", [0i16; 80], |k, y| k.up_samp(&mut y, b.first_chunk().unwrap()));
        inplace!("noise_fill", ([0i16; 80], mu), |k, y| k.noise_fill(&mut y.0, &mut y.1));
        let e4: [[i16; 64]; 4] = core::array::from_fn(|_| {
            // loud, quiet, and with an energy next to 2^30
            let sh = r.below(16);
            let mut e = arr::<64>(r).map(|v| v >> sh);
            if r.one_in(3) {
                e = e.map(|v| v >> 13);
                e[r.below(64) as usize] = [32767, -32767, -32768, 23170, 23171][r.below(5) as usize];
                e[r.below(64) as usize] = [255, 256, 23170, 23171, -23171, 362][r.below(6) as usize];
            }
            e
        });
        inplace!("high_noise", ([[0i16; 80]; 4], mu, [[0; 2]; 4]), |k, y| y.2 = k.high_noise(&e4, &mut y.0, &mut y.1));
        same!("tilts", |k| k.tilts(&e4));
        let g: [[i16; 2]; 4] = core::array::from_fn(|_| core::array::from_fn(|_| (r.u32() as i16) & 0x7fff));
        let double: [bool; 4] = core::array::from_fn(|_| r.one_in(2));
        inplace!("high_gains", hf, |k, y| k.high_gains(&mut y, &g, double));
        // the gains can depend on the energies; small ones, as most are, or any
        let sh = if r.one_in(3) { 0 } else { r.below(12) };
        let wrapped = r.one_in(20);
        inplace!("high_frame", (mu, mem20, mem, to, [[0; 2]; 4]), |k, y| {
            let g = |e: [[i32; 2]; 4]| {
                y.4 = e;
                (g.map(|g| [g[0] >> sh, g[1]]), double)
            };
            k.high_frame(&e4, &mut y.0, g, if wrapped { &a4 } else { &a16 }, &mut y.1, &mut y.2, low, &mut y.3)
        });

        let t: [u64; 4] = core::array::from_fn(|_| (r.u32() as u64) << 32 | r.u32() as u64);
        inplace!("spread", x, |k, y| k.spread(&t, &mut y));
        // the frame ends behind its last bit; the packed bits are old ones
        let f: [i16; 65] = arr(r);
        let old: [u8; 72] = core::array::from_fn(|i| (f[i.min(64)] >> 8) as u8);
        let f: [u8; 61] = core::array::from_fn(|i| f[i] as u8);
        inplace!("unpack", old, |k, y| k.unpack(&fast_amrwb::dec::ORDER[round as usize % 10], &f, &mut y));

        // LPC
        let w: [i16; 384] = arr(r);
        same!("autocorr", |k| autocorr(k, &w));
        // most of the energy in one or two samples: at the limits after scaling
        let mut peaks = w.map(|v| v >> r.below(16));
        for _ in 0..r.below(3) {
            peaks[r.below(384) as usize] = if r.one_in(3) { -32768 } else { r.u32() as i16 };
        }
        same!("autocorr, peaks", |k| autocorr(k, &peaks));
        // where the signal begins to be scaled down by one bit more: found by bisection
        let noise: [f64; 384] = core::array::from_fn(|_| r.u32() as i32 as f64 / 2f64.powi(31));
        let at = |g: f64| noise.map(|v| (v * g) as i16);
        let bits = |g: f64| (g * g / (lag_sums(&at(g))[0] as f64).max(1.0)).log2();
        let low = 200.0 * 2f64.powf(r.below(600) as f64 / 100.0);
        let mut g = [low, 2.0 * low];
        let from = bits(g[0]);
        for _ in 0..24 {
            let mid = (g[0] + g[1]) / 2.0;
            g[(bits(mid) > from + 1.0) as usize] = mid;
        }
        let edge = at(g[r.below(2) as usize] + r.below(5) as f64 / 8.0 - 0.25);
        same!("autocorr, energy at an edge", |k| autocorr(k, &edge));
        // two samples of a little more or less than 2^14 behind the window, either side of a third
        let (i, d) = (120 + r.below(200) as usize, 1 + r.below(8) as usize);
        let mut two = [0i16; 384];
        for i in [i, i + 2 * d] {
            let single = |v: i32| core::array::from_fn(|j| if j == i { v as i16 } else { 0 });
            let mut v = [0, 32767];
            let to = (16384 + r.below(8) as i32 - 3).pow(2);
            while v[1] - v[0] > 1 {
                let mid = (v[0] + v[1]) / 2;
                v[(lag_sums(&single(mid))[0] >= to) as usize] = mid;
            }
            two[i] = v[1] as i16;
        }
        if r.one_in(2) {
            two = two.map(|v| -v);
        }
        two[i + d] = r.u32() as i16 >> 3;
        same!("autocorr, two peaks", |k| autocorr(k, &two));
        let old: [i16; 16] = arr(r);
        same!("az_isp", |k| k.az_isp(&a, &old));
        // a filter as they come: from a signal with a spectrum of its own
        let tilt = r.u32() as i16 as i32;
        let mut v = 0;
        let w: [i16; 384] = core::array::from_fn(|i| {
            v = ((w[i] >> 2) as i32 + ((v * tilt) >> 15)).clamp(-32768, 32767);
            v as i16
        });
        let mut corr = autocorr(Scalar, &w);
        same!("levinson", |k| k.levinson(&corr));
        let stable = Scalar.levinson(&corr).unwrap_or(a);
        // a pure tone or worse, then no correlation at all
        let beat = r.u32() as f64;
        for (i, c) in corr.iter_mut().enumerate().skip(1) {
            if r.one_in(8) {
                *c = (((beat * i as f64).cos() * 32767.0) as i16, c.1);
            }
        }
        same!("levinson, wild", |k| k.levinson(&corr));
        let tone = core::array::from_fn(|i| ((((beat * i as f64).cos() * (32767.0 - i as f64 * (beat % 64.0))) as i16), 0));
        same!("levinson, tone", |k| k.levinson(&tone));
        let mut corr = corr_of(r);
        same!("levinson, chosen", |k| k.levinson(&corr));
        corr[0] = (r.u32() as i16, corr[0].1);
        same!("levinson, any energy", |k| k.levinson(&corr));
        same!("az_isp, stable", |k| k.az_isp(&stable, &old));
        // one of its series almost zero at some points of the grid or its quarters
        let mut touch = if r.one_in(2) { stable } else { from_roots(r) };
        for _ in 0..1 + r.below(3) {
            let (p, j) = (r.below(2) as usize, if r.one_in(2) { r.below(101) * 4 } else { r.below(401) } as i32);
            let grid =
                |j: i32| [32767, (32768.0 * (std::f64::consts::PI * j as f64 / 100.0).cos()) as i16, -32760][(j > 0) as usize + (j == 100) as usize];
            let (high, low) = (grid(j / 4), grid((j / 4 + 1).min(100)));
            let mid = (low >> 1) + (high >> 1);
            let x = [high, (mid >> 1) + (high >> 1), mid, (low >> 1) + (mid >> 1)][j as usize % 4];
            let y = chebyshev(x, &sum_diff(&touch)[p], 8 - p);
            let i = 8 - p;
            touch[i] = touch[i].wrapping_sub((y >> 2 >> (p ^ 1)).wrapping_mul(1 + p as i16)).wrapping_add(r.below(3) as i16 - 1);
        }
        same!("az_isp, almost zero on the grid", |k| k.az_isp(&touch, &old));
        let mixed = from_roots(r);
        same!("az_isp, roots in any order", |k| k.az_isp(&mixed, &old));
        // so small that the ends of an interval have almost the same value
        let small = mixed.map(|v| v >> (1 + round % 9));
        same!("az_isp, small", |k| k.az_isp(&small, &old));
        // coefficients around the size where the recursion of a series wraps
        let shape: [i16; 17] = if r.one_in(2) { filt(r) } else { from_roots(r) };
        let sum =
            |a: &[i16; 17], p: usize| sum_diff(a)[p][..8 - p].iter().enumerate().map(|(i, v)| (8 - p - i) as i64 * (*v as i64).abs()).sum::<i64>();
        let (p, mut lo, mut hi) = (r.below(2) as usize, 0, 1 << 16);
        let sized = |f: i32| shape.map(|v| ((v as i64 * f as i64) >> 12).clamp(-32768, 32767) as i16);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if sum(&sized(mid), p) < 1 << 18 {
                lo = mid
            } else {
                hi = mid
            }
        }
        let wide = sized(lo + r.below(3) as i32);
        same!("az_isp, sums at the limit", |k| k.az_isp(&wide, &old));
        let isp: [i16; 16] = if r.one_in(2) { arr(r) } else { Scalar.az_isp(&stable, &old) };
        same!("int_isp", |k| k.int_isp(&old, &isp));
        // roots that pile up make the polynomials large on the way
        let piled: [[i16; 16]; 2] =
            core::array::from_fn(|_| core::array::from_fn(|_| [32767, -32767, 24576, -24576, 16384, -16384, 0, r.u32() as i16][r.below(8) as usize]));
        same!("int_isp, piled up", |k| k.int_isp(&piled[0], &piled[1]));
        let d = dicos[r.below(64) as usize];
        macro_rules! books {
            ($($name:ident $n:literal $len:literal),*) => { $(
                let x: &[i16; $n] = old.first_chunk().unwrap();
                same!("nearest", |k| k.nearest(x, &d.$name));
            )* };
        }
        books!(b2 2 128, b3 3 384, b4 4 512, b5 5 640, b7 7 448);

        // second stage of the ISF quantisers: near an entry, any size, and every
        // difference to one at the limit of the keys
        let kept: [i16; 4] = core::array::from_fn(|_| r.below(256) as i16);
        let (sh, kind) = (3 + r.below(6), r.below(4));
        macro_rules! second {
            ($($name:ident $n:literal $first:ident $any:ident),*) => { $(
                let mut x = [0i16; 16];
                let e = &isf::$name.first[$n * kept[r.below(4) as usize] as usize..][..$n];
                for (x, e) in x.iter_mut().zip(e) {
                    let v = match kind {
                        0 | 1 => r.u32() as i16 as i32 >> sh,
                        2 => (4095 + r.below(5) as i32 - 2) * (1 - 2 * r.below(2) as i32),
                        _ => r.u32() as i16 as i32,
                    };
                    *x = (*e as i32 + v).clamp(-32768, 32767) as i16;
                }
                let kept = if kind == 2 { [kept[0]; 4] } else { kept };
                same!("second", |k| k.second(&isf::$name, &x, &kept));
                let sorted = |mut v: [i16; 4]| { v.sort(); v };
                same!("survivors", |k| sorted(k.survivors(&x, &$first)));
                same!("survivors, any book", |k| sorted(k.survivors(&x.map(|v| v >> sh), &d.$any)));
                // one value at the limit; the fourth distance where a sum or a difference saturates
                let mut edge = x.map(|v| v >> 4);
                edge[r.below($n) as usize] = [4095, -4095, 4096, -4096, -32768, 32767][r.below(6) as usize];
                same!("survivors, a large value", |k| sorted(k.survivors(&edge, &$first)));
                if r.one_in(8) {
                    let shape: [i32; $n] = core::array::from_fn(|_| if r.one_in(2) { r.u32() as i16 as i32 } else { 32767 - 65535 * r.below(2) as i32 });
                    let sized = |f: i32| -> [i16; 16] { core::array::from_fn(|i| if i < $n { ((shape[i] * f) >> 15).clamp(-4095, 4095) as i16 } else { 0 }) };
                    let fourth = |x: &[i16; 16]| {
                        let mut v: Vec<i64> = d.$any.rows.chunks_exact($n).map(|c| x.iter().zip(c).map(|(&x, &c)| (x as i64 - c as i64).pow(2)).sum()).collect();
                        *v.select_nth_unstable(3).1
                    };
                    let (mut lo, mut hi) = (0, 32768);
                    while hi - lo > 1 {
                        let mid = (lo + hi) / 2;
                        if fourth(&sized(mid)) < (32767 - $n) << 9 { lo = mid } else { hi = mid }
                    }
                    let far = sized(lo + r.below(4) as i32 - 1);
                    same!("survivors, far from all", |k| sorted(k.survivors(&far, &d.$any)));
                }
            )* };
        }
        // both halves at once, and with the second stage behind it: the order of the four has no say
        let both: [[i16; 16]; 2] = [9, 7].map(|n| core::array::from_fn(|i| if i < n { r.u32() as i16 >> (3 + r.below(3)) } else { 0 }));
        same!("survivors, both halves", |k| {
            let v = k.survivors2(&both, &FIRST_1, &FIRST_2);
            (
                v.map(|mut v| {
                    v.sort();
                    v
                }),
                k.second(&isf::LOW_46, &both[0], &v[0]),
                k.second(&isf::HIGH_46, &both[1], &v[1]),
            )
        });
        // two entries of the first stage that come equally close: x halfway between what each can give
        if r.one_in(16) {
            type High = isf::High36;
            let book: &High = &isf::HIGH_36;
            let give = |x: &[i16; 16], s: i16| -> [i32; 7] {
                let [_, i, ..] = Scalar.second(book, x, &[s; 4]);
                core::array::from_fn(|k| book.first[7 * s as usize + k] as i32 + book.parts.0.rows[7 * i as usize + k] as i32)
            };
            let (s, i) = (r.below(256) as i16, r.below(64) as usize);
            let a: [i32; 7] = core::array::from_fn(|k| book.first[7 * s as usize + k] as i32 + book.parts.0.rows[7 * i + k] as i32);
            let x = core::array::from_fn(|k| if k < 7 { a[k] as i16 } else { 0 });
            for t in (0..256).filter(|&t| t != s) {
                let b = give(&x, t);
                if a.iter().zip(&b).all(|(a, b)| (a - b) % 2 == 0) {
                    let x: [i16; 16] = core::array::from_fn(|k| if k < 7 { ((a[k] + b[k]) / 2) as i16 } else { 0 });
                    let mut kept = [s, t, r.below(256) as i16, r.below(256) as i16];
                    // in any order
                    (1..4).for_each(|i| kept.swap(i, r.below(i as u32 + 1) as usize));
                    same!("second, a tie", |k| k.second(book, &x, &kept));
                }
            }
        }
        second!(LOW_46 9 FIRST_1 first9, HIGH_46 7 FIRST_2 first7, LOW_36 9 FIRST_1 first9, HIGH_36 7 FIRST_2 first7);

        let new: [i16; 16] = arr(r);
        inplace!("interpolate_isp", [[0i16; 17]; 4], |k, y| k.interpolate_isp(&old, &new, &mut y));
        // the last one is doubled: on both sides of where that leaves 16 bits
        let mut isf = new;
        if r.one_in(2) {
            isf[15] = if r.one_in(8) { i16::MIN } else { (if r.one_in(2) { 0x4000 } else { -0x4000 }) + r.below(5) as i16 - 2 };
        }
        same!("isps_of", |k| k.isps_of(&isf));

        // the filters in front, over two frames; the encoder clears two bits
        let s: [[i16; 320]; 2] = [arr(r).map(|v: i16| v & !3), arr(r).map(|v: i16| v & !3)];
        inplace!("input", ([0i16; 30], HighPass::INIT), |k, y| s.map(|s| k.input(&s, &mut y.0, &mut y.1)));
        // from any state, a single -32768 in it too
        let mem: [i16; 30] = arr(r).map(|v: i16| v & !3);
        let edge = [-32768, 32767, 26000, 26001, -26001, 0, 0, 0];
        let any = |r: &mut Rng| if r.one_in(2) { edge[r.below(8) as usize] } else { r.u32() as i16 };
        let (x0, x1) = (any(r), any(r));
        let any = |r: &mut Rng| ((r.u32() as i32) >> (1 + r.below(30))) & if r.one_in(8) { -1 } else { -2 };
        let hp = HighPass { y1: any(r), y2: any(r), x0, x1 };
        let (r_prev, most) = (r.u32() as i16 >> r.below(16), r.below(9) as i16);
        inplace!("input, any state", (mem, hp), |k, y| k.input(&s[0], &mut y.0, &mut y.1));
        // with the pre-emphasis behind it
        let quiet = r.below(12);
        let s2 = s.map(|s| s.map(|v| (v >> quiet) & !3));
        inplace!("input_preemph", ([0i16; 30], HighPass::INIT, r_prev), |k, y| s2.map(|s| {
            let (mut e, mut half) = ([0; 268], [0; 256]);
            let q = k.input_preemph(&s, &mut y.0, &mut y.1, &mut y.2, most, &mut e, &mut half);
            (q, e, half)
        }));
        // and from a state that the quick path does not take, however quiet the frame
        let odd = HighPass { y1: (r.u32() as i32 >> (8 + r.below(20))) | 1, y2: 0, x0: 0, x1: 0 };
        inplace!("input_preemph, state not taken", ([0i16; 30], odd, r_prev >> 8), |k, y| {
            let (mut e, mut half) = ([0; 268], [0; 256]);
            let q = k.input_preemph(&s2[0], &mut y.0, &mut y.1, &mut y.2, most, &mut e, &mut half);
            (q, e, half)
        });
        // where the high pass saturates: a sum of 2^29 or a little less or more, at once, or after a square wave
        // of full scale; and a state that no frame leaves
        let y1 = (1 << 30)
            - 2 * {
                let b = r.below(24);
                r.below(1 << b)
            } as i32;
        let f = 2 * 4053 * (x0 as i64 - 2 * x0 as i64 + x1 as i64);
        let y2 = ((y1 as i64 * 16211 >> 14) + f - (1 << 29) + r.below(33) as i64 - 16) * 16384 / 8021;
        let (y2, sign) = (y2.clamp(-1 << 30, 1 << 30) as i32 & !1, 1 - 2 * r.below(2) as i32);
        let y1 = if r.one_in(8) { y1 + ((1 << 30) - 2) } else { y1 };
        let hp = HighPass { y1: sign * y1, y2: sign * y2, x0: if sign < 0 { !x0 } else { x0 }, x1: if sign < 0 { !x1 } else { x1 } };
        let quiet = r.below(12);
        let v: [i16; 320] = s[0].map(|v| v >> quiet & !3);
        inplace!("input at the limit", ([hp.x0 & !3; 30], hp), |k, y| k.input(&v, &mut y.0, &mut y.1));
        let (half, b) = (1 + r.below(300) as usize, r.below(15));
        let low = r.below(1 << b) as i16;
        let v: [[i16; 320]; 2] =
            core::array::from_fn(|j| core::array::from_fn(|i| if (320 * j + i) / half & 1 == 0 { 32764 - (low & !3) } else { -32768 }));
        inplace!("input, square wave", ([0i16; 30], HighPass::INIT), |k, y| v.map(|v| k.input(&v, &mut y.0, &mut y.1)));
        // a state on the limit of the quick path and next to it
        let near = |r: &mut Rng, v: i32| (v + r.below(5) as i32 - 2) * if r.one_in(2) { -1 } else { 1 };
        let (y1, y2) = (near(r, HighPass::LIM50 << 14) * 2, near(r, HighPass::LIM50 << 14) * 2);
        let hp = HighPass { y1, y2, x0: near(r, HighPass::LIM50) as i16, x1: near(r, HighPass::LIM50) as i16 };
        inplace!("input, state on the limit", (mem, hp), |k, y| k.input(&s[1], &mut y.0, &mut y.1));

        // pre-emphasis: any size, slow signals with small differences, and the largest
        // value next to a power of two
        let slow = r.below(2) as i32 * 22282;
        let mut p = 0i32;
        let bits = r.below(16);
        let shape: [i32; 269] = core::array::from_fn(|_| {
            p = (((r.u32() as i16 as i32) >> bits) + ((p * slow) >> 15)).clamp(-32768, 32767);
            if r.one_in(300) {
                [-32768, 32767][r.below(2) as usize]
            } else {
                p
            }
        });
        let largest = |f: i32| (1..269).map(|i| (((shape[i] * f) >> 15 << 15) - ((shape[i - 1] * f) >> 15) * 22282).abs()).max().unwrap();
        let goal = 1 << (21 + r.below(9));
        let (mut lo, mut hi) = (0, 32768);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if largest(mid) < goal {
                lo = mid
            } else {
                hi = mid
            }
        }
        let f = if r.one_in(2) { 32768 } else { lo + r.below(3) as i32 };
        let mut s: [i16; 269] = shape.map(|v| ((v * f.min(32768)) >> 15) as i16);
        if r.one_in(8) {
            // it dies away and leaves nothing: only the sample in front is too large
            let mut v = 2 * r.below(600) as i32;
            s = core::array::from_fn(|_| {
                let now = v as i16;
                v = (v * 22282) >> 15;
                now
            });
        }
        let most = r.below(9) as i16;
        inplace!("preemph_frame", ((0, 0, 0), [0i16; 268], [0i16; 256]), |k, y| y.0 =
            k.preemph_frame(s[1..].try_into().unwrap(), s[0], most, &mut y.1, &mut y.2));

        // voice activity
        let bank = Bank { sub_level: arr(r), data5: core::array::from_fn(|_| arr(r)), data3: arr(r) };
        let v: [i16; 256] = arr(r);
        inplace!("filter_bank", bank, |k, y| k.filter_bank(&v, &mut y));
        // where the first filter may begin to saturate, with memories as bad
        let edge = 2 * (32767 - fast_amrwb::enc::vad::COEFF5_1) + r.below(9) as i16 - 4;
        let v: [i16; 256] = core::array::from_fn(|i| {
            if r.one_in(4) {
                v[i] >> 3
            } else if (i as u32 / 2 + round as u32) & 1 == 0 {
                edge
            } else {
                -edge
            }
        });
        // chosen once: the macro has its argument twice
        let bank = if r.one_in(2) { Bank { data5: [[-32768, 32767]; 5], data3: [-32768; 6], ..bank } } else { bank };
        inplace!("filter_bank at the limit", bank, |k, y| k.filter_bank(&v, &mut y));
        // ISPs and ISFs: falling as they come from `az_isp`, every value in 4096
        // rounds; then in any order, equal ones, the ends
        let each: [i16; 16] = core::array::from_fn(|i| (32767 - (16 * (round as i32 & 4095) + i as i32)) as i16);
        same!("isp_isf, all", |k| k.isp_isf(&each));
        same!("isf_isp, all", |k| k.isf_isp(&each));
        let mut isp: [i16; 16] = core::array::from_fn(|_| if r.one_in(8) { [-32768, 32767, 0][r.below(3) as usize] } else { r.u32() as i16 });
        same!("isp_isf, any", |k| k.isp_isf(&isp));
        same!("isf_isp, any", |k| k.isf_isp(&isp));
        isp[..15].sort_unstable_by(|a, b| b.cmp(a));
        if r.one_in(4) {
            let i = r.below(15) as usize;
            isp[i] = isp[i].saturating_add(r.below(5) as i16 - 2);
        }
        same!("isp_isf, falling", |k| k.isp_isf(&isp));
        let past: [i16; 16] = if r.one_in(4) { arr(r) } else { core::array::from_fn(|_| r.below(2001) as i16 - 1000) };
        let ind = |r: &mut Rng, bits: &[u32]| core::array::from_fn::<i16, 7, _>(|i| bits.get(i).map_or(0, |&b| r.below(1 << b) as i16));
        let i46 = ind(r, &[8, 8, 6, 7, 7, 5, 5]);
        let i36: [i16; 5] = ind(r, &[8, 8, 7, 7, 6])[..5].try_into().unwrap();
        inplace!("dequant_46b", ([0i16; 16], past), |k, y| k.dequant_46b(&i46, &mut y.0, &mut y.1));
        inplace!("dequant_36b", ([0i16; 16], past), |k, y| k.dequant_36b(&i36, &mut y.0, &mut y.1));
        inplace!("dpisf_46b", (past, [isp; 3], [0i16; 16]), |k, y| y.2 = k.dpisf_46b(&i46, &mut y.0, &mut y.1));
        inplace!("dpisf_36b", (past, [isp; 3], [0i16; 16]), |k, y| y.2 = k.dpisf_36b(&i36, &mut y.0, &mut y.1));
        let isf = Scalar.isp_isf(&isp);
        inplace!("quant_46b", (isf, past), |k, y| isf::quant_46b(k, &mut y.0, &mut y.1));
        inplace!("quant_36b", (isf, past), |k, y| isf::quant_36b(k, &mut y.0, &mut y.1));

        // the bands of the detector: the noise is in its range, no level is negative
        let level: [i16; 12] = arr::<12>(r).map(|v| v & 0x7fff);
        let (old, ave): ([i16; 12], [i16; 12]) = (arr(r), arr(r));
        let ave = if r.one_in(2) { level.map(|v| v.saturating_add(r.below(400) as i16 - 200)) } else { ave };
        let noise: [i16; 12] = core::array::from_fn(|_| match r.below(6) {
            0 => 40 + r.below(3) as i16,
            1 => 20000 - r.below(3) as i16,
            2 => 1 << (6 + r.below(9)),
            _ => 40 + r.below(19961) as i16,
        });
        // quotients that are almost whole: the noise times a whole number, or one less
        let level = if r.one_in(2) {
            level
        } else {
            noise.map(|b| ((b as i32 * (1 + r.below(40) as i32) >> r.below(8)) - r.below(2) as i32).clamp(0, 32767) as i16)
        };
        same!("snr", |k| k.snr(&noise, &level));
        same!("change", |k| k.change(&level, &ave));
        same!("change, any", |k| k.change(&old, &ave));
        let alpha = [32767, 16383, 3276][r.below(3) as usize];
        inplace!("approach", ave, |k, y| k.approach(&mut y, &old, alpha));
        let (up, down, step) = [(1638, 2097, 2), (491, 1867, 2), (0, 1638, 0)][r.below(3) as usize];
        inplace!("follow", noise, |k, y| k.follow(&mut y, &old, up, down, step));
        // with a filter, stable or not, or one that goes to the scalar version
        let corr = if r.one_in(2) { corr_of(r) } else { corr };
        inplace!("bank_and_levinson", bank, |k, y| k.bank_and_levinson(&v, &mut y, &corr));

        // pitch
        let speech: [i16; 16 + 256] = arr(r);
        let four: [[i16; 17]; 4] = [a, filt(r), a.map(|v| v >> 2), filt::<17>(r).map(|v| v >> 1)];
        inplace!("weigh_speech", [0i16; 256], |k, y| k.weigh_speech(&four, &speech, &mut y));
        let speech = speech.map(|v| v >> 3);
        inplace!("weigh_speech, quiet", [0i16; 256], |k, y| k.weigh_speech(&four, &speech, &mut y));
        check("weight_a", seed, round, weight_a(&a, 30147), Scalar.weight_wsp(&a));
        // at the limits of the fast paths
        let mut taps = [0; 17];
        // before the weights, for pairs that meet the limit after them
        for ((t, v), &g) in taps[1..].iter_mut().zip(pairs_at_limit::<16>(r, 8)).zip(&GAMMA_POWERS) {
            *t = (((v as i32) << 15) / g as i32).clamp(-32768, 32767) as i16;
        }
        let near: [[i16; 17]; 4] = [filt(r), taps, a, filt(r)];
        let mut speech = [0i16; 16 + 256];
        let i = r.below(4) as usize;
        at_limit(r, &Scalar.weight_wsp(&near[i]), &mut speech);
        inplace!("weigh_speech at its limits", [0i16; 256], |k, y| k.weigh_speech(&near, &speech, &mut y));
        let (i, j) = (8 * (1 + r.below(7) as usize), 8 * (1 + r.below(7) as usize));
        let eh: [i16; 64] = if r.one_in(2) { pairs_at_limit(r, i) } else { arr(r) };
        let eh = if r.one_in(2) { eh.map(|v| v.wrapping_mul(2)) } else { eh };
        let mut ex = pairs_at_limit::<64>(r, j);
        if r.one_in(2) {
            at_limit(r, &eh, &mut ex);
        }
        inplace!("convolve_exc at its limits", [0i16; 64], |k, y| k.convolve_exc(&ex, &Response::new(k, &eh), &mut y));
        inplace!("convolve at its limits", [0i16; 64], |k, y| k.convolve(&ex, &eh, &mut y));
        inplace!("convolve2 at its limits", [[0i16; 64]; 2], |k, y| k.convolve2(&[&x, &ex], &eh, &mut y));
        inplace!("convolve_exc", [0i16; 64], |k, y| k.convolve_exc(&x, &Response::new(k, &h), &mut y));
        inplace!("convolve_exc2", [[0i16; 64]; 2], |k, y| k.convolve_exc2(&[&x, &ex], &Response::new(k, &h), &mut y));
        let x256: [i16; 256] = arr(r);
        inplace!("deemph_wsp", (x256, mu), |k, y| k.deemph_wsp(&mut y.0, &mut y.1));
        // outputs up to and around the limit of the fast path, 24094, from its input or its memory:
        // a constant input c ends at c / 0.64
        let mut half = |x: [i16; 256], mem: i16| {
            let past = [x[7], x[8], mem];
            inplace!("weighted_half", (x, mem, past), |k, y| {
                let max = k.weighted_half(&mut y.0, &mut y.1, &mut y.2);
                y.0[128..].fill(0);
                max
            });
        };
        half(x256, mu);
        let quiet = r.below(16);
        half(x256.map(|v| v >> quiet), mu >> r.below(16));
        let near = 24080 + r.below(30) as i16;
        half(x256.map(|v| v >> 6), if mu < 0 { -near } else { near });
        let (level, noise) = (15390 + r.below(60) as i16, 6 + r.below(9));
        let start = r.below(256) as usize;
        half(core::array::from_fn(|i| if i < start { x256[i] >> 3 } else { (x256[i] >> noise) + if mu < 0 { -level } else { level } }), mu >> 3);
        let wsp: [i16; OL_MAX + 64] = arr(r);
        inplace!("ol_corr", [0i32; OL_LAGS], |k, y| k.ol_corr(&wsp, &mut y));
        let quiet: [i16; OL_MAX + 128] = arr(r);
        let quiet = quiet.map(|v| v.clamp(-4095, 4095));
        let n = OL_MAX + if r.one_in(3) { 128 } else { 64 };
        inplace!("ol_corr_quiet", [0i32; OL_LAGS], |k, y| k.ol_corr_quiet(&quiet[..n], &mut y));
        // the high pass from any state, near its limit too: loud input first, then scaled
        let (mut hp, loud): (HpWsp, [i16; 128]) = (HpWsp::INIT, arr(r));
        let hold = 13000 + r.below(2000) as i16;
        hp.run(&if r.one_in(2) { loud } else { loud.map(|v| if v < 0 { -hold } else { hold }) }, &mut [0; 128]);
        hp.scale(r.below(9) as i16 - 6);
        // what is run after it shows the state left behind
        inplace!("ol_quiet", ([0i32; OL_LAGS], [0i16; 128], [0i16; 64]), |k, y| {
            let mut hp = hp;
            k.ol_quiet(&quiet[..n], &mut y.0, &mut hp, &mut y.1[..n - OL_MAX]);
            hp.run(&loud[..64], &mut y.2)
        });
        let few = r.one_in(2);
        let corr: [i32; OL_LAGS] = core::array::from_fn(|_| if few { 2 * (r.below(3) as i32 - 1) } else { r.u32() as i32 & !1 });
        let mut weights = || -> [i32; OL_LAGS] { core::array::from_fn(|_| (if few { 16384 } else { 1 + r.below(32767) as i32 }) << 15) };
        let (near, far) = (weights(), weights());
        let near = r.one_in(2).then_some(&near);
        same!("ol_best", |k| k.ol_best(&corr, &far, near));
        let exc: [i16; EXC_PAST + 65] = arr(r);
        let min = 34 + r.below(183) as i16;
        let absolute = r.one_in(2);
        let (fr2, fr1) = if r.one_in(2) { (34, 92) } else { (128, 160) };
        let xx = Scalar.energy(&x);
        same!("closed_loop", |k| closed_loop(k, &exc, &x, xx, &Response::new(k, &h), min, absolute, fr2, fr1));
        // target and excitation alike, energies around the limit of `sums_fit`
        let (sa, lag) = (3900 + r.below(400) as i16, min as usize + r.below(16) as usize);
        let sb = ((1 << 24) / sa as i32 + r.below(9) as i32 - 4) as i16;
        let sign: [bool; EXC_PAST + 65] = core::array::from_fn(|_| r.one_in(2));
        let (le, mut lh) = (sign.map(|s| if s { -sa } else { sa }), [0i16; 64]);
        lh[0] = 32767;
        let lx: [i16; 64] = core::array::from_fn(|i| if sign[EXC_PAST - lag + i] { -sb } else { sb });
        same!("closed_loop at its limits", |k| closed_loop(k, &le, &lx, Scalar.energy(&lx), &Response::new(k, &lh), min, absolute, fr2, fr1));
        // the caller keeps -32768 out of the target
        let xn = x.map(|v| v.max(-32767));
        let next: [i16; 4] = arr(r);
        inplace!("norm_corr_4", ([0i16; 64], ([0; 4], [0; 4])), |k, y| k.norm_corr_4::<true>(&c, &mut y.0, &xn, &h, &next, &mut y.1));
        // where twice the sample stops fitting in 16 bits
        let next: [i16; 4] =
            core::array::from_fn(|_| if r.one_in(2) { next[0] >> 2 } else { [-32768, -16385, -16384, 16383, 16384, 32767][r.below(6) as usize] });
        inplace!("norm_corr_4 at the limit", ([0i16; 64], ([0; 4], [0; 4])), |k, y| k.norm_corr_4::<true>(&c, &mut y.0, &xn, &h, &next, &mut y.1));
        inplace!("norm_corr_4 without sums", ([0i16; 64], ([0; 4], [0; 4])), |k, y| k.norm_corr_4::<false>(&c, &mut y.0, &xn, &h, &next, &mut y.1));
        let s: [Sums4; 4] = core::array::from_fn(|_| {
            let edge = [0, 1, (1 << 30) - 1, 1 << 29][r.below(4) as usize];
            (
                core::array::from_fn(|_| r.u32() as i32 >> r.below(32) | r.below(2) as i32),
                core::array::from_fn(|_| if r.one_in(8) { edge } else { (r.u32() >> (2 + r.below(30))) as i64 }),
            )
        });
        let scale = -(r.below(17) as i32);
        same!("normalised_corr", |k| (k.normalised_corr(&s, scale), k.normalised_corr(&[s[0]], scale)));
        same!("best_lag", |k| k.best_lag(&s, scale));
        let few = r.one_in(2);
        let val: [i16; 24] = arr(r).map(|v: i16| if few { v >> 14 } else { v });
        same!("last_max", |k| k.last_max(val[4..20].try_into().unwrap()));
        let i0 = r.below(16) as usize;
        let near = Near { mid: *val[4..].first_chunk().unwrap(), ends: [0, 20].map(|i| *val[i..].first_chunk().unwrap()) };
        let (first, step) = [(-3, 1), (-2, 2), (0, 1), (0, 2)][r.below(4) as usize];
        same!("best_quarter", |k| k.best_quarter(&near, i0, first, step));
        let (t0, frac) = closed_loop(Scalar, &exc, &x, xx, &Response::new(Scalar, &h), min, absolute, fr2, fr1);
        let (src, phase) = ltp_position(t0, frac);
        inplace!("pred_lt4", exc, |k, y| k.pred_lt4(&mut y, src, phase));
        inplace!("pred_exc", exc, |k, y| k.pred_exc(&mut y, src, phase));
        // every lag
        let (src, phase) = ltp_position(PIT_MIN + r.below(198) as i16, r.below(4) as i16);
        inplace!("pred_exc, any lag", exc, |k, y| k.pred_exc(&mut y, src, phase));
        inplace!("ltp_filter", exc, |k, y| k.ltp_filter(&mut y));
        same!("dots", |k| k.dots([&exc[..64], &x, &wsp[..64]], [&h, &x, &x]));
        same!("gain_pitch", |k| gain_pitch(k, &x, xx, &h));
        same!("gain_pitch2", |k| gain_pitch2(k, &x, xx, [&h, &c]));
        let (pit, g) = gain_pitch(Scalar, &x, xx, &h);

        // codebook: the steps, then the whole
        inplace!("signs", x, |k, y| k.signs(mu, &c, e.wrapping_mul(1777), &mut y));
        let sign: [i16; 64] = core::array::from_fn(|_| if r.one_in(2) { 32767 } else { -32768 });
        let mut hp = [0i16; 128];
        hp[64..].copy_from_slice(&h);
        let diag: [[i16; 16]; 4] = [arr(r), arr(r), arr(r), arr(r)];
        let t = r.below(4) as usize;
        inplace!("cor_h_vec", ([0i16; 16], [0i16; 16]), |k, y| k.cor_h_vec(&hp, &x, t, (t + 1) & 3, &sign, &diag, &mut y.0, &mut y.1));
        inplace!("cross_corr", [[0i16; 256]; 4], |k, y| k.cross_corr(&h, &sign, &mut y));
        // the exact table wants a quiet h
        let mut hq = h;
        while Scalar.energy(&hq[..]) >= QUIET_H {
            hq.iter_mut().for_each(|v| *v >>= 1);
        }
        let mut table = Table::EMPTY;
        Scalar.table(&hq, &mut table);
        same!("table", |k| {
            let mut r = Table::EMPTY;
            k.table(&hq, &mut r);
            (0..64).flat_map(|p| *r.row(p)).collect::<Vec<_>>()
        });
        inplace!("table_diag", [[0i16; 16]; 4], |k, y| {
            let mut r = Table::EMPTY;
            k.table_diag(&hq, &mut r, &mut y)
        });
        same!("by_track", |k| k.by_track(&c));
        // many equal ones, too
        let few = r.below(16);
        let dn2 = x.map(|v| v.saturating_abs() >> few);
        same!("best8", |k| k.best8(&dn2));
        let (sg, order) = (Scalar.by_track(&sign), Scalar.best8(&dn2));
        inplace!("cross_rows", [[0i16; 256]; 4], |k, y| k.cross_rows(&table, &sg, &order, &mut y));
        let sums: Tracks<i32> = core::array::from_fn(|_| core::array::from_fn(|_| r.u32() as i32 >> (2 + r.below(20))));
        let (px, py) = (r.below(64) as usize, r.below(64) as usize);
        inplace!("add_rows", sums, |k, y| k.add_rows(&mut y, table.row(px), sign[px], table.row(py), sign[py]));
        same!("round_cor", |k| k.round_cor(&sums[t], &sg[t], &diag[t]));
        let (mut cx, mut cy): ([i16; 16], [i16; 16]) = (arr(r), arr(r));
        let mut cross: [i16; 256] = arr(r);
        if r.one_in(2) {
            // energies as they come: positive
            for v in cx.iter_mut().chain(&mut cy).chain(&mut cross) {
                *v = v.saturating_abs() >> 1;
            }
        }
        let mut marked = dn2;
        for (t, order) in order.iter().enumerate() {
            for (k, &i) in order.iter().enumerate() {
                marked[4 * i as usize + t] = k as i16 - 8;
            }
        }
        let from = Pair { ix: 0, iy: 0, ps: r.u32() as i16 >> r.below(16), alp: r.u32() as i16 >> r.below(16) };
        let (bt, u) = ((Scalar.by_track(&marked), Scalar.by_track(&h)), (t + 1) & 3);
        let thres = r.below(8) as i16 - 7;
        let s = PairSearch { thres, mark: &bt.0[t], track_x: t, track_y: u, dn_x: &bt.1[t], dn_y: &bt.1[u], cor_x: &cx, cor_y: &cy, cross: &cross };
        same!("search_pair", |k| k.search_pair(&s, &from));
        let (cx, cy, cross) = (cx.map(|v| v.clamp(-24000, 24000)), cy.map(|v| v.clamp(-24000, 24000)), cross.map(|v| v % 4001));
        let from = Pair { alp: from.alp.clamp(-16000, 16000), ..from };
        let s = PairSearch { cor_x: &cx, cor_y: &cy, cross: &cross, ..s };
        same!("search_quiet", |k| k.search_quiet(&s, &from));
        // every sum at its limit
        let lim = |r: &mut Rng, v: i16| if r.one_in(2) { v } else { -v };
        let (cx, cy): ([i16; 16], [i16; 16]) = (core::array::from_fn(|_| lim(r, 24000)), core::array::from_fn(|_| lim(r, 24000)));
        let cross: [i16; 256] = core::array::from_fn(|_| lim(r, 4000));
        let from = Pair { alp: lim(r, 16000), ps: [32767, -32768, from.ps][r.below(3) as usize], ..from };
        let dn: Tracks<i16> = core::array::from_fn(|_| core::array::from_fn(|_| [32767, -32768, 0, 1][r.below(4) as usize]));
        let s = PairSearch { dn_x: &dn[t], dn_y: &dn[u], cor_x: &cx, cor_y: &cy, cross: &cross, ..s };
        same!("search_quiet at the limit", |k| k.search_quiet(&s, &from));
        // h right below the energy where the table ends: in one sample, or alike in all
        let top = if r.one_in(2) { (1 + r.below(64) as usize, 8191) } else { (64, 1023) };
        let at = r.below(64) as usize;
        let mut h_edge: [i16; 64] = core::array::from_fn(|i| if i >= at && i < at + top.0 { lim(r, top.1) } else { 0 });
        while Scalar.energy(&h_edge[..]) >= QUIET_H {
            h_edge[at + (r.below(64) as usize % (64 - at))] = 0;
        }
        let mut table = Table::EMPTY;
        Scalar.table(&h_edge, &mut table);
        inplace!("table_diag at the limit", [[0i16; 16]; 4], |k, y| {
            let mut r = Table::EMPTY;
            k.table_diag(&h_edge, &mut r, &mut y)
        });
        same!("table at the limit", |k| {
            let mut r = Table::EMPTY;
            k.table(&h_edge, &mut r);
            (0..64).flat_map(|p| *r.row(p)).collect::<Vec<_>>()
        });
        inplace!("cross_rows at the limit", [[0i16; 256]; 4], |k, y| k.cross_rows(&table, &sg, &order, &mut y));
        // products of h and the target right where the NEON version gives up
        let l1: i64 = h.iter().map(|v| v.unsigned_abs() as i64).sum();
        let edge = ((0x4000_0000 / l1.max(1)).min(32766) as i32 + r.below(5) as i32 - 2).clamp(1, 32768);
        let x_edge: [i16; 64] = core::array::from_fn(|_| if r.one_in(2) { edge.min(32767) as i16 } else { -edge as i16 });
        inplace!("cor_h_x at the limit", [0i16; 64], |k, y| k.cor_h_x(&h, &x_edge, &mut y));
        inplace!("cor_h at the limit", [0i16; 64], |k, y| k.cor_h(&Response::new(k, &h), &x_edge, &mut y));
        // samples about 32639, the largest that splits into two signed octets, with an h
        // small enough for sums below the other limit
        let x_split: [i16; 64] = core::array::from_fn(|_| match r.below(6) {
            0 => -32768,
            1 => r.u32() as i16,
            _ => lim(r, 32639),
        });
        let small = h.map(|v| v >> 6);
        inplace!("cor_h_x of the largest that splits", [0i16; 64], |k, y| k.cor_h_x(&small, &x_split, &mut y));
        inplace!("cor_h of the largest that splits", [0i16; 64], |k, y| k.cor_h(&Response::new(k, &small), &x_split, &mut y));
        inplace!("convolve_exc of the largest that splits", [0i16; 64], |k, y| k.convolve_exc(&x_split, &Response::new(k, &small), &mut y));
        // the response so, with little to filter: `Response` has the octets of h
        let little = x.map(|v| v >> 6);
        inplace!("cor_h with the largest h that splits", [0i16; 64], |k, y| k.cor_h(&Response::new(k, &x_split), &little, &mut y));
        inplace!("convolve_exc with the largest h that splits", [0i16; 64], |k, y| k.convolve_exc(&little, &Response::new(k, &x_split), &mut y));
        inplace!("convolve of the largest taps that split", [0i16; 64], |k, y| k.convolve(&small, &x_split, &mut y));
        inplace!("convolve2 of the largest taps that split", [[0i16; 64]; 2], |k, y| k.convolve2(&[&small, &x.map(|v| v >> 6)], &x_split, &mut y));
        let (dn, y0): ([i16; 64], [i16; 64]) = (arr(r), arr(r));
        // half energies as they come, or anything
        let e2: [[i16; 32]; 2] = [arr(r), arr(r)];
        let e2 = if r.one_in(4) { e2 } else { e2.map(|e| e.map(|v| v.saturating_abs() >> 1)) };
        let dn2 = if r.one_in(2) { dn2 } else { core::array::from_fn(|_| [32767, 0, 1, 16384][r.below(4) as usize]) };
        same!("search_two", |k| k.search_two(&dn2, &h, &sign, &e2));
        same!("search_two, quiet", |k| k.search_two(&dn2, &hq, &sign, &e2));
        // sums that saturate at any step
        let loud: [i16; 64] = core::array::from_fn(|_| [32767, -32768, 23170, -23170, 1, 0][r.below(6) as usize]);
        same!("search_two, loud", |k| k.search_two(&dn2, &loud, &sign, &e2));
        inplace!("search_2t", (dn, [0i16; 64], y0), |k, y| code::search_2t(k, &mut y.0, &c, &h, &mut y.1, &mut y.2));
        let book = &code::BOOKS[r.below(8) as usize];
        inplace!("search_4t", (dn, [0i16; 64], y0), |k, y| code::search_4t(k, book, &mut y.0, &c, &h, &mut y.1, &mut y.2, &mut scratch));
        // responses around the switch from the table to filtered pulses, and pulses that pile up
        let (h_near, level) = (if r.one_in(2) { h_edge } else { hq }, r.below(4));
        let h_near = h_near.map(|v| ((v as i32) << level).clamp(-32768, 32767) as i16);
        inplace!("search_4t at the limit", (dn, [0i16; 64], y0), |k, y| code::search_4t(
            k,
            book,
            &mut y.0,
            &c,
            &h_near,
            &mut y.1,
            &mut y.2,
            &mut scratch
        ));
        // the searches side by side at their guards: energies from nothing up to where
        // the table ends, correlations that go with them, that are all alike, or that
        // are the largest whose sums fit
        let to = 1i64 << (10 + r.below(19));
        let mut h_side: [i16; 64] = if r.one_in(3) { h_edge } else { arr(r) };
        if r.one_in(2) {
            let decay = 0.75 + r.below(25) as f64 / 100.0;
            h_side = core::array::from_fn(|i| (h_side[i] as f64 * decay.powi(i as i32)) as i16);
        }
        while Scalar.energy(&h_side[..]) >= to {
            h_side = h_side.map(|v| v / 2);
        }
        let most = [4095, 4096, 32767 / 24, 32767 / 24 + 1, 32767 / 12 + 1, 32767 / 20, 1 + r.below(300) as i32][r.below(7) as usize];
        let mut dn_side = [0i16; 64];
        if r.one_in(2) {
            Scalar.cor_h_x(&h_side, &x, &mut dn_side);
        } else {
            // the last kind leaves the first pulses without any, and the guess far off
            let kind = r.below(3);
            dn_side = core::array::from_fn(|_| {
                let v = match kind {
                    0 => most,
                    1 => r.below(most as u32 + 1) as i32,
                    _ => {
                        if r.one_in(12) {
                            most
                        } else {
                            r.below(4) as i32
                        }
                    }
                };
                lim(r, v as i16)
            });
            if r.one_in(4) {
                // pulses that pile up: energies far above the usual ones
                let (a, b) = (r.below(200) as i16, r.one_in(2));
                h_side = h_side.map(|v| (v.saturating_abs() >> 1) + a);
                dn_side = dn_side.map(|v| if b { v.saturating_abs() } else { v });
                while Scalar.energy(&h_side[..]) >= to {
                    h_side = h_side.map(|v| v / 2);
                }
            }
        }
        if r.one_in(16) {
            dn_side[r.below(64) as usize] = [-32768, 32767, 4096, -4096][r.below(4) as usize];
        }
        if r.one_in(8) {
            // one position per track, and h one sample: all pulses add up to that one,
            // which may get out of range
            h_side = [0; 64];
            let peak = 6000 + r.below(11000) as i16;
            h_side[r.below(4) as usize] = lim(r, peak);
            dn_side = [0; 64];
            for t in 0..4 {
                let v = 1 + r.below(1300) as i16;
                dn_side[4 * r.below(12) as usize + t] = lim(r, v);
            }
        }
        // the strong ones not among the first to try
        let c_side: [i16; 64] = core::array::from_fn(|i| if r.one_in(2) && dn_side[i].unsigned_abs() > 100 { 0 } else { c[i] });
        inplace!("search_4t at its guards", (dn_side, [0i16; 64], y0), |k, y| {
            code::search_4t(k, book, &mut y.0, &c_side, &h_side, &mut y.1, &mut y.2, &mut scratch)
        });
        // the 2-track search with the energies that belong to h, up to beyond its limit,
        // and the largest correlations it takes
        let up = r.below(3);
        let h_two = h_side.map(|v| ((v as i32) << up).clamp(-32768, 32767) as i16);
        let most = [16383, 16384, 180, 181, 1 + r.below(3) as i32, 1 << r.below(15)][r.below(6) as usize];
        let kind = r.below(3);
        let dn_two: [i16; 64] = core::array::from_fn(|i| match kind {
            0 => dn_side[i].saturating_abs(),
            1 => r.below(most as u32 + 1) as i16,
            _ => most as i16 - r.below(2) as i16,
        });
        let mut e_two = [[0i16; 32]; 2];
        let mut e = 0x1_0000i64;
        for n in 0..64 {
            e += 2 * (h_two[n] as i64).pow(2);
            e_two[(63 - n) & 1][(63 - n) >> 1] = (e.min(i32::MAX as i64) >> 17) as i16;
        }
        // positions with the sign in bit 4, often many alike
        let wide = [31u32, 7, 3, 15][r.below(4) as usize];
        let base = [r.u32(), r.u32(), 0, 0][r.below(4) as usize];
        let pos: [u64; 4] = core::array::from_fn(|_| (0..6).fold(0, |p, _| p << 8 | ((base ^ (r.u32() & wide)) & 31) as u64));
        same!("indices", |k| [64, 72, 88].map(|bits| k.indices(bits, &pos)));
        same!("half_energies", |k| k.half_energies(&h));
        same!("half_energies at its guard", |k| k.half_energies(&h_two));
        same!("search_two at its guards", |k| k.search_two(&dn_two, &h_two, &sign, &e_two));

        // gains
        let (clip, low, q) = (r.one_in(2), r.one_in(2), r.below(12) as i16 - 3);
        let mem: [i16; 4] = arr(r);
        inplace!("quant_gain", mem, |k, y| {
            let n = quant_gain(k, &x, &h, q, &dn, k.energy(&c), &g, low, pit, clip, &mut y);
            (n.index, n.pitch, n.code)
        });
        let pairs: [i16; 128] = arr::<128>(r).map(|v| v.max(-32767));
        let part: [(i16, i16); 5] = core::array::from_fn(|_| (r.u32() as i16 >> r.below(16), (r.u32() & 0xfff) as i16));
        let np = 16 * (1 + r.below(8) as usize);
        same!("gain_search", |k| k.gain_search(&pairs[..np], &part, mu));
        // the error is flat around its least value there: many pairs nearly as good, or as good
        let (gp, gc) = (r.below(GainTable::PITCH_MAX as u32) as i32, r.below(32768) as i32);
        let (wide, m) = (r.below(12), (r.one_in(2) as i64 + 1) << 23);
        let gain: [i16; 256] = core::array::from_fn(|i| {
            let (v, max) = if i % 2 == 0 { (gp, GainTable::PITCH_MAX as i32) } else { (gc, 32767) };
            (v + r.below(2 << wide) as i32 - (1 << wide)).clamp(0, max) as i16
        });
        let gain = GainTable::new(&gain);
        let g0 = [16384, 32767, 16384 + r.below(16384) as i16, r.below(32768) as i16][r.below(4) as usize];
        let best = (m * (2 - r.below(2) as i64), m * (2 - r.below(2) as i64) >> r.below(6));
        let gcq = (gc as i64 * g0 as i64) >> 15;
        let mut five = [best.0, -(best.0 * gp as i64) >> 14, best.1, -(best.1 * gcq) >> 14, 0];
        match r.below(4) {
            0 => five = five.map(|c| c >> r.below(20)),
            1 => five = core::array::from_fn(|_| [-1, 1][r.below(2) as usize] << 25),
            2 => five = core::array::from_fn(|_| (r.u32() as i32 >> (6 + r.below(26))) as i64),
            _ => {}
        }
        let five = five.map(|c| c.clamp(-1 << 25, 1 << 25) as i32);
        let (first, size) = [(0, 64), (0, 48), (r.below(65) as usize, 64)][r.below(3) as usize];
        same!("gain_search_in", |k| k.gain_search_in(&gain, first, size, &five, g0));
        // any normalised factors, near each other or far apart
        let sums: [i32; 3] = core::array::from_fn(|i| (r.u32() as i32 >> r.below(32) | 1) & if i == 0 { i32::MAX } else { -1 });
        let part = [r.u32() as i16 & 0x3fff | 0x4000, r.below(31) as i16, if r.one_in(9) { -32768 } else { r.u32() as i16 }, r.below(31) as i16];
        let scale = r.below(160) as i16 - 80;
        same!("gain_index", |k| k.gain_index(&gain, first, size, &sums, &part, scale, g0));
        let n = 8 + r.below(57) as usize;
        same!("largest", |k| k.largest(&x[..n]));
        same!("pitch_gains_below", |k| k.pitch_gains_below(&pairs[..2 * lg], pit));
        same!("voice_factor", |k| voice_factor(k, &x, q, pit & i16::MAX, Scalar.energy(&c), mu & i16::MAX));
        let gain_code = r.u32() as i16;
        inplace!("mix_exc", x, |k, y| k.mix_exc(&mut y, &c, gain_code, pit));
        inplace!("enhance_exc", x, |k, y| k.enhance_exc(&mut y, &c, mu, gain_code, pit));

        // at the guards of the AVX2 versions: factors of -32768, and the code's part
        // on its rail or next to it with a sum on the limit of the rounding
        let lowest = |r: &mut Rng| if r.one_in(2) { i16::MIN } else { r.u32() as i16 };
        let (mu, tmp, pit) = (lowest(r), lowest(r), lowest(r));
        inplace!("preemph, any factor", x, |k, y| k.preemph(&mut y, mu));
        same!("sharpen_pitch", |k| k.sharpen_pitch(&x, mu, pit));
        inplace!("preemph2, any factor", *x.first_chunk::<32>().unwrap(), |k, y| k.preemph2(&mut y, mu));
        same!("updt_tar, any gain", |k| k.updt_tar(&x, &h, mu));
        let rails: [i16; 32] = core::array::from_fn(|_| if r.one_in(4) { 32767 } else { i16::MIN });
        inplace!("preemph2, on the rails", rails, |k, y| k.preemph2(&mut y, mu));
        inplace!("mix_exc, any gain", x, |k, y| k.mix_exc(&mut y, &c, gain_code, pit));
        inplace!("enhance_exc, any gain", x, |k, y| k.enhance_exc(&mut y, &c, tmp, gain_code, pit));
        let zeros = pit.trailing_zeros().min(13);
        let e_edge: [i16; 64] = core::array::from_fn(|_| (((r.u32() as i32).wrapping_mul(2) + 1) << (13 - zeros)) as i16);
        let g = [gain_code, 1024, 2048, 4096][r.below(4) as usize];
        let c_edge: [i16; 64] = core::array::from_fn(|_| {
            let v = (1 << 25) / (g as i32).abs().max(1025) + r.below(5) as i32 - 2;
            (if r.one_in(2) { -v } else { v }).clamp(-32768, 32767) as i16
        });
        inplace!("mix_exc on the rail", e_edge, |k, y| k.mix_exc(&mut y, &c_edge, g, pit));
        // sums next to 2^32, small again in 32 bits: sixteen taps of 8192, all products of one sign
        let up: [bool; 16] = core::array::from_fn(|_| r.one_in(2));
        let (far, all) = (r.below(9) as i16 - 4, r.one_in(2));
        let taps: [i16; 17] = core::array::from_fn(|k| {
            if k == 0 {
                4096
            } else if up[k - 1] {
                8192 + far
            } else {
                -8192 - far
            }
        });
        let mem: [i16; 16] = core::array::from_fn(|i| if up[15 - i] == all { 32767 } else { -32767 });
        let soft = x.map(|v| v >> 9);
        inplace!("syn_filt, sums that wrap", soft, |k, y| k.syn_filt(&taps, &mut y, &mem));
        inplace!("syn_filt2, sums that wrap", ([0i16; 64], [0i16; 80]), |k, y| k.syn_filt2([&taps, &taps], [&mut y.0, &mut y.1], [&mem, &mem]));
        let far_x: [i16; 80] = core::array::from_fn(|i| if i < 16 { mem[i] } else { soft[i - 16] });
        inplace!("weigh, sums that wrap", ([0i16; 64], 0i16), |k, y| k.weigh(&taps, &far_x, &mut y.0, &mut y.1));
        for (p, q) in [(&taps, &a), (&a, &taps), (&taps, &taps)] {
            inplace!("targets, sums that wrap", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(p, q, &soft, &mem, &mut y.0, &mut y.1, &mut y.2));
        }
        // a tap of -32768 and a signal quiet enough for it
        let mut low = [0i16; 17];
        low[0] = 4096;
        low[9 + r.below(8) as usize] = i16::MIN;
        let hum: [i16; 16] = core::array::from_fn(|i| (mem[i] as i32 * (1 + r.below(7) as i32) >> 15) as i16);
        inplace!("syn_filt, a tap of -32768", [0i16; 64], |k, y| k.syn_filt(&low, &mut y, &hum));
        for (p, q) in [(&low, &a), (&a, &low)] {
            inplace!("targets, a tap of -32768", (0i16, [0i16; 64], [0i16; 64]), |k, y| k.targets(p, q, &soft, &hum, &mut y.0, &mut y.1, &mut y.2));
        }
    }
    count
}

#[cfg(feature = "ref3gpp")]
mod g3 {
    use super::*;
    use fast_amrwb::enc::filter::*;

    extern "C" {
        fn g3_HP50_12k8(x: *mut i16, lg: i16, mem: *mut i16);
        fn g3_HP400_12k8(x: *mut i16, lg: i16, mem: *mut i16);
        fn g3_Hp_wsp(x: *const i16, y: *mut i16, lg: i16, mem: *mut i16);
        fn g3_scale_mem_Hp_wsp(mem: *mut i16, exp: i16);
        fn g3_Deemph2(x: *mut i16, mu: i16, l: i16, mem: *mut i16);
        fn g3_Deemph_32(h: *const i16, l: *const i16, y: *mut i16, mu: i16, n: i16, mem: *mut i16);
        fn g3_LP_Decim2(x: *mut i16, l: i16, mem: *mut i16);
    }

    /// Returns the number of functions compared.
    pub fn filters(seed: u64, rounds: u64) -> usize {
        let mut r = Rng::new(seed);
        let r = &mut r;
        for round in 0..rounds {
            // SAFETY (all blocks below): every buffer has the length the
            // reference reads or writes.
            let (mut m50, mut m400, mut mw) = ([0i16; 6], [0i16; 6], [0i16; 9]);
            let (mut f50, mut f400, mut fw) = (HighPass::INIT, HighPass::INIT, HpWsp::INIT);
            for _ in 0..3 {
                let mut c: [i16; 256] = arr(r);
                let mut n = c;
                unsafe { g3_HP50_12k8(c.as_mut_ptr(), 256, m50.as_mut_ptr()) };
                f50.hp50(&mut n);
                check("HP50_12k8", seed, round, c, n);
                let mut c: [i16; 64] = arr(r);
                let mut n = c;
                unsafe { g3_HP400_12k8(c.as_mut_ptr(), 64, m400.as_mut_ptr()) };
                f400.hp400(&mut n);
                check("HP400_12k8", seed, round, c, n);
                let x: [i16; 128] = arr(r);
                let (mut c, mut n) = (x, x);
                unsafe { g3_Hp_wsp(x.as_ptr(), c.as_mut_ptr(), 128, mw.as_mut_ptr()) };
                fw.run(&x, &mut n);
                check("Hp_wsp", seed, round, c, n);
                let e = r.below(25) as i16 - 12;
                unsafe { g3_scale_mem_Hp_wsp(mw.as_mut_ptr(), e) };
                fw.scale(e);
            }
            let mut c: [i16; 256] = arr(r);
            let mut n = c;
            let mut cm = r.u32() as i16;
            let mut nm = cm;
            unsafe { g3_Deemph2(c.as_mut_ptr(), 22282, 256, &mut cm) };
            deemph2(&mut n, &mut nm);
            check("Deemph2", seed, round, (c, cm), (n, nm));
            let mut cm3: [i16; 3] = arr(r);
            let mut nm3 = cm3;
            unsafe { g3_LP_Decim2(c.as_mut_ptr(), 256, cm3.as_mut_ptr()) };
            lp_decim2(&mut n, &mut nm3);
            check("LP_Decim2", seed, round, (&c[..128], cm3), (&n[..128], nm3));
            let (hi, mut lo): ([i16; 64], [i16; 64]) = (arr(r), arr(r));
            lo.iter_mut().for_each(|v| *v &= 0xfff);
            let (mut c, mut n) = ([0i16; 64], [0i16; 64]);
            unsafe { g3_Deemph_32(hi.as_ptr(), lo.as_ptr(), c.as_mut_ptr(), 22282, 64, &mut cm) };
            deemph_32(&hi, &lo, &mut n, &mut nm);
            check("Deemph_32", seed, round, (c, cm), (n, nm));
        }
        7
    }
}
