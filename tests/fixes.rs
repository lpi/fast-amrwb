//! Where the C this codec was ported from leaves the 3GPP TS 26.173 reference, and this does
//! not: one input for each fix, made here from numbers alone, that comes out different without it.
//!
//! The digests are those of the reference's output. To make them again: run these tests with
//! FAST_AMRWB_DUMP=<dir> to write the inputs, then `ref3gpp golden <dir>/*` (lab/ref3gpp/build.sh).
//! Without DTX the encoder's are in the first line for a file, with DTX in the second.
use fast_amrwb::dec::{BadFrame, Decoder, RxType, FRAME, STORAGE_MAX};
use fast_amrwb::enc::{Encoder, Format, OUT_MAX};
use fast_amrwb::simd::Simd;

const OCTETS: [usize; 16] = [17, 23, 32, 36, 40, 46, 50, 58, 60, 5, 0, 0, 0, 0, 0, 0];
const SID: u8 = 9;
const LOST: u8 = 14;
const NO_DATA: u8 = 15;

/// xorshift64
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }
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
fn sets() -> [Simd; 4] {
    [Simd::detect(), Simd::no_sve(), Simd::plain_neon(), Simd::scalar()]
}
/// FNV-1a over the octets.
fn fnv(h: &mut u64, b: &[u8]) {
    for &b in b {
        *h = (*h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
}
const FNV: u64 = 0xcbf2_9ce4_8422_2325;
/// Keeps an input for the reference.
fn dump(name: &str, b: &[u8]) {
    if let Some(d) = std::env::var_os("FAST_AMRWB_DUMP") {
        std::fs::write(std::path::Path::new(&d).join(name), b).unwrap();
    }
}

/// Storage frames for a decoder.
#[derive(Default)]
struct Stream(Vec<[u8; STORAGE_MAX]>);
impl Stream {
    /// A good frame of this type; zeros behind `data`.
    fn frame(mut self, ft: u8, data: &[u8]) -> Self {
        let mut f = [0; STORAGE_MAX];
        f[0] = ft << 3 | 4;
        f[1..1 + data.len()].copy_from_slice(data);
        self.0.push(f);
        self
    }
    fn times(self, n: usize, ft: u8) -> Self {
        (0..n).fold(self, |s, _| s.frame(ft, &[]))
    }
    /// A SID_UPDATE with noise of any spectrum, `level` 0..64.
    fn sid_update(self, r: &mut Rng, level: u8) -> Self {
        // 28 bits for the spectrum, six for the level, one for dithering, then the type
        let v = (r.next() as u64) >> 4 << 36 | (level as u64) << 30 | (r.below(2) as u64) << 29 | 1 << 28;
        self.frame(SID, &v.to_be_bytes()[..5])
    }
    /// The frames and the digest of the PCM are the reference's with every set of kernels.
    #[track_caller]
    fn plays_as_3gpp(&self, name: &str, frames: usize, digest: u64) {
        // one octet with quality bit and type, then the data
        let cut: Vec<u8> = self.0.iter().flat_map(|f| [vec![0x10 | f[0] >> 3], f[1..1 + OCTETS[(f[0] >> 3) as usize]].to_vec()].concat()).collect();
        dump(&format!("{name}.cmd"), &cut);
        for simd in sets() {
            let (mut d, mut h) = (Decoder::with_simd(simd), FNV);
            for f in &self.0 {
                let mut x = [0i16; FRAME];
                d.decode(f, &mut x);
                x.iter().for_each(|v| fnv(&mut h, &v.to_le_bytes()));
            }
            assert!((self.0.len(), h) == (frames, digest), "{name}, {}: {} frames, {h:#018x}, not {digest:#018x}", simd.name(), self.0.len());
        }
    }
}

/// A SID_FIRST before eight speech frames averages an energy history that started eight
/// times too high: near full scale instead of a peak of 12.
#[test]
fn f1_an_early_sid_first_is_quiet() {
    let s = Stream::default().frame(SID, &[]);
    s.plays_as_3gpp("f1", 1, 0x3aaafba4153107c0);
    let mut x = [0; FRAME];
    Decoder::new().decode(&s.0[0], &mut x);
    assert_eq!(x.iter().map(|v| v.unsigned_abs()).max(), Some(12));
}
/// 6.60: a subframe so loud that the gain control has to shift right.
#[test]
fn f2_gain_control_of_a_full_scale_subframe() {
    // one frame over and over, whose gains build up
    let mut s = Stream::default();
    for seed in [17, 104, 214] {
        let mut r = Rng::new(seed);
        let f: [u8; 17] = core::array::from_fn(|_| r.next() as u8);
        s = (0..30).fold(s.frame(SID, &[]), |s, _| s.frame(0, &f));
    }
    s.plays_as_3gpp("f2", 93, 0xee3e5a0e412b7eb1);
}
/// A SID_UPDATE after more than 50 frames without one is taken, not muted.
#[test]
fn f3_a_late_sid_update_counts() {
    let mut r = Rng::new(3);
    let mut s = Stream::default().sid_update(&mut r, 40);
    for gap in 47..54 {
        s = s.times(gap, NO_DATA).sid_update(&mut r, 30);
    }
    s.plays_as_3gpp("f3", 358, 0xb273b6f157fa5563);
}
/// NO_DATA while the far end talks is a lost frame, not a silent one.
#[test]
fn f4_no_data_in_speech_is_no_dtx() {
    Stream::default().times(1, NO_DATA).frame(SID, &[]).plays_as_3gpp("f4", 2, 0x047b692398475388);
}
/// Comfort noise with a peaky spectrum, whose filter is scaled down.
#[test]
fn f5_a_peaky_sid_update_plays_at_its_level() {
    let mut r = Rng::new(5);
    let mut s = Stream::default();
    for _ in 0..200 {
        s = s.sid_update(&mut r, 35).times(1, NO_DATA);
    }
    s.plays_as_3gpp("f5", 400, 0x8a8ac2a558d9829c);
}
/// More than 50 frames without a SID: the fade goes on below zero.
#[test]
fn f6_the_mute_fades_all_the_way() {
    let mut r = Rng::new(6);
    let mut s = Stream::default().times(2, LOST);
    for level in 0..8 {
        s = s.sid_update(&mut r, level).times(150, NO_DATA);
    }
    s.plays_as_3gpp("f6", 1210, 0xb83f50de031a9678);
}

/// Digest of the storage frames of `pcm` in each of the nine modes.
#[track_caller]
fn encodes_as_3gpp(name: &str, pcm: &[i16], dtx: bool, digest: u64) {
    dump(&format!("{name}.pcm"), &pcm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    for simd in sets() {
        let mut h = FNV;
        for mode in 0..9 {
            let mut e = Encoder::with_simd(Format::Storage, simd);
            for x in pcm.chunks_exact(320) {
                let mut b = [0; OUT_MAX];
                let n = e.encode(mode, dtx, x.try_into().unwrap(), &mut b);
                fnv(&mut h, &b[..n]);
            }
        }
        assert!(h == digest, "{name}, {}: {h:#018x}, not {digest:#018x}", simd.name());
    }
}
/// Eight frames of a sweep of full scale, after up to 44 ms of a constant one. Half a wave is a
/// parabola: whole numbers only, so the samples are the same everywhere.
fn sweep(seed: u64) -> Vec<i16> {
    let mut r = Rng::new(seed);
    let still = r.below(700);
    let (mut step, bend, mut phase) = (1 << 26 | r.below(1 << 30), r.below(700_000), r.next());
    let mut next = || {
        let h = (phase << 1 >> 17) as i32;
        let v = ((h * (32768 - h)) >> 13).min(32767);
        let up = phase >> 31 == 0;
        phase = phase.wrapping_add(step);
        step += bend;
        if up {
            v as i16
        } else {
            -v as i16
        }
    };
    (0..320 * 8).map(|t| if t < still { i16::MAX } else { next() }).collect()
}
/// Which pitch filter leaves less: energies that together pass 32 bits.
#[test]
fn e1_the_filter_choice_does_not_wrap() {
    encodes_as_3gpp("e1_choice_a", &sweep(107), false, 0x4b3eba819f2b960a);
    encodes_as_3gpp("e1_choice_b", &sweep(1698), false, 0xe6d5c2d718431041);
}
/// Correlations that pass 32 bits on the way and come back.
#[test]
fn e1_loud_correlations_saturate_at_every_step() {
    encodes_as_3gpp("e1_sums_a", &sweep(5024), false, 0xc127875c1bb7f58a);
    encodes_as_3gpp("e1_sums_b", &sweep(1071), false, 0x6ab31b324b553ca1);
}
/// Full-scale noise, then full-scale steps that pass for background noise: the energy of such a
/// frame passes 32 bits, and its SID came out far too quiet.
#[test]
fn e2_the_level_of_loud_noise_does_not_wrap() {
    let mut r = Rng::new(1);
    let mut up = true;
    let mut pcm = Vec::new();
    for f in 0..90 {
        up ^= f > 50 && r.below(4) == 0;
        for _ in 0..320 {
            let high = if f < 50 { r.below(2) == 1 } else { up };
            pcm.push(if high { 32767 } else { -32768 });
        }
    }
    encodes_as_3gpp("e2", &pcm, true, 0xadcc19de1722a569);
}

/// The C read one octet past a frame of type 10 to 15. Here the frame is always 61 octets,
/// and what follows the type's own ones changes nothing.
#[test]
fn h1_octets_after_the_frame_are_not_used() {
    for ft in 10..16 {
        let out = [0u8, 0xff].map(|fill| {
            let (mut d, mut x) = (Decoder::new(), [0i16; FRAME]);
            let mut f = [fill; STORAGE_MAX];
            f[0] = ft << 3 | 4;
            (d.decode(&f, &mut x), x)
        });
        assert_eq!(out[0], out[1], "type {ft}");
    }
}
/// The C indexed tables with an unchecked mode and frame type.
#[test]
fn h4_serial_frames_of_no_known_kind_are_refused() {
    let bits = [127i16; 600];
    for ft in 0..8 {
        let ft = RxType::from_code(ft).unwrap();
        for mode in 0..=255 {
            let (mut d, mut x) = (Decoder::new(), [7i16; FRAME]);
            // twice: past the homing check of the first frame
            for _ in 0..2 {
                let r = d.decode_serial(ft, mode, &bits, &mut x);
                assert_eq!(r, if mode <= 9 { Ok(ft) } else { Err(BadFrame) }, "mode {mode}");
            }
            assert!(mode <= 9 || x == [7; FRAME], "nothing is decoded");
        }
    }
    assert!([-1, 8, i32::MAX, i32::MIN].iter().all(|&c| RxType::from_code(c).is_none()));
}
