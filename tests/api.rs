//! The public interface: sizes, errors, lost and bad frames, DTX, and no allocation.
use fast_amrwb::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// Counts the allocations of each thread.
struct Counting;
thread_local!(static ALLOCATIONS: Cell<usize> = const { Cell::new(0) });
// SAFETY: hands everything on to the system's allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        // SAFETY: as the caller promises.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as the caller promises.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

/// A buzz of 100 Hz to 180 Hz with silences: voiced speech, as far as the codec can tell.
fn buzz(i: usize) -> [i16; FRAME_SAMPLES] {
    let period = 90 + 7 * (i as i32 % 11);
    core::array::from_fn(|t| if i % 40 >= 25 { 0 } else { (6000 * (period - 2 * ((320 * i + t) as i32 % period)) / period) as i16 })
}

#[test]
fn modes_have_their_rates_and_sizes() {
    let rates = [6600, 8850, 12650, 14250, 15850, 18250, 19850, 23050, 23850];
    for (i, mode) in Mode::ALL.into_iter().enumerate() {
        assert_eq!((mode.index() as usize, mode.bit_rate(), Mode::from_index(i as u8)), (i, rates[i], Some(mode)));
        let mut out = [0; MAX_FRAME_BYTES];
        let n = Encoder::new().encode(mode, false, &buzz(0), &mut out);
        assert_eq!((n, out[0]), (mode.frame_bytes(), (i as u8) << 3 | 4));
        assert_eq!(n, 1 + (mode.bit_rate() as usize / 50).div_ceil(8));
    }
    assert_eq!(Mode::from_index(9), None);
}

#[test]
fn kernel_sets_have_names_and_can_be_forced() {
    for set in KernelSet::ALL {
        assert_eq!(KernelSet::from_name(set.name()), Some(set));
        assert_eq!(Encoder::with_kernels(set).map(|e| e.kernels()), set.is_supported().then_some(set));
        assert_eq!(Decoder::with_kernels(set).map(|d| d.kernels()), set.is_supported().then_some(set));
    }
    assert!(KernelSet::Scalar.is_supported() && KernelSet::detect().is_supported());
    assert_eq!(Encoder::new().kernels(), KernelSet::detect());
    assert!(KernelSet::from_name("mmx").is_none());
    #[cfg(target_arch = "aarch64")]
    assert!(KernelSet::Neon.is_supported() && !KernelSet::Avx2.is_supported());
    println!("best kernels here: {}", KernelSet::detect().name());
}

#[test]
fn short_frames_are_errors_and_change_nothing() {
    let (mut e, mut a, mut b) = (Encoder::new(), Decoder::new(), Decoder::new());
    for i in 0..20 {
        let (mut f, mut x, mut y) = ([0; MAX_FRAME_BYTES], [0; FRAME_SAMPLES], [0; FRAME_SAMPLES]);
        let n = e.encode(Mode::Kbps23_85, false, &buzz(i), &mut f);
        let mut untouched = [7; FRAME_SAMPLES];
        assert_eq!(a.decode(&[], &mut untouched), Err(FrameError::Empty));
        assert_eq!(a.decode(&f[..n - 1], &mut untouched), Err(FrameError::Truncated));
        assert_eq!(untouched, [7; FRAME_SAMPLES]);
        // octets behind the frame are ignored
        let mut longer = f.to_vec();
        longer.extend([0xff; 40]);
        assert_eq!(a.decode(&longer, &mut x), Ok(FrameKind::SpeechGood));
        assert_eq!(b.decode(&f[..n], &mut y), Ok(FrameKind::SpeechGood));
        assert_eq!(x, y);
    }
}

#[test]
fn every_kind_of_frame_is_reported() {
    let mut d = Decoder::new();
    let mut x = [0; FRAME_SAMPLES];
    let mut play = |f: &[u8]| d.decode(f, &mut x).unwrap();
    assert_eq!(play(&[0x04; 18]), FrameKind::SpeechGood);
    assert_eq!(play(&[0x00; 18]), FrameKind::SpeechBad);
    assert_eq!(play(&[9 << 3 | 4, 0, 0, 0, 0, 0]), FrameKind::SidFirst);
    assert_eq!(play(&[9 << 3 | 4, 0, 0, 0, 0, 0x10]), FrameKind::SidUpdate);
    assert_eq!(play(&[9 << 3, 0, 0, 0, 0, 0]), FrameKind::SidBad);
    assert_eq!(play(&[14 << 3 | 4]), FrameKind::SpeechLost);
    assert_eq!(play(&[15 << 3 | 4]), FrameKind::NoData);
    assert_eq!(d.decode_lost(false, &mut x), FrameKind::SpeechLost);
    assert_eq!(d.decode_lost(true, &mut x), FrameKind::NoData);
}

#[test]
fn lost_speech_is_concealed_and_fades() {
    let (mut e, mut d) = (Encoder::new(), Decoder::new());
    let energy = |x: &[i16]| x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
    let mut x = [0; FRAME_SAMPLES];
    for i in 0..20 {
        let mut f = [0; MAX_FRAME_BYTES];
        let n = e.encode(Mode::Kbps12_65, false, &buzz(i), &mut f);
        d.decode(&f[..n], &mut x).unwrap();
    }
    let before = energy(&x);
    d.decode_lost(false, &mut x);
    let first = energy(&x);
    for _ in 0..30 {
        d.decode_lost(false, &mut x);
    }
    assert!(first > before / 10.0 && energy(&x) < first / 100.0, "{before:.0}, then {first:.0}, then {:.0}", energy(&x));
}

#[test]
fn dtx_sends_less_in_silence() {
    let mut e = Encoder::new();
    let mut sizes = [0; MAX_FRAME_BYTES + 1];
    for i in 0..200 {
        let x = if i < 20 { buzz(i) } else { [0; FRAME_SAMPLES] };
        sizes[e.encode(Mode::Kbps12_65, true, &x, &mut [0; MAX_FRAME_BYTES])] += 1;
    }
    let (speech, sid, nothing) = (sizes[33], sizes[6], sizes[1]);
    assert!(speech + sid + nothing == 200 && nothing > 100 && sid > 10, "{speech} speech, {sid} SID, {nothing} NO_DATA");
}

#[test]
fn a_reset_decoder_is_a_new_one() {
    let (mut e, mut d) = (Encoder::new(), Decoder::new());
    let frames: Vec<_> = (0..30)
        .map(|i| {
            let mut f = [0; MAX_FRAME_BYTES];
            e.encode(Mode::Kbps8_85, true, &buzz(i), &mut f);
            f
        })
        .collect();
    let mut play = || {
        frames
            .iter()
            .flat_map(|f| {
                let mut x = [0; FRAME_SAMPLES];
                d.decode(f, &mut x).unwrap();
                x
            })
            .collect::<Vec<_>>()
    };
    let first = play();
    let second = play();
    d.reset();
    let third = frames
        .iter()
        .flat_map(|f| {
            let mut x = [0; FRAME_SAMPLES];
            d.decode(f, &mut x).unwrap();
            x
        })
        .collect::<Vec<_>>();
    assert!(first == third && first != second);
}

/// Not when a codec is made, not per frame, whatever the kernels.
#[test]
fn nothing_is_allocated() {
    let before = ALLOCATIONS.with(Cell::get);
    let mut frames = 0;
    for set in KernelSet::ALL {
        let (Some(mut e), Some(mut d)) = (Encoder::with_kernels(set), Decoder::with_kernels(set)) else { continue };
        for i in 0..180 {
            let (mut f, mut x) = ([0; MAX_FRAME_BYTES], [0; FRAME_SAMPLES]);
            let n = e.encode(Mode::ALL[i / 20], i % 20 > 9, &buzz(i), &mut f);
            if i % 13 == 5 {
                d.decode_lost(false, &mut x);
            } else {
                d.decode(&f[..n], &mut x).unwrap();
            }
            frames += 1;
        }
    }
    assert_eq!(ALLOCATIONS.with(Cell::get) - before, 0, "in {frames} frames");
}
