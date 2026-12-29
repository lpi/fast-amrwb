//! The C interface: include/fast_amrwb.h, which has the documentation.

use crate::{Decoder, Encoder, FrameError, KernelSet, Mode, FRAME_SAMPLES, MAX_FRAME_BYTES};
use core::ffi::{c_char, c_int};

const EINVAL: c_int = -1;
const ETRUNCATED: c_int = -2;

/// FAST_AMRWB_KERNELS_*: 0 is the best set, the others in the order of `KernelSet::ALL`.
fn kernels(n: c_int) -> Option<KernelSet> {
    match n {
        0 => Some(KernelSet::detect()),
        n => KernelSet::ALL.get(usize::try_from(n).ok()?.checked_sub(1)?).copied(),
    }
}
fn code(set: KernelSet) -> c_int {
    KernelSet::ALL.iter().position(|&s| s == set).map_or(0, |i| i as c_int + 1)
}
fn boxed<T>(x: Option<T>) -> *mut T {
    x.map_or(core::ptr::null_mut(), |x| Box::into_raw(Box::new(x)))
}

#[no_mangle]
pub extern "C" fn fast_amrwb_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}
#[no_mangle]
pub extern "C" fn fast_amrwb_kernels_supported(set: c_int) -> c_int {
    kernels(set).is_some_and(KernelSet::is_supported) as c_int
}

#[no_mangle]
pub extern "C" fn fast_amrwb_encoder_new(set: c_int) -> *mut Encoder {
    boxed(kernels(set).and_then(Encoder::with_kernels))
}
/// # Safety
/// `e` is NULL or from `fast_amrwb_encoder_new`, and not used again.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_encoder_free(e: *mut Encoder) {
    if !e.is_null() {
        // SAFETY: made by `boxed`; the caller gives it up.
        drop(unsafe { Box::from_raw(e) });
    }
}
/// # Safety
/// `e` is NULL or from `fast_amrwb_encoder_new`, and nobody else uses it meanwhile.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_encoder_reset(e: *mut Encoder) {
    // SAFETY: as the caller promises.
    if let Some(e) = unsafe { e.as_mut() } {
        e.reset();
    }
}
/// # Safety
/// As above, or NULL.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_encoder_kernels(e: *const Encoder) -> c_int {
    // SAFETY: as the caller promises.
    unsafe { e.as_ref() }.map_or(EINVAL, |e| code(e.kernels()))
}
/// # Safety
/// As above; `pcm` has 320 samples, `out` room for 61 octets; or NULL.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_encode(e: *mut Encoder, mode: c_int, dtx: c_int, pcm: *const i16, out: *mut u8) -> c_int {
    // SAFETY: as the caller promises. Arrays of `i16` and `u8` have their alignment.
    let (e, pcm) = unsafe { (e.as_mut(), pcm.cast::<[i16; FRAME_SAMPLES]>().as_ref()) };
    let (Some(e), Some(pcm), false) = (e, pcm, out.is_null()) else { return EINVAL };
    let Some(mode) = u8::try_from(mode).ok().and_then(Mode::from_index) else { return EINVAL };
    // an array of its own: that of the caller need not be initialised
    let mut frame = [0; MAX_FRAME_BYTES];
    let n = e.encode(mode, dtx != 0, pcm, &mut frame);
    // SAFETY: n <= 61, and `frame` is a local.
    unsafe { core::ptr::copy_nonoverlapping(frame.as_ptr(), out, n) };
    n as c_int
}

#[no_mangle]
pub extern "C" fn fast_amrwb_decoder_new(set: c_int) -> *mut Decoder {
    boxed(kernels(set).and_then(Decoder::with_kernels))
}
/// # Safety
/// `d` is NULL or from `fast_amrwb_decoder_new`, and not used again.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_decoder_free(d: *mut Decoder) {
    if !d.is_null() {
        // SAFETY: made by `boxed`; the caller gives it up.
        drop(unsafe { Box::from_raw(d) });
    }
}
/// # Safety
/// `d` is NULL or from `fast_amrwb_decoder_new`, and nobody else uses it meanwhile.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_decoder_reset(d: *mut Decoder) {
    // SAFETY: as the caller promises.
    if let Some(d) = unsafe { d.as_mut() } {
        d.reset();
    }
}
/// # Safety
/// As above.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_decoder_set_resume(d: *mut Decoder, on: c_int) {
    // SAFETY: as the caller promises.
    if let Some(d) = unsafe { d.as_mut() } {
        d.set_resume(on != 0);
    }
}
/// # Safety
/// As above.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_decoder_kernels(d: *const Decoder) -> c_int {
    // SAFETY: as the caller promises.
    unsafe { d.as_ref() }.map_or(EINVAL, |d| code(d.kernels()))
}
/// # Safety
/// As above; `frame` has `len` octets, `pcm` room for 320 samples; or NULL.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_decode(d: *mut Decoder, frame: *const u8, len: usize, pcm: *mut i16) -> c_int {
    // SAFETY: as the caller promises.
    let Some(d) = (unsafe { d.as_mut() }) else { return EINVAL };
    if frame.is_null() || pcm.is_null() {
        return EINVAL;
    }
    // no more than a frame can have: `len` may be that of a whole packet
    // SAFETY: as the caller promises.
    let frame = unsafe { core::slice::from_raw_parts(frame, len.min(MAX_FRAME_BYTES)) };
    let mut out = [0; FRAME_SAMPLES];
    match d.decode(frame, &mut out) {
        Ok(kind) => {
            // SAFETY: 320 samples, and `out` is a local.
            unsafe { core::ptr::copy_nonoverlapping(out.as_ptr(), pcm, FRAME_SAMPLES) };
            kind as c_int
        }
        Err(FrameError::Empty | FrameError::Truncated) => ETRUNCATED,
    }
}
/// # Safety
/// As above.
#[no_mangle]
pub unsafe extern "C" fn fast_amrwb_decode_lost(d: *mut Decoder, in_dtx: c_int, pcm: *mut i16) -> c_int {
    // SAFETY: as the caller promises.
    let Some(d) = (unsafe { d.as_mut() }) else { return EINVAL };
    if pcm.is_null() {
        return EINVAL;
    }
    let mut out = [0; FRAME_SAMPLES];
    let kind = d.decode_lost(in_dtx != 0, &mut out);
    // SAFETY: 320 samples, and `out` is a local.
    unsafe { core::ptr::copy_nonoverlapping(out.as_ptr(), pcm, FRAME_SAMPLES) };
    kind as c_int
}
