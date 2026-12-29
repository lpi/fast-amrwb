//! AMR-WB (ITU-T G.722.2, 3GPP TS 26.171 ff.) speech codec.
//!
//! 16 kHz mono PCM in frames of 20 ms, nine modes from 6.60 to 23.85 kbit/s,
//! with discontinuous transmission (DTX) and the concealment of lost and damaged
//! frames. The output is that of the fixed-point reference of 3GPP TS 26.173, bit for
//! bit, on all 221 test sequences of TS 26.174.
//!
//! ```
//! use fast_amrwb::{Decoder, Encoder, Mode, FRAME_SAMPLES, MAX_FRAME_BYTES};
//!
//! let mut encoder = Encoder::new();
//! let mut decoder = Decoder::new();
//! let pcm = [0i16; FRAME_SAMPLES]; // 20 ms at 16 kHz
//! let mut frame = [0u8; MAX_FRAME_BYTES];
//! let len = encoder.encode(Mode::Kbps12_65, false, &pcm, &mut frame);
//! let mut out = [0i16; FRAME_SAMPLES];
//! decoder.decode(&frame[..len], &mut out)?;
//! // a frame that did not arrive
//! decoder.decode_lost(false, &mut out);
//! # Ok::<(), fast_amrwb::FrameError>(())
//! ```
//!
//! [`Encoder`] and [`Decoder`] are plain values: nothing is allocated, neither when
//! they are made nor per frame. Which kernels they run (scalar, NEON, NEON with I8MM and
//! SVE, AVX2) is chosen at run time when they are made; see [`KernelSet`].
//!
//! # Origin
//!
//! A port of C code: the decoder of opencore-amr 0.1.6 (PacketVideo) and the encoder
//! of vo-amrwbenc 0.1.3 (VisualOn), both under the Apache License 2.0. That is "the C"
//! in the comments of the source. Where the C leaves the 3GPP reference, this does not:
//! PROVENANCE.md has the list, tests/fixes.rs the tests.
//!
//! `unsafe` is used for SIMD and, with the feature `ffi`, for the C interface; every
//! SIMD kernel has a scalar twin.
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(missing_docs)]
// matters of style that the code does its own way
#![allow(clippy::needless_range_loop, clippy::precedence, clippy::too_many_arguments, clippy::items_after_test_module)]
// macros with arguments that may be empty
#![allow(clippy::no_effect)]
// `asm!` without an instruction, to hide an address from the compiler: nothing is read there
#![allow(clippy::pointers_in_nomem_asm_block)]

mod api;
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_iir;
// The codec itself. Public for the comparisons function by function (lab/) and
// for the tests, not an API: anything in these three may change at any time.
#[doc(hidden)]
#[allow(missing_docs, rustdoc::broken_intra_doc_links)] // x[i] in formulas
pub mod dec;
#[doc(hidden)]
#[allow(missing_docs, rustdoc::broken_intra_doc_links)] // x[i] in formulas
pub mod enc;
#[cfg(feature = "ffi")]
#[allow(missing_docs)]
mod ffi;
#[cfg(target_arch = "aarch64")]
mod neon;
#[doc(hidden)]
#[allow(missing_docs)]
pub mod simd;
#[cfg(target_arch = "aarch64")]
mod sve;
#[rustfmt::skip]
mod tables;

pub use api::{Decoder, Encoder, FrameError, FrameKind, KernelSet, Mode, FRAME_SAMPLES, MAX_FRAME_BYTES, SAMPLE_RATE};
