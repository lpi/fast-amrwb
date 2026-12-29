# fast-amrwb

AMR-WB (ITU-T G.722.2, 3GPP TS 26.171 ff.) speech encoder and decoder in Rust, with a C interface.

- All nine modes from 6.60 to 23.85 kbit/s, DTX with comfort noise, concealment of lost and damaged frames.
- Bit-exact with the 3GPP reference on all 221 test sequences of TS 26.174, encoder and decoder.
- SIMD kernels for arm64 (NEON, I8MM, SVE) and x86-64 (AVX2), chosen at run time, and scalar code for every other CPU.
  All give the same output.
- No memory allocation, no dependencies; `no_std` without the default feature `std`.
- Faster than the C it comes from. Against opencore-amr (decoder) and vo-amrwbenc (encoder) as Debian builds them:

| | Encoder | Decoder |
|---|---:|---:|
| AWS Graviton 4, frames back to back | 8.9 times | 10.0 times |
| AWS Graviton 4, one frame every 20 ms | 6.5 times | 7.1 times |
| Intel Sapphire Rapids, frames back to back | 9.4 times | 10.2 times |
| Intel Sapphire Rapids, one frame every 20 ms | 2.9 times | 2.7 times |

## Origin

This is a port of two C libraries, corrected and optimised: the decoder is that of
[opencore-amr](https://sourceforge.net/projects/opencore-amr/) 0.1.6 (PacketVideo), the encoder that of vo-amrwbenc 0.1.3
(VisualOn). Both are under the Apache License 2.0, and so is this.

Neither library is bit-exact with the 3GPP reference. Of the 221 sequences of TS 26.174, the encoder of vo-amrwbenc 0.1.3
fails 90, and the decoder of opencore-amr 0.1.6 fails 32. Debian's packages (0.1.3-2 and 0.1.6-1) give the same counts;
`scripts/bench.sh` counts them again. Where they leave the reference, this codec does not:

| | Correction |
|---|---|
| Both | Saturating arithmetic where the libraries wrap on loud input |
| Encoder | Clipping of the pitch gain at 6.60 and 8.85 kbit/s |
| | The gain of the high band at 23.85 kbit/s (three errors in its synthesis filter) |
| | Scaling in the pulse search |
| | Correlations and the filter choice of loud frames (E1) |
| | The level of loud noise, and with it of the comfort noise (E2) |
| Decoder | Lost frames are concealed; opencore-amr nearly mutes them |
| | SID_FIRST near full scale (F1); gain control of a full-scale subframe (F2) |
| | SID_UPDATE after more than 50 frames (F3); NO_DATA during speech (F4) |
| | The level of comfort noise with a peaky spectrum (F5); the fade to silence (F6) |

[PROVENANCE.md](PROVENANCE.md) has the details and the checksums of the tarballs. `tests/fixes.rs` has a test for each of
E1 to F6.

## Use from Rust

```toml
[dependencies]
fast-amrwb = { git = "https://github.com/lpi/fast-amrwb" }
```

```rust
use fast_amrwb::{Decoder, Encoder, Mode, FRAME_SAMPLES, MAX_FRAME_BYTES};

let mut encoder = Encoder::new();
let mut decoder = Decoder::new();

let pcm = [0i16; FRAME_SAMPLES]; // 20 ms, 16 kHz mono
let mut frame = [0u8; MAX_FRAME_BYTES];
let dtx = true; // comfort noise in pauses
let len = encoder.encode(Mode::Kbps23_85, dtx, &pcm, &mut frame);

let mut out = [0i16; FRAME_SAMPLES];
decoder.decode(&frame[..len], &mut out)?; // speech, SID, NO_DATA; damaged if its quality bit is off
decoder.decode_lost(false, &mut out); // a frame that did not arrive
```

A frame is in the octet-aligned storage format of RFC 4867: a header octet, then the speech bits. To encode and decode a
WAV file (16 kHz, mono, 16 bits), and to keep the encoded frames as an `.awb` file:

```sh
cargo run --release --example wav -- in.wav out.wav 8 dtx out.awb
```

## Use from C

```sh
cargo rustc --release --lib --features ffi --crate-type staticlib,cdylib
cc -Iinclude program.c target/release/libfast_amrwb.a -lpthread -ldl -lm
```

[include/fast_amrwb.h](include/fast_amrwb.h) describes the functions; `tests/c/smoke.c` uses all of them.

```c
fast_amrwb_encoder *enc = fast_amrwb_encoder_new(FAST_AMRWB_KERNELS_BEST);
fast_amrwb_decoder *dec = fast_amrwb_decoder_new(FAST_AMRWB_KERNELS_BEST);
int len = fast_amrwb_encode(enc, 8, 1, pcm, frame);
int kind = fast_amrwb_decode(dec, frame, len, out);
```

## CPUs

| Kernels | Needs | Such as |
|---|---|---|
| `neon+i8mm+sve` | arm64 with I8MM and SVE | Graviton3 and 4 |
| `neon+sve` | arm64 with SVE | A64FX |
| `neon+i8mm` | arm64 with I8MM | Apple M2 and later |
| `neon` | any arm64 | Graviton2, Apple M1 |
| `avx2` | x86-64 with AVX2 | |
| `scalar` | any | |

`Encoder::new` and `Decoder::new` take the best that the CPU has. To force another one:

```rust
use fast_amrwb::{Encoder, KernelSet};

let encoder = Encoder::with_kernels(KernelSet::Scalar); // None if the CPU cannot run them
```

In C it is the argument of `fast_amrwb_encoder_new` and `fast_amrwb_decoder_new`, in the example the name from the table.
Without the feature `std` there is no detection: NEON where the target always has it, else scalar.

## Speed

Mean µs for a frame of 20 ms, one core, frames back to back. The C libraries are unmodified: once as Debian builds its
packages (0.1.3-2 and 0.1.6-1: `-O2` and hardening), once with `-O3`. They have no SIMD code for arm64 or x86-64 (only
assembly for 32-bit ARM), so there was none to switch on, and nothing was switched off.

**AWS Graviton 4 (Arm Neoverse-V2, arm64)**

| kbit/s | Encoder: fast-amrwb | vo-amrwbenc, Debian | vo-amrwbenc, -O3 | Decoder: fast-amrwb | opencore-amr, Debian | opencore-amr, -O3 |
|---|---:|---:|---:|---:|---:|---:|
| 6.60 | 10.3 | 91.8 | 76.2 | 3.1 | 30.7 | 27.3 |
| 8.85 | 12.3 | 108.6 | 84.6 | 2.9 | 28.8 | 25.4 |
| 12.65 | 14.0 | 123.0 | 94.9 | 2.7 | 26.3 | 23.3 |
| 14.25 | 14.8 | 133.3 | 100.4 | 2.7 | 26.4 | 23.5 |
| 15.85 | 14.7 | 133.7 | 102.0 | 2.7 | 26.6 | 23.7 |
| 18.25 | 15.4 | 138.6 | 105.7 | 2.7 | 27.0 | 24.0 |
| 19.85 | 15.8 | 144.2 | 107.8 | 2.7 | 27.1 | 24.1 |
| 23.05 | 16.4 | 142.7 | 107.7 | 2.7 | 27.6 | 24.7 |
| 23.85 | 16.1 | 136.5 | 107.3 | 2.9 | 30.0 | 25.9 |
| times fast-amrwb | 1 | 8.9 | 6.9 | 1 | 10.0 | 8.9 |

**Intel Xeon Platinum 8488C (Sapphire Rapids, x86-64, AWS c7i.2xlarge)**

| kbit/s | Encoder: fast-amrwb | vo-amrwbenc, Debian | vo-amrwbenc, -O3 | Decoder: fast-amrwb | opencore-amr, Debian | opencore-amr, -O3 |
|---|---:|---:|---:|---:|---:|---:|
| 6.60 | 10.6 | 103.4 | 85.5 | 3.5 | 33.4 | 31.6 |
| 8.85 | 12.7 | 117.2 | 96.2 | 3.2 | 31.4 | 30.2 |
| 12.65 | 14.1 | 133.6 | 108.0 | 3.0 | 29.3 | 28.3 |
| 14.25 | 15.0 | 142.2 | 113.9 | 3.0 | 29.5 | 28.6 |
| 15.85 | 15.2 | 144.7 | 116.5 | 3.0 | 30.2 | 29.4 |
| 18.25 | 15.7 | 149.4 | 120.3 | 3.0 | 31.2 | 30.2 |
| 19.85 | 16.3 | 152.6 | 121.3 | 3.1 | 31.5 | 30.6 |
| 23.05 | 16.8 | 152.3 | 121.8 | 3.0 | 32.6 | 31.9 |
| 23.85 | 16.9 | 150.3 | 124.7 | 3.2 | 35.9 | 35.2 |
| times fast-amrwb | 1 | 9.4 | 7.6 | 1 | 10.2 | 9.8 |

The last line is the geometric mean over the modes. With one frame every 20 ms, as in a call, the core sleeps in between
and each frame starts with colder caches. That costs a short run more than a long one, so the factors are smaller, on the
Xeon by far: see the table at the top.

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has every row, one frame every 20 ms, the noise, the CPUs, compilers and flags.
AMD CPUs were not measured.

## Tests

```sh
cargo test --release --all-features     # API, corrections, every kernel set against scalar
scripts/fetch_vectors.sh vectors        # the 3GPP sequences, 63 MB; not part of this repository
AMRWB_VECTORS=vectors cargo test --release --test conformance -- --nocapture
scripts/c_smoke.sh                      # the C interface
QUICK=1 scripts/gate_cpu.sh             # Linux: CPUs without I8MM, SVE or AVX2, under qemu
cargo +nightly fuzz run dec             # or enc: any input, SIMD against scalar, AddressSanitizer
scripts/bench.sh                        # Linux: against the C libraries
```

`lab/` has more: a comparison of the kernels function by function on random input, Kani proofs of table indices and of
the arithmetic operators, and a harness for the 3GPP reference code. That code is not in the repository; a script builds
your own download of it.

## Licence

Apache License 2.0, see [LICENSE](LICENSE). [NOTICE](NOTICE) has the copyright notices of PacketVideo, VisualOn and
3GPP, which stay in force, and that of the changes: Copyright (c) 2026 Li Pi.
