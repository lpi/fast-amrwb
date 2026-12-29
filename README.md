# fast-amrwb

AMR-WB (ITU-T G.722.2, 3GPP TS 26.171 ff.) speech encoder and decoder in Rust, with a C interface.

- All nine modes from 6.60 to 23.85 kbit/s, DTX with comfort noise, concealment of lost and damaged frames.
- Bit-exact with the 3GPP reference on all 221 test sequences of TS 26.174, encoder and decoder.
- SIMD kernels for arm64 (NEON, I8MM, SVE) and x86-64 (AVX2), chosen at run time, and scalar code for every other CPU.
  All give the same output.
- No memory allocation, no dependencies; `no_std` without the default feature `std`.

<!-- speed-summary -->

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

<!-- speed-tables -->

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
