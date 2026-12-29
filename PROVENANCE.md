# Where the code comes from

fast-amrwb is a derived work of two C libraries, both under the Apache License 2.0. `LICENSE` has its text and
`NOTICE` the notices of both. **All files were changed**: ported to Rust, corrected and optimised.

| Part | Upstream | sha256 of the tarball | Copyright |
|---|---|---|---|
| Decoder, `src/dec` | [opencore-amr 0.1.6](https://downloads.sourceforge.net/project/opencore-amr/opencore-amr/opencore-amr-0.1.6.tar.gz) | `483eb4061088e2b34b358e47540b5d495a96cd468e361050fae615b1809dc4a1` | (C) 1998-2009 PacketVideo; portions derived from 3GPP TS 26.173, (C) 2007 3GPP Organizational Partners |
| Encoder, `src/enc` | [vo-amrwbenc 0.1.3](https://downloads.sourceforge.net/project/opencore-amr/vo-amrwbenc/vo-amrwbenc-0.1.3.tar.gz) | `5652b391e0f0e296417b841b02987d3fd33e6c0af342c69542cbb016a71d9d4e` | (C) 2003-2010 VisualOn |
| The changes | this repository | | Copyright (c) 2026 Li Pi |

"The C" in the comments of the source is that code. The constants in `src/tables.rs` are those of the two libraries;
the comments there name their files.

## What was changed

The structure is new: Rust without allocation, and SIMD kernels (NEON, I8MM, SVE, AVX2) next to scalar ones that give
the same result. The output was changed only where the libraries leave the reference, 3GPP TS 26.173:

- **Saturation.** The libraries replaced many saturating operators by C arithmetic that wraps on loud input.
- **Encoder.**
  - Clipping of the pitch gain at 6.60 and 8.85 kbit/s as in the current specification.
  - Three errors in `Syn_filt_32` that broke the gain of the high band at 23.85 kbit/s.
  - Scaling in the pulse search (`c4t64fx.c`).
  - E1: the correlations of a loud frame, and with them the choice of a filter, wrapped.
  - E2: the level of loud noise wrapped, so the comfort noise after it was far too quiet.
- **Decoder.**
  - The gain histories were not shifted, so that a lost frame took a gain of 0: concealed frames were nearly muted,
    by about 42 dB at the second lost frame, where the reference is at about -5 dB.
  - F1: an early SID_FIRST frame close to full scale.
  - F2: the gain control of a full-scale subframe.
  - F3: a SID_UPDATE that comes after more than 50 frames was muted.
  - F4: NO_DATA during speech counted as a pause.
  - F5: comfort noise with a peaky spectrum was up to 24 dB off its level.
  - F6: the fade to silence stopped too early.

`tests/fixes.rs` has a test for each of E1 to F6. It makes its input itself, and the expected digests are those of the
reference's output. The 3GPP sequences cover the rest.

## 3GPP

Nothing was copied from the reference C code of 3GPP TS 26.173, and it is not in this repository. It served to compare
with; `lab/ref3gpp` has a script that builds your own download of it for that. The test sequences of
[TS 26.174](https://www.3gpp.org/ftp/Specs/archive/26_series/26.174/26174-j00.zip) (sha256
`bb2eb62db39263bdf047b41d4a3693ad3785b559c29e116043a2cb4f082d908d`) are not here either: `scripts/fetch_vectors.sh`
downloads and checks them.
