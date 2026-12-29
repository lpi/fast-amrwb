# Benchmarks

This codec against the C libraries it was ported from, measured on 2026-12-29 with `scripts/bench.sh`.

## What is compared

| Build | Encoder | Decoder |
|---|---|---|
| fast | this codec, cargo's release profile, best kernels of the CPU | same |
| debian | vo-amrwbenc 0.1.3 as in Debian's package 0.1.3-2 | opencore-amr 0.1.6 as in Debian's package 0.1.6-1 |
| O3 | the same source with `-O3` and no other flag | the same source with `-O3` and no other flag |
| fast-copy, debian-copy | copies of the files of fast and debian: the noise | |

- The C libraries come from their release tarballs, whose sha256 the script checks, without any change; Debian's packages
  have no patches either. "debian" uses the packages' configure options and the default flags of Debian 13's
  `dpkg-buildflags`, with the compiler of the machine (below). Debian's own binaries, built with a newer GCC, are not
  faster: in a separate run on both machines (4,000 frames, 9 rounds) the packaged decoder took the same time and the
  packaged encoder took more cycles, 8 % on the Xeon and 10 % on the Graviton 4.
- **SIMD in the C libraries.** Both have assembly for 32-bit ARM only: vo-amrwbenc for ARMv5E and ARMv7 NEON
  (`--enable-armv5e`, `--enable-armv7neon`), opencore-amr for the basic operators on ARMv5 (`--enable-gcc-armv5`), and
  none of it is SIMD for arm64 or x86-64. So there is nothing to switch on here: on these two they are plain C, with
  what the compiler vectorises, and nothing was switched off.
- All builds are shared libraries, called through their own C interface. The input of all is the same.
- The output is not the same in all: the C libraries fail some of the 3GPP sequences (90 of 221 for the encoder, 32 for
  the decoder), this codec none.

## How

- Input: the 24 files T00 to T23 of the 3GPP sequences, 16 kHz, one after the other. DTX is
  off. The decoders get the frames of this encoder, which are those of the reference.
- One pinned core that was kept free of other work; the other cores were not always idle. One instance per build.
- Back to back: the builds take turns, all frames each, and another one starts every round. One frame every 20 ms: every
  build codes one frame and decodes one in each period of 20 ms, at a time of its own, and the core sleeps in between.
  300 frames from the middle of the input (T05).
- One round of warm-up, then 15. A frame's cost is its median over the rounds. Mean, p50 and p99 are over the frames.
- Cycles are core cycles in user mode from the CPU's own counter. The clock of these machines is not fixed.
- **One frame every 20 ms is what a call looks like.** The caches are colder then, and a short run suffers more from that
  than a long one, so the factors are smaller. On the Xeon an idle core also goes into a deep sleep (C6) that empties its
  own caches. With so little time per frame, where the code lies in memory shows as well: that is why copies of the same
  library differ more here than back to back.
- AMD CPUs were not measured.

To repeat it on Linux: `PIN="taskset -c 3" scripts/bench.sh`. The workflow "Benchmark", started by hand, runs the same on
hosted arm64 and x86-64 machines; these share their CPUs, so take its numbers as rough.

## AWS Graviton 4 (Arm Neoverse-V2, arm64)

Kernels `neon+i8mm+sve`.

### Back to back

10773 frames, 15 rounds, back to back, kernels neon+i8mm+sve. Measuring nothing: 32 ns, 243 cycles (taken off).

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

(Mean µs per frame; the last line is the geometric mean of the nine ratios.) Equal builds differ by at most 0.4 % (fast and fast-copy) and 0.1 % (debian and debian-copy) in any row.

<details><summary>Every row: AWS Graviton 4, back to back</summary>

Encoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 10.29 | 10.14 | 13.40 | 28823 | 1.000 | 1.000 |
| 6.60 | debian | 91.81 | 91.52 | 99.67 | 257058 | 8.922 | 8.919 |
| 6.60 | O3 | 76.21 | 75.95 | 84.30 | 213394 | 7.406 | 7.404 |
| 6.60 | fast-copy | 10.27 | 10.12 | 13.36 | 28768 | 0.998 | 0.998 |
| 6.60 | debian-copy | 91.82 | 91.53 | 99.65 | 257078 | 8.923 | 8.919 |
| 8.85 | fast | 12.28 | 12.12 | 14.95 | 34402 | 1.000 | 1.000 |
| 8.85 | debian | 108.60 | 108.50 | 116.88 | 304072 | 8.844 | 8.839 |
| 8.85 | O3 | 84.58 | 84.46 | 92.94 | 236809 | 6.888 | 6.884 |
| 8.85 | fast-copy | 12.30 | 12.13 | 14.97 | 34454 | 1.002 | 1.002 |
| 8.85 | debian-copy | 108.61 | 108.50 | 116.89 | 304092 | 8.844 | 8.839 |
| 12.65 | fast | 13.97 | 13.80 | 17.34 | 39113 | 1.000 | 1.000 |
| 12.65 | debian | 123.00 | 122.86 | 131.44 | 344375 | 8.805 | 8.805 |
| 12.65 | O3 | 94.87 | 94.73 | 103.39 | 265632 | 6.791 | 6.791 |
| 12.65 | fast-copy | 13.98 | 13.81 | 17.35 | 39146 | 1.001 | 1.001 |
| 12.65 | debian-copy | 123.00 | 122.86 | 131.46 | 344381 | 8.805 | 8.805 |
| 14.25 | fast | 14.84 | 14.64 | 19.40 | 41568 | 1.000 | 1.000 |
| 14.25 | debian | 133.27 | 133.16 | 141.77 | 373130 | 8.980 | 8.976 |
| 14.25 | O3 | 100.36 | 100.25 | 108.94 | 281013 | 6.763 | 6.760 |
| 14.25 | fast-copy | 14.83 | 14.63 | 19.44 | 41541 | 0.999 | 0.999 |
| 14.25 | debian-copy | 133.26 | 133.15 | 141.73 | 373127 | 8.980 | 8.976 |
| 15.85 | fast | 14.73 | 14.56 | 17.70 | 41248 | 1.000 | 1.000 |
| 15.85 | debian | 133.70 | 133.58 | 142.14 | 374349 | 9.077 | 9.076 |
| 15.85 | O3 | 101.99 | 101.85 | 110.56 | 285558 | 6.924 | 6.923 |
| 15.85 | fast-copy | 14.73 | 14.56 | 17.69 | 41257 | 1.000 | 1.000 |
| 15.85 | debian-copy | 133.69 | 133.56 | 142.07 | 374324 | 9.076 | 9.075 |
| 18.25 | fast | 15.38 | 15.19 | 18.79 | 43069 | 1.000 | 1.000 |
| 18.25 | debian | 138.57 | 138.46 | 147.06 | 387982 | 9.010 | 9.008 |
| 18.25 | O3 | 105.68 | 105.54 | 114.27 | 295887 | 6.871 | 6.870 |
| 18.25 | fast-copy | 15.37 | 15.17 | 18.78 | 43030 | 0.999 | 0.999 |
| 18.25 | debian-copy | 138.58 | 138.47 | 147.07 | 388000 | 9.010 | 9.009 |
| 19.85 | fast | 15.82 | 15.61 | 19.81 | 44304 | 1.000 | 1.000 |
| 19.85 | debian | 144.21 | 144.11 | 152.58 | 403773 | 9.116 | 9.114 |
| 19.85 | O3 | 107.79 | 107.70 | 116.32 | 301795 | 6.814 | 6.812 |
| 19.85 | fast-copy | 15.83 | 15.62 | 19.82 | 44333 | 1.001 | 1.001 |
| 19.85 | debian-copy | 144.20 | 144.09 | 152.58 | 403755 | 9.115 | 9.113 |
| 23.05 | fast | 16.36 | 16.12 | 20.54 | 45821 | 1.000 | 1.000 |
| 23.05 | debian | 142.67 | 142.55 | 151.14 | 399454 | 8.721 | 8.718 |
| 23.05 | O3 | 107.65 | 107.53 | 116.26 | 301415 | 6.580 | 6.578 |
| 23.05 | fast-copy | 16.35 | 16.11 | 20.53 | 45785 | 0.999 | 0.999 |
| 23.05 | debian-copy | 142.68 | 142.56 | 151.16 | 399488 | 8.721 | 8.718 |
| 23.85 | fast | 16.07 | 15.89 | 18.91 | 45003 | 1.000 | 1.000 |
| 23.85 | debian | 136.51 | 136.40 | 145.00 | 382233 | 8.495 | 8.494 |
| 23.85 | O3 | 107.29 | 107.20 | 115.85 | 300409 | 6.676 | 6.675 |
| 23.85 | fast-copy | 16.07 | 15.89 | 18.97 | 45013 | 1.000 | 1.000 |
| 23.85 | debian-copy | 136.52 | 136.41 | 145.01 | 382244 | 8.495 | 8.494 |
| geometric mean | debian | | | | | 8.883 | 8.881 |
| geometric mean | O3 | | | | | 6.854 | 6.852 |
| geometric mean | fast-copy | | | | | 1.000 | 1.000 |
| geometric mean | debian-copy | | | | | 8.884 | 8.881 |

Decoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 3.06 | 3.04 | 3.58 | 8579 | 1.000 | 1.000 |
| 6.60 | debian | 30.72 | 30.73 | 32.55 | 86021 | 10.039 | 10.027 |
| 6.60 | O3 | 27.31 | 27.32 | 28.78 | 76473 | 8.925 | 8.914 |
| 6.60 | fast-copy | 3.05 | 3.04 | 3.57 | 8555 | 0.997 | 0.997 |
| 6.60 | debian-copy | 30.71 | 30.71 | 32.55 | 86001 | 10.036 | 10.025 |
| 8.85 | fast | 2.88 | 2.84 | 3.54 | 8072 | 1.000 | 1.000 |
| 8.85 | debian | 28.82 | 28.78 | 31.59 | 80689 | 10.007 | 9.996 |
| 8.85 | O3 | 25.41 | 25.39 | 27.72 | 71162 | 8.823 | 8.816 |
| 8.85 | fast-copy | 2.89 | 2.85 | 3.55 | 8095 | 1.003 | 1.003 |
| 8.85 | debian-copy | 28.79 | 28.76 | 31.56 | 80627 | 9.997 | 9.988 |
| 12.65 | fast | 2.67 | 2.62 | 3.33 | 7471 | 1.000 | 1.000 |
| 12.65 | debian | 26.28 | 26.21 | 27.12 | 73581 | 9.843 | 9.849 |
| 12.65 | O3 | 23.28 | 23.28 | 23.78 | 65187 | 8.719 | 8.725 |
| 12.65 | fast-copy | 2.67 | 2.63 | 3.34 | 7491 | 1.000 | 1.003 |
| 12.65 | debian-copy | 26.26 | 26.20 | 27.10 | 73529 | 9.835 | 9.842 |
| 14.25 | fast | 2.68 | 2.63 | 3.35 | 7499 | 1.000 | 1.000 |
| 14.25 | debian | 26.43 | 26.37 | 27.28 | 74008 | 9.862 | 9.869 |
| 14.25 | O3 | 23.49 | 23.50 | 24.00 | 65785 | 8.765 | 8.773 |
| 14.25 | fast-copy | 2.68 | 2.64 | 3.36 | 7518 | 1.000 | 1.003 |
| 14.25 | debian-copy | 26.41 | 26.36 | 27.26 | 73966 | 9.854 | 9.863 |
| 15.85 | fast | 2.68 | 2.63 | 3.36 | 7510 | 1.000 | 1.000 |
| 15.85 | debian | 26.61 | 26.56 | 27.46 | 74520 | 9.929 | 9.923 |
| 15.85 | O3 | 23.69 | 23.70 | 24.18 | 66323 | 8.840 | 8.831 |
| 15.85 | fast-copy | 2.69 | 2.64 | 3.37 | 7528 | 1.004 | 1.002 |
| 15.85 | debian-copy | 26.60 | 26.54 | 27.44 | 74471 | 9.925 | 9.916 |
| 18.25 | fast | 2.69 | 2.65 | 3.39 | 7548 | 1.000 | 1.000 |
| 18.25 | debian | 26.99 | 26.93 | 27.81 | 75567 | 10.033 | 10.012 |
| 18.25 | O3 | 24.03 | 24.04 | 24.54 | 67301 | 8.933 | 8.916 |
| 18.25 | fast-copy | 2.70 | 2.65 | 3.38 | 7566 | 1.004 | 1.002 |
| 18.25 | debian-copy | 26.97 | 26.91 | 27.80 | 75519 | 10.026 | 10.005 |
| 19.85 | fast | 2.71 | 2.66 | 3.41 | 7600 | 1.000 | 1.000 |
| 19.85 | debian | 27.08 | 27.03 | 27.90 | 75825 | 9.993 | 9.977 |
| 19.85 | O3 | 24.15 | 24.16 | 24.68 | 67636 | 8.911 | 8.899 |
| 19.85 | fast-copy | 2.72 | 2.67 | 3.41 | 7621 | 1.004 | 1.003 |
| 19.85 | debian-copy | 27.06 | 27.02 | 27.88 | 75780 | 9.985 | 9.971 |
| 23.05 | fast | 2.72 | 2.66 | 3.42 | 7607 | 1.000 | 1.000 |
| 23.05 | debian | 27.58 | 27.54 | 28.41 | 77227 | 10.140 | 10.152 |
| 23.05 | O3 | 24.66 | 24.67 | 25.20 | 69057 | 9.066 | 9.078 |
| 23.05 | fast-copy | 2.72 | 2.67 | 3.42 | 7622 | 1.000 | 1.002 |
| 23.05 | debian-copy | 27.56 | 27.52 | 28.38 | 77171 | 10.132 | 10.145 |
| 23.85 | fast | 2.93 | 2.85 | 3.67 | 8202 | 1.000 | 1.000 |
| 23.85 | debian | 30.03 | 30.00 | 30.85 | 84093 | 10.249 | 10.253 |
| 23.85 | O3 | 25.95 | 25.96 | 26.47 | 72663 | 8.857 | 8.859 |
| 23.85 | fast-copy | 2.93 | 2.85 | 3.68 | 8216 | 1.000 | 1.002 |
| 23.85 | debian-copy | 30.01 | 29.98 | 30.83 | 84041 | 10.242 | 10.246 |
| geometric mean | debian | | | | | 10.010 | 10.006 |
| geometric mean | O3 | | | | | 8.870 | 8.867 |
| geometric mean | fast-copy | | | | | 1.001 | 1.002 |
| geometric mean | debian-copy | | | | | 10.003 | 9.999 |

</details>

### One frame every 20 ms

300 frames, 15 rounds, one frame every 20 ms, kernels neon+i8mm+sve. Measuring nothing: 32 ns, 243 cycles (taken off).

| kbit/s | Encoder: fast-amrwb | vo-amrwbenc, Debian | vo-amrwbenc, -O3 | Decoder: fast-amrwb | opencore-amr, Debian | opencore-amr, -O3 |
|---|---:|---:|---:|---:|---:|---:|
| 6.60 | 14.0 | 93.3 | 78.3 | 4.3 | 32.3 | 28.8 |
| 8.85 | 18.1 | 111.3 | 87.7 | 4.2 | 30.1 | 26.9 |
| 12.65 | 19.2 | 125.9 | 98.1 | 3.9 | 27.5 | 24.8 |
| 14.25 | 21.5 | 136.7 | 104.4 | 4.0 | 27.7 | 25.4 |
| 15.85 | 21.1 | 137.0 | 105.9 | 4.0 | 27.9 | 25.5 |
| 18.25 | 20.9 | 142.3 | 109.3 | 4.0 | 28.5 | 25.9 |
| 19.85 | 21.8 | 148.7 | 111.6 | 4.1 | 28.7 | 26.2 |
| 23.05 | 22.8 | 146.6 | 111.7 | 4.2 | 29.1 | 26.6 |
| 23.85 | 22.6 | 140.9 | 111.3 | 4.3 | 31.7 | 28.3 |
| times fast-amrwb | 1 | 6.5 | 5.1 | 1 | 7.1 | 6.5 |

(Mean µs per frame; the last line is the geometric mean of the nine ratios.) Equal builds differ by at most 12.5 % (fast and fast-copy) and 4.8 % (debian and debian-copy) in any row.

<details><summary>Every row: AWS Graviton 4, one frame every 20 ms</summary>

Encoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 13.97 | 13.74 | 20.70 | 39259 | 1.000 | 1.000 |
| 6.60 | debian | 93.31 | 92.61 | 100.99 | 261433 | 6.679 | 6.659 |
| 6.60 | O3 | 78.27 | 77.62 | 86.24 | 219309 | 5.603 | 5.586 |
| 6.60 | fast-copy | 13.76 | 13.51 | 20.70 | 38672 | 0.985 | 0.985 |
| 6.60 | debian-copy | 93.41 | 92.74 | 100.99 | 261707 | 6.686 | 6.666 |
| 8.85 | fast | 18.08 | 18.00 | 22.16 | 50804 | 1.000 | 1.000 |
| 8.85 | debian | 111.30 | 111.00 | 119.17 | 311806 | 6.156 | 6.137 |
| 8.85 | O3 | 87.74 | 87.29 | 96.00 | 245834 | 4.853 | 4.839 |
| 8.85 | fast-copy | 17.37 | 17.21 | 21.61 | 48801 | 0.961 | 0.961 |
| 8.85 | debian-copy | 111.05 | 110.78 | 118.94 | 311116 | 6.142 | 6.124 |
| 12.65 | fast | 19.22 | 19.04 | 25.98 | 53963 | 1.000 | 1.000 |
| 12.65 | debian | 125.87 | 125.32 | 134.33 | 352607 | 6.549 | 6.534 |
| 12.65 | O3 | 98.09 | 97.47 | 107.01 | 274827 | 5.104 | 5.093 |
| 12.65 | fast-copy | 18.81 | 18.58 | 25.32 | 52819 | 0.979 | 0.979 |
| 12.65 | debian-copy | 125.60 | 125.05 | 133.96 | 351845 | 6.535 | 6.520 |
| 14.25 | fast | 21.46 | 21.21 | 27.76 | 60250 | 1.000 | 1.000 |
| 14.25 | debian | 136.67 | 136.19 | 145.24 | 382849 | 6.369 | 6.354 |
| 14.25 | O3 | 104.41 | 103.81 | 113.49 | 292514 | 4.865 | 4.855 |
| 14.25 | fast-copy | 21.11 | 20.91 | 27.83 | 59255 | 0.984 | 0.983 |
| 14.25 | debian-copy | 136.16 | 135.68 | 144.80 | 381415 | 6.345 | 6.331 |
| 15.85 | fast | 21.09 | 20.95 | 26.18 | 59213 | 1.000 | 1.000 |
| 15.85 | debian | 136.96 | 136.39 | 145.28 | 383647 | 6.494 | 6.479 |
| 15.85 | O3 | 105.93 | 105.30 | 114.86 | 296765 | 5.023 | 5.012 |
| 15.85 | fast-copy | 20.58 | 20.42 | 24.76 | 57773 | 0.976 | 0.976 |
| 15.85 | debian-copy | 136.55 | 135.94 | 145.03 | 382496 | 6.475 | 6.460 |
| 18.25 | fast | 20.95 | 20.78 | 25.45 | 58833 | 1.000 | 1.000 |
| 18.25 | debian | 142.35 | 141.81 | 150.74 | 398753 | 6.795 | 6.778 |
| 18.25 | O3 | 109.26 | 108.68 | 117.89 | 306087 | 5.215 | 5.203 |
| 18.25 | fast-copy | 20.27 | 20.10 | 24.70 | 56928 | 0.968 | 0.968 |
| 18.25 | debian-copy | 141.12 | 140.65 | 149.49 | 395297 | 6.736 | 6.719 |
| 19.85 | fast | 21.83 | 21.61 | 27.78 | 61285 | 1.000 | 1.000 |
| 19.85 | debian | 148.74 | 148.22 | 157.33 | 416653 | 6.814 | 6.799 |
| 19.85 | O3 | 111.56 | 110.93 | 120.96 | 312536 | 5.110 | 5.100 |
| 19.85 | fast-copy | 21.08 | 20.85 | 26.71 | 59176 | 0.966 | 0.966 |
| 19.85 | debian-copy | 147.05 | 146.62 | 155.57 | 411915 | 6.736 | 6.721 |
| 23.05 | fast | 22.78 | 22.50 | 29.04 | 63940 | 1.000 | 1.000 |
| 23.05 | debian | 146.62 | 146.11 | 155.42 | 410714 | 6.436 | 6.423 |
| 23.05 | O3 | 111.71 | 111.14 | 120.49 | 312951 | 4.904 | 4.894 |
| 23.05 | fast-copy | 21.43 | 21.15 | 27.23 | 60164 | 0.941 | 0.941 |
| 23.05 | debian-copy | 145.52 | 145.11 | 154.21 | 407612 | 6.388 | 6.375 |
| 23.85 | fast | 22.62 | 22.48 | 28.05 | 63494 | 1.000 | 1.000 |
| 23.85 | debian | 140.92 | 140.45 | 149.24 | 394747 | 6.230 | 6.217 |
| 23.85 | O3 | 111.29 | 110.76 | 120.17 | 311778 | 4.920 | 4.910 |
| 23.85 | fast-copy | 21.90 | 21.79 | 26.64 | 61468 | 0.968 | 0.968 |
| 23.85 | debian-copy | 139.68 | 139.16 | 148.43 | 391282 | 6.175 | 6.163 |
| geometric mean | debian | | | | | 6.499 | 6.483 |
| geometric mean | O3 | | | | | 5.062 | 5.050 |
| geometric mean | fast-copy | | | | | 0.969 | 0.969 |
| geometric mean | debian-copy | | | | | 6.465 | 6.450 |

Decoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 4.29 | 4.28 | 4.58 | 12173 | 1.000 | 1.000 |
| 6.60 | debian | 32.34 | 32.28 | 34.10 | 90688 | 7.538 | 7.450 |
| 6.60 | O3 | 28.75 | 28.71 | 30.28 | 80636 | 6.702 | 6.624 |
| 6.60 | fast-copy | 4.41 | 4.40 | 4.79 | 12491 | 1.028 | 1.026 |
| 6.60 | debian-copy | 32.70 | 32.67 | 34.48 | 91702 | 7.622 | 7.533 |
| 8.85 | fast | 4.16 | 4.14 | 4.58 | 11783 | 1.000 | 1.000 |
| 8.85 | debian | 30.07 | 29.84 | 33.37 | 84333 | 7.228 | 7.157 |
| 8.85 | O3 | 26.89 | 26.59 | 29.74 | 75439 | 6.464 | 6.402 |
| 8.85 | fast-copy | 4.68 | 4.65 | 5.11 | 13246 | 1.125 | 1.124 |
| 8.85 | debian-copy | 31.02 | 30.69 | 34.29 | 86992 | 7.457 | 7.383 |
| 12.65 | fast | 3.90 | 3.89 | 4.29 | 11058 | 1.000 | 1.000 |
| 12.65 | debian | 27.46 | 27.43 | 28.27 | 77028 | 7.041 | 6.966 |
| 12.65 | O3 | 24.80 | 24.81 | 25.27 | 69587 | 6.359 | 6.293 |
| 12.65 | fast-copy | 4.27 | 4.26 | 4.60 | 12091 | 1.095 | 1.093 |
| 12.65 | debian-copy | 28.41 | 28.41 | 29.27 | 79688 | 7.285 | 7.206 |
| 14.25 | fast | 4.05 | 4.02 | 4.75 | 11479 | 1.000 | 1.000 |
| 14.25 | debian | 27.72 | 27.71 | 28.53 | 77772 | 6.844 | 6.775 |
| 14.25 | O3 | 25.38 | 25.39 | 25.86 | 71196 | 6.267 | 6.202 |
| 14.25 | fast-copy | 4.53 | 4.52 | 5.14 | 12838 | 1.119 | 1.118 |
| 14.25 | debian-copy | 29.04 | 29.00 | 29.93 | 81466 | 7.170 | 7.097 |
| 15.85 | fast | 4.01 | 3.99 | 4.48 | 11377 | 1.000 | 1.000 |
| 15.85 | debian | 27.86 | 27.84 | 28.64 | 78154 | 6.948 | 6.869 |
| 15.85 | O3 | 25.50 | 25.52 | 26.00 | 71542 | 6.359 | 6.288 |
| 15.85 | fast-copy | 4.50 | 4.48 | 4.99 | 12762 | 1.122 | 1.122 |
| 15.85 | debian-copy | 29.04 | 29.05 | 29.81 | 81475 | 7.242 | 7.161 |
| 18.25 | fast | 3.98 | 3.96 | 4.42 | 11281 | 1.000 | 1.000 |
| 18.25 | debian | 28.52 | 28.50 | 29.26 | 80010 | 7.166 | 7.092 |
| 18.25 | O3 | 25.91 | 25.90 | 26.34 | 72687 | 6.510 | 6.443 |
| 18.25 | fast-copy | 4.21 | 4.20 | 4.67 | 11951 | 1.058 | 1.059 |
| 18.25 | debian-copy | 28.91 | 28.88 | 29.67 | 81095 | 7.264 | 7.189 |
| 19.85 | fast | 4.06 | 4.05 | 4.56 | 11515 | 1.000 | 1.000 |
| 19.85 | debian | 28.73 | 28.74 | 29.43 | 80602 | 7.076 | 7.000 |
| 19.85 | O3 | 26.19 | 26.20 | 26.61 | 73474 | 6.451 | 6.381 |
| 19.85 | fast-copy | 4.28 | 4.26 | 4.74 | 12131 | 1.054 | 1.053 |
| 19.85 | debian-copy | 29.09 | 29.06 | 29.88 | 81601 | 7.165 | 7.086 |
| 23.05 | fast | 4.15 | 4.13 | 4.62 | 11773 | 1.000 | 1.000 |
| 23.05 | debian | 29.12 | 29.11 | 29.85 | 81683 | 7.017 | 6.938 |
| 23.05 | O3 | 26.64 | 26.64 | 27.12 | 74727 | 6.419 | 6.347 |
| 23.05 | fast-copy | 4.19 | 4.17 | 4.65 | 11877 | 1.010 | 1.009 |
| 23.05 | debian-copy | 29.65 | 29.64 | 30.39 | 83159 | 7.145 | 7.064 |
| 23.85 | fast | 4.31 | 4.28 | 4.82 | 12225 | 1.000 | 1.000 |
| 23.85 | debian | 31.68 | 31.68 | 32.49 | 88865 | 7.350 | 7.269 |
| 23.85 | O3 | 28.32 | 28.33 | 28.93 | 79445 | 6.571 | 6.499 |
| 23.85 | fast-copy | 4.43 | 4.39 | 4.89 | 12561 | 1.028 | 1.027 |
| 23.85 | debian-copy | 31.89 | 31.90 | 32.66 | 89439 | 7.399 | 7.316 |
| geometric mean | debian | | | | | 7.132 | 7.055 |
| geometric mean | O3 | | | | | 6.455 | 6.386 |
| geometric mean | fast-copy | | | | | 1.070 | 1.069 |
| geometric mean | debian-copy | | | | | 7.304 | 7.225 |

</details>

<details><summary>Machine, compilers and flags</summary>

```
2026-12-29
Linux 7.0.0-1021-aws aarch64
CPU(s):                                  8
Model name:                              Neoverse-V2
L1d cache:                               512 KiB (8 instances)
L2 cache:                                16 MiB (8 instances)
L3 cache:                                36 MiB (1 instance)
rustc 1.88.0 (6b00bc388 2025-06-23)
this codec: cargo's release profile, no target-cpu or other flags

gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0

debian, opencore-amr-0.1.6
  CFLAGS="-g -O2 -Werror=implicit-function-declaration -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -mbranch-protection=standard"
  CXXFLAGS="-g -O2 -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -mbranch-protection=standard"
  CPPFLAGS="-Wdate-time -D_FORTIFY_SOURCE=2"
  LDFLAGS="-Wl,-z,relro -Wl,-z,now"
  configure --disable-silent-rules

debian, vo-amrwbenc-0.1.3
  CFLAGS="-g -O2 -Werror=implicit-function-declaration -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -mbranch-protection=standard"
  CXXFLAGS="-g -O2 -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -mbranch-protection=standard"
  CPPFLAGS="-Wdate-time -D_FORTIFY_SOURCE=2"
  LDFLAGS="-Wl,-z,relro"
  configure 

o3, opencore-amr-0.1.6
  CFLAGS="-O3"
  CXXFLAGS="-O3"
  CPPFLAGS=""
  LDFLAGS=""
  configure 

o3, vo-amrwbenc-0.1.3
  CFLAGS="-O3"
  CXXFLAGS="-O3"
  CPPFLAGS=""
  LDFLAGS=""
  configure
```

</details>

## Intel Xeon Platinum 8488C (Sapphire Rapids, x86-64, AWS c7i.2xlarge)

Kernels `avx2`.

### Back to back

10773 frames, 15 rounds, back to back, kernels avx2. Measuring nothing: 32 ns, 493 cycles (taken off).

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

(Mean µs per frame; the last line is the geometric mean of the nine ratios.) Equal builds differ by at most 1.0 % (fast and fast-copy) and 0.3 % (debian and debian-copy) in any row.

<details><summary>Every row: Intel Xeon Platinum 8488C, back to back</summary>

Encoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 10.55 | 10.28 | 15.54 | 37807 | 1.000 | 1.000 |
| 6.60 | debian | 103.38 | 103.40 | 113.46 | 370123 | 9.799 | 9.790 |
| 6.60 | O3 | 85.52 | 85.62 | 94.64 | 305693 | 8.106 | 8.086 |
| 6.60 | fast-copy | 10.58 | 10.31 | 15.46 | 37835 | 1.003 | 1.001 |
| 6.60 | debian-copy | 103.36 | 103.41 | 113.28 | 370024 | 9.797 | 9.787 |
| 8.85 | fast | 12.69 | 12.43 | 16.71 | 45267 | 1.000 | 1.000 |
| 8.85 | debian | 117.17 | 117.38 | 127.43 | 419769 | 9.233 | 9.273 |
| 8.85 | O3 | 96.18 | 96.49 | 105.94 | 343992 | 7.579 | 7.599 |
| 8.85 | fast-copy | 12.62 | 12.35 | 16.59 | 45307 | 0.994 | 1.001 |
| 8.85 | debian-copy | 117.32 | 117.58 | 127.52 | 419721 | 9.245 | 9.272 |
| 12.65 | fast | 14.12 | 13.82 | 20.18 | 50790 | 1.000 | 1.000 |
| 12.65 | debian | 133.57 | 133.78 | 144.19 | 478057 | 9.460 | 9.412 |
| 12.65 | O3 | 107.98 | 108.33 | 117.91 | 387034 | 7.647 | 7.620 |
| 12.65 | fast-copy | 14.21 | 13.92 | 20.21 | 50850 | 1.006 | 1.001 |
| 12.65 | debian-copy | 133.31 | 133.59 | 143.75 | 478012 | 9.441 | 9.412 |
| 14.25 | fast | 14.98 | 14.64 | 21.63 | 54010 | 1.000 | 1.000 |
| 14.25 | debian | 142.21 | 142.49 | 152.64 | 512846 | 9.493 | 9.495 |
| 14.25 | O3 | 113.90 | 114.34 | 123.58 | 410689 | 7.603 | 7.604 |
| 14.25 | fast-copy | 15.01 | 14.67 | 21.69 | 54063 | 1.002 | 1.001 |
| 14.25 | debian-copy | 142.17 | 142.44 | 152.59 | 512825 | 9.491 | 9.495 |
| 15.85 | fast | 15.15 | 14.84 | 21.61 | 54210 | 1.000 | 1.000 |
| 15.85 | debian | 144.68 | 144.95 | 155.53 | 517576 | 9.550 | 9.548 |
| 15.85 | O3 | 116.47 | 116.87 | 126.66 | 416221 | 7.688 | 7.678 |
| 15.85 | fast-copy | 15.15 | 14.84 | 21.60 | 54228 | 1.000 | 1.000 |
| 15.85 | debian-copy | 144.57 | 144.78 | 155.32 | 517585 | 9.543 | 9.548 |
| 18.25 | fast | 15.65 | 15.29 | 22.09 | 56123 | 1.000 | 1.000 |
| 18.25 | debian | 149.42 | 149.57 | 160.60 | 534665 | 9.548 | 9.527 |
| 18.25 | O3 | 120.32 | 120.63 | 130.61 | 429901 | 7.688 | 7.660 |
| 18.25 | fast-copy | 15.63 | 15.26 | 22.04 | 56138 | 0.999 | 1.000 |
| 18.25 | debian-copy | 149.35 | 149.65 | 160.03 | 534507 | 9.543 | 9.524 |
| 19.85 | fast | 16.28 | 15.86 | 23.30 | 58581 | 1.000 | 1.000 |
| 19.85 | debian | 152.60 | 152.86 | 163.06 | 548589 | 9.373 | 9.365 |
| 19.85 | O3 | 121.27 | 121.73 | 131.29 | 435885 | 7.449 | 7.441 |
| 19.85 | fast-copy | 16.27 | 15.85 | 23.35 | 58608 | 0.999 | 1.000 |
| 19.85 | debian-copy | 152.67 | 152.94 | 163.14 | 548574 | 9.378 | 9.364 |
| 23.05 | fast | 16.77 | 16.23 | 24.47 | 60152 | 1.000 | 1.000 |
| 23.05 | debian | 152.35 | 152.57 | 163.05 | 547130 | 9.085 | 9.096 |
| 23.05 | O3 | 121.76 | 122.12 | 131.88 | 437185 | 7.261 | 7.268 |
| 23.05 | fast-copy | 16.72 | 16.19 | 24.26 | 60092 | 0.997 | 0.999 |
| 23.05 | debian-copy | 152.33 | 152.56 | 163.02 | 547196 | 9.083 | 9.097 |
| 23.85 | fast | 16.85 | 16.43 | 23.41 | 60244 | 1.000 | 1.000 |
| 23.85 | debian | 150.29 | 150.58 | 161.57 | 535753 | 8.919 | 8.893 |
| 23.85 | O3 | 124.73 | 125.31 | 135.42 | 443970 | 7.402 | 7.370 |
| 23.85 | fast-copy | 16.87 | 16.48 | 23.36 | 60229 | 1.001 | 1.000 |
| 23.85 | debian-copy | 150.60 | 150.93 | 162.08 | 535732 | 8.938 | 8.893 |
| geometric mean | debian | | | | | 9.381 | 9.374 |
| geometric mean | O3 | | | | | 7.599 | 7.589 |
| geometric mean | fast-copy | | | | | 1.000 | 1.000 |
| geometric mean | debian-copy | | | | | 9.381 | 9.373 |

Decoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 3.55 | 3.46 | 5.69 | 12738 | 1.000 | 1.000 |
| 6.60 | debian | 33.35 | 33.39 | 35.77 | 119350 | 9.394 | 9.370 |
| 6.60 | O3 | 31.62 | 31.67 | 33.75 | 113378 | 8.907 | 8.901 |
| 6.60 | fast-copy | 3.54 | 3.45 | 5.67 | 12730 | 0.997 | 0.999 |
| 6.60 | debian-copy | 33.32 | 33.37 | 35.76 | 119218 | 9.386 | 9.359 |
| 8.85 | fast | 3.17 | 3.07 | 5.38 | 11368 | 1.000 | 1.000 |
| 8.85 | debian | 31.42 | 31.27 | 34.69 | 112506 | 9.912 | 9.897 |
| 8.85 | O3 | 30.21 | 30.05 | 33.30 | 108097 | 9.530 | 9.509 |
| 8.85 | fast-copy | 3.16 | 3.06 | 5.38 | 11322 | 0.997 | 0.996 |
| 8.85 | debian-copy | 31.37 | 31.21 | 34.63 | 112476 | 9.896 | 9.894 |
| 12.65 | fast | 3.02 | 2.91 | 5.32 | 10771 | 1.000 | 1.000 |
| 12.65 | debian | 29.33 | 29.36 | 30.82 | 104931 | 9.712 | 9.742 |
| 12.65 | O3 | 28.28 | 28.32 | 29.45 | 101433 | 9.364 | 9.417 |
| 12.65 | fast-copy | 3.00 | 2.89 | 5.29 | 10765 | 0.993 | 0.999 |
| 12.65 | debian-copy | 29.24 | 29.25 | 30.66 | 104939 | 9.682 | 9.743 |
| 14.25 | fast | 2.99 | 2.88 | 5.28 | 10819 | 1.000 | 1.000 |
| 14.25 | debian | 29.54 | 29.55 | 30.88 | 106524 | 9.880 | 9.846 |
| 14.25 | O3 | 28.57 | 28.63 | 29.62 | 103089 | 9.555 | 9.529 |
| 14.25 | fast-copy | 2.99 | 2.87 | 5.29 | 10781 | 1.000 | 0.996 |
| 14.25 | debian-copy | 29.60 | 29.62 | 31.00 | 106543 | 9.900 | 9.848 |
| 15.85 | fast | 3.01 | 2.89 | 5.30 | 10835 | 1.000 | 1.000 |
| 15.85 | debian | 30.17 | 30.20 | 31.56 | 108349 | 10.023 | 10.000 |
| 15.85 | O3 | 29.41 | 29.48 | 30.65 | 105150 | 9.771 | 9.705 |
| 15.85 | fast-copy | 3.00 | 2.88 | 5.33 | 10796 | 0.997 | 0.996 |
| 15.85 | debian-copy | 30.23 | 30.26 | 31.76 | 108356 | 10.043 | 10.001 |
| 18.25 | fast | 3.04 | 2.92 | 5.33 | 10903 | 1.000 | 1.000 |
| 18.25 | debian | 31.24 | 31.23 | 32.71 | 111754 | 10.276 | 10.250 |
| 18.25 | O3 | 30.23 | 30.26 | 31.46 | 108300 | 9.944 | 9.933 |
| 18.25 | fast-copy | 3.02 | 2.90 | 5.32 | 10861 | 0.993 | 0.996 |
| 18.25 | debian-copy | 31.31 | 31.32 | 32.81 | 111825 | 10.299 | 10.256 |
| 19.85 | fast | 3.06 | 2.94 | 5.41 | 10975 | 1.000 | 1.000 |
| 19.85 | debian | 31.51 | 31.53 | 32.94 | 113292 | 10.297 | 10.323 |
| 19.85 | O3 | 30.61 | 30.67 | 31.66 | 110229 | 10.003 | 10.044 |
| 19.85 | fast-copy | 3.03 | 2.91 | 5.32 | 10928 | 0.990 | 0.996 |
| 19.85 | debian-copy | 31.48 | 31.49 | 32.81 | 113301 | 10.288 | 10.324 |
| 23.05 | fast | 3.00 | 2.88 | 5.33 | 10802 | 1.000 | 1.000 |
| 23.05 | debian | 32.61 | 32.62 | 34.12 | 116887 | 10.870 | 10.821 |
| 23.05 | O3 | 31.85 | 31.90 | 33.04 | 114365 | 10.617 | 10.587 |
| 23.05 | fast-copy | 2.98 | 2.86 | 5.31 | 10746 | 0.993 | 0.995 |
| 23.05 | debian-copy | 32.57 | 32.58 | 34.03 | 116845 | 10.857 | 10.817 |
| 23.85 | fast | 3.19 | 3.08 | 5.52 | 11429 | 1.000 | 1.000 |
| 23.85 | debian | 35.88 | 35.90 | 37.42 | 128185 | 11.248 | 11.216 |
| 23.85 | O3 | 35.21 | 35.25 | 36.59 | 125577 | 11.038 | 10.988 |
| 23.85 | fast-copy | 3.17 | 3.06 | 5.54 | 11386 | 0.994 | 0.996 |
| 23.85 | debian-copy | 35.87 | 35.89 | 37.44 | 128212 | 11.245 | 11.218 |
| geometric mean | debian | | | | | 10.165 | 10.149 |
| geometric mean | O3 | | | | | 9.840 | 9.828 |
| geometric mean | fast-copy | | | | | 0.995 | 0.997 |
| geometric mean | debian-copy | | | | | 10.163 | 10.148 |

</details>

### One frame every 20 ms

300 frames, 15 rounds, one frame every 20 ms, kernels avx2. Measuring nothing: 32 ns, 492 cycles (taken off).

| kbit/s | Encoder: fast-amrwb | vo-amrwbenc, Debian | vo-amrwbenc, -O3 | Decoder: fast-amrwb | opencore-amr, Debian | opencore-amr, -O3 |
|---|---:|---:|---:|---:|---:|---:|
| 6.60 | 44.6 | 120.5 | 109.2 | 20.2 | 48.5 | 51.5 |
| 8.85 | 51.8 | 138.8 | 124.7 | 16.3 | 41.3 | 44.4 |
| 12.65 | 56.1 | 170.5 | 148.8 | 15.0 | 38.7 | 41.5 |
| 14.25 | 53.5 | 165.7 | 142.8 | 14.5 | 38.7 | 41.5 |
| 15.85 | 59.9 | 166.0 | 145.6 | 16.2 | 39.9 | 43.4 |
| 18.25 | 59.5 | 172.4 | 150.4 | 15.9 | 40.7 | 44.0 |
| 19.85 | 56.9 | 177.3 | 152.5 | 15.2 | 44.0 | 46.7 |
| 23.05 | 61.6 | 194.4 | 166.8 | 14.7 | 42.1 | 45.3 |
| 23.85 | 55.7 | 174.1 | 157.3 | 14.3 | 45.3 | 47.7 |
| times fast-amrwb | 1 | 2.9 | 2.6 | 1 | 2.7 | 2.9 |

(Mean µs per frame; the last line is the geometric mean of the nine ratios.) Equal builds differ by at most 4.9 % (fast and fast-copy) and 0.8 % (debian and debian-copy) in any row.

<details><summary>Every row: Intel Xeon Platinum 8488C, one frame every 20 ms</summary>

Encoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 44.64 | 44.83 | 51.02 | 159068 | 1.000 | 1.000 |
| 6.60 | debian | 120.55 | 120.33 | 129.86 | 432675 | 2.700 | 2.720 |
| 6.60 | O3 | 109.23 | 108.91 | 118.56 | 389479 | 2.447 | 2.449 |
| 6.60 | fast-copy | 46.69 | 46.88 | 52.66 | 166799 | 1.046 | 1.049 |
| 6.60 | debian-copy | 120.41 | 120.29 | 132.44 | 432626 | 2.697 | 2.720 |
| 8.85 | fast | 51.84 | 51.89 | 61.05 | 184693 | 1.000 | 1.000 |
| 8.85 | debian | 138.84 | 138.68 | 148.75 | 495791 | 2.678 | 2.684 |
| 8.85 | O3 | 124.67 | 124.44 | 133.18 | 443710 | 2.405 | 2.402 |
| 8.85 | fast-copy | 53.87 | 53.99 | 62.04 | 191396 | 1.039 | 1.036 |
| 8.85 | debian-copy | 138.74 | 138.64 | 149.58 | 496312 | 2.676 | 2.687 |
| 12.65 | fast | 56.11 | 56.05 | 66.38 | 183050 | 1.000 | 1.000 |
| 12.65 | debian | 170.52 | 170.51 | 179.95 | 554082 | 3.039 | 3.027 |
| 12.65 | O3 | 148.76 | 148.80 | 158.17 | 482583 | 2.651 | 2.636 |
| 12.65 | fast-copy | 58.35 | 58.42 | 68.81 | 189816 | 1.040 | 1.037 |
| 12.65 | debian-copy | 170.33 | 170.09 | 182.17 | 553477 | 3.036 | 3.024 |
| 14.25 | fast | 53.52 | 53.35 | 63.90 | 189790 | 1.000 | 1.000 |
| 14.25 | debian | 165.67 | 165.38 | 178.97 | 589551 | 3.095 | 3.106 |
| 14.25 | O3 | 142.85 | 142.78 | 152.30 | 507993 | 2.669 | 2.677 |
| 14.25 | fast-copy | 55.70 | 55.77 | 65.80 | 196952 | 1.041 | 1.038 |
| 14.25 | debian-copy | 164.39 | 164.07 | 178.34 | 589080 | 3.072 | 3.104 |
| 15.85 | fast | 59.85 | 59.95 | 66.19 | 214966 | 1.000 | 1.000 |
| 15.85 | debian | 165.99 | 165.92 | 176.38 | 599543 | 2.773 | 2.789 |
| 15.85 | O3 | 145.63 | 145.99 | 156.78 | 524743 | 2.433 | 2.441 |
| 15.85 | fast-copy | 61.74 | 61.91 | 68.10 | 221699 | 1.032 | 1.031 |
| 15.85 | debian-copy | 165.94 | 165.94 | 175.90 | 600200 | 2.773 | 2.792 |
| 18.25 | fast | 59.52 | 59.66 | 67.11 | 211438 | 1.000 | 1.000 |
| 18.25 | debian | 172.45 | 172.10 | 184.43 | 617814 | 2.897 | 2.922 |
| 18.25 | O3 | 150.36 | 150.09 | 159.79 | 536096 | 2.526 | 2.535 |
| 18.25 | fast-copy | 61.26 | 61.33 | 68.95 | 217070 | 1.029 | 1.027 |
| 18.25 | debian-copy | 172.01 | 171.89 | 182.46 | 619602 | 2.890 | 2.930 |
| 19.85 | fast | 56.87 | 56.82 | 66.71 | 201307 | 1.000 | 1.000 |
| 19.85 | debian | 177.32 | 177.47 | 188.37 | 629983 | 3.118 | 3.129 |
| 19.85 | O3 | 152.53 | 152.57 | 163.42 | 537838 | 2.682 | 2.672 |
| 19.85 | fast-copy | 58.79 | 58.56 | 68.50 | 207477 | 1.034 | 1.031 |
| 19.85 | debian-copy | 177.21 | 177.09 | 190.18 | 630501 | 3.116 | 3.132 |
| 23.05 | fast | 61.57 | 61.66 | 72.07 | 204365 | 1.000 | 1.000 |
| 23.05 | debian | 194.38 | 194.51 | 204.39 | 632135 | 3.157 | 3.093 |
| 23.05 | O3 | 166.85 | 167.21 | 177.14 | 541065 | 2.710 | 2.648 |
| 23.05 | fast-copy | 64.16 | 64.02 | 74.90 | 212605 | 1.042 | 1.040 |
| 23.05 | debian-copy | 194.29 | 194.19 | 206.33 | 631738 | 3.156 | 3.091 |
| 23.85 | fast | 55.68 | 55.41 | 64.85 | 198722 | 1.000 | 1.000 |
| 23.85 | debian | 174.09 | 173.93 | 188.26 | 621288 | 3.127 | 3.126 |
| 23.85 | O3 | 157.27 | 157.03 | 168.47 | 559419 | 2.825 | 2.815 |
| 23.85 | fast-copy | 58.27 | 57.90 | 66.94 | 207365 | 1.047 | 1.043 |
| 23.85 | debian-copy | 173.53 | 173.48 | 183.07 | 621861 | 3.117 | 3.129 |
| geometric mean | debian | | | | | 2.948 | 2.950 |
| geometric mean | O3 | | | | | 2.591 | 2.583 |
| geometric mean | fast-copy | | | | | 1.039 | 1.037 |
| geometric mean | debian-copy | | | | | 2.942 | 2.952 |

Decoder:

| kbit/s | build | mean µs | p50 µs | p99 µs | mean cycles | time / fast | cycles / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.60 | fast | 20.17 | 20.28 | 22.80 | 66851 | 1.000 | 1.000 |
| 6.60 | debian | 48.55 | 48.65 | 51.16 | 157653 | 2.407 | 2.358 |
| 6.60 | O3 | 51.50 | 51.56 | 54.56 | 166574 | 2.553 | 2.492 |
| 6.60 | fast-copy | 20.22 | 20.35 | 22.75 | 67021 | 1.002 | 1.003 |
| 6.60 | debian-copy | 48.54 | 48.70 | 51.26 | 157546 | 2.407 | 2.357 |
| 8.85 | fast | 16.27 | 16.35 | 17.77 | 58355 | 1.000 | 1.000 |
| 8.85 | debian | 41.31 | 41.20 | 45.33 | 147240 | 2.539 | 2.523 |
| 8.85 | O3 | 44.40 | 44.28 | 48.54 | 157561 | 2.729 | 2.700 |
| 8.85 | fast-copy | 16.35 | 16.42 | 18.19 | 58686 | 1.005 | 1.006 |
| 8.85 | debian-copy | 41.21 | 41.14 | 45.56 | 147270 | 2.533 | 2.524 |
| 12.65 | fast | 14.99 | 15.04 | 17.37 | 54300 | 1.000 | 1.000 |
| 12.65 | debian | 38.68 | 38.61 | 41.14 | 137762 | 2.580 | 2.537 |
| 12.65 | O3 | 41.52 | 41.54 | 44.24 | 146866 | 2.770 | 2.705 |
| 12.65 | fast-copy | 14.93 | 14.96 | 17.02 | 53975 | 0.996 | 0.994 |
| 12.65 | debian-copy | 38.65 | 38.66 | 41.27 | 137911 | 2.578 | 2.540 |
| 14.25 | fast | 14.50 | 14.53 | 16.75 | 53194 | 1.000 | 1.000 |
| 14.25 | debian | 38.67 | 38.62 | 40.94 | 139358 | 2.667 | 2.620 |
| 14.25 | O3 | 41.49 | 41.49 | 43.86 | 149498 | 2.861 | 2.810 |
| 14.25 | fast-copy | 14.60 | 14.62 | 16.51 | 53511 | 1.007 | 1.006 |
| 14.25 | debian-copy | 38.84 | 38.87 | 40.75 | 140104 | 2.679 | 2.634 |
| 15.85 | fast | 16.20 | 16.30 | 17.73 | 58632 | 1.000 | 1.000 |
| 15.85 | debian | 39.93 | 39.92 | 42.16 | 144400 | 2.465 | 2.463 |
| 15.85 | O3 | 43.40 | 43.44 | 45.78 | 155946 | 2.679 | 2.660 |
| 15.85 | fast-copy | 16.52 | 16.60 | 17.96 | 59723 | 1.020 | 1.019 |
| 15.85 | debian-copy | 39.91 | 39.95 | 41.89 | 144427 | 2.464 | 2.463 |
| 18.25 | fast | 15.88 | 15.93 | 17.50 | 58281 | 1.000 | 1.000 |
| 18.25 | debian | 40.67 | 40.70 | 42.49 | 147722 | 2.561 | 2.535 |
| 18.25 | O3 | 43.96 | 43.96 | 46.33 | 159120 | 2.768 | 2.730 |
| 18.25 | fast-copy | 16.19 | 16.24 | 18.10 | 59530 | 1.020 | 1.021 |
| 18.25 | debian-copy | 40.60 | 40.62 | 42.42 | 147795 | 2.557 | 2.536 |
| 19.85 | fast | 15.15 | 15.19 | 17.91 | 52299 | 1.000 | 1.000 |
| 19.85 | debian | 44.01 | 43.98 | 46.35 | 146926 | 2.905 | 2.809 |
| 19.85 | O3 | 46.73 | 46.72 | 49.58 | 155581 | 3.084 | 2.975 |
| 19.85 | fast-copy | 15.34 | 15.30 | 17.89 | 52929 | 1.013 | 1.012 |
| 19.85 | debian-copy | 43.90 | 43.83 | 46.94 | 146744 | 2.898 | 2.806 |
| 23.05 | fast | 14.72 | 14.72 | 17.20 | 53664 | 1.000 | 1.000 |
| 23.05 | debian | 42.08 | 42.08 | 45.13 | 151029 | 2.859 | 2.814 |
| 23.05 | O3 | 45.30 | 45.40 | 47.88 | 161336 | 3.077 | 3.006 |
| 23.05 | fast-copy | 15.05 | 15.08 | 17.30 | 54839 | 1.022 | 1.022 |
| 23.05 | debian-copy | 42.01 | 41.94 | 44.81 | 151530 | 2.854 | 2.824 |
| 23.85 | fast | 14.29 | 14.35 | 16.58 | 52435 | 1.000 | 1.000 |
| 23.85 | debian | 45.28 | 45.23 | 47.50 | 162951 | 3.169 | 3.108 |
| 23.85 | O3 | 47.73 | 47.77 | 49.84 | 171829 | 3.340 | 3.277 |
| 23.85 | fast-copy | 14.00 | 13.95 | 16.40 | 51415 | 0.980 | 0.981 |
| 23.85 | debian-copy | 45.22 | 45.17 | 47.50 | 162905 | 3.164 | 3.107 |
| geometric mean | debian | | | | | 2.674 | 2.632 |
| geometric mean | O3 | | | | | 2.865 | 2.809 |
| geometric mean | fast-copy | | | | | 1.007 | 1.007 |
| geometric mean | debian-copy | | | | | 2.672 | 2.635 |

</details>

<details><summary>Machine, compilers and flags</summary>

```
2026-12-29
Linux 7.0.0-1021-aws x86_64
CPU(s):                                  8
Model name:                              Intel(R) Xeon(R) Platinum 8488C
L1d cache:                               192 KiB (4 instances)
L2 cache:                                8 MiB (4 instances)
L3 cache:                                105 MiB (1 instance)
rustc 1.88.0 (6b00bc388 2025-06-23)
this codec: cargo's release profile, no target-cpu or other flags

gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0

debian, opencore-amr-0.1.6
  CFLAGS="-g -O2 -Werror=implicit-function-declaration -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -fcf-protection"
  CXXFLAGS="-g -O2 -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -fcf-protection"
  CPPFLAGS="-Wdate-time -D_FORTIFY_SOURCE=2"
  LDFLAGS="-Wl,-z,relro -Wl,-z,now"
  configure --disable-silent-rules

debian, vo-amrwbenc-0.1.3
  CFLAGS="-g -O2 -Werror=implicit-function-declaration -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -fcf-protection"
  CXXFLAGS="-g -O2 -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -fcf-protection"
  CPPFLAGS="-Wdate-time -D_FORTIFY_SOURCE=2"
  LDFLAGS="-Wl,-z,relro"
  configure 

o3, opencore-amr-0.1.6
  CFLAGS="-O3"
  CXXFLAGS="-O3"
  CPPFLAGS=""
  LDFLAGS=""
  configure 

o3, vo-amrwbenc-0.1.3
  CFLAGS="-O3"
  CXXFLAGS="-O3"
  CPPFLAGS=""
  LDFLAGS=""
  configure
```

</details>
