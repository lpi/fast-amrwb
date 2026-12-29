#!/usr/bin/env bash
# bench.sh [build|run]: this codec against opencore-amr 0.1.6 and vo-amrwbenc 0.1.3, as Debian builds them and at -O3
# (docs/BENCHMARKS.md). Linux on arm64 or x86-64; needs a C compiler, make, curl, unzip and Rust. Without an
# argument both; `run` alone works on a machine that has no compiler, with a copy of DIR.
#   DIR      where everything goes (target/bench)
#   PIN      how to run on one core, such as "taskset -c 3"; choose one that nothing else uses
#   ROUNDS   15        FRAMES, PACED_FRAMES   of the input: all; 300 with one every 20 ms
# Every build is a set of shared libraries. Debian's and this codec's are there twice, as a copy of the files: how
# much equal builds differ is the noise.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${DIR:-target/bench}; ROUNDS=${ROUNDS:-15}; what=${1:-all}
if [ "$what" != run ]; then
  scripts/baselines.sh "$DIR/baselines"
  scripts/fetch_vectors.sh "$DIR/vectors"
  cargo build --release --locked --manifest-path lab/Cargo.toml --target-dir "$DIR/target" --bin bench
  cp "$DIR/target/release/bench" "$DIR/bench"
  cargo rustc --release --locked --lib --features ffi --crate-type cdylib --target-dir "$DIR/target"
  for d in fast fast-copy; do mkdir -p "$DIR/$d"; cp "$DIR/target/release/libfast_amrwb.so" "$DIR/$d/"; done
  rm -rf "$DIR/baselines/debian-copy"; cp -RL "$DIR/baselines/debian" "$DIR/baselines/debian-copy"
  { rustc --version; echo "this codec: cargo's release profile, no target-cpu or other flags"; echo; cat "$DIR/baselines/versions.txt"; } > "$DIR/builds.txt"
fi
[ "$what" != build ] || exit 0
libs() { echo "$1=$DIR/baselines/$2/libopencore-amrwb.so,$DIR/baselines/$2/libvo-amrwbenc.so"; }
# they run in this order, round and round: no build comes right after its copy and finds its code in the caches
all=("fast=$DIR/fast/libfast_amrwb.so" "$(libs debian debian)" "fast-copy=$DIR/fast-copy/libfast_amrwb.so" "$(libs O3 o3)" "$(libs debian-copy debian-copy)")
{
  date -u +%Y-%m-%d; uname -srm; lscpu | grep -E '^(Model name|CPU\(s\)|L1d|L2|L3)' || true; cat "$DIR/builds.txt"
} > "$DIR/machine.txt"
for b in "${all[0]}" "${all[1]}"; do ${PIN:-} "$DIR/bench" sequences "$DIR/vectors" "$b"; done | tee "$DIR/sequences.txt" | cut -c1-200
${PIN:-} "$DIR/bench" speed "$DIR/vectors" "${all[@]}" rounds="$ROUNDS" ${FRAMES:+frames=$FRAMES} | tee "$DIR/back-to-back.md"
# from 2,000 frames on: speech
${PIN:-} "$DIR/bench" speed "$DIR/vectors" "${all[@]}" rounds="$ROUNDS" skip=2000 frames="${PACED_FRAMES:-300}" paced | tee "$DIR/paced.md"
