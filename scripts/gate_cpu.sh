#!/usr/bin/env bash
# The codec on CPUs that lack instructions this host has, under qemu. A kernel that runs an instruction that the
# CPU has not dies here and nowhere else if the host has them all. An encoder that died on every CPU without SVE
# once got through all other checks: the compiler had moved a `pure` asm! in front of the look at whether the CPU
# has SVE. First the source: such a block may hold no instruction (pure_asm.py). Then every kernel set against the
# scalar one: on sweeps so loud that the encoder's sums may saturate, on a fixed corpus and on random input; and
# the crate's tests. All that in builds that differ in what the compiler moves (lab/Cargo.toml).
#   scripts/gate_cpu.sh           all CPUs, all builds
#   QUICK=1 scripts/gate_cpu.sh   the CPUs with none of the optional instructions: the sweeps with all builds, and
#                                 the corpus with one; about ten minutes
# CPUS, PROFILES   qemu's names; release thin16 fat     JOBS   threads (4)     ROUNDS   of random input (3000)
# AMRWB_VECTORS    the 3GPP sequences (fetch_vectors.sh), for the crate's tests; skipped without them
# ARCH             aarch64 or x86_64 (the host's). For another one than the host's, cargo needs a linker for it.
# Needs Linux, qemu-user-static and `rustup target add ARCH-unknown-linux-musl`. (musl: static, and qemu 8.2 for
# x86-64 crashes when glibc opens /proc/self/maps, which it does in every Rust program.)
set -uo pipefail; ulimit -c 0
cd "$(dirname "$0")/.." || exit 2
ARCH=${ARCH:-$(uname -m)}
QEMU=${QEMU:-$(command -v "qemu-$ARCH-static" || command -v "qemu-$ARCH")} || { echo "no qemu-$ARCH-static here" >&2; exit 2; }
case $ARCH in
  # neither SVE nor I8MM (Graviton2); I8MM alone (Apple); SVE alone; ARMv8.0; both (Graviton3)
  aarch64) few="neoverse-n1 max,sve=off" all="$few a64fx cortex-a72 neoverse-v1" ;;
  # SSE4.2 and no AVX; AVX and no AVX2; AVX2
  x86_64) few="Nehalem SandyBridge" all="$few Haswell" ;;
  *) echo "no CPUs for $ARCH" >&2; exit 2 ;;
esac
Q=${QUICK:-0}; [ "$Q" = 1 ] && CPUS=${CPUS:-$few} || CPUS=${CPUS:-$all}
PROFILES=${PROFILES:-release thin16 fat}; JOBS=${JOBS:-4}; K=${ROUNDS:-3000}
TARGET=$ARCH-unknown-linux-musl; T=${CARGO_TARGET_DIR:-$PWD/target}/gate; L=$T/logs
unset CARGO_TARGET_DIR
rm -rf "$L"; mkdir -p "$L"; bad=0; n=0
python3 scripts/pure_asm.py || bad=1
for p in $PROFILES; do
  cargo build --quiet --locked --manifest-path lab/Cargo.toml --target "$TARGET" --target-dir "$T" --profile "$p" --bin cpugate --bin fuzz_kernels || exit 1
done
[ "$Q" = 1 ] || cargo build --quiet --locked --manifest-path lab/Cargo.toml --target "$TARGET" --target-dir "$T" --profile checked --bin fuzz_kernels || exit 1
step() { # NAME CPU COMMAND..: what it said last, and its status, as a signal says nothing
  local s=$1 c=$2 o="$L/$1-${2//[,=]/_}.txt" rc; shift 2; n=$((n + 1))
  "$@" > "$o" 2>&1; rc=$?
  if [ $rc = 0 ]; then
    echo "ok    $s as $c: $(grep -v '^$' "$o" | tail -1 | cut -c1-150)"
  else
    echo "FAIL  $s as $c: status $rc$([ $rc = 132 ] && echo ', illegal instruction'): $(grep -v '^$' "$o" | tail -1 | cut -c1-150)"; bad=1
  fi
}
for c in $CPUS; do
  for p in $PROFILES; do step "sweeps-$p" "$c" "$QEMU" -cpu "$c" "$T/$TARGET/$p/cpugate" sweeps fe24b5a28022a165; done
  for p in $PROFILES; do
    [ "$Q" = 1 ] && [ "$p" != release ] && continue
    step "corpus-$p" "$c" "$QEMU" -cpu "$c" "$T/$TARGET/$p/cpugate" corpus - 1 "$JOBS" 5770bcd66cba47e3
  done
  [ "$Q" = 1 ] && continue
  for p in release checked; do step "random-$p" "$c" "$QEMU" -cpu "$c" "$T/$TARGET/$p/fuzz_kernels" "${SEED:-1}" "$K"; done
  v=CARGO_TARGET_$(echo "$TARGET" | tr a-z- A-Z_)_RUNNER
  step tests "$c" env "$v=$QEMU -cpu $c" cargo test -q --locked --release --target "$TARGET" --target-dir "$T/tests" --lib --tests
done
[ "$Q" = 1 ] || [ -n "${AMRWB_VECTORS:-}" ] || echo "skip  the 3GPP sequences: AMRWB_VECTORS is not set"
[ $bad = 0 ] && echo "PASS: $n steps, CPUs $CPUS, builds $PROFILES" || echo "FAILED (logs in $L)"
exit $bad
