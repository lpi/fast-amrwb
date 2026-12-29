#!/usr/bin/env bash
# prove.sh REF_C_CODE_DIR [ARGS...]: all proofs. The table indices
# (src/dec/proofs.rs) and the operators against the 3GPP reference
# (lab/src/proofs.rs), whose sources are not in the repository: ref3gpp/build.sh
# says where to get them. ARGS go to cargo kani.
set -euo pipefail
L=$(cd "$(dirname "$0")/.." && pwd); REF=$(cd "$1" && pwd); shift
(cd "$L/.." && cargo kani --lib --output-format terse "$@")
export CPATH=$REF
(cd "$L" && cargo kani --lib --output-format terse -Z c-ffi --c-lib "$L/kani/ops.c" "$@")
