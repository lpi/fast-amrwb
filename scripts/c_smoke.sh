#!/usr/bin/env bash
# The C interface: builds the static and the shared library, and tests/c/smoke.c against each; with C++ too.
set -euo pipefail
cd "$(dirname "$0")/.."
T=${CARGO_TARGET_DIR:-target}; mkdir -p "$T"; T=$(cd "$T" && pwd); L=$T/release
CARGO_TARGET_DIR=$T cargo rustc --quiet --locked --release --lib --features ffi --crate-type staticlib,cdylib
CC=${CC:-cc}
w="-std=c99 -Wall -Wextra -Werror -pedantic -Iinclude"
# shellcheck disable=SC2046,SC2086
$CC $w -o "$T/smoke_static" tests/c/smoke.c "$L/libfast_amrwb.a" $([ "$(uname)" = Darwin ] || echo "-lpthread -ldl -lm")
# shellcheck disable=SC2086
$CC $w -o "$T/smoke_shared" tests/c/smoke.c -L"$L" -lfast_amrwb -Wl,-rpath,"$L"
"$T/smoke_static"
if [ "$(uname)" = Darwin ]; then DYLD_LIBRARY_PATH=$L "$T/smoke_shared"; else LD_LIBRARY_PATH=$L "$T/smoke_shared"; fi
${CXX:-c++} -Wall -Wextra -Werror -Iinclude -fsyntax-only -x c++ include/fast_amrwb.h 2>&1 | { grep -v 'pragma once' || true; }
echo "C interface ok"
