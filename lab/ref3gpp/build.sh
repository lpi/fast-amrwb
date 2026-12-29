#!/usr/bin/env bash
# build.sh OUT REF_C_CODE_DIR: OUT/libg3.a, the 3GPP TS 26.173 reference as a library (shim.c).
# REF_C_CODE_DIR = c-code/ of the ANSI-C source in
# https://www.3gpp.org/ftp/Specs/archive/26_series/26.173/26173-j00.zip (sha256
# 738251c4fba4aee33f7af856752d3081a3f54b20d1b977c2e04096ce0bb9ce4c); not in the repository.
# Then: REF3GPP_LIB=OUT cargo run --release --features ref3gpp --bin ref3gpp -- ...
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$1; REF=$2; CC=${CC:-cc}
rm -rf "$OUT/src" "$OUT/o"; mkdir -p "$OUT/src" "$OUT/o"
cp "$REF"/*.c "$REF"/*.h "$REF"/*.tab "$OUT/src/"; rm "$OUT"/src/{coder,decoder}.c; cp "$HERE/shim.c" "$OUT/src/g3_shim.c"
F="-O2 -g -w -DWMOPS=0 -D__MSDOS__"
cd "$OUT/src"
for f in *.c; do $CC $F -c "$f" -o "../o/$f.o" & done; wait
nm -g --defined-only ../o/*.o | awk 'NF==3 && $2 ~ /^[TDBRSC]$/ {print $3}' | sed 's/^_//' | grep -v -e '^g3s_' -e '^_' | sort -u | awk '{print "#define " $1 " g3_" $1}' > ../rename.h
echo '#define abort g3s_abort_hook' >> ../rename.h
for f in *.c; do $CC $F -include ../rename.h -c "$f" -o "../o/$f.o" & done; wait
rm -f ../libg3.a; ar rcs ../libg3.a ../o/*.o
echo "$OUT/libg3.a"
