#!/usr/bin/env bash
# baselines.sh DIR: the C libraries that this codec is measured against, unmodified, as shared libraries:
#   DIR/debian   opencore-amr 0.1.6 and vo-amrwbenc 0.1.3 as Debian builds its packages 0.1.6-1 and 0.1.3-2: the
#                packages' configure options, and the flags that Debian 13's dpkg-buildflags gives for them
#   DIR/o3       the same with -O3 and nothing else
# Neither package has a patch. On arm64 and x86-64 the libraries have no assembly and no SIMD code to switch on:
# what they have is for 32-bit ARM. DIR/versions.txt has the compiler and the flags. CC, CXX: another compiler.
set -euo pipefail
out=${1:?usage: baselines.sh DIR}; mkdir -p "$out"; out=$(cd "$out" && pwd)
CC=${CC:-gcc}; CXX=${CXX:-g++}
site=https://downloads.sourceforge.net/project/opencore-amr
sum() { (sha256sum "$1" 2> /dev/null || shasum -a 256 "$1") | cut -d' ' -f1; }
fetch() { # URL SHA256
  local f=$out/${1##*/}
  [ -e "$f" ] || curl -fsSL --retry 3 -o "$f" "$1"
  [ "$(sum "$f")" = "$2" ] || { echo "sha256 mismatch: $f" >&2; exit 1; }
}
fetch $site/opencore-amr/opencore-amr-0.1.6.tar.gz 483eb4061088e2b34b358e47540b5d495a96cd468e361050fae615b1809dc4a1
fetch $site/vo-amrwbenc/vo-amrwbenc-0.1.3.tar.gz 5652b391e0f0e296417b841b02987d3fd33e6c0af342c69542cbb016a71d9d4e

# DEB_HOST_ARCH=arm64|amd64 dpkg-buildflags, dpkg 1.22.22
case $(uname -m) in
  aarch64 | arm64) branch=-mbranch-protection=standard ;;
  x86_64) branch=-fcf-protection ;;
  *) echo "no flags for $(uname -m) here" >&2; exit 2 ;;
esac
hard="-fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security $branch"
cpp="-Wdate-time -D_FORTIFY_SOURCE=2"
{ $CC --version | head -1; echo; } > "$out/versions.txt"
build() { # NAME LIBRARY CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CONFIGURE-OPTIONS...
  local name=$1 lib=$2 c=$3 cxx=$4 pp=$5 ld=$6 src=$out/src/$1-$2; shift 6
  printf '%s, %s\n  CFLAGS="%s"\n  CXXFLAGS="%s"\n  CPPFLAGS="%s"\n  LDFLAGS="%s"\n  configure %s\n\n' "$name" "$lib" "$c" "$cxx" "$pp" "$ld" "$*" >> "$out/versions.txt"
  rm -rf "$src"; mkdir -p "$src"
  tar -xzf "$out/$lib.tar.gz" -C "$src" --strip-components 1
  (cd "$src" && ./configure --prefix="$out/$name" --libdir="$out/$name" CC="$CC" CXX="$CXX" CFLAGS="$c" CXXFLAGS="$cxx" CPPFLAGS="$pp" LDFLAGS="$ld" "$@" &&
    make -j"${JOBS:-2}" && make install) > "$out/$name-$lib.log" 2>&1 || { tail -20 "$out/$name-$lib.log" >&2; exit 1; }
}
rm -rf "$out/debian" "$out/o3"
build debian opencore-amr-0.1.6 "-g -O2 -Werror=implicit-function-declaration $hard" "-g -O2 $hard" "$cpp" "-Wl,-z,relro -Wl,-z,now" --disable-silent-rules
build debian vo-amrwbenc-0.1.3 "-g -O2 -Werror=implicit-function-declaration $hard" "-g -O2 $hard" "$cpp" "-Wl,-z,relro"
build o3 opencore-amr-0.1.6 -O3 -O3 "" ""
build o3 vo-amrwbenc-0.1.3 -O3 -O3 "" ""
rm -rf "$out/src"
cat "$out/versions.txt"
