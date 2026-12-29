#!/usr/bin/env bash
# fetch_vectors.sh DIR: the 3GPP TS 26.174 test sequences for AMR-WB (63 MB) into DIR, checked. They belong to
# 3GPP and are not part of this repository. Then: AMRWB_VECTORS=DIR cargo test --release --test conformance
set -euo pipefail
dir=${1:?usage: fetch_vectors.sh DIR}
url=https://www.3gpp.org/ftp/Specs/archive/26_series/26.174/26174-j00.zip
sha=bb2eb62db39263bdf047b41d4a3693ad3785b559c29e116043a2cb4f082d908d
[ -e "$dir/.complete" ] && { echo "sequences already in $dir"; exit 0; }
mkdir -p "$dir"
[ -z "$(ls -A "$dir")" ] || { echo "$dir is not empty" >&2; exit 2; }
sum() { (sha256sum "$1" 2> /dev/null || shasum -a 256 "$1") | cut -d' ' -f1; }
curl -fsSL --retry 3 -o "$dir/v.zip" "$url"
[ "$(sum "$dir/v.zip")" = "$sha" ] || { echo "sha256 mismatch: $(sum "$dir/v.zip")" >&2; exit 1; }
unzip -q "$dir/v.zip" -d "$dir"
# the archive holds one zip per group of sequences
find "$dir" -mindepth 1 -name '*.zip' ! -path "$dir/v.zip" -print0 | while IFS= read -r -d '' z; do unzip -qo "$z" -d "${z%.zip}"; done
rm "$dir/v.zip"
touch "$dir/.complete"
echo "sequences in $dir"
