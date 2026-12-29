#!/bin/sh
# Builds the ngmap encoder (the game's own map codec) for the browser:
#
#     scripts/build_ngmap_wasm.sh <path to a clone of github.com/ngspades/server> [out dir]
#
# Writes ngmap.js and ngmap.wasm (default: site/assets/), which the site's worker
# loads to turn the generated VXL into a .ngmap. The sources are the server
# repository's common/ngmap and common/zstd (MIT), compiled unchanged with
# Emscripten (emcc) and its zlib port. Both files are committed, so building the
# site needs no Emscripten; run this only to follow a newer codec.
set -eu
SERVER=${1:?usage: build_ngmap_wasm.sh <server repository> [out dir]}
OUT=${2:-$(dirname "$0")/../site/assets}
C="$SERVER/common/ngmap"
[ -f "$C/ngmap.cpp" ] || { echo "no common/ngmap in $SERVER" >&2; exit 1; }
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -r "$TMP"' EXIT
emcc -O3 -w -I"$SERVER/common" -I"$C" -sUSE_ZLIB=1 -c "$SERVER/common/zstd/zstd.c" -o "$TMP/zstd.o"
for f in ngmap vxl jpge; do
    em++ -O3 -std=c++17 -w -I"$SERVER/common" -I"$C" -sUSE_ZLIB=1 -c "$C/$f.cpp" -o "$TMP/$f.o"
done
em++ -O3 "$TMP"/*.o -sUSE_ZLIB=1 -o "$OUT/ngmap.js" \
    -sMODULARIZE=1 -sEXPORT_NAME=NgmapModule -sENVIRONMENT=worker,web \
    -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4gb -sINITIAL_MEMORY=64mb \
    -sEXPORTED_FUNCTIONS=_ngmap_encode,_ngmap_strerror,_malloc,_free \
    -sEXPORTED_RUNTIME_METHODS=HEAPU8,UTF8ToString,getValue,setValue
echo "$OUT/ngmap.js $(wc -c <"$OUT/ngmap.wasm") bytes of wasm"
