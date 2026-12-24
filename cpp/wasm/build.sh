#!/bin/sh
# Phase 31: build the scenario kernel for the browser. Needs clang and wasm-ld (LLVM 15 or newer); no Emscripten,
# no WASI: the module imports nothing.
#   cpp/wasm/build.sh            -> python_reference/qre/web/static/engine/qre.wasm
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT="${1:-$ROOT/python_reference/qre/web/static/engine/qre.wasm}"
mkdir -p "$(dirname "$OUT")"
CXX="${CXX_WASM:-clang++}"
"$CXX" --target=wasm32 -std=c++20 -O3 -msimd128 -ffreestanding -fno-exceptions -fno-rtti -nostdlib \
  -fno-math-errno -Wall -Wextra -Werror -I"$ROOT/cpp/include" \
  -Wl,--no-entry -Wl,--strip-all -Wl,--initial-memory=9437184 -Wl,--max-memory=9437184 \
  -o "$OUT" "$HERE/qre_wasm.cpp"
echo "built $OUT ($(wc -c < "$OUT") bytes)"
