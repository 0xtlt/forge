#!/bin/sh
# Differential execution test for x86-64 SIMD Phase 2D (AVX Float + FMA3 +
# cvt + vtest + round + dp + vmaskmov) against LLVM at O0-O3.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-avx-float-fma}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
if [ "$(uname -m)" = "arm64" ]; then
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_avx_float_fma.rs" -o "$OUT/llvm-$opt"
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_avx_float_fma.rs" -o "$OUT/forge-$opt"
    if [ "${RUN:-1}" = "1" ]; then
        "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
        "$OUT/forge-$opt" > "$OUT/forge-$opt.txt"
        cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
        if [ "$opt" = "2" ]; then
            FORGE_NO_V256=1 "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
                "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_avx_float_fma.rs" -o "$OUT/forge-nov256-$opt"
            "$OUT/forge-nov256-$opt" > "$OUT/forge-nov256-$opt.txt"
            cmp "$OUT/llvm-$opt.txt" "$OUT/forge-nov256-$opt.txt"
        fi
        echo "x86 AVX Float + FMA $TARGET O$opt: $(cat "$OUT/forge-$opt.txt")"
    else
        echo "x86 AVX Float + FMA $TARGET O$opt: compiled OK"
    fi
done
