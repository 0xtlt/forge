#!/bin/sh
# Differential execution test for x86-64 SIMD Phase 1A native encodings
# (BMI1/BMI2, SSSE3/SSE4.1 binary/unary/immediate ops, and SSE3 lddqu)
# against LLVM at O0-O3. Passes --native because CPUID masks still hide
# these features under Forge until Phase 1B unmasks them.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-simd-phase1a}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_simd_phase1a.rs" -o "$OUT/llvm-$opt"
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_simd_phase1a.rs" -o "$OUT/forge-$opt"
    "$OUT/llvm-$opt" --native > "$OUT/llvm-$opt.txt"
    "$OUT/forge-$opt" --native > "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86 SIMD Phase 1A $TARGET O$opt: $(cat "$OUT/forge-$opt.txt")"
done
