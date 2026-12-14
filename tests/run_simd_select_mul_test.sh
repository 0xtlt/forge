#!/bin/sh
# Byte multiplies, compare-select min/max, bitwise selects and zero tests of
# whole vectors against LLVM (each also checked against a scalar model).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-simd-select-mul.XXXXXX")
trap 'rm -rf "$OUT"' EXIT HUP INT TERM
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$RUSTC" +$TOOLCHAIN --edition=2021 -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/simd_select_mul_test.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "SIMD byte multiply, min/max selects, bsl and zero tests O$opt: LLVM and Forge match"
done
