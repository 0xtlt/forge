#!/bin/sh
# Binary16 SIMD conversions: LLVM differential tests, exhaustive half inputs.
# RUN_F16C=1 additionally executes the native conversion intrinsics (the CPU
# or translation environment must implement F16C).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/f16}
TARGET=${TARGET:-x86_64-apple-darwin}
OPTS=${OPTS:-0 1 2 3}
mkdir -p "$OUT"
for opt in $OPTS; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/simd_f16_x86.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
        if [ "${RUN_F16C:-0}" = 1 ]; then
            "$OUT/$backend-$opt" native > "$OUT/$backend-$opt.native.txt"
        fi
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    if [ "${RUN_F16C:-0}" = 1 ]; then cmp "$OUT/llvm-$opt.native.txt" "$OUT/forge-$opt.native.txt"; fi
    echo "half SIMD $TARGET O$opt: LLVM and Forge match"
done
