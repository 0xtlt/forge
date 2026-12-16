#!/bin/sh
# Bidirectional f128 ABI interop (LLVM <-> Forge) on AArch64 and x86-64 (including Rosetta 2).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/scalar-f128}
TARGET=${TARGET:-}
OPTS=${OPTS:-0 2 3}
mkdir -p "$OUT"

TARGET_ARG=""
[ -n "$TARGET" ] && TARGET_ARG="--target=$TARGET"

for opt in $OPTS; do
    "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2024 $TARGET_ARG -Copt-level="$opt" --crate-type=rlib \
        --crate-name=scalar_f128_interop_lib "$ROOT/tests/rust/scalar_f128_interop_lib.rs" -o "$OUT/libinterop_llvm_$opt.rlib"
    "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2024 $TARGET_ARG -Copt-level="$opt" --crate-type=rlib \
        --crate-name=scalar_f128_interop_lib "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/scalar_f128_interop_lib.rs" -o "$OUT/libinterop_forge_$opt.rlib"

    "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2024 $TARGET_ARG -Copt-level="$opt" \
        --extern scalar_f128_interop_lib="$OUT/libinterop_llvm_$opt.rlib" \
        "$ROOT/tests/rust/scalar_f128_interop_main.rs" -o "$OUT/interop-llvm-llvm-$opt"
    "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2024 $TARGET_ARG -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" --extern scalar_f128_interop_lib="$OUT/libinterop_llvm_$opt.rlib" \
        "$ROOT/tests/rust/scalar_f128_interop_main.rs" -o "$OUT/interop-forge-llvm-$opt"
    "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2024 $TARGET_ARG -Copt-level="$opt" \
        --extern scalar_f128_interop_lib="$OUT/libinterop_forge_$opt.rlib" \
        "$ROOT/tests/rust/scalar_f128_interop_main.rs" -o "$OUT/interop-llvm-forge-$opt"
    "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2024 $TARGET_ARG -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" --extern scalar_f128_interop_lib="$OUT/libinterop_forge_$opt.rlib" \
        "$ROOT/tests/rust/scalar_f128_interop_main.rs" -o "$OUT/interop-forge-forge-$opt"

    for kind in llvm-llvm forge-llvm llvm-forge forge-forge; do
        "$OUT/interop-$kind-$opt" > "$OUT/interop-$kind-$opt.txt"
    done
    diff -u "$OUT/interop-llvm-llvm-$opt.txt" "$OUT/interop-forge-llvm-$opt.txt"
    diff -u "$OUT/interop-llvm-llvm-$opt.txt" "$OUT/interop-llvm-forge-$opt.txt"
    diff -u "$OUT/interop-llvm-llvm-$opt.txt" "$OUT/interop-forge-forge-$opt.txt"
    echo "scalar f128 ${TARGET:-host} O$opt cross-ABI (LLVM<->Forge): OK"
done
