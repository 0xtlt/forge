#!/bin/sh
# AVX-VNNI / AVX-VNNI-INT8 / AVX-VNNI-INT16 / AVX512-VNNI dot products against
# a scalar model. Forge emulates them, so its build runs them on any CPU
# (--emulated); LLVM's runs each group when the CPU has the feature.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-vnni}
TARGET=${TARGET:-x86_64-apple-darwin}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_vnni.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_vnni.rs" -o "$OUT/forge-$opt"
    llvm_out=$("$OUT/llvm-$opt")
    forge_out=$("$OUT/forge-$opt" --emulated)
    echo "VNNI $TARGET O$opt: LLVM $llvm_out, Forge $forge_out"
done
