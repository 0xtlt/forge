#!/bin/sh
# SM3/SM4 instructions against GB/T test vectors and a scalar model. Forge
# emulates them, so its build runs them on any CPU (--emulated); LLVM's runs
# them when the CPU has SM3 and SM4.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-sm3-sm4}
TARGET=${TARGET:-x86_64-apple-darwin}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_sm3_sm4.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_sm3_sm4.rs" -o "$OUT/forge-$opt"
    llvm_out=$("$OUT/llvm-$opt")
    forge_out=$("$OUT/forge-$opt" --emulated)
    echo "SM3/SM4 $TARGET O$opt: LLVM $llvm_out, Forge $forge_out"
done
