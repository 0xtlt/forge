#!/bin/sh
# AVX-NE-CONVERT bf16/f16 conversions against a scalar model. Forge emulates
# them, so its build runs them on any CPU (--emulated); LLVM's runs them when
# the CPU has AVX-NE-CONVERT.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-avx-ne-convert}
TARGET=${TARGET:-x86_64-apple-darwin}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_avx_ne_convert.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_avx_ne_convert.rs" -o "$OUT/forge-$opt"
    llvm_out=$("$OUT/llvm-$opt")
    forge_out=$("$OUT/forge-$opt" --emulated)
    echo "AVX-NE-CONVERT $TARGET O$opt: LLVM $llvm_out, Forge $forge_out"
done
