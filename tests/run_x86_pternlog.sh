#!/bin/sh
# AVX-512 ternary logic against a scalar model. Forge emulates it, so its
# build runs it on any CPU (--emulated); LLVM's runs it when the CPU has
# AVX-512F.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-pternlog}
TARGET=${TARGET:-x86_64-apple-darwin}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_pternlog.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_pternlog.rs" -o "$OUT/forge-$opt"
    echo "pternlog $TARGET O$opt: LLVM $("$OUT/llvm-$opt"), Forge $("$OUT/forge-$opt" --emulated)"
done
