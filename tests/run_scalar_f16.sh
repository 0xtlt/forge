#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-plugin/scalar-f16}
mkdir -p "$OUT"
clang -c "$ROOT/tests/rust/scalar_f16_abi.c" -o "$OUT/abi.o"
for opt in 0 3; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- --cfg forge "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 -Copt-level="$opt" -Clink-arg="$OUT/abi.o" "$@" "$ROOT/tests/rust/scalar_f16.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    diff -u "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "scalar f16 O$opt: LLVM and Forge match"
done
