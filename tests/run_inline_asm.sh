#!/bin/sh
# Run x86 inline assembly with LLVM and Forge, including Rosetta on ARM Macs.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/inline-asm}
TARGET=${TARGET:-x86_64-apple-darwin}
OPTS=${OPTS:-0 1 2 3}
mkdir -p "$OUT"
for opt in $OPTS; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/inline_asm_x86.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "inline asm $TARGET O$opt: LLVM and Forge match"
done
