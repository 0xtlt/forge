#!/bin/sh
# AArch64 structured loads and stores compared with LLVM.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-neon-structured.XXXXXX")
trap 'rm -rf "$OUT"' EXIT HUP INT TERM
TARGET=${TARGET:-aarch64-apple-darwin}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/neon_structured.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "NEON structured memory $TARGET O$opt: LLVM and Forge match"
done
