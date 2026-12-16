#!/bin/sh
# Constants with uninitialized bytes (tests/rust/uninit_const.rs): same
# output as LLVM at every level, and at -O3 the values are built where they
# go: the object has no `memcpy` call left.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/uninit-const}
TARGET=${TARGET:-aarch64-apple-darwin}
RUSTC="$HOME/.cargo/bin/rustc +$TOOLCHAIN --edition=2021 --target $TARGET"
SRC=$ROOT/tests/rust/uninit_const.rs
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC -Copt-level="$opt" "$@" "$SRC" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "uninit const $TARGET O$opt: LLVM and Forge match"
done
# shellcheck disable=SC2086
$RUSTC -Copt-level=3 -Cpanic=abort --emit=obj "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-3.o"
n=$(nm -u "$OUT/forge-3.o" | grep -c -E '^ *_?memcpy$' || true)
if [ "$n" != 0 ]; then
    echo "uninit const: the object still calls memcpy"
    exit 1
fi
echo "uninit const: no memcpy call at O3"
