#!/bin/sh
# Bidirectional clang -mavx2 -mfma <-> Rust (Forge vs LLVM) ABI interop test
# for __m256 / __m256d / __m256i across extern "C", "sysv64", and "win64".
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-avx2-interop}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
CLANG=${CLANG:-clang}
if [ "$(uname -m)" = "arm64" ]; then
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$OUT"

"$CLANG" --target="$TARGET" -mavx2 -mfma -O2 -c "$ROOT/tests/interop/avx2_clang.c" -o "$OUT/avx2_clang.o"
for opt in ${OPTS:-0 1 2 3}; do
    "$RUSTC" "+$TOOLCHAIN" --edition=2024 --target "$TARGET" -Copt-level="$opt" \
        -Ctarget-feature=+avx,+avx2,+fma \
        -C link-arg="$OUT/avx2_clang.o" \
        "$ROOT/tests/interop/avx2_clang.rs" -o "$OUT/llvm-$opt"
    "$RUSTC" "+$TOOLCHAIN" --edition=2024 --target "$TARGET" -Copt-level="$opt" \
        -Ctarget-feature=+avx,+avx2,+fma \
        "-Zcodegen-backend=$PLUGIN" \
        -C link-arg="$OUT/avx2_clang.o" \
        "$ROOT/tests/interop/avx2_clang.rs" -o "$OUT/forge-$opt"
    if [ "${RUN:-1}" = "1" ]; then
        "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
        "$OUT/forge-$opt" > "$OUT/forge-$opt.txt"
        cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
        echo "x86 AVX2 clang interop $TARGET O$opt: $(cat "$OUT/forge-$opt.txt")"
    else
        echo "x86 AVX2 clang interop $TARGET O$opt: compiled & linked OK"
    fi
done
