#!/bin/sh
# Differential compilation, disassembly, and execution test for x86-64 SIMD
# Phase 2 (default AVX/AVX2/FMA unmasking + native xgetbv + integer AVX2 hot
# set + V256 ABI + strict AVX2 gating + FORGE_NO_V256 parity + zero emulated
# 256-bit integer calls).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-avx-p2}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
REQUIRE_AVX2=${REQUIRE_AVX2:-0}
if [ "$(uname -m)" = "arm64" ]; then
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$OUT"

for opt in ${OPTS:-0 1 2 3}; do
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_avx_p2.rs" -o "$OUT/llvm-$opt"
    FORGE_SIMD_LOG=1 "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_avx_p2.rs" -o "$OUT/forge-$opt" 2> "$OUT/simd-log-$opt.txt"
    if [ -s "$OUT/simd-log-$opt.txt" ]; then
        echo "unexpected emulated SIMD calls at O$opt:" >&2
        cat "$OUT/simd-log-$opt.txt" >&2
        exit 1
    fi
    FORGE_NO_V256=1 "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_avx_p2.rs" -o "$OUT/forge-nov256-$opt"

    if [ "$REQUIRE_AVX2" = "1" ]; then
        "$OUT/llvm-$opt" --require-avx2 > "$OUT/llvm-$opt.txt"
        "$OUT/forge-$opt" --assert-forge-mask --require-avx2 > "$OUT/forge-$opt.txt"
        "$OUT/forge-nov256-$opt" --assert-forge-mask --require-avx2 > "$OUT/forge-nov256-$opt.txt"
    else
        "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
        "$OUT/forge-$opt" --assert-forge-mask > "$OUT/forge-$opt.txt"
        "$OUT/forge-nov256-$opt" --assert-forge-mask > "$OUT/forge-nov256-$opt.txt"
    fi
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-nov256-$opt.txt"
    echo "x86 AVX2 Phase 2 $TARGET O$opt: $(cat "$OUT/forge-$opt.txt")"
done

# Explicit FORGE_X86_EXPOSE=none override keeps AVX/AVX2/FMA masked.
FORGE_X86_EXPOSE=none "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level=2 \
    "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_avx_p2.rs" -o "$OUT/forge-masked-2"
"$OUT/forge-masked-2" --assert-masked > "$OUT/forge-masked-2.txt"
echo "x86 AVX2 Phase 2 $TARGET override masked: $(cat "$OUT/forge-masked-2.txt")"

# Verify single-VEX YMM encodings in disassembly when objdump is available.
if command -v objdump >/dev/null 2>&1; then
    objdump -d -M intel "$OUT/forge-2" > "$OUT/forge-2.asm" 2>/dev/null \
        || objdump -d --x86-asm-syntax=intel "$OUT/forge-2" > "$OUT/forge-2.asm"
    if grep -q '<bad>' "$OUT/forge-2.asm"; then
        echo "invalid instruction encoding found in $OUT/forge-2.asm" >&2
        exit 1
    fi
    for mnem in vpshufb vpmaddubsw vpermd vpcmpeqb vpmovmskb vpaddd vpsllvd vperm2i128 vpminsb vpabsb vpblendvb vpermq vptest vpbroadcastd vpbroadcastq; do
        if ! grep -Eq "[[:space:]]${mnem}[[:space:]].*ymm" "$OUT/forge-2.asm"; then
            echo "expected single-VEX YMM instruction '$mnem' in $OUT/forge-2.asm" >&2
            exit 1
        fi
    done
    echo "x86 AVX2 Phase 2 disassembly check: OK"
fi
