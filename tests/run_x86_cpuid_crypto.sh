#!/bin/sh
# Direct execution test for x86-64 CPUID masking (Phase 1 + Phase 2 AVX/AVX2/FMA
# unmasked; F16C/AVX-512* kept masked) and native AES-NI / SHA-NI / CRC32C codegen.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-cpuid-crypto}
TARGET=${TARGET:-x86_64-apple-darwin}
if [ "$(uname -m)" = "arm64" ]; then
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/x86_cpuid_crypto.rs" -o "$OUT/$backend-$opt"
        if [ "$backend" = forge ]; then
            "$OUT/$backend-$opt" --assert-forge-mask --require-aes --run-crc32c > "$OUT/$backend-$opt.txt"
        else
            "$OUT/$backend-$opt" --require-aes --run-crc32c > "$OUT/$backend-$opt.txt"
        fi
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86-64 CPUID + crypto $TARGET O$opt: LLVM and Forge match ($(cat "$OUT/forge-$opt.txt"))"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "-Zcodegen-backend=$PLUGIN" \
        "$ROOT/tests/rust/x86_cmpxchg16b.rs" -o "$OUT/cmpxchg16b-$opt"
    echo "x86-64 core::arch cmpxchg16b $TARGET O$opt: $("$OUT/cmpxchg16b-$opt")"
done
