#!/bin/sh
# Direct execution test for x86-64 CPUID masking (Phase 1, Phase 2 AVX/AVX2/FMA
# with F16C, the AVX-512 F/DQ/IFMA/BW/VL group and the extensions group
# unmasked, the rest kept masked; docs/x86-64-cpu-features.md) and native
# AES-NI / SHA-NI / CRC32C codegen. A build with
# FORGE_X86_EXPOSE=avx,avx2,fma,ext must mask the AVX-512 group again, and one
# with FORGE_X86_EXPOSE=avx,avx2,fma,avx512 the extensions group.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"
x86_init x86-cpuid-crypto
x86_rosetta_avx
SRC="$ROOT/tests/rust/x86_cpuid_crypto.rs"

for opt in ${OPTS:-0 1 2 3}; do
    x86_compile llvm "$opt" "$SRC" "$OUT/llvm-$opt"
    x86_compile forge "$opt" "$SRC" "$OUT/forge-$opt"
    "$OUT/llvm-$opt" --require-aes --run-crc32c > "$OUT/llvm-$opt.txt"
    "$OUT/forge-$opt" --assert-forge-mask --require-aes --run-crc32c > "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86-64 CPUID + crypto $TARGET O$opt: LLVM and Forge match ($(cat "$OUT/forge-$opt.txt"))"
done

x86_compile forge 2 "$SRC" "$OUT/forge-rollback-2" FORGE_X86_EXPOSE=avx,avx2,fma,ext
"$OUT/forge-rollback-2" --assert-forge-mask --avx512-hidden --require-aes --run-crc32c > "$OUT/forge-rollback-2.txt"
echo "x86-64 CPUID + crypto $TARGET FORGE_X86_EXPOSE=avx,avx2,fma,ext: AVX-512 masked ($(cat "$OUT/forge-rollback-2.txt"))"

x86_compile forge 2 "$SRC" "$OUT/forge-no-ext-2" FORGE_X86_EXPOSE=avx,avx2,fma,avx512
"$OUT/forge-no-ext-2" --assert-forge-mask --ext-hidden --require-aes --run-crc32c > "$OUT/forge-no-ext-2.txt"
echo "x86-64 CPUID + crypto $TARGET FORGE_X86_EXPOSE=avx,avx2,fma,avx512: extensions masked ($(cat "$OUT/forge-no-ext-2.txt"))"
