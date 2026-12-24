#!/bin/sh
# 512-bit fused multiply-adds (`_mm512_fmadd_ps/pd` and friends, `simd_fma`,
# `simd_relaxed_fma`) compared with LLVM and `mul_add` at O0..O3. Forge's
# default build keeps them in `zmm` registers as one `vfmadd231`/`vfmadd213`
# each; its FORGE_NO_V512=1 build splits them into `ymm` halves. The runs
# need AVX-512 (tests/x86_host.sh): without it the programs say so and the
# disassembly is still checked.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"
x86_init x86-avx512-fma
SRC="$ROOT/tests/rust/x86_avx512_fma.rs"

for opt in ${OPTS:-0 1 2 3}; do
    x86_compile_3 "$opt" "$SRC"
    "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
    "$OUT/forge-$opt" > "$OUT/forge-$opt.txt"
    "$OUT/forge-nov512-$opt" > "$OUT/forge-nov512-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-nov512-$opt.txt"
    echo "AVX-512 FMA $TARGET O$opt: LLVM, Forge and Forge without V512 match ($(head -1 "$OUT/forge-$opt.txt"))"
done

if command -v objdump >/dev/null 2>&1; then
    for build in forge-2 forge-nov512-2; do
        disasm_intel "$OUT/$build" "$OUT/$build.asm"
        own_asm "$OUT/$build.asm" x86_avx512_fma > "$OUT/$build.own.asm"
    done
    for ty in ps pd; do
        if ! grep -Eq "[[:space:]]vfmadd(231|213)$ty[[:space:]]+zmm" "$OUT/forge-2.own.asm"; then
            echo "expected vfmadd231$ty or vfmadd213$ty zmm in $OUT/forge-2.own.asm" >&2
            exit 1
        fi
    done
    if grep -Eq 'vfmadd[0-9]+p[sd][[:space:]]+ymm' "$OUT/forge-2.own.asm"; then
        echo "unexpected ymm vfmadd in $OUT/forge-2.own.asm" >&2
        exit 1
    fi
    if grep -Eq 'zmm' "$OUT/forge-nov512-2.own.asm"; then
        echo "unexpected zmm in $OUT/forge-nov512-2.own.asm" >&2
        exit 1
    fi
    echo "AVX-512 FMA disassembly check: OK"
fi
