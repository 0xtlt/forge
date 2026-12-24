#!/bin/sh
# The x86-64 extensions Forge exposes to run-time detection by default
# (CMPXCHG16B, MOVBE, RDRAND, RDSEED, ADX, ERMSB, F16C, GFNI, VAES and
# AVX-VNNI; docs/x86-64-cpu-features.md): tests/rust/x86_cpu_extensions.rs
# runs each one the CPU has, and LLVM's and Forge's builds must print the
# same detection line and digests at every optimization level.
# tests/rust/x86_cmpxchg16b.rs calls `core::arch::x86_64::cmpxchg16b`, which
# Forge must link without libatomic, -O0 included. A build with
# FORGE_X86_EXPOSE=avx,avx2,fma,avx512 must detect none of these extensions
# but F16C, which follows AVX.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"
x86_init x86-cpu-extensions
SRC="$ROOT/tests/rust/x86_cpu_extensions.rs"

# Forge lowers wrapping AVX-VNNI byte dot products natively (VPDPBUSD) and
# emulates the remaining VNNI forms. On CPUs with AVX-VNNI both LLVM and Forge
# detect it directly; on CPUs with AVX512-VNNI and AVX512VL only, Forge masks
# AVX512-VNNI so --emulated selects the emulated AVX512-VNNI path to match
# LLVM's digest without executing VEX VPDPBUSD.
vnni=
if host_has avx512_vnni avx512vl; then
    vnni=--emulated
fi
for opt in ${OPTS:-0 1 2 3}; do
    x86_compile llvm "$opt" "$SRC" "$OUT/llvm-$opt"
    x86_compile forge "$opt" "$SRC" "$OUT/forge-$opt"
    "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
    # shellcheck disable=SC2086 # $vnni is empty or one word
    "$OUT/forge-$opt" $vnni > "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86-64 extensions $TARGET O$opt: LLVM and Forge match ($(head -n 1 "$OUT/forge-$opt.txt"))"
    x86_compile forge "$opt" "$ROOT/tests/rust/x86_cmpxchg16b.rs" "$OUT/cmpxchg16b-$opt"
    echo "x86-64 core::arch cmpxchg16b $TARGET O$opt: $("$OUT/cmpxchg16b-$opt")"
done

x86_compile forge 2 "$SRC" "$OUT/forge-rollback-2" FORGE_X86_EXPOSE=avx,avx2,fma,avx512
"$OUT/forge-rollback-2" > "$OUT/forge-rollback-2.txt"
detected=$(head -n 1 "$OUT/forge-rollback-2.txt")
case "$(printf %s "$detected" | sed 's/ f16c=[01]//')" in
    *=1*)
        echo "FORGE_X86_EXPOSE=avx,avx2,fma,avx512 left an extension visible: $detected" >&2
        exit 1
        ;;
esac
echo "x86-64 extensions $TARGET FORGE_X86_EXPOSE=avx,avx2,fma,avx512: masked ($detected)"
