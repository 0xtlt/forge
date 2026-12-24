#!/bin/sh
# The AVX-512 intrinsics Forge models exactly (tier 2) without another test:
# the masked F16C conversions and VAES. tests/rust/x86_avx512_tier2.rs checks
# each against F16C and AES-NI lane by lane and prints a digest of every
# result; on a CPU with AVX512F, AVX512VL, F16C and VAES, LLVM's build (the
# real instructions), Forge's default build and its FORGE_NO_V512=1 build
# must print the same digest. Forge masks VAES (and AVX-512 by default) in
# CPUID, so its builds run with --emulated (tests/x86_host.sh).
#
# RUNNER runs the binaries; HOST_AVX512=1 or 0 overrides the host check.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"
x86_init x86-avx512-tier2
SRC=$ROOT/tests/rust/x86_avx512_tier2.rs

full=0
if host_has avx512f avx512vl f16c vaes; then
    full=1
fi
emulated=
if [ "$full" = 1 ]; then
    emulated=--emulated
fi
# The FORGE_NO_V512=1 build needs AVX, F16C and AES-NI only.
nov512=
if [ "$full" = 1 ] || host_has avx f16c aes; then
    nov512=--emulated
fi

for opt in ${OPTS:-0 1 2 3}; do
    x86_compile_3 "$opt" "$SRC"
    # shellcheck disable=SC2086
    $RUNNER "$OUT/llvm-$opt" $emulated > "$OUT/llvm-$opt.txt"
    # shellcheck disable=SC2086
    $RUNNER "$OUT/forge-$opt" $emulated > "$OUT/forge-$opt.txt"
    # shellcheck disable=SC2086
    $RUNNER "$OUT/forge-nov512-$opt" $nov512 > "$OUT/forge-nov512-$opt.txt"
    echo "x86 AVX-512 tier 2 $TARGET O$opt: LLVM $(cat "$OUT/llvm-$opt.txt")"
    echo "x86 AVX-512 tier 2 $TARGET O$opt: Forge $(cat "$OUT/forge-$opt.txt")"
    echo "x86 AVX-512 tier 2 $TARGET O$opt: Forge without V512 $(cat "$OUT/forge-nov512-$opt.txt")"
    if [ "$full" = 1 ]; then
        for build in forge forge-nov512; do
            if [ "$(x86_digest "$OUT/llvm-$opt.txt")" != "$(x86_digest "$OUT/$build-$opt.txt")" ]; then
                echo "$build differs from LLVM at O$opt" >&2
                exit 1
            fi
        done
        if grep -q 'f16c=0\|vaes=0' "$OUT/llvm-$opt.txt"; then
            echo "a group did not run at O$opt" >&2
            exit 1
        fi
    fi
done
