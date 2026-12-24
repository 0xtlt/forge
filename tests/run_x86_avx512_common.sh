#!/bin/sh
# The common AVX512F, VL and DQ intrinsics Forge lowers natively or models
# exactly: max/min, permutevar, rcp14/rsqrt14, the float/integer and
# f32/f64 conversions, and every gather and scatter (masked-off lanes on
# guard pages and at NULL). tests/rust/x86_avx512_common.rs prints a digest
# per group; on a CPU with AVX512F, VL, BW and DQ, LLVM's build (the real
# instructions), Forge's default build and its FORGE_NO_V512=1 build must
# print the same lines at every opt level. Elsewhere the program skips.
#
# RUNNER runs the binaries; HOST_AVX512=1 or 0 overrides the host check.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"
x86_init x86-avx512-common
SRC=$ROOT/tests/rust/x86_avx512_common.rs

full=0
if host_has avx512f avx512vl avx512bw avx512dq; then
    full=1
fi

for opt in ${OPTS:-0 1 2 3}; do
    x86_compile_3 "$opt" "$SRC"
    for build in llvm forge forge-nov512; do
        # shellcheck disable=SC2086
        $RUNNER "$OUT/$build-$opt" > "$OUT/$build-$opt.txt"
    done
    echo "x86 AVX-512 common $TARGET O$opt: LLVM $(tail -n 1 "$OUT/llvm-$opt.txt")"
    if [ "$full" = 1 ]; then
        if grep -q skipped "$OUT/llvm-$opt.txt"; then
            echo "the program skipped on a host with AVX-512 at O$opt" >&2
            exit 1
        fi
        for build in forge forge-nov512; do
            if ! cmp -s "$OUT/llvm-$opt.txt" "$OUT/$build-$opt.txt"; then
                echo "$build differs from LLVM at O$opt:" >&2
                diff "$OUT/llvm-$opt.txt" "$OUT/$build-$opt.txt" >&2 || true
                exit 1
            fi
        done
        echo "x86 AVX-512 common $TARGET O$opt: Forge and Forge without V512 match"
    else
        echo "x86 AVX-512 common $TARGET O$opt: no AVX-512 here, Forge $(tail -n 1 "$OUT/forge-$opt.txt")"
    fi
done
