#!/bin/sh
# `vrndscale` (`_mm*_roundscale_{ps,pd,ss,sd}`, the masked, zero-masked and
# `_round` forms): tests/rust/x86_avx512_rndscale.rs checks every lane
# against a scalar model and prints a hash of every result.
#
# Every opt level builds the program three ways: LLVM; Forge with its
# defaults (the native `vrndscalep{s,d}`); and Forge with FORGE_NO_V512=1
# (the exact model, no zmm, opmask or EVEX code, which runs anywhere with
# `--emulated`). With AVX512F and VL on the host (`REQUIRE_AVX512=1` makes
# their absence an error), all three run and must print the same line.
# Elsewhere the FORGE_NO_V512=1 build runs and the others are only built.
#
# With an llvm-objdump, also checked: the Forge builds decode cleanly, the
# FORGE_NO_V512=1 builds have no zmm, opmask, `{k}` or `vrndscale`
# instruction, and the default Forge build at O2 uses `vrndscaleps` and
# `vrndscalepd` on zmm, ymm and xmm registers and under a mask.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"
x86_init x86-avx512-rndscale
REQUIRE_AVX512=${REQUIRE_AVX512:-0}
SRC=$ROOT/tests/rust/x86_avx512_rndscale.rs
OBJDUMP=$(find_llvm_objdump)
FUNC_PAT='x86_avx512_rndscale|core_arch'

RUN=0
if host_has avx512f avx512vl; then
    RUN=1
elif [ "$REQUIRE_AVX512" = "1" ]; then
    echo "this host lacks AVX512F or AVX512VL and REQUIRE_AVX512=1" >&2
    exit 1
fi

for opt in ${OPTS:-0 1 2 3}; do
    x86_compile_3 "$opt" "$SRC"

    if [ -n "$OBJDUMP" ]; then
        for build in forge forge-nov512; do
            disasm_avx512 "$OUT/$build-$opt" "$OUT/$build-$opt.asm"
            if funcs_asm "$OUT/$build-$opt.asm" "$FUNC_PAT" | grep -Eq '<unknown>|\(bad\)'; then
                echo "undecodable instruction in $OUT/$build-$opt.asm" >&2
                exit 1
            fi
        done
        bad='[^_a-z]zmm[0-9]|\{k[0-7]\}|[[:space:]]k[a-z]+[bwdq][[:space:]]|vrndscale'
        if funcs_asm "$OUT/forge-nov512-$opt.asm" "$FUNC_PAT" | grep -Eq "$bad"; then
            echo "FORGE_NO_V512=1 left zmm, opmask or vrndscale code in $OUT/forge-nov512-$opt.asm:" >&2
            funcs_asm "$OUT/forge-nov512-$opt.asm" "$FUNC_PAT" | grep -E "$bad" | head -20 >&2
            exit 1
        fi
    fi

    nov512_out=$("$OUT/forge-nov512-$opt" --emulated)
    case "$nov512_out" in
        *"match the model"*) ;;
        *) echo "FORGE_NO_V512=1 O$opt printed '$nov512_out'" >&2; exit 1 ;;
    esac
    if [ "$RUN" = "1" ]; then
        llvm_out=$("$OUT/llvm-$opt")
        forge_out=$("$OUT/forge-$opt")
        case "$llvm_out" in
            *"match the model"*) ;;
            *) echo "O$opt did not run on an AVX-512 host: '$llvm_out'" >&2; exit 1 ;;
        esac
        if [ "$llvm_out" != "$forge_out" ] || [ "$llvm_out" != "$nov512_out" ]; then
            echo "O$opt differs: LLVM '$llvm_out', Forge '$forge_out', Forge without V512 '$nov512_out'" >&2
            exit 1
        fi
        echo "x86 AVX-512 rndscale $TARGET O$opt: $forge_out (LLVM, Forge and Forge without V512 agree)"
    else
        echo "x86 AVX-512 rndscale $TARGET O$opt: Forge without V512: $nov512_out (no AVX-512 here: LLVM and Forge built, not run)"
    fi
done

# The native forms at O2.
if [ -n "$OBJDUMP" ] && [ -f "$OUT/forge-2.asm" ]; then
    for pat in 'vrndscaleps[[:space:]]+zmm' 'vrndscalepd[[:space:]]+zmm' 'vrndscaleps[[:space:]]+ymm' \
        'vrndscalepd[[:space:]]+ymm' 'vrndscaleps[[:space:]]+xmm' 'vrndscalepd[[:space:]]+xmm' \
        'vrndscalep[sd][[:space:]]+zmm[0-9]+[[:space:]]*\{k1\}'; do
        if ! funcs_asm "$OUT/forge-2.asm" "$FUNC_PAT" | grep -Eq "$pat"; then
            echo "expected '$pat' in $OUT/forge-2.asm" >&2
            exit 1
        fi
    done
    echo "x86 AVX-512 rndscale disassembly check: OK"
fi
