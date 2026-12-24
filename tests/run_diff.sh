#!/bin/sh
# Differential LLVM vs Forge runner for standalone Rust test programs.
#
# Usage:
#   tests/run_diff.sh [OPTIONS] <source.rs>
#
# Options:
#   --x86                 Default TARGET to the host x86-64 triple and pass --target
#   --rosetta-avx         Export ROSETTA_ADVERTISE_AVX=1 on arm64 hosts
#   --emulated            Pass --emulated to Forge (skip cmp; LLVM skips on CPUs lacking the feature)
#   --no-v512             Also build and run Forge with FORGE_NO_V512=1
#   --require FEAT[,...]  With --emulated and --no-v512, only pass --emulated to the default
#                         Forge build when host_has reports every listed feature
#   --arg ARG             Pass ARG to both LLVM and Forge binaries (repeatable)
#   --forge-arg ARG       Pass ARG to Forge binaries only (repeatable)
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"

X86=0
ROSETTA_AVX=0
EMULATED=0
NO_V512=0
REQUIRE=
BOTH_ARGS=
FORGE_ARGS=
SRC=

while [ $# -gt 0 ]; do
    case "$1" in
        --x86) X86=1 ;;
        --rosetta-avx) ROSETTA_AVX=1 ;;
        --emulated) EMULATED=1 ;;
        --no-v512) NO_V512=1 ;;
        --require)
            shift
            [ $# -gt 0 ] || { echo "run_diff.sh: --require needs a feature list" >&2; exit 2; }
            REQUIRE=$1
            ;;
        --arg)
            shift
            [ $# -gt 0 ] || { echo "run_diff.sh: --arg needs a value" >&2; exit 2; }
            BOTH_ARGS="$BOTH_ARGS $1"
            ;;
        --forge-arg)
            shift
            [ $# -gt 0 ] || { echo "run_diff.sh: --forge-arg needs a value" >&2; exit 2; }
            FORGE_ARGS="$FORGE_ARGS $1"
            ;;
        -*)
            echo "run_diff.sh: unknown option: $1" >&2
            exit 2
            ;;
        *)
            [ -z "$SRC" ] || { echo "run_diff.sh: multiple source files given: $SRC, $1" >&2; exit 2; }
            SRC=$1
            ;;
    esac
    shift
done

[ -n "$SRC" ] || { echo "usage: tests/run_diff.sh [OPTIONS] <source.rs>" >&2; exit 2; }
if [ ! -f "$SRC" ] && [ -f "$ROOT/$SRC" ]; then
    SRC="$ROOT/$SRC"
fi
[ -f "$SRC" ] || { echo "run_diff.sh: source file not found: $SRC" >&2; exit 2; }

STEM=$(basename "$SRC" .rs)
if [ "$X86" = 1 ]; then
    X86_NO_DEFAULT_TARGET=0
else
    X86_NO_DEFAULT_TARGET=1
fi
x86_init
if [ "$ROSETTA_AVX" = 1 ]; then
    x86_rosetta_avx
fi

if [ -z "${OUT:-}" ]; then
    OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-${STEM}.XXXXXX")
    trap 'rm -rf "$OUT"' EXIT HUP INT TERM
else
    mkdir -p "$OUT"
fi

zmm=
if [ -n "$REQUIRE" ]; then
    _old_ifs=$IFS
    IFS=,
    # shellcheck disable=SC2086
    set -- $REQUIRE
    IFS=$_old_ifs
    if host_has "$@"; then
        zmm=--emulated
    fi
elif [ "$EMULATED" = 1 ]; then
    zmm=--emulated
fi

LABEL="$STEM${TARGET:+ $TARGET}"
for opt in ${OPTS:-0 1 2 3}; do
    if [ "$NO_V512" = 1 ]; then
        x86_compile_3 "$opt" "$SRC"
    else
        x86_compile llvm "$opt" "$SRC" "$OUT/llvm-$opt"
        x86_compile forge "$opt" "$SRC" "$OUT/forge-$opt"
    fi

    if [ "$EMULATED" = 1 ]; then
        # shellcheck disable=SC2086
        llvm_out=$($RUNNER "$OUT/llvm-$opt" $BOTH_ARGS)
        # shellcheck disable=SC2086
        forge_out=$($RUNNER "$OUT/forge-$opt" $BOTH_ARGS $FORGE_ARGS $zmm)
        if [ "$NO_V512" = 1 ]; then
            # shellcheck disable=SC2086
            nov512_out=$($RUNNER "$OUT/forge-nov512-$opt" $BOTH_ARGS $FORGE_ARGS --emulated)
            echo "$LABEL O$opt: LLVM $llvm_out, Forge $forge_out, Forge without V512 $nov512_out"
        else
            echo "$LABEL O$opt: LLVM $llvm_out, Forge $forge_out"
        fi
    else
        # shellcheck disable=SC2086
        $RUNNER "$OUT/llvm-$opt" $BOTH_ARGS > "$OUT/llvm-$opt.txt"
        # shellcheck disable=SC2086
        $RUNNER "$OUT/forge-$opt" $BOTH_ARGS $FORGE_ARGS > "$OUT/forge-$opt.txt"
        if ! cmp -s "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"; then
            diff -u "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt" >&2 || true
            exit 1
        fi
        if [ "$NO_V512" = 1 ]; then
            # shellcheck disable=SC2086
            $RUNNER "$OUT/forge-nov512-$opt" $BOTH_ARGS $FORGE_ARGS > "$OUT/forge-nov512-$opt.txt"
            if ! cmp -s "$OUT/llvm-$opt.txt" "$OUT/forge-nov512-$opt.txt"; then
                diff -u "$OUT/llvm-$opt.txt" "$OUT/forge-nov512-$opt.txt" >&2 || true
                exit 1
            fi
            echo "$LABEL O$opt: LLVM, Forge and Forge without V512 match"
        else
            echo "$LABEL O$opt: LLVM and Forge match"
        fi
    fi
done
