#!/bin/sh
# x86-64 high multiplies and unsigned averages (#1249).
#
# tests/rust/x86_mulhi_avg.rs, built by LLVM and by Forge at every opt
# level, must print the same lines. Forge's code must also compute with
# one packed instruction and no `imul`: every `wrap_*` function and the
# `chain_*` functions that compute one, without calls (-Copt-level=3), and
# the `core::arch` functions themselves (-Copt-level=0, where they still
# call `core::arch`'s small helpers).
#
# rustc 1.99 and 1.100 build these intrinsics from generic SIMD operations
# on lanes twice as wide, later releases from LLVM intrinsics: CI runs this
# with the nightly backend and with each stable one
# (FORGE_TOOLCHAIN=1.100.1 PLUGIN=.../librustc_codegen_forge.so).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.so}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
SRC=$ROOT/tests/rust/x86_mulhi_avg.rs
OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-x86-mulhi-avg.XXXXXX")
trap 'rm -rf "$OUT"' EXIT HUP INT TERM
# Stable toolchains take `-Zcodegen-backend` and the test's features this way.
export RUSTC_BOOTSTRAP=1

# `llvm-objdump`: $LLVM_OBJDUMP, on PATH, or the toolchain's llvm-tools.
OBJDUMP=${LLVM_OBJDUMP:-}
if [ -z "$OBJDUMP" ]; then
    if llvm-objdump --version >/dev/null 2>&1; then
        OBJDUMP=llvm-objdump
    else
        SYSROOT=$("$RUSTC" "+$TOOLCHAIN" --print sysroot)
        for f in "$SYSROOT"/lib/rustlib/*/bin/llvm-objdump; do
            [ -x "$f" ] && OBJDUMP=$f && break
        done
    fi
fi
[ -n "$OBJDUMP" ] || { echo "llvm-objdump not found (install llvm-tools or set LLVM_OBJDUMP)" >&2; exit 1; }

for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$RUSTC" "+$TOOLCHAIN" --edition=2021 -Copt-level="$opt" "$@" "$SRC" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86 mulhi and avg O$opt: LLVM and Forge match"
done

# Fails unless function $2 of object $1 has exactly one $3 and no `imul`
# (nor a call, unless $4 is `calls`).
packed() {
    mnemonics=$("$OBJDUMP" -d --no-show-raw-insn -M intel --disassemble-symbols="$2" "$1" |
        awk -F'\t' '/^ *[0-9a-f]+:/ {print $2}')
    if [ -z "$mnemonics" ]; then
        echo "$2: not found in $1" >&2
        return 1
    fi
    n=$(printf '%s\n' "$mnemonics" | grep -cx "$3" || true)
    bad='^(imul|call)'
    [ "${4:-}" != calls ] || bad='^imul'
    bad=$(printf '%s\n' "$mnemonics" | grep -cE "$bad" || true)
    if [ "$n" != 1 ] || [ "$bad" != 0 ]; then
        echo "$2: expected one $3 and no imul${4:+ (calls allowed)}, got:" >&2
        "$OBJDUMP" -d --no-show-raw-insn -M intel --disassemble-symbols="$2" "$1" >&2
        return 1
    fi
}

forge_obj() {
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 -Copt-level="$1" -Ccodegen-units=1 \
        "-Zcodegen-backend=$PLUGIN" --emit=obj "$SRC" -o "$2"
}

forge_obj 3 "$OUT/o3.o"
while read -r f insn; do
    packed "$OUT/o3.o" "$f" "$insn"
done <<'EOF'
wrap_mulhi_epu16_128 pmulhuw
wrap_mulhi_epi16_128 pmulhw
wrap_avg_epu8_128 pavgb
wrap_avg_epu16_128 pavgw
wrap_mulhi_epu16_256 vpmulhuw
wrap_mulhi_epi16_256 vpmulhw
wrap_avg_epu8_256 vpavgb
wrap_avg_epu16_256 vpavgw
wrap_mulhi_epu16_512 vpmulhuw
wrap_mulhi_epi16_512 vpmulhw
wrap_avg_epu8_512 vpavgb
wrap_avg_epu16_512 vpavgw
chain_mulhi_u16x16 vpmulhuw
chain_mulhi_i16x16 vpmulhw
chain_avg_u8x16 pavgb
EOF
echo "x86 mulhi and avg O3: one packed instruction each"

forge_obj 0 "$OUT/o0.o"
syms=$("$OBJDUMP" -t "$OUT/o0.o")
while read -r f insn; do
    # `core::core_arch::<module>::$f`, mangled (v0, or legacy with a hash).
    sym=$(printf '%s\n' "$syms" | awk -v f="$f" '$NF ~ ("core_arch.*[0-9_]" f "([^0-9a-z_]|[0-9]+h[0-9a-f]+E|$)") {print $NF; exit}')
    [ -n "$sym" ] || { echo "$f: no body in $OUT/o0.o" >&2; exit 1; }
    packed "$OUT/o0.o" "$sym" "$insn" calls
done <<'EOF'
_mm_mulhi_epu16 pmulhuw
_mm_mulhi_epi16 pmulhw
_mm_avg_epu8 pavgb
_mm_avg_epu16 pavgw
_mm256_mulhi_epu16 vpmulhuw
_mm256_mulhi_epi16 vpmulhw
_mm256_avg_epu8 vpavgb
_mm256_avg_epu16 vpavgw
_mm512_mulhi_epu16 vpmulhuw
_mm512_mulhi_epi16 vpmulhw
_mm512_avg_epu8 vpavgb
_mm512_avg_epu16 vpavgw
EOF
echo "x86 mulhi and avg O0: the core::arch bodies compute with one packed instruction each"
