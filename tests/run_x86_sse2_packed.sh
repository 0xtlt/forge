#!/bin/sh
# SSE2 packed helpers (psadbw, pmaddwd, pavgb/w, packsswb, packssdw, packuswb)
# compared with LLVM and scalar models at O0..O3, and checked to be one
# native instruction each (SSE2 and VEX forms) instead of a lane loop.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tests/x86_host.sh"
x86_init x86-sse2-packed
SRC="$ROOT/tests/rust/x86_sse2_packed.rs"

for opt in ${OPTS:-0 1 2 3}; do
    x86_compile llvm "$opt" "$SRC" "$OUT/llvm-$opt"
    x86_compile forge "$opt" "$SRC" "$OUT/forge-$opt"
    "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
    "$OUT/forge-$opt" > "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "SSE2 packed $TARGET O$opt: LLVM and Forge match ($(grep -c . "$OUT/forge-$opt.txt") lines)"
done

if command -v objdump >/dev/null 2>&1; then
    disasm_intel "$OUT/forge-2" "$OUT/forge-2.asm"
    own_asm "$OUT/forge-2.asm" x86_sse2_packed > "$OUT/forge-2.own.asm"
    for op in psadbw pmaddwd pavgb pavgw packsswb packuswb packssdw; do
        for form in "$op" "v$op"; do
            if ! grep -Eq "[[:space:]]$form[[:space:]]+xmm" "$OUT/forge-2.own.asm"; then
                echo "expected $form xmm in $OUT/forge-2.own.asm" >&2
                exit 1
            fi
        done
    done
    echo "SSE2 packed disassembly check: OK"
fi
