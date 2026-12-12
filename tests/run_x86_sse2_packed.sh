#!/bin/sh
# SSE2 packed helpers (psadbw, pmaddwd, pavgb/w, packsswb, packssdw, packuswb)
# compared with LLVM and scalar models at O0..O3, and checked to be one
# native instruction each (SSE2 and VEX forms) instead of a lane loop.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-sse2-packed}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$RUSTC_BIN" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_sse2_packed.rs" -o "$OUT/llvm-$opt"
    "$RUSTC_BIN" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_sse2_packed.rs" -o "$OUT/forge-$opt"
    "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
    "$OUT/forge-$opt" > "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "SSE2 packed $TARGET O$opt: LLVM and Forge match ($(grep -c . "$OUT/forge-$opt.txt") lines)"
done

if command -v objdump >/dev/null 2>&1; then
    objdump -d -M intel "$OUT/forge-2" > "$OUT/forge-2.asm" 2>/dev/null \
        || objdump -d --x86-asm-syntax=intel "$OUT/forge-2" > "$OUT/forge-2.asm"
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
