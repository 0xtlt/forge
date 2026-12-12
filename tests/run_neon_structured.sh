#!/bin/sh
# AArch64 structured loads and stores compared with LLVM.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-neon-structured.XXXXXX")
trap 'rm -rf "$OUT"' EXIT HUP INT TERM
TARGET=${TARGET:-aarch64-apple-darwin}
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$RUSTC_BIN" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/neon_structured.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "NEON structured memory $TARGET O$opt: LLVM and Forge match"
done

# stdarch builds most of these from wide shuffles; Forge lowers every one
# to its native structured load or store, without going through the stack.
if [ "$TARGET" = aarch64-apple-darwin ] || [ "$(uname -m)" = aarch64 ] && command -v objdump >/dev/null 2>&1; then
    "$RUSTC_BIN" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level=2 "-Zcodegen-backend=$PLUGIN" \
        "$ROOT/tests/rust/neon_structured.rs" -o "$OUT/forge-asm"
    objdump -d --no-show-raw-insn "$OUT/forge-asm" \
        | awk '/^[0-9a-f]+ <.*>:$/ { keep = index($0, "neon_structured") > 0 } keep' > "$OUT/forge-asm.s"
    for op in ld2 ld3 ld4 st2 st3 st4; do
        if ! grep -Eq "[[:space:]]$op[.[:space:]]" "$OUT/forge-asm.s"; then
            echo "expected $op in Forge's neon_structured code" >&2
            exit 1
        fi
    done
    echo "NEON structured memory disassembly check: OK"
fi
