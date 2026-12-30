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
if [ -z "${RUSTC_BIN:-}" ]; then
    if [ -x "$HOME/.cargo/bin/rustc" ]; then
        RUSTC_BIN="$HOME/.cargo/bin/rustc"
    else
        RUSTC_BIN=$(command -v rustc)
    fi
fi
OPTS=${OPTS:-0 1 2 3}
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}
case "$JOBS" in
    ''|*[!0-9]*|0) JOBS=4 ;;
esac
mkdir -p "$OUT"

# Interleave Forge (heaviest at O0) and LLVM across optimization levels so the
# slowest compile starts immediately without stacking all heavy Forge jobs at once.
: > "$OUT/tasks"
for opt in $OPTS; do
    for backend in forge llvm; do
        printf '%s %s\n' "$opt" "$backend" >> "$OUT/tasks"
    done
done

cat > "$OUT/run-one.sh" <<'SH'
#!/bin/sh
set -eu
trap 'exit 1' EXIT
opt=$1
backend=$2
set --
[ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
"$RUSTC_BIN" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
    "$ROOT/tests/rust/neon_structured.rs" -o "$OUT/$backend-$opt"
"$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
touch "$OUT/$backend-$opt.ok"
trap - EXIT
SH
chmod +x "$OUT/run-one.sh"

export ROOT TOOLCHAIN PLUGIN OUT TARGET RUSTC_BIN
failed=0
xargs -n 2 -P "$JOBS" "$OUT/run-one.sh" < "$OUT/tasks" || failed=1

for opt in $OPTS; do
    if [ -f "$OUT/llvm-$opt.ok" ] && [ -f "$OUT/forge-$opt.ok" ] &&
       cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"; then
        echo "NEON structured memory $TARGET O$opt: LLVM and Forge match"
    else
        echo "FAIL  NEON structured memory $TARGET O$opt" >&2
        failed=1
    fi
done

# stdarch builds most of these from wide shuffles; Forge lowers every one
# to its native structured load or store, without going through the stack.
if { [ "$TARGET" = aarch64-apple-darwin ] || [ "$(uname -m)" = aarch64 ]; } && command -v objdump >/dev/null 2>&1; then
    if [ -x "$OUT/forge-2" ]; then
        asm_bin="$OUT/forge-2"
    else
        "$RUSTC_BIN" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level=2 "-Zcodegen-backend=$PLUGIN" \
            "$ROOT/tests/rust/neon_structured.rs" -o "$OUT/forge-asm"
        asm_bin="$OUT/forge-asm"
    fi
    objdump -d --no-show-raw-insn "$asm_bin" \
        | awk '/^[0-9a-f]+ <.*>:$/ { keep = index($0, "neon_structured") > 0 } keep' > "$OUT/forge-asm.s"
    for op in ld2 ld3 ld4 st2 st3 st4; do
        if ! grep -Eq "[[:space:]]${op}[.[:space:]]" "$OUT/forge-asm.s"; then
            echo "FAIL  expected $op in Forge's neon_structured code" >&2
            failed=1
        fi
    done
    if [ "$failed" = 0 ]; then echo "NEON structured memory disassembly check: OK"; fi
fi
exit "$failed"
