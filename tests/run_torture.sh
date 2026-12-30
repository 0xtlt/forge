#!/bin/sh
# Differential torture: every program of tests/rust_torture built by LLVM
# (-Copt-level=2, the reference) and by Forge at each of OPTS must print the
# same bytes and exit with the same status (overflow checks on in both). Each program prints one line per
# check (`<name> <hash> <count>`), so a difference names what diverged.
#
#   tests/run_torture.sh                       # all programs, Forge -Copt-level 0 1 2 3
#   OPTS="3" tests/run_torture.sh int switch
#   TARGET=x86_64-apple-darwin tests/run_torture.sh   # x86-64 backend under Rosetta 2
#   FORGE_VERIFY_EACH_PASS=1 tests/run_torture.sh
#   EXTRA="--cfg own_allocator" tests/run_torture.sh dead_buffers bounded_slots
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
TARGET=${TARGET:-}
OUT=${OUT:-$ROOT/target-tests/torture${TARGET:+-$TARGET}}
OPTS=${OPTS:-0 1 2 3}
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml).
RUSTC="$HOME/.cargo/bin/rustc --edition=2021 -Cdebuginfo=0 -Coverflow-checks=on ${EXTRA:-}"
[ -n "$TARGET" ] && RUSTC="$RUSTC --target $TARGET"
export RUSTC_ICE=0
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN (cargo build --release -p rustc_codegen_forge --target-dir target-plugin)"; exit 2; }
mkdir -p "$OUT"
names=${*:-$(cd "$ROOT/tests/rust_torture" && ls *.rs | grep -v '^common\.rs$' | sed 's/\.rs$//')}
fail=0
run() { (cd "$OUT" && "./$1" 2>&1; echo "exit $?") | sed -e "s/$1/BIN/g" -e "s/' ([0-9]*) panicked/' (TID) panicked/"; }
for name in $names; do
    src="$ROOT/tests/rust_torture/$name.rs"
    if ! $RUSTC -Copt-level=2 "$src" -o "$OUT/$name-llvm" 2>"$OUT/$name-llvm.log"; then
        echo "FAIL $name: LLVM build"; cat "$OUT/$name-llvm.log"; fail=1; continue
    fi
    run "$name-llvm" > "$OUT/$name-llvm.txt"
    for opt in $OPTS; do
        bin="$name-forge$opt"
        if ! $RUSTC -Zcodegen-backend="$PLUGIN" -Copt-level="$opt" "$src" -o "$OUT/$bin" 2>"$OUT/$bin.log"; then
            echo "FAIL $name O$opt: Forge build"; tail -20 "$OUT/$bin.log"; fail=1; continue
        fi
        run "$bin" > "$OUT/$bin.txt"
        if cmp -s "$OUT/$name-llvm.txt" "$OUT/$bin.txt"; then
            echo "ok   $name O$opt ($(wc -l < "$OUT/$bin.txt" | tr -d ' ') checks)"
        else
            echo "FAIL $name O$opt: output differs from LLVM"
            diff "$OUT/$name-llvm.txt" "$OUT/$bin.txt" | head -20
            fail=1
        fi
    done
done
exit $fail
