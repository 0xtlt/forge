#!/bin/sh
# panic=unwind: every program of tests/rust_unwind built by LLVM (reference)
# and by Forge at each OPTS level must print the same and exit the same.
# `harness.rs` is built with `--test` (libtest catches the panics).
#
#   tests/run_unwind.sh                 # all programs, -Copt-level 0 1 2 3
#   OPTS="3" tests/run_unwind.sh drop_order
#   FORGE_VERIFY_EACH_PASS=1 tests/run_unwind.sh
#   TARGET=aarch64-unknown-linux-gnu tests/run_unwind.sh   # links and runs in the container (scripts/linux)
#   TARGET=x86_64-apple-darwin tests/run_unwind.sh         # runs under Rosetta 2
#   SYSROOT=dir tests/run_unwind.sh     # Forge's builds link the std of scripts/forge-sysroot.sh
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/bench/out/unwind}
OPTS=${OPTS:-0 1 2 3}
RUSTC="$HOME/.cargo/bin/rustc +$TOOLCHAIN --edition=2021"
RUNNER=
case "$TARGET" in
*-apple-darwin)
    # Another Darwin architecture: the host links, and runs it (x86_64
    # under Rosetta 2).
    RUSTC="$RUSTC --target $TARGET"
    [ "$OUT" = "$ROOT/bench/out/unwind" ] && OUT="$ROOT/bench/out/unwind-$TARGET"
    TARGET=
    ;;
esac
if [ -n "$TARGET" ]; then
    # Cross-compiled: the container links and runs, so OUT must be inside
    # the repository (the container mounts it).
    . "$ROOT/scripts/linux/env.sh"
    RUSTC="$RUSTC --target $TARGET -Clinker=$FORGE_LINUX_CC"
    RUNNER=$FORGE_LINUX_RUN
    [ "$OUT" = "$ROOT/bench/out/unwind" ] && OUT="$ROOT/target-linux/unwind"
fi
export RUSTC_ICE=0
mkdir -p "$OUT"
names=${*:-$(cd "$ROOT/tests/rust_unwind" && ls *.rs | sed 's/\.rs$//')}
fail=0
# Runs a binary; stdout, stderr and the exit status, with the binary's own
# name, the harness timing and thread ids normalized. In the container
# stdout and stderr are merged there: docker forwards two streams in no
# particular order.
norm() {
    sed -e "s/$1/BIN/g" -e 's/finished in [0-9.]*s/finished in Ts/' -e "s/' ([0-9]*) panicked/' (TID) panicked/"
}
run() {
    if [ -n "$RUNNER" ]; then
        (cd "$OUT" && $RUNNER sh -c '"$@" 2>&1' sh "./$1" $2; echo "exit $?") 2>/dev/null | norm "$1"
    else
        (cd "$OUT" && "./$1" $2 2>&1; echo "exit $?") 2>/dev/null | norm "$1"
    fi
}
for name in $names; do
    src="$ROOT/tests/rust_unwind/$name.rs"
    flags=""
    args=""
    if [ "$name" = harness ]; then
        flags="--test"
        args="--test-threads=1"
    fi
    if [ "$name" = two_promises ]; then
        # Or rustc puts all of it in one, and the optimizer sees through it.
        flags="-Ccodegen-units=16"
    fi
    for o in $OPTS; do
        ref=$o
        # From O1 on, LLVM drops the unwind entry of the call to the `extern "C"` function: the panic then aborts before any destructor runs.
        [ "$name" = extern_c_abort ] && ref=0
        if ! $RUSTC -Copt-level=$ref $flags "$src" -o "$OUT/$name.llvm$o" 2>"$OUT/$name.llvm$o.err"; then
            echo "$name O$o: LLVM build failed"
            tail -5 "$OUT/$name.llvm$o.err"
            fail=1
            continue
        fi
        if ! $RUSTC ${SYSROOT:+--sysroot "$SYSROOT"} -Zcodegen-backend="$PLUGIN" -Copt-level=$o $flags "$src" -o "$OUT/$name.forge$o" 2>"$OUT/$name.forge$o.err"; then
            echo "$name O$o: Forge build FAILED"
            grep -m3 -A2 'panicked at\|^error\|forge-opt:' "$OUT/$name.forge$o.err" | cut -c1-1500
            fail=1
            continue
        fi
        run "$name.llvm$o" "$args" >"$OUT/$name.llvm$o.txt"
        run "$name.forge$o" "$args" >"$OUT/$name.forge$o.txt"
        if cmp -s "$OUT/$name.llvm$o.txt" "$OUT/$name.forge$o.txt"; then
            echo "$name O$o: OK ($(wc -l <"$OUT/$name.llvm$o.txt" | tr -d ' ') lines match)"
        else
            echo "$name O$o: MISMATCH"
            diff "$OUT/$name.llvm$o.txt" "$OUT/$name.forge$o.txt" | head -20
            fail=1
        fi
    done
done
exit $fail
