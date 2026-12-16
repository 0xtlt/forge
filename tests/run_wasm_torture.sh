#!/bin/sh
# Differential torture on WebAssembly: every program of tests/rust_torture
# built for wasm32-wasip1 by LLVM (-Copt-level=2, the reference) and by Forge
# at each configuration of OPTS, run under Node's WASI
# (tests/wasm/run_wasi.mjs). Every Forge module must pass
# `WebAssembly.validate`, print the same bytes and exit with the same status
# (overflow checks on in both). A run that takes longer than TIMEOUT seconds
# fails (an infinite loop is a miscompile when LLVM's build finishes).
#
# A configuration is an opt level with optional suffixes:
#   +simd128  -Ctarget-feature=+simd128 (Forge's SIMD128 vectorizers)
#   +lto      FORGE_LTO=1 (whole-program mode)
#
#   tests/run_wasm_torture.sh                       # all programs, every configuration
#   OPTS="3+simd128" tests/run_wasm_torture.sh int loops
#
# wasm32-wasip1 has no threads and panics abort: atomic.rs skips its
# threaded check there, dynamic.rs its unwinding checks (both print a `skip`
# line instead, the same with both backends).
#
# Needs `node` and the nightly's wasm32-wasip1 std (`rustup target add wasm32-wasip1`).
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasm-torture}
OPTS=${OPTS:-0 2 3 s z 3+lto z+lto 3+simd128}
TIMEOUT=${TIMEOUT:-60}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
RUSTC="$HOME/.cargo/bin/rustc +${TOOLCHAIN:-nightly} --edition=2021 --target wasm32-wasip1 -Cdebuginfo=0 -Coverflow-checks=on"
export RUSTC_ICE=0
unset FORGE_LTO FORGE_BUILD_STD
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN (cargo build --release -p rustc_codegen_forge --target-dir target-plugin)"; exit 2; }
rm -rf "$OUT"
mkdir -p "$OUT"
names=${*:-$(cd "$ROOT/tests/rust_torture" && ls *.rs | grep -v '^common\.rs$' | sed 's/\.rs$//')}
fail=0
# Runs a module; prints its standard output and exit status, or `timeout`
# (standard error, with a trap's stack trace naming the module, goes to .err).
run() {
    perl -e 'alarm shift; exec @ARGV or exit 127' "$TIMEOUT" \
        node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$1" > "$1.out" 2> "$1.err"
    status=$?
    # SIGALRM (142): the module ran past TIMEOUT.
    if [ "$status" = 142 ]; then echo timeout; return; fi
    cat "$1.out"
    echo "exit $status"
}
validate() {
    node --no-warnings -e 'const fs=require("fs");process.exit(WebAssembly.validate(fs.readFileSync(process.argv[1]))?0:1)' "$1"
}
for name in $names; do
    src="$ROOT/tests/rust_torture/$name.rs"
    if ! $RUSTC -Copt-level=2 "$src" -o "$OUT/$name-llvm.wasm" 2>"$OUT/$name-llvm.log"; then
        echo "FAIL $name: LLVM build"; cat "$OUT/$name-llvm.log"; fail=1; continue
    fi
    run "$OUT/$name-llvm.wasm" > "$OUT/$name-llvm.txt"
    for cfg in $OPTS; do
        opt=${cfg%%+*}
        set --
        lto=
        case $cfg in *+simd128*) set -- -Ctarget-feature=+simd128 ;; esac
        case $cfg in *+lto*) lto=1 ;; esac
        bin="$OUT/$name-forge$cfg.wasm"
        if ! env ${lto:+FORGE_LTO=1} $RUSTC -Zcodegen-backend="$PLUGIN" -Copt-level="$opt" "$@" "$src" -o "$bin" 2>"$bin.log"; then
            echo "FAIL $name O$cfg: Forge build"; tail -20 "$bin.log"; fail=1; continue
        fi
        if ! validate "$bin"; then
            echo "FAIL $name O$cfg: WebAssembly.validate rejects the module"; fail=1; continue
        fi
        run "$bin" > "$bin.txt"
        if cmp -s "$OUT/$name-llvm.txt" "$bin.txt"; then
            echo "ok   $name O$cfg ($(wc -l < "$bin.txt" | tr -d ' ') checks)"
        else
            echo "FAIL $name O$cfg: output differs from LLVM"
            diff "$OUT/$name-llvm.txt" "$bin.txt" | head -20
            fail=1
        fi
    done
done
[ "$fail" = 1 ] || [ -n "${KEEP:-}" ] || rm -rf "$OUT"
exit $fail
