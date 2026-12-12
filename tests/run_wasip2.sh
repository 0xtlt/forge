#!/bin/sh
# WASI 0.2 end to end: the wasm32-wasip1 programs of tests/run_wasm.sh
# compiled by Forge for wasm32-wasip2, linked into components by the
# toolchain's wasm-component-ld and executed by wasmtime. Every program must
# print what its LLVM build prints.
#
#   tests/run_wasip2.sh                 # -O0 and -O3
#   OPTS=3 tests/run_wasip2.sh          # one level
#   SIZES=out.tsv tests/run_wasip2.sh   # also record the size of each component
#   WASIP2_REQUIRED=1 tests/run_wasip2.sh   # fail where it would skip
#
# Node's WASI does not load a component, so this needs `wasmtime`
# (https://wasmtime.dev) and the nightly's wasm32-wasip2 std
# (`rustup target add wasm32-wasip2`). Without either, nothing is run and the
# script says so. With `wasm-tools` on PATH, each component is validated and
# both backends must give it the same WIT world.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasip2}
TARGET=wasm32-wasip2
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
RUSTC="$RUSTC_BIN +${TOOLCHAIN:-nightly} --edition=2021 -Cpanic=abort -Cstrip=debuginfo"
# The WASI list of tests/run_wasm.sh.
WASI="$ROOT/tests/rust/arith.rs $ROOT/tests/rust/semantics.rs
$ROOT/tests/rust/regress.rs $ROOT/tests/rust/pointer_distance.rs $ROOT/tests/rust/wasm_edge.rs
$ROOT/tests/rust/wasm_simd.rs
$ROOT/bench/programs/binary_trees.rs:12 $ROOT/bench/programs/dyn_dispatch.rs:2000
$ROOT/bench/programs/fannkuch.rs:8 $ROOT/bench/programs/hashmap.rs:20000
$ROOT/bench/programs/mandelbrot.rs:200 $ROOT/bench/programs/matmul.rs:60
$ROOT/bench/programs/nbody.rs:20000 $ROOT/bench/programs/push_bytes.rs:2000
$ROOT/bench/programs/sieve.rs:200000 $ROOT/bench/programs/sort.rs:50000
$ROOT/bench/programs/spectral_norm.rs:100 $ROOT/bench/programs/strings.rs:2000"

# Nothing to run on this machine: say why, and succeed unless the caller
# counts on the run (CI).
skip() {
    if [ -n "${WASIP2_REQUIRED:-}" ]; then
        echo "wasip2: $1" >&2
        exit 1
    fi
    echo "wasip2: skipped, $1"
    exit 0
}
command -v wasmtime > /dev/null 2>&1 || skip "no \`wasmtime\` on PATH (https://wasmtime.dev)"
# shellcheck disable=SC2086
SYSROOT=$($RUSTC --print sysroot)
[ -d "$SYSROOT/lib/rustlib/$TARGET/lib" ] \
    || skip "the toolchain has no $TARGET std (rustup target add --toolchain ${TOOLCHAIN:-nightly} $TARGET)"
if [ ! -f "$PLUGIN" ]; then
    echo "wasip2: no Forge plugin at $PLUGIN (build it, or set PLUGIN)" >&2
    exit 1
fi
WASM_TOOLS=$(command -v wasm-tools || true)
[ -n "$WASM_TOOLS" ] || echo "wasip2: no \`wasm-tools\` on PATH, components are run but not validated"

rm -rf "$OUT"
mkdir -p "$OUT"
size() { wc -c < "$1" | tr -d ' '; }
# The eight bytes of a component's header: `\0asm`, version 0x0d, layer 1.
# A core module (version 1, layer 0) means the link went past
# wasm-component-ld.
header() { od -An -tx1 -N8 "$1" | tr -d ' \n'; }
total=0
for opt in ${OPTS:-0 3}; do
    for entry in ${PROGRAMS:-$WASI}; do
        src=${entry%%:*}
        arg=
        [ "$src" = "$entry" ] || arg=${entry#*:}
        name=$(basename "$src" .rs)
        for backend in llvm forge; do
            set --
            [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
            wasm="$OUT/$name-$backend-$opt.wasm"
            # shellcheck disable=SC2086
            $RUSTC -Awarnings --target "$TARGET" -Copt-level="$opt" "$@" "$src" -o "$wasm"
            if [ "$(header "$wasm")" != 0061736d0d000100 ]; then
                echo "$TARGET $name O$opt: the $backend build is not a component ($(header "$wasm"))" >&2
                exit 1
            fi
            [ -z "$WASM_TOOLS" ] || "$WASM_TOOLS" validate "$wasm"
            [ -z "$WASM_TOOLS" ] || "$WASM_TOOLS" component wit "$wasm" > "$OUT/$name-$backend-$opt.wit"
            # shellcheck disable=SC2086
            wasmtime run "$wasm" $arg > "$OUT/$name-$backend-$opt.txt"
        done
        cmp "$OUT/$name-llvm-$opt.txt" "$OUT/$name-forge-$opt.txt"
        [ -z "$WASM_TOOLS" ] || cmp "$OUT/$name-llvm-$opt.wit" "$OUT/$name-forge-$opt.wit"
        n=$(size "$OUT/$name-forge-$opt.wasm")
        total=$((total + n))
        [ -z "${SIZES:-}" ] || printf '%s\tO%s\t%s\n' "$name" "$opt" "$n" >> "$SIZES"
        echo "$TARGET $name O$opt: LLVM and Forge match ($n bytes)"
    done
done
# A component is not a module the post-link shrinker reads: an optimized
# link leaves it as linked, and says nothing. Without `-Awarnings`, which
# would hide the plugin's warnings.
set -- ${PROGRAMS:-$WASI}
src=${1%%:*}
# shellcheck disable=SC2086
$RUSTC --target "$TARGET" -Copt-level=3 "-Zcodegen-backend=$PLUGIN" "$src" -o "$OUT/quiet.wasm" 2> "$OUT/quiet.stderr" || {
    cat "$OUT/quiet.stderr" >&2
    exit 1
}
if grep -q "rustc_codegen_forge: not shrinking" "$OUT/quiet.stderr"; then
    echo "$TARGET $(basename "$src" .rs) O3: the plugin warns about the component it linked:" >&2
    grep "rustc_codegen_forge" "$OUT/quiet.stderr" >&2
    exit 1
fi
echo "wasip2: all programs match, $total bytes of Forge components"
[ -n "${KEEP:-}" ] || rm -rf "$OUT"
