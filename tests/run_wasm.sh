#!/bin/sh
# WebAssembly end to end: real Rust programs compiled by Forge for
# wasm32-wasip1 and wasm32-unknown-unknown, linked by rust-lld and executed
# in Node. Every program must print what its LLVM build prints.
#
#   tests/run_wasm.sh                 # -O0 and -O3
#   OPTS=3 tests/run_wasm.sh          # one level
#   SIZES=out.tsv tests/run_wasm.sh   # also record the size of each module
#
# Without `-Ctarget-feature=+simd128` Forge's modules must hold no SIMD128
# instruction. At -O2/-O3 a few programs are also built with `+simd128`
# (vectorized: SIMD128 instructions, same output) and `-simd128` (none).
#
# Needs `node` and the nightly's wasm32-wasip1 / wasm32-unknown-unknown std
# (`rustup target add wasm32-wasip1 wasm32-unknown-unknown`).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasm}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
if [ -z "${RUSTC_BIN:-}" ]; then
    RUSTC_BIN="$HOME/.cargo/bin/rustc"
    if [ ! -x "$RUSTC_BIN" ]; then RUSTC_BIN=$(command -v rustc); fi
fi
RUSTC="$RUSTC_BIN +${TOOLCHAIN:-nightly} --edition=2021 -Cpanic=abort -Cstrip=debuginfo -Awarnings"
WASI="$ROOT/tests/rust/arith.rs $ROOT/tests/rust/semantics.rs
$ROOT/tests/rust/regress.rs $ROOT/tests/rust/pointer_distance.rs $ROOT/tests/rust/wasm_edge.rs
$ROOT/tests/rust/wasm_simd.rs
$ROOT/bench/programs/binary_trees.rs:12 $ROOT/bench/programs/dyn_dispatch.rs:2000
$ROOT/bench/programs/fannkuch.rs:8 $ROOT/bench/programs/hashmap.rs:20000
$ROOT/bench/programs/mandelbrot.rs:200 $ROOT/bench/programs/matmul.rs:60
$ROOT/bench/programs/nbody.rs:20000 $ROOT/bench/programs/push_bytes.rs:2000
$ROOT/bench/programs/sieve.rs:200000 $ROOT/bench/programs/sort.rs:50000
$ROOT/bench/programs/spectral_norm.rs:100 $ROOT/bench/programs/strings.rs:2000"
size() { wc -c < "$1" | tr -d ' '; }
simd_ops() { node --no-warnings "$ROOT/tests/wasm/simd_ops.mjs" "$1"; }
SIMD_PROGRAMS="$ROOT/tests/rust/wasm_simd.rs $ROOT/bench/programs/matmul.rs:60 $ROOT/bench/programs/nbody.rs:20000"

# Every case owns both compilers' outputs. Only the parent appends SIZES.
wasi() {
    src=${entry%%:*}
    arg=
    [ "$src" = "$entry" ] || arg=${entry#*:}
    name=$(basename "$src" .rs)$feature
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        [ -z "$feature" ] || set -- "$@" "-Ctarget-feature=$feature"
        # shellcheck disable=SC2086
        $RUSTC --target wasm32-wasip1 -Copt-level="$opt" "$@" "$src" -o "$OUT/$name-$backend-$opt.wasm"
        # shellcheck disable=SC2086
        node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$OUT/$name-$backend-$opt.wasm" $arg > "$OUT/$name-$backend-$opt.txt"
    done
    cmp "$OUT/$name-llvm-$opt.txt" "$OUT/$name-forge-$opt.txt"
    v=$(simd_ops "$OUT/$name-forge-$opt.wasm")
    if [ "$feature" = +simd128 ]; then
        if [ "$v" = 0 ]; then
            echo "wasm32-wasip1 $name O$opt: not vectorized with +simd128" >&2
            exit 1
        fi
    elif [ "$v" != 0 ]; then
        echo "wasm32-wasip1 $name O$opt: $v SIMD128 instructions without +simd128" >&2
        exit 1
    fi
    if [ -z "$feature" ]; then
        n=$(size "$OUT/$name-forge-$opt.wasm")
        printf '%s\tO%s\t%s\n' "$name" "$opt" "$n" > "$OUT/size"
        echo "wasm32-wasip1 $name O$opt: LLVM and Forge match ($n bytes)"
    else
        echo "wasm32-wasip1 $name O$opt: LLVM and Forge match ($v SIMD128 instructions)"
    fi
}

exports() {
    # The same exported functions and arguments in both builds, traps included.
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        $RUSTC --target wasm32-unknown-unknown --crate-type=cdylib -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/wasm_exports.rs" -o "$OUT/exports-$backend-$opt.wasm"
    done
    node --no-warnings "$ROOT/tests/wasm/diff_exports.mjs" "$OUT/exports-llvm-$opt.wasm" "$OUT/exports-forge-$opt.wasm"
    n=$(size "$OUT/exports-forge-$opt.wasm")
    printf 'exports\tO%s\t%s\n' "$opt" "$n" > "$OUT/size"
    echo "wasm32-unknown-unknown exports O$opt: LLVM and Forge match ($n bytes)"
}

bin_main() {
    # wasm-bindgen requires LLVM's (i32, i32) -> i32 signature in both modes.
    $RUSTC --target wasm32-unknown-unknown -Copt-level="$opt" \
        "$ROOT/tests/rust/wasm_bin_main.rs" -o "$OUT/bin-main-llvm-$opt.wasm"
    FORGE_LTO=0 $RUSTC --target wasm32-unknown-unknown -Copt-level="$opt" "-Zcodegen-backend=$PLUGIN" \
        "$ROOT/tests/rust/wasm_bin_main.rs" -o "$OUT/bin-main-forge-$opt.wasm"
    FORGE_LTO=1 $RUSTC --target wasm32-unknown-unknown -Copt-level="$opt" "-Zcodegen-backend=$PLUGIN" \
        "$ROOT/tests/rust/wasm_bin_main.rs" -o "$OUT/bin-main-forge-lto-$opt.wasm"
    node --no-warnings "$ROOT/tests/wasm/check_bin_main.mjs" \
        "$OUT/bin-main-llvm-$opt.wasm" \
        "$OUT/bin-main-forge-$opt.wasm" \
        "$OUT/bin-main-forge-lto-$opt.wasm"
    echo "wasm32-unknown-unknown bin main O$opt: LLVM, Forge (FORGE_LTO=0), and Forge (FORGE_LTO=1) export (i32, i32) -> i32"
}

if [ "${1:-}" = --case ]; then
    # xargs stops scheduling on exit 255. Normalize a failed child to 1.
    trap 'exit 1' EXIT
    OUT="$OUT/$2"
    opt=$3
    entry=$4
    feature=$5
    [ "$feature" = - ] && feature=
    exec > "$OUT/log" 2>&1
    case $entry in
        exports) exports ;;
        bin-main) bin_main ;;
        *) wasi ;;
    esac
    touch "$OUT/passed"
    trap - EXIT
    exit 0
fi

rm -rf "$OUT"
mkdir -p "$OUT"
export OUT
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 3)}
case $JOBS in ''|*[!0-9]*|0) JOBS=3 ;; esac
count=0
queue() {
    count=$((count + 1))
    mkdir "$OUT/$count"
    printf 'wasm %s O%s %s\n' "$1" "$opt" "$2" > "$OUT/$count/name"
    # BSD xargs -0 skips empty fields. Keep four arguments per case.
    printf '%s\0%s\0%s\0%s\0' "$count" "$opt" "$1" "${2:--}" >> "$OUT/tasks"
}
for opt in ${OPTS:-0 3}; do
    for entry in ${PROGRAMS:-$WASI} exports bin-main; do queue "$entry" ""; done
    case $opt in 2 | 3) ;; *) continue ;; esac
    for feature in +simd128 -simd128; do
        for entry in $SIMD_PROGRAMS; do queue "$entry" "$feature"; done
    done
done

failed=0
xargs -0 -n 4 -P "$JOBS" sh "$0" --case < "$OUT/tasks" || failed=1
i=0
total=0
while [ "$i" -lt "$count" ]; do
    i=$((i + 1))
    dir=$OUT/$i
    if [ ! -f "$dir/passed" ]; then
        echo "FAIL  $(cat "$dir/name")" >&2
        failed=1
    elif [ -f "$dir/size" ]; then
        n=$(cut -f3 "$dir/size")
        total=$((total + n))
        [ -z "${SIZES:-}" ] || cat "$dir/size" >> "$SIZES"
    fi
    if [ -f "$dir/log" ]; then cat "$dir/log"; fi
done
[ "$failed" = 0 ] || exit 1
echo "wasm: all programs match, $total bytes of Forge modules"
[ -n "${KEEP:-}" ] || rm -rf "$OUT"
