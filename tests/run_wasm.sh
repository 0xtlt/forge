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
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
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
rm -rf "$OUT"
mkdir -p "$OUT"
size() { wc -c < "$1" | tr -d ' '; }
simd_ops() { node --no-warnings "$ROOT/tests/wasm/simd_ops.mjs" "$1"; }
SIMD_PROGRAMS="$ROOT/tests/rust/wasm_simd.rs $ROOT/bench/programs/matmul.rs:60 $ROOT/bench/programs/nbody.rs:20000"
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
            # shellcheck disable=SC2086
            $RUSTC --target wasm32-wasip1 -Copt-level="$opt" "$@" "$src" -o "$OUT/$name-$backend-$opt.wasm"
            # shellcheck disable=SC2086
            node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$OUT/$name-$backend-$opt.wasm" $arg > "$OUT/$name-$backend-$opt.txt"
        done
        cmp "$OUT/$name-llvm-$opt.txt" "$OUT/$name-forge-$opt.txt"
        v=$(simd_ops "$OUT/$name-forge-$opt.wasm")
        if [ "$v" != 0 ]; then
            echo "wasm32-wasip1 $name O$opt: $v SIMD128 instructions without +simd128" >&2
            exit 1
        fi
        n=$(size "$OUT/$name-forge-$opt.wasm")
        total=$((total + n))
        [ -z "${SIZES:-}" ] || printf '%s\tO%s\t%s\n' "$name" "$opt" "$n" >> "$SIZES"
        echo "wasm32-wasip1 $name O$opt: LLVM and Forge match ($n bytes)"
    done
    # wasm32-unknown-unknown: a cdylib whose exports are called from JavaScript
    # with the same arguments in both builds, traps included.
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        $RUSTC --target wasm32-unknown-unknown --crate-type=cdylib -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/wasm_exports.rs" -o "$OUT/exports-$backend-$opt.wasm"
    done
    node --no-warnings "$ROOT/tests/wasm/diff_exports.mjs" "$OUT/exports-llvm-$opt.wasm" "$OUT/exports-forge-$opt.wasm"
    n=$(size "$OUT/exports-forge-$opt.wasm")
    total=$((total + n))
    [ -z "${SIZES:-}" ] || printf '%s\tO%s\t%s\n' exports "$opt" "$n" >> "$SIZES"
    echo "wasm32-unknown-unknown exports O$opt: LLVM and Forge match ($n bytes)"
    # wasm32-unknown-unknown bin crate: exported `main` must carry `(i32, i32) -> i32`
    # matching LLVM (both default/FORGE_LTO=0 and FORGE_LTO=1) so wasm-bindgen invokes it.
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
    # `-Ctarget-feature=±simd128`: `cfg(target_feature = "simd128")` (printed
    # by wasm_simd.rs) and the vectorizers follow it.
    case $opt in 2 | 3) ;; *) continue ;; esac
    for feature in +simd128 -simd128; do
        for entry in $SIMD_PROGRAMS; do
            src=${entry%%:*}
            arg=
            [ "$src" = "$entry" ] || arg=${entry#*:}
            name=$(basename "$src" .rs)$feature
            for backend in llvm forge; do
                set --
                [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
                # shellcheck disable=SC2086
                $RUSTC --target wasm32-wasip1 -Copt-level="$opt" -Ctarget-feature="$feature" "$@" "$src" -o "$OUT/$name-$backend-$opt.wasm"
                # shellcheck disable=SC2086
                node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$OUT/$name-$backend-$opt.wasm" $arg > "$OUT/$name-$backend-$opt.txt"
            done
            cmp "$OUT/$name-llvm-$opt.txt" "$OUT/$name-forge-$opt.txt"
            v=$(simd_ops "$OUT/$name-forge-$opt.wasm")
            if [ "$feature" = -simd128 ] && [ "$v" != 0 ]; then
                echo "wasm32-wasip1 $name O$opt: $v SIMD128 instructions with -simd128" >&2
                exit 1
            fi
            if [ "$feature" = +simd128 ] && [ "$v" = 0 ]; then
                echo "wasm32-wasip1 $name O$opt: not vectorized with +simd128" >&2
                exit 1
            fi
            echo "wasm32-wasip1 $name O$opt: LLVM and Forge match ($v SIMD128 instructions)"
        done
    done
done
echo "wasm: all programs match, $total bytes of Forge modules"
[ -n "${KEEP:-}" ] || rm -rf "$OUT"
