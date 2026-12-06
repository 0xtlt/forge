#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-plugin/scalar-f16}
TARGET=${TARGET:-}
OPTS=${OPTS:-0 3}
mkdir -p "$OUT"

TARGET_ARG=""
CLANG_ARCH=""
if [ -n "$TARGET" ]; then
    TARGET_ARG="--target=$TARGET"
    case "$TARGET" in
        x86_64-apple-darwin) CLANG_ARCH="-arch x86_64" ;;
        aarch64-apple-darwin) CLANG_ARCH="-arch arm64" ;;
    esac
fi

clang $CLANG_ARCH -O2 -c "$ROOT/tests/rust/scalar_f16_abi.c" -o "$OUT/abi.o"
for opt in $OPTS; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- --cfg forge "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 $TARGET_ARG -Copt-level="$opt" -Clink-arg="$OUT/abi.o" "$@" "$ROOT/tests/rust/scalar_f16.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    diff -u "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "scalar f16 ${TARGET:-host} O$opt: LLVM and Forge match"
done

# Bidirectional Rust ABI interop: LLVM lib <-> Forge main and Forge lib <-> LLVM main.
"$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 $TARGET_ARG -Copt-level=2 --crate-type=rlib --crate-name=scalar_f16_interop_lib \
    "$ROOT/tests/rust/scalar_f16_interop_lib.rs" -o "$OUT/libinterop_llvm.rlib"
"$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 $TARGET_ARG -Copt-level=2 --crate-type=rlib --crate-name=scalar_f16_interop_lib \
    "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/scalar_f16_interop_lib.rs" -o "$OUT/libinterop_forge.rlib"

"$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 $TARGET_ARG -Copt-level=2 \
    --extern scalar_f16_interop_lib="$OUT/libinterop_llvm.rlib" \
    "$ROOT/tests/rust/scalar_f16_interop_main.rs" -o "$OUT/interop-llvm-llvm"
"$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 $TARGET_ARG -Copt-level=2 \
    "-Zcodegen-backend=$PLUGIN" --extern scalar_f16_interop_lib="$OUT/libinterop_llvm.rlib" \
    "$ROOT/tests/rust/scalar_f16_interop_main.rs" -o "$OUT/interop-forge-llvm"
"$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 $TARGET_ARG -Copt-level=2 \
    --extern scalar_f16_interop_lib="$OUT/libinterop_forge.rlib" \
    "$ROOT/tests/rust/scalar_f16_interop_main.rs" -o "$OUT/interop-llvm-forge"

"$OUT/interop-llvm-llvm" > "$OUT/interop-llvm-llvm.txt"
"$OUT/interop-forge-llvm" > "$OUT/interop-forge-llvm.txt"
"$OUT/interop-llvm-forge" > "$OUT/interop-llvm-forge.txt"
diff -u "$OUT/interop-llvm-llvm.txt" "$OUT/interop-forge-llvm.txt"
diff -u "$OUT/interop-llvm-llvm.txt" "$OUT/interop-llvm-forge.txt"
echo "scalar f16 ${TARGET:-host} cross-ABI (LLVM<->Forge): OK"
