#!/bin/sh
# GFNI intrinsics against a scalar model. Both LLVM and Forge lower 128-, 256-
# and 512-bit GFNI natively (legacy SSE, VEX, and EVEX), so the binaries run
# the native paths when the CPU has GFNI; Forge's FORGE_NO_V512=1 build uses
# the exact scalar fallback for 512-bit (--emulated on GFNI CPUs without
# AVX-512F).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-gfni}
TARGET=${TARGET:-x86_64-apple-darwin}
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"
zmm=
if host_has gfni avx512f; then
    zmm=--emulated
fi
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_gfni.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_gfni.rs" -o "$OUT/forge-$opt"
    FORGE_NO_V512=1 FORGE_NO_NATIVE_GFNI_VNNI=1 "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_gfni.rs" -o "$OUT/forge-nov512-$opt"
    llvm_out=$("$OUT/llvm-$opt")
    # shellcheck disable=SC2086 # $zmm is empty or one word
    forge_out=$("$OUT/forge-$opt" $zmm)
    nov512_out=$("$OUT/forge-nov512-$opt" --emulated)
    echo "GFNI $TARGET O$opt: LLVM $llvm_out, Forge $forge_out, Forge without V512 $nov512_out"
done
