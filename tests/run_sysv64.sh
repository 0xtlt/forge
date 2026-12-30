#!/bin/sh
# Direct/indirect Rust <-> C interoperability for the explicit SysV64 ABI.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/sysv64}
TARGET=${TARGET:-x86_64-apple-darwin}
OPTS=${OPTS:-0 1 2 3}
mkdir -p "$OUT"
case "$TARGET" in
    *-apple-*) set -- -target "$TARGET" ;;
    *) set -- ;;
esac
${CC:-cc} "$@" -c "$ROOT/tests/interop/sysv64.c" -o "$OUT/helper.o"
for opt in $OPTS; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" +$TOOLCHAIN --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            -Clink-arg="$OUT/helper.o" "$ROOT/tests/interop/sysv64.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "explicit SysV64 $TARGET O$opt: LLVM and Forge match"
done
