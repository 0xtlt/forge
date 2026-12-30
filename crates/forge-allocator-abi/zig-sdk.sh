#!/bin/sh
# Package the allocator without rustc's bundled compiler_builtins. Zig links
# its own compiler-rt, including the integer helpers used by its standard library.
set -eu
case ${1:-standard} in
    standard) features=staticlib ;;
    hardened) features=staticlib,hardened ;;
    *) echo "usage: $0 [standard|hardened]" >&2; exit 2 ;;
esac

out=${CARGO_TARGET_DIR:-target}/release
mkdir -p "$out"
tmp=$(mktemp -d "$out/forge-alloc.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
tmp=$(cd "$tmp" && pwd)
"${CARGO:-cargo}" rustc --manifest-path "$(dirname "$0")/Cargo.toml" --lib \
    --crate-type staticlib --features "$features" --release \
    --config "profile.release.panic='abort'" --config "profile.release.lto='fat'" \
    --config "profile.release.codegen-units=1" -- --emit=obj="$tmp/forge_alloc.o"
"${FORGE_ZIG_BIN:-zig}" ar rcs "$tmp/libforge_alloc.a" "$tmp/forge_alloc.o"
mv "$tmp/libforge_alloc.a" "$out/libforge_alloc.a"
