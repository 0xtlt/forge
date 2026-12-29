#!/bin/sh
# One-shot Linux ABI checks. Run with a path to the restored source checkout.
set -eu
[ "$#" -eq 1 ] || { echo "usage: $0 SOURCE_ROOT" >&2; exit 2; }
src=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "$1" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
export CARGO_BUILD_JOBS=2 GOMAXPROCS=2 GOCACHE="$tmp/go" GOTOOLCHAIN=local
export BLOOD_THREADS=2 BLOOD_JOBS=2 BLOOD_RELEASE_CC=clang BLOOD_CC=clang
export ZIG_GLOBAL_CACHE_DIR="$tmp/global" ZIG_LOCAL_CACHE_DIR="$tmp/local"
cd "$repo"
cargo build --locked --release --target-dir "$tmp/target" -p forge-std-json
lib="$tmp/target/release"
inc="$repo/crates/forge-std-json/include"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$tmp"
export HOME="$tmp/home" XDG_CACHE_HOME="$tmp/cache" TMPDIR="$tmp/scratch"
mkdir "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"
go version
CGO_ENABLED=1 CGO_CFLAGS="-I$inc" CGO_LDFLAGS="-L$lib -lforge_std_json" \
    go build -p 2 -o test-go "$src/roundtrip.go"
./test-go
swiftc --version
swiftc -j 2 -module-cache-path "$tmp/modules" -import-objc-header "$inc/forge_std_json.h" \
    -L "$lib" -lforge_std_json "$src/roundtrip.swift" -o test-swift
./test-swift
zig version
zig build-exe "$src/roundtrip.zig" -j2 -O ReleaseSafe -lc -I"$inc" \
    -L"$lib" -lforge_std_json -femit-bin=test-zig
./test-zig
cp -R "$src/blood" project
cd project
mkdir lib include
cp "$lib/libforge_std_json.so" lib/
cp "$inc/forge_std_json.h" include/
blood --version
clang --version
blood --db "$tmp/db" build --release --opt 3 -o "$tmp/test-blood"
"$tmp/test-blood"
echo "Blood OK"
