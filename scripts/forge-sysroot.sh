#!/bin/sh
# The standard library compiled by Forge, laid out as a sysroot:
#
#   scripts/forge-sysroot.sh OUT [unwind|abort]     # default: unwind
#   rustc --sysroot OUT -Zcodegen-backend=$PLUGIN ...
#   SYSROOT=OUT tests/run_unwind.sh
#   bench/run.py --dir tests/rust --sysroot OUT
#
# `cargo -Zbuild-std` (needs the `rust-src` component) builds std, test and
# proc_macro for $TARGET (default: the host) with the plugin; the rlibs and
# their metadata are copied to OUT/lib/rustlib/$TARGET/lib.
#
# The whole sysroot has one panic strategy, panic_abort included: programs
# built with `-Cpanic=abort` (bench/run.py) need the `abort` one, the others
# (tests/run_unwind.sh) the `unwind` one.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${1:?usage: forge-sysroot.sh OUT [unwind|abort]}
PANIC=${2:-unwind}
# The nightly the plugin is built with: it loads into no other rustc.
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
TOOLCHAIN=${TOOLCHAIN:-nightly-2026-11-13}
CARGO="$HOME/.cargo/bin/cargo +$TOOLCHAIN"
HOST=$("$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" -vV | sed -n 's/^host: //p')
TARGET=${TARGET:-$HOST}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
B="$OUT/.build"
mkdir -p "$B/proj/src"
cat >"$B/proj/Cargo.toml" <<EOF
[package]
name = "forge-sysroot"
version = "0.0.0"
edition = "2021"

[profile.release]
panic = "$PANIC"

[workspace]
EOF
echo 'fn main() {}' >"$B/proj/src/main.rs"
(cd "$B/proj" && RUSTFLAGS="-Zcodegen-backend=$PLUGIN" $CARGO build -q --release \
    -Zbuild-std=std,panic_unwind,panic_abort,test,proc_macro --target "$TARGET" --target-dir "$B/target")
LIB="$OUT/lib/rustlib/$TARGET/lib"
rm -rf "$LIB"
mkdir -p "$LIB"
find "$B/target/$TARGET/release" \( -name 'lib*.rlib' -o -name 'lib*.rmeta' \) -exec cp {} "$LIB/" \;
rm -rf "$B"
echo "$OUT: $(ls "$LIB" | grep -c '\.rlib$') crates for $TARGET (panic=$PANIC)"
