#!/bin/sh
# Runs the IR end-to-end tests (crates/forge/tests) for aarch64 Linux, or
# x86_64 Linux with FORGE_LINUX_ARCH=amd64: the objects are written on the
# host, linked with a C driver and run in the container. Extra arguments go
# to `cargo test`.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
"$HERE/container.sh" up >/dev/null
case "${FORGE_LINUX_ARCH:-arm64}" in
amd64) export FORGE_TEST_TRIPLE=x86_64-unknown-linux-gnu ;;
*) export FORGE_TEST_TRIPLE=aarch64-unknown-linux-gnu ;;
esac
export FORGE_TEST_CC="$HERE/cc.sh" FORGE_TEST_CXX="$HERE/c++.sh" FORGE_TEST_RUNNER="$HERE/exec.sh"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target-tests}"
cd "$ROOT"
exec "$HOME/.cargo/bin/cargo" +nightly test -q --release -p forge "$@"
