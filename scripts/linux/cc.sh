#!/bin/sh
# `cc` of the Linux container: rustc's linker for aarch64-unknown-linux-gnu
# (`-C linker=scripts/linux/cc.sh`) and the C compiler of the e2e tests.
exec "$(dirname "$0")/exec.sh" cc "$@"
