#!/bin/sh
# CI's cargo: a released Forge, so the build store carries what did not
# change from one run to the next.
#
#   scripts/ci/forge.sh [+toolchain] build|test|clippy|nextest ... [cargo args]
#
# Environment:
#   CI_FORGE_HOME   the unpacked release (bin/forge, backend/)
#   CI_FORGE_STORE  the store the runs share
#
# The release only stands in for cargo and adds the store: `--llvm` keeps
# rustc's own code generation, so what is tested is this checkout, compiled
# the way plain cargo compiles it. The programs cargo starts (`test`, `run`)
# go through clean_env.rs, which takes Forge's variables back out: the tests
# see the environment plain cargo gives them, never the release's.
#
# Without a release at CI_FORGE_HOME, this is plain cargo.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)

# Forge hashes unrecognized FORGE_* variables. Only test processes need
# these settings, even when the release download fell back to plain Cargo.
if [ -n "${FORGE_TOOLCHAIN:-}" ]; then export CI_FORGE_TOOLCHAIN="$FORGE_TOOLCHAIN"; fi
if [ -n "${FORGE_BACKEND:-}" ]; then export CI_FORGE_BACKEND="$FORGE_BACKEND"; fi
if [ -n "${FORGE_STABLE_TOOLCHAIN:-}" ]; then export CI_FORGE_STABLE_TOOLCHAIN="$FORGE_STABLE_TOOLCHAIN"; fi
if [ -n "${FORGE_STABLE_BACKEND:-}" ]; then export CI_FORGE_STABLE_BACKEND="$FORGE_STABLE_BACKEND"; fi
if [ -n "${FORGE_TEST_TRIPLE:-}" ]; then export CI_FORGE_TEST_TRIPLE="$FORGE_TEST_TRIPLE"; fi
if [ -n "${FORGE_TEST_CC:-}" ]; then export CI_FORGE_TEST_CC="$FORGE_TEST_CC"; fi
if [ -n "${FORGE_TEST_CXX:-}" ]; then export CI_FORGE_TEST_CXX="$FORGE_TEST_CXX"; fi
if [ -n "${FORGE_BLOOD_BIN:-}" ]; then export CI_FORGE_BLOOD_BIN="${CI_FORGE_BLOOD_BIN:-$FORGE_BLOOD_BIN}"; fi
unset FORGE_TOOLCHAIN FORGE_BACKEND FORGE_STABLE_TOOLCHAIN FORGE_STABLE_BACKEND
unset FORGE_TEST_TRIPLE FORGE_TEST_CC FORGE_TEST_CXX FORGE_BLOOD_BIN

toolchain=
case "${1:-}" in
    +*) toolchain=$1; shift ;;
esac

suffix=
tools=${RUNNER_TEMP:-$ROOT/target}/ci-tools
case "${RUNNER_OS:-}" in
    Windows) suffix=.exe; tools=$(cygpath -m "$tools") ;;
esac
mkdir -p "$tools"
compile() {
    src="$ROOT/scripts/ci/$1.rs"
    if [ ! -x "$2" ] || [ -n "$(find "$src" -newer "$2")" ]; then
        rustc --edition 2024 "$src" -o "$2.tmp$$$suffix"
        mv -f "$2.tmp$$$suffix" "$2"
    fi
}
host=$(rustc -vV | sed -n 's/^host: //p' | tr -d '\r')
[ -n "$host" ] || { echo "ci/forge.sh: rustc -vV names no host" >&2; exit 1; }
runner=$tools/clean-env$suffix
compile clean_env "$runner"
CI_FORGE_RUNNER_VAR=CARGO_TARGET_$(printf '%s' "$host" | tr 'abcdefghijklmnopqrstuvwxyz.-' 'ABCDEFGHIJKLMNOPQRSTUVWXYZ__')_RUNNER
export CI_FORGE_RUNNER_VAR
export "$CI_FORGE_RUNNER_VAR=$runner"

if [ -z "${CI_FORGE_HOME:-}" ] || [ ! -x "$CI_FORGE_HOME/bin/forge$suffix" ]; then
    # Archive consumers need only Cargo and the runtime environment.
    # shellcheck disable=SC2086
    exec cargo $toolchain "$@"
fi
: "${CI_FORGE_STORE:?CI_FORGE_STORE is not set}"

# The rustup proxy sets both for a plain `cargo`; Forge starts the
# toolchain's cargo itself.
CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}
if [ "$suffix" = .exe ]; then
    CARGO_HOME=$(cygpath -m "$CARGO_HOME")
    RUSTUP_HOME=$(cygpath -m "$RUSTUP_HOME")
fi
export CARGO_HOME RUSTUP_HOME

if [ "$1" = nextest ]; then
    if [ "$2" = run ]; then
        for arg in "$@"; do
            case "$arg" in --archive-file|--archive-file=*) exec cargo "$@" ;; esac
        done
    fi
    proxy=$tools/nextest-cargo$suffix
    compile nextest_cargo "$proxy"
    # Starting nextest directly keeps our CARGO proxy but bypasses rustup's
    # cargo proxy. Keep its toolchain for tests that run Cargo in a temp dir,
    # where rustc would otherwise pick rustup's default.
    if [ -n "$toolchain" ]; then
        export RUSTUP_TOOLCHAIN="${toolchain#+}"
    elif [ -z "${RUSTUP_TOOLCHAIN:-}" ] && active=$(rustup show active-toolchain 2>/dev/null); then
        export RUSTUP_TOOLCHAIN="${active%% *}"
    fi
    CARGO="$proxy" exec cargo-nextest "$@"
fi
CI_FORGE_PATH=$PATH
if [ "$suffix" = .exe ]; then CI_FORGE_PATH=$(cygpath -wp "$PATH"); fi
export CI_FORGE_PATH
FORGE_HOME=$CI_FORGE_HOME
FORGE_STORE=$CI_FORGE_STORE
# No CPU budget to share: a runner has one build. The scheduler hands each
# rustc its threads a few at a time, and the large test crates that are left
# once the store has answered for the libraries need all the cores at once.
FORGE_SCHEDULER=0
export FORGE_HOME FORGE_STORE FORGE_SCHEDULER
# shellcheck disable=SC2086 # empty or one word
exec "$CI_FORGE_HOME/bin/forge$suffix" $toolchain --llvm "$@"
