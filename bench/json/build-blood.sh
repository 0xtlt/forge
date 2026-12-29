#!/bin/sh
# Build the comparison program on Linux x86-64. Only the executable survives.
set -eu
if [ "$#" != 1 ]; then
    echo "usage: $0 OUTPUT" >&2
    exit 2
fi
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
dest=$(realpath -m "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
mkdir "$tmp/cli" "$tmp/project"
cp "$root"/blood/*.blood "$tmp/project/"
release=https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-linux-x86_64.tar.gz
if [ -n "${BLOOD_ARCHIVE:-}" ]; then
    cp "$BLOOD_ARCHIVE" "$tmp/blood.tar.gz"
else
    curl -fsSL --retry 2 -o "$tmp/blood.tar.gz" "$release"
fi
cd "$tmp"
digest=0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84
printf '%s  blood.tar.gz\n' "$digest" | sha256sum --check
tar xzf blood.tar.gz -C cli
export PATH="$tmp/cli:$PATH"
export BLOOD_THREADS=2 BLOOD_JOBS=2 BLOOD_RELEASE_CC=clang BLOOD_CC=clang
export HOME="$tmp/home" XDG_CACHE_HOME="$tmp/cache" TMPDIR="$tmp/tmp"
mkdir "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"
cd project
blood --version
clang --version
blood --db "$tmp/db" build --release --opt 3 -o "$dest"
