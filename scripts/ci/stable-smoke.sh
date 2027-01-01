#!/usr/bin/env bash
set -euo pipefail
FORGE_HOME=$(mktemp -d)
export FORGE_HOME FORGE_STORE="$FORGE_HOME/store"
trap 'rm -rf "$FORGE_HOME"' EXIT
target/release/forge setup --backend "$1"
(cd "$FORGE_HOME" && PATH="$FORGE_HOME/bin:$PATH" "$FORGE_HOME/bin/forge" doctor)
(cd bench/realworld && "$FORGE_HOME/bin/forge" "+$2" build --release --no-store)
bench/realworld/target/release/realworld >/dev/null
