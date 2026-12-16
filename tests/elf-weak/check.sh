#!/usr/bin/env bash
# Run on an ELF host, or set TARGET, LINKER and RUNNER for cross testing.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rustc="${RUSTC:-$HOME/.cargo/bin/rustc}"
target=${TARGET:-$("$rustc" +nightly -vV | awk '/^host:/ {print $2}')}
plugin=${FORGE_BACKEND:?set FORGE_BACKEND to the release plugin}
out=$(mktemp -d "${TMPDIR:-/tmp}/forge-weak.XXXXXX")
trap 'rm -rf "$out"' EXIT
args=(--target "$target" --edition 2024)
if [[ -n ${LINKER:-} ]]; then args+=("-Clinker=$LINKER"); fi
"$rustc" +nightly "${args[@]}" "$here/provider.rs" --crate-type=lib --emit=obj -o "$out/provider.o"
# O3 also exercises importing a dependency's weak declarations from its LTO sidecar.
export FORGE_LTO=1
for opt in 0 3; do
    forge_args=("${args[@]}" "-Zcodegen-backend=$plugin" "-Copt-level=$opt")
    "$rustc" +nightly "${forge_args[@]}" "$here/pointers.rs" --crate-type=rlib -o "$out/libpointers.rlib"
    "$rustc" +nightly "${forge_args[@]}" - --extern "pointers=$out/libpointers.rlib" \
        "-Clink-arg=$out/provider.o" -o "$out/pointers" <<< 'fn main() { pointers::check(); }'
    if [[ -n ${RUNNER:-} ]]; then "$RUNNER" "$out/pointers"; else "$out/pointers"; fi
    echo "$target O$opt passed absent and present weak function and data pointers"
done
