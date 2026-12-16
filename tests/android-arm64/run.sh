#!/usr/bin/env bash
# Execute the Forge IR ABI and generated-program suites, then compare a
# Rust crate's individual test outcomes on the same Android device.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cd "$root"
export ANDROID_SERIAL=${1:?supply an adb device serial}
ndk=$(cd "${ANDROID_NDK_BIN:?set ANDROID_NDK_BIN to the NDK LLVM bin directory}" && pwd)
export PATH="$here:$ndk:$PATH"
test -x "$ndk/aarch64-linux-android29-clang"
test "$(adb -s "$ANDROID_SERIAL" get-state)" = device
adb -s "$ANDROID_SERIAL" shell getprop ro.product.cpu.abilist | grep -q arm64-v8a
bin=${FORGE_BIN_DIR:-"$root/target-plugin/release"}
name=$("$HOME/.cargo/bin/rustc" +nightly --print file-names --crate-type dylib --crate-name rustc_codegen_forge - </dev/null)
plugin=$(cd "$bin" && pwd)/$name
test -f "$plugin"
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$scratch/target"}
cargo=("$HOME/.cargo/bin/cargo" +nightly test --release --locked -j4)
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS RUSTC_WRAPPER
export FORGE_TEST_TRIPLE=aarch64-linux-android FORGE_TEST_CC=aarch64-linux-android29-clang
export FORGE_TEST_CXX=aarch64-linux-android29-clang++ FORGE_TEST_RUNNER=forge-android-exec
export FORGE_PROGEN_SEEDS=${FORGE_PROGEN_SEEDS:-2}
"${cargo[@]}" -p forge --test e2e_abi --test e2e_progen
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ndk/aarch64-linux-android29-clang"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUNNER=forge-android-exec
for backend in llvm forge; do
    flags=()
    if [[ $backend == forge ]]; then flags=("-Zcodegen-backend=$plugin"); fi
    CARGO_ENCODED_RUSTFLAGS="${flags[*]}" "${cargo[@]}" --target "$FORGE_TEST_TRIPLE" -p forge-opt --lib -- --test-threads=1 > "$scratch/$backend.log" || { cat "$scratch/$backend.log"; exit 1; }
    grep -E '^test .* \.\.\. (ok|ignored)' "$scratch/$backend.log" > "$scratch/$backend.tests"
    grep -Eq '^test result: ok\. [1-9][0-9]* passed' "$scratch/$backend.log"
done
diff -u "$scratch/llvm.tests" "$scratch/forge.tests"
echo "$ANDROID_SERIAL: $(wc -l < "$scratch/forge.tests" | tr -d ' ') crate test outcomes match LLVM"
