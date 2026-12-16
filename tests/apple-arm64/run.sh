#!/usr/bin/env bash
# Run on a booted simulator by explicit UDID, or natively on Mac Catalyst.
# Build the release plugin first. Cargo compiles the target crates directly
# with each backend, so an unsupported function fails the test.
set -eo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
target=${1:-}
case "$target" in
    aarch64-apple-ios-sim) sdk=iphonesimulator; clang_target=arm64-apple-ios14.0-simulator ;;
    aarch64-apple-tvos-sim) sdk=appletvsimulator; clang_target=arm64-apple-tvos14.0-simulator ;;
    aarch64-apple-visionos-sim) sdk=xrsimulator; clang_target=arm64-apple-xros1.0-simulator ;;
    aarch64-apple-watchos-sim) sdk=watchsimulator; clang_target=arm64-apple-watchos7.0-simulator ;;
    aarch64-apple-ios-macabi) sdk=macosx; clang_target=arm64-apple-ios14.0-macabi ;;
    *) echo "usage: $0 <Apple arm64 simulator triple> <UDID> | $0 aarch64-apple-ios-macabi" >&2; exit 2 ;;
esac
runner=()
if [[ $target == *-sim ]]; then
    [[ $# == 2 && $2 =~ ^[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || { echo 'supply a booted simulator UDID' >&2; exit 2; }
    runner=(xcrun simctl spawn "$2")
fi
bin=${FORGE_BIN_DIR:-"$root/target-plugin/release"}
plugin=$(cd "$bin" && pwd)/librustc_codegen_forge.dylib
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$out/target"}
cargo=("$HOME/.cargo/bin/cargo" +nightly)
rustc=("$HOME/.cargo/bin/rustc" +nightly)
unset SDKROOT RUSTFLAGS CARGO_ENCODED_RUSTFLAGS RUSTC_WRAPPER FORGE_TEST_RUNNER
export FORGE_TEST_TRIPLE="$target" FORGE_TEST_CC="xcrun --sdk $sdk clang -target $clang_target"
# The e2e harness skips when a compiler is missing. Require the SDK here.
xcrun --sdk "$sdk" --show-sdk-path >/dev/null
if [[ ${#runner[@]} -gt 0 ]]; then
    export FORGE_TEST_RUNNER="${runner[*]}"
    runner_key=$(tr '[:lower:]-' '[:upper:]_' <<< "$target")
    export "CARGO_TARGET_${runner_key}_RUNNER=${runner[*]}"
fi
case "$target" in
    *-tvos-sim|*-watchos-sim) export FORGE_PROGEN_NO_FORK=1 ;;
esac
export FORGE_PROGEN_SEEDS=${FORGE_PROGEN_SEEDS:-2}
"${cargo[@]}" test --locked -j4 --release -p forge --test e2e_abi --test e2e_progen

for backend in llvm forge; do
    flags=()
    if [[ $backend == forge ]]; then flags=("-Zcodegen-backend=$plugin"); fi
    "${rustc[@]}" --edition=2021 -O --target "$target" "${flags[@]}" --crate-type=lib --emit=obj tests/apple-arm64/abi.rs -o "$out/abi.o"
    xcrun --sdk "$sdk" clang -target "$clang_target" tests/apple-arm64/main.c "$out/abi.o" -o "$out/abi"
    "${runner[@]}" "$out/abi"
    "${rustc[@]}" --edition=2021 -O --target "$target" "${flags[@]}" tests/rust/platform.rs -o "$out/platform"
    "${runner[@]}" "$out/platform" > "$out/$backend.platform"
    CARGO_ENCODED_RUSTFLAGS="${flags[*]}" "${cargo[@]}" test --locked -j4 --release --target "$target" \
        -p forge-opt --lib -- --test-threads=1 > "$out/$backend.log" || { cat "$out/$backend.log"; exit 1; }
    grep -E '^test .* \.\.\. (ok|ignored)' "$out/$backend.log" > "$out/$backend.tests"
    grep -Eq '^test result: ok\. [1-9][0-9]* passed' "$out/$backend.log"
done
diff -u "$out/llvm.platform" "$out/forge.platform"
diff -u "$out/llvm.tests" "$out/forge.tests"
echo "$target: platform output and $(wc -l < "$out/forge.tests" | tr -d ' ') crate test outcomes match LLVM"
