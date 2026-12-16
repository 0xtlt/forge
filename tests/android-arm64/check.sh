#!/usr/bin/env bash
# NDK link check. Build the release plugin and forge-tool first.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
bin=$(cd "${FORGE_BIN_DIR:-$root/target/release}" && pwd)
ndk=$(cd "${ANDROID_NDK_BIN:?set ANDROID_NDK_BIN to the NDK LLVM bin directory}" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cd "$out"

cat > Cargo.toml <<'EOF'
[package]
name = "forge_android_abi"
version = "0.1.0"
edition = "2024"

[lib]
path = "lib.rs"
crate-type = ["cdylib"]
EOF

cat > lib.rs <<'EOF'
#![feature(thread_local)]

use std::cell::Cell;

#[thread_local]
static STATE: Cell<u32> = const { Cell::new(37) };

#[unsafe(no_mangle)]
pub extern "C" fn forge_android_abi(value: u32) -> u32 {
    STATE.replace(value)
}
EOF

export CARGO_TARGET_DIR="$out/target"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ndk/aarch64-linux-android29-clang"
export FORGE_BACKEND="$bin/librustc_codegen_forge.dylib"
export FORGE_HOME="$out/home"
export FORGE_DUMP_IR=1 FORGE_DUMP_FILTER=forge_android_abi
if ! "$bin/forge" build --offline --release --target aarch64-linux-android -vv > compile.log 2>&1; then
    cat compile.log
    exit 1
fi

# Confirm that Forge produced the linked object.
if ! grep -Fq 'func @forge_android_abi(' compile.log; then
    cat compile.log
    exit 1
fi
so=target/aarch64-linux-android/release/libforge_android_abi.so
"$ndk/llvm-readelf" --file-header --program-headers --relocations "$so" > elf.txt
grep -Eq 'Machine: +AArch64' elf.txt
grep -Eq '^ +TLS +' elf.txt
grep -Fq R_AARCH64_TLSDESC elf.txt
echo "aarch64-linux-android passed (API 29, native TLS)"

# The default Rust link must resolve all 128-bit atomic operations from its
# normal target sysroot. Set ANDROID_SERIAL to also run the threaded workload.
rustc=("$HOME/.cargo/bin/rustc" +nightly --edition=2021 --target aarch64-linux-android
       "-Clinker=$CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER" -O)
"${rustc[@]}" "-Zcodegen-backend=$FORGE_BACKEND" "$root/tests/rust/atomic128.rs" -o atomic-forge
echo "aarch64-linux-android passed (128-bit atomics linked)"
if [[ -n ${ANDROID_SERIAL:-} ]]; then
    "${rustc[@]}" "$root/tests/rust/atomic128.rs" -o atomic-llvm
    adb=(adb -s "$ANDROID_SERIAL")
    remote=$("${adb[@]}" shell mktemp -d /data/local/tmp/forge-atomic.XXXXXX)
    trap '"${adb[@]}" shell rm -rf "$remote"; rm -rf "$out"' EXIT
    for backend in llvm forge; do
        "${adb[@]}" push "atomic-$backend" "$remote/test" >/dev/null
        "${adb[@]}" shell "$remote/test" > "$backend.out"
    done
    diff -u llvm.out forge.out
    echo "aarch64-linux-android passed (128-bit atomics match LLVM on $ANDROID_SERIAL)"
fi
