#!/usr/bin/env bash
# Execute Windows ARM64 Rust programs and compare them with LLVM on the
# same runner. Requires the target std and a linker with real CRT/SDK libs.
set -eo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
# The nightly the plugin is built with: it loads into no other rustc.
toolchain=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$root/rust-toolchain.toml")
rustc=("$HOME/.cargo/bin/rustc" "+${toolchain:-nightly-2026-11-13}")
target=aarch64-pc-windows-msvc
host=$("${rustc[@]}" -vV | awk '/^host:/ {print $2}')
plugin_name=$("${rustc[@]}" --print file-names --crate-type dylib --crate-name rustc_codegen_forge - </dev/null)
plugin=${FORGE_BACKEND:-"$root/target-plugin/release/$plugin_name"}
out=$(mktemp -d "${TMPDIR:-/tmp}/forge-windows.XXXXXX")
trap 'rm -rf "$out"' EXIT
runner=()
if [[ -n ${WINDOWS_RUNNER:-} ]]; then
    runner=("$WINDOWS_RUNNER")
elif [[ $host != "$target" ]]; then
    runner=(wine)
fi
linker=()
if [[ -n ${WINDOWS_LINKER:-} ]]; then
    linker=("-Clinker=$WINDOWS_LINKER")
fi
export FORGE_EXPERIMENTAL_WINDOWS=1
"${rustc[@]}" --edition=2021 -O -Cpanic=abort --target "$target" --crate-type=lib --emit=obj \
    "$root/tests/windows-arm64/variadic_bridge.rs" -o "$out/llvm-variadic-bridge.obj"
for name in hello arith semantics regress simd platform collections atomic128 unwind asm brk variadic naked; do
    src="$root/tests/rust/$name.rs"
    case "$name" in
        unwind|asm|brk|variadic|naked) src="$root/tests/windows-arm64/$name.rs" ;;
    esac
    for backend in llvm forge; do
        flags=()
        if [[ $backend == forge ]]; then flags=("-Zcodegen-backend=$plugin"); fi
        if [[ $name == variadic ]]; then flags+=("-Clink-arg=$out/llvm-variadic-bridge.obj"); fi
        "${rustc[@]}" --edition=2021 --target "$target" -O -Cpanic=abort \
            "${linker[@]}" "${flags[@]}" "$src" -o "$out/$name-$backend.exe"
        "${runner[@]}" "$out/$name-$backend.exe" > "$out/$backend.out"
        test -s "$out/$backend.out"
    done
    diff -u "$out/llvm.out" "$out/forge.out"
    echo "$target: $name matches LLVM"
done

# Link a freestanding consumer strictly against a real DLL import library.
# This also exercises data imports when the SDK linker wrapper enables MinGW
# auto-import for ordinary std programs.
lld=$("${rustc[@]}" --print sysroot)/lib/rustlib/$host/bin/rust-lld
flags=(--edition=2021 --target "$target" --crate-type=lib --emit=obj -Cpanic=abort -O)
"${rustc[@]}" "${flags[@]}" "$root/tests/windows-arm64/provider.rs" -o "$out/provider.obj"
"$lld" -flavor link /dll /noentry /nodefaultlib /export:forge_shared,DATA /export:check_shared /export:check_variadic \
    "$out/provider.obj" "/out:$out/provider.dll" "/implib:$out/provider.lib"
libdir=$("${rustc[@]}" --target "$target" --print target-libdir)
for backend in llvm forge; do
    backend_flags=()
    if [[ $backend == forge ]]; then backend_flags=("-Zcodegen-backend=$plugin"); fi
    "${rustc[@]}" "${flags[@]}" "${backend_flags[@]}" "$root/tests/windows-arm64/consumer.rs" -o "$out/consumer.obj"
    "$lld" -flavor link /subsystem:console /entry:mainCRTStartup /nodefaultlib "$out/consumer.obj" "$out/provider.lib" "/out:$out/consumer.exe"
    "${runner[@]}" "$out/consumer.exe"
    echo "$target: $backend checked native DLL data and C variadic calls"

    # A cross-linker may bring its own libatomic. Link an atomic workload
    # against only the Rust sysroot to check the ordinary MSVC dependency.
    "${rustc[@]}" "${flags[@]}" "${backend_flags[@]}" "$root/tests/windows-arm64/atomic.rs" -o "$out/atomic.obj"
    "$lld" -flavor link /entry:mainCRTStartup /subsystem:console /nodefaultlib \
        "$out/atomic.obj" "$libdir"/libcompiler_builtins-*.rlib "/out:$out/atomic.exe"
    "${runner[@]}" "$out/atomic.exe"
    echo "$target: $backend 128-bit atomics ran with only Rust compiler-builtins"
done

# LLVM's Rust variadic lowering retains the HFA class here. Link the Forge
# caller against the provider's ordinary integer signatures so it checks
# the physical slots independently of either frontend's variadic lowering.
"${rustc[@]}" "${flags[@]}" "-Zcodegen-backend=$plugin" "$root/tests/windows-arm64/variadic_structs.rs" -o "$out/variadic.obj"
"$lld" -flavor link /entry:mainCRTStartup /subsystem:console /nodefaultlib \
    "$out/variadic.obj" "$out/provider.obj" "/out:$out/variadic.exe"
"${runner[@]}" "$out/variadic.exe"
echo "$target: variadic aggregate arguments use the Microsoft ARM64 integer slots"
