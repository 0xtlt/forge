#!/bin/sh
# Structural check of Forge's Windows-on-ARM output from a Mac: compiles a
# single-file Rust program for aarch64-pc-windows-msvc and links it with
# rustup's rust-lld.
#
#   rustup target add aarch64-pc-windows-msvc --toolchain nightly
#   scripts/windows/link-check.sh forge tests/rust/platform.rs   # or: llvm
#
# The Windows SDK and CRT import libraries are not available here: empty
# archives stand in for them, and a stub object (compiled by clang for the
# same target) defines every symbol they would have provided, with
# mainCRTStartup calling main so the program stays reachable. So this
# checks that a real linker accepts, lays out and relocates every object
# (Forge's next to std's); the executable cannot run. Outputs go to
# target-windows/: NAME.BACKEND.exe, .map (where each function landed) and
# .undef (the stubbed symbols). Inspect with llvm-objdump -d and
# llvm-readobj --unwind from the same rustup directory.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
B=$1
SRC=$2
shift 2
NAME=$(basename "$SRC" .rs)
BIN=$HOME/.rustup/toolchains/nightly-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin
D=$ROOT/target-windows
mkdir -p "$D/stubs"
for l in kernel32 ntdll userenv ws2_32 dbghelp synchronization msvcrt vcruntime ucrt advapi32 bcrypt legacy_stdio_definitions oldnames libcmt; do
    [ -f "$D/stubs/$l.lib" ] || "$BIN/llvm-ar" rc "$D/stubs/$l.lib"
done
if [ "$B" = forge ]; then
    set -- "-Zcodegen-backend=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}" "$@"
fi
link() {
    FORGE_EXPERIMENTAL_WINDOWS=1 "$HOME/.cargo/bin/rustc" +nightly --edition=2021 -Copt-level=3 -Cpanic=abort \
        --target aarch64-pc-windows-msvc -C linker=rust-lld -C "link-arg=/libpath:$D/stubs" -C link-arg=/demangle:no \
        -C link-arg=/errorlimit:0 -C "link-arg=/map:$D/$NAME.$B.map" -C link-arg=/debug:none "$@" "$SRC" -o "$D/$NAME.$B.exe"
}
# Pass 1: collect what the missing libraries would define.
link "$@" 2>&1 | grep -o "undefined symbol: [^ ]*" | sed 's/undefined symbol: //' | sort -u >"$D/$NAME.$B.undef" || true
{
    echo "/* generated: stand-ins for the Windows SDK and CRT */"
    n=0
    while read -r s; do
        n=$((n + 1))
        case "$s" in
        __imp_*) echo "void *d$n __asm__(\"$s\");" ;;
        _tls_index | _fltused) echo "unsigned d$n __asm__(\"$s\");" ;;
        mainCRTStartup) echo "int main(int, char **); int mainCRTStartup(void) { return main(0, 0); }" ;;
        *) echo "void f$n(void) __asm__(\"$s\"); void f$n(void) {}" ;;
        esac
    done <"$D/$NAME.$B.undef"
} >"$D/$NAME.$B.stub.c"
clang --target=aarch64-pc-windows-msvc -ffreestanding -fno-builtin -w -c "$D/$NAME.$B.stub.c" -o "$D/$NAME.$B.stub.obj"
# Pass 2: the real link.
link -C "link-arg=$D/$NAME.$B.stub.obj" "$@"
echo "linked $D/$NAME.$B.exe ($(wc -c <"$D/$NAME.$B.exe" | tr -d ' ') bytes, $(wc -l <"$D/$NAME.$B.undef" | tr -d ' ') stubbed symbols," \
    "$("$BIN/llvm-readobj" --unwind "$D/$NAME.$B.exe" | grep -c RuntimeFunction) unwind records)"
