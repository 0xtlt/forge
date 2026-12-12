#!/bin/sh
# CodeView function names on x86_64-pc-windows-msvc (#1243):
# tests/rust_debuginfo/codeview_names.rs built by Forge and by LLVM as an
# object, for each DEBUG level and each OPT level:
#   - Forge builds it (a provided trait method's instance can have
#     unnormalized arguments, which `push_generic_args` rejects);
#   - Forge's S_*PROC32_ID display names are LLVM's;
#   - the provided method is named with its normalized arguments (`u8`).
# Only objects are built, so any host with the target's standard library runs
# it: `rustup target add --toolchain <rust-toolchain.toml's nightly>
# x86_64-pc-windows-msvc`.
#
#   tests/run_codeview_names.sh
#   DEBUG=2 OPT=0 tests/run_codeview_names.sh
#   FORGE_TOOLCHAIN=nightly-YYYY-MM-DD tests/run_codeview_names.sh   (default: rust-toolchain.toml)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/codeview-names}
DEBUG=${DEBUG:-2 line-tables-only}
OPT=${OPT:-0 2}
RUSTC=${RUSTC:-$HOME/.cargo/bin/rustc}
TARGET=x86_64-pc-windows-msvc
SRC=$ROOT/tests/rust_debuginfo/codeview_names.rs
WANT='codeview_names::Parser::try_map<codeview_names::Take,codeview_names::Bytes,u8,codeview_names::entry::closure_env$0,u32>'
export FORGE_EXPERIMENTAL_WINDOWS=1

# `llvm-readobj`: $LLVM_READOBJ, on PATH, or the toolchain's llvm-tools.
READOBJ=${LLVM_READOBJ:-}
if [ -z "$READOBJ" ]; then
    if command -v llvm-readobj >/dev/null 2>&1; then
        READOBJ=llvm-readobj
    else
        SYSROOT=$("$RUSTC" "+$TOOLCHAIN" --print sysroot)
        for f in "$SYSROOT"/lib/rustlib/*/bin/llvm-readobj; do
            [ -x "$f" ] && READOBJ=$f && break
        done
    fi
fi
[ -n "$READOBJ" ] || { echo "no llvm-readobj: set LLVM_READOBJ or add the llvm-tools component" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"
fail=0
bad() {
    echo "FAIL $1"
    fail=1
    ok=0
}
for dbg in $DEBUG; do
  for opt in $OPT; do
    tag="debuginfo=$dbg opt-level=$opt"
    ok=1
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        o=$OUT/$backend-$dbg-O$opt.o
        if ! "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target $TARGET --crate-type lib --emit obj \
            -Cdebuginfo="$dbg" -Copt-level="$opt" "$@" "$SRC" -o "$o" 2>"$o.log"; then
            bad "$tag: $backend build (see $o.log)"
            continue
        fi
        "$READOBJ" --codeview "$o" | sed -n 's/^ *DisplayName: //p' | sort -u >"$o.names"
    done
    [ $ok = 1 ] || continue
    llvm=$OUT/llvm-$dbg-O$opt.o.names
    forge=$OUT/forge-$dbg-O$opt.o.names
    cmp -s "$llvm" "$forge" || { bad "$tag: display names differ from LLVM's"; diff "$llvm" "$forge" || true; }
    grep -Fqx "$WANT" "$forge" || bad "$tag: no $WANT"
    [ $ok = 0 ] || echo "ok   $tag"
  done
done
exit $fail
