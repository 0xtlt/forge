#!/bin/sh
# `-Z stack-protector` through rustc_codegen_forge: the protected binary
# runs normally, an overflow of a stack buffer aborts in __stack_chk_fail
# (SIGABRT, exit status 134), and the canary code really is there (`strong`
# and `all` reference __stack_chk_fail, `none` does not). TARGETS defaults to the host and, on Apple silicon with
# Rosetta 2, x86_64-apple-darwin.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target/debug/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/stack-protector}
RUSTC=${RUSTC:-$HOME/.cargo/bin/rustc}
if [ -z "${TARGETS:-}" ]; then
    TARGETS=$("$RUSTC" -vV | sed -n 's/^host: //p')
    if [ "$TARGETS" = aarch64-apple-darwin ] && arch -x86_64 /usr/bin/true 2>/dev/null; then
        TARGETS="$TARGETS x86_64-apple-darwin"
    fi
fi
mkdir -p "$OUT"
for target in $TARGETS; do
    for opt in 0 2; do
        for mode in none strong all; do
            exe="$OUT/$target-O$opt-$mode"
            # (rustc warns that the standard library was built without the flag.)
            "$RUSTC" --edition=2021 --target "$target" -Copt-level="$opt" -Zcodegen-backend="$PLUGIN" \
                -Zstack-protector="$mode" "$ROOT/tests/rust/stack_protector.rs" -o "$exe" 2>"$exe.log" \
                || { cat "$exe.log"; exit 1; }
            [ "$("$exe" 16)" = "ok 65 42" ] || { echo "$target O$opt $mode: wrong output"; exit 1; }
            if [ "$mode" = none ]; then
                if nm -u "$exe" | grep -q stack_chk_fail; then echo "$target O$opt none: canary emitted"; exit 1; fi
                continue
            fi
            nm -u "$exe" | grep -q stack_chk_fail || { echo "$target O$opt $mode: no canary"; exit 1; }
            status=0
            sh -c '"$0" 64; exit $?' "$exe" >/dev/null 2>&1 || status=$?
            [ "$status" = 134 ] || { echo "$target O$opt $mode: overflow exited with $status, expected SIGABRT (134)"; exit 1; }
        done
        echo "stack protector $target O$opt: none/strong/all ok"
    done
done
rm -rf "$OUT"
