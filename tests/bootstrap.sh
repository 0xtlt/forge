#!/bin/sh
# Bootstrap check: Forge builds Forge, and the Forge-built Forge behaves like
# the LLVM-built one.
#
#   stage 1  plugin and `forge`, built by LLVM            ($STAGE1, built here if missing)
#   stage 2  plugin, `forge` and every test binary of the workspace, built by the stage 1 plugin
#   stage 3  plugin, built by the stage 2 plugin
#
# Checks, each printed as `ok` or `FAIL`:
#   1. tests      the workspace test suite passes with Forge-compiled test binaries
#   2. forge      stage 2 `forge compile` writes the same objects as stage 1 (generated modules, -O0..-O3)
#   3. plugin     the stage 2 plugin compiles tests/rust and bench/programs to the same objects as stage 1
#   4. fixpoint   the stage 3 plugin is byte-identical to the stage 2 plugin
#
# usage: tests/bootstrap.sh            (about 2 minutes; exit status 1 if a check fails)
# environment: OUT (work dir, default target-bootstrap, ~1 GB while running),
#   STAGE1 (target dir of the LLVM build, default target-plugin), KEEP=1 keeps the stage 2 target dir.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
CARGO="$HOME/.cargo/bin/cargo +$TOOLCHAIN"
RUSTC="$HOME/.cargo/bin/rustc +$TOOLCHAIN"
OUT=${OUT:-$ROOT/target-bootstrap}
STAGE1=${STAGE1:-$ROOT/target-plugin}
fail=0
say() { printf '%-9s %s\n' "$1" "$2"; }
bad() { say "$1" "FAIL: $2"; fail=1; }

cd "$ROOT" || exit 1
mkdir -p "$OUT/obj1" "$OUT/obj2"

# ---- stage 1 (LLVM)
CARGO_TARGET_DIR=$STAGE1 $CARGO build -q --release -p rustc_codegen_forge -p forge-tool 2>&1 | grep -E '^error' -A8
P1=$STAGE1/release/librustc_codegen_forge.dylib
F1=$STAGE1/release/forge
[ -f "$P1" ] && [ -x "$F1" ] || { echo "stage 1 build failed"; exit 1; }

# The backend sits at one path for every stage, so cargo passes the same
# flags and stage 2 and stage 3 are built by the same command line.
build_with() { # backend dylib, cargo args...
    cp "$1" "$OUT/backend.dylib"
    shift
    RUSTFLAGS="-Zcodegen-backend=$OUT/backend.dylib" CARGO_TARGET_DIR=$OUT/build $CARGO "$@"
}

# ---- stage 2 (Forge)
rm -rf "$OUT/build"
build_with "$P1" build -q --release -p rustc_codegen_forge -p forge-tool 2>&1 | grep -E '^error' -A8
P2=$OUT/stage2.dylib
F2=$OUT/forge2
cp "$OUT/build/release/librustc_codegen_forge.dylib" "$P2" && cp "$OUT/build/release/forge" "$F2" || { echo "stage 2 build failed"; exit 1; }

# ---- 1. the test suite, compiled by Forge
build_with "$P1" test -q --release > "$OUT/tests.log" 2>&1
res=$(awk '/^test result/{p+=$4; f+=$6} END{printf "%d passed, %d failed", p, f}' "$OUT/tests.log")
if grep -q '^test result' "$OUT/tests.log" && ! grep -qE '^error|FAILED|test result: .* [1-9][0-9]* failed' "$OUT/tests.log"; then
    say tests "ok ($res)"
else
    bad tests "$res; see $OUT/tests.log"
fi

# ---- 2. stage 2 `forge` against stage 1 on generated modules
n=0
diffs=""
for spec in "40" "400" "60 --big"; do
    name=$(echo "$spec" | tr -d ' -')
    # shellcheck disable=SC2086
    "$F1" gen "$OUT/gen$name.fir" $spec >/dev/null 2>&1
    for o in 0 1 2 3; do
        "$F1" compile "$OUT/gen$name.fir" -O$o -o "$OUT/obj1/gen$name.O$o.o" 2>/dev/null
        rm -f "$OUT/obj2/gen$name.O$o.o"
        "$F2" compile "$OUT/gen$name.fir" -O$o -o "$OUT/obj2/gen$name.O$o.o" 2>/dev/null
        n=$((n + 1))
        cmp -s "$OUT/obj1/gen$name.O$o.o" "$OUT/obj2/gen$name.O$o.o" || diffs="$diffs gen$name.O$o"
    done
done
if [ -z "$diffs" ]; then say forge "ok ($n objects identical)"; else bad forge "differs or crashed:$diffs"; fi

# ---- 3. stage 2 plugin against stage 1 on Rust programs
n=0
diffs=""
for src in tests/rust/*.rs bench/programs/*.rs; do
    name=$(basename "$src" .rs)
    for o in 0 3; do
        flags="--edition=2021 -Copt-level=$o -Cpanic=abort -Cdebuginfo=0 --emit=obj"
        # shellcheck disable=SC2086
        $RUSTC $flags -Zcodegen-backend="$P1" "$src" -o "$OUT/obj1/$name.O$o.o" 2>/dev/null
        rm -f "$OUT/obj2/$name.O$o.o"
        # shellcheck disable=SC2086
        $RUSTC $flags -Zcodegen-backend="$P2" "$src" -o "$OUT/obj2/$name.O$o.o" 2>/dev/null
        n=$((n + 1))
        cmp -s "$OUT/obj1/$name.O$o.o" "$OUT/obj2/$name.O$o.o" || diffs="$diffs $name.O$o"
    done
done
if [ -z "$diffs" ]; then say plugin "ok ($n objects identical)"; else bad plugin "differs or crashed:$diffs"; fi

# ---- 4. stage 3: use the same target dir and package selection as stage 2.
# Selecting forge-tool also affects feature unification in shared dependencies.
if [ "${KEEP:-0}" = 1 ]; then mv "$OUT/build" "$OUT/build-stage2"; else rm -rf "$OUT/build"; fi
build_with "$P2" build -q --release -p rustc_codegen_forge -p forge-tool 2>&1 | grep -E '^error' -A8
P3=$OUT/stage3.dylib
if cp "$OUT/build/release/librustc_codegen_forge.dylib" "$P3" 2>/dev/null; then
    if cmp -s "$P2" "$P3"; then
        say fixpoint "ok (stage 3 plugin = stage 2 plugin, $(wc -c < "$P3" | tr -d ' ') bytes)"
    else
        bad fixpoint "stage 3 plugin differs from stage 2 ($(cmp -l "$P2" "$P3" | wc -l | tr -d ' ') bytes)"
    fi
else
    bad fixpoint "the stage 2 plugin could not build the plugin"
fi
rm -rf "$OUT/build" "$OUT/obj1" "$OUT/obj2" "$OUT"/gen*.fir "$OUT/backend.dylib"

[ $fail = 0 ] && echo "bootstrap: OK" || echo "bootstrap: FAILED"
exit $fail
