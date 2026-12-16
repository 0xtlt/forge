#!/bin/sh
# Debug info (line tables): tests/rust_debuginfo/panic.rs built by Forge
# with -Cdebuginfo, for each DEBUG level, each OPT level and both ways
# macOS keeps DWARF (in the objects, found through the linker's debug map;
# in a .dSYM made by dsymutil):
#   - the DWARF verifies (`dwarfdump --verify`);
#   - the panic's backtrace has file:line:column of each Forge-compiled
#     frame (the frames' own lines, not the panic message's);
#   - lldb resolves a breakpoint on a source line.
# Then the whole-program mode (`forge build --release` of a workspace whose
# release profile has debug info): the executable's one object carries the
# line tables of both crates of the workspace.
#
#   tests/run_debuginfo.sh
#   DEBUG="line-tables-only" OPT=3 tests/run_debuginfo.sh
#   FORGE_TOOLCHAIN=nightly-YYYY-MM-DD tests/run_debuginfo.sh   (default: rust-toolchain.toml)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/bench/out/debuginfo}
DEBUG=${DEBUG:-2 line-tables-only}
OPT=${OPT:-0 2}
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-${TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}}
RUSTC="$HOME/.cargo/bin/rustc +$TOOLCHAIN --edition=2021"
SRC=$ROOT/tests/rust_debuginfo/panic.rs
fail=0
bad() {
    echo "FAIL $1"
    fail=1
}
for dbg in $DEBUG; do
  for opt in $OPT; do
    for split in unpacked packed; do
        d=$OUT/$dbg-O$opt-$split
        rm -rf "$d"
        mkdir -p "$d"
        tag="debuginfo=$dbg opt-level=$opt split-debuginfo=$split"
        if ! (cd "$ROOT/tests/rust_debuginfo" && $RUSTC -Zcodegen-backend="$PLUGIN" -Cdebuginfo=$dbg -Copt-level=$opt -Csplit-debuginfo=$split panic.rs -o "$d/panic") 2>"$d/build.log"; then
            bad "$tag: build"
            continue
        fi
        if [ $split = packed ]; then
            objs=$d/panic.dSYM
        else
            objs=$(ls "$d"/*.o)
        fi
        [ -n "$objs" ] || bad "$tag: no DWARF kept"
        for o in $objs; do
            dwarfdump --verify "$o" 2>&1 | grep -q "No errors" || bad "$tag: dwarfdump --verify $o"
        done
        RUST_BACKTRACE=1 "$d/panic" >"$d/out.txt" 2>&1
        for at in panic.rs:4:5 panic.rs:12:5 panic.rs:17:13; do
            grep -Eq "^ +at .*$at\$" "$d/out.txt" || bad "$tag: no frame at $at"
        done
        if command -v lldb >/dev/null; then
            lldb -b -o "b panic.rs:12" -o "breakpoint list" "$d/panic" >"$d/lldb.txt" 2>&1
            grep -q "where = .*level1.* at panic.rs:12" "$d/lldb.txt" || bad "$tag: lldb b panic.rs:12"
        fi
        echo "ok   $tag"
    done
  done
done

# ---- whole-program mode ----
FORGE=${FORGE:-$ROOT/target-plugin/release/forge}
WP=$OUT/whole-program
rm -rf "$WP"
mkdir -p "$WP/app/src" "$WP/dep/src"
cat >"$WP/dep/Cargo.toml" <<'EOF'
[package]
name = "dep"
version = "0.1.0"
edition = "2021"
EOF
cat >"$WP/app/Cargo.toml" <<'EOF'
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[dependencies]
dep = { path = "../dep" }
EOF
cat >"$WP/dep/src/lib.rs" <<'EOF'
#[inline(never)]
pub fn check(v: &[u32], i: usize) -> u32 {
    if i > 2 {
        panic!("index {i} too large");
    }
    v[i]
}

#[inline(never)]
pub fn generic<T: std::fmt::Debug>(t: T, i: usize) -> u32 {
    let v = vec![1, 2, 3];
    let r = check(&v, i);
    if r == 0 {
        println!("{t:?}");
    }
    r
}
EOF
cat >"$WP/app/src/main.rs" <<'EOF'
#[inline(never)]
fn level1(n: usize) -> u32 {
    let a = dep::generic("x", n);
    a + 1
}

fn main() {
    let n = std::env::args().count();
    println!("{}", level1(n + 2));
}
EOF
wp_build() { # wp_build <debug setting> <target dir>: the build's log on stdout
    printf '[workspace]\nmembers = ["app", "dep"]\nresolver = "2"\n\n[profile.release]\ndebug = %s\n' "$1" >"$WP/Cargo.toml"
    (cd "$WP" && env -u RUSTFLAGS -u CARGO_TARGET_DIR -u RUSTC_WRAPPER FORGE_BACKEND="$PLUGIN" FORGE_HOME="$WP/home" FORGE_TIME=1 \
        "$FORGE" build --release --target-dir "$2" 2>&1)
}
if [ ! -x "$FORGE" ]; then
    bad "whole program: no forge at $FORGE"
else
    for dbg in $DEBUG; do
        tag="whole program, debug=$dbg"
        case $dbg in [0-9]*) val=$dbg ;; *) val="\"$dbg\"" ;; esac
        t=$WP/target-$dbg
        wp_build "$val" "$t" >"$WP/build-$dbg.log" || bad "$tag: build"
        grep -q "whole program of 2 crates" "$WP/build-$dbg.log" || bad "$tag: the whole-program step did not run"
        objs=$(find "$t/release" -name 'app*.rcgu.o' -not -path '*/.forge-ids/*')
        [ -n "$objs" ] || bad "$tag: no object kept"
        for o in $objs; do
            dwarfdump --verify "$o" 2>&1 | grep -q "No errors" || bad "$tag: dwarfdump --verify $o"
        done
        RUST_BACKTRACE=1 "$t/release/app" >"$WP/out-$dbg.txt" 2>&1
        for at in dep/src/lib.rs:4 'dep/src/lib.rs:1[12]' app/src/main.rs:3 app/src/main.rs:9; do
            grep -Eq "^ +at .*$at(:[0-9]+)?\$" "$WP/out-$dbg.txt" || bad "$tag: no frame at $at"
        done
        dsymutil "$t/release/app" -o "$WP/app-$dbg.dSYM" 2>"$WP/dsymutil-$dbg.log" || bad "$tag: dsymutil"
        dwarfdump --verify "$WP/app-$dbg.dSYM" 2>&1 | grep -q "No errors" || bad "$tag: dwarfdump --verify of the .dSYM"
        dwarfdump --debug-line "$WP/app-$dbg.dSYM" | grep -q 'dep/src/lib.rs' || bad "$tag: no line table for dep/src/lib.rs"
        if command -v lldb >/dev/null; then
            lldb -b -o "b lib.rs:11" -o "breakpoint list" "$t/release/app" >"$WP/lldb-$dbg.txt" 2>&1
            grep -q "where = .*generic.* at lib.rs:11" "$WP/lldb-$dbg.txt" || bad "$tag: lldb b lib.rs:11"
        fi
        echo "ok   $tag"
    done
    # Without debug info: no line tables.
    wp_build 0 "$WP/target-0" >"$WP/build-0.log" || bad "whole program, debug=0: build"
    grep -q "whole program of 2 crates" "$WP/build-0.log" || bad "whole program, debug=0: the whole-program step did not run"
    if nm -a "$WP/target-0/release/app" | grep -q " OSO "; then
        bad "whole program, debug=0: the executable has a debug map"
    fi
    echo "ok   whole program, debug=0"
fi
exit $fail
