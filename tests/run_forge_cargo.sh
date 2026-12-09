#!/bin/sh
# End-to-end test of `forge` as a cargo front-end: backend selection, the
# shared store (hits across projects, no stale hits), tests, pass-through.
#
#   tests/run_forge_cargo.sh [path/to/forge] [path/to/librustc_codegen_forge.dylib]
#
# Works in a temporary directory with its own store; needs the crates of
# bench/realworld in cargo's registry cache (or network access). The reference
# builds use the toolchain of rust-toolchain.toml (FORGE_TEST_TOOLCHAIN overrides).

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FORGE=${1:-$ROOT/target-plugin/release/forge}
export FORGE_BACKEND=${2:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
# The nightly the plugin is built for (and forge builds with), not rustup's
# floating `nightly`: cargo's own install records that rustc's version.
TOOLCHAIN=${FORGE_TEST_TOOLCHAIN:-$(sed -n 's/^channel = "\(.*\)"/\1/p' "$ROOT/rust-toolchain.toml" 2>/dev/null)}
[ -n "$TOOLCHAIN" ] || { echo "cannot read toolchain channel from $ROOT/rust-toolchain.toml" >&2; exit 2; }
unset FORGE_TEST_TOOLCHAIN
CARGO="$HOME/.cargo/bin/cargo +$TOOLCHAIN"
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-cargo-test.XXXXXX")
T=$(cd "$T" && pwd -P)
export FORGE_HOME=$T/home
unset RUSTFLAGS CARGO_TARGET_DIR RUSTC_WRAPPER
trap 'rm -rf "$T"' EXIT
[ -x "$FORGE" ] || { echo "no forge binary at $FORGE"; exit 2; }
[ -f "$FORGE_BACKEND" ] || { echo "no plugin at $FORGE_BACKEND"; exit 2; }

fails=0
check() { # check <name> <expected> <actual>
  if [ "$2" = "$3" ]; then echo "ok    $1"; else echo "FAIL  $1: expected '$2', got '$3'"; fails=$((fails + 1)); fi
}
contains() { # contains <name> <needle> <haystack>
  case "$3" in *"$2"*) echo "ok    $1" ;; *) echo "FAIL  $1: '$2' not in: $3"; fails=$((fails + 1)) ;; esac
}
summary() { echo "$1" | grep '^forge: [0-9]* unit' | tail -1; }
compiled() { summary "$1" | sed -n 's/.*, \([0-9]*\) compiled.*/\1/p'; }
hits() { summary "$1" | sed -n 's/^forge: \([0-9]*\) unit.*/\1/p'; }

# --- a workspace with a build script, generated code, a proc-macro, features, tests
W=$T/ws
mkdir -p $W/app/src $W/util/src $W/mac/src
cat > $W/Cargo.toml <<'EOF'
[workspace]
members = ["app", "util", "mac"]
resolver = "2"

[profile.release]
panic = "abort"
EOF
cat > $W/app/Cargo.toml <<'EOF'
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[features]
loud = ["util/loud"]

[dependencies]
util = { path = "../util" }
mac = { path = "../mac" }
EOF
cat > $W/app/src/main.rs <<'EOF'
fn main() {
    let caught = std::panic::catch_unwind(|| if std::env::args().count() > 1 { panic!("boom") }).is_err();
    println!("{} {} {} {} {} {}", util::GENERATED, util::shout("x"), util::DATA.trim(), util::stamp(), mac::answer!(), caught);
}
EOF
cat > $W/util/Cargo.toml <<'EOF'
[package]
name = "util"
version = "0.1.0"
edition = "2021"

[features]
loud = []
EOF
cat > $W/util/build.rs <<'EOF'
fn main() {
    println!("cargo:rerun-if-env-changed=GREETING");
    let greeting = std::env::var("GREETING").unwrap_or("hello".into());
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("gen.rs");
    std::fs::write(out, format!("pub const GENERATED: &str = {greeting:?};\n")).unwrap();
}
EOF
cat > $W/util/src/lib.rs <<'EOF'
include!(concat!(env!("OUT_DIR"), "/gen.rs"));
pub const DATA: &str = include_str!("data.txt");
pub fn shout(s: &str) -> String {
    if cfg!(feature = "loud") { s.to_uppercase() } else { s.to_string() }
}
pub fn stamp() -> &'static str {
    option_env!("APP_STAMP").unwrap_or("none")
}
#[cfg(test)]
mod tests {
    #[test]
    fn shout_is_quiet_by_default() {
        assert_eq!(super::shout("a"), "a");
    }
    #[test]
    fn panics_unwind_in_tests() {
        assert!(std::panic::catch_unwind(|| panic!("x")).is_err());
    }
}
EOF
echo data1 > $W/util/src/data.txt
cat > $W/mac/Cargo.toml <<'EOF'
[package]
name = "mac"
version = "0.1.0"
edition = "2021"

[lib]
proc-macro = true
EOF
cat > $W/mac/src/lib.rs <<'EOF'
use proc_macro::TokenStream;
#[proc_macro]
pub fn answer(_: TokenStream) -> TokenStream {
    "42".parse().unwrap()
}
#[cfg(test)]
mod tests {
    #[test]
    fn proc_macro_unit_test_allocates() {
        let mut v = vec![1i32, 2, 3];
        v.reserve(64);
        assert_eq!(v.len(), 3);
    }
}
EOF

cd $W
( $CARGO build -q --release --target-dir $T/ref ) || { echo "reference cargo build failed"; exit 2; }
ref=$($T/ref/release/app)
check "reference build (cargo, LLVM)" "hello x data1 none 42 false" "$ref"

log=$($FORGE build --release 2>&1); st=$?
check "forge build --release succeeds" 0 $st
check "same output as cargo's binary" "$ref" "$(./target/release/app)"
check "nothing came from an empty store" 0 "$(hits "$log")"
case "$log" in *"cannot unwind"*) echo "FAIL  no panic notice when the profile already aborts"; fails=$((fails + 1)) ;; *) echo "ok    no panic notice when the profile already aborts" ;; esac
obj=$(nm $W/target/release/app 2>/dev/null | grep -c . )
[ "$obj" -gt 0 ] && echo "ok    binary links" || { echo "FAIL  binary has no symbols"; fails=$((fails + 1)); }

log=$($FORGE build --release 2>&1)
check "no-op rebuild runs no rustc" "" "$(summary "$log")"

log=$(FORGE_OPT=0 $FORGE build --release 2>&1)
contains "changing backend options invalidates cargo artifacts" "forge:" "$(summary "$log")"
check "changed backend options preserve output" "$ref" "$(./target/release/app)"
log=$($FORGE build --release 2>&1)
contains "removing a backend option invalidates cargo artifacts" "forge:" "$(summary "$log")"
log=$($FORGE build --release 2>&1)
check "same backend options still give a no-op build" "" "$(summary "$log")"
log=$(FORGE_LTO=0 $FORGE build --release --no-store 2>&1)
contains "configuration tracking also works without the store" "Compiling app" "$log"
$FORGE build -q --release

# No stale hits: every kind of input change must produce the new output,
# and going back must produce the old one (from the store).
echo data2 > util/src/data.txt
$FORGE build -q --release; check "include_str! file changed" "hello x data2 none 42 false" "$(./target/release/app)"
echo data1 > util/src/data.txt
log=$($FORGE build --release 2>&1); check "include_str! file changed back" "$ref" "$(./target/release/app)"
check "... and all of that came from the store" 0 "$(compiled "$log")"
APP_STAMP=v2 $FORGE build -q --release; check "env!() variable changed" "hello x data1 v2 42 false" "$(./target/release/app)"
stamp='left\nright'
APP_STAMP="$stamp" CARGO_TARGET_DIR="$T/env-literal" $FORGE build -q --release
check "env!() preserves a literal backslash-n" "hello x data1 $stamp 42 false" "$("$T/env-literal/release/app")"
stamp=$(printf 'left\\\nright')
APP_STAMP="$stamp" CARGO_TARGET_DIR="$T/env-lines" $FORGE build -q --release
check "a line break cannot reuse the literal backslash-n artifact" "hello x data1 $stamp 42 false" "$("$T/env-lines/release/app")"
$FORGE build -q --release; check "env!() variable unset again" "$ref" "$(./target/release/app)"
GREETING=bye $FORGE build -q --release; check "build script output changed" "bye x data1 none 42 false" "$(./target/release/app)"
$FORGE build -q --release; check "build script output changed back" "$ref" "$(./target/release/app)"
$FORGE build -q --release --features loud -p app; check "feature enabled" "hello X data1 none 42 false" "$(./target/release/app)"
sed -i '' 's/"42"/"43"/' mac/src/lib.rs
$FORGE build -q --release; check "proc-macro changed" "hello x data1 none 43 false" "$(./target/release/app)"
sed -i '' 's/"43"/"42"/' mac/src/lib.rs
$FORGE build -q --release; check "proc-macro changed back" "$ref" "$(./target/release/app)"

# After a clean, the whole build comes from the store.
$FORGE clean -q
log=$($FORGE build --release 2>&1)
check "after clean: nothing is compiled" 0 "$(compiled "$log")"
contains "after clean: everything comes from the store" "forge: 5 units from the store" "$log"
check "after clean: same output" "$ref" "$(./target/release/app)"
contains "forge du sees the shared blocks" "shared with clones" "$($FORGE du target)"

# Backends and panic strategy.
log=$($FORGE build --release --llvm 2>&1)
contains "--llvm says so" "compiling with LLVM: --llvm" "$log"
contains "switching backend runs rustc in an existing target" "forge:" "$(summary "$log")"
check "--llvm builds the same program" "$ref" "$(./target/release/app)"
log=$($FORGE build --release 2>&1)
contains "switching back restores the Forge artifacts" "forge:" "$(summary "$log")"
check "switching back preserves output" "$ref" "$(./target/release/app)"
# The dev profile unwinds (cargo's default): Forge compiles it as is.
log=$($FORGE build 2>&1)
case "$log" in *"panic=abort"*|*"compiling with LLVM"*) echo "FAIL  dev profile: forge changed the panic strategy or the backend: $log"; fails=$((fails + 1)) ;; *) echo "ok    dev profile unwinds, compiled by Forge" ;; esac
check "panic=unwind: catch_unwind works" "hello x data1 none 42 true" "$(./target/debug/app x 2>/dev/null)"
log=$($FORGE build --llvm 2>&1)
contains "--llvm is the fallback" "compiling with LLVM: --llvm" "$log"
check "--llvm: catch_unwind works" "hello x data1 none 42 true" "$(./target/debug/app x 2>/dev/null)"
check "forge run" "hello x data1 none 42 false" "$($FORGE run -q --release 2>/dev/null)"

# Tests run, compiled by Forge (they unwind), and failures are reported.
log=$($FORGE test -p util 2>&1); st=$?
check "forge test passes" 0 $st
contains "forge test ran the tests" "2 passed" "$log"
case "$log" in *"compiling with LLVM"*) echo "FAIL  forge test fell back to LLVM: $log"; fails=$((fails + 1)) ;; *) echo "ok    forge test compiles with Forge" ;; esac
log=$($FORGE test -p mac --lib 2>&1); st=$?
check "forge test on proc-macro crate passes" 0 $st
contains "forge test ran the proc-macro unit test" "1 passed" "$log"
case "$log" in *"compiling with LLVM"*) echo "FAIL  forge test on proc-macro crate fell back to LLVM: $log"; fails=$((fails + 1)) ;; *) echo "ok    forge test on proc-macro crate compiles with Forge" ;; esac
sed -i '' 's/assert_eq!(super::shout("a"), "a")/assert_eq!(super::shout("a"), "b")/' util/src/lib.rs
$FORGE test -q -p util >/dev/null 2>&1; st=$?
[ $st -ne 0 ] && echo "ok    a failing test fails forge test" || { echo "FAIL  failing test not reported"; fails=$((fails + 1)); }
sed -i '' 's/assert_eq!(super::shout("a"), "b")/assert_eq!(super::shout("a"), "a")/' util/src/lib.rs

# Other cargo commands.
$FORGE check -q --all-targets; check "forge check" 0 $?
contains "forge metadata passes through" '"workspace_root"' "$($FORGE metadata --format-version 1 --no-deps 2>/dev/null)"
contains "forge tree passes through" "util v0.1.0" "$($FORGE tree 2>/dev/null)"
$FORGE build -q --release --no-such-flag 2>/dev/null; check "cargo's errors and exit code come through" 1 $?
( cd $W && $FORGE doc -q --no-deps 2>/dev/null ); check "forge doc" 0 $?
mkdir -p app/examples app/benches app/tests
echo 'fn main() { println!("example {}", util::shout("e")); }' > app/examples/ex.rs
echo 'fn main() { println!("bench ran"); }' > app/benches/b.rs
printf '\n[[bench]]\nname = "b"\nharness = false\n' >> app/Cargo.toml
printf '\n[profile.fast]\ninherits = "release"\nopt-level = 1\n' >> Cargo.toml
echo '#[test] fn integration() { assert_eq!(util::shout("i"), "i"); }' > app/tests/it.rs
check "forge run --example" "example e" "$($FORGE run -q --release --example ex 2>/dev/null)"
contains "forge bench" "bench ran" "$($FORGE bench -q -p app 2>/dev/null)"
contains "forge test: integration tests" "1 passed" "$($FORGE test -p app --test it 2>&1)"
$FORGE build -q --profile fast -p app; check "custom profile (inherits panic=abort)" "$ref" "$(./target/fast/app)"
$FORGE install -q --path app --root $T/installed 2>/dev/null; check "forge install" "$ref" "$($T/installed/bin/app)"
# `install --path` is the release build and a copy, tracked the way cargo does.
contains "forge install: cargo install --list sees it" "app v" "$($CARGO install --list --root $T/installed 2>/dev/null)"
log=$($FORGE install --path app --root $T/installed 2>&1)
contains "forge install again replaces the binary" "Replaced package" "$log"
case "$log" in *Compiling*) echo "FAIL  forge install again compiled something: $log"; fails=$((fails + 1)) ;; *) echo "ok    forge install again compiles nothing" ;; esac
$CARGO install -q --path app --root $T/installed-c 2>/dev/null
check "forge install writes cargo's tracking files" "$(cat $T/installed-c/.crates.toml $T/installed-c/.crates2.json)" "$(cat $T/installed/.crates.toml $T/installed/.crates2.json)"
$CARGO uninstall -q --root $T/installed app 2>/dev/null; check "cargo uninstall removes a forge install" "" "$(ls $T/installed/bin)"
echo stray > $T/installed/bin/app
$FORGE install -q --path app --root $T/installed 2>/dev/null; check "forge install keeps a binary it does not own" "101 stray" "$? $(cat $T/installed/bin/app)"
$FORGE install -q --path app --root $T/installed --force 2>/dev/null; check "forge install --force" "$ref" "$($T/installed/bin/app)"
$FORGE install -q --path app --root $T/installed-l --locked 2>/dev/null; check "forge install --locked (cargo's own install)" "$ref" "$($T/installed-l/bin/app)"
if $CARGO fmt --version >/dev/null 2>&1; then
  $FORGE fmt --all -- --check >/dev/null 2>&1; st=$?
  [ $st -le 1 ] && echo "ok    forge fmt passes through (exit $st)" || { echo "FAIL  forge fmt: exit $st"; fails=$((fails + 1)); }
fi
if $CARGO clippy --version >/dev/null 2>&1; then
  $FORGE clippy -q 2>/dev/null; check "forge clippy" 0 $?
fi

# A copy of the workspace elsewhere: its crates are shared by what rustc
# read, never by name.
cp -R $W $T/ws2 && rm -rf $T/ws2/target
cd $T/ws2
echo other > util/src/data.txt
$FORGE build -q --release
check "copied workspace with a different source file" "hello x other none 42 false" "$(./target/release/app)"
cp -R $W $T/ws3 && rm -rf $T/ws3/target
cd $T/ws3
log=$($FORGE build --release 2>&1)
check "unchanged copy of the workspace: same output" "$ref" "$(./target/release/app)"
check "... and nothing compiled" 0 "$(compiled "$log")"
log=$($FORGE build --release 2>&1); check "... and cargo believes it" "" "$(summary "$log")"
cp -R $W $T/ws4 && rm -rf $T/ws4/target
cd $T/ws4
log=$(FORGE_RELOCATE_WORKSPACE=0 $FORGE build --release 2>&1)
check "FORGE_RELOCATE_WORKSPACE=0 shares no workspace crate" 0 "$(hits "$log")"
cd $W

# The store survives losing files, and gc empties it.
find $FORGE_HOME/store/v2/blobs -type f | head -40 | xargs rm -f
$FORGE clean -q
$FORGE build -q --release; check "build with blobs missing from the store" "$ref" "$(./target/release/app)"
contains "store status" "compiled units" "$($FORGE store status)"
contains "gc --all" " 0 units left" "$($FORGE store gc --all)"
$FORGE clean -q
log=$($FORGE build --release 2>&1); check "build after gc --all" "$ref" "$(./target/release/app)"
check "... recompiled everything" 0 "$(hits "$log")"

# A crate the Forge backend cannot compile (here: a CRC32 instruction) is
# compiled with LLVM instead, and the build goes on.
mkdir -p $T/fb/src $T/fb/crc/src
printf '[package]\nname = "fb"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\ncrc = { path = "crc" }\n\n[profile.release]\npanic = "abort"\n' > $T/fb/Cargo.toml
printf '[package]\nname = "crc"\nversion = "0.1.0"\nedition = "2021"\n' > $T/fb/crc/Cargo.toml
cat > $T/fb/crc/src/lib.rs <<'EOF'
#[target_feature(enable = "crc")]
unsafe fn hw(crc: u32, data: &[u8]) -> u32 {
    data.iter().fold(crc, |c, &b| core::arch::aarch64::__crc32b(c, b))
}
pub fn crc32(data: &[u8]) -> u32 {
    assert!(std::arch::is_aarch64_feature_detected!("crc"));
    !unsafe { hw(!0, data) }
}
EOF
echo 'fn main() { println!("{:08x}", crc::crc32(b"123456789")); }' > $T/fb/src/main.rs
cd $T/fb
log=$($FORGE build --release 2>&1); check "a crate Forge cannot compile does not fail the build" 0 $?
check "... and the program is right" "cbf43926" "$(./target/release/fb)"
case "$log" in *"using LLVM for that crate"*) echo "ok    ... forge said which crate fell back to LLVM" ;; *) echo "note  the Forge backend compiled the CRC32 crate itself" ;; esac
log=$($FORGE build --release 2>&1 && $FORGE clean -q && $FORGE build --release 2>&1)
case "$log" in *"error"*) echo "FAIL  the fallback is not remembered: $log"; fails=$((fails + 1)) ;; *) echo "ok    the fallback is remembered: no failed attempt the next time" ;; esac
cd $W

# A crate the plugin panics on is compiled with LLVM too, and forge says so
# in one line with the crate and the panic message: in that build, and in
# every later build that has the crate (the fallback is remembered).
mkdir -p $T/pn/src $T/pn/dep/src
printf '[package]\nname = "pn"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\ndep = { path = "dep" }\n\n[profile.release]\npanic = "abort"\n' > $T/pn/Cargo.toml
printf '[package]\nname = "dep"\nversion = "0.1.0"\nedition = "2021"\n' > $T/pn/dep/Cargo.toml
echo 'pub fn twice(x: u32) -> u32 { x * 2 }' > $T/pn/dep/src/lib.rs
echo 'fn main() { println!("{}", dep::twice(21)); }' > $T/pn/src/main.rs
cd $T/pn
log=$(FORGE_TEST_PANIC=dep $FORGE build --release 2>&1); check "a crate the plugin panics on does not fail the build" 0 $?
check "... and the program is right" "42" "$(./target/release/pn)"
warn=$(echo "$log" | grep '^forge: warning: ')
check "... one warning line" 1 "$(echo "$warn" | grep -c .)"
contains "... that names the crate" 'the Forge backend panicked on `dep` (' "$warn"
contains "... and the panic message" 'FORGE_TEST_PANIC: asked to panic in this crate): using LLVM for that crate' "$warn"
$FORGE clean -q
log=$(FORGE_TEST_PANIC=dep $FORGE build --release 2>&1); check "the next build does not fail either" 0 $?
warn=$(echo "$log" | grep '^forge: warning: ')
check "... and warns again, once" 1 "$(echo "$warn" | grep -c .)"
contains "... with the crate and the panic message" 'panicked on `dep` (' "$warn"
contains "... as a fallback of an earlier build" 'FORGE_TEST_PANIC: asked to panic in this crate) in an earlier build: `dep` is compiled with LLVM' "$warn"
case "$log" in *"error"*) echo "FAIL  the panic is not remembered: $log"; fails=$((fails + 1)) ;; *) echo "ok    ... without another failed attempt" ;; esac
cd $W

# Registry dependencies are shared between projects.
for p in one two; do
  mkdir -p $T/$p && cp -R $ROOT/bench/realworld/Cargo.toml $ROOT/bench/realworld/src $T/$p/
done
wholes() { find $FORGE_HOME/store/v2/lto -name '*.o' 2>/dev/null | wc -l | tr -d ' '; }
cd $T/one && log=$($FORGE build --release 2>&1) || echo "$log" | tail -5
wholes1=$(wholes)
cp $T/one/Cargo.lock $T/two/
cd $T/two && log=$($FORGE build --release 2>&1)
check "second project, the same sources: nothing is compiled" 0 "$(compiled "$log")"
if [ "$(uname -s)" = Darwin ]; then
  check "first project: its whole program went to the store" yes "$([ "$wholes1" -ge 1 ] && echo yes)"
  check "second project: its whole program is the one in the store" "$wholes1" "$(wholes)"
fi
check "second project: same output" "$($T/one/target/release/realworld | md5)" "$($T/two/target/release/realworld | md5)"
( cd $T/one && $CARGO build -q --release --target-dir $T/ref2 )
check "realworld: same output as cargo's binary" "$($T/ref2/release/realworld | md5)" "$($T/two/target/release/realworld | md5)"
log=$($FORGE install --path . --root $T/inst2 2>&1)
case "$log" in *Compiling*|*"Updating crates.io"*) echo "FAIL  forge install after a build compiled or resolved again: $log"; fails=$((fails + 1)) ;; *) echo "ok    forge install after a build: no compilation, no index update" ;; esac
check "forge install: same output as cargo's binary" "$($T/ref2/release/realworld | md5)" "$($T/inst2/bin/realworld | md5)"

# Release executables are linked as whole programs by default (the
# libraries carry their Forge IR, also when they come from the store);
# FORGE_LTO=0 turns that off.
if [ "$(uname -s)" = Darwin ]; then
  check "release build: the libraries carry Forge IR" yes "$(find target -name 'libregex-*.forge-lto' | grep -q . && echo yes)"
  log=$(FORGE_LTO=0 CARGO_TARGET_DIR=$T/nolto $FORGE build --release 2>&1)
  check "FORGE_LTO=0: no Forge IR" "" "$(find $T/nolto -name '*.forge-lto' | head -1)"
  check "FORGE_LTO=0: same output" "$($T/ref2/release/realworld | md5)" "$($T/nolto/release/realworld | md5)"
  check "the whole program is the smaller binary" yes "$([ "$(wc -c < target/release/realworld)" -lt "$(wc -c < $T/nolto/release/realworld)" ] && echo yes)"
fi

# The whole-program step keeps its result in the store under what it read
# (the executable's IR and every dependency's): a copy of the project takes
# it from there, a change in a dependency that leaves the executable's own
# code as it was does not.
if [ "$(uname -s)" = Darwin ]; then
  mkdir -p $T/wp/app/src $T/wp/dep/src
  printf '[workspace]\nmembers = ["app", "dep"]\nresolver = "2"\n' > $T/wp/Cargo.toml
  printf '[package]\nname = "wpapp"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\nwpdep = { path = "../dep" }\n' > $T/wp/app/Cargo.toml
  printf '[package]\nname = "wpdep"\nversion = "0.1.0"\nedition = "2021"\n' > $T/wp/dep/Cargo.toml
  echo 'fn main() { println!("{}", wpdep::answer()); }' > $T/wp/app/src/main.rs
  echo '#[inline(never)] pub fn answer() -> u32 { 41 }' > $T/wp/dep/src/lib.rs
  cp -R $T/wp $T/wp2
  cd $T/wp && log=$($FORGE build --release 2>&1) || echo "$log" | tail -5
  n=$(wholes)
  check "whole program: built" 41 "$(./target/release/wpapp)"
  cd $T/wp2 && log=$($FORGE build --release 2>&1) || echo "$log" | tail -5
  check "whole program: a copy of the project takes it from the store" "$n" "$(wholes)"
  check "whole program: the copy's output" 41 "$(./target/release/wpapp)"
  echo '#[inline(never)] pub fn answer() -> u32 { 42 }' > dep/src/lib.rs
  log=$($FORGE build --release 2>&1) || echo "$log" | tail -5
  check "whole program: a changed dependency makes a new one" "$((n + 1))" "$(wholes)"
  check "whole program: ... with the dependency's new code" 42 "$(./target/release/wpapp)"
  echo '#[inline(never)] pub fn answer() -> u32 { 41 }' > dep/src/lib.rs
  log=$($FORGE build --release 2>&1) || echo "$log" | tail -5
  check "whole program: the dependency changed back, nothing new" "$((n + 1))" "$(wholes)"
  check "whole program: ... and the old code again" 41 "$(./target/release/wpapp)"
  if "$HOME/.cargo/bin/rustup" target list --installed --toolchain "$TOOLCHAIN" | grep -qx x86_64-apple-darwin; then
    log=$($FORGE build --release --target x86_64-apple-darwin 2>&1)
    check "Intel macOS uses Forge for the target library" yes "$(find target/x86_64-apple-darwin -name 'libwpdep-*.forge-lto' | grep -q . && echo yes)"
    check "Intel macOS links the whole program" "$((n + 2))" "$(wholes)"
  fi
  # A dependency whose `crate-type` asks for more than the rlib (a
  # staticlib, a cdylib of the same compilation) carries its Forge IR too:
  # the executable is still a whole program.
  mkdir -p $T/wp3/app/src $T/wp3/sdep/src $T/wp3/cdep/src
  printf '[workspace]\nmembers = ["app", "sdep", "cdep"]\nresolver = "2"\n' > $T/wp3/Cargo.toml
  printf '[package]\nname = "wp3app"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\nwpsdep = { path = "../sdep" }\nwpcdep = { path = "../cdep" }\n' > $T/wp3/app/Cargo.toml
  printf '[package]\nname = "wpsdep"\nversion = "0.1.0"\nedition = "2021"\n[lib]\ncrate-type = ["staticlib", "rlib"]\n' > $T/wp3/sdep/Cargo.toml
  printf '[package]\nname = "wpcdep"\nversion = "0.1.0"\nedition = "2021"\n[lib]\ncrate-type = ["cdylib", "rlib"]\n' > $T/wp3/cdep/Cargo.toml
  echo 'fn main() { println!("{} {}", wpsdep::twice(20) + wpsdep::wpsdep_one(), wpcdep::words("a b c")); }' > $T/wp3/app/src/main.rs
  printf '#[inline(never)] pub fn twice(x: u32) -> u32 { 2 * x }\n#[no_mangle] pub extern "C" fn wpsdep_one() -> u32 { 1 }\n' > $T/wp3/sdep/src/lib.rs
  printf '#[inline(never)] pub fn words(s: &str) -> usize { s.split_whitespace().count() }\n#[no_mangle] pub extern "C" fn wpcdep_three() -> usize { words("x y z") }\n' > $T/wp3/cdep/src/lib.rs
  n=$(wholes)
  cd $T/wp3 && log=$($FORGE build --release 2>&1) || echo "$log" | tail -5
  check "staticlib+rlib, cdylib+rlib dependencies: built" "41 3" "$(./target/release/wp3app)"
  check "... they carry Forge IR" 2 "$(find target/release -name 'libwp[sc]dep*.forge-lto' | sed 's/.*lib\(wp.dep\).*/\1/' | sort -u | wc -l | tr -d ' ')"
  check "... and the executable is a whole program" "$((n + 1))" "$(wholes)"
  check "... the staticlib and the cdylib are made" 2 "$(ls target/release/libwpsdep.a target/release/libwpcdep.dylib 2>/dev/null | wc -l | tr -d ' ')"
  check "... the cdylib exports its C function" yes "$(nm -gU target/release/libwpcdep.dylib | grep -q wpcdep_three && echo yes)"
  cd $T/two
fi

# A profile that asks for LTO: Forge's whole-program mode (FORGE_LTO=1), the
# libraries carry their Forge IR.
printf '\n[profile.lto]\ninherits = "release"\nlto = true\n' >> Cargo.toml
log=$($FORGE build --profile lto 2>&1)
check "a profile with LTO: the libraries carry Forge IR" yes "$(find target -name 'libregex-*.forge-lto' | grep -q . && echo yes)"
check "a profile with LTO: same output as cargo's binary" "$($T/ref2/release/realworld | md5)" "$(./target/lto/realworld | md5)"

# FORGE_BUILD_STD=1: std is compiled by Forge too (cargo -Zbuild-std), once
# for the projects that share a profile.
HOST=$($HOME/.cargo/bin/rustc +$TOOLCHAIN -vV | sed -n 's/^host: //p')
if [ -f "$($HOME/.cargo/bin/rustc +$TOOLCHAIN --print sysroot)/lib/rustlib/src/rust/library/std/Cargo.toml" ]; then
  cd $T/one && log=$(FORGE_BUILD_STD=1 $FORGE build --release 2>&1); check "FORGE_BUILD_STD: the build succeeds" 0 $?
  contains "FORGE_BUILD_STD: std is compiled" "Compiling std " "$log"
  check "FORGE_BUILD_STD: same output as cargo's binary" "$($T/ref2/release/realworld | md5)" "$(./target/$HOST/release/realworld | md5)"
  cd $T/two && log=$(FORGE_BUILD_STD=1 $FORGE build --release 2>&1)
  check "FORGE_BUILD_STD: the second project takes std from the store" 0 "$(compiled "$log")"
  check "FORGE_BUILD_STD: second project, same output" "$($T/ref2/release/realworld | md5)" "$(./target/$HOST/release/realworld | md5)"
else
  echo "note  no rust-src component: FORGE_BUILD_STD is not tested"
fi

# cargo's questions to rustc (`-vV`, `--print=cfg`...) are answered from
# $FORGE_HOME/cache: a new target directory gets the same answers, and the
# same binary, as one that asks rustc.
cd $T/one
check "rustc's answers to cargo are kept" yes "$(ls $FORGE_HOME/cache | grep -c '^probe-' | awk '{print ($1 >= 3) ? "yes" : "no"}')"
rm -rf target && $FORGE build --release >/dev/null 2>&1 && cp target/.rustc_info.json $T/info.cached
rm -rf target && FORGE_NO_PROBE_CACHE=1 $FORGE build --release >/dev/null 2>&1
check "kept answers: cargo is told what rustc says" "$(sed 's/"rustc_fingerprint":[0-9]*//' target/.rustc_info.json | md5)" "$(sed 's/"rustc_fingerprint":[0-9]*//' $T/info.cached | md5)"
check "kept answers: same output as cargo's binary" "$($T/ref2/release/realworld | md5)" "$(./target/release/realworld | md5)"

# Doc tests are compiled by rustdoc, which no RUSTC_WRAPPER sees: it is
# given the backend, and a `#[should_panic]`-style doc test unwinds.
cd $W
printf '/// ```\n/// assert_eq!(util::shout("d"), "d");\n/// ```\n/// ```should_panic\n/// assert_eq!(util::shout("d"), "e");\n/// ```\npub fn documented() {}\n' >> util/src/lib.rs
log=$($FORGE test -v -p util --doc 2>&1)
contains "forge test: doc tests pass" "2 passed" "$log"
contains "forge test: doc tests are compiled by Forge" "-Zcodegen-backend=$FORGE_BACKEND" "$log"
log=$(RUSTDOCFLAGS="--cfg extra" $FORGE test -v -p util --doc 2>&1)
contains "forge test: RUSTDOCFLAGS are kept" "--cfg extra -Zcodegen-backend=$FORGE_BACKEND" "$log"
check "forge test --llvm: doc tests stay on LLVM" 0 "$($FORGE test --llvm -v -p util --doc 2>&1 | grep -c -e '-Zcodegen-backend')"

python3 "$ROOT/tests/forge_registry_preflight.py" "$FORGE" "$HOST"
check "a configured build only requests an unavailable registry once" 0 $?
python3 "$ROOT/tests/forge_library_cache.py" "$FORGE" "$HOST"
check "a reused library matches clean code and metadata in the new checkout" 0 $?

echo
[ $fails -eq 0 ] && echo "all forge cargo tests passed" || echo "$fails FAILED"
exit $fails
