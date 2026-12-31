#!/bin/sh
# End-to-end test of the libraries `forge` compiles without native code
# (the plugin's "libraries without native code", lto.rs): a plain rlib of
# the target side of a release build is a stub next to its module, and
# everything that links it without the whole-program step still gets the
# code.
#
#   tests/run_forge_lazy_libs.sh [path/to/forge] [path/to/librustc_codegen_forge.{dylib,so}]
#
# Apple Arm64 and Linux x86-64/Arm64 hosts. Works in a temporary directory with its own store.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
OS=$(uname -s)
ARCH=$(uname -m)
if [ "$OS" = "Darwin" ]; then
  SO_EXT=dylib
  TRIPLE=aarch64-apple-darwin
  ASM_PREFIX="_"
  ASM_BRANCH="b"
else
  SO_EXT=so
  case "$ARCH" in
    aarch64|arm64) TRIPLE=aarch64-unknown-linux-gnu; ASM_BRANCH="b" ;;
    *)             TRIPLE=x86_64-unknown-linux-gnu;  ASM_BRANCH="jmp" ;;
  esac
  ASM_PREFIX=""
fi
FORGE=${1:-$ROOT/target-plugin/release/forge}
export FORGE_BACKEND=${2:-$ROOT/target-plugin/release/librustc_codegen_forge.$SO_EXT}
CARGO_BIN=$HOME/.cargo/bin/cargo
[ -x "$CARGO_BIN" ] || CARGO_BIN=$(command -v cargo)
RUSTC_BIN=$HOME/.cargo/bin/rustc
[ -x "$RUSTC_BIN" ] || RUSTC_BIN=$(command -v rustc)
CARGO="$CARGO_BIN +$TOOLCHAIN"
hash_file() {
  if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else sha256sum "$1" | awk '{print $1}'; fi
}
sed_inplace() {
  expr=$1; file=$2
  if [ "$OS" = "Darwin" ]; then sed -i '' "$expr" "$file"; else sed -i "$expr" "$file"; fi
}
PYTHON=${PYTHON:-$(command -v python3 || echo /usr/bin/python3)}
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-lazy-test.XXXXXX")
T=$(cd "$T" && pwd -P)
export FORGE_HOME=$T/home
unset RUSTFLAGS CARGO_TARGET_DIR RUSTC_WRAPPER FORGE_LTO FORGE_LAZY_LIBS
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
# stubs <deps dir>: the crates whose rlib is a stub, sorted, on one line.
stubs() {
  find "$1" -name 'lib*.rlib' -not -path '*/.forge-ids/*' 2>/dev/null | while read -r r; do
    if nm "$r" 2>/dev/null | grep -q __forge_deferred_native_code_; then basename "$r" | sed 's/^lib//; s/-.*//'; fi
  done | sort | tr '\n' ' ' | sed 's/ $//'
}

W=$T/ws
mkdir -p $W/app/src $W/base/src $W/mid/src $W/mid/tests $W/shim/src $W/dynamic/src $W/arch/src $W/mac/src $W/hostdep/src $W/both/src $W/script/src $W/mid/benches
cat > $W/Cargo.toml <<'EOF'
[workspace]
members = ["app", "base", "mid", "shim", "dynamic", "arch", "mac", "hostdep", "both", "script"]
resolver = "2"
EOF
pkg() { # pkg <name> <deps lines> [lib lines]
  printf '[package]\nname = "%s"\nversion = "0.1.0"\nedition = "2021"\n%s\n[dependencies]\n%s\n' "$1" "${3:-}" "$2" > $W/$1/Cargo.toml
}
pkg base ""
mkdir -p "$W/base/examples"
cat >> "$W/base/Cargo.toml" <<'EOF'
[features]
publish-example = []
[[example]]
name = "published"
crate-type = ["rlib"]
required-features = ["publish-example"]
EOF
echo 'pub fn answer() -> String { base::describe(2) }' > "$W/base/examples/published.rs"
cat > $W/base/src/lib.rs <<'EOF'
use std::sync::atomic::{AtomicU32, Ordering};
pub static COUNTER: AtomicU32 = AtomicU32::new(40);
#[no_mangle]
pub extern "C" fn base_bump() -> u32 {
    COUNTER.fetch_add(1, Ordering::Relaxed) + 1
}
#[inline(never)]
pub fn describe(n: u32) -> String {
    let words = ["zero", "one", "two", "three"];
    words.get(n as usize).map_or_else(|| format!("#{n}"), |w| w.to_string())
}
pub fn largest<T: Ord + Copy>(v: &[T]) -> Option<T> {
    v.iter().copied().max()
}
pub trait Shape {
    fn area(&self) -> u64;
}
pub struct Square(pub u64);
impl Shape for Square {
    fn area(&self) -> u64 {
        self.0 * self.0
    }
}
pub fn boxed(side: u64) -> Box<dyn Shape> {
    Box::new(Square(side))
}
pub fn fails(n: u32) -> u32 {
    if n > 2 { panic!("too large: {n}") }
    n
}
EOF
pkg mid 'base = { path = "../base" }'
cat > $W/mid/src/lib.rs <<'EOF'
/// ```
/// assert_eq!(mid::summary(2), "two/9/7");
/// ```
pub fn summary(n: u32) -> String {
    format!("{}/{}/{}", base::describe(n), base::boxed(3).area(), base::largest(&[3, 7, 5]).unwrap())
}
#[cfg(test)]
mod tests {
    #[test]
    fn unit() {
        assert_eq!(super::summary(9), "#9/9/7");
        assert!(std::panic::catch_unwind(|| base::fails(3)).is_err());
    }
}
EOF
cat > $W/mid/tests/it.rs <<'EOF'
#[test]
fn integration() {
    assert_eq!(mid::summary(1), "one/9/7");
    assert_eq!(base::base_bump(), 41);
}
EOF
pkg app 'mid = { path = "../mid" }
base = { path = "../base" }
mac = { path = "../mac" }'
cat > $W/app/src/main.rs <<'EOF'
fn main() {
    println!("{} {} {} {}", mid::summary(2), base::base_bump(), base::describe(7), mac::answer!());
}
EOF
pkg shim 'mid = { path = "../mid" }' '[lib]
crate-type = ["cdylib"]'
cat > $W/shim/src/lib.rs <<'EOF'
#[no_mangle]
pub extern "C" fn shim_len() -> u32 {
    mid::summary(3).len() as u32
}
EOF
pkg dynamic 'mid = { path = "../mid" }' '[lib]
crate-type = ["dylib"]'
cp "$W/shim/src/lib.rs" "$W/dynamic/src/lib.rs"
pkg arch 'mid = { path = "../mid" }
base = { path = "../base" }' '[lib]
crate-type = ["staticlib"]'
cat > $W/arch/src/lib.rs <<'EOF'
#[no_mangle]
pub extern "C" fn arch_len() -> u32 {
    mid::summary(0).len() as u32 + base::base_bump()
}
EOF
pkg both 'base = { path = "../base" }' '[lib]
crate-type = ["cdylib", "rlib"]'
cat > $W/both/src/lib.rs <<'EOF'
#[no_mangle]
pub extern "C" fn both_len() -> u32 {
    base::describe(1).len() as u32
}
EOF
pkg hostdep ""
cat > $W/hostdep/src/lib.rs <<'EOF'
pub fn text() -> String {
    (6 * 7).to_string()
}
EOF
pkg mac 'hostdep = { path = "../hostdep" }' '[lib]
proc-macro = true'
cat > $W/mac/src/lib.rs <<'EOF'
use proc_macro::TokenStream;
#[proc_macro]
pub fn answer(_: TokenStream) -> TokenStream {
    hostdep::text().parse().unwrap()
}
EOF
pkg script "" '[build-dependencies]
hostdep = { path = "../hostdep" }'
echo 'fn main() { assert_eq!(hostdep::text(), "42"); }' > "$W/script/build.rs"
echo 'fn main() {}' > "$W/script/src/main.rs"
printf '\n[[bench]]\nname = "check"\nharness = false\n' >> "$W/mid/Cargo.toml"
echo 'fn main() { assert_eq!(mid::summary(3), "three/9/7"); }' > "$W/mid/benches/check.rs"
cat > $W/main.c <<'EOF'
#include <stdio.h>
unsigned arch_len(void);
int main(void) { printf("%u\n", arch_len()); return 0; }
EOF
WANT="two/9/7 41 #7 42"

cd $W
D=$W/target/$TRIPLE/release

# --- the whole-program build: stubs, and the same executable as without them
log=$(FORGE_LAZY_LIBS=0 $FORGE build --release --target $TRIPLE -p app 2>&1); check "build with FORGE_LAZY_LIBS=0" 0 $?
check "... no stub" "" "$(stubs $D)"
check "... runs" "$WANT" "$($D/app)"
cp $D/app $T/app-eager
log=$($FORGE build --release --target $TRIPLE -p app 2>&1); check "forge build --release --target" 0 $?
check "the target side's plain rlibs are stubs" "base mid" "$(stubs $D)"
check "the host side's are not (the proc-macro links them)" "" "$(stubs $W/target/release)"
check "the executable runs" "$WANT" "$($D/app)"
check "... and is the same file" "$(hash_file $T/app-eager)" "$(hash_file $D/app)"

# A large rustc invocation on Windows arrives as @file while its smaller
# dependencies used ordinary arguments. Rebuild only the root that way.
echo >> "$W/app/src/main.rs"
log=$(__CARGO_TEST_FORCE_ARGFILE=1 $FORGE build --release --target $TRIPLE -p app 2>&1)
st=$?; check "Cargo response-file link above existing stubs" 0 $st
[ "$st" = 0 ] || echo "$log" | tail -15
check "the response-file executable runs" "$WANT" "$($D/app)"

# --- what links the stubs without the whole-program step
# Independent cargo processes share both the target directory and the store.
$FORGE build --release --target $TRIPLE -p shim -p dynamic >"$T/shim.log" 2>&1 &
shim_pid=$!
$FORGE build --release --target $TRIPLE -p arch >"$T/arch.log" 2>&1 &
arch_pid=$!
wait "$shim_pid"; st=$?; check "a cdylib and dylib above stubs build" 0 $st
[ $st = 0 ] || tail -30 "$T/shim.log"
wait "$arch_pid"; st=$?; check "a concurrent staticlib build succeeds" 0 $st
[ $st = 0 ] || tail -30 "$T/arch.log"
check "the cdylib has the code" 9 "$("$PYTHON" -c "import ctypes; print(ctypes.CDLL('$D/libshim.$SO_EXT').shim_len())" 2>&1)"
check "the dylib exports its function" 9 "$("$PYTHON" -c "import ctypes; print(ctypes.CDLL('$D/libdynamic.$SO_EXT').shim_len())" 2>&1)"
cc -o $T/cmain $W/main.c $D/libarch.a -lpthread -ldl -lm 2>$T/cc.log; check "the staticlib links into a C program" 0 $?
check "... which runs" 49 "$($T/cmain 2>&1)"
kept=$(find $D -name '*.forge-native-*.o' | wc -l | tr -d ' ')
check "the native objects are kept next to the modules" 2 "$kept"

# A public rlib and its transitive dependencies can be linked outside Forge.
log=$($FORGE build --release --target $TRIPLE -p both -p mid 2>&1); check "publish a plain rlib and a cdylib+rlib" 0 $?
check "... native objects throughout their dependency closure" "" "$(stubs $D)"
check "the cdylib+rlib has the code" 3 "$("$PYTHON" -c "import ctypes; print(ctypes.CDLL('$D/libboth.$SO_EXT').both_len())" 2>&1)"
printf 'fn main() { println!("{}", mid::summary(2)); }\n' > "$T/external.rs"
base_dir=$(dirname "$(find "$D" -name 'libbase-*.rlib' -not -path '*/.forge-ids/*' | head -1)")
"$RUSTC_BIN" +$TOOLCHAIN --edition=2021 "$T/external.rs" --extern mid="$(find "$D" -name 'libmid-*.rmeta' -not -path '*/.forge-ids/*' | head -1)" --extern mid="$(find "$D" -name 'libmid-*.rlib' -not -path '*/.forge-ids/*' | head -1)" -L "dependency=$base_dir" -o "$T/external"
check "plain rustc links the published library" 0 $?
check "... its transitive library runs" "two/9/7" "$("$T/external" 2>&1)"

# A selected feature-gated rlib example also publishes its dependencies.
example_target="$T/example-target"
log=$(CARGO_TARGET_DIR="$example_target" $FORGE build --release --target "$TRIPLE" -p base --example published --features publish-example 2>&1)
st=$?; check "publish a feature-gated rlib example" 0 $st
[ $st = 0 ] || echo "$log" | tail -15
example_rlib=$(find "$example_target" -name 'libpublished-*.rlib' -not -path '*/.forge-ids/*' | head -1)
base_dir=$(dirname "$(find "$example_target" -name 'libbase-*.rlib' -not -path '*/.forge-ids/*' | head -1)")
echo 'fn main() { println!("{}", published::answer()); }' > "$T/example-main.rs"
set -- --extern "published=$example_rlib"
[ ! -f "${example_rlib%.rlib}.rmeta" ] || set -- "$@" --extern "published=${example_rlib%.rlib}.rmeta"
"$RUSTC_BIN" +$TOOLCHAIN --edition=2021 "$T/example-main.rs" "$@" -L "dependency=$base_dir" -o "$T/example-main"
check "plain rustc links the rlib example with its dependency" 0 $?
check "the external example consumer runs" "two" "$("$T/example-main" 2>&1)"

log=$($FORGE test --release --target $TRIPLE -p mid 2>&1); st=$?
check "unit, integration and doc tests above stubs pass" 0 $st
[ $st = 0 ] || echo "$log" | tail -20
contains "... the unit test ran" "test tests::unit ... ok" "$log"
contains "... the integration test ran" "test integration ... ok" "$log"
contains "... the doc test ran" "test mid/src/lib.rs - summary (line 1) ... ok" "$log"

log=$(FORGE_LTO_ONLY=nothing $FORGE bench --target $TRIPLE -p mid --bench check 2>&1); st=$?
check "a bench linking rlibs without whole-program codegen runs" 0 $st
[ $st = 0 ] || echo "$log" | tail -15

# A doc test may use the default LLVM backend even in an explicitly lazy build.
log=$(FORGE_LAZY_LIBS=1 RUSTDOCFLAGS="-Zcodegen-backend=llvm" $FORGE test --doc --release --target $TRIPLE -p mid 2>&1); st=$?
check "LLVM doc tests use whole libraries even with FORGE_LAZY_LIBS=1" 0 $st
[ $st = 0 ] || echo "$log" | tail -15

# --- an executable that does not take the whole-program step
log=$(FORGE_LTO_ONLY=nothing $FORGE build --release --target $TRIPLE -p app 2>&1); check "an executable that links none of the modules builds" 0 $?
check "... its libraries are still stubs" "base mid" "$(stubs $D)"
check "... and runs" "$WANT" "$($D/app)"

# A crash can also leave a complete module for an older generation.
module=$(find "$D" -name 'libbase-*.forge-lto' -not -path '*/.forge-ids/*' | head -1)
cp "$module" "$T/old-module"
sed_inplace 's/AtomicU32::new(40)/AtomicU32::new(50)/' "$W/base/src/lib.rs"
log=$(FORGE_LTO_ONLY=nothing $FORGE build --release --target $TRIPLE -p app 2>&1); check "compile a new generation of the library" 0 $?
# Replace the file even when it is a read-only hardlink to the store.
mv -f "$T/old-module" "$module" || exit 1
printf '\n// relink with an obsolete module\n' >> "$W/app/src/main.rs"
log=$(FORGE_LTO_ONLY=nothing $FORGE build --release --target $TRIPLE -p app 2>&1); st=$?
check "recover mismatched rlib and module" 0 $st
[ $st = 0 ] || echo "$log" | tail -15
check "the link uses the current library body" "two/9/7 51 #7 42" "$($D/app)"
sed_inplace 's/AtomicU32::new(50)/AtomicU32::new(40)/' "$W/base/src/lib.rs"
log=$(FORGE_LTO_ONLY=nothing $FORGE build --release --target $TRIPLE -p app 2>&1); check "restore original inputs" 0 $?

# Force a new link after losing a module (the interrupted target is reused).
module=$(find "$D" -name 'libbase-*.forge-lto' -not -path '*/.forge-ids/*' | head -1)
rm "$module"
printf '\n// relink after interrupted output\n' >> "$W/app/src/main.rs"
log=$(FORGE_LTO_ONLY=nothing $FORGE build --release --target $TRIPLE -p app 2>&1); st=$?
check "a new link recovers a missing stub module" 0 $st
contains "the native rebuild reports the lost module" "warning: FORGE_LTO: a deferred library module is unavailable" "$log"
[ $st = 0 ] || echo "$log" | tail -15
check "... the recovered executable runs" "$WANT" "$($D/app)"
rm -r "$W/target"
rm -rf "$FORGE_HOME/store/v2/eager"

# Switching one producer to LLVM must discard the sidecar from its previous
# Forge build. Otherwise a later whole-program link can use the old body.
log=$($FORGE build --release --target $TRIPLE -p app 2>&1); check "prime sidecars before fallback" 0 $?
sed_inplace 's/AtomicU32::new(40)/AtomicU32::new(50)/' "$W/base/src/lib.rs"
log=$(FORGE_TEST_PANIC=base $FORGE build --release --target $TRIPLE -p app 2>&1); st=$?
check "rebuild with an LLVM dependency after a source change" 0 $st
check "fallback uses the new body" "two/9/7 51 #7 42" "$($D/app)"
check "LLVM producer has no stale module" "" "$(find "$D" -name 'libbase-*.forge-lto' -not -path '*/.forge-ids/*')"
sed_inplace 's/AtomicU32::new(50)/AtomicU32::new(40)/' "$W/base/src/lib.rs"
rm -r "$W/target"
rm -rf "$FORGE_HOME/store/v2/llvm-only"

# --- an executable LLVM links: the libraries are compiled whole
log=$(FORGE_TEST_PANIC=app $FORGE build --release --target $TRIPLE -p app 2>&1); check "an executable the plugin panics on builds" 0 $?
contains "... with LLVM" "using LLVM for that crate" "$log"
check "... in two attempts: the one that panics, the one with whole libraries" 1 "$(echo "$log" | grep -c 'could not compile `app`')"
check "... its libraries have their code" "" "$(stubs $D)"
check "... and it runs" "$WANT" "$($D/app)"
log=$(FORGE_TEST_PANIC=app $FORGE build --release --target $TRIPLE -p app 2>&1); check "the next build too" 0 $?
check "... in one attempt" 0 "$(echo "$log" | grep -c 'could not compile')"
check "... without stubs" "" "$(stubs $D)"
check "... and it runs" "$WANT" "$($D/app)"

# (That is remembered for the directory: forget it for what follows.)
notes=$(ls $FORGE_HOME/store/v2/eager 2>/dev/null | wc -l | tr -d ' ')
check "the directory is noted as one that keeps whole libraries" 1 "$notes"
rm -rf $FORGE_HOME/store/v2/eager

# --- without --target: the libraries are shared with the host side, and
# --- what a proc-macro (LLVM's) links is checked when it is compiled
rm -rf $W/target
log=$($FORGE build --release -p app 2>&1); check "forge build --release without --target (unwinding)" 0 $?
check "... the target side's plain rlibs are stubs, the proc-macro's dependency is not (compiled without optimization)" "base mid" "$(stubs $W/target/release)"
check "... runs" "$WANT" "$($W/target/release/app)"
# The host side optimized too: with --no-host-macros, the proc-macro (LLVM's)
# would link a stub, so Forge rebuilds without stubs.
rm -rf $W/target
printf '\n[profile.release.build-override]\nopt-level = 3\n' >> $W/Cargo.toml
log=$($FORGE build --release --no-host-macros -p app 2>&1); st=$?
check "a proc-macro above an optimized library builds" 0 $st
[ $st = 0 ] || echo "$log" | tail -20
contains "... forge says why it builds again" 'forge: `mac` is linked by LLVM' "$log"
check "... no stub is left" "" "$(stubs $W/target/release)"
check "... runs" "$WANT" "$($W/target/release/app)"
log=$($FORGE build --release --no-host-macros -p app 2>&1); check "the next build too" 0 $?
case "$log" in *"is linked by LLVM"*) echo "FAIL  ... without building twice"; fails=$((fails + 1)) ;; *) echo "ok    ... without building twice" ;; esac
check "... no stub" "" "$(stubs $W/target/release)"
rm -r "$W/target" "$FORGE_HOME/store/v2/eager"
# By default, Forge compiles the proc-macro too, so it links above stubs in one pass.
log=$($FORGE build --release -p app 2>&1); st=$?
check "a Forge proc-macro above an optimized library builds in one pass" 0 $st
[ $st = 0 ] || echo "$log" | tail -20
check "... runs" "$WANT" "$($W/target/release/app)"
rm -rf "$W/target" "$FORGE_HOME/store/v2/eager"
log=$($FORGE build --release -p script 2>&1); st=$?
check "a build script runs with its optimized build dependency" 0 $st
[ $st = 0 ] || echo "$log" | tail -15
sed_inplace '/build-override/,$d' $W/Cargo.toml
rm -rf $FORGE_HOME/store/v2/eager

# Profile-driven LTO (`[profile.release] lto = "thin"`) also defers plain rlibs
# while keeping packages with explicit `[profile.release.package.<pkg>]` opt
# overrides eager.
rm -rf "$W/target" "$FORGE_HOME/store/v2/llvm-only" "$FORGE_HOME/store/v2/eager"
printf '\n[profile.release]\nlto = "thin"\n[profile.release.package.base]\nopt-level = 3\n' >> $W/Cargo.toml
log=$($FORGE build --release --target $TRIPLE -p app 2>&1); check "profile lto = thin defers plain rlibs" 0 $?
check "... honors package opt override as eager while deferring others" "mid" "$(stubs $D)"
check "... and runs" "$WANT" "$($D/app)"
module=$(find "$D" -name 'libmid-*.forge-lto' -not -path '*/.forge-ids/*' | head -1)
rm "$module"
printf '\n// relink with a missing module under explicit LTO\n' >> "$W/app/src/main.rs"
log=$($FORGE build --release --target $TRIPLE -p app 2>&1); st=$?
check "explicit LTO does not retry a missing stub module" 101 $st
contains "the strict link names the library" 'FORGE_LTO: the deferred module of crate `mid` is missing' "$log"
sed_inplace '/\[profile\.release\]/,$d' $W/Cargo.toml
rm -rf "$W/target" "$FORGE_HOME/store/v2/eager"

# Keep requested intermediate objects usable outside of Forge.
log=$(RUSTFLAGS=-Csave-temps $FORGE build --release --target $TRIPLE -p app 2>&1); check "save native intermediates" 0 $?
check "... no stub in the saved build" "" "$(stubs $D)"
log=$($FORGE build --release --target $TRIPLE -p app 2>&1); check "prime stubs before plain cargo" 0 $?
log=$($CARGO build --release --target $TRIPLE -p app 2>&1); check "plain cargo reuses the same target directory" 0 $?
check "... plain cargo's executable runs" "$WANT" "$($D/app)"

# --- no stub without forge's wrapper, or outside the automatic mode
rm -rf $W/target
log=$(FORGE_LTO=auto RUSTFLAGS="-Zcodegen-backend=$FORGE_BACKEND" $CARGO build --release --target $TRIPLE -p app 2>&1); check "plain cargo with the plugin and FORGE_LTO=auto" 0 $?
check "... no stub" "" "$(stubs $D)"
check "... runs" "$WANT" "$($D/app)"
rm -rf $W/target
log=$(FORGE_LTO=1 $FORGE build --release --target $TRIPLE -p app 2>&1); check "FORGE_LTO=1" 0 $?
check "... no stub" "" "$(stubs $D)"
rm -rf $W/target
log=$($FORGE build --target $TRIPLE -p app 2>&1); check "a debug build" 0 $?
check "... no stub" "" "$(stubs $W/target/$TRIPLE/debug)"

# Keep Rust callees whose only references are sym operands in other objects.
cat >> "$W/base/src/lib.rs" <<'EOF'
pub extern "C" fn for_app_asm() -> u32 { 40 }
pub extern "C" fn for_mid_asm() -> u32 { 2 }
EOF
cat >> "$W/mid/src/lib.rs" <<EOF
core::arch::global_asm!(".text", ".globl ${ASM_PREFIX}mid_entry", "${ASM_PREFIX}mid_entry:", "$ASM_BRANCH {f}", f = sym base::for_mid_asm);
extern "C" { pub fn mid_entry() -> u32; }
EOF
cat > "$W/app/src/main.rs" <<EOF
core::arch::global_asm!(".text", ".globl ${ASM_PREFIX}app_entry", "${ASM_PREFIX}app_entry:", "$ASM_BRANCH {f}", f = sym base::for_app_asm);
extern "C" { fn app_entry() -> u32; }
fn main() { println!("{}", unsafe { app_entry() + mid::mid_entry() }); }
EOF
log=$(FORGE_LTO_PRUNE=1 $FORGE build --release --target $TRIPLE -p app 2>&1)
st=$?; check "pruned LTO links assembly calls from the executable and another library" 0 $st
[ "$st" = 0 ] || echo "$log" | tail -15
check "both cross-crate assembly calls execute" 42 "$($D/app)"

# A test executable can use local-exec TLS. A cdylib linking the same
# deferred rlib in the same target directory must regenerate its object.
if [ "$TRIPLE" = x86_64-unknown-linux-gnu ]; then
    cat >> "$W/base/src/lib.rs" <<'EOF'
thread_local! {
    static COUNT: std::cell::Cell<u32> = const { std::cell::Cell::new(41) };
}
#[inline(never)]
pub fn bump_tls() -> u32 {
    COUNT.with(|count| {
        count.set(count.get() + 1);
        count.get()
    })
}
EOF
    cat >> "$W/both/src/lib.rs" <<'EOF'
#[no_mangle]
pub extern "C" fn both_tls() -> u32 { base::bump_tls() }
#[test]
fn tls_works() { assert_eq!(both_tls(), 42); }
EOF
    cd "$W/both" || exit 1
    export CARGO_TARGET_DIR="$T/tls-target"
    log=$("$FORGE" test --release --lib --no-store 2>&1)
    st=$?; check "test --release --lib links the TLS dependency" 0 $st
    [ $st = 0 ] || echo "$log" | tail -15
    check "the test binary uses a deferred rlib" "base" "$(stubs "$CARGO_TARGET_DIR/release")"
    log=$("$FORGE" test --release --no-store 2>&1)
    st=$?; check "test --release then links the cdylib" 0 $st
    if [ "$st" = 0 ]; then
        lib=$(find "$CARGO_TARGET_DIR/release" -name libboth.so -print -quit)
        check "TLS works in the shared object" "42 43" "$("$PYTHON" -c 'import ctypes, sys; f = ctypes.CDLL(sys.argv[1]).both_tls; print(f(), f())' "$lib" 2>&1)"
    else
        echo "$log" | tail -15
    fi
fi

echo
if [ $fails = 0 ]; then echo "all lazy-library tests passed"; else echo "$fails FAILED"; exit 1; fi
