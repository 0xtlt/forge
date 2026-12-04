#!/bin/sh
# End-to-end test of `forge --host-macros` (FORGE_HOST_MACROS=1): proc-macros
# and host libraries compiled by the Forge backend.
#
#   tests/run_forge_host_macros.sh [path/to/forge] [path/to/librustc_codegen_forge.dylib]
#
# Checks the routing (what Forge compiles with and without the option, for
# this machine and when cross-compiling), the artifacts cargo and the store
# keep when the option changes, what a proc-macro's own panic looks like, and
# the way back to LLVM: a proc-macro the plugin cannot compile, one rustc
# cannot load, one that crashes rustc; and what is not a reason to go back:
# a rustc something else killed once, a crate that crashes rustc whoever
# compiled its proc-macros.
#
# Works in a temporary directory with its own store. JOBS (default 4) caps
# cargo's jobs. The last section needs the crates of bench/realworld in
# cargo's registry cache, and is skipped without them.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
FORGE=${1:-$ROOT/target-plugin/release/forge}
export FORGE_BACKEND=${2:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
CARGO="$HOME/.cargo/bin/cargo +$TOOLCHAIN"
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-host-test.XXXXXX")
T=$(cd "$T" && pwd -P)
export FORGE_HOME=$T/home
export CARGO_BUILD_JOBS=${JOBS:-4}
unset RUSTFLAGS CARGO_TARGET_DIR RUSTC_WRAPPER FORGE_HOST_MACROS FORGE_STORE
trap 'rm -rf "$T"' EXIT
[ -x "$FORGE" ] || { echo "no forge binary at $FORGE"; exit 2; }
[ -f "$FORGE_BACKEND" ] || { echo "no plugin at $FORGE_BACKEND"; exit 2; }
if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "note  --host-macros is for Apple Arm64 hosts: nothing to test here"
  exit 0
fi

fails=0
check() { # check <name> <expected> <actual>
  if [ "$2" = "$3" ]; then echo "ok    $1"; else echo "FAIL  $1: expected '$2', got '$3'"; fails=$((fails + 1)); fi
}
contains() { # contains <name> <needle> <haystack>
  case "$3" in *"$2"*) echo "ok    $1" ;; *) echo "FAIL  $1: '$2' not in: $3"; fails=$((fails + 1)) ;; esac
}
lacks() { # lacks <name> <needle> <haystack>
  case "$3" in *"$2"*) echo "FAIL  $1: '$2' in: $3"; fails=$((fails + 1)) ;; *) echo "ok    $1" ;; esac
}
summary() { echo "$1" | grep '^forge: [0-9]* unit' | tail -1; }
compiled() { summary "$1" | sed -n 's/.*, \([0-9]*\) compiled.*/\1/p'; }
# Puts <file> in the place of <artifact>, as if the build had written it:
# same size, same modification time (what forge knows its artifacts by).
replace() { # replace <artifact> <file>
  check "the replacement has the artifact's size" "$(wc -c < "$1" | tr -d ' ')" "$(wc -c < "$2" | tr -d ' ')"
  touch -r "$1" $T/stamp && cp "$2" "$1" && touch -r $T/stamp "$1"
}
# The host units Forge compiled below a directory of the target directory,
# by the records the wrapper keeps next to their artifacts: "helper mac",
# "mac", "".
forge_host() { # forge_host <dir>
  find "$1" -path '*/.forge-host/*' -type f 2>/dev/null | sed 's|.*/lib\(.*\)-[0-9a-f]*$|\1|' | sort | tr '\n' ' ' | sed 's/ $//'
}
macro_dylib() { find target/release -name 'libmac-*.dylib' | head -1; }
# Each way back to LLVM in a store of its own: what one remembers (by
# compiler, plugin and command line, not by directory) is not the next
# one's business.
scenario() { # scenario <name>: a new workspace, a new store
  export FORGE_HOME=$T/home-$1
  workspace $T/$1
  cd $T/$1
}
# The backend in the key of a unit (FORGE_KEY_TRACE): the plugin or `llvm`.
backend_of() { # backend_of <trace dir> <crate>: one word per unit of that name
  for f in "$1/$2"-*; do sed -n '3p' "$f" | sed 's/^forge:.*/forge/'; done | sort | tr '\n' ' ' | sed 's/ $//'
}

# --- a workspace: an attribute macro, a library the macro, a build script
# --- and the program all use, and crates for each way a macro can fail
workspace() { # workspace <dir>
  mkdir -p $1/app/src $1/util/src $1/mac/src $1/helper/src $1/bad/src $1/once/src $1/dies/src
  cat > $1/Cargo.toml <<'EOF'
[workspace]
members = ["app", "util", "mac", "helper", "bad", "once", "dies"]
default-members = ["app"]
resolver = "2"

[profile.release]
panic = "abort"
EOF
  cat > $1/helper/Cargo.toml <<'EOF'
[package]
name = "helper"
version = "0.1.0"
edition = "2021"
EOF
  cat > $1/helper/src/lib.rs <<'EOF'
use std::sync::atomic::{AtomicU32, Ordering};
pub static DROPPED: AtomicU32 = AtomicU32::new(0);
pub struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        DROPPED.fetch_add(1, Ordering::SeqCst);
    }
}
#[inline(never)]
pub fn fail(message: &str) -> u32 {
    let _guard = Guard;
    if !message.is_empty() {
        panic!("{message}");
    }
    0
}
pub fn shout(s: &str) -> String {
    s.to_uppercase()
}
EOF
  cat > $1/mac/Cargo.toml <<'EOF'
[package]
name = "mac"
version = "0.1.0"
edition = "2021"

[lib]
proc-macro = true

[dependencies]
helper = { path = "../helper" }
EOF
  cat > $1/mac/src/lib.rs <<'EOF'
use proc_macro::{TokenStream, TokenTree};
use std::sync::atomic::Ordering;

/// `#[mac::counted] fn name() ...`: the item, and `fn name_tokens() -> usize`.
/// On its way it panics in a library, runs the destructor of the frame the
/// panic unwinds, and catches it: what a macro built on `syn` does all day.
#[proc_macro_attribute]
pub fn counted(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let before = helper::DROPPED.load(Ordering::SeqCst);
    let caught = std::panic::catch_unwind(|| helper::fail("caught inside the macro"));
    assert!(caught.is_err(), "the panic of the library is caught");
    assert_eq!(helper::DROPPED.load(Ordering::SeqCst), before + 1, "the unwound frame ran its destructor");
    let tokens: Vec<TokenTree> = item.clone().into_iter().collect();
    let at = tokens.iter().position(|t| t.to_string() == "fn").expect("a function");
    let name = tokens[at + 1].to_string();
    let more: TokenStream = format!("pub fn {name}_tokens() -> usize {{ {} }}", tokens.len()).parse().unwrap();
    item.into_iter().chain(more).collect()
}

#[proc_macro]
pub fn answer(_: TokenStream) -> TokenStream {
    helper::shout("42").parse().unwrap()
}

/// Panics the way a macro tells its user about a mistake.
#[proc_macro]
pub fn fail(_: TokenStream) -> TokenStream {
    helper::fail("the macro's own panic").to_string().parse().unwrap()
}

/// Has the compiler killed, the first time (`MAC_ONCE` names a file that
/// says it happened): what the system does when it is short of memory.
#[proc_macro]
pub fn once(_: TokenStream) -> TokenStream {
    let flag = std::env::var("MAC_ONCE").expect("MAC_ONCE");
    if !std::path::Path::new(&flag).exists() {
        std::fs::write(&flag, "killed").unwrap();
        let _ = std::process::Command::new("/bin/kill").args(["-9", &std::process::id().to_string()]).status();
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
    "1".parse().unwrap()
}

/// Kills the compiler, every time.
#[proc_macro]
pub fn die(_: TokenStream) -> TokenStream {
    std::process::abort()
}
EOF
  cat > $1/util/Cargo.toml <<'EOF'
[package]
name = "util"
version = "0.1.0"
edition = "2021"

[dependencies]
helper = { path = "../helper" }
mac = { path = "../mac" }

[build-dependencies]
helper = { path = "../helper" }
EOF
  cat > $1/util/build.rs <<'EOF'
fn main() {
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("gen.rs");
    std::fs::write(out, format!("pub const GENERATED: &str = {:?};\n", helper::shout("gen"))).unwrap();
}
EOF
  cat > $1/util/src/lib.rs <<'EOF'
include!(concat!(env!("OUT_DIR"), "/gen.rs"));
#[mac::counted]
pub fn seven() -> u32 {
    7
}
pub fn shout(s: &str) -> String {
    helper::shout(s)
}
EOF
  cat > $1/app/Cargo.toml <<'EOF'
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[dependencies]
util = { path = "../util" }
mac = { path = "../mac" }
EOF
  cat > $1/app/src/main.rs <<'EOF'
fn main() {
    let caught = std::panic::catch_unwind(|| if std::env::args().count() > 1 { panic!("boom") }).is_err();
    println!("{} {} {} {} {} {}", util::GENERATED, util::shout("x"), util::seven(), util::seven_tokens(), mac::answer!(), caught);
}
EOF
  for c in bad once dies; do
    printf '[package]\nname = "%s"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\nmac = { path = "../mac" }\n' $c > $1/$c/Cargo.toml
  done
  echo 'fn main() { println!("{}", mac::fail!()); }' > $1/bad/src/main.rs
  echo 'fn main() { println!("{}", mac::once!()); }' > $1/once/src/main.rs
  echo 'fn main() { println!("{}", mac::die!()); }' > $1/dies/src/main.rs
}

W=$T/ws
workspace $W
cd $W
( $CARGO build -q --release --target-dir $T/ref ) || { echo "reference cargo build failed"; exit 2; }
ref=$($T/ref/release/app)
check "reference build (cargo, LLVM)" "GEN X 7 8 42 false" "$ref"

# --- routing: without the option host code is LLVM's, with it Forge's
mkdir -p $T/trace0 $T/trace1
log=$(FORGE_KEY_TRACE=$T/trace0 $FORGE build --release 2>&1); st=$?
check "without the option: the build succeeds" 0 $st
check "without the option: same output as cargo's binary" "$ref" "$(./target/release/app)"
check "without the option: no host unit is Forge's" "" "$(forge_host target/release)"
check "without the option: the proc-macro's key says LLVM" "llvm" "$(backend_of $T/trace0 mac)"
check "without the option: the library is LLVM's for the host, Forge's for the target" "forge llvm" "$(backend_of $T/trace0 helper)"

log=$(FORGE_KEY_TRACE=$T/trace1 $FORGE build --release --host-macros 2>&1); st=$?
check "--host-macros: the build succeeds" 0 $st
check "--host-macros: same output as cargo's binary" "$ref" "$(./target/release/app)"
check "--host-macros: the proc-macro and its library are Forge's" "helper mac" "$(forge_host target/release)"
check "--host-macros: the proc-macro's key says Forge" "forge" "$(backend_of $T/trace1 mac)"
check "--host-macros: both builds of the library are Forge's" "forge forge" "$(backend_of $T/trace1 helper)"
check "--host-macros: the build script stays on LLVM" "llvm" "$(backend_of $T/trace1 build_script_build)"
contains "--host-macros: cargo compiled the host code again" "forge:" "$(summary "$log")"
lacks "--host-macros: no fallback" "warning" "$log"
log=$($FORGE build --release --host-macros 2>&1)
check "--host-macros: a no-op rebuild runs no rustc" "" "$(summary "$log")"
log=$(FORGE_HOST_MACROS=1 $FORGE build --release 2>&1)
check "FORGE_HOST_MACROS=1 is the same build" "" "$(summary "$log")"

# --- the option off again, and on again: cargo's artifacts follow, and the
# --- store has both
log=$($FORGE build --release 2>&1)
contains "option off: cargo's artifacts are invalidated" "forge:" "$(summary "$log")"
check "option off: ... and everything comes from the store" 0 "$(compiled "$log")"
check "option off: no host unit is Forge's" "" "$(forge_host target/release)"
check "option off: same output" "$ref" "$(./target/release/app)"
log=$(FORGE_HOST_MACROS=0 $FORGE build --release 2>&1)
check "FORGE_HOST_MACROS=0 is off" "" "$(summary "$log")"
log=$($FORGE build --release --host-macros 2>&1)
check "option on again: everything comes from the store" 0 "$(compiled "$log")"
check "option on again: the proc-macro and its library are Forge's" "helper mac" "$(forge_host target/release)"
check "option on again: same output" "$ref" "$(./target/release/app)"
log=$($FORGE build --release --llvm --host-macros 2>&1)
check "--llvm --host-macros: no host unit is Forge's" "" "$(forge_host target/release)"
check "--llvm --host-macros: same output" "$ref" "$(./target/release/app)"
log=$($FORGE build --release --host-macros --no-store 2>&1)
check "--host-macros --no-store: the proc-macro and its library are Forge's" "helper mac" "$(forge_host target/release)"
check "--host-macros --no-store: same output" "$ref" "$(./target/release/app)"

# --- an unwinding build, and the tests
log=$($FORGE build --host-macros 2>&1); st=$?
check "--host-macros, dev profile: the build succeeds" 0 $st
check "--host-macros, dev profile: catch_unwind works" "GEN X 7 8 42 true" "$(./target/debug/app x 2>/dev/null)"
# (The libraries of an unwinding build are shared by both sides, and Forge's
# with or without the option.)
check "--host-macros, dev profile: the proc-macro is Forge's" "mac" "$(forge_host target/debug)"
mkdir -p util/tests
printf '#[test]\nfn counted() {\n    assert_eq!(util::seven() as usize + util::seven_tokens(), 15);\n}\n' > util/tests/it.rs
log=$($FORGE test --host-macros -p util 2>&1); st=$?
check "forge test --host-macros passes" 0 $st
contains "forge test --host-macros ran the test" "1 passed" "$log"

# --- a proc-macro that panics on its input: rustc's error, as it is
log=$($FORGE build --release --host-macros -p bad 2>&1); st=$?
check "a macro's own panic fails the build" 101 $st
contains "... with rustc's error" "proc macro panicked" "$log"
contains "... and the macro's message" "the macro's own panic" "$log"
lacks "... no fallback to LLVM" "forge: warning" "$log"
contains "... a note names the option" 'forge: note: a proc-macro panicked while compiling `bad`; with --host-macros the Forge backend compiled the proc-macros it can load (`mac`)' "$log"
check "... the proc-macro is still Forge's" "helper mac" "$(forge_host target/release)"
llvm=$($CARGO build --release --target-dir $T/ref -p bad 2>&1)
rendered() { echo "$1" | sed -n '/^error: proc macro panicked/,/help: message/p'; }
check "... the same error as with cargo and LLVM" "$(rendered "$llvm")" "$(rendered "$log")"
log=$($FORGE build --release -p bad 2>&1)
lacks "... no note without the option" "forge: note" "$log"

# --- a proc-macro the plugin cannot compile: LLVM for it, as for any crate
scenario pn
log=$(FORGE_TEST_PANIC=mac $FORGE build --release --host-macros 2>&1); check "a proc-macro the plugin panics on does not fail the build" 0 $?
check "... and the program is right" "$ref" "$(./target/release/app)"
contains "... forge says it" 'the Forge backend panicked on `mac` (' "$(echo "$log" | grep '^forge: warning: ')"
check "... its library is still Forge's" "helper" "$(forge_host target/release)"

# --- a proc-macro whose code is not what was signed (the kernel kills the
# --- rustc that runs it; with no signature to check it is not code at
# --- all): LLVM for it and for the host library it links, and the build
# --- goes on
scenario ld
$FORGE build -q --release --host-macros; check "load failure: the first build succeeds" 0 $?
check "load failure: ... with Forge's proc-macro" "helper mac" "$(forge_host target/release)"
dylib=$(macro_dylib)
set -- $(otool -l "$dylib" | awk '/sectname __text/ { text = 1 } text && $1 == "size" { size = $2 } text && $1 == "offset" { print $2, size; exit }')
off=$1 size=$(($2))
{ head -c $off "$dylib"; head -c $size /dev/zero | LC_ALL=C tr '\0' '\245'; tail -c +$((off + size + 1)) "$dylib"; } > $T/broken.dylib
replace "$dylib" $T/broken.dylib
echo '// changed' >> util/src/lib.rs
log=$($FORGE build --release --host-macros 2>&1); st=$?
check "load failure: the build succeeds" 0 $st
check "load failure: ... and the program is right" "$ref" "$(./target/release/app)"
warn=$(echo "$log" | grep '^forge: warning: ')
check "load failure: one warning line" 1 "$(echo "$warn" | grep -c .)"
contains "load failure: ... that names the proc-macro" 'the proc-macro `mac`, compiled by the Forge backend, was loaded by a rustc that was killed by signal ' "$warn"
contains "load failure: ... after a second run, and the crate rustc was compiling" ', twice, before macro expansion was over (compiling `util`)' "$warn"
contains "load failure: ... and what forge does" 'using LLVM for it and for the host libraries it links, and continuing the build' "$warn"
check "load failure: no host unit is Forge's any more" "" "$(forge_host target/release)"
log=$($FORGE build --release --host-macros 2>&1)
check "load failure: the next build has nothing to do" "" "$(summary "$log")"
$FORGE clean -q
log=$($FORGE build --release --host-macros 2>&1); check "load failure: the build after a clean succeeds" 0 $?
warn=$(echo "$log" | grep '^forge: warning: ')
check "load failure: ... it warns again, once" 1 "$(echo "$warn" | grep -c .)"
contains "load failure: ... as a fallback of an earlier build" 'in an earlier build: `mac` and the host libraries it links are compiled with LLVM' "$warn"
lacks "load failure: ... without another failed attempt" "error" "$log"
check "load failure: ... and no host unit is Forge's" "" "$(forge_host target/release)"
check "load failure: ... same output" "$ref" "$(./target/release/app)"
# Without the option the fallback is nobody's business.
log=$($FORGE build --release 2>&1)
lacks "load failure: no warning without the option" "forge: warning" "$log"

# --- the same with a file rustc refuses by name, and without the store
scenario ln
$FORGE build -q --release --host-macros --no-store; check "unreadable proc-macro: the first build succeeds" 0 $?
dylib=$(macro_dylib)
{ echo "not a library"; head -c $(($(wc -c < "$dylib") - 14)) /dev/zero; } > $T/unreadable.dylib
replace "$dylib" $T/unreadable.dylib
echo '// changed' >> util/src/lib.rs
log=$($FORGE build --release --host-macros --no-store 2>&1); st=$?
check "unreadable proc-macro: the build succeeds" 0 $st
check "unreadable proc-macro: ... and the program is right" "$ref" "$(./target/release/app)"
contains "unreadable proc-macro: forge says what rustc said" 'the proc-macro `mac`, compiled by the Forge backend, could not be loaded by rustc (found invalid metadata files for crate `mac`, compiling `' "$(echo "$log" | grep '^forge: warning: ')"
check "unreadable proc-macro: no host unit is Forge's any more" "" "$(forge_host target/release)"

# --- a rustc that dies once (here the macro has it killed, as the system
# --- would): the wrapper runs it again, and nothing is blamed
scenario cr
log=$(MAC_ONCE=$T/once.flag $FORGE build --release --host-macros -p once 2>&1); st=$?
check "killed once: the build succeeds" 0 $st
check "killed once: ... and the program is right" "1" "$(./target/release/once)"
check "killed once: ... in one attempt" 1 "$(echo "$log" | grep -c 'Compiling once')"
lacks "killed once: no fallback" "forge: warning" "$log"
contains "killed once: a note says what happened" 'forge: note: rustc was killed by signal 9 while compiling `once`, and compiled it when run again: nothing is blamed' "$log"
check "killed once: the proc-macro is still Forge's" "helper mac" "$(forge_host target/release)"
$FORGE clean -q
log=$($FORGE build --release --host-macros -p once 2>&1)
lacks "killed once: nothing is remembered" "forge: " "$(echo "$log" | grep -v '^forge: [0-9]* unit')"

# --- a proc-macro that crashes rustc whoever compiled it: one attempt with
# --- LLVM's says so, the fallback is withdrawn, and the crash is rustc's to
# --- report
scenario dc
log=$($FORGE build --release --host-macros -p dies 2>&1); st=$?
check "a crash of the macro's own fails the build" 101 $st
check "... after one fallback of the proc-macro" 1 "$(echo "$log" | grep -c '^forge: warning: the proc-macro `mac`')"
contains "... that the attempt with LLVM's withdraws" 'forge: note: `dies` fails the same way with proc-macros compiled by LLVM: the Forge backend was not to blame, and the fallback is not remembered' "$log"
# (Then the crate itself, as for any crate whose rustc dies with the plugin
# loaded, then nothing is left to blame.)
check "... and three attempts" 3 "$(echo "$log" | grep -c 'could not compile `dies`')"
log=$($FORGE build --release --host-macros -p dies 2>&1); st=$?
check "the next build fails the same" 101 $st
check "... in one attempt" 1 "$(echo "$log" | grep -c 'could not compile `dies`')"
lacks "... and the proc-macro is not blamed again" 'the proc-macro `mac`' "$log"
check "... it is Forge's again" "helper mac" "$(forge_host target/release)"
log=$($FORGE build --release --host-macros 2>&1); st=$?
check "... and the rest of the workspace builds with it" "0 $ref" "$st $(./target/release/app)"
lacks "... without a warning about it" 'the proc-macro `mac`' "$log"

# --- cross-compiling: the proc-macro, its library and the build script's
# --- are code for this machine, whatever the target
export FORGE_HOME=$T/home
cd $W
if $HOME/.cargo/bin/rustup target list --installed --toolchain nightly 2>/dev/null | grep -qx x86_64-unknown-linux-gnu; then
  X=x86_64-unknown-linux-gnu
  mkdir -p $T/tracex
  log=$(FORGE_KEY_TRACE=$T/tracex $FORGE build --release --host-macros --target $X -p util 2>&1); st=$?
  check "cross: the build succeeds" 0 $st
  lacks "cross: no fallback" "warning" "$log"
  check "cross: the proc-macro and the host library are Forge's" "helper mac" "$(forge_host target/release)"
  check "cross: the target's units have no host record" "" "$(forge_host target/$X/release)"
  check "cross: the proc-macro is code for this machine" "arm64" "$(lipo -archs "$(macro_dylib)" 2>/dev/null)"
  # The headers of the object files in the rlibs of a crate: relocatable
  # ELF for x86-64, Mach-O for Arm64.
  objects() { # objects <dir> <lib>
    for a in $(find $1 -name "lib$2-*.rlib" -not -path '*/.forge-*'); do
      hex=$(xxd -p $a | tr -d '\n')
      case "$hex" in *7f454c4602010100000000000000000001003e00*) echo elf-x86_64 ;; esac
      case "$hex" in *cffaedfe0c000001*) echo macho-arm64 ;; esac
    done | sort -u | tr '\n' ' ' | sed 's/ $//'
  }
  check "cross: the target's objects are the target's" "elf-x86_64" "$(objects $W/target/$X/release util)"
  check "cross: the host library's objects are this machine's" "macho-arm64" "$(objects $W/target/release helper)"
  check "cross: the proc-macro's unit is the one of a build for this machine" "$(ls $T/trace1 | grep '^mac-')" "$(ls $T/tracex | grep '^mac-')"
  check "cross: the build script stays on LLVM" "llvm" "$(backend_of $T/tracex build_script_build)"
  log=$($FORGE build --release --target $X -p util 2>&1); st=$?
  check "cross, option off: the build succeeds" 0 $st
  check "cross, option off: no host unit is Forge's" "" "$(forge_host target/release)"
else
  echo "note  no x86_64-unknown-linux-gnu standard library: cross-compilation is not tested"
fi

# --- a real proc-macro chain: serde's derives (proc-macro2, quote, syn,
# --- serde_derive), re-exported by serde
mkdir -p $T/rw && cp -R $ROOT/bench/realworld/Cargo.toml $ROOT/bench/realworld/src $T/rw/
cp $ROOT/bench/realworld/Cargo.lock $T/rw/ 2>/dev/null
cd $T/rw
if $CARGO build -q --release --offline --target-dir $T/ref-rw 2>/dev/null; then
  log=$($FORGE build --release --offline --host-macros 2>&1); st=$?
  check "realworld: the build succeeds" 0 $st
  lacks "realworld: no fallback" "warning" "$log"
  check "realworld: same output as cargo's binary" "$($T/ref-rw/release/realworld | md5)" "$(./target/release/realworld | md5)"
  check "realworld: the proc-macro chain is Forge's" "proc_macro2 quote serde_derive syn unicode_ident" "$(forge_host target/release)"
  cp target/release/realworld $T/realworld.host
  log=$($FORGE build --release --offline 2>&1)
  check "realworld: the program is the same file without the option" "$(md5 -q target/release/realworld)" "$(md5 -q $T/realworld.host)"
else
  echo "note  bench/realworld's crates are not in cargo's cache: the serde chain is not tested"
fi

echo
[ $fails -eq 0 ] && echo "all forge host-macro tests passed" || echo "$fails FAILED"
exit $fails
