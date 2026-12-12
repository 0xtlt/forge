#!/bin/sh
# End-to-end test of `forge --host-macros` (the default on macOS and glibc
# Linux, Arm64 and x64; off with --no-host-macros or FORGE_HOST_MACROS=0):
# proc-macros and host libraries compiled by the Forge backend.
#
#   tests/run_forge_host_macros.sh [path/to/forge] [path/to/librustc_codegen_forge.dylib|.so]
#
# Checks the routing (what Forge compiles with and without the option, for
# this machine and when cross-compiling), the artifacts cargo and the store
# keep when the option changes, the host code plain cargo (rust-analyzer's
# `cargo check`) and forge share, what a proc-macro's own panic looks like,
# and the way back to LLVM: a proc-macro the plugin cannot compile, one rustc
# cannot load, one that crashes rustc; and what is not a reason to go back:
# a rustc something else killed once, a crate that crashes rustc whoever
# compiled its proc-macros.
#
# Works in a temporary directory with its own store, and needs python3.
# JOBS (default 4) caps cargo's jobs. The last section needs the crates of
# bench/realworld in cargo's registry cache, and is skipped without them.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
case "$(uname -s)" in Darwin) DLL=dylib ;; *) DLL=so ;; esac
FORGE=${1:-$ROOT/target-plugin/release/forge}
export FORGE_BACKEND=${2:-$ROOT/target-plugin/release/librustc_codegen_forge.$DLL}
CARGO="$HOME/.cargo/bin/cargo +$TOOLCHAIN"
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-host-test.XXXXXX")
T=$(cd "$T" && pwd -P)
export FORGE_HOME=$T/home
export CARGO_BUILD_JOBS=${JOBS:-4}
unset RUSTFLAGS CARGO_TARGET_DIR RUSTC_WRAPPER FORGE_HOST_MACROS FORGE_STORE
trap 'rm -rf "$T"' EXIT
[ -x "$FORGE" ] || { echo "no forge binary at $FORGE"; exit 2; }
[ -f "$FORGE_BACKEND" ] || { echo "no plugin at $FORGE_BACKEND"; exit 2; }
case "$(uname -s) $(uname -m)" in
  "Darwin arm64" | "Darwin x86_64") ;;
  "Linux aarch64" | "Linux x86_64")
    getconf GNU_LIBC_VERSION >/dev/null 2>&1 || { echo "note  --host-macros is for glibc Linux hosts: nothing to test here"; exit 0; } ;;
  *) echo "note  --host-macros is for macOS and glibc Linux (Arm64, x64) hosts: nothing to test here"; exit 0 ;;
esac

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
# The packages cargo compiled or checked: "mac util", "".
units() { echo "$1" | sed -En 's/^ *(Compiling|Checking) ([^ ]*) .*/\2/p' | sort -u | tr '\n' ' ' | sed 's/ $//'; }
md5of() { if command -v md5sum >/dev/null; then md5sum | cut -d' ' -f1; else md5 -q; fi; }
# The machine a Mach-O or ELF file is code for: arm64, x86_64.
machine() { # machine <file>
  case "$(od -An -v -tx1 -N20 "$1" | tr -d ' \n')" in
    cffaedfe0c000001*) echo arm64 ;; cffaedfe07000001*) echo x86_64 ;;
    7f454c46*) case "$(od -An -v -tx1 -j18 -N2 "$1" | tr -d ' \n')" in b700) echo arm64 ;; 3e00) echo x86_64 ;; *) echo elf ;; esac ;;
    *) echo unknown ;;
  esac
}
# The offset and size of the code of a shared library (`__text`, `.text`).
text_section() { # text_section <library>
  if [ "$(uname -s)" = Darwin ]; then
    otool -l "$1" | awk '/sectname __text/ { text = 1 } text && $1 == "size" { size = $2 } text && $1 == "offset" { print $2, size; exit }'
  else
    LC_ALL=C readelf -S -W "$1" | awk '$2 == ".text" { print "0x" $5, "0x" $6; exit } $3 == ".text" { print "0x" $6, "0x" $7; exit }'
  fi
}
compiled() { summary "$1" | sed -n 's/.*, \([0-9]*\) compiled.*/\1/p'; }
# Puts <file> in the place of <artifact>, as if the build had written it:
# same size, same modification time (what forge knows its artifacts by).
replace() { # replace <artifact> <file>
  check "the replacement has the artifact's size" "$(wc -c < "$1" | tr -d ' ')" "$(wc -c < "$2" | tr -d ' ')"
  touch -r "$1" $T/stamp && cp "$2" "$1" && touch -r $T/stamp "$1"
}
# Says in the record of <artifact> that Forge wrote the file there now: a
# record stands for the very file Forge wrote (its stamp has the inode and
# the ctime, which no copy keeps), so a replaced artifact is nobody's.
forged() { # forged <artifact>
  python3 - "$1" <<'EOF'
import os, sys
art = sys.argv[1]
d, name = os.path.split(art)
rec = os.path.join(d, ".forge-host", os.path.splitext(name)[0])
st = os.stat(art)
s = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns // 10**9, st.st_mtime_ns % 10**9, st.st_ctime_ns // 10**9, st.st_ctime_ns % 10**9)
with open(rec) as f:
    lines = f.read().split("\n")
head = lines[0].split("\t")
head[4] = ":".join(map(str, s))
lines[0] = "\t".join(head)
with open(rec, "w") as f:
    f.write("\n".join(lines))
EOF
}
# The host units Forge compiled below a directory of the target directory,
# by the records the wrapper keeps next to their artifacts: "helper mac",
# "mac", "".
forge_host() { # forge_host <dir>
  find "$1" -path '*/.forge-host/*' -type f 2>/dev/null | sed 's|.*/lib\(.*\)-[0-9a-f]*$|\1|' | sort | tr '\n' ' ' | sed 's/ $//'
}
macro_dylib() { find target/${1:-release} -name "libmac-*.$DLL" -not -path '*/.forge-*' | head -1; }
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
  for f in "$1/$2"-*; do grep -m1 -E '^(forge:|llvm$)' "$f" | sed 's/^forge:.*/forge/'; done | sort | tr '\n' ' ' | sed 's/ $//'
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

# --- routing: with --no-host-macros host code is LLVM's, by default Forge's
mkdir -p $T/trace0 $T/trace1
log=$(FORGE_KEY_TRACE=$T/trace0 $FORGE build --release --no-host-macros 2>&1); st=$?
check "--no-host-macros: the build succeeds" 0 $st
check "--no-host-macros: same output as cargo's binary" "$ref" "$(./target/release/app)"
check "--no-host-macros: no host unit is Forge's" "" "$(forge_host target/release)"
check "--no-host-macros: the proc-macro's key says LLVM" "llvm" "$(backend_of $T/trace0 mac)"
check "--no-host-macros: the library is LLVM's for the host, Forge's for the target" "forge llvm" "$(backend_of $T/trace0 helper)"
lacks "--no-host-macros: nothing to say about the option" "host-macros" "$log"

log=$(FORGE_KEY_TRACE=$T/trace1 $FORGE build --release 2>&1); st=$?
check "default: the build succeeds" 0 $st
check "default: same output as cargo's binary" "$ref" "$(./target/release/app)"
check "default: the proc-macro and its library are Forge's" "helper mac" "$(forge_host target/release)"
check "default: the proc-macro's key says Forge" "forge" "$(backend_of $T/trace1 mac)"
check "default: both builds of the library are Forge's" "forge forge" "$(backend_of $T/trace1 helper)"
check "default: the build script stays on LLVM" "llvm" "$(backend_of $T/trace1 build_script_build)"
contains "default: cargo compiled the host code again" "forge:" "$(summary "$log")"
lacks "default: no fallback" "warning" "$log"
lacks "default: nothing to say about the option" "host-macros" "$log"
log=$($FORGE build --release 2>&1)
check "default: a no-op rebuild runs no rustc" "" "$(summary "$log")"
log=$($FORGE build --release --host-macros 2>&1)
check "--host-macros is the same build" "" "$(summary "$log")"
log=$(FORGE_HOST_MACROS=1 $FORGE build --release 2>&1)
check "FORGE_HOST_MACROS=1 is the same build" "" "$(summary "$log")"
log=$(FORGE_HOST_MACROS=0 $FORGE build --release --host-macros 2>&1)
check "--host-macros wins over FORGE_HOST_MACROS=0" "" "$(summary "$log")"
log=$($FORGE build --release --no-host-macros --host-macros 2>&1)
check "the last flag wins: --no-host-macros --host-macros is on" "" "$(summary "$log")"

# --- the option off again, and on again: cargo's artifacts follow, and the
# --- store has both
log=$($FORGE build --release --host-macros --no-host-macros 2>&1)
contains "option off (the last flag): cargo's artifacts are invalidated" "forge:" "$(summary "$log")"
check "option off: ... and everything comes from the store" 0 "$(compiled "$log")"
check "option off: no host unit is Forge's" "" "$(forge_host target/release)"
check "option off: same output" "$ref" "$(./target/release/app)"
log=$(FORGE_HOST_MACROS=0 $FORGE build --release 2>&1)
check "FORGE_HOST_MACROS=0 is off" "" "$(summary "$log")"
log=$(FORGE_HOST_MACROS=1 $FORGE build --release --no-host-macros 2>&1)
check "--no-host-macros wins over FORGE_HOST_MACROS=1" "" "$(summary "$log")"
log=$($FORGE build --release 2>&1)
check "option on again: everything comes from the store" 0 "$(compiled "$log")"
check "option on again: the proc-macro and its library are Forge's" "helper mac" "$(forge_host target/release)"
check "option on again: same output" "$ref" "$(./target/release/app)"
log=$($FORGE build --release --llvm 2>&1)
check "--llvm: no host unit is Forge's" "" "$(forge_host target/release)"
check "--llvm: same output" "$ref" "$(./target/release/app)"
log=$($FORGE build --release --no-store 2>&1)
check "--no-store: the proc-macro and its library are Forge's" "helper mac" "$(forge_host target/release)"
check "--no-store: same output" "$ref" "$(./target/release/app)"

# --- plain cargo (rust-analyzer's `cargo check`, `cargo build`) and forge
# --- share host code, whoever compiled it: an up-to-date proc-macro cargo
# --- compiled is kept, and switching from one to the other compiles
# --- nothing again, in either order and with the option on or off
# Here the proc-macro's library is host code only, as syn and quote are for
# most proc-macros: `util` calls `helper` from its build script only.
host_only() {
  awk '/^helper/ && !done { done = 1; next } 1' util/Cargo.toml > $T/Cargo.toml && cat $T/Cargo.toml > util/Cargo.toml
  sed 's/helper::shout(s)/s.to_uppercase()/' util/src/lib.rs > $T/lib.rs && cat $T/lib.rs > util/src/lib.rs
}
for opt in "" --no-host-macros; do
  name="cargo then forge${opt:+ $opt}"
  scenario "share-cargo$opt"
  host_only
  log=$($CARGO check -p util 2>&1); check "$name: cargo check (rust-analyzer) succeeds" 0 $?
  cp "$(macro_dylib debug)" $T/cargo-mac
  log=$($FORGE build -p util $opt 2>&1); st=$?
  check "$name: forge build succeeds" 0 $st
  check "$name: forge build keeps cargo's proc-macro and build script" "util" "$(units "$log")"
  check "$name: ... the very file cargo wrote" "$(md5of < $T/cargo-mac)" "$(md5of < "$(macro_dylib debug)")"
  for round in 1 2; do
    check "$name: round $round: cargo check compiles nothing" "" "$(units "$($CARGO check -p util 2>&1)")"
    check "$name: round $round: forge build compiles nothing" "" "$(units "$($FORGE build -p util $opt 2>&1)")"
    check "$name: round $round: forge check compiles nothing" "" "$(units "$($FORGE check -p util $opt 2>&1)")"
  done
  log=$($CARGO build -p util 2>&1)
  check "$name: cargo build compiles the target code again, not the host code" "util" "$(units "$log")"
  log=$($FORGE build -p util $opt 2>&1)
  check "$name: ... and forge build compiles it again with Forge" "util" "$(units "$log")"
  check "$name: ... still with cargo's proc-macro" "$(md5of < $T/cargo-mac)" "$(md5of < "$(macro_dylib debug)")"

  name="forge then cargo${opt:+ $opt}"
  scenario "share-forge$opt"
  host_only
  $FORGE build -q -p util $opt; check "$name: forge build succeeds" 0 $?
  [ -z "$opt" ] && check "$name: ... with Forge's proc-macro" "mac" "$(forge_host target/debug)"
  # Once: cargo compiles again the host code a build of Forge's compiled
  # (it depends on Forge's configuration, which cargo does not know).
  log=$($CARGO check -p util 2>&1); check "$name: cargo check succeeds" 0 $?
  log=$($FORGE build -p util $opt 2>&1); st=$?
  check "$name: forge build then keeps cargo's host code" "0 util" "$st $(units "$log")"
  for round in 1 2; do
    check "$name: round $round: cargo check compiles nothing" "" "$(units "$($CARGO check -p util 2>&1)")"
    check "$name: round $round: forge build compiles nothing" "" "$(units "$($FORGE build -p util $opt 2>&1)")"
    check "$name: round $round: forge check compiles nothing" "" "$(units "$($FORGE check -p util $opt 2>&1)")"
  done
done
# A library both the proc-macro and the target code use: cargo compiles it
# with the target's debuginfo for a build, and without for a check, so
# `cargo check` and `cargo build` have a proc-macro each, forge or not.
# Switching still compiles nothing again.
name="library of both"
scenario share-both
$CARGO check -q -p util && $FORGE build -q -p util && $CARGO check -q -p util && $FORGE build -q -p util
check "$name: cargo check, forge build, twice, succeed" 0 $?
for round in 1 2; do
  check "$name: round $round: cargo check compiles nothing" "" "$(units "$($CARGO check -p util 2>&1)")"
  check "$name: round $round: forge build compiles nothing" "" "$(units "$($FORGE build -p util 2>&1)")"
  check "$name: round $round: forge check compiles nothing" "" "$(units "$($FORGE check -p util 2>&1)")"
done
# Editing the proc-macro: each command compiles it again. When forge does
# first, cargo compiles Forge's once more, and from there forge keeps
# cargo's; when cargo does first, forge keeps cargo's at once.
scenario share-edit
host_only
$CARGO check -q -p util && $FORGE build -q -p util
echo '// edited' >> mac/src/lib.rs
log=$($FORGE build -p util 2>&1); st=$?
check "edited proc-macro, forge first: forge build compiles it, and what uses it" "0 mac util" "$st $(units "$log")"
check "edited proc-macro, forge first: ... with Forge" "mac" "$(forge_host target/debug)"
log=$($CARGO check -p util 2>&1); st=$?
check "edited proc-macro, forge first: cargo check compiles it once more" "0 mac util" "$st $(units "$log")"
log=$($FORGE build -p util 2>&1); st=$?
check "edited proc-macro, forge first: forge build then keeps cargo's" "0 util" "$st $(units "$log")"
check "edited proc-macro, forge first: and cargo check compiles nothing" "" "$(units "$($CARGO check -p util 2>&1)")"
sed 's/"42"/"43"/' mac/src/lib.rs > $T/lib.rs && cat $T/lib.rs > mac/src/lib.rs
log=$($CARGO check -p util 2>&1); st=$?
check "edited proc-macro, cargo first: cargo check compiles it, and what uses it" "0 mac util" "$st $(units "$log")"
log=$($FORGE build -p app 2>&1); st=$?
check "edited proc-macro, cargo first: forge build keeps cargo's" "0 app util" "$st $(units "$log")"
check "edited proc-macro, cargo first: ... and the program has its new code" "GEN X 7 8 43 false" "$(./target/debug/app)"
check "edited proc-macro, cargo first: then cargo check compiles nothing" "" "$(units "$($CARGO check -p util 2>&1)")"
export FORGE_HOME=$T/home
cd $W

# --- an unwinding build, and the tests
log=$($FORGE build 2>&1); st=$?
check "dev profile: the build succeeds" 0 $st
check "dev profile: catch_unwind works" "GEN X 7 8 42 true" "$(./target/debug/app x 2>/dev/null)"
# (The libraries of an unwinding build are shared by both sides, and Forge's
# with or without the option.)
check "dev profile: the proc-macro is Forge's" "mac" "$(forge_host target/debug)"
mkdir -p util/tests
printf '#[test]\nfn counted() {\n    assert_eq!(util::seven() as usize + util::seven_tokens(), 15);\n}\n' > util/tests/it.rs
log=$($FORGE test -p util 2>&1); st=$?
check "forge test passes" 0 $st
contains "forge test ran the test" "1 passed" "$log"

# --- a proc-macro that panics on its input: rustc's error, as it is
log=$($FORGE build --release --host-macros -p bad 2>&1); st=$?
check "a macro's own panic fails the build" 101 $st
contains "... with rustc's error" "proc macro panicked" "$log"
contains "... and the macro's message" "the macro's own panic" "$log"
lacks "... no fallback to LLVM" "forge: warning" "$log"
contains "... a note names the option" 'forge: note: a proc-macro panicked while compiling `bad`; the Forge backend compiled the proc-macros it can load (`mac`). If the panic is not the macro'"'"'s own, build with --no-host-macros to compare.' "$log"
check "... the proc-macro is still Forge's" "helper mac" "$(forge_host target/release)"
llvm=$($CARGO build --release --target-dir $T/ref -p bad 2>&1)
rendered() { echo "$1" | sed -n '/^error: proc macro panicked/,/help: message/p'; }
check "... the same error as with cargo and LLVM" "$(rendered "$llvm")" "$(rendered "$log")"
log=$($FORGE build --release --no-host-macros -p bad 2>&1)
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
$FORGE build -q --release; check "load failure: the first build succeeds" 0 $?
check "load failure: ... with Forge's proc-macro" "helper mac" "$(forge_host target/release)"
dylib=$(macro_dylib)
set -- $(text_section "$dylib")
off=$(($1)) size=$(($2))
# On macOS any byte will do: the code is no longer what was signed. On
# Linux, an instruction that traps: `udf #0` (zeros) on Arm64, `ud2` on x64.
case "$(uname -s) $(machine "$dylib")" in
  Darwin*) fill() { head -c $1 /dev/zero | LC_ALL=C tr '\0' '\245'; } ;;
  *arm64) fill() { head -c $1 /dev/zero; } ;;
  *) fill() { LC_ALL=C awk -v n=$(($1 / 2 + 1)) 'BEGIN { for (i = 0; i < n; i++) printf "%c%c", 15, 11 }' | head -c $1; } ;;
esac
{ head -c $off "$dylib"; fill $size; tail -c +$((off + size + 1)) "$dylib"; } > $T/broken.$DLL
replace "$dylib" $T/broken.$DLL
forged "$dylib"
echo '// changed' >> util/src/lib.rs
log=$($FORGE build --release 2>&1); st=$?
check "load failure: the build succeeds" 0 $st
check "load failure: ... and the program is right" "$ref" "$(./target/release/app)"
warn=$(echo "$log" | grep '^forge: warning: ')
check "load failure: one warning line" 1 "$(echo "$warn" | grep -c .)"
contains "load failure: ... that names the proc-macro" 'the proc-macro `mac`, compiled by the Forge backend, was loaded by a rustc that was killed by signal ' "$warn"
contains "load failure: ... after a second run, and the crate rustc was compiling" ', twice, before macro expansion was over (compiling `util`)' "$warn"
contains "load failure: ... and what forge does" 'using LLVM for it and for the host libraries it links, and continuing the build' "$warn"
check "load failure: no host unit is Forge's any more" "" "$(forge_host target/release)"
log=$($FORGE build --release 2>&1)
check "load failure: the next build has nothing to do" "" "$(summary "$log")"
$FORGE clean -q
log=$($FORGE build --release 2>&1); check "load failure: the build after a clean succeeds" 0 $?
warn=$(echo "$log" | grep '^forge: warning: ')
check "load failure: ... it warns again, once" 1 "$(echo "$warn" | grep -c .)"
contains "load failure: ... as a fallback of an earlier build" 'in an earlier build: `mac` and the host libraries it links are compiled with LLVM' "$warn"
lacks "load failure: ... without another failed attempt" "error" "$log"
check "load failure: ... and no host unit is Forge's" "" "$(forge_host target/release)"
check "load failure: ... same output" "$ref" "$(./target/release/app)"
# Without the option the fallback is nobody's business.
log=$($FORGE build --release --no-host-macros 2>&1)
lacks "load failure: no warning without the option" "forge: warning" "$log"

# --- the same with a file rustc refuses by name, and without the store
scenario ln
$FORGE build -q --release --host-macros --no-store; check "unreadable proc-macro: the first build succeeds" 0 $?
dylib=$(macro_dylib)
{ echo "not a library"; head -c $(($(wc -c < "$dylib") - 14)) /dev/zero; } > $T/unreadable.$DLL
replace "$dylib" $T/unreadable.$DLL
forged "$dylib"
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
HOST_ARCH=$(uname -m | sed 's/aarch64/arm64/')
case "$(uname -s)" in Darwin) HOST_FORMAT=macho-$HOST_ARCH ;; *) HOST_FORMAT=elf-$HOST_ARCH ;; esac
case "$(uname -s) $HOST_ARCH" in "Linux x86_64") X=aarch64-unknown-linux-gnu X_FORMAT=elf-arm64 ;; *) X=x86_64-unknown-linux-gnu X_FORMAT=elf-x86_64 ;; esac
if $HOME/.cargo/bin/rustup target list --installed --toolchain $TOOLCHAIN 2>/dev/null | grep -qx $X; then
  mkdir -p $T/tracex
  log=$(FORGE_KEY_TRACE=$T/tracex $FORGE build --release --target $X -p util 2>&1); st=$?
  check "cross: the build succeeds" 0 $st
  lacks "cross: no fallback" "warning" "$log"
  check "cross: the proc-macro and the host library are Forge's" "helper mac" "$(forge_host target/release)"
  check "cross: the target's units have no host record" "" "$(forge_host target/$X/release)"
  check "cross: the proc-macro is code for this machine" "$HOST_ARCH" "$(machine "$(macro_dylib)")"
  # The headers of the object files in the rlibs of a crate: relocatable
  # ELF or Mach-O, for x86-64 or Arm64.
  objects() { # objects <dir> <lib>
    for a in $(find $1 -name "lib$2-*.rlib" -not -path '*/.forge-*'); do
      hex=$(od -An -v -tx1 $a | tr -d ' \n')
      case "$hex" in *7f454c4602010100000000000000000001003e00*) echo elf-x86_64 ;; esac
      case "$hex" in *7f454c460201010000000000000000000100b700*) echo elf-arm64 ;; esac
      case "$hex" in *cffaedfe0c000001*) echo macho-arm64 ;; esac
      case "$hex" in *cffaedfe07000001*) echo macho-x86_64 ;; esac
    done | sort -u | tr '\n' ' ' | sed 's/ $//'
  }
  check "cross: the target's objects are the target's" "$X_FORMAT" "$(objects $W/target/$X/release util)"
  check "cross: the host library's objects are this machine's" "$HOST_FORMAT" "$(objects $W/target/release helper)"
  # (Not the key of the first build for this machine: that one built `app`,
  # whose libraries are without native code until a link needs it
  # (FORGE_LAZY_LIBS), the host library too; this one publishes `util`'s
  # rlib, and keeps it. The proc-macro links that library.)
  [ "$(ls $T/trace1 | grep '^mac-')" = "$(ls $T/tracex | grep '^mac-')" ] || echo "note  cross: the proc-macro's key is not the one of the first build for this machine (another selection)"
  check "cross: the build script stays on LLVM" "llvm" "$(backend_of $T/tracex build_script_build)"
  # The same selection for this machine, in the same target directory:
  # cargo compiles the proc-macro, the build script and the library they
  # link for this machine in both builds, and they stay up to date, as
  # plain cargo's do.
  $CARGO build -q --release --target $X -p util --target-dir $T/refx 2>/dev/null
  plain=$($CARGO build --release -p util --target-dir $T/refx 2>&1)
  log=$($FORGE build --release -p util 2>&1); st=$?
  check "cross, then for this machine: the build succeeds" 0 $st
  check "cross, then for this machine: what plain cargo compiles" "$(units "$plain")" "$(units "$log")"
  lacks "cross, then for this machine: the proc-macro is up to date" "mac" "$(units "$log")"
  for round in 1 2; do
    log=$($FORGE build --release --target $X -p util 2>&1)
    check "switch $round: the cross build compiles nothing" "" "$(units "$log")"
    log=$($FORGE build --release -p util 2>&1)
    check "switch $round: the build for this machine compiles nothing" "" "$(units "$log")"
  done
  log=$($FORGE build --release --no-host-macros --target $X -p util 2>&1); st=$?
  check "cross, option off: the build succeeds" 0 $st
  check "cross, option off: no host unit is Forge's" "" "$(forge_host target/release)"
else
  echo "note  no $X standard library: cross-compilation is not tested"
fi

# --- a real proc-macro chain: serde's derives (proc-macro2, quote, syn,
# --- serde_derive), re-exported by serde
mkdir -p $T/rw && cp -R $ROOT/bench/realworld/Cargo.toml $ROOT/bench/realworld/src $T/rw/
cp $ROOT/bench/realworld/Cargo.lock $T/rw/ 2>/dev/null
cd $T/rw
if $CARGO build -q --release --offline --target-dir $T/ref-rw 2>/dev/null; then
  log=$($FORGE build --release --offline 2>&1); st=$?
  check "realworld: the build succeeds" 0 $st
  lacks "realworld: no fallback" "warning" "$log"
  check "realworld: same output as cargo's binary" "$($T/ref-rw/release/realworld | md5of)" "$(./target/release/realworld | md5of)"
  check "realworld: the proc-macro chain is Forge's" "proc_macro2 quote serde_derive syn unicode_ident" "$(forge_host target/release)"
  cp target/release/realworld $T/realworld.host
  log=$($FORGE build --release --offline --no-host-macros 2>&1)
  check "realworld: the program is the same file without the option" "$(md5of < target/release/realworld)" "$(md5of < $T/realworld.host)"
else
  echo "note  bench/realworld's crates are not in cargo's cache: the serde chain is not tested"
fi

echo
[ $fails -eq 0 ] && echo "all forge host-macro tests passed" || echo "$fails FAILED"
exit $fails
