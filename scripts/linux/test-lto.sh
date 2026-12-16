#!/bin/sh
# Whole-program mode (the default of `forge build --release`) for aarch64
# Linux, or x86_64 Linux with FORGE_LINUX_ARCH=amd64: a two-crate program
# whose panics cross the crates is built by `forge` three ways (default,
# FORGE_LTO=0, --llvm), linked and run in the container. The three must
# print the same; only the default build carries Forge IR, and its binary
# is not the larger one.
#
#   scripts/linux/test-lto.sh [path/to/forge] [path/to/librustc_codegen_forge.dylib]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
FORGE=${1:-$ROOT/target-plugin/release/forge}
export FORGE_BACKEND=${2:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
case "${FORGE_LINUX_ARCH:-arm64}" in
amd64) TRIPLE=x86_64-unknown-linux-gnu ;;
*) TRIPLE=aarch64-unknown-linux-gnu ;;
esac
unset RUSTFLAGS CARGO_TARGET_DIR RUSTC_WRAPPER FORGE_LTO
. "$HERE/env.sh"
# Inside the repository: the container mounts it.
D=$ROOT/target-linux/test-lto
mkdir -p "$D/dep/src" "$D/app/src"
cat > "$D/Cargo.toml" <<'EOF'
[workspace]
members = ["dep", "app"]
resolver = "2"
EOF
cat > "$D/dep/Cargo.toml" <<'EOF'
[package]
name = "dep"
version = "0.1.0"
edition = "2021"
EOF
cat > "$D/dep/src/lib.rs" <<'EOF'
pub struct Guard(pub &'static str);
impl Drop for Guard {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
#[inline(never)]
pub fn checked_div(a: i64, b: i64) -> i64 {
    let _g = Guard("checked_div");
    if b == 0 {
        panic!("division of {a} by zero");
    }
    a / b
}
pub fn sum_with<F: Fn(i64) -> i64>(xs: &[i64], f: F) -> i64 {
    let _g = Guard("sum_with");
    xs.iter().map(|&x| f(x)).sum()
}
#[inline(never)]
pub fn parse_all(items: &[&str]) -> Vec<i64> {
    let _g = Guard("parse_all");
    items.iter().map(|s| s.parse::<i64>().unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))).collect()
}
pub fn nested(depth: u32) -> u32 {
    let _g = Guard("nested");
    if depth == 0 {
        std::panic::resume_unwind(Box::new(7u32));
    }
    nested(depth - 1) + 1
}
EOF
cat > "$D/app/Cargo.toml" <<'EOF'
[package]
name = "app"
version = "0.1.0"
edition = "2021"
[dependencies]
dep = { path = "../dep" }
EOF
cat > "$D/app/src/main.rs" <<'EOF'
use std::panic::{catch_unwind, AssertUnwindSafe};
fn main() {
    std::panic::set_hook(Box::new(|i| println!("hook: {}", i.payload().downcast_ref::<String>().map(String::as_str).unwrap_or("?"))));
    let n = std::env::args().count() as i64 - 1;
    println!("{}", dep::checked_div(84, n + 2));
    let r = catch_unwind(|| dep::checked_div(1, n));
    println!("div: {:?}", r.is_err());
    let r = catch_unwind(AssertUnwindSafe(|| dep::sum_with(&[4, 2, 0, 1], |x| dep::checked_div(100, x + n))));
    println!("sum: {:?}", r.map_err(|e| e.downcast_ref::<String>().cloned()));
    println!("sum ok: {}", dep::sum_with(&[4, 2, 5, 1], |x| dep::checked_div(100, x + n)));
    let r = catch_unwind(|| dep::parse_all(&["1", "22", "x3", "4"]));
    println!("parse: {:?}", r.is_err());
    println!("parse ok: {:?}", dep::parse_all(&["1", "22", "3"]));
    let r = catch_unwind(|| dep::nested(3));
    println!("nested: {:?}", r.map_err(|e| e.downcast_ref::<u32>().copied()));
    let _g = dep::Guard("main");
    dep::checked_div(5, n);
}
EOF
fails=0
check() { # check <name> <expected> <actual>
  if [ "$2" = "$3" ]; then echo "ok    $1"; else echo "FAIL  $1: expected '$2', got '$3'"; fails=$((fails + 1)); fi
}
cd "$D" || exit 2
build() { # build <variant> [forge arguments]: prints the program's output and exit status
  v=$1
  shift
  CARGO_TARGET_DIR=$D/target-$TRIPLE-$v "$FORGE" build -q --release --target "$TRIPLE" "$@" >&2 || echo "build failed"
  "$FORGE_LINUX_RUN" sh -c '"$@" 2>&1; echo "exit $?"' sh "./target-$TRIPLE-$v/$TRIPLE/release/app"
}
size() { wc -c < "$D/target-$TRIPLE-$1/$TRIPLE/release/app" | tr -d ' '; }
ir() { find "$D/target-$TRIPLE-$1" -name '*.forge-lto' | grep -q . && echo yes || echo no; }
llvm=$(build llvm --llvm)
whole=$(build default)
plain=$(FORGE_LTO=0 build nolto)
check "$TRIPLE: the reference panics and exits with 101" "exit 101" "$(echo "$llvm" | tail -1)"
check "$TRIPLE: whole program: same output as LLVM's build" "$llvm" "$whole"
check "$TRIPLE: FORGE_LTO=0: same output as LLVM's build" "$llvm" "$plain"
check "$TRIPLE: release build: the library carries Forge IR" yes "$(ir default)"
check "$TRIPLE: FORGE_LTO=0: no Forge IR" no "$(ir nolto)"
check "$TRIPLE: the whole program is not the larger binary" yes "$([ "$(size default)" -le "$(size nolto)" ] && echo yes)"
if [ $fails -ne 0 ]; then
  echo "$fails Linux whole-program test(s) failed"
  exit 1
fi
echo "all Linux whole-program tests passed"
