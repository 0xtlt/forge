#!/bin/sh
# A library's private initializer entries must survive codegen and LTO,
# including when nothing in Rust takes their address.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
plugin=${PLUGIN:-$root/target-plugin/release/librustc_codegen_forge.dylib}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cd "$out"

cat >hooks.rs <<'RS'
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNT: AtomicUsize = AtomicUsize::new(0);
extern "C" fn increment() {
    COUNT.fetch_add(1, Ordering::Relaxed);
}

#[used]
#[unsafe(link_section = "__DATA,__mod_init_func,mod_init_funcs")]
static FIRST: extern "C" fn() = increment;
#[used]
#[unsafe(link_section = "__DATA,__mod_init_func")]
static SECOND: extern "C" fn() = increment;

#[used]
#[unsafe(link_section = "__DATA, __mod_init_func, mod_init_funcs,none")]
static THIRD: extern "C" fn() = increment;
#[used]
#[unsafe(link_section = "__DATA_CONST,__mod_init_func,mod_init_funcs")]
static FOURTH: extern "C" fn() = increment;

pub fn count() -> usize {
    COUNT.load(Ordering::Relaxed)
}
RS
echo 'fn main() { assert_eq!(hooks::count(), 4); }' >main.rs

for mode in llvm off on; do
    mkdir "$mode"
    set --
    if [ "$mode" != llvm ]; then
        set -- "-Zcodegen-backend=$plugin"
    fi
    FORGE_LTO=0
    if [ "$mode" = on ]; then FORGE_LTO=1; fi
    export FORGE_LTO FORGE_LTO_PRUNE=1
    rustc +nightly --edition=2024 -O "$@" --crate-type=rlib hooks.rs --out-dir "$mode"
    if [ "$mode" = on ]; then test -s "$mode/libhooks.forge-lto"; fi
    rustc +nightly --edition=2024 -O "$@" main.rs --extern "hooks=$mode/libhooks.rlib" -o "$mode/main"
    "$mode/main"
    echo "$mode passed"
done
