#!/bin/sh
# Whole-program compilation for WebAssembly: a cargo workspace (no
# registry crates) built by LLVM and by Forge for wasm32-wasip1 (an
# executable) and wasm32-unknown-unknown (a cdylib), with the whole-program
# step asked for both ways (`FORGE_LTO=1`, and the profile's `lto = true`,
# which cargo turns into `-C lto` and `-C linker-plugin-lto`) at -O3 and
# -Oz. Every Forge build must print what LLVM's prints, keep the cdylib's
# exports (`#[no_mangle]`, `#[export_name]`, a dependency's), and link the
# dependencies' Forge IR.
#
#   tests/run_wasm_lto.sh [path/to/librustc_codegen_forge.dylib]
#
# Needs `node` and the nightly's wasm32 std. Works in a temporary directory.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${1:-${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
CARGO="$HOME/.cargo/bin/cargo +$TOOLCHAIN"
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN"; exit 2; }
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-wasm-lto.XXXXXX")
if [ -z "${FORGE_TEST_KEEP:-}" ]; then trap 'rm -rf "$T"' EXIT; else echo "keeping $T"; fi
unset RUSTFLAGS FORGE_LTO FORGE_DYLIB_LTO FORGE_DYLIB_EXPORTS __FORGE_LTO_CACHE __FORGE_LTO_CACHE_ID __FORGE_LAZY_LIB CARGO_PROFILE_RELEASE_LTO

mkdir -p "$T/dep/src" "$T/app/src" "$T/lib/src"
cat > "$T/Cargo.toml" <<'TOML'
[workspace]
members = ["dep", "app", "lib"]
resolver = "2"
[profile.release]
panic = "abort"
TOML
cat > "$T/dep/Cargo.toml" <<'TOML'
[package]
name = "dep"
version = "0.1.0"
edition = "2021"
TOML
cat > "$T/dep/src/lib.rs" <<'RS'
pub trait Visitor { fn field(&mut self, key: &str, value: i64); }
pub fn parse<V: Visitor>(s: &str, v: &mut V) -> usize {
    let mut n = 0;
    for item in s.split(',') {
        if let Some((k, val)) = item.split_once('=') {
            if let Ok(x) = val.trim().parse::<i64>() { v.field(k.trim(), x); n += 1; }
        }
    }
    n
}
pub fn mix(a: u32, b: u32) -> u32 { a.wrapping_mul(2654435761) ^ b.rotate_left(7) }
#[no_mangle]
pub extern "C" fn dep_exported(x: u32) -> u32 { mix(x, x.wrapping_add(1)) }
#[link_section = "__wasm_bindgen_unstable"]
static DEP_META: [u8; 4] = *b"DEP;";
RS
cat > "$T/app/Cargo.toml" <<'TOML'
[package]
name = "app"
version = "0.1.0"
edition = "2021"
[dependencies]
dep = { path = "../dep" }
TOML
cat > "$T/app/src/main.rs" <<'RS'
#[derive(Default, Debug)]
struct Cart { qty: i64, price: i64, other: Vec<(String, i64)> }
impl dep::Visitor for Cart {
    fn field(&mut self, key: &str, value: i64) {
        match key { "qty" => self.qty += value, "price" => self.price += value, k => self.other.push((k.to_string(), value)) }
    }
}
fn main() {
    let mut c = Cart::default();
    let mut total = 0;
    for i in 0..200 {
        let s = format!("qty={},price={},x{}={}", i % 7, i * 3, i % 3, i);
        total += dep::parse(&s, &mut c);
    }
    c.other.truncate(3);
    println!("{total} {c:?} {}", dep::mix(c.qty as u32, c.price as u32));
}
RS
cat > "$T/lib/Cargo.toml" <<'TOML'
[package]
name = "lib"
version = "0.1.0"
edition = "2021"
[lib]
crate-type = ["cdylib"]
[dependencies]
dep = { path = "../dep" }
TOML
cat > "$T/lib/src/lib.rs" <<'RS'
static mut BUF: [u8; 256] = [0; 256];
struct Sum(i64);
impl dep::Visitor for Sum { fn field(&mut self, _: &str, v: i64) { self.0 += v; } }
fn input(len: usize) -> &'static str { unsafe { core::str::from_utf8(core::slice::from_raw_parts(&raw const BUF as *const u8, len)).unwrap_or("") } }
#[no_mangle] pub extern "C" fn buf() -> *mut u8 { &raw mut BUF as *mut u8 }
#[no_mangle] pub extern "C" fn hash(a: u32, b: u32) -> u32 { dep::mix(a, b) }
#[export_name = "renamed_sum"] pub extern "C" fn sum(len: usize) -> i64 { let mut s = Sum(0); dep::parse(input(len), &mut s); s.0 }
#[link_section = "__wasm_bindgen_unstable"]
static LIB_META: [u8; 4] = *b"LIB;";
RS
cat > "$T/run_lib.mjs" <<'JS'
import { readFileSync } from "node:fs";
const mod = new WebAssembly.Module(readFileSync(process.argv[2]));
const instance = await WebAssembly.instantiate(mod, {});
const e = instance.exports;
const s = "a=1,b=22,c=-3,d=x";
new Uint8Array(e.memory.buffer).set(new TextEncoder().encode(s), e.buf());
const meta = WebAssembly.Module.customSections(mod, "__wasm_bindgen_unstable")
    .map(b => Buffer.from(b).toString("utf8")).join("").split(";").filter(Boolean).sort().join(";");
console.log(Object.keys(e).sort().join(","), e.hash(3, 4), e.dep_exported(9), e.renamed_sum(s.length), meta);
JS

fails=0
cd "$T"
build() { # build <dir> <target> <opt> <backend:llvm|forge> [env...]
    dir=$1 target=$2 opt=$3 backend=$4; shift 4
    flags=""; [ "$backend" = llvm ] || flags="-Zcodegen-backend=$PLUGIN"
    env "$@" FORGE_TIME=1 CARGO_PROFILE_RELEASE_OPT_LEVEL="$opt" RUSTFLAGS="$flags" \
        $CARGO build -q --release --target "$target" --target-dir "$T/target-$dir" >"$T/$dir.log" 2>&1 \
        || { cat "$T/$dir.log"; echo "FAIL  $dir: build"; fails=$((fails + 1)); return 1; }
}
for opt in 3 z; do
    build "llvm-$opt" wasm32-wasip1 "$opt" llvm
    build "llvm-lib-$opt" wasm32-unknown-unknown "$opt" llvm
    want=$(node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$T/target-llvm-$opt/wasm32-wasip1/release/app.wasm")
    want_lib=$(node --no-warnings run_lib.mjs "$T/target-llvm-lib-$opt/wasm32-unknown-unknown/release/lib.wasm")
    for mode in env cli; do
        case $mode in env) set -- FORGE_LTO=1 ;; cli) set -- CARGO_PROFILE_RELEASE_LTO=true ;; esac
        for kind in app lib; do
            name="forge-$mode-$kind-$opt"
            if [ $kind = app ]; then
                build "$name" wasm32-wasip1 "$opt" forge "$@" || continue
                got=$(node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$T/target-$name/wasm32-wasip1/release/app.wasm"); exp=$want
                wasm="$T/target-$name/wasm32-wasip1/release/app.wasm"
            else
                build "$name" wasm32-unknown-unknown "$opt" forge "$@" || continue
                got=$(node --no-warnings run_lib.mjs "$T/target-$name/wasm32-unknown-unknown/release/lib.wasm"); exp=$want_lib
                wasm="$T/target-$name/wasm32-unknown-unknown/release/lib.wasm"
            fi
            if ! grep -q "whole program of" "$T/$name.log"; then
                echo "FAIL  $name: no whole-program step"; fails=$((fails + 1))
            elif [ "$got" != "$exp" ]; then
                echo "FAIL  $name: printed '$got', LLVM '$exp'"; fails=$((fails + 1))
            else
                echo "ok    $name ($(wc -c < "$wasm" | tr -d ' ') bytes)"
            fi
        done
    done
done
[ "$fails" = 0 ] || { echo "$fails failures"; exit 1; }
echo "wasm whole program: all builds match LLVM"
