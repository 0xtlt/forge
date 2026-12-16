#!/bin/sh
# End-to-end test of the whole-program step for a Rust `dylib`
# (`FORGE_DYLIB_LTO=1`, see the plugin's lto.rs): a dylib that links two
# helper rlibs statically is built from their modules, and an executable
# built against that dylib (its metadata, its exported Rust ABI, its
# `#[no_mangle]` symbols, the helpers' items it re-exports) runs the same.
#
#   tests/run_forge_dylib_lto.sh [path/to/librustc_codegen_forge.{dylib,so}]
#
# Two layouts: std linked statically into the dylib, and `-C prefer-dynamic`
# with a second Rust dylib under it (dynamic boundaries). Prints the dylib's
# `__text`/`.text` size for LLVM, Forge, and Forge with the dylib step.
# Works in a temporary directory; needs the nightly the plugin was built for.

set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "$(uname -s)" in
    Darwin) EXT=dylib ;;
    *) EXT=so ;;
esac
PLUGIN=${1:-$ROOT/target/release/librustc_codegen_forge.$EXT}
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel = "\(.*\)"/\1/p' "$ROOT/rust-toolchain.toml")}
RUSTC="rustc +$TOOLCHAIN"
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN"; exit 2; }
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-dylib-lto.XXXXXX")
T=$(cd "$T" && pwd -P)
if [ -z "${FORGE_TEST_KEEP:-}" ]; then trap 'rm -rf "$T"' EXIT; else echo "keeping $T"; fi
unset RUSTFLAGS FORGE_LTO FORGE_DYLIB_LTO FORGE_DYLIB_EXPORTS FORGE_LTO_PRUNE __FORGE_LTO_CACHE __FORGE_LTO_CACHE_ID __FORGE_LAZY_LIB
cd "$T"

fails=0
check() { # check <name> <expected> <actual>
    if [ "$2" = "$3" ]; then echo "ok    $1"; else echo "FAIL  $1: expected '$2', got '$3'"; fails=$((fails + 1)); fi
}
contains() { # contains <name> <needle> <haystack>
    case "$3" in *"$2"*) echo "ok    $1" ;; *) echo "FAIL  $1: '$2' not in: $3"; fails=$((fails + 1)) ;; esac
}
text_size() {
    if [ "$EXT" = dylib ]; then
        size -m "$1" | awk '/Section __text:/ { print $3; exit }'
    else
        size -A "$1" | awk '$1 == ".text" { print $2; exit }'
    fi
}
# The dylib's exported (defined, global) symbols, one per line.
exports() {
    if [ "$EXT" = dylib ]; then nm -gU "$1" | awk '{ print $3 }' | sort; else nm -D --defined-only "$1" | awk '{ print $3 }' | sort; fi
}

cat > base.rs <<'RS'
//! A second Rust dylib under `app` in the prefer-dynamic layout.
pub fn base_scale(x: u64) -> u64 { x.wrapping_mul(3).rotate_left(5) ^ 0x55 }
RS

cat > hash.rs <<'RS'
//! Helper rlib: hashing and parsing, half of it only reached through others.
use std::collections::BTreeMap;

#[inline(never)]
fn mix(h: u64, b: u8) -> u64 { (h ^ b as u64).wrapping_mul(0x100000001b3) }

fn fnv_bytes(bytes: &[u8]) -> u64 { bytes.iter().fold(0xcbf29ce484222325, |h, &b| mix(h, b)) }

pub fn fnv(s: &str) -> u64 { fnv_bytes(s.as_bytes()) }

/// Reached by downstream crates through the generic `tally` below.
pub fn weight(s: &str) -> usize { s.len() * 2 + (fnv(s) % 7) as usize }

pub fn tally<T: AsRef<str>>(items: &[T]) -> usize { items.iter().map(|s| weight(s.as_ref())).sum() }

pub fn word_counts(text: &str) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for w in text.split_whitespace() {
        *m.entry(w.to_lowercase()).or_insert(0) += 1;
    }
    m
}

pub trait Shape { fn area(&self) -> f64; fn name(&self) -> String; }
pub struct Square(pub f64);
pub struct Rect(pub f64, pub f64);
impl Shape for Square { fn area(&self) -> f64 { self.0 * self.0 } fn name(&self) -> String { format!("square {}", self.0) } }
impl Shape for Rect { fn area(&self) -> f64 { self.0 * self.1 } fn name(&self) -> String { format!("rect {}x{}", self.0, self.1) } }

#[unsafe(no_mangle)]
pub extern "C" fn hash_c_entry(x: u32) -> u32 { (fnv(&x.to_string()) & 0xffff) as u32 }

pub static TABLE: [u16; 8] = [1, 1, 2, 3, 5, 8, 13, 21];
RS

cat > text.rs <<'RS'
//! Helper rlib on top of `hash`.
pub fn summarize(text: &str) -> String {
    let counts = hash::word_counts(text);
    let mut top: Vec<_> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    top.iter().take(3).map(|(w, n)| format!("{w}={n}")).collect::<Vec<_>>().join(",")
}

pub fn shapes(n: usize) -> Vec<Box<dyn hash::Shape>> {
    (0..n).map(|i| -> Box<dyn hash::Shape> {
        if i % 2 == 0 { Box::new(hash::Square(i as f64)) } else { Box::new(hash::Rect(i as f64, 2.0)) }
    }).collect()
}

pub fn checksum(parts: &[String]) -> u64 { parts.iter().fold(0, |a, p| a.rotate_left(7) ^ hash::fnv(p)) }
RS

cat > app.rs <<'RS'
//! The Rust dylib: links `hash` and `text` statically.
pub use hash::{Shape, Square, fnv, tally};
pub use text::summarize;

pub struct Report { pub words: String, pub area: f64, pub sum: u64 }

pub fn report(text: &str) -> Report {
    let shapes = text::shapes(text.len() % 9 + 3);
    let names: Vec<String> = shapes.iter().map(|s| s.name()).collect();
    Report { words: text::summarize(text), area: shapes.iter().map(|s| s.area()).sum(), sum: text::checksum(&names) }
}

/// Generic, so instantiated downstream: what it calls must stay exported.
pub fn describe<T: std::fmt::Debug>(v: T) -> String { format!("<{:?}:{}>", v, hash::weight(&format!("{v:?}"))) }

#[inline]
pub fn table_sum() -> u32 { hash::TABLE.iter().map(|&x| x as u32).sum() }

#[cfg(base)]
pub fn scaled(x: u64) -> u64 { base::base_scale(x) + hash::fnv("s") % 3 }
#[cfg(not(base))]
pub fn scaled(x: u64) -> u64 { x * 3 + hash::fnv("s") % 3 }

#[unsafe(no_mangle)]
pub extern "C" fn app_c_entry(x: u32) -> u32 { hash::hash_c_entry(x) ^ 1 }
RS

cat > main.rs <<'RS'
use app::Shape;

unsafe extern "C" {
    fn app_c_entry(x: u32) -> u32;
    fn hash_c_entry(x: u32) -> u32;
}

fn main() {
    let r = app::report("the quick brown fox jumps over the lazy dog the end");
    println!("words {}", r.words);
    println!("area {} sum {:x}", r.area, r.sum);
    println!("fnv {:x} tally {}", app::fnv("forge"), app::tally(&["a", "bb", "ccc"]));
    println!("square {} {}", app::Square(1.5).area(), app::Square(2.0).name());
    println!("describe {} {}", app::describe(42u8), app::describe(vec![1, 2]));
    println!("summary {}", app::summarize("b a b c c c"));
    println!("table {} scaled {}", app::table_sum(), app::scaled(14));
    println!("c {} {}", unsafe { app_c_entry(77) }, unsafe { hash_c_entry(77) });
}
RS

# A dylib that carries std cannot be a Rust dependency of an executable
# (std would show up twice): with that layout, a C-ABI consumer.
cat > cmain.rs <<'RS'
#[link(name = "app", kind = "dylib")]
unsafe extern "C" {
    fn app_c_entry(x: u32) -> u32;
    fn hash_c_entry(x: u32) -> u32;
}

fn main() {
    for x in [0, 77, 4096] {
        println!("c {x} {} {}", unsafe { app_c_entry(x) }, unsafe { hash_c_entry(x) });
    }
}
RS

# build <mode> <layout>: mode is llvm, off (Forge, dylib built from its
# CGUs) or on (FORGE_DYLIB_LTO=1); layout is static or dynamic.
build() {
    mode=$1 layout=$2 d=$T/$1-$2
    mkdir -p "$d"
    set -- --edition=2024 -O -Ccodegen-units=4 -L "$d"
    if [ "$mode" != llvm ]; then set -- "$@" "-Zcodegen-backend=$PLUGIN"; fi
    if [ "$layout" = dynamic ]; then set -- "$@" -Cprefer-dynamic; fi
    lto=0 dylib_lto=0
    if [ "$mode" != llvm ]; then lto=1; fi
    if [ "$mode" = on ]; then dylib_lto=1; fi
    export FORGE_LTO=$lto FORGE_DYLIB_LTO=$dylib_lto
    $RUSTC "$@" --crate-type=rlib hash.rs --out-dir "$d"
    $RUSTC "$@" --crate-type=rlib text.rs --extern hash="$d/libhash.rlib" --out-dir "$d"
    if [ "$mode" != llvm ]; then test -s "$d/libhash.forge-lto" && test -s "$d/libtext.forge-lto"; fi
    base=
    if [ "$layout" = dynamic ]; then
        $RUSTC "$@" --crate-type=dylib base.rs --out-dir "$d"
        base="--cfg base --extern base=$d/libbase.$EXT"
    fi
    # shellcheck disable=SC2086
    FORGE_TIME=1 $RUSTC "$@" --crate-type=dylib app.rs --extern hash="$d/libhash.rlib" --extern text="$d/libtext.rlib" $base --out-dir "$d" 2> "$d/app.log" \
        || { cat "$d/app.log"; return 1; }
    # The executable is built against the dylib's metadata, the usual way.
    if [ "$layout" = dynamic ]; then
        FORGE_LTO=0 FORGE_DYLIB_LTO=0 $RUSTC "$@" main.rs --extern app="$d/libapp.$EXT" -o "$d/main"
    else
        FORGE_LTO=0 FORGE_DYLIB_LTO=0 $RUSTC "$@" cmain.rs -o "$d/main"
    fi
    if [ "$EXT" = dylib ]; then
        DYLD_LIBRARY_PATH="$d:$($RUSTC --print target-libdir)" "$d/main" > "$d/out"
    else
        LD_LIBRARY_PATH="$d:$($RUSTC --print target-libdir)" "$d/main" > "$d/out"
    fi
}

for layout in static dynamic; do
    for mode in llvm off on; do
        build $mode $layout
    done
    d=$T/on-$layout
    contains "$layout: the dylib links its rlibs' modules" "whole program of 3 crates" "$(cat "$d/app.log")"
    contains "$layout: under its export contract" "dylib exporting" "$(cat "$d/app.log")"
    check "$layout: the program runs as with LLVM" "$(cat "$T/llvm-$layout/out")" "$(cat "$d/out")"
    check "$layout: the program runs as without the step" "$(cat "$T/off-$layout/out")" "$(cat "$d/out")"
    check "$layout: the dylib exports the same symbols" "$(exports "$T/off-$layout/libapp.$EXT")" "$(exports "$d/libapp.$EXT")"
    check "$layout: without FORGE_DYLIB_LTO the dylib has no step" 0 "$(grep -c 'dylib exporting' "$T/off-$layout/app.log" || true)"
    for mode in llvm off on; do
        echo "text  $layout $mode $(text_size "$T/$mode-$layout/libapp.$EXT")"
    done
done
cat "$T/on-dynamic/out"

if [ "$fails" -ne 0 ]; then echo "$fails failed"; exit 1; fi
echo "all passed"
