#!/bin/sh
# x86-64 ELF TLS models via rustc_codegen_forge (forge#190); usage: tests/run_elf_tls.sh [plugin.so]
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=$(realpath "${1:-${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.so}}")
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo "elf tls: skipped (not x86-64 Linux)"; exit 0; }
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN"; exit 2; }
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-elf-tls.XXXXXX")
if [ -z "${FORGE_TEST_KEEP:-}" ]; then trap 'rm -rf "$T"' EXIT; else echo "keeping $T"; fi
unset RUSTFLAGS FORGE_LTO FORGE_DYLIB_LTO FORGE_DYLIB_EXPORTS __FORGE_LTO_CACHE __FORGE_LTO_CACHE_ID __FORGE_LAZY_LIB
cd "$T"
rustc() { rustup run "$TOOLCHAIN" rustc --edition=2021 -Copt-level=3 -Cpanic=abort -Zcodegen-backend="$PLUGIN" "$@"; }
fails=0
ok() { echo "ok    $1"; }
fail() { echo "FAIL  $1"; fails=$((fails + 1)); }
# Relocation types in an object or archive, one per line.
relocs() { readelf -rW "$1" | awk '/R_X86_64_/ { print $3 }'; }
count() { relocs "$1" | grep -c "^$2\$" || true; }

cat > ext.c <<'C'
void ext(unsigned *p) { *p += 10; }
C
cc -O2 -fPIC -c ext.c -o ext.o && ar rcs libext.a ext.o

# MedicV2's reproducer: a private thread-local whose address escapes to an external function.
cat > body.rs <<'RS'
#[thread_local]
static mut LOCAL: u32 = 0;
unsafe extern "C" { fn ext(p: *mut u32); }
#[unsafe(no_mangle)]
pub extern "C" fn bump() -> u32 {
    unsafe {
        ext(&raw mut LOCAL);
        LOCAL += 1;
        LOCAL
    }
}
RS
printf '#![feature(thread_local)]\ninclude!("body.rs");\n' > repro.rs
cat > main.rs <<'RS'
#![feature(thread_local)]
include!("body.rs");
fn main() {
    let a = bump();
    let b = bump();
    let t = std::thread::spawn(bump).join().unwrap();
    println!("{a} {b} {t}");
}
RS

rustc --crate-type=bin --emit=obj main.rs -o bin.o
[ "$(count bin.o R_X86_64_TPOFF32)" -ge 1 ] && [ "$(count bin.o R_X86_64_TLSGD)" = 0 ] && ! nm -u bin.o | grep -q __tls_get_addr \
    && ok "bin: local exec, no __tls_get_addr ($(relocs bin.o | grep -E 'TPOFF|GOTTPOFF|TLS' | sort | uniq -c | tr -s ' ' | tr '\n' ';'))" \
    || fail "bin: TLS relocations $(relocs bin.o | grep -E 'TPOFF|TLS' | tr '\n' ' ')"
rustc --crate-type=bin main.rs -L . -l static=ext -o bin
[ "$(./bin)" = "11 22 11" ] && ok "bin: runs (11 22 11)" || fail "bin: printed '$(./bin)'"

rustc --crate-type=cdylib --emit=obj repro.rs -o cdylib.o
[ "$(count cdylib.o R_X86_64_TPOFF32)" = 0 ] && [ "$(count cdylib.o R_X86_64_GOTTPOFF)" = 0 ] && [ "$(count cdylib.o R_X86_64_TLSGD)" -ge 1 ] \
    && ok "cdylib: dynamic TLS only" || fail "cdylib: TLS relocations $(relocs cdylib.o | grep -E 'TPOFF|TLS' | tr '\n' ' ')"
if rustc --crate-type=cdylib repro.rs -L . -l static=ext -o librepro.so 2>cdylib.log; then
    cat > use.c <<'C'
#include <stdio.h>
unsigned bump(void);
int main(void) { unsigned a = bump(); unsigned b = bump(); printf("%u %u\n", a, b); return 0; }
C
    cc use.c -L . -lrepro -Wl,-rpath,"$T" -o use_cdylib && [ "$(./use_cdylib)" = "11 22" ] \
        && ok "cdylib: links and runs from C (11 22)" || fail "cdylib: C caller"
else
    fail "cdylib: link failed: $(cat cdylib.log)"
fi

# An rlib with a public thread-local and a function using it.
cat > tlslib.rs <<'RS'
#![feature(thread_local)]
#[thread_local]
pub static mut SHARED: u32 = 0;
unsafe extern "C" { fn ext(p: *mut u32); }
#[inline(never)]
pub fn bump() -> u32 {
    unsafe {
        ext(&raw mut SHARED);
        SHARED += 1;
        SHARED
    }
}
RS
cat > use_bin.rs <<'RS'
fn main() {
    let a = tlslib::bump();
    let b = std::thread::spawn(tlslib::bump).join().unwrap();
    let c = tlslib::bump() + unsafe { tlslib::SHARED };
    println!("{a} {b} {c}");
}
RS
cat > use_cdylib.rs <<'RS'
#[unsafe(no_mangle)]
pub extern "C" fn bump() -> u32 { tlslib::bump() + unsafe { tlslib::SHARED } }
RS

for lto in 0 1; do
    tag="rlib (FORGE_LTO=$lto)"
    [ "$lto" = 1 ] && export FORGE_LTO=1 || unset FORGE_LTO
    rm -f libtlslib.rlib libtlslib.forge-lto
    rustc --crate-type=rlib tlslib.rs -o libtlslib.rlib
    [ "$(count libtlslib.rlib R_X86_64_TPOFF32)" = 0 ] && [ "$(count libtlslib.rlib R_X86_64_GOTTPOFF)" = 0 ] \
        && ok "$tag: rlib object keeps dynamic TLS" || fail "$tag: rlib TLS relocations $(relocs libtlslib.rlib | grep -E 'TPOFF|TLS' | tr '\n' ' ')"
    rustc --crate-type=bin --extern tlslib=libtlslib.rlib use_bin.rs -L . -l static=ext -o use_bin -Csave-temps 2>use_bin.log \
        || fail "$tag: bin link: $(cat use_bin.log)"
    [ "$(./use_bin)" = "11 11 44" ] && ok "$tag: bin runs (11 11 44)" || fail "$tag: bin printed '$(./use_bin)'"
    if [ "$lto" = 1 ]; then
        objs=$(ls use_bin*.o 2>/dev/null | grep -v allocator || true)
        n=0; for o in $objs; do n=$((n + $(count "$o" R_X86_64_TPOFF32))); done
        g=0; for o in $objs; do g=$((g + $(count "$o" R_X86_64_TLSGD))); done
        [ "$n" -ge 1 ] && [ "$g" = 0 ] && ok "$tag: whole program uses local exec ($n TPOFF32, 0 TLSGD)" \
            || fail "$tag: whole program has $n TPOFF32, $g TLSGD in: $objs"
    fi
    rm -f use_bin*.o use_bin*.bc
    if rustc --crate-type=cdylib --extern tlslib=libtlslib.rlib use_cdylib.rs -L . -l static=ext -o libuse.so 2>use_cdylib.log; then
        cat > use2.c <<'C'
#include <stdio.h>
unsigned bump(void);
int main(void) { printf("%u\n", bump()); return 0; }
C
        cc use2.c -L . -luse -Wl,-rpath,"$T" -o use2 && [ "$(./use2)" = "22" ] \
            && ok "$tag: cdylib links and runs (22)" || fail "$tag: cdylib C caller printed '$(./use2 2>&1)'"
    else
        fail "$tag: cdylib link failed: $(cat use_cdylib.log)"
    fi
done
unset FORGE_LTO

# A proc-macro is a shared object rustc loads: dynamic TLS, and it must link.
cat > pm.rs <<'RS'
#![feature(thread_local)]
extern crate proc_macro;
#[thread_local]
static mut CALLS: u32 = 0;
#[proc_macro]
pub fn calls(_: proc_macro::TokenStream) -> proc_macro::TokenStream {
    unsafe { CALLS += 1; CALLS.to_string().parse().unwrap() }
}
RS
if rustc --crate-type=proc-macro pm.rs -o libpm.so 2>pm.log; then
    [ "$(count libpm.so R_X86_64_TPOFF64)" = 0 ] && ! readelf -dW libpm.so | grep -q STATIC_TLS && ok "proc-macro: links with dynamic TLS" \
        || fail "proc-macro: static TLS in the shared object"
else
    fail "proc-macro: link failed: $(cat pm.log)"
fi

[ "$fails" = 0 ] && echo "elf tls: all ok" || { echo "elf tls: $fails failed"; exit 1; }
