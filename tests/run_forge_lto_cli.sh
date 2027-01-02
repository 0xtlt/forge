#!/bin/sh
# `-C lto` with the Forge backend on the host (what cargo passes the crate
# that links for `lto = true`; its dependencies get `-C linker-plugin-lto`):
#
# * an executable runs the whole-program step over a dependency's module;
# * an x86-64 Linux dependency with only generated inline-asm helpers can
#   still be merged;
# * a dependency with `global_asm!` (whose code is only in its rlib, which
#   rustc does not link under `-C lto`) stays opaque and is relinked from its
#   rlib while the remaining Forge dependencies still merge in whole-program LTO;
# * a dependency's `#[no_mangle]` function no Rust code calls stays exported;
# * a single-type staticlib and a single-type native cdylib (when every
#   non-sysroot static dependency merges) are accepted under `-C lto`;
# * a native cdylib still merges a dependency of which only the rlib was kept;
# * multi-type lists combining staticlib or cdylib with other crate types,
#   a native cdylib with an unmerged non-sysroot dependency, and a dylib are
#   refused with a clear error.
#
#   tests/run_forge_lto_cli.sh [path/to/librustc_codegen_forge.{dylib,so}]
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "$(uname -s)" in Darwin) EXT=dylib ;; *) EXT=so ;; esac
PLUGIN=${1:-${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.$EXT}}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
TOOLCHAIN=${FORGE_TOOLCHAIN:-$TOOLCHAIN}
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN"; exit 2; }
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-lto-cli.XXXXXX")
if [ -z "${FORGE_TEST_KEEP:-}" ]; then trap 'rm -rf "$T"' EXIT; else echo "keeping $T"; fi
unset RUSTFLAGS FORGE_TOOLCHAIN FORGE_TEST_KEEP FORGE_LTO FORGE_DYLIB_LTO FORGE_DYLIB_EXPORTS __FORGE_LTO_CACHE __FORGE_LTO_CACHE_ID __FORGE_LAZY_LIB
cd "$T"
rustc() { command rustc "+$TOOLCHAIN" --edition=2021 -Copt-level=3 -Cpanic=abort -Zcodegen-backend="$PLUGIN" "$@"; }
fails=0
ok() { echo "ok    $1"; }
fail() { echo "FAIL  $1"; fails=$((fails + 1)); }

cat > plain.rs <<'RS'
#[inline(never)] pub fn mix(a: u64, b: u64) -> u64 { a.wrapping_mul(0x9e3779b97f4a7c15) ^ b.rotate_left(17) }
RS
cat > asm.rs <<'RS'
#[cfg(target_arch = "aarch64")]
core::arch::global_asm!(".globl {s}", "{s}:", "add x0, x0, x1", "ret", s = sym_name!());
#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(".globl {s}", "{s}:", "leaq (%rdi,%rsi), %rax", "ret", s = sym_name!(), options(att_syntax));
RS
# The symbol of the assembly function, with the platform's prefix.
if [ "$(uname -s)" = Darwin ]; then SYM=_forge_asm_add; else SYM=forge_asm_add; fi
sed -i.bak "s/s = sym_name!()/s = const 0/; s/{s}/$SYM/g; s/, s = const 0//" asm.rs
cat >> asm.rs <<'RS'
extern "C" { fn forge_asm_add(a: u64, b: u64) -> u64; }
pub fn add(a: u64, b: u64) -> u64 { unsafe { forge_asm_add(a, b) } }
RS
cat > main.rs <<'RS'
fn main() {
    let mut x = 1u64;
    for i in 0..1000 { x = asm::add(plain::mix(x, i), i); }
    println!("{x}");
}
RS
rustc --crate-type rlib -Clinker-plugin-lto plain.rs
rustc --crate-type rlib -Clinker-plugin-lto asm.rs
command rustc "+$TOOLCHAIN" --edition=2021 -Copt-level=3 -Cpanic=abort --crate-type rlib plain.rs --out-dir llvm
command rustc "+$TOOLCHAIN" --edition=2021 -Copt-level=3 -Cpanic=abort --crate-type rlib asm.rs --out-dir llvm
command rustc "+$TOOLCHAIN" --edition=2021 -Copt-level=3 -Cpanic=abort main.rs -L llvm --extern plain=llvm/libplain.rlib --extern asm=llvm/libasm.rlib -o want
want=$(./want)

# The dependency with assembly: kept opaque and relinked from its rlib, while
# `plain` + `main` still merge via partial whole-program LTO.
FORGE_TIME=1 rustc -Clto main.rs -L . --extern plain=libplain.rlib --extern asm=libasm.rlib -o got-asm 2> asm.log || { cat asm.log; fail "exe with an assembly dependency: build"; }
if [ -x got-asm ] && [ "$(./got-asm)" = "$want" ]; then ok "exe with an assembly dependency runs"; else fail "exe with an assembly dependency: wrong output"; fi
if grep -q "whole program of 2 crates" asm.log && grep -q "1 opaque crate pinning" asm.log; then ok "assembly dependency stays opaque while plain merges"; else cat asm.log; fail "exe with an assembly dependency: expected partial LTO over 2 crates with 1 opaque"; fi

if [ "$(uname -s):$(uname -m)" = Linux:x86_64 ]; then
    cat > helper.rs <<'RS'
#[inline(never)]
pub fn flip(word: &std::sync::atomic::AtomicU64) {
    unsafe {
        core::arch::asm!(
            ".p2align 7",
            "lock not qword ptr [{word}]",
            word = in(reg) word.as_ptr(),
            options(nostack, preserves_flags),
        );
    }
}
RS
    cat > helper_main.rs <<'RS'
use std::sync::atomic::{AtomicU64, Ordering};

fn main() {
    let word = AtomicU64::new(42);
    helper::flip(&word);
    assert_eq!(word.load(Ordering::SeqCst), !42);
}
RS
    rustc --crate-type rlib -Clinker-plugin-lto helper.rs
    ar t libhelper.rlib | grep -q '\.rcgu\.forge-helpers\.asm\.o$'
    for lto in fat thin; do
        FORGE_TIME=1 rustc -Clto=$lto helper_main.rs --extern helper=libhelper.rlib -o got-helper 2> helper.log || {
            cat helper.log; fail "-Clto=$lto exe with generated assembly: build"; continue;
        }
        if ./got-helper && grep -q "whole program of 2 crates" helper.log; then
            ok "-Clto=$lto exe with generated assembly: whole program, same output"
        else
            cat helper.log
            fail "-Clto=$lto exe with generated assembly"
        fi
    done

    helper_cached() {
        __FORGE_LTO_CACHE="$T/helper-cache" __FORGE_LTO_CACHE_ID=lto-cli-test FORGE_TIME=1 \
            rustc -Clto=fat helper_main.rs --extern helper=libhelper.rlib -o got-helper-cache
    }
    # Use the same output pathname in all three builds.
    if FORGE_TIME=1 rustc -Clto=fat helper_main.rs --extern helper=libhelper.rlib -o got-helper-cache 2> helper-uncached.log \
        && ./got-helper-cache && grep -q "whole program of 2 crates" helper-uncached.log \
        && cp got-helper-cache helper-uncached \
        && helper_cached 2> helper-cold.log && ./got-helper-cache && grep -q "whole program of 2 crates" helper-cold.log \
        && cmp -s helper-uncached got-helper-cache \
        && helper_cached 2> helper-warm.log && ./got-helper-cache && grep -q "whole program from the store" helper-warm.log \
        && cmp -s helper-uncached got-helper-cache; then
        ok "uncached, cold and warm whole-program executables match byte for byte"
    else
        for log in helper-uncached.log helper-cold.log helper-warm.log; do
            if [ -f "$log" ]; then cat "$log"; fi
        done
        fail "whole-program executables differ or a build/store check failed"
    fi

    cat > helper_reloc.rs <<'RS'
#[inline(never)]
pub fn read() -> u64 {
    let value: u64;
    unsafe {
        core::arch::asm!("mov rax, qword ptr [rip + forge_lto_word]", out("rax") value, options(nostack, readonly));
    }
    value
}
RS
    cat > helper_reloc_main.rs <<'RS'
#[no_mangle]
pub static forge_lto_word: u64 = 42;

fn main() { assert_eq!(helper_reloc::read(), forge_lto_word); }
RS
    rustc --crate-type rlib -Clinker-plugin-lto helper_reloc.rs
    if FORGE_TIME=1 FORGE_LTO=1 rustc -Clto helper_reloc_main.rs --extern helper_reloc=libhelper_reloc.rlib -o got-reloc 2> helper-reloc.log \
        && ./got-reloc && grep -q 'keeping crate `helper_reloc` opaque' helper-reloc.log && ! grep -q "whole program of" helper-reloc.log; then
        ok "generated assembly with an external relocation stays opaque"
    else
        cat helper-reloc.log
        fail "generated assembly with an external relocation keeps the fallback"
    fi
fi

# Without it: the whole-program step runs.
cat > main2.rs <<'RS'
fn main() { let mut x = 1u64; for i in 0..1000 { x = plain::mix(x, i); } println!("{x}"); }
RS
command rustc "+$TOOLCHAIN" --edition=2021 -Copt-level=3 -Cpanic=abort main2.rs --extern plain=llvm/libplain.rlib -o want2
for lto in fat thin; do
    FORGE_TIME=1 rustc -Clto=$lto main2.rs --extern plain=libplain.rlib -o got2 2> plain.log || { cat plain.log; fail "-Clto=$lto exe: build"; continue; }
    if [ "$(./got2)" = "$(./want2)" ] && grep -q "whole program of 2 crates" plain.log; then ok "-Clto=$lto exe: whole program, same output"; else cat plain.log; fail "-Clto=$lto exe"; fi
done

# A dependency's `#[no_mangle]` function that no Rust code calls (an
# interposer such as crash-handler's `pthread_create`) keeps its export: made
# local, it took its crate's object out of the rlib next to the module's
# copies of its statics, and the link failed (rustc 1.100 marks `#[no_mangle]`
# with a flag, not a symbol name).
cat > hook.rs <<'RS'
use std::sync::atomic::{AtomicU64, Ordering};
static CALLS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub extern "C" fn forge_lto_hook(x: u64) -> u64 { CALLS.fetch_add(1, Ordering::Relaxed); x + 1 }
pub fn calls() -> u64 { CALLS.load(Ordering::Relaxed) }
RS
cat > hook_main.rs <<'RS'
fn main() { println!("{}", hook::calls()); }
RS
# What `forge build --release` does (`FORGE_LTO` without `-C lto`): rustc
# links the rlibs, so a dropped export pulls its object back in.
FORGE_LTO=1 rustc --crate-type rlib hook.rs
if FORGE_TIME=1 FORGE_LTO=1 rustc hook_main.rs --extern hook=libhook.rlib -o got-hook 2> hook.log \
    && [ "$(./got-hook)" = 0 ] && grep -q "whole program of 2 crates" hook.log; then
    ok "dependency's #[no_mangle] function: whole program, links and runs"
else
    cat hook.log
    fail "dependency's #[no_mangle] function"
fi

# Accepted crate types: a single-type staticlib archive and a single-type native cdylib.
echo 'pub extern "C" fn f() -> u64 { plain::mix(1, 2) }' > lib.rs
for ty in staticlib cdylib; do
    if rustc -Clto --crate-type $ty lib.rs --extern plain=libplain.rlib -o "out-$ty" 2> "$ty.log"; then
        if [ -s "out-$ty" ]; then ok "-Clto $ty: accepted"; else fail "-Clto $ty: empty output"; fi
    else
        cat "$ty.log"; fail "-Clto $ty: build"
    fi
done

# Cargo emits metadata and dep-info alongside a suffixed rlib. Rebuild only
# the cdylib on the second link to check that the first left its input intact.
# Before the third, drop what a compiler cache does not know rustc wrote.
size_rustc() {
    command rustc "+$TOOLCHAIN" --edition=2021 -Copt-level=s -Ccodegen-units=1 -Zcodegen-backend="$PLUGIN" "$@"
}
mkdir deps
echo '#[inline(never)] pub fn x(a: u64) -> u64 { a + 1 }' > dep.rs
echo '#[no_mangle] pub extern "C" fn tiny_inc(a: u64) -> u64 { dep::x(a) }' > tiny.rs
cat > tiny.c <<'C'
#include <stdint.h>
extern uint64_t tiny_inc(uint64_t);
int main(void) { return tiny_inc(41) != 42; }
C
size_rustc --crate-type rlib --emit=dep-info,metadata,link -Clinker-plugin-lto -Cextra-filename=-abc123 --out-dir deps dep.rs
for pass in cold warm rlib-only; do
    if [ $pass = rlib-only ]; then
        rm -f deps/libdep-abc123.forge-lto
    elif [ ! -s deps/libdep-abc123.forge-lto ]; then
        fail "-Clto -Copt-level=s cdylib ($pass): missing deps/libdep-abc123.forge-lto"
        break
    fi
    rm -f "libtiny.$EXT"
    if FORGE_TIME=1 size_rustc --crate-type cdylib -Clto --extern dep=deps/libdep-abc123.rlib tiny.rs 2> tiny.log \
        && grep -q "whole program of 2 crates" tiny.log \
        && "${CC:-cc}" tiny.c "./libtiny.$EXT" -Wl,-rpath,"$T" -o tiny && ./tiny; then
        ok "-Clto -Copt-level=s cdylib ($pass): dependency merged and export callable"
    else
        cat tiny.log
        fail "-Clto -Copt-level=s cdylib ($pass): merge or export"
    fi
done

# A single-type staticlib with a `global_asm!` dependency must preserve the
# upstream `*.rcgu.asm.o` object listed in `lib.rmeta-link` under both
# `-Clto=fat` and `-Clto=thin`.
cat > sl_asm.rs <<'RS'
#[no_mangle]
pub extern "C" fn forge_sl_asm_run() -> u64 {
    let mut x = 1u64;
    for i in 0..1000 { x = asm::add(plain::mix(x, i), i); }
    x
}
RS
cat > sl_asm_main.c <<'C'
#include <inttypes.h>
#include <stdio.h>
extern uint64_t forge_sl_asm_run(void);
int main(void) {
    printf("%" PRIu64 "\n", forge_sl_asm_run());
    return 0;
}
C
case "$(uname -s)" in Darwin) SL_LIBS="" ;; *) SL_LIBS="-lpthread -ldl -lm" ;; esac
for lto in fat thin; do
    if rustc -Clto=$lto --crate-type staticlib sl_asm.rs -L . --extern plain=libplain.rlib --extern asm=libasm.rlib -o "libsl_asm_$lto.a" 2> "sl_asm_$lto.log"; then
        if "${CC:-cc}" sl_asm_main.c "libsl_asm_$lto.a" $SL_LIBS -o "sl_asm_$lto" 2> "sl_asm_cc_$lto.log" && [ "$(./"sl_asm_$lto")" = "$want" ]; then
            ok "-Clto=$lto staticlib with global_asm! dep: links and runs"
        else
            cat "sl_asm_cc_$lto.log"
            fail "-Clto=$lto staticlib with global_asm! dep: link or output"
        fi
    else
        cat "sl_asm_$lto.log"
        fail "-Clto=$lto staticlib with global_asm! dep: build"
    fi
done
# Multi-crate-type combinations and dylib stay refused.
if rustc -Clto --crate-type staticlib --crate-type cdylib lib.rs --extern plain=libplain.rlib --out-dir . 2> multi.log; then
    fail "-Clto staticlib+cdylib: accepted"
elif grep -q "\`-C lto\` is supported for executables" multi.log; then
    ok "-Clto staticlib+cdylib: refused"
else
    cat multi.log; fail "-Clto staticlib+cdylib: other error"
fi
if rustc -Clto --crate-type dylib lib.rs --extern plain=libplain.rlib -o out-dylib 2> dylib.log; then
    fail "-Clto dylib: accepted"
elif grep -q "\`-C lto\` is supported for executables" dylib.log; then
    ok "-Clto dylib: refused"
else
    cat dylib.log; fail "-Clto dylib: other error"
fi
# A native cdylib with an unmerged (opaque) non-sysroot dependency is refused.
if rustc -Clto --crate-type cdylib lib.rs --extern plain=llvm/libplain.rlib -o out-cdylib-opaque 2> cdylib-opaque.log; then
    fail "-Clto cdylib with opaque dep: accepted"
elif grep -q "requires every non-sysroot static dependency to merge into LTO" cdylib-opaque.log; then
    ok "-Clto cdylib with opaque dep: refused"
else
    cat cdylib-opaque.log; fail "-Clto cdylib with opaque dep: other error"
fi
[ "$fails" = 0 ] || { echo "$fails failures"; exit 1; }
echo "-C lto: all checks pass"
