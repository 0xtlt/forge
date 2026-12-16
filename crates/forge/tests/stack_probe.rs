//! Stack-clash protection: a large frame touches every page it allocates,
//! top-down, so it faults on the guard page below a thread's stack instead
//! of jumping over it into whatever is mapped further down.
//!
//! The byte-level tests check the prologues of both backends; the
//! execution tests run 64 KiB / 256 KiB / 64 KiB-aligned frames, and a
//! 256 KiB frame on a 128 KiB thread stack whose guard page sits right
//! above writable memory: it must die on the guard page and leave that
//! memory untouched. `FORGE_TEST_TRIPLE=x86_64-apple-darwin` runs them for
//! x86-64 (under Rosetta 2).

mod common;

use forge::ir::parse::parse_module;

/// `str xzr, [sp]`
const A64_PROBE_SP: u32 = 0xf900_03ff;
/// `sub sp, sp, #1, lsl #12` (4 KiB page on Linux/Windows)
const A64_SUB_PAGE: u32 = 0xd140_07ff;
/// `sub sp, sp, #4, lsl #12` (16 KiB page on Darwin)
const A64_SUB_PAGE_DARWIN: u32 = 0xd140_13ff;
/// `test [rsp], esp`
const X86_PROBE_RSP: [u8; 3] = [0x85, 0x24, 0x24];

fn frame_ir(size: u32, align: u32) -> String {
    format!(
        "decl @sink(i64) import
func @f(i64) -> i64 export {{
  ss0 = slot {size} align {align}
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  call @sink(v1)
  v2 = load.i64 v1
  return v2
}}
"
    )
}

fn compile(ir: &str, triple: &str) -> Vec<u8> {
    let m = parse_module(ir).unwrap();
    let triple = forge::Triple::parse(triple).unwrap();
    let isa = if triple.arch == forge::Triple::parse("aarch64-unknown-linux-gnu").unwrap().arch {
        forge_aarch64::isa(triple)
    } else {
        forge_x86_64::isa(triple)
    };
    let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
    funcs.into_iter().next().unwrap().1.code
}

fn a64_words(code: &[u8]) -> Vec<u32> {
    code.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect()
}

fn count(code: &[u8], pat: &[u8]) -> usize {
    code.windows(pat.len()).filter(|w| *w == pat).count()
}

const A64: [&str; 3] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"];
const X86: [&str; 2] = ["x86_64-apple-darwin", "x86_64-unknown-linux-gnu"];

#[test]
fn small_frames_take_no_probe() {
    for t in A64 {
        assert!(!a64_words(&compile(&frame_ir(512, 16), t)).contains(&A64_PROBE_SP), "{t}");
    }
    for t in X86 {
        assert_eq!(count(&compile(&frame_ir(512, 16), t), &X86_PROBE_RSP), 0, "{t}");
    }
}

#[test]
fn frames_past_the_unprobed_limit_touch_their_bottom() {
    // 2 KiB: under a page, but a callee's frame record could then land
    // more than a page below the last touched address.
    for t in A64 {
        let w = a64_words(&compile(&frame_ir(2048, 16), t));
        assert_eq!(w.iter().filter(|&&w| w == A64_PROBE_SP).count(), 1, "{t}: {w:08x?}");
    }
    for t in X86 {
        assert_eq!(count(&compile(&frame_ir(2048, 16), t), &X86_PROBE_RSP), 1, "{t}");
    }
}

#[test]
fn page_multiples_and_residuals_are_probed() {
    // 3 pages (4 KiB) and a 4000-byte residual (~16 KiB total): on Linux and
    // Windows, one probe per 4 KiB page plus one for the residual; on Darwin
    // (16 KiB hardware guard pages), a single probe at the bottom suffices.
    let size = 3 * 4096 + 4000 - 32;
    for t in ["aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let w = a64_words(&compile(&frame_ir(size, 16), t));
        assert_eq!(w.iter().filter(|&&w| w == A64_SUB_PAGE).count(), 3, "{t}: {w:08x?}");
        assert_eq!(w.iter().filter(|&&w| w == A64_PROBE_SP).count(), 4, "{t}: {w:08x?}");
    }
    let w_darwin_small = a64_words(&compile(&frame_ir(size, 16), "aarch64-apple-darwin"));
    assert_eq!(w_darwin_small.iter().filter(|&&w| w == A64_SUB_PAGE_DARWIN).count(), 0, "{w_darwin_small:08x?}");
    assert_eq!(w_darwin_small.iter().filter(|&&w| w == A64_PROBE_SP).count(), 1, "{w_darwin_small:08x?}");
    // 3 Darwin pages (16 KiB) and a 4000-byte residual: 3 page probes + 1 residual probe.
    let darwin_size = 3 * 16384 + 4000 - 32;
    let w_darwin = a64_words(&compile(&frame_ir(darwin_size, 16), "aarch64-apple-darwin"));
    assert_eq!(w_darwin.iter().filter(|&&w| w == A64_SUB_PAGE_DARWIN).count(), 3, "{w_darwin:08x?}");
    assert_eq!(w_darwin.iter().filter(|&&w| w == A64_PROBE_SP).count(), 4, "{w_darwin:08x?}");
    for t in X86 {
        assert_eq!(count(&compile(&frame_ir(size, 16), t), &X86_PROBE_RSP), 4, "{t}");
    }
    // 256 KiB: a counted loop (one probe in its body) and nothing after it.
    for t in A64 {
        let sub_page = if t.contains("darwin") { A64_SUB_PAGE_DARWIN } else { A64_SUB_PAGE };
        let w = a64_words(&compile(&frame_ir(256 << 10, 16), t));
        let at = w.iter().position(|&w| w == sub_page).expect("page loop");
        assert_eq!(w[at + 1], A64_PROBE_SP, "{t}");
        assert_eq!(w.iter().filter(|&&w| w == A64_PROBE_SP).count(), 1, "{t}: {w:08x?}");
    }
    for t in X86 {
        assert_eq!(count(&compile(&frame_ir(256 << 10, 16), t), &X86_PROBE_RSP), 1, "{t}");
    }
}

#[test]
fn realigned_frames_probe_the_alignment_gap() {
    // `and sp, #-65536` can drop sp by 64 KiB - 16: a loop touches each
    // page of the gap down to the new sp using a non-destructive load.
    let csel = 0x9a91_8210u32;
    let ldr_xzr_x16 = 0xf940_021fu32;
    let ldr_xzr_sp = 0xf940_03ffu32;
    for t in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let w = a64_words(&compile(&frame_ir(64, 65536), t));
        assert!(w.contains(&csel), "{t}: {w:08x?}");
        assert!(w.contains(&ldr_xzr_x16), "{t}: {w:08x?}");
    }
    // Zero-size over-aligned slots (locals == 0) must never use a destructive
    // store probe, which would clobber saved x29 when sp is already aligned.
    let zst_align = |align: u32| {
        format!(
            "decl @sink(i64) import
func @zst() -> i64 export {{
  ss0 = slot 0 align {align}
block0:
  v0 = stack_addr ss0
  call @sink(v0)
  return v0
}}
"
        )
    };
    for t in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let w4k = a64_words(&compile(&zst_align(4096), t));
        assert!(w4k.contains(&ldr_xzr_sp), "{t}: {w4k:08x?}");
        assert!(!w4k.contains(&A64_PROBE_SP), "{t}: {w4k:08x?}");
        let w64k = a64_words(&compile(&zst_align(65536), t));
        assert!(w64k.contains(&ldr_xzr_x16), "{t}: {w64k:08x?}");
        assert!(!w64k.contains(&A64_PROBE_SP), "{t}: {w64k:08x?}");
    }
    for t in X86 {
        let code = compile(&frame_ir(64, 65536), t);
        // test [r11], r11 ; cmovbe r11, rsp
        assert_eq!(count(&code, &[0x4d, 0x85, 0x1b]), 1, "{t}");
        assert_eq!(count(&code, &[0x4c, 0x0f, 0x46, 0xdc]), 1, "{t}");
    }
}

const BIG_FRAMES_IR: &str = "decl @sink(i64) import
func @frame64k(i64) -> i64 export {
  ss0 = slot 65536 align 16
block0(v0: i64):
  v1 = stack_addr ss0
  call @sink(v1)
  v2 = load.i64 v1+65528
  return v2
}
func @frame256k(i64) -> i64 export {
  ss0 = slot 262144 align 16
block0(v0: i64):
  v1 = stack_addr ss0
  call @sink(v1)
  v2 = load.i64 v1+262136
  return v2
}
func @aligned64k(i64) -> i64 export {
  ss0 = slot 4096 align 65536
block0(v0: i64):
  v1 = stack_addr ss0
  call @sink(v1)
  return v1
}
func @residual(i64) -> i64 export {
  ss0 = slot 16352 align 16
block0(v0: i64):
  v1 = stack_addr ss0
  call @sink(v1)
  v2 = load.i64 v1+16344
  return v2
}
";

#[test]
fn large_frames_run() {
    require_cc!();
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
static size_t want;
void sink(int64_t p) { memset((void *)p, 0x5a, want); }
int64_t frame64k(int64_t), frame256k(int64_t), aligned64k(int64_t), residual(int64_t);
int main(void) {
  want = 65536; int64_t a = frame64k(0);
  want = 262144; int64_t b = frame256k(0);
  want = 4096; int64_t c = aligned64k(0);
  want = 16352; int64_t d = residual(0);
  printf("%llx %llx %d %llx\n", (long long)a, (long long)b, (int)(c & 0xffff), (long long)d);
  return 0;
}
"#;
    assert_eq!(common::run("stack_probe_run", BIG_FRAMES_IR, c), "5a5a5a5a5a5a5a5a 5a5a5a5a5a5a5a5a 0 5a5a5a5a5a5a5a5a\n");
}

#[test]
fn a_frame_larger_than_the_stack_faults_on_the_guard_page() {
    if common::test_triple().contains("windows") {
        return;
    }
    require_cc!();
    // [victim: 1 MiB, shared with the parent][guard page][stack: 128 KiB].
    // The child runs a 256 KiB frame at the top of the stack; without
    // probes its stores would land in the victim region.
    let c = r#"
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
void sink(int64_t p) { memset((void *)p, 0x5a, 262144); }
int64_t frame256k(int64_t);
static void *run(void *arg) { (void)arg; frame256k(0); return 0; }
int main(void) {
  size_t page = (size_t)sysconf(_SC_PAGESIZE);
  size_t victim = 1 << 20, stack = 128 << 10, total = victim + page + stack;
  char *base = mmap(0, total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
  if (base == MAP_FAILED) return 2;
  if (mprotect(base + victim, page, PROT_NONE)) return 3;
  pid_t pid = fork();
  if (pid == 0) {
    pthread_attr_t attr;
    pthread_t t;
    pthread_attr_init(&attr);
    if (pthread_attr_setstack(&attr, base + victim + page, stack)) _exit(4);
    if (pthread_create(&t, &attr, run, 0)) _exit(5);
    pthread_join(t, 0);
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  size_t dirty = 0;
  for (size_t i = 0; i < victim; i++) dirty += base[i] != 0;
  printf("%s dirty=%zu\n", WIFSIGNALED(status) ? "faulted" : "survived", dirty);
  return 0;
}
"#;
    assert_eq!(common::run("stack_probe_guard", BIG_FRAMES_IR, c), "faulted dirty=0\n");
}

#[test]
fn over_aligned_zero_slot_realigns_the_frame() {
    // A zero-sized slot still hands out its address, aligned to the slot.
    // Nothing else here needs a frame (no call, no callee-saved register),
    // so the prologue must realign sp for the slot alone.
    let ir = "func @zst() -> i64 export {\n  ss0 = slot 0 align 65536\nblock0:\n  v0 = stack_addr ss0\n  return v0\n}\n";
    // 64 KiB is past every probe interval: the alignment gap is walked page
    // by page (`csel x16, x16, x17, hi` / `cmovbe r11, rsp`).
    for t in A64 {
        let w = a64_words(&compile(ir, t));
        assert!(w.contains(&0x9a91_8210), "{t}: {w:08x?}");
    }
    for t in X86 {
        assert_eq!(count(&compile(ir, t), &[0x4c, 0x0f, 0x46, 0xdc]), 1, "{t}");
    }
    // Executed: the address is a multiple of 64 KiB. At entry sp is 8 mod 16
    // (the return address is pushed), so a prologue that never realigned
    // cannot return one.
    require_cc!();
    let c = r#"
#include <stdint.h>
#include <stdio.h>
int64_t zst(void);
int main(void) {
  printf("%d\n", (int)(zst() & 0xffff));
  return 0;
}
"#;
    assert_eq!(common::run("stack_probe_zst", ir, c), "0\n");
}
