//! Leaf frames (on ELF x86-64 without a frame record: the saved registers
//! and the stack arguments are found from `rsp`), and a narrow `ctz` of a
//! value tested nonzero whose register holds other bits above it, run
//! against C.

mod common;

const IR: &str = r#"
func @spin(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):
  z = iconst.i64 0
  jump block1(z, a1, a2, a3, a4, a5, a6, a7, n, a1, a7)
block1(i: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64, s6: i64, s7: i64, s8: i64, s9: i64, s10: i64):
  t1 = iadd s1, s2
  t2 = bxor s2, s3
  t3 = iadd s3, s4
  t4 = bxor s4, s5
  t5 = iadd s5, s6
  t6 = bxor s6, s7
  t7 = iadd s7, s8
  t8 = bxor s8, s9
  t9 = iadd s9, s10
  t10 = bxor s10, s1
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10), block2
block2:
  r1 = iadd s1, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, s6
  r6 = iadd r5, s7
  r7 = iadd r6, s8
  r8 = iadd r7, s9
  r9 = iadd r8, s10
  return r9
}
func @local(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store a6, p
  store a7, q
  x = load.i64 p
  y = load.i64 q
  s = imul x, y
  t = iadd s, a0
  u = bxor t, a5
  return u
}
func @low(i64) -> i64 export {
block0(x: i64):
  m = trunc.i16 x
  z = iconst.i16 0
  c = icmp ne m, z
  brif c, block1, block2
block1:
  t = ctz.i16 m
  r = uext.i64 t
  return r
block2:
  k = iconst.i64 99
  return k
}
"#;

const C: &str = r#"
#include <stdio.h>
#include <stdint.h>
typedef uint64_t u64;
u64 spin(u64, u64, u64, u64, u64, u64, u64, u64);
u64 local(u64, u64, u64, u64, u64, u64, u64, u64);
u64 low(u64);
static u64 spin_ref(u64 n, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7) {
  u64 i = 0, s1 = a1, s2 = a2, s3 = a3, s4 = a4, s5 = a5, s6 = a6, s7 = a7, s8 = n, s9 = a1, s10 = a7;
  for (;;) {
    u64 t1 = s1 + s2, t2 = s2 ^ s3, t3 = s3 + s4, t4 = s4 ^ s5, t5 = s5 + s6;
    u64 t6 = s6 ^ s7, t7 = s7 + s8, t8 = s8 ^ s9, t9 = s9 + s10, t10 = s10 ^ s1;
    if (i + 1 >= n) break;
    i += 1;
    s1 = t1; s2 = t2; s3 = t3; s4 = t4; s5 = t5; s6 = t6; s7 = t7; s8 = t8; s9 = t9; s10 = t10;
  }
  return s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10;
}
static u64 low_ref(u64 x) {
  unsigned m = (unsigned)(x & 0xffff);
  return m ? (u64)__builtin_ctz(m) : 99;
}
int main(void) {
  int bad = 0, n = 0;
  for (u64 k = 0; k < 40; k++) {
    u64 a[8];
    for (int j = 0; j < 8; j++) a[j] = (k + 1) * 0x9e3779b97f4a7c15ull + (u64)j * 0xbf58476d1ce4e5b9ull;
    u64 got = spin(k, a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    u64 want = spin_ref(k, a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    if (got != want) { printf("spin %llu: %llx != %llx\n", (unsigned long long)k, (unsigned long long)got, (unsigned long long)want); bad++; }
    got = local(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    want = a[6] * a[7] + a[0] ^ a[5];
    if (got != want) { printf("local %llu: %llx != %llx\n", (unsigned long long)k, (unsigned long long)got, (unsigned long long)want); bad++; }
    n += 2;
  }
  u64 xs[] = {0, 1, 0x8000, 0x10000, 0xffff0000ull, 0xffffffffffff0000ull, 0xffffffffffff8000ull,
              0x1234567800000040ull, 0xffffffff00010000ull, 0xfffffffffffffffeull, 0x0000000100000100ull};
  for (unsigned j = 0; j < sizeof xs / sizeof xs[0]; j++) {
    u64 got = low(xs[j]), want = low_ref(xs[j]);
    if (got != want) { printf("low %llx: %llu != %llu\n", (unsigned long long)xs[j], (unsigned long long)got, (unsigned long long)want); bad++; }
    n++;
  }
  printf("%d checks, %d bad\n", n, bad);
  return 0;
}
"#;

#[test]
fn leaf_frames_and_narrow_bit_scans_match_c() {
    require_cc!();
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O2, "o2")] {
        let out = common::run_opt(&format!("leaf_frames_{tag}"), IR, C, opt);
        assert_eq!(out.trim(), "91 checks, 0 bad", "{tag}: {out}");
    }
}

/// A callee address (`symbol_addr` of a local function, recreated by one
/// `lea`) that a call reads as its target and that stays live after it:
/// the call leaves no gap between that read and its clobbers, so the
/// address keeps a callee-saved register through the call. It used to get
/// none on x86-64 ("no register available"). Also the address passed as an
/// argument, a constant passed to a call and used after it, and the
/// address read by the call of a loop.
const REMAT_CALLEE_IR: &str = r#"
func @rc_h(i64) -> i64 local noinline {
block0(x: i64):
  k3 = iconst.i64 3
  m = imul x, k3
  one = iconst.i64 1
  r = iadd m, one
  return r
}
func @rc_g(i64) -> i64 local noinline {
block0(x: i64):
  k = iconst.i64 85
  r = bxor x, k
  return r
}
func @rc_h2(i64, i64) -> i64 local noinline {
block0(fp: i64, x: i64):
  me = symbol_addr @rc_h2
  c = icmp eq fp, me
  seven = iconst.i64 7
  add = select c, seven, fp
  k5 = iconst.i64 5
  m = imul x, k5
  r = iadd m, add
  return r
}
func @twice(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  p = symbol_addr @rc_h
  a = call_indirect sig0, p(x)
  b = call_indirect sig0, p(a)
  return b
}
func @around(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  p = symbol_addr @rc_h
  a = call_indirect sig0, p(x)
  b = call @rc_g(a)
  c = call_indirect sig0, p(b)
  return c
}
func @self_arg(i64) -> i64 export {
  sig0 = (i64, i64) -> i64
block0(x: i64):
  p = symbol_addr @rc_h2
  a = call_indirect sig0, p(p, x)
  b = call_indirect sig0, p(p, a)
  k = iconst.i64 1000003
  c = call_indirect sig0, p(k, b)
  d = iadd c, k
  return d
}
func @loop(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(n: i64, x: i64):
  p = symbol_addr @rc_h
  z = iconst.i64 0
  jump block1(z, x)
block1(i: i64, acc: i64):
  acc2 = call_indirect sig0, p(acc)
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, acc2), block2
block2:
  return acc2
}
"#;

const REMAT_CALLEE_C: &str = r#"
#include <stdio.h>
#include <stdint.h>
typedef uint64_t u64;
static u64 h(u64 x) { return x * 3 + 1; }
static u64 g(u64 x) { return x ^ 85; }
static u64 h2(u64 fp, u64 x) { return x * 5 + fp; }
u64 twice(u64);
u64 around(u64);
u64 self_arg(u64);
u64 loop(u64, u64);
int main(void) {
  int bad = 0, n = 0;
  for (u64 k = 0; k < 20; k++) {
    u64 x = (k + 1) * 0x9e3779b97f4a7c15ull;
    u64 got = twice(x), want = h(h(x));
    if (got != want) { printf("twice %llu: %llx != %llx\n", (unsigned long long)k, (unsigned long long)got, (unsigned long long)want); bad++; }
    got = around(x), want = h(g(h(x)));
    if (got != want) { printf("around %llu: %llx != %llx\n", (unsigned long long)k, (unsigned long long)got, (unsigned long long)want); bad++; }
    got = self_arg(x), want = h2(1000003, h2(7, h2(7, x))) + 1000003;
    if (got != want) { printf("self_arg %llu: %llx != %llx\n", (unsigned long long)k, (unsigned long long)got, (unsigned long long)want); bad++; }
    want = x;
    u64 i = 0;
    do { want = h(want); i++; } while (i < k + 1);
    got = loop(k + 1, x);
    if (got != want) { printf("loop %llu: %llx != %llx\n", (unsigned long long)k, (unsigned long long)got, (unsigned long long)want); bad++; }
    n += 4;
  }
  printf("%d checks, %d bad\n", n, bad);
  return 0;
}
"#;

#[test]
fn remat_callee_read_by_calls_matches_c() {
    require_cc!();
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O1, "o1"), (forge::OptLevel::O2, "o2"), (forge::OptLevel::O3, "o3")] {
        let out = common::run_opt(&format!("remat_callee_{tag}"), REMAT_CALLEE_IR, REMAT_CALLEE_C, opt);
        assert_eq!(out.trim(), "80 checks, 0 bad", "{tag}: {out}");
    }
}

/// A leaf with callee-saved registers and spills (six values live
/// around a loop that calls nothing), left by a tail call or by one of
/// two returns.
const STEP_IR: &str = r#"
decl @st_g(i64) -> i64 import
func @st_leaf(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, sel: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):
  z = iconst.i64 0
  jump block1(z, a2, a3, a4, a5, a6, a7)
block1(i: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64, s6: i64):
  t1 = iadd s1, s2
  t2 = bxor s2, s3
  t3 = iadd s3, s4
  t4 = bxor s4, s5
  t5 = iadd s5, s6
  t6 = bxor s6, s1
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, t1, t2, t3, t4, t5, t6), block2
block2:
  r1 = iadd s1, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, s6
  k1 = iconst.i64 1
  c2 = icmp eq sel, k1
  brif c2, block3, block4
block3:
  t = call @st_g(r5)
  return t
block4:
  k2 = iconst.i64 2
  c3 = icmp eq sel, k2
  brif c3, block5, block6
block5:
  return r4
block6:
  return r5
}
"#;

/// Single-steps `st_leaf` (the trap flag), and at each instruction until
/// it returns unwinds from the `SIGTRAP` handler: the interrupted frame
/// must lead to the caller's return address.
const STEP_C: &str = r#"
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ucontext.h>
#include <unwind.h>
typedef uint64_t u64;
u64 st_leaf(u64, u64, u64, u64, u64, u64, u64, u64);
u64 st_g(u64 x) { return x ^ 0x1234; }
static volatile uintptr_t leaf_at, ra;
static volatile int inside, steps, bad;
static volatile long first_bad = -1;
struct walk { uintptr_t ips[24]; int n; };
static _Unwind_Reason_Code collect(struct _Unwind_Context *ctx, void *arg) {
  struct walk *w = arg;
  if (w->n == 24) return _URC_END_OF_STACK;
  w->ips[w->n++] = _Unwind_GetIP(ctx);
  return _URC_NO_REASON;
}
static void on_trap(int sig, siginfo_t *si, void *ucv) {
  (void)sig; (void)si;
  ucontext_t *uc = ucv;
  uintptr_t rip = uc->uc_mcontext.gregs[REG_RIP];
  if (!inside) {
    if (rip != leaf_at) return;
    inside = 1;
    ra = *(uintptr_t *)uc->uc_mcontext.gregs[REG_RSP];
  } else if (rip == ra) {
    inside = 0;
    return;
  }
  struct walk w;
  w.n = 0;
  _Unwind_Backtrace(collect, &w);
  int ok = 0;
  for (int i = 0; i + 1 < w.n; i++) ok |= w.ips[i] == rip && w.ips[i + 1] == ra;
  steps++;
  if (!ok) {
    bad++;
    if (first_bad < 0) first_bad = (long)(rip - leaf_at);
  }
}
int main(void) {
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = on_trap;
  sa.sa_flags = SA_SIGINFO;
  sigaction(SIGTRAP, &sa, 0);
  leaf_at = (uintptr_t)&st_leaf;
  u64 sum = 0;
  for (u64 sel = 0; sel < 3; sel++) {
    __asm__ volatile("pushfq; orq $0x100, (%%rsp); popfq" ::: "memory", "cc");
    sum += st_leaf(3, sel, 11, 22, 33, 44, 55, 66);
    __asm__ volatile("pushfq; andq $~0x100, (%%rsp); popfq" ::: "memory", "cc");
  }
  printf("%s, %d bad, first at %ld\n", steps > 100 ? "stepped" : "few steps", bad, first_bad);
  return sum == 0;
}
"#;

#[test]
fn leaf_frames_unwind_at_every_instruction() {
    // The CFI of a leaf frame without a record describes its prologue and
    // each epilogue: an asynchronous unwind (a profiler's signal) finds
    // the caller from any instruction, also between the `pop`s, at the
    // `ret`, and after a tail call's `jmp`.
    require_cc!();
    let triple = common::test_triple();
    if !(triple.starts_with("x86_64") && triple.contains("linux")) || !common::native() {
        eprintln!("skipping: single-steps x86-64 Linux code");
        return;
    }
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O2, "o2")] {
        // `mov rbp, rsp`: the leaf has no frame record.
        let obj = common::compile_ir(STEP_IR, opt);
        assert!(!obj.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "{tag}: st_leaf keeps a frame record");
        let out = common::run_opt(&format!("leaf_unwind_{tag}"), STEP_IR, STEP_C, opt);
        assert_eq!(out.trim(), "stepped, 0 bad, first at -1", "{tag}: {out}");
    }
}

/// Functions with a frame record (`push rbp; mov rbp, rsp`): calls with
/// values in callee-saved registers, stack arguments in and out, a
/// realigned frame, a frame over a page, Win64 frames (`rsi`, `rdi` and
/// `xmm6..15` saved, one realigned), left by returns (one shared
/// epilogue), a tail call and an indirect tail call.
const RECORD_IR: &str = r#"
decl @fr_g(i64) -> i64 import
decl @fr_h(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
func @fr_calls(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, sel: i64, a2: i64, a3: i64, a4: i64, a5: i64, s6: i64, s7: i64):
  c1 = call @fr_g(a2)
  t1 = iadd c1, a3
  t2 = bxor t1, s6
  c2 = call @fr_g(t2)
  u = iadd c2, s7
  w = bxor u, a4
  k1 = iconst.i64 1
  e1 = icmp eq sel, k1
  brif e1, block1, block2
block1:
  t = call @fr_g(w)
  return t
block2:
  k2 = iconst.i64 2
  e2 = icmp eq sel, k2
  brif e2, block3, block4
block3:
  r = iadd w, a5
  return r
block4:
  r2 = bxor w, n
  return r2
}
func @fr_out(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  one = iconst.i64 1
  a = iadd x, one
  b = iadd y, one
  r = call @fr_h(x, y, a, b, x, y, a, b)
  s = iadd r, x
  return s
}
func @fr_align(i64, i64) -> i64 export {
  ss0 = slot 64 align 64
block0(x: i64, y: i64):
  p = stack_addr ss0
  store x, p
  c = call @fr_g(y)
  v = load.i64 p
  m = iconst.i64 63
  al = band p, m
  s = iadd c, v
  r = iadd s, al
  return r
}
func @fr_big(i64, i64) -> i64 export {
  ss0 = slot 9000 align 8
  sig0 = (i64) -> i64
block0(f: i64, x: i64):
  p = stack_addr ss0
  store x, p
  a = call_indirect sig0, f(x)
  v = load.i64 p
  b = iadd a, v
  r = call_indirect sig0, f(b)
  return r
}
func @fr_win(i64, i64) -> i64 win64cc export {
block0(a: i64, b: i64):
  r = call @fr_g(a)
  s = iadd r, b
  return s
}
func @fr_win_al(i64, i64) -> i64 win64cc export {
  ss0 = slot 32 align 32
block0(a: i64, b: i64):
  p = stack_addr ss0
  store a, p
  r = call @fr_g(b)
  v = load.i64 p
  s = iadd r, v
  return s
}
"#;

/// Single-steps the functions of `RECORD_IR` as `STEP_C` does `st_leaf`,
/// into what they call: at each instruction until the function returns,
/// the unwind from the `SIGTRAP` handler must pass the interrupted
/// instruction, then the caller's return address. An unwind that faults
/// counts as a bad one.
const RECORD_C: &str = r#"
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ucontext.h>
#include <unwind.h>
typedef uint64_t u64;
typedef int64_t i64;
u64 fr_calls(u64, u64, u64, u64, u64, u64, u64, u64);
u64 fr_out(u64, u64);
u64 fr_align(u64, u64);
u64 fr_big(u64 (*)(u64), u64);
i64 __attribute__((ms_abi)) fr_win(i64, i64);
i64 __attribute__((ms_abi)) fr_win_al(i64, i64);
__attribute__((noinline)) u64 fr_g(u64 x) { return x ^ 0x1234; }
__attribute__((noinline)) u64 fr_h(u64 a, u64 b, u64 c, u64 d, u64 e, u64 f, u64 g, u64 h) {
  return a + 2 * b + 3 * c + 5 * d + 7 * e + 11 * f + 13 * g + 17 * h;
}
static uintptr_t entries[6];
static volatile uintptr_t ra;
static volatile int inside = -1, steps, bad, first_fn = -1;
static volatile long first_bad = -1;
static sigjmp_buf fault;
static volatile int armed;
struct walk { uintptr_t ips[32]; int n; };
static _Unwind_Reason_Code collect(struct _Unwind_Context *ctx, void *arg) {
  struct walk *w = arg;
  if (w->n == 32) return _URC_END_OF_STACK;
  w->ips[w->n++] = _Unwind_GetIP(ctx);
  return _URC_NO_REASON;
}
static void on_fault(int sig) {
  if (armed) {
    armed = 0;
    siglongjmp(fault, 1);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}
static void on_trap(int sig, siginfo_t *si, void *ucv) {
  (void)sig; (void)si;
  ucontext_t *uc = ucv;
  uintptr_t rip = uc->uc_mcontext.gregs[REG_RIP];
  if (inside < 0) {
    for (int k = 0; k < 6; k++) {
      if (rip == entries[k]) inside = k;
    }
    if (inside < 0) return;
    ra = *(uintptr_t *)uc->uc_mcontext.gregs[REG_RSP];
  } else if (rip == ra) {
    inside = -1;
    return;
  }
  static struct walk w;
  volatile int ok = 0;
  w.n = 0;
  if (sigsetjmp(fault, 1) == 0) {
    armed = 1;
    _Unwind_Backtrace(collect, &w);
    armed = 0;
    for (int i = 0; i < w.n; i++) {
      if (w.ips[i] != rip) continue;
      for (int j = i + 1; j < w.n; j++) ok |= w.ips[j] == ra;
      break;
    }
  }
  steps++;
  if (!ok) {
    bad++;
    if (first_bad < 0) {
      first_fn = inside;
      first_bad = (long)(rip - entries[inside]);
    }
  }
}
#define STEP(e) do { \
    __asm__ volatile("pushfq; orq $0x100, (%%rsp); popfq" ::: "memory", "cc"); \
    sum += (u64)(e); \
    __asm__ volatile("pushfq; andq $~0x100, (%%rsp); popfq" ::: "memory", "cc"); \
  } while (0)
int main(void) {
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = on_trap;
  sa.sa_flags = SA_SIGINFO;
  sigaction(SIGTRAP, &sa, 0);
  signal(SIGSEGV, on_fault);
  signal(SIGBUS, on_fault);
  entries[0] = (uintptr_t)&fr_calls;
  entries[1] = (uintptr_t)&fr_out;
  entries[2] = (uintptr_t)&fr_align;
  entries[3] = (uintptr_t)&fr_big;
  entries[4] = (uintptr_t)&fr_win;
  entries[5] = (uintptr_t)&fr_win_al;
  u64 sum = 0;
  for (u64 sel = 0; sel < 3; sel++) STEP(fr_calls(3, sel, 11, 22, 33, 44, 55, 66));
  STEP(fr_out(5, 7));
  STEP(fr_align(5, 7));
  STEP(fr_big(fr_g, 9));
  STEP(fr_win(5, 7));
  STEP(fr_win_al(5, 7));
  u64 want = 0;
  for (u64 sel = 0; sel < 3; sel++) {
    u64 w = (fr_g(fr_g(11) + 22 ^ 55) + 66) ^ 33;
    want += sel == 1 ? fr_g(w) : sel == 2 ? w + 44 : w ^ 3;
  }
  want += fr_h(5, 7, 6, 8, 5, 7, 6, 8) + 5;
  want += fr_g(7) + 5;
  want += fr_g(fr_g(9) + 9);
  want += fr_g(5) + 7;
  want += fr_g(7) + 5;
  printf("%s, %s, %d bad, first at %d+%ld\n", sum == want ? "same" : "different", steps > 150 ? "stepped" : "few steps", bad, first_fn, first_bad);
  return 0;
}
"#;

#[test]
fn frame_records_unwind_at_every_instruction() {
    // The CFI of a frame with a record describes its epilogues too: an
    // asynchronous unwind finds the caller from any instruction, also
    // between the `pop`s, after `pop rbp`, at the `ret` and at a tail
    // call's `jmp`, and in the code after an epilogue.
    require_cc!();
    let triple = common::test_triple();
    if !(triple.starts_with("x86_64") && triple.contains("linux")) || !common::native() {
        eprintln!("skipping: single-steps x86-64 Linux code");
        return;
    }
    let levels = [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O1, "o1"), (forge::OptLevel::O2, "o2"), (forge::OptLevel::O3, "o3")];
    let outs: Vec<String> = levels
        .iter()
        .map(|&(opt, tag)| format!("{tag}: {}", common::run_opt(&format!("record_unwind_{tag}"), RECORD_IR, RECORD_C, opt).trim()))
        .collect();
    let want: Vec<String> = levels.iter().map(|(_, tag)| format!("{tag}: same, stepped, 0 bad, first at -1+-1")).collect();
    assert_eq!(outs, want);
}
