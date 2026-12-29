//! `return_address`: the address the function returns to, in leaves, after
//! calls, on cold paths and in deep frames, at each optimization level.

mod common;

use forge::OptLevel;

/// `uses(...)`: a sum of `n` values kept over a call, so that the function
/// saves registers.
fn kept_over_a_call(n: usize) -> String {
    let mut ir = String::new();
    for i in 0..n {
        ir += &format!("  k{i} = load.i64 p+{}\n", 8 * i);
    }
    ir += "  t0 = call @opaque(k0)\n";
    for i in 0..n {
        ir += &format!("  t{} = iadd t{i}, k{i}\n", i + 1);
    }
    ir += &format!("  store t{n}, p\n");
    ir
}

fn module() -> String {
    let busy = kept_over_a_call(24);
    format!(
        r#"
decl @opaque(i64) -> i64 import
func @leaf() -> i64 export noinline {{
block0:
  r = return_address
  return r
}}
func @twin() -> i64 export noinline {{
block0:
  r = return_address
  return r
}}
func @leaf_args(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export noinline {{
block0(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64, i: i64, j: i64, k: i64):
  x = iadd j, k
  store x, a
  r = return_address
  return r
}}
func @late(i64) -> i64 export noinline {{
  ss0 = slot 4000 align 16
block0(p: i64):
{busy}  s = stack_addr ss0
  u = ptrtoint_call
  return r
}}
func @cold(i64, i64) -> i64 export noinline {{
block0(p: i64, n: i64):
  brif n, block1, block2
block1:
{busy}  r = return_address
  return r
block2:
  z = iconst.i64 0
  return z
}}
func @caller() -> i64 export noinline {{
block0:
  a = call @leaf()
  b = call @leaf()
  c = call @twin()
  d1 = isub b, a
  d2 = isub c, b
  z = iconst.i64 0
  c1 = icmp ne d1, z
  c2 = icmp ne d2, z
  both = band c1, c2
  r = select both, a, z
  return r
}}
"#
    )
    .replace("  u = ptrtoint_call\n", "  call @fill(s)\n  r = return_address\n")
    .replace("decl @opaque(i64) -> i64 import\n", "decl @opaque(i64) -> i64 import\ndecl @fill(i64) import\n")
}

const DRIVER: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
uintptr_t leaf(void), twin(void), leaf_args(long *, long, long, long, long, long, long, long, long, long, long);
uintptr_t late(long *), cold(long *, long), caller(void);
long opaque(long v) { return v * 2 + 1; }
void fill(char *p) { memset(p, 0x5a, 4000); }
/* (The volatile keeps the call from being a tail call.) */
#define THROUGH(name, call) \
  __attribute__((noinline)) int name(void) { \
    long v[24]; for (int i = 0; i < 24; i++) v[i] = i; \
    volatile uintptr_t r = (call); \
    (void)v; \
    return r > (uintptr_t)&name && r < (uintptr_t)&name + 4096; \
  }
THROUGH(through_leaf, leaf())
THROUGH(through_args, leaf_args(v, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
THROUGH(through_late, late(v))
THROUGH(through_cold, cold(v, 1))
int main(void) {
  long v[24] = {0};
  uintptr_t a = caller();
  printf("%d %d %d %d\n", through_leaf(), through_args(), through_late(), through_cold());
  printf("%d %d\n", a > (uintptr_t)&caller && a < (uintptr_t)&caller + 256, cold(v, 0) == 0);
  return 0;
}
"#;

#[test]
fn functions_know_the_address_they_return_to() {
    require_cc!();
    let ir = module();
    for opt in [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        assert_eq!(common::run_opt("return_address", &ir, DRIVER, opt), "1 1 1 1\n1 1\n", "{opt:?}");
    }
}

/// The registers where a stack walk starts: the code's own address, and the
/// stack and frame pointers of the function.
#[test]
fn saved_registers_describe_the_function() {
    require_cc!();
    if !common::aarch64() {
        return;
    }
    let ir = r#"
decl @__forge_a64_save_registers(i64) import
decl @opaque(i64) -> i64 import
func @save(i64) -> i64 export noinline {
block0(p: i64):
  call @__forge_a64_save_registers(p)
  r = call @opaque(p)
  return r
}
"#;
    let driver = r#"
#include <stdint.h>
#include <stdio.h>
uintptr_t save(uintptr_t *);
/* Snapshot the frame record while save is active. A subsequent call to
   printf can reuse that stack space as soon as save returns. */
uintptr_t opaque(uintptr_t *r) {
  uintptr_t *fp = (uintptr_t *)r[29];
  r[33] = fp[0];
  r[34] = fp[1];
  return (uintptr_t)r;
}
int main(void) {
  uintptr_t r[35] = {0}, here = (uintptr_t)__builtin_frame_address(0);
  int same = save(r) == (uintptr_t)r;
  uintptr_t *fp = r + 33;
  printf("%d %d %d ", same, r[32] >= (uintptr_t)&save && r[32] < (uintptr_t)&save + 256, r[31] <= r[29] && r[29] < here);
  printf("%d %d\n", fp[0] == here, fp[1] > (uintptr_t)&main && fp[1] < (uintptr_t)&main + 1024);
  return 0;
}
"#;
    for opt in [OptLevel::O0, OptLevel::O2] {
        assert_eq!(common::run_opt("save_registers", ir, driver, opt), "1 1 1 1 1\n", "{opt:?}");
    }
}
