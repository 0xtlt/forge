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
