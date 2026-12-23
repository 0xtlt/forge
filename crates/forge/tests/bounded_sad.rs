//! Sums of absolute byte differences on AArch64: `uabd` everywhere, and a
//! second loop on `udot` only where the target has DotProd, at O3.

mod common;

use object::{Object, ObjectSection, SectionKind};

/// `a.iter().zip(b).fold(init, |s, (x, y)| s + x.abs_diff(*y) as u64)` as rustc lowers it.
const SAD: &str = r#"
func @kernel(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64, init: i64):
  zero = iconst.i64 0
  jump block1(zero, init)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  pa = iadd a, i
  pb = iadd b, i
  x = load.i8 notrap pa
  y = load.i8 notrap pb
  wx = uext.i32 x
  wy = uext.i32 y
  d = isub wx, wy
  z = iconst.i32 0
  below = icmp slt d, z
  neg = ineg.i32 d
  mag = select below, neg, d
  byte = trunc.i8 mag
  wide = uext.i64 byte
  sum = iadd acc, wide
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, sum)
block3:
  return acc
}
"#;

/// How many `uabd.16b` and `udot.4s` the code of `src` has.
fn uabd_udot_src(src: &str, triple: &str, opt_level: forge::OptLevel) -> (usize, usize) {
    let m = forge::ir::parse::parse_module(src).unwrap();
    let opts = forge::CompileOptions { triple: triple.into(), opt_level, verify: true, threads: 1, ..Default::default() };
    let obj = forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{triple}: {e}"));
    let file = object::File::parse(&*obj).unwrap();
    let text: Vec<u8> = file.sections().filter(|s| s.kind() == SectionKind::Text).flat_map(|s| s.data().unwrap().to_vec()).collect();
    let count = |op: u32| text.as_chunks::<4>().0.iter().filter(|&&w| u32::from_le_bytes(w) & 0xffe0_fc00 == op).count();
    (count(0x6e20_7400), count(0x6e80_9400))
}

/// How many `uabd.16b` and `udot.4s` the code of [`SAD`] has.
fn uabd_udot(triple: &str, opt_level: forge::OptLevel) -> (usize, usize) {
    uabd_udot_src(SAD, triple, opt_level)
}

#[test]
fn only_dot_product_targets_get_the_udot_loops() {
    use forge::OptLevel::{O2, O3};
    // Apple Silicon has DotProd; Linux and iOS devices start at Armv8.0.
    let (uabd, udot) = uabd_udot("aarch64-apple-darwin", O3);
    assert_eq!(udot, 5, "four parts, then one vector at a time");
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-ios"] {
        let (plain, none) = uabd_udot(triple, O3);
        assert_eq!(none, 0, "{triple}");
        assert!(plain > 0, "{triple}");
        assert_eq!(uabd, plain + udot, "{triple}: the ordinary loop, and nothing else");
    }
    // O2 does not interleave by four, and keeps the one vector loop.
    let (uabd, udot) = uabd_udot("aarch64-apple-darwin", O2);
    assert!(uabd > 0 && udot == 0, "{uabd} {udot}");
}

#[test]
fn linux_per_function_dotprod_and_crc_compile_end_to_end() {
    use forge::OptLevel::{O2, O3};
    let sad_dotprod = SAD.replace(
        "func @kernel(i64, i64, i64, i64) -> i64 export {",
        "func @kernel(i64, i64, i64, i64) -> i64 export target_features \"dotprod\" {",
    );
    let (uabd, udot) = uabd_udot_src(&sad_dotprod, "aarch64-unknown-linux-gnu", O3);
    assert_eq!(udot, 5, "Linux function with dotprod should emit 5 udot instructions (uabd={uabd})");

    // Reflected byte CRC on Linux AArch64 at O2: software nibble table without
    // `crc`, hardware `crc32b` when the function has `target_features "crc"`.
    use std::fmt::Write;
    let crc_src = |attrs: &str| {
        let mut s = format!(
            "func @crc(i32, i8) -> i32 export{attrs} {{\nblock0(v0: i32, v1: i8):\n  v2 = uext.i32 v1\n  v3 = bxor v0, v2\n  v4 = iconst.i32 1\n  v5 = iconst.i32 3988292384\n"
        );
        let mut state = 3;
        for i in 0..8 {
            let shift = 6 + i * 5;
            writeln!(s, "  v{shift} = ushr v{state}, v4").unwrap();
            writeln!(s, "  v{} = band v{state}, v4", shift + 1).unwrap();
            writeln!(s, "  v{} = ineg.i32 v{}", shift + 2, shift + 1).unwrap();
            writeln!(s, "  v{} = band v5, v{}", shift + 3, shift + 2).unwrap();
            state = shift + 4;
            writeln!(s, "  v{state} = bxor v{shift}, v{}", shift + 3).unwrap();
        }
        writeln!(s, "  return v{state}\n}}").unwrap();
        s
    };
    let count_crc32b = |attrs: &str| {
        let m = forge::ir::parse::parse_module(&crc_src(attrs)).unwrap();
        let opts = forge::CompileOptions {
            triple: "aarch64-unknown-linux-gnu".into(),
            opt_level: O2,
            verify: true,
            threads: 1,
            ..Default::default()
        };
        let obj = forge::compile_module(m, &opts).unwrap();
        let file = object::File::parse(&*obj).unwrap();
        let text: Vec<u8> = file
            .sections()
            .filter(|s| s.kind() == SectionKind::Text)
            .flat_map(|s| s.data().unwrap().to_vec())
            .collect();
        text.as_chunks::<4>()
            .0
            .iter()
            .filter(|&&w| u32::from_le_bytes(w) & 0xffe0_fc00 == 0x1ac0_4000)
            .count()
    };
    assert_eq!(count_crc32b(""), 0, "Linux without crc should use nibble table");
    assert_eq!(count_crc32b(" target_features \"crc\""), 1, "Linux with crc should emit crc32b");
}

const DRIVER: &str = r#"
#include <stdio.h>
#include <string.h>
unsigned long long kernel(const unsigned char *a, const unsigned char *b, long long n, unsigned long long init);
static unsigned char a[70000], b[70000];
static const long long ns[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 143, 144, 191, 192, 255, 256, 1023, 4096, 65535, 65536, 65537, 69000};
static int check(void) {
  for (unsigned k = 0; k < sizeof ns / sizeof *ns; k++)
    for (int off = 0; off < 16; off++)
      for (int seed = 0; seed < 2; seed++) {
        unsigned long long init = seed ? ~0ull - 7 : 5, want = init;
        for (long long i = 0; i < ns[k]; i++) want += a[off + i] > b[i] ? a[off + i] - b[i] : b[i] - a[off + i];
        unsigned long long got = kernel(a + off, b, ns[k], init);
        if (got != want) { printf("n=%lld off=%d: %llu, not %llu\n", ns[k], off, got, want); return 1; }
      }
  return 0;
}
int main(void) {
  for (unsigned k = 0; k < sizeof a; k++) { a[k] = (unsigned char)(k * 71 + (k >> 8)); b[k] = (unsigned char)(255 - k * 19); }
  if (check()) return 0;
  // The largest sums: every difference is 255.
  memset(a, 255, sizeof a);
  memset(b, 0, sizeof b);
  if (check()) return 0;
  printf("ok\n");
  return 0;
}
"#;

#[test]
fn sums_match_a_scalar_loop_around_every_bound() {
    require_cc!();
    if !common::native() {
        return;
    }
    for level in [forge::OptLevel::O2, forge::OptLevel::O3] {
        let driver = common::build_driver(&format!("bounded_sad_{level:?}"), SAD, DRIVER, level, "c");
        assert_eq!(driver.run(&[]), "ok\n", "{level:?}");
    }
}
