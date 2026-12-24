//! Native execution tests for vectorized algebraic FP reductions (`fadd_fast`,
//! `fsub_fast`, `fmul_fast`) across edge lengths `0..=4096` on the host CPU
//! (including AVX2+FMA on x86-64 and NEON on AArch64).

mod common;

use forge::OptLevel;
use object::{Object, ObjectSection};

fn host_target_features() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            " target_features \"avx2,fma\""
        } else if std::arch::is_x86_feature_detected!("avx2") {
            " target_features \"avx2\""
        } else {
            ""
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        ""
    }
}

#[test]
fn native_vectorized_algebraic_fp_sums_subs_and_dots() {
    require_cc!();
    let feat = host_target_features();
    let ir = format!(
        r#"
func @sum_f32(i64, i64, f32) -> f32 export{feat} {{
block0(pa: i64, n: i64, init: f32):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  p = iadd pa, off
  x = load.f32 notrap p
  acc2 = fadd_fast acc, x
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}

func @sum_f32_fold(i64, i64, f32) -> f32 export{feat} {{
block0(p0: i64, end: i64, init: f32):
  empty = icmp eq p0, end
  brif empty, block2(init), block1(p0, init)
block1(p: i64, acc: f32):
  p_nn = nonnull.i64 p
  x = load.f32 notrap p_nn
  acc2 = fadd_fast acc, x
  four = iconst.i64 4
  pnext = iadd p_nn, four
  more = icmp ne pnext, end
  brif more, block1(pnext, acc2), block2(acc2)
block2(res: f32):
  return res
}}

func @sub_f32(i64, i64, f32) -> f32 export{feat} {{
block0(pa: i64, n: i64, init: f32):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  p = iadd pa, off
  x = load.f32 notrap p
  acc2 = fsub_fast acc, x
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}

func @dot_f32(i64, i64, i64, f32) -> f32 export{feat} {{
block0(pa: i64, pb: i64, n: i64, init: f32):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.f32 notrap xa
  y = load.f32 notrap xb
  prod = fmul_fast x, y
  acc2 = fadd_fast acc, prod
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}

func @norm2_f32(i64, i64) -> f32 export{feat} {{
block0(pa: i64, n: i64):
  z = iconst.i64 0
  init = fconst.f32 0x0
  jump block1(z, init)
block1(i: i64, acc: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  xa = iadd pa, off
  x = load.f32 notrap xa
  sq = fmul_fast x, x
  acc2 = fadd_fast sq, acc
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}

func @dot_sub_f64(i64, i64, i64, f64) -> f64 export{feat} {{
block0(pa: i64, pb: i64, n: i64, init: f64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.f64 notrap xa
  y = load.f64 notrap xb
  prod = fmul_fast x, y
  acc2 = fsub_fast acc, prod
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}

func @sum_f64(i64, i64, f64) -> f64 export{feat} {{
block0(pa: i64, n: i64, init: f64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  p = iadd pa, off
  x = load.f64 notrap p
  acc2 = fadd_fast acc, x
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}

func @dot_f64(i64, i64, i64, f64) -> f64 export{feat} {{
block0(pa: i64, pb: i64, n: i64, init: f64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.f64 notrap xa
  y = load.f64 notrap xb
  prod = fmul_fast x, y
  acc2 = fadd_fast acc, prod
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}
"#
    );

    let driver = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

float sum_f32(const float *, size_t, float);
float sum_f32_fold(const float *, const float *, float);
float sub_f32(const float *, size_t, float);
float dot_f32(const float *, const float *, size_t, float);
float norm2_f32(const float *, size_t);
double sum_f64(const double *, size_t, double);
double dot_f64(const double *, const double *, size_t, double);
double dot_sub_f64(const double *, const double *, size_t, double);

static int eq_f32(float a, float b) {
  uint32_t ua, ub;
  memcpy(&ua, &a, 4);
  memcpy(&ub, &b, 4);
  return ua == ub;
}
static int eq_f64(double a, double b) {
  uint64_t ua, ub;
  memcpy(&ua, &a, 8);
  memcpy(&ub, &b, 8);
  return ua == ub;
}

int main(void) {
  static const size_t lengths[] = {0, 1, 7, 8, 15, 16, 31, 32, 33, 100, 4096};
  static float a32_int[4096], b32_int[4096], a32_frac[4096], b32_frac[4096], nz32[64];
  static double a64_int[4096], b64_int[4096], a64_frac[4096], b64_frac[4096];

  for (size_t i = 0; i < 4096; ++i) {
    a32_int[i] = (float)((int)(i % 13) - 6);
    b32_int[i] = (float)((int)(i % 7) - 3);
    a64_int[i] = (double)((int)(i % 17) - 8);
    b64_int[i] = (double)((int)(i % 11) - 5);
    a32_frac[i] = (float)sin((double)i * 0.13) * 0.5f;
    b32_frac[i] = (float)cos((double)i * 0.29) * 0.5f;
    a64_frac[i] = sin((double)i * 0.13) * 0.5;
    b64_frac[i] = cos((double)i * 0.29) * 0.5;
  }
  for (size_t i = 0; i < 64; ++i) nz32[i] = -0.0f;

  // Signed -0.0 additive identity check.
  if (!eq_f32(sum_f32(nz32, 64, -0.0f), -0.0f)) { fprintf(stderr, "nz sum_f32 failed\n"); return 1; }
  if (!eq_f32(sum_f32_fold(nz32, nz32 + 64, -0.0f), -0.0f)) { fprintf(stderr, "nz sum_f32_fold failed\n"); return 2; }

  for (size_t k = 0; k < sizeof(lengths) / sizeof(*lengths); ++k) {
    size_t n = lengths[k];
    // 1. Exact checks on integer-valued floats.
    float ref_s32 = 11.0f, ref_d32 = 11.0f, ref_dot32 = -5.0f, ref_n2 = 0.0f;
    double ref_s64 = 13.0, ref_dot64 = -7.0, ref_dsub64 = 100.0;
    for (size_t i = 0; i < n; ++i) {
      ref_s32 += a32_int[i];
      ref_d32 -= a32_int[i];
      ref_dot32 += a32_int[i] * b32_int[i];
      ref_n2 += a32_int[i] * a32_int[i];
      ref_s64 += a64_int[i];
      ref_dot64 += a64_int[i] * b64_int[i];
      ref_dsub64 -= a64_int[i] * b64_int[i];
    }
    if (!eq_f32(sum_f32(a32_int, n, 11.0f), ref_s32)) { fprintf(stderr, "sum_f32 n=%zu\n", n); return 10; }
    if (!eq_f32(sum_f32_fold(a32_int, a32_int + n, 11.0f), ref_s32)) { fprintf(stderr, "sum_f32_fold n=%zu\n", n); return 11; }
    if (!eq_f32(sub_f32(a32_int, n, 11.0f), ref_d32)) { fprintf(stderr, "sub_f32 n=%zu\n", n); return 12; }
    if (!eq_f32(dot_f32(a32_int, b32_int, n, -5.0f), ref_dot32)) { fprintf(stderr, "dot_f32 n=%zu\n", n); return 13; }
    if (!eq_f32(norm2_f32(a32_int, n), ref_n2)) { fprintf(stderr, "norm2_f32 n=%zu\n", n); return 14; }
    if (!eq_f64(sum_f64(a64_int, n, 13.0), ref_s64)) { fprintf(stderr, "sum_f64 n=%zu\n", n); return 15; }
    if (!eq_f64(dot_f64(a64_int, b64_int, n, -7.0), ref_dot64)) { fprintf(stderr, "dot_f64 n=%zu\n", n); return 16; }
    if (!eq_f64(dot_sub_f64(a64_int, b64_int, n, 100.0), ref_dsub64)) { fprintf(stderr, "dot_sub_f64 n=%zu\n", n); return 17; }

    // 2. Tight-tolerance checks on fractional floats.
    double exact_s32 = 0.25, exact_d32 = 0.25, exact_dot32 = -0.5, exact_n2 = 0.0;
    double exact_s64 = 0.25, exact_dot64 = -0.5, exact_dsub64 = 2.0;
    for (size_t i = 0; i < n; ++i) {
      exact_s32 += (double)a32_frac[i];
      exact_d32 -= (double)a32_frac[i];
      exact_dot32 += (double)a32_frac[i] * (double)b32_frac[i];
      exact_n2 += (double)a32_frac[i] * (double)a32_frac[i];
      exact_s64 += a64_frac[i];
      exact_dot64 += a64_frac[i] * b64_frac[i];
      exact_dsub64 -= a64_frac[i] * b64_frac[i];
    }
    if (fabs((double)sum_f32(a32_frac, n, 0.25f) - exact_s32) > 1e-4) return 20;
    if (fabs((double)sum_f32_fold(a32_frac, a32_frac + n, 0.25f) - exact_s32) > 1e-4) return 21;
    if (fabs((double)sub_f32(a32_frac, n, 0.25f) - exact_d32) > 1e-4) return 22;
    if (fabs((double)dot_f32(a32_frac, b32_frac, n, -0.5f) - exact_dot32) > 1e-4) return 23;
    if (fabs((double)norm2_f32(a32_frac, n) - exact_n2) > 1e-4) return 24;
    if (fabs(sum_f64(a64_frac, n, 0.25) - exact_s64) > 1e-11) return 25;
    if (fabs(dot_f64(a64_frac, b64_frac, n, -0.5) - exact_dot64) > 1e-11) return 26;
    if (fabs(dot_sub_f64(a64_frac, b64_frac, n, 2.0) - exact_dsub64) > 1e-11) return 27;
  }

  puts("ok");
  return 0;
}
"#;

    let out = common::run_opt("algebraic_fp_o3", &ir, driver, OptLevel::O3);
    assert_eq!(out.trim(), "ok", "O3 failed:\n{out}");
    let out2 = common::run_opt("algebraic_fp_o2", &ir, driver, OptLevel::O2);
    assert_eq!(out2.trim(), "ok", "O2 failed:\n{out2}");

    // Also verify end-to-end O3 x86-64 AVX2+FMA codegen emits >= 4 YMM FMA3
    // instructions (`vfmadd231ps` / `vfmadd231pd`) for the dot products.
    let opts = forge::CompileOptions {
        triple: "x86_64-unknown-linux-gnu".into(),
        opt_level: OptLevel::O3,
        verify: true,
        threads: 1,
        ..Default::default()
    };
    let dot_ir = r#"
func @dot_f32_avx2(i64, i64, i64) -> f32 export target_features "avx2,fma" {
block0(pa: i64, pb: i64, n: i64):
  z = iconst.i64 0
  init = fconst.f32 0x0
  jump block1(z, init)
block1(i: i64, acc: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.f32 notrap xa
  y = load.f32 notrap xb
  prod = fmul_fast x, y
  acc2 = fadd_fast acc, prod
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}
"#;
    let obj = common::compile_ir_with(dot_ir, &opts);
    let file = object::File::parse(&*obj).unwrap();
    let text = file
        .sections()
        .find(|s| s.kind() == object::SectionKind::Text && s.size() != 0)
        .unwrap()
        .data()
        .unwrap();
    // 3-byte VEX.256.66.0F38.W0 B8 = vfmadd231ps ymm, ymm, ymm
    let fma_ps = text
        .windows(4)
        .filter(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && (w[2] & 0x87) == 0x05 && w[3] == 0xB8)
        .count();
    assert!(
        fma_ps >= 4,
        "expected >= 4 YMM vfmadd231ps in O3 dot_f32_avx2, got {fma_ps}"
    );
}
