//! Native hardware execution tests for first-class IR `fma` and `vfma`,
//! verifying single-rounded FMA accuracy on scalar ops, explicit 128/256-bit
//! vector ops, and O3 auto-vectorized AXPY / Horner / 3-array FMA loops.

mod common;

#[test]
fn fma_and_vectorized_fma_loops_execute_with_single_rounding() {
    require_cc!();
    if !common::native() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("fma") || !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
    }

    let feat = if common::aarch64() { "" } else { " target_features \"avx2,fma\"" };
    let wide_fn = if common::aarch64() {
        String::new()
    } else {
        r#"
func @vfma_f32x8_mem(i64, i64, i64, i64) export target_features "avx2,fma" {
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v256 notrap pa
  b = load.v256 notrap pb
  c = load.v256 notrap pc
  r = vfma.f32x8 a, b, c
  store notrap r, po
  return
}
func @vfma_f64x4_mem(i64, i64, i64, i64) export target_features "avx2,fma" {
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v256 notrap pa
  b = load.v256 notrap pb
  c = load.v256 notrap pc
  r = vfma.f64x4 a, b, c
  store notrap r, po
  return
}
"#
        .to_string()
    };

    let ir = format!(
        r#"
func @scalar_fma_f32(f32, f32, f32) -> f32 export{feat} {{
block0(a: f32, b: f32, c: f32):
  r = fma a, b, c
  return r
}}
func @scalar_fma_f64(f64, f64, f64) -> f64 export{feat} {{
block0(a: f64, b: f64, c: f64):
  r = fma a, b, c
  return r
}}
func @vfma_f32x4_mem(i64, i64, i64, i64) export{feat} {{
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v128 notrap pa
  b = load.v128 notrap pb
  c = load.v128 notrap pc
  r = vfma.f32x4 a, b, c
  store notrap r, po
  return
}}
func @vfma_f64x2_mem(i64, i64, i64, i64) export{feat} {{
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v128 notrap pa
  b = load.v128 notrap pb
  c = load.v128 notrap pc
  r = vfma.f64x2 a, b, c
  store notrap r, po
  return
}}
{wide_fn}
func @fma_loop_f32(i64, i64, i64, i64, i64) export{feat} {{
  noalias_args 0 1 2 3
block0(a: i64, b: i64, c: i64, out: i64, n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  sh = iconst.i64 2
  off = ishl i, sh
  pa = iadd a, off
  pb = iadd b, off
  pc = iadd c, off
  po = iadd out, off
  va = load.f32 notrap pa
  vb = load.f32 notrap pb
  vc = load.f32 notrap pc
  vr = fma va, vb, vc
  store notrap vr, po
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
func @fma_loop_f64(i64, i64, i64, i64, i64) export{feat} {{
  noalias_args 0 1 2 3
block0(a: i64, b: i64, c: i64, out: i64, n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  pa = iadd a, off
  pb = iadd b, off
  pc = iadd c, off
  po = iadd out, off
  va = load.f64 notrap pa
  vb = load.f64 notrap pb
  vc = load.f64 notrap pc
  vr = fma va, vb, vc
  store notrap vr, po
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
func @horner_f32(i64, i64, i64, f32, f32, f32, f32) export{feat} {{
  noalias_args 0 1
block0(x: i64, out: i64, n: i64, c3: f32, c2: f32, c1: f32, c0: f32):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  sh = iconst.i64 2
  off = ishl i, sh
  px = iadd x, off
  po = iadd out, off
  vx = load.f32 notrap px
  t1 = fma vx, c3, c2
  t2 = fma vx, t1, c1
  t3 = fma vx, t2, c0
  store notrap t3, po
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
"#
    );

    let wide_c = if common::aarch64() {
        ""
    } else {
        r#"
  extern void vfma_f32x8_mem(const float *, const float *, const float *, float *);
  extern void vfma_f64x4_mem(const double *, const double *, const double *, double *);
  vfma_f32x8_mem(a32, b32, c32, o32);
  for (int i = 0; i < 8; i++) check_f32("vfma_f32x8", i, o32[i], want32);
  vfma_f64x4_mem(a64, b64, c64, o64);
  for (int i = 0; i < 4; i++) check_f64("vfma_f64x4", i, o64[i], want64);
"#
    };

    let c_src = format!(
        r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern float scalar_fma_f32(float, float, float);
extern double scalar_fma_f64(double, double, double);
extern void vfma_f32x4_mem(const float *, const float *, const float *, float *);
extern void vfma_f64x2_mem(const double *, const double *, const double *, double *);
extern void fma_loop_f32(const float *, const float *, const float *, float *, uint64_t);
extern void fma_loop_f64(const double *, const double *, const double *, double *, uint64_t);
extern void horner_f32(const float *, float *, uint64_t, float, float, float, float);

static int fails = 0;
static uint32_t f32_bits(float x) {{ uint32_t u; memcpy(&u, &x, 4); return u; }}
static uint64_t f64_bits(double x) {{ uint64_t u; memcpy(&u, &x, 8); return u; }}
static void check_f32(const char *tag, int i, float got, float want) {{
  if (f32_bits(got) != f32_bits(want)) {{
    printf("FAIL %s[%d]: got %08x want %08x\n", tag, i, f32_bits(got), f32_bits(want));
    fails++;
  }}
}}
static void check_f64(const char *tag, int i, double got, double want) {{
  if (f64_bits(got) != f64_bits(want)) {{
    printf("FAIL %s[%d]: got %016llx want %016llx\n", tag, i,
           (unsigned long long)f64_bits(got), (unsigned long long)f64_bits(want));
    fails++;
  }}
}}

int main(void) {{
  float eps32 = ldexpf(1.0f, -20);
  float x32 = 1.0f + eps32, y32 = 1.0f - eps32, z32 = -1.0f;
  float want32 = -ldexpf(1.0f, -40);
  check_f32("scalar_f32", 0, scalar_fma_f32(x32, y32, z32), want32);

  double eps64 = ldexp(1.0, -30);
  double x64 = 1.0 + eps64, y64 = 1.0 - eps64, z64 = -1.0;
  double want64 = -ldexp(1.0, -60);
  check_f64("scalar_f64", 0, scalar_fma_f64(x64, y64, z64), want64);

  float a32[41], b32[41], c32[41], o32[41];
  double a64[41], b64[41], c64[41], o64[41];
  for (int i = 0; i < 41; i++) {{
    a32[i] = x32; b32[i] = y32; c32[i] = z32; o32[i] = 0.0f;
    a64[i] = x64; b64[i] = y64; c64[i] = z64; o64[i] = 0.0;
  }}

  vfma_f32x4_mem(a32, b32, c32, o32);
  for (int i = 0; i < 4; i++) check_f32("vfma_f32x4", i, o32[i], want32);
  vfma_f64x2_mem(a64, b64, c64, o64);
  for (int i = 0; i < 2; i++) check_f64("vfma_f64x2", i, o64[i], want64);
  {wide_c}

  uint64_t lens[] = {{0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33, 41}};
  for (size_t k = 0; k < sizeof(lens)/sizeof(lens[0]); k++) {{
    uint64_t n = lens[k];
    memset(o32, 0, sizeof(o32));
    fma_loop_f32(a32, b32, c32, o32, n);
    for (uint64_t i = 0; i < n; i++) check_f32("loop_f32", (int)i, o32[i], want32);

    memset(o64, 0, sizeof(o64));
    fma_loop_f64(a64, b64, c64, o64, n);
    for (uint64_t i = 0; i < n; i++) check_f64("loop_f64", (int)i, o64[i], want64);

    memset(o32, 0, sizeof(o32));
    horner_f32(a32, o32, n, y32, z32, 0.0f, 0.0f);
    float want_h = fmaf(x32, fmaf(x32, fmaf(x32, y32, z32), 0.0f), 0.0f);
    for (uint64_t i = 0; i < n; i++) check_f32("horner_f32", (int)i, o32[i], want_h);
  }}
  printf("done %d\n", fails);
  return fails != 0;
}}
"#
    );

    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O3, "o3")] {
        let out = common::run_opt(&format!("e2e_fma_{tag}"), &ir, &c_src, opt);
        assert!(out.trim_end().ends_with("done 0"), "e2e_fma ({tag}):\n{out}");
    }
}
