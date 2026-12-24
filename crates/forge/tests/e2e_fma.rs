//! Native hardware execution tests for first-class IR `fma` and `vfma`,
//! verifying single-rounded FMA accuracy on scalar ops, explicit 128/256-bit
//! vector ops, fused negation variants, signed zeros, infinities, strict f64
//! dot packing, AVX1-only (`+fma`, no `+avx2`) v256 compilation, and O3
//! auto-vectorized AXPY / Horner / 3-array FMA loops.

mod common;

#[test]
fn avx1_fma_only_v256_loop_optimizes_and_compiles_through_x86_64() {
    use forge::ir::{InstData, VecShape};

    let ir = r#"
func @fma3_f32_avx1(i64, i64, i64, i64, i64) export target_features "fma" {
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
}

func @horner_f64_avx1(i64, i64, i64, f64, f64, f64, f64) export target_features "fma" {
  noalias_args 0 1
block0(x: i64, out: i64, n: i64, c3: f64, c2: f64, c1: f64, c0: f64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  px = iadd x, off
  po = iadd out, off
  vx = load.f64 notrap px
  t1 = fma vx, c3, c2
  t2 = fma vx, t1, c1
  t3 = fma vx, t2, c0
  store notrap t3, po
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}

func @strict_dot_f64_avx1(i64, i64, i64) -> f64 export target_features "fma" {
block0(a: i64, b: i64, n: i64):
  z = iconst.i64 0
  fz = fconst.f64 0x0
  jump block1(z, fz, fz, fz, fz)
block1(i: i64, p0: f64, p1: f64, p2: f64, p3: f64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  s = iconst.i64 5
  off = ishl i, s
  pa = iadd a, off
  pb = iadd b, off
  a0 = load.f64 notrap pa
  a1 = load.f64 notrap pa+8
  a2 = load.f64 notrap pa+16
  a3 = load.f64 notrap pa+24
  b0 = load.f64 notrap pb
  b1 = load.f64 notrap pb+8
  b2 = load.f64 notrap pb+16
  b3 = load.f64 notrap pb+24
  r0 = fma a0, b0, p0
  r1 = fma a1, b1, p1
  r2 = fma a2, b2, p2
  r3 = fma a3, b3, p3
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, r0, r1, r2, r3)
block3:
  s01 = fadd p0, p1
  s23 = fadd p2, p3
  sum = fadd s01, s23
  return sum
}
"#;

    let mut m = forge::ir::parse::parse_module(ir).unwrap();
    forge::ir::verify::verify_module(&m).unwrap();
    forge_opt::optimize_module_hooked_for_target(
        &mut m,
        forge::OptLevel::O3,
        None,
        "x86_64-unknown-linux-gnu",
        forge::InlinePolicy::Default,
    );
    forge::ir::verify::verify_module(&m).unwrap();

    for (name, want) in [
        ("fma3_f32_avx1", VecShape::F32x8),
        ("horner_f64_avx1", VecShape::F64x4),
        ("strict_dot_f64_avx1", VecShape::F64x4),
    ] {
        let fid = m.decls.func_by_name(name).unwrap();
        let f = m.body(fid).unwrap();
        assert!(
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VFma { shape, .. } if shape == want)),
            "{name} should emit vfma.{want} under AVX1+FMA (no AVX2):\n{f}"
        );
    }

    // Compile the already-optimized AVX1-only (`+fma`, no `+avx2`) module
    // through the x86-64 backend and verify it lowers and encodes cleanly.
    let opts = forge::CompileOptions {
        triple: "x86_64-unknown-linux-gnu".into(),
        opt_level: forge::OptLevel::O3,
        verify: true,
        ..Default::default()
    };
    let obj = forge::compile_module(forge::ir::parse::parse_module(ir).unwrap(), &opts)
        .expect("AVX1+FMA (without AVX2) v256 FMA loops must compile cleanly on x86-64");
    assert!(!obj.is_empty());
}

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
    let avx1_feat = if common::aarch64() { "" } else { " target_features \"fma\"" };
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
func @vfmsub_f32x8_mem(i64, i64, i64, i64) export target_features "fma" {
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v256 notrap pa
  b = load.v256 notrap pb
  c = load.v256 notrap pc
  nc = vfneg.f32x8 c
  r = vfma.f32x8 a, b, nc
  store notrap r, po
  return
}
func @vfnmadd_f32x8_mem(i64, i64, i64, i64) export target_features "fma" {
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v256 notrap pa
  b = load.v256 notrap pb
  c = load.v256 notrap pc
  na = vfneg.f32x8 a
  r = vfma.f32x8 na, b, c
  store notrap r, po
  return
}
func @vfnmsub_f64x4_mem(i64, i64, i64, i64) export target_features "fma" {
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v256 notrap pa
  b = load.v256 notrap pb
  c = load.v256 notrap pc
  na = vfneg.f64x4 a
  nc = vfneg.f64x4 c
  r = vfma.f64x4 na, b, nc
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
func @scalar_fmsub_f32(f32, f32, f32) -> f32 export{feat} {{
block0(a: f32, b: f32, c: f32):
  nc = fneg.f32 c
  r = fma a, b, nc
  return r
}}
func @scalar_fnmadd_f32(f32, f32, f32) -> f32 export{feat} {{
block0(a: f32, b: f32, c: f32):
  na = fneg.f32 a
  r = fma na, b, c
  return r
}}
func @scalar_fnmsub_f32(f32, f32, f32) -> f32 export{feat} {{
block0(a: f32, b: f32, c: f32):
  na = fneg.f32 a
  nc = fneg.f32 c
  r = fma na, b, nc
  return r
}}
func @scalar_fmsub_f64(f64, f64, f64) -> f64 export{feat} {{
block0(a: f64, b: f64, c: f64):
  nc = fneg.f64 c
  r = fma a, b, nc
  return r
}}
func @scalar_fnmadd_f64(f64, f64, f64) -> f64 export{feat} {{
block0(a: f64, b: f64, c: f64):
  na = fneg.f64 a
  r = fma na, b, c
  return r
}}
func @scalar_fnmsub_f64(f64, f64, f64) -> f64 export{feat} {{
block0(a: f64, b: f64, c: f64):
  na = fneg.f64 a
  nc = fneg.f64 c
  r = fma na, b, nc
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
func @vfmsub_f32x4_mem(i64, i64, i64, i64) export{feat} {{
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v128 notrap pa
  b = load.v128 notrap pb
  c = load.v128 notrap pc
  nc = vfneg.f32x4 c
  r = vfma.f32x4 a, b, nc
  store notrap r, po
  return
}}
func @vfnmadd_f32x4_mem(i64, i64, i64, i64) export{feat} {{
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v128 notrap pa
  b = load.v128 notrap pb
  c = load.v128 notrap pc
  na = vfneg.f32x4 a
  r = vfma.f32x4 na, b, c
  store notrap r, po
  return
}}
func @vfnmsub_f64x2_mem(i64, i64, i64, i64) export{feat} {{
block0(pa: i64, pb: i64, pc: i64, po: i64):
  a = load.v128 notrap pa
  b = load.v128 notrap pb
  c = load.v128 notrap pc
  na = vfneg.f64x2 a
  nc = vfneg.f64x2 c
  r = vfma.f64x2 na, b, nc
  store notrap r, po
  return
}}
{wide_fn}
func @fma_loop_f32(i64, i64, i64, i64, i64) export{avx1_feat} {{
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
func @strict_dot_f64_fma(i64, i64, i64) -> f64 export{feat} {{
block0(a: i64, b: i64, n: i64):
  z = iconst.i64 0
  fz = fconst.f64 0x0
  jump block1(z, fz, fz, fz, fz)
block1(i: i64, p0: f64, p1: f64, p2: f64, p3: f64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  s = iconst.i64 5
  off = ishl i, s
  pa = iadd a, off
  pb = iadd b, off
  a0 = load.f64 notrap pa
  a1 = load.f64 notrap pa+8
  a2 = load.f64 notrap pa+16
  a3 = load.f64 notrap pa+24
  b0 = load.f64 notrap pb
  b1 = load.f64 notrap pb+8
  b2 = load.f64 notrap pb+16
  b3 = load.f64 notrap pb+24
  r0 = fma a0, b0, p0
  r1 = fma a1, b1, p1
  r2 = fma a2, b2, p2
  r3 = fma a3, b3, p3
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, r0, r1, r2, r3)
block3:
  s01 = fadd p0, p1
  s23 = fadd p2, p3
  sum = fadd s01, s23
  return sum
}}
"#
    );

    let wide_c = if common::aarch64() {
        ""
    } else {
        r#"
  extern void vfma_f32x8_mem(const float *, const float *, const float *, float *);
  extern void vfma_f64x4_mem(const double *, const double *, const double *, double *);
  extern void vfmsub_f32x8_mem(const float *, const float *, const float *, float *);
  extern void vfnmadd_f32x8_mem(const float *, const float *, const float *, float *);
  extern void vfnmsub_f64x4_mem(const double *, const double *, const double *, double *);
  vfma_f32x8_mem(a32, b32, c32, o32);
  for (int i = 0; i < 8; i++) check_f32("vfma_f32x8", i, o32[i], want32);
  vfma_f64x4_mem(a64, b64, c64, o64);
  for (int i = 0; i < 4; i++) check_f64("vfma_f64x4", i, o64[i], want64);

  vfmsub_f32x8_mem(na32, nb32, nc32, o32);
  for (int i = 0; i < 8; i++) check_f32("vfmsub_f32x8", i, o32[i], fmaf(na32[i], nb32[i], -nc32[i]));
  vfnmadd_f32x8_mem(na32, nb32, nc32, o32);
  for (int i = 0; i < 8; i++) check_f32("vfnmadd_f32x8", i, o32[i], fmaf(-na32[i], nb32[i], nc32[i]));
  vfnmsub_f64x4_mem(na64, nb64, nc64, o64);
  for (int i = 0; i < 4; i++) check_f64("vfnmsub_f64x4", i, o64[i], fma(-na64[i], nb64[i], -nc64[i]));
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
extern float scalar_fmsub_f32(float, float, float);
extern float scalar_fnmadd_f32(float, float, float);
extern float scalar_fnmsub_f32(float, float, float);
extern double scalar_fmsub_f64(double, double, double);
extern double scalar_fnmadd_f64(double, double, double);
extern double scalar_fnmsub_f64(double, double, double);
extern void vfma_f32x4_mem(const float *, const float *, const float *, float *);
extern void vfma_f64x2_mem(const double *, const double *, const double *, double *);
extern void vfmsub_f32x4_mem(const float *, const float *, const float *, float *);
extern void vfnmadd_f32x4_mem(const float *, const float *, const float *, float *);
extern void vfnmsub_f64x2_mem(const double *, const double *, const double *, double *);
extern void fma_loop_f32(const float *, const float *, const float *, float *, uint64_t);
extern void fma_loop_f64(const double *, const double *, const double *, double *, uint64_t);
extern void horner_f32(const float *, float *, uint64_t, float, float, float, float);
extern double strict_dot_f64_fma(const double *, const double *, uint64_t);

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
  check_f32("scalar_fmsub_f32", 0, scalar_fmsub_f32(x32, y32, 1.0f), want32);
  check_f32("scalar_fnmadd_f32", 0, scalar_fnmadd_f32(x32, y32, 1.0f), -want32);
  check_f32("scalar_fnmsub_f32", 0, scalar_fnmsub_f32(x32, y32, -1.0f), -want32);

  double eps64 = ldexp(1.0, -30);
  double x64 = 1.0 + eps64, y64 = 1.0 - eps64, z64 = -1.0;
  double want64 = -ldexp(1.0, -60);
  check_f64("scalar_f64", 0, scalar_fma_f64(x64, y64, z64), want64);
  check_f64("scalar_fmsub_f64", 0, scalar_fmsub_f64(x64, y64, 1.0), want64);
  check_f64("scalar_fnmadd_f64", 0, scalar_fnmadd_f64(x64, y64, 1.0), -want64);
  check_f64("scalar_fnmsub_f64", 0, scalar_fnmsub_f64(x64, y64, -1.0), -want64);

  // Signed zeros and infinities across scalar FMA and fused negations.
  float sz32[] = {{ 0.0f, -0.0f, 1.0f, -1.0f, INFINITY, -INFINITY }};
  int nsz32 = (int)(sizeof(sz32) / sizeof(sz32[0]));
  for (int i = 0; i < nsz32; i++) {{
    for (int j = 0; j < nsz32; j++) {{
      for (int k = 0; k < nsz32; k++) {{
        float a = sz32[i], b = sz32[j], c = sz32[k];
        float r0 = fmaf(a, b, c);
        if (!isnan(r0)) check_f32("sz_fma32", i*36+j*6+k, scalar_fma_f32(a, b, c), r0);
        float r1 = fmaf(a, b, -c);
        if (!isnan(r1)) check_f32("sz_fmsub32", i*36+j*6+k, scalar_fmsub_f32(a, b, c), r1);
        float r2 = fmaf(-a, b, c);
        if (!isnan(r2)) check_f32("sz_fnmadd32", i*36+j*6+k, scalar_fnmadd_f32(a, b, c), r2);
        float r3 = fmaf(-a, b, -c);
        if (!isnan(r3)) check_f32("sz_fnmsub32", i*36+j*6+k, scalar_fnmsub_f32(a, b, c), r3);
      }}
    }}
  }}

  double sz64[] = {{ 0.0, -0.0, 1.0, -1.0, (double)INFINITY, -(double)INFINITY }};
  int nsz64 = (int)(sizeof(sz64) / sizeof(sz64[0]));
  for (int i = 0; i < nsz64; i++) {{
    for (int j = 0; j < nsz64; j++) {{
      for (int k = 0; k < nsz64; k++) {{
        double a = sz64[i], b = sz64[j], c = sz64[k];
        double r0 = fma(a, b, c);
        if (!isnan(r0)) check_f64("sz_fma64", i*36+j*6+k, scalar_fma_f64(a, b, c), r0);
        double r1 = fma(a, b, -c);
        if (!isnan(r1)) check_f64("sz_fmsub64", i*36+j*6+k, scalar_fmsub_f64(a, b, c), r1);
        double r2 = fma(-a, b, c);
        if (!isnan(r2)) check_f64("sz_fnmadd64", i*36+j*6+k, scalar_fnmadd_f64(a, b, c), r2);
        double r3 = fma(-a, b, -c);
        if (!isnan(r3)) check_f64("sz_fnmsub64", i*36+j*6+k, scalar_fnmsub_f64(a, b, c), r3);
      }}
    }}
  }}

  float a32[41], b32[41], c32[41], o32[41];
  double a64[41], b64[41], c64[41], o64[41];
  for (int i = 0; i < 41; i++) {{
    a32[i] = x32; b32[i] = y32; c32[i] = z32; o32[i] = 0.0f;
    a64[i] = x64; b64[i] = y64; c64[i] = z64; o64[i] = 0.0;
  }}

  // Vector fused negation + signed zeros + infinities inputs.
  float na32[8] = {{ x32, -0.0f,  0.0f,  1.0f, INFINITY, -INFINITY, -0.0f,  2.5f }};
  float nb32[8] = {{ y32,  1.0f,  1.0f, -0.0f, 2.0f,      2.0f,     -1.0f, -3.5f }};
  float nc32[8] = {{ 1.0f, 0.0f, -0.0f,  0.0f, 1.0f,     -1.0f,      0.0f,  1.25f }};
  double na64[4] = {{ x64, -0.0,  0.0, (double)INFINITY }};
  double nb64[4] = {{ y64,  1.0,  1.0, 2.0 }};
  double nc64[4] = {{ -1.0, 0.0, -0.0, (double)INFINITY }};

  vfma_f32x4_mem(a32, b32, c32, o32);
  for (int i = 0; i < 4; i++) check_f32("vfma_f32x4", i, o32[i], want32);
  vfma_f64x2_mem(a64, b64, c64, o64);
  for (int i = 0; i < 2; i++) check_f64("vfma_f64x2", i, o64[i], want64);

  vfmsub_f32x4_mem(na32, nb32, nc32, o32);
  for (int i = 0; i < 4; i++) check_f32("vfmsub_f32x4", i, o32[i], fmaf(na32[i], nb32[i], -nc32[i]));
  vfnmadd_f32x4_mem(na32, nb32, nc32, o32);
  for (int i = 0; i < 4; i++) check_f32("vfnmadd_f32x4", i, o32[i], fmaf(-na32[i], nb32[i], nc32[i]));
  vfnmsub_f64x2_mem(na64, nb64, nc64, o64);
  for (int i = 0; i < 2; i++) check_f64("vfnmsub_f64x2", i, o64[i], fma(-na64[i], nb64[i], -nc64[i]));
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

  // 4-way strict f64 FMA dot packing differential check (exact lane-by-lane order).
  double da[40], db[40];
  for (int i = 0; i < 40; i++) {{
    da[i] = (i % 2 == 0) ? (1.0 + ldexp(1.0, -30) * (double)(i + 1)) : -(1.0 + ldexp(1.0, -29) * (double)(i + 1));
    db[i] = (i % 3 == 0) ? (1.0 - ldexp(1.0, -30) * (double)(i + 1)) : (0.5 + ldexp(1.0, -28) * (double)(i + 3));
  }}
  uint64_t dlens[] = {{0, 1, 2, 5, 10}};
  for (size_t k = 0; k < sizeof(dlens)/sizeof(dlens[0]); k++) {{
    uint64_t ng = dlens[k];
    double p0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
    for (uint64_t g = 0; g < ng; g++) {{
      p0 = fma(da[4*g + 0], db[4*g + 0], p0);
      p1 = fma(da[4*g + 1], db[4*g + 1], p1);
      p2 = fma(da[4*g + 2], db[4*g + 2], p2);
      p3 = fma(da[4*g + 3], db[4*g + 3], p3);
    }}
    double want_dot = (p0 + p1) + (p2 + p3);
    double got_dot = strict_dot_f64_fma(da, db, ng);
    check_f64("strict_dot_f64", (int)ng, got_dot, want_dot);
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
