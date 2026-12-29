//! Differential tests comparing `forge-interp` (before and after `forge-opt`
//! O2) against native x86-64 execution for SIMD shifts, rotates, and `i64x2`
//! multiply.

use forge::ir::parse::parse_module;
use forge::ir::verify::verify_module;
use forge_opt::{OptLevel, optimize_module};
use forge_interp::{Interpreter, Val};

fn interp_run_bytes(ir: &str, a: &[u8], b: Option<&[u8]>, cnt: Option<i64>, out_len: usize) -> Vec<u8> {
    let mut m = parse_module(ir).unwrap_or_else(|e| panic!("parse: {e}\n{ir}"));
    verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{ir}"));

    let run = |module: &forge::ir::Module| -> Vec<u8> {
        let mut it = Interpreter::new(module);
        let pa = it.mem.malloc(a.len() as u64).unwrap();
        it.mem.slice_mut(pa, a.len() as u64).unwrap().copy_from_slice(a);
        let pb = b.map(|bytes| {
            let p = it.mem.malloc(bytes.len() as u64).unwrap();
            it.mem.slice_mut(p, bytes.len() as u64).unwrap().copy_from_slice(bytes);
            p
        });
        let pd = it.mem.malloc(out_len as u64).unwrap();
        let mut args = vec![Val::ptr(pa)];
        if let Some(p) = pb {
            args.push(Val::ptr(p));
        }
        if let Some(c) = cnt {
            args.push(Val::i64(c));
        }
        args.push(Val::ptr(pd));
        let fid = module.decls.func_by_name("f").unwrap();
        it.call(fid, &args).unwrap();
        it.mem.slice(pd, out_len as u64).unwrap().to_vec()
    };

    let before = run(&m);
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("verify after O2: {e}\n{ir}"));
    let after = run(&m);
    assert_eq!(before, after, "O2 changed interpreter output:\n{ir}");
    before
}

#[test]
fn opt_and_interp_agree_on_vrotl_vrotr_and_v512_shifts() {
    // 512-bit i8x64 shifts and i32x16 / i64x8 / i16x32 / i8x64 rotates:
    // verified by forge-ir, evaluated by forge-interp, and preserved across O2.
    let a: [u8; 64] = std::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(0x83));
    let b: [u8; 64] = std::array::from_fn(|i| (i as u8).wrapping_mul(7));

    for op in ["vishl", "vushr", "vsshr", "vrotl", "vrotr"] {
        for (shape, lane, k) in [("i8x64", "i8", 0), ("i8x64", "i8", 3), ("i8x64", "i8", 7), ("i16x32", "i16", 9), ("i32x16", "i32", 13), ("i64x8", "i64", 41)] {
            let ir = format!(
                "func @f(ptr, ptr) export target_features \"avx512f,avx512bw\" {{\n\
                 block0(pa: ptr, pd: ptr):\n  a = load.v512 pa\n  k = iconst.{lane} {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s\n  store r, pd\n  return\n}}\n"
            );
            let out = interp_run_bytes(&ir, &a, None, None, 64);
            assert_eq!(out.len(), 64);
            if k == 0 {
                assert_eq!(out.as_slice(), &a, "{op}.{shape} by 0 should be identity");
            }
        }
        let ir_var = format!(
            "func @f(ptr, ptr, ptr) export target_features \"avx512f,avx512bw\" {{\n\
             block0(pa: ptr, pb: ptr, pd: ptr):\n  a = load.v512 pa\n  b = load.v512 pb\n  r = {op}.i32x16 a, b\n  store r, pd\n  return\n}}\n"
        );
        let _ = interp_run_bytes(&ir_var, &a, Some(&b), None, 64);
    }

    // Constant-folding check in instcombine: vrotl/vrotr of constants folds to a single vconst.
    let ir_fold = r#"
func @f() -> v128 export {
block0:
  a = vconst 0x0123456789abcdef, 0xfedcba9876543210
  k = iconst.i32 7
  s = splat.i32x4 k
  r = vrotl.i32x4 a, s
  return r
}
"#;
    let mut m = parse_module(ir_fold).unwrap();
    verify_module(&m).unwrap();
    let fid = m.decls.func_by_name("f").unwrap();
    let before = Interpreter::new(&m).call(fid, &[]).unwrap();
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap();
    let after = Interpreter::new(&m).call(fid, &[]).unwrap();
    assert_eq!(before, after);
    let body = m.bodies[fid.index()].as_ref().unwrap();
    assert!(
        !body.layout_insts().any(|(_, i)| matches!(body.inst(i), forge::ir::InstData::VBinary { .. })),
        "vrotl of constants should fold away in O2"
    );
}

#[cfg(all(target_arch = "x86_64", unix))]
mod native_diff {
    use super::*;
    use forge::codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
    use std::ffi::c_void;

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    }

    fn image(cf: &CompiledFunction) -> Vec<u8> {
        let mut out = cf.code.clone();
        for c in &cf.constants {
            out.resize(out.len().next_multiple_of(c.align as usize), 0xCC);
            let base = out.len();
            out.extend_from_slice(&c.bytes);
            for &at in &c.refs {
                let at = at as usize;
                out[at..at + 4].copy_from_slice(&((base - (at + 4)) as i32).to_le_bytes());
            }
        }
        out
    }

    fn compile_x64(ir: &str, opt: OptLevel) -> *const u8 {
        let mut m = parse_module(ir).unwrap();
        verify_module(&m).unwrap();
        if opt != OptLevel::O0 {
            optimize_module(&mut m, opt);
            verify_module(&m).unwrap();
        }
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = forge_x86_64::X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
        let img = image(&cf);
        let map_anon = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
        let at = unsafe { mmap(std::ptr::null_mut(), img.len().max(4096), 3, 2 | map_anon, -1, 0) };
        assert!(at.addr() != usize::MAX);
        unsafe {
            std::ptr::copy_nonoverlapping(img.as_ptr(), at.cast::<u8>(), img.len());
            assert_eq!(mprotect(at, img.len().max(4096), 5), 0);
        }
        at.cast()
    }

    #[test]
    fn native_x64_matches_forge_interp_across_shifts_rotates_and_imul() {
        let has_avx2 = is_x86_feature_detected!("avx2");
        let a: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(53).wrapping_add(0x80));
        let b: [u8; 32] = [
            0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 255, 128, 3, 5,
            19, 0, 1, 63, 64, 255, 12, 24, 7, 31, 32, 0, 15, 16, 17, 254,
        ];

        // Unary (constant shift/rotate) cases.
        let mut unary_cases: Vec<(String, usize)> = vec![
            (
                "func @f(ptr, ptr) export {\nblock0(pa: ptr, pd: ptr):\n  a = load.v128 pa\n  k = iconst.i8 3\n  s = splat.i8x16 k\n  r = vsshr.i8x16 a, s\n  store r, pd\n  return\n}\n".into(),
                16,
            ),
            (
                "func @f(ptr, ptr) export {\nblock0(pa: ptr, pd: ptr):\n  a = load.v128 pa\n  k = iconst.i8 7\n  s = splat.i8x16 k\n  r = vsshr.i8x16 a, s\n  store r, pd\n  return\n}\n".into(),
                16,
            ),
            (
                "func @f(ptr, ptr) export {\nblock0(pa: ptr, pd: ptr):\n  a = load.v128 pa\n  k = iconst.i64 19\n  s = splat.i64x2 k\n  r = vsshr.i64x2 a, s\n  store r, pd\n  return\n}\n".into(),
                16,
            ),
            (
                "func @f(ptr, ptr) export {\nblock0(pa: ptr, pd: ptr):\n  a = load.v128 pa\n  k = iconst.i64 63\n  s = splat.i64x2 k\n  r = vsshr.i64x2 a, s\n  store r, pd\n  return\n}\n".into(),
                16,
            ),
            (
                "func @f(ptr, ptr) export {\nblock0(pa: ptr, pd: ptr):\n  a = load.v128 pa\n  k = iconst.i32 13\n  s = splat.i32x4 k\n  r = vrotl.i32x4 a, s\n  store r, pd\n  return\n}\n".into(),
                16,
            ),
            (
                "func @f(ptr, ptr) export {\nblock0(pa: ptr, pd: ptr):\n  a = load.v128 pa\n  k = iconst.i8 5\n  s = splat.i8x16 k\n  r = vrotr.i8x16 a, s\n  store r, pd\n  return\n}\n".into(),
                16,
            ),
        ];
        if has_avx2 {
            unary_cases.extend([
                (
                    "func @f(ptr, ptr) export target_features \"avx2\" {\nblock0(pa: ptr, pd: ptr):\n  a = load.v256 pa\n  k = iconst.i8 5\n  s = splat.i8x32 k\n  r = vsshr.i8x32 a, s\n  store r, pd\n  return\n}\n".into(),
                    32,
                ),
                (
                    "func @f(ptr, ptr) export target_features \"avx2\" {\nblock0(pa: ptr, pd: ptr):\n  a = load.v256 pa\n  k = iconst.i64 37\n  s = splat.i64x4 k\n  r = vsshr.i64x4 a, s\n  store r, pd\n  return\n}\n".into(),
                    32,
                ),
                (
                    "func @f(ptr, ptr) export target_features \"avx2\" {\nblock0(pa: ptr, pd: ptr):\n  a = load.v256 pa\n  k = iconst.i64 29\n  s = splat.i64x4 k\n  r = vrotr.i64x4 a, s\n  store r, pd\n  return\n}\n".into(),
                    32,
                ),
            ]);
        }
        for (ir, n) in &unary_cases {
            let want = interp_run_bytes(ir, &a[..*n], None, None, *n);
            for opt in [OptLevel::O0, OptLevel::O2] {
                let f: unsafe extern "C" fn(*const u8, *mut u8) = unsafe { std::mem::transmute(compile_x64(ir, opt)) };
                let mut got = vec![0u8; *n];
                unsafe { f(a.as_ptr(), got.as_mut_ptr()) };
                assert_eq!(got, want, "{opt:?}:\n{ir}");
            }
        }

        // Binary cases (baseline i64x2 imul, AVX2 i64x4 variable sshr & rotates).
        let mut binary_cases: Vec<(String, usize)> = vec![
            (
                "func @f(ptr, ptr, ptr) export {\nblock0(pa: ptr, pb: ptr, pd: ptr):\n  a = load.v128 pa\n  b = load.v128 pb\n  r = vimul.i64x2 a, b\n  store r, pd\n  return\n}\n".into(),
                16,
            ),
        ];
        if has_avx2 {
            binary_cases.extend([
                (
                    "func @f(ptr, ptr, ptr) export target_features \"avx2\" {\nblock0(pa: ptr, pb: ptr, pd: ptr):\n  a = load.v256 pa\n  b = load.v256 pb\n  r = vsshr.i64x4 a, b\n  store r, pd\n  return\n}\n".into(),
                    32,
                ),
                (
                    "func @f(ptr, ptr, ptr) export target_features \"avx2\" {\nblock0(pa: ptr, pb: ptr, pd: ptr):\n  a = load.v256 pa\n  b = load.v256 pb\n  r = vrotl.i32x8 a, b\n  store r, pd\n  return\n}\n".into(),
                    32,
                ),
                (
                    "func @f(ptr, ptr, ptr) export target_features \"avx2\" {\nblock0(pa: ptr, pb: ptr, pd: ptr):\n  a = load.v256 pa\n  b = load.v256 pb\n  r = vrotr.i64x4 a, b\n  store r, pd\n  return\n}\n".into(),
                    32,
                ),
            ]);
        }
        for (ir, n) in &binary_cases {
            let want = interp_run_bytes(ir, &a[..*n], Some(&b[..*n]), None, *n);
            for opt in [OptLevel::O0, OptLevel::O2] {
                let f: unsafe extern "C" fn(*const u8, *const u8, *mut u8) =
                    unsafe { std::mem::transmute(compile_x64(ir, opt)) };
                let mut got = vec![0u8; *n];
                unsafe { f(a.as_ptr(), b.as_ptr(), got.as_mut_ptr()) };
                assert_eq!(got, want, "{opt:?}:\n{ir}");
            }
        }

        // Uniform runtime splat cases (i16x16, i64x2, i8x32).
        if has_avx2 {
            for op in ["vishl", "vushr", "vsshr", "vrotl", "vrotr"] {
                let ir = format!(
                    "func @f(ptr, i64, ptr) export target_features \"avx2\" {{\n\
                     block0(pa: ptr, c64: i64, pd: ptr):\n  a = load.v256 pa\n  c = trunc.i16 c64\n  s = splat.i16x16 c\n  r = {op}.i16x16 a, s\n  store r, pd\n  return\n}}\n"
                );
                for opt in [OptLevel::O0, OptLevel::O2] {
                    let f: unsafe extern "C" fn(*const u8, i64, *mut u8) =
                        unsafe { std::mem::transmute(compile_x64(&ir, opt)) };
                    for c in [0i64, 1, 15, 16, 17, -1] {
                        let want = interp_run_bytes(&ir, &a, None, Some(c), 32);
                        let mut got = vec![0u8; 32];
                        unsafe { f(a.as_ptr(), c, got.as_mut_ptr()) };
                        assert_eq!(got, want, "{op}.i16x16 {opt:?} c={c}");
                    }
                }
            }
        }
    }
}
