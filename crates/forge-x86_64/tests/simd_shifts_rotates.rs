//! Encoding, disassembly, and native execution tests for x86-64 SIMD shifts,
//! rotates, and baseline 128-bit `i64x2` multiply — verifying zero `lanewise`
//! scratch stack spills and bit-exact results across SSE2, AVX, AVX2, and
//! AVX-512F/VL/BW.

#[cfg(all(target_arch = "x86_64", unix))]
mod common;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_x86_64::X64Isa;

const SYSV: &str = "x86_64-unknown-linux-gnu";

fn compile(ir: &str) -> CompiledFunction {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no defined function");
    let isa = X64Isa::new(Triple::parse(SYSV).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn objdump() -> Option<PathBuf> {
    let runs = |p: &Path| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    if let Some(p) = std::env::var_os("LLVM_OBJDUMP").map(PathBuf::from) {
        return runs(&p).then_some(p);
    }
    let on_path = PathBuf::from("llvm-objdump");
    if runs(&on_path) {
        return Some(on_path);
    }
    let out = Command::new("rustc").arg("--print").arg("sysroot").current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    let sysroot = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    std::fs::read_dir(sysroot.join("lib/rustlib"))
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join("bin").join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX))))
        .find(|p| runs(p))
}

fn disasm(tag: &str, cf: &CompiledFunction) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-simd-sr-{tag}.s"));
    let o = dir.join(format!("x64-simd-sr-{tag}.o"));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in cf.code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang")
        .args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&s);
    if !cc.status.success() {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let od = if let Some(llvm_od) = objdump() {
        Command::new(llvm_od)
            .args(["-d", "--x86-asm-syntax=intel", "--mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq"])
            .arg(&o)
            .output()
            .ok()?
    } else {
        Command::new("objdump").args(["-d", "-M", "intel"]).arg(&o).output().ok()?
    };
    let _ = std::fs::remove_file(&o);
    od.status.success().then(|| String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

fn assert_no_stack_spills(tag: &str, asm: &str) {
    assert!(!asm.contains("<bad>") && !asm.contains("(bad)") && !asm.contains("<unknown>"), "{tag}: bad encoding:\n{asm}");
    assert!(
        !asm.lines().any(|l| l.contains("sub\trsp,") || l.contains("sub rsp,") || l.contains("[rsp") || l.contains("[rbp")),
        "{tag}: unexpected stack spill / lanewise frame:\n{asm}"
    );
}

#[test]
fn disasm_confirms_zero_stack_spills_and_native_instructions() {
    let cases: &[(&str, &str, &[&str])] = &[
        // 512-bit i8x64 shifts under AVX-512BW and foundation-only AVX-512F.
        (
            "zmm-i8x64-ishl-bw",
            "func @f(v512) -> v512 export target_features \"avx512f,avx512bw\" {\nblock0(a: v512):\n  k = iconst.i8 3\n  s = splat.i8x64 k\n  r = vishl.i8x64 a, s\n  return r\n}\n",
            &["vpsllw", "vpandq"],
        ),
        (
            "zmm-i8x64-sshr-bw",
            "func @f(v512) -> v512 export target_features \"avx512f,avx512bw\" {\nblock0(a: v512):\n  k = iconst.i8 3\n  s = splat.i8x64 k\n  r = vsshr.i8x64 a, s\n  return r\n}\n",
            &["vpsrlw", "vpternlogq", "vpsubb"],
        ),
        (
            "zmm-i8x64-sshr7-bw",
            "func @f(v512) -> v512 export target_features \"avx512f,avx512bw\" {\nblock0(a: v512):\n  k = iconst.i8 7\n  s = splat.i8x64 k\n  r = vsshr.i8x64 a, s\n  return r\n}\n",
            &["vpcmpltb", "vpmovm2b"],
        ),
        (
            "zmm-i8x64-sshr-fonly",
            "func @f(v512) -> v512 export target_features \"avx512f\" {\nblock0(a: v512):\n  k = iconst.i8 3\n  s = splat.i8x64 k\n  r = vsshr.i8x64 a, s\n  return r\n}\n",
            &["vextracti64x4", "vpsrlw", "vpsubb", "vinserti64x4"],
        ),
        // i8x16 and i8x32 Sshr.
        (
            "sse-i8x16-sshr",
            "func @f(v128) -> v128 export {\nblock0(a: v128):\n  k = iconst.i8 3\n  s = splat.i8x16 k\n  r = vsshr.i8x16 a, s\n  return r\n}\n",
            &["psrlw", "pand", "pxor", "psubb"],
        ),
        (
            "sse-i8x16-sshr7",
            "func @f(v128) -> v128 export {\nblock0(a: v128):\n  k = iconst.i8 7\n  s = splat.i8x16 k\n  r = vsshr.i8x16 a, s\n  return r\n}\n",
            &["pcmpgtb"],
        ),
        (
            "avx2-i8x32-sshr",
            "func @f(v256) -> v256 export target_features \"avx2\" {\nblock0(a: v256):\n  k = iconst.i8 3\n  s = splat.i8x32 k\n  r = vsshr.i8x32 a, s\n  return r\n}\n",
            &["vpsrlw", "vpand", "vpxor", "vpsubb"],
        ),
        // i64x2 / i64x4 Sshr (SSE2, AVX2, AVX-512VL).
        (
            "sse-i64x2-sshr",
            "func @f(v128) -> v128 export {\nblock0(a: v128):\n  k = iconst.i64 13\n  s = splat.i64x2 k\n  r = vsshr.i64x2 a, s\n  return r\n}\n",
            &["psrlq", "pxor", "psubq"],
        ),
        (
            "avx2-i64x4-sshr",
            "func @f(v256) -> v256 export target_features \"avx2\" {\nblock0(a: v256):\n  k = iconst.i64 13\n  s = splat.i64x4 k\n  r = vsshr.i64x4 a, s\n  return r\n}\n",
            &["vpsrlq", "vpxor", "vpsubq"],
        ),
        (
            "avx512vl-i64x2-sshr-imm",
            "func @f(v128) -> v128 export target_features \"avx512f,avx512vl\" {\nblock0(a: v128):\n  k = iconst.i64 13\n  s = splat.i64x2 k\n  r = vsshr.i64x2 a, s\n  return r\n}\n",
            &["vpsraq"],
        ),
        (
            "avx512vl-i64x4-sshr-var",
            "func @f(v256, v256) -> v256 export target_features \"avx512f,avx512vl\" {\nblock0(a: v256, b: v256):\n  r = vsshr.i64x4 a, b\n  return r\n}\n",
            &["vpsravq"],
        ),
        // 256-bit i16x16 uniform runtime splat shifts.
        (
            "avx2-i16x16-splat-ishl",
            "func @f(v256, i16) -> v256 export target_features \"avx2\" {\nblock0(a: v256, c: i16):\n  s = splat.i16x16 c\n  r = vishl.i16x16 a, s\n  return r\n}\n",
            &["vpsllw"],
        ),
        (
            "avx2-i16x16-splat-ushr",
            "func @f(v256, i16) -> v256 export target_features \"avx2\" {\nblock0(a: v256, c: i16):\n  s = splat.i16x16 c\n  r = vushr.i16x16 a, s\n  return r\n}\n",
            &["vpsrlw"],
        ),
        (
            "avx2-i16x16-splat-sshr",
            "func @f(v256, i16) -> v256 export target_features \"avx2\" {\nblock0(a: v256, c: i16):\n  s = splat.i16x16 c\n  r = vsshr.i16x16 a, s\n  return r\n}\n",
            &["vpsraw"],
        ),
        // Baseline SSE i64x2 multiply without AVX2.
        (
            "sse-i64x2-imul",
            "func @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  r = vimul.i64x2 a, b\n  return r\n}\n",
            &["pshufd", "pmulld", "pmuludq", "paddq"],
        ),
        // Vector rotates: EVEX immediate, EVEX variable, and shift+or pattern fusion.
        (
            "avx512vl-i32x4-shift-or-rot12",
            "func @f(v128) -> v128 export target_features \"avx512f,avx512vl\" {\nblock0(x: v128):\n  kl = iconst.i32 20\n  kr = iconst.i32 12\n  sl = splat.i32x4 kl\n  sr = splat.i32x4 kr\n  hi = vishl.i32x4 x, sl\n  lo = vushr.i32x4 x, sr\n  r = vbor.i32x4 hi, lo\n  return r\n}\n",
            &["vprold"],
        ),
        (
            "avx512vl-i64x4-shift-or-rot7",
            "func @f(v256) -> v256 export target_features \"avx512f,avx512vl\" {\nblock0(x: v256):\n  kl = iconst.i64 57\n  kr = iconst.i64 7\n  sl = splat.i64x4 kl\n  sr = splat.i64x4 kr\n  hi = vishl.i64x4 x, sl\n  lo = vushr.i64x4 x, sr\n  r = vbxor.i64x4 hi, lo\n  return r\n}\n",
            &["vprolq"],
        ),
        (
            "avx512f-i32x16-vrotl-imm",
            "func @f(v512) -> v512 export target_features \"avx512f\" {\nblock0(x: v512):\n  k = iconst.i32 7\n  s = splat.i32x16 k\n  r = vrotl.i32x16 x, s\n  return r\n}\n",
            &["vprold"],
        ),
        (
            "avx512f-i64x8-vrotr-imm",
            "func @f(v512) -> v512 export target_features \"avx512f\" {\nblock0(x: v512):\n  k = iconst.i64 19\n  s = splat.i64x8 k\n  r = vrotr.i64x8 x, s\n  return r\n}\n",
            &["vprorq"],
        ),
        (
            "avx512f-i32x16-vprolvd",
            "func @f(v512, v512) -> v512 export target_features \"avx512f\" {\nblock0(x: v512, c: v512):\n  r = vrotl.i32x16 x, c\n  return r\n}\n",
            &["vprolvd"],
        ),
        (
            "avx512f-i64x8-vprorvq",
            "func @f(v512, v512) -> v512 export target_features \"avx512f\" {\nblock0(x: v512, c: v512):\n  r = vrotr.i64x8 x, c\n  return r\n}\n",
            &["vprorvq"],
        ),
        (
            "sse-i32x4-vrotl-const",
            "func @f(v128) -> v128 export {\nblock0(x: v128):\n  k = iconst.i32 7\n  s = splat.i32x4 k\n  r = vrotl.i32x4 x, s\n  return r\n}\n",
            &["pslld", "psrld", "por"],
        ),
        (
            "avx2-i64x4-vrotr-var",
            "func @f(v256, v256) -> v256 export target_features \"avx2\" {\nblock0(x: v256, c: v256):\n  r = vrotr.i64x4 x, c\n  return r\n}\n",
            &["vpsrlvq", "vpsllvq", "vpor"],
        ),
    ];

    for &(tag, ir, expected) in cases {
        let cf = compile(ir);
        let Some(asm) = disasm(tag, &cf) else {
            return;
        };
        assert_no_stack_spills(tag, &asm);
        for &mnem in expected {
            assert!(
                asm.lines().any(|l| l.split_whitespace().any(|w| w == mnem)),
                "{tag}: expected `{mnem}` in:\n{asm}"
            );
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
mod exec {
    use super::*;
    use std::ffi::c_void;

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    }

    fn map_exec(cf: &CompiledFunction) -> *const u8 {
        let img = common::image(cf);
        let map_anon = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
        let at = unsafe { mmap(std::ptr::null_mut(), img.len().max(4096), 3, 2 | map_anon, -1, 0) };
        assert!(at.addr() != usize::MAX, "mmap failed");
        unsafe {
            std::ptr::copy_nonoverlapping(img.as_ptr(), at.cast::<u8>(), img.len());
            assert_eq!(mprotect(at, img.len().max(4096), 5), 0, "mprotect failed");
        }
        at.cast()
    }

    type Fn1 = unsafe extern "C" fn(*const u8, *mut u8);
    type Fn1Cnt = unsafe extern "C" fn(*const u8, i64, *mut u8);
    type Fn2 = unsafe extern "C" fn(*const u8, *const u8, *mut u8);

    fn fn1(ir: &str) -> Fn1 {
        unsafe { std::mem::transmute(map_exec(&compile(ir))) }
    }
    fn fn1_cnt(ir: &str) -> Fn1Cnt {
        unsafe { std::mem::transmute(map_exec(&compile(ir))) }
    }
    fn fn2(ir: &str) -> Fn2 {
        unsafe { std::mem::transmute(map_exec(&compile(ir))) }
    }

    #[test]
    fn exec_exhaustive_i8_shifts_sse_and_avx2() {
        let has_avx2 = is_x86_feature_detected!("avx2");
        let configs: Vec<(&str, &str, usize, &str)> = if has_avx2 {
            vec![("v128", "i8x16", 16, ""), ("v256", "i8x32", 32, " target_features \"avx2\"")]
        } else {
            vec![("v128", "i8x16", 16, "")]
        };
        let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);

        for (vty, shape, width, feat) in configs {
            for op in ["vishl", "vushr", "vsshr"] {
                // Constant shifts for k in 0..=15 plus 255 (wrapping mod 8).
                for k in (0u8..=15).chain([255]) {
                    let ir = format!(
                        "func @f(ptr, ptr) export{feat} {{\nblock0(src: ptr, dst: ptr):\n  a = load.{vty} src\n  k = iconst.i8 {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                    );
                    let f = fn1(&ir);
                    let mut out = [0u8; 32];
                    for chunk in all_bytes.chunks_exact(width) {
                        unsafe { f(chunk.as_ptr(), out.as_mut_ptr()) };
                        for i in 0..width {
                            let x = chunk[i];
                            let sh = u32::from(k & 7);
                            let want = match op {
                                "vishl" => x.wrapping_shl(sh),
                                "vushr" => x.wrapping_shr(sh),
                                _ => ((x as i8).wrapping_shr(sh)) as u8,
                            };
                            assert_eq!(out[i], want, "{shape} const {op} x={x:#04x} k={k}");
                        }
                    }
                }
                // Uniform runtime splat across ALL 256 shift counts 0..=255 and ALL 256 byte values.
                let ir = format!(
                    "func @f(ptr, i64, ptr) export{feat} {{\nblock0(src: ptr, c64: i64, dst: ptr):\n  a = load.{vty} src\n  c = trunc.i8 c64\n  s = splat.{shape} c\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                );
                let f = fn1_cnt(&ir);
                let mut out = [0u8; 32];
                for k in 0u8..=255 {
                    for chunk in all_bytes.chunks_exact(width) {
                        unsafe { f(chunk.as_ptr(), i64::from(k), out.as_mut_ptr()) };
                        for i in 0..width {
                            let x = chunk[i];
                            let sh = u32::from(k & 7);
                            let want = match op {
                                "vishl" => x.wrapping_shl(sh),
                                "vushr" => x.wrapping_shr(sh),
                                _ => ((x as i8).wrapping_shr(sh)) as u8,
                            };
                            assert_eq!(out[i], want, "{shape} splat {op} x={x:#04x} k={k}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exec_i64_sshr_boundaries_sse_and_avx2() {
        let vals: [i64; 12] = [
            0,
            1,
            -1,
            i64::MIN,
            i64::MAX,
            i64::MIN + 1,
            i64::MAX - 1,
            0x5555_5555_5555_5555u64 as i64,
            0xaaaa_aaaa_aaaa_aaaau64 as i64,
            0x0123_4567_89ab_cdefu64 as i64,
            0xfedc_ba98_7654_3210u64 as i64,
            -0x8000_0000i64,
        ];
        let has_avx2 = is_x86_feature_detected!("avx2");
        let configs: Vec<(&str, &str, usize, &str)> = if has_avx2 {
            vec![
                ("v128", "i64x2", 2, ""),
                ("v128", "i64x2", 2, " target_features \"avx2\""),
                ("v256", "i64x4", 4, " target_features \"avx2\""),
            ]
        } else {
            vec![("v128", "i64x2", 2, "")]
        };

        for (vty, shape, lanes, feat) in configs {
            // Constant shifts across edge amounts.
            for k in [0i64, 1, 2, 7, 31, 32, 33, 62, 63, 64, 65, 127] {
                let ir = format!(
                    "func @f(ptr, ptr) export{feat} {{\nblock0(src: ptr, dst: ptr):\n  a = load.{vty} src\n  k = iconst.i64 {k}\n  s = splat.{shape} k\n  r = vsshr.{shape} a, s\n  store r, dst\n  return\n}}\n"
                );
                let f = fn1(&ir);
                for chunk in vals.chunks_exact(lanes) {
                    let mut out = [0i64; 4];
                    unsafe { f(chunk.as_ptr().cast(), out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let want = chunk[i].wrapping_shr((k as u32) & 63);
                        assert_eq!(out[i], want, "{shape}{feat} const sshr x={:#x} k={k}", chunk[i]);
                    }
                }
            }
            // Uniform runtime splat across all shift counts 0..=127 plus negative counts.
            let ir_splat = format!(
                "func @f(ptr, i64, ptr) export{feat} {{\nblock0(src: ptr, c: i64, dst: ptr):\n  a = load.{vty} src\n  s = splat.{shape} c\n  r = vsshr.{shape} a, s\n  store r, dst\n  return\n}}\n"
            );
            let f_splat = fn1_cnt(&ir_splat);
            for k in (0i64..=127).chain([-1, -63, -64, i64::MIN, i64::MAX]) {
                for chunk in vals.chunks_exact(lanes) {
                    let mut out = [0i64; 4];
                    unsafe { f_splat(chunk.as_ptr().cast(), k, out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let want = chunk[i].wrapping_shr((k as u32) & 63);
                        assert_eq!(out[i], want, "{shape}{feat} splat sshr x={:#x} k={k}", chunk[i]);
                    }
                }
            }
            // Per-lane variable shift on AVX2.
            if feat.contains("avx2") {
                let ir_var = format!(
                    "func @f(ptr, ptr, ptr) export{feat} {{\nblock0(pa: ptr, pb: ptr, dst: ptr):\n  a = load.{vty} pa\n  b = load.{vty} pb\n  r = vsshr.{shape} a, b\n  store r, dst\n  return\n}}\n"
                );
                let f_var = fn2(&ir_var);
                let count_sets: [[i64; 4]; 4] = [
                    [0, 1, 62, 63],
                    [64, 65, 127, -1],
                    [31, 32, 33, 0],
                    [i64::MIN, i64::MAX, 17, 48],
                ];
                for counts in count_sets {
                    for chunk in vals.chunks_exact(lanes) {
                        let mut out = [0i64; 4];
                        unsafe { f_var(chunk.as_ptr().cast(), counts.as_ptr().cast(), out.as_mut_ptr().cast()) };
                        for i in 0..lanes {
                            let want = chunk[i].wrapping_shr((counts[i] as u32) & 63);
                            assert_eq!(out[i], want, "{shape} var sshr x={:#x} k={}", chunk[i], counts[i]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exec_i16x16_splat_shifts_avx2() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let input: [u16; 16] = [
            0, 1, 2, 0x7fff, 0x8000, 0x8001, 0xffff, 0xfffe,
            0x5555, 0xaaaa, 0x1234, 0xabcd, 0x00ff, 0xff00, 0x0f0f, 0xf0f0,
        ];
        let counts: [i16; 12] = [0, 1, 2, 7, 14, 15, 16, 17, 31, -1, -16, i16::MIN];

        for op in ["vishl", "vushr", "vsshr"] {
            // Single-use fused splat AND multi-use shared splat.
            let ir_single = format!(
                "func @f(ptr, i64, ptr) export target_features \"avx2\" {{\nblock0(src: ptr, c64: i64, dst: ptr):\n  a = load.v256 src\n  c = trunc.i16 c64\n  s = splat.i16x16 c\n  r = {op}.i16x16 a, s\n  store r, dst\n  return\n}}\n"
            );
            let ir_shared = format!(
                "func @f(ptr, i64, ptr) export target_features \"avx2\" {{\nblock0(src: ptr, c64: i64, dst: ptr):\n  a = load.v256 src\n  c = trunc.i16 c64\n  s = splat.i16x16 c\n  x = {op}.i16x16 a, s\n  y = {op}.i16x16 x, s\n  store y, dst\n  return\n}}\n"
            );
            let f_single = fn1_cnt(&ir_single);
            let f_shared = fn1_cnt(&ir_shared);
            let apply = |v: u16, sh: u32| match op {
                "vishl" => v.wrapping_shl(sh),
                "vushr" => v.wrapping_shr(sh),
                _ => ((v as i16).wrapping_shr(sh)) as u16,
            };
            for c in counts {
                let sh = (c as u32) & 15;
                let mut out = [0u16; 16];
                unsafe { f_single(input.as_ptr().cast(), i64::from(c), out.as_mut_ptr().cast()) };
                for i in 0..16 {
                    assert_eq!(out[i], apply(input[i], sh), "single {op}.i16x16 x={:#06x} c={c}", input[i]);
                }
                unsafe { f_shared(input.as_ptr().cast(), i64::from(c), out.as_mut_ptr().cast()) };
                for i in 0..16 {
                    let want = apply(apply(input[i], sh), sh);
                    assert_eq!(out[i], want, "shared {op}.i16x16 x={:#06x} c={c}", input[i]);
                }
            }
        }
    }

    #[test]
    fn exec_baseline_sse_i64x2_imul() {
        let ir = "func @f(ptr, ptr, ptr) export {\nblock0(pa: ptr, pb: ptr, dst: ptr):\n  a = load.v128 pa\n  b = load.v128 pb\n  r = vimul.i64x2 a, b\n  store r, dst\n  return\n}\n";
        let f = fn2(ir);
        let vals: [u64; 10] = [
            0,
            1,
            u64::MAX,
            1 << 63,
            (1 << 63) - 1,
            u64::from(u32::MAX),
            1 << 32,
            0x1234_5678_9abc_def0,
            0xfedc_ba98_7654_3211,
            0xdead_beef_cafe_babe,
        ];
        for i in 0..vals.len() {
            for j in 0..vals.len() {
                let a = [vals[i], vals[(i + 3) % vals.len()]];
                let b = [vals[j], vals[(j + 5) % vals.len()]];
                let mut out = [0u64; 2];
                unsafe { f(a.as_ptr().cast(), b.as_ptr().cast(), out.as_mut_ptr().cast()) };
                assert_eq!(out[0], a[0].wrapping_mul(b[0]), "{a:x?} * {b:x?}");
                assert_eq!(out[1], a[1].wrapping_mul(b[1]), "{a:x?} * {b:x?}");
            }
        }
    }

    #[test]
    fn exec_vector_rotates_sse_and_avx2() {
        let has_avx2 = is_x86_feature_detected!("avx2");
        let data: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(0x81));

        // 1. i8x16 / i8x32 constant and splat rotates.
        for (vty, shape, width, feat) in if has_avx2 {
            vec![("v128", "i8x16", 16, ""), ("v256", "i8x32", 32, " target_features \"avx2\"")]
        } else {
            vec![("v128", "i8x16", 16, "")]
        } {
            for op in ["vrotl", "vrotr"] {
                for k in [0u8, 1, 3, 4, 7, 8, 11] {
                    let ir = format!(
                        "func @f(ptr, ptr) export{feat} {{\nblock0(src: ptr, dst: ptr):\n  a = load.{vty} src\n  k = iconst.i8 {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                    );
                    let f = fn1(&ir);
                    let mut out = [0u8; 32];
                    unsafe { f(data.as_ptr(), out.as_mut_ptr()) };
                    for i in 0..width {
                        let sh = u32::from(k & 7);
                        let want = if op == "vrotl" { data[i].rotate_left(sh) } else { data[i].rotate_right(sh) };
                        assert_eq!(out[i], want, "{shape} const {op} k={k}");
                    }
                }
                let ir = format!(
                    "func @f(ptr, i64, ptr) export{feat} {{\nblock0(src: ptr, c64: i64, dst: ptr):\n  a = load.{vty} src\n  c = trunc.i8 c64\n  s = splat.{shape} c\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                );
                let f = fn1_cnt(&ir);
                let mut out = [0u8; 32];
                for k in [0i64, 1, 2, 3, 4, 7, 8, 9, -1] {
                    unsafe { f(data.as_ptr(), k, out.as_mut_ptr()) };
                    for i in 0..width {
                        let sh = (k as u32) & 7;
                        let want = if op == "vrotl" { data[i].rotate_left(sh) } else { data[i].rotate_right(sh) };
                        assert_eq!(out[i], want, "{shape} splat {op} k={k}");
                    }
                }
            }
        }

        // 2. i16x8 / i16x16, i32x4 / i32x8, i64x2 / i64x4 rotates (constant, splat, AVX2 variable).
        let d16: [u16; 16] = std::array::from_fn(|i| u16::from_le_bytes([data[2 * i], data[2 * i + 1]]));
        let d32: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap()));
        let d64: [u64; 4] = std::array::from_fn(|i| u64::from_le_bytes(data[8 * i..8 * i + 8].try_into().unwrap()));

        for op in ["vrotl", "vrotr"] {
            // i16
            for (vty, shape, lanes, feat) in if has_avx2 {
                vec![("v128", "i16x8", 8, ""), ("v256", "i16x16", 16, " target_features \"avx2\"")]
            } else {
                vec![("v128", "i16x8", 8, "")]
            } {
                for k in [0u32, 1, 5, 8, 15, 16, 21] {
                    let ir = format!(
                        "func @f(ptr, ptr) export{feat} {{\nblock0(src: ptr, dst: ptr):\n  a = load.{vty} src\n  k = iconst.i16 {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                    );
                    let f = fn1(&ir);
                    let mut out = [0u16; 16];
                    unsafe { f(d16.as_ptr().cast(), out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let want = if op == "vrotl" { d16[i].rotate_left(k & 15) } else { d16[i].rotate_right(k & 15) };
                        assert_eq!(out[i], want, "{shape} const {op} k={k}");
                    }
                }
                let ir = format!(
                    "func @f(ptr, i64, ptr) export{feat} {{\nblock0(src: ptr, c64: i64, dst: ptr):\n  a = load.{vty} src\n  c = trunc.i16 c64\n  s = splat.{shape} c\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                );
                let f = fn1_cnt(&ir);
                let mut out = [0u16; 16];
                for k in [0i64, 1, 5, 8, 15, 16, 17, -1] {
                    unsafe { f(d16.as_ptr().cast(), k, out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let sh = (k as u32) & 15;
                        let want = if op == "vrotl" { d16[i].rotate_left(sh) } else { d16[i].rotate_right(sh) };
                        assert_eq!(out[i], want, "{shape} splat {op} k={k}");
                    }
                }
            }
            // i32
            for (vty, shape, lanes, feat) in if has_avx2 {
                vec![("v128", "i32x4", 4, ""), ("v256", "i32x8", 8, " target_features \"avx2\"")]
            } else {
                vec![("v128", "i32x4", 4, "")]
            } {
                for k in [0u32, 1, 7, 8, 12, 16, 24, 31, 32, 39] {
                    let ir = format!(
                        "func @f(ptr, ptr) export{feat} {{\nblock0(src: ptr, dst: ptr):\n  a = load.{vty} src\n  k = iconst.i32 {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                    );
                    let f = fn1(&ir);
                    let mut out = [0u32; 8];
                    unsafe { f(d32.as_ptr().cast(), out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let want = if op == "vrotl" { d32[i].rotate_left(k & 31) } else { d32[i].rotate_right(k & 31) };
                        assert_eq!(out[i], want, "{shape} const {op} k={k}");
                    }
                }
                let ir_s = format!(
                    "func @f(ptr, i64, ptr) export{feat} {{\nblock0(src: ptr, c64: i64, dst: ptr):\n  a = load.{vty} src\n  c = trunc.i32 c64\n  s = splat.{shape} c\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                );
                let fs = fn1_cnt(&ir_s);
                let mut out = [0u32; 8];
                for k in [0i64, 1, 7, 16, 31, 32, 33, -1] {
                    unsafe { fs(d32.as_ptr().cast(), k, out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let sh = (k as u32) & 31;
                        let want = if op == "vrotl" { d32[i].rotate_left(sh) } else { d32[i].rotate_right(sh) };
                        assert_eq!(out[i], want, "{shape} splat {op} k={k}");
                    }
                }
                if feat.contains("avx2") {
                    let ir_v = format!(
                        "func @f(ptr, ptr, ptr) export{feat} {{\nblock0(pa: ptr, pb: ptr, dst: ptr):\n  a = load.{vty} pa\n  b = load.{vty} pb\n  r = {op}.{shape} a, b\n  store r, dst\n  return\n}}\n"
                    );
                    let fv = fn2(&ir_v);
                    let cnts: [u32; 8] = [0, 1, 7, 16, 31, 32, 33, u32::MAX];
                    unsafe { fv(d32.as_ptr().cast(), cnts.as_ptr().cast(), out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let sh = cnts[i] & 31;
                        let want = if op == "vrotl" { d32[i].rotate_left(sh) } else { d32[i].rotate_right(sh) };
                        assert_eq!(out[i], want, "{shape} var {op} lane {i} c={}", cnts[i]);
                    }
                }
            }
            // i64
            for (vty, shape, lanes, feat) in if has_avx2 {
                vec![("v128", "i64x2", 2, ""), ("v256", "i64x4", 4, " target_features \"avx2\"")]
            } else {
                vec![("v128", "i64x2", 2, "")]
            } {
                for k in [0u32, 1, 7, 8, 19, 32, 56, 63, 64, 71] {
                    let ir = format!(
                        "func @f(ptr, ptr) export{feat} {{\nblock0(src: ptr, dst: ptr):\n  a = load.{vty} src\n  k = iconst.i64 {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                    );
                    let f = fn1(&ir);
                    let mut out = [0u64; 4];
                    unsafe { f(d64.as_ptr().cast(), out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let want = if op == "vrotl" { d64[i].rotate_left(k & 63) } else { d64[i].rotate_right(k & 63) };
                        assert_eq!(out[i], want, "{shape} const {op} k={k}");
                    }
                }
                let ir_s = format!(
                    "func @f(ptr, i64, ptr) export{feat} {{\nblock0(src: ptr, c: i64, dst: ptr):\n  a = load.{vty} src\n  s = splat.{shape} c\n  r = {op}.{shape} a, s\n  store r, dst\n  return\n}}\n"
                );
                let fs = fn1_cnt(&ir_s);
                let mut out = [0u64; 4];
                for k in [0i64, 1, 7, 32, 63, 64, 65, -1] {
                    unsafe { fs(d64.as_ptr().cast(), k, out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let sh = (k as u32) & 63;
                        let want = if op == "vrotl" { d64[i].rotate_left(sh) } else { d64[i].rotate_right(sh) };
                        assert_eq!(out[i], want, "{shape} splat {op} k={k}");
                    }
                }
                if feat.contains("avx2") {
                    let ir_v = format!(
                        "func @f(ptr, ptr, ptr) export{feat} {{\nblock0(pa: ptr, pb: ptr, dst: ptr):\n  a = load.{vty} pa\n  b = load.{vty} pb\n  r = {op}.{shape} a, b\n  store r, dst\n  return\n}}\n"
                    );
                    let fv = fn2(&ir_v);
                    let cnts: [u64; 4] = [0, 1, 63, u64::MAX];
                    unsafe { fv(d64.as_ptr().cast(), cnts.as_ptr().cast(), out.as_mut_ptr().cast()) };
                    for i in 0..lanes {
                        let sh = (cnts[i] as u32) & 63;
                        let want = if op == "vrotl" { d64[i].rotate_left(sh) } else { d64[i].rotate_right(sh) };
                        assert_eq!(out[i], want, "{shape} var {op} lane {i} c={}", cnts[i]);
                    }
                }
            }
        }
    }
}
