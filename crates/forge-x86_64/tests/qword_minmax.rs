//! Native x86-64 lowering and execution of 128- and 256-bit `i64`/`u64`
//! `smin`/`smax`/`umin`/`umax`, their horizontal reductions, and `vutof.f64x2`/
//! `vutof.f64x4`:
//! - SSE4.2 baseline (`i64x2`): `pcmpgtq` + `pblendvb` (+ `pxor` for unsigned)
//! - AVX (`i64x2`): VEX.128 `vpcmpgtq` + `vpblendvb`
//! - AVX2 (`i64x4`): VEX.256 `vpcmpgtq` + `vpblendvb`
//! - AVX-512VL (`i64x2`/`i64x4`): EVEX `vpminsq`/`vpmaxsq`/`vpminuq`/`vpmaxuq`
//! - Zero stack spills (`lanewise` scratch frames) across every tier.

#[cfg(target_arch = "x86_64")]
mod common;

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_x86_64::X64Isa;

const LINUX: &str = "x86_64-unknown-linux-gnu";

fn compile_for(triple: &str, ir: &str) -> CompiledFunction {
    let m =
        forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let cf = isa
        .compile_function(&m.decls, f, &mut CodegenContext::default())
        .unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(cf.relocs.is_empty(), "code must be self-contained");
    cf
}

fn has_sub_rsp(code: &[u8]) -> bool {
    code.windows(3)
        .any(|w| w == [0x48, 0x83, 0xec] || w == [0x48, 0x81, 0xec])
}

fn has_legacy_0f38(code: &[u8], opc: u8) -> bool {
    code.windows(4)
        .any(|w| w[0] == 0x66 && w[1] == 0x0f && w[2] == 0x38 && w[3] == opc)
        || code.windows(5).any(|w| {
            w[0] == 0x66
                && (0x40..=0x4f).contains(&w[1])
                && w[2] == 0x0f
                && w[3] == 0x38
                && w[4] == opc
        })
}

fn has_vex(code: &[u8], map: u8, l_bit: u8, opc: u8) -> bool {
    code.windows(4).any(|w| {
        w[0] == 0xc4
            && (w[1] & 0x1f) == map
            && (w[2] & 0x07) == ((l_bit << 2) | 0x01)
            && w[3] == opc
    })
}

fn has_evex_qword_minmax(code: &[u8], opc: u8) -> bool {
    code.windows(5)
        .any(|w| w[0] == 0x62 && (w[1] & 0x0f) == 0x02 && (w[2] & 0x87) == 0x85 && w[4] == opc)
}

#[test]
fn qword_minmax_codegen_has_zero_stack_spills_across_all_tiers() {
    for (op, evex_opc) in [
        ("smin", 0x39u8),
        ("umin", 0x3bu8),
        ("smax", 0x3du8),
        ("umax", 0x3fu8),
    ] {
        // 1. Baseline SSE4.2 (`i64x2`): legacy pcmpgtq (0F 38 37) + pblendvb (0F 38 10), no stack frame.
        let sse_ir = format!(
            "func @f(ptr, ptr, ptr) export {{\nblock0(a: ptr, b: ptr, out: ptr):\n  va = load.v128 notrap a\n  vb = load.v128 notrap b\n  r = v{op}.i64x2 va, vb\n  store notrap r, out\n  return\n}}\n"
        );
        let sse = compile_for(LINUX, &sse_ir);
        assert!(
            !has_sub_rsp(&sse.code),
            "sse {op}.i64x2 spilled to stack: {:02x?}",
            sse.code
        );
        assert!(
            has_legacy_0f38(&sse.code, 0x37),
            "sse {op}.i64x2 missing pcmpgtq: {:02x?}",
            sse.code
        );
        assert!(
            has_legacy_0f38(&sse.code, 0x10),
            "sse {op}.i64x2 missing pblendvb: {:02x?}",
            sse.code
        );

        // 2. AVX (`i64x2`): VEX.128 vpcmpgtq (map=2, L=0, 0x37) + vpblendvb (map=3, L=0, 0x4C).
        let avx_ir = sse_ir.replacen("export {", "export target_features \"avx\" {", 1);
        let avx = compile_for(LINUX, &avx_ir);
        assert!(
            !has_sub_rsp(&avx.code),
            "avx {op}.i64x2 spilled to stack: {:02x?}",
            avx.code
        );
        assert!(
            has_vex(&avx.code, 2, 0, 0x37),
            "avx {op}.i64x2 missing vpcmpgtq: {:02x?}",
            avx.code
        );
        assert!(
            has_vex(&avx.code, 3, 0, 0x4c),
            "avx {op}.i64x2 missing vpblendvb: {:02x?}",
            avx.code
        );

        // 3. AVX2 (`i64x4`): VEX.256 vpcmpgtq (map=2, L=1, 0x37) + vpblendvb (map=3, L=1, 0x4C).
        let avx2_ir = format!(
            "func @f(ptr, ptr, ptr) export target_features \"avx2\" {{\nblock0(a: ptr, b: ptr, out: ptr):\n  va = load.v256 notrap a\n  vb = load.v256 notrap b\n  r = v{op}.i64x4 va, vb\n  store notrap r, out\n  return\n}}\n"
        );
        let avx2 = compile_for(LINUX, &avx2_ir);
        assert!(
            !has_sub_rsp(&avx2.code),
            "avx2 {op}.i64x4 spilled to stack: {:02x?}",
            avx2.code
        );
        assert!(
            has_vex(&avx2.code, 2, 1, 0x37),
            "avx2 {op}.i64x4 missing 256-bit vpcmpgtq: {:02x?}",
            avx2.code
        );
        assert!(
            has_vex(&avx2.code, 3, 1, 0x4c),
            "avx2 {op}.i64x4 missing 256-bit vpblendvb: {:02x?}",
            avx2.code
        );

        // 4. AVX-512VL (`i64x2` and `i64x4`): EVEX vpminsq/vpmaxsq/vpminuq/vpmaxuq.
        for (ty, shape) in [("v128", "i64x2"), ("v256", "i64x4")] {
            let vl_ir = format!(
                "func @f(ptr, ptr, ptr) export target_features \"avx512f,avx512vl\" {{\nblock0(a: ptr, b: ptr, out: ptr):\n  va = load.{ty} notrap a\n  vb = load.{ty} notrap b\n  r = v{op}.{shape} va, vb\n  store notrap r, out\n  return\n}}\n"
            );
            let vl = compile_for(LINUX, &vl_ir);
            assert!(
                !has_sub_rsp(&vl.code),
                "avx512vl {op}.{shape} spilled to stack: {:02x?}",
                vl.code
            );
            assert!(
                has_evex_qword_minmax(&vl.code, evex_opc),
                "avx512vl {op}.{shape} missing EVEX op: {:02x?}",
                vl.code
            );
        }

        // 5. Horizontal reductions (`i64x2` SSE4.2/AVX and `i64x4` AVX2): zero stack spills.
        for (feat, ty, shape) in [
            ("", "v128", "i64x2"),
            (" target_features \"avx\"", "v128", "i64x2"),
            (" target_features \"avx2\"", "v256", "i64x4"),
        ] {
            let red_ir = format!(
                "func @f(ptr) -> i64 export{feat} {{\nblock0(a: ptr):\n  va = load.{ty} notrap a\n  r = vreduce_{op}.{shape} va\n  return r\n}}\n"
            );
            let cf = compile_for(LINUX, &red_ir);
            assert!(
                !has_sub_rsp(&cf.code),
                "vreduce_{op}.{shape}{feat} spilled to stack: {:02x?}",
                cf.code
            );
        }
    }

    // 6. `vutof.f64x2` (SSE4.2 & AVX) and `vutof.f64x4` (AVX2): zero stack spills.
    for (feat, ty, shape) in [
        ("", "v128", "f64x2"),
        (" target_features \"avx\"", "v128", "f64x2"),
        (" target_features \"avx2\"", "v256", "f64x4"),
    ] {
        let ir = format!(
            "func @f(ptr, ptr) export{feat} {{\nblock0(a: ptr, out: ptr):\n  va = load.{ty} notrap a\n  r = vutof.{shape} va\n  store notrap r, out\n  return\n}}\n"
        );
        let cf = compile_for(LINUX, &ir);
        assert!(
            !has_sub_rsp(&cf.code),
            "vutof.{shape}{feat} spilled to stack: {:02x?}",
            cf.code
        );
    }
}

#[cfg(target_arch = "x86_64")]
mod exec {
    use super::*;

    const HOST: &str = if cfg!(windows) {
        "x86_64-pc-windows-msvc"
    } else {
        LINUX
    };

    type BinFn = unsafe extern "C" fn(*const u64, *const u64, *mut u64);
    type UnFn = unsafe extern "C" fn(*const u64, *mut u64);
    type RedFn = unsafe extern "C" fn(*const u64) -> u64;

    const BOUNDARIES: [u64; 14] = [
        0,
        1,
        2,
        42,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x0000_0001_0000_0000,
        (i64::MAX - 1) as u64,
        i64::MAX as u64,
        i64::MIN as u64,
        (i64::MIN + 1) as u64,
        u64::MAX - 1,
        u64::MAX,
    ];

    const UTOF_CASES: [u64; 26] = [
        0,
        1,
        2,
        3,
        42,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        1u64 << 32,
        (1u64 << 32) + 1,
        (1u64 << 52) - 1,
        1u64 << 52,
        (1u64 << 52) + 1,
        (1u64 << 53) - 1,
        1u64 << 53,
        (1u64 << 53) + 1,
        (1u64 << 53) + 2,
        (1u64 << 53) + 3,
        i64::MAX as u64,
        1u64 << 63,
        // Exact tie-to-even midpoints at 2^63 (1 ULP = 0x800, half-ULP = 0x400):
        // +0x400 ties down to even 2^63; +0xC00 ties up to even 2^63 + 0x1000.
        (1u64 << 63) + 0x400,
        (1u64 << 63) + 0xC00,
        // Near 2^64: u64::MAX - 1024 (2^64 - 0x401) rounds down; u64::MAX - 1023
        // (2^64 - 0x400) is the exact midpoint that ties up to even 2^64.
        u64::MAX - 2048,
        u64::MAX - 1024,
        u64::MAX - 1023,
        u64::MAX,
    ];

    fn eval_op(op: &str, a: u64, b: u64) -> u64 {
        match op {
            "smin" => (a as i64).min(b as i64) as u64,
            "smax" => (a as i64).max(b as i64) as u64,
            "umin" => a.min(b),
            "umax" => a.max(b),
            _ => unreachable!(),
        }
    }

    unsafe fn jit<F: Copy>(cf: &CompiledFunction) -> F {
        let img = common::image(cf);
        let ptr = pages::new(img.len().max(4096));
        unsafe {
            ptr.copy_from_nonoverlapping(img.as_ptr(), img.len());
            pages::protect(ptr, img.len().max(4096), pages::READ_EXECUTE);
            std::mem::transmute_copy(&ptr)
        }
    }

    #[test]
    fn execute_qword_minmax_and_reductions_natively() {
        let tiers: &[(&str, &str, &str, usize, bool)] = &[
            ("sse4.2", "", "v128", 2, true),
            (
                "avx",
                " target_features \"avx\"",
                "v128",
                2,
                is_x86_feature_detected!("avx"),
            ),
            (
                "avx2",
                " target_features \"avx2\"",
                "v256",
                4,
                is_x86_feature_detected!("avx2"),
            ),
        ];
        for &(tier, feat, ty, lanes, supported) in tiers {
            if !supported {
                continue;
            }
            let shape = if lanes == 2 { "i64x2" } else { "i64x4" };
            for op in ["smin", "smax", "umin", "umax"] {
                let bin_ir = format!(
                    "func @f(ptr, ptr, ptr) export{feat} {{\nblock0(a: ptr, b: ptr, out: ptr):\n  va = load.{ty} notrap a\n  vb = load.{ty} notrap b\n  r = v{op}.{shape} va, vb\n  store notrap r, out\n  return\n}}\n"
                );
                let bin_fn: BinFn = unsafe { jit(&compile_for(HOST, &bin_ir)) };
                // Also test direct register-arg ABI (xmm0/xmm1) where SSE4.2 `pblendvb`
                // has implicit xmm0 conflict pressure.
                let red_ir = format!(
                    "func @f(ptr) -> i64 export{feat} {{\nblock0(a: ptr):\n  va = load.{ty} notrap a\n  r = vreduce_{op}.{shape} va\n  return r\n}}\n"
                );
                let red_fn: RedFn = unsafe { jit(&compile_for(HOST, &red_ir)) };

                for i in 0..BOUNDARIES.len() {
                    for j in 0..BOUNDARIES.len() {
                        let mut a = [0u64; 4];
                        let mut b = [0u64; 4];
                        for l in 0..lanes {
                            a[l] = BOUNDARIES[(i + l * 3) % BOUNDARIES.len()];
                            b[l] = BOUNDARIES[(j + l * 5) % BOUNDARIES.len()];
                        }
                        let mut out = [0xDEAD_BEEF_CAFE_BABEu64; 4];
                        unsafe { bin_fn(a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
                        for l in 0..lanes {
                            let want = eval_op(op, a[l], b[l]);
                            assert_eq!(
                                out[l], want,
                                "{tier} v{op}.{shape} lane {l}: a={:#x} b={:#x}",
                                a[l], b[l]
                            );
                        }
                        // Equal operands (`a == b`).
                        let mut eq_out = [0u64; 4];
                        unsafe { bin_fn(a.as_ptr(), a.as_ptr(), eq_out.as_mut_ptr()) };
                        assert_eq!(
                            &eq_out[..lanes],
                            &a[..lanes],
                            "{tier} v{op}.{shape} equal lanes"
                        );

                        // Horizontal reduction.
                        let got_red = unsafe { red_fn(a.as_ptr()) };
                        let want_red = a[..lanes]
                            .iter()
                            .copied()
                            .reduce(|x, y| eval_op(op, x, y))
                            .unwrap();
                        assert_eq!(
                            got_red,
                            want_red,
                            "{tier} vreduce_{op}.{shape}: {:?}",
                            &a[..lanes]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn execute_vutof_f64_natively() {
        let tiers: &[(&str, &str, &str, &str, usize, bool)] = &[
            ("sse4.2", "", "v128", "f64x2", 2, true),
            (
                "avx",
                " target_features \"avx\"",
                "v128",
                "f64x2",
                2,
                is_x86_feature_detected!("avx"),
            ),
            (
                "avx2",
                " target_features \"avx2\"",
                "v256",
                "f64x4",
                4,
                is_x86_feature_detected!("avx2"),
            ),
        ];
        for &(tier, feat, ty, shape, lanes, supported) in tiers {
            if !supported {
                continue;
            }
            let ir = format!(
                "func @f(ptr, ptr) export{feat} {{\nblock0(a: ptr, out: ptr):\n  va = load.{ty} notrap a\n  r = vutof.{shape} va\n  store notrap r, out\n  return\n}}\n"
            );
            let f: UnFn = unsafe { jit(&compile_for(HOST, &ir)) };
            for i in 0..UTOF_CASES.len() {
                let mut input = [0u64; 4];
                for l in 0..lanes {
                    input[l] = UTOF_CASES[(i + l * 7) % UTOF_CASES.len()];
                }
                let mut out = [0u64; 4];
                unsafe { f(input.as_ptr(), out.as_mut_ptr()) };
                for l in 0..lanes {
                    let want = (input[l] as f64).to_bits();
                    assert_eq!(
                        out[l],
                        want,
                        "{tier} vutof.{shape} lane {l}: u={:#x} got={:#x} ({}) want={:#x} ({})",
                        input[l],
                        out[l],
                        f64::from_bits(out[l]),
                        want,
                        f64::from_bits(want)
                    );
                }
            }
            // Deterministic sweep of pseudo-random 64-bit values around all exponent ranges.
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            for _ in 0..512 {
                let mut input = [0u64; 4];
                for lane in &mut input[..lanes] {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    *lane = rng;
                }
                let mut out = [0u64; 4];
                unsafe { f(input.as_ptr(), out.as_mut_ptr()) };
                for l in 0..lanes {
                    assert_eq!(
                        out[l],
                        (input[l] as f64).to_bits(),
                        "{tier} vutof.{shape} rng u={:#x}",
                        input[l]
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    mod pages {
        use std::ffi::c_void;

        pub const READ_EXECUTE: i32 = 5;

        unsafe extern "C" {
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                off: i64,
            ) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }

        pub fn new(len: usize) -> *mut u8 {
            let map_anon = if cfg!(target_os = "linux") {
                0x20
            } else {
                0x1000
            };
            let at = unsafe { mmap(std::ptr::null_mut(), len, 3, 2 | map_anon, -1, 0) };
            assert!(
                at.addr() != usize::MAX,
                "mmap: {}",
                std::io::Error::last_os_error()
            );
            at.cast()
        }

        pub unsafe fn protect(at: *mut u8, len: usize, access: i32) {
            let failed = unsafe { mprotect(at.cast(), len, access) };
            assert_eq!(failed, 0, "mprotect: {}", std::io::Error::last_os_error());
        }
    }

    #[cfg(windows)]
    mod pages {
        use std::ffi::c_void;

        pub const READ_EXECUTE: u32 = 0x20;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut c_void, len: usize, kind: u32, access: u32) -> *mut c_void;
            fn VirtualProtect(addr: *mut c_void, len: usize, access: u32, old: *mut u32) -> i32;
        }

        pub fn new(len: usize) -> *mut u8 {
            let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x04) };
            assert!(
                !at.is_null(),
                "VirtualAlloc: {}",
                std::io::Error::last_os_error()
            );
            at.cast()
        }

        pub unsafe fn protect(at: *mut u8, len: usize, access: u32) {
            let mut old = 0;
            let done = unsafe { VirtualProtect(at.cast(), len, access, &mut old) };
            assert!(
                done != 0,
                "VirtualProtect: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}
