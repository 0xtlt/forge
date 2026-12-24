//! End-to-end differential tests (optimizer + x86-64 native execution vs
//! `forge-interp`) for:
//! 1. Direct `i64x2`/`i64x4` `smin`/`smax`/`umin`/`umax` and reductions.
//! 2. Auto-vectorized `i64`/`u64` elementwise min/max and reduction loops
//!    at O2/O3 (SSE4.2 `v128` and AVX2 `v256`).
//! 3. Auto-vectorized conditional-store projection loops (`conditional.rs`)
//!    at O3 on x86-64 (SSE4.2 and AVX2).

#![cfg(target_arch = "x86_64")]

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::{BinaryOp, InstData, Module, VecShape, parse::parse_module, verify::verify_module};
use forge_opt::{OptLevel, PassCtx};
use forge_x86_64::X64Isa;

const HOST: &str = if cfg!(windows) {
    "x86_64-pc-windows-msvc"
} else {
    "x86_64-unknown-linux-gnu"
};

fn image(cf: &CompiledFunction) -> Vec<u8> {
    let mut out = cf.code.clone();
    for c in &cf.constants {
        out.resize(out.len().next_multiple_of(c.align as usize), 0xCC);
        let base = out.len();
        out.extend_from_slice(&c.bytes);
        for &at in &c.refs {
            let at = at as usize;
            assert_eq!(out[at..at + 4], [0; 4]);
            out[at..at + 4].copy_from_slice(&((base - (at + 4)) as i32).to_le_bytes());
        }
    }
    out
}

unsafe fn jit<F: Copy>(cf: &CompiledFunction) -> F {
    assert!(
        cf.relocs.is_empty(),
        "expected self-contained code, got relocs: {:?}",
        cf.relocs
    );
    let img = image(cf);
    let len = img.len().max(4096);
    let ptr = pages::new(len);
    unsafe {
        ptr.copy_from_nonoverlapping(img.as_ptr(), img.len());
        pages::protect(ptr, len, pages::READ_EXECUTE);
        std::mem::transmute_copy(&ptr)
    }
}

fn compile_func(m: &Module, name: &str) -> CompiledFunction {
    let id = m.decls.func_by_name(name).unwrap();
    let f = m.body(id).unwrap();
    let isa = X64Isa::new(Triple::parse(HOST).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default())
        .unwrap_or_else(|e| panic!("compile {name}: {e:?}\n{f}"))
}

fn optimize_x86(src: &str, name: &str, level: OptLevel) -> (Module, Module) {
    let mut m = parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
    verify_module(&m).unwrap();
    m.decls.x86_64 = true;
    m.decls.aarch64 = false;
    let orig = m.clone();
    let id = m.decls.func_by_name(name).unwrap();
    let cx = PassCtx {
        decls: &m.decls,
        level,
        attrs: None,
    };
    let f = m.bodies[id.index()].as_mut().unwrap();
    assert!(
        forge_opt::run_pass("loop_vectorize", f, &cx),
        "{name} failed to vectorize at {level:?}:\n{f}"
    );
    verify_module(&m).unwrap();
    (orig, m)
}

const BOUNDARIES: [u64; 10] = [
    0,
    1,
    u64::MAX,
    i64::MIN as u64,
    i64::MAX as u64,
    (i64::MIN + 1) as u64,
    (i64::MAX - 1) as u64,
    0x7fff_ffff,
    0x8000_0000,
    42,
];

#[test]
fn direct_qword_minmax_matches_forge_interp_natively() {
    type BinFn = unsafe extern "C" fn(*const u64, *const u64, *mut u64);

    let tiers: &[(&str, &str, &str, &str, usize, bool)] = &[
        ("sse4.2", "", "v128", "i64x2", 2, true),
        (
            "avx2",
            " target_features \"avx2\"",
            "v256",
            "i64x4",
            4,
            is_x86_feature_detected!("avx2"),
        ),
    ];
    for &(tier, feat, ty, shape, lanes, ok) in tiers {
        if !ok {
            continue;
        }
        for op in ["smin", "smax", "umin", "umax"] {
            let ir = format!(
                r#"
data @a local data align 32 zero 32
data @b local data align 32 zero 32
data @out local data align 32 zero 32
func @kernel(ptr, ptr, ptr) export{feat} {{
block0(pa: ptr, pb: ptr, po: ptr):
  va = load.{ty} notrap pa
  vb = load.{ty} notrap pb
  r = v{op}.{shape} va, vb
  store notrap r, po
  return
}}
func @interp_check(i64, i64, i64, i64, i64, i64, i64, i64) -> i64, i64, i64, i64 export {{
block0(a0: i64, a1: i64, a2: i64, a3: i64, b0: i64, b1: i64, b2: i64, b3: i64):
  pa = symbol_addr @a
  pb = symbol_addr @b
  po = symbol_addr @out
  store a0, pa
  store a1, pa+8
  store a2, pa+16
  store a3, pa+24
  store b0, pb
  store b1, pb+8
  store b2, pb+16
  store b3, pb+24
  call @kernel(pa, pb, po)
  r0 = load.i64 po
  r1 = load.i64 po+8
  r2 = load.i64 po+16
  r3 = load.i64 po+24
  return r0, r1, r2, r3
}}
"#
            );
            let m = parse_module(&ir).unwrap();
            verify_module(&m).unwrap();
            let cf = compile_func(&m, "kernel");
            let f: BinFn = unsafe { jit(&cf) };
            let interp_id = m.decls.func_by_name("interp_check").unwrap();

            for (i, _) in BOUNDARIES.iter().enumerate() {
                for (j, _) in BOUNDARIES.iter().enumerate() {
                    let mut a = [0u64; 4];
                    let mut b = [0u64; 4];
                    for l in 0..lanes {
                        a[l] = BOUNDARIES[(i + l * 3) % BOUNDARIES.len()];
                        b[l] = BOUNDARIES[(j + l * 5) % BOUNDARIES.len()];
                    }
                    let mut out = [0u64; 4];
                    unsafe { f(a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };

                    let args: Vec<Val> = a.iter().chain(&b).map(|&x| Val::i64(x as i64)).collect();
                    let interp = run_outcome(&m, interp_id, &args, 10_000);
                    let interp_vals = interp.result.unwrap();
                    for l in 0..lanes {
                        assert_eq!(
                            out[l],
                            interp_vals[l].as_u64(),
                            "{tier} v{op}.{shape} lane {l} native vs interp mismatch: a={:#x} b={:#x}",
                            a[l],
                            b[l]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn vectorized_i64_minmax_elementwise_and_reduction_loops_match_interp_natively() {
    type MapFn = unsafe extern "C" fn(*const u64, *const u64, *mut u64, i64);
    type RedFn = unsafe extern "C" fn(*const u64, i64, u64) -> u64;

    let tiers: &[(&str, &str, bool, bool)] = &[
        ("sse4.2", "", false, true),
        (
            "avx2",
            " target_features \"avx2\"",
            true,
            is_x86_feature_detected!("avx2"),
        ),
    ];
    let mut buf_a = [0u64; 40];
    let mut buf_b = [0u64; 40];
    for i in 0..40 {
        buf_a[i] = BOUNDARIES[(i * 3 + 1) % BOUNDARIES.len()].wrapping_add((i as u64) << 12);
        buf_b[i] = BOUNDARIES[(i * 7 + 2) % BOUNDARIES.len()].wrapping_sub((i as u64) << 8);
    }
    // Keep exact boundary values in the first 10 lanes too.
    buf_a[..10].copy_from_slice(&BOUNDARIES);
    for i in 0..10 {
        buf_b[i] = BOUNDARIES[(i + 3) % 10];
    }

    let data_bytes = |xs: &[u64]| -> String {
        xs.iter()
            .flat_map(|x| x.to_le_bytes())
            .map(|b| format!("\\{b:02x}"))
            .collect()
    };
    let a_init = data_bytes(&buf_a);
    let b_init = data_bytes(&buf_b);

    for &(tier, feat, want_v256, ok) in tiers {
        if !ok {
            continue;
        }
        for op in ["smin", "smax", "umin", "umax"] {
            for level in [OptLevel::O2, OptLevel::O3] {
                // Elementwise loop.
                let map_ir = format!(
                    r#"
data @a local data align 32 = "{a_init}"
data @b local data align 32 = "{b_init}"
data @out local data align 32 zero 320
func @kernel(ptr, ptr, ptr, i64) export{feat} {{
  noalias_args 0 1 2
block0(pa: ptr, pb: ptr, pc: ptr, n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  aa = iadd pa, off
  ab = iadd pb, off
  ac = iadd pc, off
  x = load.i64 notrap aa
  y = load.i64 notrap ab
  r = {op} x, y
  store notrap r, ac
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  pa = symbol_addr @a
  pb = symbol_addr @b
  pc = symbol_addr @out
  call @kernel(pa, pb, pc, n)
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  p = iadd pc, off
  v = load.i64 p
  mix = imul acc, v
  acc2 = bxor mix, v
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}}
"#
                );
                let (orig, opt) = optimize_x86(&map_ir, "kernel", level);
                let f_opt = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
                assert_eq!(f_opt.uses_v256(), want_v256, "{tier} {level:?} map {op}");

                let map_fn: MapFn = unsafe { jit(&compile_func(&opt, "kernel")) };
                let drv = orig.decls.func_by_name("drive").unwrap();
                for n in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40] {
                    let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
                    let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
                    check_refines(&before, &after).unwrap();

                    let mut out = [0u64; 40];
                    unsafe { map_fn(buf_a.as_ptr(), buf_b.as_ptr(), out.as_mut_ptr(), n) };
                    let mut hash = 0u64;
                    for &v in &out[..n as usize] {
                        hash = hash.wrapping_mul(v) ^ v;
                    }
                    assert_eq!(
                        hash,
                        before.result.unwrap()[0].as_u64(),
                        "{tier} {level:?} map {op} n={n}"
                    );
                }

                // Reduction loop.
                let red_ir = format!(
                    r#"
data @a local data align 32 = "{a_init}"
func @kernel(ptr, i64, i64) -> i64 export{feat} {{
block0(pa: ptr, n: i64, init: i64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  aa = iadd pa, off
  x = load.i64 notrap aa
  next = {op} acc, x
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, next)
block3:
  return acc
}}
func @drive(i64, i64) -> i64 export {{
block0(n: i64, init: i64):
  pa = symbol_addr @a
  r = call @kernel(pa, n, init)
  return r
}}
"#
                );
                let (orig, opt) = optimize_x86(&red_ir, "kernel", level);
                let f_opt = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
                assert_eq!(f_opt.uses_v256(), want_v256, "{tier} {level:?} red {op}");

                let red_fn: RedFn = unsafe { jit(&compile_func(&opt, "kernel")) };
                let drv = orig.decls.func_by_name("drive").unwrap();
                for seed in [0u64, 42, i64::MIN as u64, i64::MAX as u64, u64::MAX] {
                    for n in [0i64, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 40] {
                        let args = [Val::i64(n), Val::i64(seed as i64)];
                        let before = run_outcome(&orig, drv, &args, 200_000);
                        let after = run_outcome(&opt, drv, &args, 200_000);
                        check_refines(&before, &after).unwrap();

                        let got = unsafe { red_fn(buf_a.as_ptr(), n, seed) };
                        assert_eq!(
                            got,
                            before.result.unwrap()[0].as_u64(),
                            "{tier} {level:?} red {op} n={n} seed={seed:#x}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn conditional_store_projection_vectorizes_and_matches_interp_natively_on_x86_64() {
    type ProjFn = unsafe extern "C" fn(*mut u32, i64, i64, f64);

    let tiers: &[(&str, &str, bool)] = &[
        ("sse4.2", "", true),
        (
            "avx2",
            " target_features \"avx2\"",
            is_x86_feature_detected!("avx2"),
        ),
    ];
    for &(tier, feat, ok) in tiers {
        if !ok {
            continue;
        }
        for div in ["fdiv scale, x", "fdiv x, scale"] {
            let ir = format!(
                r#"
data @pixels local data align 16 zero 128
func @kernel(ptr, i64, i64, f64) export{feat} {{
block0(base: ptr, n: i64, start: i64, scale: f64):
  four = iconst.i64 4
  len = imul n, four
  end = iadd base, len
  one = iconst.i64 1
  limit = fconst.f64 0x4010000000000000
  jump block1(base, start)
block1(ptr: i64, k: i64):
  cursor = nonnull.i64 ptr
  done = icmp eq end, cursor
  brif done, block5, block2
block2:
  next = iadd cursor, four
  inc = iadd k, one
  coord = iadd k, one
  x = utof.f64 coord
  u = {div}
  zero = fconst.f64 0x0
  inside = fcmp le zero, u
  brif inside, block3, block1(next, inc)
block3:
  ok = fcmp lt u, limit
  brif ok, block4, block1(next, inc)
block4:
  sx = fmul u, limit
  a = ftou_sat.i32 sx
  bias = iconst.i32 42
  pixel = iadd a, bias
  store aligned pixel, ptr
  jump block1(next, inc)
block5:
  return
}}
func @drive(i64, i64, f64) -> i64 export {{
block0(n: i64, start: i64, scale: f64):
  base = symbol_addr @pixels
  z = iconst.i64 0
  sentinel = iconst.i32 0x12345678
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  p = iadd base, off
  store sentinel, p
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  call @kernel(base, n, start, scale)
  jump block4(z, z)
block4(j: i64, acc: i64):
  c2 = icmp ult j, n
  brif c2, block5, block6
block5:
  two2 = iconst.i64 2
  off2 = ishl j, two2
  p2 = iadd base, off2
  v = load.i32 p2
  v64 = uext.i64 v
  c131 = iconst.i64 131
  m = imul acc, c131
  acc2 = iadd m, v64
  one2 = iconst.i64 1
  j2 = iadd j, one2
  jump block4(j2, acc2)
block6:
  return acc
}}
"#
            );
            let (orig, opt) = optimize_x86(&ir, "kernel", OptLevel::O3);
            let f_opt = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            assert!(
                f_opt.layout_insts().any(|(_, i)| matches!(
                    f_opt.inst(i),
                    InstData::VBinary {
                        op: BinaryOp::Fdiv,
                        shape: VecShape::F64x2,
                        ..
                    }
                )),
                "{tier} {div}: conditional_stores did not pack F64x2 fdiv:\n{f_opt}"
            );
            let cf = compile_func(&opt, "kernel");
            let proj_fn: ProjFn = unsafe { jit(&cf) };
            let drv = orig.decls.func_by_name("drive").unwrap();

            for n in [0i64, 1, 2, 3, 4, 7, 16, 17] {
                for start in [-2i64, -1, 0, 1, i64::MAX] {
                    for scale in [
                        -1.0f64,
                        -0.0,
                        0.0,
                        1.0,
                        1.25,
                        3.0,
                        4.0,
                        8.0,
                        f64::INFINITY,
                        f64::NAN,
                    ] {
                        let args = [Val::i64(n), Val::i64(start), Val::f64(scale)];
                        let before = run_outcome(&orig, drv, &args, 50_000);
                        let after = run_outcome(&opt, drv, &args, 50_000);
                        check_refines(&before, &after).unwrap();

                        let mut pixels = [0x1234_5678u32; 32];
                        unsafe { proj_fn(pixels.as_mut_ptr(), n, start, scale) };
                        let mut acc = 0u64;
                        for &px in &pixels[..n as usize] {
                            acc = acc.wrapping_mul(131).wrapping_add(u64::from(px));
                        }
                        assert_eq!(
                            acc,
                            before.result.unwrap()[0].as_u64(),
                            "{tier} {div} n={n} start={start} scale={scale}: native mismatch"
                        );
                    }
                }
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
