#![allow(dead_code)]

use std::io::Write;
use std::process::{Command, Stdio};

use forge_aarch64::abi::Platform;
use forge_aarch64::emit::{EmitCtx, finish};
use forge_aarch64::inst::*;
use forge_aarch64::lower::{Lower, LowerCtx, MBlock};
use forge_aarch64::regs::{reg_env, x, xr, zr};
use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, Triple};
use forge_ir::parse::parse_module;
use forge_ir::{DebugFunc, DebugInfo, DebugTypeKind, DebugVar};
use object::{Object, ObjectSection};

pub const DARWIN: &str = "aarch64-apple-darwin";
pub const LINUX: &str = "aarch64-unknown-linux-gnu";
pub const WIN_ARM64: &str = "aarch64-pc-windows-msvc";
pub const TARGETS: [&str; 3] = [DARWIN, LINUX, WIN_ARM64];
pub const RET_WORD: u32 = 0xd65f_03c0;
pub const RET: MInst = MInst::Ret { info: 0 };
pub const CONDS: [Cond; 14] = [
    Cond::Eq, Cond::Ne, Cond::Hs, Cond::Lo, Cond::Mi, Cond::Pl, Cond::Vs,
    Cond::Vc, Cond::Hi, Cond::Ls, Cond::Ge, Cond::Lt, Cond::Gt, Cond::Le,
];

pub fn words_of(code: &[u8]) -> Vec<u32> {
    assert_eq!(code.len() % 4, 0);
    code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

pub fn words(cf: &CompiledFunction) -> Vec<u32> {
    words_of(&cf.code)
}

pub fn compile_mod(m: &forge_ir::Module, triple: &str, name: Option<&str>, fast: bool) -> Result<CompiledFunction, CodegenError> {
    let f = match name {
        Some(n) => m.body(m.decls.func_by_name(n).unwrap()).unwrap(),
        None => m.defined_funcs().next().unwrap().1,
    };
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    ctx.fast = fast;
    isa.compile_function(&m.decls, f, &mut ctx)
}

pub fn compile_cf(triple: &str, ir: &str, name: &str) -> CompiledFunction {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    compile_mod(&m, triple, Some(name), false).unwrap_or_else(|e| panic!("{triple} {name}: {e:?}\n{ir}"))
}

pub fn compile_cf_verified(triple: &str, ir: &str, name: Option<&str>) -> Result<CompiledFunction, String> {
    let m = parse_module(ir).map_err(|e| format!("parse: {e}"))?;
    forge_ir::verify::verify_module(&m).map_err(|e| format!("verify: {e}"))?;
    compile_mod(&m, triple, name, false).map_err(|e| format!("{e:?}"))
}

pub fn compile(ir: &str) -> Vec<u32> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let cf = compile_mod(&m, DARWIN, None, false).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(cf.relocs.is_empty(), "the code must run as it is: {ir}");
    words(&cf)
}

pub fn compile_allow_relocs(ir: &str) -> Vec<u32> {
    compile_triple(DARWIN, ir)
}

pub fn compile_triple(triple: &str, ir: &str) -> Vec<u32> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    words(&compile_mod(&m, triple, None, false).unwrap_or_else(|e| panic!("{triple}: {e:?}\n{ir}")))
}

pub fn lower_ctx(src: &str, platform: Platform, dotprod: bool, fast: bool) -> Result<LowerCtx, CodegenError> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    c.fast = fast;
    Lower { f, decls: &m.decls, c: &mut c, platform, lse: true, crc: true, dotprod, fp16: true, x18: false, cur_block: 0 }.run()?;
    Ok(c)
}

pub fn lower_with(src: &str, platform: Platform, dotprod: bool, fast: bool) -> Vec<MInst> {
    std::mem::take(&mut lower_ctx(src, platform, dotprod, fast).unwrap().insts)
}

pub fn lower(src: &str) -> Vec<MInst> {
    lower_with(src, Platform::Darwin, false, false)
}

pub fn lower_dp(src: &str) -> Vec<MInst> {
    lower_with(src, Platform::Darwin, true, false)
}

pub fn emit(blocks: &[&[MInst]]) -> Vec<u32> {
    let module = parse_module("func @f(i64) -> i64 export {\nblock0(a: i64):\n  return a\n}\n").unwrap();
    let (_, f) = module.defined_funcs().next().unwrap();
    let mut lc = LowerCtx::default();
    lc.call_infos.push(CallInfo { uses: forge_codegen::PRegSet::EMPTY.with(x(0)), ..Default::default() });
    for (id, block) in blocks.iter().enumerate() {
        let start = lc.insts.len() as u32;
        lc.insts.extend_from_slice(block);
        lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        lc.emit_seq.push(id as u32);
    }
    lc.num_mblock_ids = blocks.len() as u32;
    let cf = finish(&mut lc, &mut EmitCtx::default(), &reg_env(false), f, &module.decls).unwrap();
    words(&cf)
}

pub fn assemble_for(triple: &str, asm: &str) -> Option<Vec<u32>> {
    let compiler = if cfg!(target_os = "macos") { "cc" } else { "clang" };
    let mut child = match Command::new(compiler)
        .args(["-target", triple, "-c", "-x", "assembler", "-march=armv8.2-a+lse+dotprod", "-", "-o", "-"])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("cannot run {compiler}: {e}"),
    };
    let mut stdin = child.stdin.take().unwrap();
    let out = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(asm.as_bytes()));
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{triple} assembler failed:\n{}", String::from_utf8_lossy(&out.stderr));
        writer.join().unwrap().unwrap();
        out
    });
    let file = object::File::parse(out.stdout.as_slice()).unwrap();
    let text = file.section_by_name(if triple.contains("darwin") { "__text" } else { ".text" }).unwrap();
    Some(words_of(text.data().unwrap()))
}

pub fn assemble(asm: &str) -> Option<Vec<u32>> {
    assemble_for("arm64-apple-darwin", asm)
}

pub fn check_assembly(w: &[u32], asm: &str) {
    assert_eq!(w.len(), asm.lines().count(), "{asm}\n{w:08x?}");
    if let Some(expected) = assemble(asm) {
        assert_eq!(w, expected, "{asm}\n{w:08x?}");
    }
}

pub fn check_emission(blocks: &[&[MInst]], asm: &str) {
    check_assembly(&emit(blocks), asm);
}

pub fn attach_debug_vars(m: &mut forge_ir::Module, func_name: &str, slots: &[u32]) {
    let fid = m.decls.func_by_name(func_name).unwrap();
    let dbg = m.decls.debug.get_or_insert_with(|| {
        Box::new(DebugInfo { producer: "test".into(), name: "u".into(), comp_dir: "/".into(), files: vec!["t.rs".into()], ..Default::default() })
    });
    dbg.funcs.push(DebugFunc { func: fid, name: func_name.into(), linkage_name: func_name.into(), file: 0, line: 1 });
    for &s in slots {
        dbg.vars.push(DebugVar {
            func: fid, name: format!("v{s}"), type_name: "i64".into(), type_size: 8,
            type_kind: DebugTypeKind::Signed, file: 0, line: 2, arg: s == 0, slot: Some(s), offset: 0,
        });
    }
    dbg.vars.sort_by_key(|v| v.func);
}

pub const CLOBBER_VREGS_C: &str = r#"void use(uint64_t x) {
  (void)x;
  __asm__ volatile("movi v0.16b, #0xa5\n movi v1.16b, #0xa5\n movi v2.16b, #0xa5\n movi v3.16b, #0xa5\n movi v4.16b, #0xa5\n movi v5.16b, #0xa5\n movi v6.16b, #0xa5\n movi v7.16b, #0xa5\n movi v16.16b, #0xa5\n movi v17.16b, #0xa5\n movi v18.16b, #0xa5\n movi v19.16b, #0xa5\n movi v20.16b, #0xa5\n movi v21.16b, #0xa5\n movi v22.16b, #0xa5\n movi v23.16b, #0xa5\n movi v24.16b, #0xa5\n movi v25.16b, #0xa5\n movi v26.16b, #0xa5\n movi v27.16b, #0xa5\n movi v28.16b, #0xa5\n movi v29.16b, #0xa5\n movi v30.16b, #0xa5\n movi v31.16b, #0xa5"
    ::: "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
}"#;

/// Links compiled AArch64 functions with a C driver and runs the binary (AArch64 only).
#[cfg(target_arch = "aarch64")]
pub fn run_c_asm(tag: &str, funcs: &[(String, CompiledFunction)], c_src: &str, call_sym: Option<&str>) {
    use std::fmt::Write as _;
    struct Guard(std::path::PathBuf);
    impl Drop for Guard { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let pfx = if cfg!(target_os = "macos") { "_" } else { "" };
    let mut asm = String::from(".text\n");
    for (name, cf) in funcs {
        writeln!(asm, ".p2align {}\n.globl {pfx}{name}\n{pfx}{name}:", cf.align.trailing_zeros().max(2)).unwrap();
        for (i, w) in words(cf).into_iter().enumerate() {
            match cf.relocs.iter().find(|r| r.offset as usize == 4 * i) {
                Some(_) => writeln!(asm, "bl {pfx}{}", call_sym.expect("unexpected reloc")).unwrap(),
                None => writeln!(asm, ".long 0x{w:08x}").unwrap(),
            }
        }
    }
    let dir = Guard(std::env::temp_dir().join(format!("forge-a64-{tag}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();
    std::fs::write(dir.0.join("code.s"), asm).unwrap();
    std::fs::write(dir.0.join("test.c"), c_src).unwrap();
    let cc = Command::new("cc").current_dir(&dir.0).args(["-w", "code.s", "test.c", "-o", "test"]).output().unwrap();
    assert!(cc.status.success(), "cc failed:\n{}", String::from_utf8_lossy(&cc.stderr));
    let out = Command::new(dir.0.join("test")).output().unwrap();
    assert!(out.status.success(), "{}\n{}{}", out.status, String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}

#[cfg(not(target_arch = "aarch64"))]
pub fn run_c_asm(_: &str, _: &[(String, CompiledFunction)], _: &str, _: Option<&str>) {}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
pub struct Jit {
    pub ptr: *mut u8,
    len: usize,
}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
impl Jit {
    pub fn new(words: &[u32]) -> Self {
        use std::ffi::c_void;
        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            #[cfg(target_os = "macos")] fn pthread_jit_write_protect_np(enabled: i32);
            #[cfg(target_os = "macos")] fn sys_icache_invalidate(start: *mut c_void, len: usize);
            #[cfg(target_os = "linux")] fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }
        let byte_len = words.len() * 4;
        let len = byte_len.max(1).next_multiple_of(65536);
        #[cfg(target_os = "macos")]
        unsafe {
            let ptr = mmap(std::ptr::null_mut(), len, 1 | 2 | 4, 0x0002 | 0x1000 | 0x0800, -1, 0);
            assert!(!ptr.is_null() && ptr as isize != -1, "mmap failed");
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, ptr as *mut u8, byte_len);
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(ptr, byte_len);
            Self { ptr: ptr as *mut u8, len }
        }
        #[cfg(target_os = "linux")]
        unsafe {
            let ptr = mmap(std::ptr::null_mut(), len, 1 | 2, 0x02 | 0x20, -1, 0);
            assert!(!ptr.is_null() && ptr as isize != -1, "mmap failed");
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, ptr as *mut u8, byte_len);
            assert_eq!(mprotect(ptr, len, 1 | 4), 0, "mprotect failed");
            let (mut p, end) = (ptr as usize, ptr as usize + byte_len);
            while p < end { std::arch::asm!("dc cvau, {p}", p = in(reg) p, options(nostack, preserves_flags)); p += 4; }
            std::arch::asm!("dsb ish", options(nostack, preserves_flags));
            p = ptr as usize;
            while p < end { std::arch::asm!("ic ivau, {p}", p = in(reg) p, options(nostack, preserves_flags)); p += 4; }
            std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
            Self { ptr: ptr as *mut u8, len }
        }
    }

    pub fn call(&self, args: [u64; 4]) -> u64 {
        let f: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(self.ptr) };
        f(args[0], args[1], args[2], args[3])
    }
}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
impl Drop for Jit {
    fn drop(&mut self) {
        unsafe extern "C" { fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32; }
        unsafe { munmap(self.ptr as *mut _, self.len) };
    }
}

pub fn jit_run(w: &[u32], cases: impl IntoIterator<Item = ([u64; 4], u64)>) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let jit = Jit::new(w);
        for (args, want) in cases {
            assert_eq!(jit.call(args), want, "{args:x?}: {w:08x?}");
        }
    }
    let _ = (w, cases);
}

pub fn jit_check_inputs(w: &[u32], model: impl Fn([u64; 4]) -> u64) {
    jit_run(w, inputs().into_iter().map(|a| (a, model(a))));
}

// Instruction-word predicates & counters
pub fn count(w: &[u32], f: impl Fn(u32) -> bool) -> usize { w.iter().filter(|&&w| f(w)).count() }
pub fn is_b(w: u32) -> bool { w & 0xfc00_0000 == 0x1400_0000 }
pub fn is_bcond(w: u32) -> bool { w & 0xff00_0010 == 0x5400_0000 }
pub fn is_cbz(w: u32) -> bool { w & 0x7e00_0000 == 0x3400_0000 }
pub fn is_tbz(w: u32) -> bool { w & 0x7e00_0000 == 0x3600_0000 }
pub fn tested_bit(w: u32) -> Option<u32> { is_tbz(w).then_some(((w >> 31) << 5) | ((w >> 19) & 31)) }
pub fn is_csel(w: u32) -> bool { w & 0x1fe0_0000 == 0x1a80_0000 }
pub fn is_ccmp(w: u32) -> bool { w & 0x3fe0_0410 == 0x3a40_0000 }
pub fn is_uxtb(w: u32) -> bool { w & 0xffff_fc00 == 0x5300_1c00 }
pub fn is_uxth(w: u32) -> bool { w & 0xffff_fc00 == 0x5300_3c00 }
pub fn is_and_imm(w: u32) -> bool { w & 0x7f80_0000 == 0x1200_0000 }
pub fn is_tst_imm(w: u32) -> bool { w & 0x7f80_001f == 0x7200_001f }
pub fn is_bitfield(w: u32) -> bool { w & 0x1f80_0000 == 0x1300_0000 }
pub fn is_br(w: u32) -> bool { w & 0xffff_fc1f == 0xd61f_0000 }
pub fn is_blr(w: u32) -> bool { w & 0xffff_fc1f == 0xd63f_0000 }
pub fn is_zero_vector(w: u32) -> bool { matches!(w & !31, 0x6f00_e400 | 0x4f00_e400) }
pub fn is_stp_xzr(w: u32) -> bool { w & 0x7fc0_7c1f == 0x2900_7c1f && w >> 31 == 1 }
pub fn is_stp_q(w: u32) -> bool { w & 0xffc0_0000 == 0xad00_0000 }

pub fn zero_store_bytes(w: u32) -> Option<u32> {
    if w & 31 != 31 { return None; }
    if w & 0x3fc0_0000 == 0x3900_0000 || w & 0x3fe0_0c00 == 0x3800_0000 { return Some(1 << (w >> 30)); }
    if w & 0x7fc0_0000 == 0x2900_0000 && (w >> 10) & 31 == 31 { return Some(if w >> 31 == 1 { 16 } else { 8 }); }
    None
}

pub fn zero_stores(w: &[u32]) -> Vec<u32> { w.iter().filter_map(|&w| zero_store_bytes(w)).collect() }

// MInst builders & condition model for CFG/guard tests
pub fn cmp(n: u8, m: u8) -> MInst { MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(n), rm: xr(m) } }
pub fn cmp_imm(n: u8, imm: u16) -> MInst { MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(n), imm, lsl12: false } }
pub fn add_imm(d: u8, n: u8, imm: u16) -> MInst { MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), imm, lsl12: false } }
pub fn br(c: Cond, taken: u32, not_taken: u32) -> MInst { MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken } }
pub fn mov(d: u8, s: u8) -> MInst { MInst::Mov { rd: xr(d), rm: xr(s) } }
pub fn add(d: u8, n: u8, m: u8) -> MInst { MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), rm: xr(m) } }
pub fn jump(target: u32) -> MInst { MInst::Jump { target } }
pub fn raw(enc: u32) -> MInst { MInst::Raw { enc, regs: [xr(0); 4], shifts: [0; 4], n: 0, ndef: 0, tied: 0 } }

pub fn holds(c: Cond, a: u64, b: u64) -> bool {
    let r = a.wrapping_sub(b);
    let (n, z, cf, v) = ((r as i64) < 0, r == 0, a >= b, (a as i64).checked_sub(b as i64).is_none());
    match c {
        Cond::Eq => z, Cond::Ne => !z, Cond::Hs => cf, Cond::Lo => !cf,
        Cond::Mi => n, Cond::Pl => !n, Cond::Vs => v, Cond::Vc => !v,
        Cond::Hi => cf && !z, Cond::Ls => !(cf && !z),
        Cond::Ge => n == v, Cond::Lt => n != v,
        Cond::Gt => !z && n == v, Cond::Le => !(!z && n == v), Cond::Al => true,
    }
}

pub fn inputs() -> Vec<[u64; 4]> {
    let edge = [0u64, 1, 2, 3, 5, 7, 0x7fff_fffe, 0x7fff_ffff_ffff_fffe, 0x7fff_ffff_ffff_ffff, u64::MAX - 1, u64::MAX];
    let mut v = Vec::new();
    for &i in &edge {
        for d in [0u64, 1, 2, 3] {
            for &n in &edge {
                v.push([i, n, i.wrapping_add(d), 1]);
                v.push([i, i.wrapping_add(d), n, 1]);
            }
        }
    }
    v.push([3, 4, 5, 0]);
    v
}
