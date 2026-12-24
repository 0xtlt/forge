//! Shared helpers for `forge-x86_64` integration tests.
#![allow(dead_code)]

use std::ffi::c_void;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple};
use forge_ir::{DebugFunc, DebugInfo, DebugTypeKind, DebugVar, Module};
use forge_x86_64::X64Isa;
use object::{Object, ObjectSection, ObjectSymbol};

pub const LINUX: &str = "x86_64-unknown-linux-gnu";
pub const DARWIN: &str = "x86_64-apple-darwin";
pub const WIN64_GNU: &str = "x86_64-pc-windows-gnu";
pub const WIN64: &str = "x86_64-pc-windows-msvc";
pub const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

pub fn parse_verify(ir: &str) -> Module {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    m
}

pub fn compile_mod(m: &Module, name: Option<&str>, triple: &str, ctx: &mut CodegenContext) -> Result<CompiledFunction, CodegenError> {
    let (_, f) = m.defined_funcs().find(|(_, f)| name.is_none_or(|n| f.name == n)).expect("function not found in IR");
    X64Isa::new(Triple::parse(triple).unwrap()).compile_function(&m.decls, f, ctx)
}

pub fn compile_mod_fast(m: &Module, name: Option<&str>, triple: &str, fast: bool) -> Result<CompiledFunction, CodegenError> {
    let mut ctx = CodegenContext::default();
    ctx.fast = fast;
    compile_mod(m, name, triple, &mut ctx)
}

pub fn try_compile_named(triple: &str, ir: &str, name: Option<&str>) -> Result<CompiledFunction, CodegenError> {
    compile_mod(&parse_verify(ir), name, triple, &mut CodegenContext::default())
}

pub fn try_compile(triple: &str, ir: &str) -> Result<CompiledFunction, CodegenError> {
    try_compile_named(triple, ir, None)
}

pub fn compile_for(triple: &str, ir: &str) -> CompiledFunction {
    try_compile(triple, ir).unwrap_or_else(|e| panic!("{triple}: {e:?}\n{ir}"))
}

pub fn compile_named(triple: &str, ir: &str, name: &str) -> CompiledFunction {
    try_compile_named(triple, ir, Some(name)).unwrap_or_else(|e| panic!("{triple} @{name}: {e:?}\n{ir}"))
}

pub fn compile(ir: &str) -> CompiledFunction {
    compile_for(LINUX, ir)
}

pub fn compile_noreloc(ir: &str) -> CompiledFunction {
    let cf = compile(ir);
    assert!(cf.relocs.is_empty(), "unexpected relocs: {:?}", cf.relocs);
    cf
}

pub fn compile_module(ir: &str, triple: &str) -> Vec<(String, CompiledFunction)> {
    let m = parse_verify(ir);
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    m.defined_funcs()
        .map(|(_, f)| {
            let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{triple} @{}: {e:?}", f.name));
            (f.name.clone(), cf)
        })
        .collect()
}

/// Code of `cf` followed by its constants, with constant refs resolved.
pub fn image(cf: &CompiledFunction) -> Vec<u8> {
    let mut out = cf.code.clone();
    for c in &cf.constants {
        out.resize(out.len().next_multiple_of(c.align as usize), 0xCC);
        let base = out.len();
        out.extend_from_slice(&c.bytes);
        for &at in &c.refs {
            let at = at as usize;
            assert_eq!(out[at..at + 4], [0; 4], "the displacement is the object writer's to fill in");
            out[at..at + 4].copy_from_slice(&((base - (at + 4)) as i32).to_le_bytes());
        }
    }
    out
}

pub fn has(code: &[u8], needle: &[u8]) -> bool {
    code.windows(needle.len()).any(|w| w == needle)
}

pub fn count(code: &[u8], needle: &[u8]) -> usize {
    code.windows(needle.len()).filter(|w| *w == needle).count()
}

pub fn find(code: &[u8], needle: &[u8]) -> usize {
    code.windows(needle.len()).position(|w| w == needle).unwrap_or_else(|| panic!("{needle:02x?} not in {code:02x?}"))
}

pub fn count_vzeroupper(code: &[u8]) -> usize {
    count(code, &VZEROUPPER)
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ")
}

pub fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

pub fn tmp(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

pub fn clang_asm(target: &str, src: &Path, obj: &Path) -> Option<std::process::Output> {
    Command::new("clang").args([&format!("--target={target}"), "-c", "-x", "assembler"]).arg(src).arg("-o").arg(obj).output().ok()
}

pub fn have_clang_x64() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let (s, o) = (tmp("x64-clang-probe.s"), tmp("x64-clang-probe.o"));
        if std::fs::write(&s, ".intel_syntax noprefix\n.text\n\tnop\n").is_err() {
            return false;
        }
        let ok = clang_asm(DARWIN, &s, &o).is_some_and(|out| out.status.success());
        let _ = std::fs::remove_file(&s);
        let _ = std::fs::remove_file(&o);
        ok
    })
}

/// Assembles `lines[i]` under symbol `fc_<i>` into a Mach-O `.o` file and returns its path.
pub fn assemble_fc(tag: &str, lines: impl Iterator<Item = String>) -> Option<PathBuf> {
    if !have_clang_x64() {
        return None;
    }
    let (s, o) = (tmp(&format!("x64-fc-{tag}.s")), tmp(&format!("x64-fc-{tag}.o")));
    let mut src = String::from(".intel_syntax noprefix\n.text\n");
    let mut n = 0usize;
    for line in lines {
        writeln!(src, "fc_{n}:").unwrap();
        for st in line.split('\n').filter(|st| !st.is_empty()) {
            writeln!(src, "\t{st}").unwrap();
        }
        n += 1;
    }
    writeln!(src, "fc_{n}:").unwrap();
    std::fs::write(&s, &src).unwrap();
    let out = clang_asm(DARWIN, &s, &o)?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let head: String = err.lines().take(40).collect::<Vec<_>>().join("\n");
        panic!("assembler failed on {}:\n{head}", s.display());
    }
    let _ = std::fs::remove_file(&s);
    Some(o)
}

/// Extracts the bytes between symbols `fc_<i>` and `fc_<i+1>` of a Mach-O object file.
pub fn extract_fc_bytes(obj: &Path, count: usize) -> Vec<Vec<u8>> {
    let data = std::fs::read(obj).unwrap();
    let file = object::File::parse(&*data).unwrap();
    let text = file.section_by_name("__text").unwrap();
    let bytes = text.data().unwrap();
    let mut start = vec![usize::MAX; count + 1];
    for sym in file.symbols() {
        let Ok(name) = sym.name() else { continue };
        if let Some(i) = name.trim_start_matches('_').strip_prefix("fc_").and_then(|n| n.parse::<usize>().ok()) {
            start[i] = (sym.address() - text.address()) as usize;
        }
    }
    assert!(start.iter().all(|&a| a != usize::MAX), "missing case symbols in {}", obj.display());
    (0..count).map(|i| bytes[start[i]..start[i + 1]].to_vec()).collect()
}

/// Finds `llvm-objdump` via `$LLVM_OBJDUMP`, `PATH`, or the rustc sysroot `llvm-tools`.
pub fn llvm_objdump() -> Option<PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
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
    })
    .clone()
}

fn wrap_code_obj(tag: &str, target: &str, code: &[u8]) -> Option<PathBuf> {
    let (s, o) = (tmp(&format!("x64-dis-{tag}.s")), tmp(&format!("x64-dis-{tag}.o")));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = clang_asm(target, &s, &o);
    let _ = std::fs::remove_file(&s);
    if !cc.is_some_and(|c| c.status.success()) {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    Some(o)
}

/// Disassembles `code` with system `objdump` (AT&T if `!intel`, Intel if `intel`).
pub fn disasm_objdump(tag: &str, code: &[u8], intel: bool) -> Option<String> {
    let o = wrap_code_obj(tag, if intel { LINUX } else { DARWIN }, code)?;
    let mut cmd = Command::new("objdump");
    cmd.arg("-d");
    if intel {
        cmd.args(["-M", "intel"]);
    }
    let od = cmd.arg(&o).output().ok();
    let _ = std::fs::remove_file(&o);
    let od = od?;
    od.status.success().then(|| String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

pub struct DisLine {
    pub addr: u64,
    pub bytes: Vec<u8>,
    pub text: String,
}

/// Disassembles `code` with `llvm-objdump` (Intel syntax, full AVX-512 features).
pub fn disasm_llvm(tag: &str, code: &[u8]) -> Option<Vec<DisLine>> {
    let od = llvm_objdump()?;
    let o = wrap_code_obj(tag, LINUX, code)?;
    let out = Command::new(od)
        .args(["-d", "--x86-asm-syntax=intel", "--mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512ifma,+avx512bf16,+vpclmulqdq"])
        .arg(&o)
        .output()
        .expect("llvm-objdump ran a moment ago");
    let _ = std::fs::remove_file(&o);
    assert!(out.status.success(), "llvm-objdump failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
    let mut lines = Vec::new();
    for line in text.lines() {
        let Some((addr, rest)) = line.split_once(':') else { continue };
        let Ok(addr) = u64::from_str_radix(addr.trim(), 16) else { continue };
        let (raw, inst) = rest.split_once('\t').unwrap_or((rest, ""));
        let bytes: Vec<u8> = raw.split_whitespace().map_while(|b| u8::from_str_radix(b, 16).ok()).collect();
        let inst = inst.split('#').next().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
        lines.push(DisLine { addr, bytes, text: inst });
    }
    Some(lines)
}

/// Compiles & runs SysV x86-64 functions `f0..fn` alongside `c_main` (expects stdout `"ok\n"`).
pub fn run_c_asm(name: &str, funcs: &[&CompiledFunction], c_main: &str, extra_flags: &[&str]) {
    let apple = cfg!(target_vendor = "apple");
    let runs = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || (apple && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success()));
    if !runs {
        eprintln!("x86-64 programs do not run here: {name} only compiled");
        return;
    }
    let p = if apple { "_" } else { "" };
    let mut asm = String::from(".text\n");
    for (i, f) in funcs.iter().enumerate() {
        assert!(f.relocs.is_empty() && f.align.is_power_of_two());
        let bytes: Vec<_> = image(f).iter().map(|b| b.to_string()).collect();
        let p2 = f.align.max(16).trailing_zeros();
        writeln!(asm, ".globl {p}f{i}\n.p2align {p2}\n{p}f{i}: .byte {}\n{p}f{i}_end:\n.globl {p}f{i}_end", bytes.join(",")).unwrap();
    }
    let [s, c, exe] = ["s", "c", "exe"].map(|e| tmp(&format!("x64-run-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&c, c_main).unwrap();
    let mut cc = Command::new("cc");
    if apple {
        cc.args(["-arch", "x86_64"]);
    }
    let built = cc.args(extra_flags).arg("-w").arg(&s).arg(&c).arg("-o").arg(&exe).output().unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = if apple { Command::new("arch").arg("-x86_64").arg(&exe).output() } else { Command::new(&exe).output() }.unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    for f in [s, c, exe] {
        let _ = std::fs::remove_file(f);
    }
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
}

pub fn attach_debug_vars(m: &mut Module, func_name: &str, slots: &[u32]) {
    let fid = m.decls.func_by_name(func_name).unwrap();
    let dbg = m.decls.debug.get_or_insert_with(|| {
        Box::new(DebugInfo {
            producer: "test".into(),
            name: "u".into(),
            comp_dir: "/".into(),
            files: vec!["t.rs".into()],
            ..Default::default()
        })
    });
    dbg.funcs.push(DebugFunc { func: fid, name: func_name.into(), linkage_name: func_name.into(), file: 0, line: 1 });
    for &s in slots {
        dbg.vars.push(DebugVar {
            func: fid,
            name: format!("v{s}"),
            type_name: "i64".into(),
            type_size: 8,
            type_kind: DebugTypeKind::Signed,
            file: 0,
            line: 2,
            arg: s == 0,
            slot: Some(s),
            offset: 0,
        });
    }
    dbg.vars.sort_by_key(|v| v.func);
}

/// Allocates an executable copy of `code` (lives until process exit).
pub fn executable(code: &[u8]) -> *mut c_void {
    let at = pages::new(code.len().max(1));
    // SAFETY: `at` is a fresh private mapping of at least `code.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), at, code.len());
        pages::protect(at, code.len().max(1), pages::READ_EXECUTE);
    }
    at.cast()
}

#[cfg(unix)]
pub mod pages {
    use std::ffi::c_void;
    pub const NO_ACCESS: i32 = 0;
    pub const READ_EXECUTE: i32 = 5;
    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    }
    pub fn new(len: usize) -> *mut u8 {
        let map_anon = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
        let at = unsafe { mmap(std::ptr::null_mut(), len, 3, 2 | map_anon, -1, 0) };
        assert!(at.addr() != usize::MAX, "mmap: {}", std::io::Error::last_os_error());
        at.cast()
    }
    pub unsafe fn protect(at: *mut u8, len: usize, access: i32) {
        assert_eq!(unsafe { mprotect(at.cast(), len, access) }, 0, "mprotect: {}", std::io::Error::last_os_error());
    }
}

#[cfg(windows)]
pub mod pages {
    use std::ffi::c_void;
    pub const NO_ACCESS: u32 = 0x01;
    pub const READ_EXECUTE: u32 = 0x20;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut c_void, len: usize, kind: u32, access: u32) -> *mut c_void;
        fn VirtualProtect(addr: *mut c_void, len: usize, access: u32, old: *mut u32) -> i32;
    }
    pub fn new(len: usize) -> *mut u8 {
        let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x04) };
        assert!(!at.is_null(), "VirtualAlloc: {}", std::io::Error::last_os_error());
        at.cast()
    }
    pub unsafe fn protect(at: *mut u8, len: usize, access: u32) {
        let mut old = 0;
        assert!(unsafe { VirtualProtect(at.cast(), len, access, &mut old) } != 0, "VirtualProtect: {}", std::io::Error::last_os_error());
    }
}
