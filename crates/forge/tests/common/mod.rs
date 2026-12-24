//! Shared helpers for end-to-end tests: compile Forge IR text to an object
//! file, link it with a C/C++ driver using `cc`/`c++`, run, capture output.
//!
//! Cross targets: `FORGE_TEST_TRIPLE`, `FORGE_TEST_CC`, `FORGE_TEST_CXX`,
//! `FORGE_TEST_RUNNER` (see `scripts/linux/test-e2e.sh`).

#![allow(dead_code)]

pub mod win64;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

fn env_command(var: &str, default: &str) -> Command {
    let v = std::env::var(var).unwrap_or_default();
    let mut words = v.split_whitespace();
    let mut c = Command::new(words.next().unwrap_or(default));
    c.args(words);
    c
}

pub fn test_triple() -> String {
    std::env::var("FORGE_TEST_TRIPLE").unwrap_or_else(|_| forge::Triple::host().text)
}

pub fn have_cc() -> bool {
    env_command("FORGE_TEST_CC", "cc").arg("--version").output().is_ok_and(|o| o.status.success())
}

pub fn cc_is_gcc() -> bool {
    static GCC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GCC.get_or_init(|| {
        env_command("FORGE_TEST_CC", "cc")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).contains("clang"))
    })
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

pub fn tmpdir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("forge-e2e");
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub fn test_triple_override() -> Option<String> {
    std::env::var("FORGE_TEST_TRIPLE").ok().filter(|s| !s.is_empty())
}

pub fn options() -> forge::CompileOptions {
    let mut o = forge::CompileOptions::default();
    if let Some(t) = test_triple_override() {
        o.triple = t;
    }
    o
}

pub fn native() -> bool {
    test_triple_override().is_none_or(|t| forge::Triple::parse(&t).is_ok_and(|t| t.arch == forge::Triple::host().arch))
}

pub fn aarch64() -> bool {
    let t = test_triple();
    t.starts_with("aarch64") || t.starts_with("arm64")
}

pub fn cc_target_args() -> Vec<String> {
    match test_triple_override() {
        Some(t) if t.starts_with("x86_64") && t.contains("apple") => vec!["-arch".into(), "x86_64".into()],
        _ => vec![],
    }
}

/// Test target plus x86-64 under Rosetta 2 on Apple Silicon when native.
pub fn run_targets() -> Vec<(String, Vec<String>)> {
    let mut out = vec![(test_triple(), cc_target_args())];
    let host = forge::Triple::host().text;
    if test_triple_override().is_none()
        && host.starts_with("aarch64-apple")
        && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success())
    {
        out.push(("x86_64-apple-darwin".into(), vec!["-arch".into(), "x86_64".into()]));
    }
    out
}

/// Re-executes `test_name` with `FORGE_EXPERIMENTAL_WINDOWS=1` if not already set.
pub fn with_experimental_windows(test_name: &str, f: impl FnOnce()) {
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name])
            .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
            .status()
            .unwrap();
        assert!(status.success(), "{test_name} failed under FORGE_EXPERIMENTAL_WINDOWS=1");
        return;
    }
    f();
}

const X86_NEON_SHIM: &str = "#include <immintrin.h>
typedef __m128i uint8x16_t;
#define vld1q_u8(p) _mm_loadu_si128((const __m128i *)(p))
#define vst1q_u8(p, v) _mm_storeu_si128((__m128i *)(p), (v))
#define vaddq_u8(a, b) _mm_add_epi8((a), (b))
#define vsubq_u8(a, b) _mm_sub_epi8((a), (b))
#define veorq_u8(a, b) _mm_xor_si128((a), (b))
#define vdupq_n_u8(x) _mm_set1_epi8((char)(x))
";

fn port_c(src: &str, triple: &str) -> String {
    if !triple.starts_with("x86_64") || !src.contains("#include <arm_neon.h>") {
        return src.to_string();
    }
    let mut s = src.replace("#include <arm_neon.h>", X86_NEON_SHIM);
    if let Some(a) = s.find("#define CLOBBER_ALL_V() asm volatile(")
        && let Some(len) = s[a..].find("\"memory\")")
    {
        let mut m = String::from("#define CLOBBER_ALL_V() asm volatile(");
        for i in 0..16 {
            m += &format!("\"pcmpeqd %%xmm{i}, %%xmm{i}\\n\" ");
        }
        m += ":::";
        for i in 0..16 {
            m += &format!(" \"xmm{i}\",");
        }
        m += " \"memory\")";
        s.replace_range(a..a + len + "\"memory\")".len(), &m);
    }
    s
}

pub fn compile_ir(ir: &str, opt: forge::OptLevel) -> Vec<u8> {
    compile_ir_with(ir, &forge::CompileOptions { opt_level: opt, verify: true, threads: 1, ..options() })
}

pub fn compile_ir_with(ir: &str, opts: &forge::CompileOptions) -> Vec<u8> {
    let m = forge::ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("parse error: {e}\n{ir}"));
    forge::ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("verify error: {e}\n{ir}"));
    forge::compile_module(m, opts).unwrap_or_else(|e| panic!("compile error: {e}"))
}

pub fn run(name: &str, ir: &str, c_src: &str) -> String {
    run_opt(name, ir, c_src, forge::OptLevel::O0)
}

pub fn run_opt(name: &str, ir: &str, c_src: &str, opt: forge::OptLevel) -> String {
    run_lang(name, ir, c_src, opt, "c")
}

pub fn run_cpp(name: &str, ir: &str, src: &str) -> String {
    run_lang(name, ir, src, forge::OptLevel::O0, "cpp")
}

pub fn run_lang(name: &str, ir: &str, c_src: &str, opt: forge::OptLevel, ext: &str) -> String {
    build_driver(name, ir, c_src, opt, ext).run(&[])
}

pub fn run_opts(name: &str, ir: &str, c_src: &str, opts: &[forge::OptLevel], want: &str) {
    run_opts_lang(name, ir, c_src, opts, "c", want);
}

pub fn run_opts_lang(name: &str, ir: &str, src: &str, opts: &[forge::OptLevel], ext: &str, want: &str) {
    for &opt in opts {
        assert_eq!(run_lang(name, ir, src, opt, ext), want, "{name} {opt:?}");
    }
}

pub struct Driver {
    exe: PathBuf,
    objs: Vec<PathBuf>,
    csrc: PathBuf,
    windows: bool,
}

impl Drop for Driver {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        for path in [&self.exe, &self.csrc].into_iter().chain(&self.objs) {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub fn build_driver(name: &str, ir: &str, c_src: &str, opt: forge::OptLevel, ext: &str) -> Driver {
    link_objects(name, vec![compile_ir(ir, opt)], c_src, ext)
}

pub fn build_driver_for(name: &str, ir: &str, c_src: &str, opts: &forge::CompileOptions, cc_extra: &[&str]) -> Driver {
    link_objects_for(name, vec![compile_ir_with(ir, opts)], c_src, "c", &opts.triple, cc_extra)
}

pub fn run_object(name: &str, object: Vec<u8>, c_src: &str) -> String {
    link_objects(name, vec![object], c_src, "c").run(&[])
}

pub fn link_objects(name: &str, objects: Vec<Vec<u8>>, c_src: &str, ext: &str) -> Driver {
    let args = cc_target_args();
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    link_objects_for(name, objects, c_src, ext, &test_triple(), &refs)
}

pub fn link_objects_for(name: &str, objects: Vec<Vec<u8>>, c_src: &str, ext: &str, triple: &str, cc_extra: &[&str]) -> Driver {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = tmpdir();
    let tag = format!("{name}-{}-{n}", std::process::id());
    let objs: Vec<PathBuf> = (0..objects.len()).map(|i| dir.join(format!("{tag}-{i}.o"))).collect();
    let csrc = dir.join(format!("{tag}.{ext}"));
    let exe = dir.join(format!("{tag}.exe"));
    for (path, object) in objs.iter().zip(objects) {
        std::fs::write(path, object).unwrap();
    }
    std::fs::write(&csrc, port_c(c_src, triple)).unwrap();
    let mut cc = if ext == "c" { env_command("FORGE_TEST_CC", "cc") } else { env_command("FORGE_TEST_CXX", "c++") };
    if ext == "cpp" && triple == "x86_64-pc-windows-gnu" {
        cc.args(["-static-libstdc++", "-static-libgcc"]);
    }
    cc.arg("-I")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/common"))
        .args(cc_extra)
        .args(["-O1", "-w", "-o"])
        .arg(&exe)
        .arg(&csrc)
        .args(&objs);
    if !triple.contains("apple") && !triple.contains("windows") {
        cc.arg("-lm");
    }
    let out = cc.output().expect("running cc");
    if !out.status.success() {
        panic!("link failed for {name}:\n{}\n{}", String::from_utf8_lossy(&out.stderr), disasm_all(&objs));
    }
    Driver { exe, objs, csrc, windows: triple.contains("-windows-") }
}

impl Driver {
    pub fn run_output(&self, args: &[&str], envs: &[(&str, &OsStr)]) -> Output {
        let mut program = if std::env::var_os("FORGE_TEST_RUNNER").is_some() {
            let mut runner = env_command("FORGE_TEST_RUNNER", "env");
            runner.arg(&self.exe);
            runner
        } else {
            Command::new(&self.exe)
        };
        for &(k, v) in envs {
            program.env(k, v);
        }
        program.args(args).output().expect("running test program")
    }

    pub fn run(&self, args: &[&str]) -> String {
        let res = self.run_output(args, &[]);
        if !res.status.success() {
            panic!(
                "{}: program failed ({:?})\nstdout:\n{}\nstderr:\n{}\n{}",
                self.exe.display(),
                res.status,
                String::from_utf8_lossy(&res.stdout),
                String::from_utf8_lossy(&res.stderr),
                disasm_all(&self.objs)
            );
        }
        let out = String::from_utf8(res.stdout).unwrap();
        if self.windows { out.replace("\r\n", "\n") } else { out }
    }
}

pub fn objdump() -> Option<PathBuf> {
    static OBJDUMP: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    OBJDUMP
        .get_or_init(|| {
            sysroot_objdump().or_else(|| {
                let p = PathBuf::from(std::env::var("HOME").ok()?)
                    .join(".rustup/toolchains/nightly-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin/llvm-objdump");
                p.exists().then_some(p)
            }).or_else(|| {
                Command::new("llvm-objdump").arg("--version").output().is_ok_and(|o| o.status.success()).then(|| PathBuf::from("llvm-objdump"))
            })
        })
        .clone()
}

fn sysroot_objdump() -> Option<PathBuf> {
    let out = Command::new("rustc").args(["--print", "sysroot"]).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let sysroot = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    let exe = format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX);
    std::fs::read_dir(sysroot.join("lib/rustlib")).ok()?.filter_map(|e| Some(e.ok()?.path().join("bin").join(&exe))).find(|p| p.is_file())
}

pub fn disasm(obj: &Path) -> String {
    if native() && aarch64() { disasm_any(obj) } else { String::new() }
}

pub fn disasm_any(obj: &Path) -> String {
    match objdump() {
        Some(od) => Command::new(od)
            .args(["-d", "-r", "--no-show-raw-insn"])
            .arg(obj)
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default(),
        None => String::new(),
    }
}

fn disasm_all(objs: &[PathBuf]) -> String {
    objs.iter().map(|obj| disasm_any(obj)).collect()
}

pub fn disasm_ir(ir: &str) -> String {
    disasm_opt(ir, forge::OptLevel::O0)
}

pub fn disasm_opt(ir: &str, opt: forge::OptLevel) -> String {
    if !(native() && aarch64()) {
        return String::new();
    }
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let obj = tmpdir().join(format!("dis-{}-{n}.o", std::process::id()));
    std::fs::write(&obj, compile_ir(ir, opt)).unwrap();
    let out = disasm_any(&obj);
    let _ = std::fs::remove_file(&obj);
    out
}

pub fn disasm_for(ir: &str, triple: &str, opt: forge::OptLevel) -> String {
    if objdump().is_none() {
        return String::new();
    }
    let opts = forge::CompileOptions { triple: triple.into(), opt_level: opt, verify: true, threads: 1, ..Default::default() };
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let obj = tmpdir().join(format!("dis-for-{}-{n}.o", std::process::id()));
    std::fs::write(&obj, compile_ir_with(ir, &opts)).unwrap();
    let out = disasm_any(&obj);
    let _ = std::fs::remove_file(&obj);
    out
}

/// Slice of `dis` containing the instructions of function `name`.
pub fn func_body<'a>(dis: &'a str, name: &str) -> Option<&'a str> {
    let start = dis.find(&format!("<_{name}>:")).or_else(|| dis.find(&format!("<{name}>:")))?;
    let rest = &dis[start..];
    let head = rest.find('\n')?;
    let end = rest[head..].find(">:\n").map_or(rest.len(), |e| head + e);
    Some(&rest[..end])
}

/// Count relocations in sections whose name starts with `sec_prefix` targeting `sym`.
pub fn count_relocs(file: &object::File<'_>, sec_prefix: &str, sym: &str) -> usize {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};
    file.sections()
        .filter(|s| s.name().is_ok_and(|n| n.starts_with(sec_prefix)))
        .flat_map(|s| s.relocations().collect::<Vec<_>>())
        .filter(|(_, r)| matches!(r.target(), RelocationTarget::Symbol(s) if file.symbol_by_index(s).ok().and_then(|s| s.name().ok()) == Some(sym)))
        .count()
}

#[macro_export]
macro_rules! require_cc {
    () => {
        if !common::have_cc() {
            eprintln!("skipping: no C compiler");
            return;
        }
    };
}
