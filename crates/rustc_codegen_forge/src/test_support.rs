//! Shared test helpers for `rustc_codegen_forge` unit and end-to-end tests.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

pub(crate) fn plugin() -> Option<PathBuf> {
    let lib_name = if cfg!(target_os = "windows") {
        "rustc_codegen_forge.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let found = std::env::var_os("FORGE_BACKEND")
        .map(PathBuf::from)
        .or_else(|| std::env::current_exe().ok()?.ancestors().take(6).map(|d| d.join(lib_name)).find(|p| p.is_file()))
        .or_else(|| Some(workspace_root().join("target-plugin/release").join(lib_name)))
        .filter(|p| p.is_file());
    if found.is_none() { eprintln!("skipped: {lib_name} not built yet"); }
    found
}

pub(crate) fn rustc() -> Command {
    Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
}

/// `rustc` with all `FORGE_*` / `__FORGE_*` environment variables scrubbed.
pub(crate) fn clean_rustc() -> Command {
    let mut cmd = rustc();
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
            cmd.env_remove(k);
        }
    }
    cmd
}

pub(crate) fn forge_rustc(plugin: &Path) -> Command {
    let mut cmd = clean_rustc();
    cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
    cmd
}

pub(crate) fn host_triple() -> String {
    static HOST: OnceLock<String> = OnceLock::new();
    HOST.get_or_init(|| {
        let out = rustc().arg("-vV").output().unwrap();
        String::from_utf8_lossy(&out.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_owned)).unwrap()
    }).clone()
}

pub(crate) fn x86_run_target() -> Option<String> {
    let host = host_triple();
    if host.starts_with("x86_64-") {
        Some(host)
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        Some("x86_64-apple-darwin".to_owned())
    } else {
        eprintln!("skipped: no x86-64 target runs here");
        None
    }
}

pub(crate) struct ScratchDir(pub(crate) PathBuf);

impl ScratchDir {
    pub(crate) fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("forge-test-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    pub(crate) fn path(&self) -> &Path { &self.0 }
    pub(crate) fn join(&self, rel: impl AsRef<Path>) -> PathBuf { self.0.join(rel) }
    pub(crate) fn write(&self, rel: impl AsRef<Path>, content: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() { let _ = std::fs::create_dir_all(parent); }
        std::fs::write(&p, content).unwrap();
        p
    }
    pub(crate) fn exe(&self, stem: &str) -> PathBuf {
        if cfg!(windows) { self.0.join(format!("{stem}.exe")) } else { self.0.join(stem) }
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;
    fn deref(&self) -> &Path { &self.0 }
}

impl AsRef<Path> for ScratchDir {
    fn as_ref(&self) -> &Path { &self.0 }
}

impl Drop for ScratchDir {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

pub(crate) fn run_ok(cmd: &mut Command, label: &str) -> Output {
    let out = cmd.output().unwrap_or_else(|e| panic!("{label}: failed to spawn: {e}"));
    assert!(
        out.status.success(),
        "{label} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status, String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr),
    );
    out
}

pub(crate) fn run_stdout(exe: &Path, args: &[&str], env: &[(&str, &str)]) -> String {
    let mut cmd = Command::new(exe);
    cmd.args(args);
    for &(k, v) in env { cmd.env(k, v); }
    String::from_utf8(run_ok(&mut cmd, &exe.display().to_string()).stdout).unwrap()
}

pub(crate) fn compile_compare_llvm(
    plugin: &Path, dir: &ScratchDir, stem: &str, src: &Path, args: &[&str], env: &[(&str, &str)],
) -> (String, String) {
    let run_one = |backend: Option<&Path>, prefix: &str| {
        let bin = dir.exe(&format!("{prefix}-{stem}"));
        let mut cmd = match backend { Some(p) => forge_rustc(p), None => clean_rustc() };
        cmd.args(args).arg(src).arg("-o").arg(&bin);
        for &(k, v) in env { cmd.env(k, v); }
        run_ok(&mut cmd, &format!("compile {prefix}-{stem}"));
        run_stdout(&bin, &[], &[])
    };
    (run_one(None, "llvm"), run_one(Some(plugin), "forge"))
}

fn has_target_lib(target: &str, prefix: &str) -> bool {
    rustc().args(["--print", "target-libdir", "--target", target]).output().ok()
        .filter(|o| o.status.success())
        .and_then(|o| std::fs::read_dir(String::from_utf8_lossy(&o.stdout).trim()).ok())
        .is_some_and(|d| d.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with(prefix)))
}

pub(crate) fn has_target_std(target: &str) -> bool { has_target_lib(target, "libstd-") }
pub(crate) fn has_target_core(target: &str) -> bool { has_target_lib(target, "libcore-") }

pub(crate) fn rosetta_target() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && has_target_std("x86_64-apple-darwin")
        && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success())
}

pub(crate) fn find_objdump() -> Option<PathBuf> {
    static OBJDUMP: OnceLock<Option<PathBuf>> = OnceLock::new();
    OBJDUMP.get_or_init(|| {
        if let Ok(sysroot) = rustc().args(["--print", "sysroot"]).output() && sysroot.status.success() {
            let bundled = PathBuf::from(String::from_utf8_lossy(&sysroot.stdout).trim())
                .join("lib/rustlib").join(host_triple()).join("bin")
                .join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX));
            if bundled.is_file() { return Some(bundled); }
        }
        ["llvm-objdump", "objdump"].into_iter()
            .find(|name| Command::new(name).arg("--version").output().is_ok_and(|o| o.status.success()))
            .map(PathBuf::from)
    }).clone()
}

pub(crate) fn disasm(path: &Path, extra_args: &[&str]) -> Option<String> {
    let out = Command::new(find_objdump()?).arg("-d").args(extra_args).arg(path).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

pub(crate) fn disasm_intel(path: &Path, extra_args: &[&str]) -> Option<String> {
    let tool = find_objdump()?;
    let mut cmd = Command::new(&tool);
    cmd.arg("-d");
    if tool.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump")) {
        cmd.arg("--x86-asm-syntax=intel");
    } else {
        cmd.args(["-M", "intel"]);
    }
    let out = cmd.args(extra_args).arg(path).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

pub(crate) fn disasm_funcs_lower(asm: &str) -> HashMap<String, String> {
    let mut funcs: HashMap<String, String> = HashMap::new();
    let mut cur: Option<String> = None;
    for line in asm.to_ascii_lowercase().lines() {
        if let Some(name) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')).map(|(_, n)| n) {
            cur = Some(name.trim_start_matches('_').to_owned());
        } else if let Some(ref name) = cur {
            let e = funcs.entry(name.clone()).or_default();
            e.push_str(line);
            e.push('\n');
        }
    }
    funcs
}

pub(crate) fn extract_ir_func(text: &str, name: &str) -> String {
    let needle = format!("func @{name}(");
    let start = text.rfind(&needle).unwrap_or_else(|| panic!("missing IR for `{name}`:\n{text}"));
    let rest = &text[start..];
    rest[..rest.find("\n}").map_or(rest.len(), |i| i + 2)].to_string()
}

pub(crate) fn extract_rlib_objs(rlib: &[u8], normalize_incr: bool) -> Vec<(String, Vec<u8>)> {
    let archive = object::read::archive::ArchiveFile::parse(rlib).unwrap();
    let mut objs = Vec::new();
    for member in archive.members() {
        let member = member.unwrap();
        let name = String::from_utf8_lossy(member.name()).into_owned();
        if name.ends_with(".o") {
            let key = if normalize_incr {
                let mut parts = name.split('.');
                format!("{}.{}", parts.next().unwrap_or(""), parts.next().unwrap_or(""))
            } else {
                name
            };
            objs.push((key, member.data(rlib).unwrap().to_vec()));
        }
    }
    objs.sort_by(|a, b| a.0.cmp(&b.0));
    objs
}
