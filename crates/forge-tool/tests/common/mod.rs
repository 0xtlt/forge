#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

pub const FORGE: &str = env!("CARGO_BIN_EXE_forge");

pub const CI_VARS: &[&str] = &[
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "BUILDKITE",
    "CIRCLECI",
    "JENKINS_URL",
    "TF_BUILD",
    "TRAVIS",
    "BITBUCKET_BUILD_NUMBER",
];

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

pub fn toolchain_cargo() -> PathBuf {
    std::env::var_os("CARGO").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO")))
}

pub fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let exe = if cfg!(windows) { "rustc.exe" } else { "rustc" };
    let sibling = toolchain_cargo().parent().map(|d| d.join(exe));
    match sibling {
        Some(p) if p.is_file() => p,
        _ => PathBuf::from(exe),
    }
}

pub fn find_matching_backend() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let plugin_name = if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else if cfg!(windows) {
        "rustc_codegen_forge.dll"
    } else {
        "librustc_codegen_forge.so"
    };
    let out = Command::new(toolchain_rustc()).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let current = String::from_utf8_lossy(&out.stdout);
    fn field<'a>(s: &'a str, name: &str) -> Option<&'a str> {
        s.lines().find_map(|l| l.strip_prefix(name)).map(str::trim)
    }
    let matches_rustc = |candidate: &Path| -> bool {
        let Ok(recorded) = fs::read_to_string(candidate.with_extension("rustc-version")) else {
            return false;
        };
        candidate.is_file()
            && ["commit-hash: ", "host: "]
                .into_iter()
                .all(|k| field(&recorded, k).is_some() && field(&recorded, k) == field(&current, k))
    };
    let backend_dir = PathBuf::from(home).join(".forge/backend");
    let direct = backend_dir.join(plugin_name);
    if matches_rustc(&direct) {
        return Some(direct);
    }
    for entry in fs::read_dir(&backend_dir).ok()?.flatten() {
        let candidate = entry.path().join(plugin_name);
        if matches_rustc(&candidate) {
            return Some(candidate);
        }
    }
    None
}

pub fn clean_env(cmd: &mut Command) {
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy().into_owned();
        let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
        if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
            cmd.env_remove(name);
        }
    }
    for name in CI_VARS {
        cmd.env_remove(name);
    }
}

pub fn forge_cmd(home: &Path, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut cmd = Command::new(FORGE);
    clean_env(&mut cmd);
    cmd.args(args)
        .current_dir(cwd)
        .env("FORGE_HOME", home)
        .env("CARGO_HOME", home.join("cargo-home"))
        .env("FORGE_CARGO", toolchain_cargo())
        .env("FORGE_RUSTC", toolchain_rustc())
        .env("CARGO_NET_OFFLINE", "true")
        .envs(env.iter().copied());
    cmd
}

pub fn run_forge(home: &Path, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    forge_cmd(home, cwd, args, env).output().unwrap()
}

pub fn combined(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

pub fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

pub fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

pub struct Sandbox(pub PathBuf);

impl Sandbox {
    pub fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("forge-it-{}-{}-{tag}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn new_canon(tag: &str) -> Self {
        let mut sb = Self::new(tag);
        if let Ok(canon) = sb.0.canonicalize() {
            sb.0 = canon;
        }
        sb
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    pub fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.0.join(rel)
    }

    pub fn home(&self) -> PathBuf {
        let h = self.0.join("home");
        fs::create_dir_all(&h).unwrap();
        h
    }

    pub fn write(&self, rel: impl AsRef<Path>, content: impl AsRef<[u8]>) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
        p
    }

    pub fn write_files(&self, base: impl AsRef<Path>, files: &[(&str, &str)]) -> PathBuf {
        let root = self.0.join(base);
        for (rel, content) in files {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, content).unwrap();
        }
        root
    }

    pub fn write_crate(&self, rel: impl AsRef<Path>, name: &str, src_rel: &str, src: &str, extra_toml: &str) -> PathBuf {
        let dir = self.0.join(rel);
        let toml = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{extra_toml}");
        self.write(dir.join("Cargo.toml"), toml);
        self.write(dir.join(src_rel), src);
        dir
    }

    pub fn forge_cmd(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Command {
        forge_cmd(&self.home(), cwd, args, env)
    }

    pub fn run_forge(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        self.forge_cmd(cwd, args, env).output().unwrap()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write an executable file via a short-lived child process so the Rust test
/// runner never holds a writable fd to it (avoids Linux ETXTBSY on concurrent fork).
#[cfg(unix)]
pub fn write_executable(path: &Path, content: &str) {
    use std::io::Write;
    use std::process::Stdio;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).unwrap();
    }
    let mut child = Command::new("/bin/sh")
        .args([
            "-c",
            "case \"$1\" in /*) dst=\"$1\" ;; *) dst=\"./$1\" ;; esac; tmp=\"$dst.$$.tmp\"; cat > \"$tmp\" && chmod 755 \"$tmp\" && mv -f \"$tmp\" \"$dst\" || { rm -f \"$tmp\"; exit 1; }",
            "_",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(content.as_bytes()).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "failed to write executable {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[cfg(unix)]
pub fn fake_script(path: &Path, body: &str) {
    write_executable(path, &format!("#!/bin/sh\n{body}\n"));
}
