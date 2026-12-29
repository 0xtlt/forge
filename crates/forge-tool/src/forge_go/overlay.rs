//! Go's compiler with Forge's code generation, built once per Go toolchain
//! from that toolchain's own sources.
//!
//! `go build -overlay` compiles `cmd/compile` from the toolchain's GOROOT
//! with a few small insertions at anchored lines and added files
//! (`overlay/*.go`): a hook right before the `lower` pass, which asks
//! Forge's helper ([`super::codegen`]) about each candidate function, and
//! others in the emission of each function's machine code, which emit what it
//! answered. GOROOT itself is only read. The compiler lands in
//! `$FORGE_HOME/go-overlays/<go version>-<key>/compile`, where the key
//! covers the Go version, its GOROOT, the patched sources and Forge's
//! additions: a new toolchain or a new Forge gets its own compiler. A
//! damaged one is built again.
//!
//! Anything unexpected (a Go older than 1.24 or a development build, an
//! anchor that is missing or not unique, a build that fails, a compiler
//! that does not answer as it should) fails closed: `forge go` then runs
//! Go's own compiler. A failed build is not retried for a day.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;

use super::{cached_digest, codegen};

mod arm64;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) mod driver;
mod sdk;

use crate::file_lock::LockedFile;
use crate::hash::Hasher;
use crate::private_tmp::PrivateDir;
pub(super) use sdk::install_compiler;

/// Changes with anything that changes what the overlay builds.
const OVERLAY_VERSION: &str = "forge go overlay 4";
/// The files the overlay adds: their directory, their name and their text.
const ADDED: [(&str, &str, &str); 7] = [
    ("ssa", "forge_overlay.go", include_str!("overlay/ssa_forge.go")),
    ("ssa", "forge_socket_darwin.go", include_str!("overlay/ssa_socket_darwin.go")),
    ("ssa", "forge_check.go", include_str!("overlay/ssa_check.go")),
    ("ssa", "forge_whole.go", include_str!("overlay/ssa_whole.go")),
    ("ssa", "forge_calls.go", include_str!("overlay/ssa_calls.go")),
    ("liveness", "forge_overlay.go", include_str!("overlay/liveness_forge.go")),
    ("ssagen", "forge_overlay.go", include_str!("overlay/ssagen_forge.go")),
];
/// One more file of `ssa`, which differs with the Go version: the set of one
/// register was a number, and then had a type of its own.
const MASK: &str = "forge_mask.go";
const MASKS: [&str; 2] = ["regMask(1) << r", "regMaskAt(r)"];
/// The oldest Go whose compiler the overlay knows: `go1.24`.
const MIN_MINOR: u32 = 24;
/// How long a failed build stays failed.
const RETRY_FAILED: Duration = Duration::from_secs(24 * 3600);
/// The directory of the built compilers, in `FORGE_HOME`.
const DIR: &str = "go-overlays";
const COMPILE: &str = if cfg!(windows) { "compile.exe" } else { "compile" };

/// The files the overlay patches, under `src/cmd/compile/internal`.
const FILES: [&str; 6] = ["ssa/compile.go", "ssa/func.go", "ssa/config.go", "ssa/regalloc.go", "ssagen/ssa.go", "liveness/plive.go"];

/// An insertion between `before` and `after`, which together must occur
/// exactly once in `file`.
struct Patch {
    file: &'static str,
    before: &'static str,
    insert: &'static str,
    after: &'static str,
}

const PATCHES: [Patch; 8] = [
    Patch {
        file: "ssa/compile.go",
        before: "\tfor _, p := range passes {\n",
        insert: "\t\tforgeBeforePass(f, p.name) // forge_overlay.go\n\t\tif !p.required && forgeTrivial(f) { continue }\n",
        after: "\t\tif !f.Config.optimize && !p.required || p.disabled {\n",
    },
    Patch {
        file: "ssa/func.go",
        before: "type Func struct {\n",
        insert: "\tForgeFast *ForgeFast // Forge's verified fast path, if any (forge_overlay.go)\n",
        after: "",
    },
    Patch {
        file: "ssagen/ssa.go",
        before: "",
        insert: "\tforgeEmit(&s, f) // forge_overlay.go\n\n",
        after: "\t// Emit basic blocks\n\tfor i, b := range f.Blocks {\n",
    },
    Patch {
        file: "ssagen/ssa.go",
        before: "",
        insert: "\tforgeEmitTail(&s, f) // forge_overlay.go\n",
        after: "\tif f.Blocks[len(f.Blocks)-1].Kind == ssa.BlockExit {\n",
    },
    Patch {
        file: "ssagen/ssa.go",
        before: "\t\t\t\t// let the backend handle it\n",
        insert: "\t\t\t\tif forgeValue(&s, f, v) { // forge_overlay.go\n\t\t\t\t\tbreak\n\t\t\t\t}\n",
        after: "\t\t\t\tArch.SSAGenValue(&s, v)\n",
    },
    Patch { file: "ssagen/ssa.go", before: "\tdefframe(&s, e, f)\n", insert: "\tforgePlaces(&s, f) // forge_overlay.go\n", after: "" },
    Patch {
        file: "ssa/config.go",
        before: "optimize, softfloat bool) *Config {\n",
        insert: "\tforgeConfig() // forge_whole.go\n",
        after: "\tc := &Config{arch: arch, Types: types}\n",
    },
    Patch {
        file: "liveness/plive.go",
        before: "\t\t\tlv.livenessMap.set(v, objw.StackMapIndex(idx))\n",
        insert: "\t\t\tforgeMaps(lv.f, v, lv.livevars[pos-1], lv.idx, lv.stackMapSet.add) // forge_overlay.go\n",
        after: "",
    },
];

/// What `go env` says about the toolchain a command would use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GoEnv {
    pub goroot: PathBuf,
    pub version: String,
    pub goos: String,
    pub goarch: String,
    pub hostos: String,
    pub hostarch: String,
    pub experiment: String,
}

impl GoEnv {
    /// Ask in the effective working directory, including build -C dir.
    pub(crate) fn query(dir: Option<&str>) -> Result<GoEnv, String> {
        let mut command = Command::new("go");
        if let Some(dir) = dir {
            command.args(["-C", dir]);
        }
        command.args(["env", "-json", "GOROOT", "GOVERSION", "GOOS", "GOARCH", "GOHOSTOS", "GOHOSTARCH", "GOEXPERIMENT"]);
        command.stdin(Stdio::null());
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let local = super::probes::Driver::local(&command);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(hit) = local.as_ref().and_then(super::probes::Driver::read) {
            return Ok(hit);
        }
        let out = command.output().map_err(|e| format!("cannot run `go env`: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(format!("`go env` failed: {}", err.lines().next().unwrap_or("").trim()));
        }
        let result = GoEnv::parse(&out.stdout)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(local) = local
            && out.stderr.is_empty()
        {
            local.keep(&command, &result, &out.stdout);
        }
        Ok(result)
    }

    pub(super) fn parse(json: &[u8]) -> Result<GoEnv, String> {
        let v: Value = serde_json::from_slice(json).map_err(|e| format!("`go env -json`: {e}"))?;
        let get = |name: &str| v.get(name).and_then(Value::as_str).unwrap_or("").to_string();
        let env = GoEnv {
            goroot: PathBuf::from(get("GOROOT")),
            version: get("GOVERSION"),
            goos: get("GOOS"),
            goarch: get("GOARCH"),
            hostos: get("GOHOSTOS"),
            hostarch: get("GOHOSTARCH"),
            experiment: get("GOEXPERIMENT"),
        };
        if !env.goroot.is_absolute() {
            return Err("`go env` has no GOROOT".into());
        }
        Ok(env)
    }

    /// Why Forge cannot compile for this toolchain and target, if it cannot.
    pub(crate) fn unsupported(&self) -> Option<String> {
        match minor(&self.version) {
            None => return Some(format!("{} is not a Go release", self.version)),
            Some(m) if m < MIN_MINOR => return Some(format!("{} is older than go1.{MIN_MINOR}", self.version)),
            Some(_) => {}
        }
        if !matches!(self.goarch.as_str(), "arm64" | "amd64") {
            return Some(format!("GOARCH={} (Forge compiles Go for arm64 and amd64)", self.goarch));
        }
        if !matches!(self.goos.as_str(), "darwin" | "linux") {
            return Some(format!("GOOS={} (Forge compiles Go for darwin and linux)", self.goos));
        }
        if !self.experiment.is_empty() {
            return Some(format!("GOEXPERIMENT={}", self.experiment));
        }
        None
    }
}

/// The minor version of a Go release: 27 for `go1.27.5` or `go1.27rc1`.
fn minor(version: &str) -> Option<u32> {
    let rest = version.strip_prefix("go1.")?;
    let digits = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    let tail = &rest[digits..];
    let release = tail.is_empty() || tail.starts_with('.') || tail.starts_with("rc") || tail.starts_with("beta");
    rest[..digits].parse().ok().filter(|_| release && !version.contains(' '))
}

/// A built compiler.
#[derive(Debug)]
pub(crate) struct Compiler {
    pub path: PathBuf,
    /// Covers the sources it was built from.
    pub key: String,
    /// BLAKE3 of the binary.
    pub digest: String,
    /// How long building it took, when this command built it.
    pub built: Option<Duration>,
    /// Owned until this invocation of go and its cache helper have exited.
    pub bootstrap: Option<PrivateDir>,
    pub installed: bool,
}

/// The patched sources: `(file, patched text)`, or why the sources are not
/// the ones the overlay knows.
fn patch(sources: &[(&'static str, String)]) -> Result<Vec<(&'static str, String)>, String> {
    let mut out = Vec::new();
    for (file, text) in sources {
        let mut text = text.clone();
        for patch in PATCHES.iter().filter(|p| p.file == *file) {
            let anchor = format!("{}{}", patch.before, patch.after);
            let mut found = text.match_indices(&anchor);
            let (Some((at, _)), None) = (found.next(), found.next()) else {
                return Err(format!("{file} does not have the lines the overlay expects exactly once"));
            };
            let at = at + patch.before.len();
            text = format!("{}{}{}", &text[..at], patch.insert, &text[at..]);
        }
        out.push((*file, text));
    }
    Ok(out)
}

/// The compiler for `env`, built if needed into `home`.
pub(crate) fn ensure(env: &GoEnv, home: &Path, trimpath: bool) -> Result<Compiler, String> {
    resolve(env, home, Purpose::Build { trimpath })
}

/// Cache mode can use an existing local driver for dispatch only.
/// Never install a compiler or consult an SDK on its behalf.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) fn register_local_driver() {
    let Ok(home) = std::path::absolute(crate::store::forge_home()) else { return };
    let Ok(entries) = fs::read_dir(home.join(DIR)) else { return };
    if entries.flatten().any(|e| e.path().join(driver::NAME).is_file())
        && let Ok(env) = GoEnv::query(None)
        && env.unsupported().is_none()
    {
        let _ = resolve(&env, &home, Purpose::DriverOnly);
    }
}

#[derive(Clone, Copy)]
enum Purpose {
    Build { trimpath: bool },
    Install,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    DriverOnly,
}

fn resolve(env: &GoEnv, home: &Path, purpose: Purpose) -> Result<Compiler, String> {
    let src = env.goroot.join("src").join("cmd").join("compile").join("internal");
    let mut sources = Vec::new();
    for file in FILES {
        let text = fs::read_to_string(src.join(file)).map_err(|e| format!("cannot read {file}: {e}"))?;
        sources.push((file, text));
    }
    let mut direct = false;
    if let Some(main) = arm64::select(env, &sources) {
        direct = arm64::direct(env, &mut sources);
        sources.push((arm64::MAIN, main));
        arm64::standby(env, &mut sources);
        if let Some(files) = arm64::interfaces(env) {
            sources.extend(files);
        }
    }
    let mask = sources.iter().any(|(file, text)| *file == "ssa/regalloc.go" && text.contains("func regMaskAt("));
    let mask = format!(
        "package ssa\n\nconst forgeMinWork = {}\nconst forgeDirectLeaves = {direct}\n\n// forgeMask is the set of one register.\nfunc forgeMask(r register) regMask {{ return {} }}\n",
        super::general::MIN_WORK,
        MASKS[usize::from(mask)]
    );
    let added: Vec<(&str, &str, &str)> = ADDED.into_iter().chain([("ssa", MASK, mask.as_str())]).collect();
    for (dir, name, _) in &added {
        if src.join(dir).join(name).exists() {
            return Err(format!("GOROOT has a {dir}/{name} already"));
        }
    }
    let mut h = Hasher::derive_key("forge go compiler overlay");
    for field in [OVERLAY_VERSION, &env.version, &env.hostos, &env.hostarch] {
        h.field(field);
    }
    for (dir, name, text) in &added {
        for field in [dir, name, text] {
            h.field(field);
        }
    }
    let native = sources.iter().any(|(file, _)| *file == arm64::MAIN);
    if native {
        h.field("arm64 bootstrap 1");
        for suffix in arm64::OMIT {
            h.field(suffix);
        }
    }
    for (file, text) in &sources {
        h.field(file);
        h.field(text);
    }
    for p in &PATCHES {
        for field in [p.file, p.before, p.insert, p.after] {
            h.field(field);
        }
    }
    // A package can move to another copy of the exact Go distribution.
    // Local compiler builds remain specific to the original GOROOT.
    let recipe = h.hex();
    let root = home.join(DIR);
    let key = if matches!(purpose, Purpose::Install) {
        recipe
    } else {
        if matches!(purpose, Purpose::Build { .. })
            && let Some(compiler) = sdk::discover(env, &recipe, &root)
        {
            return Ok(compiler);
        }
        let mut h = Hasher::derive_key("forge go local overlay");
        h.field(recipe);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if sources.iter().any(|(file, _)| *file == arm64::STANDBY)
            && let Some(driver) = driver::recipe(env)
        {
            h.field(driver);
        }
        h.field(env.goroot.as_os_str().as_encoded_bytes());
        h.hex()
    };
    let name = format!("{}-{}", env.version.replace(|c: char| !c.is_ascii_alphanumeric() && c != '.', "_"), &key[..16]);
    let dir = root.join(&name);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if matches!(purpose, Purpose::DriverOnly) {
        return sdk::local(env, &dir, &key).ok_or_else(|| "no verified local Go driver".into());
    }
    let existing = || {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if native && matches!(purpose, Purpose::Build { .. })
            && let Some(compiler) = sdk::local(env, &dir, &key)
        {
            return Some(compiler);
        }
        ready(&dir, &key)
    };
    if let Some(compiler) = existing() {
        return Ok(compiler);
    }
    let failed = root.join(format!("{name}.failed"));
    if let Some(reason) = recent_failure(&failed) {
        return Err(format!("building Go's compiler failed earlier ({reason}): retried after a day, or once {} is removed", failed.display()));
    }
    // A hit already names the exact input files and patch set. Only a
    // missing compiler needs the anchor checks and the rewritten sources.
    let mut patched = patch(&sources)?;
    if native {
        arm64::specialize(&mut patched)?;
    }
    fs::create_dir_all(&root).map_err(|e| format!("cannot create {}: {e}", root.display()))?;
    let lock = fs::File::options().create(true).truncate(false).write(true).open(root.join(format!("{name}.lock")));
    let _lock = lock.and_then(LockedFile::exclusive).map_err(|e| format!("cannot lock {}: {e}", root.display()))?;
    if let Some(compiler) = existing() {
        return Ok(compiler);
    }
    let started = Instant::now();
    let bootstrap = build(env, &root, &dir, &key, &patched, &added, purpose).inspect_err(|reason| {
        let _ = fs::write(&failed, format!("{reason}\n"));
    })?;
    let _ = fs::remove_file(&failed);
    let compiler = existing().ok_or("the built compiler is missing")?;
    Ok(Compiler { built: Some(started.elapsed()), bootstrap, ..compiler })
}

/// The compiler in `dir`, when one was built there.
fn ready(dir: &Path, key: &str) -> Option<Compiler> {
    let path = dir.join(COMPILE);
    let md = fs::symlink_metadata(&path).ok()?;
    let record = fs::read_to_string(dir.join("compile.blake3")).ok()?;
    let (digest, recorded) = record.trim().split_once(' ')?;
    if !md.is_file() || recorded.parse() != Ok(md.len()) || !crate::store::valid_blob_id(digest) {
        return None;
    }
    let actual = cached_digest(&path, &dir.join("compile.checked")).ok()?;
    (actual == digest).then(|| Compiler { path, key: key.into(), digest: actual, built: None, bootstrap: None, installed: false })
}

/// Why the build failed, when it failed less than a day ago.
fn recent_failure(failed: &Path) -> Option<String> {
    let modified = fs::metadata(failed).and_then(|m| m.modified()).ok()?;
    let age = SystemTime::now().duration_since(modified).unwrap_or_default();
    (age < RETRY_FAILED).then(|| fs::read_to_string(failed).unwrap_or_default().trim().to_string())
}

/// Builds the compiler in a fresh directory of `root` and moves it to `dir`.
fn build(
    env: &GoEnv,
    root: &Path,
    dir: &Path,
    key: &str,
    patched: &[(&'static str, String)],
    files: &[(&str, &str, &str)],
    purpose: Purpose,
) -> Result<Option<PrivateDir>, String> {
    let io = |what: &str, e: io::Error| format!("{what}: {e}");
    let tmp = PrivateDir::new_in(root, "go-overlay").map_err(|e| io("a build directory", e))?;
    let out = tmp.path().join("out");
    let added = out.join("src");
    fs::create_dir_all(&added).map_err(|e| io("a build directory", e))?;
    let src = env.goroot.join("src").join("cmd").join("compile").join("internal");
    let mut replace = serde_json::Map::new();
    let mut add = |goroot_path: PathBuf, name: String, text: &str| -> Result<(), String> {
        let path = added.join(name);
        fs::write(&path, text).map_err(|e| io("the overlay", e))?;
        replace.insert(goroot_path.to_string_lossy().into_owned(), path.to_string_lossy().into_owned().into());
        Ok(())
    };
    for (file, text) in patched {
        if *file == arm64::MAIN {
            add(env.goroot.join("src/cmd/compile/main.go"), "main.go".into(), text)?;
        } else {
            add(src.join(file), file.replace('/', "_"), text)?;
        }
    }
    for (dir, name, text) in files {
        add(src.join(dir).join(name), format!("{dir}_{name}"), text)?;
    }
    let native = patched.iter().any(|(file, _)| *file == arm64::MAIN);
    if native {
        for suffix in arm64::OMIT {
            let path = src.join(format!("ssa/rewrite{suffix}.go"));
            replace.insert(path.to_string_lossy().into_owned(), "".into());
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let standby = patched.iter().any(|(file, _)| *file == arm64::STANDBY);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let before = if standby && matches!(purpose, Purpose::Build { .. }) { sdk::fingerprint(env).ok() } else { None };
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let with_driver = standby && (matches!(purpose, Purpose::Install) || before.is_some()) && driver::prepare(env, &out, &mut replace)?;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let with_driver = false;
    let overlay = out.join("overlay.json");
    fs::write(&overlay, serde_json::json!({ "Replace": replace }).to_string()).map_err(|e| io("the overlay", e))?;
    let compile = out.join(COMPILE);
    let run = |with_driver: bool| {
        let mut command = Command::new(env.goroot.join("bin").join(if cfg!(windows) { "go.exe" } else { "go" }));
        command.arg("build");
        if matches!(purpose, Purpose::Install) {
            // A distribution keeps Go's default profile. Its archives are
            // never imported by a user build.
            command.args(["-trimpath", "-gcflags=cmd/...=-dwarf=false", "-ldflags=-s -w"]);
        } else if native {
            // Share the ordinary standard library action IDs with the first
            // build, but keep inlining in a compiler that also serves the
            // standard library. Only the private tools are stripped.
            if matches!(purpose, Purpose::Build { trimpath: true }) {
                command.arg("-trimpath");
            }
            let gc = if with_driver { "-gcflags=cmd/...=-dwarf=false" } else { "-gcflags=cmd/...=-dwarf=false -l" };
            command.args(["-pgo=off", gc, "-ldflags=-s -w"]);
        }
        command.arg(format!("-overlay={}", overlay.display())).arg("-buildvcs=false").arg("-o");
        if with_driver {
            let tools = out.join("tools");
            fs::create_dir(&tools).map_err(|e| io("the tools directory", e))?;
            command.arg(tools).args(["cmd/compile", "cmd/go", "cmd/link", "cmd/asm"]);
        } else {
            command.arg(&compile).arg("cmd/compile");
        }
        command.current_dir(env.goroot.join("src"));
        go_env_for_build(&mut command, env, &tmp.path().join("gocache"), with_driver, |name| std::env::var_os(name));
        command.stdin(Stdio::null()).output().map_err(|e| format!("cannot run go build: {e}"))
    };
    let built = run(with_driver)?;
    // A distribution must include all the tools it advertised. A local
    // compiler can still use the ordinary wrapper if an extra tool fails.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let (built, with_driver) = if with_driver && !built.status.success() && matches!(purpose, Purpose::Build { .. }) {
        fs::remove_dir_all(out.join("tools")).map_err(|e| io("the tools directory", e))?;
        (run(false)?, false)
    } else {
        (built, with_driver)
    };
    if !built.status.success() {
        let err = String::from_utf8_lossy(&built.stderr);
        let last: Vec<&str> = err.lines().filter(|l| !l.trim().is_empty()).take(3).collect();
        return Err(format!("go build cmd/compile: {}", last.join(" / ")));
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if with_driver {
        driver::collect(&out)?;
    }
    // The compiler must be the one with Forge's addition, for this Go.
    let mut probe = Command::new(&compile);
    probe.env_clear().env("__FORGE_GO_OVERLAY_PROBE", "1").stdin(Stdio::null());
    let said = probe.output().map_err(|e| format!("cannot run the built compiler: {e}"))?;
    if String::from_utf8_lossy(&said.stdout).trim() != codegen::PROTOCOL {
        return Err("the built compiler does not speak Forge's protocol".into());
    }
    let mut version = Command::new(&compile);
    version.env_clear().arg("-V=full").stdin(Stdio::null());
    let said = version.output().map_err(|e| format!("cannot run the built compiler: {e}"))?;
    let said = String::from_utf8_lossy(&said.stdout);
    if !said.split_whitespace().any(|w| w == env.version) {
        return Err(format!("the built compiler is not {}: {}", env.version, said.trim()));
    }
    let digest = cached_digest(&compile, &out.join("compile.checked")).map_err(|e| io("the built compiler", e))?;
    let len = fs::metadata(&compile).map_err(|e| io("the built compiler", e))?.len();
    fs::write(out.join("compile.blake3"), format!("{digest} {len}\n")).map_err(|e| io("the built compiler", e))?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if with_driver && let Some(before) = before {
        sdk::record_local(env, &out, key, before)?;
    }
    install(&out, dir, key).map_err(|e| io("the built compiler", e))?;
    Ok((native && matches!(purpose, Purpose::Build { .. })).then_some(tmp))
}

/// Moves the built compiler `out` to `dir`. What is there already stays when
/// it is whole (another build finished first), and goes when it is damaged.
fn install(out: &Path, dir: &Path, key: &str) -> io::Result<()> {
    let Err(refused) = fs::rename(out, dir) else { return Ok(()) };
    if ready(dir, key).is_some() {
        return Ok(());
    }
    match fs::symlink_metadata(dir) {
        Ok(meta) if meta.is_dir() => fs::remove_dir_all(dir)?,
        Ok(_) => fs::remove_file(dir)?,
        Err(_) => return Err(refused),
    }
    fs::rename(out, dir)
}

/// The private tools build runs several Go processes at once. Each gets
/// its own soft limit. Use the small-machine target if detection fails.
fn bootstrap_heap_limit(total_bytes: Option<u64>) -> &'static str {
    match total_bytes.unwrap_or_default() >> 30 {
        16.. => "768MiB",
        12.. => "512MiB",
        _ => "256MiB",
    }
}

/// The environment of the go command that builds the compiler: the
/// toolchain's own GOROOT, for the host, with its own cache. Honor the
/// caller's CPU and heap settings while excluding GOFLAGS, GOEXPERIMENT,
/// cgo, network access and toolchain switches.
fn go_env_for_build(command: &mut Command, env: &GoEnv, gocache: &Path, with_driver: bool, var: impl Fn(&str) -> Option<OsString>) {
    command.env_clear();
    for name in ["GOMAXPROCS", "PATH", "HOME", "TMPDIR", "SystemRoot", "TEMP", "TMP", "USERPROFILE", "LocalAppData"] {
        if let Some(value) = var(name) {
            command.env(name, value);
        }
    }
    // Preserve each explicit setting independently, even on a compiler-only retry.
    let gc = var("GOGC");
    let limit = var("GOMEMLIMIT");
    if with_driver && gc.is_none() && limit.is_none() {
        command.env("GOGC", "off").env("GOMEMLIMIT", bootstrap_heap_limit(crate::scheduler::total_memory_bytes()));
    }
    if let Some(value) = gc {
        command.env("GOGC", value);
    }
    if let Some(value) = limit {
        command.env("GOMEMLIMIT", value);
    }
    command
        .env("GOROOT", &env.goroot)
        .env("GOCACHE", gocache)
        .env("GOTOOLCHAIN", "local")
        .env("GOFLAGS", "")
        .env("GOENV", "off")
        .env("GOWORK", "off")
        .env("GOPROXY", "off")
        .env("GOOS", &env.hostos)
        .env("GOARCH", &env.hostarch)
        .env("CGO_ENABLED", "0");
}

/// BLAKE3 of the Forge helper, whose directory is prepared by ensure.
pub(crate) fn exe_digest(exe: &Path, home: &Path) -> io::Result<String> {
    cached_digest(exe, &home.join(DIR).join("forge-exe.blake3"))
}

/// The mark Forge's compiles carry in their `-gcflags`, which the go
/// command hashes into each package's cache key: it changes with the
/// compiler, the forge executable (its helper), the fast-path bounds, the
/// functions chosen (`choice`: `--forge-go-only` or a profile) and the
/// settings in `env` that Forge's code generation reads (`FORGE_VECTORIZE`,
/// `FORGE_OPT_DISABLE`...: those in the keys of Rust units), so packages
/// compiled one way are never served for another.
pub(crate) fn marker(compiler: &Compiler, exe_digest: &str, choice: &str, env: impl IntoIterator<Item = (OsString, OsString)>) -> String {
    let mut h = Hasher::derive_key("forge go codegen marker");
    for field in [&compiler.key, &compiler.digest, exe_digest, codegen::PROTOCOL, choice] {
        h.field(field);
    }
    h.field(codegen::MIN_LEN.to_le_bytes());
    h.field(codegen::MAX_LEN.to_le_bytes());
    let mut settings: Vec<(String, OsString)> = env
        .into_iter()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value)))
        // What `choice` covers by its contents.
        .filter(|(name, _)| name != super::PROFILE_ENV)
        .filter(|(name, _)| name.starts_with("FORGE_") && crate::wrapper::keys_env(name))
        .collect();
    settings.sort_unstable();
    for (name, value) in &settings {
        h.field(name);
        h.field(value.as_encoded_bytes());
    }
    h.hex()[..32].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The anchored lines, as go1.24 to go1.27 have them.
    fn sources() -> Vec<(&'static str, String)> {
        vec![
            ("ssa/compile.go", "func Compile(f *Func) {\n\tfor _, p := range passes {\n\t\tif !f.Config.optimize && !p.required || p.disabled {\n\t\t\tcontinue\n\t\t}\n\t}\n}\n".into()),
            ("ssa/func.go", "type Func struct {\n\tConfig *Config\n}\n".into()),
            ("ssa/config.go", "func NewConfig(arch string, types Types, ctxt *obj.Link, optimize, softfloat bool) *Config {\n\tc := &Config{arch: arch, Types: types}\n}\n".into()),
            ("ssa/regalloc.go", "type regMask uint64\n".into()),
            ("liveness/plive.go", "\t\t\tpos++\n\t\t\tlv.livenessMap.set(v, objw.StackMapIndex(idx))\n\t\t}\n".into()),
            (
                "ssagen/ssa.go",
                "func genssa(f *ssa.Func, pp *objw.Progs) {\n\t// Emit basic blocks\n\tfor i, b := range f.Blocks {\n\t\t\tdefault:\n\t\t\t\t// let the backend handle it\n\t\t\t\tArch.SSAGenValue(&s, v)\n\t}\n\
                 \tif f.Blocks[len(f.Blocks)-1].Kind == ssa.BlockExit {\n\t}\n\tdefframe(&s, e, f)\n}\n"
                    .into(),
            ),
        ]
    }

    #[test]
    fn the_patches_go_between_their_anchors() {
        let patched = patch(&sources()).unwrap();
        assert!(patched[0].1.contains(
            "range passes {\n\t\tforgeBeforePass(f, p.name) // forge_overlay.go\n\t\tif !p.required && forgeTrivial(f) { continue }\n\t\tif !f.Config.optimize"
        ));
        assert!(patched[1].1.starts_with("type Func struct {\n\tForgeFast *ForgeFast"));
        assert!(patched[2].1.contains("*Config {\n\tforgeConfig() // forge_whole.go\n\tc := &Config"));
        assert_eq!(patched[3], sources()[3]);
        assert!(patched[4].1.contains("objw.StackMapIndex(idx))\n\t\t\tforgeMaps(lv.f, v, lv.livevars[pos-1], lv.idx, lv.stackMapSet.add) // forge_overlay.go\n\t\t}"));
        assert!(patched[5].1.contains("pp *objw.Progs) {\n\tforgeEmit(&s, f) // forge_overlay.go\n\n\t// Emit basic blocks\n"));
        assert!(patched[5].1.contains("\t}\n\tforgeEmitTail(&s, f) // forge_overlay.go\n\tif f.Blocks[len(f.Blocks)-1].Kind == ssa.BlockExit {\n"));
        assert!(patched[5].1.contains("if forgeValue(&s, f, v) { // forge_overlay.go\n\t\t\t\t\tbreak\n\t\t\t\t}\n\t\t\t\tArch.SSAGenValue(&s, v)\n"));
        assert!(patched[5].1.contains("\tdefframe(&s, e, f)\n\tforgePlaces(&s, f) // forge_overlay.go\n"));
    }

    #[test]
    fn missing_or_repeated_anchors_fail_closed() {
        let mut moved = sources();
        moved[0].1 = moved[0].1.replace("p.disabled", "p.off");
        assert!(patch(&moved).unwrap_err().contains("ssa/compile.go"));
        let mut twice = sources();
        twice[1].1 += "type Func struct {\n}\n";
        assert!(patch(&twice).unwrap_err().contains("ssa/func.go"));
        let mut gone = sources();
        gone[5].1 = "func genssa() {}\n".into();
        assert!(patch(&gone).unwrap_err().contains("ssagen/ssa.go"));
        let mut maps = sources();
        maps[4].1 = maps[4].1.replace("StackMapIndex(idx)", "StackMapIndex(index)");
        assert!(patch(&maps).unwrap_err().contains("liveness/plive.go"));
        let mut other = sources();
        other[2].1 = other[2].1.replace("softfloat bool", "softfloat int");
        assert!(patch(&other).unwrap_err().contains("ssa/config.go"));
        // One of a file's two anchors is enough to fail.
        let mut half = sources();
        half[5].1 = half[5].1.replace("ssa.BlockExit", "ssa.BlockRet");
        assert!(patch(&half).unwrap_err().contains("ssagen/ssa.go"));
    }

    #[test]
    fn the_go_release_decides() {
        assert_eq!(minor("go1.27.4"), Some(27));
        assert_eq!(minor("go1.27.5"), Some(27));
        assert_eq!(minor("go1.24rc1"), Some(24));
        assert_eq!(minor("go1.24"), Some(24));
        assert_eq!(minor("devel go1.28-abc"), None);
        assert_eq!(minor("go1.27.4 X:nocoverageredesign"), None);
        assert_eq!(minor("go2"), None);
        let root = if cfg!(windows) { "C:/go" } else { "/go" };
        let json = r#"{"GOROOT":"/go","GOVERSION":"go1.27.5","GOOS":"darwin","GOARCH":"arm64","GOHOSTOS":"darwin","GOHOSTARCH":"arm64","GOEXPERIMENT":""}"#
            .replace("/go", root);
        let env = GoEnv::parse(json.as_bytes()).unwrap();
        assert_eq!(env.unsupported(), None);
        let with = |f: &dyn Fn(&mut GoEnv)| {
            let mut e = env.clone();
            f(&mut e);
            e.unsupported().unwrap()
        };
        assert!(with(&|e| e.version = "go1.23.9".into()).contains("older than go1.24"));
        assert!(with(&|e| e.version = "devel go1.28-abc".into()).contains("not a Go release"));
        assert!(with(&|e| e.goarch = "riscv64".into()).contains("GOARCH=riscv64"));
        let amd64 = GoEnv { goarch: "amd64".into(), goos: "linux".into(), ..env.clone() };
        assert_eq!(amd64.unsupported(), None);
        assert!(with(&|e| e.goos = "windows".into()).contains("GOOS=windows"));
        assert!(with(&|e| e.experiment = "fieldtrack".into()).contains("GOEXPERIMENT=fieldtrack"));
        assert!(GoEnv::parse(br#"{"GOVERSION":"go1.27.5"}"#).is_err());
    }

    #[test]
    fn a_goroot_without_the_anchors_fails_closed_and_is_left_alone() {
        let tmp = PrivateDir::new("go-overlay-test").unwrap();
        let goroot = tmp.path().join("goroot");
        let internal = goroot.join("src/cmd/compile/internal");
        for (file, text) in sources() {
            let path = internal.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, text.replace("// Emit basic blocks", "// Emit the blocks")).unwrap();
        }
        let env = GoEnv {
            goroot: goroot.clone(),
            version: "go1.27.4".into(),
            goos: "darwin".into(),
            goarch: "arm64".into(),
            hostos: "darwin".into(),
            hostarch: "arm64".into(),
            experiment: String::new(),
        };
        let home = tmp.path().join("home");
        let err = ensure(&env, &home, false).unwrap_err();
        assert!(err.contains("ssagen/ssa.go"), "{err}");
        // Nothing was built, and GOROOT has what it had.
        assert!(!home.join(DIR).exists());
        for (package, name, _) in ADDED {
            assert!(!internal.join(package).join(name).exists());
        }
        // A GOROOT that has one of the overlay's files already is refused too.
        for (package, name) in ADDED.iter().map(|a| (a.0, a.1)).chain([("ssa", MASK)]) {
            let file = internal.join(package).join(name);
            fs::write(&file, format!("package {package}\n")).unwrap();
            assert!(ensure(&env, &home, false).unwrap_err().contains("already"), "{package}/{name}");
            fs::remove_file(&file).unwrap();
        }
    }

    fn build_env() -> GoEnv {
        GoEnv {
            goroot: "root".into(),
            version: "go1.27.4".into(),
            goos: "darwin".into(),
            goarch: "arm64".into(),
            hostos: "darwin".into(),
            hostarch: "arm64".into(),
            experiment: String::new(),
        }
    }

    fn setting<'a>(cmd: &'a Command, name: &str) -> Option<&'a std::ffi::OsStr> {
        cmd.get_envs().find(|(k, _)| *k == name).and_then(|(_, v)| v)
    }

    #[test]
    fn overlay_build_respects_the_go_parallelism_limit() {
        let mut cmd = Command::new("go");
        go_env_for_build(&mut cmd, &build_env(), Path::new("cache"), false, |name| std::env::var_os(name));
        assert_eq!(setting(&cmd, "GOMAXPROCS"), std::env::var_os("GOMAXPROCS").as_deref());
        assert_eq!(setting(&cmd, "GOFLAGS"), Some(std::ffi::OsStr::new("")));
    }

    #[test]
    fn overlay_build_preserves_explicit_heap_settings_on_retry() {
        use std::ffi::OsStr;
        for (gc, limit) in [(Some("80"), None), (None, Some("192MiB")), (Some("60"), Some("128MiB")), (Some(""), None)] {
            let var = |name: &str| match name {
                "GOGC" => gc.map(OsString::from),
                "GOMEMLIMIT" => limit.map(OsString::from),
                _ => None,
            };
            for with_driver in [true, false] {
                let mut cmd = Command::new("go");
                go_env_for_build(&mut cmd, &build_env(), Path::new("cache"), with_driver, var);
                assert_eq!(setting(&cmd, "GOGC"), gc.map(OsStr::new));
                assert_eq!(setting(&cmd, "GOMEMLIMIT"), limit.map(OsStr::new));
            }
        }
    }

    #[test]
    fn only_the_driver_build_gets_automatic_heap_settings() {
        use std::ffi::OsStr;
        for with_driver in [true, false] {
            let mut cmd = Command::new("go");
            go_env_for_build(&mut cmd, &build_env(), Path::new("cache"), with_driver, |_| None);
            assert_eq!(setting(&cmd, "GOGC"), with_driver.then_some(OsStr::new("off")));
            let limit = bootstrap_heap_limit(crate::scheduler::total_memory_bytes());
            assert_eq!(setting(&cmd, "GOMEMLIMIT"), with_driver.then_some(OsStr::new(limit)));
        }
    }

    #[test]
    fn bootstrap_soft_limit_scales_with_host_memory() {
        assert_eq!(bootstrap_heap_limit(None), "256MiB");
        assert_eq!(bootstrap_heap_limit(Some(4 << 30)), "256MiB");
        assert_eq!(bootstrap_heap_limit(Some(8 << 30)), "256MiB");
        assert_eq!(bootstrap_heap_limit(Some(12 << 30)), "512MiB");
        assert_eq!(bootstrap_heap_limit(Some((16 << 30) - 1)), "512MiB");
        assert_eq!(bootstrap_heap_limit(Some(16 << 30)), "768MiB");
        assert_eq!(bootstrap_heap_limit(Some(48 << 30)), "768MiB");
    }

    #[test]
    fn the_marker_follows_the_compiler_and_the_helper() {
        let c = Compiler { path: PathBuf::new(), key: "k".into(), digest: "d".into(), built: None, bootstrap: None, installed: false };
        let m = marker(&c, "e", "", []);
        assert_eq!(m.len(), 32);
        assert_ne!(m, marker(&c, "f", "", []));
        assert_ne!(m, marker(&c, "e", "only A", []));
        assert_ne!(m, marker(&Compiler { digest: "x".into(), ..c }, "e", "", []));
    }

    #[test]
    fn the_marker_follows_the_settings_of_the_code_generation() {
        let c = Compiler { path: PathBuf::new(), key: "k".into(), digest: "d".into(), built: None, bootstrap: None, installed: false };
        let with = |env: &[(&str, &str)]| marker(&c, "e", "", env.iter().map(|(name, value)| (name.into(), value.into())));
        let plain = with(&[]);
        let changed = [
            with(&[("FORGE_VECTORIZE", "0")]),
            with(&[("FORGE_VECTORIZE", "1")]),
            with(&[("FORGE_OPT_DISABLE", "loop_vectorize")]),
            with(&[("FORGE_OPT_DISABLE", "loop_vectorize"), ("FORGE_VECTORIZE", "0")]),
        ];
        for (i, mark) in changed.iter().enumerate() {
            assert_ne!(*mark, plain, "{i}");
            assert!(!changed[..i].contains(mark), "{i}");
        }
        // Whatever the order of the environment.
        assert_eq!(with(&[("FORGE_VECTORIZE", "0"), ("FORGE_OPT_DISABLE", "loop_vectorize")]), changed[3]);
        // What the code does not depend on changes nothing.
        for name in ["PATH", "VECTORIZE", "GOFLAGS", "CARGO_PKG_NAME", "FORGE_GO", "FORGE_GO_SCOPE", "FORGE_GO_PROFILE", "FORGE_STORE", "FORGE_HOME", "FORGE_TIME"] {
            assert_eq!(with(&[(name, "0")]), plain, "{name}");
        }
    }

    #[test]
    fn a_damaged_compiler_is_replaced_and_a_whole_one_kept() {
        let tmp = PrivateDir::new("go-overlay-install-test").unwrap();
        let dir = tmp.path().join("go1.27.4-k");
        let built = |content: &str| {
            let out = tmp.path().join("out");
            let _ = fs::remove_dir_all(&out);
            fs::create_dir(&out).unwrap();
            fs::write(out.join(COMPILE), content).unwrap();
            fs::write(out.join("compile.blake3"), format!("{} {}\n", blake3::hash(content.as_bytes()).to_hex(), content.len())).unwrap();
            out
        };
        let installed = || fs::read_to_string(dir.join(COMPILE)).unwrap();
        // Missing files, invalid records, truncation, same-size changes
        // and something that is no directory.
        let whole = |dir: &Path| fs::rename(built("damaged"), dir).unwrap();
        let damages: [&dyn Fn(); 7] = [
            &|| fs::remove_file(dir.join("compile.blake3")).unwrap(),
            &|| fs::write(dir.join(COMPILE), "dam").unwrap(),
            &|| fs::write(dir.join(COMPILE), "changed").unwrap(),
            &|| fs::write(dir.join("compile.blake3"), format!("{} 7", "x".repeat(64))).unwrap(),
            &|| fs::write(dir.join("compile.blake3"), format!("{} 7", "0".repeat(64))).unwrap(),
            &|| fs::remove_file(dir.join(COMPILE)).unwrap(),
            &|| {
                fs::remove_dir_all(&dir).unwrap();
                fs::write(&dir, "no directory").unwrap();
            },
        ];
        for (i, damage) in damages.iter().enumerate() {
            whole(&dir);
            assert!(ready(&dir, "k").is_some());
            damage();
            assert!(ready(&dir, "k").is_none(), "{i}");
            install(&built("new"), &dir, "k").unwrap();
            assert!(ready(&dir, "k").is_some(), "{i}");
            assert_eq!(installed(), "new", "{i}");
            // Another build finished first: what it left stays.
            install(&built("later"), &dir, "k").unwrap();
            assert_eq!(installed(), "new", "{i}");
            fs::remove_dir_all(&dir).unwrap();
        }
        // Nothing to move is an error, not a compiler.
        assert!(install(&tmp.path().join("none"), &dir, "k").is_err());
    }

    #[test]
    fn the_exe_digest_is_remembered_until_the_file_changes() {
        let tmp = PrivateDir::new("go-exe-digest-test").unwrap();
        let exe = tmp.path().join("forge");
        fs::create_dir(tmp.path().join(DIR)).unwrap();
        fs::write(&exe, b"one").unwrap();
        let first = exe_digest(&exe, tmp.path()).unwrap();
        assert_eq!(first, blake3::hash(b"one").to_hex().to_string());
        assert_eq!(exe_digest(&exe, tmp.path()).unwrap(), first);
        let mtime = exe.metadata().unwrap().modified().unwrap();
        fs::write(&exe, b"two").unwrap();
        fs::File::options().write(true).open(&exe).unwrap().set_modified(mtime).unwrap();
        assert_eq!(exe_digest(&exe, tmp.path()).unwrap(), blake3::hash(b"two").to_hex().to_string());
        fs::write(&exe, b"other").unwrap();
        assert_eq!(exe_digest(&exe, tmp.path()).unwrap(), blake3::hash(b"other").to_hex().to_string());
    }
}
