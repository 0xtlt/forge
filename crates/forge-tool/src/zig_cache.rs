//! Persistent working directories for Cargo scripts that put Zig's own
//! cache below the disposable build directory. Zig remains responsible for
//! executing the graph. Only a closed, side-effect-free install may bypass it.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime};

use crate::{file_lock::LockedFile, hash::Hasher, native_objects, store};

mod manifest;
mod recipe;
mod tree;

use tree::Kind;

pub(super) const REAL: &str = "__FORGE_ZIG";
const ACTIVE: &str = "__FORGE_ZIG_ACTIVE";

pub(super) fn disabled() -> bool {
    std::env::var_os("FORGE_NO_CACHE").is_some_and(|s| !s.is_empty() && s != "0")
}

/// Only stand in for a native Zig distribution, never a shell launcher,
/// another compiler cache or a toolchain manager shim.
pub(super) fn distribution(path: &Path) -> Option<PathBuf> {
    let binary = path.canonicalize().ok()?;
    if binary.file_name()? != "zig" || binary == std::env::current_exe().ok()? {
        return None;
    }
    let mut magic = [0; 4];
    store::open_regular(&binary)
        .ok()?
        .read_exact(&mut magic)
        .ok()?;
    if !matches!(
        &magic,
        b"\x7fELF" | b"\xcf\xfa\xed\xfe" | b"\xca\xfe\xba\xbe"
    ) {
        return None;
    }
    let bin = binary.parent()?;
    [bin.join("lib"), bin.parent()?.join("lib/zig")]
        .into_iter()
        .find(|dir| dir.join("std/std.zig").is_file())
}

fn absent(path: &Path) -> bool {
    fs::symlink_metadata(path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
}

fn below(path: &Path, root: &Path) -> bool {
    path.strip_prefix(root).is_ok_and(tree::relative)
        && path
            .components()
            .all(|c| matches!(c, Component::RootDir | Component::Normal(_)))
}

fn disposable(path: &Path, out: &Path, target: Option<&Path>) -> bool {
    if !below(path, out) && !target.is_some_and(|root| below(path, root)) {
        return false;
    }
    // Never hide an existing cache, a symlink or an inaccessible path.
    absent(path)
        && path
            .parent()
            .is_some_and(|p| p.canonicalize().is_ok_and(|real| real == p))
}

#[derive(Debug)]
struct Build {
    local: usize,
    global: Option<usize>,
    global_env: bool,
    prefix: Option<PathBuf>,
    system: Option<PathBuf>,
    packages: bool,
}

impl Build {
    fn parse(
        args: &[OsString],
        cwd: &Path,
        out: &Path,
        target: Option<&Path>,
        global_env: Option<&Path>,
    ) -> Option<Self> {
        if args.first()? != "build"
            || !cwd.join("build.zig").is_file()
            || !out.is_absolute()
            || out.canonicalize().ok()? != out
        {
            return None;
        }
        let (mut local, mut global, mut prefix, mut system) = (None, None, None, None);
        let mut i = 1;
        while i < args.len() {
            let option = args[i].to_str()?;
            i += 1;
            match option {
                "-p" | "--prefix" if prefix.is_none() => {
                    let path = PathBuf::from(args.get(i)?);
                    // Even an existing prefix may belong to a writer still
                    // sealing its install. Decide under the destination lock.
                    if !below(&path, out) || path.parent()? != out {
                        return None;
                    }
                    prefix = Some(path);
                }
                "--cache-dir" if local.is_none() => local = Some(i),
                "--global-cache-dir" if global.is_none() => global = Some(i),
                "--system" if system.is_none() => {
                    let path = PathBuf::from(args.get(i)?);
                    if !path.is_absolute() || !path.is_dir() {
                        return None;
                    }
                    system = Some(path);
                }
                "install" if i == 2 => continue,
                _ if option.starts_with("-D") && option.len() > 2 => continue,
                _ => return None,
            }
            i += 1;
        }
        let local = local?;
        let cache = Path::new(args.get(local)?);
        if !disposable(cache, out, target) || prefix.as_deref() == Some(cache) {
            return None;
        }
        let global_env = if let Some(index) = global {
            let path = Path::new(args.get(index)?);
            if path == cache
                || prefix.as_deref() == Some(path)
                || !disposable(path, out, target)
                || global_env.is_some()
            {
                return None;
            }
            false
        } else {
            if let Some(path) = global_env
                && (path == cache || prefix.as_deref() == Some(path))
            {
                return None;
            }
            global_env.is_some_and(|p| disposable(p, out, target))
        };
        let packages = system.is_none() && cwd.starts_with(out) && absent(&cwd.join("zig-pkg"));
        Some(Self {
            local,
            global,
            global_env,
            prefix,
            system,
            packages,
        })
    }

    fn redirected(
        &self,
        binary: &Path,
        args: &[OsString],
        work: &Path,
        staged: Option<&Path>,
    ) -> Command {
        let mut cmd = Command::new(binary);
        for (i, arg) in args.iter().enumerate() {
            if i == self.local {
                cmd.arg(work.join("local"));
            } else if self.global == Some(i) {
                cmd.arg(work.join("global"));
            } else if let Some(path) = staged
                && self.prefix.as_deref() == Some(Path::new(arg))
            {
                cmd.arg(path);
            } else {
                cmd.arg(arg);
            }
        }
        if self.global_env {
            cmd.env("ZIG_GLOBAL_CACHE_DIR", work.join("global"));
        }
        if self.packages {
            cmd.env("ZIG_LOCAL_PKG_DIR", work.join("packages"));
        }
        cmd.env(ACTIVE, "1");
        cmd
    }
}

const BUDGET: u64 = 4 << 30;
const EXPIRY: Duration = Duration::from_secs(14 * 86400);

struct State {
    work: String,
    prefix: Option<String>,
    bytes: u64,
}

impl State {
    fn read(path: &Path) -> Option<Self> {
        let mut record = String::new();
        store::open_regular(path)
            .ok()?
            .take(513)
            .read_to_string(&mut record)
            .ok()?;
        if record.len() > 512 {
            return None;
        }
        let (checksum, text) = record.split_once('\n')?;
        if !crate::hash::matches(text.as_bytes(), checksum) {
            return None;
        }
        let (key, work, prefix, bytes): (String, String, Option<String>, u64) =
            serde_json::from_str(text).ok()?;
        if path.parent()?.file_name()? != key.as_str() {
            return None;
        }
        if !store::valid_blob_id(&work)
            || prefix
                .as_deref()
                .is_some_and(|id| !store::valid_blob_id(id))
        {
            return None;
        }
        Some(Self {
            work,
            prefix,
            bytes,
        })
    }

    fn write(&self, path: &Path) -> Option<()> {
        let key = path.parent()?.file_name()?.to_str()?;
        let text = serde_json::to_string(&(key, &self.work, &self.prefix, self.bytes)).ok()?;
        let record = format!("{}\n{text}", crate::hash::hex_of(text.as_bytes()));
        let mut file = store::create_private_file(path).ok()?;
        file.write_all(record.as_bytes()).ok()
    }
}

fn current(lock: &fs::File, dir: &Path) -> Option<()> {
    tree::private(dir)?;
    let held = store::FileIdentity::from_metadata(&lock.metadata().ok()?)?;
    held.same_file(&store::FileIdentity::from_path(dir)?)
        .then_some(())
}

/// Recheck the directory after taking its lock. A collector may have
/// removed it between opening the directory and acquiring the lock.
fn lock_project(root: &Path, key: &str) -> Option<(PathBuf, LockedFile)> {
    tree::private(root)?;
    let dir = root.join(key);
    tree::create(&dir)?;
    let lock = LockedFile::exclusive(fs::File::open(&dir).ok()?).ok()?;
    current(&lock, &dir)?;
    Some((dir, lock))
}

/// Keep recent entries up to the byte budget. An incomplete entry has no
/// state and can be discarded once the writer has relinquished its lock.
pub(super) fn collect(root: &Path, opts: &store::GcOpts) -> usize {
    if tree::private(root).is_none() {
        return 0;
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let dir = entry.path();
        if !entry.file_name().to_str().is_some_and(store::valid_blob_id)
            || tree::private(&dir).is_none()
        {
            continue;
        }
        let file = dir.join("state");
        let stamp = fs::symlink_metadata(&file)
            .ok()
            .filter(|m| m.is_file())
            .and_then(|m| m.modified().ok());
        entries.push((stamp, dir));
    }
    entries.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
    let mut total = 0u64;
    let mut removed = 0;
    for (stamp, dir) in entries {
        let Ok(lock) = fs::File::open(&dir) else {
            continue;
        };
        if lock.try_lock().is_err() || current(&lock, &dir).is_none() {
            continue;
        }
        let state = dir.join("state");
        let now = fs::symlink_metadata(&state)
            .ok()
            .filter(|m| m.is_file())
            .and_then(|m| m.modified().ok());
        if now != stamp {
            continue;
        }
        let expired = stamp
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > opts.older_than.unwrap_or(EXPIRY));
        if !opts.all
            && !expired
            && let Some(data) = State::read(&state)
            && total.saturating_add(data.bytes) <= opts.max_bytes.unwrap_or(BUDGET)
        {
            total += data.bytes;
            continue;
        }
        if fs::remove_dir_all(&dir).is_ok() {
            removed += 1;
        }
    }
    removed
}

fn trace(kind: &str, detail: &str) {
    if std::env::var_os("__FORGE_EXPLAIN").is_some()
        && let Some(path) = std::env::var_os("__FORGE_SESSION")
        && let Ok(mut log) = fs::File::options().create(true).append(true).open(path)
    {
        let _ = log.write_all(format!("{kind}\tzig\t0\t0\t{detail}\n").as_bytes());
    }
}

struct Invocation<'a> {
    binary: &'a Path,
    args: &'a [OsString],
    cwd: PathBuf,
    manifest: PathBuf,
    build: Build,
    lib: PathBuf,
    env: Vec<u8>,
    closed: bool,
    global: PathBuf,
    target: Option<PathBuf>,
}

impl<'a> Invocation<'a> {
    fn new(binary: &'a Path, args: &'a [OsString]) -> Option<Self> {
        if disabled()
            || std::env::var_os(REAL)?.as_os_str() != binary
            || [
                "ZIG",
                ACTIVE,
                "__FORGE_NO_STORE",
                "ZIG_LIB_DIR",
                "ZIG_LIBC",
                "ZIG_LOCAL_CACHE_DIR",
                "ZIG_LOCAL_PKG_DIR",
            ]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
            || std::env::var_os("FORGE_NATIVE_CACHE").as_deref() == Some(OsStr::new("0"))
        {
            return None;
        }
        let cwd = std::env::current_dir().ok()?;
        let out = PathBuf::from(std::env::var_os("OUT_DIR")?);
        let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?)
            .canonicalize()
            .ok()?;
        if !manifest.join("Cargo.toml").is_file() {
            return None;
        }
        let target = crate::wrapper::find_target_dir(&out);
        let global = std::env::var_os("ZIG_GLOBAL_CACHE_DIR").map(PathBuf::from);
        let mut build = Build::parse(args, &cwd, &out, target.as_deref(), global.as_deref())?;
        let target = target
            .as_deref()
            .filter(|root| below(root, &cwd) && below(&out, root))
            .and_then(|root| root.strip_prefix(&cwd).ok())
            .map(Path::to_owned);
        let lib = distribution(binary)?;
        let env = Command::new(binary).arg("env").output().ok()?;
        if !env.status.success() || !env.stderr.is_empty() {
            return None;
        }
        let env = env.stdout;
        let info = std::str::from_utf8(&env).ok()?;
        // Zig has emitted both JSON and Zig object notation. Only accept
        // a distribution that reports the executable and library we found.
        let json = serde_json::from_str::<serde_json::Value>(info).ok();
        let zig_path = |key: &str| {
            if let Some(value) = &json {
                return Some(cwd.join(value.get(key)?.as_str()?));
            }
            let prefix = format!(".{key} = ");
            let value = info
                .lines()
                .find_map(|line| line.trim().strip_prefix(&prefix))?;
            let path: String = serde_json::from_str(value.trim_end_matches(',')).ok()?;
            Some(cwd.join(path))
        };
        if zig_path("zig_exe")?.canonicalize().ok()? != binary.canonicalize().ok()?
            || zig_path("lib_dir")?.canonicalize().ok()? != lib
        {
            return None;
        }
        let global = zig_path("global_cache_dir")?;
        // Only recent distributions expose a separate local package cache.
        // Respect existing vendor directories and explicit system packages.
        build.packages &= info.contains("ZIG_LOCAL_PKG_DIR");
        let closed = !io::stdout().is_terminal()
            && !io::stderr().is_terminal()
            && build.prefix.is_some()
            && recipe::closed(&cwd, args, target.as_deref());
        Some(Self {
            binary,
            args,
            cwd,
            manifest,
            build,
            lib,
            env,
            closed,
            global,
            target,
        })
    }

    fn key(&self) -> Option<String> {
        self.checked_key().map(|(key, _)| key)
    }

    fn checked_key(&self) -> Option<(String, Option<(recipe::Recipe, tree::Snapshot)>)> {
        let mut hash = Hasher::derive_key("forge zig build v3");
        let mut field = |path: &Path| hash.field(path.as_os_str().as_encoded_bytes());
        field(&self.cwd);
        field(&self.manifest);
        field(self.binary);
        field(&self.lib);
        hash.field(crate::inputs::digest(self.binary)?.as_bytes());
        hash.field(tree::snapshot(&self.lib, Kind::Toolchain)?.digest);
        hash.field(&self.env);
        for name in ["Cargo.toml", "build.rs"] {
            let path = self.manifest.join(name);
            if !absent(&path) {
                hash.field(name);
                hash.field(crate::inputs::digest(&path)?.as_bytes());
            }
        }
        hash.field([self.closed as u8, self.build.packages as u8]);
        hash.field(self.args.len().to_le_bytes());
        for arg in self.args {
            hash.field(arg.as_encoded_bytes());
        }
        let mut vars: Vec<_> = std::env::vars_os()
            .filter(|(k, _)| {
                k.as_encoded_bytes().starts_with(b"ZIG_")
                    || matches!(
                        k.to_str(),
                        Some(
                            "TARGET"
                                | "HOST"
                                | "OUT_DIR"
                                | "CARGO_TARGET_DIR"
                                | "CARGO_CFG_TARGET_FEATURE"
                                | "CARGO_CFG_TARGET_CPU"
                                | "CARGO_CFG_TARGET_ABI"
                                | "CARGO_CFG_TARGET_OS"
                                | "OPT_LEVEL"
                                | "DEBUG"
                                | "PROFILE"
                                | "PATH"
                                | "CC"
                                | "CXX"
                                | "CFLAGS"
                                | "CXXFLAGS"
                                | "SDKROOT"
                                | "SYSROOT"
                                | "SOURCE_DATE_EPOCH"
                                | "LANG"
                                | "LC_ALL"
                                | "TZ"
                                | "HOME"
                                | "XDG_CACHE_HOME"
                                | "MACOSX_DEPLOYMENT_TARGET"
                                | "LD_LIBRARY_PATH"
                                | "DYLD_LIBRARY_PATH"
                        )
                    )
            })
            .collect();
        vars.sort_unstable();
        hash.field(vars.len().to_le_bytes());
        for (k, v) in vars {
            hash.field(k.as_encoded_bytes());
            hash.field(v.as_encoded_bytes());
        }
        if let Some(dir) = &self.build.system {
            hash.field(tree::snapshot(dir, Kind::Toolchain)?.digest);
        }
        // The build graph may inspect arbitrary files. Only a proven recipe
        // may restore the prefix. All other builds still invoke Zig.
        let kind = if self.closed {
            Kind::Source
        } else {
            Kind::Checkout
        };
        let target = self.target.as_deref();
        hash.field(
            target
                .unwrap_or(Path::new(""))
                .as_os_str()
                .as_encoded_bytes(),
        );
        let input = tree::project(&self.cwd, kind, target)?;
        hash.field(&input.digest);
        let verified = if self.closed {
            let recipe = recipe::parse(&self.cwd, self.args, target)?;
            if !recipe.covered(&input) {
                return None;
            }
            hash.field(tree::creation_mode(self.build.prefix.as_ref()?.parent()?)?.to_le_bytes());
            Some((recipe, input))
        } else {
            None
        };
        let head = self.cwd.join(".git/HEAD");
        if !self.closed && !absent(&head) {
            hash.field(crate::inputs::digest(&head)?.as_bytes());
        }
        let packages = self.global.join("p");
        if !self.build.global_env && self.build.global.is_none() && !absent(&packages) {
            hash.field(tree::snapshot(&packages, Kind::Toolchain)?.digest);
        }
        Some((hash.hex(), verified))
    }

    fn execute(&self, root: &Path) -> Option<u8> {
        // Independent source keys can write the same destination. Hold its
        // lock through publication or capture, including for open graphs.
        let _destination = if let Some(prefix) = &self.build.prefix {
            let mut name = Hasher::derive_key("forge zig prefix v1");
            name.field(prefix.parent()?.as_os_str().as_encoded_bytes());
            name.field(prefix.file_name()?.as_encoded_bytes().to_ascii_lowercase());
            let (_, lock) = lock_project(root, &name.hex())?;
            if !absent(prefix) {
                return None;
            }
            Some(lock)
        } else {
            None
        };
        let key = self.key()?;
        let (dir, _lock) = lock_project(root, &key)?;
        let state_path = dir.join("state");
        let work = dir.join("work");
        let install = dir.join("install");
        let previous = State::read(&state_path);
        let warm = previous
            .as_ref()
            .is_some_and(|s| tree::snapshot(&work, Kind::Work).is_some_and(|w| w.digest == s.work));
        // The source or toolchain may have changed while a concurrent
        // builder held this key. In that case run the original command.
        if warm && self.key().as_ref() != Some(&key) {
            return None;
        }
        if warm
            && self.closed
            && let Some(prefix) = &self.build.prefix
            && let Some(digest) = previous.as_ref().and_then(|s| s.prefix.as_deref())
            && tree::publish(&install, prefix, digest).is_some()
        {
            if let Ok(file) = store::open_regular(&state_path) {
                let _ = file.set_modified(SystemTime::now());
            }
            trace("zig-hit", "verified install");
            return Some(0);
        }

        // A killed writer leaves no valid state. Do not retry a command
        // after starting Zig, even if publishing its cache subsequently fails.
        if !absent(&state_path) {
            fs::remove_file(&state_path).ok()?;
        }
        if !warm && !absent(&work) {
            tree::private(&work)?;
            fs::remove_dir_all(&work).ok()?;
        }
        tree::create(&work)?;
        if warm && self.build.packages && manifest::supported(&self.env) {
            let _ = manifest::refresh(&work, &self.cwd);
        }
        if self.build.prefix.as_ref().is_some_and(|path| !absent(path)) {
            return None;
        }
        // An unrelated writer can change the public prefix without taking
        // our lock. Only closed recipes can move to a private destination.
        let staging = if self.closed {
            if !cfg!(any(target_os = "linux", target_os = "macos")) {
                return None;
            }
            Some(crate::private_tmp::PrivateDir::new_in(&dir, "zig-build").ok()?)
        } else {
            None
        };
        let staged = staging.as_ref().map(|tmp| tmp.path().join("prefix"));
        let mut cmd = self
            .build
            .redirected(self.binary, self.args, &work, staged.as_deref());
        let (status, quiet) = if self.closed {
            let child = cmd
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .ok()?;
            let Ok(output) = child.wait_with_output() else {
                return Some(1);
            };
            let _ = io::stdout().write_all(&output.stdout);
            let _ = io::stderr().write_all(&output.stderr);
            (
                output.status,
                output.stdout.is_empty() && output.stderr.is_empty(),
            )
        } else {
            let mut child = cmd.spawn().ok()?;
            let Ok(status) = child.wait() else {
                return Some(1);
            };
            (status, false)
        };
        trace(
            "zig-build",
            if warm {
                "warm work cache"
            } else {
                "new work cache"
            },
        );
        if status.success() {
            let output = staged.as_deref().and_then(|path| {
                tree::snapshot(path, Kind::Install).map(|snapshot| (path, snapshot))
            });
            let _ = self.seal(
                &key,
                &state_path,
                &work,
                &install,
                output.as_ref().filter(|_| quiet),
            );
            if let (Some(_), Some(prefix)) = (&staged, &self.build.prefix)
                && output
                    .is_none_or(|(path, tree)| tree::publish(path, prefix, &tree.digest).is_none())
            {
                eprintln!("forge: cannot publish Zig install to {}", prefix.display());
                return Some(1);
            }
        }
        Some(
            status
                .code()
                .unwrap_or_else(|| 128 + status.signal().unwrap_or(1)) as u8,
        )
    }

    fn seal(
        &self,
        key: &str,
        path: &Path,
        work: &Path,
        install: &Path,
        staged: Option<&(&Path, tree::Snapshot)>,
    ) -> Option<()> {
        if self.build.packages && manifest::supported(&self.env) {
            let _ = manifest::record(work, &self.cwd);
        }
        let snapshot = tree::snapshot(work, Kind::Work)?;
        let (after, verified) = self.checked_key()?;
        if after != key {
            return None;
        }
        let mut state = State {
            work: snapshot.digest.clone(),
            bytes: snapshot.size,
            prefix: None,
        };
        if !absent(install) {
            fs::remove_dir_all(install).ok()?;
        }
        if let Some((prefix, output)) = staged
            && let Some((recipe, input)) = verified
            && output.size != 0
            && recipe.matches(&input, output, &snapshot)
            && tree::publish(prefix, install, &output.digest).is_some()
        {
            state.bytes += output.size;
            state.prefix = Some(output.digest.clone());
        }
        state.write(path)
    }
}

fn cached(binary: &Path, args: &[OsString]) -> Option<u8> {
    let invocation = Invocation::new(binary, args)?;
    let native = std::path::absolute(native_objects::default_root()).ok()?;
    if native.starts_with(&invocation.cwd) {
        return None;
    }
    store::create_private_dir_all(&native).ok()?;
    tree::private(&native)?;
    let root = native.join("zig");
    tree::create(&root)?;
    let code = invocation.execute(&root)?;
    collect(
        &root,
        &store::GcOpts {
            all: false,
            max_bytes: Some(BUDGET),
            older_than: Some(EXPIRY),
        },
    );
    Some(code)
}

pub(super) fn run(args: &[OsString]) -> u8 {
    // Re-resolve PATH in the script. It might have selected a different
    // installation since the front-end set up its compiler aliases.
    let Some(binary) = native_objects::real_compiler(OsStr::new("zig")) else {
        return 127;
    };
    if let Some(code) = cached(&binary, args) {
        return code;
    }
    let err = Command::new(binary).arg0("zig").args(args).exec();
    eprintln!("forge: cannot run zig: {err}");
    127
}

#[cfg(test)]
mod tests;
