//! Share toolchain queries within a build and between its frontend processes.
//! Only the builtin description and the env fields used by Forge survive.
use super::{answer, object_format, program_digest, query, zon_field};
use crate::hash::Hasher;
#[cfg(unix)]
use crate::{file_lock::LockedFile, frontend_cache, store};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
#[cfg(unix)]
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, LazyLock, Mutex};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) mod apple;

// A Hub child verifies this answer against its own effective command.
// This also shares probes when the on-disk cache is unavailable.
const HUB_QUERY: &str = "__FORGE_HUB_ZIG_QUERY";

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Toolchain {
    pub version: String,
    pub lib_dir: String,
    pub zig_exe: String,
    identity: String,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) ir_target: Option<[String; 3]>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) global_cache_dir: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Record {
    value: String,
    toolchain: Option<Toolchain>,
}

impl Toolchain {
    fn resolve(cmd: &Command) -> Result<Self, String> {
        let program = Path::new(cmd.get_program());
        let env = answer(query(command_like(cmd, program).arg("env")), "env")?;
        let compiler = Self::parse(&env)?;
        // A launcher can add build flags or set PATH and DEVELOPER_DIR
        // without changing `zig env`. Only pin a direct invocation.
        if !compiler.direct(cmd) {
            return Err("Zig launcher settings are outside the cache key".into());
        }
        Ok(compiler)
    }

    fn direct(&self, cmd: &Command) -> bool {
        Path::new(cmd.get_program()).canonicalize().is_ok_and(|path| path == Path::new(&self.zig_exe))
    }

    fn parse(env: &str) -> Result<Self, String> {
        let field = |name| {
            zon_field(env, name)
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| format!("zig env has no .{name}"))
        };
        let exe = Path::new(&field("zig_exe")?)
            .canonicalize()
            .map_err(|e| format!("zig env executable: {e}"))?;
        let zig_exe = exe
            .into_os_string()
            .into_string()
            .map_err(|_| "non-UTF-8 Zig executable")?;
        let identity = identity(Path::new(&zig_exe)).ok_or_else(|| format!("no digest of {zig_exe}"))?;
        Ok(Self {
            version: field("version")?,
            lib_dir: field("lib_dir")?,
            zig_exe,
            identity,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            ir_target: None,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            global_cache_dir: field("global_cache_dir").ok(),
        })
    }

    pub(crate) fn valid(&self) -> bool {
        identity(Path::new(&self.zig_exe)).as_ref() == Some(&self.identity)
    }

    pub(crate) fn key(&self, h: &mut Hasher, builtin: &str) {
        h.field(&self.identity);
        h.field(&self.version);
        h.field(&self.lib_dir);
        // Includes the resolved host CPU, OS and libc for a native target.
        h.field(builtin);
    }
}

fn identity(path: &Path) -> Option<String> {
    let path = path.canonicalize().ok()?;
    let md = path.metadata().ok()?;
    let mut h = Hasher::derive_key("forge zig probe executable v1");
    h.field(path.as_os_str().as_encoded_bytes());
    h.field(md.len().to_le_bytes());
    h.field(
        md.modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos()
            .to_le_bytes(),
    );
    h.field(program_digest(&path)?);
    Some(h.hex())
}

#[derive(Clone, Copy, PartialEq)]
enum Query {
    Version,
    Env,
    Builtin,
    Both,
}

fn key(cmd: &Command, what: Query) -> Option<String> {
    let mut h = Hasher::derive_key("forge zig query v2");
    h.field([what as u8]);
    // Older environment records omit the cache directory used by maker.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if what == Query::Env {
        h.field("global_cache_dir");
    }
    h.field(cmd.get_program().as_encoded_bytes());
    h.field(identity(Path::new(cmd.get_program()))?);
    h.field(env::current_dir().ok()?.as_os_str().as_encoded_bytes());
    h.field((cmd.get_args().len() as u64).to_le_bytes());
    for arg in cmd.get_args() {
        h.field(arg.as_encoded_bytes());
    }
    let overrides: BTreeMap<_, _> = cmd.get_envs().collect();
    for &name in super::ZIG_ENV.iter().chain(&[
        "ZIG_GLOBAL_CACHE_DIR",
        "ZIG_LOCAL_CACHE_DIR",
        "ZIG_LIB_DIR",
        "MACOSX_DEPLOYMENT_TARGET",
        "PATH",
        "HOME",
        "XDG_CACHE_HOME",
        "ZIG_SYSTEM_LINKER_HACK",
        "ZIG_LIBC_INCLUDE_DIR",
    ]) {
        let value = overrides
            .get(std::ffi::OsStr::new(name))
            .map_or_else(|| env::var_os(name), |v| v.map(ToOwned::to_owned));
        h.field(name);
        h.field([value.is_some() as u8]);
        h.field(value.unwrap_or_default().as_encoded_bytes());
    }
    Some(h.hex())
}

// The portable disk cache requires an explicit architecture and OS with a
// baseline CPU. Native resolution can depend on CPU features, the running OS
// and libc, all of which may change while FORGE_HOME stays the same.
#[cfg(unix)]
fn fixed_target(cmd: &Command) -> bool {
    let mut args = cmd.get_args();
    let mut target = false;
    let mut baseline = false;
    while let Some(arg) = args.next() {
        let Some(arg) = arg.to_str() else { return false };
        if arg == "-target" {
            let Some(triple) = args.next().and_then(|a| a.to_str()) else {
                return false;
            };
            if target || !triple.contains('-') || triple.contains("native") {
                return false;
            }
            target = true;
        } else if arg == "-mcpu=baseline" {
            baseline = true;
        } else if arg.starts_with("-mcpu") {
            return false;
        } else if super::WITH_VALUE.contains(&arg) {
            args.next();
        }
    }
    target && baseline
}

impl Record {
    fn direct(&self, cmd: &Command) -> bool {
        self.toolchain.as_ref().is_some_and(|t| t.direct(cmd))
    }

    fn valid(&self) -> bool {
        // The executable may be a launcher. Check the real compiler as well.
        self.toolchain.as_ref().is_none_or(Toolchain::valid)
    }
}

fn command_like(cmd: &Command, program: &Path) -> Command {
    let mut command = Command::new(program);
    for (k, v) in cmd.get_envs() {
        if let Some(v) = v {
            command.env(k, v);
        } else {
            command.env_remove(k);
        }
    }
    command
}

// A standalone distribution keeps its standard library next to zig.
// This is only a scheduling hint: the fresh environment and the program
// identity must still confirm the executable before accepting either answer.
pub(super) fn overlap_queries(cmd: &Command, cores: usize, var: impl Fn(&str) -> Option<String>) -> bool {
    if cores < 2 || ["FORGE_JOBS", "CARGO_BUILD_JOBS"].into_iter().any(|key| var(key).is_some_and(|s| crate::power::jobs(s.trim(), cores) == Some(1))) {
        return false;
    }
    for arg in cmd.get_args().filter_map(|a| a.to_str()) {
        if let Some(jobs) = arg.strip_prefix("-j")
            && !jobs.parse::<usize>().is_ok_and(|n| n >= 2)
        {
            return false;
        }
    }
    let path = Path::new(cmd.get_program());
    path.is_absolute() && path.parent().is_some_and(|dir| dir.join("lib/std/std.zig").is_file()) && path.canonicalize().is_ok_and(|real| real == path)
}

fn probe(cmd: &mut Command, what: Query) -> Result<Record, String> {
    if what == Query::Version {
        let value = answer(query(cmd), "version")?;
        if !value.starts_with("0.16.") && !value.starts_with("0.17.") {
            return Err("Hub requires Zig 0.16 or 0.17".into());
        }
        return Ok(Record { value, toolchain: None });
    }
    // Start the two read-only queries together for a direct installation.
    // Keep launchers sequential. Always reap both children, including if
    // resolution fails or changes while the queries run.
    let program = Path::new(cmd.get_program());
    let mut early = None;
    if what == Query::Both && overlap_queries(cmd, std::thread::available_parallelism().map_or(1, |n| n.get()), |key| env::var(key).ok()) {
        early = query(command_like(cmd, program).args(cmd.get_args())).ok();
    }
    let speculative = early.is_some();
    let toolchain = (what != Query::Builtin).then(|| Toolchain::resolve(cmd)).transpose();
    let builtin = (what != Query::Env)
        .then(|| {
            let child = match early {
                Some(child) => Ok(child),
                None => {
                    let exe = match &toolchain {
                        Ok(Some(compiler)) => Path::new(&compiler.zig_exe),
                        _ => program,
                    };
                    query(command_like(cmd, exe).args(cmd.get_args()))
                }
            };
            answer(child, "--show-builtin")
        })
        .transpose();
    let toolchain = toolchain?;
    if speculative && toolchain.as_ref().is_none_or(|t| Path::new(&t.zig_exe) != program) {
        return Err("Zig changed during toolchain probe".into());
    }
    let value = builtin?.unwrap_or_default();
    if what != Query::Env {
        object_format(&value).ok_or("zig --show-builtin gives no object format")?;
    }
    Ok(Record { value, toolchain })
}

type Slot = Arc<Mutex<Option<Record>>>;
static SESSION: LazyLock<Mutex<BTreeMap<String, Slot>>> = LazyLock::new(Mutex::default);

// Bind the serialized answer to its query. Torn, corrupt or misplaced
// records are misses, including a handoff for a different compiler.
fn encode(id: &str, record: &Record) -> Option<String> {
    let body = serde_json::to_string(&(id, record)).ok()?;
    Some(format!("{}\n{body}", crate::hash::hex_of(body.as_bytes())))
}

fn decode(id: &str, encoded: &str) -> Option<Record> {
    let (digest, body) = encoded.split_once('\n')?;
    if !crate::hash::matches(body.as_bytes(), digest) {
        return None;
    }
    let (name, record): (String, Record) = serde_json::from_str(body).ok()?;
    (name == id && record.valid()).then_some(record)
}

#[cfg(unix)]
fn disk_id(cmd: &Command, what: Query, id: &str) -> Option<String> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if what == Query::Env {
        return apple::key(cmd, id);
    }
    if what != Query::Both {
        return None;
    }
    if fixed_target(cmd) {
        return Some(id.to_owned());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    return apple::key(cmd, id);
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    None
}

#[cfg(unix)]
fn persistable(cmd: &Command, result: &Record) -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let target = || fixed_target(cmd) || apple::standalone(cmd, result);
    // Everywhere else, `disk_id` names queries of a fixed target only.
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let target = || true;
    result.direct(cmd) && target()
}

fn cached(cmd: &mut Command, what: Query) -> Result<Record, String> {
    let Some(id) = key(cmd, what) else {
        return probe(cmd, what);
    };
    if what == Query::Both
        && let Ok(encoded) = env::var(HUB_QUERY)
        && let Some(hit) = decode(&id, &encoded)
        && hit.direct(cmd)
    {
        return Ok(hit);
    }
    let slot = SESSION.lock().unwrap().entry(id.clone()).or_default().clone();
    let mut slot = slot.lock().unwrap();
    if let Some(hit) = slot.as_ref().filter(|v| v.valid()) {
        return Ok(hit.clone());
    }
    // A builtin alone has no zig_exe to check. A standalone Apple
    // distribution can also cache its direct, validated environment.
    #[cfg(unix)]
    let disk = disk_id(cmd, what, &id).map(|name| {
        let path = store::forge_home().join("cache").join(frontend_cache::ZIG).join(&name);
        (name, path)
    });
    #[cfg(unix)]
    if let Some((name, path)) = &disk
        && let Ok(encoded) = fs::read_to_string(path)
        && let Some(hit) = decode(name, &encoded)
        && persistable(cmd, &hit)
    {
        frontend_cache::touch(path);
        *slot = Some(hit.clone());
        return Ok(hit);
    }
    let result = probe(cmd, what)?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let result = {
        let mut result = result;
        if what == Query::Both
            && let Some(flags) = apple::ir_target(cmd, &result)
            && let Some(compiler) = &mut result.toolchain
        {
            compiler.ir_target = Some(flags);
        }
        result
    };
    if key(cmd, what).as_ref() != Some(&id) || !result.valid() {
        return Err("Zig changed during toolchain probe".into());
    }
    // Publish atomically. Even the lock file is unnecessary for launchers.
    #[cfg(unix)]
    if let Some((name, path)) = disk
        && persistable(cmd, &result)
        && disk_id(cmd, what, &id).as_ref() == Some(&name)
        && let Ok(_lease) = frontend_cache::lease(path.parent().unwrap())
        && let Ok(_lock) = LockedFile::cache_entry(&path)
        && let Some(encoded) = encode(&name, &result)
    {
        let _ = super::write_object(&path, encoded.as_bytes());
    }
    *slot = Some(result.clone());
    Ok(result)
}

/// One selection for the runtime, every module and the wrapped frontend.
/// The handoff is keyed to the resolved command the child will actually run.
pub(crate) struct Hub {
    pub compiler: Toolchain,
    pub builtin: String,
    handoff: Option<String>,
}

impl Hub {
    pub(crate) fn command(&self, template: &Command) -> Command {
        command_like(template, Path::new(&self.compiler.zig_exe))
    }

    pub(crate) fn share(&self, frontend: &mut Command) {
        if let Some(encoded) = &self.handoff {
            frontend.env(HUB_QUERY, encoded);
        }
    }
}

pub(crate) fn hub(cmd: &Command) -> Option<Hub> {
    if cfg!(windows) || env::var_os("ZIG_LIB_DIR").is_some() {
        return None;
    }
    let mut query = command_like(cmd, Path::new(cmd.get_program()));
    query.args(cmd.get_args()).args(["-fno-compiler-rt", "--show-builtin"]);
    let record = cached(&mut query, Query::Both).ok()?;
    let compiler = record.toolchain.as_ref()?;
    let mut pinned = command_like(cmd, Path::new(&compiler.zig_exe));
    pinned.args(query.get_args());
    let handoff = key(&pinned, Query::Both)
        .and_then(|id| encode(&id, &record))
        .filter(|encoded| encoded.len() <= 16 * 1024);
    Some(Hub {
        compiler: record.toolchain?,
        builtin: record.value,
        handoff,
    })
}

pub(crate) fn modern(cmd: &mut Command) -> Result<bool, String> {
    Ok(cached(cmd.arg("version"), Query::Version)?.value.starts_with("0.17."))
}

pub(super) fn environment(zig: &Path) -> Result<Toolchain, String> {
    cached(&mut Command::new(zig), Query::Env)?
        .toolchain
        .ok_or("missing Zig environment".into())
}

pub(super) fn describe(cmd: &mut Command) -> Result<(String, Toolchain), String> {
    let result = cached(cmd.arg("--show-builtin"), Query::Both)?;
    Ok((result.value, result.toolchain.ok_or("missing Zig environment")?))
}

pub(super) fn builtin(cmd: &mut Command) -> Result<String, String> {
    cmd.arg("--show-builtin");
    // The stand-in's real-zig symlink points to the resolved compiler.
    // Recheck the target before using a persisted native description.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Ok(real) = Path::new(cmd.get_program()).canonicalize() {
        let mut direct = command_like(cmd, &real);
        direct.args(cmd.get_args());
        if apple::key(&direct, "runner").is_some() {
            let hit = cached(&mut direct, Query::Both)?;
            if hit.direct(cmd) {
                return Ok(hit.value);
            }
        }
    }
    Ok(cached(cmd, Query::Builtin)?.value)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    #[test]
    fn only_direct_installations_with_spare_jobs_overlap_queries() {
        let temp = PrivateDir::new("probe-layout").unwrap();
        let dir = temp.path().canonicalize().unwrap();
        let zig = dir.join("zig");
        fs::write(&zig, "direct").unwrap();
        let cmd = Command::new(&zig);
        assert!(!overlap_queries(&cmd, 4, |_| None));
        fs::create_dir_all(dir.join("lib/std")).unwrap();
        fs::write(dir.join("lib/std/std.zig"), "").unwrap();
        assert!(overlap_queries(&cmd, 4, |_| None));
        assert!(!overlap_queries(&cmd, 1, |_| None));
        assert!(!overlap_queries(Command::new(&zig).arg("-j1"), 4, |_| None));
        assert!(overlap_queries(Command::new(&zig).arg("-j4"), 4, |_| None));
        for limit in ["FORGE_JOBS", "CARGO_BUILD_JOBS"] {
            assert!(!overlap_queries(&cmd, 4, |k| (k == limit).then(|| "1".into())));
        }
        let link = dir.join("wrapper");
        std::os::unix::fs::symlink(&zig, &link).unwrap();
        assert!(!overlap_queries(&Command::new(link), 4, |_| None));
    }

    #[test]
    fn exact_command_environment_and_binary_identity() {
        let temp = PrivateDir::new("probe-key").unwrap();
        let zig = temp.path().join("zig");
        fs::write(&zig, "first").unwrap();
        let command = || {
            let mut c = Command::new(&zig);
            c.args(["build-obj", "-target", "aarch64-linux", "-mcpu=baseline", "-Osafe"]);
            c
        };
        let original = key(&command(), Query::Both).unwrap();
        for name in [
            "ZIG_GLOBAL_CACHE_DIR",
            "ZIG_LOCAL_CACHE_DIR",
            "ZIG_LIB_DIR",
            "MACOSX_DEPLOYMENT_TARGET",
            "SDKROOT",
        ] {
            let empty = key(command().env(name, ""), Query::Both).unwrap();
            assert_ne!(empty, key(command().env_remove(name), Query::Both).unwrap());
            assert_ne!(empty, key(command().env(name, "/new"), Query::Both).unwrap());
        }
        let mtime = zig.metadata().unwrap().modified().unwrap();
        fs::write(&zig, "other").unwrap();
        fs::File::options()
            .write(true)
            .open(&zig)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        assert_ne!(original, key(&command(), Query::Both).unwrap());
    }
}
