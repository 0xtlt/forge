//! Small, successful driver queries shared by independent native compiler
//! processes. Never cache a user's command, a source lookup or a failed
//! invocation. Keep the executable spelling as well as the resolved driver:
//! invoking the same binary as clang and clang++ can select different defaults.

use crate::file_lock::LockedFile;
use crate::hash::Hasher;
use crate::{native_cache, store};
use base64::Engine as _;
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::Read;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output};

const LIMIT: usize = 1 << 20;
const ENTRIES: usize = 64;
const FILE: &str = "native-driver-queries-v1";
// A custom executable can invoke Forge again while we hold a query lock.
pub(super) const ACTIVE: &str = "__FORGE_CC_QUERY";

pub(super) struct Driver<'a> {
    path: &'a Path,
    pub(super) identity: String,
    key: String,
}

impl<'a> Driver<'a> {
    pub(super) fn new(path: &'a Path) -> Option<Self> {
        // Cargo already has a session memo. Xcode's developer tools can
        // change underneath their launchers and have their own resolver.
        if !cfg!(target_os = "linux")
            || env::var_os("__FORGE_SESSION").is_some()
            || env::var_os(ACTIVE).is_some()
            || super::OPAQUE_ENV
                .iter()
                .chain(&["LD_PRELOAD", "LD_AUDIT"])
                .any(|s| env::var_os(s).is_some())
        {
            return None;
        }
        let before = store::FileIdentity::from_path(path)?;
        let identity = native_cache::compiler_identity(path)?;
        let key = stamp(path, &identity)?;
        (before == store::FileIdentity::from_path(path)?).then_some(Self {
            path,
            identity,
            key,
        })
    }

    pub(super) fn revalidate(&self) -> Option<()> {
        (Self::new(self.path)?.key == self.key).then_some(())
    }

    pub(super) fn key(&self, args: &[&str]) -> String {
        let mut h = Hasher::derive_key("forge cc driver query v1");
        h.field(&self.key);
        for arg in args {
            h.field(arg);
        }
        // A helper earlier on an unchanged PATH can appear between builds.
        // The helper bytes themselves are checked by compiler_info.
        if let [option] = args
            && let Some(program) = option.strip_prefix("-print-prog-name=")
        {
            let dirs =
                env::split_paths(&env::var_os("PATH").unwrap_or_default()).collect::<Vec<_>>();
            if let Some(found) = native_cache::find(&dirs, OsStr::new(program)) {
                h.field(found.as_os_str().as_encoded_bytes());
            }
        }
        h.hex()
    }

    /// The caller sets LC_ALL=C for the version. Program names are still
    /// resolved and the helpers content-hashed on *every* compilation.
    pub(super) fn output(&self, option: &str, cmd: &mut Command) -> Option<Output> {
        debug_assert!(option == "-v" || option.starts_with("-print-prog-name="));
        let version = option == "-v";
        self.query(self.key(&[option]), cmd, version, |bytes| {
            if version {
                bytes
                    .split(|&b| b == b'\n')
                    .any(|line| line.starts_with(b"Target: "))
            } else {
                program_name(bytes).is_some()
            }
        })
    }

    pub(super) fn include_dirs(&self, cmd: &mut Command, identity: &str) -> Option<Output> {
        let cwd = env::current_dir().ok()?;
        let mut args = vec!["include directories", identity, cwd.to_str()?];
        args.extend(
            cmd.get_args()
                .map(|arg| arg.to_str())
                .collect::<Option<Vec<_>>>()?,
        );
        let key = self.key(&args);
        self.query(key, cmd, true, |bytes| {
            // A duplicate may stop aliasing another directory. The printed
            // list cannot tell us whether it still aliases that directory.
            if memchr::memmem::find(bytes, b"ignoring duplicate directory").is_some() {
                return false;
            }
            let Some(paths) = super::parse_system_search_dirs(bytes) else {
                return false;
            };
            paths.entries.iter().all(|entry| {
                let (super::SearchEntry::Dir(path) | super::SearchEntry::Framework(path)) = entry;
                path.is_absolute() && path.is_dir()
            }) && paths
                .missing
                .iter()
                .all(|p| p.is_absolute() && super::path_is_absent(p))
        })
    }

    fn query(
        &self,
        key: String,
        cmd: &mut Command,
        diagnostic: bool,
        valid: impl Fn(&[u8]) -> bool,
    ) -> Option<Output> {
        let file = store::forge_home().join("cache").join(FILE);
        let hit = |text: &str| {
            let bytes = lookup(text, &key)?;
            if !valid(&bytes) {
                return None;
            }
            let (stdout, stderr) = if diagnostic {
                (vec![], bytes)
            } else {
                (bytes, vec![])
            };
            Some(Output {
                status: ExitStatus::from_raw(0),
                stdout,
                stderr,
            })
        };
        // Even a live answer that will never be written here contributes
        // to the compiler identity used by the object cache.
        let run = |cmd: &mut Command| {
            let out = crate::child::output(cmd).ok()?;
            self.revalidate()?;
            Some(out)
        };
        let cached = read(&file);
        // A driver with an active configuration can read nested files.
        // Trust its helper names only if its version is itself cacheable.
        let version = self.key(&["-v"]);
        if key != version && lookup(&cached, &version).is_none() {
            return run(cmd);
        }
        if let Some(out) = hit(&cached) {
            return Some(out);
        }
        let Ok(_lock) = LockedFile::cache_entry(&file) else {
            return run(cmd);
        };
        // A sibling may have published while this process waited. Lock the
        // stable sibling, never the record that is about to be renamed.
        self.revalidate()?;
        let known = read(&file);
        if let Some(out) = hit(&known) {
            return Some(out);
        }
        let out = run(cmd.env(ACTIVE, "1"))?;
        let (answer, other) = if diagnostic {
            (&out.stderr, &out.stdout)
        } else {
            (&out.stdout, &out.stderr)
        };
        if out.status.success()
            && other.is_empty()
            && !answer.is_empty()
            && answer.len() <= LIMIT / 4
            && valid(answer)
            && !String::from_utf8_lossy(answer).contains("Configuration file:")
            && !String::from_utf8_lossy(answer).contains("Reading specs from ")
        {
            let body = insert(&known, &key, answer);
            let _ = crate::wrapper::write_artifact_record(&file, &body);
        }
        Some(out)
    }
}

pub(super) fn program_name(bytes: &[u8]) -> Option<&str> {
    let name = std::str::from_utf8(bytes).ok()?.trim();
    (!name.is_empty()).then_some(name)
}

fn stamp(path: &Path, identity: &str) -> Option<String> {
    let resolved = path.canonicalize().ok()?;
    let mut h = Hasher::derive_key("forge cc driver environment v1");
    h.field(identity);
    h.field(path.as_os_str().as_encoded_bytes());
    h.field(resolved.as_os_str().as_encoded_bytes());
    native_cache::hash_metadata(&mut h, &fs::metadata(&resolved).ok()?);
    for name in [
        "PATH",
        "HOME",
        "XDG_CONFIG_HOME",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "GCC_EXEC_PREFIX",
        "COMPILER_PATH",
        "CLANG_CONFIG_FILE_USER_DIR",
        "CLANG_CONFIG_FILE_SYSTEM_DIR",
        "LANG",
        "LC_ALL",
        "LC_MESSAGES",
        "LC_CTYPE",
        "GCC_COLORS",
        "CLANG_NO_DEFAULT_CONFIG",
        "SDKROOT",
    ] {
        h.field(name);
        let value = env::var_os(name);
        h.field([u8::from(value.is_some())]);
        h.field(value.unwrap_or_default().as_encoded_bytes());
    }
    // A newly installed driver configuration or GCC version can change
    // the answer without modifying the executable. Configured invocations
    // themselves stay on the live path (configuration files can nest).
    let bin = resolved.parent()?;
    let cwd = env::current_dir().ok()?;
    let mut dirs = vec![
        path.parent()?.to_owned(),
        bin.to_owned(),
        bin.parent()?.join("etc/clang"),
        PathBuf::from("/etc/clang"),
        PathBuf::from("/usr/lib/gcc"),
        PathBuf::from("/usr/lib/gcc-cross"),
        bin.parent()?.join("lib/gcc"),
    ];
    for var in [
        "HOME",
        "XDG_CONFIG_HOME",
        "CLANG_CONFIG_FILE_USER_DIR",
        "CLANG_CONFIG_FILE_SYSTEM_DIR",
    ] {
        if let Some(base) = env::var_os(var) {
            let dir = PathBuf::from(base);
            dirs.push(match var {
                "HOME" => dir.join(".config/clang"),
                "XDG_CONFIG_HOME" => dir.join("clang"),
                _ => dir,
            });
        }
    }
    dirs.sort_unstable();
    dirs.dedup();
    for dir in dirs {
        h.field(dir.as_os_str().as_encoded_bytes());
        match fs::metadata(&dir) {
            Ok(md) if md.is_dir() => {
                if dir == cwd || dir.file_name()? == "clang" {
                    // Object files written next to a driver are not changes
                    // to that driver. Reject configs, including broken links.
                    for entry in fs::read_dir(&dir).ok()? {
                        if entry.ok()?.path().extension() == Some(OsStr::new("cfg")) {
                            return None;
                        }
                    }
                    h.field("no configurations");
                } else {
                    native_cache::hash_metadata(&mut h, &md);
                }
                if matches!(dir.file_name()?.to_str()?, "gcc" | "gcc-cross") {
                    let mut targets = fs::read_dir(&dir)
                        .ok()?
                        .map(|entry| Some(entry.ok()?.path()))
                        .collect::<Option<Vec<_>>>()?;
                    targets.sort_unstable();
                    for target in targets {
                        h.field(target.as_os_str().as_encoded_bytes());
                        native_cache::hash_metadata(&mut h, &fs::metadata(target).ok()?);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => h.field("absent"),
            _ => return None,
        }
    }
    Some(h.hex())
}

pub(super) fn read(path: &Path) -> String {
    let mut text = String::new();
    if let Ok(file) = store::open_regular(path)
        && file
            .take(LIMIT as u64 + 1)
            .read_to_string(&mut text)
            .is_ok()
        && text.len() <= LIMIT
    {
        return text;
    }
    String::new()
}

fn checksum(key: &str, value: &str) -> String {
    let mut h = Hasher::derive_key("forge cc driver answer v1");
    h.field(key);
    h.field(value);
    h.hex()
}

fn lookup(text: &str, key: &str) -> Option<Vec<u8>> {
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(' '))?;
    let (digest, answer) = line.split_once(' ')?;
    if digest != checksum(key, answer) {
        return None;
    }
    super::BASE64.decode(answer).ok()
}

fn insert(known: &str, key: &str, answer: &[u8]) -> String {
    let encoded = super::BASE64.encode(answer);
    let mut body = format!("{key} {} {encoded}\n", checksum(key, &encoded));
    for line in known
        .lines()
        .filter(|s| !s.starts_with(key))
        .take(ENTRIES - 1)
    {
        if body.len() + line.len() + 1 > LIMIT {
            break;
        }
        body.push_str(line);
        body.push('\n');
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::os::unix::fs::symlink;

    #[test]
    fn records_are_bound_to_the_query_and_bounded() {
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let body = insert("", &a, b"driver\n\xff");
        assert_eq!(lookup(&body, &a).unwrap(), b"driver\n\xff");
        assert!(lookup(&body.replace(&a, &b), &b).is_none());
        assert!(lookup(&body[..body.len() - 3], &a).is_none());
        let mut body = insert(&body, &a, b"new");
        assert_eq!(lookup(&body, &a).unwrap(), b"new");
        assert_eq!(body.lines().count(), 1);
        for n in 0..ENTRIES {
            body = insert(&body, &format!("{n:064x}"), b"version");
        }
        assert_eq!(body.lines().count(), ENTRIES);
        assert!(lookup(&body, &a).is_none());
        let large = vec![0; LIMIT / 4];
        for n in 0..5 {
            body = insert(&body, &format!("{n:064x}"), &large);
        }
        assert!(body.len() <= LIMIT);
        assert_eq!(lookup(&body, &format!("{:064x}", 4)).unwrap(), large);
    }

    #[test]
    fn driver_stamp_includes_invocation_name_target_metadata_and_contents() {
        let dir = PrivateDir::new("probe-stamp").unwrap();
        let driver = dir.path().join("driver");
        let alias = dir.path().join("clang++");
        let other = dir.path().join("other");
        fs::write(&driver, "same").unwrap();
        fs::write(&other, "same").unwrap();
        symlink(&driver, &alias).unwrap();
        let original = stamp(&alias, "content").unwrap();
        assert_ne!(original, stamp(&driver, "content").unwrap());
        assert_ne!(original, stamp(&alias, "other content").unwrap());
        let file = fs::File::open(&driver).unwrap();
        file.set_modified(std::time::UNIX_EPOCH).unwrap();
        let touched = stamp(&alias, "content").unwrap();
        assert_ne!(original, touched);
        fs::write(&driver, "longer").unwrap();
        let longer = stamp(&alias, "content").unwrap();
        assert_ne!(touched, longer);
        fs::rename(&other, &driver).unwrap();
        assert_ne!(longer, stamp(&alias, "content").unwrap());
    }
}
