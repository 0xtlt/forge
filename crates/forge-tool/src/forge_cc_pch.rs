//! Automatic precompiled headers for closed libc++ prefixes. Reprocess the
//! prefix once per invocation: even a negative __has_include or include_next
//! in a platform shim is resolved again by this exact Clang. A matching list
//! of positive files alone cannot certify that the lookup still means the
//! same thing.

use super::{cc, compiler, ended, native};
use crate::{
    hash::{self, Hasher},
    private_tmp::PrivateDir,
    store::{self, FileIdentity},
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

// Conservative relative costs, in units of one plain frontend wave.
// Construction, hashing, consumption and 20% headroom are all charged.
// An existing, validated prefix never pays the construction hurdle.
pub(super) fn worth_building(misses: usize, workers: usize) -> bool {
    let waves = misses.div_ceil(workers);
    let plain = waves * 100;
    let shared = 145 + 25 + waves * 20;
    misses > 4 && shared * 5 <= plain * 4
}

pub(super) fn standard_header(name: &str) -> bool {
    matches!(
        name,
        "algorithm"
            | "array"
            | "atomic"
            | "bit"
            | "chrono"
            | "cmath"
            | "complex"
            | "concepts"
            | "deque"
            | "exception"
            | "format"
            | "functional"
            | "future"
            | "iomanip"
            | "iostream"
            | "iterator"
            | "limits"
            | "list"
            | "map"
            | "memory"
            | "mutex"
            | "numeric"
            | "optional"
            | "queue"
            | "random"
            | "ranges"
            | "set"
            | "span"
            | "sstream"
            | "stack"
            | "stdexcept"
            | "string"
            | "string_view"
            | "thread"
            | "tuple"
            | "type_traits"
            | "unordered_map"
            | "unordered_set"
            | "utility"
            | "variant"
            | "vector"
    )
}

fn is_apple_sdk_root(sdk_root: &Path) -> bool {
    if sdk_root.starts_with("/Library/Developer/CommandLineTools/SDKs") {
        return true;
    }
    let mut parts = sdk_root.components();
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next(), parts.next()),
        (
            Some(std::path::Component::RootDir),
            Some(std::path::Component::Normal(apps)),
            Some(std::path::Component::Normal(app)),
            Some(std::path::Component::Normal(contents)),
            Some(std::path::Component::Normal(developer)),
        ) if apps == "Applications"
            && app.to_str().is_some_and(|name| name.starts_with("Xcode") && name.ends_with(".app"))
            && contents == "Contents"
            && developer == "Developer"
    )
}

fn guarded(name: &str, data: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(data) else { return false };
    let guard = format!("_LIBCPP_{}", name.to_ascii_uppercase());
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with("//"));
    lines.next() == Some(format!("#ifndef {guard}").as_str())
        && lines.next() == Some(format!("#define {guard}").as_str())
        && lines.next_back() == Some(format!("#endif // {guard}").as_str())
        && !["__FILE", "__INCLUDE_LEVEL__", "__BASE_FILE__", "__TIME__", "__DATE__", "__TIMESTAMP__", "__COUNTER__", "include_next"]
            .iter()
            .any(|needle| text.contains(needle))
}

// Remember both the link and its referent. FileIdentity includes ctime,
// nanoseconds, device and inode. Directory changes invalidate negative
// lookups during the interval between discovery and publication.
#[derive(PartialEq)]
struct Stamp {
    link: FileIdentity,
    target: FileIdentity,
}

fn stamp(path: &Path) -> Option<Stamp> {
    let metadata = fs::symlink_metadata(path).ok()?;
    let link = FileIdentity::from_metadata(&metadata)?;
    let target = if metadata.is_symlink() { FileIdentity::from_path(path)? } else { link };
    Some(Stamp { link, target })
}

pub(super) struct Pch {
    pub(super) path: PathBuf,
    id: Stamp,
}

impl Pch {
    pub(super) fn unchanged(&self) -> bool {
        stamp(&self.path).as_ref() == Some(&self.id)
    }
}

struct Built {
    stage: PrivateDir,
    deps: Vec<PathBuf>,
    sha: String,
}

fn build(driver: &Command, options: &[String], header: &Path) -> Option<Built> {
    if ended() {
        return None;
    }
    let stage = PrivateDir::new_in(header.parent()?, "pch").ok()?;
    let temp = stage.path().join("new.pch");
    let dep = stage.path().join("creation.d");
    let out = compiler(driver)
        .args(options)
        .args(["-x", "c++-header", "-MD", "-MT", cc::DEPS_TARGET, "-MF"])
        .arg(&dep)
        .arg(header)
        .arg("-o")
        .arg(&temp)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() || !out.stdout.is_empty() || !out.stderr.is_empty() || ended() {
        return None;
    }
    let deps = cc::listed_files(&fs::read(dep).ok()?)?;
    let sha = hash::hex_of(&fs::read(temp).ok()?);
    Some(Built { stage, deps, sha })
}

// Capture search roots before starting even a speculative plain frontend.
// A missing directory is a negative lookup, other lookup errors are opaque.
pub(super) struct Search {
    files: BTreeMap<PathBuf, Option<Stamp>>,
    started: SystemTime,
    cold: bool,
}

impl Search {
    pub(super) fn new(argv: &[String], cold: bool) -> Option<Self> {
        let mut files = BTreeMap::new();
        for (i, flag) in argv.iter().enumerate() {
            let path = match flag.as_str() {
                "-I" | "-internal-isystem" | "-internal-externc-isystem" | "-internal-iframework" => PathBuf::from(argv.get(i + 1)?),
                _ => match flag.strip_prefix("-I") {
                    Some(path) => PathBuf::from(path),
                    None => continue,
                },
            };
            let id = match fs::symlink_metadata(&path) {
                Ok(_) => Some(stamp(&path)?),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(_) => return None,
            };
            files.insert(path, id);
        }
        Some(Self { files, started: SystemTime::now(), cold })
    }
}

pub(super) struct Prefix {
    built: Option<Built>,
    replay: Option<Replay>,
    header: PathBuf,
    deps: Vec<PathBuf>,
    pub(super) digest: String,
    files: BTreeMap<PathBuf, Option<Stamp>>,
}

impl Prefix {
    pub(super) fn unchanged(&self) -> bool {
        self.files.iter().all(|(p, id)| match id {
            Some(id) => stamp(p).as_ref() == Some(id),
            None => fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
        })
    }

    pub(super) fn replay(&self, skeleton: &str, dep: &native::DepSpec) -> Option<String> {
        let replay = self.replay.as_ref()?;
        if dep.user_only {
            return Some(skeleton.to_owned());
        }
        let (main, phony) = rule(skeleton)?;
        Some(format!("{main}{}{phony}{}", replay.includes, if dep.phony { &replay.phony } else { "" }))
    }

    // Hub consumes only the phony rules of its private -MD -MP file.
    // The main source is already an explicit input. No other user headers
    // are eligible, and any unexpected dependency forces a plain retry.
    #[cfg(target_os = "macos")]
    pub(super) fn hub_dependencies(&self, dep: &Path, source: &Path) -> Option<()> {
        let text = fs::read_to_string(dep).ok()?;
        let known: std::collections::HashSet<_> = self.deps.iter().map(PathBuf::as_path).collect();
        // With a PCH, -MP gives the main source a phony rule as well.
        for path in crate::wrapper::parse_depinfo(&text).0 {
            let path = Path::new(path.as_ref());
            if path != source && !known.contains(path) {
                return None;
            }
        }
        let mut phony = String::new();
        for path in self.deps.iter().filter(|p| *p != &self.header) {
            phony.push_str(&path.to_str()?.replace(' ', "\\ "));
            phony.push_str(":\n");
        }
        fs::write(dep, phony).ok()
    }

    pub(super) fn prepare(
        driver: &Command,
        options: &[String],
        argv: &[String],
        prefix: &str,
        dir: &Path,
        scratch: &Path,
        search: Search,
    ) -> Option<Self> {
        if !cfg!(target_os = "macos") || ended() {
            return None;
        }
        let value = |key| argv.windows(2).find(|a| a[0] == key).map(|a| PathBuf::from(&a[1]));
        let sdk = value("-isysroot")?;
        let resource = value("-resource-dir")?.join("include");
        let libcxx = sdk.join("usr/include/c++/v1");
        let sdk_root = sdk.canonicalize().ok()?;
        let builtin = resource.canonicalize().ok()?;
        if !is_apple_sdk_root(&sdk_root) {
            return None;
        }
        store::create_private_dir_all(dir).ok()?;
        let header = dir.join("prefix.hpp");
        if fs::read(&header).ok().as_deref() != Some(prefix.as_bytes()) {
            crate::wrapper::write_artifact_record(&header, prefix).ok()?;
        }
        let Search { mut files, started, cold } = search;
        files.insert(header.clone(), Some(stamp(&header)?));
        // With an empty Store there are no candidate objects. Overlap the
        // serial parse with dependency discovery, but keep its output private
        // until both walks agree and all inputs have been rechecked.
        let inspect = || {
            let dep = scratch.join("prefix.d");
            let out = compiler(driver)
                .args(options)
                .args(["-x", "c++-header", "-E", "-dD", "-MD", "-MP", "-MT", cc::DEPS_TARGET, "-MF"])
                .arg(&dep)
                .arg(&header)
                .stdin(Stdio::null())
                .output()
                .ok()?;
            if !out.status.success() || !out.stderr.is_empty() || ended() {
                return None;
            }
            let make = fs::read_to_string(dep).ok()?;
            let (rule, phony) = rule(&make)?;
            let deps = cc::listed_files(rule.as_bytes())?;
            let replay = Replay::from_creation(&deps, &header, rule, phony);
            let mut h = Hasher::derive_key("forge cc prefix inputs v1");
            h.field(out.stdout);
            h.field(super::fingerprint(driver, argv)?);
            let mut required = BTreeMap::new();
            for line in prefix.lines() {
                let name = line.strip_prefix("#include <")?.strip_suffix('>')?;
                required.insert(libcxx.join(name), name);
            }
            for path in &deps {
                if path == &header {
                    continue;
                }
                let real = path.canonicalize().ok()?;
                if !real.starts_with(&sdk_root) && !real.starts_with(&builtin) {
                    return None;
                }
                let id = stamp(path)?;
                if !id.target.settled(started) || !id.link.settled(started) {
                    return None;
                }
                let data = fs::read(path).ok()?;
                if [b"__TIME__".as_slice(), b"__TIMESTAMP__", b"__DATE__", b"__COUNTER__", b"__BASE_FILE__", b"__INCLUDE_LEVEL__"]
                    .iter()
                    .any(|needle| memchr::memmem::find(&data, needle).is_some())
                {
                    return None;
                }
                if let Some(name) = required.remove(path)
                    && !guarded(name, &data)
                {
                    return None;
                }
                h.field(path.as_os_str().as_encoded_bytes());
                h.field(real.as_os_str().as_encoded_bytes());
                h.field(&data);
                files.insert(path.clone(), Some(id));
                for parent in path.ancestors().skip(1) {
                    if !files.contains_key(parent) {
                        let dir = stamp(parent)?;
                        if !dir.link.settled(started) || !dir.target.settled(started) {
                            return None;
                        }
                        files.insert(parent.to_owned(), Some(dir));
                    }
                }
            }
            if !required.is_empty() || !deps.contains(&header) {
                return None;
            }
            for (path, id) in &files {
                h.field(path.as_os_str().as_encoded_bytes());
                if let Some(id) = id {
                    h.field(native::format_file_id(&id.link));
                    h.field(native::format_file_id(&id.target));
                }
            }
            Some((deps, h.hex(), files, replay))
        };
        let (proof, built) = std::thread::scope(|s| {
            let early = cold.then(|| s.spawn(|| build(driver, options, &header)));
            (inspect(), early.and_then(|worker| worker.join().ok().flatten()))
        });
        let (deps, digest, files, replay) = proof?;
        if cold && built.is_none() {
            return None;
        }
        let this = Self { header, deps, digest, files, built, replay };
        this.unchanged().then_some(this)
    }

    fn cached(&self, path: &Path, record: &Path) -> Option<Pch> {
        let text = fs::read_to_string(record).ok()?;
        let (closure, expected) = text.split_once(' ')?;
        if closure != self.digest {
            return None;
        }
        let id = stamp(path)?;
        if !hash::matches(&fs::read(path).ok()?, expected) {
            return None;
        }
        let pch = Pch { path: path.to_owned(), id };
        (pch.unchanged() && self.unchanged()).then_some(pch)
    }

    pub(super) fn acquire(&mut self, driver: &Command, options: &[String], misses: usize, workers: usize) -> Option<(Pch, &'static str)> {
        let dir = self.header.parent()?;
        let path = dir.join("prefix.pch");
        let record = dir.join("record");
        if let Some(pch) = self.cached(&path, &record) {
            return Some((pch, "reusing precompiled system headers"));
        }
        if !worth_building(misses, workers) || ended() {
            return None;
        }
        let Built { stage, deps, sha } = self.built.take().or_else(|| build(driver, options, &self.header))?;
        // The serialized AST and the replayed prefix must have exactly the
        // same dependency sequence, including the driver's SDK entries.
        if deps != self.deps || !self.unchanged() || ended() {
            return None;
        }
        let temp = stage.path().join("new.pch");
        let before = stamp(&temp)?;
        if !hash::matches(&fs::read(&temp).ok()?, &sha) || stamp(&temp).as_ref() != Some(&before) || ended() {
            return None;
        }
        fs::rename(temp, &path).ok()?;
        let id = stamp(&path)?;
        if id.target.dev != before.target.dev || id.target.ino != before.target.ino || !self.unchanged() {
            return None;
        }
        crate::wrapper::write_artifact_record(&record, &format!("{} {sha}", self.digest)).ok()?;
        let result = Pch { path, id };
        result.unchanged().then_some((result, "built precompiled system headers"))
    }
}

// Separate the first Make rule from -MP phony rules without splitting
// escaped spaces, dollar signs or multiple custom targets.
fn rule(text: &str) -> Option<(&str, &str)> {
    let end = text.match_indices('\n').find(|(i, _)| !text[..*i].ends_with('\\'))?.0;
    Some((&text[..end], &text[end + 1..]))
}

// The prefix walk, checked against creation.d, contains optional driver
// entries, the generated header, then only system includes. Preserve the
// *bytes* of Clang's continuation lines and phony targets. If the first
// include might share a line with a short source, use full native replay.
struct Replay {
    includes: String,
    phony: String,
}

impl Replay {
    fn from_creation(deps: &[PathBuf], header: &Path, main: &str, phony: &str) -> Option<Self> {
        let at = deps.iter().position(|p| p == header)?;
        let first = deps.get(at + 1)?.to_str()?;
        if first.len() < 80 || first.contains([' ', '\t', '\\', '$', '#']) {
            return None;
        }
        let start = main.find(&format!(" \\\n  {first}"))?;
        let rules = phony.find(&format!("{first}:\n"))?;
        Some(Self { includes: format!("{}\n", &main[start..]), phony: phony[rules..].to_owned() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charge_serial_work_only_to_remaining_misses() {
        for workers in [1, 4, 14] {
            assert!(!worth_building(4, workers));
        }
        assert!(!worth_building(8, 4));
        assert!(worth_building(16, 4));
        assert!(worth_building(32, 4));
        assert!(!worth_building(16, 14));
    }

    #[test]
    fn versioned_xcode_and_command_line_tools_sdk_roots_are_accepted() {
        for path in [
            "/Library/Developer/CommandLineTools/SDKs/MacOSX15.sdk",
            "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
            "/Applications/Xcode_16.4.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX15.5.sdk",
            "/Applications/Xcode-beta.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX26.sdk",
        ] {
            assert!(is_apple_sdk_root(Path::new(path)), "{path}");
        }
        for path in [
            "/tmp/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
            "/Applications/Other.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
            "/Applications/Xcode_16.4.app/Other/Developer/SDKs/MacOSX.sdk",
        ] {
            assert!(!is_apple_sdk_root(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn public_headers_need_a_real_guard_and_no_observable_prefix() {
        let header = |body| format!("#ifndef _LIBCPP_MAP\n#define _LIBCPP_MAP\n{body}\n#endif // _LIBCPP_MAP\n");
        assert!(guarded("map", header("").as_bytes()));
        assert!(!guarded("map", b"int x;"));
        for body in ["#include_next <map>", "__COUNTER__", "__FILE__", "__DATE__", "__TIME__", "__INCLUDE_LEVEL__"] {
            assert!(!guarded("map", header(body).as_bytes()));
        }
    }

    #[test]
    fn a_replaced_link_or_a_rewrite_with_restored_mtime_invalidates_the_snapshot() {
        let dir = PrivateDir::new("prefix-test").unwrap();
        let file = dir.path().join("header");
        let alias = dir.path().join("alias");
        fs::write(&file, "first").unwrap();
        std::os::unix::fs::symlink(&file, &alias).unwrap();
        let old = stamp(&alias).unwrap();
        let time = fs::metadata(&file).unwrap().modified().unwrap();
        // Prefix discovery only accepts settled headers. Within one filesystem
        // clock tick a same-length rewrite can keep even ctime unchanged.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !old.target.settled(SystemTime::now()) {
            assert!(std::time::Instant::now() < deadline, "header did not settle");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        fs::write(&file, "other").unwrap();
        fs::File::options().write(true).open(&file).unwrap().set_modified(time).unwrap();
        let updated = stamp(&alias).unwrap();
        assert_eq!(old.link, updated.link);
        assert_eq!(fs::metadata(&file).unwrap().modified().unwrap(), time);
        assert_ne!(old.target, updated.target);
        fs::remove_file(&alias).unwrap();
        std::os::unix::fs::symlink("header", &alias).unwrap();
        assert!(stamp(&alias).unwrap() != updated);
    }
}
