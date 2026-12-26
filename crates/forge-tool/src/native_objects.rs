//! The built-in cache of C, C++ and assembly objects, for machines without
//! ccache. [`crate::native_cache`] puts aliases of this binary named `cc`,
//! `clang++`, ... first on Cargo's `PATH`; a build script that runs one
//! comes here.
//!
//! Only `<driver> -c <one source> -o <object>` with options known to have no
//! other input and no other output is cached. Links, several sources, unknown
//! options, and setup or preprocessing failures fall through to the real
//! compiler with the arguments as given. An eligible compilation that misses
//! the cache runs that compiler with any target-prefix remaps; a compilation
//! failure is returned directly, not retried with the original arguments.
//!
//! The key covers the compiler, the options and the preprocessed source,
//! so a changed header, or one that appears where there was none, is
//! another key. Paths that differ from one worktree to the next (the target
//! directory, the working directory) are replaced in the key. An object
//! that turns out to contain one of them is kept under a second key, which
//! has the paths as they are.
//!
//! A sound direct mode avoids running `<compiler> -E` on repeated cache hits:
//! a direct manifest records every included file's BLAKE3 digest and symlink
//! shape, plus every higher-priority candidate path that must stay absent so a
//! newly created shadowing header or `__has_include` target invalidates the
//! entry. Anything direct mode cannot prove sound falls back to `-E`.
//!
//! During the cache-miss `-E` pass, `-Wdate-time` (with `-Wno-error=date-time`
//! so `-Werror` never breaks user builds) detects macro-expanded `__DATE__`,
//! `__TIME__`, and `__TIMESTAMP__` (including `##`-pasted forms) and bypasses
//! caching on a best-effort basis (compilers may suppress `-Wdate-time`
//! warnings inside system headers). As in ccache's direct mode, macro
//! token-pasting (`##`) that dynamically constructs `__has_include` or
//! `__has_embed` names is outside direct mode's static-scan guarantee.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{ErrorKind, IsTerminal, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

use base64::Engine as _;

use crate::hash::{self, Hasher};
use crate::store::{self, Manifest, Output, Store};

/// Set by the front-end: where the objects are.
pub(super) const STORE: &str = "__FORGE_NATIVE_STORE";
const TARGET_VIRTUAL: &str = "/forge-target";
const TARGET_PLACEHOLDER: &str = "$FORGE{TARGET}";
const CWD_PLACEHOLDER: &str = "$FORGE{CWD}";
const BASE64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

/// Part of the keys of objects with debug information. An object stored without
/// it can hold another worktree's path in a compressed section.
const DEBUG_KEY_VERSION: &[u8] = b"forge-native-debug-v2";

const MAX_DIRECT_ENTRIES: usize = 8;
const MAX_DIRECT_MANIFEST_BYTES: usize = 512 * 1024;
const MAX_DIRECT_INCLUDED: usize = 2048;
const MAX_DIRECT_ABSENT: usize = 4096;
const MAX_DIRECT_PRESENT: usize = 1024;
const MAX_DIRECT_SEARCH_DIRS: usize = 512;

pub fn default_root() -> PathBuf {
    store::forge_home().join("native-cache")
}

/// Variables that change what a compiler does in ways the key does not see.
const OPAQUE_ENV: &[&str] = &[
    "CCC_OVERRIDE_OPTIONS", "CC_PRINT_OPTIONS", "CC_PRINT_HEADERS", "CC_LOG_DIAGNOSTICS", "CC_PRINT_PROC_STAT",
    "GCC_COMPARE_DEBUG", "GCC_EXEC_PREFIX", "COMPILER_PATH", "DEPENDENCIES_OUTPUT", "SUNPRO_DEPENDENCIES",
];
const KEY_ENV: &[&str] = &["LANG", "LC_ALL", "LC_MESSAGES", "LC_CTYPE", "SOURCE_DATE_EPOCH"];
/// Variables that change preprocessor header search paths (must be part of
/// direct-mode keys and search walks).
const DIRECT_INCLUDE_ENV: &[&str] = &[
    "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH",
];

#[derive(Debug, PartialEq, Eq)]
struct DepSpec {
    /// `-MMD` (`true`) vs `-MD` (`false`).
    user_only: bool,
    /// `-MP` phony targets.
    phony: bool,
    /// `-MF <file>` output path.
    file: PathBuf,
    /// Ordered `("-MT" | "-MQ", target)` arguments.
    targets: Vec<(String, String)>,
}

#[derive(Debug, PartialEq, Eq)]
struct Compile {
    source: String,
    output: PathBuf,
    /// The object describes its sources: paths, lines and file contents.
    debug: bool,
    /// Assembly that is not preprocessed.
    plain_asm: bool,
    /// The options without the source, the object and the dependency file.
    options: Vec<String>,
    /// The whole command with `-E` in the place of `-c -o object`.
    preprocess: Vec<String>,
    /// Optional `-MD`/`-MMD` dependency file specification.
    dep: Option<DepSpec>,
}

/// `None` for every command the cache leaves alone.
fn parse(args: &[OsString]) -> Option<Compile> {
    let args = args.iter().map(|a| a.to_str()).collect::<Option<Vec<_>>>()?;
    let (mut source, mut output, mut compile, mut debug, mut language) = (None, None, false, false, None);
    let (mut deps, mut dep_user_only, mut dep_phony, mut arch) = (false, false, false, false);
    let mut dep_file: Option<PathBuf> = None;
    let mut dep_targets: Vec<(String, String)> = Vec::new();
    let mut options: Vec<String> = Vec::new();
    // gcc then says which precompiled header it took in the place of an
    // include, instead of leaving its text out. Clang ignores the option.
    let mut preprocess = vec!["-E".to_string(), "-fpch-preprocess".to_string()];
    let mut it = args.iter().copied();
    while let Some(a) = it.next() {
        // Dependency files and the object's name do not reach the object.
        let mut in_key = true;
        let mut value = None;
        match a {
            "-c" if !compile => {
                compile = true;
                continue;
            }
            "-o" => {
                if output.replace(PathBuf::from(it.next()?)).is_some() {
                    return None;
                }
                continue;
            }
            "-MD" | "-MMD" | "-MP" => {
                if a != "-MP" {
                    deps = true;
                    dep_user_only = a == "-MMD";
                } else {
                    dep_phony = true;
                }
                in_key = false;
            }
            "-MF" | "-MT" | "-MQ" => {
                let v = it.next()?;
                if a == "-MF" {
                    dep_file = Some(PathBuf::from(v));
                } else {
                    dep_targets.push((a.to_string(), v.to_string()));
                }
                in_key = false;
                value = Some(v);
            }
            "-I" | "-D" | "-U" | "-F" | "-isystem" | "-iquote" | "-idirafter" | "-iframework" | "-isysroot" | "--sysroot" | "-target" => {
                value = Some(it.next()?);
            }
            // Not `-imacros`: the preprocessed text does not name its files.
            "-include" => {
                let file = it.next()?;
                // The compiler would read a precompiled one in its place.
                if [".pch", ".gch"].iter().any(|ext| Path::new(&format!("{file}{ext}")).exists()) {
                    return None;
                }
                value = Some(file);
            }
            "-arch" if !arch => {
                arch = true;
                value = Some(it.next()?);
            }
            "-x" if source.is_none() && language.is_none() => {
                let l = it.next()?;
                if !matches!(l, "c" | "c++" | "assembler-with-cpp") {
                    return None;
                }
                language = Some(l);
                value = Some(l);
            }
            _ if a.starts_with('-') => {
                if !known_option(a) {
                    return None;
                }
                debug |= a.starts_with("-g") && a != "-g0";
            }
            _ if a.starts_with('@') || source.is_some() => return None,
            _ => {
                let ext = Path::new(a).extension()?.to_str()?;
                if language.is_none() && !matches!(ext, "c" | "cc" | "cpp" | "cxx" | "C" | "S" | "s") {
                    return None;
                }
                source = Some(a);
                preprocess.push(a.to_string());
                continue;
            }
        }
        for a in std::iter::once(a).chain(value) {
            if in_key {
                options.push(a.to_string());
            }
            preprocess.push(a.to_string());
        }
    }
    let (source, output) = (source?, output?);
    let plain_asm = language.is_none() && source.ends_with(".s");
    let has_dep_file = dep_file.is_some();
    let has_dep_target = !dep_targets.is_empty();
    // Without an explicit name, `-E -MD` and `-c -MD` write different files.
    if !compile || (deps && !(has_dep_file && has_dep_target)) || (!deps && (has_dep_file || has_dep_target)) || (deps && plain_asm) {
        return None;
    }
    let dep = deps.then(|| DepSpec {
        user_only: dep_user_only,
        phony: dep_phony,
        file: dep_file.expect("checked above"),
        targets: dep_targets,
    });
    Some(Compile { source: source.to_string(), output, debug, plain_asm, options, preprocess, dep })
}

/// An option in one argument, with no input but itself and the files that
/// preprocessing shows, and no output but the object.
fn known_option(a: &str) -> bool {
    const EXACT: &[&str] = &[
        "-w", "-ansi", "-pipe", "-pthread", "-nostdinc", "-nostdinc++", "-nobuiltininc", "-Qunused-arguments",
        "-Wa,--noexecstack", "-g", "-ggdb", "-gdwarf", "-gstrict-dwarf", "-gcolumn-info", "-pedantic",
        "-O", "-Os", "-Oz", "-Og", "-Ofast", "-undef",
    ];
    const PREFIX: &[&str] = &[
        "-D", "-U", "-I", "-F", "-isystem", "-iquote", "-idirafter", "-std=", "-stdlib=", "--std=", "--sysroot=",
        "--target=", "-pedantic", "-ggdb", "-gdwarf", "-gline-", "-gno-", "-gstrict-dwarf", "-gcolumn-info",
    ];
    // Plugins, modules, profiles, file lists, side outputs, and names made
    // from paths or at random.
    const OPAQUE_F: &[&str] = &[
        "-fmodule", "-fimplicit-module", "-fbuiltin-module", "-fprebuilt", "-fcxx-modules", "-fbuild-session", "-fpch",
        "-fplugin", "-fpass-plugin", "-fprofile", "-fauto-profile", "-fmemory-profile", "-fcoverage", "-ftest-coverage",
        "-fcs-profile", "-fbranch-prob", "-fsanitize", "-fxray", "-fsave-optimization", "-foptimization-record",
        "-fopt-info", "-fstack-usage", "-fcallgraph", "-fdump", "-ftime", "-fproc-stat", "-fcrash", "-fdiagnostics-add-output",
        "-fdiagnostics-set-output", "-fdiagnostics-format", "-fembed", "-frecord", "-fbasic-block", "-fsplit-", "-flto",
        "-fthin", "-fwpa", "-foffload", "-fopenmp", "-fcompare-debug", "-fdirectives-only", "-fpreprocessed", "-frewrite",
        "-fsyntax-only", "-fdriver-only", "-fdiagnostics-absolute", "-fdeps", "-frandom-seed", "-funique-internal", "-fno-integrated-as", "-fuse-cuid",
    ];
    EXACT.contains(&a)
        || PREFIX.iter().any(|p| a.len() > p.len() && a.starts_with(p))
        || matches!(a.as_bytes(), [b'-', b'g' | b'O', b'0'..=b'9'])
        // `-Wp,`, `-Wa,` and `-Wl,` pass options on.
        || (a.starts_with("-W") && !a.contains(','))
        || (a.starts_with("-f") && !OPAQUE_F.iter().any(|p| a.starts_with(p)))
        || (a.starts_with("-m") && a != "-mllvm" && !a.ends_with("=native") && !a.starts_with("-module"))
}

/// Does the caller already specify a compiler path-prefix mapping?
fn has_prefix_map_arg(args: &[OsString]) -> bool {
    args.iter().filter_map(|a| a.to_str()).any(|a| {
        a.starts_with("-ffile-prefix-map=")
            || a.starts_with("-fdebug-prefix-map=")
            || a.starts_with("-fmacro-prefix-map=")
    })
}

/// Does the caller request coverage or profiling instrumentation?
fn has_coverage_or_profile_arg(args: &[OsString]) -> bool {
    args.iter().filter_map(|a| a.to_str()).any(|a| {
        a.starts_with("-fprofile")
            || a.starts_with("-fcoverage")
            || a == "--coverage"
            || a == "-ftest-coverage"
    })
}

/// `<target_dir>` path prefixes (spelled and canonical, without trailing `/`)
/// to remap to `/forge-target` via `-ffile-prefix-map=<dir>/=/forge-target/`.
///
/// Only `<target_dir>` is remapped — workspace C/C++ files keep their real
/// paths so debuggers (`lldb`/`gdb`), coverage tools, `__FILE__`, and
/// `assert()` stay intact. The trailing `/` prevents matching sibling
/// directories such as `<target_dir>-other`.
fn target_prefix_maps_from(out_dir: Option<&Path>) -> Vec<String> {
    let Some(target) = out_dir
        .filter(|dir| dir.is_absolute())
        .map(|dir| crate::wrapper::find_target_dir(dir).unwrap_or_else(|| dir.to_owned()))
    else {
        return Vec::new();
    };
    let deep = target.components().filter(|c| matches!(c, Component::Normal(_))).count() >= 2;
    if !deep {
        return Vec::new();
    }
    let mut found: Vec<String> = Vec::new();
    for path in [Some(target.clone()), target.canonicalize().ok()].into_iter().flatten() {
        if let Some(text) = path.to_str() {
            let text = text.trim_end_matches('/');
            if !text.is_empty() && !text.contains(['"', '\\', '=']) && !found.iter().any(|p| p == text) {
                found.push(text.to_string());
            }
        }
    }
    found.sort_by(|a, b| a.len().cmp(&b.len()).then(a.cmp(b)));
    found
}

fn current_target_prefix_maps() -> Vec<String> {
    let out_dir = std::env::var_os("OUT_DIR").map(PathBuf::from);
    target_prefix_maps_from(out_dir.as_deref())
}

fn current_target_dir_from(out_dir: Option<&Path>) -> Option<String> {
    let target = out_dir
        .filter(|dir| dir.is_absolute())
        .map(|dir| crate::wrapper::find_target_dir(dir).unwrap_or_else(|| dir.to_owned()))?;
    let deep = target.components().filter(|c| matches!(c, Component::Normal(_))).count() >= 2;
    if !deep {
        return None;
    }
    let text = target.to_str()?.trim_end_matches('/');
    (!text.is_empty() && !text.contains(['"', '\\', '='])).then(|| text.to_string())
}

fn current_target_dir() -> Option<String> {
    let out_dir = std::env::var_os("OUT_DIR").map(PathBuf::from);
    current_target_dir_from(out_dir.as_deref())
}

fn prefix_map_flags(remaps: &[String]) -> Vec<String> {
    remaps.iter().map(|from| format!("-ffile-prefix-map={from}/={TARGET_VIRTUAL}/")).collect()
}

fn is_remapped(path: &str, remaps: &[String]) -> bool {
    let p = Path::new(path);
    remaps.iter().any(|from| {
        let base = Path::new(from);
        p != base && p.starts_with(base)
    })
}

fn replace_bytes(haystack: &[u8], needle: &[u8], replacement: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(haystack.len());
    let mut last = 0;
    for pos in memchr::memmem::find_iter(haystack, needle) {
        out.extend_from_slice(&haystack[last..pos]);
        out.extend_from_slice(replacement);
        last = pos + needle.len();
    }
    out.extend_from_slice(&haystack[last..]);
    out
}

/// Replaces target-dir prefixes in `bytes` with `$FORGE{TARGET}` so diagnostics
/// and dep-files naming files under `OUT_DIR` remain relocatable across fresh
/// `CARGO_TARGET_DIR`s. Returns `None` if `bytes` already contains the
/// placeholder or still contains a non-target local prefix (such as `cwd`).
fn normalize_target_bytes<'a>(bytes: &'a [u8], prefixes: &[(String, &str)]) -> Option<Cow<'a, [u8]>> {
    if memchr::memmem::find(bytes, TARGET_PLACEHOLDER.as_bytes()).is_some() {
        return None;
    }
    let mut out = Cow::Borrowed(bytes);
    for (path, name) in prefixes {
        if *name == TARGET_PLACEHOLDER && memchr::memmem::find(&out, path.as_bytes()).is_some() {
            out = Cow::Owned(replace_bytes(&out, path.as_bytes(), TARGET_PLACEHOLDER.as_bytes()));
        }
    }
    for (path, name) in prefixes {
        if *name != TARGET_PLACEHOLDER && memchr::memmem::find(&out, path.as_bytes()).is_some() {
            return None;
        }
    }
    Some(out)
}

fn expand_target_bytes<'a>(bytes: &'a [u8], target_dir: Option<&str>) -> Option<Cow<'a, [u8]>> {
    if memchr::memmem::find(bytes, TARGET_PLACEHOLDER.as_bytes()).is_none() {
        return Some(Cow::Borrowed(bytes));
    }
    let target = target_dir?;
    Some(Cow::Owned(replace_bytes(bytes, TARGET_PLACEHOLDER.as_bytes(), target.as_bytes())))
}

/// The absolute paths of this worktree, longest first, and what stands for
/// them in a shared key.
fn prefixes(cwd: &Path, debug: bool, remaps: &[String]) -> Vec<(String, &'static str)> {
    let target = std::env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .map(|dir| crate::wrapper::find_target_dir(&dir).unwrap_or(dir));
    let mut found = Vec::new();
    for from in remaps {
        found.push((from.clone(), TARGET_PLACEHOLDER));
    }
    let mut add = |path: &Path, name| {
        let deep = path.components().filter(|c| matches!(c, Component::Normal(_))).count() >= 2;
        for path in [Some(path.to_owned()), path.canonicalize().ok()].into_iter().flatten() {
            if let (true, Some(text)) = (deep, path.to_str())
                && !text.contains(['"', '\\'])
            {
                found.push((text.to_string(), name));
            }
        }
    };
    // Debug information names the working directory, and the files below it
    // relative to it.
    if let Some(target) = &target
        && !(debug && target.starts_with(cwd))
    {
        add(target, TARGET_PLACEHOLDER);
    }
    if !debug {
        add(cwd, CWD_PLACEHOLDER);
    }
    found.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
    found.dedup_by(|a, b| a.0 == b.0);
    found
}

fn shared<'a>(text: &'a str, prefixes: &[(String, &'static str)]) -> Cow<'a, str> {
    let mut out = Cow::Borrowed(text);
    for (path, name) in prefixes {
        if out.contains(path.as_str()) {
            out = Cow::Owned(out.replace(path.as_str(), name));
        }
    }
    out
}

/// The file a line of preprocessor output names: `# 12 "path" 1 3`.
fn line_marker(line: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
    let rest = line.strip_prefix(b"# ").or_else(|| line.strip_prefix(b"#line "))?;
    let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 || !rest[digits..].starts_with(b" \"") {
        return None;
    }
    let start = line.len() - rest.len() + digits + 2;
    let mut end = start;
    while *line.get(end)? != b'"' {
        end += if line[end] == b'\\' { 2 } else { 1 };
    }
    Some((&line[..start], &line[start..end], &line[end..]))
}

fn unescape(path: &[u8]) -> Option<String> {
    let mut out = Vec::with_capacity(path.len());
    let mut it = path.iter();
    while let Some(&b) = it.next() {
        match b {
            b'\\' => match it.next()? {
                c @ (b'\\' | b'"') => out.push(*c),
                _ => return None,
            },
            _ => out.push(b),
        }
    }
    String::from_utf8(out).ok()
}

/// Reads a file that preprocessing does not show, or takes a name from the
/// path of the source.
fn opaque_source(text: &[u8]) -> bool {
    [
        &b"incbin"[..], b".include", b"#embed", b"__builtin_FILE", b"__builtin_source_location", b"pch_preprocess",
        b"#pragma clang module", b"#pragma GCC pch",
    ]
    .iter()
    .any(|needle| memchr::memmem::find(text, needle).is_some())
}

/// The clock of the compilation, which the preprocessed text holds only as
/// it was a moment before. Those who name it are not cached.
fn names_the_clock(text: &[u8]) -> bool {
    [&b"__TIME__"[..], b"__DATE__"].iter().any(|needle| memchr::memmem::find(text, needle).is_some())
}

/// Tells a file from the one that takes its name, or its contents, later.
fn written(file: &Path) -> Option<(u64, u64, i64, i64)> {
    use std::os::unix::fs::MetadataExt;
    let md = fs::symlink_metadata(file).ok()?;
    Some((md.dev(), md.ino(), md.mtime(), md.mtime_nsec()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum IncludeKind {
    Quote,
    Angle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct IncludeDirective {
    kind: IncludeKind,
    next: bool,
    name: String,
}

#[derive(Debug, Clone)]
struct FileScan {
    directives: Vec<IncludeDirective>,
    uses_file_macro: bool,
}

struct FileRecord {
    path: PathBuf,
    id: Option<store::FileIdentity>,
    sha: String,
    is_symlink: bool,
    link_target: Option<String>,
    /// `None` if the file contains an opaque construct (computed include,
    /// `__TIMESTAMP__`, aliased `__has_include`, trigraphs, etc.) that prevents
    /// direct-mode caching.
    scan: Option<FileScan>,
}

struct Key {
    /// The same in every worktree.
    shared: String,
    /// With the paths as they are.
    exact: String,
    /// Every file the compiler reads.
    #[cfg_attr(not(test), allow(dead_code))]
    files: BTreeSet<PathBuf>,
    /// File identities, content hashes, symlink info, and direct-mode scans.
    file_records: Vec<FileRecord>,
    /// BLAKE3 hex digest of the preprocessed source (used to re-verify freshly
    /// written inputs when `store::settled` does not yet hold at `started`).
    preprocess_sha: String,
    /// The names of those that debug information can hold, and whose paths
    /// the shared key replaces.
    moved: BTreeSet<OsString>,
}

struct KeyEnv<'a> {
    identity: &'a str,
    driver: &'a str,
    prefixes: &'a [(String, &'static str)],
    remaps: &'a [String],
    cwd: &'a Path,
}

fn read_file_record(path: &Path, scan_direct: bool) -> Option<(FileRecord, Vec<u8>)> {
    let lmd = fs::symlink_metadata(path).ok()?;
    let is_symlink = lmd.file_type().is_symlink();
    let link_target = if is_symlink {
        let target = fs::read_link(path).ok()?;
        Some(target.to_str()?.to_string())
    } else {
        None
    };
    let mut file = fs::File::open(path).ok()?;
    let id = store::FileIdentity::from_file(&file);
    let mut data = Vec::new();
    file.read_to_end(&mut data).ok()?;
    let sha = hash::hex_of(&data);
    let scan = if scan_direct { scan_source_for_direct(&data) } else { None };
    Some((FileRecord { path: path.to_path_buf(), id, sha, is_symlink, link_target, scan }, data))
}

#[cfg(test)]
fn key(
    c: &Compile,
    identity: &str,
    driver: &str,
    text: &[u8],
    prefixes: &[(String, &'static str)],
    remaps: &[String],
    cwd: &Path,
) -> Option<Key> {
    key_inner(c, text, &KeyEnv { identity, driver, prefixes, remaps, cwd }, false)
}

fn key_inner(c: &Compile, text: &[u8], env: &KeyEnv<'_>, check_clock: bool) -> Option<Key> {
    let KeyEnv { identity, driver, prefixes, remaps, cwd } = *env;
    if opaque_source(text) {
        return None;
    }
    let mut keys = [
        Hasher::derive_key("forge store v2 native object"),
        Hasher::derive_key("forge store v2 native object"),
    ];
    let mut files = BTreeSet::from([cwd.join(&c.source)]);
    let mut moved = BTreeSet::new();
    let mut both = |bytes: &[u8]| keys.iter_mut().for_each(|h| h.field(bytes));
    both(identity.as_bytes());
    both(driver.as_bytes());
    both(&[c.debug as u8, c.plain_asm as u8]);
    if c.debug {
        both(DEBUG_KEY_VERSION);
    }
    if !remaps.is_empty() {
        both(b"forge-target-prefix-map-v1");
        both(TARGET_VIRTUAL.as_bytes());
    }
    for name in KEY_ENV {
        both(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
    }
    let [h_shared, h_exact] = &mut keys;
    if c.debug {
        let cwd_text = cwd.to_string_lossy();
        if is_remapped(&cwd_text, remaps) {
            h_shared.field(shared(&cwd_text, prefixes).as_bytes());
        } else {
            h_shared.field(cwd.as_os_str().as_encoded_bytes());
        }
        h_exact.field(cwd.as_os_str().as_encoded_bytes());
        // Compilers take PWD for the name of the working directory when it
        // is one. Cargo leaves there the directory it was started in.
        let pwd = std::env::var_os("PWD").filter(|pwd| Path::new(pwd).canonicalize().ok() == cwd.canonicalize().ok());
        if let Some(pwd) = &pwd {
            let pwd_text = pwd.to_string_lossy();
            if is_remapped(&pwd_text, remaps) {
                h_shared.field(shared(&pwd_text, prefixes).as_bytes());
            } else {
                h_shared.field(pwd.as_encoded_bytes());
            }
            h_exact.field(pwd.as_encoded_bytes());
        } else {
            h_shared.field([]);
            h_exact.field([]);
        }
    }
    // Diagnostics can name the working directory where no argument does.
    h_exact.field(cwd.as_os_str().as_encoded_bytes());
    for arg in std::iter::once(&c.source).chain(&c.options) {
        h_shared.field(shared(arg, prefixes).as_bytes());
        h_exact.field(arg);
    }
    let mut body_shared: Option<Vec<u8>> = None;
    let mut pos = 0usize;
    for line in text.split_inclusive(|&b| b == b'\n') {
        match (!c.plain_asm).then(|| line_marker(line)).flatten() {
            Some((before, raw_path, after)) => {
                let path = unescape(raw_path)?;
                let portable = shared(&path, prefixes);
                if portable.as_bytes() != raw_path {
                    let buf = body_shared.get_or_insert_with(|| {
                        let mut v = Vec::with_capacity(text.len());
                        v.extend_from_slice(&text[..pos]);
                        v
                    });
                    buf.extend_from_slice(before);
                    buf.extend_from_slice(portable.as_bytes());
                    buf.extend_from_slice(after);
                } else if let Some(buf) = body_shared.as_mut() {
                    buf.extend_from_slice(line);
                }
                if c.debug && portable.as_ref() != path.as_str() && !is_remapped(&path, remaps) {
                    moved.extend(Path::new(&path).file_name().map(OsStr::to_owned));
                }
                if !path.starts_with('<') && !path.is_empty() && !path.ends_with('/') {
                    files.insert(cwd.join(path));
                }
            }
            None => {
                if let Some(buf) = body_shared.as_mut() {
                    buf.extend_from_slice(line);
                }
            }
        }
        pos += line.len();
    }
    h_shared.field(body_shared.as_deref().unwrap_or(text));
    h_exact.field(text);
    let preprocess_sha = hash::hex_of(text);
    let mut file_records = Vec::new();
    let scan_direct = check_clock && !c.plain_asm;
    if c.debug {
        // Debug information holds columns and checksums that a comment
        // changes without changing the preprocessed text.
        // The order of the paths depends on the worktree, that of the
        // contents does not. Also check for `__DATE__`/`__TIME__` and scan
        // direct-mode directives in the same pass so each header is read once.
        let mut contents = Vec::with_capacity(files.len());
        file_records.reserve(files.len());
        for f in &files {
            let (rec, data) = read_file_record(f, scan_direct)?;
            if check_clock && names_the_clock(&data) {
                return None;
            }
            contents.push(rec.sha.clone());
            file_records.push(rec);
        }
        contents.sort_unstable();
        for sha in contents {
            keys.iter_mut().for_each(|h| h.field(&sha));
        }
    } else if check_clock {
        file_records.reserve(files.len());
        for f in &files {
            let (rec, data) = read_file_record(f, scan_direct)?;
            if names_the_clock(&data) {
                return None;
            }
            file_records.push(rec);
        }
    } else if c.plain_asm {
        // Plain assembly: record the single source file identity + hash and
        // require it to match the already-read `text` bytes so a concurrent
        // replacement between the read and identity capture cannot poison the
        // cache key.
        for f in &files {
            let (rec, _) = read_file_record(f, false)?;
            if rec.sha != preprocess_sha {
                return None;
            }
            file_records.push(rec);
        }
    }
    let [h_shared, h_exact] = keys;
    Some(Key { shared: h_shared.hex(), exact: h_exact.hex(), files, file_records, preprocess_sha, moved })
}

/// Builds the `-E` argument list, appending `-Wdate-time` with
/// `-Wno-error=date-time` and `-fdiagnostics-show-option` when supported so
/// macro-pasted `__TIME__`, `__DATE__`, and `__TIMESTAMP__` are detected on
/// stderr without turning `-Werror` into a hard error or leaking warnings to
/// the user.
fn preprocess_command_args(c: &Compile, probe_date_time: bool) -> Vec<&str> {
    if !probe_date_time {
        return c.preprocess.iter().map(String::as_str).collect();
    }
    let has_w = c.options.iter().any(|o| o == "-w");
    let mut args = Vec::with_capacity(c.preprocess.len() + 3);
    for a in &c.preprocess {
        if has_w && (a == "-w" || a == "-Werror" || a.starts_with("-Werror=")) {
            continue;
        }
        args.push(a.as_str());
    }
    args.push("-Wdate-time");
    args.push("-Wno-error=date-time");
    args.push("-fdiagnostics-show-option");
    args
}

fn stderr_has_date_time_warning(stderr: &[u8]) -> bool {
    memchr::memmem::find(stderr, b"-Wdate-time").is_some()
        || memchr::memmem::find(stderr, b"=date-time").is_some()
}

/// Preprocessing arguments without `-MD`/`-MMD`/`-MF`/`-MT`/`-MQ`/`-MP` so
/// verification-only `-E` checks never rewrite dep-files or touch `OUT_DIR`.
fn verify_preprocess_args(c: &Compile) -> Vec<&str> {
    let mut args = Vec::with_capacity(c.options.len() + 3);
    args.push("-E");
    args.push("-fpch-preprocess");
    args.extend(c.options.iter().map(String::as_str));
    args.push(&c.source);
    args
}

/// Verifies that no input file changed between preprocessing and compilation.
///
/// For files already settled before `started`, matching `FileIdentity` proves
/// no modification occurred without extra reads. For freshly created or copied
/// inputs (such as files copied into `OUT_DIR` by a build script moments before
/// compiling), verifies identical `FileIdentity` and content hash plus a single
/// `-E` re-check against `key.preprocess_sha`.
fn inputs_unchanged(
    compiler: &Path,
    remap_flags: &[String],
    c: &Compile,
    key: &Key,
    started: SystemTime,
) -> bool {
    if c.plain_asm && (key.file_records.len() != 1 || key.file_records[0].sha != key.preprocess_sha) {
        return false;
    }
    if key.file_records.is_empty() {
        return key.files.iter().all(|f| fs::metadata(f).is_ok_and(|md| store::settled(&md, started)));
    }
    let mut any_unsettled = false;
    for rec in &key.file_records {
        let Some(before_id) = rec.id else { return false };
        let Some(after_id) = store::FileIdentity::from_path(&rec.path) else { return false };
        if after_id != before_id {
            return false;
        }
        if !before_id.settled(started) {
            any_unsettled = true;
            let Ok(after_bytes) = fs::read(&rec.path) else { return false };
            if hash::hex_of(&after_bytes) != rec.sha {
                return false;
            }
        }
    }
    if any_unsettled && !c.plain_asm {
        let mut cmd = Command::new(compiler);
        cmd.args(remap_flags)
            .args(verify_preprocess_args(c))
            .stdin(Stdio::null())
            .stderr(Stdio::null());
        let Ok(out) = crate::child::output(&mut cmd) else {
            return false;
        };
        if !out.status.success() || hash::hex_of(&out.stdout) != key.preprocess_sha {
            return false;
        }
    }
    true
}

/// Where the compiler behind a name would have been found without the
/// aliases.
fn real_compiler(driver: &OsStr) -> Option<PathBuf> {
    let own = std::env::current_exe().ok().and_then(|p| p.canonicalize().ok());
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|dir| dir.parent().and_then(Path::file_name) != Some(OsStr::new(crate::native_cache::WRAPPER_DIR)))
        .filter_map(|dir| crate::native_cache::find(&[dir], driver))
        .find(|file| own.is_none() || file.canonicalize().ok() != own)
}

/// Stands in for the compiler `driver` of a build script.
pub(super) fn run(driver: &OsStr, args: &[OsString]) -> u8 {
    let Some(compiler) = real_compiler(driver) else {
        eprintln!("forge: {}: compiler not found", driver.display());
        return 127;
    };
    if let Some(status) = cached(&compiler, driver, args) {
        return status;
    }
    let error = Command::new(&compiler).args(args).exec();
    eprintln!("forge: cannot run {}: {error}", compiler.display());
    127
}

/// `None`: nothing was done, the compiler is to be run with these arguments.
fn cached(compiler: &Path, driver: &OsStr, args: &[OsString]) -> Option<u8> {
    let root = PathBuf::from(std::env::var_os(STORE).filter(|v| !v.is_empty())?);
    let started = SystemTime::now();
    let c = parse(args)?;
    // Colors and the width of a terminal are the compiler's business.
    if std::io::stderr().is_terminal() || OPAQUE_ENV.iter().any(|v| std::env::var_os(v).is_some()) {
        return None;
    }
    let cwd = std::env::current_dir().ok()?;
    let output = cwd.join(&c.output);
    // Not a device, a link to somewhere else or a missing directory.
    if !output.parent()?.is_dir() || fs::symlink_metadata(&output).is_ok_and(|md| !md.is_file()) {
        return None;
    }
    if !c.plain_asm && c.options.iter().any(|o| names_the_clock(o.as_bytes())) {
        return None;
    }
    let info = compiler_info(compiler)?;
    let remaps = if info.file_prefix_map && !has_prefix_map_arg(args) && !has_coverage_or_profile_arg(args) {
        current_target_prefix_maps()
    } else {
        Vec::new()
    };
    let target_dir = current_target_dir();
    let prefixes = prefixes(&cwd, c.debug, &remaps);
    let driver_str = driver.to_str()?;
    let store = Store::new(&root).without_exdev_note();

    // Direct mode: avoid spawning `<compiler> -E` on repeated cache hits.
    let direct_keys = if !c.plain_asm {
        compute_direct_keys(&c, &info.identity, driver_str, &prefixes, &remaps, &cwd)
    } else {
        None
    };
    if let Some(dk) = &direct_keys
        && let Some(stderr) = try_direct_hit(&store, dk, &c, &output, target_dir.as_deref(), &cwd, started)
    {
        log("cc-hit", &c.source, started);
        let _ = std::io::stderr().write_all(&stderr);
        return Some(0);
    }

    let remap_flags = prefix_map_flags(&remaps);
    let text = if c.plain_asm {
        fs::read(cwd.join(&c.source)).ok()?
    } else {
        let mut cmd = Command::new(compiler);
        cmd.args(&remap_flags)
            .args(preprocess_command_args(&c, info.date_time_warning))
            .stdin(Stdio::null());
        if !info.date_time_warning {
            cmd.stderr(Stdio::null());
        }
        let out = crate::child::output(&mut cmd).ok()?;
        if !out.status.success() {
            return None;
        }
        if info.date_time_warning && stderr_has_date_time_warning(&out.stderr) {
            return None;
        }
        out.stdout
    };
    let env = KeyEnv { identity: &info.identity, driver: driver_str, prefixes: &prefixes, remaps: &remaps, cwd: &cwd };
    let key = key_inner(&c, &text, &env, !c.plain_asm)?;
    drop(text);
    for (k, is_shared) in [(&key.shared, true), (&key.exact, false)] {
        if let Some(stderr) = restore(&store, k, is_shared, &output, target_dir.as_deref()) {
            if let Some(dk) = &direct_keys
                && inputs_unchanged(compiler, &remap_flags, &c, &key, started)
            {
                let _ = save_direct(
                    &store,
                    compiler,
                    &info,
                    driver_str,
                    &remap_flags,
                    &c,
                    &output,
                    &key,
                    dk,
                    k,
                    is_shared,
                    &prefixes,
                    &remaps,
                    &cwd,
                    started,
                );
            }
            log("cc-hit", &c.source, started);
            let _ = std::io::stderr().write_all(&stderr);
            return Some(0);
        }
    }

    let before = written(&output);
    let clock = Instant::now();
    let mut cmd = Command::new(compiler);
    cmd.args(&remap_flags).args(args).stdin(Stdio::inherit());
    let out = crate::child::output(&mut cmd).ok()?;
    let _ = std::io::stdout().write_all(&out.stdout);
    let _ = std::io::stderr().write_all(&out.stderr);
    log("cc-miss", &c.source, started);
    if !out.status.success() {
        use std::os::unix::process::ExitStatusExt;
        return Some(out.status.code().unwrap_or_else(|| 128 + out.status.signal().unwrap_or(1)) as u8);
    }
    // The compiler read the files again after they were preprocessed.
    let unchanged = inputs_unchanged(compiler, &remap_flags, &c, &key, started);
    // An object that was there already is not this compilation's.
    let new = written(&output).is_some_and(|now| Some(now) != before);
    if out.stdout.is_empty() && unchanged && new
        && let Some((stored_key, is_shared)) = save(&store, &key, &prefixes, &output, &out.stderr, clock.elapsed().as_millis() as u64)
        && let Some(dk) = &direct_keys
    {
        let _ = save_direct(
            &store,
            compiler,
            &info,
            driver_str,
            &remap_flags,
            &c,
            &output,
            &key,
            dk,
            stored_key,
            is_shared,
            &prefixes,
            &remaps,
            &cwd,
            started,
        );
    }
    Some(0)
}

fn restore(store: &Store, key: &str, expand_target: bool, output: &Path, target_dir: Option<&str>) -> Option<Vec<u8>> {
    store.manifests(key).find_map(|(path, m)| {
        let [object] = m.outputs.as_slice() else { return None };
        let raw_stderr = store.read_replay(&m.stderr).ok()?;
        let stderr = if expand_target {
            expand_target_bytes(&raw_stderr, target_dir)?.into_owned()
        } else {
            raw_stderr
        };
        let (_, method) = store
            .stage_output_with_policy(object, output.to_owned(), &mut Vec::new(), store::RestorePolicy::NoHardlink, None)
            .ok()?
            .publish()
            .ok()?;
        store.touch(&path);
        store.log_stat("hit", object.size, m.compile_ms, method);
        Some(stderr)
    })
}

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const SHT_NULL: u32 = 0;
const SHT_NOBITS: u32 = 8;
const SHF_COMPRESSED: u64 = 0x800;
const SHN_XINDEX: u16 = 0xffff;
const ELFCOMPRESS_ZLIB: u32 = 1;
const ELFCOMPRESS_ZSTD: u32 = 2;
const MAX_ELF_SECTIONS: u64 = 1 << 20;
const MAX_COMPRESSED_SECTION_DECODED: u64 = 64 << 20;
const MAX_COMPRESSED_TOTAL_DECODED: u64 = 128 << 20;
const MAX_ELF_ZSTD_WINDOW_LOG: u32 = 27;

fn contains_any(haystack: &[u8], finders: &[memchr::memmem::Finder<'_>]) -> bool {
    finders.iter().any(|finder| finder.find(haystack).is_some())
}

fn decompress_zlib_exact(payload: &[u8], expected_len: u64) -> Option<Vec<u8>> {
    let limit = usize::try_from(expected_len).ok()?;
    let out = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(payload, limit).ok()?;
    (out.len() == limit).then_some(out)
}

fn decompress_zstd_exact(payload: &[u8], expected_len: u64) -> Option<Vec<u8>> {
    if payload.is_empty() {
        return None;
    }
    let limit = usize::try_from(expected_len).ok()?;
    let mut decoder = zstd::stream::read::Decoder::with_buffer(payload).ok()?;
    decoder.window_log_max(MAX_ELF_ZSTD_WINDOW_LOG).ok()?;
    let mut out = Vec::with_capacity(limit.min(64 * 1024));
    decoder.take(expected_len.saturating_add(1)).read_to_end(&mut out).ok()?;
    (out.len() == limit).then_some(out)
}

/// Scans compressed ELF sections (`SHF_COMPRESSED` zlib/zstd and legacy GNU
/// `.zdebug*` zlib sections) for any needle in `finders`.
///
/// Fails closed (`true`) if an ELF header, section table, or compressed
/// section is malformed, uses an unknown compression algorithm, or exceeds the
/// decode cap, so unscanned objects stay under `key.exact` instead of risking
/// a cross-worktree leak under `key.shared`.
fn elf_compressed_contains_any(data: &[u8], finders: &[memchr::memmem::Finder<'_>]) -> bool {
    if !data.starts_with(ELF_MAGIC) {
        return false;
    }
    let is64 = match data.get(4) {
        Some(&ELFCLASS32) => false,
        Some(&ELFCLASS64) => true,
        _ => return true,
    };
    let be = match data.get(5) {
        Some(&ELFDATA2LSB) => false,
        Some(&ELFDATA2MSB) => true,
        _ => return true,
    };
    let u16_at = |buf: &[u8], off: usize| -> Option<u16> {
        let bytes: [u8; 2] = buf.get(off..off.checked_add(2)?)?.try_into().ok()?;
        Some(if be { u16::from_be_bytes(bytes) } else { u16::from_le_bytes(bytes) })
    };
    let u32_at = |buf: &[u8], off: usize| -> Option<u32> {
        let bytes: [u8; 4] = buf.get(off..off.checked_add(4)?)?.try_into().ok()?;
        Some(if be { u32::from_be_bytes(bytes) } else { u32::from_le_bytes(bytes) })
    };
    let u64_at = |buf: &[u8], off: usize| -> Option<u64> {
        let bytes: [u8; 8] = buf.get(off..off.checked_add(8)?)?.try_into().ok()?;
        Some(if be { u64::from_be_bytes(bytes) } else { u64::from_le_bytes(bytes) })
    };

    let (shoff, shentsize, mut shnum, mut shstrndx, min_shentsize) = if is64 {
        if data.len() < 0x40 {
            return true;
        }
        let (Some(shoff), Some(shentsize), Some(shnum), Some(shstrndx)) =
            (u64_at(data, 0x28), u16_at(data, 0x3a), u16_at(data, 0x3c), u16_at(data, 0x3e))
        else {
            return true;
        };
        (shoff, u64::from(shentsize), u64::from(shnum), u64::from(shstrndx), 0x40u64)
    } else {
        if data.len() < 0x34 {
            return true;
        }
        let (Some(shoff), Some(shentsize), Some(shnum), Some(shstrndx)) =
            (u32_at(data, 0x20), u16_at(data, 0x2e), u16_at(data, 0x30), u16_at(data, 0x32))
        else {
            return true;
        };
        (u64::from(shoff), u64::from(shentsize), u64::from(shnum), u64::from(shstrndx), 0x28u64)
    };
    if shoff == 0 {
        return shnum != 0;
    }
    if shentsize < min_shentsize {
        return true;
    }

    struct ElfSection {
        name: u32,
        ty: u32,
        flags: u64,
        offset: u64,
        size: u64,
        link: u32,
    }
    let read_sh = |idx: u64| -> Option<ElfSection> {
        let off = shoff.checked_add(idx.checked_mul(shentsize)?)?;
        let start = usize::try_from(off).ok()?;
        let len = usize::try_from(shentsize).ok()?;
        let h = data.get(start..start.checked_add(len)?)?;
        if is64 {
            Some(ElfSection {
                name: u32_at(h, 0x00)?,
                ty: u32_at(h, 0x04)?,
                flags: u64_at(h, 0x08)?,
                offset: u64_at(h, 0x18)?,
                size: u64_at(h, 0x20)?,
                link: u32_at(h, 0x28)?,
            })
        } else {
            Some(ElfSection {
                name: u32_at(h, 0x00)?,
                ty: u32_at(h, 0x04)?,
                flags: u64::from(u32_at(h, 0x08)?),
                offset: u64::from(u32_at(h, 0x10)?),
                size: u64::from(u32_at(h, 0x14)?),
                link: u32_at(h, 0x18)?,
            })
        }
    };
    let slice_section = |sh: &ElfSection| -> Option<&[u8]> {
        let start = usize::try_from(sh.offset).ok()?;
        let len = usize::try_from(sh.size).ok()?;
        data.get(start..start.checked_add(len)?)
    };

    // Extended section numbering: real counts live in section header 0.
    if shnum == 0 {
        let Some(sh0) = read_sh(0) else { return true };
        shnum = sh0.size;
        if shnum == 0 {
            return false;
        }
    }
    if shnum > MAX_ELF_SECTIONS {
        return true;
    }
    if shstrndx == u64::from(SHN_XINDEX) {
        let Some(sh0) = read_sh(0) else { return true };
        shstrndx = u64::from(sh0.link);
    }

    let shstrtab = if shstrndx != 0 {
        if shstrndx >= shnum {
            return true;
        }
        let Some(shstr) = read_sh(shstrndx) else { return true };
        if shstr.ty == SHT_NOBITS || (shstr.flags & SHF_COMPRESSED) != 0 {
            return true;
        }
        let Some(bytes) = slice_section(&shstr) else { return true };
        Some(bytes)
    } else {
        None
    };

    let mut total_decoded = 0u64;
    for idx in 0..shnum {
        let Some(sh) = read_sh(idx) else { return true };
        if sh.ty == SHT_NULL || sh.ty == SHT_NOBITS {
            continue;
        }
        let compressed = (sh.flags & SHF_COMPRESSED) != 0;
        let gnu_zdebug = if !compressed
            && let Some(table) = shstrtab
        {
            let Some(tail) = table.get(sh.name as usize..) else { return true };
            let end = memchr::memchr(0, tail).unwrap_or(tail.len());
            tail[..end].starts_with(b".zdebug")
        } else {
            false
        };
        if !compressed && !gnu_zdebug {
            continue;
        }

        let Some(section) = slice_section(&sh) else { return true };
        let (ch_type, ch_size, payload) = if compressed {
            if is64 {
                if section.len() < 24 {
                    return true;
                }
                let (Some(ty), Some(size)) = (u32_at(section, 0), u64_at(section, 8)) else { return true };
                (ty, size, &section[24..])
            } else {
                if section.len() < 12 {
                    return true;
                }
                let (Some(ty), Some(size)) = (u32_at(section, 0), u32_at(section, 4)) else { return true };
                (ty, u64::from(size), &section[12..])
            }
        } else {
            // Legacy GNU `-gz=zlib-gnu` `.zdebug*` format: "ZLIB" + 8-byte BE size + zlib stream.
            let Some(rest) = section.strip_prefix(b"ZLIB") else { return true };
            let Some(size_bytes) = rest.get(..8).and_then(|b| <[u8; 8]>::try_from(b).ok()) else { return true };
            (ELFCOMPRESS_ZLIB, u64::from_be_bytes(size_bytes), &rest[8..])
        };

        if ch_size > MAX_COMPRESSED_SECTION_DECODED
            || total_decoded.saturating_add(ch_size) > MAX_COMPRESSED_TOTAL_DECODED
        {
            return true;
        }
        total_decoded += ch_size;

        let decoded = match ch_type {
            ELFCOMPRESS_ZLIB => decompress_zlib_exact(payload, ch_size),
            ELFCOMPRESS_ZSTD => decompress_zstd_exact(payload, ch_size),
            _ => None,
        };
        let Some(decoded) = decoded else { return true };
        if contains_any(&decoded, finders) {
            return true;
        }
    }
    false
}

fn object_contains_any(object: &[u8], needles: &[&[u8]]) -> bool {
    let finders: Vec<memchr::memmem::Finder<'_>> = needles
        .iter()
        .copied()
        .filter(|needle| !needle.is_empty())
        .map(memchr::memmem::Finder::new)
        .collect();
    if finders.is_empty() {
        return false;
    }
    contains_any(object, &finders) || elf_compressed_contains_any(object, &finders)
}

fn save<'a>(
    store: &Store,
    key: &'a Key,
    prefixes: &[(String, &str)],
    output: &Path,
    stderr: &[u8],
    ms: u64,
) -> Option<(&'a str, bool)> {
    fs::symlink_metadata(output).ok().filter(|md| md.is_file())?;
    let object = fs::read(output).ok()?;
    // Debug information can hold a path in two parts, cut anywhere, and modern
    // ELF toolchains compress `.debug_*` sections with `SHF_COMPRESSED` (or
    // legacy GNU `.zdebug*`), hiding paths from raw byte scans.
    let needles: Vec<&[u8]> = key
        .moved
        .iter()
        .map(|name| name.as_encoded_bytes())
        .chain(prefixes.iter().map(|(path, _)| path.as_bytes()))
        .collect();
    let object_local = object_contains_any(&object, &needles);
    let (stored_key, stored_stderr, is_shared) = if object_local {
        (key.exact.as_str(), Cow::Borrowed(stderr), false)
    } else if let Some(norm_stderr) = normalize_target_bytes(stderr, prefixes) {
        (key.shared.as_str(), norm_stderr, true)
    } else {
        (key.exact.as_str(), Cow::Borrowed(stderr), false)
    };
    let hashed = store::HashedBytes::new(object);
    // Until the manifest names it, `gc` must not take the object. While a
    // `gc` runs, the object is not stored rather than waited for.
    let _lock = store.write_lock().ok()??;
    let method = store.ingest_hashed_file(output, &hashed).ok()?;
    let sha = hashed.sha().to_owned();
    let size = hashed.len() as u64;
    let manifest = Manifest {
        crate_name: "native".into(),
        created: store::now_secs(),
        compile_ms: ms,
        outputs: vec![Output { rel: "object".into(), sha: sha.clone(), size, exec: false }],
        stderr: store.ingest_replay(&stored_stderr).ok()?,
        ..Manifest::default()
    };
    store.write_manifest(stored_key, &sha, &manifest).ok()?;
    store.log_stat("put", size, ms, method);
    Some((stored_key, is_shared))
}

// ---------------------------------------------------------------------------
// Direct mode (manifest lookup, C/C++ include scanner, shadowing protection)
// ---------------------------------------------------------------------------

struct DirectKeys {
    shared: String,
    exact: String,
    source_sha: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectIncluded {
    sha: String,
    is_symlink: bool,
    path: String,
    link_target: Option<String>,
    /// Settled `FileIdentity` recorded at save time for regular files. When
    /// `symlink_metadata` matches this exact identity and is settled at lookup
    /// time, re-reading and re-hashing unchanged headers (such as system and
    /// registry headers) is skipped soundly.
    settled_id: Option<store::FileIdentity>,
}

fn format_file_id(id: &store::FileIdentity) -> String {
    format!("{}:{}:{}:{}:{}:{}:{}", id.dev, id.ino, id.len, id.mtime, id.mtime_nsec, id.ctime, id.ctime_nsec)
}

fn parse_file_id(s: &str) -> Option<store::FileIdentity> {
    let mut parts = s.split(':');
    let id = store::FileIdentity {
        dev: parts.next()?.parse().ok()?,
        ino: parts.next()?.parse().ok()?,
        len: parts.next()?.parse().ok()?,
        mtime: parts.next()?.parse().ok()?,
        mtime_nsec: parts.next()?.parse().ok()?,
        ctime: parts.next()?.parse().ok()?,
        ctime_nsec: parts.next()?.parse().ok()?,
    };
    parts.next().is_none().then_some(id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DirectSearchKind {
    User,
    System,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirectSearchState {
    Missing,
    /// Existing search directory labeled by its save-time `(dev, ino)`
    /// equivalence class (`0, 1, ...`). On direct-hit verification, actual
    /// `(dev, ino)` pairs must form a bijection with recorded `group` IDs so
    /// distinctness and aliasing are preserved across container mounts and
    /// relocated target directories.
    Dir { group: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectSearchDir {
    kind: DirectSearchKind,
    path: String,
    state: DirectSearchState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectEntry {
    object_key: String,
    /// Whether `object_key` is a shared manifest whose stored stderr has
    /// `$FORGE{TARGET}` placeholders to expand on restore.
    object_shared: bool,
    dep_content: Option<Vec<u8>>,
    search_dirs: Vec<DirectSearchDir>,
    included: Vec<DirectIncluded>,
    absent: Vec<String>,
    present: Vec<String>,
}

fn has_opaque_direct_token(s: &str) -> bool {
    let bytes = s.as_bytes();
    memchr::memmem::find(bytes, b"__TIMESTAMP__").is_some()
        || memchr::memmem::find(bytes, b"__has_include").is_some()
        || memchr::memmem::find(bytes, b"__has_embed").is_some()
}

fn is_sysroot_dir_arg(dir: &str) -> bool {
    dir.starts_with('=') || dir.starts_with("$SYSROOT")
}

fn is_c89_std_flag(opt: &str) -> bool {
    if opt == "-ansi" {
        return true;
    }
    let Some(std) = opt.strip_prefix("-std=").or_else(|| opt.strip_prefix("--std=")) else {
        return false;
    };
    matches!(std, "c89" | "c90" | "iso9899:1990" | "iso9899:199409")
}

fn direct_options_eligible(c: &Compile) -> bool {
    let mut it = c.options.iter();
    while let Some(opt) = it.next() {
        if opt == "-I-"
            || opt == "-F"
            || opt.starts_with("-F")
            || opt == "-iframework"
            || opt.starts_with("-iframework")
            || opt.starts_with("-fms-")
            || is_c89_std_flag(opt)
            || has_opaque_direct_token(opt)
        {
            return false;
        }
        match opt.as_str() {
            "-I" | "-isystem" | "-iquote" | "-idirafter" => {
                let Some(val) = it.next() else { return false };
                if val == "-" || is_sysroot_dir_arg(val) {
                    return false;
                }
            }
            "-D" | "-U" | "-include" | "-isysroot" | "--sysroot" | "-target" | "-arch" | "-x" => {
                let Some(val) = it.next() else { return false };
                if has_opaque_direct_token(val) {
                    return false;
                }
            }
            a if a
                .strip_prefix("-I")
                .or_else(|| a.strip_prefix("-isystem"))
                .or_else(|| a.strip_prefix("-iquote"))
                .or_else(|| a.strip_prefix("-idirafter"))
                .is_some_and(is_sysroot_dir_arg) =>
            {
                return false;
            }
            _ => {}
        }
    }
    for env_name in ["OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH"] {
        if std::env::var_os(env_name).is_some_and(|v| !v.is_empty()) {
            return false;
        }
    }
    true
}

fn compute_direct_keys(
    c: &Compile,
    identity: &str,
    driver: &str,
    prefixes: &[(String, &'static str)],
    remaps: &[String],
    cwd: &Path,
) -> Option<DirectKeys> {
    if !direct_options_eligible(c) {
        return None;
    }
    let source_bytes = fs::read(cwd.join(&c.source)).ok()?;
    if names_the_clock(&source_bytes) {
        return None;
    }
    let source_sha = hash::hex_of(&source_bytes);
    let mut keys = [
        Hasher::derive_key("forge store v2 native direct v1"),
        Hasher::derive_key("forge store v2 native direct v1"),
    ];
    let mut both = |bytes: &[u8]| keys.iter_mut().for_each(|h| h.field(bytes));
    both(identity.as_bytes());
    both(driver.as_bytes());
    both(&[c.debug as u8, c.plain_asm as u8]);
    if c.debug {
        both(DEBUG_KEY_VERSION);
    }
    if !remaps.is_empty() {
        both(b"forge-target-prefix-map-v1");
        both(TARGET_VIRTUAL.as_bytes());
    }
    for name in KEY_ENV {
        both(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
    }
    let [h_shared, h_exact] = &mut keys;
    for name in DIRECT_INCLUDE_ENV {
        let val = std::env::var_os(name).unwrap_or_default();
        if let Some(text) = val.to_str() {
            h_shared.field(shared(text, prefixes).as_bytes());
        } else {
            h_shared.field(val.as_encoded_bytes());
        }
        h_exact.field(val.as_encoded_bytes());
    }
    if c.debug {
        let cwd_text = cwd.to_string_lossy();
        if is_remapped(&cwd_text, remaps) {
            h_shared.field(shared(&cwd_text, prefixes).as_bytes());
        } else {
            h_shared.field(cwd.as_os_str().as_encoded_bytes());
        }
        h_exact.field(cwd.as_os_str().as_encoded_bytes());
        let pwd = std::env::var_os("PWD").filter(|pwd| Path::new(pwd).canonicalize().ok() == cwd.canonicalize().ok());
        if let Some(pwd) = &pwd {
            let pwd_text = pwd.to_string_lossy();
            if is_remapped(&pwd_text, remaps) {
                h_shared.field(shared(&pwd_text, prefixes).as_bytes());
            } else {
                h_shared.field(pwd.as_encoded_bytes());
            }
            h_exact.field(pwd.as_encoded_bytes());
        } else {
            h_shared.field([]);
            h_exact.field([]);
        }
    }
    h_exact.field(cwd.as_os_str().as_encoded_bytes());
    for arg in std::iter::once(&c.source).chain(&c.options) {
        h_shared.field(shared(arg, prefixes).as_bytes());
        h_exact.field(arg);
    }
    if let Some(dep) = &c.dep {
        h_shared.field([1u8, dep.user_only as u8, dep.phony as u8]);
        h_exact.field([1u8, dep.user_only as u8, dep.phony as u8]);
        for (flag, target) in &dep.targets {
            h_shared.field(flag.as_bytes());
            h_shared.field(shared(target, prefixes).as_bytes());
            h_exact.field(flag.as_bytes());
            h_exact.field(target.as_bytes());
        }
    } else {
        h_shared.field([0u8]);
        h_exact.field([0u8]);
    }
    h_shared.field(source_sha.as_bytes());
    h_exact.field(source_sha.as_bytes());
    let [h_shared, h_exact] = keys;
    Some(DirectKeys { shared: h_shared.hex(), exact: h_exact.hex(), source_sha })
}

fn normalize_direct_path(path: &Path, prefixes: &[(String, &'static str)], shared_mode: bool) -> Option<String> {
    let text = path.to_str()?;
    if !shared_mode {
        return Some(text.to_string());
    }
    if text.contains("$FORGE{") {
        return None;
    }
    Some(shared(text, prefixes).into_owned())
}

fn expand_direct_path(raw: &str, target_dir: Option<&str>, cwd: &Path, debug: bool) -> Option<PathBuf> {
    let mut out = Cow::Borrowed(raw);
    if out.contains(TARGET_PLACEHOLDER) {
        let target = target_dir?;
        out = Cow::Owned(out.replace(TARGET_PLACEHOLDER, target));
    }
    if out.contains(CWD_PLACEHOLDER) {
        if debug {
            return None;
        }
        let cwd_str = cwd.to_str()?;
        out = Cow::Owned(out.replace(CWD_PLACEHOLDER, cwd_str));
    }
    Some(PathBuf::from(out.as_ref()))
}

fn parse_direct_manifest(text: &str) -> Option<Vec<DirectEntry>> {
    let mut lines = text.lines();
    if lines.next()? != "forge-direct\t4" {
        return None;
    }
    let mut entries = Vec::new();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        if line != "entry" {
            return None;
        }
        let mut object_key: Option<String> = None;
        let mut object_shared: Option<bool> = None;
        let mut dep_content: Option<Vec<u8>> = None;
        let mut search_dirs = Vec::new();
        let mut included = Vec::new();
        let mut absent = Vec::new();
        let mut present = Vec::new();
        let mut closed = false;
        for line in lines.by_ref() {
            if line == "end" {
                closed = true;
                break;
            }
            let (tag, rest) = line.split_once('\t')?;
            match tag {
                "obj" => {
                    if !store::valid_blob_id(rest) {
                        return None;
                    }
                    object_key = Some(rest.to_string());
                }
                "obj_shared" => {
                    object_shared = match rest {
                        "1" => Some(true),
                        "0" => Some(false),
                        _ => return None,
                    };
                }
                "dep" => {
                    let bytes = BASE64.decode(rest).ok()?;
                    dep_content = Some(bytes);
                }
                "sdir" => {
                    let mut parts = rest.split('\t');
                    let kind = match parts.next()? {
                        "u" => DirectSearchKind::User,
                        "s" => DirectSearchKind::System,
                        _ => return None,
                    };
                    let state_raw = parts.next()?;
                    let path = store::unesc(parts.next()?);
                    if parts.next().is_some() {
                        return None;
                    }
                    let state = if state_raw == "m" {
                        DirectSearchState::Missing
                    } else {
                        let group_s = state_raw.strip_prefix("g:")?;
                        DirectSearchState::Dir { group: group_s.parse().ok()? }
                    };
                    search_dirs.push(DirectSearchDir { kind, path, state });
                    if search_dirs.len() > MAX_DIRECT_SEARCH_DIRS {
                        return None;
                    }
                }
                "inc" => {
                    let mut parts = rest.split('\t');
                    let sha = parts.next()?;
                    let kind = parts.next()?;
                    let path = parts.next()?;
                    let extra = parts.next();
                    if parts.next().is_some() || !store::valid_blob_id(sha) {
                        return None;
                    }
                    let (is_symlink, link_target, settled_id) = match kind {
                        "f" => {
                            let id = match extra {
                                Some(raw) => Some(parse_file_id(raw)?),
                                None => None,
                            };
                            (false, None, id)
                        }
                        "l" => (true, Some(store::unesc(extra?)), None),
                        _ => return None,
                    };
                    included.push(DirectIncluded {
                        sha: sha.to_string(),
                        is_symlink,
                        path: store::unesc(path),
                        link_target,
                        settled_id,
                    });
                }
                "abs" => absent.push(store::unesc(rest)),
                "pre" => present.push(store::unesc(rest)),
                _ => return None,
            }
        }
        if !closed {
            return None;
        }
        entries.push(DirectEntry {
            object_key: object_key?,
            object_shared: object_shared?,
            dep_content,
            search_dirs,
            included,
            absent,
            present,
        });
        if entries.len() > MAX_DIRECT_ENTRIES {
            return None;
        }
    }
    Some(entries)
}

fn serialize_direct_manifest(entries: &[DirectEntry]) -> String {
    use std::fmt::Write as _;

    let mut out = String::from("forge-direct\t4\n");
    for entry in entries.iter().take(MAX_DIRECT_ENTRIES) {
        out.push_str("entry\n");
        out.push_str("obj\t");
        out.push_str(&entry.object_key);
        out.push('\n');
        out.push_str("obj_shared\t");
        out.push(if entry.object_shared { '1' } else { '0' });
        out.push('\n');
        if let Some(dep) = &entry.dep_content {
            out.push_str("dep\t");
            out.push_str(&BASE64.encode(dep));
            out.push('\n');
        }
        for sdir in &entry.search_dirs {
            out.push_str("sdir\t");
            out.push(match sdir.kind {
                DirectSearchKind::User => 'u',
                DirectSearchKind::System => 's',
            });
            out.push('\t');
            match sdir.state {
                DirectSearchState::Missing => out.push('m'),
                DirectSearchState::Dir { group } => {
                    let _ = write!(out, "g:{group}");
                }
            }
            out.push('\t');
            out.push_str(&store::esc(&sdir.path));
            out.push('\n');
        }
        for inc in &entry.included {
            out.push_str("inc\t");
            out.push_str(&inc.sha);
            out.push('\t');
            if inc.is_symlink {
                out.push_str("l\t");
                out.push_str(&store::esc(&inc.path));
                out.push('\t');
                if let Some(target) = &inc.link_target {
                    out.push_str(&store::esc(target));
                }
            } else {
                out.push_str("f\t");
                out.push_str(&store::esc(&inc.path));
                if let Some(id) = &inc.settled_id {
                    out.push('\t');
                    out.push_str(&format_file_id(id));
                }
            }
            out.push('\n');
        }
        for p in &entry.absent {
            out.push_str("abs\t");
            out.push_str(&store::esc(p));
            out.push('\n');
        }
        for p in &entry.present {
            out.push_str("pre\t");
            out.push_str(&store::esc(p));
            out.push('\n');
        }
        out.push_str("end\n");
    }
    out
}

fn path_is_absent(path: &Path) -> bool {
    matches!(
        fs::symlink_metadata(path),
        Err(ref e) if e.kind() == ErrorKind::NotFound || e.kind() == ErrorKind::NotADirectory
    )
}

fn has_precompiled_sibling(path: &Path) -> bool {
    let Some(s) = path.to_str() else { return true };
    let mut buf = String::with_capacity(s.len() + 4);
    buf.push_str(s);
    for ext in [".gch", ".pch"] {
        buf.truncate(s.len());
        buf.push_str(ext);
        if !path_is_absent(Path::new(&buf)) {
            return true;
        }
    }
    false
}

fn write_dep_file(dest: &Path, bytes: &[u8]) -> Option<()> {
    let parent = dest.parent()?;
    if !parent.is_dir() || fs::symlink_metadata(dest).is_ok_and(|md| !md.is_file()) {
        return None;
    }
    let name = dest.file_name()?.to_str()?;
    let pid = std::process::id();
    let nanos = SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let tmp = parent.join(format!(".{name}.forge-dep.{pid}.{nanos}.tmp"));
    if fs::write(&tmp, bytes).is_err() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    if fs::rename(&tmp, dest).is_err() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    Some(())
}

#[allow(clippy::too_many_arguments)]
fn verify_direct_entry(
    entry: &DirectEntry,
    entry_is_shared: bool,
    c: &Compile,
    target_dir: Option<&str>,
    cwd: &Path,
    source_path: &Path,
    source_sha: &str,
    started: SystemTime,
) -> Option<Option<Vec<u8>>> {
    let resolve_path = |raw: &str| -> Option<PathBuf> {
        if entry_is_shared {
            expand_direct_path(raw, target_dir, cwd, c.debug)
        } else {
            Some(PathBuf::from(raw))
        }
    };
    let dep_bytes = match (&c.dep, &entry.dep_content) {
        (Some(_), Some(raw)) if entry_is_shared => Some(expand_target_bytes(raw, target_dir)?.into_owned()),
        (Some(_), Some(raw)) => Some(raw.clone()),
        (None, None) => None,
        _ => return None,
    };
    let mut group_to_inode: HashMap<u32, (u64, u64)> = HashMap::new();
    let mut inode_to_group: HashMap<(u64, u64), u32> = HashMap::new();
    let mut system_inodes: HashSet<(u64, u64)> = HashSet::new();
    let mut user_inodes: Vec<(u64, u64)> = Vec::new();
    for sdir in &entry.search_dirs {
        let resolved = resolve_path(&sdir.path)?;
        let actual = validate_search_dir(&resolved)?;
        match (sdir.state, actual) {
            (DirectSearchState::Missing, None) => {}
            (DirectSearchState::Dir { group }, Some(actual_inode)) => {
                if let Some(&prev_inode) = group_to_inode.get(&group) {
                    if prev_inode != actual_inode {
                        return None;
                    }
                } else if let Some(&prev_group) = inode_to_group.get(&actual_inode) {
                    if prev_group != group {
                        return None;
                    }
                } else {
                    group_to_inode.insert(group, actual_inode);
                    inode_to_group.insert(actual_inode, group);
                }
                match sdir.kind {
                    DirectSearchKind::System => {
                        system_inodes.insert(actual_inode);
                    }
                    DirectSearchKind::User => user_inodes.push(actual_inode),
                }
            }
            _ => return None,
        }
    }
    if user_inodes.iter().any(|ino| system_inodes.contains(ino)) {
        return None;
    }
    for p in &entry.absent {
        let resolved = resolve_path(p)?;
        if !path_is_absent(&resolved) || has_precompiled_sibling(&resolved) {
            return None;
        }
    }
    for p in &entry.present {
        let resolved = resolve_path(p)?;
        if !fs::metadata(&resolved).is_ok_and(|md| md.is_file()) || has_precompiled_sibling(&resolved) {
            return None;
        }
    }
    for inc in &entry.included {
        let resolved = resolve_path(&inc.path)?;
        let lmd = fs::symlink_metadata(&resolved).ok()?;
        if lmd.file_type().is_symlink() != inc.is_symlink {
            return None;
        }
        if inc.is_symlink {
            let expected = resolve_path(inc.link_target.as_deref()?)?;
            let actual = fs::read_link(&resolved).ok()?;
            if actual != expected {
                return None;
            }
        } else if !lmd.is_file() {
            return None;
        }
        if resolved == source_path {
            if source_sha != inc.sha {
                return None;
            }
            continue;
        }
        if has_precompiled_sibling(&resolved) {
            return None;
        }
        if !inc.is_symlink
            && let Some(expected_id) = inc.settled_id
            && let Some(actual_id) = store::FileIdentity::from_metadata(&lmd)
            && actual_id == expected_id
            && actual_id.settled(started)
        {
            continue;
        }
        let data = fs::read(&resolved).ok()?;
        if hash::hex_of(&data) != inc.sha {
            return None;
        }
    }
    Some(dep_bytes)
}

fn try_direct_hit(
    store: &Store,
    dk: &DirectKeys,
    c: &Compile,
    output: &Path,
    target_dir: Option<&str>,
    cwd: &Path,
    started: SystemTime,
) -> Option<Vec<u8>> {
    let dep_dest = c.dep.as_ref().map(|d| cwd.join(&d.file));
    if let Some(dest) = &dep_dest
        && (!dest.parent()?.is_dir() || fs::symlink_metadata(dest).is_ok_and(|md| !md.is_file()))
    {
        return None;
    }
    let source_path = cwd.join(&c.source);
    let mut keys: Vec<(&str, bool)> = Vec::with_capacity(2);
    keys.push((&dk.shared, true));
    if dk.exact != dk.shared {
        keys.push((&dk.exact, false));
    }
    for (direct_key, entry_is_shared) in keys {
        let Some(text) = store.read_direct(direct_key, MAX_DIRECT_MANIFEST_BYTES) else {
            continue;
        };
        let Some(entries) = parse_direct_manifest(&text) else {
            continue;
        };
        for entry in &entries {
            let Some(dep_bytes) =
                verify_direct_entry(entry, entry_is_shared, c, target_dir, cwd, &source_path, &dk.source_sha, started)
            else {
                continue;
            };
            if let Some(stderr) = restore(store, &entry.object_key, entry.object_shared, output, target_dir) {
                if let (Some(dest), Some(bytes)) = (&dep_dest, &dep_bytes)
                    && write_dep_file(dest, bytes).is_none()
                {
                    return None;
                }
                return Some(stderr);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// C/C++ preprocessor directive scanner (single-pass, comment & string aware)
// ---------------------------------------------------------------------------

fn is_line_break(b: u8) -> bool {
    matches!(b, b'\n' | b'\r')
}

fn is_horiz_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | 0x0b | 0x0c)
}

fn has_line_continuation(bytes: &[u8]) -> bool {
    let mut pos = 0;
    while let Some(off) = memchr::memchr(b'\\', &bytes[pos..]) {
        let mut j = pos + off + 1;
        while j < bytes.len() && is_horiz_space(bytes[j]) {
            j += 1;
        }
        if j < bytes.len() && is_line_break(bytes[j]) {
            return true;
        }
        pos += off + 1;
    }
    false
}

fn splice_continuations(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !has_line_continuation(bytes) {
        return Cow::Borrowed(bytes);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            let mut j = i + 1;
            while j < bytes.len() && is_horiz_space(bytes[j]) {
                j += 1;
            }
            if bytes.get(j) == Some(&b'\n') {
                i = j + 1;
                continue;
            }
            if bytes.get(j) == Some(&b'\r') {
                i = if bytes.get(j + 1) == Some(&b'\n') { j + 2 } else { j + 1 };
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    Cow::Owned(out)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Skips horizontal whitespace and `/* ... */` comments on the same logical line.
/// Returns `false` on an unclosed block comment.
fn skip_horiz_and_comments(
    s: &[u8],
    i: &mut usize,
    mut non_code: Option<&mut Vec<(usize, usize)>>,
) -> bool {
    loop {
        while *i < s.len() && is_horiz_space(s[*i]) {
            *i += 1;
        }
        if s.get(*i..*i + 2) == Some(b"/*") {
            let start = *i;
            *i += 2;
            let Some(end) = memchr::memmem::find(&s[*i..], b"*/") else {
                return false;
            };
            *i += end + 2;
            if let Some(ranges) = non_code.as_deref_mut() {
                ranges.push((start, *i));
            }
        } else {
            return true;
        }
    }
}

/// Skips any whitespace and comments (`/* ... */` and `// ...`).
fn skip_ws_and_comments(
    s: &[u8],
    i: &mut usize,
    mut non_code: Option<&mut Vec<(usize, usize)>>,
) -> bool {
    loop {
        while *i < s.len() && (is_horiz_space(s[*i]) || is_line_break(s[*i])) {
            *i += 1;
        }
        if s.get(*i..*i + 2) == Some(b"/*") {
            let start = *i;
            *i += 2;
            let Some(end) = memchr::memmem::find(&s[*i..], b"*/") else {
                return false;
            };
            *i += end + 2;
            if let Some(ranges) = non_code.as_deref_mut() {
                ranges.push((start, *i));
            }
        } else if s.get(*i..*i + 2) == Some(b"//") {
            if s.get(*i + 2) == Some(&b'*') {
                return false;
            }
            let start = *i;
            *i += 2;
            while *i < s.len() && !is_line_break(s[*i]) {
                *i += 1;
            }
            if let Some(ranges) = non_code.as_deref_mut() {
                ranges.push((start, *i));
            }
        } else {
            return true;
        }
    }
}

fn read_ident<'a>(s: &'a [u8], i: &mut usize) -> Option<&'a [u8]> {
    if *i >= s.len() || !is_ident_start(s[*i]) {
        return None;
    }
    let start = *i;
    *i += 1;
    while *i < s.len() && is_ident_cont(s[*i]) {
        *i += 1;
    }
    Some(&s[start..*i])
}

fn parse_header_name(s: &[u8], i: &mut usize) -> Option<(IncludeKind, String)> {
    let (kind, close) = match *s.get(*i)? {
        b'"' => (IncludeKind::Quote, b'"'),
        b'<' => (IncludeKind::Angle, b'>'),
        _ => return None,
    };
    *i += 1;
    let start = *i;
    while *i < s.len() && s[*i] != close && !is_line_break(s[*i]) {
        *i += 1;
    }
    if *i == start || s.get(*i) != Some(&close) {
        return None;
    }
    let raw = &s[start..*i];
    // ISO C 6.4.7p3: `'`, `\`, `/*`, `//` (and `"` inside `<...>`) in a header
    // name are undefined behavior where compilers may disagree on tokenization.
    if memchr::memchr(b'\\', raw).is_some()
        || memchr::memchr(b'\'', raw).is_some()
        || (kind == IncludeKind::Angle && memchr::memchr(b'"', raw).is_some())
        || memchr::memmem::find(raw, b"/*").is_some()
        || memchr::memmem::find(raw, b"//").is_some()
    {
        return None;
    }
    let name = std::str::from_utf8(raw).ok()?.to_string();
    *i += 1;
    Some((kind, name))
}

/// Skips a `"..."` or `'...'` literal on a single logical line.
/// Returns `Some(true)` if closed by a matching quote, `Some(false)` if
/// unterminated without skipping `/*` or `//*`, and `None` if unterminated
/// after skipping `/*` or `//*` (where compilers can disagree on comment state,
/// for instance inside an inactive `#if 0` block).
fn skip_quoted_status(s: &[u8], i: &mut usize, quote: u8) -> Option<bool> {
    *i += 1;
    let content_start = *i;
    while *i < s.len() {
        let b = s[*i];
        if is_line_break(b) {
            // An unescaped line break ends the quote/apostrophe scan without
            // consuming it, so `at_line_start` resets cleanly on the next line.
            let skipped = &s[content_start..*i];
            return (memchr::memmem::find(skipped, b"/*").is_none()
                && memchr::memmem::find(skipped, b"//*").is_none())
            .then_some(false);
        }
        if b == b'\\' {
            if *i + 1 < s.len() && !is_line_break(s[*i + 1]) {
                *i += 2;
            } else {
                *i += 1;
            }
            continue;
        }
        *i += 1;
        if b == quote {
            return Some(true);
        }
    }
    let skipped = &s[content_start..*i];
    (memchr::memmem::find(skipped, b"/*").is_none()
        && memchr::memmem::find(skipped, b"//*").is_none())
    .then_some(false)
}

/// Returns `true` if `bytes` contains two adjacent `"..."` string literals
/// (separated only by horizontal whitespace or block comments) or an
/// unterminated quote/comment that could desync lexing.
fn has_adjacent_string_literals(bytes: &[u8]) -> bool {
    let mut i = 0;
    let mut prev_was_string = false;
    while i < bytes.len() {
        if is_horiz_space(bytes[i]) {
            i += 1;
            continue;
        }
        if bytes.get(i..i + 2) == Some(b"//") {
            return bytes.get(i + 2) == Some(&b'*');
        }
        if bytes.get(i..i + 2) == Some(b"/*") {
            let Some(end) = memchr::memmem::find(&bytes[i + 2..], b"*/") else {
                return true;
            };
            i += 2 + end + 2;
            continue;
        }
        if bytes[i] == b'"' {
            if prev_was_string {
                return true;
            }
            let Some(_) = skip_quoted_status(bytes, &mut i, b'"') else {
                return true;
            };
            prev_was_string = true;
            continue;
        }
        if bytes[i] == b'\'' {
            prev_was_string = false;
            let Some(_) = skip_quoted_status(bytes, &mut i, b'\'') else {
                return true;
            };
            continue;
        }
        prev_was_string = false;
        if is_ident_start(bytes[i]) {
            let _ = read_ident(bytes, &mut i);
        } else {
            i += 1;
        }
    }
    false
}

/// Returns `true` if a `_Pragma(...)` / `__pragma(...)` tail contains adjacent
/// string literals either directly (e.g. `__pragma(clang diagnostic ignored "-Wdate-" "time")`)
/// or after ISO C 6.10.9p1 destringization of a `"..."` literal (e.g.
/// `_Pragma("clang diagnostic ignored \"-Wdate-\" \"time\"")`).
fn pragma_op_tail_has_adjacent_strings(tail: &[u8]) -> bool {
    if has_adjacent_string_literals(tail) {
        return true;
    }
    let mut i = 0;
    while i < tail.len() {
        if tail.get(i..i + 2) == Some(b"//") {
            return tail.get(i + 2) == Some(&b'*');
        }
        if tail.get(i..i + 2) == Some(b"/*") {
            let Some(end) = memchr::memmem::find(&tail[i + 2..], b"*/") else {
                return true;
            };
            i += 2 + end + 2;
            continue;
        }
        if tail[i] == b'"' {
            let content_start = i + 1;
            let Some(closed) = skip_quoted_status(tail, &mut i, b'"') else {
                return true;
            };
            let content_end = if closed { i - 1 } else { i };
            let raw = &tail[content_start..content_end];
            if memchr::memmem::find(raw, b"\\\"").is_some() {
                let mut destringized = Vec::with_capacity(raw.len());
                let mut j = 0;
                while j < raw.len() {
                    if raw[j] == b'\\' && matches!(raw.get(j + 1), Some(b'"' | b'\\')) {
                        destringized.push(raw[j + 1]);
                        j += 2;
                    } else {
                        destringized.push(raw[j]);
                        j += 1;
                    }
                }
                if has_adjacent_string_literals(&destringized) {
                    return true;
                }
            }
            continue;
        }
        if tail[i] == b'\'' {
            let Some(_) = skip_quoted_status(tail, &mut i, b'\'') else {
                return true;
            };
            continue;
        }
        i += 1;
    }
    false
}

/// Returns `true` if a `#pragma` line invokes a file-reading, PCH/module, or
/// `-Wdate-time`/`-Weverything` diagnostic-suppression pragma (e.g.
/// `#pragma GCC dependency`, `#pragma clang module`, `#pragma GCC pch`,
/// `#pragma GCC pch_preprocess`, `#pragma include_alias`,
/// `#pragma clang diagnostic ignored "-Wdate-time"`,
/// `#pragma clang diagnostic ignored "-Weverything"`).
/// Records closed quoted strings and `//` comments on the line into `non_code`.
fn pragma_line_is_opaque(
    line: &[u8],
    base_offset: usize,
    non_code: &mut Vec<(usize, usize)>,
) -> bool {
    if memchr::memmem::find(line, b"pch_preprocess").is_some()
        || memchr::memmem::find(line, b"include_alias").is_some()
        || memchr::memmem::find(line, b"date-time").is_some()
        || memchr::memmem::find(line, b"everything").is_some()
    {
        return true;
    }
    let mut i = 0;
    let mut first: Option<&[u8]> = None;
    let mut second: Option<&[u8]> = None;
    let mut saw_diagnostic = false;
    let mut prev_was_string = false;
    let mut has_adjacent_strings = false;
    while i < line.len() {
        if is_horiz_space(line[i]) {
            i += 1;
            continue;
        }
        if line.get(i..i + 2) == Some(b"//") {
            non_code.push((base_offset + i, base_offset + line.len()));
            break;
        }
        if line[i] == b'"' || line[i] == b'\'' {
            let start = i;
            let quote = line[i];
            if quote == b'"' && prev_was_string {
                has_adjacent_strings = true;
            }
            let Some(closed) = skip_quoted_status(line, &mut i, quote) else {
                return true;
            };
            if closed {
                non_code.push((base_offset + start, base_offset + i));
            }
            prev_was_string = quote == b'"';
            continue;
        }
        prev_was_string = false;
        if is_ident_start(line[i]) {
            let ident = read_ident(line, &mut i).unwrap_or_default();
            if first.is_none() {
                first = Some(ident);
            } else if second.is_none() {
                second = Some(ident);
            }
            if ident == b"diagnostic" {
                saw_diagnostic = true;
            }
            if matches!(ident, b"dependency" | b"pch_preprocess" | b"include_alias") {
                return true;
            }
            continue;
        }
        i += 1;
    }
    (saw_diagnostic && has_adjacent_strings)
        || matches!(
            (first, second),
            (Some(b"clang"), Some(b"module"))
                | (Some(b"GCC"), Some(b"pch" | b"pch_preprocess" | b"dependency"))
        )
}

/// Defense-in-depth raw scan for `#` followed by optional horizontal whitespace
/// or comments and the `embed` directive keyword.
fn has_raw_embed_directive(s: &[u8]) -> bool {
    let mut pos = 0;
    while let Some(off) = memchr::memchr(b'#', &s[pos..]) {
        let mut j = pos + off + 1;
        if !skip_horiz_and_comments(s, &mut j, None) {
            return true;
        }
        if s[j..].starts_with(b"embed") && !s.get(j + 5).is_some_and(|&b| is_ident_cont(b)) {
            return true;
        }
        pos = pos + off + 1;
    }
    false
}

/// Defense-in-depth raw-byte safety net on the spliced source buffer: bails out
/// unconditionally if any time/embed/legacy-`__has_include__` token appears
/// anywhere in raw bytes so comment/string desyncs can never hide them.
/// (`__builtin_FILE` and `__builtin_source_location` are verified in the
/// post-scan raw-byte loop so `__has_builtin(__builtin_source_location)` in
/// libstdc++ `<bits/version.h>` stays eligible while all other occurrences bail
/// out.)
fn has_raw_opaque_token(s: &[u8]) -> bool {
    [
        &b"__TIME__"[..],
        b"__DATE__",
        b"__TIMESTAMP__",
        b"__has_embed",
        b"__has_include__",
        b"__has_include_next__",
        b"pch_preprocess",
    ]
    .iter()
    .any(|needle| memchr::memmem::find(s, needle).is_some())
        || has_raw_embed_directive(s)
        || (memchr::memmem::find(s, b"include_alias").is_some()
            && (memchr::memmem::find(s, b"_Pragma").is_some()
                || memchr::memmem::find(s, b"__pragma").is_some()
                || memchr::memmem::find(s, b"pragma").is_some()))
}

/// Returns `true` if `bytes` contains any of the 9 ISO C trigraph sequences
/// (`??=`, `??/`, `??'`, `??(`, `??)`, `??!`, `??<`, `??>`, `??-`).
fn has_trigraph(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 2 < bytes.len() {
        let Some(off) = memchr::memchr(b'?', &bytes[i..bytes.len() - 2]) else {
            break;
        };
        let p = i + off;
        if bytes[p + 1] == b'?' {
            if matches!(bytes[p + 2], b'=' | b'/' | b'\'' | b'(' | b')' | b'!' | b'<' | b'>' | b'-') {
                return true;
            }
            i = p + 1;
        } else {
            i = p + 2;
        }
    }
    false
}

/// Returns `true` if `s[i..]` begins a function-like macro zero fallback of the
/// form `(x) 0`, `(x) (0)`, `(...) 0`, or `(...) (0)` (with optional horizontal
/// whitespace and well-formed comments up to the end of the logical line).
fn is_zero_fallback_macro_def(s: &[u8], i: usize) -> bool {
    let mut j = i;
    if s.get(j) != Some(&b'(') {
        return false;
    }
    j += 1;
    if !skip_horiz_and_comments(s, &mut j, None) {
        return false;
    }
    if s.get(j..j + 3) == Some(b"...") {
        j += 3;
    } else if read_ident(s, &mut j).is_none() {
        return false;
    }
    if !skip_horiz_and_comments(s, &mut j, None) || s.get(j) != Some(&b')') {
        return false;
    }
    j += 1;
    if !skip_horiz_and_comments(s, &mut j, None) {
        return false;
    }
    let mut rest = Vec::new();
    while j < s.len() && !is_line_break(s[j]) {
        if is_horiz_space(s[j]) {
            j += 1;
        } else if s.get(j..j + 2) == Some(b"//") {
            if s.get(j + 2) == Some(&b'*') {
                return false;
            }
            break;
        } else if s.get(j..j + 2) == Some(b"/*") {
            let Some(end) = memchr::memmem::find(&s[j + 2..], b"*/") else {
                return false;
            };
            j += 2 + end + 2;
        } else if matches!(s[j], b'0' | b'(' | b')') {
            rest.push(s[j]);
            j += 1;
        } else {
            return false;
        }
    }
    rest == b"0" || rest == b"(0)"
}

/// Returns `true` if a `'` encountered inside a preprocessing number at
/// `quote_pos` is a valid C++14/C23 digit separator on a logical line whose
/// remainder `s[quote_pos..line_end]` cannot lexically diverge between
/// C17/C++11 (no digit separators) and C23/C++14+ (digit separators) for any
/// construct direct mode cares about (block comments, quotes/raw strings,
/// escapes/UCNs, digraphs, directives, `__has_include*`, `__has_builtin`,
/// `_Pragma`/`__pragma`).
fn digit_sep_line_tail_is_safe(s: &[u8], quote_pos: usize, line_end: usize) -> bool {
    let tail = &s[quote_pos..line_end];
    if tail.iter().any(|&b| b >= 0x80 || matches!(b, b'"' | b'\\' | b'$' | b'#')) {
        return false;
    }
    if memchr::memmem::find(tail, b"/*").is_some()
        || memchr::memmem::find(tail, b"*/").is_some()
        || memchr::memmem::find(tail, b"%:").is_some()
        || memchr::memmem::find(tail, b"__has_include").is_some()
        || memchr::memmem::find(tail, b"__has_builtin").is_some()
        || memchr::memmem::find(tail, b"_Pragma").is_some()
        || memchr::memmem::find(tail, b"__pragma").is_some()
    {
        return false;
    }
    for off in memchr::memchr_iter(b'\'', tail) {
        let pos = quote_pos + off;
        let prev_ok = pos > 0 && s[pos - 1].is_ascii_hexdigit();
        let next_ok = pos + 1 < line_end && s[pos + 1].is_ascii_hexdigit();
        if !prev_ok || !next_ok {
            return false;
        }
    }
    true
}

/// Scans a C/C++ source or header file for `#include`, `#include_next`,
/// `#import`, `__has_include`, `__has_include_next`, and path/time-sensitive
/// macros. Returns `None` if anything opaque is encountered.
fn scan_source_for_direct(bytes: &[u8]) -> Option<FileScan> {
    if memchr::memchr(0, bytes).is_some()
        || bytes.starts_with(&[0xFE, 0xFF])
        || bytes.starts_with(&[0xFF, 0xFE])
        || has_trigraph(bytes)
    {
        return None;
    }
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let spliced = splice_continuations(bytes);
    if matches!(spliced, Cow::Owned(_)) && has_trigraph(&spliced) {
        return None;
    }
    let s = spliced.as_ref();
    if has_raw_opaque_token(s) {
        return None;
    }
    let mut i = 0usize;
    let mut at_line_start = true;
    let mut in_if_directive = false;
    let mut redefines_has_builtin = false;
    let mut directives = Vec::new();
    let mut accounted_has_include: HashSet<usize> = HashSet::new();
    let mut accounted_builtin_path: HashSet<usize> = HashSet::new();
    let mut non_code_ranges: Vec<(usize, usize)> = Vec::new();
    let mut uses_file_macro = false;

    while i < s.len() {
        let b = s[i];
        if is_line_break(b) {
            i += if b == b'\r' && s.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
            at_line_start = true;
            in_if_directive = false;
            continue;
        }
        if is_horiz_space(b) {
            i += 1;
            continue;
        }
        if at_line_start && b >= 0x80 {
            return None;
        }
        // Comments. Bail out on `//*` defensively in case a C89/C90 mode
        // treats `/` + `/*` rather than a `//` line comment.
        if s.get(i..i + 2) == Some(b"//") {
            if s.get(i + 2) == Some(&b'*') {
                return None;
            }
            let start = i;
            i += 2;
            while i < s.len() && !is_line_break(s[i]) {
                i += 1;
            }
            non_code_ranges.push((start, i));
            continue;
        }
        if s.get(i..i + 2) == Some(b"/*") {
            let start = i;
            i += 2;
            let end = memchr::memmem::find(&s[i..], b"*/")?;
            i += end + 2;
            non_code_ranges.push((start, i));
            continue;
        }
        // Digraphs that can form `#`.
        if s.get(i..i + 2) == Some(b"%:") {
            return None;
        }
        // String and character literals.
        if b == b'"' || b == b'\'' {
            at_line_start = false;
            let start = i;
            let closed = skip_quoted_status(s, &mut i, b)?;
            if closed {
                non_code_ranges.push((start, i));
            }
            continue;
        }
        // Preprocessing numbers: bail out on `\` (UCNs such as `1\u00e9'a`)
        // and `$` (GNU extension). Allow C++14/C23 digit separators (such as
        // `0b1100'0000` in LLVM 19 libc++ `<__format/unicode.h>`) only outside
        // `#if`/`#elif` and only when the rest of the logical line is provably
        // free of constructs whose lexing could diverge between C17 and
        // C++14/C23.
        if b.is_ascii_digit() {
            at_line_start = false;
            i += 1;
            while i < s.len() {
                if matches!(s[i], b'\\' | b'$') {
                    return None;
                }
                if s[i] == b'\'' {
                    if in_if_directive {
                        return None;
                    }
                    let mut line_end = i + 1;
                    while line_end < s.len() && !is_line_break(s[line_end]) {
                        line_end += 1;
                    }
                    if !digit_sep_line_tail_is_safe(s, i, line_end) {
                        return None;
                    }
                    i = line_end;
                    break;
                }
                if matches!(s[i], b'e' | b'E' | b'p' | b'P') && matches!(s.get(i + 1), Some(b'+' | b'-')) {
                    i += 2;
                } else if is_ident_cont(s[i]) || s[i] == b'.' || s[i] >= 0x80 {
                    i += 1;
                } else {
                    break;
                }
            }
            continue;
        }
        // Preprocessor directives at logical line start.
        if b == b'#' && at_line_start {
            at_line_start = false;
            i += 1;
            if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                return None;
            }
            if s.get(i).is_some_and(|&c| c >= 0x80 || c == b'\\') {
                return None;
            }
            let Some(kw) = read_ident(s, &mut i) else {
                continue;
            };
            match kw {
                b"include" | b"include_next" | b"import" => {
                    if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    let (kind, name) = parse_header_name(s, &mut i)?;
                    directives.push(IncludeDirective { kind, next: kw == b"include_next", name });
                    // Allow ONLY horizontal whitespace and well-formed comments up to
                    // line break; bail out on any other trailing token (`"`, `'`, etc.)
                    // so `#include "a.h" "/*"` can never open a bogus block comment.
                    while i < s.len() && !is_line_break(s[i]) {
                        if is_horiz_space(s[i]) {
                            i += 1;
                        } else if s.get(i..i + 2) == Some(b"//") {
                            if s.get(i + 2) == Some(&b'*') {
                                return None;
                            }
                            let start = i;
                            i += 2;
                            while i < s.len() && !is_line_break(s[i]) {
                                i += 1;
                            }
                            non_code_ranges.push((start, i));
                            break;
                        } else if s.get(i..i + 2) == Some(b"/*") {
                            let start = i;
                            i += 2;
                            let end = memchr::memmem::find(&s[i..], b"*/")?;
                            i += end + 2;
                            non_code_ranges.push((start, i));
                        } else {
                            return None;
                        }
                    }
                }
                b"embed" => return None,
                b"warning" | b"error" => {
                    // Clang treats `#warning` / `#error` text raw (without opening `/*`
                    // comments) whereas GCC lexes comments there. Read to EOL so lone
                    // apostrophes like `#warning don't` stay clean, and bail out on `/*`
                    // or `//*`.
                    let line_start = i;
                    while i < s.len() && !is_line_break(s[i]) {
                        i += 1;
                    }
                    let line = &s[line_start..i];
                    if memchr::memmem::find(line, b"/*").is_some()
                        || memchr::memmem::find(line, b"//*").is_some()
                    {
                        return None;
                    }
                    non_code_ranges.push((line_start, i));
                }
                b"ifdef" | b"ifndef" | b"elifdef" | b"elifndef" => {
                    if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    let ident_start = i;
                    if let Some(name) = read_ident(s, &mut i) {
                        if matches!(name, b"__has_include" | b"__has_include_next") {
                            accounted_has_include.insert(ident_start);
                        } else if matches!(name, b"__has_include__" | b"__has_include_next__") {
                            return None;
                        }
                    }
                }
                b"undef" => {
                    if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    if let Some(name) = read_ident(s, &mut i) {
                        if matches!(
                            name,
                            b"__has_include"
                                | b"__has_include_next"
                                | b"__has_include__"
                                | b"__has_include_next__"
                                | b"__has_embed"
                        ) {
                            return None;
                        }
                        if name == b"__has_builtin" {
                            redefines_has_builtin = true;
                        }
                    }
                }
                b"define" => {
                    if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    let ident_start = i;
                    if let Some(name) = read_ident(s, &mut i) {
                        if matches!(name, b"__has_embed" | b"__has_include__" | b"__has_include_next__") {
                            return None;
                        }
                        if name == b"__has_builtin" {
                            // Record non-fallback `#define __has_builtin` without
                            // rejecting headers like macOS `<secure/_stdio.h>` that
                            // never mention `__builtin_FILE` / `__builtin_source_location`.
                            // Leave `i` right after `__has_builtin` so the main loop
                            // still scans the macro body for opaque tokens.
                            if !is_zero_fallback_macro_def(s, i) {
                                redefines_has_builtin = true;
                            }
                        } else if matches!(name, b"__has_include" | b"__has_include_next") {
                            // Allow standard fallbacks `#define __has_include(x) 0`,
                            // `#define __has_include(...) 0`, and parenthesized `(0)`.
                            // Leave `i` right after the macro name so the main loop
                            // still scans parameter tokens and trailing comments into
                            // `non_code_ranges`.
                            if !is_zero_fallback_macro_def(s, i) {
                                return None;
                            }
                            accounted_has_include.insert(ident_start);
                        }
                    }
                }
                b"pragma" => {
                    let line_start = i;
                    while i < s.len() && !is_line_break(s[i]) {
                        i += 1;
                    }
                    let line = &s[line_start..i];
                    if memchr::memmem::find(line, b"/*").is_some()
                        || memchr::memmem::find(line, b"//*").is_some()
                        || pragma_line_is_opaque(line, line_start, &mut non_code_ranges)
                    {
                        return None;
                    }
                }
                b"if" | b"elif" => {
                    in_if_directive = true;
                }
                b"else" | b"endif" | b"line" | b"ident" | b"sccs" => {}
                _ => {
                    // Unknown/non-standard directive: bail out if `/*` or `//*` appears
                    // on the line in case a compiler treats the directive body raw.
                    let mut j = i;
                    while j < s.len() && !is_line_break(s[j]) {
                        j += 1;
                    }
                    let line = &s[i..j];
                    if memchr::memmem::find(line, b"/*").is_some()
                        || memchr::memmem::find(line, b"//*").is_some()
                    {
                        return None;
                    }
                }
            }
            continue;
        }
        // Identifiers; bail out on raw string prefixes (`R"`, `u8R"`, `uR"`,
        // `UR"`, `LR"`) because ISO C does not recognize raw strings while C++
        // does, so `#define R` + `R"(";` tokenizes differently by language.
        if is_ident_start(b) {
            at_line_start = false;
            let ident_start = i;
            let ident = read_ident(s, &mut i)?;
            if matches!(ident, b"R" | b"u8R" | b"uR" | b"UR" | b"LR") && s.get(i) == Some(&b'"') {
                return None;
            }
            match ident {
                b"__DATE__"
                | b"__TIME__"
                | b"__TIMESTAMP__"
                | b"__builtin_FILE"
                | b"__builtin_source_location"
                | b"pch_preprocess"
                | b"__has_embed"
                | b"__has_include__"
                | b"__has_include_next__" => {
                    return None;
                }
                b"__FILE__" | b"__BASE_FILE__" => {
                    uses_file_macro = true;
                }
                b"_Pragma" | b"__pragma" => {
                    let mut end = i;
                    while end < s.len() && !is_line_break(s[end]) {
                        end += 1;
                    }
                    let tail = &s[i..end];
                    if memchr::memmem::find(tail, b"include_alias").is_some()
                        || memchr::memmem::find(tail, b"dependency").is_some()
                        || memchr::memmem::find(tail, b"pch_preprocess").is_some()
                        || memchr::memmem::find(tail, b"date-time").is_some()
                        || memchr::memmem::find(tail, b"everything").is_some()
                        || (memchr::memmem::find(tail, b"clang").is_some()
                            && memchr::memmem::find(tail, b"module").is_some())
                        || (memchr::memmem::find(tail, b"GCC").is_some()
                            && memchr::memmem::find(tail, b"pch").is_some())
                        || pragma_op_tail_has_adjacent_strings(tail)
                    {
                        return None;
                    }
                }
                b"__has_builtin" if in_if_directive => {
                    let save = i;
                    let saved_ranges = non_code_ranges.len();
                    if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    if s.get(i) == Some(&b'(') {
                        i += 1;
                        if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                            return None;
                        }
                        let name_start = i;
                        if let Some(name) = read_ident(s, &mut i)
                            && matches!(name, b"__builtin_FILE" | b"__builtin_source_location")
                        {
                            if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges))
                                || s.get(i) != Some(&b')')
                            {
                                return None;
                            }
                            i += 1;
                            accounted_builtin_path.insert(name_start);
                        } else {
                            i = save;
                            non_code_ranges.truncate(saved_ranges);
                        }
                    } else {
                        i = save;
                        non_code_ranges.truncate(saved_ranges);
                    }
                }
                b"defined" => {
                    let save = i;
                    let saved_ranges = non_code_ranges.len();
                    if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    let paren = s.get(i) == Some(&b'(');
                    if paren {
                        i += 1;
                        if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                            return None;
                        }
                    }
                    let name_start = i;
                    if let Some(name) = read_ident(s, &mut i) {
                        let mut closed_ok = true;
                        if paren {
                            if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                                return None;
                            }
                            if s.get(i) == Some(&b')') {
                                i += 1;
                            } else {
                                closed_ok = false;
                            }
                        }
                        if closed_ok && matches!(name, b"__has_include" | b"__has_include_next") {
                            let mut peek = i;
                            if skip_horiz_and_comments(s, &mut peek, None) && s.get(peek) != Some(&b'(') {
                                accounted_has_include.insert(name_start);
                            }
                        } else if matches!(name, b"__has_include__" | b"__has_include_next__") {
                            return None;
                        }
                    } else {
                        i = save;
                        non_code_ranges.truncate(saved_ranges);
                    }
                }
                b"__has_include" | b"__has_include_next" => {
                    let skip = if in_if_directive { skip_horiz_and_comments } else { skip_ws_and_comments };
                    if !skip(s, &mut i, Some(&mut non_code_ranges)) || s.get(i) != Some(&b'(') {
                        return None;
                    }
                    i += 1;
                    if !skip(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    let (kind, name) = parse_header_name(s, &mut i)?;
                    if !skip(s, &mut i, Some(&mut non_code_ranges)) || s.get(i) != Some(&b')') {
                        return None;
                    }
                    i += 1;
                    accounted_has_include.insert(ident_start);
                    directives.push(IncludeDirective {
                        kind,
                        next: ident == b"__has_include_next",
                        name,
                    });
                }
                _ => {}
            }
            continue;
        }
        at_line_start = false;
        i += 1;
    }

    // Defense-in-depth safety net: verify every raw `__has_include` /
    // `__has_include_next` occurrence in the spliced buffer was either parsed
    // by the main scanner, is a bare mention (no `(`) inside a recorded
    // comment/string/diagnostic range (such as macOS SDK `#endif /* __has_include_next */`
    // or libc++ `#error "... the __has_include check ..."`), or matches an
    // already-tracked literal directive (such as `#endif /* !__has_include(<ptrcheck.h>) */`).
    let mut range_idx = 0usize;
    let mut in_non_code = |pos: usize| -> bool {
        while range_idx < non_code_ranges.len() && non_code_ranges[range_idx].1 <= pos {
            range_idx += 1;
        }
        non_code_ranges
            .get(range_idx)
            .is_some_and(|&(start, end)| pos >= start && pos < end)
    };
    for pos in memchr::memmem::find_iter(s, b"__has_include") {
        if accounted_has_include.contains(&pos) {
            continue;
        }
        if pos > 0 && is_ident_cont(s[pos - 1]) {
            continue;
        }
        let (next, after) = if s[pos..].starts_with(b"__has_include_next") {
            (true, pos + b"__has_include_next".len())
        } else {
            (false, pos + b"__has_include".len())
        };
        if s.get(after).is_some_and(|&b| is_ident_cont(b)) {
            continue;
        }
        let mut j = after;
        let has_paren = skip_ws_and_comments(s, &mut j, None) && s.get(j) == Some(&b'(');
        if !has_paren {
            if in_non_code(pos) {
                continue;
            }
            return None;
        }
        j += 1;
        if !skip_ws_and_comments(s, &mut j, None) {
            return None;
        }
        let (kind, name) = parse_header_name(s, &mut j)?;
        if !skip_ws_and_comments(s, &mut j, None) || s.get(j) != Some(&b')') {
            return None;
        }
        let dir = IncludeDirective { kind, next, name };
        if !directives.contains(&dir) {
            return None;
        }
    }

    // Defense-in-depth safety net: every raw `__builtin_FILE` /
    // `__builtin_source_location` occurrence in the spliced buffer must be
    // accounted for as a feature test inside `__has_builtin(...)` (as in
    // libstdc++ `<bits/version.h>`), or bail out.
    for needle in [&b"__builtin_FILE"[..], &b"__builtin_source_location"[..]] {
        for pos in memchr::memmem::find_iter(s, needle) {
            if !accounted_builtin_path.contains(&pos) {
                return None;
            }
        }
    }
    if redefines_has_builtin && !accounted_builtin_path.is_empty() {
        return None;
    }

    if !uses_file_macro
        && (memchr::memmem::find(s, b"__FILE__").is_some()
            || memchr::memmem::find(s, b"__BASE_FILE__").is_some())
    {
        uses_file_macro = true;
    }

    Some(FileScan { directives, uses_file_macro })
}

// ---------------------------------------------------------------------------
// Compiler default search dirs + candidate resolution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum SearchEntry {
    Dir(PathBuf),
    Framework(PathBuf),
}

struct SystemSearchDirs {
    entries: Vec<SearchEntry>,
    missing: Vec<PathBuf>,
}

fn is_cxx_driver(driver: &str) -> bool {
    driver.contains("++")
}

fn infer_language(c: &Compile, driver: &str) -> Option<&'static str> {
    let mut it = c.options.iter();
    while let Some(arg) = it.next() {
        if arg == "-x" {
            return match it.next()?.as_str() {
                "c" => Some("c"),
                "c++" => Some("c++"),
                "assembler-with-cpp" => Some("assembler-with-cpp"),
                _ => None,
            };
        }
    }
    match Path::new(&c.source).extension()?.to_str()? {
        "c" => Some(if is_cxx_driver(driver) { "c++" } else { "c" }),
        "cc" | "cpp" | "cxx" | "C" => Some("c++"),
        "S" => Some("assembler-with-cpp"),
        _ => None,
    }
}

fn system_include_dirs(compiler: &Path, info: &CompilerInfo, c: &Compile, driver: &str) -> Option<SystemSearchDirs> {
    let lang = infer_language(c, driver)?;
    let mut query_flags: Vec<String> = vec!["-x".into(), lang.into()];
    let mut it = c.options.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-nostdinc" | "-nostdinc++" | "-nobuiltininc" => {
                query_flags.push(arg.clone());
            }
            "-isysroot" | "--sysroot" | "-target" | "-arch" => {
                let val = it.next()?;
                query_flags.push(arg.clone());
                query_flags.push(val.clone());
            }
            a if a.starts_with("--sysroot=")
                || a.starts_with("--target=")
                || a.starts_with("-stdlib=")
                || a.starts_with("-std=")
                || a.starts_with("--std=")
                || a.starts_with("-m") =>
            {
                query_flags.push(arg.clone());
            }
            "-I" | "-D" | "-U" | "-F" | "-isystem" | "-iquote" | "-idirafter" | "-iframework" | "-include" | "-x" => {
                let _ = it.next()?;
            }
            _ => {}
        }
    }
    let memo = std::env::var_os("__FORGE_SESSION").map(PathBuf::from).map(|session| {
        let mut h = Hasher::derive_key("forge store v2 native incdirs memo v3");
        h.field(info.identity.as_bytes());
        for f in &query_flags {
            h.field(f.as_bytes());
        }
        crate::wrapper::memo_dir(&session).join(format!("ccinc3-{}", h.hex()))
    });
    if let Some(text) = memo.as_ref().and_then(|file| fs::read_to_string(file).ok())
        && let Some(parsed) = parse_system_dirs_memo(&text)
    {
        return Some(parsed);
    }
    let mut cmd = Command::new(compiler);
    cmd.args(&query_flags)
        .args(["-E", "-v", "/dev/null", "-o", "/dev/null"])
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    for var in DIRECT_INCLUDE_ENV {
        cmd.env_remove(var);
    }
    let out = crate::child::output(&mut cmd).ok()?;
    if !out.status.success() {
        return None;
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut in_list = false;
    let mut found_end = false;
    let mut entries = Vec::new();
    let mut missing = Vec::new();
    for line in stderr.lines() {
        if line.contains("#include <...> search starts here:") {
            in_list = true;
            continue;
        }
        if line.contains("End of search list.") {
            found_end = true;
            break;
        }
        if !in_list {
            if let Some(rest) = line.trim().strip_prefix("ignoring nonexistent directory \"")
                && let Some(path) = rest.strip_suffix('"')
                && !path.is_empty()
            {
                missing.push(PathBuf::from(path));
            }
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(fw) = trimmed.strip_suffix(" (framework directory)") {
            entries.push(SearchEntry::Framework(PathBuf::from(fw)));
        } else {
            entries.push(SearchEntry::Dir(PathBuf::from(trimmed)));
        }
    }
    if !found_end {
        return None;
    }
    if let Some(file) = memo {
        let mut body = String::from("v3\n");
        for entry in &entries {
            let (tag, path) = match entry {
                SearchEntry::Dir(d) => ("d\t", d),
                SearchEntry::Framework(f) => ("f\t", f),
            };
            if let Some(s) = path.to_str() {
                body.push_str(tag);
                body.push_str(&store::esc(s));
                body.push('\n');
            }
        }
        for path in &missing {
            if let Some(s) = path.to_str() {
                body.push_str("m\t");
                body.push_str(&store::esc(s));
                body.push('\n');
            }
        }
        let _ = crate::wrapper::write_artifact_record(&file, &body);
    }
    Some(SystemSearchDirs { entries, missing })
}

fn parse_system_dirs_memo(text: &str) -> Option<SystemSearchDirs> {
    let mut lines = text.lines();
    if lines.next()? != "v3" {
        return None;
    }
    let mut entries = Vec::new();
    let mut missing = Vec::new();
    for line in lines {
        let (tag, rest) = line.split_once('\t')?;
        match tag {
            "d" => entries.push(SearchEntry::Dir(PathBuf::from(store::unesc(rest)))),
            "f" => entries.push(SearchEntry::Framework(PathBuf::from(store::unesc(rest)))),
            "m" => missing.push(PathBuf::from(store::unesc(rest))),
            _ => return None,
        }
    }
    Some(SystemSearchDirs { entries, missing })
}

struct RecordedSearchDir {
    kind: DirectSearchKind,
    path: PathBuf,
    inode: Option<(u64, u64)>,
}

struct SearchDirs {
    iquote: Vec<PathBuf>,
    angle: Vec<SearchEntry>,
    forced_includes: Vec<String>,
    recorded_dirs: Vec<RecordedSearchDir>,
}

fn env_include_dirs(name: &str, cwd: &Path) -> Option<Vec<PathBuf>> {
    let Some(val) = std::env::var_os(name) else {
        return Some(Vec::new());
    };
    if val.is_empty() {
        return Some(Vec::new());
    }
    let text = val.to_str()?;
    Some(
        text.split(':')
            .map(|entry| if entry.is_empty() { cwd.to_path_buf() } else { cwd.join(entry) })
            .collect(),
    )
}

/// Validates a search directory path and returns its `(dev, ino)` if it
/// currently exists as a directory. Rejects header maps (`.hmap`), non-directory
/// files, and unexpected stat errors.
fn validate_search_dir(dir: &Path) -> Option<Option<(u64, u64)>> {
    if dir.extension() == Some(OsStr::new("hmap")) {
        return None;
    }
    match fs::metadata(dir) {
        Ok(md) => {
            if !md.is_dir() {
                return None;
            }
            Some(Some((md.dev(), md.ino())))
        }
        Err(ref e) if e.kind() == ErrorKind::NotFound || e.kind() == ErrorKind::NotADirectory => Some(None),
        Err(_) => None,
    }
}

fn collect_search_dirs(
    compiler: &Path,
    info: &CompilerInfo,
    c: &Compile,
    driver: &str,
    cwd: &Path,
) -> Option<SearchDirs> {
    let lang = infer_language(c, driver)?;
    let sys = system_include_dirs(compiler, info, c, driver)?;
    let (mut iquote, mut user_i, mut isystem, mut idirafter) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut forced_includes = Vec::new();
    let mut it = c.options.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-iquote" => {
                let val = it.next()?;
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                iquote.push(cwd.join(val));
            }
            "-I" => {
                let val = it.next()?;
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                user_i.push(cwd.join(val));
            }
            "-isystem" => {
                let val = it.next()?;
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                isystem.push(cwd.join(val));
            }
            "-idirafter" => {
                let val = it.next()?;
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                idirafter.push(cwd.join(val));
            }
            "-F" | "-iframework" => return None,
            "-include" => forced_includes.push(it.next()?.clone()),
            "-D" | "-U" | "-isysroot" | "--sysroot" | "-target" | "-arch" | "-x" => {
                let _ = it.next()?;
            }
            a if a.len() > 2 && a.starts_with("-I") => {
                let val = &a[2..];
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                user_i.push(cwd.join(val));
            }
            a if a.len() > 7 && a.starts_with("-iquote") => {
                let val = &a[7..];
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                iquote.push(cwd.join(val));
            }
            a if a.len() > 8 && a.starts_with("-isystem") => {
                let val = &a[8..];
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                isystem.push(cwd.join(val));
            }
            a if a.len() > 10 && a.starts_with("-idirafter") => {
                let val = &a[10..];
                if is_sysroot_dir_arg(val) {
                    return None;
                }
                idirafter.push(cwd.join(val));
            }
            a if a.starts_with("-F") || a.starts_with("-iframework") => return None,
            _ => {}
        }
    }
    let cpath = env_include_dirs("CPATH", cwd)?;
    let lang_env = match lang {
        "c++" => env_include_dirs("CPLUS_INCLUDE_PATH", cwd)?,
        _ => env_include_dirs("C_INCLUDE_PATH", cwd)?,
    };

    // Collect `(dev, ino)` of every system-priority directory (`-isystem`,
    // language include env, compiler default system dirs, `-idirafter`) and
    // record every search directory's state so direct hits can re-verify that
    // absent paths did not become header maps or symlinks aliasing system dirs.
    let mut system_inodes: HashSet<(u64, u64)> = HashSet::new();
    let mut recorded_dirs: Vec<RecordedSearchDir> = Vec::new();
    for dir in &sys.missing {
        if validate_search_dir(dir)?.is_some() {
            return None;
        }
        recorded_dirs.push(RecordedSearchDir { kind: DirectSearchKind::System, path: dir.clone(), inode: None });
    }
    for entry in &sys.entries {
        let dir = match entry {
            SearchEntry::Dir(d) | SearchEntry::Framework(d) => d,
        };
        let state = validate_search_dir(dir)?;
        if let Some(ino) = state {
            system_inodes.insert(ino);
        }
        recorded_dirs.push(RecordedSearchDir { kind: DirectSearchKind::System, path: dir.clone(), inode: state });
    }
    for dir in isystem.iter().chain(&lang_env).chain(&idirafter) {
        let state = validate_search_dir(dir)?;
        if let Some(ino) = state {
            system_inodes.insert(ino);
        }
        recorded_dirs.push(RecordedSearchDir { kind: DirectSearchKind::System, path: dir.clone(), inode: state });
    }
    for dir in user_i.iter().chain(&cpath).chain(&iquote) {
        let state = validate_search_dir(dir)?;
        if let Some(ino) = state
            && system_inodes.contains(&ino)
        {
            return None;
        }
        recorded_dirs.push(RecordedSearchDir { kind: DirectSearchKind::User, path: dir.clone(), inode: state });
    }

    let mut angle = Vec::new();
    angle.extend(user_i.into_iter().map(SearchEntry::Dir));
    angle.extend(cpath.into_iter().map(SearchEntry::Dir));
    angle.extend(isystem.into_iter().map(SearchEntry::Dir));
    angle.extend(lang_env.into_iter().map(SearchEntry::Dir));
    angle.extend(sys.entries);
    angle.extend(idirafter.into_iter().map(SearchEntry::Dir));
    Some(SearchDirs { iquote, angle, forced_includes, recorded_dirs })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SettledState {
    Settled,
    MarginBeforeStart,
    AfterStart,
}

fn metadata_settled_state(md: &fs::Metadata, started: SystemTime) -> SettledState {
    if store::settled(md, started) {
        return SettledState::Settled;
    }
    let Ok(secs) = u64::try_from(md.ctime()) else {
        return SettledState::AfterStart;
    };
    let Ok(nsec) = u32::try_from(md.ctime_nsec()) else {
        return SettledState::AfterStart;
    };
    let ctime = std::time::UNIX_EPOCH + std::time::Duration::new(secs, nsec);
    if ctime < started {
        SettledState::MarginBeforeStart
    } else {
        SettledState::AfterStart
    }
}

/// Returns the nearest existing ancestor of `path` along with its followed
/// metadata and symlink metadata.
fn nearest_existing_parent(path: &Path) -> Option<(PathBuf, fs::Metadata, fs::Metadata)> {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        match fs::metadata(dir) {
            Ok(md) => {
                let lmd = fs::symlink_metadata(dir).ok()?;
                return Some((dir.to_path_buf(), md, lmd));
            }
            Err(ref e) if e.kind() == ErrorKind::NotFound || e.kind() == ErrorKind::NotADirectory => {
                cur = dir.parent();
            }
            Err(_) => return None,
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn save_direct(
    store: &Store,
    compiler: &Path,
    info: &CompilerInfo,
    driver: &str,
    remap_flags: &[String],
    c: &Compile,
    output: &Path,
    key: &Key,
    dk: &DirectKeys,
    object_key: &str,
    object_shared: bool,
    prefixes: &[(String, &'static str)],
    remaps: &[String],
    cwd: &Path,
    started: SystemTime,
) -> Option<()> {
    if key.file_records.is_empty() || key.file_records.len() > MAX_DIRECT_INCLUDED {
        return None;
    }
    let source_path = cwd.join(&c.source);
    let source_rec = key.file_records.iter().find(|r| r.path == source_path)?;
    if source_rec.sha != dk.source_sha {
        return None;
    }
    let mut use_shared = object_shared;
    let mut included_inodes: HashMap<(u64, u64), store::FileIdentity> = HashMap::with_capacity(key.file_records.len());
    let mut included_paths: HashSet<PathBuf> = HashSet::with_capacity(key.file_records.len());
    for rec in &key.file_records {
        let scan = rec.scan.as_ref()?;
        let id = rec.id?;
        if rec.path != source_path && has_precompiled_sibling(&rec.path) {
            return None;
        }
        included_inodes.insert((id.dev, id.ino as u64), id);
        included_paths.insert(rec.path.clone());
        if scan.uses_file_macro && use_shared {
            let path_str = rec.path.to_str()?;
            if shared(path_str, prefixes).as_ref() != path_str && !is_remapped(path_str, remaps) {
                use_shared = false;
            }
        }
    }

    // Directories that this compilation itself wrote to (`-o` / `-MF`) have
    // their ctime updated after `started`; when an absent/present candidate
    // shares one of those directories, we require a post-walk `-E` + identity
    // re-check instead of rejecting outright.
    let mut output_dir_inodes: HashSet<(u64, u64)> = HashSet::new();
    if let Some(dir) = output.parent()
        && let Ok(md) = fs::metadata(dir)
    {
        output_dir_inodes.insert((md.dev(), md.ino()));
    }
    if let Some(dep) = &c.dep
        && let Some(dir) = cwd.join(&dep.file).parent()
        && let Ok(md) = fs::metadata(dir)
    {
        output_dir_inodes.insert((md.dev(), md.ino()));
    }

    let search = collect_search_dirs(compiler, info, c, driver, cwd)?;
    let mut accounted: HashSet<(u64, u64)> = HashSet::with_capacity(included_inodes.len());
    let src_id = source_rec.id?;
    accounted.insert((src_id.dev, src_id.ino as u64));

    let mut absent_raw: BTreeSet<PathBuf> = BTreeSet::new();
    let mut present_raw: BTreeSet<PathBuf> = BTreeSet::new();
    let mut unsettled_absent: BTreeSet<PathBuf> = BTreeSet::new();
    let mut unsettled_present: HashMap<PathBuf, store::FileIdentity> = HashMap::new();
    let mut unsettled_parents: HashMap<PathBuf, store::FileIdentity> = HashMap::new();
    let mut seen_angle: HashSet<(bool, String)> = HashSet::new();
    let mut seen_quote: HashSet<(PathBuf, bool, String)> = HashSet::new();

    let parent_needs_recheck = |parent_md: &fs::Metadata, parent_lmd: &fs::Metadata| -> Option<bool> {
        let st_md = metadata_settled_state(parent_md, started);
        let st_lmd = metadata_settled_state(parent_lmd, started);
        if st_md == SettledState::Settled && st_lmd == SettledState::Settled {
            return Some(false);
        }
        if st_lmd == SettledState::AfterStart && parent_lmd.file_type().is_symlink() {
            return None;
        }
        if st_md == SettledState::AfterStart && !output_dir_inodes.contains(&(parent_md.dev(), parent_md.ino())) {
            return None;
        }
        Some(true)
    };

    let mut walk_candidates = |candidates: &[PathBuf], scan_all: bool| -> Option<()> {
        for cand in candidates {
            match fs::symlink_metadata(cand) {
                Err(ref e) if e.kind() == ErrorKind::NotFound || e.kind() == ErrorKind::NotADirectory => {
                    if has_precompiled_sibling(cand) {
                        return None;
                    }
                    let (parent_path, parent_md, parent_lmd) = nearest_existing_parent(cand)?;
                    if parent_needs_recheck(&parent_md, &parent_lmd)? {
                        unsettled_parents.insert(parent_path, store::FileIdentity::from_metadata(&parent_md)?);
                        unsettled_absent.insert(cand.clone());
                    }
                    absent_raw.insert(cand.clone());
                }
                Err(_) => return None,
                Ok(lmd) => {
                    let md = fs::metadata(cand).ok()?;
                    if !md.is_file() || has_precompiled_sibling(cand) {
                        return None;
                    }
                    let inode = (md.dev(), md.ino());
                    if let Some(&expected_id) = included_inodes.get(&inode) {
                        if store::FileIdentity::from_metadata(&md) != Some(expected_id) {
                            return None;
                        }
                        if lmd.file_type().is_symlink() && !included_paths.contains(cand) {
                            let st_lmd = metadata_settled_state(&lmd, started);
                            if st_lmd == SettledState::AfterStart {
                                return None;
                            }
                            let (parent_path, parent_md, parent_lmd) = nearest_existing_parent(cand)?;
                            if st_lmd == SettledState::MarginBeforeStart || parent_needs_recheck(&parent_md, &parent_lmd)? {
                                unsettled_parents.insert(parent_path, store::FileIdentity::from_metadata(&parent_md)?);
                            }
                        }
                        accounted.insert(inode);
                    } else {
                        let st_md = metadata_settled_state(&md, started);
                        let st_lmd = metadata_settled_state(&lmd, started);
                        if st_md == SettledState::AfterStart || st_lmd == SettledState::AfterStart {
                            return None;
                        }
                        let (parent_path, parent_md, parent_lmd) = nearest_existing_parent(cand)?;
                        let parent_unsettled = parent_needs_recheck(&parent_md, &parent_lmd)?;
                        if st_md == SettledState::MarginBeforeStart || st_lmd == SettledState::MarginBeforeStart || parent_unsettled {
                            unsettled_present.insert(cand.clone(), store::FileIdentity::from_metadata(&md)?);
                            unsettled_parents.insert(parent_path, store::FileIdentity::from_metadata(&parent_md)?);
                        }
                        present_raw.insert(cand.clone());
                    }
                    if !scan_all {
                        break;
                    }
                }
            }
        }
        Some(())
    };

    let push_angle_candidates = |cands: &mut Vec<PathBuf>, name: &str| {
        for entry in &search.angle {
            match entry {
                SearchEntry::Dir(dir) => cands.push(dir.join(name)),
                SearchEntry::Framework(dir) => {
                    if let Some((fw, rest)) = name.split_once('/')
                        && !fw.is_empty()
                        && !rest.is_empty()
                    {
                        cands.push(dir.join(format!("{fw}.framework/Headers")).join(rest));
                        cands.push(dir.join(format!("{fw}.framework/PrivateHeaders")).join(rest));
                    }
                }
            }
        }
    };

    let build_candidates = |base_dir: Option<&Path>, kind: &IncludeKind, name: &str| -> Vec<PathBuf> {
        if Path::new(name).is_absolute() {
            return vec![PathBuf::from(name)];
        }
        let mut cands = Vec::new();
        if *kind == IncludeKind::Quote {
            if let Some(dir) = base_dir {
                cands.push(dir.join(name));
            }
            for dir in &search.iquote {
                cands.push(dir.join(name));
            }
        }
        push_angle_candidates(&mut cands, name);
        cands
    };

    // Account for `-include <file>` options.
    for inc in &search.forced_includes {
        let mut cands = Vec::new();
        if Path::new(inc).is_absolute() {
            cands.push(PathBuf::from(inc));
        } else {
            cands.push(cwd.join(inc));
            for dir in &search.iquote {
                cands.push(dir.join(inc));
            }
            push_angle_candidates(&mut cands, inc);
        }
        walk_candidates(&cands, false)?;
    }

    // GCC implicitly pre-includes `stdc-predef.h` on Linux.
    if key.file_records.iter().any(|r| r.path.file_name() == Some(OsStr::new("stdc-predef.h"))) {
        let cands = build_candidates(None, &IncludeKind::Angle, "stdc-predef.h");
        walk_candidates(&cands, false)?;
    }

    // Walk every directive in every included file.
    for rec in &key.file_records {
        let scan = rec.scan.as_ref()?;
        let parent = rec.path.parent();
        for dir in &scan.directives {
            match dir.kind {
                IncludeKind::Angle => {
                    if !seen_angle.insert((dir.next, dir.name.clone())) {
                        continue;
                    }
                    let cands = build_candidates(None, &IncludeKind::Angle, &dir.name);
                    walk_candidates(&cands, dir.next)?;
                }
                IncludeKind::Quote => {
                    let parent_buf = parent.map(Path::to_path_buf).unwrap_or_default();
                    if !seen_quote.insert((parent_buf, dir.next, dir.name.clone())) {
                        continue;
                    }
                    let cands = build_candidates(parent, &IncludeKind::Quote, &dir.name);
                    walk_candidates(&cands, dir.next)?;
                }
            }
        }
    }

    // Self-checking soundness proof: every file the compiler actually read
    // must be accounted for by our include walk.
    if !included_inodes.keys().all(|ino| accounted.contains(ino)) {
        return None;
    }
    if absent_raw.len() > MAX_DIRECT_ABSENT
        || present_raw.len() > MAX_DIRECT_PRESENT
        || search.recorded_dirs.len() > MAX_DIRECT_SEARCH_DIRS
    {
        return None;
    }

    // If any walked candidate or its nearest existing parent fell inside the
    // coarse-clock margin before `started` (e.g. a freshly created `OUT_DIR`
    // on Linux), re-verify preprocessing against `key.preprocess_sha` and
    // confirm every unsettled path/parent stayed unchanged.
    if !unsettled_parents.is_empty() || !unsettled_present.is_empty() {
        let mut cmd = Command::new(compiler);
        cmd.args(remap_flags)
            .args(verify_preprocess_args(c))
            .stdin(Stdio::null())
            .stderr(Stdio::null());
        let out = crate::child::output(&mut cmd).ok()?;
        if !out.status.success() || hash::hex_of(&out.stdout) != key.preprocess_sha {
            return None;
        }
        for cand in &unsettled_absent {
            if !path_is_absent(cand) || has_precompiled_sibling(cand) {
                return None;
            }
        }
        for (parent, expected_id) in &unsettled_parents {
            if store::FileIdentity::from_path(parent) != Some(*expected_id) {
                return None;
            }
        }
        for (cand, expected_id) in &unsettled_present {
            if store::FileIdentity::from_path(cand) != Some(*expected_id) {
                return None;
            }
        }
    }

    let dep_raw = if let Some(dep) = &c.dep {
        Some(fs::read(cwd.join(&dep.file)).ok()?)
    } else {
        None
    };

    // Determine if the entire entry can be normalized for `dk.shared`; if not,
    // fall back cleanly to `dk.exact`.
    let build_entry = |shared_mode: bool| -> Option<DirectEntry> {
        let dep_content = match &dep_raw {
            Some(bytes) if shared_mode => Some(normalize_target_bytes(bytes, prefixes)?.into_owned()),
            Some(bytes) => Some(bytes.clone()),
            None => None,
        };
        let mut search_dirs = Vec::with_capacity(search.recorded_dirs.len());
        let mut seen_sdirs: HashSet<(DirectSearchKind, String)> = HashSet::with_capacity(search.recorded_dirs.len());
        let mut group_by_inode: HashMap<(u64, u64), u32> = HashMap::new();
        for sdir in &search.recorded_dirs {
            let norm = normalize_direct_path(&sdir.path, prefixes, shared_mode)?;
            if !seen_sdirs.insert((sdir.kind, norm.clone())) {
                continue;
            }
            let dir_state = match sdir.inode {
                None => DirectSearchState::Missing,
                Some(inode) => {
                    let next_group = u32::try_from(group_by_inode.len()).ok()?;
                    let group = *group_by_inode.entry(inode).or_insert(next_group);
                    DirectSearchState::Dir { group }
                }
            };
            search_dirs.push(DirectSearchDir { kind: sdir.kind, path: norm, state: dir_state });
        }
        let mut included = Vec::with_capacity(key.file_records.len());
        for rec in &key.file_records {
            let path = normalize_direct_path(&rec.path, prefixes, shared_mode)?;
            let link_target = match &rec.link_target {
                Some(t) => Some(normalize_direct_path(Path::new(t), prefixes, shared_mode)?),
                None => None,
            };
            let settled_id = (!rec.is_symlink).then_some(rec.id).flatten().filter(|id| id.settled(started));
            included.push(DirectIncluded {
                sha: rec.sha.clone(),
                is_symlink: rec.is_symlink,
                path,
                link_target,
                settled_id,
            });
        }
        let mut absent = Vec::with_capacity(absent_raw.len());
        for p in &absent_raw {
            absent.push(normalize_direct_path(p, prefixes, shared_mode)?);
        }
        absent.sort();
        absent.dedup();
        let mut present = Vec::with_capacity(present_raw.len());
        for p in &present_raw {
            present.push(normalize_direct_path(p, prefixes, shared_mode)?);
        }
        present.sort();
        present.dedup();
        Some(DirectEntry {
            object_key: object_key.to_string(),
            object_shared,
            dep_content,
            search_dirs,
            included,
            absent,
            present,
        })
    };

    let (direct_key, new_entry) = if use_shared {
        if let Some(entry) = build_entry(true) {
            (dk.shared.as_str(), entry)
        } else {
            (dk.exact.as_str(), build_entry(false)?)
        }
    } else {
        (dk.exact.as_str(), build_entry(false)?)
    };

    let _lock = store.write_lock().ok()??;
    let mut entries = store
        .read_direct(direct_key, MAX_DIRECT_MANIFEST_BYTES)
        .and_then(|text| parse_direct_manifest(&text))
        .unwrap_or_default();
    entries.retain(|e| !(e.object_key == new_entry.object_key && e.dep_content == new_entry.dep_content));
    entries.insert(0, new_entry);
    entries.truncate(MAX_DIRECT_ENTRIES);

    // Shrink if needed so the manifest always stays within the byte bound.
    let text = loop {
        let candidate = serialize_direct_manifest(&entries);
        if candidate.len() <= MAX_DIRECT_MANIFEST_BYTES {
            break candidate;
        }
        if entries.len() <= 1 {
            return None;
        }
        entries.pop();
    };
    store.write_direct(direct_key, &text).ok()?;
    Some(())
}

fn log(kind: &str, source: &str, started: SystemTime) {
    let name = Path::new(source).file_name().unwrap_or_default().to_string_lossy().replace(['\t', '\n'], " ");
    if crate::timings::enabled() {
        let start = started.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        crate::timings::record_native(&name, start, kind == "cc-hit");
    }
    let Some(session) = std::env::var_os("__FORGE_SESSION") else { return };
    if let Ok(mut f) = fs::File::options().append(true).create(true).open(session) {
        let _ = f.write_all(format!("{kind}\t{name}\t0\t0\t\n").as_bytes());
    }
}

struct CompilerInfo {
    identity: String,
    file_prefix_map: bool,
    date_time_warning: bool,
}

fn supports_file_prefix_map(compiler: &Path) -> bool {
    let mut cmd = Command::new(compiler);
    cmd.args(["-ffile-prefix-map=/a/=/b/", "-E", "-x", "c", "/dev/null"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    crate::child::status(&mut cmd).is_ok_and(|s| s.success())
}

fn supports_date_time_warning(compiler: &Path) -> bool {
    let mut cmd = Command::new(compiler);
    cmd.args([
        "-Wdate-time",
        "-Wno-error=date-time",
        "-fdiagnostics-show-option",
        "-E",
        "-x",
        "c",
        "/dev/null",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null());
    crate::child::output(&mut cmd).is_ok_and(|o| o.status.success() && o.stderr.is_empty())
}

/// What the compiler is, asked once per build: the answer takes several
/// processes, and a build runs hundreds of compilations.
fn compiler_info(compiler: &Path) -> Option<CompilerInfo> {
    let memo = std::env::var_os("__FORGE_SESSION").map(PathBuf::from).and_then(|session| {
        use std::os::unix::fs::MetadataExt;
        let md = fs::metadata(compiler).ok()?;
        let mut h = Hasher::derive_key("forge store v2 native compiler memo");
        h.field(compiler.as_os_str().as_encoded_bytes());
        for n in [md.dev(), md.ino(), md.size(), md.ctime() as u64, md.ctime_nsec() as u64] {
            h.field(n.to_le_bytes());
        }
        for name in crate::native_cache::TOOL_ENV.iter().flat_map(|names| names.iter()) {
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        h.field(std::env::var_os("PATH").unwrap_or_default().as_encoded_bytes());
        h.field(std::env::var_os("HOME").unwrap_or_default().as_encoded_bytes());
        h.field(std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default().as_encoded_bytes());
        h.field(std::env::var_os("DYLD_LIBRARY_PATH").unwrap_or_default().as_encoded_bytes());
        // `xcode-select --switch`
        h.field(fs::read_link("/var/db/xcode_select_link").unwrap_or_default().as_os_str().as_encoded_bytes());
        Some(crate::wrapper::memo_dir(&session).join(format!("cc3-{}", h.hex())))
    });
    if let Some(text) = memo.as_ref().and_then(|file| fs::read_to_string(file).ok()) {
        let mut lines = text.lines();
        if let (Some(identity), Some(fpm), Some(dtw), None) =
            (lines.next(), lines.next(), lines.next(), lines.next())
            && identity.len() == 64
            && matches!(fpm, "0" | "1")
            && matches!(dtw, "0" | "1")
        {
            return Some(CompilerInfo {
                identity: identity.to_string(),
                file_prefix_map: fpm == "1",
                date_time_warning: dtw == "1",
            });
        }
    }
    let mut h = Hasher::derive_key("forge store v3 native compiler info");
    h.field(crate::native_cache::compiler_identity(compiler)?);
    // The version, the default target, the helper programs' directory and
    // the configuration files the driver reads by itself.
    let mut v_cmd = Command::new(compiler);
    v_cmd.arg("-v").env("LC_ALL", "C").stdin(Stdio::null());
    let out = crate::child::output(&mut v_cmd).ok()?;
    if !out.status.success() {
        return None;
    }
    h.field(&out.stderr);
    for line in String::from_utf8_lossy(&out.stderr).lines() {
        if let Some(file) = line.strip_prefix("Configuration file: ") {
            h.field(fs::read(file).ok()?);
        }
    }
    if cfg!(not(target_os = "macos")) {
        // gcc's compilers and assembler are separate programs.
        for program in ["cc1", "cc1plus", "as"] {
            let mut p_cmd = Command::new(compiler);
            p_cmd.arg(format!("-print-prog-name={program}")).stdin(Stdio::null());
            let out = crate::child::output(&mut p_cmd).ok()?;
            let name = String::from_utf8(out.stdout).ok()?;
            let path: Vec<_> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
            let found = crate::native_cache::find(&path, OsStr::new(name.trim()));
            hash_compiler_helper(found, &mut h)?;
        }
    }
    let identity = h.hex();
    let file_prefix_map = supports_file_prefix_map(compiler);
    let date_time_warning = supports_date_time_warning(compiler);
    if let Some(file) = memo {
        let _ = crate::wrapper::write_artifact_record(
            &file,
            &format!("{identity}\n{}\n{}\n", u8::from(file_prefix_map), u8::from(date_time_warning)),
        );
    }
    Some(CompilerInfo { identity, file_prefix_map, date_time_warning })
}

fn hash_compiler_helper(found: Option<PathBuf>, hash: &mut Hasher) -> Option<()> {
    let Some(found) = found else {
        hash.field("absent");
        return Some(());
    };
    let resolved = found.canonicalize().unwrap_or(found);
    match fs::File::open(&resolved) {
        Ok(mut file) => {
            let content_sha = crate::native_cache::binary_content_hash(&resolved, &mut file)?;
            let shared_libs = crate::native_cache::toolchain_shared_lib_hashes(&resolved, &mut file)?;
            hash.field("present");
            hash.field(resolved.as_os_str().as_encoded_bytes());
            hash.field(&content_sha);
            for (lib_path, lib_sha) in shared_libs {
                hash.field("shared-lib");
                hash.field(lib_path.as_os_str().as_encoded_bytes());
                hash.field(&lib_sha);
            }
            Some(())
        }
        Err(_) => {
            // Preserve tolerance for execute-only / unreadable helper binaries
            // (such as `as`) instead of disabling the native cache.
            if let Ok(md) = fs::metadata(&resolved) {
                hash.field("unreadable");
                hash.field(resolved.as_os_str().as_encoded_bytes());
                crate::native_cache::hash_metadata(hash, &md);
            } else {
                hash.field("absent");
            }
            Some(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(line: &str) -> Option<Compile> {
        parse(&line.split_whitespace().map(OsString::from).collect::<Vec<_>>())
    }

    #[test]
    fn only_compilations_of_one_source_are_cached() {
        let c = parsed("-O3 -ffunction-sections -fPIC -gdwarf-2 -arch arm64 -I include -DX=1 -Wall -std=c11 -o out/a.o -c src/a.c").unwrap();
        assert_eq!((c.source.as_str(), c.output.as_path(), c.debug, c.plain_asm), ("src/a.c", Path::new("out/a.o"), true, false));
        assert!(c.preprocess.contains(&"-fpch-preprocess".to_string()));
        assert!(c.preprocess.contains(&"-E".to_string()) && !c.preprocess.iter().any(|a| a == "-c" || a == "-o"));
        assert!(!c.options.iter().any(|a| a == "src/a.c" || a == "out/a.o"));
        assert!(parsed("-g0 -Wa,--noexecstack -m64 -c -o a.o a.S").is_some_and(|c| !c.debug && !c.plain_asm));
        assert!(parsed("-c -o a.o a.s").unwrap().plain_asm);
        assert!(parsed("-x c++ -c -o a.o a.inc").is_some());
        for line in [
            "a.o b.o -o app", "-shared -o liba.so a.o", "-E a.c -o a.i", "-S -o a.s a.c", "-c a.c", "-c -o a.o", "-v",
            "-c -o a.o a.c b.c", "-c -o a.o -", "-c -o a.o @args", "-c -o a.o -x c -", "-c -o a.o a.m", "-c -o a.o a.c -x c++",
            "-c -o a.o a.c -save-temps", "-c -o a.o a.c -fmodules", "-c -o a.o a.c -fprofile-use=x", "-c -o a.o a.c -fplugin=x",
            "-c -o a.o a.c -march=native", "-c -o a.o a.c -gsplit-dwarf", "-c -o a.o a.c -Xclang -foo", "-c -o a.o a.c -mllvm -x",
            "-c -o a.o a.c -arch arm64 -arch x86_64", "-c -o a.o a.c -Wp,-MD,x", "-c -o a.o a.c -Wa,-a=x", "-c -o a.o a.c -specs=x",
            "-c -o a.o a.c --config=x", "-c -o a.o a.c --coverage", "-c -o a.o a.c -flto", "-c -o a.o a.c -B.", "-c -o a.o -o b.o a.c",
            "-c -o a.o a.c -O2,x", "-c -o a.o a.c -M", "-c -o a.o a.c -ivfsoverlay x", "-c -o a.o a.c -fsyntax-only",
            "-c -o a.o a.c -fdiagnostics-absolute-paths", "-c -o a.o a.c -imacros x.h",
        ] {
            assert_eq!(parsed(line), None, "{line}");
        }
    }

    #[test]
    fn dependency_files_need_their_names() {
        let c = parsed("-MD -MT x.o -MF x.d -c -o x.o x.c").unwrap();
        assert!(c.options.is_empty());
        assert!(c.preprocess.join(" ").contains("-MD -MT x.o -MF x.d"));
        assert!(parsed("-MMD -MP -MQ x.o -MF x.d -c -o x.o x.c").is_some());
        for line in ["-MD -c -o x.o x.c", "-MD -MF x.d -c -o x.o x.c", "-MF x.d -MT x.o -c -o x.o x.c", "-MD -MT x -MF x.d -c -o x.o x.s"] {
            assert_eq!(parsed(line), None, "{line}");
        }
    }

    #[test]
    fn keys_ignore_the_worktree_but_not_what_the_object_can_hold() {
        let hash = |worktree: &str, options: &str, text: &str| {
            let cwd = PathBuf::from(format!("/work/{worktree}/crate"));
            let target = format!("/work/{worktree}/target");
            let c = parsed(&format!("{options} -I{target}/gen -c -o {target}/x.o /dev/null.c")).unwrap();
            let mut prefixes = vec![(target, "$FORGE{TARGET}")];
            if !c.debug {
                prefixes.push((cwd.to_str().unwrap().to_string(), "$FORGE{CWD}"));
            }
            key(&c, "clang", "cc", text.as_bytes(), &prefixes, &[], &cwd)
        };
        let text = |worktree: &str| format!("# 1 \"/work/{worktree}/target/gen/a.h\" 1\nint a;\n");
        let (one, two) = (hash("one", "-O2", &text("one")).unwrap(), hash("two", "-O2", &text("two")).unwrap());
        assert_eq!(one.shared, two.shared);
        assert_ne!(one.exact, two.exact);
        assert!(one.files.contains(Path::new("/work/one/target/gen/a.h")));
        assert_ne!(one.shared, hash("one", "-O3", &text("one")).unwrap().shared);
        assert_ne!(one.shared, hash("one", "-O2", &text("one").replace("int a", "int b")).unwrap().shared);
        // The exact key has the working directory, whatever the text names.
        let (one, two) = (hash("one", "-O2", "int a;\n").unwrap(), hash("two", "-O2", "int a;\n").unwrap());
        assert_eq!(one.shared, two.shared);
        assert_ne!(one.exact, two.exact);
        // A path in the program is part of it.
        let file = |worktree: &str| format!("char *f = \"/work/{worktree}/target/gen/a.h\";\n");
        assert_ne!(hash("one", "-O2", &file("one")).unwrap().shared, hash("two", "-O2", &file("two")).unwrap().shared);
        for text in ["asm(\".incbin \\\"x\\\"\");", "f(__builtin_FILE());", "#pragma GCC pch_preprocess \"x\""] {
            assert!(hash("one", "-O2", text).is_none(), "{text}");
        }
    }

    #[test]
    fn line_markers_name_files() {
        assert_eq!(line_marker(b"# 12 \"a b.h\" 1 3\n"), Some((&b"# 12 \""[..], &b"a b.h"[..], &b"\" 1 3\n"[..])));
        assert_eq!(line_marker(b"# 1 \"a\\\"b\"\n").unwrap().1, b"a\\\"b");
        for line in [&b"# comment \"x\"\n"[..], b"# 12\n", b"# 1 \"open\n", b"int x;\n"] {
            assert_eq!(line_marker(line), None);
        }
        assert_eq!(unescape(br#"a\"b\\c"#).as_deref(), Some(r#"a"b\c"#));
    }

    #[test]
    fn target_prefix_maps_remap_only_target_dir_with_trailing_slash_and_respect_user_and_coverage_flags() {
        let dir = crate::store::test_dir("native-prefix-map");
        let ws = dir.join("repo");
        let target = ws.join("target");
        let sibling = ws.join("target-other");
        let out = target.join("debug/build/sys-0123/out");
        let crate_dir = ws.join("crates/sys");
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        fs::create_dir_all(&crate_dir).unwrap();
        fs::write(target.join("CACHEDIR.TAG"), "").unwrap();

        let maps = target_prefix_maps_from(Some(&out));
        let ws_canon = ws.canonicalize().unwrap().to_str().unwrap().to_string();
        let target_canon = target.canonicalize().unwrap().to_str().unwrap().to_string();
        let sibling_canon = sibling.canonicalize().unwrap().to_str().unwrap().to_string();
        assert!(maps.contains(&target_canon), "{maps:?}");
        assert!(!maps.contains(&ws_canon), "workspace root must not be remapped: {maps:?}");

        let flags = prefix_map_flags(&maps);
        assert!(flags.contains(&format!("-ffile-prefix-map={target_canon}/={TARGET_VIRTUAL}/")), "{flags:?}");
        assert!(flags.iter().all(|f| !f.contains("/forge-workspace")), "{flags:?}");

        // Files under target_dir are remapped; sibling dirs, workspace files, and target_dir itself are not.
        assert!(is_remapped(&format!("{target_canon}/debug/build/sys-0123/out/gen.h"), &maps));
        assert!(!is_remapped(&format!("{sibling_canon}/sib.h"), &maps));
        assert!(!is_remapped(&format!("{ws_canon}/crates/sys/a.c"), &maps));
        assert!(!is_remapped(&target_canon, &maps));

        assert!(has_prefix_map_arg(&[OsString::from("-ffile-prefix-map=/a/=/b/")]));
        assert!(has_prefix_map_arg(&[OsString::from("-fdebug-prefix-map=/a/=/b/")]));
        assert!(has_prefix_map_arg(&[OsString::from("-fmacro-prefix-map=/a/=/b/")]));
        assert!(!has_prefix_map_arg(&[OsString::from("-O2"), OsString::from("-g")]));

        assert!(has_coverage_or_profile_arg(&[OsString::from("-fprofile-instr-generate")]));
        assert!(has_coverage_or_profile_arg(&[OsString::from("-fcoverage-mapping")]));
        assert!(has_coverage_or_profile_arg(&[OsString::from("--coverage")]));
        assert!(has_coverage_or_profile_arg(&[OsString::from("-ftest-coverage")]));
        assert!(!has_coverage_or_profile_arg(&[OsString::from("-O2"), OsString::from("-g")]));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn single_pass_debug_and_clock_key_handling() {
        let dir = crate::store::test_dir("native-single-pass-clock");
        let clean_c = dir.join("clean.c");
        let hdr_h = dir.join("hdr.h");
        let clock_h = dir.join("clock.h");
        fs::write(&clean_c, "int f(void) { return 1; }\n").unwrap();
        fs::write(&hdr_h, "#define X 42\n").unwrap();
        fs::write(&clock_h, "const char *t = __TIME__;\n").unwrap();

        let make = |flags: &str, hdr: &Path| {
            let c = parsed(&format!("{flags} -c -o out.o clean.c")).unwrap();
            let text = format!("# 1 \"{}\"\nint f(void) {{ return 1; }}\n", hdr.display());
            (c, text)
        };

        let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &dir };

        // Debug key with real files matches between check_clock=false and check_clock=true
        // when no header references __DATE__/__TIME__.
        let (c_dbg, text_ok) = make("-g -O0", &hdr_h);
        let k_plain = key_inner(&c_dbg, text_ok.as_bytes(), &env, false).unwrap();
        let k_checked = key_inner(&c_dbg, text_ok.as_bytes(), &env, true).unwrap();
        assert_eq!(k_plain.shared, k_checked.shared);
        assert_eq!(k_plain.exact, k_checked.exact);

        // A header naming __TIME__ is rejected in both debug and non-debug modes
        // when check_clock is enabled.
        let (c_dbg_clk, text_clk) = make("-g -O0", &clock_h);
        assert!(key_inner(&c_dbg_clk, text_clk.as_bytes(), &env, true).is_none());
        let (c_rel_clk, text_clk2) = make("-O2", &clock_h);
        assert!(key_inner(&c_rel_clk, text_clk2.as_bytes(), &env, true).is_none());

        fs::remove_dir_all(dir).unwrap();
    }

    /// The keys of a compilation without remaps, and the direct ones, field by
    /// field. Forge 0.2.4 wrote them without `version`.
    fn keys_with(version: Option<&[u8]>, c: &Compile, text: &[u8], cwd: &Path) -> [String; 4] {
        let source = fs::read(cwd.join(&c.source)).unwrap();
        let cwd_bytes = cwd.as_os_str().as_encoded_bytes();
        let pwd = std::env::var_os("PWD").filter(|pwd| Path::new(pwd).canonicalize().ok() == cwd.canonicalize().ok());
        let build = |direct: bool, exact: bool| {
            let mut h = Hasher::derive_key(if direct { "forge store v2 native direct v1" } else { "forge store v2 native object" });
            h.field("clang");
            h.field("cc");
            h.field([c.debug as u8, 0]);
            if let Some(version) = version {
                h.field(version);
            }
            for name in KEY_ENV.iter().chain(DIRECT_INCLUDE_ENV.iter().filter(|_| direct)) {
                h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
            }
            if c.debug {
                h.field(cwd_bytes);
                h.field(pwd.as_deref().unwrap_or_default().as_encoded_bytes());
            }
            if exact {
                h.field(cwd_bytes);
            }
            for arg in std::iter::once(&c.source).chain(&c.options) {
                h.field(arg);
            }
            if direct {
                h.field([0u8]);
                h.field(hash::hex_of(&source));
            } else {
                h.field(text);
                if c.debug {
                    h.field(hash::hex_of(&source));
                }
            }
            h.hex()
        };
        [build(false, false), build(false, true), build(true, false), build(true, true)]
    }

    #[test]
    fn debug_objects_stored_before_compressed_sections_were_scanned_are_not_served() {
        let dir = crate::store::test_dir("native-debug-key-version");
        let text = b"int f(void) { return 1; }\n";
        fs::write(dir.join("a.c"), text).unwrap();
        let store = Store::new(&dir.join("store"));
        let stale = dir.join("stale.o");
        fs::write(&stale, "an object with the path of another worktree").unwrap();
        let output = dir.join("out.o");

        for (flags, debug) in [("-g -O0", true), ("-O2", false)] {
            let c = parsed(&format!("{flags} -c -o out.o a.c")).unwrap();
            assert_eq!(c.debug, debug);
            let key = key(&c, "clang", "cc", text, &[], &[], &dir).unwrap();
            let direct = compute_direct_keys(&c, "clang", "cc", &[], &[], &dir).unwrap();
            let now = [&key.shared, &key.exact, &direct.shared, &direct.exact].map(String::clone);
            let old = keys_with(None, &c, text, &dir);
            // The version is the only difference, and only with debug information.
            assert_eq!(now, keys_with(debug.then_some(DEBUG_KEY_VERSION), &c, text, &dir), "{flags}");

            // What 0.2.4 left in the store: the object, and the direct entries that name it.
            let written = Key { shared: old[0].clone(), exact: old[1].clone(), ..key };
            let (stored, is_shared) = save(&store, &written, &[], &stale, b"", 1).unwrap();
            assert_eq!((stored, is_shared), (old[0].as_str(), true));
            for direct_key in &old[2..] {
                store.write_direct(direct_key, "an entry").unwrap();
            }
            assert!(restore(&store, &old[0], true, &output, None).is_some(), "{flags}: the old entry is readable");

            let object_served = now[..2].iter().any(|k| restore(&store, k, true, &output, None).is_some());
            let direct_served = now[2..].iter().any(|k| store.read_direct(k, MAX_DIRECT_MANIFEST_BYTES).is_some());
            assert_eq!((object_served, direct_served), (!debug, !debug), "{flags}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn exact_pedantic_and_debug_flags_are_accepted() {
        for line in [
            "-pedantic -c -o a.o a.c",
            "-ggdb -c -o a.o a.c",
            "-gdwarf -c -o a.o a.c",
            "-gstrict-dwarf -c -o a.o a.c",
            "-gcolumn-info -c -o a.o a.c",
        ] {
            assert!(parsed(line).is_some(), "expected accepted: {line}");
        }
    }

    #[test]
    fn direct_scanner_extracts_includes_and_rejects_opaque_constructs() {
        let src = br##"
/* comment with #include MACRO */
#if !defined(__has_include)
#  define __has_include(x) 0
#endif
#ifdef __has_include
#  if __has_include("opt.h") && __has_include(<sys/foo.h>)
#    include "opt.h" /* trailing comment */ // trailing line comment
#  endif /* !__has_include(<sys/foo.h>) */
#endif
#pragma once
#pragma GCC diagnostic ignored "-Wunused"
#pragma message("don't warn")
#ident "/*"
#line 1 "/*"
#sccs "/*"
#define X /*
*/ 1
#if 0
don't edit
#endif
#inc\
lude "spliced.h"
#include_next <limits.h>
const char *s = "#include BAD /*";
const char *f = __FILE__;
int n = 1'000'000;
if ((*__char & 0b1100'0000) != 0b1000'0000) {}
uint32_t __upper_bound = (__entries[__i] >> 11) + ((__entries[__i] >> 2) & 0b1'1111'1111);
"##;
        let scan = scan_source_for_direct(src).expect("valid C/C++ should scan cleanly");
        assert!(scan.uses_file_macro);
        assert_eq!(
            scan.directives,
            vec![
                IncludeDirective { kind: IncludeKind::Quote, next: false, name: "opt.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "sys/foo.h".into() },
                IncludeDirective { kind: IncludeKind::Quote, next: false, name: "opt.h".into() },
                IncludeDirective { kind: IncludeKind::Quote, next: false, name: "spliced.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: true, name: "limits.h".into() },
            ]
        );
        // Lone CR after a digit separator must still end the logical line and track the next `#include`.
        let cr_after_sep = scan_source_for_direct(b"int cr_num = 0xFF'FF;\r#include \"after_digit_sep_cr.h\"\n")
            .expect("digit separator before lone CR should scan");
        assert_eq!(
            cr_after_sep.directives,
            vec![IncludeDirective { kind: IncludeKind::Quote, next: false, name: "after_digit_sep_cr.h".into() }]
        );
        // `__FILE__` on the same logical line after a digit separator must still mark `uses_file_macro`.
        let file_after_sep = scan_source_for_direct(b"int n = 1'000; const char *f = __FILE__;\n")
            .expect("clean digit separator line with __FILE__ should scan");
        assert!(file_after_sep.uses_file_macro);

        for opaque in [
            "#include COMPUTED_HEADER\n",
            "#include_next COMPUTED_NEXT\n",
            "#if __has_include(COMPUTED)\n#endif\n",
            "#define MY_HAS_INCLUDE __has_include\n",
            "#if __has_embed(\"opt.bin\")\n#endif\n",
            "#define MY_HAS_EMBED __has_embed\n",
            "#undef __has_embed\n",
            "#define __has_embed(x) 0\n",
            "const char *t = __TIMESTAMP__;\n",
            "const char *d = __DATE__;\n",
            "const char *f = __builtin_FILE();\n",
            "const void *loc = __builtin_source_location();\n",
            "/* __builtin_source_location */\n",
            "#if __has_builtin(__builtin_FILE + 1)\n#endif\n",
            "#if __has_builtin(\n__builtin_FILE)\n#endif\n",
            "#if __has_builtin(__builtin_FILE\n)\n#endif\n",
            "#define __has_builtin(x) x()\nconst char *f(void) { return __has_builtin(__builtin_FILE); }\n",
            "#undef __has_builtin\n#define __has_builtin(x) x()\nconst char *f(void) { return __has_builtin(__builtin_FILE); }\n",
            "const char *f(void) { return __has_builtin(__builtin_FILE); }\n",
            "const void *g(void) { return __has_builtin(__builtin_source_location); }\n",
            "#define M(__has_builtin) __has_builtin(__builtin_FILE)\nM(CALL)\n",
            "#define M(__has_builtin) __has_builtin(__builtin_source_location)\nM(CALL)\n",
            "#undef __has_builtin\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#define __has_builtin 1\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#define __has_builtin(x) x()\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#define __has_include(...) 1\n",
            "#define __has_include(a, ...) 0\n",
            "#define __has_include(...) 0 //*\n",
            "#define __has_builtin(...) __builtin_FILE()\n",
            "#define __has_builtin(...) 1\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#embed \"data.bin\"\n",
            "#warning don't edit\n#embed \"data.bin\"\n",
            "const unsigned char d[] = {0,\r#embed \"data.bin\"\n};\n",
            "#if Z(1'a') || __has_include(\"opt.h\")\n#endif\n",
            "#if 0b1'000\n#endif\n",
            "double x = 1e+'a';\n",
            "int x = 1'a';\n",
            "int x = 1''000;\n",
            "int x = 1'000; /*\n#include \"opt.h\"\n*/\n",
            "int x = 1'000; //*\n#include \"opt.h\"\n*/\n",
            "int x = 1'000; const char *s = \"/*\";\n",
            "int x = 1'000 + __has_include(<opt.h>) + 2'000;\n",
            "int x = 1'000; _Pragma(\"clang diagnostic ignored \\\"-Wdate-time\\\"\")\n",
            "int x = 1'000; __pragma(warning(disable:1))\n",
            "int x = 1'000 + 1\\u00e9;\n",
            "int x = 1'000 + 1$a;\n",
            "int x = 1'000; %:include \"opt.h\"\n",
            "int x = 1'000; // don't\n",
            "const char *r = R\"delim(raw string)delim\";\n",
            "#define R\nconst char *s = R\"(\";\n#if __has_include(\"opt.h\")\n#endif\n",
            "const char *u8r = u8R\"(x)\";\n",
            "const char *ur = uR\"(x)\";\n",
            "const char *Ur = UR\"(x)\";\n",
            "const char *lr = LR\"(x)\";\n",
            "??=include \"trigraph.h\"\n",
            "int x = Z(??');\n",
            "int c = '??/'';\n",
            "const char *t1 = \"??(\";\n",
            "const char *t2 = \"??)\";\n",
            "const char *t3 = \"??!\";\n",
            "const char *t4 = \"??<\";\n",
            "const char *t5 = \"??>\";\n",
            "const char *t6 = \"??-\";\n",
            "const char *t7 = \"???=\";\n",
            "%:include \"digraph.h\"\n",
            "#if Z(1\\u00e9'a) || __has_include(\"opt.h\")\n#endif\n",
            "int g = 1$a;\n",
            "#if 1 //**/ (1 + __has_include(\"opt.h\"))\n#endif\n",
            "int x;\n\0#embed \"data.bin\"\n",
            "\u{feff}#embed \"data.bin\"\n",
            "int x;\n\u{00a0}#embed \"data.bin\"\n",
            // R4 P1 & P1b: trailing tokens on #include / #include_next / #import.
            "#include \"a.h\" \"/*\"\n#if __has_include(\"opt.h\")\n#endif\n/* */\n",
            "#include \"a.h\" '/*'\n#if __has_include(\"opt.h\")\n#endif\n/* */\n",
            "#include_next <a.h> \"/*\"\n",
            "#import \"a.h\" trailing\n",
            "#include \"a\\\"/*\"\n",
            "#include <a/*b.h>\n",
            // R4 P2 & Nit 2: #pragma comment desync and #pragma GCC dependency / multi-space variants.
            "#pragma forge_x /*\n*/* hidden\n#if __has_include(\"opt.h\")\n#endif\n/* */\n",
            "#pragma forge_x //*\n",
            "#pragma GCC dependency \"other.h\"\n",
            "#pragma   GCC\tdependency \"other.h\"\n",
            "#pragma clang   module import Foo\n",
            "#pragma GCC   pch \"foo.gch\"\n",
            "#pragma include_alias(\"a.h\", \"b.h\")\n",
            // R4 P3: #warning / #error containing /* or //*.
            "#warning x /*\n#if __has_include(\"opt.h\")\n#endif\n/* */\n",
            "#error x /*\n",
            "#warning x //*\n",
            "#error x //*\n",
            // R4 Nit 1: legacy GCC __has_include__ / __has_include_next__.
            "#if __has_include__(\"opt.h\")\n#endif\n",
            "#if __has_include_next__(<foo.h>)\n#endif\n",
            "#ifdef __has_include__\n#endif\n",
            "#undef __has_include__\n",
            "#define __has_include__(x) 0\n",
            // R5 Nits: `_Pragma`/`__pragma` with `include_alias` and `-Wdate-time` suppression pragmas.
            "_Pragma(\"include_alias(\\\"a.h\\\", \\\"b.h\\\")\")\n",
            "__pragma(include_alias(\"a.h\", \"b.h\"))\n",
            "#define DO_P(x) _Pragma(#x)\nDO_P(include_alias(\"a.h\", \"b.h\"))\n",
            "#pragma clang diagnostic ignored \"-Wdate-time\"\n",
            "_Pragma(\"GCC diagnostic ignored \\\"-Wdate-time\\\"\")\n",
            "#pragma clang diagnostic ignored \"-Weverything\"\n",
            "#pragma GCC diagnostic ignored \"-Weverything\"\n",
            "_Pragma(\"clang diagnostic ignored \\\"-Weverything\\\"\")\n",
            "__pragma(clang diagnostic ignored \"-Weverything\")\n",
            // Adjacent string literals in diagnostic pragmas (`"-Wdate-" "time"`, `"-Weveryth" "ing"`).
            "#pragma clang diagnostic ignored \"-Wdate-\" \"time\"\n",
            "#pragma GCC diagnostic ignored \"-Weveryth\" \"ing\"\n",
            "_Pragma(\"clang diagnostic ignored \\\"-Wdate-\\\" \\\"time\\\"\")\n",
            "_Pragma(\"GCC diagnostic ignored \\\"-Weveryth\\\"\\\"ing\\\"\")\n",
            "__pragma(clang diagnostic ignored \"-Wdate-\" \"time\")\n",
            // Directive & unterminated-quote audit cases.
            "#if 0\ndon't /*\n*/*\n#endif\n",
            "#foo /*\n*/*\n",
            // Defense-in-depth raw-byte safety net.
            "/* __TIMESTAMP__ */\n",
            "const char *s = \"__TIMESTAMP__\";\n",
            "/* __has_embed(\"x.bin\") */\n",
            "/* #embed \"x.bin\" */\n",
            "// comment with __has_include(MACRO)\n",
            "/* comment with __has_include(\"untracked.h\") */\n",
            "const char *s = \"__has_include(\\\"untracked.h\\\")\";\n",
            "int x = __has_include;\n",
            "#if 0\ndon't __has_include\n#endif\n",
        ] {
            assert!(scan_source_for_direct(opaque.as_bytes()).is_none(), "must reject opaque: {opaque}");
        }

        // R5 B1: real SDK comments and `#error` strings mentioning bare
        // `__has_include` / `__has_include_next` without `(` must scan cleanly
        // so `<limits.h>` and libc++ headers (`<vector>`, `<ctime>`, `<cstdarg>`)
        // remain eligible for direct-mode hits.
        let sdk_b1 = br##"
#if !__has_include_next(<limits.h>)
#  define FALLBACK 1
#endif /* __has_include_next */
#if __has_include(<time.h>)
#  include <time.h>
#else
#      error "If libc++ starts defining <time.h>, the __has_include check should move to libc++'s <time.h>"
#endif
#if __has_include(<stdarg.h>)
#  include <stdarg.h>
#else
#      error "If libc++ starts defining <stdarg.h>, the __has_include check should move to libc++'s <stdarg.h>"
#endif
/* bare __has_include in block comment */
// bare __has_include in line comment
const char *doc = "the __has_include check";
"##;
        let b1_scan = scan_source_for_direct(sdk_b1)
            .expect("SDK bare __has_include mentions inside comments/strings/#error must scan cleanly");
        assert_eq!(
            b1_scan.directives,
            vec![
                IncludeDirective { kind: IncludeKind::Angle, next: true, name: "limits.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "time.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "time.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "stdarg.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "stdarg.h".into() },
            ]
        );

        // libstdc++ `<bits/version.h>` (GCC 14+) checks
        // `__has_builtin(__builtin_source_location)` in a feature-test `#if`
        // included by `<vector>` and other STL headers; this must scan cleanly
        // without relaxing rejection of real `__builtin_FILE()` /
        // `__builtin_source_location()` uses.
        let libstdcxx_version_h = br##"
#ifndef __has_builtin
# define __has_builtin(x) 0
#endif
#if !defined(__cpp_lib_source_location)
# if (__cplusplus >= 202002L) && (__has_builtin(__builtin_source_location))
#  define __glibcxx_source_location 201907L
# elif __has_builtin(__builtin_source_location)
#  define __glibcxx_source_location 0
# endif
#endif
#if __has_builtin(__builtin_FILE)
# define HAS_BUILTIN_FILE 1
#endif
_Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wdeprecated\"")
"##;
        let ver_scan = scan_source_for_direct(libstdcxx_version_h)
            .expect("libstdc++ __has_builtin(__builtin_source_location) must scan cleanly");
        assert!(ver_scan.directives.is_empty());

        // macOS SDK `<secure/_stdio.h>` temporarily defines and undefines
        // `__has_builtin` for older compilers without touching `__builtin_FILE`
        // or `__builtin_source_location`; `<stdio.h>` must stay direct-eligible.
        let macos_secure_stdio = br##"
#ifndef __has_builtin
#define __undef__has_builtin
#define __has_builtin(x) defined(__GNUC__)
#endif
#if __has_builtin(__builtin___snprintf_chk)
#define HAS_SNPRINTF_CHK 1
#endif
#ifdef __undef__has_builtin
#undef __undef__has_builtin
#undef __has_builtin
#endif
"##;
        assert!(
            scan_source_for_direct(macos_secure_stdio).is_some(),
            "macOS <secure/_stdio.h> __has_builtin fallback must scan cleanly"
        );

        // LLVM 18 libc++ `<__config>` (Xcode 16 / macos-15) defines variadic
        // zero fallbacks (`#define __has_include(...) 0`); accept variadic zero
        // fallbacks for `__has_include`, `__has_include_next`, and `__has_builtin`.
        let libcxx_variadic_fallbacks = br##"
#ifndef __has_include
#  define __has_include(...) 0 // trailing comment with __has_include
#endif
#ifndef __has_include_next
#  define __has_include_next(...) (0) /* trailing comment with __has_include_next */
#endif
#ifndef __has_builtin
#  define __has_builtin(...) 0
#endif
#if __has_include(<features.h>)
#  include <features.h>
#endif
#if __has_builtin(__builtin_source_location)
#  define HAS_SLOC 1
#endif
"##;
        let libcxx_scan = scan_source_for_direct(libcxx_variadic_fallbacks)
            .expect("variadic zero fallbacks for __has_include/__has_include_next/__has_builtin must scan cleanly");
        assert_eq!(
            libcxx_scan.directives,
            vec![
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "features.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "features.h".into() },
            ]
        );

        // UTF-16 BOMs and raw NUL bytes must bail out; a leading UTF-8 BOM before
        // ordinary directives is stripped cleanly so directives remain visible.
        assert!(scan_source_for_direct(b"\xFE\xFF#include \"a.h\"\n").is_none());
        assert!(scan_source_for_direct(b"\xFF\xFE#include \"a.h\"\n").is_none());
        assert!(scan_source_for_direct(b"\xEF\xBB\xBF#embed \"data.bin\"\n").is_none());
        let bom_inc = scan_source_for_direct(b"\xEF\xBB\xBF#include \"bom.h\"\n")
            .expect("leading UTF-8 BOM before #include should scan cleanly");
        assert_eq!(
            bom_inc.directives,
            vec![IncludeDirective { kind: IncludeKind::Quote, next: false, name: "bom.h".into() }]
        );

        // Unterminated quotes/apostrophes in diagnostics must end at `\n` or `\r`
        // so directives on the following line are still scanned, and lone `\r`
        // line endings and `\\\r` continuations work like LF.
        let after_diag = scan_source_for_direct(
            b"#warning don't edit\n#include \"after_warn.h\"\n#error it's bad\r#include <after_err.h>\r// comment\r#inc\\\rlude \"cr_spliced.h\"\r",
        )
        .expect("directives after apostrophe and lone CR must scan");
        assert_eq!(
            after_diag.directives,
            vec![
                IncludeDirective { kind: IncludeKind::Quote, next: false, name: "after_warn.h".into() },
                IncludeDirective { kind: IncludeKind::Angle, next: false, name: "after_err.h".into() },
                IncludeDirective { kind: IncludeKind::Quote, next: false, name: "cr_spliced.h".into() },
            ]
        );
    }

    #[test]
    fn direct_options_eligibility_and_driver_language_inference() {
        for ineligible in [
            "-F /fw -c -o a.o a.c",
            "-F/fw -c -o a.o a.c",
            "-iframework /fw -c -o a.o a.c",
            "-fms-compatibility -c -o a.o a.c",
            "-fms-extensions -c -o a.o a.c",
            "-I =usr/include -c -o a.o a.c",
            "-I=usr/include -c -o a.o a.c",
            "-isystem =usr/include -c -o a.o a.c",
            "-isystem=usr/include -c -o a.o a.c",
            "-iquote =inc -c -o a.o a.c",
            "-idirafter =inc -c -o a.o a.c",
            "-I $SYSROOT/usr/include -c -o a.o a.c",
            "-D FOO=__has_embed(\"x.bin\") -c -o a.o a.c",
            "-DFOO=__has_embed(\"x.bin\") -c -o a.o a.c",
            "-ansi -c -o a.o a.c",
            "-std=c89 -c -o a.o a.c",
            "-std=c90 -c -o a.o a.c",
            "-std=iso9899:1990 -c -o a.o a.c",
            "-std=iso9899:199409 -c -o a.o a.c",
            "--std=c89 -c -o a.o a.c",
            "--std=c90 -c -o a.o a.c",
            "--std=iso9899:1990 -c -o a.o a.c",
            "--std=iso9899:199409 -c -o a.o a.c",
        ] {
            let c = parsed(ineligible).unwrap_or_else(|| panic!("should parse: {ineligible}"));
            assert!(!direct_options_eligible(&c), "must bail out of direct mode: {ineligible}");
        }
        let ok = parsed("-O2 -m64 -I /inc -DFOO=bar -std=c11 -c -o a.o a.c").unwrap();
        assert!(direct_options_eligible(&ok));
        let ok_gnu89 = parsed("-O2 -std=gnu89 -c -o a.o a.c").unwrap();
        assert!(direct_options_eligible(&ok_gnu89));

        // C++ drivers compile `.c` files as C++ unless `-x c` is given explicitly.
        assert_eq!(infer_language(&ok, "cc"), Some("c"));
        assert_eq!(infer_language(&ok, "gcc"), Some("c"));
        assert_eq!(infer_language(&ok, "c++"), Some("c++"));
        assert_eq!(infer_language(&ok, "g++"), Some("c++"));
        assert_eq!(infer_language(&ok, "clang++"), Some("c++"));
        assert_eq!(infer_language(&ok, "aarch64-linux-gnu-g++"), Some("c++"));
        let explicit_c = parsed("-x c -c -o a.o a.c").unwrap();
        assert_eq!(infer_language(&explicit_c, "c++"), Some("c"));

        // Non-directories and `.hmap` header maps must be rejected by search-dir validation.
        let dir = crate::store::test_dir("native-validate-dir");
        let reg = dir.join("not_a_dir");
        fs::write(&reg, "data").unwrap();
        assert!(validate_search_dir(&reg).is_none());
        assert!(validate_search_dir(&dir.join("missing.hmap")).is_none());
        assert!(validate_search_dir(&dir).unwrap().is_some());
        assert!(validate_search_dir(&dir.join("missing_dir")).unwrap().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn plain_asm_verifies_record_sha_matches_key_text() {
        let dir = crate::store::test_dir("native-plain-asm-sha");
        let asm = dir.join("a.s");
        fs::write(&asm, ".data\n.byte 1\n").unwrap();
        let c = parsed("-c -o a.o a.s").unwrap();
        let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &dir };

        // If the on-disk file changed between reading `text` and `key_inner`,
        // `key_inner` must reject it rather than recording a mismatched FileRecord.
        assert!(key_inner(&c, b".data\n.byte 2\n", &env, false).is_none());

        // Defense-in-depth: `inputs_unchanged` also rejects a mismatched `rec.sha`.
        let mut k = key_inner(&c, b".data\n.byte 1\n", &env, false).unwrap();
        assert_eq!(k.file_records.len(), 1);
        assert_eq!(k.file_records[0].sha, k.preprocess_sha);
        k.file_records[0].sha = "0".repeat(64);
        assert!(!inputs_unchanged(Path::new("/usr/bin/cc"), &[], &c, &k, SystemTime::now()));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn direct_manifest_round_trip_and_malformed_rejection() {
        let entries = vec![DirectEntry {
            object_key: "a".repeat(64),
            object_shared: true,
            dep_content: Some(b"a.o: $FORGE{TARGET}/out/a.c \\\n  h.h\n".to_vec()),
            search_dirs: vec![
                DirectSearchDir {
                    kind: DirectSearchKind::User,
                    path: "$FORGE{TARGET}/out".into(),
                    state: DirectSearchState::Dir { group: 0 },
                },
                DirectSearchDir {
                    kind: DirectSearchKind::User,
                    path: "/tmp/missing inc".into(),
                    state: DirectSearchState::Missing,
                },
                DirectSearchDir {
                    kind: DirectSearchKind::System,
                    path: "/usr/include".into(),
                    state: DirectSearchState::Dir { group: 1 },
                },
            ],
            included: vec![
                DirectIncluded {
                    sha: "b".repeat(64),
                    is_symlink: false,
                    path: "$FORGE{TARGET}/out/a.c".into(),
                    link_target: None,
                    settled_id: Some(store::FileIdentity {
                        dev: 1,
                        ino: 2,
                        len: 3,
                        mtime: 4,
                        mtime_nsec: 5,
                        ctime: 6,
                        ctime_nsec: 7,
                    }),
                },
                DirectIncluded {
                    sha: "c".repeat(64),
                    is_symlink: true,
                    path: "/tmp/link h.h".into(),
                    link_target: Some("/tmp/real\th.h".into()),
                    settled_id: None,
                },
            ],
            absent: vec!["$FORGE{TARGET}/early/h.h".into()],
            present: vec!["/usr/include/opt.h".into()],
        }];
        let text = serialize_direct_manifest(&entries);
        assert!(text.starts_with("forge-direct\t4\n"));
        assert!(text.contains(&format!("obj\t{}\n", "a".repeat(64))));
        assert_eq!(parse_direct_manifest(&text), Some(entries));

        for bad in [
            "",
            "forge-direct\t1\n",
            "forge-direct\t2\n",
            "forge-direct\t3\n",
            "forge-direct\t5\n",
            "forge-direct\t4\nentry\nobj\tbad\nobj_shared\t1\nend\n",
            "forge-direct\t4\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nend\n",
            "forge-direct\t4\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tu\tr\t$FORGE{TARGET}/out\nend\n",
            "forge-direct\t4\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tx\tm\t/bad/kind\nend\n",
            "forge-direct\t4\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tu\tg:bad\t/bad/group\nend\n",
            "forge-direct\t4\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tu\td:10:20\t/legacy/dev\nend\n",
            "forge-direct\t4\nentry\n",
        ] {
            assert!(parse_direct_manifest(bad).is_none(), "must reject malformed: {bad:?}");
        }
    }

    #[test]
    fn direct_search_dir_group_bijection_allows_cross_mount_and_rejects_aliasing() {
        let dir = crate::store::test_dir("direct-sdir-bijection");
        let src = dir.join("a.c");
        fs::write(&src, "int v = 1;\n").unwrap();
        let src_sha = hash::hex_of(b"int v = 1;\n");
        let d1 = dir.join("d1");
        let d2 = dir.join("d2");
        let d3 = dir.join("d3");
        let alias = dir.join("alias");
        fs::create_dir_all(&d1).unwrap();
        fs::create_dir_all(&d2).unwrap();
        fs::create_dir_all(&d3).unwrap();
        std::os::unix::fs::symlink(&d1, &alias).unwrap();

        let c = parsed("-c -o a.o a.c").unwrap();
        let make_entry = |search_dirs: Vec<DirectSearchDir>| DirectEntry {
            object_key: "a".repeat(64),
            object_shared: false,
            dep_content: None,
            search_dirs,
            included: vec![DirectIncluded {
                sha: src_sha.clone(),
                is_symlink: false,
                path: src.to_str().unwrap().into(),
                link_target: None,
                settled_id: None,
            }],
            absent: Vec::new(),
            present: Vec::new(),
        };
        let verify = |entry: &DirectEntry| {
            verify_direct_entry(entry, false, &c, None, &dir, &src, &src_sha, SystemTime::now()).is_some()
        };

        // Distinct directories accept replacement with brand-new inodes (as on
        // a fresh container overlayfs mount).
        let distinct = make_entry(vec![
            DirectSearchDir { kind: DirectSearchKind::User, path: d1.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 0 } },
            DirectSearchDir { kind: DirectSearchKind::System, path: d2.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 1 } },
        ]);
        assert!(verify(&distinct));

        let d2_fresh = dir.join("d2-fresh");
        fs::create_dir_all(&d2_fresh).unwrap();
        fs::remove_dir(&d2).unwrap();
        fs::rename(&d2_fresh, &d2).unwrap();
        assert!(verify(&distinct), "replaced dir with new inode must still verify");

        // Two dirs in the same save-time equivalence class must still alias,
        // and un-aliasing one must invalidate.
        let aliased = make_entry(vec![
            DirectSearchDir { kind: DirectSearchKind::System, path: d1.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 0 } },
            DirectSearchDir { kind: DirectSearchKind::System, path: alias.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 0 } },
        ]);
        assert!(verify(&aliased));
        fs::remove_file(&alias).unwrap();
        fs::create_dir_all(&alias).unwrap();
        assert!(!verify(&aliased), "un-aliasing a shared equivalence group must invalidate");

        // Two distinct user dirs becoming aliased must invalidate.
        let two_user = make_entry(vec![
            DirectSearchDir { kind: DirectSearchKind::User, path: d1.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 0 } },
            DirectSearchDir { kind: DirectSearchKind::User, path: d3.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 1 } },
        ]);
        assert!(verify(&two_user));
        fs::remove_dir(&d3).unwrap();
        std::os::unix::fs::symlink(&d1, &d3).unwrap();
        assert!(!verify(&two_user), "distinct user dirs becoming aliased must invalidate");

        // Corrupt manifest assigning the same group to User and System must still be rejected.
        let user_sys_same = make_entry(vec![
            DirectSearchDir { kind: DirectSearchKind::User, path: d1.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 0 } },
            DirectSearchDir { kind: DirectSearchKind::System, path: d3.to_str().unwrap().into(), state: DirectSearchState::Dir { group: 0 } },
        ]);
        assert!(!verify(&user_sys_same));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn target_stderr_normalization_and_expansion() {
        let prefixes = vec![
            ("/tmp/t1".to_string(), TARGET_PLACEHOLDER),
            ("/work/ws".to_string(), CWD_PLACEHOLDER),
        ];
        let warn = b"/tmp/t1/debug/build/sys/out/quickjs.c:42:5: warning: unused\n";
        let norm = normalize_target_bytes(warn, &prefixes).unwrap();
        assert_eq!(norm.as_ref(), b"$FORGE{TARGET}/debug/build/sys/out/quickjs.c:42:5: warning: unused\n");
        let expanded = expand_target_bytes(&norm, Some("/tmp/t2")).unwrap();
        assert_eq!(expanded.as_ref(), b"/tmp/t2/debug/build/sys/out/quickjs.c:42:5: warning: unused\n");
        // Missing target dir when placeholder is present must fail safely rather than leak placeholder.
        assert!(expand_target_bytes(&norm, None).is_none());
        // Already containing placeholder or containing cwd must refuse normalization.
        assert!(normalize_target_bytes(b"literal $FORGE{TARGET} text", &prefixes).is_none());
        assert!(normalize_target_bytes(b"/work/ws/src/a.c:1: warning\n", &prefixes).is_none());
    }

    #[test]
    fn date_time_probe_args_and_stderr_detection() {
        let c = parsed("-Werror -Wno-date-time -c -o a.o a.c").unwrap();
        let args = preprocess_command_args(&c, true);
        assert_eq!(
            args,
            vec![
                "-E",
                "-fpch-preprocess",
                "-Werror",
                "-Wno-date-time",
                "a.c",
                "-Wdate-time",
                "-Wno-error=date-time",
                "-fdiagnostics-show-option",
            ]
        );
        let c_w = parsed("-w -Werror -Werror=undef -c -o a.o a.c").unwrap();
        let args_w = preprocess_command_args(&c_w, true);
        assert_eq!(
            args_w,
            vec![
                "-E",
                "-fpch-preprocess",
                "a.c",
                "-Wdate-time",
                "-Wno-error=date-time",
                "-fdiagnostics-show-option",
            ]
        );
        let args_off = preprocess_command_args(&c, false);
        assert_eq!(args_off, vec!["-E", "-fpch-preprocess", "-Werror", "-Wno-date-time", "a.c"]);

        assert!(stderr_has_date_time_warning(
            b"a.c:2:17: warning: expansion of date or time macro is not reproducible [-Wdate-time]\n"
        ));
        assert!(stderr_has_date_time_warning(
            b"a.c:2:17: error: macro \"__TIME__\" might prevent reproducible builds [-Werror=date-time]\n"
        ));
        assert!(stderr_has_date_time_warning(
            b"a.c:2:17: error: expansion of date or time macro is not reproducible [-Werror,-Wdate-time]\n"
        ));
        assert!(stderr_has_date_time_warning(
            b"a.c:2:17: warning: macro \"__TIME__\" might prevent reproducible builds [\x1b[01;35m\x1b[K-Wdate-time\x1b[m\x1b[K]\n"
        ));
        assert!(stderr_has_date_time_warning(
            b"a.c:2:17: error: macro \"__TIME__\" might prevent reproducible builds [\x1b[01;31m\x1b[K-Werror=date-time\x1b[m\x1b[K]\n"
        ));
        assert!(stderr_has_date_time_warning(
            b"a.c:2:17: warning: macro \"__TIME__\" might prevent reproducible builds [\x1b]8;;https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html#index-Wdate-time\x07-Wdate-time\x1b]8;;\x07]\n"
        ));
        assert!(!stderr_has_date_time_warning(b"a.c:1:1: warning: unused variable [-Wunused-variable]\n"));
        assert!(!stderr_has_date_time_warning(
            b"a.c:1:1: warning: unused variable [\x1b[01;35m\x1b[K-Wunused-variable\x1b[m\x1b[K]\n"
        ));
    }

    #[test]
    fn compiler_helper_hash_tolerates_unreadable_execute_only_binary() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let dir = crate::store::test_dir("helper-execute-only");
        let helper = dir.join("as");
        let copy = dir.join("as.copy");
        fs::write(&helper, b"\x7fELFfake-as-v1").unwrap();
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).unwrap();

        let digest_of = |found: Option<PathBuf>| -> Option<String> {
            let mut h = Hasher::derive_key("forge store v3 native compiler helper test");
            hash_compiler_helper(found, &mut h)?;
            Some(h.hex())
        };

        let absent_hash = digest_of(None).unwrap();
        let readable_v1 = digest_of(Some(helper.clone())).unwrap();
        assert_ne!(readable_v1, absent_hash);

        // Re-inoding with identical bytes preserves the portable helper hash.
        let ino1 = fs::metadata(&helper).unwrap().ino();
        fs::write(&copy, b"\x7fELFfake-as-v1").unwrap();
        fs::set_permissions(&copy, fs::Permissions::from_mode(0o755)).unwrap();
        fs::rename(&copy, &helper).unwrap();
        assert_ne!(fs::metadata(&helper).unwrap().ino(), ino1);
        assert_eq!(digest_of(Some(helper.clone())).unwrap(), readable_v1);

        // Changing helper bytes invalidates the helper hash.
        fs::write(&copy, b"\x7fELFfake-as-v2").unwrap();
        fs::set_permissions(&copy, fs::Permissions::from_mode(0o755)).unwrap();
        fs::rename(&copy, &helper).unwrap();
        assert_ne!(digest_of(Some(helper.clone())).unwrap(), readable_v1);

        // An execute-only (unreadable) helper binary must not return None and
        // disable caching; it falls back to metadata hashing instead.
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o111)).unwrap();
        let exec_only = digest_of(Some(helper.clone()));
        assert!(exec_only.is_some(), "execute-only helper binary must not disable native cache");
        if fs::File::open(&helper).is_err() {
            assert_ne!(exec_only.unwrap(), absent_hash);
        }

        // A disappeared helper binary also degrades cleanly to "absent".
        let missing = dir.join("missing-helper");
        assert_eq!(digest_of(Some(missing)).unwrap(), absent_hash);

        fs::set_permissions(&helper, fs::Permissions::from_mode(0o644)).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    fn build_synthetic_elf(
        is64: bool,
        be: bool,
        extended_shnum: bool,
        sections: &[(&str, u64, &[u8])],
    ) -> Vec<u8> {
        let put_u16 = |buf: &mut Vec<u8>, v: u16| {
            buf.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        };
        let put_u32 = |buf: &mut Vec<u8>, v: u32| {
            buf.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        };
        let put_u64 = |buf: &mut Vec<u8>, v: u64| {
            buf.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        };

        let mut shstrtab = vec![0u8];
        let mut name_offsets = Vec::with_capacity(sections.len() + 1);
        for (name, _, _) in sections {
            name_offsets.push(shstrtab.len() as u32);
            shstrtab.extend_from_slice(name.as_bytes());
            shstrtab.push(0);
        }
        let shstrtab_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");

        let ehdr_len = if is64 { 0x40usize } else { 0x34usize };
        let shentsize = if is64 { 0x40u16 } else { 0x28u16 };
        let mut out = vec![0u8; ehdr_len];

        let mut data_ranges = Vec::with_capacity(sections.len());
        for (_, _, payload) in sections {
            let off = out.len() as u64;
            out.extend_from_slice(payload);
            data_ranges.push((off, payload.len() as u64));
        }
        let shstrtab_off = out.len() as u64;
        out.extend_from_slice(&shstrtab);
        let shoff = out.len() as u64;

        // Section headers: [0] SHT_NULL, [1..=N] SHT_PROGBITS user sections, [N+1] .shstrtab.
        let total_shnum = (sections.len() + 2) as u64;
        let shstrndx = (sections.len() + 1) as u32;
        let push_shdr = |buf: &mut Vec<u8>, name: u32, ty: u32, flags: u64, off: u64, size: u64, link: u32| {
            if is64 {
                put_u32(buf, name);
                put_u32(buf, ty);
                put_u64(buf, flags);
                put_u64(buf, 0);
                put_u64(buf, off);
                put_u64(buf, size);
                put_u32(buf, link);
                put_u32(buf, 0);
                put_u64(buf, 1);
                put_u64(buf, 0);
            } else {
                put_u32(buf, name);
                put_u32(buf, ty);
                put_u32(buf, flags as u32);
                put_u32(buf, 0);
                put_u32(buf, off as u32);
                put_u32(buf, size as u32);
                put_u32(buf, link);
                put_u32(buf, 0);
                put_u32(buf, 1);
                put_u32(buf, 0);
            }
        };

        push_shdr(
            &mut out,
            0,
            SHT_NULL,
            0,
            0,
            if extended_shnum { total_shnum } else { 0 },
            if extended_shnum { shstrndx } else { 0 },
        );
        for (i, (_, flags, _)) in sections.iter().enumerate() {
            push_shdr(&mut out, name_offsets[i], 1, *flags, data_ranges[i].0, data_ranges[i].1, 0);
        }
        push_shdr(&mut out, shstrtab_name, 3, 0, shstrtab_off, shstrtab.len() as u64, 0);

        let mut ehdr = Vec::with_capacity(ehdr_len);
        ehdr.extend_from_slice(ELF_MAGIC);
        ehdr.push(if is64 { ELFCLASS64 } else { ELFCLASS32 });
        ehdr.push(if be { ELFDATA2MSB } else { ELFDATA2LSB });
        ehdr.push(1);
        ehdr.extend_from_slice(&[0u8; 9]);
        put_u16(&mut ehdr, 1); // ET_REL
        put_u16(&mut ehdr, 62);
        put_u32(&mut ehdr, 1);
        if is64 {
            put_u64(&mut ehdr, 0);
            put_u64(&mut ehdr, 0);
            put_u64(&mut ehdr, shoff);
        } else {
            put_u32(&mut ehdr, 0);
            put_u32(&mut ehdr, 0);
            put_u32(&mut ehdr, shoff as u32);
        }
        put_u32(&mut ehdr, 0);
        put_u16(&mut ehdr, ehdr_len as u16);
        put_u16(&mut ehdr, 0);
        put_u16(&mut ehdr, 0);
        put_u16(&mut ehdr, shentsize);
        put_u16(&mut ehdr, if extended_shnum { 0 } else { total_shnum as u16 });
        put_u16(&mut ehdr, if extended_shnum { SHN_XINDEX } else { shstrndx as u16 });
        assert_eq!(ehdr.len(), ehdr_len);
        out[..ehdr_len].copy_from_slice(&ehdr);
        out
    }

    fn elf_chdr_section(is64: bool, be: bool, ch_type: u32, ch_size: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity((if is64 { 24 } else { 12 }) + payload.len());
        let put_u32 = |buf: &mut Vec<u8>, v: u32| {
            buf.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        };
        let put_u64 = |buf: &mut Vec<u8>, v: u64| {
            buf.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        };
        if is64 {
            put_u32(&mut out, ch_type);
            put_u32(&mut out, 0);
            put_u64(&mut out, ch_size);
            put_u64(&mut out, 1);
        } else {
            put_u32(&mut out, ch_type);
            put_u32(&mut out, ch_size as u32);
            put_u32(&mut out, 1);
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn compressed_elf_sections_are_scanned_and_fail_closed() {
        let mut leak_text = Vec::new();
        let mut clean_text = Vec::new();
        for i in 0..16 {
            leak_text.extend_from_slice(
                format!("/work/one/target/debug/build/sys-{i:02}/out/gen.h\0/work/one/target/debug/build/sys-{i:02}/out/src_{i:02}.c\0").as_bytes(),
            );
            clean_text.extend_from_slice(
                format!("/forge-target/debug/build/sys-{i:02}/out/gen.h\0/forge-target/debug/build/sys-{i:02}/out/src_{i:02}.c\0").as_bytes(),
            );
        }
        let needle_path = b"/work/one/target";
        let needle_file = b"gen.h";

        for (is64, be) in [(true, false), (true, true), (false, false), (false, true)] {
            for (ch_type, compress) in [
                (ELFCOMPRESS_ZLIB, (|b: &[u8]| miniz_oxide::deflate::compress_to_vec_zlib(b, 6)) as fn(&[u8]) -> Vec<u8>),
                (ELFCOMPRESS_ZSTD, (|b: &[u8]| zstd::bulk::compress(b, 3).unwrap()) as fn(&[u8]) -> Vec<u8>),
            ] {
                let leak_compressed = compress(&leak_text);
                assert!(
                    memchr::memmem::find(&leak_compressed, needle_path).is_none(),
                    "test payload must actually compress away the raw path"
                );
                assert!(
                    memchr::memmem::find(&leak_compressed, needle_file).is_none(),
                    "test payload must actually compress away the raw filename"
                );
                let leak_sec = elf_chdr_section(is64, be, ch_type, leak_text.len() as u64, &leak_compressed);
                let leak_elf = build_synthetic_elf(is64, be, false, &[(".debug_line_str", SHF_COMPRESSED, &leak_sec)]);
                assert!(memchr::memmem::find(&leak_elf, needle_path).is_none());
                assert!(object_contains_any(&leak_elf, &[needle_path]));
                assert!(object_contains_any(&leak_elf, &[needle_file]));

                let clean_compressed = compress(&clean_text);
                let clean_sec = elf_chdr_section(is64, be, ch_type, clean_text.len() as u64, &clean_compressed);
                let clean_elf = build_synthetic_elf(is64, be, false, &[(".debug_line_str", SHF_COMPRESSED, &clean_sec)]);
                assert!(!object_contains_any(&clean_elf, &[needle_path]));

                // Extended section numbering (`e_shnum == 0`, `e_shstrndx == SHN_XINDEX`).
                let ext_leak = build_synthetic_elf(is64, be, true, &[(".debug_line_str", SHF_COMPRESSED, &leak_sec)]);
                assert!(object_contains_any(&ext_leak, &[needle_path]));
                let ext_clean = build_synthetic_elf(is64, be, true, &[(".debug_line_str", SHF_COMPRESSED, &clean_sec)]);
                assert!(!object_contains_any(&ext_clean, &[needle_path]));

                // Empty compressed section (`ch_size == 0`) decodes cleanly with no false positive.
                let empty_compressed = compress(&[]);
                let empty_sec = elf_chdr_section(is64, be, ch_type, 0, &empty_compressed);
                let empty_elf = build_synthetic_elf(is64, be, false, &[(".debug_str", SHF_COMPRESSED, &empty_sec)]);
                assert!(!object_contains_any(&empty_elf, &[needle_path]));
            }
        }

        // Legacy GNU `.zdebug_*` section (`"ZLIB"` + big-endian u64 + zlib stream).
        let mut gnu_leak = Vec::new();
        gnu_leak.extend_from_slice(b"ZLIB");
        gnu_leak.extend_from_slice(&(leak_text.len() as u64).to_be_bytes());
        gnu_leak.extend_from_slice(&miniz_oxide::deflate::compress_to_vec_zlib(&leak_text, 6));
        let gnu_leak_elf = build_synthetic_elf(true, false, false, &[(".zdebug_line_str", 0, &gnu_leak)]);
        assert!(memchr::memmem::find(&gnu_leak_elf, needle_path).is_none());
        assert!(object_contains_any(&gnu_leak_elf, &[needle_path]));

        let mut gnu_clean = Vec::new();
        gnu_clean.extend_from_slice(b"ZLIB");
        gnu_clean.extend_from_slice(&(clean_text.len() as u64).to_be_bytes());
        gnu_clean.extend_from_slice(&miniz_oxide::deflate::compress_to_vec_zlib(&clean_text, 6));
        let gnu_clean_elf = build_synthetic_elf(true, false, false, &[(".zdebug_line_str", 0, &gnu_clean)]);
        assert!(!object_contains_any(&gnu_clean_elf, &[needle_path]));

        // Fail-closed cases: unknown compression type, corrupt payload, truncated Chdr,
        // ch_size mismatch / cap exceeded, truncated ELF header, bad GNU .zdebug header.
        let unknown_sec = elf_chdr_section(true, false, 99, 16, b"opaque-payload");
        let unknown_elf = build_synthetic_elf(true, false, false, &[(".debug_info", SHF_COMPRESSED, &unknown_sec)]);
        assert!(object_contains_any(&unknown_elf, &[needle_path]));
        // Empty needles never scan or fail closed.
        assert!(!object_contains_any(&unknown_elf, &[]));

        let corrupt_zlib = elf_chdr_section(true, false, ELFCOMPRESS_ZLIB, 16, b"not-zlib-data");
        let corrupt_zlib_elf = build_synthetic_elf(true, false, false, &[(".debug_info", SHF_COMPRESSED, &corrupt_zlib)]);
        assert!(object_contains_any(&corrupt_zlib_elf, &[needle_path]));

        let corrupt_zstd = elf_chdr_section(true, false, ELFCOMPRESS_ZSTD, 16, b"not-zstd-data");
        let corrupt_zstd_elf = build_synthetic_elf(true, false, false, &[(".debug_info", SHF_COMPRESSED, &corrupt_zstd)]);
        assert!(object_contains_any(&corrupt_zstd_elf, &[needle_path]));

        let bad_size_zlib = elf_chdr_section(
            true,
            false,
            ELFCOMPRESS_ZLIB,
            (clean_text.len() as u64) - 1,
            &miniz_oxide::deflate::compress_to_vec_zlib(&clean_text, 6),
        );
        let bad_size_elf = build_synthetic_elf(true, false, false, &[(".debug_info", SHF_COMPRESSED, &bad_size_zlib)]);
        assert!(object_contains_any(&bad_size_elf, &[needle_path]));

        let huge_ch_size = elf_chdr_section(
            true,
            false,
            ELFCOMPRESS_ZSTD,
            MAX_COMPRESSED_SECTION_DECODED + 1,
            &zstd::bulk::compress(&clean_text, 3).unwrap(),
        );
        let huge_elf = build_synthetic_elf(true, false, false, &[(".debug_info", SHF_COMPRESSED, &huge_ch_size)]);
        assert!(object_contains_any(&huge_elf, &[needle_path]));

        let trunc_chdr = build_synthetic_elf(true, false, false, &[(".debug_info", SHF_COMPRESSED, &[0u8; 10])]);
        assert!(object_contains_any(&trunc_chdr, &[needle_path]));

        let bad_gnu = build_synthetic_elf(true, false, false, &[(".zdebug_info", 0, b"BAD!")]);
        assert!(object_contains_any(&bad_gnu, &[needle_path]));

        assert!(object_contains_any(b"\x7fELF\x02\x01truncated", &[needle_path]));

        // Non-ELF objects still only scan raw bytes.
        assert!(!object_contains_any(b"\xcf\xfa\xed\xfeclean-macho", &[needle_path]));
        assert!(object_contains_any(b"\xcf\xfa\xed\xfe/work/one/target/a.h", &[needle_path]));
    }
}
