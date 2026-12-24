//! Built-in cache of C, C++ and assembly objects when ccache is absent.
//!
//! [`crate::native_cache`] puts driver aliases (`cc`, `clang++`, ...) first on Cargo's `PATH`.
//! Only single-source `<driver> -c <src> -o <obj>` with known options is cached; everything else
//! execs the real compiler directly. Keys hash the compiler, options, and preprocessed source
//! (with portable worktree-agnostic and exact keys). A sound direct mode skips `-E` on cache hits
//! by recording included file hashes/symlinks and absent shadowing paths, falling back to `-E` on
//! anything opaque. `-Wdate-time` (with `-Wno-error=date-time`) detects macro-expanded date/time
//! macros during `-E` on a best-effort basis.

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

/// Env var set by the front-end pointing to the native object store.
pub(super) const STORE: &str = "__FORGE_NATIVE_STORE";
const TARGET_VIRTUAL: &str = "/forge-target";
const TARGET_PLACEHOLDER: &str = "$FORGE{TARGET}";
const CWD_PLACEHOLDER: &str = "$FORGE{CWD}";
const BASE64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

const MAX_DIRECT_ENTRIES: usize = 8;
const MAX_DIRECT_MANIFEST_BYTES: usize = 512 * 1024;
const MAX_DIRECT_INCLUDED: usize = 2048;
const MAX_DIRECT_ABSENT: usize = 4096;
const MAX_DIRECT_PRESENT: usize = 1024;
const MAX_DIRECT_SEARCH_DIRS: usize = 512;

pub fn default_root() -> PathBuf {
    store::forge_home().join("native-cache")
}

/// Env vars that alter compiler behavior outside the cache key.
const OPAQUE_ENV: &[&str] = &[
    "CCC_OVERRIDE_OPTIONS", "CC_PRINT_OPTIONS", "CC_PRINT_HEADERS", "CC_LOG_DIAGNOSTICS", "CC_PRINT_PROC_STAT",
    "GCC_COMPARE_DEBUG", "GCC_EXEC_PREFIX", "COMPILER_PATH", "DEPENDENCIES_OUTPUT", "SUNPRO_DEPENDENCIES",
];
const KEY_ENV: &[&str] = &["LANG", "LC_ALL", "LC_MESSAGES", "LC_CTYPE", "SOURCE_DATE_EPOCH"];
const DIRECT_INCLUDE_ENV: &[&str] = &[
    "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH",
];

fn has_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    memchr::memmem::find(haystack, needle).is_some()
}

fn has_any_bytes(haystack: &[u8], needles: &[&[u8]]) -> bool {
    needles.iter().any(|n| has_bytes(haystack, n))
}

fn is_not_found_err(e: &std::io::Error) -> bool {
    matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
}

#[derive(Debug, PartialEq, Eq)]
struct DepSpec {
    user_only: bool, // `-MMD` vs `-MD`
    phony: bool,     // `-MP`
    file: PathBuf,   // `-MF <file>`
    targets: Vec<(String, String)>, // ordered `("-MT" | "-MQ", target)`
}

#[derive(Debug, PartialEq, Eq)]
struct Compile {
    source: String,
    output: PathBuf,
    debug: bool,
    plain_asm: bool,
    options: Vec<String>,
    preprocess: Vec<String>,
    dep: Option<DepSpec>,
}

/// Returns `None` for any invocation the cache leaves to the real compiler.
fn parse(args: &[OsString]) -> Option<Compile> {
    let args = args.iter().map(|a| a.to_str()).collect::<Option<Vec<_>>>()?;
    let (mut source, mut output, mut compile, mut debug, mut language) = (None, None, false, false, None);
    let (mut deps, mut dep_user_only, mut dep_phony, mut arch) = (false, false, false, false);
    let (mut dep_file, mut dep_targets, mut options) = (None, Vec::new(), Vec::new());
    // `-fpch-preprocess` makes GCC emit PCH paths in `-E` output; Clang ignores it.
    let mut preprocess = vec!["-E".to_string(), "-fpch-preprocess".to_string()];
    let mut it = args.iter().copied();
    while let Some(a) = it.next() {
        let (mut in_key, mut value) = (true, None);
        match a {
            "-c" if !compile => { compile = true; continue; }
            "-o" => {
                if output.replace(PathBuf::from(it.next()?)).is_some() { return None; }
                continue;
            }
            "-MD" | "-MMD" => { deps = true; dep_user_only = a == "-MMD"; in_key = false; }
            "-MP" => { dep_phony = true; in_key = false; }
            "-MF" | "-MT" | "-MQ" => {
                let v = it.next()?;
                if a == "-MF" { dep_file = Some(PathBuf::from(v)); } else { dep_targets.push((a.to_string(), v.to_string())); }
                in_key = false;
                value = Some(v);
            }
            "-I" | "-D" | "-U" | "-F" | "-isystem" | "-iquote" | "-idirafter" | "-iframework" | "-isysroot" | "--sysroot" | "-target" => {
                value = Some(it.next()?);
            }
            // Exclude `-imacros` (preprocessed text omits its files) and PCH siblings.
            "-include" => {
                let file = it.next()?;
                if [".pch", ".gch"].iter().any(|ext| Path::new(&format!("{file}{ext}")).exists()) {
                    return None;
                }
                value = Some(file);
            }
            "-arch" if !arch => { arch = true; value = Some(it.next()?); }
            "-x" if source.is_none() && language.is_none() => {
                let l = it.next()?;
                if !matches!(l, "c" | "c++" | "assembler-with-cpp") { return None; }
                language = Some(l);
                value = Some(l);
            }
            _ if a.starts_with('-') => {
                if !known_option(a) { return None; }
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
        for arg in std::iter::once(a).chain(value) {
            if in_key { options.push(arg.to_string()); }
            preprocess.push(arg.to_string());
        }
    }
    let (source, output) = (source?, output?);
    let plain_asm = language.is_none() && source.ends_with(".s");
    // Without explicit `-MF`/`-MT`, `-E -MD` and `-c -MD` write different files.
    if !compile
        || (deps && (dep_file.is_none() || dep_targets.is_empty() || plain_asm))
        || (!deps && (dep_file.is_some() || !dep_targets.is_empty()))
    {
        return None;
    }
    let dep = if deps {
        Some(DepSpec { user_only: dep_user_only, phony: dep_phony, file: dep_file?, targets: dep_targets })
    } else {
        None
    };
    Some(Compile { source: source.to_string(), output, debug, plain_asm, options, preprocess, dep })
}

/// Single-argument option with no hidden inputs or side outputs.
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
        || (a.starts_with("-W") && !a.contains(','))
        || (a.starts_with("-f") && !OPAQUE_F.iter().any(|p| a.starts_with(p)))
        || (a.starts_with("-m") && a != "-mllvm" && !a.ends_with("=native") && !a.starts_with("-module"))
}

fn has_prefix_map_arg(args: &[OsString]) -> bool {
    const PREFIXES: &[&str] = &["-ffile-prefix-map=", "-fdebug-prefix-map=", "-fmacro-prefix-map="];
    args.iter().filter_map(|a| a.to_str()).any(|a| PREFIXES.iter().any(|p| a.starts_with(p)))
}

fn has_coverage_or_profile_arg(args: &[OsString]) -> bool {
    args.iter().filter_map(|a| a.to_str()).any(|a| {
        a.starts_with("-fprofile") || a.starts_with("-fcoverage") || matches!(a, "--coverage" | "-ftest-coverage")
    })
}

fn resolve_deep_target(out_dir: Option<&Path>) -> Option<PathBuf> {
    let target = out_dir
        .filter(|d| d.is_absolute())
        .map(|d| crate::wrapper::find_target_dir(d).unwrap_or_else(|| d.to_owned()))?;
    (target.components().filter(|c| matches!(c, Component::Normal(_))).count() >= 2).then_some(target)
}

fn valid_target_str(path: &Path) -> Option<String> {
    let text = path.to_str()?.trim_end_matches('/');
    (!text.is_empty() && !text.contains(['"', '\\', '='])).then(|| text.to_string())
}

/// `<target_dir>` prefixes (spelled and canonical, no trailing `/`) to remap to `/forge-target`.
/// Workspace files keep real paths so debuggers, coverage, and `__FILE__` stay intact.
fn target_prefix_maps_from(out_dir: Option<&Path>) -> Vec<String> {
    let Some(target) = resolve_deep_target(out_dir) else { return Vec::new() };
    let mut found: Vec<String> = [Some(target.clone()), target.canonicalize().ok()]
        .into_iter()
        .flatten()
        .filter_map(|p| valid_target_str(&p))
        .collect();
    found.sort_by(|a, b| a.len().cmp(&b.len()).then(a.cmp(b)));
    found.dedup();
    found
}

fn prefix_map_flags(remaps: &[String]) -> Vec<String> {
    remaps.iter().map(|from| format!("-ffile-prefix-map={from}/={TARGET_VIRTUAL}/")).collect()
}

fn is_remapped(path: &str, remaps: &[String]) -> bool {
    let p = Path::new(path);
    remaps.iter().map(Path::new).any(|base| p != base && p.starts_with(base))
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

/// Replaces target-dir prefixes with `$FORGE{TARGET}`; returns `None` if the placeholder
/// already appears or a non-target local prefix (e.g. `cwd`) remains.
fn normalize_target_bytes<'a>(bytes: &'a [u8], prefixes: &[(String, &str)]) -> Option<Cow<'a, [u8]>> {
    if has_bytes(bytes, TARGET_PLACEHOLDER.as_bytes()) {
        return None;
    }
    let mut out = Cow::Borrowed(bytes);
    for (path, name) in prefixes {
        if *name == TARGET_PLACEHOLDER && has_bytes(&out, path.as_bytes()) {
            out = Cow::Owned(replace_bytes(&out, path.as_bytes(), TARGET_PLACEHOLDER.as_bytes()));
        }
    }
    if prefixes.iter().any(|(path, name)| *name != TARGET_PLACEHOLDER && has_bytes(&out, path.as_bytes())) {
        return None;
    }
    Some(out)
}

fn expand_target_bytes<'a>(bytes: &'a [u8], target_dir: Option<&str>) -> Option<Cow<'a, [u8]>> {
    if !has_bytes(bytes, TARGET_PLACEHOLDER.as_bytes()) {
        return Some(Cow::Borrowed(bytes));
    }
    Some(Cow::Owned(replace_bytes(bytes, TARGET_PLACEHOLDER.as_bytes(), target_dir?.as_bytes())))
}

/// Worktree-local absolute prefixes (longest first) and their shared-key placeholders.
fn prefixes(cwd: &Path, debug: bool, remaps: &[String]) -> Vec<(String, &'static str)> {
    let target = std::env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .map(|dir| crate::wrapper::find_target_dir(&dir).unwrap_or(dir));
    let mut found: Vec<_> = remaps.iter().map(|from| (from.clone(), TARGET_PLACEHOLDER)).collect();
    let mut add = |path: &Path, name| {
        if path.components().filter(|c| matches!(c, Component::Normal(_))).count() < 2 {
            return;
        }
        for path in [Some(path.to_owned()), path.canonicalize().ok()].into_iter().flatten() {
            if let Some(text) = path.to_str() && !text.contains(['"', '\\']) {
                found.push((text.to_string(), name));
            }
        }
    };
    if let Some(target) = &target && !(debug && target.starts_with(cwd)) {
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

/// Parses preprocessor line markers: `# 12 "path" 1 3`.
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

fn opaque_source(text: &[u8]) -> bool {
    has_any_bytes(text, &[
        b"incbin", b".include", b"#embed", b"__builtin_FILE", b"__builtin_source_location",
        b"pch_preprocess", b"#pragma clang module", b"#pragma GCC pch",
    ])
}

fn names_the_clock(text: &[u8]) -> bool {
    has_any_bytes(text, &[b"__TIME__", b"__DATE__"])
}

fn written(file: &Path) -> Option<(u64, u64, i64, i64)> {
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
    /// `None` if the file contains an opaque construct blocking direct mode.
    scan: Option<FileScan>,
}

struct Key {
    shared: String,
    exact: String,
    file_records: Vec<FileRecord>,
    preprocess_sha: String,
    /// Filenames whose paths were replaced in `shared` (checked in debug objects).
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
    let link_target = if is_symlink { Some(fs::read_link(path).ok()?.to_str()?.to_string()) } else { None };
    let mut file = fs::File::open(path).ok()?;
    let id = store::FileIdentity::from_file(&file);
    let mut data = Vec::new();
    file.read_to_end(&mut data).ok()?;
    let sha = hash::hex_of(&data);
    let scan = scan_direct.then(|| scan_source_for_direct(&data)).flatten();
    Some((FileRecord { path: path.to_path_buf(), id, sha, is_symlink, link_target, scan }, data))
}

fn hash_debug_path(keys: &mut [Hasher; 2], raw: &OsStr, prefixes: &[(String, &'static str)], remaps: &[String]) {
    let text = raw.to_string_lossy();
    if is_remapped(&text, remaps) {
        keys[0].field(shared(&text, prefixes).as_bytes());
    } else {
        keys[0].field(raw.as_encoded_bytes());
    }
    keys[1].field(raw.as_encoded_bytes());
}

fn init_key_hashers(domain: &str, c: &Compile, env: &KeyEnv<'_>, include_direct_env: bool) -> [Hasher; 2] {
    let KeyEnv { identity, driver, prefixes, remaps, cwd } = *env;
    let mut keys = [Hasher::derive_key(domain), Hasher::derive_key(domain)];
    let mut both = |bytes: &[u8]| keys.iter_mut().for_each(|h| h.field(bytes));
    both(identity.as_bytes());
    both(driver.as_bytes());
    both(&[c.debug as u8, c.plain_asm as u8]);
    if !remaps.is_empty() {
        both(b"forge-target-prefix-map-v1");
        both(TARGET_VIRTUAL.as_bytes());
    }
    for name in KEY_ENV {
        both(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
    }
    if include_direct_env {
        for name in DIRECT_INCLUDE_ENV {
            let val = std::env::var_os(name).unwrap_or_default();
            match val.to_str() {
                Some(text) => keys[0].field(shared(text, prefixes).as_bytes()),
                None => keys[0].field(val.as_encoded_bytes()),
            }
            keys[1].field(val.as_encoded_bytes());
        }
    }
    if c.debug {
        hash_debug_path(&mut keys, cwd.as_os_str(), prefixes, remaps);
        // Compilers use PWD when it matches cwd; Cargo leaves the start directory there.
        match std::env::var_os("PWD").filter(|p| Path::new(p).canonicalize().ok() == cwd.canonicalize().ok()) {
            Some(pwd) => hash_debug_path(&mut keys, &pwd, prefixes, remaps),
            None => keys.iter_mut().for_each(|h| h.field(b"")),
        }
    }
    // Diagnostics can name the working directory even when no argument does.
    keys[1].field(cwd.as_os_str().as_encoded_bytes());
    for arg in std::iter::once(&c.source).chain(&c.options) {
        keys[0].field(shared(arg, prefixes).as_bytes());
        keys[1].field(arg);
    }
    keys
}

fn key_inner(c: &Compile, text: &[u8], env: &KeyEnv<'_>, check_clock: bool) -> Option<Key> {
    if opaque_source(text) {
        return None;
    }
    let mut keys = init_key_hashers("forge store v2 native object", c, env, false);
    let mut files = BTreeSet::from([env.cwd.join(&c.source)]);
    let mut moved = BTreeSet::new();
    let mut body_shared: Option<Vec<u8>> = None;
    let mut pos = 0usize;
    for line in text.split_inclusive(|&b| b == b'\n') {
        match (!c.plain_asm).then(|| line_marker(line)).flatten() {
            Some((before, raw_path, after)) => {
                let path = unescape(raw_path)?;
                let portable = shared(&path, env.prefixes);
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
                if c.debug && portable.as_ref() != path.as_str() && !is_remapped(&path, env.remaps) {
                    moved.extend(Path::new(&path).file_name().map(OsStr::to_owned));
                }
                if !path.starts_with('<') && !path.is_empty() && !path.ends_with('/') {
                    files.insert(env.cwd.join(path));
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
    keys[0].field(body_shared.as_deref().unwrap_or(text));
    keys[1].field(text);
    let preprocess_sha = hash::hex_of(text);
    let mut file_records = Vec::new();
    let scan_direct = check_clock && !c.plain_asm;
    if c.debug || check_clock {
        // Debug info tracks columns/checksums affected by comments; hash sorted file digests.
        let mut contents = Vec::with_capacity(if c.debug { files.len() } else { 0 });
        file_records.reserve(files.len());
        for f in &files {
            let (rec, data) = read_file_record(f, scan_direct)?;
            if check_clock && names_the_clock(&data) {
                return None;
            }
            if c.debug {
                contents.push(rec.sha.clone());
            }
            file_records.push(rec);
        }
        if c.debug {
            contents.sort_unstable();
            for sha in contents {
                keys.iter_mut().for_each(|h| h.field(&sha));
            }
        }
    } else if c.plain_asm {
        for f in &files {
            let (rec, _) = read_file_record(f, false)?;
            if rec.sha != preprocess_sha {
                return None;
            }
            file_records.push(rec);
        }
    }
    let [h_shared, h_exact] = keys;
    Some(Key { shared: h_shared.hex(), exact: h_exact.hex(), file_records, preprocess_sha, moved })
}

/// Builds `-E` args, optionally appending `-Wdate-time` + `-Wno-error=date-time` to detect
/// macro-expanded date/time macros on stderr without breaking `-Werror` builds.
fn preprocess_command_args(c: &Compile, probe_date_time: bool) -> Vec<&str> {
    if !probe_date_time {
        return c.preprocess.iter().map(String::as_str).collect();
    }
    let has_w = c.options.iter().any(|o| o == "-w");
    c.preprocess
        .iter()
        .map(String::as_str)
        .filter(|&a| !(has_w && (a == "-w" || a == "-Werror" || a.starts_with("-Werror="))))
        .chain(["-Wdate-time", "-Wno-error=date-time", "-fdiagnostics-show-option"])
        .collect()
}

fn stderr_has_date_time_warning(stderr: &[u8]) -> bool {
    has_any_bytes(stderr, &[b"-Wdate-time", b"=date-time"])
}

/// Verification-only `-E` args (no `-MD`/`-MF` so dep-files are untouched).
fn verify_preprocess_args(c: &Compile) -> Vec<&str> {
    ["-E", "-fpch-preprocess"]
        .into_iter()
        .chain(c.options.iter().map(String::as_str))
        .chain([c.source.as_str()])
        .collect()
}

fn verify_preprocess_matches(compiler: &Path, remap_flags: &[String], c: &Compile, expected_sha: &str) -> bool {
    let mut cmd = Command::new(compiler);
    cmd.args(remap_flags).args(verify_preprocess_args(c)).stdin(Stdio::null()).stderr(Stdio::null());
    crate::child::output(&mut cmd).is_ok_and(|o| o.status.success() && hash::hex_of(&o.stdout) == expected_sha)
}

/// Verifies inputs did not change between preprocessing and compilation (re-hashing and
/// re-running `-E` for files not yet settled before `started`).
fn inputs_unchanged(
    compiler: &Path,
    remap_flags: &[String],
    c: &Compile,
    key: &Key,
    started: SystemTime,
) -> bool {
    if key.file_records.is_empty()
        || (c.plain_asm && (key.file_records.len() != 1 || key.file_records[0].sha != key.preprocess_sha))
    {
        return false;
    }
    let mut any_unsettled = false;
    for rec in &key.file_records {
        let (Some(before_id), Some(after_id)) = (rec.id, store::FileIdentity::from_path(&rec.path)) else {
            return false;
        };
        if after_id != before_id {
            return false;
        }
        if !before_id.settled(started) {
            any_unsettled = true;
            if fs::read(&rec.path).ok().is_none_or(|b| hash::hex_of(&b) != rec.sha) {
                return false;
            }
        }
    }
    !any_unsettled || c.plain_asm || verify_preprocess_matches(compiler, remap_flags, c, &key.preprocess_sha)
}

/// Resolves the real compiler behind `driver`, skipping Forge's wrapper directory.
fn real_compiler(driver: &OsStr) -> Option<PathBuf> {
    let own = std::env::current_exe().ok().and_then(|p| p.canonicalize().ok());
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|dir| dir.parent().and_then(Path::file_name) != Some(OsStr::new(crate::native_cache::WRAPPER_DIR)))
        .filter_map(|dir| crate::native_cache::find(&[dir], driver))
        .find(|file| own.is_none() || file.canonicalize().ok() != own)
}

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

/// Returns `None` to fall through to execing the real compiler directly.
fn cached(compiler: &Path, driver: &OsStr, args: &[OsString]) -> Option<u8> {
    let root = PathBuf::from(std::env::var_os(STORE).filter(|v| !v.is_empty())?);
    let started = SystemTime::now();
    let c = parse(args)?;
    if std::io::stderr().is_terminal() || OPAQUE_ENV.iter().any(|v| std::env::var_os(v).is_some()) {
        return None;
    }
    let cwd = std::env::current_dir().ok()?;
    let output = cwd.join(&c.output);
    if !output.parent()?.is_dir() || fs::symlink_metadata(&output).is_ok_and(|md| !md.is_file()) {
        return None;
    }
    if !c.plain_asm && c.options.iter().any(|o| names_the_clock(o.as_bytes())) {
        return None;
    }
    let info = compiler_info(compiler)?;
    let out_dir = std::env::var_os("OUT_DIR").map(PathBuf::from);
    let remaps = if info.file_prefix_map && !has_prefix_map_arg(args) && !has_coverage_or_profile_arg(args) {
        target_prefix_maps_from(out_dir.as_deref())
    } else {
        Vec::new()
    };
    let target_dir = resolve_deep_target(out_dir.as_deref()).and_then(|t| valid_target_str(&t));
    let prefixes = prefixes(&cwd, c.debug, &remaps);
    let driver_str = driver.to_str()?;
    let env = KeyEnv { identity: &info.identity, driver: driver_str, prefixes: &prefixes, remaps: &remaps, cwd: &cwd };
    let store = Store::new(&root).without_exdev_note();

    let direct_keys = (!c.plain_asm).then(|| compute_direct_keys(&c, &env)).flatten();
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
        if !out.status.success() || (info.date_time_warning && stderr_has_date_time_warning(&out.stderr)) {
            return None;
        }
        out.stdout
    };
    let key = key_inner(&c, &text, &env, !c.plain_asm)?;
    drop(text);
    for (k, is_shared) in [(key.shared.as_str(), true), (key.exact.as_str(), false)] {
        if let Some(stderr) = restore(&store, k, is_shared, &output, target_dir.as_deref()) {
            if let Some(dk) = &direct_keys && inputs_unchanged(compiler, &remap_flags, &c, &key, started) {
                let _ = save_direct(&store, compiler, &remap_flags, &c, &output, &key, dk, (k, is_shared), &env, started);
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
    let unchanged = inputs_unchanged(compiler, &remap_flags, &c, &key, started);
    let new = written(&output).is_some_and(|now| Some(now) != before);
    if out.stdout.is_empty() && unchanged && new
        && let Some(stored) = save(&store, &key, &prefixes, &output, &out.stderr, clock.elapsed().as_millis() as u64)
        && let Some(dk) = &direct_keys
    {
        let _ = save_direct(&store, compiler, &remap_flags, &c, &output, &key, dk, stored, &env, started);
    }
    Some(0)
}

fn restore(store: &Store, key: &str, expand_target: bool, output: &Path, target_dir: Option<&str>) -> Option<Vec<u8>> {
    store.manifests(key).find_map(|(path, m)| {
        let [object] = m.outputs.as_slice() else { return None };
        let raw_stderr = store.read_replay(&m.stderr).ok()?;
        let stderr = if expand_target { expand_target_bytes(&raw_stderr, target_dir)?.into_owned() } else { raw_stderr };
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

/// Scans `object` (plus ELF64 `SHF_COMPRESSED` zlib debug sections) for any worktree-local path.
fn object_has_any_path(object: &[u8], needles: &[&[u8]]) -> bool {
    if needles.is_empty() {
        return false;
    }
    if has_any_bytes(object, needles) {
        return true;
    }
    if object.len() < 64 || &object[..4] != b"\x7fELF" || object[4] != 2 || object[5] != 1 {
        return false;
    }
    let u16le = |o: usize| u16::from_le_bytes(object[o..o + 2].try_into().unwrap()) as usize;
    let u32le = |o: usize| u32::from_le_bytes(object[o..o + 4].try_into().unwrap());
    let u64le = |o: usize| u64::from_le_bytes(object[o..o + 8].try_into().unwrap()) as usize;
    let (shoff, shent, shnum) = (u64le(40), u16le(58), u16le(60));
    if shent < 64 {
        return false;
    }
    for i in 0..shnum {
        let Some(off) = shoff.checked_add(i * shent) else { break };
        if off + 64 > object.len() { break; }
        let (flags, sec_off, sec_size) = (u64le(off + 8), u64le(off + 24), u64le(off + 32));
        if (flags & 0x800) != 0 && sec_size > 24 && sec_off + sec_size <= object.len() && u32le(sec_off) == 1
            && let Ok(raw) = miniz_oxide::inflate::decompress_to_vec_zlib(&object[sec_off + 24..sec_off + sec_size])
            && has_any_bytes(&raw, needles)
        {
            return true;
        }
    }
    false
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
    let needles: Vec<&[u8]> = key.moved.iter().map(|n| n.as_encoded_bytes())
        .chain(prefixes.iter().map(|(p, _)| p.as_bytes()))
        .collect();
    let object_local = object_has_any_path(&object, &needles);
    let (stored_key, stored_stderr, is_shared) = if !object_local
        && let Some(norm_stderr) = normalize_target_bytes(stderr, prefixes)
    {
        (key.shared.as_str(), norm_stderr, true)
    } else {
        (key.exact.as_str(), Cow::Borrowed(stderr), false)
    };
    let hashed = store::HashedBytes::new(object);
    // Skip storing rather than waiting if gc holds the write lock.
    let _lock = store.write_lock().ok()??;
    let method = store.ingest_hashed_file_with_policy(output, &hashed, store::IngestPolicy::NoHardlink, None).ok()?;
    let (sha, size) = (hashed.sha().to_owned(), hashed.len() as u64);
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
    /// Settled save-time identity for regular files; skips re-hashing unchanged settled headers.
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
    /// Save-time `(dev, ino)` equivalence class (`0, 1, ...`); direct hits enforce a bijection.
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
    /// True if `object_key` is a shared manifest whose stderr needs `$FORGE{TARGET}` expansion.
    object_shared: bool,
    dep_content: Option<Vec<u8>>,
    search_dirs: Vec<DirectSearchDir>,
    included: Vec<DirectIncluded>,
    absent: Vec<String>,
    present: Vec<String>,
}

fn has_opaque_direct_token(s: &str) -> bool {
    has_any_bytes(s.as_bytes(), &[b"__TIMESTAMP__", b"__has_include", b"__has_embed"])
}

fn is_sysroot_dir_arg(dir: &str) -> bool {
    dir.starts_with('=') || dir.starts_with("$SYSROOT")
}

fn is_c89_std_flag(opt: &str) -> bool {
    opt == "-ansi"
        || opt
            .strip_prefix("-std=")
            .or_else(|| opt.strip_prefix("--std="))
            .is_some_and(|s| matches!(s, "c89" | "c90" | "iso9899:1990" | "iso9899:199409"))
}

fn direct_options_eligible(c: &Compile) -> bool {
    let mut it = c.options.iter();
    while let Some(opt) = it.next() {
        if opt == "-I-"
            || opt.starts_with("-F")
            || opt.starts_with("-iframework")
            || opt.starts_with("-fms-")
            || is_c89_std_flag(opt)
            || has_opaque_direct_token(opt)
        {
            return false;
        }
        match opt.as_str() {
            "-I" | "-isystem" | "-iquote" | "-idirafter" => {
                if it.next().is_none_or(|v| v == "-" || is_sysroot_dir_arg(v)) {
                    return false;
                }
            }
            "-D" | "-U" | "-include" | "-isysroot" | "--sysroot" | "-target" | "-arch" | "-x" => {
                if it.next().is_none_or(|v| has_opaque_direct_token(v)) {
                    return false;
                }
            }
            a if ["-I", "-isystem", "-iquote", "-idirafter"]
                .iter()
                .find_map(|p| a.strip_prefix(p))
                .is_some_and(is_sysroot_dir_arg) =>
            {
                return false;
            }
            _ => {}
        }
    }
    ["OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH"]
        .iter()
        .all(|v| std::env::var_os(v).is_none_or(|s| s.is_empty()))
}

fn compute_direct_keys(c: &Compile, env: &KeyEnv<'_>) -> Option<DirectKeys> {
    if !direct_options_eligible(c) {
        return None;
    }
    let source_bytes = fs::read(env.cwd.join(&c.source)).ok()?;
    if names_the_clock(&source_bytes) {
        return None;
    }
    let source_sha = hash::hex_of(&source_bytes);
    let mut keys = init_key_hashers("forge store v2 native direct v1", c, env, true);
    if let Some(dep) = &c.dep {
        keys.iter_mut().for_each(|h| h.field([1u8, dep.user_only as u8, dep.phony as u8]));
        for (flag, target) in &dep.targets {
            keys[0].field(flag.as_bytes());
            keys[0].field(shared(target, env.prefixes).as_bytes());
            keys[1].field(flag.as_bytes());
            keys[1].field(target.as_bytes());
        }
    } else {
        keys.iter_mut().for_each(|h| h.field([0u8]));
    }
    keys.iter_mut().for_each(|h| h.field(source_sha.as_bytes()));
    let [h_shared, h_exact] = keys;
    Some(DirectKeys { shared: h_shared.hex(), exact: h_exact.hex(), source_sha })
}

fn normalize_direct_path(path: &Path, prefixes: &[(String, &'static str)], shared_mode: bool) -> Option<String> {
    let text = path.to_str()?;
    if !shared_mode {
        return Some(text.to_string());
    }
    (!text.contains("$FORGE{")).then(|| shared(text, prefixes).into_owned())
}

fn expand_direct_path(raw: &str, target_dir: Option<&str>, cwd: &Path, debug: bool) -> Option<PathBuf> {
    let mut out = Cow::Borrowed(raw);
    if out.contains(TARGET_PLACEHOLDER) {
        out = Cow::Owned(out.replace(TARGET_PLACEHOLDER, target_dir?));
    }
    if out.contains(CWD_PLACEHOLDER) {
        if debug {
            return None;
        }
        out = Cow::Owned(out.replace(CWD_PLACEHOLDER, cwd.to_str()?));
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
        let (mut object_key, mut object_shared, mut dep_content, mut closed) = (None, None, None, false);
        let (mut search_dirs, mut included, mut absent, mut present) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for line in lines.by_ref() {
            if line == "end" {
                closed = true;
                break;
            }
            let (tag, rest) = line.split_once('\t')?;
            match tag {
                "obj" => {
                    if !store::valid_blob_id(rest) { return None; }
                    object_key = Some(rest.to_string());
                }
                "obj_shared" => object_shared = match rest { "1" => Some(true), "0" => Some(false), _ => return None },
                "dep" => dep_content = Some(BASE64.decode(rest).ok()?),
                "sdir" => {
                    let mut p = rest.split('\t');
                    let kind = match p.next()? {
                        "u" => DirectSearchKind::User,
                        "s" => DirectSearchKind::System,
                        _ => return None,
                    };
                    let state = match p.next()? {
                        "m" => DirectSearchState::Missing,
                        raw => DirectSearchState::Dir { group: raw.strip_prefix("g:")?.parse().ok()? },
                    };
                    let path = store::unesc(p.next()?);
                    if p.next().is_some() || search_dirs.len() >= MAX_DIRECT_SEARCH_DIRS {
                        return None;
                    }
                    search_dirs.push(DirectSearchDir { kind, path, state });
                }
                "inc" => {
                    let mut p = rest.split('\t');
                    let (sha, kind, path, extra) = (p.next()?, p.next()?, p.next()?, p.next());
                    if p.next().is_some() || !store::valid_blob_id(sha) {
                        return None;
                    }
                    let (is_symlink, link_target, settled_id) = match kind {
                        "f" => (false, None, match extra { Some(raw) => Some(parse_file_id(raw)?), None => None }),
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
        if !closed || entries.len() >= MAX_DIRECT_ENTRIES {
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
    }
    Some(entries)
}

fn serialize_direct_manifest(entries: &[DirectEntry]) -> String {
    use std::fmt::Write as _;

    let mut out = String::from("forge-direct\t4\n");
    for e in entries.iter().take(MAX_DIRECT_ENTRIES) {
        let _ = writeln!(out, "entry\nobj\t{}\nobj_shared\t{}", e.object_key, u8::from(e.object_shared));
        if let Some(dep) = &e.dep_content {
            let _ = writeln!(out, "dep\t{}", BASE64.encode(dep));
        }
        for d in &e.search_dirs {
            let k = match d.kind { DirectSearchKind::User => 'u', DirectSearchKind::System => 's' };
            let path = store::esc(&d.path);
            let _ = match d.state {
                DirectSearchState::Missing => writeln!(out, "sdir\t{k}\tm\t{path}"),
                DirectSearchState::Dir { group } => writeln!(out, "sdir\t{k}\tg:{group}\t{path}"),
            };
        }
        for inc in &e.included {
            let path = store::esc(&inc.path);
            let _ = if inc.is_symlink {
                writeln!(out, "inc\t{}\tl\t{path}\t{}", inc.sha, inc.link_target.as_deref().map(store::esc).unwrap_or_default())
            } else if let Some(id) = &inc.settled_id {
                writeln!(out, "inc\t{}\tf\t{path}\t{}", inc.sha, format_file_id(id))
            } else {
                writeln!(out, "inc\t{}\tf\t{path}", inc.sha)
            };
        }
        for p in &e.absent {
            let _ = writeln!(out, "abs\t{}", store::esc(p));
        }
        for p in &e.present {
            let _ = writeln!(out, "pre\t{}", store::esc(p));
        }
        out.push_str("end\n");
    }
    out
}

fn path_is_absent(path: &Path) -> bool {
    matches!(fs::symlink_metadata(path), Err(ref e) if is_not_found_err(e))
}

fn has_precompiled_sibling(path: &Path) -> bool {
    let Some(s) = path.to_str() else { return true };
    let mut buf = String::with_capacity(s.len() + 4);
    buf.push_str(s);
    [".gch", ".pch"].iter().any(|ext| {
        buf.truncate(s.len());
        buf.push_str(ext);
        !path_is_absent(Path::new(&buf))
    })
}

fn write_dep_file(dest: &Path, bytes: &[u8]) -> Option<()> {
    let parent = dest.parent()?;
    if !parent.is_dir() || fs::symlink_metadata(dest).is_ok_and(|md| !md.is_file()) {
        return None;
    }
    let name = dest.file_name()?.to_str()?;
    let nanos = SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let tmp = parent.join(format!(".{name}.forge-dep.{}.{nanos}.tmp", std::process::id()));
    if fs::write(&tmp, bytes).and_then(|()| fs::rename(&tmp, dest)).is_err() {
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
    let resolve = |raw: &str| {
        if entry_is_shared { expand_direct_path(raw, target_dir, cwd, c.debug) } else { Some(PathBuf::from(raw)) }
    };
    let dep_bytes = match (&c.dep, &entry.dep_content) {
        (Some(_), Some(raw)) if entry_is_shared => Some(expand_target_bytes(raw, target_dir)?.into_owned()),
        (Some(_), Some(raw)) => Some(raw.clone()),
        (None, None) => None,
        _ => return None,
    };
    let (mut group_to_inode, mut inode_to_group) = (HashMap::new(), HashMap::new());
    let (mut system_inodes, mut user_inodes) = (HashSet::new(), Vec::new());
    for sdir in &entry.search_dirs {
        let actual = validate_search_dir(&resolve(&sdir.path)?)?;
        match (sdir.state, actual) {
            (DirectSearchState::Missing, None) => {}
            (DirectSearchState::Dir { group }, Some(ino)) => {
                if *group_to_inode.entry(group).or_insert(ino) != ino
                    || *inode_to_group.entry(ino).or_insert(group) != group
                {
                    return None;
                }
                match sdir.kind {
                    DirectSearchKind::System => { system_inodes.insert(ino); }
                    DirectSearchKind::User => user_inodes.push(ino),
                }
            }
            _ => return None,
        }
    }
    if user_inodes.iter().any(|ino| system_inodes.contains(ino)) {
        return None;
    }
    for p in &entry.absent {
        let resolved = resolve(p)?;
        if !path_is_absent(&resolved) || has_precompiled_sibling(&resolved) {
            return None;
        }
    }
    for p in &entry.present {
        let resolved = resolve(p)?;
        if !fs::metadata(&resolved).is_ok_and(|md| md.is_file()) || has_precompiled_sibling(&resolved) {
            return None;
        }
    }
    for inc in &entry.included {
        let resolved = resolve(&inc.path)?;
        let lmd = fs::symlink_metadata(&resolved).ok()?;
        if lmd.file_type().is_symlink() != inc.is_symlink {
            return None;
        }
        if inc.is_symlink {
            if fs::read_link(&resolved).ok()? != resolve(inc.link_target.as_deref()?)? {
                return None;
            }
        } else if !lmd.is_file() {
            return None;
        }
        if resolved == source_path {
            if source_sha != inc.sha { return None; }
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
        if hash::hex_of(&fs::read(&resolved).ok()?) != inc.sha {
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
    let all_keys = [(dk.shared.as_str(), true), (dk.exact.as_str(), false)];
    let keys = if dk.exact != dk.shared { &all_keys[..] } else { &all_keys[..1] };
    for &(direct_key, entry_is_shared) in keys {
        let Some(entries) = store
            .read_direct(direct_key, MAX_DIRECT_MANIFEST_BYTES)
            .and_then(|t| parse_direct_manifest(&t))
        else {
            continue;
        };
        for entry in &entries {
            let Some(dep_bytes) =
                verify_direct_entry(entry, entry_is_shared, c, target_dir, cwd, &source_path, &dk.source_sha, started)
            else {
                continue;
            };
            if let Some(stderr) = restore(store, &entry.object_key, entry.object_shared, output, target_dir) {
                if let (Some(dest), Some(bytes)) = (&dep_dest, &dep_bytes) && write_dep_file(dest, bytes).is_none() {
                    return None;
                }
                return Some(stderr);
            }
        }
    }
    None
}

fn is_line_break(b: u8) -> bool {
    matches!(b, b'\n' | b'\r')
}

fn is_horiz_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | 0x0b | 0x0c)
}

fn eol_from(s: &[u8], mut i: usize) -> usize {
    while i < s.len() && !is_line_break(s[i]) {
        i += 1;
    }
    i
}

fn has_comment_desync(s: &[u8]) -> bool {
    has_any_bytes(s, &[b"/*", b"//*"])
}

fn line_cont_end(bytes: &[u8], backslash: usize) -> Option<usize> {
    let mut j = backslash + 1;
    while j < bytes.len() && is_horiz_space(bytes[j]) {
        j += 1;
    }
    match bytes.get(j) {
        Some(b'\n') => Some(j + 1),
        Some(b'\r') => Some(if bytes.get(j + 1) == Some(&b'\n') { j + 2 } else { j + 1 }),
        _ => None,
    }
}

fn splice_continuations(bytes: &[u8]) -> Cow<'_, [u8]> {
    let (mut out, mut copied, mut pos): (Option<Vec<u8>>, usize, usize) = (None, 0, 0);
    while let Some(off) = memchr::memchr(b'\\', &bytes[pos..]) {
        let bs = pos + off;
        if let Some(next) = line_cont_end(bytes, bs) {
            let buf = out.get_or_insert_with(|| Vec::with_capacity(bytes.len()));
            buf.extend_from_slice(&bytes[copied..bs]);
            copied = next;
            pos = next;
        } else {
            pos = bs + 1;
        }
    }
    match out {
        Some(mut buf) => { buf.extend_from_slice(&bytes[copied..]); Cow::Owned(buf) }
        None => Cow::Borrowed(bytes),
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_block_comment(s: &[u8], i: &mut usize) -> Option<(usize, usize)> {
    let start = *i;
    let end = memchr::memmem::find(&s[start + 2..], b"*/")?;
    *i = start + 2 + end + 2;
    Some((start, *i))
}

/// Skips whitespace and comments (`/* ... */`, plus line breaks and `//` when `multiline` is true).
/// Returns `false` on an unclosed block comment or `//*` in multiline mode.
fn skip_comments(s: &[u8], i: &mut usize, multiline: bool, mut non_code: Option<&mut Vec<(usize, usize)>>) -> bool {
    loop {
        while *i < s.len() && (is_horiz_space(s[*i]) || (multiline && is_line_break(s[*i]))) {
            *i += 1;
        }
        if s.get(*i..*i + 2) == Some(b"/*") {
            let Some(range) = skip_block_comment(s, i) else { return false };
            if let Some(ranges) = non_code.as_deref_mut() {
                ranges.push(range);
            }
        } else if multiline && s.get(*i..*i + 2) == Some(b"//") {
            if s.get(*i + 2) == Some(&b'*') {
                return false;
            }
            let start = *i;
            *i = eol_from(s, *i + 2);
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
    // ISO C 6.4.7p3 UB header-name chars where compilers may disagree on tokenization.
    if raw.iter().any(|&b| b == b'\\' || b == b'\'' || (kind == IncludeKind::Angle && b == b'"'))
        || has_any_bytes(raw, &[b"/*", b"//"])
    {
        return None;
    }
    let name = std::str::from_utf8(raw).ok()?.to_string();
    *i += 1;
    Some((kind, name))
}

/// Skips `"..."` or `'...'` on one logical line: `Some(true)` if closed, `Some(false)` if
/// unterminated without `/*`/`//*`, `None` if unterminated after skipping `/*`/`//*`.
fn skip_quoted_status(s: &[u8], i: &mut usize, quote: u8) -> Option<bool> {
    *i += 1;
    let start = *i;
    while *i < s.len() {
        let b = s[*i];
        if is_line_break(b) {
            break;
        }
        if b == b'\\' {
            *i += if *i + 1 < s.len() && !is_line_break(s[*i + 1]) { 2 } else { 1 };
            continue;
        }
        *i += 1;
        if b == quote {
            return Some(true);
        }
    }
    (!has_comment_desync(&s[start..*i])).then_some(false)
}

fn has_adjacent_string_literals(bytes: &[u8]) -> bool {
    let (mut i, mut prev_str) = (0, false);
    while i < bytes.len() {
        if is_horiz_space(bytes[i]) {
            i += 1;
        } else if bytes.get(i..i + 2) == Some(b"//") {
            return bytes.get(i + 2) == Some(&b'*');
        } else if bytes.get(i..i + 2) == Some(b"/*") {
            if skip_block_comment(bytes, &mut i).is_none() { return true; }
        } else if bytes[i] == b'"' {
            if prev_str || skip_quoted_status(bytes, &mut i, b'"').is_none() { return true; }
            prev_str = true;
        } else if bytes[i] == b'\'' {
            prev_str = false;
            if skip_quoted_status(bytes, &mut i, b'\'').is_none() { return true; }
        } else {
            prev_str = false;
            if is_ident_start(bytes[i]) { let _ = read_ident(bytes, &mut i); } else { i += 1; }
        }
    }
    false
}

/// Checks `_Pragma(...)`/`__pragma(...)` tails for adjacent string literals directly or
/// after ISO C 6.10.9p1 destringization.
fn pragma_op_tail_has_adjacent_strings(tail: &[u8]) -> bool {
    if has_adjacent_string_literals(tail) {
        return true;
    }
    let mut i = 0;
    while i < tail.len() {
        if tail.get(i..i + 2) == Some(b"//") {
            return tail.get(i + 2) == Some(&b'*');
        } else if tail.get(i..i + 2) == Some(b"/*") {
            if skip_block_comment(tail, &mut i).is_none() { return true; }
        } else if tail[i] == b'"' {
            let start = i + 1;
            let Some(closed) = skip_quoted_status(tail, &mut i, b'"') else { return true };
            let raw = &tail[start..if closed { i - 1 } else { i }];
            if has_bytes(raw, b"\\\"") {
                let (mut destr, mut j) = (Vec::with_capacity(raw.len()), 0);
                while j < raw.len() {
                    if raw[j] == b'\\' && matches!(raw.get(j + 1), Some(b'"' | b'\\')) {
                        destr.push(raw[j + 1]);
                        j += 2;
                    } else {
                        destr.push(raw[j]);
                        j += 1;
                    }
                }
                if has_adjacent_string_literals(&destr) {
                    return true;
                }
            }
        } else if tail[i] == b'\'' {
            if skip_quoted_status(tail, &mut i, b'\'').is_none() { return true; }
        } else {
            i += 1;
        }
    }
    false
}

/// Returns `true` for file-reading, PCH/module, or `-Wdate-time`/`-Weverything` suppression
/// `#pragma` lines; records closed strings and `//` comments into `non_code`.
fn pragma_line_is_opaque(line: &[u8], base_offset: usize, non_code: &mut Vec<(usize, usize)>) -> bool {
    if has_any_bytes(line, &[b"pch_preprocess", b"include_alias", b"date-time", b"everything"]) {
        return true;
    }
    let (mut i, mut first, mut second) = (0, None, None);
    let (mut saw_diagnostic, mut prev_str, mut has_adj_str) = (false, false, false);
    while i < line.len() {
        if is_horiz_space(line[i]) {
            i += 1;
        } else if line.get(i..i + 2) == Some(b"//") {
            non_code.push((base_offset + i, base_offset + line.len()));
            break;
        } else if matches!(line[i], b'"' | b'\'') {
            let (start, quote) = (i, line[i]);
            has_adj_str |= quote == b'"' && prev_str;
            let Some(closed) = skip_quoted_status(line, &mut i, quote) else { return true };
            if closed {
                non_code.push((base_offset + start, base_offset + i));
            }
            prev_str = quote == b'"';
        } else {
            prev_str = false;
            if is_ident_start(line[i]) {
                let ident = read_ident(line, &mut i).unwrap_or_default();
                if first.is_none() { first = Some(ident); } else if second.is_none() { second = Some(ident); }
                saw_diagnostic |= ident == b"diagnostic";
                if matches!(ident, b"dependency" | b"pch_preprocess" | b"include_alias") {
                    return true;
                }
            } else {
                i += 1;
            }
        }
    }
    (saw_diagnostic && has_adj_str)
        || matches!(
            (first, second),
            (Some(b"clang"), Some(b"module"))
                | (Some(b"GCC"), Some(b"pch" | b"pch_preprocess" | b"dependency"))
        )
}

fn has_raw_embed_directive(s: &[u8]) -> bool {
    let mut pos = 0;
    while let Some(off) = memchr::memchr(b'#', &s[pos..]) {
        let mut j = pos + off + 1;
        if !skip_comments(s, &mut j, false, None) {
            return true;
        }
        if s[j..].starts_with(b"embed") && !s.get(j + 5).is_some_and(|&b| is_ident_cont(b)) {
            return true;
        }
        pos = pos + off + 1;
    }
    false
}

/// Raw-byte safety net on the spliced buffer for time/embed/legacy-`__has_include__` tokens.
fn has_raw_opaque_token(s: &[u8]) -> bool {
    has_any_bytes(s, &[
        b"__TIME__", b"__DATE__", b"__TIMESTAMP__", b"__has_embed",
        b"__has_include__", b"__has_include_next__", b"pch_preprocess",
    ]) || has_raw_embed_directive(s)
        || (has_bytes(s, b"include_alias") && has_any_bytes(s, &[b"_Pragma", b"__pragma", b"pragma"]))
}

/// Returns `true` if `bytes` contains any of the 9 ISO C trigraphs (`??=`, `??/`, ...).
fn has_trigraph(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 2 < bytes.len() {
        let Some(off) = memchr::memchr(b'?', &bytes[i..bytes.len() - 2]) else { break };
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

/// Matches standard zero-fallback defs `(x) 0`, `(x) (0)`, `(...) 0`, `(...) (0)`.
fn is_zero_fallback_macro_def(s: &[u8], i: usize) -> bool {
    let mut j = i;
    if s.get(j) != Some(&b'(') {
        return false;
    }
    j += 1;
    if !skip_comments(s, &mut j, false, None) {
        return false;
    }
    if s.get(j..j + 3) == Some(b"...") {
        j += 3;
    } else if read_ident(s, &mut j).is_none() {
        return false;
    }
    if !skip_comments(s, &mut j, false, None) || s.get(j) != Some(&b')') {
        return false;
    }
    j += 1;
    if !skip_comments(s, &mut j, false, None) {
        return false;
    }
    let mut rest = Vec::new();
    while j < s.len() && !is_line_break(s[j]) {
        if is_horiz_space(s[j]) {
            j += 1;
        } else if s.get(j..j + 2) == Some(b"//") {
            if s.get(j + 2) == Some(&b'*') { return false; }
            break;
        } else if s.get(j..j + 2) == Some(b"/*") {
            if skip_block_comment(s, &mut j).is_none() { return false; }
        } else if matches!(s[j], b'0' | b'(' | b')') {
            rest.push(s[j]);
            j += 1;
        } else {
            return false;
        }
    }
    rest == b"0" || rest == b"(0)"
}

/// Checks that a C++14/C23 digit separator `'` occurs on a line tail that cannot diverge
/// lexically between C17/C++11 and C23/C++14+ for any direct-mode-relevant construct.
fn digit_sep_line_tail_is_safe(s: &[u8], quote_pos: usize, line_end: usize) -> bool {
    let tail = &s[quote_pos..line_end];
    if tail.iter().any(|&b| b >= 0x80 || matches!(b, b'"' | b'\\' | b'$' | b'#'))
        || has_any_bytes(tail, &[b"/*", b"*/", b"%:", b"__has_include", b"__has_builtin", b"_Pragma", b"__pragma"])
    {
        return false;
    }
    memchr::memchr_iter(b'\'', tail).all(|off| {
        let pos = quote_pos + off;
        pos > 0 && s[pos - 1].is_ascii_hexdigit() && pos + 1 < line_end && s[pos + 1].is_ascii_hexdigit()
    })
}

/// Single-pass C/C++ scanner for `#include*`, `__has_include*`, and path/time-sensitive macros.
/// Returns `None` if anything opaque or lexically ambiguous is encountered.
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
    let (mut i, mut at_line_start, mut in_if_directive, mut redefines_has_builtin, mut uses_file_macro) =
        (0usize, true, false, false, false);
    let (mut directives, mut non_code_ranges) = (Vec::new(), Vec::new());
    let (mut accounted_has_include, mut accounted_builtin_path) = (HashSet::new(), HashSet::new());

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
        if s.get(i..i + 2) == Some(b"//") {
            if s.get(i + 2) == Some(&b'*') { return None; }
            let start = i;
            i = eol_from(s, i + 2);
            non_code_ranges.push((start, i));
            continue;
        }
        if s.get(i..i + 2) == Some(b"/*") {
            non_code_ranges.push(skip_block_comment(s, &mut i)?);
            continue;
        }
        if s.get(i..i + 2) == Some(b"%:") {
            return None;
        }
        if b == b'"' || b == b'\'' {
            at_line_start = false;
            let start = i;
            if skip_quoted_status(s, &mut i, b)? {
                non_code_ranges.push((start, i));
            }
            continue;
        }
        if b.is_ascii_digit() {
            at_line_start = false;
            i += 1;
            while i < s.len() {
                if matches!(s[i], b'\\' | b'$') {
                    return None;
                }
                if s[i] == b'\'' {
                    if in_if_directive { return None; }
                    let line_end = eol_from(s, i + 1);
                    if !digit_sep_line_tail_is_safe(s, i, line_end) { return None; }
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
        if b == b'#' && at_line_start {
            at_line_start = false;
            i += 1;
            if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges))
                || s.get(i).is_some_and(|&c| c >= 0x80 || c == b'\\')
            {
                return None;
            }
            let Some(kw) = read_ident(s, &mut i) else { continue };
            match kw {
                b"include" | b"include_next" | b"import" => {
                    if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
                    let (kind, name) = parse_header_name(s, &mut i)?;
                    directives.push(IncludeDirective { kind, next: kw == b"include_next", name });
                    while i < s.len() && !is_line_break(s[i]) {
                        if is_horiz_space(s[i]) {
                            i += 1;
                        } else if s.get(i..i + 2) == Some(b"//") {
                            if s.get(i + 2) == Some(&b'*') { return None; }
                            let start = i;
                            i = eol_from(s, i + 2);
                            non_code_ranges.push((start, i));
                            break;
                        } else if s.get(i..i + 2) == Some(b"/*") {
                            non_code_ranges.push(skip_block_comment(s, &mut i)?);
                        } else {
                            return None;
                        }
                    }
                }
                b"embed" => return None,
                b"warning" | b"error" => {
                    let line_start = i;
                    i = eol_from(s, i);
                    if has_comment_desync(&s[line_start..i]) { return None; }
                    non_code_ranges.push((line_start, i));
                }
                b"ifdef" | b"ifndef" | b"elifdef" | b"elifndef" => {
                    if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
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
                    if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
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
                        redefines_has_builtin |= name == b"__has_builtin";
                    }
                }
                b"define" => {
                    if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
                    let ident_start = i;
                    if let Some(name) = read_ident(s, &mut i) {
                        if matches!(name, b"__has_embed" | b"__has_include__" | b"__has_include_next__") {
                            return None;
                        }
                        if name == b"__has_builtin" {
                            // Allow non-fallback `#define __has_builtin` unless `__builtin_*` is tested.
                            redefines_has_builtin |= !is_zero_fallback_macro_def(s, i);
                        } else if matches!(name, b"__has_include" | b"__has_include_next") {
                            if !is_zero_fallback_macro_def(s, i) { return None; }
                            accounted_has_include.insert(ident_start);
                        }
                    }
                }
                b"pragma" => {
                    let line_start = i;
                    i = eol_from(s, i);
                    let line = &s[line_start..i];
                    if has_comment_desync(line) || pragma_line_is_opaque(line, line_start, &mut non_code_ranges) {
                        return None;
                    }
                }
                b"if" | b"elif" => in_if_directive = true,
                b"else" | b"endif" | b"line" | b"ident" | b"sccs" => {}
                _ => {
                    if has_comment_desync(&s[i..eol_from(s, i)]) { return None; }
                }
            }
            continue;
        }
        if is_ident_start(b) {
            at_line_start = false;
            let ident_start = i;
            let ident = read_ident(s, &mut i)?;
            // Bail out on C++ raw string prefixes (lexing differs between C and C++).
            if matches!(ident, b"R" | b"u8R" | b"uR" | b"UR" | b"LR") && s.get(i) == Some(&b'"') {
                return None;
            }
            match ident {
                b"__DATE__" | b"__TIME__" | b"__TIMESTAMP__" | b"__builtin_FILE" | b"__builtin_source_location"
                | b"pch_preprocess" | b"__has_embed" | b"__has_include__" | b"__has_include_next__" => return None,
                b"__FILE__" | b"__BASE_FILE__" => uses_file_macro = true,
                b"_Pragma" | b"__pragma" => {
                    let tail = &s[i..eol_from(s, i)];
                    if has_any_bytes(tail, &[b"include_alias", b"dependency", b"pch_preprocess", b"date-time", b"everything"])
                        || (has_bytes(tail, b"clang") && has_bytes(tail, b"module"))
                        || (has_bytes(tail, b"GCC") && has_bytes(tail, b"pch"))
                        || pragma_op_tail_has_adjacent_strings(tail)
                    {
                        return None;
                    }
                }
                b"__has_builtin" if in_if_directive => {
                    let (save, saved_ranges) = (i, non_code_ranges.len());
                    if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
                    if s.get(i) == Some(&b'(') {
                        i += 1;
                        if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
                        let name_start = i;
                        if let Some(name) = read_ident(s, &mut i)
                            && matches!(name, b"__builtin_FILE" | b"__builtin_source_location")
                        {
                            if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) || s.get(i) != Some(&b')') {
                                return None;
                            }
                            i += 1;
                            accounted_builtin_path.insert(name_start);
                            continue;
                        }
                    }
                    i = save;
                    non_code_ranges.truncate(saved_ranges);
                }
                b"defined" => {
                    let (save, saved_ranges) = (i, non_code_ranges.len());
                    if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
                    let paren = s.get(i) == Some(&b'(');
                    if paren {
                        i += 1;
                        if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
                    }
                    let name_start = i;
                    let Some(name) = read_ident(s, &mut i) else {
                        i = save;
                        non_code_ranges.truncate(saved_ranges);
                        continue;
                    };
                    let mut closed_ok = true;
                    if paren {
                        if !skip_comments(s, &mut i, false, Some(&mut non_code_ranges)) { return None; }
                        if s.get(i) == Some(&b')') { i += 1; } else { closed_ok = false; }
                    }
                    if closed_ok && matches!(name, b"__has_include" | b"__has_include_next") {
                        let mut peek = i;
                        if skip_comments(s, &mut peek, false, None) && s.get(peek) != Some(&b'(') {
                            accounted_has_include.insert(name_start);
                        }
                    } else if matches!(name, b"__has_include__" | b"__has_include_next__") {
                        return None;
                    }
                }
                b"__has_include" | b"__has_include_next" => {
                    let ml = !in_if_directive;
                    if !skip_comments(s, &mut i, ml, Some(&mut non_code_ranges)) || s.get(i) != Some(&b'(') {
                        return None;
                    }
                    i += 1;
                    if !skip_comments(s, &mut i, ml, Some(&mut non_code_ranges)) { return None; }
                    let (kind, name) = parse_header_name(s, &mut i)?;
                    if !skip_comments(s, &mut i, ml, Some(&mut non_code_ranges)) || s.get(i) != Some(&b')') {
                        return None;
                    }
                    i += 1;
                    accounted_has_include.insert(ident_start);
                    directives.push(IncludeDirective { kind, next: ident == b"__has_include_next", name });
                }
                _ => {}
            }
            continue;
        }
        at_line_start = false;
        i += 1;
    }

    // Raw-byte safety net: every `__has_include*` must be parsed, bare in non-code, or already tracked.
    let mut range_idx = 0usize;
    let mut in_non_code = |pos: usize| {
        while range_idx < non_code_ranges.len() && non_code_ranges[range_idx].1 <= pos {
            range_idx += 1;
        }
        non_code_ranges.get(range_idx).is_some_and(|&(start, end)| pos >= start && pos < end)
    };
    for pos in memchr::memmem::find_iter(s, b"__has_include") {
        if accounted_has_include.contains(&pos) || (pos > 0 && is_ident_cont(s[pos - 1])) {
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
        if !(skip_comments(s, &mut j, true, None) && s.get(j) == Some(&b'(')) {
            if in_non_code(pos) { continue; }
            return None;
        }
        j += 1;
        if !skip_comments(s, &mut j, true, None) { return None; }
        let (kind, name) = parse_header_name(s, &mut j)?;
        if !skip_comments(s, &mut j, true, None) || s.get(j) != Some(&b')')
            || !directives.contains(&IncludeDirective { kind, next, name })
        {
            return None;
        }
    }

    // Raw-byte safety net: every `__builtin_FILE`/`__builtin_source_location` must be in `__has_builtin(...)`.
    for needle in [&b"__builtin_FILE"[..], &b"__builtin_source_location"[..]] {
        if memchr::memmem::find_iter(s, needle).any(|pos| !accounted_builtin_path.contains(&pos)) {
            return None;
        }
    }
    if redefines_has_builtin && !accounted_builtin_path.is_empty() {
        return None;
    }
    uses_file_macro |= has_any_bytes(s, &[b"__FILE__", b"__BASE_FILE__"]);
    Some(FileScan { directives, uses_file_macro })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SearchEntry {
    Dir(PathBuf),
    Framework(PathBuf),
}

struct SystemSearchDirs {
    entries: Vec<SearchEntry>,
    missing: Vec<PathBuf>,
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
        "c" => Some(if driver.contains("++") { "c++" } else { "c" }),
        "cc" | "cpp" | "cxx" | "C" => Some("c++"),
        "S" => Some("assembler-with-cpp"),
        _ => None,
    }
}

fn system_include_dirs(compiler: &Path, identity: &str, c: &Compile, driver: &str) -> Option<SystemSearchDirs> {
    let lang = infer_language(c, driver)?;
    let mut query_flags: Vec<String> = vec!["-x".into(), lang.into()];
    let mut it = c.options.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-nostdinc" | "-nostdinc++" | "-nobuiltininc" => query_flags.push(arg.clone()),
            "-isysroot" | "--sysroot" | "-target" | "-arch" => {
                query_flags.push(arg.clone());
                query_flags.push(it.next()?.clone());
            }
            a if ["--sysroot=", "--target=", "-stdlib=", "-std=", "--std=", "-m"].iter().any(|p| a.starts_with(p)) => {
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
        h.field(identity.as_bytes());
        for f in &query_flags {
            h.field(f.as_bytes());
        }
        crate::wrapper::memo_dir(&session).join(format!("ccinc3-{}", h.hex()))
    });
    if let Some(parsed) = memo.as_ref().and_then(|f| fs::read_to_string(f).ok()).and_then(|t| parse_system_dirs_memo(&t)) {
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
    let (mut in_list, mut found_end, mut entries, mut missing) = (false, false, Vec::new(), Vec::new());
    for line in String::from_utf8_lossy(&out.stderr).lines() {
        if line.contains("#include <...> search starts here:") {
            in_list = true;
        } else if line.contains("End of search list.") {
            found_end = true;
            break;
        } else if !in_list {
            if let Some(path) = line.trim().strip_prefix("ignoring nonexistent directory \"").and_then(|r| r.strip_suffix('"'))
                && !path.is_empty()
            {
                missing.push(PathBuf::from(path));
            }
        } else {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                entries.push(match trimmed.strip_suffix(" (framework directory)") {
                    Some(fw) => SearchEntry::Framework(PathBuf::from(fw)),
                    None => SearchEntry::Dir(PathBuf::from(trimmed)),
                });
            }
        }
    }
    if !found_end {
        return None;
    }
    if let Some(file) = memo {
        use std::fmt::Write as _;
        let mut body = String::from("v3\n");
        for entry in &entries {
            let (tag, path) = match entry {
                SearchEntry::Dir(d) => ('d', d),
                SearchEntry::Framework(f) => ('f', f),
            };
            if let Some(s) = path.to_str() {
                let _ = writeln!(body, "{tag}\t{}", store::esc(s));
            }
        }
        for path in &missing {
            if let Some(s) = path.to_str() {
                let _ = writeln!(body, "m\t{}", store::esc(s));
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
    let (mut entries, mut missing) = (Vec::new(), Vec::new());
    for line in lines {
        let (tag, rest) = line.split_once('\t')?;
        let path = PathBuf::from(store::unesc(rest));
        match tag {
            "d" => entries.push(SearchEntry::Dir(path)),
            "f" => entries.push(SearchEntry::Framework(path)),
            "m" => missing.push(path),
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
    let Some(val) = std::env::var_os(name).filter(|v| !v.is_empty()) else { return Some(Vec::new()) };
    Some(val.to_str()?.split(':').map(|e| if e.is_empty() { cwd.to_path_buf() } else { cwd.join(e) }).collect())
}

/// Validates a search dir and returns its `(dev, ino)` if it exists as a directory; rejects `.hmap` and non-dirs.
fn validate_search_dir(dir: &Path) -> Option<Option<(u64, u64)>> {
    if dir.extension() == Some(OsStr::new("hmap")) {
        return None;
    }
    match fs::metadata(dir) {
        Ok(md) => md.is_dir().then_some(Some((md.dev(), md.ino()))),
        Err(ref e) if is_not_found_err(e) => Some(None),
        Err(_) => None,
    }
}

fn collect_search_dirs(compiler: &Path, c: &Compile, env: &KeyEnv<'_>) -> Option<SearchDirs> {
    let lang = infer_language(c, env.driver)?;
    let sys = system_include_dirs(compiler, env.identity, c, env.driver)?;
    let (mut iquote, mut user_i, mut isystem, mut idirafter, mut forced_includes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let push_dir = |dst: &mut Vec<PathBuf>, val: &str| -> Option<()> {
        if is_sysroot_dir_arg(val) { return None; }
        dst.push(env.cwd.join(val));
        Some(())
    };
    let mut it = c.options.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-iquote" => push_dir(&mut iquote, it.next()?)?,
            "-I" => push_dir(&mut user_i, it.next()?)?,
            "-isystem" => push_dir(&mut isystem, it.next()?)?,
            "-idirafter" => push_dir(&mut idirafter, it.next()?)?,
            "-F" | "-iframework" => return None,
            "-include" => forced_includes.push(it.next()?.clone()),
            "-D" | "-U" | "-isysroot" | "--sysroot" | "-target" | "-arch" | "-x" => { let _ = it.next()?; }
            a if a.starts_with("-F") || a.starts_with("-iframework") => return None,
            a => {
                if let Some(v) = a.strip_prefix("-iquote").filter(|v| !v.is_empty()) { push_dir(&mut iquote, v)?; }
                else if let Some(v) = a.strip_prefix("-isystem").filter(|v| !v.is_empty()) { push_dir(&mut isystem, v)?; }
                else if let Some(v) = a.strip_prefix("-idirafter").filter(|v| !v.is_empty()) { push_dir(&mut idirafter, v)?; }
                else if let Some(v) = a.strip_prefix("-I").filter(|v| !v.is_empty()) { push_dir(&mut user_i, v)?; }
            }
        }
    }
    let cpath = env_include_dirs("CPATH", env.cwd)?;
    let lang_env = env_include_dirs(if lang == "c++" { "CPLUS_INCLUDE_PATH" } else { "C_INCLUDE_PATH" }, env.cwd)?;

    let (mut system_inodes, mut recorded_dirs) = (HashSet::new(), Vec::new());
    for dir in &sys.missing {
        if validate_search_dir(dir)?.is_some() { return None; }
        recorded_dirs.push(RecordedSearchDir { kind: DirectSearchKind::System, path: dir.clone(), inode: None });
    }
    let mut record = |kind: DirectSearchKind, dir: &Path| -> Option<()> {
        let inode = validate_search_dir(dir)?;
        if let Some(ino) = inode {
            match kind {
                DirectSearchKind::System => { system_inodes.insert(ino); }
                DirectSearchKind::User if system_inodes.contains(&ino) => return None,
                DirectSearchKind::User => {}
            }
        }
        recorded_dirs.push(RecordedSearchDir { kind, path: dir.to_path_buf(), inode });
        Some(())
    };
    for entry in &sys.entries {
        let (SearchEntry::Dir(d) | SearchEntry::Framework(d)) = entry;
        record(DirectSearchKind::System, d)?;
    }
    for dir in isystem.iter().chain(&lang_env).chain(&idirafter) {
        record(DirectSearchKind::System, dir)?;
    }
    for dir in user_i.iter().chain(&cpath).chain(&iquote) {
        record(DirectSearchKind::User, dir)?;
    }

    let angle = user_i
        .into_iter()
        .chain(cpath)
        .chain(isystem)
        .chain(lang_env)
        .map(SearchEntry::Dir)
        .chain(sys.entries)
        .chain(idirafter.into_iter().map(SearchEntry::Dir))
        .collect();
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
    let (Ok(secs), Ok(nsec)) = (u64::try_from(md.ctime()), u32::try_from(md.ctime_nsec())) else {
        return SettledState::AfterStart;
    };
    if std::time::UNIX_EPOCH + std::time::Duration::new(secs, nsec) < started {
        SettledState::MarginBeforeStart
    } else {
        SettledState::AfterStart
    }
}

fn nearest_existing_parent(path: &Path) -> Option<(PathBuf, fs::Metadata, fs::Metadata)> {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        match fs::metadata(dir) {
            Ok(md) => return Some((dir.to_path_buf(), md, fs::symlink_metadata(dir).ok()?)),
            Err(ref e) if is_not_found_err(e) => cur = dir.parent(),
            Err(_) => return None,
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn save_direct(
    store: &Store,
    compiler: &Path,
    remap_flags: &[String],
    c: &Compile,
    output: &Path,
    key: &Key,
    dk: &DirectKeys,
    (object_key, object_shared): (&str, bool),
    env: &KeyEnv<'_>,
    started: SystemTime,
) -> Option<()> {
    if key.file_records.is_empty() || key.file_records.len() > MAX_DIRECT_INCLUDED {
        return None;
    }
    let source_path = env.cwd.join(&c.source);
    let source_rec = key.file_records.iter().find(|r| r.path == source_path)?;
    if source_rec.sha != dk.source_sha {
        return None;
    }
    let mut use_shared = object_shared;
    let mut included_inodes = HashMap::with_capacity(key.file_records.len());
    let mut included_paths = HashSet::with_capacity(key.file_records.len());
    for rec in &key.file_records {
        let (scan, id) = (rec.scan.as_ref()?, rec.id?);
        if rec.path != source_path && has_precompiled_sibling(&rec.path) {
            return None;
        }
        included_inodes.insert((id.dev, id.ino as u64), id);
        included_paths.insert(rec.path.clone());
        if scan.uses_file_macro && use_shared {
            let path_str = rec.path.to_str()?;
            if shared(path_str, env.prefixes).as_ref() != path_str && !is_remapped(path_str, env.remaps) {
                use_shared = false;
            }
        }
    }

    // Dirs written by this compilation (`-o`/`-MF`) have ctime >= started; allow post-walk `-E` re-check.
    let dep_path = c.dep.as_ref().map(|d| env.cwd.join(&d.file));
    let output_dir_inodes: HashSet<(u64, u64)> = [output.parent(), dep_path.as_deref().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .filter_map(|d| fs::metadata(d).ok())
        .map(|md| (md.dev(), md.ino()))
        .collect();

    let search = collect_search_dirs(compiler, c, env)?;
    let src_id = source_rec.id?;
    let mut accounted = HashSet::with_capacity(included_inodes.len());
    accounted.insert((src_id.dev, src_id.ino as u64));

    let (mut absent_raw, mut present_raw, mut unsettled_absent) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let (mut unsettled_present, mut unsettled_parents) = (HashMap::new(), HashMap::new());
    let (mut seen_angle, mut seen_quote) = (HashSet::new(), HashSet::new());

    let parent_needs_recheck = |parent_md: &fs::Metadata, parent_lmd: &fs::Metadata| -> Option<bool> {
        let (st_md, st_lmd) = (metadata_settled_state(parent_md, started), metadata_settled_state(parent_lmd, started));
        if st_md == SettledState::Settled && st_lmd == SettledState::Settled {
            return Some(false);
        }
        if (st_lmd == SettledState::AfterStart && parent_lmd.file_type().is_symlink())
            || (st_md == SettledState::AfterStart && !output_dir_inodes.contains(&(parent_md.dev(), parent_md.ino())))
        {
            return None;
        }
        Some(true)
    };

    let mut walk_candidates = |candidates: &[PathBuf], scan_all: bool| -> Option<()> {
        for cand in candidates {
            match fs::symlink_metadata(cand) {
                Err(ref e) if is_not_found_err(e) => {
                    if has_precompiled_sibling(cand) { return None; }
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
                    if !md.is_file() || has_precompiled_sibling(cand) { return None; }
                    let inode = (md.dev(), md.ino());
                    if let Some(&expected_id) = included_inodes.get(&inode) {
                        if store::FileIdentity::from_metadata(&md) != Some(expected_id) { return None; }
                        if lmd.file_type().is_symlink() && !included_paths.contains(cand) {
                            let st_lmd = metadata_settled_state(&lmd, started);
                            if st_lmd == SettledState::AfterStart { return None; }
                            let (parent_path, parent_md, parent_lmd) = nearest_existing_parent(cand)?;
                            if st_lmd == SettledState::MarginBeforeStart || parent_needs_recheck(&parent_md, &parent_lmd)? {
                                unsettled_parents.insert(parent_path, store::FileIdentity::from_metadata(&parent_md)?);
                            }
                        }
                        accounted.insert(inode);
                    } else {
                        let (st_md, st_lmd) = (metadata_settled_state(&md, started), metadata_settled_state(&lmd, started));
                        if st_md == SettledState::AfterStart || st_lmd == SettledState::AfterStart { return None; }
                        let (parent_path, parent_md, parent_lmd) = nearest_existing_parent(cand)?;
                        let parent_unsettled = parent_needs_recheck(&parent_md, &parent_lmd)?;
                        if st_md == SettledState::MarginBeforeStart || st_lmd == SettledState::MarginBeforeStart || parent_unsettled {
                            unsettled_present.insert(cand.clone(), store::FileIdentity::from_metadata(&md)?);
                            unsettled_parents.insert(parent_path, store::FileIdentity::from_metadata(&parent_md)?);
                        }
                        present_raw.insert(cand.clone());
                    }
                    if !scan_all { break; }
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
                    if let Some((fw, rest)) = name.split_once('/') && !fw.is_empty() && !rest.is_empty() {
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
            if let Some(dir) = base_dir { cands.push(dir.join(name)); }
            cands.extend(search.iquote.iter().map(|d| d.join(name)));
        }
        push_angle_candidates(&mut cands, name);
        cands
    };

    for inc in &search.forced_includes {
        let cands = build_candidates(Some(env.cwd), &IncludeKind::Quote, inc);
        walk_candidates(&cands, false)?;
    }

    // GCC implicitly pre-includes `stdc-predef.h` on Linux.
    if key.file_records.iter().any(|r| r.path.file_name() == Some(OsStr::new("stdc-predef.h"))) {
        walk_candidates(&build_candidates(None, &IncludeKind::Angle, "stdc-predef.h"), false)?;
    }

    for rec in &key.file_records {
        let scan = rec.scan.as_ref()?;
        let parent = rec.path.parent();
        for dir in &scan.directives {
            let (base, fresh) = match dir.kind {
                IncludeKind::Angle => (None, seen_angle.insert((dir.next, dir.name.clone()))),
                IncludeKind::Quote => {
                    let key = (parent.map(Path::to_path_buf).unwrap_or_default(), dir.next, dir.name.clone());
                    (parent, seen_quote.insert(key))
                }
            };
            if fresh {
                walk_candidates(&build_candidates(base, &dir.kind, &dir.name), dir.next)?;
            }
        }
    }

    // Soundness check: every included file must be accounted for by the include walk.
    if !included_inodes.keys().all(|ino| accounted.contains(ino))
        || absent_raw.len() > MAX_DIRECT_ABSENT
        || present_raw.len() > MAX_DIRECT_PRESENT
        || search.recorded_dirs.len() > MAX_DIRECT_SEARCH_DIRS
    {
        return None;
    }

    if (!unsettled_parents.is_empty() || !unsettled_present.is_empty())
        && (!verify_preprocess_matches(compiler, remap_flags, c, &key.preprocess_sha)
            || unsettled_absent.iter().any(|p| !path_is_absent(p) || has_precompiled_sibling(p))
            || unsettled_parents.iter().chain(&unsettled_present).any(|(p, id)| store::FileIdentity::from_path(p) != Some(*id)))
    {
        return None;
    }

    let dep_raw = match &dep_path {
        Some(p) => Some(fs::read(p).ok()?),
        None => None,
    };

    let build_entry = |shared_mode: bool| -> Option<DirectEntry> {
        let dep_content = match &dep_raw {
            Some(bytes) if shared_mode => Some(normalize_target_bytes(bytes, env.prefixes)?.into_owned()),
            Some(bytes) => Some(bytes.clone()),
            None => None,
        };
        let mut search_dirs = Vec::with_capacity(search.recorded_dirs.len());
        let mut seen_sdirs = HashSet::with_capacity(search.recorded_dirs.len());
        let mut group_by_inode: HashMap<(u64, u64), u32> = HashMap::new();
        for sdir in &search.recorded_dirs {
            let norm = normalize_direct_path(&sdir.path, env.prefixes, shared_mode)?;
            if !seen_sdirs.insert((sdir.kind, norm.clone())) { continue; }
            let state = match sdir.inode {
                None => DirectSearchState::Missing,
                Some(inode) => {
                    let next = u32::try_from(group_by_inode.len()).ok()?;
                    DirectSearchState::Dir { group: *group_by_inode.entry(inode).or_insert(next) }
                }
            };
            search_dirs.push(DirectSearchDir { kind: sdir.kind, path: norm, state });
        }
        let mut included = Vec::with_capacity(key.file_records.len());
        for rec in &key.file_records {
            let path = normalize_direct_path(&rec.path, env.prefixes, shared_mode)?;
            let link_target = match &rec.link_target {
                Some(t) => Some(normalize_direct_path(Path::new(t), env.prefixes, shared_mode)?),
                None => None,
            };
            let settled_id = (!rec.is_symlink).then_some(rec.id).flatten().filter(|id| id.settled(started));
            included.push(DirectIncluded { sha: rec.sha.clone(), is_symlink: rec.is_symlink, path, link_target, settled_id });
        }
        let norm_set = |set: &BTreeSet<PathBuf>| -> Option<Vec<String>> {
            let mut v: Vec<String> =
                set.iter().map(|p| normalize_direct_path(p, env.prefixes, shared_mode)).collect::<Option<_>>()?;
            v.sort();
            v.dedup();
            Some(v)
        };
        Some(DirectEntry {
            object_key: object_key.to_string(),
            object_shared,
            dep_content,
            search_dirs,
            included,
            absent: norm_set(&absent_raw)?,
            present: norm_set(&present_raw)?,
        })
    };

    let (direct_key, new_entry) = match use_shared.then(|| build_entry(true)).flatten() {
        Some(entry) => (dk.shared.as_str(), entry),
        None => (dk.exact.as_str(), build_entry(false)?),
    };

    let _lock = store.write_lock().ok()??;
    let mut entries = store
        .read_direct(direct_key, MAX_DIRECT_MANIFEST_BYTES)
        .and_then(|text| parse_direct_manifest(&text))
        .unwrap_or_default();
    entries.retain(|e| !(e.object_key == new_entry.object_key && e.dep_content == new_entry.dep_content));
    entries.insert(0, new_entry);
    entries.truncate(MAX_DIRECT_ENTRIES);

    let text = loop {
        let candidate = serialize_direct_manifest(&entries);
        if candidate.len() <= MAX_DIRECT_MANIFEST_BYTES {
            break candidate;
        }
        if entries.len() <= 1 { return None; }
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
    if let Some(session) = std::env::var_os("__FORGE_SESSION")
        && let Ok(mut f) = fs::File::options().append(true).create(true).open(session)
    {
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
    cmd.args(["-Wdate-time", "-Wno-error=date-time", "-fdiagnostics-show-option", "-E", "-x", "c", "/dev/null"])
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    crate::child::output(&mut cmd).is_ok_and(|o| o.status.success() && o.stderr.is_empty())
}

/// Memoizes compiler identity and probe flags once per build session.
fn compiler_info(compiler: &Path) -> Option<CompilerInfo> {
    let memo = std::env::var_os("__FORGE_SESSION").map(PathBuf::from).and_then(|session| {
        let md = fs::metadata(compiler).ok()?;
        let mut h = Hasher::derive_key("forge store v2 native compiler memo");
        h.field(compiler.as_os_str().as_encoded_bytes());
        for n in [md.dev(), md.ino(), md.size(), md.ctime() as u64, md.ctime_nsec() as u64] {
            h.field(n.to_le_bytes());
        }
        for name in crate::native_cache::TOOL_ENV.iter().flat_map(|names| names.iter()) {
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        for name in ["PATH", "HOME", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"] {
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        // `xcode-select --switch`
        h.field(fs::read_link("/var/db/xcode_select_link").unwrap_or_default().as_os_str().as_encoded_bytes());
        Some(crate::wrapper::memo_dir(&session).join(format!("cc3-{}", h.hex())))
    });
    if let Some(text) = memo.as_ref().and_then(|file| fs::read_to_string(file).ok()) {
        let mut lines = text.lines();
        if let (Some(identity), Some(fpm), Some(dtw), None) = (lines.next(), lines.next(), lines.next(), lines.next())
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
        for program in ["cc1", "cc1plus", "as"] {
            let mut p_cmd = Command::new(compiler);
            p_cmd.arg(format!("-print-prog-name={program}")).stdin(Stdio::null());
            let out = crate::child::output(&mut p_cmd).ok()?;
            let name = String::from_utf8(out.stdout).ok()?;
            let path: Vec<_> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
            hash_compiler_helper(crate::native_cache::find(&path, OsStr::new(name.trim())), &mut h)?;
        }
    }
    let (identity, file_prefix_map, date_time_warning) =
        (h.hex(), supports_file_prefix_map(compiler), supports_date_time_warning(compiler));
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
        }
        Err(_) => {
            // Tolerate execute-only / unreadable helper binaries (e.g. `as`) via metadata fallback.
            if let Ok(md) = fs::metadata(&resolved) {
                hash.field("unreadable");
                hash.field(resolved.as_os_str().as_encoded_bytes());
                crate::native_cache::hash_metadata(hash, &md);
            } else {
                hash.field("absent");
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(line: &str) -> Option<Compile> {
        parse(&line.split_whitespace().map(OsString::from).collect::<Vec<_>>())
    }

    fn inc(kind: IncludeKind, next: bool, name: &str) -> IncludeDirective {
        IncludeDirective { kind, next, name: name.into() }
    }

    fn sdir(kind: DirectSearchKind, path: impl Into<String>, state: DirectSearchState) -> DirectSearchDir {
        DirectSearchDir { kind, path: path.into(), state }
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
        for flag in ["-pedantic", "-ggdb", "-gdwarf", "-gstrict-dwarf", "-gcolumn-info"] {
            assert!(parsed(&format!("{flag} -c -o a.o a.c")).is_some(), "expected accepted: {flag}");
        }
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
            key_inner(&c, text.as_bytes(), &KeyEnv { identity: "clang", driver: "cc", prefixes: &prefixes, remaps: &[], cwd: &cwd }, false)
        };
        let text = |w: &str| format!("# 1 \"/work/{w}/target/gen/a.h\" 1\nint a;\n");
        let (one, two) = (hash("one", "-O2", &text("one")).unwrap(), hash("two", "-O2", &text("two")).unwrap());
        assert_eq!(one.shared, two.shared);
        assert_ne!(one.exact, two.exact);
        assert_ne!(one.shared, hash("one", "-O3", &text("one")).unwrap().shared);
        assert_ne!(one.shared, hash("one", "-O2", &text("one").replace("int a", "int b")).unwrap().shared);
        let (one, two) = (hash("one", "-O2", "int a;\n").unwrap(), hash("two", "-O2", "int a;\n").unwrap());
        assert_eq!(one.shared, two.shared);
        assert_ne!(one.exact, two.exact);
        let file = |w: &str| format!("char *f = \"/work/{w}/target/gen/a.h\";\n");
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
    fn target_prefix_maps_and_arg_filters() {
        let dir = crate::store::test_dir("native-prefix-map");
        let (ws, target, sibling) = (dir.join("repo"), dir.join("repo/target"), dir.join("repo/target-other"));
        let out = target.join("debug/build/sys-0123/out");
        for d in [&out, &sibling, &ws.join("crates/sys")] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(target.join("CACHEDIR.TAG"), "").unwrap();

        let maps = target_prefix_maps_from(Some(&out));
        let canon = |p: &Path| p.canonicalize().unwrap().to_str().unwrap().to_string();
        let (ws_c, target_c, sib_c) = (canon(&ws), canon(&target), canon(&sibling));
        assert!(maps.contains(&target_c) && !maps.contains(&ws_c), "{maps:?}");

        let flags = prefix_map_flags(&maps);
        assert!(flags.contains(&format!("-ffile-prefix-map={target_c}/={TARGET_VIRTUAL}/")), "{flags:?}");
        assert!(flags.iter().all(|f| !f.contains("/forge-workspace")), "{flags:?}");
        assert!(is_remapped(&format!("{target_c}/debug/build/sys-0123/out/gen.h"), &maps));
        for unmapped in [format!("{sib_c}/sib.h"), format!("{ws_c}/crates/sys/a.c"), target_c] {
            assert!(!is_remapped(&unmapped, &maps), "{unmapped}");
        }
        for arg in ["-ffile-prefix-map=/a/=/b/", "-fdebug-prefix-map=/a/=/b/", "-fmacro-prefix-map=/a/=/b/"] {
            assert!(has_prefix_map_arg(&[OsString::from(arg)]));
        }
        for arg in ["-fprofile-instr-generate", "-fcoverage-mapping", "--coverage", "-ftest-coverage"] {
            assert!(has_coverage_or_profile_arg(&[OsString::from(arg)]));
        }
        let plain = [OsString::from("-O2"), OsString::from("-g")];
        assert!(!has_prefix_map_arg(&plain) && !has_coverage_or_profile_arg(&plain));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn single_pass_debug_and_clock_key_handling() {
        let dir = crate::store::test_dir("native-single-pass-clock");
        let (clean_c, hdr_h, clock_h) = (dir.join("clean.c"), dir.join("hdr.h"), dir.join("clock.h"));
        fs::write(&clean_c, "int f(void) { return 1; }\n").unwrap();
        fs::write(&hdr_h, "#define X 42\n").unwrap();
        fs::write(&clock_h, "const char *t = __TIME__;\n").unwrap();
        let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &dir };
        let key_for = |flags: &str, hdr: &Path, check_clock: bool| {
            let c = parsed(&format!("{flags} -c -o out.o clean.c")).unwrap();
            let text = format!("# 1 \"{}\"\nint f(void) {{ return 1; }}\n", hdr.display());
            key_inner(&c, text.as_bytes(), &env, check_clock)
        };
        let (k_plain, k_checked) = (key_for("-g -O0", &hdr_h, false).unwrap(), key_for("-g -O0", &hdr_h, true).unwrap());
        assert_eq!((k_plain.shared, k_plain.exact), (k_checked.shared, k_checked.exact));
        assert!(key_for("-g -O0", &clock_h, true).is_none());
        assert!(key_for("-O2", &clock_h, true).is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn direct_scanner_extracts_includes_and_rejects_opaque_constructs() {
        use IncludeKind::{Angle, Quote};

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
        assert_eq!(scan.directives, vec![
            inc(Quote, false, "opt.h"), inc(Angle, false, "sys/foo.h"), inc(Quote, false, "opt.h"),
            inc(Quote, false, "spliced.h"), inc(Angle, true, "limits.h"),
        ]);

        // Lone CR and `__FILE__` after a digit separator.
        let cr_sep = scan_source_for_direct(b"int n = 0xFF'FF;\r#include \"after_cr.h\"\n").unwrap();
        assert_eq!(cr_sep.directives, vec![inc(Quote, false, "after_cr.h")]);
        assert!(scan_source_for_direct(b"int n = 1'000; const char *f = __FILE__;\n").unwrap().uses_file_macro);

        for opaque in [
            // Computed includes, aliased/redefined `__has_include`/`__has_embed`, clock/builtin path macros.
            "#include COMPUTED_HEADER\n", "#include_next COMPUTED_NEXT\n", "#if __has_include(COMPUTED)\n#endif\n",
            "#define MY_HAS_INCLUDE __has_include\n", "#if __has_embed(\"opt.bin\")\n#endif\n",
            "#define MY_HAS_EMBED __has_embed\n", "#undef __has_embed\n", "#define __has_embed(x) 0\n",
            "const char *t = __TIMESTAMP__;\n", "const char *d = __DATE__;\n", "const char *t = __TIME__;\n",
            "const char *f = __builtin_FILE();\n", "const void *l = __builtin_source_location();\n",
            "/* __builtin_source_location */\n", "#if __has_builtin(__builtin_FILE + 1)\n#endif\n",
            "#if __has_builtin(\n__builtin_FILE)\n#endif\n", "#if __has_builtin(__builtin_FILE\n)\n#endif\n",
            "const char *f(void) { return __has_builtin(__builtin_FILE); }\n",
            "const void *g(void) { return __has_builtin(__builtin_source_location); }\n",
            "#define __has_builtin(x) x()\nconst char *f(void) { return __has_builtin(__builtin_FILE); }\n",
            "#define M(__has_builtin) __has_builtin(__builtin_FILE)\nM(CALL)\n",
            "#undef __has_builtin\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#define __has_builtin 1\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#define __has_builtin(x) x()\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#define __has_builtin(...) __builtin_FILE()\n",
            "#define __has_builtin(...) 1\n#if __has_builtin(__builtin_FILE)\n#endif\n",
            "#define __has_include(...) 1\n", "#define __has_include(a, ...) 0\n", "#define __has_include(...) 0 //*\n",
            // `#embed` across diagnostic/CR/NUL/BOM/non-ASCII boundaries.
            "#embed \"data.bin\"\n", "#warning don't edit\n#embed \"data.bin\"\n",
            "const unsigned char d[] = {0,\r#embed \"data.bin\"\n};\n",
            "int x;\n\0#embed \"data.bin\"\n", "\u{feff}#embed \"data.bin\"\n", "int x;\n\u{00a0}#embed \"data.bin\"\n",
            // Digit-separator divergence hazards, UCNs, GNU `$`, `//*` in `#if`.
            "#if Z(1'a') || __has_include(\"opt.h\")\n#endif\n", "#if 0b1'000\n#endif\n",
            "double x = 1e+'a';\n", "int x = 1'a';\n", "int x = 1''000;\n",
            "int x = 1'000; /*\n#include \"opt.h\"\n*/\n", "int x = 1'000; //*\n#include \"opt.h\"\n*/\n",
            "int x = 1'000; const char *s = \"/*\";\n", "int x = 1'000 + __has_include(<opt.h>) + 2'000;\n",
            "int x = 1'000; _Pragma(\"clang diagnostic ignored \\\"-Wdate-time\\\"\")\n",
            "int x = 1'000; __pragma(warning(disable:1))\n", "int x = 1'000 + 1\\u00e9;\n",
            "int x = 1'000 + 1$a;\n", "int x = 1'000; %:include \"opt.h\"\n", "int x = 1'000; // don't\n",
            "#if Z(1\\u00e9'a) || __has_include(\"opt.h\")\n#endif\n", "int g = 1$a;\n",
            "#if 1 //**/ (1 + __has_include(\"opt.h\"))\n#endif\n",
            // C++ raw string prefixes, all 9 trigraphs, digraphs.
            "const char *r = R\"delim(raw)delim\";\n", "#define R\nconst char *s = R\"(\";\n#if __has_include(\"opt.h\")\n#endif\n",
            "const char *u = u8R\"(x)\";\n", "const char *u = uR\"(x)\";\n", "const char *u = UR\"(x)\";\n", "const char *u = LR\"(x)\";\n",
            "??=include \"t.h\"\n", "int x = Z(??');\n", "int c = '??/'';\n", "\"??(\"\n", "\"??)\"\n",
            "\"??!\"\n", "\"??<\"\n", "\"??>\"\n", "\"??-\"\n", "\"???=\"\n", "%:include \"digraph.h\"\n",
            // Trailing tokens & UB chars on `#include*`/`#import`.
            "#include \"a.h\" \"/*\"\n#if __has_include(\"opt.h\")\n#endif\n/* */\n",
            "#include \"a.h\" '/*'\n#if __has_include(\"opt.h\")\n#endif\n/* */\n",
            "#include_next <a.h> \"/*\"\n", "#import \"a.h\" trailing\n", "#include \"a\\\"/*\"\n", "#include <a/*b.h>\n",
            // Opaque `#pragma`, `_Pragma`, `__pragma`, and adjacent-string diagnostic suppression.
            "#pragma forge_x /*\n*/* hidden\n#if __has_include(\"opt.h\")\n#endif\n/* */\n", "#pragma forge_x //*\n",
            "#pragma GCC dependency \"other.h\"\n", "#pragma   GCC\tdependency \"other.h\"\n",
            "#pragma clang   module import Foo\n", "#pragma GCC   pch \"foo.gch\"\n",
            "#pragma include_alias(\"a.h\", \"b.h\")\n", "_Pragma(\"include_alias(\\\"a.h\\\", \\\"b.h\\\")\")\n",
            "__pragma(include_alias(\"a.h\", \"b.h\"))\n", "#define DO_P(x) _Pragma(#x)\nDO_P(include_alias(\"a.h\", \"b.h\"))\n",
            "#pragma clang diagnostic ignored \"-Wdate-time\"\n", "_Pragma(\"GCC diagnostic ignored \\\"-Wdate-time\\\"\")\n",
            "#pragma clang diagnostic ignored \"-Weverything\"\n", "__pragma(clang diagnostic ignored \"-Weverything\")\n",
            "#pragma clang diagnostic ignored \"-Wdate-\" \"time\"\n", "#pragma GCC diagnostic ignored \"-Weveryth\" \"ing\"\n",
            "_Pragma(\"clang diagnostic ignored \\\"-Wdate-\\\" \\\"time\\\"\")\n",
            "_Pragma(\"GCC diagnostic ignored \\\"-Weveryth\\\"\\\"ing\\\"\")\n",
            "__pragma(clang diagnostic ignored \"-Wdate-\" \"time\")\n",
            // `#warning`/`#error` comment desync, legacy `__has_include__`, unknown directives, unterminated quote.
            "#warning x /*\n#if __has_include(\"opt.h\")\n#endif\n/* */\n", "#error x /*\n", "#warning x //*\n", "#error x //*\n",
            "#if __has_include__(\"opt.h\")\n#endif\n", "#if __has_include_next__(<foo.h>)\n#endif\n",
            "#ifdef __has_include__\n#endif\n", "#undef __has_include__\n", "#define __has_include__(x) 0\n",
            "#if 0\ndon't /*\n*/*\n#endif\n", "#foo /*\n*/*\n",
            // Raw-byte safety net.
            "/* __TIMESTAMP__ */\n", "const char *s = \"__TIMESTAMP__\";\n", "/* __has_embed(\"x.bin\") */\n",
            "/* #embed \"x.bin\" */\n", "// comment with __has_include(MACRO)\n",
            "/* comment with __has_include(\"untracked.h\") */\n", "const char *s = \"__has_include(\\\"untracked.h\\\")\";\n",
            "int x = __has_include;\n", "#if 0\ndon't __has_include\n#endif\n",
        ] {
            assert!(scan_source_for_direct(opaque.as_bytes()).is_none(), "must reject opaque: {opaque}");
        }

        // Real SDK fixtures: bare `__has_include*` in comments/strings/`#error`, libstdc++ `__has_builtin`,
        // macOS `<secure/_stdio.h>` fallback, and LLVM libc++ variadic zero fallbacks.
        let sdk_b1 = b"#if !__has_include_next(<limits.h>)\n#endif /* __has_include_next */\n\
            #if __has_include(<time.h>)\n#include <time.h>\n#else\n#error \"the __has_include check\"\n#endif\n\
            /* bare __has_include */ // bare __has_include\nconst char *d = \"the __has_include check\";\n";
        assert_eq!(scan_source_for_direct(sdk_b1).unwrap().directives, vec![
            inc(Angle, true, "limits.h"), inc(Angle, false, "time.h"), inc(Angle, false, "time.h"),
        ]);
        let libstdcxx = b"#ifndef __has_builtin\n#define __has_builtin(x) 0\n#endif\n\
            #if (__cplusplus >= 202002L) && (__has_builtin(__builtin_source_location))\n#elif __has_builtin(__builtin_FILE)\n#endif\n\
            _Pragma(\"GCC diagnostic push\") _Pragma(\"GCC diagnostic ignored \\\"-Wdeprecated\\\"\")\n";
        assert!(scan_source_for_direct(libstdcxx).unwrap().directives.is_empty());
        assert!(scan_source_for_direct(
            b"#ifndef __has_builtin\n#define __has_builtin(x) defined(__GNUC__)\n#endif\n#if __has_builtin(__builtin___snprintf_chk)\n#endif\n#undef __has_builtin\n"
        ).is_some());
        let libcxx_var = b"#define __has_include(...) 0 // __has_include\n#define __has_include_next(...) (0) /* __has_include_next */\n\
            #define __has_builtin(...) 0\n#if __has_include(<features.h>)\n#include <features.h>\n#endif\n#if __has_builtin(__builtin_source_location)\n#endif\n";
        assert_eq!(scan_source_for_direct(libcxx_var).unwrap().directives, vec![
            inc(Angle, false, "features.h"), inc(Angle, false, "features.h"),
        ]);

        // BOM handling and lone `\r` / `\\\r` continuations after unterminated diagnostic apostrophes.
        for bad_bom in [&b"\xFE\xFF#include \"a.h\"\n"[..], b"\xFF\xFE#include \"a.h\"\n", b"\xEF\xBB\xBF#embed \"data.bin\"\n"] {
            assert!(scan_source_for_direct(bad_bom).is_none());
        }
        assert_eq!(scan_source_for_direct(b"\xEF\xBB\xBF#include \"bom.h\"\n").unwrap().directives, vec![inc(Quote, false, "bom.h")]);
        let after_diag = scan_source_for_direct(
            b"#warning don't edit\n#include \"after_warn.h\"\n#error it's bad\r#include <after_err.h>\r// c\r#inc\\\rlude \"cr_spliced.h\"\r",
        ).unwrap();
        assert_eq!(after_diag.directives, vec![
            inc(Quote, false, "after_warn.h"), inc(Angle, false, "after_err.h"), inc(Quote, false, "cr_spliced.h"),
        ]);
    }

    #[test]
    fn direct_options_eligibility_and_driver_language_inference() {
        for ineligible in [
            "-F /fw", "-F/fw", "-iframework /fw", "-fms-compatibility", "-fms-extensions",
            "-I =usr/include", "-I=usr/include", "-isystem =usr/include", "-isystem=usr/include",
            "-iquote =inc", "-idirafter =inc", "-I $SYSROOT/usr/include",
            "-D FOO=__has_embed(\"x.bin\")", "-DFOO=__has_embed(\"x.bin\")",
            "-ansi", "-std=c89", "-std=c90", "-std=iso9899:1990", "-std=iso9899:199409",
            "--std=c89", "--std=c90", "--std=iso9899:1990", "--std=iso9899:199409",
        ] {
            let line = format!("{ineligible} -c -o a.o a.c");
            let c = parsed(&line).unwrap_or_else(|| panic!("should parse: {line}"));
            assert!(!direct_options_eligible(&c), "must bail out of direct mode: {line}");
        }
        let ok = parsed("-O2 -m64 -I /inc -isystem /sys -iquote /q -idirafter /aft -DFOO=bar -std=c11 -c -o a.o a.c").unwrap();
        assert!(direct_options_eligible(&ok));
        assert!(direct_options_eligible(&parsed("-O2 -std=gnu89 -c -o a.o a.c").unwrap()));

        let explicit_c = parsed("-x c -c -o a.o a.c").unwrap();
        for (c, driver, want) in [
            (&ok, "cc", Some("c")), (&ok, "gcc", Some("c")), (&ok, "c++", Some("c++")),
            (&ok, "g++", Some("c++")), (&ok, "clang++", Some("c++")),
            (&ok, "aarch64-linux-gnu-g++", Some("c++")), (&explicit_c, "c++", Some("c")),
        ] {
            assert_eq!(infer_language(c, driver), want, "{driver}");
        }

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
        fs::write(dir.join("a.s"), ".data\n.byte 1\n").unwrap();
        let c = parsed("-c -o a.o a.s").unwrap();
        let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &dir };
        assert!(key_inner(&c, b".data\n.byte 2\n", &env, false).is_none());
        let mut k = key_inner(&c, b".data\n.byte 1\n", &env, false).unwrap();
        assert_eq!((k.file_records.len(), k.file_records[0].sha.as_str()), (1, k.preprocess_sha.as_str()));
        k.file_records[0].sha = "0".repeat(64);
        assert!(!inputs_unchanged(Path::new("/usr/bin/cc"), &[], &c, &k, SystemTime::now()));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn direct_manifest_round_trip_and_malformed_rejection() {
        let obj = "a".repeat(64);
        let id = store::FileIdentity { dev: 1, ino: 2, len: 3, mtime: 4, mtime_nsec: 5, ctime: 6, ctime_nsec: 7 };
        let entries = vec![DirectEntry {
            object_key: obj.clone(),
            object_shared: true,
            dep_content: Some(b"a.o: $FORGE{TARGET}/out/a.c \\\n  h.h\n".to_vec()),
            search_dirs: vec![
                sdir(DirectSearchKind::User, "$FORGE{TARGET}/out", DirectSearchState::Dir { group: 0 }),
                sdir(DirectSearchKind::User, "/tmp/missing inc", DirectSearchState::Missing),
                sdir(DirectSearchKind::System, "/usr/include", DirectSearchState::Dir { group: 1 }),
            ],
            included: vec![
                DirectIncluded { sha: "b".repeat(64), is_symlink: false, path: "$FORGE{TARGET}/out/a.c".into(), link_target: None, settled_id: Some(id) },
                DirectIncluded { sha: "c".repeat(64), is_symlink: true, path: "/tmp/link h.h".into(), link_target: Some("/tmp/real\th.h".into()), settled_id: None },
            ],
            absent: vec!["$FORGE{TARGET}/early/h.h".into()],
            present: vec!["/usr/include/opt.h".into()],
        }];
        let text = serialize_direct_manifest(&entries);
        assert!(text.starts_with("forge-direct\t4\n") && text.contains(&format!("obj\t{obj}\n")));
        assert_eq!(parse_direct_manifest(&text), Some(entries));

        let with_obj = |body: &str| format!("forge-direct\t4\nentry\nobj\t{obj}\n{body}end\n");
        for bad in [
            "".into(), "forge-direct\t1\n".into(), "forge-direct\t2\n".into(), "forge-direct\t3\n".into(),
            "forge-direct\t5\n".into(), "forge-direct\t4\nentry\n".into(),
            "forge-direct\t4\nentry\nobj\tbad\nobj_shared\t1\nend\n".into(), with_obj(""),
            with_obj("obj_shared\t1\nsdir\tu\tr\t$FORGE{TARGET}/out\n"),
            with_obj("obj_shared\t1\nsdir\tx\tm\t/bad/kind\n"),
            with_obj("obj_shared\t1\nsdir\tu\tg:bad\t/bad/group\n"),
            with_obj("obj_shared\t1\nsdir\tu\td:10:20\t/legacy/dev\n"),
        ] {
            assert!(parse_direct_manifest(&bad).is_none(), "must reject malformed: {bad:?}");
        }
    }

    #[test]
    fn direct_search_dir_group_bijection_allows_cross_mount_and_rejects_aliasing() {
        use DirectSearchKind::{System, User};
        let dir = crate::store::test_dir("direct-sdir-bijection");
        let src = dir.join("a.c");
        fs::write(&src, "int v = 1;\n").unwrap();
        let src_sha = hash::hex_of(b"int v = 1;\n");
        let (d1, d2, d3, alias) = (dir.join("d1"), dir.join("d2"), dir.join("d3"), dir.join("alias"));
        for d in [&d1, &d2, &d3] { fs::create_dir_all(d).unwrap(); }
        std::os::unix::fs::symlink(&d1, &alias).unwrap();

        let c = parsed("-c -o a.o a.c").unwrap();
        let p = |d: &Path| d.to_str().unwrap().to_string();
        let g = |group| DirectSearchState::Dir { group };
        let mk = |dirs: Vec<DirectSearchDir>| DirectEntry {
            object_key: "a".repeat(64), object_shared: false, dep_content: None, search_dirs: dirs,
            included: vec![DirectIncluded { sha: src_sha.clone(), is_symlink: false, path: p(&src), link_target: None, settled_id: None }],
            absent: Vec::new(), present: Vec::new(),
        };
        let verify = |e: &DirectEntry| verify_direct_entry(e, false, &c, None, &dir, &src, &src_sha, SystemTime::now()).is_some();

        // Distinct dirs accept replacement with fresh inodes (e.g. overlayfs mount).
        let distinct = mk(vec![sdir(User, p(&d1), g(0)), sdir(System, p(&d2), g(1))]);
        assert!(verify(&distinct));
        let d2_fresh = dir.join("d2-fresh");
        fs::create_dir_all(&d2_fresh).unwrap();
        fs::remove_dir(&d2).unwrap();
        fs::rename(&d2_fresh, &d2).unwrap();
        assert!(verify(&distinct), "replaced dir with new inode must verify");

        // Un-aliasing a shared group, aliasing distinct user dirs, or mixing User/System on one group must invalidate.
        let aliased = mk(vec![sdir(System, p(&d1), g(0)), sdir(System, p(&alias), g(0))]);
        assert!(verify(&aliased));
        fs::remove_file(&alias).unwrap();
        fs::create_dir_all(&alias).unwrap();
        assert!(!verify(&aliased));

        let two_user = mk(vec![sdir(User, p(&d1), g(0)), sdir(User, p(&d3), g(1))]);
        assert!(verify(&two_user));
        fs::remove_dir(&d3).unwrap();
        std::os::unix::fs::symlink(&d1, &d3).unwrap();
        assert!(!verify(&two_user));

        assert!(!verify(&mk(vec![sdir(User, p(&d1), g(0)), sdir(System, p(&d3), g(0))])));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn target_stderr_normalization_and_expansion() {
        let prefixes = vec![("/tmp/t1".to_string(), TARGET_PLACEHOLDER), ("/work/ws".to_string(), CWD_PLACEHOLDER)];
        let norm = normalize_target_bytes(b"/tmp/t1/debug/build/sys/out/quickjs.c:42:5: warning: unused\n", &prefixes).unwrap();
        assert_eq!(norm.as_ref(), b"$FORGE{TARGET}/debug/build/sys/out/quickjs.c:42:5: warning: unused\n");
        assert_eq!(
            expand_target_bytes(&norm, Some("/tmp/t2")).unwrap().as_ref(),
            b"/tmp/t2/debug/build/sys/out/quickjs.c:42:5: warning: unused\n"
        );
        assert!(expand_target_bytes(&norm, None).is_none());
        assert!(normalize_target_bytes(b"literal $FORGE{TARGET} text", &prefixes).is_none());
        assert!(normalize_target_bytes(b"/work/ws/src/a.c:1: warning\n", &prefixes).is_none());
    }

    #[test]
    fn date_time_probe_args_and_stderr_detection() {
        let c = parsed("-Werror -Wno-date-time -c -o a.o a.c").unwrap();
        assert_eq!(
            preprocess_command_args(&c, true),
            vec!["-E", "-fpch-preprocess", "-Werror", "-Wno-date-time", "a.c", "-Wdate-time", "-Wno-error=date-time", "-fdiagnostics-show-option"]
        );
        let c_w = parsed("-w -Werror -Werror=undef -c -o a.o a.c").unwrap();
        assert_eq!(
            preprocess_command_args(&c_w, true),
            vec!["-E", "-fpch-preprocess", "a.c", "-Wdate-time", "-Wno-error=date-time", "-fdiagnostics-show-option"]
        );
        assert_eq!(preprocess_command_args(&c, false), vec!["-E", "-fpch-preprocess", "-Werror", "-Wno-date-time", "a.c"]);

        for hit in [
            &b"a.c:2:17: warning: date macro [-Wdate-time]\n"[..],
            b"a.c:2:17: error: macro \"__TIME__\" [-Werror=date-time]\n",
            b"a.c:2:17: error: date macro [-Werror,-Wdate-time]\n",
            b"a.c:2:17: warning: [\x1b[01;35m\x1b[K-Wdate-time\x1b[m\x1b[K]\n",
            b"a.c:2:17: error: [\x1b[01;31m\x1b[K-Werror=date-time\x1b[m\x1b[K]\n",
            b"a.c:2:17: warning: [\x1b]8;;https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html#index-Wdate-time\x07-Wdate-time\x1b]8;;\x07]\n",
        ] {
            assert!(stderr_has_date_time_warning(hit));
        }
        for miss in [
            &b"a.c:1:1: warning: unused variable [-Wunused-variable]\n"[..],
            b"a.c:1:1: warning: unused [\x1b[01;35m\x1b[K-Wunused-variable\x1b[m\x1b[K]\n",
        ] {
            assert!(!stderr_has_date_time_warning(miss));
        }
    }

    #[test]
    fn compiler_helper_hash_tolerates_unreadable_execute_only_binary() {
        use std::os::unix::fs::PermissionsExt;

        let dir = crate::store::test_dir("helper-execute-only");
        let (helper, copy) = (dir.join("as"), dir.join("as.copy"));
        let write_exec = |p: &Path, data: &[u8]| {
            fs::write(p, data).unwrap();
            fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
        };
        let digest_of = |found: Option<PathBuf>| -> Option<String> {
            let mut h = Hasher::derive_key("forge store v3 native compiler helper test");
            hash_compiler_helper(found, &mut h)?;
            Some(h.hex())
        };

        write_exec(&helper, b"\x7fELFfake-as-v1");
        let (absent_hash, readable_v1) = (digest_of(None).unwrap(), digest_of(Some(helper.clone())).unwrap());
        assert_ne!(readable_v1, absent_hash);

        // Re-inoding with identical bytes preserves hash; changing bytes invalidates it.
        let ino1 = fs::metadata(&helper).unwrap().ino();
        write_exec(&copy, b"\x7fELFfake-as-v1");
        fs::rename(&copy, &helper).unwrap();
        assert_ne!(fs::metadata(&helper).unwrap().ino(), ino1);
        assert_eq!(digest_of(Some(helper.clone())).unwrap(), readable_v1);

        write_exec(&copy, b"\x7fELFfake-as-v2");
        fs::rename(&copy, &helper).unwrap();
        assert_ne!(digest_of(Some(helper.clone())).unwrap(), readable_v1);

        // Execute-only (unreadable) helper degrades to metadata hash rather than None.
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o111)).unwrap();
        let exec_only = digest_of(Some(helper.clone()));
        assert!(exec_only.is_some());
        if fs::File::open(&helper).is_err() {
            assert_ne!(exec_only.unwrap(), absent_hash);
        }
        assert_eq!(digest_of(Some(dir.join("missing-helper"))).unwrap(), absent_hash);

        fs::set_permissions(&helper, fs::Permissions::from_mode(0o644)).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }
}
