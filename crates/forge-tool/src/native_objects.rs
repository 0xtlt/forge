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
//!
//! Standalone Forge jobs can key the backend by the freshly emitted module
//! and its inputs. When preprocessing is needed, it can run alongside IR
//! emission if the process has a thread to spare ([`forge_cc::Ahead`]).

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{ErrorKind, IsTerminal, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Instant, SystemTime};

use base64::Engine as _;

use crate::hash::{self, Hasher};
use crate::store::{self, Manifest, Output, Store};

#[path = "forge_cc.rs"]
pub(super) mod forge_cc;
#[path = "forge_cc_probes.rs"]
mod probes;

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
// (A source with `<Foundation/Foundation.h>` reads 800 headers, or 1400 in
// Objective-C++.)
const MAX_DIRECT_MANIFEST_BYTES: usize = 2 * 1024 * 1024;
const MAX_DIRECT_INCLUDED: usize = 2048;
const MAX_DIRECT_ABSENT: usize = 8192;
const MAX_DIRECT_PRESENT: usize = 1024;
const MAX_DIRECT_SEARCH_DIRS: usize = 512;

pub fn default_root() -> PathBuf {
    store::forge_home().join("native-cache")
}

/// Variables that change what a compiler does in ways the key does not see.
pub(super) const OPAQUE_ENV: &[&str] = &[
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
    /// Explicit header search paths, including those that supplied no file to `-E`.
    include_dirs: Vec<String>,
    /// The whole command with `-E` in the place of `-c -o object`.
    preprocess: Vec<String>,
    /// Optional `-MD`/`-MMD` dependency file specification.
    dep: Option<DepSpec>,
    /// Precompiled headers the compiler reads: `-include-pch`, and those it
    /// takes in the place of an `-include`. Their bytes are in the keys.
    pch: Vec<PathBuf>,
}

impl Compile {
    /// What says which version of an Apple SDK the directory of `-isysroot` or
    /// `--sysroot` has: Clang writes it in the object. (The default SDK is part
    /// of the compiler's identity.)
    fn sdk_settings(&self, cwd: &Path) -> Vec<Vec<u8>> {
        let mut found = Vec::new();
        let mut it = self.options.iter();
        while let Some(option) = it.next() {
            let dir = match option.as_str() {
                "-isysroot" | "--sysroot" => it.next().map(String::as_str),
                o => o.strip_prefix("--sysroot="),
            };
            found.extend(dir.and_then(|dir| fs::read(cwd.join(dir).join("SDKSettings.json")).ok()));
        }
        found
    }

    /// [`Compile::pch`], by their real paths.
    fn keyed_pch(&self, cwd: &Path) -> Vec<PathBuf> {
        self.pch.iter().filter_map(|p| cwd.join(p).canonicalize().ok()).collect()
    }
}

/// The precompiled header Clang (`.pch`) or gcc (`.gch`) reads in the place of
/// `-include <file>`, if there is one. `Err`: one that is not a plain file,
/// such as a directory of gcc's.
fn precompiled_for(file: &str) -> Result<Vec<PathBuf>, ()> {
    let mut found = Vec::new();
    for ext in [".pch", ".gch"] {
        let built = PathBuf::from(format!("{file}{ext}"));
        match fs::metadata(&built) {
            Ok(md) if md.is_file() => found.push(built),
            Ok(_) => return Err(()),
            Err(_) if path_is_absent(&built) => {}
            Err(_) => return Err(()),
        }
    }
    Ok(found)
}

/// `None` for every command the cache leaves alone.
fn parse(args: &[OsString]) -> Option<Compile> {
    let args = args.iter().map(|a| a.to_str()).collect::<Option<Vec<_>>>()?;
    let (mut source, mut output, mut compile, mut debug, mut language) = (None, None, false, false, None);
    let (mut deps, mut dep_user_only, mut dep_phony, mut arch) = (false, false, false, false);
    let mut dep_file: Option<PathBuf> = None;
    let mut dep_targets: Vec<(String, String)> = Vec::new();
    let mut options: Vec<String> = Vec::new();
    let mut include_dirs = Vec::new();
    let mut pch: Vec<PathBuf> = Vec::new();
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
                // The compiler reads a precompiled one in its place.
                pch.extend(precompiled_for(file).ok()?);
                value = Some(file);
            }
            "-include-pch" => {
                let file = it.next()?;
                fs::metadata(file).ok().filter(fs::Metadata::is_file)?;
                pch.push(PathBuf::from(file));
                value = Some(file);
            }
            "-arch" if !arch => {
                arch = true;
                value = Some(it.next()?);
            }
            // For the linker: the compiler only says that it does not use it.
            "-framework" | "-weak_framework" => value = Some(it.next()?),
            "-x" if source.is_none() && language.is_none() => {
                let l = it.next()?;
                if !matches!(l, "c" | "c++" | "objective-c" | "objective-c++" | "assembler-with-cpp") {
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
                let known = matches!(ext, "c" | "cc" | "cpp" | "cxx" | "C" | "c++" | "cp" | "CPP" | "m" | "mm" | "M" | "S" | "s");
                if language.is_none() && !known {
                    return None;
                }
                source = Some(a);
                preprocess.push(a.to_string());
                continue;
            }
        }
        if let Some(dir) = ["-I", "-iquote", "-isystem", "-idirafter"].into_iter().find_map(|flag| a.strip_prefix(flag)) {
            include_dirs.push(if dir.is_empty() { value? } else { dir }.to_string());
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
    Some(Compile { source: source.to_string(), output, debug, plain_asm, options, include_dirs, preprocess, dep, pch })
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
        "--target=", "--gcc-install-dir=", "-pedantic", "-ggdb", "-gdwarf", "-gline-", "-gno-", "-gstrict-dwarf", "-gcolumn-info",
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
        "-fapinotes", "-fsyntax-only", "-fdriver-only", "-fdiagnostics-absolute", "-fdeps", "-frandom-seed", "-funique-internal", "-fno-integrated-as", "-fuse-cuid",
    ];
    EXACT.contains(&a)
        || PREFIX.iter().any(|p| a.len() > p.len() && a.starts_with(p))
        || matches!(a.as_bytes(), [b'-', b'g' | b'O', b'0'..=b'9'])
        // `-Wp,`, `-Wa,` and `-Wl,` pass options on.
        || (a.starts_with("-W") && !a.contains(','))
        // Libraries, as `-framework`.
        || (a.len() > 2 && (a.starts_with("-l") || a.starts_with("-L")))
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
/// Only `<target_dir>` is remapped - workspace C/C++ files keep their real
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

/// Reads a file that preprocessing does not show.
fn reads_untracked_input(text: &[u8], forge: bool) -> bool {
    [&b"incbin"[..], b".include", b"#embed", b"pch_preprocess", b"#pragma clang module", b"#pragma GCC pch"]
        .iter()
        .any(|needle| match *needle {
            b".include" if forge => forge_cc::includes_assembly(text),
            needle => memchr::memmem::find(text, needle).is_some(),
        })
}

/// Can make a constant of the path of the source, or of a header, as the line
/// markers give it. In C++, `assert` of glibc 2.41 does.
fn names_its_path(text: &[u8]) -> bool {
    [&b"__builtin_FILE"[..], b"__builtin_source_location"].iter().any(|needle| memchr::memmem::find(text, needle).is_some())
}

// GAS directives can occur after labels and inside an inline asm string.
// A trailing identifier character, as in "x.included_ranges", instead
// makes this a longer name. Keep escaped operands and case variants opaque.
fn assembler_input(text: &[u8]) -> bool {
    let directive = |tail: &[u8], name: &[u8]| {
        tail.get(..name.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(name))
            && !tail.get(name.len()).is_some_and(|&b| is_ident_cont(b))
    };
    [b".i", b".I"].iter().any(|prefix| {
        memchr::memmem::find_iter(text, *prefix).any(|pos| {
            let tail = &text[pos + 1..];
            directive(tail, b"include") || directive(tail, b"incbin")
        })
    }) || memchr::memmem::find_iter(text, b"incbin").any(|pos| directive(&text[pos..], b"incbin"))
}

// Concatenate ordinary template literals as the compiler will. Bail out
// for computed templates, raw literals and escapes we cannot prove safe.
fn asm_template(text: &[u8], mut i: usize) -> Option<Vec<u8>> {
    let mut template = Vec::new();
    loop {
        if !skip_ws_and_comments(text, &mut i, None) || text.get(i) != Some(&b'"') {
            return None;
        }
        i += 1;
        loop {
            let b = *text.get(i)?;
            i += 1;
            match b {
                b'"' => break,
                b'\\' => {
                    let escaped = match text.get(i)? {
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        &c @ (b'"' | b'\\') => c,
                        _ => return None,
                    };
                    template.push(escaped);
                    i += 1;
                }
                b'\n' | b'\r' => return None,
                _ => template.push(b),
            }
        }
        if !skip_ws_and_comments(text, &mut i, None) {
            return None;
        }
        if matches!(text.get(i), Some(b')' | b':')) {
            if template.contains(&b'%') && !register_operands(&template, text, i) {
                return None;
            }
            return Some(template);
        }
    }
}

// Substitutions can supply a symbol or finish a directive. Only standalone
// register references are safe. Prove the constraints through the highest
// referenced operand, with one output and a list of register inputs. Never
// skip over the operand expressions in the outer scan (nested asm matters).
fn register_operands(template: &[u8], text: &[u8], mut i: usize) -> bool {
    let mut last = 0;
    for at in memchr::memchr_iter(b'%', template) {
        let tail = &template[at + 1..];
        let operand = tail.strip_prefix(b"w").unwrap_or(tail);
        let Some(digit @ b'0'..=b'9') = operand.first().copied() else { return false };
        if !matches!(template[..at].last(), Some(b' ' | b'\t' | b','))
            || !matches!(operand.get(1), None | Some(b' ' | b'\t' | b',' | b'\n' | b'\r'))
        {
            return false;
        }
        last = last.max(digit - b'0');
    }
    let take = |i: &mut usize, token: &[u8]| {
        if !skip_ws_and_comments(text, i, None) || !text[*i..].starts_with(token) {
            return false;
        }
        *i += token.len();
        true
    };
    if !take(&mut i, b":") || !(take(&mut i, b"\"=r\"") || take(&mut i, b"\"+r\"")) || !take(&mut i, b"(") {
        return false;
    }
    for n in 1..=last {
        // Only cross an unambiguous single identifier. Reject expressions,
        // concatenated constraints, additional outputs and other classes.
        if !skip_ws_and_comments(text, &mut i, None)
            || read_ident(text, &mut i).is_none()
            || !take(&mut i, b")")
            || !take(&mut i, if n == 1 { b":" } else { b"," })
            || !take(&mut i, b"\"r\"")
            || !take(&mut i, b"(")
        {
            return false;
        }
    }
    true
}

#[derive(Debug)]
enum KeyError {
    OpaqueInput,
    OpaqueAsm,
    UnverifiedInputs,
}

// Distinguish tokens from literal contents before interpreting any paths.
// Record physical line starts inside raw strings that resemble directives.
fn source_markers(text: &[u8]) -> Result<HashSet<usize>, KeyError> {
    let mut literal_lines = HashSet::new();
    if memchr::memmem::find(text, b"asm").is_none() && memchr::memmem::find(text, b"R\"").is_none()
    {
        return Ok(literal_lines);
    }
    let mut i = 0;
    while i < text.len() {
        if !skip_ws_and_comments(text, &mut i, None) {
            return Err(KeyError::OpaqueInput);
        }
        let Some(&b) = text.get(i) else { break };
        if b.is_ascii_digit() {
            i += 1;
            while i < text.len() {
                if text[i] == b'\'' && text.get(i + 1).is_some_and(|&c| is_ident_cont(c)) {
                    i += 2;
                } else if is_ident_cont(text[i]) || text[i] == b'.' {
                    i += 1;
                } else {
                    break;
                }
            }
            continue;
        }
        if matches!(b, b'"' | b'\'') {
            if skip_quoted_status(text, &mut i, b) != Some(true) {
                return Err(KeyError::OpaqueInput);
            }
            continue;
        }
        let start = i;
        let Some(ident) = read_ident(text, &mut i) else {
            i += 1;
            continue;
        };
        if matches!(ident, b"R" | b"u8R" | b"uR" | b"UR" | b"LR") && text.get(i) == Some(&b'"') {
            if start > 0 && matches!(text[start - 1], b'"' | b'\'' | b'$' | b'\\' | 128..=255) {
                return Err(KeyError::OpaqueInput);
            }
            let end = raw_string_end(text, i).ok_or(KeyError::OpaqueInput)?;
            literal_lines
                .extend(memchr::memmem::find_iter(&text[i..end], b"\n#").map(|p| i + p + 1));
            i = end;
            continue;
        }
        if !matches!(ident, b"asm" | b"__asm" | b"__asm__") {
            continue;
        }
        while skip_ws_and_comments(text, &mut i, None) && text.get(i) != Some(&b'(') {
            if !matches!(
                read_ident(text, &mut i),
                Some(
                    b"volatile"
                        | b"__volatile"
                        | b"__volatile__"
                        | b"inline"
                        | b"__inline"
                        | b"__inline__"
                        | b"goto"
                )
            ) {
                return Err(KeyError::OpaqueAsm);
            }
        }
        if text.get(i) != Some(&b'(') {
            return Err(KeyError::OpaqueAsm);
        }
        let template = asm_template(text, i + 1).ok_or(KeyError::OpaqueAsm)?;
        // Dialect selection and GAS macros can still build a directive.
        if assembler_input(&template)
            || template
                .iter()
                .any(|b| matches!(b, b'{' | b'}' | b'\\'))
            || assembler_macro(&template)
        {
            return Err(KeyError::OpaqueAsm);
        }
    }
    Ok(literal_lines)
}

fn assembler_macro(text: &[u8]) -> bool {
    memchr::memchr_iter(b'.', text).any(|pos| {
        [b"macro".as_slice(), b"altmacro", b"irp", b"irpc"]
            .iter()
            .any(|name| {
                let tail = &text[pos + 1..];
                tail.get(..name.len())
                    .is_some_and(|s| s.eq_ignore_ascii_case(name))
                    && !tail.get(name.len()).is_some_and(|&b| is_ident_cont(b))
            })
    })
}

#[cfg(test)]
fn opaque_source(text: &[u8]) -> bool {
    opaque_compiler_input(text, false) || source_markers(text).is_err()
}

fn opaque_compiler_input(text: &[u8], forge: bool) -> bool {
    assembler_input(text)
        || (!forge && memchr::memmem::find(text, b"__builtin_source_location").is_some())
        || [
            &b"#embed"[..],
            b"pch_preprocess",
            b"#pragma clang module",
            b"#pragma GCC pch",
        ]
        .iter()
        .any(|needle| memchr::memmem::find(text, needle).is_some())
}

// A direct hit bypasses preprocessing. A macro defined in a header may
// expand at another call site, and __BASE_FILE__ refers to the translation
// unit. Only share a direct entry when the spelling stays invariant.
fn local_direct_input(rec: &FileRecord, remaps: &[String]) -> bool {
    let Some(scan) = &rec.scan else {
        return false;
    };
    scan.file_at_call_site
        || (scan.has_line_directive && scan.uses_file_macro)
        || (scan.uses_file_macro
            && !rec.path.to_str().is_some_and(|path| {
                remaps.iter().any(|from| {
                    path.strip_prefix(from)
                        .is_some_and(|tail| tail.starts_with('/'))
                })
            }))
}

fn observes_file(text: &[u8]) -> bool {
    [&b"__builtin_FILE"[..], b"__FILE__", b"__BASE_FILE__"]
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
    has_line_directive: bool,
    /// The macros that name the file of an `#include`, as `AssertMacros.h` of
    /// macOS has one for its users. The directive does nothing when nothing
    /// else names the macro: see [`is_never_defined`].
    computed: Vec<String>,
    file_at_call_site: bool,
}

struct FileRecord {
    path: PathBuf,
    resolved: PathBuf,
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
    /// A file builtin can observe a path even when the object does not
    /// contain its full spelling (for example after constant folding).
    exact_only: bool,
    /// Direct lookup also needs to account for macros in raw headers.
    direct_exact_only: bool,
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
    /// The precompiled headers ([`Compile::pch`]) as they were read.
    pch: Vec<FileRecord>,
}

struct KeyEnv<'a> {
    identity: &'a str,
    driver: &'a str,
    prefixes: &'a [(String, &'static str)],
    remaps: &'a [String],
    cwd: &'a Path,
    /// The object is to be Forge's.
    forge: bool,
}

fn read_file_record(path: &Path, scan_direct: Option<bool>) -> Option<(FileRecord, Vec<u8>)> {
    let resolved = path.canonicalize().ok()?;
    let lmd = fs::symlink_metadata(path).ok()?;
    let is_symlink = lmd.file_type().is_symlink();
    let link_target = if is_symlink {
        let target = fs::read_link(path).ok()?;
        Some(target.to_str()?.to_string())
    } else {
        None
    };
    let mut file = store::open_nonblocking(path, false).ok()?;
    let id = store::FileIdentity::from_file(&file);
    let mut data = Vec::new();
    file.read_to_end(&mut data).ok()?;
    if store::FileIdentity::from_path(&resolved)? != id? {
        return None;
    }
    let sha = hash::hex_of(&data);
    let scan = scan_direct.and_then(|cpp| scan_direct_source(&data, cpp));
    Some((
        FileRecord {
            path: path.to_path_buf(),
            resolved,
            id,
            sha,
            is_symlink,
            link_target,
            scan,
        },
        data,
    ))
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
    key_inner(c, text, &KeyEnv { identity, driver, prefixes, remaps, cwd, forge: false }, false).ok()
}

fn key_inner(c: &Compile, text: &[u8], env: &KeyEnv<'_>, check_clock: bool) -> Result<Key, KeyError> {
    let literal_lines = if c.plain_asm || infer_language(c, env.driver) == Some("assembler-with-cpp") {
        if assembler_macro(text) {
            return Err(KeyError::OpaqueInput);
        }
        HashSet::new()
    } else {
        source_markers(text)?
    };
    if opaque_compiler_input(text, env.forge) {
        return Err(KeyError::OpaqueInput);
    }
    key_with_markers(c, text, env, check_clock, &literal_lines).ok_or(KeyError::UnverifiedInputs)
}

fn key_with_markers(
    c: &Compile, text: &[u8], env: &KeyEnv<'_>, check_clock: bool, literal_lines: &HashSet<usize>,
) -> Option<Key> {
    let KeyEnv { identity, driver, prefixes, remaps, cwd, .. } = *env;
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
    for settings in c.sdk_settings(cwd) {
        for h in [&mut *h_shared, &mut *h_exact] {
            h.field(b"sdk");
            h.field(&settings);
        }
    }
    // Clang preprocesses the header a precompiled one was built from, and
    // would compile with the precompiled one, whatever it holds.
    let mut pch = Vec::with_capacity(c.pch.len());
    for file in &c.pch {
        let (rec, _) = read_file_record(&cwd.join(file), None)?;
        for h in [&mut *h_shared, &mut *h_exact] {
            h.field(b"pch");
            h.field(rec.sha.as_bytes());
        }
        pch.push(rec);
    }
    // A physical line in a raw literal can look exactly like a line marker.
    // Keep the exact key when a raw literal contains a potential marker.
    let raw_lines = !literal_lines.is_empty();
    let mut body_shared: Option<Vec<u8>> = None;
    let mut pos = 0usize;
    for line in text.split_inclusive(|&b| b == b'\n') {
        match (!c.plain_asm && !literal_lines.contains(&pos))
            .then(|| line_marker(line))
            .flatten()
        {
            Some((before, raw_path, after)) => {
                let path = unescape(raw_path)?;
                let portable = if raw_lines {
                    Cow::Borrowed(path.as_str())
                } else {
                    shared(&path, prefixes)
                };
                if !raw_lines && portable.as_bytes() != raw_path {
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
    // (What the code does with a path can depend on all of it.)
    h_shared.field(body_shared.as_deref().filter(|_| !names_its_path(text)).unwrap_or(text));
    h_exact.field(text);
    let preprocess_sha = hash::hex_of(text);
    let mut file_records = Vec::new();
    let scan_direct = (check_clock && !c.plain_asm).then(|| cpp_raw_strings(c, driver));
    // The preprocessed key already includes the exact bytes of expanded
    // file names in the body. An unused macro in a header must not bind
    // the object to an unrelated target directory. Builtins remaining in
    // the token stream can still observe the original line markers.
    let exact_only = raw_lines
        || names_its_path(text)
        || observes_file(text)
        || c.options.iter().any(|opt| observes_file(opt.as_bytes()));
    let mut direct_exact_only = exact_only;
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
            direct_exact_only |= local_direct_input(&rec, remaps);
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
            direct_exact_only |= local_direct_input(&rec, remaps);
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
            let (rec, _) = read_file_record(f, None)?;
            if rec.sha != preprocess_sha {
                return None;
            }
            file_records.push(rec);
        }
    }
    let [h_shared, mut h_exact] = keys;
    if exact_only {
        h_exact.field("observable file v1");
        // The exact key already records cwd, options and every original
        // line marker. An automatic output-directory map can only change a
        // builtin when it covers an input name. Include unresolved names,
        // possible aliases and virtual names from #line conservatively.
        for prefix in remaps {
            let covered = |path: &Path| {
                path.starts_with(prefix)
                    || path.canonicalize().map_or(true, |p| p.starts_with(prefix))
            };
            if covered(cwd)
                || files.iter().any(|file| covered(file))
                || memchr::memmem::find(text, prefix.as_bytes()).is_some()
            {
                h_exact.field(prefix);
            }
        }
    }
    let exact = h_exact.hex();
    let shared = if exact_only {
        exact.clone()
    } else {
        h_shared.hex()
    };
    Some(Key {
        exact_only,
        direct_exact_only,
        shared,
        exact,
        files,
        file_records,
        preprocess_sha,
        moved,
        pch,
    })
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

/// A link can point elsewhere only during compilation. Both preprocessing
/// passes would see the original file. Record the links themselves and the
/// directories reached through them, once per spelling, before starting -c.
fn linked_inputs<'a>(key: &'a Key, cwd: &Path) -> Option<HashMap<&'a Path, store::FileIdentity>> {
    let mut identities = HashMap::new();
    for rec in &key.file_records {
        if rec.path == rec.resolved && !rec.is_symlink {
            continue;
        }
        // Check both spellings, including the directory containing the link.
        // Relative lookups start at the compiler's working directory.
        for input in [&rec.path, &rec.resolved] {
            for path in input.ancestors() {
                if identities.contains_key(path) {
                    break;
                }
                let md = fs::symlink_metadata(path).ok()?;
                identities.insert(path, store::FileIdentity::from_metadata(&md)?);
                if md.is_symlink() {
                    let target = path.parent()?.join(fs::read_link(path).ok()?);
                    // A second link hidden in the target would escape this walk.
                    if target.canonicalize().ok()? != target {
                        return None;
                    }
                }
                if path == cwd {
                    break;
                }
            }
        }
    }
    Some(identities)
}

#[derive(PartialEq, Eq)]
enum DirEntries {
    Missing,
    Present { dev: u64, ino: u64, entries: Vec<(OsString, store::FileIdentity)> },
}

/// Record each search directory before either compiler pass. A header tested
/// by `__has_include` can disappear without ever being read, and a directory
/// moved into place can have the same entry names and contain only old files.
struct SearchDirSnapshot<'a> {
    cwd: &'a Path,
    before: Option<Vec<DirEntries>>,
}

impl<'a> SearchDirSnapshot<'a> {
    fn capture(c: &Compile, cwd: &'a Path) -> Self {
        Self { cwd, before: read_search_dirs(c, cwd, None) }
    }
}

/// Ignore only the compiler's own outputs. Directory timestamps can also
/// change for short-lived temporaries. Any uncertainty forces another `-E`.
fn read_search_dirs(c: &Compile, cwd: &Path, started: Option<SystemTime>) -> Option<Vec<DirEntries>> {
    if c.plain_asm || c.include_dirs.iter().any(|dir| is_sysroot_dir_arg(dir)) {
        return None;
    }
    let output = cwd.join(&c.output);
    let dep = c.dep.as_ref().map(|d| cwd.join(&d.file));
    let read = |dir: &Path| {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => return Some(DirEntries::Missing),
            Err(_) => return None,
        };
        let dir_md = fs::metadata(dir).ok()?;
        let mut files = Vec::new();
        for entry in entries {
            let entry = entry.ok()?;
            let path = entry.path();
            if path == output || Some(&path) == dep.as_ref() {
                continue;
            }
            let md = entry.metadata().ok()?;
            if let Some(at) = started {
                // A sibling output can predate this compile by less than one
                // clock tick. Compare its full identity across both passes.
                // Actual inputs still get the stricter check in verify_inputs.
                // Keep the margin for whole-second clocks, directories and links.
                let old = if md.is_file() && md.ctime_nsec() != 0 {
                    store::changed(&md)? < at
                } else {
                    store::settled(&md, at)
                };
                if !old || md.modified().ok()? >= at {
                    return None;
                }
            }
            files.push((entry.file_name(), store::FileIdentity::from_metadata(&md)?));
        }
        files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Some(DirEntries::Present { dev: dir_md.dev(), ino: dir_md.ino(), entries: files })
    };
    std::iter::once(read(cwd)).chain(c.include_dirs.iter().map(|dir| read(&cwd.join(dir)))).collect()
}

fn search_dirs_unchanged(c: &Compile, dirs: &SearchDirSnapshot<'_>, started: SystemTime) -> bool {
    let Some(before) = &dirs.before else { return false };
    read_search_dirs(c, dirs.cwd, Some(started)).as_ref() == Some(before)
}

/// A restored object was keyed by this very preprocessing pass. No compiler
/// searched for headers again, and the staged object may already be in cwd.
fn inputs_unchanged(compiler: &Path, remap_flags: &[String], c: &Compile, key: &Key, started: SystemTime) -> bool {
    verify_inputs(compiler, remap_flags, c, key, started, None)
}

/// Verifies that no input file changed between preprocessing and compilation.
///
/// For files already settled before `started`, matching `FileIdentity` proves
/// no modification occurred without extra reads. For freshly created or copied
/// inputs (such as files copied into `OUT_DIR` by a build script moments before
/// compiling), verifies identical `FileIdentity` and content hash plus a single
/// `-E` re-check against `key.preprocess_sha`.
fn verify_inputs(
    compiler: &Path,
    remap_flags: &[String],
    c: &Compile,
    key: &Key,
    started: SystemTime,
    compiled_in: Option<&SearchDirSnapshot<'_>>,
) -> bool {
    if c.plain_asm && (key.file_records.len() != 1 || key.file_records[0].sha != key.preprocess_sha) {
        return false;
    }
    for rec in &key.pch {
        let (Some(before), after) = (rec.id, store::FileIdentity::from_path(&rec.path)) else { return false };
        if after != Some(before) || !before.settled(started) && fs::read(&rec.path).map_or(true, |bytes| hash::hex_of(&bytes) != rec.sha) {
            return false;
        }
    }
    if key.file_records.is_empty() {
        return key.files.iter().all(|f| fs::metadata(f).is_ok_and(|md| store::settled(&md, started)));
    }
    // A link (including a parent directory) can switch to an old, settled
    // file after -E but before the first stat. Reproduce the token stream
    // and check the resolution on both sides of that verification.
    let mut recheck = false;
    let current = if compiled_in.is_none() { std::env::current_dir().ok() } else { None };
    let cwd = compiled_in.map(|dirs| dirs.cwd).or(current.as_deref());
    let mut parents = HashSet::new();
    for rec in &key.file_records {
        let Some(before_id) = rec.id else { return false };
        let Some(after_id) = store::FileIdentity::from_path(&rec.path) else { return false };
        if after_id != before_id || rec.path.canonicalize().ok().as_ref() != Some(&rec.resolved) {
            return false;
        }
        // A replaced parent may already be canonical, with an old leaf.
        // Stop at the compiler's working directory. Relative lookups
        // start there, and creating a sibling object changes its timestamps
        // without changing the identity of any input below it.
        recheck = recheck
            || rec.is_symlink
            || rec.resolved != rec.path
            || rec.path.ancestors().skip(1).take_while(|dir| Some(*dir) != cwd).any(|dir| {
                parents.insert(dir)
                    && !fs::symlink_metadata(dir).is_ok_and(|md| {
                        md.is_dir()
                            && store::settled(&md, started)
                            && md.modified().is_ok_and(|mtime| mtime < started)
                    })
            });
        if !before_id.settled(started) {
            recheck = true;
            let Ok(after_bytes) = fs::read(&rec.path) else { return false };
            if hash::hex_of(&after_bytes) != rec.sha {
                return false;
            }
        }
    }
    if !recheck && !c.plain_asm && !key.preprocess_sha.is_empty() && let Some(dirs) = compiled_in {
        recheck = !search_dirs_unchanged(c, dirs, started);
    }
    if recheck && !c.plain_asm {
        // A module key has no preprocessing pass against which to compare.
        if key.preprocess_sha.is_empty() {
            return false;
        }
        let mut cmd = forge_cc::compiler_command(compiler);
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
        return key.file_records.iter().all(|rec| {
            rec.path.canonicalize().ok().as_ref() == Some(&rec.resolved)
                && store::FileIdentity::from_path(&rec.path) == rec.id
        });
    }
    true
}

/// Where the compiler behind a name would have been found without the
/// aliases.
pub(super) fn real_compiler(driver: &OsStr) -> Option<PathBuf> {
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
    run_compiler(&compiler, driver, args)
}

/// Runs `compiler`, which a build script called `driver`.
fn run_compiler(compiler: &Path, driver: &OsStr, args: &[OsString]) -> u8 {
    let native = forge_cc::native_lto(driver, args);
    let args = native.as_deref().unwrap_or(args);
    let rejection = match cached(compiler, driver, args) {
        Ok(status) => return status,
        Err(reason) => reason,
    };
    if explaining()
        && let Some((kind, source, detail)) = bypass_event(args, rejection)
    {
        log(kind, source, SystemTime::now(), &detail);
    }
    let error = Command::new(compiler).args(args).exec();
    eprintln!("forge: cannot run {}: {error}", compiler.display());
    127
}

/// What the store says of a preprocessed source.
enum Found<'a> {
    /// The object is in its place. What the compiler said.
    Hit(Vec<u8>),
    Miss(Key),
    /// An opaque assembly template prevents reuse. Keep the IR only to
    /// explain why the source goes to the original compiler.
    DiagnoseAsm(&'a forge_cc::Job),
}

const UNKNOWN_COMPILER: &str = "unknown compiler";

enum Fallback {
    NativeCache,
    Uncached,
}

// The first version query runs while preparing the job. A changed driver
// or an incomplete identity must also bypass the native cache on fallback.
fn try_forge(
    compiler: &Path,
    driver: &OsStr,
    root: &Path,
    prepare: impl FnOnce() -> Option<forge_cc::Job>,
) -> Result<u8, Fallback> {
    let before = store::FileIdentity::from_path(compiler).ok_or(Fallback::Uncached)?;
    let job = prepare();
    if store::FileIdentity::from_path(compiler) != Some(before) {
        return Err(Fallback::Uncached);
    }
    let job = job.ok_or(Fallback::NativeCache)?;
    cached_in(&job.clang, driver, &job.args, Some(&job), root).map_err(|why| {
        job.abandoned();
        if why == UNKNOWN_COMPILER { Fallback::Uncached } else { Fallback::NativeCache }
    })
}

/// An error explains why the original compiler command must run.
fn cached(compiler: &Path, driver: &OsStr, args: &[OsString]) -> Result<u8, &'static str> {
    let root = PathBuf::from(
        std::env::var_os(STORE)
            .filter(|v| !v.is_empty())
            .ok_or("cache disabled")?,
    );
    match try_forge(compiler, driver, &root, || forge_cc::Job::new(compiler, driver, args)) {
        Ok(status) => Ok(status),
        Err(Fallback::Uncached) => Err(UNKNOWN_COMPILER),
        Err(Fallback::NativeCache) if forge_cc::leaves_uncached(driver, args) => Err("compiler mode"),
        Err(Fallback::NativeCache) => cached_in(compiler, driver, args, None, &root),
    }
}

fn cached_in(compiler: &Path, driver: &OsStr, args: &[OsString], forge: Option<&forge_cc::Job>, root: &Path) -> Result<u8, &'static str> {
    let started = SystemTime::now();
    let c = parse(args).ok_or("unsupported arguments")?;
    // Colors and the width of a terminal are the compiler's business.
    if (forge.is_none() && std::io::stderr().is_terminal()) || OPAQUE_ENV.iter().any(|v| std::env::var_os(v).is_some()) {
        return Err("terminal or compiler environment");
    }
    let cwd = std::env::current_dir().map_err(|_| "unknown working directory")?;
    let output = cwd.join(&c.output);
    // Not a device, a link to somewhere else or a missing directory.
    if !output.parent().ok_or("unsafe output")?.is_dir()
        || fs::symlink_metadata(&output).is_ok_and(|md| !md.is_file())
    {
        return Err("unsafe output");
    }
    if !c.plain_asm && c.options.iter().any(|o| names_the_clock(o.as_bytes())) {
        return Err("time macro");
    }
    let info = compiler_info(compiler, forge.is_some()).ok_or(UNKNOWN_COMPILER)?;
    let remaps = if info.file_prefix_map && !has_prefix_map_arg(args) && !has_coverage_or_profile_arg(args) {
        current_target_prefix_maps()
    } else {
        Vec::new()
    };
    let target_dir = current_target_dir();
    let prefixes = prefixes(&cwd, c.debug, &remaps);
    let driver_str = driver.to_str().ok_or("unknown driver")?;
    let store = Store::new(root).without_exdev_note();

    // Direct mode: avoid spawning `<compiler> -E` on repeated cache hits.
    let direct_keys = if !c.plain_asm {
        compute_direct_keys(&c, &info.identity, driver_str, &prefixes, &remaps, &cwd)
    } else {
        None
    };
    let direct_keys = match forge {
        Some(job) => job.direct_keys(direct_keys, &store, &c, target_dir.as_deref(), &cwd).ok_or("compiler fallback")?,
        None => direct_keys,
    };
    if let Some(dk) = &direct_keys
        && let Some(stderr) = try_direct_hit(&store, dk, &c, &output, target_dir.as_deref(), &cwd, started)
    {
        log("cc-hit", &c.source, started, "direct");
        let _ = std::io::stderr().write_all(&stderr);
        return Ok(0);
    }

    if let Some(job) = forge
        && remaps.is_empty()
        && job.clang.as_os_str() == compiler.as_os_str()
        && forge_cc::standalone_driver(compiler)
    {
        if let Some(result) = job.precompiled(&store, root, &c, &info, driver_str, &cwd) {
            return result;
        }
        #[cfg(target_os = "linux")]
        if let Some(direct) = direct_keys.as_ref() {
            let frontend = forge_cc::frontend::Frontend {
                job, c: &c, store: &store, info: &info, driver: driver_str, direct, cwd: &cwd, output: &output,
            };
            if let Some(result) = frontend.run() {
                return result;
            }
        }
    }
    let search_dirs = SearchDirSnapshot::capture(&c, &cwd);
    let remap_flags = prefix_map_flags(&remaps);
    let look_up = || -> Result<Found<'_>, &'static str> {
        let text = if c.plain_asm {
            fs::read(cwd.join(&c.source)).map_err(|_| "unreadable assembly")?
        } else {
            let mut cmd = forge_cc::compiler_command(compiler);
            cmd.args(&remap_flags)
                .args(preprocess_command_args(&c, info.date_time_warning))
                .stdin(Stdio::null());
            if !info.date_time_warning {
                cmd.stderr(Stdio::null());
            }
            let out = crate::child::output(&mut cmd).map_err(|_| "compiler launch failed")?;
            if !out.status.success() {
                return Err("preprocessing failed");
            }
            if info.date_time_warning && stderr_has_date_time_warning(&out.stderr) {
                return Err("time macro");
            }
            out.stdout
        };
        let env = KeyEnv { identity: &info.identity, driver: driver_str, prefixes: &prefixes, remaps: &remaps, cwd: &cwd, forge: forge.is_some() };
        let mut key = match (key_inner(&c, &text, &env, !c.plain_asm), forge) {
            (Ok(key), _) => key,
            (Err(KeyError::OpaqueAsm), Some(job)) if forge_cc::reporting_fallbacks() => return Ok(Found::DiagnoseAsm(job)),
            (Err(KeyError::OpaqueInput | KeyError::OpaqueAsm), _) => return Err("opaque input"),
            (Err(KeyError::UnverifiedInputs), _) => return Err("unverified inputs"),
        };
        drop(text);
        if let Some(job) = forge {
            job.salt_key(&mut key);
        }
        for (k, is_shared) in [(&key.shared, true), (&key.exact, false)] {
            if is_shared && key.exact_only {
                continue;
            }
            if let Some(stderr) = restore(&store, k, is_shared, &output, target_dir.as_deref(), || {
                inputs_unchanged(compiler, &remap_flags, &c, &key, started)
            }) {
                if let Some(dk) = &direct_keys {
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
                        &cwd,
                        started,
                    );
                }
                return Ok(Found::Hit(stderr));
            }
        }
        Ok(Found::Miss(key))
    };
    let ahead = forge.and_then(|job| job.ahead(&c, &remap_flags, &output, &cwd, started));
    let (found, ir) = match &ahead {
        None => (look_up(), None),
        Some(ahead) => {
            let look_up = || {
                let found = look_up();
                match &found {
                    // What the next build's direct mode needs takes another
                    // run of the compiler: now, while Clang works.
                    Ok(Found::Miss(key)) if ahead.is_wanted(&store, key) => {
                        if direct_keys.is_some() {
                            info.system_dirs(compiler, &c, driver_str);
                        }
                    }
                    Ok(Found::DiagnoseAsm(_)) => {}
                    _ => ahead.cancel(),
                }
                found
            };
            forge::ir::threads::join(look_up, || ahead.run())
        }
    };
    let key = match found? {
        Found::Hit(stderr) => {
            log("cc-hit", &c.source, started, if c.plain_asm { "assembly" } else { "preprocessed" });
            let _ = std::io::stderr().write_all(&stderr);
            return Ok(0);
        }
        Found::Miss(key) => key,
        Found::DiagnoseAsm(job) => {
            drop(ahead);
            job.diagnose_asm(&c, &remap_flags, ir);
            return Err("opaque input");
        }
    };

    if let Some(job) = forge {
        let ir = ir.filter(|ir| ahead.as_ref().is_some_and(|ahead| ahead.read_the_files_of(&key, ir)));
        // (After a timeout, this process becomes the C compiler's.)
        drop(ahead);
        let miss = forge_cc::Miss {
            store: &store, c: &c, key: &key, direct: direct_keys.as_ref(), info: &info, driver: driver_str,
            remap_flags: &remap_flags, prefixes: &prefixes, output: &output, search_dirs,
        };
        return job.miss(&miss, ir).ok_or("compiler fallback");
    }

    let links = linked_inputs(&key, &cwd);
    let before = written(&output);
    let clock = Instant::now();
    let mut cmd = forge_cc::compiler_command(compiler);
    cmd.args(&remap_flags).args(args).stdin(Stdio::inherit());
    let out = crate::child::output(&mut cmd).map_err(|_| "compiler launch failed")?;
    let _ = std::io::stdout().write_all(&out.stdout);
    let _ = std::io::stderr().write_all(&out.stderr);
    log("cc-miss", &c.source, started, activity(&c.source, args));
    if !out.status.success() {
        use std::os::unix::process::ExitStatusExt;
        return Ok(out
            .status
            .code()
            .unwrap_or_else(|| 128 + out.status.signal().unwrap_or(1)) as u8);
    }
    // The compiler read the files again after they were preprocessed.
    let unchanged = links.is_some_and(|before| {
        before.into_iter().all(|(path, id)| {
            fs::symlink_metadata(path)
                .ok()
                .and_then(|md| store::FileIdentity::from_metadata(&md))
                == Some(id)
        })
    }) && verify_inputs(compiler, &remap_flags, &c, &key, started, Some(&search_dirs));
    // An object that was there already is not this compilation's.
    let new = written(&output).is_some_and(|now| Some(now) != before);
    if out.stdout.is_empty() && unchanged && new
        && let Some((stored_key, is_shared)) = save(&store, &key, &prefixes, &output, &out.stderr, clock.elapsed().as_millis() as u64, false)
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
            &cwd,
            started,
        );
    }
    Ok(0)
}

fn restore(
    store: &Store,
    key: &str,
    expand_target: bool,
    output: &Path,
    target_dir: Option<&str>,
    verify: impl Fn() -> bool,
) -> Option<Vec<u8>> {
    store.manifests(key).find_map(|(path, m)| {
        let [object] = m.outputs.as_slice() else { return None };
        let raw_stderr = store.read_replay(&m.stderr).ok()?;
        let stderr = if expand_target {
            expand_target_bytes(&raw_stderr, target_dir)?.into_owned()
        } else {
            raw_stderr
        };
        let staged = store
            .stage_output_with_policy(object, output.to_owned(), &mut Vec::new(), store::RestorePolicy::NoHardlink, None)
            .ok()?;
        if !verify() {
            return None;
        }
        let (_, method) = staged.publish().ok()?;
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

/// `local`: the object is for this worktree only, whatever its bytes say.
fn save<'a>(
    store: &Store,
    key: &'a Key,
    prefixes: &[(String, &str)],
    output: &Path,
    stderr: &[u8],
    ms: u64,
    local: bool,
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
    let object_local = local || key.exact_only || object_contains_any(&object, &needles);
    let (stored_key, stored_stderr, is_shared) = if object_local {
        (key.exact.as_str(), Cow::Borrowed(stderr), false)
    } else if let Some(norm_stderr) = normalize_target_bytes(stderr, prefixes) {
        (key.shared.as_str(), norm_stderr, true)
    } else {
        (key.exact.as_str(), Cow::Borrowed(stderr), false)
    };
    save_object(store, stored_key, output, object, &stored_stderr, ms)?;
    Some((stored_key, is_shared))
}

fn save_object(store: &Store, stored_key: &str, output: &Path, object: Vec<u8>, stderr: &[u8], ms: u64) -> Option<()> {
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
        stderr: store.ingest_replay(stderr).ok()?,
        ..Manifest::default()
    };
    store.write_manifest(stored_key, &sha, &manifest).ok()?;
    store.log_stat("put", size, ms, method);
    Some(())
}

// ---------------------------------------------------------------------------
// Direct mode (manifest lookup, C/C++ include scanner, shadowing protection)
// ---------------------------------------------------------------------------

struct DirectKeys {
    shared: String,
    exact: String,
    source_sha: String,
    /// The hashes of the precompiled headers ([`Compile::pch`]) in the keys.
    pch: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectIncluded {
    sha: String,
    is_symlink: bool,
    path: String,
    /// Canonical path, normalized like the spelling in the depfile.
    resolved: String,
    /// Files with the same (dev, ino) share a group, including hard links.
    group: u32,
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
    let spliced = splice_continuations(s.as_bytes());
    let bytes = spliced.as_ref();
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
            "-D" | "-U" | "-include" | "-include-pch" | "-isysroot" | "--sysroot" | "-target" | "-arch" | "-x" => {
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
    let pch: Vec<String> = c.pch.iter().map(|file| Some(hash::hex_of(&fs::read(cwd.join(file)).ok()?))).collect::<Option<_>>()?;
    for sha in &pch {
        both(b"pch");
        both(sha.as_bytes());
    }
    for settings in c.sdk_settings(cwd) {
        both(b"sdk");
        both(&settings);
    }
    let [h_shared, h_exact] = &mut keys;
    for prefix in remaps {
        h_exact.field(prefix);
    }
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
    Some(DirectKeys { shared: h_shared.hex(), exact: h_exact.hex(), source_sha, pch })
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

// Version 5 did not record parent symlinks or file aliasing.
fn parse_direct_manifest(text: &str) -> Option<Vec<DirectEntry>> {
    let mut lines = text.lines();
    if lines.next()? != "forge-direct\t6" {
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
                    let group = parts.next()?.parse().ok()?;
                    let resolved = store::unesc(parts.next()?);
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
                        resolved,
                        group,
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

    let mut out = String::from("forge-direct\t6\n");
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
            let kind = if inc.is_symlink { 'l' } else { 'f' };
            let _ = write!(out, "inc\t{}\t{kind}\t{}\t{}\t{}", inc.sha, inc.group, store::esc(&inc.resolved), store::esc(&inc.path));
            if inc.is_symlink {
                out.push('\t');
                if let Some(target) = &inc.link_target {
                    out.push_str(&store::esc(target));
                }
            } else if let Some(id) = &inc.settled_id {
                out.push('\t');
                out.push_str(&format_file_id(id));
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

/// Whether a precompiled header is next to `path` (gcc reads one in the place
/// of an `#include`), other than those of `keyed` ([`Compile::keyed_pch`]),
/// whose bytes are in the keys.
fn has_precompiled_sibling(path: &Path, keyed: &[PathBuf]) -> bool {
    let Some(s) = path.to_str() else { return true };
    let mut buf = String::with_capacity(s.len() + 4);
    buf.push_str(s);
    for ext in [".gch", ".pch"] {
        buf.truncate(s.len());
        buf.push_str(ext);
        let sibling = Path::new(&buf);
        if !path_is_absent(sibling) && (keyed.is_empty() || sibling.canonicalize().is_ok_and(|real| !keyed.contains(&real))) {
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

// Number groups in manifest order. Repeating that order at lookup preserves
// both aliasing and distinctness without pinning a cache to one filesystem.
fn inode_group(groups: &mut HashMap<(u64, u64), u32>, inode: (u64, u64)) -> Option<u32> {
    let next = u32::try_from(groups.len()).ok()?;
    Some(*groups.entry(inode).or_insert(next))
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
    let keyed = c.keyed_pch(cwd);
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
        if !path_is_absent(&resolved) || has_precompiled_sibling(&resolved, &keyed) {
            return None;
        }
    }
    for p in &entry.present {
        let resolved = resolve_path(p)?;
        if !fs::metadata(&resolved).is_ok_and(|md| md.is_file()) || has_precompiled_sibling(&resolved, &keyed) {
            return None;
        }
    }
    let mut file_groups = HashMap::with_capacity(entry.included.len());
    for inc in &entry.included {
        let resolved = resolve_path(&inc.path)?;
        let lmd = fs::symlink_metadata(&resolved).ok()?;
        if lmd.file_type().is_symlink() != inc.is_symlink || resolved.canonicalize().ok()? != resolve_path(&inc.resolved)? {
            return None;
        }
        let md = if inc.is_symlink {
            let expected = resolve_path(inc.link_target.as_deref()?)?;
            let actual = fs::read_link(&resolved).ok()?;
            if actual != expected {
                return None;
            }
            fs::metadata(&resolved).ok()?
        } else {
            lmd
        };
        // Check before both fast paths: identical bytes are insufficient
        // when #pragma once would count a formerly distinct header once.
        if !md.is_file() || inode_group(&mut file_groups, (md.dev(), md.ino()))? != inc.group {
            return None;
        }
        if resolved == source_path {
            if source_sha != inc.sha {
                return None;
            }
            continue;
        }
        if has_precompiled_sibling(&resolved, &keyed) {
            return None;
        }
        if !inc.is_symlink
            && let Some(expected_id) = inc.settled_id
            && let Some(actual_id) = store::FileIdentity::from_metadata(&md)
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
            if let Some(stderr) = restore(
                store,
                &entry.object_key,
                entry.object_shared,
                output,
                target_dir,
                || true,
            ) {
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

/// Return the backslash and the byte just past its line ending.
fn continuation(bytes: &[u8], mut pos: usize) -> Option<(usize, usize)> {
    while let Some(off) = memchr::memchr(b'\\', &bytes[pos..]) {
        let slash = pos + off;
        pos = slash + 1;
        while pos < bytes.len() && is_horiz_space(bytes[pos]) {
            pos += 1;
        }
        if pos < bytes.len() && is_line_break(bytes[pos]) {
            let pair = bytes[pos] == b'\r' && bytes.get(pos + 1) == Some(&b'\n');
            return Some((slash, pos + 1 + usize::from(pair)));
        }
    }
    None
}

fn has_line_continuation(bytes: &[u8]) -> bool {
    continuation(bytes, 0).is_some()
}

/// Copy contiguous runs once, and only allocate on the first splice.
fn splice_continuations(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !has_line_continuation(bytes) {
        return Cow::Borrowed(bytes);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut start = 0;
    while let Some((slash, end)) = continuation(bytes, start) {
        out.extend_from_slice(&bytes[start..slash]);
        start = end;
    }
    out.extend_from_slice(&bytes[start..]);
    Cow::Owned(out)
}

/// A backslash followed by LF-CR joins different tokens in Clang and GCC.
/// Do not conflate this with adjacent CR-LF lines in a Windows header.
fn ambiguous_splice(bytes: &[u8]) -> bool {
    memchr::memmem::find_iter(bytes, b"\n\r").any(|pos| {
        let mut i = pos;
        while i != 0 && is_horiz_space(bytes[i - 1]) {
            i -= 1;
        }
        i != 0 && bytes[i - 1] == b'\\'
    })
}

// A splice can create a paste even in a file that already contains other
// pastes. Removing continuations preserves every preexisting occurrence.
fn splice_forms_paste(raw: &[u8], spliced: &[u8]) -> bool {
    [b"##".as_slice(), b"%:%:"].into_iter().any(|token| {
        let count = |s: &[u8]| memchr::memchr_iter(token[0], s).filter(|&i| s[i..].starts_with(token)).count();
        count(spliced) != count(raw)
    })
}

#[test]
fn splice_bytes_before_scanning_header_names() {
    for pad in ["", " ", "\t", " \x0b\x0c\t"] {
        for sep in ["\n", "\r", "\r\n"] {
            let input = format!("#if __has_inc\\{pad}{sep}lude(\"data.h\")\n#endif\n");
            let scan = scan_source_for_direct(input.as_bytes()).unwrap();
            assert_eq!(scan.directives.len(), 1);
            assert_eq!(scan.directives[0].name, "data.h");
            let paste = format!("#define JOIN(x,y) x ## y\n#define CAT(a,b) a #\\{pad}{sep}# b\n");
            assert!(scan_source_for_direct(paste.as_bytes()).is_none());
        }
        // Clang consumes both characters, GCC only the LF. A scan that
        // misses the joined token must never justify a direct cache hit.
        let input = format!("#if __has_inc\\{pad}\n\rlude(\"data.h\")\n#endif\n");
        assert!(scan_source_for_direct(input.as_bytes()).is_none());
    }
    let raw = b"abc\\x \\   x \\z\\ ";
    assert!(matches!(splice_continuations(raw), Cow::Borrowed(_)));
    assert_eq!(splice_continuations(b"\\\naa\\\r\\x\\\\\r\nend\\\n").as_ref(), b"aa\\x\\end");
    assert!(scan_source_for_direct(b"#define x \\\r\n 1\r\n\r\n").is_some());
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

#[test]
fn literal_separator_scans_keep_both_candidates_and_fail_closed_elsewhere() {
    let source = br"#if __has_include(<Api\Headers.h>)
#include_next <Api\Headers.h>
#endif
";
    assert!(scan_source_for_direct(source).is_none());
    let scan = scan_headers(source, true).unwrap();
    assert_eq!(scan.directives.len(), 4);
    for name in [r"Api\Headers.h", "Api/Headers.h"] {
        for next in [false, true] {
            assert!(scan.directives.contains(&IncludeDirective {
                kind: IncludeKind::Angle,
                next,
                name: name.to_owned(),
            }));
        }
    }
    for opaque in [
        r#"#include "Api\Headers.h""#,
        r"#include <Api\u1234.h>",
        r"#include <Api\U00000061.h>",
        r"#include <Api\\Headers.h>",
        r"#include <Api\X\Headers.h>",
        r"#include <Api\..\Headers.h>",
        r"#include <Api\Headers.h\>",
        r"#include <Api\Headers.h/*>",
        r"#include <Api\Hdr'h>",
        r"#include <Api\@Hdr.h>",
        r"#include <Api\8.h>",
        r"#include <Api\..>",
        r"#include <\Headers.h>",
    ] {
        assert!(scan_headers(opaque.as_bytes(), true).is_none(), "{opaque}");
    }
}

// Some system-specific branches contain <Directory\File.h>. Only allow
// one separator between simple components, with no possible escape,
// universal character name, traversal or disagreement on the closing '>'.
fn portable_angle_name(raw: &[u8]) -> bool {
    let Some((dir, file)) = std::str::from_utf8(raw)
        .ok()
        .and_then(|s| s.split_once('\\'))
    else {
        return false;
    };
    let Some((stem, ext)) = file.split_once('.') else {
        return false;
    };
    [dir, stem, ext].iter().all(|part| {
        part.as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    }) && !b"abefnrtuvxUN".contains(&file.as_bytes()[0])
}

fn parse_header_name(
    s: &[u8],
    i: &mut usize,
    both_separators: bool,
) -> Option<(IncludeKind, String)> {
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
    if (memchr::memchr(b'\\', raw).is_some()
        && !(both_separators && kind == IncludeKind::Angle && portable_angle_name(raw)))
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

/// Candidate paths that could shadow a previous inclusion or change a
/// __has_include result in a standalone Hub unit. The compiler depfile
/// already accounts for the bytes of headers that were actually included.
pub(crate) fn hub_header_candidates(source: &Path, generated: &Path, base: &Path) -> Option<Vec<PathBuf>> {
    let bytes = fs::read(source).ok()?;
    // Hub keys include the absolute source path, so path builtins in
    // external headers (such as glibc's assert.h) are safe here.
    // Match the assembler directive as a token. Foundation headers
    // also use property names such as .includesApproximationPhrase.
    if reads_untracked_input(&splice_continuations(&bytes), true) {
        return None;
    }
    // External headers can contain assembly too. Limit the search for
    // shadowing project includes to the project's own sources.
    if !source.starts_with(base) {
        return Some(Vec::new());
    }
    let scan = scan_direct_source(&bytes, false)?;
    if !scan.computed.is_empty() {
        return None;
    }
    let mut paths = Vec::new();
    for d in scan.directives {
        if d.next {
            return None;
        }
        let name = Path::new(&d.name);
        if name.is_absolute() {
            paths.push(name.to_owned());
            continue;
        }
        if d.kind == IncludeKind::Quote {
            paths.push(source.parent()?.join(name));
        }
        paths.push(generated.join(name));
        for &key in DIRECT_INCLUDE_ENV {
            if let Some(value) = std::env::var_os(key) {
                paths.extend(std::env::split_paths(&value).map(|p| p.join(name)));
            }
        }
    }
    Some(paths)
}

fn cpp_raw_strings(c: &Compile, driver: &str) -> bool {
    infer_language(c, driver) == Some("c++")
        && !c.options.iter().any(|arg| {
            matches!(arg.as_str(), "-ansi" | "-trigraphs" | "-traditional-cpp")
                || arg.starts_with("-finput-charset")
                || arg
                    .strip_prefix("-std=")
                    .or_else(|| arg.strip_prefix("--std="))
                    .is_some_and(|s| matches!(s, "c++98" | "gnu++98" | "c++03" | "gnu++03"))
        })
}

/// The opening quote is at i. A d-char is from the basic character set,
/// excluding whitespace, parentheses and backslash. Reject extensions.
fn raw_string_end(s: &[u8], i: usize) -> Option<usize> {
    let rest = &s[i + 1..];
    let len = rest.iter().take(17).position(|&b| b == b'(')?;
    let delimiter = &rest[..len];
    if !delimiter
        .iter()
        .all(|&b| b.is_ascii_graphic() && !matches!(b, b'(' | b')' | b'\\' | b'$' | b'@' | b'\x60'))
    {
        return None;
    }
    let body = i + len + 2;
    let mut end = [0u8; 18];
    end[0] = b')';
    end[1..1 + len].copy_from_slice(delimiter);
    end[len + 1] = b'"';
    let pos = memchr::memmem::find(&s[body..], &end[..len + 2])?;
    Some(body + pos + len + 2)
}

fn scan_source_for_direct(bytes: &[u8]) -> Option<FileScan> {
    scan_headers(bytes, false)
}

/// Scans a C/C++ source or header file for `#include`, `#include_next`,
/// `#import`, `__has_include`, `__has_include_next`, and path/time-sensitive
/// macros. Returns `None` if anything opaque is encountered.
fn scan_direct_source(bytes: &[u8], cpp: bool) -> Option<FileScan> {
    scan_headers_inner(bytes, false, cpp)
}

fn scan_headers(bytes: &[u8], both_separators: bool) -> Option<FileScan> {
    scan_headers_inner(bytes, both_separators, false)
}

fn scan_headers_inner(bytes: &[u8], both_separators: bool, cpp: bool) -> Option<FileScan> {
    let parse_header_name = |s: &[u8], i: &mut usize| parse_header_name(s, i, both_separators);
    if memchr::memchr(0, bytes).is_some()
        || bytes.starts_with(&[0xFE, 0xFF])
        || bytes.starts_with(&[0xFF, 0xFE])
        || has_trigraph(bytes)
    {
        return None;
    }
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let spliced = splice_continuations(bytes);
    if matches!(spliced, Cow::Owned(_)) && (ambiguous_splice(bytes) || has_trigraph(&spliced) || splice_forms_paste(bytes, &spliced)) {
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
    let mut has_line_directive = false;
    let mut computed: Vec<String> = Vec::new();
    let mut raw_literal = false;
    let mut defined: HashSet<&[u8]> = HashSet::new();
    let mut file_macros = HashSet::new();
    let mut file_at_call_site = false;
    let mut in_directive = false;

    while i < s.len() {
        let b = s[i];
        if is_line_break(b) {
            i += if b == b'\r' && s.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
            at_line_start = true;
            in_if_directive = false;
            in_directive = false;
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
            // A block comment can span physical lines without ending a directive.
            in_directive = true;
            at_line_start = false;
            i += 1;
            if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                return None;
            }
            if s.get(i).is_some_and(|&c| c >= 0x80 || c == b'\\') {
                return None;
            }
            let Some(kw) = read_ident(s, &mut i) else {
                // GNU line markers start with the line number instead of "line".
                has_line_directive |= s.get(i).is_some_and(u8::is_ascii_digit);
                continue;
            };
            match kw {
                b"include" | b"include_next" | b"import" => {
                    if !skip_horiz_and_comments(s, &mut i, Some(&mut non_code_ranges)) {
                        return None;
                    }
                    match read_ident(s, &mut i) {
                        // (Not those the compiler defines.)
                        Some(name) if name.starts_with(b"__") => return None,
                        Some(name) => computed.push(std::str::from_utf8(name).ok()?.to_string()),
                        None => {
                            let (kind, name) = parse_header_name(s, &mut i)?;
                            directives.push(IncludeDirective { kind, next: kw == b"include_next", name });
                        }
                    }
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
                        defined.insert(name);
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
                    let mut line = &s[line_start..i];
                    // A comment that closes at the end of the line is the same
                    // to who reads the line raw.
                    if let Some(at) = memchr::memmem::find(line, b"/*")
                        && memchr::memmem::find(&line[at + 2..], b"*/").is_some_and(|end| line[at + end + 4..].iter().all(|&b| is_horiz_space(b)))
                    {
                        non_code_ranges.push((line_start + at, i));
                        line = &line[..at];
                    }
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
                b"line" => has_line_directive = true,
                b"else" | b"endif" | b"ident" | b"sccs" => {}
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
        // A raw literal is a single preprocessing token in C++11 and later.
        // ISO C may see an identifier and a quoted string where C++ sees a
        // raw literal. Both scans must resume at exactly the same byte.
        // Do not guess whether a splice was inside a raw literal.
        if is_ident_start(b) {
            at_line_start = false;
            let ident_start = i;
            let ident = read_ident(s, &mut i)?;
            if matches!(ident, b"R" | b"u8R" | b"uR" | b"UR" | b"LR") && s.get(i) == Some(&b'"') {
                if cpp {
                    // Raw strings undo line splicing. Never guess a delimiter
                    // on a spliced buffer or after a possible literal suffix.
                    if matches!(spliced, Cow::Owned(_))
                        || (ident_start > 0
                            && matches!(s[ident_start - 1], b'"' | b'\'' | b'$' | b'\\' | 128..=255))
                    {
                        return None;
                    }
                    i = raw_string_end(s, i)?;
                    raw_literal = true;
                    non_code_ranges.push((ident_start, i));
                } else {
                    if ident != b"R" || s.get(i + 1) != Some(&b'(') || matches!(spliced, Cow::Owned(_)) {
                        return None;
                    }
                    let quote = i;
                    if !skip_quoted_status(s, &mut i, b'"')? || s[i - 2] != b')' {
                        return None;
                    }
                    // A raw literal ends at the first closing pair even if the
                    // ordinary lexer treats a quote as escaped.
                    if memchr::memmem::find(&s[quote + 2..i - 1], b")\"").is_some() {
                        return None;
                    }
                    non_code_ranges.push((quote, i));
                }
                continue;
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
                    file_macros.insert(ident_start);
                    file_at_call_site |= in_directive || ident == b"__BASE_FILE__";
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
            // In a comment, it looks for nothing. Taken for one, it is harmless,
            // and right if the scanner is wrong about the comment.
            if !in_non_code(pos) {
                return None;
            }
            directives.push(dir);
        }
    }

    if both_separators {
        // Check the literal Unix filename and the alternative path. A
        // change to either spelling must invalidate the direct entry.
        for i in 0..directives.len() {
            if directives[i].name.contains('\\') {
                let mut alternate = directives[i].clone();
                alternate.name = alternate.name.replace('\\', "/");
                directives.push(alternate);
            }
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

    // A skipped tail (for example after a digit separator) may contain
    // another occurrence even if an earlier one was parsed outside a macro.
    for name in [&b"__FILE__"[..], b"__BASE_FILE__"] {
        if memchr::memmem::find_iter(s, name).any(|pos| !file_macros.contains(&pos)) {
            file_at_call_site = true;
        }
    }
    let uses_file_macro = file_at_call_site || !file_macros.is_empty();

    // With raw literals only accept explicit header names. Preserve
    // computed includes in ordinary headers for the definition check.
    if (raw_literal && !computed.is_empty()) || computed.iter().any(|name| defined.contains(name.as_bytes())) {
        return None;
    }
    Some(FileScan { directives, uses_file_macro, has_line_directive, computed, file_at_call_site })
}

// ---------------------------------------------------------------------------
// Compiler default search dirs + candidate resolution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum SearchEntry {
    Dir(PathBuf),
    Framework(PathBuf),
}

#[derive(Clone)]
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
                "objective-c" => Some("objective-c"),
                "objective-c++" => Some("objective-c++"),
                "assembler-with-cpp" => Some("assembler-with-cpp"),
                _ => None,
            };
        }
    }
    match Path::new(&c.source).extension()?.to_str()? {
        "c" => Some(if is_cxx_driver(driver) { "c++" } else { "c" }),
        "cc" | "cpp" | "cxx" | "C" | "c++" | "cp" | "CPP" => Some("c++"),
        // (Whatever the driver.)
        "m" => Some("objective-c"),
        "mm" | "M" => Some("objective-c++"),
        "S" => Some("assembler-with-cpp"),
        _ => None,
    }
}

fn system_include_dirs(
    compiler: &Path,
    info: &CompilerInfo,
    c: &Compile,
    driver: &str,
) -> Option<SystemSearchDirs> {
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
                || a.starts_with("--gcc-install-dir=")
                || a.starts_with("-stdlib=")
                || a.starts_with("-std=")
                || a.starts_with("--std=")
                || a.starts_with("-m") =>
            {
                query_flags.push(arg.clone());
            }
            "-I" | "-D" | "-U" | "-F" | "-isystem" | "-iquote" | "-idirafter" | "-iframework" | "-include" | "-include-pch" | "-x" => {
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
    let mut cmd = forge_cc::compiler_command(compiler);
    cmd.args(&query_flags)
        .args(["-E", "-v", "/dev/null", "-o", "/dev/null"])
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    for var in DIRECT_INCLUDE_ENV {
        cmd.env_remove(var);
    }
    let before = store::FileIdentity::from_path(compiler)?;
    let out = match probes::Driver::new(compiler) {
        Some(driver) => driver.include_dirs(&mut cmd, &info.identity)?,
        None => crate::child::output(&mut cmd).ok()?,
    };
    if !out.status.success() || store::FileIdentity::from_path(compiler) != Some(before) {
        return None;
    }
    let SystemSearchDirs { entries, missing } = parse_system_search_dirs(&out.stderr)?;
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

/// Extract the complete header search list from a verbose preprocessor run.
/// A truncated answer must never be treated as an empty search path.
fn parse_system_search_dirs(stderr: &[u8]) -> Option<SystemSearchDirs> {
    let stderr = String::from_utf8_lossy(stderr);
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
    if !in_list || !found_end {
        return None;
    }
    Some(SystemSearchDirs { entries, missing })
}

#[test]
fn verbose_search_paths_need_both_delimiters_and_preserve_missing_directories() {
    let list = b"ignoring nonexistent directory \"/absent\"\n#include <...> search starts here:\n /sdk/inc\n /sdk/F (framework directory)\n";
    assert!(parse_system_search_dirs(list).is_none());
    assert!(parse_system_search_dirs(b"End of search list.\n").is_none());
    let result =
        parse_system_search_dirs(&[list.as_slice(), b"End of search list.\n"].concat()).unwrap();
    assert_eq!(result.missing, [PathBuf::from("/absent")]);
    assert!(
        matches!(result.entries.as_slice(), [SearchEntry::Dir(d), SearchEntry::Framework(f)]
        if d == Path::new("/sdk/inc") && f == Path::new("/sdk/F"))
    );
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
    let sys = info.system_dirs(compiler, c, driver)?;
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
            "-D" | "-U" | "-isysroot" | "--sysroot" | "-target" | "-arch" | "-x" | "-include-pch" => {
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
    // In the order of Clang, which reads those of C++ for Objective-C++ too.
    // (GCC does not: a header that only these have, it never read, so
    // `save_direct` finds another one than it did, and gives up.)
    let lang_vars: &[&str] = match lang {
        "c++" => &["CPLUS_INCLUDE_PATH"],
        "objective-c" => &["OBJC_INCLUDE_PATH"],
        "objective-c++" => &["CPLUS_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH"],
        _ => &["C_INCLUDE_PATH"],
    };
    let mut lang_env = Vec::new();
    for name in lang_vars {
        lang_env.extend(env_include_dirs(name, cwd)?);
    }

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

/// The framework a header belongs to, the outermost one: what Clang looks in
/// for `<Inner/header.h>` when no search directory has it
/// (`Outer.framework/Frameworks/Inner.framework/Headers/header.h`), for each of
/// the headers it is reading at that point.
fn outer_framework(header: &Path) -> Option<PathBuf> {
    let inside: Vec<Component<'_>> = header.parent()?.components().collect();
    let at = inside.iter().position(|c| Path::new(c.as_os_str()).extension() == Some(OsStr::new("framework")))?;
    Some(inside[..=at].iter().collect())
}

/// Whether nothing the compiler reads defines the macro `name`: no option, no
/// precompiled header, and none of the files but `user`, which uses it.
fn is_never_defined(name: &str, user: &Path, c: &Compile, files: &[FileRecord]) -> bool {
    c.pch.is_empty()
        && !c.options.iter().any(|o| o.contains(name))
        && files.iter().filter(|rec| rec.path != user).all(|rec| {
            let named = |text: &[u8]| memchr::memmem::find(&splice_continuations(text), name.as_bytes()).is_some();
            fs::read(&rec.path).is_ok_and(|text| !named(&text) && hash::hex_of(&text) == rec.sha)
        })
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
    cwd: &Path,
    started: SystemTime,
) -> Option<()> {
    let draft = prepare_direct(
        compiler,
        info,
        driver,
        remap_flags,
        c,
        output,
        key,
        dk,
        object_key,
        object_shared,
        prefixes,
        cwd,
        started,
    )?;
    publish_direct(store, draft)
}

/// A verified include search, unpublished until its object is in the store.
struct DirectDraft {
    direct_key: String,
    entry: DirectEntry,
}

#[allow(clippy::too_many_arguments)]
fn prepare_direct(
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
    cwd: &Path,
    started: SystemTime,
) -> Option<DirectDraft> {
    prepare_direct_after_lookup(
        compiler,
        info,
        driver,
        remap_flags,
        c,
        output,
        key,
        dk,
        object_key,
        object_shared,
        prefixes,
        cwd,
        started,
        None,
    )
}

// A compiler can report that its first unconditional include resolved
// outside the source directory. When that is known, exactly one earlier
// negative lookup can be recorded even if a sibling job wrote an object
// into the same directory. Check it on every hit like any other miss.
#[allow(clippy::too_many_arguments)]
fn prepare_direct_after_lookup(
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
    cwd: &Path,
    started: SystemTime,
    mut first_absent: Option<&Path>,
) -> Option<DirectDraft> {
    if key.file_records.is_empty() || key.file_records.len() > MAX_DIRECT_INCLUDED {
        return None;
    }
    let source_path = cwd.join(&c.source);
    let keyed = c.keyed_pch(cwd);
    let source_rec = key.file_records.iter().find(|r| r.path == source_path)?;
    if source_rec.sha != dk.source_sha {
        return None;
    }
    // A precompiled header replaced after the direct keys were made: the
    // object is that of the new one, not of the one in `dk`.
    if dk.pch.len() != key.pch.len() || dk.pch.iter().zip(&key.pch).any(|(sha, rec)| *sha != rec.sha) {
        return None;
    }
    let use_shared = object_shared && !key.direct_exact_only;
    let mut included_inodes: HashMap<(u64, u64), store::FileIdentity> = HashMap::with_capacity(key.file_records.len());
    let mut included_paths: HashSet<PathBuf> = HashSet::with_capacity(key.file_records.len());
    for rec in &key.file_records {
        let scan = rec.scan.as_ref()?;
        let id = rec.id?;
        if scan.computed.iter().any(|name| !is_never_defined(name, &rec.path, c, &key.file_records)) {
            return None;
        }
        if rec.path != source_path && has_precompiled_sibling(&rec.path, &keyed) {
            return None;
        }
        included_inodes.insert((id.dev, id.ino as u64), id);
        included_paths.insert(rec.path.clone());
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
    let mut aliases = Vec::new();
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

    // `Some(true)`: one of them exists.
    let mut walk_candidates = |candidates: &[PathBuf], scan_all: bool| -> Option<bool> {
        let mut found = false;
        for cand in candidates {
            match fs::symlink_metadata(cand) {
                Err(ref e) if e.kind() == ErrorKind::NotFound || e.kind() == ErrorKind::NotADirectory => {
                    if has_precompiled_sibling(cand, &keyed) {
                        return None;
                    }
                    let (parent_path, parent_md, parent_lmd) = nearest_existing_parent(cand)?;
                    if first_absent == Some(cand.as_path())
                        && cand.parent() == Some(cwd)
                        && parent_path == cwd
                        && !parent_lmd.file_type().is_symlink()
                        {
                        first_absent = None;
                        absent_raw.insert(cand.clone());
                        continue;
                    }
                    if parent_needs_recheck(&parent_md, &parent_lmd)? {
                        unsettled_parents.insert(parent_path, store::FileIdentity::from_metadata(&parent_md)?);
                        unsettled_absent.insert(cand.clone());
                    }
                    absent_raw.insert(cand.clone());
                }
                Err(_) => return None,
                Ok(lmd) => {
                    found = true;
                    let md = fs::metadata(cand).ok()?;
                    if !md.is_file() || has_precompiled_sibling(cand, &keyed) {
                        return None;
                    }
                    let inode = (md.dev(), md.ino());
                    // Apple Clang can write a slash into the dependency
                    // file even when it read a literal backslash. Never
                    // publish a direct entry in the ambiguous case.
                    if cand.as_os_str().as_encoded_bytes().contains(&b'\\') {
                        return None;
                    }
                    if let Some(&expected_id) = included_inodes.get(&inode) {
                        if store::FileIdentity::from_metadata(&md) != Some(expected_id) {
                            return None;
                        }
                        // Line markers can omit a symlink skipped by #pragma once.
                        // Keep both names in the same file group so a later split
                        // invalidates the entry. A quoted include would need a
                        // separate search from the directory of the alias.
                        if !included_paths.contains(cand) {
                            if !lmd.file_type().is_symlink()
                                || !store::settled(&lmd, started)
                                || included_paths.len() >= MAX_DIRECT_INCLUDED
                                || outer_framework(cand).is_some()
                            {
                                return None;
                            }
                            let (alias, _) = read_file_record(cand, None)?;
                            let original = key.file_records.iter().find(|r| r.path == alias.resolved)?;
                            let scan = original.scan.as_ref()?;
                            if alias.id != Some(expected_id)
                                || alias.sha != original.sha
                                || scan.uses_file_macro
                                || scan.directives.iter().any(|d| d.kind == IncludeKind::Quote || d.next)
                            {
                                return None;
                            }
                            included_paths.insert(cand.clone());
                            aliases.push(alias);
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
        Some(found)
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

    // What no search directory has can be in a framework inside another one, of
    // any header being read at that point: all of them count.
    let frameworks: BTreeSet<PathBuf> = key.file_records.iter().filter_map(|rec| outer_framework(&rec.path)).collect();
    let nested_candidates = |name: &str| -> Vec<PathBuf> {
        let Some((fw, rest)) = name.split_once('/').filter(|(fw, rest)| !fw.is_empty() && !rest.is_empty()) else { return Vec::new() };
        let inner = frameworks.iter().map(|outer| outer.join(format!("Frameworks/{fw}.framework")));
        inner.flat_map(|dir| [dir.join("Headers").join(rest), dir.join("PrivateHeaders").join(rest)]).collect()
    };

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
                    if !walk_candidates(&cands, dir.next)? {
                        walk_candidates(&nested_candidates(&dir.name), true)?;
                    }
                }
                IncludeKind::Quote => {
                    let parent_buf = parent.map(Path::to_path_buf).unwrap_or_default();
                    if !seen_quote.insert((parent_buf, dir.next, dir.name.clone())) {
                        continue;
                    }
                    let cands = build_candidates(parent, &IncludeKind::Quote, &dir.name);
                    if !walk_candidates(&cands, dir.next)? {
                        walk_candidates(&nested_candidates(&dir.name), true)?;
                    }
                }
            }
        }
    }

    // Self-checking soundness proof: every file the compiler actually read
    // must be accounted for by our include walk.
    if first_absent.is_some() || !included_inodes.keys().all(|ino| accounted.contains(ino)) {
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
        // The exact module still has a safe key, but it cannot prove the
        // result of an unsettled include search for a future direct hit.
        if key.preprocess_sha.is_empty() {
            return None;
        }
        let mut cmd = forge_cc::compiler_command(compiler);
        cmd.args(remap_flags)
            .args(verify_preprocess_args(c))
            .stdin(Stdio::null())
            .stderr(Stdio::null());
        let out = crate::child::output(&mut cmd).ok()?;
        if !out.status.success() || hash::hex_of(&out.stdout) != key.preprocess_sha {
            return None;
        }
        for cand in &unsettled_absent {
            if !path_is_absent(cand) || has_precompiled_sibling(cand, &keyed) {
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
                Some(inode) => DirectSearchState::Dir { group: inode_group(&mut group_by_inode, inode)? },
            };
            search_dirs.push(DirectSearchDir { kind: sdir.kind, path: norm, state: dir_state });
        }
        let mut included = Vec::with_capacity(key.file_records.len());
        let mut file_groups = HashMap::with_capacity(key.file_records.len());
        for rec in key.file_records.iter().chain(&aliases) {
            let path = normalize_direct_path(&rec.path, prefixes, shared_mode)?;
            let resolved = normalize_direct_path(&rec.resolved, prefixes, shared_mode)?;
            let id = rec.id?;
            let group = inode_group(&mut file_groups, (id.dev, id.ino as u64))?;
            let link_target = match &rec.link_target {
                Some(t) => Some(normalize_direct_path(Path::new(t), prefixes, shared_mode)?),
                None => None,
            };
            let settled_id = (!rec.is_symlink && id.settled(started)).then_some(id);
            included.push(DirectIncluded {
                sha: rec.sha.clone(),
                is_symlink: rec.is_symlink,
                path,
                resolved,
                group,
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

    Some(DirectDraft {
        direct_key: direct_key.to_owned(),
        entry: new_entry,
    })
}

fn publish_direct(store: &Store, draft: DirectDraft) -> Option<()> {
    let DirectDraft {
        direct_key,
        entry: new_entry,
    } = draft;
    let direct_key = direct_key.as_str();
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

fn explaining() -> bool {
    std::env::var_os("__FORGE_EXPLAIN").is_some()
}

// Classify the invocation, never its eligibility. An ordinary assembly
// file called in.s need not be a temporary file of the backend.
fn activity(source: &str, args: &[OsString]) -> &'static str {
    let path = Path::new(source);
    if path.file_name().is_some_and(|s| s == "in.s")
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|s| s.as_encoded_bytes().starts_with(b"forge-inline-asm-"))
    {
        "inline-asm"
    } else if args
        .windows(2)
        .any(|p| p[0] == "-x" && p[1] == "assembler-with-cpp")
        || matches!(
            path.extension().and_then(OsStr::to_str),
            Some("s" | "S" | "asm")
        )
    {
        "assembly"
    } else if matches!(
        path.file_name().and_then(OsStr::to_str),
        Some("flag_check.c" | "flag_check.cpp")
    ) && args.windows(2).any(|p| {
        p[0] == "-o"
            && Path::new(&p[1])
                .file_stem()
                .is_some_and(|s| s == "flag_check")
    }) {
        "probe"
    } else {
        "compile"
    }
}

fn bypass_event<'a>(args: &'a [OsString], why: &str) -> Option<(&'static str, &'a str, String)> {
    let has = |flag: &str| args.iter().any(|a| a == flag);
    if (args.len() == 1
        && matches!(
            args[0].to_str(),
            Some("-?" | "-v" | "--version" | "-dumpmachine" | "-dumpversion")
        ))
        || (has("-Wa,--version") && has("/dev/null"))
        || (has("-E")
            && args
                .iter()
                .any(|a| a.as_encoded_bytes().ends_with(b"detect_compiler_family.c")))
    {
        return Some(("cc-probe", "driver", "probe".into()));
    }
    if !has("-c") || has("-E") {
        return None;
    }
    let source = args.iter().rev().filter_map(|s| s.to_str()).find(|s| {
        !s.starts_with('-')
            && matches!(
                Path::new(s).extension().and_then(OsStr::to_str),
                Some("c" | "C" | "cc" | "cpp" | "cxx" | "s" | "S" | "asm")
            )
    })?;
    let what = activity(source, args);
    if what == "probe" {
        return Some(("cc-probe", source, what.into()));
    }
    Some(("cc-reject", source, format!("{what}:{why}")))
}

fn log(kind: &str, source: &str, started: SystemTime, detail: &str) {
    forge_cc::explain_event(kind, source);
    let detail = if explaining() { detail } else { "" };
    log_line(kind, source, &format!("0\t0\t{detail}"), started);
}

fn log_line(kind: &str, source: &str, rest: &str, started: SystemTime) {
    let name = Path::new(source)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .replace(['\t', '\n', '\r'], " ");
    if matches!(kind, "cc-hit" | "cc-miss") && crate::timings::enabled() {
        let start = started.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        crate::timings::record_native(&name, start, kind.trim_start_matches("cc-"));
    }
    let Some(session) = std::env::var_os("__FORGE_SESSION") else { return };
    if let Ok(mut f) = fs::File::options().append(true).create(true).open(session) {
        let _ = f.write_all(format!("{kind}\t{name}\t{rest}\n").as_bytes());
    }
}

struct CompilerInfo {
    identity: String,
    file_prefix_map: bool,
    date_time_warning: bool,
    /// [`CompilerInfo::system_dirs`].
    system_dirs: OnceLock<Option<SystemSearchDirs>>,
}

impl CompilerInfo {
    fn new(identity: String, probes: Probes) -> CompilerInfo {
        CompilerInfo {
            identity,
            file_prefix_map: probes.file_prefix_map,
            date_time_warning: probes.date_time_warning,
            system_dirs: OnceLock::new(),
        }
    }

    /// [`system_include_dirs`] of the one compilation this process is for,
    /// asked once.
    fn system_dirs(&self, compiler: &Path, c: &Compile, driver: &str) -> Option<SystemSearchDirs> {
        self.system_dirs.get_or_init(|| system_include_dirs(compiler, self, c, driver)).clone()
    }
}

/// The options a compiler knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Probes {
    file_prefix_map: bool,
    date_time_warning: bool,
}

const PROBES_CACHE_FILE: &str = "native-compiler-probes";
const MAX_PROBES_ENTRIES: usize = 64;

impl Probes {
    const BOTH: Probes = Probes { file_prefix_map: true, date_time_warning: true };

    /// Remember two positive answers only if both came from the driver
    /// whose identity was established before taking the lock.
    fn ask(compiler: &Path, identity: Option<&str>, revalidate: impl Fn() -> Option<()> + Sync) -> Option<Probes> {
        let checked = |probe: fn(&Path) -> bool| {
            let supported = probe(compiler);
            revalidate()?;
            Some(supported)
        };
        let prefix = || checked(supports_file_prefix_map);
        let date = || checked(supports_date_time_warning);
        let sequential = || Some(Probes { file_prefix_map: prefix()?, date_time_warning: date()? });
        let Some(identity) = identity.filter(|_| std::env::var_os(probes::ACTIVE).is_none()) else {
            return sequential();
        };
        let file = store::forge_home().join("cache").join(PROBES_CACHE_FILE);
        let read = || probes::read(&file);
        if read().lines().any(|line| line == identity) {
            return Some(Probes::BOTH);
        }
        let Ok(_lock) = crate::file_lock::LockedFile::cache_entry(&file) else {
            return sequential();
        };
        revalidate()?;
        let known = read();
        if known.lines().any(|line| line == identity) {
            return Some(Probes::BOTH);
        }
        let (file_prefix_map, date_time_warning) = forge::ir::threads::join(prefix, date);
        let probes = Probes { file_prefix_map: file_prefix_map?, date_time_warning: date_time_warning? };
        // (The reason for a no could be gone the next time.)
        if probes == Probes::BOTH {
            let lines: Vec<&str> = std::iter::once(identity).chain(known.lines().take(MAX_PROBES_ENTRIES - 1)).collect();
            let _ = store::with_private_parent(&file, || crate::wrapper::write_artifact_record(&file, &(lines.join("\n") + "\n")));
        }
        Some(probes)
    }
}

fn supports_file_prefix_map(compiler: &Path) -> bool {
    let mut cmd = forge_cc::compiler_command(compiler);
    cmd.env(probes::ACTIVE, "1").args(["-ffile-prefix-map=/a/=/b/", "-E", "-x", "c", "/dev/null"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    crate::child::status(&mut cmd).is_ok_and(|s| s.success())
}

fn supports_date_time_warning(compiler: &Path) -> bool {
    let mut cmd = forge_cc::compiler_command(compiler);
    cmd.env(probes::ACTIVE, "1").args([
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
/// processes, and a build runs hundreds of compilations. With `forge`, they
/// run side by side, and not again for what an earlier build or the choice
/// of the Clang that writes the LLVM IR asked already. The answer is the same.
fn compiler_info(compiler: &Path, forge: bool) -> Option<CompilerInfo> {
    let before = store::FileIdentity::from_path(compiler)?;
    let unchanged = || (store::FileIdentity::from_path(compiler)? == before).then_some(());
    let memo = std::env::var_os("__FORGE_SESSION").map(PathBuf::from).map(|session| {
        let mut h = Hasher::derive_key("forge store v2 native compiler memo");
        h.field(compiler.as_os_str().as_encoded_bytes());
        for n in [before.dev, before.ino as u64, before.len, before.ctime as u64, before.ctime_nsec as u64] {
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
        crate::wrapper::memo_dir(&session).join(format!("cc7-{}", h.hex()))
    });
    if let Some(text) = memo.as_ref().and_then(|file| fs::read_to_string(file).ok()) {
        let mut lines = text.lines();
        if let (Some(identity), Some(fpm), Some(dtw), None) =
            (lines.next(), lines.next(), lines.next(), lines.next())
            && identity.len() == 64
            && matches!(fpm, "0" | "1")
            && matches!(dtw, "0" | "1")
        {
            unchanged()?;
            return Some(CompilerInfo::new(identity.to_string(), Probes { file_prefix_map: fpm == "1", date_time_warning: dtw == "1" }));
        }
    }
    let queries = probes::Driver::new(compiler);
    let ask = |option: &str, locale: bool| {
        let mut cmd = forge_cc::compiler_command(compiler);
        cmd.arg(option).stdin(Stdio::null());
        if locale {
            cmd.env("LC_ALL", "C");
        }
        let out = match &queries {
            Some(driver) => driver.output(option, &mut cmd)?,
            None => crate::child::output(&mut cmd).ok()?,
        };
        unchanged()?;
        Some(out)
    };
    // The version, the default target, the helper programs' directory and
    // the configuration files the driver reads by itself.
    let version = || ask("-v", true);
    // gcc's compilers and assembler are separate programs.
    let program = |name: &str| if cfg!(target_os = "macos") { None } else { ask(&format!("-print-prog-name={name}"), false) };
    let identity = || match &queries {
        Some(driver) => Some(driver.identity.clone()),
        None => crate::native_cache::compiler_identity(compiler),
    };
    let (identity, (out, programs)) = if forge {
        use forge::ir::threads::join;
        let version = || forge_cc::said_version(compiler).or_else(version);
        let programs = || join(|| program("cc1"), || join(|| program("cc1plus"), || program("as")));
        let (identity, (out, (cc1, (cc1plus, assembler)))) = join(identity, || join(version, programs));
        (identity?, (out?, [cc1, cc1plus, assembler]))
    } else {
        let (identity, out) = (identity()?, version()?);
        if !out.status.success() {
            return None;
        }
        (identity, (out, ["cc1", "cc1plus", "as"].map(program)))
    };
    if !out.status.success() {
        return None;
    }
    let mut h = Hasher::derive_key("forge store v7 native compiler info");
    h.field(identity);
    h.field(&out.stderr);
    for line in String::from_utf8_lossy(&out.stderr).lines() {
        if let Some(file) = line.strip_prefix("Configuration file: ") {
            h.field(fs::read(file).ok()?);
        }
    }
    if cfg!(not(target_os = "macos")) {
        for out in programs {
            let out = out?;
            if !out.status.success() {
                return None;
            }
            let name = probes::program_name(&out.stdout)?;
            let path: Vec<_> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
            let found = crate::native_cache::find(&path, OsStr::new(name));
            hash_compiler_helper(found, &mut h)?;
        }
    }
    let identity = h.hex();
    let stamp = queries.as_ref().map(|driver| driver.key(&["capabilities", &identity]));
    let probes = Probes::ask(compiler, stamp.as_deref().or(forge.then_some(&identity)), || {
        unchanged()?;
        if let Some(driver) = &queries {
            driver.revalidate()?;
        }
        Some(())
    })?;
    unchanged()?;
    if let Some(file) = memo {
        let _ = crate::wrapper::write_artifact_record(
            &file,
            &format!("{identity}\n{}\n{}\n", u8::from(probes.file_prefix_map), u8::from(probes.date_time_warning)),
        );
    }
    Some(CompilerInfo::new(identity, probes))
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
    fn native_compilations_probes_and_inline_assembly_are_distinct() {
        let event = |line: &str| {
            let args = line
                .split_whitespace()
                .map(OsString::from)
                .collect::<Vec<_>>();
            bypass_event(&args, "opaque input").map(|(kind, _, detail)| (kind, detail))
        };
        for args in [
            "-?",
            "-E /tmp/123detect_compiler_family.c",
            "-c -Wa,--version /dev/null",
            "-c flag_check.cpp -o flag_check",
        ] {
            assert_eq!(event(args), Some(("cc-probe", "probe".into())));
        }
        assert_eq!(event("foo.o -o app"), None);
        assert_eq!(event("-E foo.c"), None);
        for (src, kind) in [
            ("a.c", "compile"),
            ("foo.cpp", "compile"),
            ("in.s", "assembly"),
            ("/tmp/forge-inline-asm-1-123/in.s", "inline-asm"),
        ] {
            assert_eq!(
                event(&format!("-c {src} -o out.o")),
                Some(("cc-reject", format!("{kind}:opaque input")))
            );
        }
    }

    #[test]
    fn native_regression_member_names_are_not_assembler_directives() {
        for text in [
            "p.included_ranges",
            "x.includeDetailColumn",
            "a.incbinData",
            ".include_2",
        ] {
            assert!(!opaque_source(text.as_bytes()), "{text}");
        }
        for text in [
            ".include \"x.s\"",
            "x: .incbin \"blob\"",
            ".INCLUDE \"x.s\"",
            "asm(\".include\\t\\\"header.s\\\"\")",
            "asm(\".incbin\" \" \\\"data\\\"\")",
        ] {
            assert!(opaque_source(text.as_bytes()), "{text}");
        }
    }

    #[test]
    fn concatenated_assembly_cannot_hide_external_inputs() {
        for asm in [
            r#"__asm__(".inc" "lude \"payload.s\"");"#,
            r#"asm volatile (".inc" /* gap */ "bin \"payload.bin\"");"#,
            "__asm (\".in\"\n\"clude \\\"payload.s\\\"\");",
            r#"__asm__("\x2einclude \"payload.s\"");"#,
        ] {
            let code = format!("int f(struct S s) {{ return s.included_ranges; }}\n{asm}");
            assert!(opaque_source(code.as_bytes()), "{asm}");
        }
        assert!(!opaque_source(
            br#"__asm__ volatile ("nop" : : : "memory");"#
        ));
        assert!(!opaque_source(
            br#"extern int f() __asm__ ("" "other_name");"#
        ));
    }

    #[test]
    fn digit_separator_cannot_hide_a_second_file_macro() {
        let header =
            b"static_assert(sizeof(__FILE__) > 0);\n#define LOCATION (1'000 + sizeof(__FILE__))\n";
        let scan = scan_direct_source(header, true).unwrap();
        assert!(scan.uses_file_macro);
        assert!(scan.file_at_call_site);
    }

    #[test]
    fn assembly_dialects_and_macros_are_opaque() {
        for code in [
            r#"__asm__ volatile (".inc" "{lude|lude} \"payload.s\"" : : : "memory");"#,
            r#"asm (".inc" "{bin|bin} \"payload.bin\"" : : : "memory");"#,
            r#"__asm(".ma" "cro load\n.endm");"#,
            r#"asm(".altmacro");"#,
            r#"asm(".inc%c0" : : "i"(1));"#,
            r#"asm(".inc%0" : "=r"(x));"#,
            r#"asm("mov %0, #1" : "=r" "m"(x));"#,
            r#"asm("mov %w01, #1" : "=r"(x));"#,
            r#"asm("mov %0, #1" : "=r"(x) : "i"(1)); asm(".include \"x\"");"#,
        ] {
            assert!(opaque_source(code.as_bytes()), "{code}");
        }
    }

    #[test]
    fn ordinary_register_outputs_do_not_hide_assembler_inputs() {
        assert!(!opaque_source(br#"__asm__("mov %w0, #1" : "=r"(x));"#));
        assert!(!opaque_source(br#"__asm__("movl $1, %0" : "=r"(x));"#));
    }

    #[test]
    fn register_inputs_are_proved_individually_before_accepting_substitutions() {
        for code in [
            r#"__asm__("rbit %0, %1" : "=r"(rev) : "r"(bits));"#,
            r#"asm("cmp %1, %2\n" "cmova %3, %0\n" : "+r"(p) : "r"(i), "r"(lim), "r"(q));"#,
        ] {
            assert!(!opaque_source(code.as_bytes()), "{code}");
        }
        for code in [
            r#"asm("mov %1, %0" : "+r"(a) : "i"(x));"#,
            r#"asm("mov %1, %0" : "+r"(a) : "r" "m"(b));"#,
            r#"asm("mov %1, %0" : "+r"(a), "=m"(b));"#,
            r#"asm("mov %2, %0" : "+r"(a) : "r"(b));"#,
            r#"asm("mov %2, %0" : "+r"(a) : "r"(b), "rm"(c));"#,
            r#"asm("mov %10, %0" : "+r"(a) : "r"(b));"#,
            r#"asm(".inc%1" : "+r"(a) : "r"(b));"#,
            r#"asm(".inc" "{bin|bin} %1" : "+r"(a) : "r"(b));"#,
            r#"asm("mov %1, %0" : "+r"(a) : "r"(b)); asm(".inc" "lude \"x\"");"#,
        ] {
            assert!(opaque_source(code.as_bytes()), "{code}");
        }
    }

    #[test]
    fn assembly_names_in_literals_are_cacheable() {
        for code in [
            r#"const char *s = "asm";"#,
            r#"const char *s = R"tag(" __asm__ ")tag";"#,
            "int c = 'asm';",
            "# 1 \"path/asm/file.h\"\nint n;",
            "/* __asm */ int n;",
        ] {
            assert!(!opaque_source(code.as_bytes()), "{code}");
        }
    }

    #[test]
    fn raw_string_marker_never_opens_a_fifo() {
        let tmp = crate::private_tmp::PrivateDir::new("raw-pipe").unwrap();
        let cwd = tmp.path().canonicalize().unwrap();
        let pipe = cwd.join("pipe");
        assert!(
            Command::new("mkfifo")
                .arg(&pipe)
                .status()
                .unwrap()
                .success()
        );
        let text =
            b"# 1 \"caller.cpp\"\nconst char *s = R\"tag(\n# 1 \"pipe\"\n)tag\";\n# 2 \"real.h\"\n";
        fs::write(cwd.join("caller.cpp"), text).unwrap();
        fs::write(cwd.join("real.h"), "").unwrap();
        let (send, recv) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let c = parsed("-O2 -c caller.cpp -o caller.o").unwrap();
            let env = KeyEnv {
                identity: "id",
                driver: "c++",
                prefixes: &[],
                remaps: &[],
                cwd: &cwd,
                forge: false,
            };
            let key = key_inner(&c, text, &env, true).unwrap();
            send.send(key.files).unwrap();
        });
        let result = recv.recv_timeout(std::time::Duration::from_secs(2));
        if result.is_err() {
            // Release a blocked reader before reporting the failure.
            let _ = fs::OpenOptions::new().read(true).write(true).open(&pipe);
        }
        let files = result.expect("opening a pseudo-marker blocked on the FIFO");
        worker.join().unwrap();
        assert!(!files.contains(&pipe));
        assert!(files.contains(&pipe.with_file_name("real.h")));
    }

    #[test]
    fn raw_string_line_markers_are_part_of_the_object_key() {
        let tmp = crate::private_tmp::PrivateDir::new("raw-line").unwrap();
        let c = parsed("-O2 -c caller.cpp -o caller.o").unwrap();
        let make = |name| {
            let dir = tmp.path().join(name);
            fs::create_dir(&dir).unwrap();
            let src = dir.join("caller.cpp");
            let body = format!(
                "int value() {{ return sizeof(R\"tag(.included_ranges\n# 1 \"{}\"\n)tag\"); }}\n",
                src.display()
            );
            fs::write(&src, &body).unwrap();
            let text = format!("# 1 \"{}\"\n{body}", src.display());
            let env = KeyEnv {
                identity: "id",
                driver: "c++",
                prefixes: &[(dir.to_str().unwrap().to_owned(), CWD_PLACEHOLDER)],
                remaps: &[],
                cwd: &dir,
                forge: false,
            };
            key_inner(&c, text.as_bytes(), &env, true).unwrap()
        };
        let a = make("short");
        let b = make("much-longer");
        assert_ne!(a.exact, b.exact);
        assert_ne!(a.shared, b.shared);
    }

    #[test]
    fn native_regression_path_builtins_require_exact_location() {
        let c = parsed("-c -o x.o x.cpp").unwrap();
        let make = |dir: &str, builtin: &str| {
            let text = format!("# 1 \"{dir}/x.cpp\"\nconst char *name = {builtin};\n");
            let roots = [(dir.to_owned(), CWD_PLACEHOLDER)];
            key(
                &c,
                "id",
                "c++",
                text.as_bytes(),
                &roots,
                &[],
                Path::new(dir),
            )
            .unwrap()
        };
        for builtin in ["__builtin_FILE()", "__FILE__", "__BASE_FILE__"] {
            let a = make("/one", builtin);
            let b = make("/two", builtin);
            assert_eq!(a.exact, make("/one", builtin).exact);
            assert_ne!(a.exact, b.exact);
            assert_ne!(a.shared, b.shared);
        }
    }

    #[test]
    fn file_builtin_depends_on_maps_that_can_change_an_input_name() {
        let tmp = crate::private_tmp::PrivateDir::new("file-map").unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let dir = root.join("include");
        let header = dir.join("where.h");
        fs::create_dir(&dir).unwrap();
        fs::write(root.join("caller.cpp"), "#include \"include/where.h\"\n").unwrap();
        let body = "const char *location = __builtin_FILE();\n";
        fs::write(&header, body).unwrap();
        let text = format!("# 1 \"{}\"\n{body}", header.display());
        let c = parsed("-c -o caller.o caller.cpp").unwrap();
        let make = |mapped: &Path| {
            let from = mapped.to_str().unwrap();
            let env = KeyEnv {
                identity: "id",
                driver: "c++",
                prefixes: &[(from.to_owned(), TARGET_PLACEHOLDER)],
                remaps: &[from.to_owned()],
                cwd: &root,
                forge: false,
            };
            let key = key_inner(&c, text.as_bytes(), &env, true).unwrap();
            assert!(key.exact_only);
            key.exact
        };
        let original = make(&root.join("first-target"));
        assert_eq!(original, make(&root.join("second-target")));
        assert_ne!(original, make(&dir));
        assert_ne!(make(&dir), make(&root));
    }

    #[test]
    fn native_regression_cpp_raw_literal_keeps_the_following_include() {
        let tmp = crate::private_tmp::PrivateDir::new("cpp-literal").unwrap();
        let root = tmp.path();
        let scan = |args: &str, body: &str| {
            fs::write(root.join("x.cpp"), body).unwrap();
            let c = parsed(&format!("{args} -c -o x.o x.cpp")).unwrap();
            let env = KeyEnv {
                identity: "id",
                driver: "c++",
                prefixes: &[],
                remaps: &[],
                cwd: root,
                forge: false,
            };
            let mut k = key_inner(&c, b"int x;", &env, true).unwrap();
            k.file_records.remove(0).scan
        };
        for prefix in ["R", "u8R", "uR", "UR", "LR"] {
            for delim in ["", "css", "1234567890abcdef"] {
                let body = format!(
                    "auto css = {prefix}\"{delim}(/*\n#include \"hidden.h\"\n){delim}\";\n#include \"real.h\"\n"
                );
                let result = scan("-std=c++17", &body).expect("C++ raw string");
                assert_eq!(result.directives.len(), 1);
                assert_eq!(result.directives[0].name, "real.h");
                assert!(scan("-x c", &body).is_none());
                assert!(scan("-std=c++98", &body).is_none());
            }
        }
        for body in [
            "R\"abc(unterminated)def\"",
            "R\"1234567890abcdefg(x)1234567890abcdefg\"",
            "R\"a b(x)a b\"",
            "R\"a\\b(x)a\\b\"",
            "R\"a(b)\\\na\"\n#include \"not_a_directive\"\n)a\"",
            "R\"(x)\"\n#include MACRO",
        ] {
            assert!(scan("", body).is_none(), "{body}");
        }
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
        // Every option of Objective-C is in the key, and the preprocessor gets it.
        let objc = "-fobjc-arc -fno-objc-arc -fobjc-exceptions -fobjc-arc-exceptions -fobjc-abi-version=2 -fobjc-runtime=macosx-14.0 \
                    -fobjc-weak -fblocks -mmacosx-version-min=12.0 -isysroot /sdk -F /fw -iframework /sys -framework Foundation -lobjc -L/lib";
        let c = parsed(&format!("{objc} -O2 -c -o a.o a.m")).unwrap();
        for option in objc.split_whitespace() {
            assert!(c.options.iter().any(|o| o == option), "{option}");
        }
        assert!(parsed("-x objective-c -c -o a.o a.inc").is_some() && parsed("-c -o a.o a.mm").is_some());
        for line in [
            "a.o b.o -o app", "-shared -o liba.so a.o", "-E a.c -o a.i", "-S -o a.s a.c", "-c a.c", "-c -o a.o", "-v",
            "-c -o a.o a.c b.c", "-c -o a.o -", "-c -o a.o @args", "-c -o a.o -x c -", "-c -o a.o a.f", "-c -o a.o a.c -x c++",
            "-c -o a.o a.c -save-temps", "-c -o a.o a.m -fmodules", "-c -o a.o a.m -fcxx-modules", "-c -o a.o a.m -fapinotes", "-c -o a.o a.m -ObjC", "-c -o a.o a.m -framework",
            "-c -o a.o a.c -fprofile-use=x", "-c -o a.o a.c -fplugin=x",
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
    fn search_directory_entries_must_have_settled_before_compilation() {
        use std::time::Duration;

        let dir = crate::private_tmp::PrivateDir::new("search-dirs").unwrap();
        let cwd = dir.path();
        let c = parsed("-MD -MT x.o -MF x.d -c -o x.o x.c").unwrap();
        let header = cwd.join("config.h");
        fs::write(&header, "").unwrap();
        let md = fs::metadata(&header).unwrap();
        let changed = store::changed(&md).unwrap();
        let dirs = SearchDirSnapshot::capture(&c, cwd);
        let unchanged = |at| search_dirs_unchanged(&c, &dirs, at);
        assert!(!unchanged(changed));
        if md.ctime_nsec() == 0 {
            assert!(!unchanged(changed + Duration::from_secs(1)));
            assert!(!unchanged(changed + Duration::from_secs(2)));
        } else {
            assert!(unchanged(changed.max(md.modified().unwrap()) + Duration::from_millis(1)));
        }
        fs::write(cwd.join("x.o"), "").unwrap();
        fs::write(cwd.join("x.d"), "").unwrap();
        assert!(unchanged(changed + Duration::from_secs(3)));

        // Same name and old enough at verification, but a different file.
        let replacement = cwd.join("new.h");
        fs::write(&replacement, "").unwrap();
        fs::rename(replacement, &header).unwrap();
        assert!(!unchanged(SystemTime::now() + Duration::from_secs(3)));
    }

    #[test]
    fn precompiled_headers_are_keyed_by_their_bytes() {
        let dir = crate::private_tmp::PrivateDir::new("pch-key-test").unwrap();
        let cwd = dir.path().canonicalize().unwrap();
        let at = |name: &str| cwd.join(name).display().to_string();
        let (pch, header) = (at("common.hpp.pch"), at("common.hpp"));
        fs::write(&pch, "one").unwrap();
        fs::write(&header, "#pragma once\n").unwrap();
        fs::write(cwd.join("x.cpp"), "int x;\n").unwrap();
        let c = parsed(&format!("-O2 -include-pch {pch} -c -o x.o x.cpp")).unwrap();
        assert_eq!((c.pch.clone(), c.options.join(" ")), (vec![PathBuf::from(&pch)], format!("-O2 -include-pch {pch}")));
        let keys = |c: &Compile| {
            let k = key(c, "clang", "c++", b"int x;\n", &[], &[], &cwd).unwrap();
            let direct = compute_direct_keys(c, "clang", "c++", &[], &[], &cwd).unwrap();
            (k.shared, k.exact, direct.shared, direct.exact)
        };
        let one = keys(&c);
        fs::write(&pch, "two").unwrap();
        let two = keys(&c);
        assert!(one.0 != two.0 && one.1 != two.1 && one.2 != two.2 && one.3 != two.3);
        fs::write(&pch, "one").unwrap();
        assert_eq!(keys(&c), one);
        // Without it, the same text is another object.
        assert_ne!(keys(&parsed("-O2 -c -o x.o x.cpp").unwrap()).0, one.0);
        // The one the compiler takes in the place of an `-include`.
        let c = parsed(&format!("-O2 -include {header} -c -o x.o x.cpp")).unwrap();
        assert_eq!(c.pch, [PathBuf::from(&pch)]);
        let keyed = c.keyed_pch(&cwd);
        assert!(!has_precompiled_sibling(Path::new(&header), &keyed) && has_precompiled_sibling(Path::new(&header), &[]));
        fs::write(at("other.h.gch"), "gcc").unwrap();
        assert!(has_precompiled_sibling(&cwd.join("other.h"), &keyed));
        // A directory of gcc's, and a file that is not there.
        fs::create_dir(at("dir.h.gch")).unwrap();
        for line in [format!("-include {} -c -o x.o x.cpp", at("dir.h")), format!("-include-pch {} -c -o x.o x.cpp", at("absent.pch"))] {
            assert!(parsed(&line).is_none(), "{line}");
        }
    }

    #[test]
    fn a_precompiled_header_replaced_after_the_direct_keys_saves_no_direct_entry() {
        let dir = crate::private_tmp::PrivateDir::new("pch-direct-test").unwrap();
        let cwd = dir.path().canonicalize().unwrap();
        let pch = cwd.join("h.pch");
        fs::write(&pch, "one").unwrap();
        fs::write(cwd.join("x.c"), "int x;\n").unwrap();
        let c = parsed(&format!("-O2 -include-pch {} -c -o x.o x.c", pch.display())).unwrap();
        let system_dirs = OnceLock::from(Some(SystemSearchDirs { entries: Vec::new(), missing: Vec::new() }));
        let info = CompilerInfo { identity: "clang".into(), file_prefix_map: false, date_time_warning: false, system_dirs };
        let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &cwd, forge: false };
        let text = format!("# 1 \"{}\"\nint x;\n", cwd.join("x.c").display());
        let store = Store::new(&cwd.join("store"));
        let started = SystemTime::now() + std::time::Duration::from_secs(1);
        // The key reads the precompiled header as it is now, as after the
        // preprocessing.
        let save = |dk: &DirectKeys| {
            let key = key_inner(&c, text.as_bytes(), &env, true).unwrap();
            let saved =
                save_direct(&store, Path::new("cc"), &info, "cc", &[], &c, &cwd.join("x.o"), &key, dk, &key.exact, false, &[], &cwd, started);
            (saved, store.read_direct(&dk.exact, MAX_DIRECT_MANIFEST_BYTES).is_some())
        };
        // The direct keys of the first one, and the object of the second.
        let one = compute_direct_keys(&c, "clang", "cc", &[], &[], &cwd).unwrap();
        fs::write(&pch, "two").unwrap();
        assert_eq!(save(&one), (None, false));
        // The same one all along.
        let two = compute_direct_keys(&c, "clang", "cc", &[], &[], &cwd).unwrap();
        assert_eq!(save(&two), (Some(()), true));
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
        for text in [
            "asm(\".incbin \\\"x\\\"\");",
            "f(__builtin_source_location());",
            "#pragma GCC pch_preprocess \"x\"",
        ] {
            assert!(hash("one", "-O2", text).is_none(), "{text}");
        }
        // Forge's objects of a source that names its path are for that path.
        let forge = |worktree: &str, text: &str| {
            let target = format!("/work/{worktree}/target");
            let c = parsed(&format!("-O2 -I{target}/gen -c -o {target}/x.o /dev/null.c")).unwrap();
            let env = KeyEnv { identity: "clang", driver: "c++", prefixes: &[(target, "$FORGE{TARGET}")], remaps: &[], cwd: Path::new("/work"), forge: true };
            key_inner(&c, text.as_bytes(), &env, false).map(|k| k.shared)
        };
        assert_eq!(forge("one", &text("one")).unwrap(), forge("two", &text("two")).unwrap());
        for builtin in ["f(__builtin_FILE());", "f(__builtin_source_location());"] {
            let [one, two] = ["one", "two"].map(|w| forge(w, &(text(w) + builtin)).unwrap());
            assert_ne!(one, two, "{builtin}");
            assert_eq!(one, forge("one", &(text("one") + builtin)).unwrap());
        }
        assert!(matches!(forge("one", r#"asm(".incbin \"x\"");"#), Err(KeyError::OpaqueAsm)));
        assert!(matches!(forge("one", "#pragma GCC pch_preprocess \"x\""), Err(KeyError::OpaqueInput)));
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

        let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &dir, forge: false };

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
        assert!(matches!(key_inner(&c_dbg_clk, text_clk.as_bytes(), &env, true), Err(KeyError::UnverifiedInputs)));
        let (c_rel_clk, text_clk2) = make("-O2", &clock_h);
        assert!(matches!(key_inner(&c_rel_clk, text_clk2.as_bytes(), &env, true), Err(KeyError::UnverifiedInputs)));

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
            let (stored, is_shared) = save(&store, &written, &[], &stale, b"", 1, false).unwrap();
            assert_eq!((stored, is_shared), (old[0].as_str(), true));
            for direct_key in &old[2..] {
                store.write_direct(direct_key, "an entry").unwrap();
            }
            assert!(
                restore(&store, &old[0], true, &output, None, || true).is_some(),
                "{flags}: the old entry is readable"
            );

            let object_served = now[..2]
                .iter()
                .any(|k| restore(&store, k, true, &output, None, || true).is_some());
            let direct_served = now[2..]
                .iter()
                .any(|k| store.read_direct(k, MAX_DIRECT_MANIFEST_BYTES).is_some());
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
    fn short_raw_strings_are_scanned_only_when_both_lexers_agree() {
        for lit in [r#"R"(a)""#, r#"R"(\")""#, r#"R"(\\)""#, r#"R"(\')""#] {
            let code = format!("auto s = {lit};\n#include \"after.h\"\n");
            let info = scan_source_for_direct(code.as_bytes()).expect("same closing quote");
            assert_eq!(info.directives.len(), 1);
            assert_eq!(info.directives[0].name, "after.h");
        }
        for lit in [
            "R\"(foo",
            "R\"(a\\\n)\"",
            "R\"(a)\\\n\"",
            "R\"(a\n#include <other>\n)\"",
            "R\"(a\"x)\"",
            "R\"foo(a)foo\"",
        ] {
            assert!(scan_source_for_direct(lit.as_bytes()).is_none(), "{lit}");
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
            "#include __COMPUTED_HEADER\n",
            "#include_next __COMPUTED_NEXT\n",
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

    /// What the headers of Apple's SDK have, and others do not.
    #[test]
    fn direct_scanner_reads_the_headers_of_frameworks() {
        let scan = |text: &str| scan_source_for_direct(text.as_bytes());
        let names = |text: &str| scan(text).map(|s| s.directives.into_iter().map(|d| d.name).collect::<Vec<_>>());
        assert_eq!(names("#import <Foundation/Foundation.h>\n#import \"a.h\"\n").unwrap(), ["Foundation/Foundation.h", "a.h"]);
        // `AssertMacros.h`: only `save_direct` can say whether something
        // defines the macro.
        let macros = scan("#ifdef ASSERT_INCLUDE\n#include ASSERT_INCLUDE\n#endif\n#include <b.h>\n").unwrap();
        assert_eq!((macros.computed, macros.directives.len()), (vec!["ASSERT_INCLUDE".to_string()], 1));
        assert!(scan("#define HEADER <b.h>\n#include HEADER\n").is_none());
        assert!(scan("#include HEADER\n#define HEADER <b.h>\n").is_none());
        assert!(scan("#include __FILE__\n").is_none());
        assert!(scan("#include HEADER(x)\n").is_none());
        // A comment after a pragma, closed on its line or not.
        assert_eq!(names("#pragma mark /* a */\n#include <b.h>\n").unwrap(), ["b.h"]);
        assert!(scan("#pragma mark /* a\n#include <b.h>\n*/\n").is_none());
        // A comment that asks for a header.
        assert_eq!(names("/* #if __has_include(<c.h>) */\n#include <b.h>\n").unwrap(), ["b.h", "c.h"]);

        let outer = |path: &str| outer_framework(Path::new(path)).map(|p| p.to_str().unwrap().to_string());
        assert_eq!(outer("/F/A.framework/Frameworks/B.framework/Headers/b.h").as_deref(), Some("/F/A.framework"));
        assert_eq!(outer("/F/A.framework/Headers/a.h").as_deref(), Some("/F/A.framework"));
        assert_eq!(outer("/F/a.h"), None);
    }

    /// A macro that names a header and that something defines: the key of the
    /// direct mode cannot say which header it is.
    #[test]
    fn a_macro_is_never_defined_only_when_nothing_has_its_name() {
        let dir = crate::store::test_dir("native-computed-include");
        let record = |name: &str, text: &str| {
            fs::write(dir.join(name), text).unwrap();
            read_file_record(&dir.join(name), Some(false)).unwrap().0
        };
        let user = record("user.h", "#ifdef HEADER\n#include HEADER\n#endif\n");
        let c = parsed("-O2 -c -o a.o a.m").unwrap();
        let path = user.path.clone();
        let mut files = vec![user, record("a.m", "int x;\n")];
        assert!(is_never_defined("HEADER", &path, &c, &files));
        assert!(!is_never_defined("HEADER", &path, &parsed("-DHEADER=<b.h> -c -o a.o a.m").unwrap(), &files));
        for text in ["#define HEADER <b.h>\n", "#define HEA\\\nDER <b.h>\n"] {
            files.push(record("other.h", text));
            assert!(!is_never_defined("HEADER", &path, &c, &files), "{text}");
            files.pop();
        }
        // Nor when a file is another one than the compiler read.
        fs::write(dir.join("a.m"), "int y;\n").unwrap();
        assert!(!is_never_defined("HEADER", &path, &c, &files));
        fs::remove_dir_all(dir).unwrap();
    }

    /// Another version of the SDK at the same path: its headers may be those of
    /// the last one, and the object says the version.
    #[test]
    fn the_settings_of_an_sdk_are_in_the_key() {
        let dir = crate::store::test_dir("native-sdk-settings");
        fs::create_dir_all(dir.join("sdk")).unwrap();
        let key = |args: &str, version: &str| {
            fs::write(dir.join("sdk/SDKSettings.json"), version).unwrap();
            let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &dir, forge: false };
            key_inner(&parsed(args).unwrap(), b"int x;\n", &env, false).unwrap().exact
        };
        for args in ["-isysroot sdk -c -o a.o a.m", "--sysroot sdk -c -o a.o a.m", "--sysroot=sdk -c -o a.o a.m"] {
            assert_ne!(key(args, "26.0"), key(args, "26.1"), "{args}");
            assert_eq!(key(args, "26.0"), key(args, "26.0"), "{args}");
        }
        assert_eq!(key("-c -o a.o a.m", "26.0"), key("-c -o a.o a.m", "26.1"));
        fs::remove_dir_all(dir).unwrap();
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
        // A `.m` file is Objective-C for a C++ driver too.
        for (args, language) in [
            ("-c -o a.o a.m", Some("objective-c")),
            ("-c -o a.o a.mm", Some("objective-c++")),
            ("-c -o a.o a.M", Some("objective-c++")),
            ("-x objective-c -c -o a.o a.c", Some("objective-c")),
            ("-x objective-c++ -c -o a.o a.m", Some("objective-c++")),
            ("-x c -c -o a.o a.m", Some("c")),
        ] {
            let c = parsed(args).unwrap_or_else(|| panic!("should parse: {args}"));
            assert_eq!((infer_language(&c, "cc"), infer_language(&c, "c++")), (language, language), "{args}");
        }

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
        let env = KeyEnv { identity: "clang", driver: "cc", prefixes: &[], remaps: &[], cwd: &dir, forge: false };

        // If the on-disk file changed between reading `text` and `key_inner`,
        // `key_inner` must reject it rather than recording a mismatched FileRecord.
        assert!(matches!(key_inner(&c, b".data\n.byte 2\n", &env, false), Err(KeyError::UnverifiedInputs)));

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
                    resolved: "$FORGE{TARGET}/out/a.c".into(),
                    group: 0,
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
                    resolved: "/tmp/real\th.h".into(),
                    group: 1,
                    link_target: Some("/tmp/real\th.h".into()),
                    settled_id: None,
                },
            ],
            absent: vec!["$FORGE{TARGET}/early/h.h".into()],
            present: vec!["/usr/include/opt.h".into()],
        }];
        let text = serialize_direct_manifest(&entries);
        assert!(text.starts_with("forge-direct\t6\n"));
        assert!(text.contains(&format!("obj\t{}\n", "a".repeat(64))));
        assert_eq!(parse_direct_manifest(&text), Some(entries));

        for bad in [
            "",
            "forge-direct\t1\n",
            "forge-direct\t2\n",
            "forge-direct\t3\n",
            "forge-direct\t4\n",
            "forge-direct\t5\n",
            "forge-direct\t7\n",
            "forge-direct\t6\nentry\nobj\tbad\nobj_shared\t1\nend\n",
            "forge-direct\t6\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nend\n",
            "forge-direct\t6\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tu\tr\t$FORGE{TARGET}/out\nend\n",
            "forge-direct\t6\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tx\tm\t/bad/kind\nend\n",
            "forge-direct\t6\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tu\tg:bad\t/bad/group\nend\n",
            "forge-direct\t6\nentry\nobj\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nobj_shared\t1\nsdir\tu\td:10:20\t/legacy/dev\nend\n",
            "forge-direct\t6\nentry\n",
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
                resolved: src.canonicalize().unwrap().to_str().unwrap().into(),
                group: 0,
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
