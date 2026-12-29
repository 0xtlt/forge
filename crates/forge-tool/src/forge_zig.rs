//! `forge zig`: zig, with Forge's code generation and build store for the
//! objects of `zig build-obj`, `build-exe` and `build-lib`.
//!
//! For one root source file, zig writes the module's optimized LLVM IR
//! (`-femit-llvm-ir`, no object), Forge lowers it ([`forge_llvm_ir`]),
//! compiles and stores the object, and zig links the executable or the
//! library from it with the user's flags. What Forge does not compile, zig
//! compiles alone, as it would without Forge. Every other zig command runs
//! untouched.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use forge::ir::OptSize;
use forge::ir::c_payload::SourceLang;

use crate::hash::{self, Hasher};
use crate::ir_front_end::{
    Compiled, Failure, Mode, Objects, Say, Signals, caught_signal, compile, env_var, exit_code, guarded, mode_from_env, not_run, output, parse_args, program,
    program_digest, refused, run, salt, spawn_and_wait, stopped, timeout, write_object,
};
use crate::private_tmp::PrivateDir;
use crate::store::{FileIdentity, Store};

pub(crate) mod build;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod image;
pub(crate) mod probes;

/// `off`, `cache` or `forge`.
pub(crate) const MODE_ENV: &str = "FORGE_ZIG";
/// The zig to run.
pub(crate) const BIN_ENV: &str = "FORGE_ZIG_BIN";
/// Every setting of `forge zig`.
#[cfg(test)]
pub(crate) const SETTINGS: &[&str] = &[MODE_ENV, BIN_ENV, "FORGE_ZIG_DEBUG_LINES"];

/// The namespace of the keys of `forge zig`'s objects.
const NAMESPACE: &str = "zig-v1";
const OBJECTS: Objects = Objects { crate_name: "zig", output: "zig-object", made_by: "ZIG_OBJECT_BY", compiler: "zig", bad: "forge-zig-bad" };

/// What zig reads from the environment that can change an object: the
/// libc it finds, and the C flags of Nix.
const ZIG_ENV: &[&str] = &[
    "ZIG_LIBC", "NIX_CFLAGS_COMPILE", "NIX_CFLAGS_LINK", "NIX_LDFLAGS", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "SDKROOT", "DEVELOPER_DIR",
];

fn usage() -> &'static str {
    "usage: forge zig [--forge-mode=off|cache|forge] [--forge-explain] [--forge-frontend=ZIG]
                 [--forge-no-embed-ir] <zig command and arguments>

Runs zig with Forge's code generation and build store for `zig build-obj`,
`build-exe` and `build-lib` of one root source file, and for what `zig build`
compiles: `forge zig build-exe -OReleaseFast main.zig`, `forge zig build
-Doptimize=ReleaseFast`. Everything after the Forge options goes to zig
unchanged, and any other zig command runs untouched.

  --forge-mode=MODE     forge: zig writes the LLVM IR, Forge compiles the object
                        and keeps it in the store, zig links (the default);
                        cache: zig compiles, and the store keeps the objects of
                        build-obj; off: zig alone, untouched. Default: FORGE_ZIG,
                        or forge
  --forge-explain       say on stderr what Forge compiled, what the store had, and
                        why zig compiled alone
  --forge-frontend=ZIG  the zig to run. Default: FORGE_ZIG_BIN, or zig on PATH (a
                        mise shim is resolved to the zig it runs)
  --forge-no-embed-ir   leave Forge's IR out of the objects (`.forge.ir`, which
                        link-time optimization reads)

FORGE_ZIG_DEBUG_LINES=1 lets Forge compile Debug executables of zig build
with line tables and without variable and type information.

What Forge does not compile (a Debug build, a construct it has no code for, a
flag it does not know), zig compiles alone. Help on zig: forge zig help."
}

/// `forge zig`.
pub(crate) fn cmd(args: &[String]) -> i32 {
    if matches!(args.first().map(String::as_str), Some("-h" | "--help" | "--forge-help")) {
        println!("{}", usage());
        return 0;
    }
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("forge: {e}\n{}", usage());
            return 2;
        }
    };
    // `forge zig` asks for Forge by name.
    let (from_env, note) = mode_from_env(MODE_ENV, Mode::Forge, std::env::var_os(MODE_ENV).as_deref());
    if let Some(note) = note {
        eprintln!("forge: note: {note}");
    }
    let mode = parsed.mode.unwrap_or(from_env);
    let say = Say { on: parsed.explain, command: "zig" };
    let asked = parsed.frontend.clone().or_else(|| env_var(BIN_ENV));
    if mode != Mode::Off && parsed.rest.first().is_some_and(|command| command == "build") {
        return build::run(&program("zig", asked.as_deref()), mode, !parsed.no_embed_ir, say, &parsed.rest[1..]);
    }
    let kind = parsed.rest.first().and_then(|command| Kind::of(command));
    let Some(kind) = kind.filter(|_| mode != Mode::Off) else {
        match parsed.rest.first() {
            _ if mode == Mode::Off => say.line(format_args!("mode off: zig runs alone")),
            Some(command) => say.line(format_args!("`zig {command}` is not Forge's: zig runs it untouched")),
            None => {}
        }
        let mut command = Command::new(asked.map_or_else(|| PathBuf::from("zig"), PathBuf::from));
        command.args(&parsed.rest);
        return run(command);
    };
    let build = Build { zig: program("zig", asked.as_deref()), kind, mode, embed_ir: !parsed.no_embed_ir, say, args: &parsed.rest[1..] };
    build.run()
}

// ------------------------------------------------------------- zig itself

/// The object format of the `builtin.zig` `--show-builtin` prints.
fn object_format(builtin: &str) -> Option<&str> {
    builtin.lines().find_map(|line| line.trim().strip_prefix("pub const object_format: std.Target.ObjectFormat = .")?.strip_suffix(';'))
}

/// A field of the ZON `zig env` prints, as written.
fn zon_field<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let start = format!(".{name} = \"");
    let at = text.find(&start)? + start.len();
    let len = text[at..].find('"')?;
    Some(&text[at..at + len])
}

// --------------------------------------------------------- the zig command

/// What `zig build-obj`, `build-exe` or `build-lib` makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Obj,
    Exe,
    Lib,
}

impl Kind {
    fn of(command: &str) -> Option<Kind> {
        match command {
            "build-obj" => Some(Kind::Obj),
            "build-exe" => Some(Kind::Exe),
            "build-lib" => Some(Kind::Lib),
            _ => None,
        }
    }

    fn command(self) -> &'static str {
        match self {
            Kind::Obj => "build-obj",
            Kind::Exe => "build-exe",
            Kind::Lib => "build-lib",
        }
    }
}

/// Zig's optimization modes, by their names since zig 0.17 too (`fast`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Debug,
    ReleaseSafe,
    ReleaseFast,
    ReleaseSmall,
}

impl Level {
    fn of(name: &str) -> Option<Level> {
        match name {
            "Debug" | "debug" => Some(Level::Debug),
            "ReleaseSafe" | "safe" => Some(Level::ReleaseSafe),
            "ReleaseFast" | "fast" => Some(Level::ReleaseFast),
            "ReleaseSmall" | "small" => Some(Level::ReleaseSmall),
            _ => None,
        }
    }

    /// The level Forge compiles at: the one zig asks of LLVM.
    fn forge(self) -> (u8, OptSize) {
        match self {
            Level::Debug => (1, OptSize::None),
            Level::ReleaseSafe | Level::ReleaseFast => (3, OptSize::None),
            Level::ReleaseSmall => (2, OptSize::MinSize),
        }
    }
}

/// Options followed by a value, which change nothing of what Forge does.
const WITH_VALUE: &[&str] = &[
    "--name", "-target", "-mcpu", "-O", "--zig-lib-dir", "--cache-dir", "--global-cache-dir", "--color", "--error-limit", "-l", "--library",
    "-needed-l", "--needed-library", "-weak-l", "-weak_library", "-L", "--library-directory", "-rpath", "-framework", "-needed_framework",
    "-needed_library", "-weak_framework", "-F", "-isystem", "-idirafter", "-I", "-D", "--libc", "--sysroot", "--version-script", "-T", "--script",
    "--dynamic-linker", "--version", "--force_undefined", "-z", "--subsystem", "--stack", "--image-base", "--entitlements", "-pagezero_size",
    "-headerpad",
];

/// Options alone that Forge compiles with: what they change of the module
/// is in its IR, or only in the link.
const PLAIN: &[&str] = &[
    "-fstrip", "-fsingle-threaded", "-fno-single-threaded", "-fPIC", "-fno-PIC", "-fPIE", "-fno-PIE", "-ffunction-sections",
    "-fno-function-sections", "-fdata-sections", "-fno-data-sections", "-fomit-frame-pointer", "-fno-omit-frame-pointer", "-fstack-protector",
    "-fno-stack-protector", "-fno-stack-check", "-fno-sanitize-c", "-fno-sanitize-thread", "-fno-fuzz", "-fvalgrind", "-fno-valgrind",
    "-fbuiltin", "-fno-builtin", "-ferror-tracing", "-fno-error-tracing", "-fformatted-panics", "-fno-formatted-panics", "-funwind-tables",
    "-fasync-unwind-tables", "-fno-unwind-tables", "-fllvm", "-flibllvm", "-fclang", "-fno-clang", "-fno-lto", "-fno-incremental", "-mred-zone",
    "-fdll-export-fns", "-fno-dll-export-fns", "-fno-emit-asm", "-fno-emit-llvm-ir", "-fno-emit-llvm-bc", "-fno-emit-h", "-fno-emit-docs",
    "-fno-emit-implib", "-rdynamic", "--gc-sections", "--no-gc-sections", "-dead_strip", "-dead_strip_dylibs", "-headerpad_max_install_names",
    "-ObjC", "--eh-frame-hdr", "--no-eh-frame-hdr", "-feach-lib-rpath", "-fno-each-lib-rpath", "-fallow-shlib-undefined",
    "-fno-allow-shlib-undefined", "-fallow-so-scripts", "-fno-allow-so-scripts", "-fentry", "-fno-entry", "-fsoname", "-fno-soname", "-flld",
    "-fno-lld", "-fno-compiler-rt", "-fubsan-rt", "-fno-ubsan-rt", "-search_paths_first", "-search_paths_first_static", "-search_dylibs_first",
    "-search_static_first", "-search_dylibs_only", "-search_static_only", "--undefined-version", "--no-undefined-version", "--enable-new-dtags",
    "--disable-new-dtags", "--no-dynamic-linker", "-Bsymbolic", "--emit-relocs", "-municode", "--build-id",
];

/// The same, with their value after `=`.
const PLAIN_PREFIX: &[&str] = &[
    "-mcpu=", "-fentry=", "-fsoname=", "-install_name=", "--build-id=", "--compress-debug-sections=", "--sort-section=", "--embed-dir=",
    "-mexec-model=",
];

/// Options alone that change only how zig reports: the key leaves them out.
const UNKEYED: &[&str] = &["-fno-reference-trace", "-freference-trace", "--verbose-link", "--verbose-cc", "--time-report"];

/// Options that leave the module to zig, and why. The store can keep what
/// zig makes of it.
const ZIG_ONLY: &[(&str, &str)] = &[
    ("-fno-llvm", "zig's own code generation (-fno-llvm)"),
    ("-fno-libllvm", "zig's own code generation (-fno-libllvm)"),
    ("-flto", "zig's link-time optimization (-flto)"),
    ("-fsanitize-thread", "ThreadSanitizer (-fsanitize-thread)"),
    ("-fsanitize-c", "the C sanitizer (-fsanitize-c)"),
    ("-ffuzz", "fuzzing instrumentation (-ffuzz)"),
    ("-fstack-check", "stack probes (-fstack-check)"),
    ("-mno-red-zone", "no red zone (-mno-red-zone)"),
    ("-fincremental", "incremental compilation (-fincremental)"),
    ("-fno-strip", "the debug information zig keeps (-fno-strip)"),
];

/// The same, with their value after `=`.
const ZIG_ONLY_PREFIX: &[(&str, &str)] = &[
    ("-mcmodel=", "another code model (-mcmodel)"),
    ("-fsanitize-c=", "the C sanitizer (-fsanitize-c)"),
    ("-fopt-bisect-limit=", "LLVM's bisection (-fopt-bisect-limit)"),
];

/// What files zig links rather than compiles.
fn is_link_input(arg: &str) -> bool {
    let name = arg.rsplit(['/', '\\']).next().unwrap_or(arg);
    [".o", ".obj", ".a", ".lib", ".so", ".dylib", ".tbd", ".dll"].iter().any(|ext| name.ends_with(ext)) || name.contains(".so.")
}

/// What `forge zig` makes of zig's arguments.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    /// The index of the root source file in the arguments.
    root: usize,
    /// The name of what zig makes: `--name`, or the root's stem.
    name: String,
    /// Whether `--name` gives it.
    named: bool,
    /// The index of `-femit-bin[=PATH]`.
    emit: Option<usize>,
    /// An explicit local cache takes precedence over ZIG_LOCAL_CACHE_DIR.
    local_cache: Option<PathBuf>,
    /// Where `build-obj` writes the object.
    object: PathBuf,
    level: Level,
    /// `build-lib -dynamic`.
    dynamic: bool,
    /// The arguments the key leaves out: where zig writes, and how it
    /// reports.
    unkeyed: Vec<usize>,
    /// Why the store does not keep the object, if it does not.
    no_store: Option<String>,
    /// Why Forge does not compile the module, if it does not.
    no_forge: Option<String>,
}

impl Plan {
    /// The plan for `args`, the arguments after zig's command, or why zig
    /// runs alone.
    fn of(kind: Kind, args: &[String]) -> Result<Plan, String> {
        let mut plan = Plan {
            root: 0,
            name: String::new(),
            named: false,
            emit: None,
            object: PathBuf::new(),
            local_cache: None,
            level: Level::Debug,
            dynamic: false,
            unkeyed: Vec::new(),
            no_store: None,
            no_forge: None,
        };
        let (mut root, mut name, mut emit, mut target) = (None, None, None, None);
        let mut i = 0;
        while let Some(arg) = args.get(i) {
            let at = i;
            i += 1;
            let a = arg.as_str();
            if !a.starts_with('-') {
                if a.starts_with('@') {
                    return Err(format!("the response file {a}"));
                }
                if a.ends_with(".zig") {
                    if root.replace(at).is_some() {
                        return Err("two root source files".into());
                    }
                } else if kind == Kind::Obj || !is_link_input(a) {
                    return Err(format!("{a}: Forge compiles one root .zig file"));
                }
                continue;
            }
            if WITH_VALUE.contains(&a) {
                let value = args.get(i).ok_or_else(|| format!("{a} needs a value"))?;
                i += 1;
                match a {
                    "--name" => name = Some(value.as_str()),
                    "-target" => target = Some(value.as_str()),
                    "-O" => plan.level = Level::of(value).ok_or_else(|| format!("-O {value}"))?,
                    "--zig-lib-dir" => plan.no_store = Some("--zig-lib-dir names the standard library: its files are not in the key".into()),
                    "--cache-dir" => {
                        plan.local_cache = Some(PathBuf::from(value));
                        plan.unkeyed.extend([at, at + 1]);
                    }
                    "--global-cache-dir" | "--color" | "--error-limit" => plan.unkeyed.extend([at, at + 1]),
                    _ => {}
                }
                continue;
            }
            let both = |why: String| (Some(why.clone()), Some(why));
            if PLAIN.contains(&a) || (a == "-fcompiler-rt" && kind != Kind::Obj) {
            } else if UNKEYED.contains(&a) || a.starts_with("-freference-trace=") || a.starts_with("-j") {
                plan.unkeyed.push(at);
            } else if a == "-dynamic" || a == "-static" {
                plan.dynamic = a == "-dynamic";
            } else if a == "-femit-bin" || a.starts_with("-femit-bin=") {
                emit = a.strip_prefix("-femit-bin=");
                plan.emit = Some(at);
            } else if let Some(level) = a.strip_prefix("-O") {
                plan.level = Level::of(level).ok_or_else(|| format!("-O{level}"))?;
            } else if ["-l", "-L", "-I", "-D", "-F", "-T"].iter().any(|p| a.len() > 2 && a.starts_with(p)) || PLAIN_PREFIX.iter().any(|p| a.starts_with(p)) {
            } else if let Some((_, why)) = ZIG_ONLY.iter().find(|(flag, _)| *flag == a).or_else(|| ZIG_ONLY_PREFIX.iter().find(|(p, _)| a.starts_with(p))) {
                plan.no_forge.get_or_insert_with(|| why.to_string());
            } else if a == "-fcompiler-rt" {
                plan.no_forge.get_or_insert_with(|| "compiler-rt in the object (-fcompiler-rt)".into());
            } else if a == "-fno-emit-bin" {
                (plan.no_store, plan.no_forge) = both("no object (-fno-emit-bin)".into());
            } else if a.starts_with("-ofmt=") {
                // zig writes another file than the object, which may be there
                // from another build.
                (plan.no_store, plan.no_forge) = both(format!("another object format ({a})"));
            } else if a.starts_with("-femit-") {
                (plan.no_store, plan.no_forge) = both(format!("another output than the object ({a})"));
            } else {
                return Err(format!("Forge does not know {a}"));
            }
        }
        let root = root.ok_or("no root source file")?;
        let stem = Path::new(&args[root]).file_stem().and_then(OsStr::to_str).filter(|s| !s.is_empty()).ok_or("the root source file has no name")?;
        plan.root = root;
        plan.name = name.unwrap_or(stem).to_string();
        plan.named = name.is_some();
        let windows = target.map_or(cfg!(windows), |t| t.contains("windows") || t.contains("uefi"));
        plan.object = PathBuf::from(emit.map_or_else(|| format!("{}{}", plan.name, if windows { ".obj" } else { ".o" }), str::to_string));
        if plan.level == Level::Debug {
            plan.no_forge.get_or_insert_with(|| "a Debug build: zig keeps its debug information".into());
        }
        Ok(plan)
    }

    /// Zig 0.16 and 0.17 can reuse parsed sources by inode, length and mtime.
    /// Even after a fresh content hash misses in our store, a restored
    /// timestamp could then put the previous object's bytes under the
    /// new key. Give each producer a fresh local cache within the user's
    /// requested location. Zig still shares the standard library cache.
    fn workspace(&self, isolate: bool) -> io::Result<PrivateDir> {
        if isolate && let Some(parent) = self.local_cache.clone().or_else(|| std::env::var_os("ZIG_LOCAL_CACHE_DIR").map(PathBuf::from)) {
            fs::create_dir_all(&parent)?;
            match PrivateDir::new_in(&parent, "zig") {
                // A shared cache is a valid Zig setting, but not a safe
                // parent for our private inputs. Keep the isolation.
                Err(e) if e.kind() == io::ErrorKind::PermissionDenied => (),
                other => return other,
            }
        }
        PrivateDir::new("zig")
    }

    fn keyed<'a>(&self, args: &'a [String]) -> impl Iterator<Item = &'a String> {
        args.iter().enumerate().filter(|(i, _)| self.emit != Some(*i) && !self.unkeyed.contains(i)).map(|(_, a)| a)
    }

    /// The arguments without `-femit-bin`.
    fn without_emit<'a>(&self, args: &'a [String]) -> impl Iterator<Item = &'a String> {
        args.iter().enumerate().filter(|(i, _)| self.emit != Some(*i)).map(|(_, a)| a)
    }
}

// ------------------------------------------------------ the module's files

/// The most files a module's key reads: past it, links that lead back to
/// their own directory would name files without end.
const MAX_FILES: usize = 10_000;

/// The module's own files: `root`, and what its `@import`s and `@embedFile`s
/// name, transitively, with the digests of their contents. The standard
/// library is zig's, whose version and directory are in the key.
///
/// zig finds a file from the path of the file that names it, as written:
/// `.` and `..` are taken as names, and a link on the way is not followed
/// to where it leads first.
pub(crate) fn module_files(root: &Path) -> Result<BTreeMap<PathBuf, String>, String> {
    module_files_except(root, &[])
}

/// The Hub supplies generated imports in the private source tree. Do not
/// try to read those paths in the original project.
pub(crate) fn module_files_except(root: &Path, generated: &[PathBuf]) -> Result<BTreeMap<PathBuf, String>, String> {
    let mut files = BTreeMap::new();
    // Visit all imports before embedded assets. A file can be both,
    // in either source order, and must then contribute its own imports.
    let mut todo = VecDeque::from([(lexical(root), Input::Import)]);
    while let Some((path, kind)) = todo.pop_front() {
        if files.contains_key(&path) || generated.contains(&path) {
            continue;
        }
        if files.len() == MAX_FILES {
            return Err(format!("the module has more than {MAX_FILES} files"));
        }
        let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        files.insert(path.clone(), hash::hex_of(&bytes));
        if kind == Input::Embed || path.extension() != Some(OsStr::new("zig")) {
            continue;
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| format!("{} is not UTF-8", path.display()))?;
        let dir = path.parent().unwrap_or(Path::new("."));
        for (file, kind) in referenced_files(text).map_err(|why| format!("{}: {why}", path.display()))? {
            let item = (lexical(&dir.join(file)), kind);
            match kind {
                Input::Import => todo.push_front(item),
                Input::Embed => todo.push_back(item),
            }
        }
    }
    Ok(files)
}

/// `path` with its `.` and `..` resolved as names, as zig resolves them.
fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => out.push(".."),
            },
            other => out.push(other),
        }
    }
    out
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Input {
    Import,
    Embed,
}

/// The files a Zig source names in `@import` and `@embedFile`. A module of
/// zig's own (`std`, `builtin`, `root`) is no file; another module, a path
/// that is not a plain string literal, or `@cImport` (C headers) leave the
/// files unknown.
fn referenced_files(text: &str) -> Result<Vec<(&str, Input)>, String> {
    let b = text.as_bytes();
    let line_end = |i: usize| b[i..].iter().position(|&c| c == b'\n').map_or(b.len(), |n| i + n);
    let mut files = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => i = line_end(i),
            b'\\' if b.get(i + 1) == Some(&b'\\') => i = line_end(i),
            quote @ (b'"' | b'\'') => {
                i += 1;
                while i < b.len() && b[i] != quote && b[i] != b'\n' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
            }
            b'@' => {
                let start = i + 1;
                i = start + b[start..].iter().take_while(|c| c.is_ascii_alphanumeric() || **c == b'_').count();
                match &text[start..i] {
                    "cImport" => return Err("@cImport reads C headers".into()),
                    builtin @ ("import" | "embedFile") => {
                        let path = string_argument(text, i).ok_or_else(|| format!("@{builtin} of something else than a plain string literal"))?;
                        match path {
                            "std" | "builtin" | "root" if builtin == "import" => {}
                            _ if builtin == "import" && !path.ends_with(".zig") && !path.ends_with(".zon") => {
                                return Err(format!("@import(\"{path}\") names a module of the command line"));
                            }
                            _ => files.push((path, if builtin == "import" { Input::Import } else { Input::Embed })),
                        }
                    }
                    _ => {}
                }
            }
            _ => i += 1,
        }
    }
    Ok(files)
}

/// The string literal in `( "..." )` at `at`, without escapes.
fn string_argument(text: &str, at: usize) -> Option<&str> {
    let rest = text[at..].trim_start().strip_prefix('(')?.trim_start().strip_prefix('"')?;
    let end = rest.find(['"', '\\', '\n'])?;
    let after = rest[end..].strip_prefix('"')?.trim_start();
    (after.starts_with(')') || after.starts_with(',')).then(|| &rest[..end])
}

// -------------------------------------------------------------- the build

/// One `zig build-obj`, `build-exe` or `build-lib`.
struct Build<'a> {
    zig: PathBuf,
    kind: Kind,
    mode: Mode,
    embed_ir: bool,
    say: Say,
    /// zig's arguments after its command.
    args: &'a [String],
}

/// How a build ends.
enum End {
    Code(i32),
    Status(ExitStatus),
    /// zig compiles alone, from the arguments as given.
    Zig,
}

/// The key of a module's object, and the files it read.
struct Key {
    hex: String,
    compiler: probes::Toolchain,
    /// The root source file.
    root: PathBuf,
    /// The module's files, with the digests of their contents.
    files: BTreeMap<PathBuf, String>,
}

impl Key {
    fn isolate_sources(&self) -> bool {
        self.compiler.version.starts_with("0.16.") || self.compiler.version.starts_with("0.17.")
    }

    fn configure_cache(&self, command: &mut Command, dir: &Path) {
        if self.isolate_sources() {
            command.arg("--cache-dir").arg(dir);
        }
    }

    /// Why an object compiled since the key read the module's files is not
    /// the one of the key, if it is not: a file changed in the meantime.
    fn changed(&self) -> Option<String> {
        if !self.compiler.valid() {
            return Some("Zig changed while compiling".into());
        }
        match module_files(&self.root) {
            Ok(files) if files == self.files => None,
            Ok(_) => Some("a file of the module changed while it compiled".into()),
            Err(why) => Some(why),
        }
    }
}

impl Build<'_> {
    fn run(mut self) -> i32 {
        let plan = match Plan::of(self.kind, self.args) {
            Ok(plan) => plan,
            Err(why) => {
                self.say.line(format_args!("zig {} runs alone: {why}", self.kind.command()));
                return self.zig_alone();
            }
        };
        let end = self.build(&plan);
        // A signal that stopped the build ends this command as it would
        // have ended zig.
        if let Some(status) = caught_signal() {
            return exit_code(status);
        }
        match end {
            End::Code(code) => code,
            End::Status(status) => exit_code(status),
            End::Zig => self.zig_alone(),
        }
    }

    /// What zig makes, for the messages: the object, or the name.
    fn label(&self, plan: &Plan) -> String {
        match self.kind {
            Kind::Obj => plan.object.display().to_string(),
            _ => plan.name.clone(),
        }
    }

    fn embeds_ir(&self, plan: &Plan) -> bool {
        self.embed_ir
            && match self.kind {
                Kind::Obj => true,
                Kind::Lib => !plan.dynamic,
                Kind::Exe => false,
            }
    }

    fn build(&mut self, plan: &Plan) -> End {
        let label = self.label(plan);
        let mut forge = self.mode == Mode::Forge && plan.no_forge.is_none();
        if let (Mode::Forge, Some(why)) = (self.mode, &plan.no_forge) {
            self.say.line(format_args!("{label}: zig compiles it: {why}"));
        }
        if self.kind != Kind::Obj && !forge {
            return End::Zig;
        }
        let key = match plan.no_store.clone().map_or_else(|| self.key(plan, forge), Err) {
            Ok(key) => Some(key),
            Err(why) => {
                self.say.line(format_args!("{label}: not stored: {why}"));
                None
            }
        };
        let store = key.as_ref().and_then(|_| {
            Store::open(&Store::default_root()).map_err(|e| self.say.line(format_args!("{label}: not stored: the store: {e}"))).ok()
        });
        let stored = store.as_ref().zip(key.as_ref());
        if !forge && stored.is_none() {
            return End::Zig;
        }
        // From here on, a signal that stops the build lets it remove its
        // temporary directory first.
        let _signals = Signals::catch();
        let temp = match plan.workspace(key.as_ref().is_some_and(Key::isolate_sources)) {
            Ok(temp) => temp,
            Err(e) => {
                self.say.line(format_args!("{label}: zig compiles it: no temporary directory: {e}"));
                return End::Zig;
            }
        };
        let object = match self.kind {
            Kind::Obj => plan.object.clone(),
            _ => temp.path().join(format!("{}.o", plan.name)),
        };
        if let Some((store, key)) = stored
            && let Some((by, _)) = OBJECTS.restore(store, &key.hex, &object)
        {
            self.say.line(format_args!("{label}: from the store (compiled by {by})"));
            return self.link(plan, &object, Some(key), None);
        }
        if forge
            && let Some((store, key)) = stored
            && let Some(why) = OBJECTS.known_bad(store, &key.hex)
        {
            self.say.line(format_args!("{label}: zig compiles it, as the last time: {why}"));
            forge = false;
        }
        if forge {
            // The SDK lookup depends only on the command. Overlap it
            // with IR generation when the user has spare jobs.
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let (compiled, sdk) = std::thread::scope(|scope| {
                let lookup = if self.system_link(plan, key.as_ref())
                    && image::missing(self, plan).is_some()
                    && probes::overlap_queries(&self.command(self.args), std::thread::available_parallelism().map_or(1, |n| n.get()), |k| std::env::var(k).ok())
                {
                    std::thread::Builder::new().spawn_scoped(scope, image::sdk).ok()
                } else {
                    None
                };
                let compiled = self.forge_object(plan, temp.path(), key.as_ref());
                (compiled, lookup.and_then(|worker| worker.join().ok().flatten()))
            });
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            let (compiled, sdk) = (self.forge_object(plan, temp.path(), key.as_ref()), None);
            match compiled {
                Ok((done, zig)) => {
                    if let Err(e) = write_object(&object, &done.object) {
                        self.say.line(format_args!("{label}: zig compiles it: cannot write {}: {e}", object.display()));
                        return End::Zig;
                    }
                    let kept = stored.map(|(store, key)| keep(store, key, &done.object, "Forge"));
                    let ms = |d: Duration| d.as_secs_f64() * 1e3;
                    self.say.line(format_args!(
                        "{label}: compiled by Forge in {:.1} ms ({} functions; zig wrote the IR in {:.1} ms; {}){}",
                        ms(done.took),
                        done.functions,
                        ms(zig),
                        if done.payload > 0 { format!("{} bytes of .forge.ir", done.payload) } else { "no .forge.ir".into() },
                        match kept {
                            Some(Ok(())) => ", stored".to_string(),
                            Some(Err(why)) => format!(", not stored: {why}"),
                            None => String::new(),
                        }
                    ));
                    return self.link(plan, &object, key.as_ref(), sdk);
                }
                Err(Failure::Stopped(status)) => return End::Status(status),
                Err(Failure::Refused { reason, lasting }) => {
                    self.say.line(format_args!("{label}: zig compiles it: {reason}"));
                    if !lasting {
                        // zig's object would stand for Forge's the next time
                        // too, when Forge may compile the module.
                        if self.kind == Kind::Obj && stored.is_some() {
                            self.say.line(format_args!("{label}: not stored: Forge may compile it the next time"));
                        }
                        return End::Zig;
                    }
                    if self.kind != Kind::Obj
                        && let Some((store, key)) = stored
                    {
                        let _ = OBJECTS.record_bad(store, &key.hex, &reason);
                    }
                }
            }
        }
        let (Kind::Obj, Some((store, key))) = (self.kind, stored) else { return End::Zig };
        // zig compiles the object, and the store keeps it: what zig wrote
        // now, not a file an earlier build left there.
        let before = FileIdentity::from_path(&object);
        let mut command = self.command(self.args);
        key.configure_cache(&mut command, temp.path());
        let status = match spawn_and_wait(&mut command) {
            Ok(status) => status,
            Err(e) => return End::Code(not_run(&command, &e)),
        };
        if status.success() {
            let kept = match FileIdentity::from_path(&object) {
                Some(after) if Some(after) != before => fs::read(&object).map_err(|e| e.to_string()).and_then(|bytes| keep(store, key, &bytes, "zig")),
                _ => Err(format!("zig did not write {}", object.display())),
            };
            match kept {
                Ok(()) => self.say.line(format_args!("{label}: compiled by zig, stored")),
                Err(why) => self.say.line(format_args!("{label}: compiled by zig, not stored: {why}")),
            }
        }
        End::Status(status)
    }

    /// The key of the object: what zig compiles (its version, standard
    /// library, resolved target and settings, the module's files) and what
    /// compiles it (zig itself, and Forge).
    fn key(&mut self, plan: &Plan, forge: bool) -> Result<Key, String> {
        if env_var("ZIG_LIB_DIR").is_some() {
            return Err("ZIG_LIB_DIR names the standard library: its files are not in the key".into());
        }
        // `--show-builtin` gives the target, processor, features and modes
        // zig resolves from the arguments, `env` the standard library.
        // A builtin description depends on the flags, not the root file.
        // Keep every path, including the root, in the object key below.
        let mut command = self.command(self.args.iter().enumerate()
            .filter(|(i, _)| *i != plan.root && Some(*i) != plan.emit)
            .map(|(_, arg)| arg));
        let (builtin, compiler) = probes::describe(&mut command)?;
        // Pin IR emission, native compilation, fallback and linking to the
        // executable that supplied the key, even if a launcher switches.
        self.zig = PathBuf::from(&compiler.zig_exe);
        self.writes_the_object(plan, object_format(&builtin))?;
        let salt = salt("forge store v2 forge zig salt").ok_or("no digest of forge itself")?;
        let cwd = std::env::current_dir().map_err(|e| format!("the working directory: {e}"))?;
        let root = cwd.join(&self.args[plan.root]);
        let files = module_files(&root)?;
        let mut h = Hasher::derive_key("forge store v2 forge zig");
        h.field(NAMESPACE);
        h.field(self.kind.command());
        h.field([forge as u8, (forge && self.embeds_ir(plan)) as u8]);
        h.field(salt);
        compiler.key(&mut h, &builtin);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(target) = &compiler.ir_target {
            for arg in target {
                h.field(arg);
            }
        }
        h.field(cwd.as_os_str().as_encoded_bytes());
        for arg in plan.keyed(self.args) {
            h.field(arg);
        }
        h.field([0]);
        for name in ZIG_ENV {
            h.field(name);
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        for (path, digest) in &files {
            h.field(path.as_os_str().as_encoded_bytes());
            h.field(digest);
        }
        Ok(Key { hex: h.hex(), compiler, root, files })
    }

    /// Refuses the store what is not an object at the path the plan says:
    /// a file of another format than ELF, Mach-O or COFF (`--show-builtin`
    /// gives it), or an object of `build-obj` that zig writes elsewhere.
    fn writes_the_object(&self, plan: &Plan, format: Option<&str>) -> Result<(), String> {
        let extension = match format {
            Some("elf" | "macho") => "o",
            Some("coff") => "obj",
            Some(other) => return Err(format!("zig writes a file of the {other} format, not an object")),
            None => return Err("zig --show-builtin gives no object format".into()),
        };
        let at_its_default = !plan.emit.is_some_and(|i| self.args[i].starts_with("-femit-bin="));
        if self.kind == Kind::Obj && at_its_default && plan.object.extension() != Some(OsStr::new(extension)) {
            return Err(format!("zig writes a .{extension} file, not {}", plan.object.display()));
        }
        Ok(())
    }

    /// The object Forge compiles from the IR zig writes, and how long zig took
    /// to write it.
    fn forge_object(&self, plan: &Plan, dir: &Path, key: Option<&Key>) -> Result<(Compiled, Duration), Failure> {
        let ir = dir.join(format!("{}.ll", plan.name));
        let mut emit_ir = OsString::from("-femit-llvm-ir=");
        emit_ir.push(&ir);
        let mut command = self.command(plan.without_emit(self.args));
        if let Some(key) = key {
            key.configure_cache(&mut command, dir);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.system_link(plan, key)
            && !self.embeds_ir(plan)
            && let Some(target) = key.and_then(|k| k.compiler.ir_target.as_ref())
        {
            command.args(target);
        }
        command.args(["-fllvm".into(), "-fno-emit-bin".into(), emit_ir]);
        let started = Instant::now();
        let out = output(&mut command).map_err(|e| refused(format!("zig: {e}"), false))?;
        if stopped(out.status) {
            return Err(Failure::Stopped(out.status));
        }
        if !out.status.success() {
            return Err(refused(format!("zig did not write the LLVM IR ({})", out.status), false));
        }
        let zig = started.elapsed();
        let text = fs::read_to_string(&ir).map_err(|e| refused(format!("the LLVM IR: {e}"), false))?;
        let (level, size) = plan.level.forge();
        let embed = self.embeds_ir(plan);
        let compiled = guarded(timeout(), move || compile(SourceLang::Zig, &text, level, size, embed))?;
        Ok((compiled, zig))
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn system_link(&self, plan: &Plan, key: Option<&Key>) -> bool {
        self.kind == Kind::Exe
            && key.is_some_and(|k| probes::apple::supported(&k.compiler.version))
            && self.args.iter().any(|a| a == "-lc")
            && self.args.iter().enumerate().all(|(i, a)| {
                i == plan.root
                    || Some(i) == plan.emit
                    || matches!(a.as_str(), "-OReleaseFast" | "-OReleaseSmall" | "-OReleaseSafe" | "-Ofast" | "-Osmall" | "-Osafe" | "-lc")
                    || a.strip_prefix("-j").is_some_and(|n| n.parse::<usize>().is_ok_and(|j| j > 0))
            })
            && std::env::var_os("ZIG_VERBOSE_LINK").is_none()
    }

    /// Ends the build with `object`: zig links it into the executable or the
    /// library, with the arguments as given but for the root source file.
    fn link(&self, plan: &Plan, object: &Path, _key: Option<&Key>, _sdk: Option<PathBuf>) -> End {
        if self.kind == Kind::Obj {
            return End::Code(0);
        }
        let mut args = self.args.to_vec();
        let Some(path) = object.to_str() else { return End::Zig };
        args[plan.root] = path.to_string();
        // zig names what it makes after its first input, which is no longer
        // the root source file when an object or an archive comes first.
        if !plan.named {
            args.extend(["--name".to_string(), plan.name.clone()]);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let image = if self.system_link(plan, _key)
            && let Some(key) = _key
            && probes::apple::libc_only(object)
        {
            args.push("-fno-compiler-rt".into());
            image::Image::query(self, plan, key, object, _sdk).map(|image| (image, key))
        } else {
            None
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some((image, _)) = &image {
            if let Some(how) = image.restore() {
                if let Err(end) = image.publish(|| self.link(plan, object, None, None)) {
                    return end;
                }
                self.say.line(format_args!("{}: reused Zig link from the store ({how})", plan.name));
                return End::Code(0);
            }
            image.redirect(plan, &mut args);
        }
        let started = Instant::now();
        match output(&mut self.command(&args)) {
            Ok(out) if out.status.success() => {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let out = {
                    let mut out = out;
                    if let Some((image, key)) = image {
                        image.finish(self, key, object, &mut out);
                        if let Err(end) = image.publish(|| self.link(plan, object, None, None)) {
                            return end;
                        }
                    }
                    out
                };
                let _ = io::stdout().write_all(&out.stdout);
                let _ = io::stderr().write_all(&out.stderr);
                self.say.line(format_args!("{}: linked by zig in {:.1} ms", plan.name, started.elapsed().as_secs_f64() * 1e3));
                End::Code(0)
            }
            Ok(out) if stopped(out.status) => End::Status(out.status),
            Ok(out) => {
                let why = String::from_utf8_lossy(&out.stderr);
                let why = why.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
                self.say.line(format_args!("{}: zig did not link Forge's object ({}{why}): zig compiles alone", plan.name, out.status));
                End::Zig
            }
            Err(e) => {
                self.say.line(format_args!("{}: zig did not link Forge's object ({e}): zig compiles alone", plan.name));
                End::Zig
            }
        }
    }

    fn command<S: AsRef<OsStr>>(&self, args: impl IntoIterator<Item = S>) -> Command {
        let mut command = Command::new(&self.zig);
        command.arg(self.kind.command()).args(args);
        command
    }

    /// Runs zig with the arguments as given, in place of this process when
    /// it can.
    fn zig_alone(&self) -> i32 {
        run(self.command(self.args))
    }
}

fn query(command: &mut Command) -> io::Result<Child> {
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    crate::child::spawn(command)
}

fn answer(child: io::Result<Child>, what: &str) -> Result<String, String> {
    let out = child.and_then(Child::wait_with_output).map_err(|e| format!("zig {what}: {e}"))?;
    if !out.status.success() {
        return Err(format!("zig {what}: {}", out.status));
    }
    String::from_utf8(out.stdout).map_err(|_| format!("zig {what}: not UTF-8"))
}

// ------------------------------------------------------------------ store

/// Keeps `object`, compiled since `key` read the module's files, unless one
/// of them changed in the meantime.
fn keep(store: &Store, key: &Key, object: &[u8], by: &str) -> Result<(), String> {
    if let Some(why) = key.changed() {
        return Err(why);
    }
    match OBJECTS.put(store, &key.hex, object, by, &[]) {
        Ok(true) => Ok(()),
        Ok(false) => Err("a collection of the store runs (forge store gc)".into()),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[cfg(unix)]
    #[test]
    fn a_shared_local_cache_uses_a_private_workspace_elsewhere() {
        use std::os::unix::fs::PermissionsExt;
        let temp = PrivateDir::new("zig-shared").unwrap();
        let cache = temp.path().join("shared");
        fs::create_dir(&cache).unwrap();
        fs::set_permissions(&cache, fs::Permissions::from_mode(0o777)).unwrap();
        let args = strings(&["--cache-dir", cache.to_str().unwrap(), "main.zig"]);
        let plan = Plan::of(Kind::Obj, &args).unwrap();
        let workspace = plan.workspace(true).unwrap();
        assert!(!workspace.path().starts_with(&cache));
        assert_eq!(fs::read_dir(cache).unwrap().count(), 0);
    }

    #[test]
    fn zig_settings_never_reach_rust_compilations() {
        for name in SETTINGS {
            assert!(name.starts_with("FORGE_ZIG"));
            assert!(!crate::wrapper::tracks_env(name), "{name} is in the keys of Rust units");
        }
    }

    fn plan(kind: Kind, args: &str) -> Result<Plan, String> {
        Plan::of(kind, &strings(&args.split_whitespace().collect::<Vec<_>>()))
    }

    #[test]
    fn object_names_follow_the_host_target_and_explicit_output() {
        let object = |args| plan(Kind::Obj, args).unwrap().object;
        assert_eq!(object("k.zig"), Path::new(if cfg!(windows) { "k.obj" } else { "k.o" }));
        assert_eq!(object("k.zig -target x86_64-linux"), Path::new("k.o"));
        assert_eq!(object("k.zig -target x86_64-windows"), Path::new("k.obj"));
        assert_eq!(object("k.zig -femit-bin=out/custom.bin"), Path::new("out/custom.bin"));
    }

    #[test]
    fn plans_of_zig_commands() {
        let p = plan(Kind::Obj, "-OReleaseFast src/k.zig -mcpu=baseline -fstrip").unwrap();
        assert_eq!((p.root, p.name.as_str(), p.level), (1, "k", Level::ReleaseFast));
        assert_eq!(p.object, Path::new(if cfg!(windows) { "k.obj" } else { "k.o" }));
        assert_eq!((p.named, p.emit, p.no_store, p.no_forge), (false, None, None, None));

        let p = plan(Kind::Obj, "-O ReleaseSmall --name kern k.zig -femit-bin=out/x.o --color off -j4 -target x86_64-windows").unwrap();
        assert_eq!((p.root, p.name.as_str(), p.object.as_path(), p.level), (4, "kern", Path::new("out/x.o"), Level::ReleaseSmall));
        assert!(p.named);
        assert_eq!((p.emit, p.unkeyed.clone()), (Some(5), vec![6, 7, 8]));
        let args = strings(&"-O ReleaseSmall --name kern k.zig -femit-bin=out/x.o --color off -j4 -target x86_64-windows".split(' ').collect::<Vec<_>>());
        assert_eq!(p.keyed(&args).cloned().collect::<Vec<_>>(), strings(&["-O", "ReleaseSmall", "--name", "kern", "k.zig", "-target", "x86_64-windows"]));
        assert_eq!(plan(Kind::Obj, "-OReleaseFast k.zig -target x86_64-windows").unwrap().object, Path::new("k.obj"));

        // Debug builds, and flags of zig's code generation, stay zig's.
        let p = plan(Kind::Obj, "k.zig").unwrap();
        assert!(p.no_forge.unwrap().contains("Debug") && p.no_store.is_none());
        let p = plan(Kind::Obj, "-OReleaseFast -fno-llvm k.zig").unwrap();
        assert!(p.no_forge.unwrap().contains("-fno-llvm") && p.no_store.is_none());
        let p = plan(Kind::Obj, "-OReleaseFast -femit-asm=k.s k.zig").unwrap();
        assert!(p.no_forge.is_some() && p.no_store.is_some());
        let p = plan(Kind::Obj, "-OReleaseFast --zig-lib-dir /l k.zig").unwrap();
        assert!(p.no_forge.is_none() && p.no_store.is_some());
        assert!(plan(Kind::Obj, "-OReleaseFast -fcompiler-rt k.zig").unwrap().no_forge.is_some());
        // zig writes another file than the object, which an earlier build
        // may have left.
        let p = plan(Kind::Obj, "-OReleaseFast -ofmt=c k.zig").unwrap();
        assert!(p.no_forge.unwrap().contains("-ofmt=c") && p.no_store.unwrap().contains("-ofmt=c"));
        // zig keeps the debug information it is asked to keep.
        let p = plan(Kind::Exe, "-OReleaseFast -fno-strip main.zig").unwrap();
        assert!(p.no_forge.unwrap().contains("-fno-strip") && p.no_store.is_none());

        // Executables and libraries link other files.
        let p = plan(Kind::Exe, "-OReleaseFast main.zig helper.o -lc -L. -l z libx.a -dynamic").unwrap();
        assert_eq!((p.root, p.name.as_str(), p.dynamic), (1, "main", true));
        assert!(plan(Kind::Exe, "-OReleaseFast -fcompiler-rt main.zig").unwrap().no_forge.is_none());

        for bad in [
            "-OReleaseFast",
            "a.zig b.zig",
            "k.zig helper.o",
            "k.zig c.c",
            "k.zig @args",
            "k.zig --unknown-flag",
            "k.zig -Mfoo=foo.zig",
            "k.zig -OFast",
            "k.zig -O",
            "k.zig --show-builtin",
        ] {
            assert!(plan(Kind::Obj, bad).is_err(), "{bad}");
        }
        assert!(plan(Kind::Exe, "main.zig c.c").is_err());
    }

    #[test]
    fn files_a_zig_source_names() {
        let source = r#"
const std = @import("std");
const b = @import("builtin");
const util = @import( "util.zig" );
const cfg = @import("cfg.zon");
// const gone = @import("commented.zig");
const text = "@import(\"in_a_string.zig\")";
const c = '"';
const long =
    \\ @import("multiline.zig")
;
const data = @embedFile("data/table.bin");
const x = @"weird name";
"#;
        assert_eq!(referenced_files(source).unwrap(), [("util.zig", Input::Import), ("cfg.zon", Input::Import), ("data/table.bin", Input::Embed)]);
        for (bad, why) in [
            ("const m = @import(\"mod\");", "module"),
            ("const c = @cImport(@cInclude(\"a.h\"));", "@cImport"),
            ("const d = @embedFile(name);", "string literal"),
            ("const d = @embedFile(\"a\\\\b\");", "string literal"),
        ] {
            assert!(referenced_files(bad).unwrap_err().contains(why), "{bad}");
        }
    }

    #[test]
    fn embedded_bytes_are_only_parsed_when_also_imported() {
        let dir = crate::private_tmp::PrivateDir::new("zig-embed").unwrap();
        let file = |name| dir.path().join(name);
        fs::write(file("asset.zig"), [0xff]).unwrap();
        fs::write(file("main.zig"), r#"const a = @embedFile("asset.zig");"#).unwrap();
        let files = module_files(&file("main.zig")).unwrap();
        assert_eq!(files[&file("asset.zig")], hash::hex_of(&[0xff]));
        fs::write(file("asset.zig"), r#"pub const contents = @embedFile("table.bin");"#).unwrap();
        fs::write(file("table.bin"), b"table").unwrap();
        let embed = r#"const a = @embedFile("asset.zig");"#;
        let import = r#"const b = @import("asset.zig");"#;
        for text in [format!("{embed}\n{import}"), format!("{import}\n{embed}")] {
            fs::write(file("main.zig"), text).unwrap();
            let files = module_files(&file("main.zig")).unwrap();
            assert_eq!(files[&file("table.bin")], hash::hex_of(b"table"));
        }
    }

    #[test]
    fn module_files_follow_imports() {
        let dir = crate::store::test_dir("forge-zig-files");
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("main.zig"), "const a = @import(\"sub/a.zig\");\nconst d = @embedFile(\"data.txt\");\n").unwrap();
        fs::write(dir.join("sub/a.zig"), "const m = @import(\"../main.zig\");\nconst std = @import(\"std\");\n").unwrap();
        fs::write(dir.join("data.txt"), "data").unwrap();
        let files = module_files(&dir.join("main.zig")).unwrap();
        let names: Vec<_> = files.keys().map(|p| p.strip_prefix(&dir).unwrap().to_path_buf()).collect();
        assert_eq!(names, [Path::new("data.txt"), Path::new("main.zig"), Path::new("sub/a.zig")]);
        assert_eq!(files.values().next().unwrap(), &hash::hex_of(b"data"));
        fs::remove_file(dir.join("data.txt")).unwrap();
        assert!(module_files(&dir.join("main.zig")).unwrap_err().contains("data.txt"));
        fs::remove_dir_all(dir).unwrap();
    }

    /// zig finds the files a linked source names next to the link, not next
    /// to the file it leads to.
    #[cfg(unix)]
    #[test]
    fn module_files_of_a_link_are_next_to_it() {
        let dir = crate::store::test_dir("forge-zig-link");
        fs::create_dir_all(dir.join("real")).unwrap();
        fs::create_dir_all(dir.join("link")).unwrap();
        fs::write(dir.join("real/main.zig"), "const u = @import(\"util.zig\");\n").unwrap();
        fs::write(dir.join("real/util.zig"), "pub const v = 1;\n").unwrap();
        fs::write(dir.join("link/util.zig"), "pub const v = 2;\n").unwrap();
        std::os::unix::fs::symlink("../real/main.zig", dir.join("link/main.zig")).unwrap();
        let files = module_files(&dir.join("link/./main.zig")).unwrap();
        let names: Vec<_> = files.keys().map(|p| p.strip_prefix(&dir).unwrap().to_path_buf()).collect();
        assert_eq!(names, [Path::new("link/main.zig"), Path::new("link/util.zig")]);
        assert_eq!(files[&dir.join("link/util.zig")], hash::hex_of(b"pub const v = 2;\n"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn paths_resolved_as_names() {
        for (path, want) in [("/a/./b/../c.zig", "/a/c.zig"), ("/../a.zig", "/a.zig"), ("a/../../b.zig", "../b.zig"), ("./a//b.zig", "a/b.zig")] {
            assert_eq!(lexical(Path::new(path)), Path::new(want), "{path}");
        }
    }

    #[test]
    fn object_formats_of_show_builtin() {
        let builtin = "pub const output_mode: std.builtin.OutputMode = .Obj;\npub const object_format: std.Target.ObjectFormat = .macho;\n";
        assert_eq!(object_format(builtin), Some("macho"));
        assert_eq!(object_format("pub const object_format: std.Target.ObjectFormat = .c;\n"), Some("c"));
        assert_eq!(object_format("pub const zig_backend = .stage2_llvm;\n"), None);
    }

    #[test]
    fn fields_of_zig_env() {
        let env = ".{\n    .zig_exe = \"/z/zig\",\n    .lib_dir = \"/z/lib\",\n    .version = \"0.16.0\",\n}\n";
        assert_eq!((zon_field(env, "version"), zon_field(env, "lib_dir"), zon_field(env, "target")), (Some("0.16.0"), Some("/z/lib"), None));
    }

    #[test]
    fn link_inputs() {
        for input in ["a.o", "lib/libz.a", "libz.so", "libz.so.1.2", "x.obj", "x.lib", "libSystem.tbd", "x.dylib"] {
            assert!(is_link_input(input), "{input}");
        }
        for source in ["a.c", "a.zig", "so.zig", "a.s"] {
            assert!(!is_link_input(source), "{source}");
        }
    }
}
