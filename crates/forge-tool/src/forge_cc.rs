//! `FORGE_CC=forge` and `FORGE_CXX=forge`: the C and the C++ of build scripts
//! compiled by Forge.
//!
//! Clang is only asked for its LLVM IR before any optimization, a few percent
//! of the time of a release compilation. `forge-llvm-ir` turns that text into
//! a Forge module, and Forge optimizes it and writes the object. The object
//! carries the module as it was before optimization, for cross-language
//! link-time optimization (see `forge_ir::c_payload`).
//!
//! This is the miss path of the object cache ([`super`]): it runs for a
//! compilation the cache can key, and its objects are in the same store under
//! other keys ([`Job::salted`]). Whatever goes wrong here (a construct Forge
//! does not compile, a panic, too much time, an object that does not define
//! the symbols the source does), the compiler of the build gets its original
//! command, and its exit status is the one the build script sees. A source
//! that fell back once is remembered ([`Job::known_bad`]).
//!
//! Clang is asked for the LLVM IR while the cache still computes the key from
//! the preprocessed source ([`Ahead`]), and no sooner than direct mode missed.
//!
//! C++ goes the same way, exceptions included. When the build's compiler is
//! `g++`, the Clang that writes the LLVM IR must read the same C++ library, with
//! the same version of the language ([`pair`]).
//!
//! With `FORGE_CC` and `FORGE_CXX` unset or `cache`, nothing of this runs:
//! [`MODE`] is not in the environment, and the keys of the cache and the
//! configuration ids of Cargo's units are what they always were.

use std::collections::{BTreeSet, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write as _;
use std::os::unix::fs::DirBuilderExt as _;
use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime};

use forge::ir::{OptSize, c_payload};
use forge::ir::c_payload::{Frames, SourceLang};
use forge::ir::unwind::ELF_SLOT;
use forge::{CompileOptions, FramePointers, InlinePolicy, OptLevel};
use forge_llvm_ir::lower::{FramePointerPolicy, LowerOptions, Lowered};
use forge_llvm_ir::lower::target::{Os, Target};
use forge_llvm_ir::{ReasonKind, TextError};
use object::{Object as _, ObjectSymbol as _};

use super::{Compile, CompilerInfo, DirectKeys, Key};
use crate::hash::{self, Hasher};
use crate::native_cache::{self, WRAPPER_DIR};
use crate::store::{self, Manifest, Store};

/// The settings in effect, for the aliases of a build ([`Settings::encode`]).
/// The front-end sets it only when they are not the default ones, and the
/// configuration ids of `front::compilation_config` hold it: Cargo runs the
/// build scripts again when it changes.
pub(crate) const MODE: &str = "__FORGE_CC";
/// `<REAL><id>`: the compiler behind the alias in `native-wrappers/<id>`.
const REAL: &str = "__FORGE_NATIVE_REAL_";
/// In that directory, a link to the same compiler, for a build system that
/// kept the path of the alias and runs it in another environment.
const REAL_LINK: &str = ".real";
/// `forge c++`: what the messages of this process are about.
static CXX: AtomicBool = AtomicBool::new(false);
/// Direct invocations have no alias environment to carry --forge-explain.
static CLI_EXPLAIN: AtomicBool = AtomicBool::new(false);
/// One standalone compilation can run in the command process itself. Pass
/// its recursion guard only to compiler children, as the alias would do.
static CLI_DRIVER: OnceLock<(String, PathBuf)> = OnceLock::new();

pub(super) fn compiler_command(compiler: &Path) -> Command {
    let mut cmd = Command::new(compiler);
    if let Some((under, path)) = CLI_DRIVER.get() {
        cmd.env(under, path);
    }
    cmd
}

/// The name of the alias that stands for `zig cc`.
const ZIG: &str = "zig-cc";
/// This process took over from one that gave up on a source.
const SKIP: &str = "__FORGE_CC_SKIP";
/// `forge cc --explain`.
const EXPLAIN: &str = "__FORGE_CC_EXPLAIN";
/// The file where `forge cc` of several sources leaves Clang's own command
/// for one of them, once the driver of the C compiler wrote it for all.
const FRONTEND: &str = "__FORGE_CC_FRONTEND";
/// The compiler of a `forge cc` that runs, by the id of its alias: a `forge
/// cc` this compiler runs in turn (a script that runs `forge cc`) takes
/// another one. Unlike [`REAL`], `forge build` does not set it.
const UNDER: &str = "__FORGE_CC_UNDER_";

/// The object is for a link with `-flto`, and which one: `full` or `thin`.
/// `forge cc` takes the option out of the command, whose object always has
/// native code, and Forge's IR if Forge compiled it ([`driver`]).
const LTO: &str = "__FORGE_CC_LTO";
/// The same, for the command of a build script ([`native_lto`]).
static ASKED_LTO: OnceLock<&str> = OnceLock::new();

/// An option for the assembler, of which Clang writing LLVM IR has none.
const NOEXECSTACK: &str = "-Wa,--noexecstack";

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
/// Clang 14 and older write typed pointers.
const OLDEST_CLANG: u32 = 15;
/// The first Clang with `--gcc-install-dir`.
const GCC_INSTALL_DIR: u32 = 16;
/// The first GCC that lays out a class derived from an aggregate with default
/// member initializers as Clang does (`-fabi-version=17`).
const OLDEST_GCC: u32 = 12;
/// The lowerer and the optimizer recurse on what the source nests.
const STACK: usize = 256 << 20;
const MAX_REASON: usize = 240;

/// Crates whose C must not get a timing that depends on secrets. Forge makes
/// no promise about that, so their C stays with the compiler their authors
/// check. `FORGE_CC_ALLOW` overrides it.
const DENIED: &[&str] = &[
    "ring", "aws-lc-sys", "aws-lc-fips-sys", "boring-sys", "openssl-src", "libsodium-sys", "libsodium-sys-stable", "secp256k1-sys",
];
/// `openssl-src` has no build script: that of `openssl-sys` compiles its
/// sources, from a copy in its own output directory.
const OPENSSL: (&str, &str) = ("openssl-sys", "openssl-src");

// -------------------------------------------------------------- settings

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// No cache, and no Forge.
    Off,
    /// The default: the compiler of the build, and the object cache.
    Cache,
    Forge,
}

/// A language this front end compiles. Objective-C is [`Lang::C`] and
/// Objective-C++ [`Lang::Cxx`], with the variables and the compilers of those:
/// build systems have none of their own for it, or fall back on `CC` and `CXX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lang {
    C,
    Cxx,
}

impl Lang {
    /// For [`super::infer_language`]'s names.
    fn of(language: &str) -> Option<Lang> {
        match language {
            "c" | "objective-c" => Some(Lang::C),
            "c++" | "objective-c++" => Some(Lang::Cxx),
            _ => None,
        }
    }

    fn source(self) -> SourceLang {
        match self {
            Lang::C => SourceLang::C,
            Lang::Cxx => SourceLang::Cxx,
        }
    }

    fn name(self) -> &'static str {
        self.source().name()
    }

    /// The variable with the mode.
    fn var(self) -> &'static str {
        match self {
            Lang::C => "FORGE_CC",
            Lang::Cxx => "FORGE_CXX",
        }
    }

    /// The variable with the Clang that writes the LLVM IR.
    fn clang_var(self) -> &'static str {
        match self {
            Lang::C => "FORGE_CC_CLANG",
            Lang::Cxx => "FORGE_CXX_CLANG",
        }
    }

    fn command(self) -> &'static str {
        match self {
            Lang::C => "forge cc",
            Lang::Cxx => "forge c++",
        }
    }

    /// The names the compiler has without a target or a version.
    fn drivers(self) -> [&'static str; 3] {
        match self {
            Lang::C => ["cc", "gcc", "clang"],
            Lang::Cxx => ["c++", "g++", "clang++"],
        }
    }
}

/// What compiles one language.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Front {
    mode: Mode,
    /// `FORGE_CC_CLANG`, `FORGE_CXX_CLANG` or `FORGE_FRONTEND_CLANG`: what
    /// writes the LLVM IR. `None`: the compiler of the build if it is Clang,
    /// or the `clang` on `PATH`.
    clang: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Settings {
    c: Front,
    cxx: Front,
    embed_ir: bool,
    /// `FORGE_CC_ALLOW` or `FORGE_NATIVE_ALLOW`: crates of [`DENIED`] to
    /// compile all the same.
    allow: BTreeSet<String>,
}

/// The modes of the two languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Modes {
    c: Mode,
    cxx: Mode,
}

impl Modes {
    const DEFAULT: Modes = Modes { c: Mode::Cache, cxx: Mode::Cache };

    /// Neither language has a cache.
    pub(crate) fn off(self) -> bool {
        self.c == Mode::Off && self.cxx == Mode::Off
    }

    pub(crate) fn forge(self) -> bool {
        self.c == Mode::Forge || self.cxx == Mode::Forge
    }

    fn of(self, lang: Lang) -> Mode {
        match lang {
            Lang::C => self.c,
            Lang::Cxx => self.cxx,
        }
    }
}

impl Settings {
    const DEFAULT: Settings = Settings {
        c: Front { mode: Mode::Cache, clang: None },
        cxx: Front { mode: Mode::Cache, clang: None },
        embed_ir: true,
        allow: BTreeSet::new(),
    };

    fn of(&self, lang: Lang) -> &Front {
        match lang {
            Lang::C => &self.c,
            Lang::Cxx => &self.cxx,
        }
    }

    fn of_mut(&mut self, lang: Lang) -> &mut Front {
        match lang {
            Lang::C => &mut self.c,
            Lang::Cxx => &mut self.cxx,
        }
    }

    fn modes(&self) -> Modes {
        Modes { c: self.c.mode, cxx: self.cxx.mode }
    }

    /// The settings the user's variables ask for, and what is wrong with them.
    fn from_vars(var: impl Fn(&str) -> Option<String>, clang: impl Fn(&str) -> Option<PathBuf>) -> (Settings, Vec<String>) {
        let (mut s, mut notes) = (Settings::DEFAULT, Vec::new());
        let var = |name: &str| var(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        for lang in [Lang::C, Lang::Cxx] {
            let name = lang.var();
            // `FORGE_CC=off` alone has always turned off the cache of both.
            let default = if lang == Lang::Cxx && s.c.mode == Mode::Off { Mode::Off } else { Mode::Cache };
            let mode = match var(name) {
                None => default,
                Some(value) => Mode::from_name(&value).unwrap_or_else(|| {
                    notes.push(format!("{name}={value} is not `off`, `cache` or `forge`: using `cache`"));
                    Mode::Cache
                }),
            };
            s.of_mut(lang).mode = mode;
            let asked = [lang.clang_var(), "FORGE_FRONTEND_CLANG"].into_iter().find_map(|name| Some((name, var(name)?)));
            let Some((name, value)) = asked.filter(|(_, value)| value != "auto") else { continue };
            let found = match lang {
                Lang::C => clang(&value),
                Lang::Cxx => cxx_name(&value).and_then(|name| clang(&name)).or_else(|| clang(&value)),
            };
            match found {
                Some(path) if path.to_str().is_some_and(|p| !p.contains(['\t', '\n'])) => s.of_mut(lang).clang = Some(path),
                // (Said once for the variable both languages read.)
                _ if lang == Lang::Cxx && name == "FORGE_FRONTEND_CLANG" => {}
                _ => notes.push(format!("{name}={value}: no such compiler, looking for Clang as with `auto`")),
            }
        }
        s.embed_ir = var("FORGE_CC_EMBED_IR").as_deref() != Some("0");
        let names = ["FORGE_CC_ALLOW", "FORGE_NATIVE_ALLOW"].map(|name| var(name).unwrap_or_default());
        s.allow = names.iter().flat_map(|v| v.split([',', ' ', '\t', '\n'])).filter(|n| !n.is_empty()).map(str::to_string).collect();
        (s, notes)
    }

    fn from_env() -> (Settings, Vec<String>) {
        Settings::from_vars(|name| std::env::var(name).ok(), find_clang)
    }

    /// The value of [`MODE`]: `None` for the default modes, whatever the
    /// settings that only `forge` reads. Those that are the default ones are
    /// left out. First the mode of C, as it was before C++ had one.
    fn encode(&self) -> Option<String> {
        if self.modes() == Modes::DEFAULT {
            return None;
        }
        let mut text = self.c.mode.name().to_string();
        if let Some(clang) = self.c.clang.as_deref().and_then(Path::to_str).filter(|_| self.c.mode == Mode::Forge) {
            text += &format!("\tclang={clang}");
        }
        let default = if self.c.mode == Mode::Off { Mode::Off } else { Mode::Cache };
        if self.cxx.mode != default {
            text += &format!("\tcxx={}", self.cxx.mode.name());
        }
        if let Some(clang) = self.cxx.clang.as_deref().and_then(Path::to_str).filter(|_| self.cxx.mode == Mode::Forge) {
            text += &format!("\tcxx-clang={clang}");
        }
        if !self.modes().forge() {
            return Some(text);
        }
        if !self.embed_ir {
            text += "\tembed-ir=0";
        }
        for name in &self.allow {
            text += &format!("\tallow={name}");
        }
        Some(text)
    }

    fn decode(text: &str) -> Settings {
        let mut fields = text.split('\t');
        let mut s = Settings::DEFAULT;
        s.c.mode = fields.next().and_then(Mode::from_name).unwrap_or(Mode::Cache);
        if s.c.mode == Mode::Off {
            s.cxx.mode = Mode::Off;
        }
        for field in fields {
            match field.split_once('=') {
                Some(("clang", path)) => s.c.clang = Some(path.into()),
                Some(("cxx", mode)) => s.cxx.mode = Mode::from_name(mode).unwrap_or(Mode::Cache),
                Some(("cxx-clang", path)) => s.cxx.clang = Some(path.into()),
                Some(("embed-ir", v)) => s.embed_ir = v != "0",
                Some(("allow", name)) => drop(s.allow.insert(name.to_string())),
                _ => {}
            }
        }
        s
    }
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Cache => "cache",
            Mode::Forge => "forge",
        }
    }

    fn from_name(name: &str) -> Option<Mode> {
        [Mode::Off, Mode::Cache, Mode::Forge].into_iter().find(|m| m.name() == name)
    }
}

/// The C++ driver next to a Clang: `clang++-18` for `clang-18`. `None` for
/// another program.
fn cxx_name(clang: &str) -> Option<String> {
    let (dir, name) = clang.rsplit_once('/').map_or(("", clang), |(dir, name)| (&clang[..dir.len() + 1], name));
    let at = name.rfind("clang")? + "clang".len();
    let version = &name[at..];
    (version.is_empty() || version.starts_with('-')).then(|| format!("{dir}{}++{version}", &name[..at]))
}

/// The environment, without what is not text (`std::env::vars` panics on it).
fn variables() -> impl Iterator<Item = (String, String)> {
    std::env::vars_os().filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)))
}

/// The directories of `PATH` without those of the aliases.
fn search_path() -> Vec<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .filter(|dir| !is_wrapper_dir(dir))
        .collect()
}

fn is_wrapper_dir(dir: &Path) -> bool {
    dir.parent().and_then(Path::file_name) == Some(OsStr::new(WRAPPER_DIR))
}

/// A program given by its path, or by its name on `path`.
fn find_program(name: &str, path: &[PathBuf]) -> Option<PathBuf> {
    if name.contains('/') {
        let file = std::path::absolute(name).ok()?;
        let (dir, name) = (file.parent()?.to_owned(), file.file_name()?);
        return native_cache::find(&[dir], name);
    }
    native_cache::find(path, OsStr::new(name))
}

/// What `FORGE_CC_CLANG` names: a Clang, `zig`, or `zig cc`. Zig takes `cc`
/// as a first argument, which an alias adds.
fn find_clang(value: &str) -> Option<PathBuf> {
    let path = search_path();
    let found = find_program(value, &path).or_else(|| find_program(value.strip_suffix(" cc")?.trim_end(), &path))?;
    if found.file_name() != Some(OsStr::new("zig")) {
        return Some(found);
    }
    let exe = std::env::current_exe().ok()?;
    make_alias(&exe, &found, OsStr::new(ZIG)).map(|(_, alias)| alias)
}

/// Clang on `PATH`, for a build whose compiler is not: `clang`, or the
/// newest `clang-<N>`. For C++, `clang++`.
fn clang_on_path(lang: Lang) -> Option<PathBuf> {
    let [.., clang] = lang.drivers();
    super::real_compiler(OsStr::new(clang)).or_else(|| {
        let path = search_path();
        let version = |name: &str| name.strip_prefix(clang)?.strip_prefix('-')?.parse::<u32>().ok();
        let newest = file_names(&path).filter(|name| version(name).is_some()).max_by_key(|name| version(name))?;
        native_cache::find(&path, OsStr::new(&newest))
    })
}

fn file_names(path: &[PathBuf]) -> impl Iterator<Item = String> {
    path.iter().filter_map(|dir| fs::read_dir(dir).ok()).flatten().filter_map(|e| e.ok()?.file_name().into_string().ok())
}

/// The front-end's part: puts the settings of this build in the environment
/// of Cargo. `enabled`: the object cache, without which nothing runs the
/// aliases.
pub(crate) fn configure(cmd: &mut Command, enabled: bool) -> Modes {
    cmd.env_remove(MODE).env_remove(SKIP).env_remove(EXPLAIN).env_remove(FRONTEND).env_remove(LTO);
    if [Lang::C, Lang::Cxx].iter().all(|lang| std::env::var_os(lang.var()).is_none()) {
        return Modes::DEFAULT;
    }
    let (settings, notes) = Settings::from_env();
    for note in notes {
        eprintln!("forge: note: {note}");
    }
    let modes = settings.modes();
    if modes.forge() && !enabled {
        let lang = if modes.c == Mode::Forge { Lang::C } else { Lang::Cxx };
        eprintln!("forge: note: {}", needs_cache(&format!("{}=forge", lang.var()), lang));
        return Modes::DEFAULT;
    }
    if let Some(text) = settings.encode() {
        cmd.env(MODE, text);
    }
    modes
}

fn needs_cache(what: &str, lang: Lang) -> String {
    let name = lang.name();
    format!("{what} needs the {name} object cache, which --no-store or FORGE_NATIVE_CACHE=0 turned off: the {name} compiler compiles everything")
}

/// Whether this command is in a language whose objects the user wants neither
/// from the cache nor from Forge, while the other one's are.
pub(super) fn leaves_uncached(driver: &OsStr, args: &[OsString]) -> bool {
    let Ok(text) = std::env::var(MODE) else { return false };
    let modes = Settings::decode(&text).modes();
    if modes.c != Mode::Off && modes.cxx != Mode::Off {
        return false;
    }
    let lang = super::parse(args).and_then(|c| Lang::of(super::infer_language(&c, driver.to_str()?)?));
    lang.is_some_and(|lang| modes.of(lang) == Mode::Off)
}

/// The command of a build script that compiles one source with `-flto`, as
/// `forge cc` has it: without the option, for an object with native code and
/// Forge's IR. `None`: the command is the compiler's, or has no such option.
pub(super) fn native_lto(driver: &OsStr, args: &[OsString]) -> Option<Vec<OsString>> {
    if !args.iter().any(|a| a.as_encoded_bytes().starts_with(b"-flto")) {
        return None;
    }
    let settings = Settings::decode(&std::env::var(MODE).ok()?);
    if !settings.modes().forge() || !settings.embed_ir || std::env::var_os(SKIP).is_some() {
        return None;
    }
    std::env::var_os(super::STORE).filter(|v| !v.is_empty())?;
    let args: Vec<String> = args.iter().map(|a| a.to_str().map(str::to_string)).collect::<Option<_>>()?;
    // (One source needs no scratch directory.)
    let driver::Plan::Compile(units) = driver::plan(&args, Path::new("")) else { return None };
    let [driver::Unit { args, lto, .. }] = units.as_slice() else { return None };
    let args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let lang = super::parse(&args).and_then(|c| Lang::of(super::infer_language(&c, driver.to_str()?)?))?;
    if settings.of(lang).mode != Mode::Forge {
        return None;
    }
    // (`-fno-lto` can come after it.)
    if let Some(lto) = lto {
        let _ = ASKED_LTO.set(lto.name());
    }
    Some(args)
}

// --------------------------------------------------------------- aliases

/// Is this the name of a C or C++ compiler besides the bare ones every build
/// has aliases for: `<triple>-{cc,gcc,clang}`, `{gcc,clang}-<version>`, or
/// both, and the same with `c++`, `g++` and `clang++`?
pub(crate) fn is_driver(name: &OsStr) -> bool {
    driver_lang(name).is_some()
}

/// The language of the compilers with such a name.
fn driver_lang(name: &OsStr) -> Option<Lang> {
    let name = name.to_str()?;
    let base = match name.rsplit_once('-') {
        Some((base, v)) if v.starts_with(|c: char| c.is_ascii_digit()) && v.bytes().all(|b| b.is_ascii_digit() || b == b'.') => base,
        _ => name,
    };
    let lang = |tool: &str| [Lang::C, Lang::Cxx].into_iter().find(|lang| lang.drivers().contains(&tool));
    match base.rsplit_once('-') {
        // `aarch64-linux-gnu-gcc`, not `musl-gcc` or `afl-clang`, which do
        // more than choose a target.
        Some((triple, tool)) => lang(tool).filter(|_| triple.contains('-')),
        None => lang(base).filter(|_| base != name && !matches!(base, "cc" | "c++")),
    }
}

/// An alias of each compiler of `path` that [`is_driver`] knows, for the
/// languages Forge compiles, in one directory. It is not the one of `cc`,
/// whose path must not depend on `FORGE_CC`: when the path of its compiler
/// changes, CMake starts again without the options the build script gave it,
/// such as the build type and the directory to install to.
fn more_aliases(path: &[PathBuf], executable: &Path, modes: Modes) -> Option<PathBuf> {
    let names: BTreeSet<String> = file_names(path)
        .filter(|name| driver_lang(OsStr::new(name)).is_some_and(|lang| modes.of(lang) == Mode::Forge))
        .filter(|name| native_cache::find(path, OsStr::new(name)).is_some_and(|real| native_cache::is_compiler(&real, executable)))
        .collect();
    if names.is_empty() {
        return None;
    }
    let mut h = Hasher::derive_key("forge store v2 native wrapper dir of other names");
    h.field(executable.as_os_str().as_encoded_bytes());
    for name in &names {
        h.field(name);
    }
    let dir = alias_dir(&h.hex())?;
    names.iter().all(|name| native_cache::ensure_alias(&dir.join(name), executable, false)).then_some(dir)
}

/// The language of a variable that gives a build script its compiler.
fn variable_lang(name: &str) -> Option<Lang> {
    match name {
        "CC" | "HOST_CC" | "TARGET_CC" => Some(Lang::C),
        "CXX" | "HOST_CXX" | "TARGET_CXX" => Some(Lang::Cxx),
        _ if name.starts_with("CC_") => Some(Lang::C),
        _ if name.starts_with("CXX_") => Some(Lang::Cxx),
        _ => None,
    }
}

/// The compilers of `path` that only builds with `FORGE_CC=forge` or
/// `FORGE_CXX=forge` have aliases for. Those with a target or a version in
/// their name are on `PATH`, after `wrappers`. The variables that give one by
/// its path (`CC`, `CC_<triple>`, `HOST_CC`, `TARGET_CC`, and the same with
/// `CXX`) point at aliases. A name finds its alias on `PATH`, and stays: build
/// scripts make the names of other tools from it. So does a value with
/// options, a script or a compiler launcher.
pub(crate) fn wrap_compilers(cmd: &mut Command, wrappers: PathBuf, path: &[PathBuf], executable: &Path, modes: Modes) {
    if let Some(more) = more_aliases(path, executable, modes)
        && let Ok(path) = std::env::join_paths([&wrappers, &more].into_iter().chain(path))
    {
        cmd.env("PATH", path);
    }
    for (name, value) in variables() {
        if variable_lang(&name).is_none_or(|lang| modes.of(lang) != Mode::Forge) {
            continue;
        }
        let value = value.trim();
        let Some(base) = Path::new(value).file_name() else { continue };
        let known = is_driver(base) || [Lang::C, Lang::Cxx].iter().any(|lang| lang.drivers().iter().any(|d| base == *d));
        if !known || !value.contains('/') {
            continue;
        }
        let Some(real) = find_program(value, path) else { continue };
        if real.parent().is_some_and(is_wrapper_dir) || !native_cache::is_compiler(&real, executable) {
            continue;
        }
        if let Some((id, alias)) = make_alias(executable, &real, base) {
            cmd.env(name, alias).env(format!("{REAL}{id}"), &real);
        }
    }
}

fn alias_dir(id: &str) -> Option<PathBuf> {
    let dir = std::path::absolute(store::forge_home()).ok()?.join("cache").join(WRAPPER_DIR).join(id);
    match store::with_private_parent(&dir, || fs::DirBuilder::new().mode(0o700).create(&dir)) {
        Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => None,
        _ => Some(dir),
    }
}

/// The alias `name` of one compiler, in a directory of its own, whose name
/// identifies the compiler. The path is the same in every build: Cargo
/// compares the value of `CC`.
fn make_alias(executable: &Path, real: &Path, name: &OsStr) -> Option<(String, PathBuf)> {
    let mut h = Hasher::derive_key("forge store v2 native real compiler alias");
    h.field(executable.as_os_str().as_encoded_bytes());
    h.field(real.as_os_str().as_encoded_bytes());
    let id = h.hex()[..16].to_string();
    let dir = alias_dir(&id)?;
    let alias = dir.join(name);
    let linked = native_cache::ensure_alias(&dir.join(REAL_LINK), real, false) && native_cache::ensure_alias(&alias, executable, false);
    linked.then_some((id, alias))
}

/// The compiler an alias of [`make_alias`] stands for.
fn behind_alias(alias: &Path) -> Option<PathBuf> {
    let dir = alias.parent().filter(|dir| is_wrapper_dir(dir))?;
    let id = dir.file_name()?.to_str()?;
    std::env::var_os(format!("{REAL}{id}")).map(PathBuf::from).or_else(|| fs::read_link(dir.join(REAL_LINK)).ok())
}

/// Runs the compiler behind an alias of [`make_alias`]. `None`: `argv0` is
/// not one.
pub(crate) fn run_alias(argv0: &OsStr, args: &mut impl Iterator<Item = OsString>) -> Option<u8> {
    let alias = Path::new(argv0);
    let (name, real) = (alias.file_name()?, behind_alias(alias)?);
    if name == ZIG {
        let error = Command::new(&real).arg("cc").args(args).exec();
        eprintln!("forge: cannot run {}: {error}", real.display());
        return Some(127);
    }
    let args: Vec<_> = args.collect();
    #[cfg(target_os = "macos")]
    if let Some(result) = apple::run(&real, name, &args) {
        return Some(result);
    }
    Some(super::run_compiler(&real, name, &args))
}

// ----------------------------------------------------------- eligibility

/// A source that Forge compiles, if the cache does not have its object.
pub(super) struct Job {
    lang: Lang,
    /// What writes the LLVM IR. The cache keys Forge's object by what this
    /// compiler reads, which can be other headers than the build's compiler.
    pub(super) clang: PathBuf,
    /// Its command: the original one, and options for another compiler than
    /// the one the build script chose them for.
    pub(super) args: Vec<OsString>,
    /// The program's other C++ objects can be from `g++`.
    beside_gcc: bool,
    embed_ir: bool,
    level: u8,
    size: OptSize,
    /// [`usual_selector`].
    usual_selector: bool,
    salt: OnceLock<Option<String>>,
    source: String,
    started: SystemTime,
    reported: AtomicBool,
}

/// The options of a command with their values.
fn flags(options: &[String]) -> impl Iterator<Item = (&str, Option<&str>)> {
    const VALUED: &[&str] = &[
        "-I", "-D", "-U", "-F", "-isystem", "-iquote", "-idirafter", "-iframework", "-isysroot", "--sysroot", "-target",
        "-include", "-include-pch", "-arch", "-x", "-framework", "-weak_framework",
    ];
    let mut it = options.iter().map(String::as_str);
    std::iter::from_fn(move || {
        let flag = it.next()?;
        Some((flag, if VALUED.contains(&flag) { it.next() } else { None }))
    })
}

/// The last `-O`, as Clang reads it. `None` without optimization, where
/// Clang marks every function `optnone`, and for `-Og`.
fn opt_level(options: &[String]) -> Option<(u8, OptSize)> {
    match flags(options).map(|f| f.0).filter(|f| f.starts_with("-O")).last()? {
        "-O" | "-O1" => Some((1, OptSize::None)),
        "-O2" => Some((2, OptSize::None)),
        "-Os" => Some((2, OptSize::Size)),
        "-Oz" => Some((2, OptSize::MinSize)),
        "-O0" | "-Og" => None,
        _ => Some((3, OptSize::None)),
    }
}

/// Whether Clang optimizes with its usual instruction selector. With the one
/// of `-O0`, some arguments have another place on the stack of arm64 macOS
/// (`forge_llvm_ir::LowerOptions::optimized_clang`).
fn usual_selector(options: &[String]) -> bool {
    !flags(options).any(|(f, _)| matches!(f, "-fglobal-isel" | "-fexperimental-isel"))
}

pub(super) fn standalone_driver(compiler: &Path) -> bool {
    CLI_DRIVER.get().is_some_and(|(_, path)| path.as_os_str() == compiler.as_os_str())
        || std::env::vars_os().any(|(name, path)| {
            name.as_encoded_bytes().starts_with(UNDER.as_bytes()) && path == compiler
        })
}

// Keep Cargo's build-script aliases and implicit debug builds on their
// existing path. A standalone -O0 object with no debug info needs neither
// optnone on every function nor an optimized cross-language LTO payload.
fn standalone_level(c: &Compile, compiler: &Path, standalone: bool) -> Option<(u8, OptSize)> {
    opt_level(&c.options).or_else(|| {
        let plain = !c.debug
            && flags(&c.options).map(|p| p.0).filter(|f| f.starts_with("-O")).last() == Some("-O0")
            && std::env::var_os(LTO).is_none() && ASKED_LTO.get().is_none()
            && (standalone || standalone_driver(compiler));
        plain.then_some((0, OptSize::None))
    })
}

/// The target of a command, where `default` is the compiler's.
fn target_of(options: &[String], default: &str) -> Result<Target, String> {
    let mut triple = default.to_string();
    for (flag, value) in flags(options) {
        match (flag, value) {
            ("-target", Some(t)) => triple = t.to_string(),
            ("-arch", Some(arch)) => triple = format!("{arch}-{}", triple.split_once('-').map_or("", |t| t.1)),
            ("-m32" | "-mx32" | "-m16", _) => return Err(format!("{flag} code")),
            _ => {
                if let Some(t) = flag.strip_prefix("--target=") {
                    triple = t.to_string();
                }
            }
        }
    }
    let target = Target::parse(&triple).map_err(|e| e.to_string())?;
    forge::lookup_isa(&target.forge_triple()).map_err(|e| e.to_string())?;
    Ok(target)
}

/// The option that asks for another Objective-C runtime than the one of Apple's
/// 64-bit systems: `-fobjc-runtime=gnustep-2.0`, or `-fgnu-runtime`. The last
/// one counts, as for Clang.
fn other_objc_runtime(options: &[String]) -> Option<&str> {
    let names_one = |flag: &&str| flag.starts_with("-fobjc-runtime=") || matches!(*flag, "-fgnu-runtime" | "-fnext-runtime");
    let flag = flags(options).map(|f| f.0).filter(names_one).last()?;
    let apple = match flag.strip_prefix("-fobjc-runtime=") {
        Some(runtime) => {
            // A name, or `<name>-<version>`. (`macosx-fragile` is a name.)
            let versioned = runtime.rsplit_once('-').filter(|(_, version)| version.starts_with(|c: char| c.is_ascii_digit()));
            matches!(versioned.map_or(runtime, |(name, _)| name), "macosx" | "ios" | "watchos")
        }
        None => flag == "-fnext-runtime",
    };
    (!apple).then_some(flag)
}

/// The name of the crate of [`DENIED`] a source belongs to: that of the
/// build script's package, or a directory of the source that is a copy of
/// the crate (`ring-0.17.14`, `vendor/ring`).
fn denied(package: Option<&str>, manifest_dir: Option<&Path>, source: &Path, allow: &BTreeSet<String>) -> Option<&'static str> {
    let is_copy = |dir: &str, after: Option<&str>, name: &str| {
        let version = dir.strip_prefix(name).and_then(|rest| rest.strip_prefix('-'));
        version.is_some_and(|v| v.starts_with(|c: char| c.is_ascii_digit())) || (dir == name && after == Some("vendor"))
    };
    let dirs: Vec<&str> = source.parent().into_iter().flat_map(Path::components).filter_map(|c| c.as_os_str().to_str()).collect();
    let manifest_dir = manifest_dir.and_then(Path::file_name).and_then(OsStr::to_str);
    let package = package.map(|name| if name == OPENSSL.0 { OPENSSL.1 } else { name });
    DENIED.iter().copied().filter(|name| !allow.contains(*name)).find(|name| {
        package == Some(name)
            || manifest_dir.is_some_and(|dir| dir == *name || is_copy(dir, None, name))
            || dirs.iter().enumerate().any(|(i, dir)| is_copy(dir, i.checked_sub(1).map(|i| dirs[i]), name))
    })
}

/// What `<compiler> -v` says.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Version {
    /// The major version of a Clang.
    clang: Option<u32>,
    /// The major version of a GCC.
    gcc: Option<u32>,
    /// The GCC installation selected by Clang, from the same probe.
    selected_gcc: Option<PathBuf>,
    /// The default target.
    target: String,
}

fn parse_version(text: &str) -> Option<Version> {
    let number = |rest: &str| rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok();
    let clang = text.lines().find_map(|line| number(line.split_once("clang version ")?.1));
    let gcc = text.lines().find_map(|line| number(line.strip_prefix("gcc version ")?));
    let target = text.lines().find_map(|line| line.strip_prefix("Target: "))?.trim().to_string();
    let selected_gcc = text.lines().find_map(|line| Some(PathBuf::from(line.split_once("Selected GCC installation: ")?.1.trim())));
    Some(Version { clang, gcc, selected_gcc, target })
}

/// What the compilers this process ran with `-v` answered. The key of the
/// cache covers the same answer ([`super::compiler_info`]).
static SAID: Mutex<Vec<(PathBuf, store::FileIdentity, std::process::Output)>> = Mutex::new(Vec::new());

pub(super) fn said_version(compiler: &Path) -> Option<std::process::Output> {
    let now = store::FileIdentity::from_path(compiler)?;
    let said = SAID.lock().ok()?;
    said.iter().find(|(path, id, _)| path == compiler && *id == now).map(|(.., out)| out.clone())
}

/// What a compiler says when run with `options`, asked once per build.
fn ask<S: AsRef<str>>(compiler: &Path, options: &[S], said: fn(std::process::Output) -> Vec<u8>) -> Option<String> {
    let md = fs::metadata(compiler).ok()?;
    let id = store::FileIdentity::from_metadata(&md)?;
    let memo = std::env::var_os("__FORGE_SESSION").map(PathBuf::from).map(|session| {
        let mut h = Hasher::derive_key("forge store v2 forge cc compiler answer");
        for option in options {
            h.field(option.as_ref());
        }
        h.field(compiler.as_os_str().as_encoded_bytes());
        native_cache::hash_metadata(&mut h, &md);
        for name in native_cache::TOOL_ENV.iter().flat_map(|names| names.iter()).chain(&["PATH"]) {
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        crate::wrapper::memo_dir(&session).join(format!("ccsays1-{}", h.hex()))
    });
    if let Some(text) = memo.as_ref().and_then(|file| fs::read_to_string(file).ok()) {
        return Some(text);
    }
    let mut cmd = compiler_command(compiler);
    cmd.args(options.iter().map(AsRef::as_ref)).env("LC_ALL", "C").stdin(Stdio::null());
    let version = matches!(options, [option] if option.as_ref() == "-v");
    let out = if version && let Some(driver) = super::probes::Driver::new(compiler) {
        driver.output("-v", &mut cmd)
    } else {
        crate::child::output(&mut cmd).ok()
    };
    let out = out.filter(|out| out.status.code().is_some())?;
    if store::FileIdentity::from_path(compiler) != Some(id) {
        return None;
    }
    if version && let Ok(mut said) = SAID.lock() {
        said.push((compiler.to_owned(), id, out.clone()));
    }
    let text = String::from_utf8_lossy(&said(out)).into_owned();
    if let Some(file) = memo {
        let _ = crate::wrapper::write_artifact_record(&file, &text);
    }
    Some(text)
}

fn version(compiler: &Path) -> Option<Version> {
    parse_version(&ask(compiler, &["-v"], |out| out.stderr)?)
}

/// Whether a compiler that answers `sysroot` to `-print-sysroot` reads the
/// headers of the system, as another compiler does. (Clang does not know the
/// option, and prints nothing there.)
fn is_system_root(sysroot: &str) -> bool {
    matches!(sysroot.trim(), "" | "/")
}

/// A Clang Forge can read the LLVM IR of, for a build whose compiler is
/// `own`.
fn clang_for(lang: Lang, compiler: &Path, own: &Version, chosen: Option<&Path>) -> Result<(PathBuf, Version), String> {
    let name = lang.name();
    let found = match chosen {
        Some(clang) if clang.as_os_str() == compiler.as_os_str() => Some((clang.to_owned(), Some(own.clone()))),
        Some(clang) => Some((clang.to_owned(), version(clang))),
        None if own.clang.is_some() => Some((compiler.to_owned(), Some(own.clone()))),
        None => clang_on_path(lang).map(|clang| (clang.clone(), version(&clang))),
    };
    let Some((clang, info)) = found else {
        let [.., missing] = lang.drivers();
        return Err(format!("the {name} compiler is not Clang, and no {missing} is on PATH ({} names one)", lang.clang_var()));
    };
    let Some(info) = info else { return Err(format!("{} does not say its version", clang.display())) };
    match info.clang {
        Some(major) if major >= OLDEST_CLANG => {}
        Some(major) => return Err(format!("Clang {major} is older than {OLDEST_CLANG}")),
        None => return Err(format!("{} is not Clang", clang.display())),
    }
    // The gcc of Conda or crosstool-NG comes with a C library of its own,
    // often an older one. With the headers of this system, the object would
    // ask for symbols that library does not have (`__isoc23_strtol`).
    if clang != compiler {
        let sysroot = ask(compiler, &["-print-sysroot"], |out| out.stdout).ok_or_else(|| format!("the {name} compiler does not say its sysroot"))?;
        if !is_system_root(&sysroot) {
            return Err(format!("the {name} compiler has a sysroot of its own, {}", sysroot.trim()));
        }
    }
    // Zig compiles for any system, and does not always find out which one it
    // runs on: it is told (`clang_args`).
    if is_zig(&clang) {
        if lang == Lang::Cxx {
            return Err("zig has a C++ library of its own (FORGE_CXX_CLANG names a Clang)".into());
        }
        zig_target(&own.target).ok_or_else(|| format!("zig is for Linux, the C compiler targets {}", own.target))?;
        return Ok((clang, Version { target: own.target.clone(), ..info }));
    }
    // Another compiler must not compile for another system, or against
    // another C library, than the one the build script believes it runs.
    if clang != compiler {
        let platform = |t: &str| Target::parse(t).map(|t| (t.arch, t.os, t.triple.contains("musl"))).ok();
        if platform(&own.target).is_none() || platform(&own.target) != platform(&info.target) {
            return Err(format!("the {name} compiler targets {}, {} targets {}", own.target, clang.display(), info.target));
        }
    }
    Ok((clang, info))
}

/// What `clang` must be told to compile C++ as `compiler` does, for a program
/// whose other objects are `compiler`'s. Both must read the same C++ library,
/// whose templates end up in the objects of both, in the same version of the
/// language, which is part of the names of some functions. `Err`: they do not,
/// whatever Clang is told.
fn pair(compiler: &Path, own: &Version, clang: &Path, info: &Version, options: &[String]) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    if clang == compiler {
        return Ok(args);
    }
    let gcc = own.clang.is_none();
    if gcc && let Some(library) = options.iter().find(|o| o.starts_with("-stdlib=") && *o != "-stdlib=libstdc++") {
        return Err(format!("{library} is for Clang, and the C++ compiler is not"));
    }
    if gcc {
        if own.gcc.is_none_or(|major| major < OLDEST_GCC) {
            return Err(format!("g++ lays out some classes in another way before GCC {OLDEST_GCC}"));
        }
        let dir = ask(compiler, &["-print-search-dirs"], |out| out.stdout).and_then(|text| {
            let dir = text.lines().find_map(|line| line.strip_prefix("install: "))?.trim().to_string();
            fs::canonicalize(dir).ok()
        });
        let dir = dir.ok_or("the C++ compiler does not say where it is installed")?;
        let selected = info.selected_gcc.as_ref().and_then(|path| path.canonicalize().ok());
        if selected.as_ref() != Some(&dir) {
            if info.clang.is_none_or(|major| major < GCC_INSTALL_DIR) {
                let other = selected.map_or_else(|| "no GCC".into(), |dir| dir.display().to_string());
                return Err(format!("{} uses the C++ library of {other}, the C++ compiler that of {}", clang.display(), dir.display()));
            }
            args.push(format!("--gcc-install-dir={}", dir.to_str().ok_or("the GCC installation has a name that is not text")?));
        }
    }
    let (theirs, ours) = forge::ir::threads::join(|| cxx_macros(compiler, options, &[]), || cxx_macros(clang, options, &args));
    let (Some(theirs), Some(mut ours)) = (theirs, ours) else {
        return Err("a compiler does not say which C++ library it uses".into());
    };
    let chosen = options.iter().any(|o| o == "-ansi" || o.starts_with("-std=") || o.starts_with("--std="));
    if !chosen && theirs[0] != ours[0] {
        let standard = match theirs[0].trim_end_matches('L') {
            "199711" => "98",
            "201103" => "11",
            "201402" => "14",
            "201703" => "17",
            "202002" => "20",
            "202302" => "23",
            other => return Err(format!("the C++ compiler's default is the C++ of {other}")),
        };
        args.push(format!("-std=gnu++{standard}"));
        ours = cxx_macros(clang, options, &args).ok_or("a compiler does not say which C++ library it uses")?;
    }
    if theirs != ours {
        let said = |macros: [String; CXX_MACROS.len()]| {
            let said = CXX_MACROS.iter().zip(macros).filter(|(_, value)| !value.is_empty());
            said.map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
        };
        return Err(format!("{} and the C++ compiler differ: {}, and {}", clang.display(), said(ours), said(theirs)));
    }
    Ok(args)
}

/// What says which C++ library a compiler uses, and in which language. With
/// another library, or another ABI of its strings, two objects cannot share a
/// `std::string`.
const CXX_MACROS: [&str; 6] =
    ["__cplusplus", "__GLIBCXX__", "_GLIBCXX_USE_CXX11_ABI", "_LIBCPP_VERSION", "_LIBCPP_ABI_VERSION", "_LIBCPP_ABI_NAMESPACE"];

/// The values of [`CXX_MACROS`] for a compiler with `options`, as far as
/// these choose a library, and `more`. Empty for those it does not define,
/// `None` when it says nothing.
fn cxx_macros(compiler: &Path, options: &[String], more: &[String]) -> Option<[String; CXX_MACROS.len()]> {
    const CHOOSING: &[&str] = &["-stdlib=", "-std=", "--std=", "--sysroot=", "--target=", "-D_GLIBCXX_USE_CXX11_ABI="];
    let mut args: Vec<&str> = vec!["-dM", "-E", "-x", "c++", "-include", "cstddef"];
    for (flag, value) in flags(options) {
        match value {
            Some(value) if matches!(flag, "--sysroot" | "-isysroot" | "-target" | "-arch") => args.extend([flag, value]),
            None if flag == "-ansi" || flag.starts_with("-m") || CHOOSING.iter().any(|c| flag.starts_with(c)) => args.push(flag),
            _ => {}
        }
    }
    args.extend(more.iter().map(String::as_str));
    args.push("/dev/null");
    let text = ask(compiler, &args, |out| if out.status.success() { out.stdout } else { Vec::new() })?;
    let value = |name: &str| {
        let mut defined = text.lines().filter_map(|line| line.strip_prefix("#define ")?.strip_prefix(name)?.strip_prefix(' '));
        defined.next_back().unwrap_or_default().trim().to_string()
    };
    let values = CXX_MACROS.map(value);
    (!values[0].is_empty()).then_some(values)
}

fn is_zig(clang: &Path) -> bool {
    clang.file_name() == Some(OsStr::new(ZIG))
}

/// Zig's name for the system of `triple`.
fn zig_target(triple: &str) -> Option<String> {
    let target = Target::parse(triple).ok().filter(|t| t.os == Os::Linux)?;
    Some(format!("{}-linux-{}", triple.split('-').next()?, if target.triple.contains("musl") { "musl" } else { "gnu" }))
}

impl Job {
    /// `None` with `FORGE_CC` and `FORGE_CXX` unset, and for a command that is
    /// not Forge's.
    pub(super) fn new(compiler: &Path, driver: &OsStr, args: &[OsString]) -> Option<Job> {
        let settings = Settings::decode(&std::env::var(MODE).ok()?);
        if !settings.modes().forge() || std::env::var_os(SKIP).is_some() {
            return None;
        }
        std::env::var_os(super::STORE).filter(|v| !v.is_empty())?;
        Self::prepare(compiler, driver, args, &settings, false)
    }

    /// On the Apple path the preprocessor verifies the compiler, version and
    /// target in the same invocation that computes the object key.
    fn prepare(
        compiler: &Path,
        driver: &OsStr,
        args: &[OsString],
        settings: &Settings,
        apple: bool,
    ) -> Option<Job> {
        let started = SystemTime::now();
        CXX.store(driver.to_str().is_some_and(super::is_cxx_driver), Ordering::Relaxed);
        let Some(c) = super::parse(args) else {
            explain("not for Forge: only `-c <source> -o <object>` with options the object cache knows is");
            return None;
        };
        let language = super::infer_language(&c, driver.to_str()?);
        let Some(lang) = language.and_then(Lang::of) else {
            explain(&format!("{}: not for Forge: none of C, C++, Objective-C and Objective-C++", c.source));
            return None;
        };
        CXX.store(lang == Lang::Cxx, Ordering::Relaxed);
        if settings.of(lang).mode != Mode::Forge {
            explain(&format!("{}: not for Forge: {} is not `forge`", c.source, lang.var()));
            return None;
        }
        let Some((level, size)) = standalone_level(&c, compiler, apple) else {
            explain(&format!("{}: not for Forge: no -O1, -O2, -O3, -Os or -Oz", c.source));
            return None;
        };
        let found = || -> Result<Job, String> {
            let source = std::path::absolute(&c.source).map_err(|e| e.to_string())?;
            let (package, dir) = (std::env::var("CARGO_PKG_NAME").ok(), std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from));
            if let Some(name) = denied(package.as_deref(), dir.as_deref(), &source, &settings.allow) {
                return Err(format!("{name} has constant-time code (FORGE_CC_ALLOW={name} compiles it)"));
            }
            let (clang, args, beside_gcc) = if apple {
                (compiler.to_owned(), args.to_vec(), false)
            } else {
                let own = version(compiler).ok_or_else(|| {
                    format!("the {} compiler does not say its version", lang.name())
                })?;
                let (clang, info) =
                    clang_for(lang, compiler, &own, settings.of(lang).clang.as_deref())?;
                let target = target_of(&c.options, &info.target)?;
                if language.is_some_and(|l| l.starts_with("objective")) {
                    if let Some(option) = other_objc_runtime(&c.options) {
                        return Err(format!(
                            "Objective-C for another runtime than Apple's: {option}"
                        ));
                    }
                    if !target.macho() || own.clang.is_none() || is_zig(&clang) {
                        return Err("Objective-C for another runtime than Apple's".into());
                    }
                }
                let zig = if is_zig(&clang) {
                    zig_target(&info.target)
                } else {
                    None
                };
                let mut args = clang_args(args, &c, clang != compiler, zig);
                if lang == Lang::Cxx {
                    // (Only the name of the driver says that a `.c` file is C++.)
                    let plain = !clang
                        .file_name()
                        .is_some_and(|name| name.to_string_lossy().contains("++"));
                    if plain && clang != compiler && c.source.ends_with(".c") {
                        return Err(format!("{} compiles it as C", clang.display()));
                    }
                    args.extend(
                        pair(compiler, &own, &clang, &info, &c.options)?
                            .into_iter()
                            .map(OsString::from),
                    );
                }
                (clang, args, lang == Lang::Cxx && own.clang.is_none())
            };
            let embed_ir = settings.embed_ir && level != 0;
            let salt = if apple {
                OnceLock::new()
            } else {
                let key =
                    salt(lang, &clang, embed_ir).ok_or("this forge cannot identify itself")?;
                OnceLock::from(Some(key))
            };
            let reported = Default::default();
            let usual_selector = level != 0 && usual_selector(&c.options);
            let source = c.source.clone();
            Ok(Job { lang, clang, args, beside_gcc, embed_ir, level, size, usual_selector, salt, source, started, reported })
        };
        found().map_err(|reason| fallback(&c.source, &reason, started)).ok()
    }

    #[cfg(target_os = "macos")]
    fn identify(&self) -> Option<()> {
        self.salt
            .get_or_init(|| salt(self.lang, &self.clang, self.embed_ir))
            .as_ref()
            .map(|_| ())
    }

    /// The key of Forge's object for a source whose object by the C compiler
    /// has `key`.
    fn salted(&self, key: &str) -> String {
        let mut h = Hasher::derive_key("forge store v2 forge cc object");
        h.field(
            self.salt
                .get()
                .and_then(Option::as_ref)
                .expect("identified before object lookup"),
        );
        h.field(key);
        h.hex()
    }

    pub(super) fn salt_key(&self, key: &mut Key) {
        key.shared = self.salted(&key.shared);
        key.exact = self.salted(&key.exact);
    }

    /// The keys of direct mode for Forge's object. The outer `None`: the
    /// cache has the C compiler's object of this very source, and knows that
    /// Forge does not compile it.
    pub(super) fn direct_keys(
        &self,
        dk: Option<DirectKeys>,
        store: &Store,
        c: &Compile,
        target_dir: Option<&str>,
        cwd: &Path,
    ) -> Option<Option<DirectKeys>> {
        let Some(dk) = dk else { return Some(None) };
        let source = cwd.join(&c.source);
        for (key, shared) in [(&dk.shared, true), (&dk.exact, false)] {
            let text = store.read_direct(key, super::MAX_DIRECT_MANIFEST_BYTES);
            for entry in text.and_then(|t| super::parse_direct_manifest(&t)).unwrap_or_default() {
                if let Some(reason) = known_bad(store, &self.salted(&entry.object_key), timeout())
                    && super::verify_direct_entry(&entry, shared, c, target_dir, cwd, &source, &dk.source_sha, self.started).is_some()
                {
                    self.fall_back(&format!("known bad: {reason}"));
                    return None;
                }
            }
        }
        Some(Some(DirectKeys { shared: self.salted(&dk.shared), exact: self.salted(&dk.exact), source_sha: dk.source_sha, pch: dk.pch }))
    }

    fn fall_back(&self, reason: &str) {
        self.reported.store(true, Ordering::Relaxed);
        fallback(&self.source, reason, self.started);
    }

    /// The cache gave up before it knew what to compile.
    pub(super) fn abandoned(&self) {
        if !self.reported.load(Ordering::Relaxed) {
            self.fall_back("the object cache has no key for it");
        }
    }
}

/// The options of `args` for the Clang that writes the LLVM IR.
/// `zig`: the target for Zig, if it is the one.
fn clang_args(args: &[OsString], c: &Compile, other: bool, zig: Option<String>) -> Vec<OsString> {
    let mut out = args.to_vec();
    if other {
        // The build script chose the options for the other compiler.
        out.extend(["-Qunused-arguments", "-Wno-unknown-warning-option"].map(OsString::from));
    }
    if let Some(target) = zig {
        // The names of processors have no `-` there: `x86_64_v3`.
        for arg in &mut out {
            if let Some(text) = arg.to_str()
                && let Some((flag @ ("-march" | "-mcpu"), name)) = text.split_once('=')
            {
                *arg = format!("{flag}={}", name.replace('-', "_")).into();
            }
        }
        // Zig compiles for the processor it runs on, with debug information,
        // when no option says otherwise.
        if !flags(&c.options).any(|(f, _)| f == "-target" || f.starts_with("--target=")) {
            out.extend(["-target".into(), target.into()]);
        }
        if !flags(&c.options).any(|(f, _)| ["-mcpu=", "-march="].iter().any(|p| f.starts_with(p))) {
            out.push("-mcpu=baseline".into());
        }
        if !c.debug {
            out.push("-g0".into());
        }
    }
    out
}

/// Everything the object depends on besides what the cache keys already: the
/// code generator, and the settings it reads.
fn salt(lang: Lang, clang: &Path, embed_ir: bool) -> Option<String> {
    let content = |file: &Path| native_cache::binary_content_hash(file, &mut fs::File::open(file).ok()?);
    let mut h = Hasher::derive_key("forge store v2 forge cc salt");
    h.field("forge-cc backend v1");
    h.field(std::env::var_os("__FORGE_BACKEND_ID").unwrap_or_default().as_encoded_bytes());
    h.field(content(&std::env::current_exe().ok()?.canonicalize().ok()?)?);
    h.field([embed_ir as u8]);
    h.field(lang.name());
    if let Some(lto) = ASKED_LTO.get().map(OsString::from).or_else(|| std::env::var_os(LTO)) {
        h.field("lto");
        h.field(lto.as_encoded_bytes());
    }
    if is_zig(clang) {
        // The cache identifies the alias, which is this program.
        h.field(content(&behind_alias(clang)?.canonicalize().ok()?)?);
    }
    let mut vars: Vec<_> = variables().filter(|(name, _)| name.starts_with("FORGE_") && crate::wrapper::keys_env(name)).collect();
    vars.sort_unstable();
    for (name, value) in vars {
        h.field(name);
        h.field(value);
    }
    Some(h.hex())
}

/// Does the preprocessed source name the assembler's `.include`, rather than
/// a member such as `.included_ranges`? (The cache takes both for it, and
/// leaves the source to the C compiler.)
pub(super) fn includes_assembly(text: &[u8]) -> bool {
    const DIRECTIVE: &[u8] = b".include";
    memchr::memmem::find_iter(text, DIRECTIVE)
        .any(|at| !text.get(at + DIRECTIVE.len()).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_'))
}

// ----------------------------------------------------- sources that failed

/// The key of the record that says Forge does not compile a source, for the
/// key of its object.
fn bad_key(key: &str) -> String {
    hash::hex_of(format!("{key}.forge-cc-bad").as_bytes())
}

/// Starts the reason of a source that took longer than `FORGE_CC_TIMEOUT`.
const TIMED_OUT: &str = "timeout: more than ";

fn timed_out(limit: Duration) -> String {
    format!("{TIMED_OUT}{} s", limit.as_secs_f64())
}

/// The seconds a source had, if it took longer.
fn seconds_it_had(reason: &str) -> Option<f64> {
    reason.strip_prefix(TIMED_OUT)?.strip_suffix(" s")?.parse().ok()
}

/// Why Forge does not compile the source whose object would have `key`, when
/// it may take `limit`. A source that took too long gets another chance with
/// more time than it had, and once that made an object, the record is void.
fn known_bad(store: &Store, key: &str, limit: Duration) -> Option<String> {
    store.manifests(&bad_key(key)).find_map(|(path, m)| {
        let reason = String::from_utf8(store.read_replay(&m.stderr).ok()?).ok()?;
        if let Some(had) = seconds_it_had(&reason)
            && (had < limit.as_secs_f64() || store.manifests(key).next().is_some())
        {
            return None;
        }
        store.touch(&path);
        Some(reason)
    })
}

/// A manifest without outputs, which `forge store gc` removes like the
/// others when nothing uses it any more.
fn record_bad(store: &Store, key: &Key, reason: &str) -> Option<()> {
    record_bad_keys(store, [&key.shared, &key.exact], reason)
}

fn record_bad_keys<const N: usize>(store: &Store, keys: [&str; N], reason: &str) -> Option<()> {
    let _lock = store.write_lock().ok()??;
    let stderr = store.ingest_replay(reason.as_bytes()).ok()?;
    let manifest = Manifest { crate_name: "native".into(), created: store::now_secs(), stderr, ..Manifest::default() };
    for key in BTreeSet::from(keys) {
        store.write_manifest(&bad_key(key), &hash::hex_of(reason.as_bytes()), &manifest).ok()?;
    }
    Some(())
}

// ----------------------------------------------------------- compilation

/// What the cache knows about a source whose object it does not have.
pub(super) struct Miss<'a> {
    pub(super) store: &'a Store,
    pub(super) c: &'a Compile,
    pub(super) key: &'a Key,
    pub(super) direct: Option<&'a DirectKeys>,
    pub(super) info: &'a CompilerInfo,
    pub(super) driver: &'a str,
    pub(super) remap_flags: &'a [String],
    pub(super) prefixes: &'a [(String, &'static str)],
    pub(super) output: &'a Path,
    pub(super) search_dirs: super::SearchDirSnapshot<'a>,
}

#[derive(Debug)]
pub(crate) struct Failure {
    reason: String,
    /// The same source fails the same way the next time.
    lasting: bool,
    /// The work goes on in another thread.
    expired: bool,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for Failure {}

impl From<String> for Failure {
    fn from(reason: String) -> Failure {
        Failure { reason, lasting: true, expired: false }
    }
}

/// What the worker thread makes the object from.
struct Work {
    lang: Lang,
    beside_gcc: bool,
    ir: String,
    level: u8,
    size: OptSize,
    /// [`usual_selector`].
    usual_selector: bool,
    embed_ir: bool,
    /// Paths and names of this worktree that a shared object cannot hold.
    local: Vec<Vec<u8>>,
}

#[derive(Debug)]
struct Compiled {
    object: Vec<u8>,
    /// The payload, which is compressed, holds one of [`Work::local`].
    local: bool,
    payload: usize,
}

impl Job {
    /// Compiles the source, writes its object and stores it. `None`: the C
    /// compiler has to. `ir`: what Clang wrote already.
    pub(super) fn miss(&self, m: &Miss<'_>, ir: Option<Emitted>) -> Option<u8> {
        self.miss_with_draft(m, ir, None, restart)
    }

    fn miss_with_draft(
        &self,
        m: &Miss<'_>,
        ir: Option<Emitted>,
        draft: Option<super::DirectDraft>,
        on_timeout: fn(),
    ) -> Option<u8> {
        if let Some(reason) = known_bad(m.store, &m.key.shared, timeout()) {
            self.fall_back(&format!("known bad: {reason}"));
            return None;
        }
        let clock = Instant::now();
        let earlier = ir.as_ref().map_or(Duration::ZERO, |ir| ir.took);
        match self.compile(m, ir) {
            Ok((compiled, stderr, clang)) => {
                let _ = std::io::stderr().write_all(&stderr);
                let kind = if self.lang == Lang::Cxx { "cxx-forge" } else { "cc-forge" };
                super::log(kind, &m.c.source, self.started, "");
                let ms = (earlier + clock.elapsed()).as_millis() as u64;
                explain(&format!(
                    "{}: compiled by Forge in {ms} ms, of which Clang {} ms ({} bytes, {} of them the IR payload)",
                    m.c.source, clang.as_millis(), compiled.object.len(), compiled.payload
                ));
                self.save(m, &stderr, ms, compiled.local, draft);
                Some(0)
            }
            Err(f) => {
                let reason = one_line(&f.reason);
                if f.lasting {
                    record_bad(m.store, m.key, &reason);
                }
                self.fall_back(&reason);
                if f.expired {
                    on_timeout();
                }
                None
            }
        }
    }

    fn save(
        &self,
        m: &Miss<'_>,
        stderr: &[u8],
        ms: u64,
        local: bool,
        draft: Option<super::DirectDraft>,
    ) -> Option<()> {
        if !super::verify_inputs(&self.clang, m.remap_flags, m.c, m.key, self.started, Some(&m.search_dirs)) {
            return None;
        }
        let (key, shared) = super::save(m.store, m.key, m.prefixes, m.output, stderr, ms, local)?;
        if let Some(draft) = draft {
            if draft.entry.object_key != key || draft.entry.object_shared != shared {
                return None;
            }
            return super::publish_direct(m.store, draft);
        }
        super::save_direct(
            m.store, &self.clang, m.info, m.driver, m.remap_flags, m.c, m.output, m.key, m.direct?, key, shared, m.prefixes,
            m.search_dirs.cwd, self.started,
        )
    }

    fn compile(&self, m: &Miss<'_>, ir: Option<Emitted>) -> Result<(Compiled, Vec<u8>, Duration), Failure> {
        let (ir, stderr, clang) = match ir {
            Some(ir) => ir,
            // Replace the preprocessor's `-E -fpch-preprocess` with IR emission.
            None => self.emit_ir(m.remap_flags, &m.c.preprocess[2..], m.output)?,
        }
        .text()?;
        let local = m.prefixes.iter().map(|p| p.0.clone().into_bytes());
        let local = local.chain(m.key.moved.iter().map(|name| name.as_encoded_bytes().to_vec())).collect();
        let Job { lang, beside_gcc, level, size, usual_selector, embed_ir, .. } = *self;
        let work = Work { lang, beside_gcc, ir, level, size, usual_selector, embed_ir, local };
        let compiled = guarded(timeout(), move || compile_ir(work))?;
        write_object(m.output, &compiled.object)
            .map_err(|e| Failure { reason: format!("cannot write the object: {e}"), lasting: false, expired: false })?;
        Ok((compiled, stderr, clang))
    }

    /// The cache cannot prove which files the assembler reads. Ask the same
    /// lowerer for its diagnostic, without generating or caching an object.
    pub(super) fn diagnose_asm(&self, c: &Compile, remap_flags: &[String], ir: Option<Emitted>) {
        let ir = ir.or_else(|| {
            // A freshly edited source had no speculative frontend. Leave
            // the requested dependency file to the original compiler.
            let args: Vec<_> = c.options.iter().chain([&c.source]).collect();
            self.emit_ir(remap_flags, &args, &c.output).ok()
        });
        let Some((ir, ..)) = ir.and_then(|out| out.text().ok()) else { return };
        let selector = self.usual_selector;
        match guarded(timeout(), move || {
            let Err(TextError::Lower(e)) = lower(&ir, selector) else { return Ok(None) };
            Ok(e.reason().is_some_and(|r| r.kind == ReasonKind::InlineAsm).then(|| e.to_string()))
        }) {
            Ok(Some(reason)) => self.fall_back(&reason),
            Err(f) if f.expired => {
                self.abandoned();
                restart();
            }
            _ => {}
        }
    }

    /// The LLVM IR of the source before any optimization, and what Clang
    /// says about the source. The caller chooses the dependency flags.
    fn emit_ir(&self, remap_flags: &[String], args: &[impl AsRef<str>], output: &Path) -> Result<Emitted, Failure> {
        let clock = Instant::now();
        // For Zig, `-` is the name of a file.
        let file = is_zig(&self.clang).then(|| store::temp_sibling(output));
        let mut cmd = self.ir_command(remap_flags, args, file.as_deref().unwrap_or(Path::new("-")));
        let out = crate::child::output(&mut cmd);
        let written = file.map(|file| {
            let text = fs::read(&file).unwrap_or_default();
            let _ = fs::remove_file(file);
            text
        });
        let out = out.map_err(|e| Failure { reason: format!("cannot run Clang: {e}"), lasting: false, expired: false })?;
        Ok(Emitted { ir: written.unwrap_or(out.stdout), stderr: out.stderr, status: out.status, took: clock.elapsed() })
    }

    fn ir_command<S: AsRef<str>>(&self, remap_flags: &[String], args: &[S], output: &Path) -> Command {
        let mut cmd = compiler_command(&self.clang);
        if self.level == 0 {
            cmd.args(["-Xclang", "-disable-O0-optnone"]);
        }
        // There is no assembler to pass an option to.
        cmd.args(remap_flags)
            .args(args.iter().map(AsRef::as_ref).filter(|a| *a != NOEXECSTACK))
            .args(["-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes", "-o"])
            .arg(output)
            .stdin(Stdio::null());
        cmd
    }

    /// [`Ahead`] for a source that did not change lately. `None`: Clang writes
    /// the LLVM IR once the key is known.
    pub(super) fn ahead<'a>(
        &'a self,
        c: &'a Compile,
        remap_flags: &'a [String],
        output: &Path,
        cwd: &'a Path,
        started: SystemTime,
    ) -> Option<Ahead<'a>> {
        // (Zig keeps its own cache of what it compiles.)
        if is_zig(&self.clang) || !is_settled(&cwd.join(&c.source), started) {
            return None;
        }
        Some(Ahead { job: self, c, remap_flags, cwd, started, deps: store::temp_sibling(output), run: Mutex::default() })
    }
}

/// What Clang wrote for a source.
pub(super) struct Emitted {
    ir: Vec<u8>,
    stderr: Vec<u8>,
    status: ExitStatus,
    took: Duration,
}

impl Emitted {
    /// The LLVM IR, what Clang said, and how long it took.
    fn text(self) -> Result<(String, Vec<u8>, Duration), Failure> {
        if !self.status.success() {
            let lasting = self.status.signal().is_none();
            return Err(Failure { reason: format!("Clang writes no LLVM IR: {}", self.status), lasting, expired: false });
        }
        let ir = String::from_utf8(self.ir).map_err(|_| "the LLVM IR is not UTF-8".to_string())?;
        Ok((ir, self.stderr, self.took))
    }
}

/// Clang writing the LLVM IR of a source while the cache preprocesses it and
/// looks for its object.
///
/// The key is that of the files the preprocessing read, so the LLVM IR must
/// come from the same ones. One after the other, the second reads files whose
/// content the first recorded. Side by side, nothing says which of the two
/// read a file first, and the LLVM IR only counts if no file either of them
/// read changed since before both started: [`Ahead::is_wanted`] looks at those
/// of the preprocessing, [`Ahead::read_the_files_of`] at those Clang lists in
/// a dependency file of its own. Otherwise it is written again, after the key.
pub(super) struct Ahead<'a> {
    job: &'a Job,
    c: &'a Compile,
    remap_flags: &'a [String],
    cwd: &'a Path,
    started: SystemTime,
    /// The files Clang read. (The preprocessing writes the dependency file
    /// the command asks for.)
    deps: PathBuf,
    run: Mutex<Run>,
}

#[derive(Default)]
struct Run {
    cancelled: bool,
    child: Option<Child>,
}

/// The target of [`Ahead::deps`].
const DEPS_TARGET: &str = "ir";

impl Ahead<'_> {
    fn lock(&self) -> MutexGuard<'_, Run> {
        self.run.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `None` when it was cancelled, or Clang did not run.
    pub(super) fn run(&self) -> Option<Emitted> {
        self.run_frontend(false, std::convert::identity)
    }

    fn run_frontend(
        &self,
        integrated: bool,
        adjust: impl FnOnce(Command) -> Command,
    ) -> Option<Emitted> {
        use std::io::Read as _;
        let clock = Instant::now();
        let cmd = match self.resolved() {
            Some(argv) => {
                explain(&format!("{}: Clang's command from the driver's run for all the sources", self.c.source));
                let mut cmd = Command::new(&argv[0]);
                cmd.args(&argv[1..]).stdin(Stdio::null());
                if self.job.level == 0 {
                    cmd.arg("-disable-O0-optnone");
                }
                cmd
            }
            None => {
                let args: Vec<&String> = self.c.options.iter().chain([&self.c.source]).collect();
                let mut cmd = self.job.ir_command(self.remap_flags, &args, Path::new("-"));
                // On an Apple cache hit killing the driver alone leaves an
                // out-of-process cc1 writing to the pipe until it finishes.
                if integrated {
                    cmd.arg("-fintegrated-cc1");
                }
                cmd.args(["-MD", "-MT", DEPS_TARGET, "-MF"]).arg(&self.deps);
                cmd
            }
        };
        let mut cmd = adjust(cmd);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let (mut out, mut err) = {
            let mut run = self.lock();
            if run.cancelled {
                return None;
            }
            let mut child = crate::child::spawn(&mut cmd).ok()?;
            let pipes = (child.stdout.take()?, child.stderr.take()?);
            run.child = Some(child);
            pipes
        };
        let (mut ir, mut stderr) = (Vec::new(), Vec::new());
        let read = std::thread::scope(|s| {
            let errors = s.spawn(|| err.read_to_end(&mut stderr).is_ok());
            out.read_to_end(&mut ir).is_ok() & errors.join().unwrap_or(false)
        });
        let mut run = self.lock();
        let status = run.child.as_mut()?.wait().ok()?;
        // (Stopped by a signal, Clang gets another chance.)
        (read && !run.cancelled && status.code().is_some()).then(|| Emitted { ir, stderr, status, took: clock.elapsed() })
    }

    /// The command of Clang's frontend for [`Ahead::run`], if `forge cc` of
    /// several sources has it already (it does not wait for it): what the
    /// driver of the C compiler runs for the same command, with the
    /// dependency file of this process.
    fn resolved(&self) -> Option<Vec<OsString>> {
        let file = std::env::var_os(FRONTEND)?;
        if !self.remap_flags.is_empty() {
            return None;
        }
        let text = fs::read(file).ok()?;
        let fields: Vec<&[u8]> = text.strip_suffix(b"\0")?.split(|b| *b == 0).collect();
        let options = self.c.options.iter().filter(|a| *a != NOEXECSTACK);
        let own = [self.job.clang.to_str()?].into_iter().chain(options.map(String::as_str)).chain([self.c.source.as_str()]);
        let resolved = driver::Resolved::parse(&fields)?;
        resolved.is_for(own).then(|| resolved.command(&self.deps))
    }

    /// The LLVM IR is not needed: stops Clang.
    pub(super) fn cancel(&self) {
        let mut run = self.lock();
        run.cancelled = true;
        if let Some(child) = &mut run.child {
            let _ = child.kill();
        }
    }

    /// Whether Forge is to compile the source whose object would have `key`,
    /// from files that did not change since before Clang read them.
    pub(super) fn is_wanted(&self, store: &Store, key: &Key) -> bool {
        let settled = |r: &super::FileRecord| r.id.is_some_and(|id| id.settled(self.started));
        key.file_records.iter().all(settled) && known_bad(store, &key.shared, timeout()).is_none()
    }

    /// Whether the LLVM IR is that of the files `key` is of: Clang read them
    /// all, and nothing else that changed or is gone. (An error is the same
    /// either way: the C compiler gets the source. Not once it was cancelled:
    /// the error could be that of a header that was not complete yet.)
    pub(super) fn read_the_files_of(&self, key: &Key, ir: &Emitted) -> bool {
        if self.lock().cancelled {
            return false;
        }
        if !ir.status.success() {
            return true;
        }
        let Some(files) = fs::read(&self.deps).ok().and_then(|text| listed_files(&text)) else { return false };
        let mut read = HashSet::with_capacity(files.len());
        for file in files {
            let file = self.cwd.join(file);
            let Some(id) = settled_input(&file, self.started) else {
                return false;
            };
            read.insert((id.dev, id.ino));
        }
        key.file_records.iter().all(|r| r.id.is_some_and(|id| read.contains(&(id.dev, id.ino))))
    }
}

impl Drop for Ahead<'_> {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.deps);
    }
}

/// The identity of a file unchanged since before `at`. A regular header
/// needs one metadata query. For a symlink, check both the link and its
/// target and use the identity of the file that the compiler opened.
fn settled_input(path: &Path, at: SystemTime) -> Option<store::FileIdentity> {
    let md = fs::symlink_metadata(path).ok()?;
    let id = if md.is_symlink() {
        if !store::settled(&md, at) {
            return None;
        }
        store::FileIdentity::from_path(path)?
    } else {
        store::FileIdentity::from_metadata(&md)?
    };
    id.settled(at).then_some(id)
}

fn is_settled(path: &Path, at: SystemTime) -> bool {
    settled_input(path, at).is_some()
}

/// The files a dependency file of [`Ahead`] lists. `None` when a name has a
/// character that is written in another way, besides the space.
fn listed_files(text: &[u8]) -> Option<Vec<PathBuf>> {
    let text = std::str::from_utf8(text).ok()?.strip_prefix(DEPS_TARGET)?.strip_prefix(':')?;
    let text = text.replace("\\\r\n", " ").replace("\\\n", " ");
    let (mut files, mut name) = (Vec::new(), String::new());
    let mut chars = text.trim_end().chars();
    while let Some(c) = chars.next() {
        match c {
            ' ' if name.is_empty() => {}
            ' ' => files.push(PathBuf::from(std::mem::take(&mut name))),
            '\\' if chars.next() == Some(' ') => name.push(' '),
            '\\' | '$' | '#' | '\n' | '\r' | '\t' => return None,
            c => name.push(c),
        }
    }
    files.extend((!name.is_empty()).then(|| PathBuf::from(name)));
    Some(files)
}

fn timeout() -> Duration {
    let seconds = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok());
    let asked = seconds("FORGE_CC_TIMEOUT").or_else(|| seconds("FORGE_NATIVE_TIMEOUT"));
    asked.and_then(|s| Duration::try_from_secs_f64(s).ok()).unwrap_or(DEFAULT_TIMEOUT)
}

/// Runs `work` in a thread of its own, for at most `limit`. A panic is an
/// error like another, and prints nothing.
fn guarded<T: Send + 'static>(limit: Duration, work: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, Failure> {
    with_panic_report(|message| run_guarded(limit, work, message))
}

// The hook belongs to the process. Install it once around all the workers
// of a batch. Their failures are diagnosed on the isolated retry.
fn with_panic_report<T>(work: impl FnOnce(&Mutex<Option<String>>) -> T) -> T {
    let message = Arc::new(Mutex::new(None::<String>));
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new({
        let message = message.clone();
        move |info| {
            if let Ok(mut first) = message.lock() {
                first.get_or_insert_with(|| info.to_string());
            }
        }
    }));
    let result = work(&message);
    std::panic::set_hook(hook);
    result
}

fn run_guarded<T: Send + 'static>(
    limit: Duration, work: impl FnOnce() -> Result<T, String> + Send + 'static, message: &Mutex<Option<String>>,
) -> Result<T, Failure> {
    let expired = || Failure { reason: timed_out(limit), lasting: true, expired: !limit.is_zero() };
    if limit.is_zero() {
        return Err(expired());
    }
    let (done, result) = mpsc::channel();
    // A worker can finish before the caller even reaches recv_timeout.
    // Charge startup to the same budget and measure completion in the worker.
    let start = Instant::now();
    let thread = std::thread::Builder::new().name("forge-cc".into()).stack_size(STACK).spawn(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        let _ = done.send((start.elapsed(), outcome));
    });
    match thread {
        Err(e) => Err(Failure { reason: format!("no thread: {e}"), lasting: false, expired: false }),
        Ok(_) => match result.recv_timeout(limit.saturating_sub(start.elapsed())) {
            Ok((elapsed, Ok(result))) if elapsed <= limit => result.map_err(Failure::from),
            Ok((_, Err(payload))) => {
                // Dropping it can panic again.
                std::mem::forget(payload);
                let message = message.lock().ok().and_then(|mut m| m.take()).unwrap_or_default();
                Err(format!("panic: {message}").into())
            }
            Ok((_, Ok(_))) | Err(_) => Err(expired()),
        },
    }
}

fn compile_ir(mut work: Work) -> Result<Compiled, String> {
    let lowered = lower(&std::mem::take(&mut work.ir), work.usual_selector).map_err(|e| match e {
        TextError::Parse(e) => format!("LLVM IR: {e}"),
        TextError::Lower(e) => e.to_string(),
    })?;
    compile_lowered(lowered, &work)
}

fn lower(ir: &str, usual_selector: bool) -> Result<Lowered, TextError> {
    let options = LowerOptions { optimized_clang: usual_selector, ..LowerOptions::default() };
    forge_llvm_ir::lower_text(ir, &options)
}

/// Give the Mach-O linker permission to hide a coalesced inline function
/// when this translation unit only calls it. A different object taking its
/// address can still require an export. Keep the original declarations in
/// the LTO payload, which can later be combined with those other uses.
fn mark_direct_inlines(module: &mut forge::ir::Module) {
    use forge::ir::{InstData, Linkage, Symbol};

    let d = &module.decls;
    let eligible =
        |f: &forge::ir::FuncDecl| f.linkage == Linkage::OnceOdr && f.addr_significant && !f.used;
    if !d.undefined.is_empty() || !d.funcs.iter().any(eligible) {
        return;
    }
    let mut can_hide: Vec<_> = d.funcs.iter().map(eligible).collect();
    if let Some(id) = d.personality {
        can_hide[id.index()] = false;
    }
    for alias in &d.func_aliases {
        can_hide[alias.target.index()] = false;
    }
    for r in d.datas.iter().flat_map(|data| &data.relocs) {
        if let Symbol::Func(id) = r.target {
            can_hide[id.index()] = false;
        }
    }
    for f in module.bodies.iter().flatten() {
        for (_, i) in f.layout_insts() {
            if let InstData::SymbolAddr {
                sym: Symbol::Func(id),
                ..
            } = *f.inst(i)
            {
                can_hide[id.index()] = false;
            }
        }
    }
    for (f, hide) in module.decls.funcs.iter_mut().zip(can_hide) {
        if hide {
            f.addr_significant = false;
        }
    }
}

fn compile_lowered(mut lowered: Lowered, work: &Work) -> Result<Compiled, String> {
    // Only the fresh LLVM reader knows which ARC releases are imprecise.
    // Complete the proof on promoted SSA values before serializing for LTO.
    if work.level > 0 {
        for &(id, scalars) in &lowered.objc_forwarders {
            if let Some(f) = &mut lowered.module.bodies[id.index()] {
                forge_opt::objc::elide_forwarded_parameters(f, &lowered.module.decls, scalars);
            }
        }
    }
    let (mut payload, mut local) = (None, false);
    if work.embed_ir {
        let names = |wire: &[u8]| work.local.iter().any(|name| memchr::memmem::find(wire, name).is_some());
        // (Other targets always have a frame pointer, or leave it to the
        // code generator.)
        let frames = match lowered.frame_pointers {
            _ if !lowered.triple.starts_with("x86_64") => Frames::MayOmit,
            FramePointerPolicy::MayOmit => Frames::MayOmit,
            FramePointerPolicy::NonLeaf => Frames::NonLeaf,
            FramePointerPolicy::Always => Frames::Always,
        };
        let encoded = c_payload::encode_with(&lowered.module, work.lang.source(), work.level, work.size, frames, |wire| local = names(wire));
        payload = Some(encoded.map_err(|e| format!("IR payload: {e}"))?);
    }
    // The LLVM reader rejects functions and calls that disable builtins.
    if work.level > 0 {
        forge::simplify_c_output(&mut lowered.module);
    }
    if work.lang == Lang::Cxx
        && work.level > 0
        && Target::parse(&lowered.triple).is_ok_and(|t| t.macho())
    {
        mark_direct_inlines(&mut lowered.module);
    }
    let payload_len = payload.as_ref().map_or(0, Vec::len);
    let frame_pointers = match lowered.frame_pointers {
        FramePointerPolicy::MayOmit => FramePointers::MayOmit,
        FramePointerPolicy::NonLeaf => FramePointers::NonLeaf,
        FramePointerPolicy::Always => FramePointers::Always,
    };
    let opts = CompileOptions { ir_payload: payload, ..options(lowered.triple, work.level, work.size, frame_pointers) };
    let object = if lowered.unwind_tables {
        forge::compile_module(lowered.module, &opts)
    } else {
        forge::compile_module_without_unwind_tables(lowered.module, &opts)
    };
    let object = object.map_err(|e| format!("code generation: {e}"))?;
    check_symbols(&object, &lowered.defined_globals, &lowered.discardable_globals)?;
    if work.beside_gcc {
        check_names(&object, &lowered.discardable_globals)?;
    }
    Ok(Compiled { object, local, payload: payload_len })
}

/// The code generator's options for C and C++ at an optimization level.
pub(crate) fn options(triple: String, level: u8, size: OptSize, frame_pointers: FramePointers) -> CompileOptions {
    CompileOptions {
        triple,
        fast_o0: level == 0,
        opt_level: match level {
            0 => OptLevel::O0,
            1 => OptLevel::O1,
            2 => OptLevel::O2,
            _ => OptLevel::O3,
        },
        function_sections: true,
        // Two functions of one source have two addresses.
        fold_identical: false,
        inline_policy: match size {
            OptSize::None => InlinePolicy::Default,
            OptSize::Size => InlinePolicy::Size,
            OptSize::MinSize => InlinePolicy::MinSize,
        },
        frame_pointers,
        ..CompileOptions::default()
    }
}

/// The object must define the global symbols the source does, except for the
/// `discardable` ones it does not use itself, and no other but the slots of the
/// unwind tables ([`forge::ir::unwind::ELF_SLOT`]). A difference is a bug of the
/// lowerer or the code generator.
fn check_symbols(object: &[u8], expected: &[String], discardable: &[String]) -> Result<(), String> {
    let file = object::File::parse(object).map_err(|e| format!("symbols: {e}"))?;
    let macho = file.format() == object::BinaryFormat::MachO;
    // `\x01` marks a name that is not to be decorated.
    let decorated = |names: &[String]| -> BTreeSet<String> {
        let name = |name: &String| match name.strip_prefix('\x01') {
            Some(exact) => exact.to_string(),
            None if macho => format!("_{name}"),
            None => name.clone(),
        };
        names.iter().map(name).collect()
    };
    let (expected, discardable) = (decorated(expected), decorated(discardable));
    let (mut defined, mut used) = (BTreeSet::new(), BTreeSet::new());
    for symbol in file.symbols().filter(|s| s.is_global()) {
        let name = symbol.name().map_err(|e| format!("symbols: {e}"))?.to_string();
        // A nonzero value on a Mach-O undefined symbol requests common
        // storage of that size. The object provides a tentative definition.
        let unresolved = symbol.is_undefined() && !(macho && symbol.address() != 0);
        if unresolved { &mut used } else { &mut defined }.insert(name);
    }
    let of_source = |name: &&String| expected.contains(*name) || discardable.contains(*name);
    let missing: Vec<&String> = expected.difference(&defined).chain(used.iter().filter(of_source)).collect();
    let extra: Vec<&String> = defined.iter().filter(|name| !of_source(name) && !name.starts_with(ELF_SLOT)).collect();
    if missing.is_empty() && extra.is_empty() {
        return Ok(());
    }
    let some = |names: Vec<&String>| names.into_iter().take(4).cloned().collect::<Vec<_>>().join(" ");
    Err(format!("symbols: the object does not define the symbols of the source (missing: {}; not expected: {})", some(missing), some(extra)))
}

/// The object must not need a symbol that `g++` gives another name than Clang:
/// the program would have two of a variable it declares once. An inline
/// function can have two names: each object brings its own.
fn check_names(object: &[u8], discardable: &[String]) -> Result<(), String> {
    let file = object::File::parse(object).map_err(|e| format!("symbols: {e}"))?;
    for symbol in file.symbols().filter(|s| s.is_global()) {
        let name = symbol.name().map_err(|e| format!("symbols: {e}"))?;
        let function = symbol.kind() == object::SymbolKind::Text;
        if function && discardable.binary_search_by(|known| known.as_str().cmp(name)).is_ok() {
            continue;
        }
        if let Some(what) = named_otherwise_by_gcc(name, function || symbol.is_undefined()) {
            return Err(format!("g++ has another name for {name} ({what})"));
        }
    }
    Ok(())
}

/// What in a mangled name GCC writes in another way than Clang, in some
/// version of either. `function`: it is, or can be, the name of a function.
/// Says more names than there are, never fewer of those known to differ.
fn named_otherwise_by_gcc(name: &str, function: bool) -> Option<&'static str> {
    let code = name.strip_prefix("_Z")?.as_bytes();
    // The places where something other than a part of an identifier can start.
    // A number is the length of the identifier after it, or (before one of
    // few characters) a number: both are followed where both are possible.
    let mut starts = vec![false; code.len() + 1];
    starts[0] = true;
    for at in 0..code.len() {
        if !starts[at] {
            continue;
        }
        let digits = code[at..].iter().take_while(|c| c.is_ascii_digit()).count();
        if digits == 0 {
            starts[at + 1] = true;
            continue;
        }
        let end = at + digits;
        let length = name[2 + at..2 + end].parse::<usize>().unwrap_or(usize::MAX);
        if let Some(start) = end.checked_add(length).and_then(|next| starts.get_mut(next)) {
            *start = true;
        }
        let number = code.get(end).is_none_or(|c| b"_EpIDC".contains(c)) || at > 0 && b"CDI".contains(&code[at - 1]);
        if number {
            starts[end] = true;
        }
    }
    let at = |what: &str| (0..code.len()).filter(|&i| starts[i] && code[i..].starts_with(what.as_bytes())).collect::<Vec<_>>();
    let has = |what: &[&str]| what.iter().any(|what| !at(what).is_empty());
    let tags: Vec<usize> = at("B").into_iter().filter(|&i| code.get(i + 1).is_some_and(u8::is_ascii_digit)).collect();
    // `_ZZ1fvE1n` is the variable `n` of the function `f`, `_ZGVZ1fvE1n` its
    // guard, `_ZTVZ1fvE1C` the table of its class `C`, and `_ZZZ1fvENKUlvE_clEvE1n`
    // a variable of its lambda.
    let of = ["GV", "TV", "TI", "TS", "TT", "GR", "TH", "TW"].iter().find_map(|kind| code.strip_prefix(kind.as_bytes())).unwrap_or(code);
    let local = of.starts_with(b"Z");
    if has(&["Tn", "Tk", "Tt", "Ty", "Q"]) {
        return Some("the parameters of a template");
    }
    if has(&["LDn"]) {
        return Some("a null pointer as an argument of a template");
    }
    if !tags.is_empty() {
        // A template's variable: GCC leaves the tag out.
        let of_template = |&i: &usize| {
            let rest = &code[i + 1..];
            let digits = rest.iter().take_while(|c| c.is_ascii_digit()).count();
            let length = std::str::from_utf8(&rest[..digits]).ok().and_then(|n| n.parse::<usize>().ok());
            length.and_then(|n| rest.get(digits.checked_add(n)?)) == Some(&b'I')
        };
        // A function of an instance of a class template: an explicit
        // instantiation is one other objects call, and with `auto` Clang tags
        // its name with what the deduced type has, GCC does not.
        let of_instance = at("I").first().is_some_and(|&i| tags.iter().any(|&tag| tag > i));
        if local || has(&["Da", "Dc"]) || !function && tags.iter().any(of_template) || function && of_instance {
            return Some("an ABI tag");
        }
    }
    if has(&["MUl"]) || local && has(&["Ul"]) && !of.starts_with(b"ZZ") {
        return Some("a lambda of a class or a variable");
    }
    (local && has(&["X", "DT", "Dt"])).then_some("an expression in a type")
}

fn write_object(output: &Path, object: &[u8]) -> std::io::Result<()> {
    let temp = store::temp_sibling(output);
    let written = fs::write(&temp, object).and_then(|()| fs::rename(&temp, output));
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written
}

/// Starts this command again without Forge: the threads that took too long
/// cannot be stopped, and would take the C compiler's processor time and
/// memory. The tokens they have of Cargo's jobserver go back first: nothing
/// would return them afterwards. Returns if it cannot start.
fn restart() {
    forge::ir::threads::surrender();
    // The standalone CLI execs its alias with SKIP on return. Restarting
    // the original CLI argv here would retry the same job indefinitely.
    if CLI_DRIVER.get().is_some() {
        return;
    }
    let mut args = std::env::args_os();
    let (Some(argv0), Ok(exe)) = (args.next(), std::env::current_exe()) else { return };
    let _ = Command::new(exe).arg0(argv0).args(args).env(SKIP, "1").exec();
}

// --------------------------------------------------------------- reports

/// A reason on one line of the session's log.
fn one_line(reason: &str) -> String {
    let line = reason.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(MAX_REASON) {
        Some((end, _)) => format!("{}...", &line[..end]),
        None => line,
    }
}

/// The command this process would be, for its messages.
fn command() -> &'static str {
    if CXX.load(Ordering::Relaxed) { Lang::Cxx } else { Lang::C }.command()
}

/// Notes that the C compiler gets a source Forge was to compile.
fn fallback(source: &str, reason: &str, started: SystemTime) {
    let reason = one_line(reason);
    if reporting_fallbacks() {
        eprintln!("{}: {source}: fallback ({reason})", command());
    }
    let kind = if CXX.load(Ordering::Relaxed) { "cxx-fallback" } else { "cc-fallback" };
    super::log_line(kind, source, &reason, started);
}

pub(super) fn reporting_fallbacks() -> bool {
    explaining() || std::env::var_os("FORGE_VERBOSE").is_some_and(|v| !v.is_empty() && v != "0")
}

fn explaining() -> bool {
    CLI_EXPLAIN.load(Ordering::Relaxed) || std::env::var_os(EXPLAIN).is_some()
}

fn explain(what: &str) {
    if explaining() {
        eprintln!("{}: {what}", command());
    }
}

/// `--explain` for the events the cache logs.
pub(super) fn explain_event(kind: &str, source: &str) {
    let name = if CXX.load(Ordering::Relaxed) { "C++" } else { "C" };
    match kind {
        "cc-hit" => explain(&format!("{source}: object from the cache")),
        "cc-miss" => explain(&format!("{source}: compiled by the {name} compiler")),
        _ => {}
    }
}

/// The part of a build's summary about Forge's C and C++, from the session's
/// log: empty without any.
pub(crate) fn summary(log: &str) -> String {
    let count = |kind: &str| log.lines().filter(|line| line.split('\t').next() == Some(kind)).count();
    let mut text = String::new();
    for (name, forge, fallbacks) in [("C", "cc-forge", "cc-fallback"), ("C++", "cxx-forge", "cxx-fallback")] {
        let (forge, fallbacks) = (count(forge), count(fallbacks));
        if forge + fallbacks > 0 {
            let plural = if forge == 1 { "" } else { "s" };
            text += &format!("; {name}: {forge} object{plural} compiled by Forge, {fallbacks} left to the {name} compiler");
        }
    }
    text
}

/// For `forge doctor`: whether something is wrong with one language, what
/// there is, and what to do about it.
pub(crate) fn doctor(lang: Lang) -> (bool, String, Option<&'static str>) {
    let fix = match lang {
        Lang::C => "install clang, or set FORGE_CC_CLANG to a Clang or to zig",
        Lang::Cxx => "install clang++, or set FORGE_CXX_CLANG to a Clang",
    };
    let (name, var) = (lang.name(), lang.var());
    let (settings, notes) = Settings::from_env();
    let notes = notes.into_iter().find(|note| note.starts_with(&format!("{var}=")) || note.starts_with(lang.clang_var()) || note.starts_with("FORGE_FRONTEND_CLANG"));
    let front = settings.of(lang);
    let [plain, _, clang] = lang.drivers();
    let compiler = [plain, clang].iter().find_map(|name| super::real_compiler(OsStr::new(name)));
    let clang = compiler.as_ref().ok_or(format!("no {name} compiler on PATH")).and_then(|cc| {
        let own = version(cc).ok_or_else(|| format!("{} does not say its version", cc.display()))?;
        let (clang, info) = clang_for(lang, cc, &own, front.clang.as_deref())?;
        target_of(&[], &info.target)?;
        if lang == Lang::Cxx {
            pair(cc, &own, &clang, &info, &[])?;
        }
        let shown = behind_alias(&clang).map_or_else(|| clang.display().to_string(), |zig| format!("{} cc", zig.display()));
        Ok(format!("{shown}, Clang {}, {}", info.clang.unwrap_or_default(), info.target))
    });
    let mode = match front.mode {
        Mode::Forge => format!("on ({var}=forge)"),
        Mode::Off if std::env::var_os(var).is_none() => "off, and no object cache (FORGE_CC=off)".to_string(),
        Mode::Off => format!("off, and no object cache ({var}=off)"),
        Mode::Cache => format!("off ({var}=forge compiles the {name} of build scripts with Forge)"),
    };
    match (clang, notes) {
        (_, Some(note)) => (true, note, Some("correct or unset the variable")),
        (Ok(clang), None) => (false, format!("{mode}; LLVM IR from {clang}"), None),
        (Err(why), None) if front.mode == Mode::Forge => (true, format!("{mode}, but {why}"), Some(fix)),
        (Err(why), None) => (false, format!("{mode}; not available: {why}"), None),
    }
}

// ----------------------------------------------- `forge cc` and `forge c++`

#[cfg(target_os = "macos")]
#[path = "forge_cc_apple.rs"]
mod apple;
#[path = "forge_cc_preamble.rs"]
mod preamble;
#[cfg(target_os = "linux")]
#[path = "forge_cc_frontend.rs"]
pub(super) mod frontend;
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[path = "forge_cc_lookup.rs"]
mod lookup;
#[path = "forge_cc_driver.rs"]
mod driver;
#[path = "forge_cc_link.rs"]
mod link_plan;
#[path = "forge_cc_lto.rs"]
mod lto;
pub(crate) use lto::HubLink;
#[cfg(target_os = "macos")]
pub(crate) use driver::batch::NativePrefix;

/// Keep the worker's admission decision separate from failures of the guard.
/// Even a zero timeout (lasting for the C cache at that limit, no running
/// thread) must be retried by Hub, whose action key has no time limit.
pub(crate) fn hub_codegen<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T, Failure> {
    guarded(timeout(), move || Ok(work())).inspect_err(|f| {
        if f.expired {
            forge::ir::threads::surrender();
        }
    })
}

/// Prepare the checked Apple linker command for a swiftc job. Only the
/// returned closure can execute it. A caller recording a cold link can
/// drop the closure even if another build just populated the store.
#[cfg(target_os = "macos")]
pub(crate) fn swift_link_plan<'a>(compiler: &'a Path, args: &[String], store: &'a Path) -> Option<impl FnOnce() -> Option<std::process::Output> + 'a> {
    static SETTINGS: Settings = Settings::DEFAULT;
    let launch = driver::Launch {
        command: &|_| unreachable!("link-only invocation"),
        compiler,
        under: "__FORGE_CC_UNDER_SWIFT",
        lang: Lang::C,
        explain: false,
        batch: Some((&SETTINGS, store)),
        resolve: false,
        lto: Err(String::new()),
    };
    let plan = link_plan::prepare(&launch, args, link_plan::Phase::Plain)?;
    Some(move || plan.run(&launch))
}

/// A Hub plan has already resolved its compiler and all inputs. Reuse the
/// two-link engine directly, leaving fallback to the owner of the plan.
pub(crate) fn hub_link(compiler: &Path, args: &[String], store: &Path, output: &str, scratch: &Path,
    plan: HubLink<'_>) -> Result<(), String> {
    let launch = driver::Launch {
        command: &|_| unreachable!("link-only invocation"), compiler, under: "__FORGE_CC_UNDER_HUB",
        lang: Lang::C, explain: true, batch: None, resolve: false, lto: Ok(store.to_owned()),
    };
    lto::hub_link(&launch, store, args, output, scratch, plan)
}

fn usage(lang: Lang) -> String {
    let (command, name, var) = (lang.command(), lang.name(), lang.var());
    let (compiler, plain, source) = match lang {
        Lang::C => ("$CC, or cc", "CC=\"forge cc\"", "c"),
        Lang::Cxx => ("$CXX, or c++", "CXX=\"forge c++\"", "cpp"),
    };
    let also = if lang == Lang::Cxx { " (or `forge cxx`)" } else { "" };
    let (objc, objc_source, objc_x) = match lang {
        Lang::C => ("Objective-C", "m", "objective-c"),
        Lang::Cxx => ("Objective-C++", "mm", "objective-c++"),
    };
    format!(
        "usage: {command} [options] <{name} compiler arguments>

Runs the {name} compiler ({compiler}) as a build script does under forge build:
through the object cache and, with Forge, its {name} compiler. It takes the place
of the compiler in a build: {plain}{also}. A command with several sources, or
one that compiles and links, has each source compiled on its own, side by side,
then the compiler links the objects with the other inputs.

  --forge-mode=MODE       forge: compile {name} with Forge; cache: the {name}
                          compiler and the object cache; off: the {name} compiler.
                          Default: {var}, or forge if it is not set
  --forge-explain         say on stderr what compiled the source, or why Forge
                          did not
  --forge-frontend=PATH   the Clang that writes the LLVM IR ({})
  --forge-no-embed-ir     no Forge IR in the objects, for link-time optimization
                          with Rust. The same as --forge-lto=off

For explicit -O0 without debug information or LTO, Forge can compile an
ordinary object without embedded IR. At -O1, -O2, -O3, -Os or -Oz it compiles
each source (`a.{source}`) with the
dependency files of -MD and -MMD and precompiled headers (-include-pch). On
Apple systems it compiles {objc} (`a.{objc_source}`, `-x {objc_x}`) the same way,
with -fobjc-arc, -fblocks and -framework, but without -fmodules. It leaves
everything else to the {name} compiler, whose exit status is returned: probes
such as --version, -E, -S, -fsyntax-only and building a precompiled header.

On macOS, eligible links reuse Apple Clang's linker command. --forge-explain
reports each reuse. Set FORGE_CC_LINK_PLAN=0 to keep every link on the driver.

With -flto (or -flto=thin, -flto=full), the objects stay ordinary ones that any
linker takes, and the link optimizes the objects and archive members that have
Forge IR as one program. Without Forge IR in the objects, -flto is the {name}
compiler's own.

Options from before, which go first: --forge and --clang (--forge-mode=forge and
--forge-mode=cache), --auto (what {var} says), --explain, and `--` before the
compiler's arguments.",
        lang.clang_var()
    )
}

#[derive(Debug, PartialEq, Eq, Default)]
struct CmdArgs {
    /// `Some(None)`: what the environment says, with no default of its own.
    mode: Option<Option<Mode>>,
    explain: bool,
    embed_ir: Option<bool>,
    frontend: Option<String>,
    rest: Vec<String>,
}

/// Takes Forge's own options out of the compiler's arguments. All of them
/// start with `--forge-`, except for those of the first versions of `forge cc`:
/// they only count before anything else.
fn parse_cmd(args: &[String]) -> Result<CmdArgs, String> {
    let mut parsed = CmdArgs::default();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let first = parsed.rest.is_empty();
        match arg.as_str() {
            "--forge" if first => parsed.mode = Some(Some(Mode::Forge)),
            "--clang" if first => parsed.mode = Some(Some(Mode::Cache)),
            "--auto" if first => parsed.mode = Some(None),
            "--explain" if first => parsed.explain = true,
            "--" => {
                if !first {
                    parsed.rest.push(arg.clone());
                }
                parsed.rest.extend(args.by_ref().cloned());
            }
            "--forge-explain" => parsed.explain = true,
            "--forge-no-embed-ir" => parsed.embed_ir = Some(false),
            other => match other.strip_prefix("--forge-").map(|option| option.split_once('=').unwrap_or((option, ""))) {
                None => parsed.rest.push(arg.clone()),
                Some(("mode", mode)) => {
                    let mode = Mode::from_name(mode).ok_or_else(|| format!("--forge-mode={mode} is not `forge`, `cache` or `off`"))?;
                    parsed.mode = Some(Some(mode));
                }
                Some(("lto", "on")) => parsed.embed_ir = Some(true),
                Some(("lto", "off")) => parsed.embed_ir = Some(false),
                Some(("frontend", path)) if !path.is_empty() => parsed.frontend = Some(path.to_string()),
                Some(_) => return Err(format!("unknown option `{other}`")),
            },
        }
    }
    if parsed.rest.is_empty() {
        return Err("no arguments for the compiler".into());
    }
    Ok(parsed)
}

/// The compiler the command stands for: `$CC` (the compiler of an alias of
/// `forge build` in it), or `cc` on `PATH`, unless it would run this command
/// again.
fn default_compiler(lang: Lang) -> Option<PathBuf> {
    let path = search_path();
    let [plain, _, clang] = lang.drivers();
    let var = if lang == Lang::Cxx { "CXX" } else { "CC" };
    let chosen = std::env::var(var).ok().and_then(|cc| find_program(cc.trim(), &path));
    let chosen = chosen.map(|cc| behind_alias(&cc).unwrap_or(cc)).filter(|cc| !leads_back_here(cc));
    let on_path = |name: &&str| path.iter().filter_map(|dir| native_cache::find(std::slice::from_ref(dir), OsStr::new(name))).find(|cc| !leads_back_here(cc));
    chosen.or_else(|| [plain, clang].iter().find_map(on_path))
}

/// Whether `program` would run this command again: this forge (CMake runs
/// the compiler with `CC` set to its first word), or the compiler of a `forge
/// cc` this process runs under ([`UNDER`]: a script that runs `forge cc`).
fn leads_back_here(program: &Path) -> bool {
    let Ok(program) = program.canonicalize() else { return false };
    let own = std::env::current_exe().and_then(|exe| exe.canonicalize()).ok();
    let under = |(name, value): (OsString, OsString)| {
        name.to_str().is_some_and(|name| name.starts_with(UNDER)) && Path::new(&value).canonicalize().ok().as_ref() == Some(&program)
    };
    own.as_ref() == Some(&program) || std::env::vars_os().any(under)
}

/// `forge cc` and `forge c++`: becomes the alias of the compiler a build would
/// run.
pub(crate) fn cmd(lang: Lang, args: &[String]) -> i32 {
    if args.first().is_some_and(|a| a == "-h" || a == "--help") {
        println!("{}", usage(lang));
        return 0;
    }
    let parsed = match parse_cmd(args) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("forge: {e}\n{}", usage(lang));
            return 2;
        }
    };
    let Some(compiler) = default_compiler(lang) else {
        let (name, [plain, ..], var) = (lang.name(), lang.drivers(), if lang == Lang::Cxx { "CXX" } else { "CC" });
        eprintln!("forge: no {name} compiler: ${var} is not one, and there is no {plain} on PATH");
        return 127;
    };
    let (mut settings, notes) = Settings::from_env();
    for note in notes {
        eprintln!("forge: note: {note}");
    }
    if let Some(name) = &parsed.frontend {
        let found = if lang == Lang::Cxx { cxx_name(name).and_then(|name| find_clang(&name)) } else { None };
        let Some(clang) = found.or_else(|| find_clang(name)) else {
            eprintln!("forge: --forge-frontend={name}: no such compiler");
            return 2;
        };
        settings.of_mut(lang).clang = Some(clang);
    }
    settings.embed_ir = parsed.embed_ir.unwrap_or(settings.embed_ir);
    let asked = |lang: Lang| std::env::var(lang.var()).is_ok_and(|v| !v.trim().is_empty());
    match parsed.mode {
        Some(Some(mode)) => settings.of_mut(lang).mode = mode,
        None if !asked(lang) => settings.of_mut(lang).mode = Mode::Forge,
        _ => {}
    }
    // The sources of one command can be of both languages: `c++ app.mm list.m`.
    let other = if lang == Lang::Cxx { Lang::C } else { Lang::Cxx };
    if parsed.mode != Some(None) && !asked(other) {
        settings.of_mut(other).mode = settings.of(lang).mode;
    }
    let asked = asked(lang);
    let alias = std::env::current_exe().ok().and_then(|exe| {
        let (id, alias) = make_alias(&exe, &compiler, compiler.file_name()?)?;
        Some((exe, id, alias))
    });
    let Some((exe, id, alias)) = alias else {
        eprintln!("forge: cannot write to {}", store::forge_home().display());
        return 1;
    };
    let (mut root, mut mode) = (None, None);
    if std::env::var_os("FORGE_NATIVE_CACHE").as_deref() == Some(OsStr::new("0")) {
        if settings.of(lang).mode == Mode::Forge && (asked || parsed.mode.is_some()) {
            eprintln!("forge: note: {}", needs_cache("Forge", lang));
        }
    } else if !settings.modes().off() {
        let default = super::default_root();
        root = Some(std::path::absolute(&default).unwrap_or(default));
        mode = settings.encode();
    }
    // The alias of the compiler, for one compilation or the whole command.
    let under = format!("{UNDER}{id}");
    let command = |args: &[String]| {
        let mut cmd = Command::new(&exe);
        cmd.arg0(&alias).args(args).env(format!("{REAL}{id}"), &compiler).env(&under, &compiler);
        cmd.env_remove(MODE).env_remove(super::STORE).env_remove(SKIP).env_remove(EXPLAIN).env_remove(FRONTEND).env_remove(LTO);
        if let Some(root) = &root {
            cmd.env(super::STORE, root);
        }
        if let Some(mode) = &mode {
            cmd.env(MODE, mode);
        }
        if parsed.explain {
            cmd.env(EXPLAIN, "1");
        }
        cmd
    };
    CXX.store(lang == Lang::Cxx, Ordering::Relaxed);
    // (Clang's own commands only count for Forge.)
    let resolve = root.is_some() && [Lang::C, Lang::Cxx].iter().any(|l| settings.of(*l).mode == Mode::Forge);
    let lto = match &root {
        _ if settings.of(lang).mode != Mode::Forge => Err(format!("{} is not compiled by Forge", lang.name())),
        None => Err("there is no object cache".to_string()),
        Some(_) if !settings.embed_ir => Err("the objects are to have no Forge IR".to_string()),
        Some(root) => Ok(root.clone()),
    };
    let batch = root.as_deref().map(|root| (&settings, root));
    let launch = driver::Launch { command: &command, compiler: &compiler, under: &under, lang, explain: parsed.explain, batch, resolve, lto };
    driver::run(&launch, &parsed.rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    fn settings(vars: &[(&str, &str)]) -> (Settings, Vec<String>) {
        let var = |name: &str| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string());
        Settings::from_vars(var, |name| (name.starts_with('/') && !name.contains("plain")).then(|| name.into()).or_else(|| (name == "/opt/plain/clang").then(|| name.into())))
    }

    #[test]
    fn the_default_settings_leave_no_trace() {
        for vars in [
            &[][..],
            &[("FORGE_CC", "cache")],
            &[("FORGE_CC", "")],
            &[("FORGE_CC", "cache"), ("FORGE_CC_CLANG", "/bin/clang"), ("FORGE_CC_EMBED_IR", "0"), ("FORGE_CC_ALLOW", "ring")],
            &[("FORGE_CXX", "cache"), ("FORGE_CXX_CLANG", "/bin/clang++"), ("FORGE_FRONTEND_CLANG", "/bin/clang"), ("FORGE_NATIVE_ALLOW", "ring")],
        ] {
            let (s, notes) = settings(vars);
            assert_eq!((s.modes(), s.encode(), notes.len()), (Modes::DEFAULT, None, 0), "{vars:?}");
        }
        assert_eq!(settings(&[("FORGE_CC", "off")]).0.encode().as_deref(), Some("off"));
        for name in ["FORGE_CC", "FORGE_CXX"] {
            let (s, notes) = settings(&[(name, "yes")]);
            assert_eq!((s.encode(), notes.len()), (None, 1));
            assert!(notes[0].starts_with(name));
        }
    }

    #[test]
    fn settings_round_trip_and_say_only_what_differs() {
        assert_eq!(settings(&[("FORGE_CC", "forge")]).0.encode().as_deref(), Some("forge"));
        let same = settings(&[("FORGE_CC", "forge"), ("FORGE_CC_CLANG", "auto"), ("FORGE_CC_EMBED_IR", "1"), ("FORGE_CC_ALLOW", "")]);
        assert_eq!(same.0.encode().as_deref(), Some("forge"));
        let (s, notes) = settings(&[
            ("FORGE_CC", "forge"), ("FORGE_CC_CLANG", "/opt/my clang/bin/clang"), ("FORGE_CC_EMBED_IR", "0"), ("FORGE_CC_ALLOW", "ring, aws-lc-sys"),
        ]);
        assert!(notes.is_empty());
        let text = s.encode().unwrap();
        assert_eq!(text, "forge\tclang=/opt/my clang/bin/clang\tembed-ir=0\tallow=aws-lc-sys\tallow=ring");
        assert_eq!(Settings::decode(&text), s);
        let (s, notes) = settings(&[("FORGE_CC", "forge"), ("FORGE_CC_CLANG", "nowhere")]);
        assert_eq!((s.c.clang, notes.len()), (None, 1));
    }

    #[test]
    fn each_language_has_its_mode() {
        let of = |vars: &[(&str, &str)]| {
            let (s, notes) = settings(vars);
            assert!(notes.is_empty(), "{notes:?}");
            let text = s.encode().unwrap();
            let read = Settings::decode(&text);
            assert_eq!((read.modes(), read.encode().as_deref()), (s.modes(), Some(&*text)));
            text
        };
        assert_eq!(of(&[("FORGE_CXX", "forge")]), "cache\tcxx=forge");
        assert_eq!(of(&[("FORGE_CXX", "off")]), "cache\tcxx=off");
        assert_eq!(of(&[("FORGE_CC", "forge"), ("FORGE_CXX", "forge")]), "forge\tcxx=forge");
        assert_eq!(of(&[("FORGE_CC", "forge"), ("FORGE_CXX", "off")]), "forge\tcxx=off");
        // `FORGE_CC=off` alone turns off both, as before there was another.
        assert_eq!(of(&[("FORGE_CC", "off")]), "off");
        assert_eq!(of(&[("FORGE_CC", "off"), ("FORGE_CXX", "off")]), "off");
        assert_eq!(of(&[("FORGE_CC", "off"), ("FORGE_CXX", "cache")]), "off\tcxx=cache");
        assert_eq!(of(&[("FORGE_CC", "off"), ("FORGE_CXX", "forge")]), "off\tcxx=forge");
        // The C++ driver next to the Clang that is named, if there is one.
        let both = [("FORGE_CC", "forge"), ("FORGE_CXX", "forge")];
        let clang = |more: &[(&'static str, &'static str)]| of(&[&both[..], more].concat());
        assert_eq!(clang(&[("FORGE_FRONTEND_CLANG", "/x/clang-18")]), "forge\tclang=/x/clang-18\tcxx=forge\tcxx-clang=/x/clang++-18");
        assert_eq!(clang(&[("FORGE_FRONTEND_CLANG", "/opt/plain/clang")]), "forge\tclang=/opt/plain/clang\tcxx=forge\tcxx-clang=/opt/plain/clang");
        assert_eq!(clang(&[("FORGE_FRONTEND_CLANG", "/x/clang"), ("FORGE_CXX_CLANG", "/y/clang++")]), "forge\tclang=/x/clang\tcxx=forge\tcxx-clang=/y/clang++");
        assert_eq!(clang(&[("FORGE_CC_ALLOW", "ring"), ("FORGE_NATIVE_ALLOW", "x ring")]), "forge\tcxx=forge\tallow=ring\tallow=x");
        assert_eq!(cxx_name("clang").as_deref(), Some("clang++"));
        assert_eq!(cxx_name("/a/clang/bin/clang-19").as_deref(), Some("/a/clang/bin/clang++-19"));
        assert_eq!([cxx_name("clang++"), cxx_name("zig"), cxx_name("/a/clang/zig")], [None, None, None]);
        // Said once.
        let (_, notes) = settings(&[&both[..], &[("FORGE_FRONTEND_CLANG", "nowhere")]].concat());
        assert_eq!(notes.len(), 1);
    }

    #[test]
    fn the_options_of_the_command_are_not_the_compiler_s() {
        let parse = |args: &[&str]| parse_cmd(&strings(args));
        let parsed = |mode, explain, embed_ir, rest: &[&str]| Ok(CmdArgs { mode, explain, embed_ir, frontend: None, rest: strings(rest) });
        assert_eq!(parse(&["-O2", "-c", "x.c"]), parsed(None, false, None, &["-O2", "-c", "x.c"]));
        assert_eq!(parse(&["--version"]), parsed(None, false, None, &["--version"]));
        assert_eq!(
            parse(&["-O2", "--forge-mode=cache", "-c", "--forge-explain", "x.c", "--forge-no-embed-ir"]),
            parsed(Some(Some(Mode::Cache)), true, Some(false), &["-O2", "-c", "x.c"])
        );
        assert_eq!(parse(&["--forge-lto=on", "--forge-lto=off", "x.c"]), parsed(None, false, Some(false), &["x.c"]));
        assert_eq!(parse(&["--forge-frontend=/x/clang", "x.c"]).unwrap().frontend.as_deref(), Some("/x/clang"));
        // The first versions wanted `--`. After it, everything is a file.
        assert_eq!(parse(&["--forge", "--explain", "--", "-c", "x.c"]), parsed(Some(Some(Mode::Forge)), true, None, &["-c", "x.c"]));
        assert_eq!(parse(&["--auto", "--", "-c", "x.c"]), parsed(Some(None), false, None, &["-c", "x.c"]));
        assert_eq!(parse(&["-c", "--", "--forge-x.c"]), parsed(None, false, None, &["-c", "--", "--forge-x.c"]));
        // `--explain` is not Forge's behind one of the compiler's.
        assert_eq!(parse(&["-c", "--explain"]), parsed(None, false, None, &["-c", "--explain"]));
        for wrong in [&[][..], &["--forge"], &["--"], &["--forge-wrong", "x.c"], &["--forge-mode=on", "x.c"], &["--forge-lto", "x.c"], &["--forge-frontend=", "x.c"]] {
            assert!(parse(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn the_last_level_counts_and_values_are_not_options() {
        let level = |args: &[&str]| opt_level(&strings(args));
        assert_eq!(level(&["-O2"]), Some((2, OptSize::None)));
        assert_eq!(level(&["-O0", "-O3"]), Some((3, OptSize::None)));
        assert_eq!(level(&["-O"]), Some((1, OptSize::None)));
        assert_eq!(level(&["-O3", "-Os"]), Some((2, OptSize::Size)));
        assert_eq!(level(&["-Oz"]), Some((2, OptSize::MinSize)));
        assert_eq!(level(&["-Ofast"]), Some((3, OptSize::None)));
        for none in [&[][..], &["-O3", "-O0"], &["-Og"], &["-D", "-O2"], &["-I", "-O2", "-g"]] {
            assert_eq!(level(none), None, "{none:?}");
        }
    }

    #[test]
    fn only_the_objective_c_runtimes_of_apple_are_for_forge() {
        let of = |args: &[&str]| other_objc_runtime(&strings(args)).map(str::to_string);
        for apple in ["macosx", "macosx-14.0", "macosx-10.15.4", "ios-17.0", "ios", "watchos-10.0"] {
            assert_eq!(of(&["-O2", &format!("-fobjc-runtime={apple}")]), None, "{apple}");
        }
        for other in ["gnustep-2.0", "gnustep", "gcc", "objfw-1.0", "macosx-fragile", "macosx-fragile-10.5", "", "macosx-", "x-1"] {
            let option = format!("-fobjc-runtime={other}");
            assert_eq!(of(&[&option]), Some(option.clone()), "{other}");
        }
        assert_eq!(of(&["-fgnu-runtime"]).as_deref(), Some("-fgnu-runtime"));
        for none in [&[][..], &["-fobjc-arc"], &["-fnext-runtime"], &["-D", "-fgnu-runtime"], &["-fobjc-runtime=gcc", "-fobjc-runtime=macosx"]] {
            assert_eq!(of(none), None, "{none:?}");
        }
        assert!(of(&["-fnext-runtime", "-fobjc-runtime=macosx", "-fobjc-runtime=gcc"]).is_some());
    }

    #[test]
    fn targets_come_from_the_options_or_the_compiler() {
        let of = |args: &[&str], default: &str| target_of(&strings(args), default).map(|t| t.triple);
        let mac = "arm64-apple-darwin25.0.0";
        assert_eq!(of(&[], mac).unwrap(), mac);
        assert_eq!(of(&["-arch", "x86_64"], mac).unwrap(), "x86_64-apple-darwin25.0.0");
        assert_eq!(of(&["-target", "x86_64-unknown-linux-gnu"], mac).unwrap(), "x86_64-unknown-linux-gnu");
        assert_eq!(of(&["--target=aarch64-unknown-linux-musl"], mac).unwrap(), "aarch64-unknown-linux-musl");
        assert!(of(&[], "x86_64-pc-linux-gnu").is_ok());
        for (args, default) in [
            (&["-m32"][..], "x86_64-pc-linux-gnu"), (&["-arch", "arm64e"], mac), (&["--target=arm64-apple-ios17.0"], mac),
            (&["--target=wasm32-unknown-unknown"], mac), (&[], "riscv64-linux-gnu"), (&[], "x86_64-w64-windows-gnu"),
        ] {
            assert!(of(args, default).is_err(), "{args:?} {default}");
        }
    }

    #[test]
    fn dependency_files_with_names_they_cannot_say_are_not_read() {
        let listed = |text: &str| listed_files(text.as_bytes()).map(|files| files.iter().map(|f| f.display().to_string()).collect::<Vec<_>>());
        assert_eq!(listed("ir: a.c\n").unwrap(), ["a.c"]);
        assert_eq!(listed("ir: a.c h.h \\\n  /usr/include/with\\ space.h \\\n  ../é.h\n").unwrap(), ["a.c", "h.h", "/usr/include/with space.h", "../é.h"]);
        assert_eq!(listed("ir: a.c \\\r\n  b.h\r\n").unwrap(), ["a.c", "b.h"]);
        assert_eq!(listed("ir:\n").unwrap(), [""; 0]);
        // `$`, `#`, a backslash, a second rule, another target, half a file.
        for text in ["ir: a$$b.c\n", "ir: a\\#b.c\n", "ir: a\\b.c\n", "ir: a.c\n\nh.h:\n", "a.o: a.c\n", "i", "", "ir: a.c \\"] {
            assert_eq!(listed(text), None, "{text:?}");
        }
        assert_eq!(listed_files(b"ir: \xff.c\n"), None);
    }

    #[test]
    fn versions_of_the_usual_compilers() {
        let v = |text: &str| parse_version(text).map(|v| (v.clang, v.target));
        let apple = "Apple clang version 21.0.0 (clang-2100.5.3.3)\nTarget: arm64-apple-darwin27.2.0\nThread model: posix\n";
        assert_eq!(v(apple), Some((Some(21), "arm64-apple-darwin27.2.0".into())));
        let debian = "Debian clang version 14.0.6\nTarget: x86_64-pc-linux-gnu\n";
        assert_eq!(v(debian), Some((Some(14), "x86_64-pc-linux-gnu".into())));
        let gcc = "Using built-in specs.\nCOLLECT_GCC=gcc\nTarget: aarch64-linux-gnu\nThread model: posix\ngcc version 12.2.0 (Debian 12.2.0-14)\n";
        assert_eq!(v(gcc), Some((None, "aarch64-linux-gnu".into())));
        assert_eq!(v("tcc version 0.9.27"), None);
    }

    #[test]
    fn constant_time_crates_are_denied_unless_allowed() {
        let none = BTreeSet::new();
        let by = |package: Option<&str>, dir: Option<&str>, source: &str| denied(package, dir.map(Path::new), Path::new(source), &none);
        let registry = "/accounts/u/.cargo/registry/src/index.crates.io-1/";
        assert_eq!(by(Some("ring"), None, "/b/x.c"), Some("ring"));
        assert_eq!(by(None, Some(&format!("{registry}aws-lc-sys-0.48.0")), "/b/x.c"), Some("aws-lc-sys"));
        assert_eq!(by(None, None, &format!("{registry}ring-0.17.14/crypto/mem.c")), Some("ring"));
        assert_eq!(by(None, None, "/w/vendor/ring/crypto/mem.c"), Some("ring"));
        for name in ["boring-sys", "libsodium-sys", "libsodium-sys-stable", "secp256k1-sys"] {
            assert_eq!(by(Some(name), None, "/b/x.c"), Some(name));
            assert_eq!(by(None, None, &format!("{registry}{name}-0.1.2/src/x.c")), Some(name));
        }
        // The package is the one whose build script runs.
        let copied = "/t/release/build/openssl-sys-1f/out/openssl-build/build/src/crypto/mem.c";
        assert_eq!(by(Some("openssl-sys"), Some(&format!("{registry}openssl-sys-0.9.110")), copied), Some("openssl-src"));
        assert_eq!(by(None, None, &format!("{registry}openssl-src-300.5.4+3.5.4/openssl/crypto/mem.c")), Some("openssl-src"));
        let allow = BTreeSet::from(["openssl-src".to_string()]);
        assert_eq!(denied(Some("openssl-sys"), None, Path::new(copied), &allow), None);
        for source in ["/accounts/ring/project/a.c", "/w/ring-buffer/a.c", "/w/string-1/a.c", "/w/ring-0.17.14.c"] {
            assert_eq!(by(Some("app"), Some("/w/app"), source), None, "{source}");
        }
        let allow = BTreeSet::from(["ring".to_string()]);
        assert_eq!(denied(Some("ring"), None, Path::new("/b/x.c"), &allow), None);
        assert_eq!(denied(Some("aws-lc-sys"), None, Path::new("/b/x.c"), &allow), Some("aws-lc-sys"));
    }

    #[test]
    fn drivers_with_a_target_or_a_version() {
        for name in ["clang++-18", "x86_64-linux-gnu-g++", "g++-13", "aarch64-linux-gnu-g++-13", "x86_64-unknown-linux-gnu-clang++", "arm-none-eabi-c++"] {
            assert_eq!(driver_lang(OsStr::new(name)), Some(Lang::Cxx), "{name}");
        }
        for name in ["aarch64-linux-gnu-gcc", "x86_64-w64-mingw32-gcc", "x86_64-unknown-linux-gnu-clang", "arm-none-eabi-cc", "clang-18", "gcc-13", "aarch64-linux-gnu-gcc-13", "clang-18.1"] {
            assert_eq!(driver_lang(OsStr::new(name)), Some(Lang::C), "{name}");
        }
        for name in ["cc", "gcc", "clang", "musl-gcc", "afl-clang", "aarch64-linux-gnu-gcc-ar", "clang-format", "clang-format-18", "c++", "g++", "clang++", "musl-g++", "forge", "cc-13x", "c++-13"] {
            assert!(!is_driver(OsStr::new(name)), "{name}");
        }
    }

    /// A program that answers `-v` and `-print-sysroot`.
    fn fake_compiler(dir: &Path, name: &str, version: &str, sysroot: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let file = dir.join(name);
        let text = format!(
            "#!/bin/sh\ncase \"$1\" in\n-v) echo '{version}' >&2; echo 'Target: x86_64-linux-gnu' >&2;;\n-print-sysroot) echo '{sysroot}';;\nesac\n"
        );
        fs::write(&file, text).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
        file
    }

    #[test]
    fn a_settled_symlink_also_needs_a_settled_target() {
        let dir = store::test_dir("forge-cc-link-times");
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("target.h");
        let link = dir.join("link.h");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let future = || SystemTime::now() + Duration::from_secs(3);
        let dangling = is_settled(&link, future());
        fs::write(&target, "int f(void);").unwrap();
        let settled = is_settled(&link, future());
        let target_settled = is_settled(&target, future());
        let earlier = is_settled(&link, SystemTime::UNIX_EPOCH);
        fs::remove_dir_all(dir).unwrap();
        assert!(!dangling);
        assert!(settled && target_settled);
        assert!(!earlier);
    }

    #[test]
    fn a_compiler_with_its_own_sysroot_keeps_its_sources() {
        assert!(["", "\n", "/", "/\n"].iter().all(|s| is_system_root(s)));
        assert!(["/opt/conda/x86_64-conda-linux-gnu/sysroot\n", "/x", "."].iter().all(|s| !is_system_root(s)));

        let dir = store::test_dir("forge-cc-sysroot");
        fs::create_dir_all(&dir).unwrap();
        let clangs = ["clang", ZIG].map(|name| fake_compiler(&dir, name, "clang version 19.1.7", "/not/asked"));
        for (i, (sysroot, accepted)) in [("", true), ("/", true), ("/opt/conda/sysroot", false)].into_iter().enumerate() {
            let gcc = fake_compiler(&dir, &format!("gcc-{i}"), "gcc version 14.2.0 (GCC)", sysroot);
            let own = version(&gcc).unwrap();
            for clang in &clangs {
                let found = clang_for(Lang::C, &gcc, &own, Some(clang));
                assert_eq!(found.as_ref().map(|f| &f.0).ok(), accepted.then_some(clang), "{sysroot}: {found:?}");
                if let Err(why) = found {
                    assert_eq!(why, "the C compiler has a sysroot of its own, /opt/conda/sysroot");
                }
            }
        }
        // The build's own compiler has the sysroot it has.
        let own = version(&clangs[0]).unwrap();
        assert_eq!(clang_for(Lang::C, &clangs[0], &own, None).unwrap().0, clangs[0]);
        fs::remove_dir_all(dir).unwrap();
    }

    /// `g++` and a Clang must read one C++ library.
    #[test]
    fn a_clang_next_to_g_plus_plus_reads_its_library() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = store::test_dir("forge-cxx-pair");
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        for gcc in ["gcc-12", "gcc-13"] {
            fs::create_dir_all(dir.join(gcc)).unwrap();
        }
        // `$std` is what `-std=` says, and `$lib` what `--gcc-install-dir=` does.
        let compiler = |name: &str, version: &str, std: &str, gcc: &str, abi: &str| {
            let gcc = dir.join(gcc).display().to_string();
            let text = format!(
                "#!/bin/sh\nstd={std}; lib={gcc}\nfor a; do case \"$a\" in\n\
                 -std=gnu++17) std=201703L;;\n-std=c++20) std=202002L;;\n--gcc-install-dir=*) lib=${{a#*=}};;\n\
                 -v) echo '{version}' >&2; echo 'Target: x86_64-linux-gnu' >&2; echo \"Selected GCC installation: {gcc}\" >&2; exit;;\n\
                 -print-search-dirs) echo \"install: {gcc}/\"; exit;;\n-print-sysroot) exit;;\nesac; done\n\
                 echo \"#define __cplusplus $std\"; echo \"#define __GLIBCXX__ ${{lib##*-}}\"; echo '#define _GLIBCXX_USE_CXX11_ABI {abi}'\n"
            );
            let file = dir.join(name);
            fs::write(&file, text).unwrap();
            fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
            file
        };
        let gxx = compiler("g++", "gcc version 13.2.0 (GCC)", "201703L", "gcc-13", "1");
        let pair = |clang: &Path, options: &[&str]| {
            let (own, info) = (version(&gxx).unwrap(), version(clang).unwrap());
            assert!(clang_for(Lang::Cxx, &gxx, &own, Some(clang)).is_ok());
            super::pair(&gxx, &own, clang, &info, &strings(options))
        };
        let same = compiler("same", "clang version 18.1.3", "201703L", "gcc-13", "1");
        assert_eq!(pair(&same, &[]), Ok(vec![]));
        // Another default language, and another GCC.
        let old = compiler("old", "clang version 15.0.6", "201402L", "gcc-13", "1");
        assert_eq!(pair(&old, &[]), Ok(strings(&["-std=gnu++17"])));
        assert_eq!(pair(&old, &["-std=c++20"]), Ok(vec![]));
        let other = compiler("other", "clang version 18.1.3", "201703L", "gcc-12", "1");
        let told = format!("--gcc-install-dir={}", dir.join("gcc-13").display());
        assert_eq!(pair(&other, &[]), Ok(vec![told.clone()]));
        assert!(super::super::known_option(&told));
        // No way to tell it, another library, and another ABI of its strings.
        let deaf = compiler("deaf", "clang version 15.0.6", "201703L", "gcc-12", "1");
        assert!(pair(&deaf, &[]).unwrap_err().contains("gcc-12"));
        assert!(pair(&same, &["-stdlib=libc++"]).unwrap_err().contains("-stdlib=libc++"));
        let before = compiler("g++-11", "gcc version 11.4.0 (GCC)", "201703L", "gcc-13", "1");
        let (own, info) = (version(&before).unwrap(), version(&same).unwrap());
        assert_eq!((own.gcc, info.gcc), (Some(11), None));
        assert!(super::pair(&before, &own, &same, &info, &[]).unwrap_err().contains("before GCC 12"));
        let strings_of_before = compiler("abi", "clang version 18.1.3", "201703L", "gcc-13", "0");
        let why = pair(&strings_of_before, &[]).unwrap_err();
        assert!(why.contains("_GLIBCXX_USE_CXX11_ABI=0") && why.contains("_GLIBCXX_USE_CXX11_ABI=1"), "{why}");
        // Zig's library is not the system's.
        let zig = compiler(ZIG, "clang version 18.1.3", "201703L", "gcc-13", "1");
        assert!(clang_for(Lang::Cxx, &gxx, &version(&gxx).unwrap(), Some(&zig)).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn panics_and_timeouts_are_failures() {
        let minute = Duration::from_secs(60);
        assert_eq!(guarded(minute, || Ok(7)).unwrap(), 7);
        let f = guarded::<()>(minute, || Err("no".into())).unwrap_err();
        assert_eq!((f.reason.as_str(), f.lasting, f.expired), ("no", true, false));
        let f = guarded::<()>(minute, || panic!("a bug\nof forge")).unwrap_err();
        assert!(f.reason.starts_with("panic: ") && f.reason.contains("a bug"), "{}", f.reason);
        assert!(f.lasting && !f.expired);
        let f = guarded::<()>(Duration::ZERO, || unreachable!()).unwrap_err();
        assert!(f.reason.starts_with("timeout") && f.lasting && !f.expired, "{}", f.reason);
        let f = guarded(Duration::from_millis(5), || {
            std::thread::sleep(Duration::from_secs(30));
            Ok(())
        });
        assert!(f.unwrap_err().expired);
    }

    const DARWIN: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                          target triple = \"arm64-apple-macosx15.0.0\"\n";
    const LINUX: &str = "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\"\n\
                         target triple = \"x86_64-unknown-linux-gnu\"\n";
    const BODY: &str = "@shown = global i32 4, align 4\n@hid = hidden global i32 5, align 4\n@mine = internal global i32 6, align 4\n\
                        define i32 @add(i32 %a, i32 %b) {\n  %r = add i32 %a, %b\n  ret i32 %r\n}\n\
                        define weak i32 @w(i32 %a) {\n  ret i32 %a\n}\n\
                        define internal i32 @s(ptr %p) {\n  store ptr @mine, ptr %p, align 8\n  ret i32 1\n}\n\
                        define i32 @\"\\01plain\"(ptr %p) {\n  %r = call i32 @s(ptr %p)\n  %q = call i32 @elsewhere(i32 %r)\n  ret i32 %q\n}\n\
                        declare i32 @elsewhere(i32)\n";

    fn work(ir: String, embed_ir: bool, local: &[&str]) -> Work {
        Work { lang: Lang::C, beside_gcc: false, ir, level: 2, size: OptSize::None, usual_selector: true, embed_ir, local: local.iter().map(|s| s.as_bytes().to_vec()).collect() }
    }

    #[test]
    fn only_directly_called_inline_functions_can_be_hidden_by_the_macho_linker() {
        let ir = r#"
@table = global ptr @in_table, align 8
@llvm.used = appending global [1 x ptr] [ptr @retained], section "llvm.metadata"
define linkonce_odr i32 @direct() noinline {
  ret i32 1
}
define linkonce_odr i32 @returned() noinline {
  ret i32 2
}
define linkonce_odr i32 @in_table() noinline {
  ret i32 3
}
define linkonce_odr i32 @retained() noinline {
  ret i32 5
}
define weak_odr i32 @keep_weak() noinline {
  ret i32 6
}
define ptr @address() {
  ret ptr @returned
}
define i32 @invoke_me() {
  %a = call i32 @direct()
  %b = call i32 @keep_weak()
  %c = add i32 %a, %b
  ret i32 %c
}
"#;
        for header in [
            DARWIN.to_owned(),
            LINUX
                .replace("e-m:e", "e-m:o")
                .replace("unknown-linux-gnu", "apple-macosx14.0.0"),
        ] {
            for level in [0, 2, 3] {
                let w = Work {
                    level,
                    lang: Lang::Cxx,
                    ..work(format!("{header}{ir}"), level != 0, &[])
                };
                let compiled = compile_ir(w).unwrap();
                let file = object::File::parse(&*compiled.object).unwrap();
                for name in [
                    "_returned",
                    "_in_table",
                    "_retained",
                    "_keep_weak",
                    "_direct",
                ] {
                    let s = file
                        .symbol_by_name(name)
                        .unwrap_or_else(|| panic!("{name}"));
                    let object::SymbolFlags::MachO { n_desc } = s.flags() else {
                        panic!()
                    };
                    assert_ne!(n_desc & object::macho::N_WEAK_DEF, 0, "{name}");
                    assert_eq!(
                        n_desc & object::macho::N_WEAK_REF != 0,
                        name == "_direct" && level != 0,
                        "{name} -O{level}"
                    );
                }
            }
        }
    }

    #[test]
    fn tentative_definitions_are_neither_strong_nor_imports() {
        let arm = "target datalayout = \"e-m:e-i64:64-i128:128-n32:64-S128-Fn32\"\ntarget triple = \"aarch64-unknown-linux-gnu\"\n";
        for header in [DARWIN, LINUX, arm] {
            let input = format!("{header}@slot = common global i32 0, align 16\n");
            let compiled = compile_ir(work(input, false, &[])).unwrap();
            let names = strings(&["slot"]);
            assert_eq!(check_symbols(&compiled.object, &names, &[]), Ok(()));
            let symbols = forge_lto::program::Symbols::read(&compiled.object).unwrap();
            assert_eq!(symbols.weak, names);
            assert!(symbols.strong.is_empty() && symbols.used.is_empty());
        }
    }

    #[test]
    fn objects_define_the_symbols_of_the_source() {
        let names = strings(&["shown", "hid", "add", "w", "\x01plain"]);
        for header in [DARWIN, LINUX] {
            let compiled = compile_ir(work(format!("{header}{BODY}"), false, &[])).unwrap();
            assert_eq!((compiled.payload, forge::read_ir_payload(&compiled.object)), (0, None));
            assert_eq!(check_symbols(&compiled.object, &names, &[]), Ok(()));
            // One the object may leave out, but not when it uses it.
            assert_eq!(check_symbols(&compiled.object, &names[1..], &strings(&["shown", "gone"])), Ok(()));
            let used = check_symbols(&compiled.object, &names, &strings(&["elsewhere"])).unwrap_err();
            assert!(used.contains("missing: ") && used.contains("elsewhere"), "{used}");
            let missing = check_symbols(&compiled.object, &[&names[..], &strings(&["gone"])].concat(), &[]).unwrap_err();
            assert!(missing.starts_with("symbols: ") && missing.contains("gone"), "{missing}");
            let extra = check_symbols(&compiled.object, &names[1..], &[]).unwrap_err();
            assert!(extra.contains("not expected: ") && extra.contains("shown"), "{extra}");
        }
        assert!(check_symbols(b"not an object", &[], &[]).is_err());
        // The slots of the unwind tables are the code generator's.
        let body = "@_ZTI1A = external constant ptr\ndeclare void @g()\ndeclare i32 @__gxx_personality_v0(...)\n\
            define void @f() personality ptr @__gxx_personality_v0 {\n  invoke void @g() to label %a unwind label %b\na:\n  ret void\nb:\n  \
            %l = landingpad { ptr, i32 } catch ptr @_ZTI1A\n  resume { ptr, i32 } %l\n}\n";
        for header in [DARWIN, LINUX] {
            let compiled = compile_ir(Work { lang: Lang::Cxx, ..work(format!("{header}{body}"), false, &[]) }).unwrap();
            let file = object::File::parse(&*compiled.object).unwrap();
            assert_eq!(file.symbols().any(|s| s.name() == Ok("DW.ref._ZTI1A") && s.is_global()), header == LINUX);
            assert!(check_symbols(&compiled.object, &[], &[]).unwrap_err().contains("not expected: f)") || header == DARWIN);
        }
    }

    /// Whether `section` of the object has unwind information for the function
    /// `name`: a relocation to its code, as an FDE of `.eh_frame` or an entry
    /// of `__compact_unwind` has.
    fn unwinds(object: &[u8], section: &str, name: &str) -> bool {
        use object::{ObjectSection as _, RelocationTarget};
        let file = object::File::parse(object).unwrap();
        let code = file.symbol_by_name(name).and_then(|s| s.section_index()).unwrap();
        let Some(table) = file.section_by_name(section) else { return false };
        table.relocations().any(|(_, r)| match r.target() {
            RelocationTarget::Section(s) => s == code,
            RelocationTarget::Symbol(s) => file.symbol_by_index(s).is_ok_and(|s| s.section_index() == Some(code)),
            _ => false,
        })
    }

    /// C++ built with `-fno-asynchronous-unwind-tables` has no `uwtable`, but
    /// what `g` throws in `void f() { g(); }` goes through `f`: the unwinder
    /// needs its unwind table, unless `f` is `nounwind`.
    #[test]
    fn exceptions_unwind_through_functions_without_uwtable() {
        let source = |attr: &str| format!("declare void @_Z1gv()\ndefine void @_Z1fv() {attr} {{\n  call void @_Z1gv()\n  ret void\n}}\n");
        for (header, section, f) in [(LINUX, ".eh_frame", "_Z1fv"), (DARWIN, "__compact_unwind", "__Z1fv")] {
            for (attr, want) in [("", true), ("nounwind", false)] {
                let compiled = compile_ir(Work { lang: Lang::Cxx, ..work(format!("{header}{}", source(attr)), false, &[]) }).unwrap();
                assert_eq!(unwinds(&compiled.object, section, f), want, "{section} with `{attr}`");
            }
        }
    }

    /// Names of `clang++` 19, and of `g++` 14 for the same definitions.
    #[test]
    fn names_g_plus_plus_writes_in_another_way_are_known() {
        for (name, gcc) in [
            ("_ZZ2f1B5cxx11vE1sB5cxx11", "_ZZ2f1B5cxx11vE1s"),
            ("_ZGVZN1S2smB5cxx11EvE1qB5cxx11", "_ZGVZN1S2smB5cxx11EvE1q"),
            ("_ZTVZ2c2B5cxx11vE1C", "_ZTVZ2c2vE1C"),
            ("_ZZZ2l2B5cxx11vENKUlvE_clB5cxx11EvE1n", "_ZZZ2l2B5cxx11vENKUlvE_clEvE1n"),
            ("_Z3tv2B5cxx11IiE", "_Z3tv2IiE"),
            ("_ZGV3tv2B5cxx11IiE", "_ZGV3tv2IiE"),
            ("_ZZ2d3B5cxx11IiEDaT_E1n", "_ZZ2d3IiEDaT_E1n"),
            ("_ZN2ANILDn0EE1nE", "_ZN2ANILDnEE1nE"),
            ("_ZZ2a1ITnDaLi3EERivE1n", "_ZZ2a1ILi3EERivE1n"),
            ("_ZZ2a2IiTnT_Li4EERivE1n", "_ZZ2a2IiLi4EERivE1n"),
            ("_ZZ1bITk3BigiERiT_E1n", "_ZZ1bIiERiT_E1n"),
            ("_ZZ1aIiQgtstT_Li1EERiS0_E1n", "_ZZ1aIiERiT_E1n"),
            ("_ZZN1WIiE1mEvQ3BigIT_EE1n", "_ZZN1WIiE1mEvE1n"),
            ("_ZZNK1L1yMUlvE_clEvE1k", "_ZZNK1LUlvE_clEvE1k"),
            ("_ZZNK2TLIiEUlvE_clEvE1k", "_ZZNK2TLIiE1zMUlvE_clEvE1k"),
        ] {
            assert!(named_otherwise_by_gcc(name, false).is_some(), "{name}, which is {gcc}");
        }
        for name in [
            "_ZZ2f2vE1n",
            "_ZGVZ2f2vE1n",
            "_ZZZ2l1vENKUlvE_clEvE1n",
            "_ZGVZZ2l1vENKUlvE_clEvE1n",
            "_Z2v1B5cxx11",
            "_ZN1S1sB5cxx11E",
            "_ZN2TSIiE1sB5cxx11E",
            "_ZTVN10__cxxabiv120__si_class_type_infoE",
            "_ZTV5Shape",
            "_ZTI6Shape2",
            "_ZZN5Queue4TypeEvE5Tnope",
            "_ZZN2ui5QueueEvE4Type",
            "__gxx_personality_v0",
            "main",
            "_Z",
            "_Z99f",
        ] {
            assert_eq!(named_otherwise_by_gcc(name, false), None, "{name}");
        }
        // Functions of the C++ library and of a program.
        for name in [
            "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE9_M_createERmm",
            "_ZNKSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE4findEPKcmm",
            "_ZSt16__ostream_insertIcSt11char_traitsIcEERSt13basic_ostreamIT_T0_ES6_PKS3_l",
            "_ZNSt6thread15_M_start_threadESt10unique_ptrINS_6_StateESt14default_deleteIS1_EEPFvvE",
            "_ZNK5Queue4nameB5cxx11Ev",
            "_Z4joinB5cxx11IiENSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEET_",
            "_ZN5QTypeC1Ev",
            "_ZdlPvm",
        ] {
            assert_eq!(named_otherwise_by_gcc(name, true), None, "{name}");
        }
        for name in ["_Z2d3B5cxx11IiEDaT_", "_Z1bITk3BigiERiT_", "_ZN1SIiE3getB5cxx11Ev"] {
            assert!(named_otherwise_by_gcc(name, true).is_some(), "{name}");
        }
    }

    /// The variable of an inline function has to be the one of `g++`'s
    /// objects, while a function can be there twice.
    #[test]
    fn objects_beside_those_of_g_plus_plus_share_their_variables() {
        let ir = |tag: &str| {
            format!(
                "{LINUX}$_ZZ1f{tag}vE1s = comdat any\n$_Z1gITk3BigiEvT_ = comdat any\n\
                 @_ZZ1f{tag}vE1s = linkonce_odr global i32 0, comdat, align 4\n\
                 define linkonce_odr void @_Z1gITk3BigiEvT_(i32 %a) noinline comdat {{\n  store i32 %a, ptr @_ZZ1f{tag}vE1s\n  ret void\n}}\n\
                 define void @use() {{\n  call void @_Z1gITk3BigiEvT_(i32 1)\n  ret void\n}}\n"
            )
        };
        let compile = |tag: &str, beside_gcc: bool| compile_ir(Work { lang: Lang::Cxx, beside_gcc, ..work(ir(tag), false, &[]) });
        assert!(compile("", true).is_ok() && compile("B5cxx11", false).is_ok());
        let why = compile("B5cxx11", true).unwrap_err();
        assert!(why.contains("g++ has another name for _ZZ1fB5cxx11vE1s"), "{why}");
    }

    #[test]
    fn a_definition_the_lowering_loses_is_missing_from_the_object() {
        for header in [DARWIN, LINUX] {
            let work = work(String::new(), false, &[]);
            let lowered = || lower(&format!("{header}{BODY}"), true).unwrap();
            assert!(compile_lowered(lowered(), &work).is_ok());

            let mut no_function = lowered();
            let add = no_function.module.decls.func_by_name("add").unwrap();
            no_function.module.decls.funcs[add.index()].linkage = forge::ir::Linkage::Import;
            no_function.module.bodies[add.index()] = None;
            let mut no_data = lowered();
            let shown = no_data.module.decls.data_by_name("shown").unwrap();
            no_data.module.decls.datas[shown.index()].linkage = forge::ir::Linkage::Import;
            for (lowered, name) in [(no_function, "add"), (no_data, "shown")] {
                let reason = compile_lowered(lowered, &work).map(|_| ()).unwrap_err();
                assert!(reason.starts_with("symbols: ") && reason.contains(&format!("{name};")), "{reason}");
            }
        }
    }

    #[test]
    fn the_payload_is_the_module_before_optimization() {
        for header in [DARWIN, LINUX] {
            let compiled = compile_ir(work(format!("{header}{BODY}"), true, &["/nowhere"])).unwrap();
            let section = forge::read_ir_payload(&compiled.object).unwrap();
            assert_eq!(section.len(), compiled.payload);
            assert!(!compiled.local);
            let sidecars = c_payload::sidecars(section).unwrap();
            assert_eq!(sidecars.len(), 1);
            let (lang, sidecar) = sidecars[0];
            assert!(lang == SourceLang::C && sidecar.starts_with(b"forge-lto 7 0 0 2\n"));
            let module = c_payload::read_module(sidecar).unwrap();
            // Optimization inlines `s`, and drops it.
            assert!(module.decls.func_by_name("s").is_some_and(|f| module.bodies[f.index()].is_some()));
            assert!(module.decls.func_by_name("add").is_some());
        }
        // A path of the worktree that only the payload holds.
        let path = "@unused = internal constant [12 x i8] c\"/worktree/a\\00\"\n@llvm.compiler.used = appending global [1 x ptr] [ptr @unused], section \"llvm.metadata\"\n";
        let ir = format!("{DARWIN}{path}{BODY}");
        assert!(compile_ir(work(ir.clone(), true, &["/worktree"])).unwrap().local);
        assert!(!compile_ir(work(ir, true, &["/other"])).unwrap().local);
    }

    #[test]
    fn unsupported_sources_say_why() {
        let asm = "define void @f() {\n  call void asm sideeffect \"hlt #1\", \"\"()\n  ret void\n}\n";
        let reason = compile_ir(work(format!("{DARWIN}{asm}"), true, &[])).unwrap_err();
        assert!(reason.starts_with("unsupported: inline-asm"), "{reason}");
        assert!(compile_ir(work("define i32 @f( {".into(), true, &[])).unwrap_err().starts_with("LLVM IR: "));
    }

    #[test]
    fn failed_sources_are_remembered_and_collected() {
        let dir = store::test_dir("forge-cc-bad");
        let store = Store::new(&dir.join("native-cache")).without_exdev_note();
        let key = |shared: &str, exact: &str| Key {
            exact_only: false, direct_exact_only: false,
            shared: hash::hex_of(shared.as_bytes()),
            exact: hash::hex_of(exact.as_bytes()),
            files: Default::default(),
            file_records: Vec::new(),
            preprocess_sha: String::new(),
            moved: Default::default(),
            pch: Vec::new(),
        };
        let limit = Duration::from_secs(120);
        let known_bad = |store: &Store, key: &str| known_bad(store, key, limit);
        let (bad, good) = (key("a", "b"), key("c", "d"));
        assert_eq!(known_bad(&store, &bad.shared), None);
        record_bad(&store, &bad, "inline-asm: x").unwrap();
        assert_eq!(known_bad(&store, &bad.shared).as_deref(), Some("inline-asm: x"));
        assert_eq!(known_bad(&store, &bad.exact).as_deref(), Some("inline-asm: x"));
        assert_eq!(known_bad(&store, &good.shared), None);
        // It is not an object.
        assert!(super::super::restore(&store, &bad.shared, false, &dir.join("o"), None, || true).is_none());
        assert!(super::super::restore(&store, &bad_key(&bad.shared), false, &dir.join("o"), None, || true).is_none());
        for (path, _) in store.manifests(&bad_key(&bad.shared)) {
            let old = SystemTime::now() - Duration::from_secs(400 * 86400);
            fs::File::options().write(true).open(path).unwrap().set_modified(old).unwrap();
        }
        let month = Duration::from_secs(30 * 86400);
        store.gc(&store::GcOpts { older_than: Some(month), max_bytes: None, all: false }).unwrap();
        assert_eq!(known_bad(&store, &bad.shared), None);
        assert!(known_bad(&store, &bad.exact).is_some());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn more_time_is_another_chance() {
        let dir = store::test_dir("forge-cc-timeout");
        let store = Store::new(&dir.join("native-cache")).without_exdev_note();
        let hex = hash::hex_of(b"a");
        let key = Key {
            exact_only: false, direct_exact_only: false,
            shared: hex.clone(),
            exact: hex.clone(),
            files: Default::default(),
            file_records: Vec::new(),
            preprocess_sha: String::new(),
            moved: Default::default(),
            pch: Vec::new(),
        };
        let known = |seconds: f64| known_bad(&store, &hex, Duration::from_secs_f64(seconds));
        for seconds in [0.0, 0.001, 0.1, 120.0, 1e6] {
            assert_eq!(seconds_it_had(&timed_out(Duration::from_secs_f64(seconds))), Some(seconds));
        }
        assert_eq!(seconds_it_had("panic: timeout: more than 3 s"), None);

        record_bad(&store, &key, &timed_out(Duration::from_secs_f64(0.1))).unwrap();
        assert_eq!(known(0.1).as_deref(), Some("timeout: more than 0.1 s"));
        assert!(known(0.05).is_some());
        assert_eq!(known(0.2), None);
        // It took longer again.
        record_bad(&store, &key, &timed_out(Duration::from_secs(3))).unwrap();
        assert!(known(0.2).is_some() && known(3.0).is_some());
        assert_eq!(known(3.5), None);
        // Then it did not: its object serves those with less time too.
        let object = Manifest { crate_name: "native".into(), stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
        store.write_manifest(&hex, &hash::hex_of(b"o"), &object).unwrap();
        assert_eq!(known(0.05), None);
        // No time helps with anything else.
        record_bad(&store, &key, "unsupported: inline-asm").unwrap();
        assert!(known(0.05).is_some() && known(1e6).is_some());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn options_for_another_clang() {
        let args = |line: &str| line.split_whitespace().map(OsString::from).collect::<Vec<_>>();
        let of = |line: &str, other, zig: bool| {
            let zig = zig.then(|| zig_target("x86_64-linux-gnu").unwrap());
            let args = args(line);
            let c = super::super::parse(&args).unwrap();
            let out = clang_args(&args, &c, other, zig);
            assert!(super::super::parse(&out).is_some(), "{out:?}");
            out[args.len()..].iter().map(|a| a.to_str().unwrap().to_string()).collect::<Vec<_>>()
        };
        let zig = args("-O2 -march=x86-64-v3 -c my-file.c -o my-file.o");
        let zig = clang_args(&zig, &super::super::parse(&zig).unwrap(), true, Some("x86_64-linux-gnu".into()));
        assert_eq!(zig[..5], args("-O2 -march=x86_64_v3 -c my-file.c -o"));
        assert!(of("-O2 -c a.c -o a.o", false, false).is_empty());
        assert_eq!(of("-O2 -c a.c -o a.o", true, false), ["-Qunused-arguments", "-Wno-unknown-warning-option"]);
        assert_eq!(of("-O2 -c a.c -o a.o", true, true)[2..], ["-target", "x86_64-linux-gnu", "-mcpu=baseline", "-g0"]);
        assert!(of("-O2 -g -march=x86-64-v3 -target x86_64-linux-musl -c a.c -o a.o", true, true)[2..].is_empty());
        assert_eq!(zig_target("aarch64-alpine-linux-musl").as_deref(), Some("aarch64-linux-musl"));
        assert_eq!(zig_target("x86_64-pc-linux-gnu").as_deref(), Some("x86_64-linux-gnu"));
        assert_eq!(zig_target("arm64-apple-darwin25.0.0"), None);
    }

    #[test]
    fn members_are_not_assembly() {
        assert!(includes_assembly(b"__asm__(\".include \\\"x.s\\\"\");") && includes_assembly(b"x .include"));
        assert!(!includes_assembly(b"r = (S) { .included_ranges = 0, .include_x = 1, .includes = 2 };"));
    }

    #[test]
    fn reasons_and_summaries() {
        assert_eq!(one_line("a\tb\nc"), "a b c");
        assert_eq!(one_line(&"é".repeat(300)).chars().count(), MAX_REASON + 3);
        assert_eq!(summary("cc-hit\tx.c\t0\t0\t\nmiss\ta\t0\t5\tstored\n"), "");
        assert_eq!(summary("cc-forge\tx.c\t0\t0\t\ncc-fallback\ty.c\tinline-asm: cc-forge\n"), "; C: 1 object compiled by Forge, 1 left to the C compiler");
        let both = "cxx-forge\tx.cpp\t0\t0\t\ncxx-forge\ty.cpp\t0\t0\t\ncc-fallback\tz.c\twhy\n";
        assert_eq!(
            summary(both),
            "; C: 0 objects compiled by Forge, 1 left to the C compiler; C++: 2 objects compiled by Forge, 0 left to the C++ compiler"
        );
    }
}
