//! `forge zig build`: `zig build`, with Forge's code generation and build
//! store for the compilations its runner starts.
//!
//! The runner is zig's own. It starts a zig for each compilation, the one its
//! first argument names: here `<FORGE_HOME>/zig-build/<hash>/zig`, a link to
//! `forge` next to `real-zig`, a link to the build's zig. Under that name
//! ([`stand_in`]) `forge` answers a compilation it can do over the protocol
//! the runner speaks with the compiler (`--listen=-`, `std.zig.Server`), and
//! zig takes its place for anything else.
//!
//! A compilation Forge does:
//!
//! 1. zig writes the module's LLVM IR, and says which files it
//!    read;
//! 2. Forge compiles it and stores the object, under what zig was asked and
//!    the contents of those files ([`Unit::key`], [`Found`]);
//! 3. zig makes the executable, the library or the object from it, with the
//!    arguments as given but the sources of the modules. What it answers is
//!    the runner's answer.
//!
//! With the object in the store, only the third step is left, in a checkout
//! without `.zig-cache` too.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod maker;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod reply;
mod raw;

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Output as Exit, Stdio};
use std::time::{Duration, Instant, SystemTime};

use forge::ir::c_payload::SourceLang;

use super::{Kind, Level, MODE_ENV, OBJECTS, PLAIN, PLAIN_PREFIX, UNKEYED, WITH_VALUE, ZIG_ENV, ZIG_ONLY, ZIG_ONLY_PREFIX, is_link_input};
use crate::hash::{self, Hasher};
use crate::ir_front_end::{
    Compiled, Failure, Mode, Say, Signals, Waiting, caught_signal, compile, exit_code, guarded, not_run, program_digest, salt, spawn_and_wait, stopped,
    timeout, write_object,
};
use crate::private_tmp::PrivateDir;
use crate::store::{self, Manifest, Output, RestorePolicy, Store};

/// The namespace of the keys of `forge zig build`'s objects.
const NAMESPACE: &str = "zig-build-v1";
/// The directory of the stand-ins, in Forge's home.
const DIR: &str = "zig-build";
/// The stand-in, and the zig it stands in for.
const STAND_IN: &str = "zig";
const REAL: &str = "real-zig";
/// The file the stand-ins write their `--forge-explain` lines to: the runner
/// takes what a compiler writes on stderr for an error.
const LOG_ENV: &str = "__FORGE_ZIG_BUILD_LOG";
/// Set with `--forge-no-embed-ir`.
const NO_EMBED_ENV: &str = "__FORGE_ZIG_NO_EMBED_IR";

// ------------------------------------------------------ the command's side

/// Options of `zig build` that leave the whole build to zig: the runner then
/// keeps its compilers and asks them for more than one compilation, or the
/// option is for zig before it starts the runner.
const ZIG_ONLY_OPTIONS: &[&str] = &["--watch", "--webui", "--fuzz", "--time-report", "--listen", "-fincremental", "--build-runner", "--zig-lib-dir"];

/// `forge zig build <args>`.
pub(super) fn run(zig: &Path, mode: Mode, embed_ir: bool, say: Say, args: &[String]) -> i32 {
    let mut command = match command(zig, mode, say, args) {
        Ok(command) => command,
        Err(why) => {
            if let Some(status) = caught_signal() {
                return exit_code(status);
            }
            say.line(format_args!("zig build runs alone: {why}"));
            let mut command = Command::new(zig);
            command.arg("build").args(args);
            return crate::ir_front_end::run(command);
        }
    };
    command.env(MODE_ENV, "forge");
    match embed_ir {
        true => command.env_remove(NO_EMBED_ENV),
        false => command.env(NO_EMBED_ENV, "1"),
    };
    let log = say.on.then(|| PrivateDir::new("zig-build").ok()).flatten();
    let Some(log) = log else {
        command.env_remove(LOG_ENV);
        return crate::ir_front_end::run(command);
    };
    let file = log.path().join("log");
    command.env(LOG_ENV, &file);
    let _signals = Signals::catch();
    let status = spawn_and_wait(&mut command);
    for line in fs::read_to_string(&file).unwrap_or_default().lines() {
        say.line(format_args!("{line}"));
    }
    drop(log);
    match status {
        Ok(status) => exit_code(status),
        Err(e) => not_run(&command, &e),
    }
}

/// What runs `zig build <args>` with the stand-in for its compilations, or
/// why zig runs alone.
fn command(zig: &Path, mode: Mode, _say: Say, args: &[String]) -> Result<Command, String> {
    if !cfg!(unix) {
        return Err("Forge needs Unix for it".into());
    }
    if mode != Mode::Forge {
        return Err("the store alone adds nothing to zig's own cache".into());
    }
    let own = args.iter().take_while(|a| *a != "--");
    if let Some(option) = own.clone().find(|a| ZIG_ONLY_OPTIONS.contains(&a.split('=').next().unwrap_or(a))) {
        return Err(format!("{option} is zig's"));
    }
    if std::env::var_os("ZIG_BUILD_RUNNER").is_some() {
        return Err("ZIG_BUILD_RUNNER names another build runner".into());
    }
    let compiler = super::probes::environment(zig)?;
    let super::probes::Toolchain { version, lib_dir, zig_exe, .. } = &compiler;
    let way = Way::of(version).ok_or_else(|| format!("Forge does not know how zig {version} builds"))?;
    // Keep the launcher for the build command. Only the runner's
    // individual compilations use the verified executable.
    let dir = stand_in_dir(Path::new(zig_exe))?;
    let stand_in = dir.join(STAND_IN);
    let stand_in = stand_in.to_str().ok_or("Forge's home is not Unicode")?;
    match way {
        // The runner is compiled with `build.zig`: zig's, but for the path
        // of the compiler.
        Way::Runner => {
            let source = Path::new(lib_dir).join("compiler/build_runner.zig");
            let source = fs::read_to_string(&source).map_err(|e| format!("{}: {e}", source.display()))?;
            let runner = dir.join("build_runner.zig");
            let ours = patched_runner(&source, stand_in).ok_or("zig's build runner is not the one Forge knows")?;
            if fs::read_to_string(&runner).ok().as_deref() != Some(&ours) {
                write_object(&runner, ours.as_bytes()).map_err(|e| format!("{}: {e}", runner.display()))?;
            }
            let mut command = Command::new(zig);
            command.args(["build", "--build-runner"]).arg(runner).args(args);
            Ok(command)
        }
        Way::Maker => {
            // Try the SDK sources before starting any project step. Only
            // the standard launcher may run if preparation is unsupported.
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let built = maker::command(&compiler, &dir, stand_in, _say);
                if caught_signal().is_some() {
                    return Err("interrupted while preparing maker".into());
                }
                if let Some(mut cmd) = built {
                    cmd.args(args);
                    return Ok(cmd);
                }
            }
            // Ask Zig for its own cached runner and invocation.
            let mut ask = Command::new(zig);
            ask.args(["libc", "--help"]).env("ZIG_VERBOSE_CMD", "1").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
            let said = crate::child::output(&mut ask).map_err(|e| format!("zig libc: {e}"))?;
            let said = String::from_utf8_lossy(&said.stderr).into_owned();
            let maker = said.lines().find_map(Maker::of).ok_or("zig does not say how it starts its build runner")?;
            if !Path::new(maker.program).is_file() || maker.zig != zig_exe.as_str() {
                return Err("zig does not say how it starts its build runner".into());
            }
            let mut command = Command::new(maker.program);
            command.arg("build").arg(format!("--zig-lib={}", maker.lib)).arg(format!("--zig={stand_in}"));
            command.arg(format!("--global-cache={}", maker.global_cache)).arg(format!("--seed={}", maker.seed)).args(args);
            Ok(command)
        }
    }
}

/// How a zig runs `build.zig`.
#[derive(Debug, PartialEq, Eq)]
enum Way {
    /// zig 0.16: a source file compiled with it.
    Runner,
    /// zig 0.17: a program, `maker`.
    Maker,
}

impl Way {
    fn of(version: &str) -> Option<Way> {
        match version {
            v if v.starts_with("0.16.") => Some(Way::Runner),
            v if v.starts_with("0.17.") => Some(Way::Maker),
            _ => None,
        }
    }
}

/// zig 0.16's build runner with `zig` as the compiler it starts.
fn patched_runner(source: &str, zig: &str) -> Option<String> {
    const COMPILER: &str = "const zig_exe = nextArg(args, &arg_idx) orelse fatal(\"missing zig compiler path\", .{});";
    let (before, after) = source.split_once(COMPILER)?;
    if after.contains(COMPILER) {
        return None;
    }
    let mut literal = String::new();
    for c in zig.chars() {
        match c {
            '\\' | '"' => literal.extend(['\\', c]),
            c if c.is_control() => return None,
            c => literal.push(c),
        }
    }
    let compiler = format!("_ = nextArg(args, &arg_idx) orelse fatal(\"missing zig compiler path\", .{{}});\n    const zig_exe: [:0]const u8 = \"{literal}\";");
    Some(format!("{before}{compiler}{after}"))
}

/// What zig 0.17 starts for `zig libc`, as `ZIG_VERBOSE_CMD` has it print it.
#[derive(Debug, PartialEq, Eq)]
struct Maker<'a> {
    program: &'a str,
    lib: &'a str,
    zig: &'a str,
    global_cache: &'a str,
    seed: &'a str,
}

impl<'a> Maker<'a> {
    fn of(line: &'a str) -> Option<Maker<'a>> {
        let (program, rest) = line.strip_prefix("info: ")?.split_once(" libc --zig-lib=")?;
        let (lib, rest) = rest.split_once(" --zig=")?;
        let (zig, rest) = rest.split_once(" --global-cache=")?;
        let (global_cache, rest) = rest.split_once(" --seed=")?;
        Some(Maker { program, lib, zig, global_cache, seed: rest.split_once(' ')?.0 })
    }
}

/// The directory with the stand-in for `zig`, made when it is not there.
fn stand_in_dir(zig: &Path) -> Result<PathBuf, String> {
    let home = std::path::absolute(store::forge_home()).map_err(|e| format!("FORGE_HOME: {e}"))?;
    let forge = std::env::current_exe().and_then(fs::canonicalize).map_err(|e| format!("forge itself: {e}"))?;
    let mut h = Hasher::derive_key("forge zig build stand-in");
    h.field(zig.as_os_str().as_encoded_bytes());
    h.field(forge.as_os_str().as_encoded_bytes());
    let dir = home.join(DIR).join(&h.hex()[..16]);
    let made = fs::create_dir_all(&dir).and_then(|()| link(zig, &dir.join(REAL))).and_then(|()| link(&forge, &dir.join(STAND_IN)));
    made.map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir)
}

#[cfg(unix)]
fn link(target: &Path, at: &Path) -> io::Result<()> {
    if fs::read_link(at).is_ok_and(|old| old == target) {
        return Ok(());
    }
    let temp = store::temp_sibling(at);
    std::os::unix::fs::symlink(target, &temp)?;
    fs::rename(&temp, at).inspect_err(|_| {
        let _ = fs::remove_file(&temp);
    })
}

#[cfg(not(unix))]
fn link(_: &Path, _: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

// ----------------------------------------------------- the stand-in's side

/// Does what zig is asked to, when `name` (this process's) is that of a
/// stand-in for zig, and returns its exit code.
pub(crate) fn stand_in(name: &OsStr) -> Option<i32> {
    let name = Path::new(name);
    if name.file_name()? != STAND_IN || name.parent()?.parent()?.file_name()? != DIR {
        return None;
    }
    let zig = name.parent()?.join(REAL);
    if !zig.is_symlink() {
        return None;
    }
    let raw: Vec<_> = std::env::args_os().skip(1).collect();
    let alone = || {
        let mut command = Command::new(&zig);
        command.args(&raw);
        crate::ir_front_end::run(command)
    };
    let args: Option<Vec<String>> = raw.iter().map(|a| a.to_str().map(str::to_string)).collect();
    let Some((step, args)) = args.as_deref().and_then(<[_]>::split_first) else { return Some(alone()) };
    let testing = step == "test" && debug_lines();
    let kind = match Kind::of(step) {
        Some(kind) => kind,
        None if testing => Kind::Exe,
        _ => return Some(alone()),
    };
    if std::env::var_os(MODE_ENV).is_none_or(|mode| mode != "forge") || !args.iter().any(|a| a == "--listen=-") {
        return Some(alone());
    }
    let log = std::env::var_os(LOG_ENV).map(PathBuf::from);
    let say = |what: std::fmt::Arguments| {
        // (One write, so that the lines of two compilations do not mix.)
        let file = log.as_ref().and_then(|log| fs::OpenOptions::new().append(true).create(true).open(log).ok());
        if let Some(mut file) = file {
            let _ = file.write_all(format!("{what}\n").as_bytes());
        }
    };
    let parsed = if testing { Unit::parse_step(kind, args, true, Input::Test) } else { Unit::of(kind, args) };
    let unit = match parsed {
        // Keep the older combined runner and full Debug builds with zig.
        ref result if compiles_the_build(args) && !result.as_ref().is_ok_and(Unit::configurer) => return Some(alone()),
        Ok(unit) => unit,
        Err(why) => {
            let name = args.iter().position(|a| a == "--name").and_then(|i| args.get(i + 1)).map_or("a module", String::as_str);
            say(format_args!("{name}: zig compiles it: {why}"));
            return Some(alone());
        }
    };
    let end = {
        let _signals = Signals::catch();
        let end = unit.build(&zig, &say);
        if let Some(status) = caught_signal() {
            return Some(exit_code(status));
        }
        end
    };
    Some(match end {
        // Nothing has read what the runner asks: zig does.
        End::Zig => alone(),
        End::Answer(exit) => {
            // The runner's two messages, sent before it reads the first
            // answer.
            let _ = io::stdin().read_exact(&mut [0; REQUESTS.len()]);
            let _ = io::stderr().write_all(&exit.stderr);
            let written = io::stdout().write_all(&exit.stdout).and_then(|()| io::stdout().flush());
            match written {
                Ok(()) => exit_code(exit.status),
                Err(_) => 1,
            }
        }
    })
}

/// Whether these are the arguments of the program that runs `build.zig`, a
/// Debug build zig keeps in its cache.
fn compiles_the_build(args: &[String]) -> bool {
    args.iter().any(|a| a.starts_with("-M@build="))
}

/// How a compilation ends.
enum End {
    /// What zig said for the runner, and how it ended.
    Answer(Exit),
    /// zig compiles alone, from the arguments as given.
    Zig,
}

/// Select the front end separately from the kind of output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Input {
    Build,
    /// Zig supplies its own test runner. The resulting object already
    /// has an entry point, so the final link is a plain build-exe.
    Test,
    /// Created only for the standalone SDK runner, never by its client.
    Sdk,
}

/// One compilation, as the build runner writes it.
#[derive(Debug)]
struct Unit {
    kind: Kind,
    input: Input,
    name: String,
    level: Level,
    dynamic: bool,
    /// The directories zig names files in: its library, its global cache, the
    /// root of the build.
    lib_dir: PathBuf,
    local_cache: PathBuf,
    global_cache: PathBuf,
    build_root: PathBuf,
    /// The target and the processor of the root module, which zig completes
    /// with those of this machine.
    target: Vec<String>,
    /// The arguments that make the IR: without what is linked to it, and the
    /// local cache.
    ir: Vec<String>,
    /// Those of them that go into the key: the IR depends on them.
    keyed: Vec<String>,
    /// The arguments that link the object: the modules keep their options,
    /// for the C sources between them, and lose their sources.
    link: Vec<String>,
}

/// The sources zig compiles with clang, or assembles.
fn is_native_source(arg: &str) -> bool {
    let extension = Path::new(arg).extension().and_then(OsStr::to_str).unwrap_or("");
    ["c", "C", "cc", "cpp", "cxx", "m", "mm", "s", "S"].contains(&extension)
}

/// Options with a value only the build runner writes, beyond
/// [`super::WITH_VALUE`].
const RUNNER_WITH_VALUE: &[&str] = &["--dep", "-install_name", "-compatibility_version", "-current_version", "-iframework", "--build-root"];

/// The same, with their value attached.
const RUNNER_PREFIX: &[&str] = &["-needed-l", "-weak-l"];

fn debug_lines() -> bool {
    std::env::var_os("FORGE_ZIG_DEBUG_LINES").as_deref() == Some(OsStr::new("1"))
}

impl Unit {
    /// The compilation `args` ask for, or why zig does it alone.
    fn of(kind: Kind, args: &[String]) -> Result<Unit, String> {
        Self::parse(kind, args, debug_lines())
    }

    fn parse(kind: Kind, args: &[String], debug_lines: bool) -> Result<Unit, String> {
        Self::parse_step(kind, args, debug_lines, Input::Build)
    }

    fn parse_step(kind: Kind, args: &[String], debug_lines: bool, input: Input) -> Result<Unit, String> {
        let mut unit = Unit {
            kind,
            input,
            name: String::new(),
            level: Level::Debug,
            dynamic: false,
            lib_dir: PathBuf::new(),
            local_cache: PathBuf::new(),
            global_cache: PathBuf::new(),
            build_root: PathBuf::from("."),
            target: Vec::new(),
            ir: Vec::new(),
            keyed: Vec::new(),
            link: Vec::new(),
        };
        // Who takes an argument: the IR and its key, the IR alone, the link.
        const ALL: (bool, bool, bool) = (true, true, true);
        const UNKEYED_ONE: (bool, bool, bool) = (true, false, true);
        const LINKED: (bool, bool, bool) = (false, false, true);
        let mut modules = 0;
        let mut level = None;
        let mut i = 0;
        while let Some(arg) = args.get(i) {
            let at = i;
            i += 1;
            let a = arg.as_str();
            let mut linked = None;
            let takers = if a == "-cflags" {
                let len = args[i..].iter().position(|a| a == "--").ok_or("-cflags without its --")?;
                i += len + 1;
                LINKED
            } else if a == "-x" {
                i += 1;
                LINKED
            } else if !a.starts_with('-') {
                if a.starts_with('@') || !(is_native_source(a) || is_link_input(a)) {
                    return Err(format!("{a}: Forge compiles modules of zig sources"));
                }
                if kind == Kind::Obj {
                    return Err(format!("{a}: an object of several files"));
                }
                LINKED
            } else if let Some(module) = a.strip_prefix("-M") {
                let (name, source) = module.split_once('=').map_or((module, None), |(name, source)| (name, Some(source)));
                if modules == 0 {
                    if source.is_none_or(|s| !s.ends_with(".zig")) {
                        return Err("no root source file".into());
                    }
                    unit.level = level.unwrap_or(Level::Debug);
                }
                if level.unwrap_or(unit.level) == Level::Debug && !(kind == Kind::Exe && debug_lines) {
                    return Err("a Debug build: zig keeps its debug information".into());
                }
                modules += 1;
                level = None;
                linked = Some(format!("-M{name}"));
                ALL
            } else if input == Input::Test && a == "--test-filter" {
                args.get(i).ok_or("--test-filter needs a value")?;
                i += 1;
                (true, true, false)
            } else if WITH_VALUE.contains(&a) || RUNNER_WITH_VALUE.contains(&a) {
                let value = args.get(i).ok_or_else(|| format!("{a} needs a value"))?;
                i += 1;
                let path = || PathBuf::from(value);
                match a {
                    "--name" => unit.name = value.clone(),
                    "-O" => level = Some(Level::of(value).ok_or_else(|| format!("-O {value}"))?),
                    "--zig-lib-dir" => unit.lib_dir = path(),
                    "--build-root" => unit.build_root = path(),
                    "--global-cache-dir" => unit.global_cache = path(),
                    "--cache-dir" => unit.local_cache = path(),
                    _ => {}
                }
                match a {
                    "--cache-dir" => LINKED,
                    "--global-cache-dir" | "--color" | "--error-limit" => UNKEYED_ONE,
                    _ => ALL,
                }
            } else if PLAIN.contains(&a) || (a == "-fcompiler-rt" && kind != Kind::Obj) {
                ALL
            } else if a == "--listen=-" || UNKEYED.contains(&a) || a.starts_with("-freference-trace=") || a.starts_with("-j") {
                UNKEYED_ONE
            } else if a == "-dynamic" || a == "-static" {
                unit.dynamic = a == "-dynamic";
                ALL
            } else if let Some(name) = a.strip_prefix("-O") {
                level = Some(Level::of(name).ok_or_else(|| format!("-O{name}"))?);
                ALL
            } else if ["-l", "-L", "-I", "-D", "-F", "-T"].iter().any(|p| a.len() > 2 && a.starts_with(p))
                || PLAIN_PREFIX.iter().chain(RUNNER_PREFIX).any(|p| a.starts_with(p))
            {
                ALL
            } else if let Some((_, why)) = ZIG_ONLY.iter().find(|(flag, _)| *flag == a).or_else(|| ZIG_ONLY_PREFIX.iter().find(|(p, _)| a.starts_with(p))) {
                return Err(why.to_string());
            } else if a.starts_with("-femit-") || a == "-fno-emit-bin" || a.starts_with("-ofmt=") {
                return Err(format!("another output than the object ({a})"));
            } else {
                return Err(format!("Forge does not know {a}"));
            };
            let given = args.get(at..i).ok_or_else(|| format!("{a} needs a value"))?;
            if modules == 0 && (["-target", "-mcpu"].contains(&a) || a.starts_with("-mcpu=") || a.starts_with("-O")) {
                unit.target.extend_from_slice(given);
            }
            for (wanted, list) in [(takers.0, &mut unit.ir), (takers.1, &mut unit.keyed)] {
                if wanted {
                    list.extend_from_slice(given);
                }
            }
            match linked {
                Some(linked) => unit.link.push(linked),
                None if takers.2 => unit.link.extend_from_slice(given),
                None => {}
            }
        }
        let missing = [(modules == 0, "root module"), (unit.name.is_empty(), "--name"), (unit.lib_dir == Path::new(""), "--zig-lib-dir")];
        if let Some((_, what)) = missing.iter().find(|(missing, _)| *missing) {
            return Err(format!("no {what}"));
        }
        if unit.local_cache == Path::new("") || unit.global_cache == Path::new("") {
            return Err("no cache directories".into());
        }
        Ok(unit)
    }

    fn frontend(&self) -> &'static str {
        if self.input == Input::Test { "test" } else { self.kind.command() }
    }

    fn embeds_ir(&self) -> bool {
        std::env::var_os(NO_EMBED_ENV).is_none() && (self.kind == Kind::Obj || self.kind == Kind::Lib && !self.dynamic)
    }

    /// With debug line tables enabled, maker can use a Forge-built
    /// configurer. It caches the graph itself, using the compiler's inputs.
    fn configurer(&self) -> bool {
        self.kind == Kind::Exe && self.level == Level::Debug && self.name == "configurer"
            && self.ir.iter().find_map(|s| s.strip_prefix("-Mroot=")).is_some_and(|p| Path::new(p) == self.lib_dir.join("compiler/configurer.zig"))
    }

    fn build(&self, zig: &Path, say: &dyn Fn(std::fmt::Arguments)) -> End {
        let name = &self.name;
        let configuring = compiles_the_build(&self.ir);
        let key = if configuring { None } else { self.key(zig).map_err(|why| say(format_args!("{name}: not stored: {why}"))).ok() };
        let store = key.as_ref().and_then(|_| Store::open(&Store::default_root()).map_err(|e| say(format_args!("{name}: not stored: the store: {e}"))).ok());
        let stored = store.as_ref().zip(key.as_deref());
        match stored.and_then(|(store, key)| self.find(store, key)) {
            Some(Found::Object(object)) => {
                say(format_args!("{name}: from the store (compiled by Forge)"));
                return self.link(zig, &object, key.as_deref(), say);
            }
            Some(Found::Refused(why)) => {
                say(format_args!("{name}: zig compiles it, as the last time: {why}"));
                return End::Zig;
            }
            None => {}
        }
        let (level, size) = self.level.forge();
        let embed = self.embeds_ir();
        // An executable needs only the finished machine code. Feed the IR
        // before LLVM's optimization pipeline to Forge first. The optimized
        // form can still eliminate constructs outside the lowerer's subset.
        let mut raw = self.kind == Kind::Exe && self.level != Level::ReleaseSmall;
        let (ir, compiled) = loop {
            let temp = match PrivateDir::new("zig") {
                Ok(temp) => temp,
                Err(e) => {
                    say(format_args!("{name}: zig compiles it: no temporary directory: {e}"));
                    return End::Zig;
                }
            };
            let mut ir = match self.write_ir(zig, temp.path(), raw) {
                Ok(ir) => ir,
                Err(Stop::End(end)) => {
                    if matches!(end, End::Answer(_)) {
                        say(format_args!("{name}: zig found errors"));
                    }
                    return end;
                }
                Err(Stop::Zig(why)) if raw => {
                    say(format_args!("{name}: trying optimized IR: {why}"));
                    raw = false;
                    continue;
                }
                Err(Stop::Zig(why)) => {
                    say(format_args!("{name}: zig compiles it: {why}"));
                    return End::Zig;
                }
            };
            drop(temp);
            let text = std::mem::take(&mut ir.text);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let sdk = self.input == Input::Sdk;
            let compiled = guarded(timeout(), move || {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let text = if sdk && raw {
                    let prepared = maker::ir::prepare(&text).ok_or("unsupported SDK IR")?;
                    drop(text);
                    prepared
                } else {
                    text
                };
                let text = if raw { raw::line_tables(text) } else { text };
                // Raw whole-program IR still contains every helper. Bound
                // duplication while keeping the speed passes in hot loops.
                if raw && level == 3 {
                    let text = raw::prepare(text);
                    crate::ir_front_end::compile_with_policy(SourceLang::Zig, &text, level, size, embed, forge::InlinePolicy::SmallCallees)
                } else {
                    compile(SourceLang::Zig, &text, level, size, embed)
                }
            });
            if raw && let Err(Failure::Refused { reason, lasting: true }) = &compiled {
                say(format_args!("{name}: trying optimized IR: {reason}"));
                raw = false;
                continue;
            }
            break (ir, compiled);
        };
        // What was read, if the store can know it again.
        let inputs = stored.map(|_| self.digests(&input_files(&ir.files), ir.started));
        let keep = |object: Result<&[u8], &str>| match (stored, &inputs) {
            (Some((store, key)), Some(Ok(inputs))) => match put(store, key, inputs.clone(), object) {
                Ok(true) => ", stored".to_string(),
                Ok(false) => ", not stored: a collection of the store runs (forge store gc)".into(),
                Err(e) => format!(", not stored: {e}"),
            },
            (_, Some(Err(why))) => format!(", not stored: {why}"),
            _ => String::new(),
        };
        match compiled {
            Ok(Compiled { object, functions, payload, took }) => {
                let kept = keep(Ok(&object));
                let ms = |d: Duration| d.as_secs_f64() * 1e3;
                say(format_args!(
                    "{name}: compiled by Forge in {:.1} ms ({functions} functions; zig wrote the IR in {:.1} ms; {}){kept}",
                    ms(took),
                    ms(ir.took),
                    if payload > 0 { format!("{payload} bytes of .forge.ir") } else { "no .forge.ir".into() },
                ));
                match self.place(&object) {
                    Ok(path) => {
                        let mut end = self.link(zig, &path, key.as_deref(), say);
                        if configuring && let End::Answer(out) = &mut end {
                            let Some(answer) = configuration_answer(&out.stdout, &ir.files) else {
                                say(format_args!("{name}: zig compiles it: missing configuration inputs"));
                                return End::Zig;
                            };
                            out.stdout = answer;
                        }
                        end
                    }
                    Err(e) => {
                        say(format_args!("{name}: zig compiles it: cannot write the object: {e}"));
                        End::Zig
                    }
                }
            }
            Err(Failure::Stopped(_)) => End::Zig,
            Err(Failure::Refused { reason, lasting }) => {
                say(format_args!("{name}: zig compiles it: {reason}"));
                if lasting {
                    keep(Err(&reason));
                }
                End::Zig
            }
        }
    }

    /// The key of the compilation, but for the files it reads: what zig is
    /// asked, the target it resolves, and what compiles (zig and Forge).
    fn key(&self, zig: &Path) -> Result<String, String> {
        let mut command = Command::new(zig);
        command.arg(self.frontend()).args(&self.target).arg("--zig-lib-dir").arg(&self.lib_dir);
        let builtin = super::probes::builtin(&mut command)?;
        let zig_digest = program_digest(zig).ok_or_else(|| format!("no digest of {}", zig.display()))?;
        let cwd = if self.input == Input::Sdk {
            self.build_root.clone()
        } else {
            std::env::current_dir().map_err(|e| format!("the working directory: {e}"))?
        };
        let mut h = Hasher::derive_key("forge store v2 forge zig build");
        h.field(NAMESPACE);
        h.field(self.frontend());
        if self.input == Input::Sdk {
            h.field("SDK runner");
        }
        h.field([self.embeds_ir() as u8]);
        h.field(salt("forge store v2 forge zig salt").ok_or("no digest of forge itself")?);
        h.field(zig_digest);
        h.field(builtin);
        h.field(cwd.as_os_str().as_encoded_bytes());
        for arg in &self.keyed {
            h.field(arg);
        }
        h.field([0]);
        for name in ZIG_ENV {
            h.field(name);
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        Ok(h.hex())
    }

    /// Where a file zig names is: the number is that of the directory
    /// (`std.zig.Server.Message.PathPrefix`).
    fn resolve(&self, prefix: u8, path: &str) -> Option<PathBuf> {
        let dir = match prefix {
            0 if self.input == Input::Sdk => &self.build_root,
            0 => Path::new(""),
            1 => &self.lib_dir,
            2 => &self.local_cache,
            3 => &self.global_cache,
            4 => &self.build_root,
            _ => return None,
        };
        Some(dir.join(path))
    }

    /// The files zig read for the IR and the digests of their contents, as a
    /// manifest of the store has them.
    fn digests(&self, files: &[(u8, String)], started: SystemTime) -> Result<Vec<(String, String)>, String> {
        let mut named = Vec::with_capacity(files.len());
        let mut paths = Vec::with_capacity(files.len());
        for (prefix, path) in files {
            match prefix {
                // zig's own description of the target and the modes: they are
                // in the key, and its name is the digest of its contents.
                3 if path.starts_with("b/") && path.ends_with("/builtin.zig") => continue,
                // The local cache of this run goes with it.
                2 => return Err(format!("zig made {path} for the module")),
                _ => {}
            }
            paths.push(self.resolve(*prefix, path).ok_or_else(|| format!("{path} is in a directory Forge does not know"))?);
            named.push(format!("{prefix}:{path}"));
        }
        // Written since zig started: it may have read something else.
        let settled = |path: &PathBuf| fs::metadata(path).and_then(|m| m.modified()).is_ok_and(|at| at < started);
        if let Some(path) = paths.iter().find(|path| !settled(path)) {
            return Err(format!("{} changed while the module compiled", path.display()));
        }
        let digests = digests_of(&paths);
        named.into_iter().zip(digests).zip(&paths).map(|((name, digest), path)| Ok((name, digest.ok_or_else(|| format!("cannot read {}", path.display()))?))).collect()
    }

    /// What the store has for the compilation and the files as they are now.
    fn find(&self, store: &Store, key: &str) -> Option<Found> {
        let mut manifests: Vec<(PathBuf, Manifest)> = store.manifests(key).collect();
        manifests.sort_by_key(|(_, manifest)| std::cmp::Reverse(manifest.created));
        let mut known: HashMap<PathBuf, Option<String>> = HashMap::new();
        for (path, manifest) in manifests {
            let files = manifest.inputs.iter().map(|(name, digest)| {
                let (prefix, file) = name.split_once(':')?;
                Some((self.resolve(prefix.parse().ok()?, file)?, digest))
            });
            let Some(files) = files.collect::<Option<Vec<_>>>().filter(|files| !files.is_empty()) else { continue };
            let new: Vec<PathBuf> = files.iter().map(|(file, _)| file).filter(|file| !known.contains_key(*file)).cloned().collect();
            let digests = digests_of(&new);
            known.extend(new.into_iter().zip(digests));
            if !files.iter().all(|(file, digest)| known[file].as_ref() == Some(*digest)) {
                continue;
            }
            let found = match manifest.outputs.as_slice() {
                [] => store.read_replay(&manifest.stderr).ok().and_then(|reason| String::from_utf8(reason).ok()).map(Found::Refused),
                [output] if output.rel == OBJECTS.output => self.restore(store, output).map(Found::Object),
                _ => None,
            };
            if found.is_some() {
                store.touch(&path);
                return found;
            }
        }
        None
    }

    /// Where an object goes for zig to link it. Its contents are in the path:
    /// zig's cache knows a link by the paths of its inputs too.
    fn object_path(&self, sha: &str) -> io::Result<PathBuf> {
        let dir = self.local_cache.join("forge").join(&sha[..32]);
        fs::create_dir_all(&dir)?;
        Ok(dir.join(format!("{}.o", self.name)))
    }

    fn place(&self, object: &[u8]) -> io::Result<PathBuf> {
        let path = self.object_path(&hash::hex_of(object))?;
        if fs::read(&path).ok().as_deref() != Some(object) {
            write_object(&path, object)?;
        }
        Ok(path)
    }

    fn restore(&self, store: &Store, output: &Output) -> Option<PathBuf> {
        let path = self.object_path(&output.sha).ok()?;
        if fs::read(&path).is_ok_and(|there| hash::matches(&there, &output.sha)) {
            return Some(path);
        }
        let staged = store.stage_output_with_policy(output, path.clone(), &mut Vec::new(), RestorePolicy::NoHardlink, None).ok()?;
        let (_, method, _) = staged.publish_with_metadata().ok()?;
        store.log_stat("hit", output.size, 0, method);
        Some(path)
    }

    /// The SDK compilation has no project-relative inputs. Run it in the
    /// same directory used by its key, irrespective of the calling project.
    fn compiler(&self, zig: &Path) -> Command {
        let mut cmd = Command::new(zig);
        if self.input == Input::Sdk {
            cmd.current_dir(&self.build_root);
        }
        cmd
    }

    /// The module's IR, from a zig with a cache of its own in `temp`: the IR
    /// is large, and nothing reads it twice.
    fn write_ir(&self, zig: &Path, temp: &Path, raw: bool) -> Result<Ir, Stop> {
        let started = SystemTime::now();
        let clock = Instant::now();
        let mut command = self.compiler(zig);
        let path = temp.join("module.ll");
        command.arg(self.frontend()).args(&self.ir).arg("--cache-dir").arg(temp).args(["-fllvm", "-fno-emit-bin"]);
        if raw {
            let mut flag = std::ffi::OsString::from("--verbose-llvm-ir=");
            flag.push(&path);
            command.arg(flag);
        } else {
            command.arg("-femit-llvm-ir");
        }
        let out = ask(&mut command).map_err(|e| Stop::Zig(format!("zig: {e}")))?;
        if stopped(out.status) {
            return Err(Stop::End(End::Zig));
        }
        let said = messages(&out.stdout).ok_or_else(|| Stop::Zig("zig did not finish its answer".into()))?;
        // The errors of the module: the same ones as without Forge.
        if said.iter().any(|(tag, body)| *tag == Tag::ErrorBundle as u32 && has_errors(body)) {
            return Err(Stop::End(End::Answer(out)));
        }
        // The directory of what zig made: the digest, after the flags.
        let digest = said.iter().rev().find(|(tag, _)| *tag == Tag::EmitDigest as u32).and_then(|(_, body)| body.get(1..17));
        let ir = match (out.status.success(), raw, digest) {
            (true, true, _) => path,
            (true, false, Some(digest)) => temp.join("o").join(hash::hex(digest)).join(format!("{}.ll", self.name)),
            _ => return Err(Stop::Zig(format!("zig did not write the LLVM IR ({})", failure(&out)))),
        };
        if self.input == Input::Test && !matches!(said.first(), Some((0, b"0.17.1"))) {
            return Err(Stop::Zig("unexpected test protocol".into()));
        }
        let mut inputs = said.iter().rev().filter(|(tag, _)| *tag == Tag::FileSystemInputs as u32);
        let files = inputs.next().map(|(_, body)| body.to_vec()).unwrap_or_default();
        if compiles_the_build(&self.ir)
            && (inputs.next().is_some() || !matches!(said.first(), Some((0, b"0.17.0" | b"0.17.1"))))
        {
            return Err(Stop::Zig("unexpected configuration protocol".into()));
        }
        let text = fs::read_to_string(&ir).map_err(|e| Stop::Zig(format!("the LLVM IR: {e}")))?;
        Ok(Ir { text, files, started, took: clock.elapsed() })
    }

    /// What zig makes of `object`, with the arguments as given.
    fn link(&self, zig: &Path, object: &Path, _key: Option<&str>, say: &dyn Fn(std::fmt::Arguments)) -> End {
        let started = Instant::now();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let reply = _key.and_then(|key| reply::Link::new(self, zig, object, key));
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(out) = reply.as_ref().and_then(reply::Link::reuse) {
            say(format_args!("{}: verified zig link in {:.1} ms", self.name, started.elapsed().as_secs_f64() * 1e3));
            return End::Answer(out);
        }
        let mut command = self.compiler(zig);
        command.arg(self.kind.command()).arg(object).args(&self.link);
        let why = match ask(&mut command) {
            Err(e) => e.to_string(),
            Ok(out) => match messages(&out.stdout) {
                _ if stopped(out.status) => return End::Zig,
                Some(said)
                    if out.status.success()
                        && said.iter().any(|(tag, _)| *tag == Tag::EmitDigest as u32)
                        && !said.iter().any(|(tag, body)| *tag == Tag::ErrorBundle as u32 && has_errors(body)) =>
                {
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    if let Some(reply) = reply {
                        reply.keep(&out);
                    }
                    say(format_args!("{}: linked by zig in {:.1} ms", self.name, started.elapsed().as_secs_f64() * 1e3));
                    return End::Answer(out);
                }
                _ => failure(&out),
            },
        };
        say(format_args!("{}: zig did not link Forge's object ({why}): zig compiles alone", self.name));
        End::Zig
    }
}

/// How a zig failed: its status, and the first line it says about it.
fn failure(out: &Exit) -> String {
    let said = String::from_utf8_lossy(&out.stderr);
    match said.lines().map(str::trim).find(|line| !line.is_empty()) {
        Some(line) => format!("{}: {line}", out.status),
        None => out.status.to_string(),
    }
}

struct Ir {
    text: String,
    /// Original file_system_inputs, including any non-Unicode paths.
    files: Vec<u8>,
    started: SystemTime,
    took: Duration,
}

enum Stop {
    End(End),
    /// zig compiles alone, and why.
    Zig(String),
}

/// What the store has of a compilation.
enum Found {
    /// The object, where zig can link it.
    Object(PathBuf),
    /// Why Forge did not compile it.
    Refused(String),
}

/// Keeps the object compiled from `inputs`, or why there is none. `false`: a
/// collection of the store keeps it out.
fn put(store: &Store, key: &str, inputs: Vec<(String, String)>, object: Result<&[u8], &str>) -> io::Result<bool> {
    let Some(_lock) = store.write_lock()? else { return Ok(false) };
    let mut h = Hasher::derive_key("forge store v2 forge zig build inputs");
    for (name, digest) in &inputs {
        h.field(name);
        h.field(digest);
    }
    let (outputs, reason) = match object {
        Ok(object) => (vec![Output { rel: OBJECTS.output.into(), sha: store.ingest_bytes(object)?, size: object.len() as u64, exec: false }], ""),
        Err(reason) => (Vec::new(), reason),
    };
    let manifest = Manifest {
        crate_name: OBJECTS.crate_name.into(),
        created: store::now_secs(),
        inputs,
        env: vec![(OBJECTS.made_by.into(), Some("Forge".into()))],
        outputs,
        stderr: store.ingest_replay(reason.as_bytes())?,
        ..Manifest::default()
    };
    store.write_manifest(key, &h.hex(), &manifest)?;
    Ok(true)
}

/// The digests of the contents of `files`, `None` for one that cannot be
/// read. A module with the standard library has a few hundred.
fn digests_of(files: &[PathBuf]) -> Vec<Option<String>> {
    let digest = |file: &PathBuf| fs::read(file).ok().map(|bytes| hash::hex_of(&bytes));
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = digest_threads(cores, |key| std::env::var(key).ok());
    digest_files(files, threads, &digest)
}

fn digest_threads(cores: usize, var: impl Fn(&str) -> Option<String>) -> usize {
    ["FORGE_JOBS", "CARGO_BUILD_JOBS"].into_iter().find_map(|name| crate::power::jobs(var(name)?.trim(), cores)).unwrap_or(cores).min(cores).min(8)
}

fn digest_files(files: &[PathBuf], threads: usize, digest: &(impl Fn(&PathBuf) -> Option<String> + Sync)) -> Vec<Option<String>> {
    if files.len() < 64 || threads == 1 {
        return files.iter().map(digest).collect();
    }
    // A failed worker must leave missing digests in place. Both callers
    // pair these slots with paths by position.
    let mut result = vec![None; files.len()];
    let size = files.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let chunks = files.chunks(size).zip(result.chunks_mut(size));
        let running: Vec<_> = chunks
            .filter_map(|(files, slots)| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        for (file, slot) in files.iter().zip(slots) {
                            *slot = digest(file);
                        }
                    })
                    .ok()
            })
            .collect();
        for worker in running {
            let _ = worker.join();
        }
    });
    result
}

// ------------------------------------------------- the compiler's protocol

/// The answers of a compiler this side reads (`std.zig.Server.Message.Tag`).
#[derive(Clone, Copy)]
enum Tag {
    ErrorBundle = 1,
    EmitDigest = 2,
    FileSystemInputs = 6,
}

/// What the build runner asks of a compiler: to compile (`update`), and to
/// end (`exit`), each a tag and the length of its body
/// (`std.zig.Client.Message`).
const REQUESTS: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Runs a zig with `--listen=-` for one compilation, and collects its answer.
/// Once a signal has come to stop the build, the status is that signal's.
fn ask(command: &mut Command) -> io::Result<Exit> {
    if let Some(status) = caught_signal() {
        return Ok(Exit { status, stdout: Vec::new(), stderr: Vec::new() });
    }
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = crate::child::spawn(command)?;
    let waiting = Waiting::on(&child);
    // (A compiler that ended already says why on stderr.)
    let _ = child.stdin.take().map(|mut stdin| stdin.write_all(&REQUESTS));
    let mut out = child.wait_with_output()?;
    drop(waiting);
    if let Some(status) = caught_signal() {
        out.status = status;
    }
    Ok(out)
}

/// The messages of an answer, or `None` when its end is missing.
fn messages(mut bytes: &[u8]) -> Option<Vec<(u32, &[u8])>> {
    let mut found = Vec::new();
    while !bytes.is_empty() {
        let (tag, rest) = bytes.split_first_chunk()?;
        let (len, rest) = rest.split_first_chunk()?;
        let (body, rest) = rest.split_at_checked(u32::from_le_bytes(*len) as usize)?;
        found.push((u32::from_le_bytes(*tag), body));
        bytes = rest;
    }
    Some(found)
}

/// Whether an error bundle has errors: each update ends with one, of no
/// errors when all went well.
fn has_errors(body: &[u8]) -> bool {
    body.first_chunk().is_none_or(|extra_len| u32::from_le_bytes(*extra_len) != 0)
}

/// maker records the configurer's file_system_inputs to decide when to
/// run build.zig again. The link only sees the object. Add the source paths
/// from the front end, rejecting paths in its temporary local cache.
fn configuration_answer(answer: &[u8], sources: &[u8]) -> Option<Vec<u8>> {
    if !sources.split(|&b| b == 0).all(|p| matches!(p, [1 | 2 | 4 | 5, _, ..])) {
        return None;
    }
    let parts = messages(answer)?;
    let [(0, b"0.17.0" | b"0.17.1"), (13, [_]), (6, linked), (2, _), (1, _)] = parts.as_slice() else { return None };
    if linked.is_empty() {
        return None;
    }
    let mut result = Vec::new();
    for (tag, body) in parts {
        let inputs = tag == Tag::FileSystemInputs as u32;
        let len = body.len() + if inputs { sources.len() + 1 } else { 0 };
        result.extend_from_slice(&tag.to_le_bytes());
        result.extend_from_slice(&u32::try_from(len).ok()?.to_le_bytes());
        if inputs {
            result.extend_from_slice(sources);
            result.push(0);
        }
        result.extend_from_slice(body);
    }
    Some(result)
}

/// The files of a `file_system_inputs` message: each begins with the number
/// of its directory plus one, and ends with a zero.
fn input_files(body: &[u8]) -> Vec<(u8, String)> {
    let names = body.split(|&b| b == 0).filter_map(|name| {
        let (prefix, path) = name.split_first()?;
        // (A path that is not Unicode: no directory has this number.)
        Some(match std::str::from_utf8(path) {
            Ok(path) => (prefix.wrapping_sub(1), path.to_string()),
            Err(_) => (u8::MAX, String::from_utf8_lossy(path).into_owned()),
        })
    });
    names.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_threads_respect_the_job_budget() {
        let jobs = |forge: &str, cargo: &str| digest_threads(14, |key| Some(if key == "FORGE_JOBS" { forge } else { cargo }.to_string()));
        assert_eq!(jobs(" 1 ", "4"), 1);
        assert_eq!(jobs("", "4"), 4);
        assert_eq!(jobs("-11", ""), 3);
        assert_eq!(jobs("", ""), 8);
        assert_eq!(digest_threads(2, |_| Some("8".into())), 2);
    }

    #[test]
    fn failed_digest_worker_keeps_input_positions() {
        let files = (0..67).map(|i| PathBuf::from(i.to_string())).collect::<Vec<_>>();
        let digests = digest_files(&files, 3, &|file| {
            assert_ne!(file, Path::new("24"), "worker stopped");
            Some(file.display().to_string())
        });
        assert_eq!(digests.len(), files.len());
        assert_eq!(digests[24], None);
        for i in [0, 22, 46, 66] {
            assert_eq!(digests[i], Some(i.to_string()));
        }
    }

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_string).collect()
    }

    /// The end of each compilation zig 0.17's runner starts.
    const COMMON: &str = "--cache-dir .zig-cache --global-cache-dir /g --build-root . --name tool --zig-lib-dir /z/lib/ --listen=-";

    fn unit(kind: Kind, line: &str) -> Result<Unit, String> {
        Unit::of(kind, &words(&format!("{line} {COMMON}")))
    }

    #[test]
    fn the_arguments_of_the_runner_make_the_ir_and_the_link() {
        let line = "-cflags -std=c99 -DMIX=5 -- csrc/mix.c .zig-cache/o/1/libstats.a -Ofast -I csrc -target aarch64-macos -mcpu=apple_m1 \
            --dep core -Mroot=src/main.zig -Osafe -Mcore=src/core.zig -lc";
        let unit = unit(Kind::Exe, line).unwrap();
        assert_eq!((unit.name.as_str(), unit.level, unit.dynamic), ("tool", Level::ReleaseFast, false));
        assert_eq!((unit.lib_dir.to_str(), unit.global_cache.to_str()), (Some("/z/lib/"), Some("/g")));
        assert_eq!(unit.target, words("-Ofast -target aarch64-macos -mcpu=apple_m1"));
        let modules = "-Ofast -I csrc -target aarch64-macos -mcpu=apple_m1 --dep core -Mroot=src/main.zig -Osafe -Mcore=src/core.zig -lc";
        assert_eq!(unit.ir, words(&format!("{modules} --global-cache-dir /g --build-root . --name tool --zig-lib-dir /z/lib/ --listen=-")));
        assert_eq!(unit.keyed, words(&format!("{modules} --build-root . --name tool --zig-lib-dir /z/lib/")));
        // The link has everything, and the modules without their sources.
        let linked = format!("{line} {COMMON}").replace("=src/main.zig", "").replace("=src/core.zig", "");
        assert_eq!(unit.link, words(&linked));
    }

    #[test]
    fn test_frontend_keeps_filters_out_of_the_link_and_in_the_key() {
        let mut args = words(&format!("-Ofast -Mroot=suite.zig {COMMON}"));
        let normal = Unit::parse(Kind::Exe, &args, true).unwrap();
        args.extend(words("--test-filter foo --test-filter bar"));
        let tests = Unit::parse_step(Kind::Exe, &args, true, Input::Test).unwrap();
        assert_eq!(tests.kind, Kind::Exe);
        assert_eq!(tests.frontend(), "test");
        assert_ne!(tests.frontend(), normal.frontend());
        assert_eq!(tests.link, normal.link);
        assert!(tests.ir.ends_with(&words("--test-filter foo --test-filter bar")));
        assert!(tests.keyed.ends_with(&words("--test-filter foo --test-filter bar")));
        assert!(Unit::parse(Kind::Exe, &args, true).is_err());
        args.pop();
        assert!(Unit::parse_step(Kind::Exe, &args, true, Input::Test).is_err());
    }

    #[test]
    fn debug_executables_can_request_line_tables() {
        let args = words(&format!("-Mroot=src/tool.zig {COMMON}"));
        assert!(Unit::parse(Kind::Exe, &args, false).is_err());
        assert_eq!(Unit::parse(Kind::Exe, &args, true).unwrap().level, Level::Debug);
        for kind in [Kind::Lib, Kind::Obj] {
            assert!(Unit::parse(kind, &args, true).is_err());
        }
    }

    #[test]
    fn both_spellings_of_the_modes() {
        for (args, level) in [
            ("-OReleaseFast", Level::ReleaseFast),
            ("-Ofast", Level::ReleaseFast),
            ("-O ReleaseSafe", Level::ReleaseSafe),
            ("-Osafe", Level::ReleaseSafe),
            ("-OReleaseSmall", Level::ReleaseSmall),
            ("-Osmall", Level::ReleaseSmall),
        ] {
            assert_eq!(unit(Kind::Lib, &format!("{args} -Mroot=a.zig -static")).unwrap().level, level, "{args}");
        }
        assert!(unit(Kind::Lib, "-Ofast -Mroot=a.zig -dynamic -install_name @rpath/liba.dylib").unwrap().dynamic);
    }

    #[test]
    fn what_zig_compiles_alone() {
        for (kind, line, why) in [
            (Kind::Exe, "-Mroot=a.zig", "a Debug build"),
            (Kind::Exe, "-ODebug -Mroot=a.zig", "a Debug build"),
            (Kind::Exe, "-Odebug -Mroot=a.zig", "a Debug build"),
            (Kind::Exe, "-Ofast --dep b -Mroot=a.zig -Odebug -Mb=b.zig", "a Debug build"),
            (Kind::Exe, "-cflags -O2 -- a.c", "no root module"),
            (Kind::Exe, "-Ofast a.c -Mroot", "no root source file"),
            (Kind::Obj, "-Ofast a.c -Mroot=a.zig", "a.c: an object of several files"),
            (Kind::Exe, "-Ofast a.rc -Mroot=a.zig", "a.rc: Forge compiles modules of zig sources"),
            (Kind::Exe, "-Ofast @more -Mroot=a.zig", "@more: Forge compiles modules of zig sources"),
            (Kind::Exe, "-Ofast -Mroot=a.zig -femit-asm", "another output than the object (-femit-asm)"),
            (Kind::Exe, "-Ofast -Mroot=a.zig --unheard-of", "Forge does not know --unheard-of"),
            (Kind::Exe, "-Ounheard -Mroot=a.zig", "-Ounheard"),
        ] {
            let said = unit(kind, line).map(|unit| unit.name).unwrap_err();
            assert!(said.starts_with(why), "{line}: {said}");
        }
        for cut in ["--name", "--zig-lib-dir", "--cache-dir", "--global-cache-dir"] {
            let (before, after) = COMMON.split_once(cut).unwrap();
            let rest = after.trim_start().split_once(' ').unwrap().1;
            assert!(Unit::of(Kind::Exe, &words(&format!("-Ofast -Mroot=a.zig {before} {rest}"))).is_err(), "{cut}");
            assert!(Unit::of(Kind::Exe, &words(&format!("-Ofast -Mroot=a.zig {cut}"))).is_err(), "{cut}");
        }
        assert!(Unit::of(Kind::Exe, &words("-Ofast -cflags -O2")).is_err());
    }

    #[test]
    fn each_zig_has_its_way_to_build() {
        assert_eq!(Way::of("0.16.0"), Some(Way::Runner));
        assert_eq!(Way::of("0.17.0"), Some(Way::Maker));
        assert_eq!(Way::of("0.17.1"), Some(Way::Maker));
        assert_eq!((Way::of("0.15.2"), Way::of("0.18.0")), (None, None));

        let line = "    const zig_exe = nextArg(args, &arg_idx) orelse fatal(\"missing zig compiler path\", .{});\n";
        let source = format!("pub fn main() void {{\n{line}    use(zig_exe);\n}}\n");
        let patched = patched_runner(&source, "/a \"b\"\\c/zig").unwrap();
        assert!(patched.contains("_ = nextArg(args, &arg_idx) orelse fatal(\"missing zig compiler path\", .{});\n"), "{patched}");
        assert!(patched.contains("const zig_exe: [:0]const u8 = \"/a \\\"b\\\"\\\\c/zig\";\n    use(zig_exe);"), "{patched}");
        assert_eq!(patched_runner("pub fn main() void {}\n", "/zig"), None);
        assert_eq!(patched_runner(&format!("{line}{line}"), "/zig"), None);
        assert_eq!(patched_runner(&source, "/a\nb/zig"), None);

        let line = "info: /g/o/1/maker libc --zig-lib=/z/lib/ --zig=/z/zig --global-cache=/home me/zig --seed=0x1f --help";
        let maker = Maker { program: "/g/o/1/maker", lib: "/z/lib/", zig: "/z/zig", global_cache: "/home me/zig", seed: "0x1f" };
        assert_eq!(Maker::of(line), Some(maker));
        assert_eq!(Maker::of("info: /g/o/1/maker build --zig-lib=/z/lib/"), None);
        assert_eq!(Maker::of("usage: zig libc"), None);
    }

    #[test]
    fn answers_of_a_compiler() {
        let message = |tag: u32, body: &[u8]| [&tag.to_le_bytes()[..], &(body.len() as u32).to_le_bytes(), body].concat();
        let files = b"\x01src/a.zig\0\x02std/std.zig\0\x05../b.zig\0\x01\xff\0";
        let answer = [message(0, b"0.17.1"), message(6, files), message(1, &[0; 8])].concat();
        let said = messages(&answer).unwrap();
        assert_eq!(said.iter().map(|(tag, body)| (*tag, body.len())).collect::<Vec<_>>(), [(0, 6), (6, files.len()), (1, 8)]);
        assert!(!has_errors(said[2].1) && has_errors(&[3, 0, 0, 0, 0, 0, 0, 0]) && has_errors(b""));
        let read = input_files(said[1].1);
        assert_eq!(read[..3], [(0, "src/a.zig".into()), (1, "std/std.zig".into()), (4, "../b.zig".into())]);
        assert_eq!((read.len(), read[3].0), (4, u8::MAX));
        for len in (1..answer.len()).filter(|len| ![14, 14 + 8 + files.len()].contains(len)) {
            assert!(messages(&answer[..len]).is_none(), "{len}");
        }
        assert!(messages(b"").unwrap().is_empty());
    }

    #[test]
    fn configuration_records_build_imports_without_the_temporary_cache() {
        let common = COMMON.replace("--name tool", "--name configurer");
        let args = words(&format!("-Mroot=/z/lib/compiler/configurer.zig -M@build=build.zig {common}"));
        assert!(Unit::parse(Kind::Exe, &args, false).is_err());
        assert!(Unit::parse(Kind::Exe, &args, true).unwrap().configurer());
        let message = |tag: u32, body: &[u8]| [&tag.to_le_bytes()[..], &(body.len() as u32).to_le_bytes(), body].concat();
        let linked = b"\x03forge/build.o";
        let sources = b"\x05build.zig\0\x05settings.zig\0\x01/dir/\xff";
        let reply = |version: &[u8]| {
            [message(0, version), message(13, &[0x4c]), message(6, linked), message(2, &[0; 17]), message(1, &[0; 8])].concat()
        };
        let both = [&sources[..], &[0], &linked[..]].concat();
        for version in [b"0.17.0", b"0.17.1"] {
            let answer = reply(version);
            let updated = configuration_answer(&answer, sources).unwrap();
            let mut expected = messages(&answer).unwrap();
            expected[2].1 = &both;
            assert_eq!(messages(&updated).unwrap(), expected);
        }
        assert!(configuration_answer(&reply(b"0.18.0"), sources).is_none());
        let answer = reply(b"0.17.1");
        for bad in [b"".as_slice(), b"\x05", b"\x03tmp.zig", b"\x05build.zig\0\x06unknown", b"\x05build.zig\0"] {
            assert!(configuration_answer(&answer, bad).is_none());
        }
        assert!(configuration_answer(&answer[1..], sources).is_none());
    }

    #[test]
    fn files_are_named_by_the_directories_of_the_build() {
        let unit = unit(Kind::Obj, "-Ofast -Mroot=a.zig").unwrap();
        let at = |prefix| unit.resolve(prefix, "f");
        assert_eq!(at(0), Some(PathBuf::from("f")));
        for (prefix, dir) in [(1, "/z/lib"), (2, ".zig-cache"), (3, "/g"), (4, ".")] {
            assert_eq!(at(prefix), Some(Path::new(dir).join("f")));
        }
        assert_eq!(at(5), None);
        let digests = |prefix: u8, path: &str| unit.digests(&[(prefix, path.to_string())], SystemTime::now());
        assert_eq!(digests(3, "b/0123/builtin.zig"), Ok(Vec::new()));
        assert!(digests(2, "o/1/made.zig").unwrap_err().starts_with("zig made"));
        assert!(digests(u8::MAX, "a").unwrap_err().contains("Forge does not know"));
        assert!(digests(0, "/nowhere/at/all.zig").unwrap_err().contains("changed while"));
    }
}
