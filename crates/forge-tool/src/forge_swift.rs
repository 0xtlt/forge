//! `forge swiftc`: swiftc, with Forge's build store and, when asked, its code
//! generation for the objects of an optimized build. Unoptimized objects
//! come from the native compiler and can also be reused.
//!
//! `swiftc -###` gives the plan: one frontend command for each object, then
//! the link. Forge runs it: an object comes from the store, from the frontend
//! command as planned, or (`--forge-mode=forge`) from the module's optimized
//! LLVM IR, which the same command writes (`-emit-ir`), Forge lowers
//! ([`forge_llvm_ir`]) and compiles. Then the planned link runs on those
//! objects. Single-object WMO builds also keep the module and its auxiliary
//! files. Swift's driver owns all scheduling for incremental builds.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use forge::ir::OptSize;
use forge::ir::c_payload::SourceLang;

use crate::hash::{self, Hasher};
use crate::ir_front_end::{
    Args, CHILDREN, Failure, Mode, Objects, Say, Signals, caught_signal, compile_partition, env_var, exit_code, guarded, inline_policy, mode_from_env, program,
    program_digest, refused, run, salt, stopped, timeout, write_changed,
};
use crate::private_tmp::PrivateDir;
use crate::store::Store;

mod autolink;
#[cfg(target_os = "macos")]
mod batch;
pub(crate) mod elf;
mod headers;

/// The frontend that stands in for `swift-frontend`.
#[cfg(unix)]
pub(crate) mod frontend;
#[cfg(unix)]
mod mirror;
mod outputs;
pub(crate) mod package;
#[cfg(target_os = "macos")]
mod probes;
#[cfg(unix)]
mod replay;
#[cfg(target_os = "macos")]
mod sdk_cache;

/// `off`, `cache` or `forge`.
pub(crate) const MODE_ENV: &str = "FORGE_SWIFT";
/// The swiftc to run.
pub(crate) const BIN_ENV: &str = "FORGE_SWIFT_BIN";
/// Every setting of `forge swiftc`.
#[cfg(test)]
pub(crate) const SETTINGS: &[&str] = &[MODE_ENV, BIN_ENV];

/// The namespace of the keys of `forge swiftc`'s objects.
const NAMESPACE: &str = "swift-v2";
const OBJECTS: Objects = Objects { crate_name: "swift", output: "swift-object", made_by: "SWIFT_OBJECT_BY", compiler: "unknown", bad: "forge-swift-bad" };

/// Swift leaves an object, a module and its documentation as they are when the
/// new one has the same bytes, and writes its other files again. SwiftPM then
/// neither compiles the targets that import the module nor links.
fn stays(output: &Path) -> bool {
    !output.extension().is_some_and(|e| e == "d" || e == "json" || e == "swiftsourceinfo")
}

/// What the frontend reads from the environment that can change an object,
/// beside every variable named `SWIFT*`.
const SWIFT_ENV: &[&str] = &["SDKROOT", "DEVELOPER_DIR", "TOOLCHAINS", "MACOSX_DEPLOYMENT_TARGET", "CCC_OVERRIDE_OPTIONS", "LIBRARY_PATH"];
/// The variable swiftc's driver takes its frontend from.
#[cfg(unix)]
const FRONTEND_ENV: &str = "SWIFT_DRIVER_SWIFT_FRONTEND_EXEC";
/// What swiftc writes in place of objects.
#[cfg(unix)]
const NO_OBJECT: &[&str] = &[
    "-emit-ir", "-emit-irgen", "-emit-bc", "-emit-assembly", "-S", "-emit-sil", "-emit-silgen", "-emit-lowered-sil", "-emit-sib", "-emit-sibgen",
    "-emit-pcm", "-emit-imported-modules", "-typecheck", "-parse", "-dump-ast", "-dump-parse", "-dump-pcm", "-print-ast", "-scan-dependencies", "-index-file",
];
/// Commands that print the driver's jobs must name the selected toolchain.
/// A printed frontend invocation may be copied and run outside the build.
fn reports_jobs(flag: &str) -> bool {
    matches!(flag, "-v" | "-###" | "-driver-show-job-lifecycle" | "-driver-skip-execution") || flag.starts_with("-driver-print-")
}

/// Where Clang looks for headers no argument names.
const HEADER_ENV: &[&str] = &["CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH"];

/// The programs named `swift` or `swiftc` that forge runs, above this process,
/// and that may run forge again: a script on PATH that does is not run twice.
const UNDER_ENV: &str = "__FORGE_SWIFT_UNDER";

fn usage() -> &'static str {
    "usage: forge swiftc [--forge-mode=off|cache|forge] [--forge-explain] [--forge-frontend=SWIFTC]
                    [--forge-no-embed-ir] <swiftc arguments>

Runs swiftc with Forge's build store for objects, executables and libraries.
The native compiler produces unoptimized objects. Forge can compile optimized
ones (`-O`, `-Osize`, `-Ounchecked`) when asked. Everything after the Forge
options goes to swiftc unchanged.

  --forge-mode=MODE         cache: swiftc compiles, and the store keeps its objects
                            (the default); forge: swiftc writes the LLVM IR, Forge
                            compiles the objects and keeps them in the store,
                            swiftc's linker links; off: swiftc alone, untouched.
                            Default: FORGE_SWIFT, or cache
  --forge-explain           say on stderr what Forge compiled, what the store had,
                            and why swiftc compiled alone
  --forge-frontend=SWIFTC   the swiftc to run. Default: FORGE_SWIFT_BIN, or swiftc
                            on PATH (a mise shim is resolved to the swiftc it runs)
  --forge-no-embed-ir       leave Forge's IR out of the objects (`__DWARF,__forge_ir`,
                            which link-time optimization reads)
  --forge-help              this text

What Forge does not compile (a debug build, a construct it has no code for, a
flag it does not know), swiftc compiles alone. Help on swiftc: forge swiftc --help."
}

// dsymutil can still need the PCMs after the last frontend has exited.
// Keep a shared lease through the driver's link and debug-info phases.
#[cfg(unix)]
fn module_lease() -> Result<fs::File, String> {
    // A launcher can set CPATH after the driver starts.
    let dir = crate::store::forge_home().join("cache").join(crate::frontend_cache::SWIFT);
    crate::frontend_cache::lease(&dir).map_err(|e| format!("{}: {e}", dir.display()))
}

/// Only strip a separator after Forge options. Swift's own leading
/// separator can introduce a source file whose name starts with a dash.
fn parse_args(args: &[String]) -> Result<Args, String> {
    if args.first().is_some_and(|arg| arg == "--") {
        return Ok(Args { rest: args.to_vec(), ..Args::default() });
    }
    crate::ir_front_end::parse_args(args)
}

/// `forge swiftc`.
pub(crate) fn cmd(args: &[String]) -> i32 {
    if args.first().is_some_and(|a| a == "--forge-help") {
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
    // swiftc's code generation unless Forge's is asked for.
    let (from_env, note) = mode_from_env(MODE_ENV, Mode::Cache, std::env::var_os(MODE_ENV).as_deref());
    if let Some(note) = note {
        eprintln!("forge: note: {note}");
    }
    let mode = parsed.mode.unwrap_or(from_env);
    let say = Say { on: parsed.explain, command: "swiftc" };
    let asked = parsed.frontend.clone().or_else(|| env_var(BIN_ENV));
    let swiftc = match past_wrappers("swiftc", asked.map(PathBuf::from)) {
        Ok(swiftc) => swiftc,
        Err(e) => {
            eprintln!("forge: {e}");
            return 127;
        }
    };
    if let Some(status) = raw_invocation("swiftc", &swiftc, &parsed.rest) {
        return status;
    }
    if mode == Mode::Off {
        say.line(format_args!("mode off: swiftc runs alone"));
        let mut command = Command::new(swiftc);
        command.args(&parsed.rest);
        return run(command);
    }
    Build { swiftc: behind_shim("swiftc", &swiftc), mode, embed_ir: !parsed.no_embed_ir, say, args: &parsed.rest }.run()
}

/// The CLI decodes a non-Unicode invocation only to find this command
/// and its Forge options. Swift's arguments are an unchanged suffix of
/// argv. Let the selected tool interpret the original bytes itself. In
/// particular, two different byte sequences must never share a store key.
fn raw_invocation(name: &str, program: &Path, rest: &[String]) -> Option<i32> {
    if !rest.iter().any(|a| a.contains(char::REPLACEMENT_CHARACTER)) {
        return None;
    }
    let mut args = std::env::args_os().skip(1);
    if args.next()? != name {
        return None;
    }
    let skip = args.len().checked_sub(rest.len())?;
    let raw = args.skip(skip).collect::<Vec<_>>();
    if raw.iter().all(|arg| arg.to_str().is_some()) {
        return None;
    }
    let mut command = Command::new(program);
    command.args(raw);
    Some(run(command))
}

/// The `swift` or `swiftc` (`name`) to run: `asked`, or the first on PATH. One
/// that forge already runs above this process has led back to it (a script
/// named `swift` that runs `forge swift "$@"`): the next on PATH is taken, and
/// with none left nothing runs, rather than the two running each other for
/// ever. A compiler of a toolchain runs no forge, and what it runs starts anew.
fn past_wrappers(name: &str, asked: Option<PathBuf>) -> Result<PathBuf, String> {
    let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let mut under: Vec<PathBuf> = std::env::var_os(UNDER_ENV).map(|list| std::env::split_paths(&list).collect()).unwrap_or_default();
    let named = asked.unwrap_or_else(|| name.into());
    let path = (named.components().count() > 1).then(|| named.clone());
    let file = format!("{}{}", if path.is_some() { name.into() } else { named.to_string_lossy() }, std::env::consts::EXE_SUFFIX);
    let dirs = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&dirs).map(|dir| dir.join(&file)).filter(|path| is_program(path));
    let mut again = None;
    let found = path.into_iter().chain(on_path).find(|path| {
        let first = !under.contains(&real(path));
        if !first {
            again.get_or_insert_with(|| path.clone());
        }
        first
    });
    let found = match (found, again) {
        (Some(found), _) => found,
        // Not there: running it says so.
        (None, None) => return Ok(named),
        (None, Some(again)) => {
            return Err(format!(
                "{} runs `forge {name}` again, and PATH has no other {name}: name the one to run with --forge-frontend or {BIN_ENV}",
                again.display()
            ));
        }
    };
    let program = real(&behind_shim(name, &found));
    let launcher = cfg!(target_os = "macos") && program.parent() == Some(Path::new("/usr/bin"));
    if launcher || program.file_stem().is_some_and(|file| file == "swift-frontend" || file == "swift-driver") {
        under.clear();
    } else {
        under.push(real(&found));
    }
    // SAFETY: nothing else runs in this process yet.
    match std::env::join_paths(&under) {
        Ok(list) if !under.is_empty() => unsafe { std::env::set_var(UNDER_ENV, list) },
        Ok(_) => unsafe { std::env::remove_var(UNDER_ENV) },
        Err(e) => return Err(format!("{}: {e}", found.display())),
    }
    Ok(found)
}

/// The program behind `path`, when that is a mise shim.
fn behind_shim(name: &str, path: &Path) -> PathBuf {
    path.to_str().map_or_else(|| path.to_path_buf(), |path| program(name, Some(path)))
}

fn is_program(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    path.is_file()
}

// ------------------------------------------------------ the swiftc command

/// What the swiftc command makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `-c`: the objects.
    Objects,
    /// An executable, or a dynamic library.
    Image,
    /// `-emit-library -static`.
    Archive,
}

/// Options followed by a value, which change nothing of what Forge does: the
/// plan, or the IR, has their effect.
const WITH_VALUE: &[&str] = &[
    "-o",
    "-module-name",
    "-target",
    "-target-cpu",
    "-sdk",
    "-resource-dir",
    "-D",
    "-swift-version",
    "-language-mode",
    "-L",
    "-framework",
    "-Xlinker",
    "-Xclang-linker",
    "-import-objc-header",
    "-module-cache-path",
    "-module-link-name",
    "-package-name",
    "-enable-upcoming-feature",
    "-j",
    "-driver-filelist-threshold",
];

/// The same, for options alone.
const PLAIN: &[&str] = &[
    "-O",
    "-Osize",
    "-Ounchecked",
    "-Onone",
    "-c",
    "-emit-object",
    "-emit-executable",
    "-emit-library",
    "-static",
    "-parse-as-library",
    "-wmo",
    "-whole-module-optimization",
    "-no-whole-module-optimization",
    "-gnone",
    "-suppress-warnings",
    "-warnings-as-errors",
    "-no-warnings-as-errors",
    "-color-diagnostics",
    "-no-color-diagnostics",
    "-application-extension",
    "-enable-testing",
    "-enable-library-evolution",
    "-remove-runtime-asserts",
    "-enable-bare-slash-regex",
    "-enforce-exclusivity=checked",
    "-enforce-exclusivity=unchecked",
    "-link-objc-runtime",
    "-no-link-objc-runtime",
    "-toolchain-stdlib-rpath",
    "-no-toolchain-stdlib-rpath",
    "-disable-bridging-pch",
];

/// Options that leave the units to swiftc, and why. The store can keep what
/// swiftc makes of them.
const SWIFTC_ONLY: &[(&str, &str)] = &[
    ("-g", "the debug information swiftc writes (-g)"),
    ("-gline-tables-only", "the debug information swiftc writes (-gline-tables-only)"),
    ("-gdwarf-types", "the debug information swiftc writes (-gdwarf-types)"),
];

/// The same, for options followed by a value.
const SWIFTC_ONLY_WITH_VALUE: &[(&str, &str)] =
    &[("-Xllvm", "an option of LLVM's (-Xllvm)"), ("-enable-experimental-feature", "an experimental feature (-enable-experimental-feature)")];

/// Options followed by a value that give the compiler files no key has.
const UNMODELED: &[&str] = &["-F", "-Fsystem", "-Xcc"];

/// Files swiftc links rather than compiles.
fn is_link_input(arg: &str) -> bool {
    [".o", ".a", ".dylib", ".tbd", ".so"].iter().any(|ext| arg.ends_with(ext))
}

/// What `forge swiftc` makes of swiftc's arguments.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    kind: Kind,
    /// The level Forge compiles at: the one swiftc asks of LLVM.
    level: (u8, OptSize),
    sources: Vec<String>,
    /// Native C++ interoperability module search paths.
    includes: Vec<String>,
    /// Explicit standard library and shim search root on Linux.
    resources: Option<String>,
    /// Explicit Linux SDK, including Clang's implicit module search paths.
    sysroot: Option<String>,
    /// The directories of the host's headers, for Linux without such an SDK.
    host: Vec<PathBuf>,
    /// `-import-objc-header`.
    header: Option<String>,
    /// How many frontends run at once: `-j`, or one, as swiftc does.
    jobs: usize,
    /// A linked image also needs a debug companion on Apple platforms.
    debug: bool,
    /// The native frontend must emit bitcode for the LTO linker.
    bitcode: bool,
    /// Only single-object WMO jobs can own a module's supplementary files.
    auxiliary: bool,
    /// Argument of -o for a single named WMO object with no side outputs.
    named_wmo_output: Option<usize>,
    /// Why the store does not keep the objects, if it does not.
    no_store: Option<String>,
    /// Why Forge does not compile the units, if it does not.
    no_forge: Option<String>,
}

impl Plan {
    /// The plan for `args`, or why swiftc runs alone.
    fn of(args: &[String]) -> Result<Plan, String> {
        Self::read(args, false)
    }

    /// The driver owns the job schedule. Only a recognized link can
    /// discard its private output directory from the frontend key.
    #[cfg(unix)]
    fn driver_link(args: &[String]) -> bool {
        !args.iter().any(|a| a.starts_with('@'))
            && Self::read(args, true).is_ok_and(|p| p.kind == Kind::Image && !p.auxiliary && p.no_forge.is_none() && p.no_store.is_none())
    }

    fn read(args: &[String], driver: bool) -> Result<Plan, String> {
        let mut plan = Plan {
            kind: Kind::Image,
            level: (0, OptSize::None),
            sources: Vec::new(),
            includes: Vec::new(),
            resources: None,
            sysroot: None,
            host: Vec::new(),
            header: None,
            jobs: 1,
            debug: false,
            bitcode: false,
            auxiliary: false,
            named_wmo_output: None,
            no_store: None,
            no_forge: None,
        };
        let (mut objects, mut library, mut is_static, mut link_input) = (false, false, false, None);
        let mut linux = cfg!(target_os = "linux");
        let mut cxx = false;
        let mut whole = false;
        let mut named = false;
        let mut module = false;
        let mut i = 0;
        while let Some(arg) = args.get(i) {
            i += 1;
            let a = arg.as_str();
            if !a.starts_with('-') {
                match a {
                    _ if a.starts_with('@') => plan.sources.extend(outputs::response_sources(a)?),
                    _ if a.ends_with(".swift") => plan.sources.push(arg.clone()),
                    _ if is_link_input(a) => link_input = Some(a),
                    _ => return Err(format!("{a}: neither a .swift file nor one to link")),
                }
                continue;
            }
            let mut value = || {
                i += 1;
                args.get(i - 1).ok_or_else(|| format!("{a} needs a value"))
            };
            if driver {
                match a {
                    "-num-threads" => {
                        jobs(value()?)?;
                        continue;
                    }
                    "-incremental" | "-enable-batch-mode" | "-disable-batch-mode" => continue,
                    _ => {}
                }
            }
            if a == "-incremental" {
                return Err("swiftc selects the dirty files of an incremental build".into());
            }
            if matches!(a, "-emit-module" | "-emit-module-interface" | "-emit-dependencies" | "-serialize-diagnostics"
                | "-emit-module-path" | "-emit-module-interface-path" | "-emit-private-module-interface-path" | "-emit-objc-header-path") {
                if a.ends_with("-path") {
                    value()?;
                }
                module |= a.starts_with("-emit-module");
                plan.auxiliary = true;
            } else if WITH_VALUE.contains(&a) {
                let value = value()?;
                match a {
                    "-o" if value == "-" || value.starts_with("/dev/") => return Err(format!("an output that is no file ({value})")),
                    "-o" => plan.named_wmo_output = Some(i - 1),
                    "-module-name" => named = !value.is_empty(),
                    "-target" => linux = linux_target(value),
                    "-resource-dir" => plan.resources = Some(value.clone()),
                    "-sdk" => plan.sysroot = Some(value.clone()),
                    "-import-objc-header" => plan.header = Some(value.clone()),
                    "-j" => plan.jobs = jobs(value)?,
                    _ => {}
                }
            } else if PLAIN.contains(&a) {
                match a {
                    "-wmo" | "-whole-module-optimization" => whole = true,
                    "-no-whole-module-optimization" => whole = false,
                    "-O" | "-Ounchecked" => plan.level = (3, OptSize::None),
                    "-Osize" => plan.level = (2, OptSize::Size),
                    "-Onone" => plan.level = (0, OptSize::None),
                    "-gnone" => plan.debug = false,
                    "-c" | "-emit-object" => (objects, library) = (true, false),
                    "-emit-library" => (objects, library) = (false, true),
                    "-emit-executable" => (objects, library) = (false, false),
                    "-static" => is_static = true,
                    _ => {}
                }
            } else if a == "-cxx-interoperability-mode=default" {
                cxx = true;
                plan.no_forge.get_or_insert_with(|| "C++ interoperability".into());
            } else if let Some(dir) = a.strip_prefix("-I") {
                plan.includes.push(if dir.is_empty() { value()?.clone() } else { dir.into() });
            } else if matches!(a, "-lto=llvm-full" | "-lto=llvm-thin") {
                plan.bitcode = true;
                plan.no_forge.get_or_insert_with(|| "the bitcode swiftc writes for LTO".into());
            } else if let Some((_, why)) = SWIFTC_ONLY.iter().find(|(flag, _)| *flag == a) {
                plan.debug |= matches!(a, "-g" | "-gline-tables-only" | "-gdwarf-types");
                plan.no_forge.get_or_insert_with(|| why.to_string());
            } else if let Some((_, why)) = SWIFTC_ONLY_WITH_VALUE.iter().find(|(flag, _)| *flag == a) {
                value()?;
                plan.no_forge.get_or_insert_with(|| why.to_string());
            } else if UNMODELED.contains(&a) {
                let v = value()?;
                if a == "-Xcc" && ["-D", "-U"].iter().any(|prefix| v.strip_prefix(prefix).is_some_and(|s| !s.is_empty())) && !untracked_definition(v) {
                    // A joined macro definition or cancellation is already
                    // part of the frontend arguments. It opens no flag file.
                    continue;
                }
                plan.no_store.get_or_insert_with(|| format!("{a} gives the compiler files that are not in the key"));
            } else if a.len() > 2 && a.starts_with("-F") {
                plan.no_store.get_or_insert_with(|| format!("{a} gives the compiler files that are not in the key"));
            } else if let Some(n) = a.strip_prefix("-j") {
                plan.jobs = jobs(n)?;
            } else if (a.len() > 2 && ["-D", "-L", "-l"].iter().any(|p| a.starts_with(p))) || a.starts_with("-strict-concurrency=") {
            } else {
                return Err(format!("Forge does not know {a}"));
            }
        }
        if !linux || plan.sysroot.as_deref() == Some("/") {
            plan.sysroot = None;
        }
        if linux && plan.sysroot.is_none() {
            plan.host = headers::host(cxx);
        }
        if plan.resources.is_some() && !linux {
            return Err("a custom resource directory outside Linux".into());
        }
        if plan.auxiliary && (!whole || module && !objects && !library && !args.iter().any(|a| a == "-emit-executable")) {
            return Err(if module {
                "Forge does not know -emit-module outside an object-producing WMO build"
            } else {
                "swiftc schedules the supplementary outputs"
            }.into());
        }
        if plan.level.0 == 0 {
            plan.no_forge.get_or_insert_with(|| "an unoptimized build".into());
        }
        if !cxx && !plan.includes.is_empty() {
            plan.no_store.get_or_insert_with(|| "-I gives the compiler files that are not in the key".into());
        }
        if plan.sources.is_empty() {
            return Err("no .swift file".into());
        }
        plan.kind = match (objects, library && is_static) {
            (true, _) => Kind::Objects,
            (_, true) => Kind::Archive,
            _ => Kind::Image,
        };
        if let (Kind::Objects, Some(file)) = (plan.kind, link_input) {
            return Err(format!("{file} with -c"));
        }
        if !whole || !named || plan.kind != Kind::Objects || plan.auxiliary || plan.no_forge.is_some() || args.iter().filter(|a| *a == "-o").count() != 1 {
            plan.named_wmo_output = None;
        }
        Ok(plan)
    }
}

fn jobs(n: &str) -> Result<usize, String> {
    n.parse::<usize>().map(|n| n.clamp(1, CHILDREN)).map_err(|_| format!("-j {n}"))
}

// -------------------------------------------------------- swiftc's own plan

/// One frontend command of the plan, which writes one object.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Unit {
    /// The command, without `-o` and its value.
    argv: Vec<String>,
    /// Where the plan writes the object.
    planned: String,
    /// The source the object is of, or the module, for the messages.
    label: String,
    /// Separate module emission and interface checks for this WMO job.
    after: Vec<Vec<String>>,
}

/// The commands `swiftc -###` prints.
#[derive(Debug, PartialEq, Eq)]
struct Commands {
    units: Vec<Unit>,
    autolink: Option<autolink::Autolink>,
    link: Option<Vec<String>>,
}

impl Commands {
    /// Reads them, or says what is in them that Forge does not run itself.
    fn read(text: &str, plan: &Plan) -> Result<Commands, String> {
        let mut jobs = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|line| words(line).ok_or("a command of swiftc's plan that Forge cannot read"))
            .collect::<Result<Vec<_>, _>>()?;
        let autolink = autolink::Autolink::take(&mut jobs, plan)?;
        let jobs = jobs.into_iter().map(outputs::expand).collect::<Result<_, _>>()?;
        let mut commands = Self::validate(jobs, plan)?;
        if let Some(job) = &autolink {
            job.check(&commands.units, commands.link.as_deref())?;
        }
        commands.autolink = autolink;
        Ok(commands)
    }

    /// The same checks on discovery and replay. No job may still need a
    /// temporary list or other input created by the original invocation.
    fn validate(jobs: Vec<Vec<String>>, plan: &Plan) -> Result<Commands, String> {
        let mut commands = Commands { units: Vec::new(), autolink: None, link: None };
        for argv in jobs {
            if argv.is_empty() || argv.iter().enumerate().any(|(i, a)| a.starts_with('@') && argv[i.saturating_sub(1)] != "-Xlinker") {
                return Err("a response file in swiftc's plan".into());
            }
            let name = Path::new(&argv[0]).file_name().and_then(OsStr::to_str).unwrap_or("");
            if commands.link.is_some() {
                return Err(format!("swiftc also runs {name} after the link"));
            }
            if argv.get(1).is_some_and(|a| a == "-frontend") {
                if plan.auxiliary && matches!(argv.get(2).map(String::as_str), Some("-emit-module" | "-typecheck-module-from-interface")) {
                    let [unit] = &mut commands.units[..] else { return Err("no single WMO job for the module".into()) };
                    unit.follow(argv, plan)?;
                } else {
                    commands.units.push(Unit::of(argv, plan)?);
                }
                continue;
            }
            match (plan.kind, name) {
                (Kind::Image, "clang") | (Kind::Archive, "libtool") => commands.link = Some(argv),
                _ => return Err(format!("swiftc also runs {name}")),
            }
        }
        if commands.units.is_empty() || commands.link.is_some() == (plan.kind == Kind::Objects) {
            return Err("swiftc's plan is not one Forge knows".into());
        }
        if let Some(link) = &commands.link
            && let Some(unit) = commands.units.iter().find(|u| link.iter().filter(|a| **a == u.planned).count() != 1)
        {
            return Err(format!("swiftc's link does not take the object of {} once", unit.label));
        }
        let first = &commands.units[0];
        if commands.units.iter().skip(1).any(|unit| unit.argv[0] != first.argv[0]
            || unit.option("-sdk") != first.option("-sdk") || unit.option("-target") != first.option("-target")) {
            return Err("different compilers, SDKs or targets in one Swift plan".into());
        }
        if plan.auxiliary {
            let [unit] = &commands.units[..] else { return Err("several WMO jobs for supplementary outputs".into()) };
            unit.check_outputs(plan)?;
        }
        Ok(commands)
    }
}

impl Unit {
    fn linux(&self) -> bool {
        self.option("-target").is_some_and(linux_target)
    }

    fn of(mut argv: Vec<String>, plan: &Plan) -> Result<Unit, String> {
        if argv.get(2).is_none_or(|a| a != emission(plan, false).0) {
            return Err(format!("swiftc also runs its frontend with {}", argv.get(2).map_or("nothing", String::as_str)));
        }
        // What else the frontend would write, or read from a file swiftc
        // writes for it.
        const OTHERS: &[&str] = &["-filelist", "-primary-filelist", "-output-filelist", "-supplementary-output-file-map", "-num-threads", "-import-pch"];
        const OTHER_KINDS: &[&str] = &["-emit-", "-serialize-diagnostics", "-index-", "-save-optimization-record", "-cache-", "-pch-"];
        if let Some(a) = argv[3..]
            .iter()
            .find(|a| OTHERS.contains(&a.as_str()) || OTHER_KINDS.iter().any(|p| a.starts_with(p)) && !(plan.auxiliary && outputs::output_flag(a)))
        {
            return Err(format!("swiftc gives its frontend {a}"));
        }
        let mut at = argv.iter().enumerate().filter(|(_, a)| *a == "-o").map(|(i, _)| i);
        let (Some(o), None) = (at.next(), at.next()) else { return Err("swiftc's frontend writes several objects".into()) };
        if o + 1 >= argv.len() {
            return Err("swiftc's plan has -o without a file".into());
        }
        let planned = argv.remove(o + 1);
        argv.remove(o);
        let primary: Vec<&String> = argv.iter().zip(&argv[1..]).filter(|(a, _)| *a == "-primary-file").map(|(_, file)| file).collect();
        let label = match primary[..] {
            [] => argv.iter().zip(&argv[1..]).find(|(a, _)| *a == "-module-name").map_or(planned.clone(), |(_, name)| format!("module {name}")),
            [file] => file.clone(),
            _ => return Err("swiftc's frontend compiles several files at once".into()),
        };
        let mut sources = argv.iter().filter(|a| a.ends_with(".swift"));
        for source in &plan.sources {
            if sources.next() != Some(source) {
                return Err(format!("swiftc's frontend does not read {source} in input order"));
            }
        }
        if sources.next().is_some() {
            return Err("untracked source in swiftc's plan".into());
        }
        Ok(Unit { argv, planned, label, after: Vec::new() })
    }

    /// The value of an option of the command.
    fn option(&self, name: &str) -> Option<&str> {
        self.argv.iter().zip(&self.argv[1..]).find(|(a, _)| *a == name).map(|(_, value)| value.as_str())
    }

    /// Emit the requested object, bitcode or IR at `out`, and record the
    /// frontend's input files at `deps`.
    fn command(&self, emit: &str, out: &Path, deps: &Path) -> Command {
        let mut command = Command::new(&self.argv[0]);
        command.arg(&self.argv[1]).arg(emit).args(&self.argv[3..]);
        command.arg("-emit-dependencies-path").arg(deps);
        command.arg("-o").arg(out);
        command
    }
}

/// The words of a line of `swiftc -###`, which quotes as a shell reads:
/// `None` for what it does not write, or a line that is part of a command.
pub(crate) fn words(line: &str) -> Option<Vec<String>> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match c {
            ' ' => words.extend(word.take()),
            '\'' => {
                let word = word.get_or_insert_with(String::new);
                loop {
                    match chars.next()? {
                        '\'' => break,
                        c => word.push(c),
                    }
                }
            }
            '\\' => word.get_or_insert_with(String::new).push(chars.next()?),
            '"' | '`' | '$' => return None,
            c => word.get_or_insert_with(String::new).push(c),
        }
    }
    words.extend(word);
    (!words.is_empty()).then_some(words)
}

// --------------------------------------------------- the files of the units

/// The most headers a key reads.
const MAX_HEADERS: usize = 10_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SearchKind {
    Includes,
    Package,
    Resources,
    Sysroot,
}

enum SearchEntry {
    Link(String),
    Missing,
    Directory,
    File(Vec<u8>),
}

/// A module search path depends on absent files as well as files in
/// the dependency list. Visit the complete tree, with bounded work and
/// without following symlinks or reading special files.
fn search_tree(search: &[PathBuf], mut count: usize, kind: SearchKind, mut visit: impl FnMut(&Path, SearchEntry) -> Result<(), String>) -> Result<(), String> {
    // A Swift Linux distribution includes the standard library binaries.
    let mut budget = if matches!(kind, SearchKind::Resources | SearchKind::Sysroot) { 256 << 20 } else { 64 << 20 };
    for dir in search {
        // SwiftPM links sibling C targets into Products while compiling
        // Swift. Never accept these as implicit dependencies: only the
        // individual files hashed below count as known when checking .d.
        let products = kind == SearchKind::Package
            && dir.parent().is_some_and(|p| p.ends_with("Products"))
            && dir.file_name().and_then(OsStr::to_str).is_some_and(|n| n.starts_with("Release-linux-"));
        let mut todo = vec![dir.clone()];
        while let Some(path) = todo.pop() {
            if products && path.parent() == Some(dir) && path.extension().is_some_and(|e| e == "o" || e == "a") {
                continue;
            }
            count += 1;
            if count > MAX_HEADERS {
                return Err("too many Swift search path entries".into());
            }
            let fail = |e| format!("{}: {e}", path.display());
            let meta = match fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound && path == *dir => {
                    visit(&path, SearchEntry::Missing)?;
                    continue;
                }
                Err(e) => return Err(fail(e)),
            };
            if meta.is_dir() {
                visit(&path, SearchEntry::Directory)?;
                let entries = fs::read_dir(&path).map_err(fail)?;
                let mut entries = entries.take(MAX_HEADERS - count + 1).map(|e| Ok(e?.path())).collect::<io::Result<Vec<_>>>().map_err(fail)?;
                if entries.len() > MAX_HEADERS - count {
                    return Err("too many Swift search path entries".into());
                }
                entries.sort_unstable();
                todo.extend(entries);
            } else if meta.is_symlink() && kind == SearchKind::Sysroot {
                // A Linux SDK can have relative aliases between its own
                // include directories. Record both names without traversing
                // a link. The ordinary walk hashes the destination itself.
                let link = fs::read_link(&path).map_err(fail)?;
                let target = path.canonicalize().map_err(fail)?;
                if link.is_absolute() || !target.starts_with(dir) {
                    return Err(format!("link outside the Swift sysroot: {}", path.display()));
                }
                let mut h = Hasher::derive_key("forge swift sysroot link");
                h.field(link.as_os_str().as_encoded_bytes());
                h.field(target.as_os_str().as_encoded_bytes());
                visit(&path, SearchEntry::Link(h.hex()))?;
            } else if meta.is_file() && meta.len() <= budget {
                use std::io::Read as _;
                let mut bytes = Vec::new();
                fs::File::open(&path).and_then(|f| f.take(budget + 1).read_to_end(&mut bytes)).map_err(fail)?;
                budget = budget.checked_sub(bytes.len() as u64).ok_or("Swift search path changed during the scan")?;
                visit(&path, SearchEntry::File(bytes))?;
            } else {
                return Err(format!("untracked Swift search path entry: {}", path.display()));
            }
        }
    }
    Ok(())
}

/// A cross SDK can have no Apple SDK manifest and live outside the
/// compiler installation. Snapshot the whole SDK for implicit Clang
/// imports, or the Swift module and shim trees of a standalone resource
/// directory. No part of the sysroot becomes trusted.
fn linux_resources(root: Option<&Path>, sysroot: Option<&Path>) -> Result<BTreeMap<PathBuf, Option<String>>, String> {
    let mut files = BTreeMap::new();
    let (dirs, kind) = if let Some(sdk) = sysroot {
        let real = sdk.canonicalize().map_err(|e| format!("{}: {e}", sdk.display()))?;
        if real.parent().is_none() || root.is_some_and(|path| path != sdk.join("usr/lib/swift")) {
            return Err("untracked Linux Swift sysroot".into());
        }
        (vec![real], SearchKind::Sysroot)
    } else if let Some(root) = root {
        (vec![root.join("linux"), root.join("shims")], SearchKind::Resources)
    } else {
        return Ok(files);
    };
    search_tree(&dirs, 0, kind, |path, entry| {
        let digest = match entry {
            SearchEntry::Link(digest) => Some(format!("link-{digest}")),
            SearchEntry::Missing => None,
            SearchEntry::Directory => Some("directory".into()),
            SearchEntry::File(bytes) => Some(hash::hex_of(&bytes)),
        };
        files.insert(path.to_path_buf(), digest);
        Ok(())
    })?;
    Ok(files)
}

/// Every file the units read that is not swiftc's or the SDK's, with the
/// digest of its contents, or `None` where there is no file: the sources, the
/// bridging header, and what it includes between quotes, transitively.
#[cfg(any(unix, test))]
fn files_of(plan: &Plan, cwd: &Path) -> Result<BTreeMap<PathBuf, Option<String>>, String> {
    files_with(plan, &plan.host, cwd)
}

/// The same, with the directories of the host's headers in `host`.
fn files_with(plan: &Plan, host: &[PathBuf], cwd: &Path) -> Result<BTreeMap<PathBuf, Option<String>>, String> {
    let root = plan.resources.as_ref().map(|dir| cwd.join(dir));
    let sysroot = plan.sysroot.as_ref().map(|dir| cwd.join(dir));
    let mut files = linux_resources(root.as_deref(), sysroot.as_deref())?;
    // Clang's system headers are not in the dependency file.
    let mut count = 0;
    for dir in headers::present(host)? {
        let mut h = Hasher::derive_key("forge swift host headers");
        headers::key_tree(&mut h, &dir, &mut count).map_err(|e| format!("{}: {e}", dir.display()))?;
        files.insert(dir, Some(h.hex()));
    }
    for source in &plan.sources {
        let bytes = fs::read(cwd.join(source)).map_err(|e| format!("{source}: {e}"))?;
        files.insert(cwd.join(source), Some(hash::hex_of(&bytes)));
    }
    if !plan.includes.is_empty() {
        let dirs: Vec<_> = plan.includes.iter().map(|name| cwd.join(name)).collect();
        if dirs.iter().any(|dir| dir.canonicalize().is_ok_and(|root| cwd.starts_with(root))) {
            return Err("-I includes the working directory".into());
        }
        search_tree(&dirs, files.len(), SearchKind::Includes, |path, entry| {
            let value = match entry {
                SearchEntry::Link(_) => return Err(format!("symlink in Swift include path: {}", path.display())),
                SearchEntry::Missing => None,
                SearchEntry::Directory => Some("directory".into()),
                SearchEntry::File(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    if quoted_includes(&text)?.iter().any(|name| headers::leaves(name)) || headers::map_leaves(path, &text)? {
                        return Err(format!("an include can leave {}", path.display()));
                    }
                    Some(hash::hex_of(&bytes))
                }
            };
            files.insert(path.to_path_buf(), value);
            Ok(())
        })?;
    }
    let Some(header) = &plan.header else { return Ok(files) };
    if !header.ends_with(".h") {
        return Err(format!("{header} is no .h file"));
    }
    let mut todo = vec![cwd.join(header)];
    while let Some(path) = todo.pop() {
        if files.contains_key(&path) {
            continue;
        }
        if files.len() >= MAX_HEADERS {
            return Err(format!("the bridging header includes more than {MAX_HEADERS} files"));
        }
        if outputs::special(&path) {
            return Err(format!("non-regular header: {}", path.display()));
        }
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            // Not next to the file that includes it: one of the SDK's, until
            // a file of that name is there.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                files.insert(path, None);
                continue;
            }
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let dir = path.parent().unwrap_or(Path::new("/"));
        for name in ["module.modulemap", "module.map", "module.private.modulemap"] {
            if dir.join(name).exists() {
                return Err(format!("{} can make a module of {}", dir.join(name).display(), path.display()));
            }
        }
        let text = String::from_utf8_lossy(&bytes);
        for file in quoted_includes(&text).map_err(|why| format!("{}: {why}", path.display()))? {
            todo.push(dir.join(file));
        }
        files.insert(path, Some(hash::hex_of(&bytes)));
    }
    Ok(files)
}

/// A diagnostic-free compile can still depend on the clock, the time of
/// a header, or a failed file lookup that leaves no dependency record.
fn context_macro(text: &str) -> Option<&'static str> {
    ["__TIMESTAMP__", "__TIME__", "__DATE__", "__has_include", "__has_embed"].into_iter().find(|name| text.contains(name))
}

// A macro can manufacture a clock macro or a file query on expansion.
// Account for both the digraph and the trigraph spellings of '#'.
fn token_paste(text: &str) -> bool {
    ["##", "%:%:", "??=??=", "??=#", "#??="].into_iter().any(|pair| text.contains(pair))
}

fn untracked_definition(value: &str) -> bool {
    context_macro(value).is_some() || token_paste(value)
}

fn pasting_header(lines: &str) -> bool {
    // A block comment can continue a definition across physical lines.
    token_paste(lines) && lines.lines().any(|line| (line.contains("define") || line.contains("*/")) && token_paste(line))
}

/// The files a C header includes between quotes. A name that only the
/// preprocessor knows leaves them unknown, and so does a question about files,
/// wherever it is: a macro can ask it for a line that does not look like it.
fn quoted_includes(text: &str) -> Result<Vec<String>, String> {
    let text = headers::joined_lines(text);
    if let Some(name) = context_macro(&text) {
        return Err(format!("{name} depends on inputs outside the key"));
    }
    if pasting_header(&text) {
        return Err("a pasted token can depend on inputs outside the key".into());
    }
    let mut files = headers::included(&text)?;
    // The directories of the search are in the key, not what is around them.
    if let Some((name, _)) = files.iter().find(|(name, searched)| *searched && headers::leaves(name)) {
        return Err(format!("<{name}> can leave the header search path"));
    }
    files.retain(|(_, searched)| !searched);
    Ok(files.into_iter().map(|(name, _)| name).collect())
}

/// `<toolchain>` of `<toolchain>/usr/bin/swift-frontend`. What is in it is
/// swiftc's, so nothing else may count as one: not the home directory of a
/// `~/bin/swift-frontend`.
fn toolchain_of(frontend: &Path) -> Option<&Path> {
    let root = frontend.parent().filter(|bin| bin.ends_with("usr/bin"))?.ancestors().nth(2)?;
    root.parent().is_some().then_some(root)
}

fn linux_target(target: &str) -> bool {
    target.split('-').nth(2) == Some("linux")
}

/// A prefix is useful for finding tools but is not a trusted dependency
/// root. In particular /usr/bin/swift-frontend does not own every file in /.
fn swift_prefix(frontend: &Path) -> Option<&Path> {
    let bin = frontend.parent().filter(|dir| dir.ends_with("bin"))?;
    let prefix = bin.parent()?;
    (toolchain_of(frontend).is_some() || prefix.join("lib/swift").is_dir()).then_some(prefix)
}

/// The files a dependency file the frontend writes names.
pub(crate) fn dependencies(text: &str) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for line in text.lines() {
        let Some((_, rest)) = line.split_once(" : ").or_else(|| line.split_once(": ")) else { continue };
        let mut file = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            match c {
                '\\' => file.extend(chars.next()),
                '$' => file.extend(chars.next()),
                ' ' => files.push(std::mem::take(&mut file)),
                c => file.push(c),
            }
        }
        files.push(file);
    }
    files.into_iter().filter(|f| !f.is_empty()).map(PathBuf::from).collect()
}

/// Puts in a key what compiles: the frontend, the SDK, and the environment the
/// frontend reads, but [`HEADER_ENV`]. Gives the directories whose files these
/// stand for.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn key_the_compiler(h: &mut Hasher, frontend: &Path, sdk: &Path) -> Result<Vec<PathBuf>, String> {
    compiler_roots(h, frontend, Some(sdk), false)
}

fn compiler_roots(h: &mut Hasher, frontend: &Path, sdk: Option<&Path>, linux: bool) -> Result<Vec<PathBuf>, String> {
    let frontend = frontend.canonicalize().map_err(|e| format!("{}: {e}", frontend.display()))?;
    h.field(program_digest(&frontend).ok_or_else(|| format!("no digest of {}", frontend.display()))?);
    let mut roots = Vec::new();
    if linux {
        let prefix = swift_prefix(&frontend).ok_or("no Swift installation next to the frontend")?;
        h.field("linux-v1");
        h.field(prefix.as_os_str().as_encoded_bytes());
        // A Linux sysroot need not have an SDK manifest. It can even be
        // the host root. Only the toolchain resources are implicit.
        for dir in ["lib/swift", "lib/swift_static", "lib/clang"] {
            roots.push(prefix.join(dir));
        }
        if let Some(sdk) = sdk {
            let path = sdk.canonicalize().map_err(|e| format!("{}: {e}", sdk.display()))?;
            h.field(path.as_os_str().as_encoded_bytes());
        }
    } else {
        let toolchain = toolchain_of(&frontend).ok_or("swiftc is in no toolchain (DIR/usr/bin/swift-frontend)")?;
        roots.push(toolchain.to_path_buf());
        let sdk = sdk.ok_or("swiftc names no SDK: its files are not in the key")?;
        // The SDK's version, and the build of it.
        h.field(sdk.as_os_str().as_encoded_bytes());
        let settings = sdk.join("SDKSettings.json");
        h.field(hash::hex_of(&fs::read(&settings).map_err(|e| format!("{}: {e}", settings.display()))?));
        h.field(hash::hex_of(&fs::read(sdk.join("System/Library/CoreServices/SystemVersion.plist")).unwrap_or_default()));
        let sdk = sdk.canonicalize().map_err(|e| format!("{}: {e}", sdk.display()))?;
        // Xcode has the macros of the SDK, and XCTest, next to it.
        if let Some(platform) = sdk.ancestors().find(|dir| dir.extension().is_some_and(|e| e == "platform"))
            && let Ok(version) = fs::read(platform.join("version.plist"))
        {
            h.field(hash::hex_of(&version));
            roots.push(platform.to_path_buf());
        }
        roots.push(sdk);
    }
    let mut env: Vec<_> = std::env::vars_os()
        .filter(|(name, _)| name.to_str().is_some_and(|name| SWIFT_ENV.contains(&name) || name.starts_with("SWIFT")))
        .collect();
    env.sort_unstable();
    for (name, value) in env {
        h.field(name.as_encoded_bytes());
        h.field(value.as_encoded_bytes());
    }
    h.field([0]);
    Ok(roots)
}

/// What the keys of the units of a build have in common.
struct Keys {
    cwd: PathBuf,
    /// The digest of it all.
    common: String,
    /// The files the units read, with the digests of their contents.
    files: BTreeMap<PathBuf, Option<String>>,
    /// The directories of the host's headers among them.
    host: Vec<PathBuf>,
    /// Where the files of swiftc and of the SDK are.
    roots: Vec<PathBuf>,
}

impl Keys {
    fn of(&self, unit: &Unit) -> String {
        let mut h = Hasher::derive_key("forge store v2 forge swiftc");
        h.field(&self.common);
        for job in std::iter::once(&unit.argv).chain(&unit.after) {
            h.field(job.len().to_le_bytes());
            for arg in job {
                h.field(arg);
            }
        }
        if unit.option("-emit-dependencies-path").is_some() {
            h.field(&unit.planned);
        }
        h.hex()
    }

    /// Why an object compiled since the files were read is not the one of its
    /// key, if it is not: a file changed in the meantime.
    fn changed(&self, plan: &Plan) -> Option<String> {
        match files_with(plan, &self.host, &self.cwd) {
            Ok(files) if files == self.files => None,
            Ok(_) => Some("a file changed while it compiled".into()),
            Err(why) => Some(why),
        }
    }

    /// The first file the frontend says it read (the dependency file `deps`)
    /// that is not in the key, nor swiftc's, nor the SDK's.
    fn unknown(&self, deps: &Path) -> Result<(), String> {
        let text = fs::read_to_string(deps).map_err(|e| format!("the files the frontend read: {e}"))?;
        let read = dependencies(&text);
        if read.is_empty() {
            return Err("the frontend does not say which files it read".into());
        }
        let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let known: std::collections::BTreeSet<PathBuf> = self.files.keys().map(|f| real(f)).collect();
        match read.iter().map(|f| real(&self.cwd.join(f))).find(|f| !known.contains(f) && !self.roots.iter().any(|root| f.starts_with(root))) {
            Some(file) => Err(format!("it reads {}, which is not in the key", file.display())),
            None => Ok(()),
        }
    }
}

// -------------------------------------------------------------- the build

struct Discovery {
    commands: Commands,
    version: Result<String, String>,
    diagnostics: Vec<u8>,
    early: Option<FirstCompilation>,
    cold_link: bool,
}

/// Frontends of a new store can run while the compiler binaries are
/// being fingerprinted. Keep their results private until the regular
/// keys are available and all the sampled inputs still agree.
#[cfg_attr(not(unix), allow(dead_code))]
struct FirstCompilation {
    files: BTreeMap<PathBuf, Option<String>>,
    tools: String,
    results: Vec<io::Result<Ran>>,
}

struct Pass {
    forge: bool,
    ready: Option<Vec<io::Result<Ran>>>,
}

fn emission(plan: &Plan, forge: bool) -> (&'static str, &'static str) {
    if plan.bitcode {
        ("-emit-bc", "fresh.bc")
    } else if forge {
        ("-emit-ir", "ll")
    } else {
        ("-c", "fresh.o")
    }
}

fn frontends(build: &Build<'_>, plan: &Plan, units: &[Unit], todo: &[usize], dir: &Path, forge: bool) -> Vec<io::Result<Ran>> {
    #[cfg(target_os = "macos")]
    if let Some(results) = batch::run(build, plan, units, todo, dir, forge) {
        return results;
    }
    #[cfg(not(target_os = "macos"))]
    let _ = build;
    let (emit, extension) = emission(plan, forge);
    side_by_side(plan.jobs, todo, |n| {
        let started = Instant::now();
        let out = units[n].run(emit, &dir.join(format!("{n}.{extension}")), &dir.join(format!("{n}.d")))?;
        Ok(Ran { out, took: started.elapsed() })
    })
}

/// One swiftc command.
struct Build<'a> {
    swiftc: PathBuf,
    mode: Mode,
    embed_ir: bool,
    say: Say,
    /// swiftc's arguments.
    args: &'a [String],
}

/// How a build ends.
enum End {
    Code(i32),
    Status(ExitStatus),
    /// A launcher may supply search paths that are absent from -###.
    Driver,
    /// swiftc runs alone, from the arguments as given.
    Swiftc,
}

/// An object on its way.
struct Object {
    /// Where it goes: in place, or in the temporary directory until the link.
    dest: PathBuf,
    key: Option<String>,
    /// What the frontend said on stderr, and on stdout.
    said: Vec<u8>,
    printed: Vec<u8>,
    done: bool,
    /// Why it is not to be stored although it has a key.
    temporary: bool,
}

/// A frontend that ran.
struct Ran {
    out: std::process::Output,
    took: Duration,
}

fn native_driver(program: &Path) -> bool {
    if cfg!(target_os = "macos") && program == Path::new("/usr/bin/swiftc") {
        return true;
    }
    program.file_name() == Some(OsStr::new("swiftc"))
        && program.canonicalize().is_ok_and(|p| p.ends_with("bin/swift-frontend") || p.ends_with("bin/swift-driver"))
}

impl Build<'_> {
    fn run(&self) -> i32 {
        let mut plan = match Plan::of(self.args) {
            Ok(plan) => plan,
            Err(why) => return self.swiftc_with_frontend(&why),
        };
        if plan.sources.iter().chain(&plan.header).any(outputs::special) {
            self.say.line(format_args!("swiftc runs alone: a non-regular input"));
            return self.swiftc_alone();
        }
        // A debug link also runs module emission and dsymutil. Let the
        // selected driver own these jobs without doing a second discovery.
        if plan.debug
            && plan.kind == Kind::Image
            && let Some(driver) = self.xcode_driver()
        {
            self.say.line(format_args!("swiftc runs alone: Xcode debug link"));
            let mut command = Self::driver_command(&driver);
            command.args(self.args);
            return run(command);
        }
        // Preserve the single invocation of a custom compiler wrapper in
        // unoptimized builds. The native driver can cache its own objects.
        if plan.level.0 == 0 && !native_driver(&self.swiftc) {
            self.say.line(format_args!("swiftc runs alone: unoptimized build with a custom compiler"));
            return self.swiftc_alone();
        }
        // A wrapper may consume -Xcc options without recording them
        // in its frontend jobs. Only trust the native driver to pass
        // joined -D and -U options through to the cache key.
        if plan.resources.is_some() && !native_driver(&self.swiftc) {
            plan.no_store.get_or_insert_with(|| "-resource-dir with a custom compiler".into());
        }
        if !plan.includes.is_empty() && !native_driver(&self.swiftc) {
            plan.no_store.get_or_insert_with(|| "-I with a custom compiler".into());
        }
        if plan.no_store.is_none() && self.args.iter().any(|arg| arg == "-Xcc") && !native_driver(&self.swiftc) {
            plan.no_store = Some("-Xcc with a custom compiler".into());
        }
        if let Some(why) = &plan.no_store
            && (self.mode == Mode::Cache || plan.no_forge.is_some())
        {
            self.say.line(format_args!("not stored: {why}"));
            return self.swiftc_alone();
        }
        let end = self.build(&plan);
        // A signal that stopped the build ends this command as it would have
        // ended swiftc.
        if let Some(status) = caught_signal() {
            return exit_code(status);
        }
        match end {
            End::Code(code) => code,
            End::Status(status) => exit_code(status),
            End::Driver => self.swiftc_with_frontend("the launcher may supply header search paths"),
            End::Swiftc => self.swiftc_alone(),
        }
    }

    /// Runs swiftc with the arguments as given, in place of this process when
    /// it can.
    fn swiftc_alone(&self) -> i32 {
        let mut command = Command::new(&self.swiftc);
        command.args(self.args);
        run(command)
    }

    /// Runs swiftc for a command Forge does not plan itself (`why`). When it is
    /// an optimized one, its driver runs forge for its frontend
    /// ([`frontend`]): what the driver makes of the command (a module, the
    /// files of an incremental build, messages for a build system) stays
    /// its own, and the objects still go through Forge.
    fn swiftc_with_frontend(&self, why: &str) -> i32 {
        #[cfg(unix)]
        match self.frontend_for_driver() {
            Ok(Some(frontend)) => {
                let _lease = match module_lease() {
                    Ok(lease) => lease,
                    Err(e) => {
                        self.say.line(format_args!("swiftc runs alone: {e}"));
                        return self.swiftc_alone();
                    }
                };
                self.say.line(format_args!("swiftc runs, with Forge's frontend: {why}"));
                let mut command = Command::new(&self.swiftc);
                command.arg(mirror::DRIVER_OPTION).arg(frontend).args(self.args);
                if self.say.on {
                    command.env(frontend::EXPLAIN_ENV, "1");
                }
                let _signals = Signals::catch();
                return crate::ir_front_end::spawn_and_wait(&mut command)
                    .map_or_else(|e| crate::ir_front_end::not_run(&command, &e), exit_code);
            }
            Ok(None) => {}
            Err(e) => self.say.line(format_args!("no frontend of Forge's: {e}")),
        }
        self.say.line(format_args!("swiftc runs alone: {why}"));
        self.swiftc_alone()
    }

    /// The frontend to give swiftc's driver, when the command compiles
    /// optimized code.
    #[cfg(unix)]
    fn frontend_for_driver(&self) -> Result<Option<PathBuf>, String> {
        let is = |a: &String, names: &[&str]| names.contains(&a.as_str());
        let optimized = self.args.iter().rev().find(|a| is(a, &["-O", "-Osize", "-Ounchecked", "-Onone"])).is_some_and(|a| a != "-Onone");
        // (What its first argument makes another program, or a command that
        // says itself what runs.)
        let other = self.args.first().is_none_or(|a| is(a, &["-frontend", "-modulewrap"]))
            || self.args.iter().any(|a| reports_jobs(a) || a == mirror::DRIVER_OPTION)
            || self
                .args
                .iter()
                .enumerate()
                .any(|(i, a)| a.starts_with('@') && (i == 0 || self.args[i - 1] != "-Xlinker") && outputs::response_sources(a).is_err());
        // Nor one that stops before there are objects.
        let has = |names: &[&str]| self.args.iter().any(|a| is(a, names));
        let no_object = has(NO_OBJECT) || has(&["-emit-module"]) && !has(&["-c", "-emit-object", "-emit-library", "-emit-executable"]);
        if !cfg!(any(target_os = "macos", target_os = "linux")) || !optimized || other || no_object || std::env::var_os(FRONTEND_ENV).is_some() {
            return Ok(None);
        }
        let real = toolchain_frontend(&self.swiftc)?;
        let parent = crate::store::forge_home().join("cache").join("swift-frontend");
        let mut settings = mirror::Settings::new(self.mode, self.embed_ir);
        settings.driver_link = native_driver(&self.swiftc) && !replay::driver_override(|key| std::env::var_os(key)) && Plan::driver_link(self.args);
        let made = mirror::Mirror::make(&parent, &real, &settings);
        made.map(|mirror| Some(mirror.frontend())).map_err(|e| e.to_string())
    }

    /// Avoid the extra swift-frontend launch only for the standard
    /// launcher and a colocated Xcode driver. Wrappers can have their
    /// own option and version semantics.
    fn xcode_driver(&self) -> Option<PathBuf> {
        #[cfg(target_os = "macos")]
        if self.swiftc == Path::new("/usr/bin/swiftc") {
            let frontend = adjacent_frontend(&self.swiftc)?;
            let driver = frontend.with_file_name("swift-driver");
            if frontend.ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend") && is_program(&driver) {
                return Some(driver);
            }
        }
        None
    }

    #[cfg(unix)]
    fn first_compilation(&self, plan: &Plan, commands: &Commands, dir: &Path) -> Option<FirstCompilation> {
        if plan.auxiliary
            || plan.no_store.is_some()
            || plan.header.is_some()
            || HEADER_ENV.iter().any(|name| std::env::var_os(name).is_some_and(|v| !v.is_empty()))
            || !commands.units.first()?.option("-target")?.contains("-apple-macos")
        {
            return None;
        }
        let files = files_of(plan, &std::env::current_dir().ok()?).ok()?;
        let tools = replay::snapshot(commands)?;
        let mut units = commands.units.clone();
        self.in_color(&mut units);
        let todo = (0..units.len()).collect::<Vec<_>>();
        let forge = self.mode == Mode::Forge && plan.no_forge.is_none();
        self.say.line(format_args!("started compilation with an empty store"));
        let results = frontends(self, plan, &units, &todo, dir, forge);
        Some(FirstCompilation { files, tools, results })
    }

    fn discover(&self, plan: &Plan, dir: &Path) -> Result<Discovery, String> {
        let start = Instant::now();
        #[cfg(unix)]
        let empty = match fs::read_dir(Store::default_root()) {
            Ok(mut entries) => entries.next().is_none(),
            Err(e) => e.kind() == io::ErrorKind::NotFound,
        };
        #[cfg(unix)]
        let cache = replay::Cache::new(self, plan);
        #[cfg(unix)]
        if let Some((commands, version)) = cache.as_ref().and_then(|c| c.load(self, plan)) {
            self.say.line(format_args!("reused swiftc plan in {:.1} ms", start.elapsed().as_secs_f64() * 1e3));
            return Ok(Discovery { commands, version: Ok(version), diagnostics: Vec::new(), early: None, cold_link: false });
        }
        #[cfg(unix)]
        let start_early = empty && cache.is_some();
        #[cfg(not(unix))]
        let start_early = false;
        let found = std::thread::scope(|scope| self.plan_jobs(plan, dir, scope, start, start_early))?;
        #[cfg(unix)]
        if found.diagnostics.is_empty()
            && let (Some(cache), Ok(version)) = (cache, &found.version)
        {
            cache.save(self, plan, &found.commands, version, dir);
        }
        Ok(found)
    }

    fn plan_jobs<'scope>(
        &self,
        plan: &Plan,
        dir: &Path,
        scope: &'scope std::thread::Scope<'scope, '_>,
        start: Instant,
        start_early: bool,
    ) -> Result<Discovery, String> {
        let driver = self.xcode_driver();
        let asked = self.ask(plan, dir, driver.as_deref());
        let (planned, version) = if let Some(driver) = &driver {
            // The native driver, frontend and linker are all identified by
            // content. Overlap the first read of the large binaries with
            // planning. Every subsequent use still checks their identities.
            self.say.line(format_args!("Xcode swift-driver"));
            let version = program_digest(driver).ok_or_else(|| "no digest of swift-driver".to_string());
            if plan.no_store.is_none() {
                let warm = |path: PathBuf| {
                    let _ = std::thread::Builder::new().spawn_scoped(scope, move || program_digest(&path));
                };
                warm(driver.with_file_name("swift-frontend"));
                if plan.kind != Kind::Objects {
                    warm(driver.with_file_name("clang"));
                }
                if let Ok(exe) = std::env::current_exe() {
                    warm(exe);
                }
            }
            (asked.and_then(Child::wait_with_output), version)
        } else {
            let version = plan.no_store.is_none().then(|| query(Command::new(&self.swiftc).arg("--version"), Stdio::null()));
            let output = asked.and_then(Child::wait_with_output);
            (output, version.map_or_else(|| Err("no version".into()), |child| answer(child, "--version")))
        };
        let planned = planned.map_err(|e| format!("swiftc -###: {e}"))?;
        if !planned.status.success() {
            return Err(format!("swiftc -###: {}", planned.status));
        }
        let mut commands = Commands::read(std::str::from_utf8(&planned.stdout).map_err(|_| "swiftc's plan is not UTF-8")?, plan)?;
        if let Some(driver) = &driver {
            let frontend = driver.with_file_name("swift-frontend");
            if commands.units.iter().any(|unit| Path::new(&unit.argv[0]) != frontend || unit.option("-new-driver-path").map(Path::new) != Some(driver)) {
                return Err("the selected Xcode tools changed during planning".into());
            }
        }
        // Bind driver-private objects by position. The linker and any
        // dependency rules will receive this build's actual object names.
        if let Some(link) = &mut commands.link {
            for (i, unit) in commands.units.iter_mut().enumerate() {
                let slot = format!("<swift-object-{i}>");
                if link.contains(&slot) {
                    return Err("ambiguous Swift link input".into());
                }
                let at = link.iter().position(|a| a == &unit.planned).ok_or("missing Swift link input")?;
                link[at] = slot.clone();
                unit.planned = slot;
            }
        }
        self.say.line(format_args!("discovered swiftc plan in {:.1} ms", start.elapsed().as_secs_f64() * 1e3));
        #[cfg(unix)]
        let early = if start_early && driver.is_some() && version.is_ok() { self.first_compilation(plan, &commands, dir) } else { None };
        #[cfg(not(unix))]
        let early = {
            let _ = start_early;
            None
        };
        let cold_link = start_early && driver.is_some() && !plan.bitcode;
        Ok(Discovery { commands, version, diagnostics: planned.stderr, early, cold_link })
    }

    fn build(&self, plan: &Plan) -> End {
        let temp = match PrivateDir::new("swift") {
            Ok(temp) => temp,
            Err(e) => {
                self.say.line(format_args!("swiftc runs alone: no temporary directory: {e}"));
                return End::Swiftc;
            }
        };
        // The first frontend can start as soon as the plan is known.
        let _signals = Signals::catch();
        let Discovery { mut commands, version, diagnostics, early, cold_link } = match self.discover(plan, temp.path()) {
            Ok(found) => found,
            Err(why) => {
                self.say.line(format_args!("swiftc runs alone: {why}"));
                return End::Swiftc;
            }
        };
        // A saved plan can name an object that has since become a FIFO.
        // Using a temporary file and renaming it would replace the pipe.
        if plan.kind == Kind::Objects && commands.units.iter().any(|unit| outputs::special(&unit.planned)) {
            self.say.line(format_args!("swiftc runs alone: a non-regular object output"));
            return End::Swiftc;
        }
        self.in_color(&mut commands.units);
        let units = &commands.units;
        let no_forge = plan.no_forge.clone().or_else(|| {
            let target = units[0].option("-target").unwrap_or("no target");
            (!target.contains("-apple-macos") && !linux_target(target)).then(|| format!("unsupported Swift target {target}"))
        });
        let forge = self.mode == Mode::Forge && no_forge.is_none();
        if let (Mode::Forge, Some(why)) = (self.mode, &no_forge) {
            self.say.line(format_args!("swiftc compiles: {why}"));
        }
        let keys = match plan.no_store.clone().map_or(version, Err) {
            Ok(version) => self.keys(plan, &commands, forge, &version),
            Err(why) => Err(why),
        };
        let keys = keys.map_err(|why| self.say.line(format_args!("not stored: {why}"))).ok();
        let store = keys.as_ref().and_then(|_| Store::open(&Store::default_root()).map_err(|e| self.say.line(format_args!("not stored: the store: {e}"))).ok());
        if !forge && store.is_none() {
            return End::Swiftc;
        }
        #[cfg(unix)]
        if let Some(first) = &early
            && (keys.as_ref().is_none_or(|k| k.files != first.files) || replay::snapshot(&commands).as_ref() != Some(&first.tools))
        {
            self.say.line(format_args!("swiftc runs alone: inputs changed during initial compilation"));
            return End::Swiftc;
        }
        let mut ready = early.map(|first| first.results);
        let mut objects: Vec<Object> = units
            .iter()
            .enumerate()
            .map(|(n, unit)| Object {
                dest: if plan.kind == Kind::Objects {
                    PathBuf::from(&unit.planned)
                } else {
                    temp.path().join(format!("{n}.{}", if plan.bitcode { "bc" } else { "o" }))
                },
                key: store.as_ref().and(keys.as_ref()).map(|keys| keys.of(unit)),
                said: Vec::new(),
                printed: Vec::new(),
                done: false,
                temporary: false,
            })
            .collect();
        if ready.is_none() {
            for (unit, object) in units.iter().zip(&mut objects) {
                if let (Some(store), Some(key)) = (&store, &object.key)
                    && let Some((by, said)) = ["Forge", "swiftc"]
                        .into_iter()
                        .filter(|by| forge || *by == "swiftc")
                        .find_map(|by| OBJECTS.restore_all(store, key, &unit.outputs(&object.dest, by), stays).filter(|(producer, _)| producer == by))
                {
                    self.say.line(format_args!("{}: from the store (compiled by {by})", unit.label));
                    (object.said, object.done) = (said, true);
                }
            }
        }
        let stored = store.as_ref().zip(keys.as_ref());
        for with_forge in [true, false] {
            if with_forge && !forge {
                continue;
            }
            if let Some(end) = self.compile_units(plan, units, &mut objects, stored, temp.path(), Pass { forge: with_forge, ready: ready.take() }) {
                return end;
            }
        }
        let mut linked = None;
        if let Some(link) = &mut commands.link {
            for (unit, object) in units.iter().zip(&objects) {
                if let Err(e) = unit.link_dependencies(&object.dest) {
                    self.say.line(format_args!("cannot write Swift dependencies: {e}: swiftc runs alone"));
                    return End::Swiftc;
                }
            }
            if let Some(job) = &commands.autolink
                && let Err(end) = job.run(&objects, temp.path(), link)
            {
                self.say.line(format_args!("Swift autolink extraction failed"));
                return end;
            }
            match self.link(link, units, &objects, cold_link) {
                Ok(out) => linked = Some(out),
                Err(end) => return end,
            }
        }
        // All went well: what swiftc, its frontends and its linker said. (Had
        // one failed, swiftc would say it all itself.)
        let (mut stdout, mut stderr) = (io::stdout().lock(), io::stderr().lock());
        let _ = stderr.write_all(&diagnostics);
        for object in &objects {
            let _ = stdout.write_all(&object.printed);
            let _ = stderr.write_all(&object.said);
        }
        if let Some(out) = linked {
            let _ = stdout.write_all(&out.stdout);
            let _ = stderr.write_all(&out.stderr);
        }
        let _ = stdout.flush();
        End::Code(0)
    }

    /// Asks swiftc for its plan, without running it. With a bridging header,
    /// swiftc would compile it first to a file all its frontends read; the
    /// frontends here read the header itself.
    fn driver_command(driver: &Path) -> Command {
        // Xcode's swiftc is a link to swift-frontend. It passes
        // -new-driver-path to the frontend through swift-driver.
        let mut command = Command::new("/usr/bin/xcrun");
        command.args(["swift-driver", "--driver-mode=swiftc", "-Xfrontend", "-new-driver-path", "-Xfrontend"]).arg(driver);
        command
    }

    fn ask(&self, plan: &Plan, dir: &Path, driver: Option<&Path>) -> io::Result<Child> {
        let mut command = driver.map_or_else(|| Command::new(&self.swiftc), Self::driver_command);
        command.env("TMPDIR", dir).arg("-###").args(self.args);
        if plan.header.is_some() {
            command.arg("-disable-bridging-pch");
        }
        query(&mut command, Stdio::piped())
    }

    /// Use color when swiftc would. The driver looks at
    /// stderr, which was no terminal when it made the plan.
    fn in_color(&self, units: &mut [Unit]) {
        if io::stderr().is_terminal() && !self.args.iter().any(|a| a == "-no-color-diagnostics") {
            for arg in units.iter_mut().flat_map(|unit| unit.argv.iter_mut().chain(unit.after.iter_mut().flatten())) {
                match arg.as_str() {
                    "-no-color-diagnostics" => *arg = "-color-diagnostics".into(),
                    "-fno-color-diagnostics" => *arg = "-fcolor-diagnostics".into(),
                    _ => {}
                }
            }
        }
    }

    /// What the keys of the units have in common: what the units read, and
    /// what compiles them (swiftc, the SDK, and Forge).
    fn keys(&self, plan: &Plan, commands: &Commands, forge: bool, version: &str) -> Result<Keys, String> {
        let unit = &commands.units[0];
        let cwd = std::env::current_dir().map_err(|e| format!("the working directory: {e}"))?;
        if let Some(name) = HEADER_ENV.iter().find(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty())) {
            return Err(format!("{name} gives the compiler files that are not in the key"));
        }
        if let Some(dir) = &plan.resources
            && commands.units.iter().any(|u| !u.linux() || u.option("-resource-dir") != Some(dir.as_str()))
        {
            return Err("the planned Linux resource directory differs".into());
        }
        let sdk = unit.option("-sdk").map(|sdk| cwd.join(sdk));
        if let Some(dir) = &plan.sysroot
            && (!unit.linux() || sdk.as_deref() != Some(&cwd.join(dir)))
        {
            return Err("the planned Linux SDK differs".into());
        }
        // One from the environment is in no argument of the plan.
        if unit.linux() && plan.sysroot.is_none() && sdk.as_ref().is_some_and(|dir| dir.parent().is_some()) {
            return Err("the headers of the Linux SDK are not in the key".into());
        }
        // A driver can also target Linux when no argument says so.
        let unplanned = unit.linux() && plan.sysroot.is_none() && plan.host.is_empty();
        let cxx = self.args.iter().any(|a| a.starts_with("-cxx-interoperability-mode"));
        let beside = if unit.linux() { headers::beside(Path::new(&unit.argv[0]), cxx)? } else { Vec::new() };
        let host = match () {
            _ if unplanned => headers::host(true),
            _ if plan.sysroot.is_some() => beside,
            _ => plan.host.clone(),
        };
        if sdk.is_none() && !unit.linux() {
            return Err("swiftc names no SDK: its files are not in the key".into());
        }
        let salt = salt("forge store v2 forge swiftc salt").ok_or("no digest of forge itself")?;
        let files = files_with(plan, &host, &cwd)?;
        let mut h = Hasher::derive_key("forge store v2 forge swiftc build");
        h.field(NAMESPACE);
        h.field([forge as u8, (forge && self.embeds_ir(plan)) as u8, plan.level.0, plan.level.1 as u8]);
        h.field(salt);
        h.field(version);
        #[cfg(unix)]
        h.field(replay::identity(commands).ok_or("cannot identify the Swift tools")?);
        h.field(self.swiftc.as_os_str().as_encoded_bytes());
        h.field(program_digest(&self.swiftc).ok_or("no digest of swiftc")?);
        h.field(cwd.as_os_str().as_encoded_bytes());
        let mut roots = compiler_roots(&mut h, Path::new(&unit.argv[0]), sdk.as_deref(), unit.linux())?;
        roots.extend(headers::present(&host)?.iter().filter_map(|dir| dir.canonicalize().ok()));
        for (path, digest) in &files {
            h.field(path.as_os_str().as_encoded_bytes());
            h.field(digest.as_deref().unwrap_or(""));
        }
        Ok(Keys { cwd, common: h.hex(), files, host, roots })
    }

    fn embeds_ir(&self, plan: &Plan) -> bool {
        self.embed_ir && plan.kind != Kind::Image
    }

    /// Compiles the objects that are not done, with Forge or with swiftc's
    /// frontend alone, and stores them. What Forge refuses stays undone. The
    /// build ends here when a frontend fails, or an object cannot be written.
    fn compile_units(&self, plan: &Plan, units: &[Unit], objects: &mut [Object], stored: Option<(&Store, &Keys)>, dir: &Path, pass: Pass) -> Option<End> {
        let Pass { forge, ready } = pass;
        let (emit, extension) = emission(plan, forge);
        // A refused IR pass must not supply a missing output of the retry.
        let scratch = dir.join(emit);
        let dir = if plan.auxiliary {
            if fs::create_dir(&scratch).is_err() {
                return Some(End::Swiftc);
            }
            scratch.as_path()
        } else {
            dir
        };
        let file = |n: usize, extension: &str| dir.join(format!("{n}.{extension}"));
        let todo: Vec<usize> = (0..units.len()).filter(|&n| !objects[n].done).collect();
        let ran = ready.unwrap_or_else(|| frontends(self, plan, units, &todo, dir, forge));
        let mut frontends = Vec::new();
        for (&n, ran) in todo.iter().zip(ran) {
            match ran {
                Ok(ran) if stopped(ran.out.status) => return Some(End::Status(ran.out.status)),
                // swiftc says of its only frontend what the frontend says. (But
                // not of a module or a header that is not found: swiftc may
                // find it. Xcode's launchers give it a CPATH the frontends run
                // here do not have.)
                Ok(ran) if !ran.out.status.success() && not_found(&ran.out.stderr) => return Some(End::Driver),
                Ok(ran) if !plan.auxiliary && units.len() == 1 && ran.out.status.code() == Some(1) => {
                    let _ = io::stdout().write_all(&ran.out.stdout);
                    let _ = io::stderr().write_all(&ran.out.stderr);
                    return Some(End::Code(1));
                }
                Ok(ran) if !ran.out.status.success() => {
                    self.say.line(format_args!("{}: swiftc's frontend: {}: swiftc runs alone", units[n].label, ran.out.status));
                    return Some(End::Swiftc);
                }
                Ok(ran) => frontends.push((n, ran)),
                Err(e) => {
                    self.say.line(format_args!("{}: swiftc's frontend: {e}: swiftc runs alone", units[n].label));
                    return Some(End::Swiftc);
                }
            }
        }
        // Every frontend in this batch has finished reading the module.
        // Rehash its shared inputs once, lazily, after the join. A retry
        // through swiftc starts a new batch with a fresh check.
        let changed = std::cell::OnceCell::new();
        for (n, Ran { out, took }) in frontends {
            let (label, object) = (&units[n].label, &mut objects[n]);
            let path = file(n, extension);
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let (bytes, by, how) = if forge {
                let (level, size) = plan.level;
                let embed = self.embeds_ir(plan);
                let compiled = fs::read_to_string(&path)
                    .map_err(|e| refused(format!("the LLVM IR: {e}"), false))
                    .and_then(|text| guarded(timeout(), move || compile_partition(SourceLang::C, &text, level, size, embed, inline_policy(size))));
                // The IR can dwarf the object. Give the original backend
                // one chance to consume it before unlinking it.
                #[cfg(unix)]
                let native = if matches!(compiled, Err(Failure::Refused { lasting: true, .. })) && !plan.auxiliary && native_driver(&self.swiftc) {
                    let started = Instant::now();
                    match frontend::finish_primary(&units[n], &path) {
                        Ok(Some(bytes)) => Some((bytes, started.elapsed())),
                        Err(Failure::Stopped(status)) => return Some(End::Status(status)),
                        _ => None,
                    }
                } else {
                    None
                };
                #[cfg(not(unix))]
                let native: Option<(Vec<u8>, Duration)> = None;
                let _ = fs::remove_file(&path);
                match compiled {
                    Ok(partition) => {
                        let done = partition.compiled;
                        let how = format!(
                            "compiled by Forge in {:.1} ms ({} functions; swiftc wrote the IR in {:.1} ms; {})",
                            ms(done.took),
                            done.functions,
                            ms(took),
                            if partition.swift_optnone {
                                "optnone, no .forge.ir".into()
                            } else if done.payload > 0 {
                                format!("{} bytes of .forge.ir", done.payload)
                            } else {
                                "no .forge.ir".into()
                            }
                        );
                        (done.object, "Forge", how)
                    }
                    Err(Failure::Stopped(status)) => return Some(End::Status(status)),
                    Err(Failure::Refused { reason, lasting }) => {
                        self.say.line(format_args!("{label}: swiftc compiles it: {reason}"));
                        object.temporary = !lasting;
                        let Some((bytes, elapsed)) = native else { continue };
                        let how = format!("compiled by swiftc from optimized IR in {:.1} ms (IR in {:.1} ms)", ms(elapsed), ms(took));
                        (bytes, "swiftc", how)
                    }
                }
            } else {
                // The directory is new: the object there is of this run.
                let validate = if plan.bitcode { is_bitcode } else { is_object };
                let bytes = match fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| validate(&bytes).map(|()| bytes)) {
                    Ok(bytes) => bytes,
                    Err(why) => {
                        self.say.line(format_args!("{label}: swiftc's frontend wrote no object: {why}: swiftc runs alone"));
                        return Some(End::Swiftc);
                    }
                };
                let _ = fs::remove_file(&path);
                (bytes, "swiftc", format!("compiled by swiftc in {:.1} ms", ms(took)))
            };
            let others = match units[n].publish(&path, &object.dest) {
                Ok(files) => files,
                Err(e) => {
                    self.say.line(format_args!("{label}: supplementary outputs: {e}: swiftc runs alone"));
                    return Some(End::Swiftc);
                }
            };
            if let Err(e) = write_changed(&object.dest, &bytes) {
                self.say.line(format_args!("{label}: cannot write {}: {e}: swiftc runs alone", object.dest.display()));
                return Some(End::Swiftc);
            }
            (object.said, object.printed, object.done) = (out.stderr, out.stdout, true);
            let kept = stored.zip(object.key.as_deref()).map(|((store, keys), key)| {
                if object.temporary {
                    return Err("Forge may compile it the next time".to_string());
                }
                if !object.printed.is_empty() {
                    return Err("the frontend wrote on stdout".into());
                }
                for deps in units[n].depfiles(dir, file(n, "d")) {
                    keys.unknown(&deps)?;
                }
                if let Some(why) = changed.get_or_init(|| keys.changed(plan)) {
                    return Err(why.clone());
                }
                let files: Vec<_> = units[n].outputs(&object.dest, by).into_iter().map(|(name, _)| name)
                    .zip(std::iter::once(&bytes).chain(&others).map(Vec::as_slice)).collect();
                match OBJECTS.put_all(store, key, &files, by, &object.said) {
                    Ok(true) => Ok(()),
                    Ok(false) => Err("a collection of the store runs (forge store gc)".into()),
                    Err(e) => Err(e.to_string()),
                }
            });
            let kept = match kept {
                Some(Ok(())) => ", stored".to_string(),
                Some(Err(why)) => format!(", not stored: {why}"),
                None => String::new(),
            };
            self.say.line(format_args!("{label}: {how}{kept}"));
        }
        None
    }

    /// Runs the planned link on the objects.
    fn link(&self, link: &[String], units: &[Unit], objects: &[Object], cold: bool) -> Result<std::process::Output, End> {
        let mut command = Command::new(&link[0]);
        // Swift passes --sysroot for library search, but Apple Clang takes
        // the Mach-O SDK version from -isysroot (normally set via SDKROOT
        // by the launcher). Include it in both link discovery and execution.
        #[cfg(target_os = "macos")]
        if !units[0].linux()
            && Path::new(&link[0]).ends_with("clang")
            && !link.iter().any(|a| a.starts_with("-isysroot"))
            && let Some(sdk) = units[0].option("-sdk")
        {
            command.arg("-isysroot").arg(sdk);
        }
        for arg in &link[1..] {
            match units.iter().position(|unit| unit.planned == *arg) {
                Some(n) => command.arg(&objects[n].dest),
                None => command.arg(arg),
            };
        }
        let started = Instant::now();
        let run = |cmd: &mut Command| outputs::run_command(cmd, &objects[0].dest.with_extension("link.rsp"));
        #[cfg(target_os = "macos")]
        let result = if !units[0].linux()
            && Path::new(&link[0]).ends_with("clang")
            && std::env::var_os("FORGE_CC_LINK_PLAN").is_none_or(|v| v != "0")
            && let Some(args) = command.get_args().map(|a| a.to_str().map(String::from)).collect::<Option<Vec<_>>>()
        {
            let store = Store::default_root();
            let prepare = || crate::native_objects::forge_cc::swift_link_plan(Path::new(&link[0]), &args, &store);
            if cold {
                // Both commands read the final object paths. Only Clang can
                // write the image here. The other invocation runs with -###.
                std::thread::scope(|scope| {
                    let worker = std::thread::Builder::new().spawn_scoped(scope, || {
                        let _ = prepare();
                    });
                    if worker.is_ok() {
                        self.say.line(format_args!("preparing the link plan while Clang links"));
                    }
                    run(&mut command)
                })
            } else if let Some(out) = prepare().and_then(|replay| replay()) {
                self.say.line(format_args!("reused link plan, linked in {:.1} ms", started.elapsed().as_secs_f64() * 1e3));
                return Ok(out);
            } else {
                run(&mut command)
            }
        } else {
            run(&mut command)
        };
        #[cfg(not(target_os = "macos"))]
        let result = {
            let _ = cold;
            run(&mut command)
        };
        match result {
            Ok(out) if out.status.success() => {
                self.say.line(format_args!("linked in {:.1} ms", started.elapsed().as_secs_f64() * 1e3));
                Ok(out)
            }
            Ok(out) if stopped(out.status) => Err(End::Status(out.status)),
            Ok(out) => {
                let why = String::from_utf8_lossy(&out.stderr);
                let why = why.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
                self.say.line(format_args!("the link fails ({}; {why}): swiftc runs alone", out.status));
                Err(End::Swiftc)
            }
            Err(e) => {
                self.say.line(format_args!("the link does not run ({e}): swiftc runs alone"));
                Err(End::Swiftc)
            }
        }
    }
}

/// Whether the frontend says that there is no such module or header.
fn not_found(said: &[u8]) -> bool {
    let said = String::from_utf8_lossy(said);
    ["no such module", "file not found", "could not build"].iter().any(|what| said.contains(what))
}

/// Swift emits raw LLVM bitcode on ELF and a wrapper on Mach-O. Check
/// its magic and the extent of the wrapped payload before publishing it.
fn is_bitcode(mut bytes: &[u8]) -> Result<(), String> {
    if bytes.starts_with(b"\xde\xc0\x17\x0b") {
        let header = bytes.get(..20).ok_or("short LLVM wrapper")?;
        let offset = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let size = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        if offset < 20 {
            return Err("invalid LLVM wrapper offset".into());
        }
        bytes = bytes.get(offset..).and_then(|b| b.get(..size)).ok_or("short LLVM bitcode payload")?;
    }
    if bytes.len() <= 4 || !bytes.starts_with(b"BC\xc0\xde") {
        return Err("not LLVM bitcode".into());
    }
    Ok(())
}

fn is_object(bytes: &[u8]) -> Result<(), String> {
    use object::Object as _;
    let file = object::File::parse(bytes).map_err(|e| e.to_string())?;
    if file.kind() == object::ObjectKind::Relocatable { Ok(()) } else { Err(format!("a file of another kind ({:?})", file.kind())) }
}

/// The native driver and the frontend live together. Resolve Apple's
/// system launchers with xcrun, which observes the selected developer
/// directory. A custom driver still gets to describe its own toolchain.
#[cfg(unix)]
fn adjacent_frontend(program: &Path) -> Option<PathBuf> {
    let name = program.file_name()?;
    if !matches!(name.to_str()?, "swift" | "swiftc") || replay::driver_override(|key| std::env::var_os(key)) {
        return None;
    }
    let driver = if cfg!(target_os = "macos") && program.parent()? == Path::new("/usr/bin") {
        let output = Command::new("/usr/bin/xcrun").arg("--find").arg(name).output().ok()?;
        if !output.status.success() {
            return None;
        }
        PathBuf::from(std::str::from_utf8(&output.stdout).ok()?.trim_end())
    } else {
        program.to_owned()
    };
    let executable = driver.canonicalize().ok()?;
    let frontend = driver.with_file_name(mirror::FRONTEND).canonicalize().ok()?;
    if executable.parent() != frontend.parent() || (!executable.ends_with("bin/swift-driver") && executable != frontend) {
        return None;
    }
    (frontend.ends_with("bin/swift-frontend") && is_program(&frontend) && swift_prefix(&frontend).is_some()).then_some(frontend)
}

/// The frontend of the toolchain `program` (swift or swiftc) is of.
#[cfg(unix)]
pub(crate) fn toolchain_frontend(program: &Path) -> Result<PathBuf, String> {
    if let Some(frontend) = adjacent_frontend(program) {
        return Ok(frontend);
    }
    let info = answer(query(Command::new(program).arg("-print-target-info"), Stdio::null()), "-print-target-info")?;
    let info: serde_json::Value = serde_json::from_str(&info).map_err(|e| format!("-print-target-info: {e}"))?;
    // DIR/usr/lib/swift
    let resources = info.pointer("/paths/runtimeResourcePath").and_then(|path| path.as_str()).ok_or("-print-target-info names no toolchain")?;
    let frontend = Path::new(resources).ancestors().nth(2).unwrap_or(Path::new("")).join("bin").join(mirror::FRONTEND);
    let frontend = frontend.canonicalize().map_err(|e| format!("{}: {e}", frontend.display()))?;
    swift_prefix(&frontend).ok_or("swiftc is in no toolchain (PREFIX/bin/swift-frontend)")?;
    Ok(frontend)
}

fn query(command: &mut Command, stderr: Stdio) -> io::Result<Child> {
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(stderr);
    crate::child::spawn(command)
}

fn answer(child: io::Result<Child>, what: &str) -> Result<String, String> {
    let out = child.and_then(Child::wait_with_output).map_err(|e| format!("swiftc {what}: {e}"))?;
    if !out.status.success() {
        return Err(format!("swiftc {what}: {}", out.status));
    }
    String::from_utf8(out.stdout).map_err(|_| format!("swiftc {what}: not UTF-8"))
}

/// Runs `work` on each of `items`, `jobs` at a time, and gives the results in
/// their order.
fn side_by_side<T: Send>(jobs: usize, items: &[usize], work: impl Fn(usize) -> io::Result<T> + Sync) -> Vec<io::Result<T>> {
    if jobs <= 1 || items.len() <= 1 {
        return items.iter().map(|&item| work(item)).collect();
    }
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<io::Result<T>>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(items.len()) {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&item) = items.get(at) else { break };
                    let result = work(item);
                    if let Ok(mut place) = results[at].lock() {
                        *place = Some(result);
                    }
                }
            });
        }
    });
    results.into_iter().map(|r| r.into_inner().ok().flatten().unwrap_or_else(|| Err(io::Error::other("it did not run")))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir_front_end::compile;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn accept_raw_and_wrapped_bitcode_only_with_a_payload() {
        let raw = b"BC\xc0\xde\x35\x14\0\0";
        let mut wrapped = b"\xde\xc0\x17\x0b\0\0\0\0\x14\0\0\0\x08\0\0\0\xff\xff\xff\xff".to_vec();
        wrapped.extend(raw);
        assert!(is_bitcode(raw).is_ok() && is_bitcode(&wrapped).is_ok());
        for len in 0..wrapped.len() {
            assert!(is_bitcode(&wrapped[..len]).is_err());
        }
        for i in [8, 11, 12, 15, 20] {
            let mut bad = wrapped.clone();
            bad[i] ^= 0xff;
            assert!(is_bitcode(&bad).is_err());
        }
        assert!(is_bitcode(&raw[..4]).is_err());
    }

    fn plan(args: &str) -> Result<Plan, String> {
        Plan::of(&strings(&args.split_whitespace().collect::<Vec<_>>()))
    }

    #[test]
    fn only_a_named_whole_module_object_can_change_directories() {
        let eligible = |s: &str| plan(s).unwrap().named_wmo_output.is_some();
        let base = "-O -wmo -c -module-name M k.swift -o M.o";
        assert!(eligible(base));
        assert!(eligible("-emit-object -Osize -whole-module-optimization -o M.o k.swift -module-name M"));
        for remove in ["-wmo ", "-module-name M ", "-c ", "-o M.o"] {
            assert!(!eligible(&base.replace(remove, "")));
        }
        for extra in ["-o N.o", "-no-whole-module-optimization", "-g", "-emit-dependencies", "-emit-module"] {
            assert!(!eligible(&format!("{base} {extra}")), "{extra}");
        }
    }

    #[test]
    fn swift_settings_never_reach_rust_compilations() {
        for name in SETTINGS {
            assert!(name.starts_with("FORGE_SWIFT"));
            assert!(!crate::wrapper::tracks_env(name), "{name} is in the keys of Rust units");
        }
    }

    #[cfg(unix)]
    #[test]
    fn scratch_objects_are_for_recognized_driver_links_only() {
        let link = |flags: &str| {
            let args = format!("-O main.swift -num-threads 1 {flags}");
            Plan::driver_link(&strings(&args.split_whitespace().collect::<Vec<_>>()))
        };
        assert!(link("-wmo -o app"));
        assert!(link("-emit-library -o lib.so"));
        assert!(link("-enable-batch-mode -j2"));
        for flag in [
            "-c",
            "-emit-object",
            "-emit-library -static",
            "-save-temps",
            "-g",
            "-emit-dependencies",
            "-output-file-map map.json",
            "-Xfrontend -emit-module",
            "-num-threads bad",
            "@args",
        ] {
            assert!(!link(flag), "{flag}");
        }
    }

    #[test]
    fn plans_of_swiftc_commands() {
        let p = plan("-O main.swift -o app").unwrap();
        assert_eq!((p.kind, p.level, p.sources, p.jobs), (Kind::Image, (3, OptSize::None), strings(&["main.swift"]), 1));
        assert_eq!((p.header, p.no_store, p.no_forge), (None, None, None));
        let p = plan("-Osize -c a.swift b.swift -wmo -module-name M -j4 -D X -DY -target arm64-apple-macosx14.0").unwrap();
        assert_eq!((p.kind, p.level, p.sources, p.jobs), (Kind::Objects, (2, OptSize::Size), strings(&["a.swift", "b.swift"]), 4));
        // The last of several levels and kinds counts, as for swiftc.
        assert_eq!(plan("-Osize -Ounchecked -c -emit-library a.swift").map(|p| (p.kind, p.level)), Ok((Kind::Image, (3, OptSize::None))));
        assert_eq!(plan("-O -emit-library -static a.swift").map(|p| p.kind), Ok(Kind::Archive));
        assert_eq!(plan("-O -static a.swift").map(|p| p.kind), Ok(Kind::Image));
        let p = plan("-O a.swift k.o -L. -lk -framework Foundation -Xlinker -rpath -Xlinker @executable_path -import-objc-header b.h -j 900").unwrap();
        assert_eq!((p.kind, p.header.as_deref(), p.jobs), (Kind::Image, Some("b.h"), CHILDREN));

        for (args, why) in [
            ("-O", "no .swift file"),
            ("-O -emit-module a.swift", "Forge does not know -emit-module"),
            ("-O -emit-ir a.swift", "Forge does not know -emit-ir"),
            ("-O -c a.swift k.o", "k.o with -c"),
            ("-O -c a.swift -o -", "an output that is no file"),
            ("-O @args", "the response file @args"),
            ("-O a.swift k.c", "k.c: neither"),
            ("-O a.swift -o", "-o needs a value"),
            ("-O a.swift -jx", "-j x"),
        ] {
            let got = plan(args).unwrap_err();
            assert!(got.contains(why), "{args}: {got}");
        }
        for args in ["-O a.swift -I inc", "-O a.swift -Iinc", "-O a.swift -F fw", "-O a.swift -Ffw", "-O a.swift -Fsystem fw", "-O a.swift -Xcc -include"] {
            let p = plan(args).unwrap();
            assert!(p.no_store.is_some() && p.no_forge.is_none(), "{args}");
        }
        for args in ["a.swift", "-Onone a.swift", "-O -Onone a.swift", "-Onone -Xcc -DX a.swift", "a.swift -Xcc -UFOO"] {
            let p = plan(args).unwrap();
            assert!(p.no_store.is_none() && p.no_forge.is_some() && p.level.0 == 0, "{args}");
        }
        for flag in ["-DWHEN=__TIME__", "-DTODAY=__DATE__", "-DSTAMP=__TIMESTAMP__", "-DCALL=__has_include(other)", "-DJOIN(a,b)=a##b"] {
            assert!(plan(&format!("-O -Xcc {flag} a.swift")).unwrap().no_store.is_some(), "{flag}");
        }
        let p = plan("-Onone -O -Xcc -DX=1 a.swift").unwrap();
        assert!(p.no_store.is_none() && p.no_forge.is_none() && p.level.0 == 3);
        for args in ["-O -g a.swift", "-O a.swift -Xllvm -x", "-O a.swift -enable-experimental-feature X"] {
            let p = plan(args).unwrap();
            assert!(p.no_store.is_none() && p.no_forge.is_some(), "{args}");
        }
    }

    #[test]
    fn swift_optnone_objects_cannot_be_optimized_at_link_time() {
        let ir = r#"
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx15.0.0"
define hidden swiftcc i64 @plain(i64 %v) #0 {
  %result = add i64 %v, 3
  ret i64 %result
}
attributes #0 = { noinline optnone }
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"Swift Version", i32 7}
"#;
        let object = compile_partition(SourceLang::C, ir, 3, OptSize::None, true, inline_policy(OptSize::None)).unwrap();
        assert!(object.swift_optnone);
        assert_eq!(object.compiled.payload, 0);
        let optimized = compile(SourceLang::C, &ir.replace("noinline optnone", "noinline"), 3, OptSize::None, true).unwrap();
        assert!(optimized.payload > 0);
        for bad in [ir.replace("Swift Version", "Other"), ir.replace("noinline optnone", "optnone")] {
            assert!(compile(SourceLang::C, &bad, 3, OptSize::None, true).is_err());
        }
    }

    #[test]
    fn swift_functions_with_the_same_code_share_a_body_and_keep_their_addresses() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};

        let ir = r#"
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx15.0.0"
@table = constant [2 x ptr] [ptr @first, ptr @second], align 8
define hidden swiftcc i64 @first(i64 %a, i64 %b) {
  %c = mul i64 %a, %b
  %d = xor i64 %c, 12345
  %e = add i64 %d, %a
  ret i64 %e
}
define hidden swiftcc i64 @second(i64 %a, i64 %b) {
  %c = mul i64 %a, %b
  %d = xor i64 %c, 12345
  %e = add i64 %d, %a
  ret i64 %e
}
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"Swift Version", i32 7}
"#;
        // Where `second` jumps, if that is all it does.
        let jump = |ir: &str| {
            let result = compile(SourceLang::C, ir, 3, OptSize::None, false).unwrap();
            let file = object::File::parse(&*result.object).unwrap();
            let [first, second] = ["_first", "_second"].map(|n| file.symbol_by_name(n).unwrap());
            assert_ne!(first.address(), second.address());
            let text = file.section_by_index(second.section_index().unwrap()).unwrap();
            let at = second.address() - text.address();
            let word = u32::from_le_bytes(text.data().unwrap()[at as usize..][..4].try_into().unwrap());
            let to = text.relocations().find(|(offset, _)| *offset == at).map(|(_, r)| match r.target() {
                RelocationTarget::Symbol(s) => file.symbol_by_index(s).unwrap().name().unwrap().to_string(),
                other => panic!("{other:?}"),
            });
            (word >> 26 == 0b000101).then_some(to)
        };
        assert_eq!(jump(ir), Some(Some("_first".into())));
        // Neither without optimization nor for another language.
        assert_eq!(jump(&ir.replace("i64 %b) {", "i64 %b) noinline optnone {")), None);
        assert_eq!(jump(&ir.replace("Swift Version", "C source").replace("swiftcc ", "")), None);
    }

    fn swift_arm64(elf: bool, definitions: &str) -> Vec<u8> {
        let (layout, triple) = if elf { ("e", "aarch64-unknown-linux-gnu") } else { ("o", "arm64-apple-macosx15.0.0") };
        let ir = format!(
            r#"target datalayout = "e-m:{layout}-i64:64-i128:128-n32:64-S128"
target triple = "{triple}"
{definitions}
!llvm.module.flags = !{{!0}}
!0 = !{{i32 1, !"Swift Version", i32 7}}
"#
        );
        compile(SourceLang::C, &ir, 3, OptSize::None, false).unwrap().object
    }

    /// The relocations of one function, in instruction order. Mach-O has
    /// several functions in one section and does not record their sizes.
    fn swift_calls(object: &[u8], name: &str) -> Vec<String> {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};
        let file = object::File::parse(object).unwrap();
        let prefix = if file.format() == object::BinaryFormat::MachO { "_" } else { "" };
        let symbol = file.symbol_by_name(&format!("{prefix}{name}")).unwrap();
        let text = file.section_by_index(symbol.section_index().unwrap()).unwrap();
        let start = symbol.address();
        let end = file.symbols().filter(|s| s.section_index() == symbol.section_index() && s.address() > start)
            .map(|s| s.address()).min().unwrap_or(text.address() + text.size());
        let mut calls = Vec::new();
        for (offset, r) in text.relocations().filter(|(at, _)| (start..end).contains(&(text.address() + at))) {
            let RelocationTarget::Symbol(s) = r.target() else { panic!("{r:?}") };
            calls.push((offset, file.symbol_by_index(s).unwrap().name().unwrap().strip_prefix(prefix).unwrap().to_string()));
        }
        calls.sort_unstable();
        calls.into_iter().map(|(_, name)| name).collect()
    }

    #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
    fn link_swift_arm64(ir: &str, other: &str, expected: &[u8]) {
        let temp = PrivateDir::new("swift-link").unwrap();
        let dir = temp.path();
        fs::write(dir.join("X.o"), swift_arm64(cfg!(target_os = "linux"), ir)).unwrap();
        fs::write(dir.join("Y.c"), other).unwrap();
        let cc = |args: &[&str]| {
            let out = Command::new("cc").current_dir(dir).args(args).output().unwrap();
            assert!(out.status.success(), "{out:?}");
        };
        cc(&["-O2", "-c", "Y.c", "-o", "Y.o"]);
        for order in [["X.o", "Y.o"], ["Y.o", "X.o"]] {
            cc(&[order[0], order[1], "-o", "check"]);
            let out = Command::new(dir.join("check")).output().unwrap();
            assert!(out.status.success(), "{order:?}: {out:?}");
            assert_eq!(out.stdout, expected, "{order:?}");
        }
    }

    #[test]
    fn swift_calls_of_import_zero_keep_their_order() {
        // The first definition becomes import zero when optimization ends.
        let ir = r#"
define available_externally void @E() noinline {
  call void @record(i32 1)
  ret void
}
define hidden void @L() noinline {
  call void @record(i32 2)
  ret void
}
define hidden void @A() noinline {
  call void @E()
  call void @L()
  ret void
}
define hidden void @B() noinline {
  call void @L()
  call void @E()
  ret void
}
declare void @record(i32)
"#;
        #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
        link_swift_arm64(ir, r#"
#include <stdio.h>
extern void A(void), B(void);
static int digits;
void record(int n) { digits = 10 * digits + n; }
void E(void) { record(1); }
int main(void) {
    A(); printf("%d ", digits);
    digits = 0;
    B(); printf("%d\n", digits);
    return 0;
}
"#, b"12 21\n");
        for elf in [false, true] {
            let object = swift_arm64(elf, ir);
            assert_eq!(swift_calls(&object, "A"), ["E", "L"]);
            assert_eq!(swift_calls(&object, "B"), ["L", "E"]);
        }
    }

    #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
    #[test]
    fn weak_swift_definitions_cannot_form_a_cycle_after_linking() {
        // X inlined b into a. Y still calls b. The linker can choose
        // Y's a and X's b independently, in which case b must not jump to a.
        let ir: String = ["a", "b"].map(|name| format!(r#"
define weak_odr hidden i32 @{name}(i32 %x) noinline {{
  %y = mul i32 %x, 17
  %z = xor i32 %y, 300
  ret i32 %z
}}
"#)).concat();
        link_swift_arm64(&ir, r#"
#include <unistd.h>
extern int b(int);
__attribute__((weak,visibility("hidden"))) int a(int x) { return b(x); }
int main(void) {
    alarm(2);
    return a(5) != ((5 * 17) ^ 300) || b(5) != ((5 * 17) ^ 300);
}
"#, b"");
    }

    #[test]
    fn calls_to_protected_and_default_swift_exports_stay_distinct() {
        use object::{Object as _, ObjectSymbol as _, SymbolFlags, elf};
        let mut ir = String::new();
        for (name, visibility) in [("p", "protected"), ("q", ""), ("local", "hidden")] {
            ir += &format!(r#"
define {visibility} i32 @{name}(i32 %x) noinline {{
  %y = mul i32 %x, 17
  %z = xor i32 %y, 300
  ret i32 %z
}}
define hidden i32 @call_{name}(i32 %x) noinline {{
  %y = call i32 @{name}(i32 %x)
  %z = add i32 %y, 3
  ret i32 %z
}}
"#);
        }
        let object = swift_arm64(true, &ir);
        let file = object::File::parse(&*object).unwrap();
        for (name, visibility) in [("p", elf::STV_PROTECTED), ("q", elf::STV_DEFAULT), ("local", elf::STV_HIDDEN)] {
            let SymbolFlags::Elf { st_other, .. } = file.symbol_by_name(name).unwrap().flags() else { panic!("no ELF flags") };
            assert_eq!(st_other & 3, visibility);
            assert_eq!(swift_calls(&object, &format!("call_{name}")), [name]);
        }
    }

    #[test]
    fn shared_swift_entries_keep_their_alignment() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        let mut bad = Vec::new();
        for elf in [false, true] {
            for align in [16, 32, 64] {
                let ir = ["a", "b", "c"].map(|name| format!(r#"
define hidden i64 @{name}(i64 %x, i64 %y) align {align} {{
  %p = mul i64 %x, %y
  %q = xor i64 %p, 12345
  %r = add i64 %q, %x
  ret i64 %r
}}
"#)).concat();
                let object = swift_arm64(elf, &ir);
                let file = object::File::parse(&*object).unwrap();
                for name in ["a", "b", "c"] {
                    if name != "a" {
                        assert_eq!(swift_calls(&object, name), ["a"]);
                    }
                    let name = if elf { name.into() } else { format!("_{name}") };
                    let symbol = file.symbol_by_name(&name).unwrap();
                    let text = file.section_by_index(symbol.section_index().unwrap()).unwrap();
                    if text.align() < align || symbol.address() % align != 0 {
                        bad.push((file.format(), name, align, symbol.address(), text.align()));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "format, symbol, required alignment, address, section alignment: {bad:?}");
    }

    #[test]
    fn the_order_of_the_declarations_changes_no_swift_object() {
        let declared = ["declare ptr @swift_retain_n(ptr returned, i32)", "declare ptr @swift_bridgeObjectRetain_n(ptr, i32)"];
        let object = |[first, second]: [&str; 2]| {
            let ir = format!(
                r#"
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx15.0.0"
define hidden swiftcc void @both(ptr %a, ptr %b) {{
  %c = call ptr @swift_retain_n(ptr %a, i32 2)
  %d = call ptr @swift_bridgeObjectRetain_n(ptr %b, i32 3)
  ret void
}}
{first}
{second}
!llvm.module.flags = !{{!0}}
!0 = !{{i32 1, !"Swift Version", i32 7}}
"#
            );
            // With the IR that a link with Rust or C would read.
            let result = compile(SourceLang::C, &ir, 3, OptSize::None, true).unwrap();
            assert!(result.payload > 0);
            result.object
        };
        assert!(object(declared) == object([declared[1], declared[0]]));
    }

    #[test]
    fn linux_swift_exports_keep_their_elf_visibility_and_autolink_section() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, SymbolFlags, elf};

        let ir = r#"
target datalayout = "e-m:e-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"
@value = protected global i32 42, align 4
@other = hidden global i32 7, align 4
@libs = private constant [12 x i8] c"-lswiftCore\00", section ".swift1_autolink_entries", align 8
@alias = protected alias i32, ptr @value
@llvm.used = appending global [2 x ptr] [ptr @libs, ptr @readValue], section "llvm.metadata"
define protected swiftcc i32 @readValue() {
entry:
  %v = load i32, ptr @value, align 4
  ret i32 %v
}
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"Swift Version", i32 7}
"#;
        for arch in ["aarch64", "x86_64"] {
            let ir = ir.replace("aarch64", arch);
            let result = compile(SourceLang::C, &ir, 3, OptSize::None, false).unwrap();
            let file = object::File::parse(&*result.object).unwrap();
            assert_eq!(file.format(), object::BinaryFormat::Elf);
            let visibility = |name| match file.symbol_by_name(name).unwrap().flags() {
                SymbolFlags::Elf { st_other, .. } => st_other & 3,
                _ => panic!("missing ELF flag"),
            };
            assert_eq!(visibility("value"), elf::STV_PROTECTED);
            assert_eq!(visibility("readValue"), elf::STV_PROTECTED);
            assert_eq!(visibility("alias"), elf::STV_PROTECTED);
            let section = file.symbol_by_name("readValue").unwrap().section_index().unwrap();
            let object::SectionFlags::Elf { sh_flags } = file.section_by_index(section).unwrap().flags() else { panic!("no flags") };
            assert_ne!(sh_flags & u64::from(elf::SHF_GNU_RETAIN), 0);
            assert_eq!(visibility("other"), elf::STV_HIDDEN);
            let libs = file.section_by_name(".swift1_autolink_entries").unwrap();
            assert_eq!(libs.data().unwrap(), b"-lswiftCore\0");
            assert_eq!(libs.flags(), object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_GNU_RETAIN | elf::SHF_EXCLUDE) });
            let not_swift = ir.replace("Swift Version", "C source");
            assert!(compile(SourceLang::C, &not_swift, 3, OptSize::None, false).is_err());
        }
    }

    #[test]
    fn only_constant_swift_metadata_with_relative_elf_relocations_is_read_only() {
        use object::{Object as _, ObjectSection as _, SectionFlags, elf};

        let ir = r#"
target datalayout = "e-m:e-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"
@value = hidden global i32 42, align 4
@metadata = hidden constant i32 trunc (i64 sub (i64 ptrtoint (ptr @value to i64), i64 ptrtoint (ptr @metadata to i64)) to i32), section "swift5_typeref", align 4
@absolute = hidden constant ptr @value, section "swift5_capture", align 8
@mutable = hidden global i32 1, section "swift5_fieldmd", align 4
@other = hidden constant i32 trunc (i64 sub (i64 ptrtoint (ptr @value to i64), i64 ptrtoint (ptr @other to i64)) to i32), section "custom", align 4
@llvm.used = appending global [1 x ptr] [ptr @metadata], section "llvm.metadata"
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"Swift Version", i32 7}
"#;
        for arch in ["aarch64", "x86_64"] {
            let ir = ir.replace("aarch64", arch);
            let mixed = ir.replace("swift5_fieldmd", "swift5_typeref");
            // The ELF writer can resolve a relative offset to a hidden
            // definition statically even outside Swift. An imported symbol
            // still needs a fixup in an ordinary section.
            let imported = ir.replace("hidden global i32 42", "external global i32");
            for (source, write, custom_write) in [
                (ir.clone(), false, false),
                (ir.replace("Swift Version", "C source"), false, false),
                (mixed, true, false),
                (imported.clone(), false, true),
                (imported.replace("Swift Version", "C source"), true, true),
            ] {
                let result = compile(SourceLang::C, &source, 3, OptSize::None, false).unwrap();
                let file = object::File::parse(&*result.object).unwrap();
                let flags = |name| {
                    let SectionFlags::Elf { sh_flags } = file.section_by_name(name).unwrap().flags() else { panic!("no flags") };
                    sh_flags as u32
                };
                let metadata = flags("swift5_typeref");
                assert_ne!(metadata & elf::SHF_GNU_RETAIN, 0);
                assert_eq!(metadata & elf::SHF_WRITE != 0, write, "{arch} {source}");
                assert_ne!(flags("swift5_capture") & elf::SHF_WRITE, 0);
                assert_eq!(flags("custom") & elf::SHF_WRITE != 0, custom_write, "{arch} {source}");
            }
        }
    }

    #[test]
    fn autolink_requires_the_ordered_linux_objects_and_one_consumer() {
        let plan = plan("-O a.swift b.swift -o app").unwrap();
        let jobs = "/t/swift-frontend -frontend -c -primary-file a.swift b.swift -target aarch64-unknown-linux-gnu -o a.o\n\
                    /t/swift-frontend -frontend -c a.swift -primary-file b.swift -target aarch64-unknown-linux-gnu -o b.o\n\
                    /t/swift-autolink-extract a.o b.o -o x.autolink\n\
                    /t/clang a.o b.o @x.autolink -o app";
        assert!(Commands::read(jobs, &plan).unwrap().autolink.is_some());
        for malformed in [
            jobs.replace("linux", "freebsd"),
            jobs.replace("extract a.o b.o", "extract b.o a.o"),
            jobs.replace("extract a.o b.o", "extract a.o"),
            jobs.replace("extract a.o b.o", "extract a.o b.o lib.a"),
            jobs.replace("extract a.o b.o -o", "extract a.o b.o -x"),
            jobs.replace("@x.autolink", ""),
            jobs.replace("@x.autolink", "-Xlinker @x.autolink"),
            jobs.replace("@x.autolink", "@x.autolink @x.autolink"),
            jobs.replace("@x.autolink", "<swift-autolink-response> @x.autolink"),
            jobs.replace(".autolink", ".rsp"),
        ] {
            assert!(Commands::read(&malformed, &plan).is_err(), "{malformed}");
        }
    }

    #[test]
    fn commands_of_swiftc_s_plan() {
        let images = plan("-O a.swift b.swift -o app").unwrap();
        let text = "/t/usr/bin/swift-frontend -frontend -c -primary-file a.swift b.swift -O -module-name app -o /tmp/d/a-1.o\n\
                    /t/usr/bin/swift-frontend -frontend -c a.swift -primary-file b.swift -O -module-name app -o /tmp/d/b-1.o\n\n\
                    /t/usr/bin/clang /tmp/d/a-1.o /tmp/d/b-1.o -Xlinker -rpath -Xlinker @executable_path -o app\n";
        let c = Commands::read(text, &images).unwrap();
        assert_eq!(c.units.iter().map(|u| (u.label.as_str(), u.planned.as_str())).collect::<Vec<_>>(), [("a.swift", "/tmp/d/a-1.o"), ("b.swift", "/tmp/d/b-1.o")]);
        assert_eq!((c.units[0].option("-module-name"), c.units[0].option("-target")), (Some("app"), None));
        assert_eq!(c.link.as_ref().map(Vec::len), Some(9));
        let command = c.units[1].command("-emit-ir", Path::new("/x/1.ll"), Path::new("/x/1.d"));
        let args: Vec<_> = command.get_args().map(|a| a.to_str().unwrap()).collect();
        let want = "-frontend -emit-ir a.swift -primary-file b.swift -O -module-name app -emit-dependencies-path /x/1.d -o /x/1.ll";
        assert_eq!(args.join(" "), want);

        let objects = plan("-O -c a.swift -wmo").unwrap();
        let module = "/t/swift-frontend -frontend -c a.swift -O -module-name 'a b' -o a.o\n";
        assert_eq!(Commands::read(module, &objects).unwrap().units[0].label, "module a b");

        let one = "/t/swift-frontend -frontend -c -primary-file a.swift -O -o a.o";
        let link = "/t/clang a.o -o app";
        let image = plan("-O a.swift -o app").unwrap();
        let cases: &[(&Plan, String, &str)] = &[
            (&objects, String::new(), "not one Forge knows"),
            (&objects, format!("{one}\n{link}"), "swiftc also runs clang"),
            (&image, one.to_string(), "not one Forge knows"),
            (&image, format!("{one}\n{link}\n/t/dsymutil app"), "swiftc also runs dsymutil after the link"),
            (&image, format!("{one}\n/t/clang b.o -o app"), "does not take the object of a.swift once"),
            (&image, format!("{one}\n/t/clang a.o a.o -o app"), "does not take the object of a.swift once"),
            (&image, format!("{one}\n/t/clang @/tmp/x.resp"), "a response file"),
            (&objects, "/t/swift-frontend -frontend -emit-module a.swift -o a.o".into(), "its frontend with -emit-module"),
            (&objects, format!("{one} -emit-module-path x"), "swiftc gives its frontend -emit-module-path"),
            (&objects, format!("{one} -serialize-diagnostics-path x"), "swiftc gives its frontend -serialize-diagnostics-path"),
            (&objects, format!("{one} -o b.o"), "several objects"),
            (&objects, format!("{one} -primary-file b.swift"), "several files at once"),
            (&objects, one.replace("a.swift", "c.swift"), "does not read a.swift"),
            (&objects, format!("{one} 'open"), "cannot read"),
        ];
        for (plan, text, why) in cases {
            let got = Commands::read(text, plan).unwrap_err();
            assert!(got.contains(why), "{text}: {got}");
        }
    }

    #[test]
    fn words_of_a_quoted_command() {
        let read = |line: &str| words(line).map(|w| w.join("|"));
        assert_eq!(read("a 'b c' d'e'f  g\\ h ''").as_deref(), Some("a|b c|def|g h|"));
        assert_eq!(read("'it'\\''s'").as_deref(), Some("it's"));
        for line in ["", "  ", "'open", "a \"b\"", "$x", "a \\"] {
            assert_eq!(read(line), None, "{line}");
        }
    }

    #[test]
    fn linux_resource_inputs_cover_missing_modules_and_header_changes() {
        let temp = PrivateDir::new("swift-resources").unwrap();
        let cwd = temp.path().canonicalize().unwrap();
        fs::write(cwd.join("main.swift"), "import Runtime").unwrap();
        let p = plan("-target x86_64-unknown-linux-gnu -resource-dir sysroot/lib/swift -c -O main.swift").unwrap();
        let input = || files_of(&p, &cwd);
        let empty = input().unwrap();
        let resources = cwd.join("sysroot/lib/swift");
        let module = resources.join("linux/Runtime.swiftmodule");
        let header = resources.join("shims/runtime.h");
        fs::create_dir_all(&module).unwrap();
        fs::create_dir_all(header.parent().unwrap()).unwrap();
        let module = module.join("x86_64-unknown-linux-gnu.swiftinterface");
        fs::write(&module, "public let x: Int").unwrap();
        fs::write(&header, "#define VALUE 13").unwrap();
        let before = input().unwrap();
        assert_ne!(before, empty);
        fs::write(&module, "public let y: Int").unwrap();
        let after = input().unwrap();
        assert_ne!(after, before);
        fs::write(&header, "#define VALUE 12").unwrap();
        assert_ne!(after, input().unwrap());
        #[cfg(unix)]
        {
            fs::remove_file(&header).unwrap();
            std::os::unix::fs::symlink(&module, &header).unwrap();
            assert!(input().is_err());
        }
    }

    #[test]
    fn linux_sdk_inputs_include_clang_module_discovery() {
        let temp = PrivateDir::new("swift-sdk").unwrap();
        let cwd = temp.path().canonicalize().unwrap();
        fs::write(cwd.join("main.swift"), "#if canImport(Overlay)\n#endif").unwrap();
        let p = plan("-target aarch64-unknown-linux-gnu -sdk sdk -resource-dir sdk/usr/lib/swift -c -O main.swift").unwrap();
        let input = || files_of(&p, &cwd);
        let include = cwd.join("sdk/usr/include/Overlay");
        fs::create_dir_all(&include).unwrap();
        fs::create_dir_all(cwd.join("sdk/usr/lib/swift/linux")).unwrap();
        let missing = input().unwrap();
        let map = include.join("module.modulemap");
        fs::write(&map, "module Overlay {}").unwrap();
        let present = input().unwrap();
        assert_ne!(missing, present);
        let sdk = plan("-target aarch64-unknown-linux-gnu -sdk sdk -c -O main.swift").unwrap();
        assert_eq!(files_of(&sdk, &cwd).unwrap(), present);
        let host = plan("-target aarch64-unknown-linux-gnu -sdk / -c -O main.swift").unwrap();
        assert!(host.sysroot.is_none());
        fs::write(&map, "module Example {}").unwrap();
        assert_ne!(present, input().unwrap());
    }

    // Keep each revision outside the cache's recent-write window on Windows.
    fn write_settled_input(path: &Path, text: &str, revision: u64) {
        let mut file = fs::File::create(path).unwrap();
        file.write_all(text.as_bytes()).unwrap();
        file.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1_600_000_000 + 10 * revision)).unwrap();
    }

    /// The headers of a Linux host are in no dependency file: they belong to
    /// `[system]` modules.
    #[test]
    fn linux_host_headers_are_inputs_unless_a_sysroot_replaces_them() {
        let temp = PrivateDir::new("swift-host").unwrap();
        let cwd = temp.path().canonicalize().unwrap();
        write_settled_input(&cwd.join("main.swift"), "import Glibc", 0);
        let linux = "-target aarch64-unknown-linux-gnu -c -O main.swift";
        for args in [linux.to_string(), format!("-sdk / {linux}"), format!("-resource-dir lib/swift {linux}")] {
            let host = plan(&args).unwrap().host;
            for dir in ["/usr/include", "/usr/local/include", "/include"] {
                assert!(host.contains(&dir.into()), "{args}: {dir}");
            }
            assert!(!host.contains(&"/usr/lib/gcc".into()));
        }
        assert!(plan(&format!("-cxx-interoperability-mode=default {linux}")).unwrap().host.contains(&"/usr/lib/gcc".into()));
        for args in [format!("-sdk sdk {linux}"), "-target arm64-apple-macosx14.0 -c -O main.swift".into()] {
            assert!(plan(&args).unwrap().host.is_empty(), "{args}");
        }
        let mut p = plan(linux).unwrap();
        p.host = vec![cwd.join("local"), cwd.join("include")];
        let input = || files_of(&p, &cwd).unwrap();
        let mut seen = vec![input()];
        for (name, text) in [("include/stdlib.h", "#define EXIT_FAILURE 1"), ("include/stdlib.h", "#define EXIT_FAILURE 2"), ("local/stdlib.h", "")] {
            fs::create_dir_all(cwd.join(name).parent().unwrap()).unwrap();
            write_settled_input(&cwd.join(name), text, seen.len() as u64);
            assert!(!seen.contains(&input()), "{name}: {text}");
            assert_eq!(input(), input());
            seen.push(input());
        }
    }

    /// The cross compilers of Debian have the C library of their target in
    /// `/usr/TRIPLE/include`, before `/usr/include`.
    #[test]
    fn the_c_library_of_a_cross_compiler_is_an_input() {
        let temp = PrivateDir::new("swift-cross").unwrap();
        let cwd = temp.path().canonicalize().unwrap();
        write_settled_input(&cwd.join("main.swift"), "import Glibc", 0);
        let mut p = plan("-target x86_64-unknown-linux-gnu -resource-dir lib/swift -c -O main.swift").unwrap();
        for dir in &mut p.host {
            *dir = cwd.join(dir.strip_prefix("/").unwrap());
        }
        let input = || files_of(&p, &cwd).unwrap();
        let mut seen = vec![input()];
        for (name, text) in [
            ("usr/x86_64-linux-gnu/include/stdlib.h", "#define EXIT_FAILURE 1"),
            ("usr/x86_64-linux-gnu/include/stdlib.h", "#define EXIT_FAILURE 2"),
            // Clang looks there only if it finds the GCC of the target.
            ("usr/lib/gcc-cross/x86_64-linux-gnu/13/crtbegin.o", ""),
            ("usr/lib/gcc/x86_64-linux-gnu/14/crtbegin.o", ""),
        ] {
            fs::create_dir_all(cwd.join(name).parent().unwrap()).unwrap();
            write_settled_input(&cwd.join(name), text, seen.len() as u64);
            assert!(!seen.contains(&input()), "{name}: {text}");
            assert_eq!(input(), input());
            seen.push(input());
        }
        fs::remove_dir_all(cwd.join("usr/x86_64-linux-gnu")).unwrap();
        assert_eq!(seen[0], input());
        // What is not for Linux is not read.
        fs::create_dir_all(cwd.join("usr/x86_64-w64-mingw32/include")).unwrap();
        assert_eq!(seen[0], input());
    }

    #[test]
    fn native_cxx_inputs_include_search_order_changes_and_reject_unknown_files() {
        let temp = PrivateDir::new("swift-cxx-test").unwrap();
        let cwd = temp.path().canonicalize().unwrap();
        let p = plan("-I first -cxx-interoperability-mode=default -Isecond -O main.swift").unwrap();
        assert_eq!(p.includes, ["first", "second"]);
        assert!(p.no_store.is_none() && p.no_forge.is_some());
        fs::write(cwd.join("main.swift"), "import Number").unwrap();
        let input = || files_of(&p, &cwd);
        let empty = input().unwrap();
        assert_eq!(empty.get(&cwd.join("first")), Some(&None));
        fs::create_dir(cwd.join("second")).unwrap();
        let header = cwd.join("second/n.h");
        fs::write(&header, "#define VALUE 13").unwrap();
        let present = input().unwrap();
        assert_ne!(present, empty);
        fs::write(&header, "#define VALUE 14").unwrap();
        let changed = input().unwrap();
        assert_ne!(changed, present);
        fs::create_dir(cwd.join("first")).unwrap();
        fs::copy(&header, cwd.join("first/n.h")).unwrap();
        assert_ne!(input().unwrap(), changed);
        for unknown in ["#if __has_include(<other.h>)", "#include \"../n.h\"", "#include \"/tmp/n.h\"", "#include <../n.h>", "#include </n.h>"] {
            fs::write(&header, unknown).unwrap();
            assert!(input().is_err(), "{unknown}");
        }
        fs::write(&header, "").unwrap();
        let map = cwd.join("second/module.modulemap");
        for (text, known) in [("header \"n.h\"", true), ("header \"../n.h\"", false), ("umbrella \"/n\"", false), ("} extern module M \"m\" module O {", false)]
        {
            fs::write(&map, format!("module N [system] {{ {text} }}")).unwrap();
            assert_eq!(input().is_ok(), known, "{text}");
        }
        fs::remove_file(&map).unwrap();
        fs::File::create(&header).unwrap().set_len(65 << 20).unwrap();
        assert!(input().is_err());
        #[cfg(unix)]
        {
            fs::remove_file(&header).unwrap();
            std::os::unix::fs::symlink(cwd.join("first/n.h"), &header).unwrap();
            assert!(input().is_err());
        }
    }

    #[test]
    fn a_local_header_can_shadow_one_from_the_sdk() {
        for line in ["\u{feff}#include \"iso646.h\"\n", "#pragma once\r#include \"iso646.h\"\r", "#inc\\\n\rlude \"iso646.h\"\n", "??=include \"iso646.h\"\n"] {
            assert_eq!(quoted_includes(line), Ok(strings(&["iso646.h"])), "{line:?}");
        }
        for line in ["#/**/include \"iso646.h\"", "/* x */#include \"iso646.h\"", "/* x\n y */ %:include \"iso646.h\""] {
            assert!(quoted_includes(line).is_err(), "{line}");
        }
    }

    #[test]
    fn files_a_header_includes() {
        let text = "#include \"a.h\"\n # import \"d/b.h\" // x\n#include <stdio.h>\nint include;\n#pragma once\n#define X 1\n#if X\n#endif\n";
        assert_eq!(quoted_includes(text), Ok(strings(&["a.h", "d/b.h"])));
        // A directive can go on over several lines, at any place of it.
        let text = "#include \\\n  \"a.h\"\n#inc\\\nlude \"b.h\"\r\n#import \\  \n \"c.h\"\n%: include \"d.h\"\n";
        assert_eq!(quoted_includes(text), Ok(strings(&["a.h", "b.h", "c.h", "d.h"])));
        // A NUL is a space, but does not join a line that ends in `\\` to the next.
        let text = "\0#\0include\0\"a.h\"\n// on \\\0\n#include \"b.h\"\n";
        assert_eq!(quoted_includes(text), Ok(strings(&["a.h", "b.h"])));
        for text in [
            "const char *stamp = __TIMESTAMP__;\n",
            "#define NOW __TI\\\nME__\n",
            "#define TODAY __DATE__\n",
            "#define JOIN(a,b) a ## b\n",
            "#define JOIN(a,b) a %:%: b\n",
            "#define JOIN(a,b) a ??=??= b\n",
            "#define JOIN(a,b) a ??=# b\n",
            "#define JOIN(a,b) a #??= b\n",
            "#define JOIN(a,b) a /* two\nlines */ ## b\n",
            "#def\\\nine JOIN(a,b) a #\\\n# b\n",
            "#include X\n",
            "#include \"open\n",
            "#if __has_include(\"a.h\")\n",
            "#if defined(X) && \\\n    __has_include(\"a.h\")\n",
            "#if \\\r\n __has_include(\"a.h\")\r\n",
            "#if __has_\\\ninclude(\"a.h\")\n",
            "#define ASKS(f) __has_include(f)\n",
            "#if 1 \\\n && __has_embed(\"a.h\")\n",
            "#if __has_include_next(\"a.h\")\n",
        ] {
            assert!(quoted_includes(text).is_err(), "{text}");
        }
    }

    #[test]
    fn toolchains_are_where_usr_bin_is() {
        let of = |path: &'static str| toolchain_of(Path::new(path)).and_then(Path::to_str);
        assert_eq!(of("/X/XcodeDefault.xctoolchain/usr/bin/swift-frontend"), Some("/X/XcodeDefault.xctoolchain"));
        for path in ["/usr/bin/swift-frontend", "/opt/demo/bin/swift-frontend", "/opt/demo/swift/bin/swift-frontend", "/a/notusr/bin/swift-frontend", "swift-frontend"] {
            assert_eq!(of(path), None, "{path}");
        }
    }

    #[test]
    fn files_a_dependency_file_names() {
        let names = |text: &str| dependencies(text).iter().map(|f| f.to_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(names("/x/0.ll : a.swift /s/a\\ b.h /s/c$$d.h\n"), ["a.swift", "/s/a b.h", "/s/c$d.h"]);
        assert_eq!(names("0.ll: a.swift\n\n"), ["a.swift"]);
        assert!(names("").is_empty() && names("0.ll : \n").is_empty());
    }

    #[test]
    fn several_frontends_at_once_keep_their_order() {
        for jobs in [1, 3, 8] {
            let items: Vec<usize> = (0..20).collect();
            let got = side_by_side(jobs, &items, |n| if n == 7 { Err(io::Error::other("seven")) } else { Ok(n * 2) });
            let got: Vec<_> = got.into_iter().map(Result::ok).collect();
            assert_eq!(got, items.iter().map(|&n| (n != 7).then_some(n * 2)).collect::<Vec<_>>());
        }
    }
}
