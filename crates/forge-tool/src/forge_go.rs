//! `forge go`: the official `go` command, with Forge's build store as Go's
//! build cache.
//!
//! The go command stays in charge. It computes every action ID, runs the
//! stock compiler, assembler and linker, and decides what is stale. Forge
//! answers its cache requests (`GOCACHEPROG`, the protocol of
//! `cmd/go/internal/cacheprog`): a second checkout, an empty `GOCACHE` or a
//! fresh CI worker takes the packages another build compiled from the store.
//!
//! * `off` (`FORGE_GO=off`, `--forge-mode=off`): `go` runs untouched.
//! * `cache`: `GOCACHEPROG` is this binary
//!   (`forge go --forge-internal-cacheprog`), unless the user has one.
//! * `forge` (the build default): the same, and the user's packages are compiled by the
//!   toolchain's own compiler built with Forge's code generation
//!   ([`overlay`]): a function that matches one of a few verified shapes gets
//!   Forge's AArch64 or x86-64 code ahead of Go's, behind guards that send
//!   every other call to Go's code ([`codegen`], [`lanes`], [`a64`], [`x64`]),
//!   and others are compiled whole ([`general`], [`flow`]).
//!   A profile or `--forge-go-only` narrows down which functions do
//!   ([`profile`]). The standard library, every
//!   compile Forge leaves to Go (`-race`, `-msan`, `-asan`, coverage, `-N`,
//!   another Go version the command switched to) and every command Forge
//!   cannot serve (another GOARCH or GOOS, a GOEXPERIMENT, an unknown Go, a
//!   `-toolexec` on the command line) use Go's compiler alone.
//!
//! In `forge` mode the go command gets `-gcflags=all=-forge=<mark>
//! -gcflags=std=` ahead of the user's `GOFLAGS`, and the mark joins any
//! `-gcflags` of the user's. The go command hashes it into the cache key of
//! each of the user's packages, so what one mode compiled is never served to
//! the other; the mark changes with the compiler, with the forge executable,
//! with the choice of functions and with the `FORGE_*` settings of its code
//! generation. Forge's
//! `-toolexec` takes it off again and runs the compiles that carry it with
//! Forge's compiler, and again with Go's when that one or its helper fails.
//! The standard library keeps the keys of `cache` mode, and shares their
//! entries.
//!
//! `--forge-explain` (or `FORGE_TIME=1`) also runs each tool of the toolchain
//! through `forge go --forge-internal-toolexec` (`-toolexec`, in `GOFLAGS`)
//! and ends with what the cache served and the compiles, assemblies and links
//! that ran, on stderr. Nothing of it goes to stdout.
//!
//! A cache entry is a manifest of the store under a key that hashes a
//! versioned namespace, the trust scope (`FORGE_GO_SCOPE`) and Go's opaque
//! action ID. It records Go's output ID (the SHA-256 of the output), the size
//! and the BLAKE3 blob. A put is checked against its output ID before anything
//! is kept. The go command reads outputs from files (`DiskPath`): they are
//! staged in `<GOCACHE>/forge-go-v1/`, where `cmd/go` copies from instead of
//! renaming (`cmd/go/internal/work/shell.go`), and stay there until they have
//! not been used for five days. Whatever is wrong with an entry makes a miss,
//! and the go command compiles.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::fs;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde_json::{Value, json};

use crate::hash::{self, Hasher};
use crate::ir_front_end::{Mode, driver_mode};
use crate::private_tmp::PrivateDir;
use crate::sha256::Sha256;
use crate::store::{self, Manifest, Output, RestorePolicy, Store};

mod a64;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod ahead;
mod bootstrap;
mod codegen;
mod flow;
mod general;
mod lanes;
mod overlay;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod probes;
mod profile;
#[cfg(target_os = "macos")]
mod put_file;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod relink;
#[cfg(target_os = "macos")]
mod restore;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod unchanged;
mod x64;

/// `FORGE_GO=off|cache|forge`.
pub(crate) const MODE_ENV: &str = "FORGE_GO";
pub(crate) const MODE_ALIAS: &str = "FORGE_GO_MODE";
/// The trust scope of the entries a build reads and writes: builds of one
/// scope never read what another wrote.
pub(crate) const SCOPE_ENV: &str = "FORGE_GO_SCOPE";
/// A CPU profile whose hot functions alone get Forge's code, or `off` to do
/// without the one Go has (`-pgo`).
const PROFILE_ENV: &str = "FORGE_GO_PROFILE";
const SDK_ENV: &str = "FORGE_GO_SDK";
/// The `FORGE_GO*` settings: the mode, the scope of the cache and the
/// profile. None reaches a Rust compilation: the plugin knows them (`lto.rs`)
/// and the front-end keeps them out of keys.
#[cfg(test)]
pub(crate) const SETTINGS: &[&str] = &[MODE_ENV, MODE_ALIAS, SCOPE_ENV, PROFILE_ENV, "FORGE_GO_NOOP", SDK_ENV];

/// The store root of the helper, as `forge go` resolved it.
const STORE_ENV: &str = "__FORGE_GO_STORE";
/// The directory where the helper and the tool wrapper leave their counts.
const STATS_ENV: &str = "__FORGE_GO_STATS";
/// The one-shot, private build cache of the just-built compiler.
const BOOTSTRAP_ENV: &str = "__FORGE_GO_BOOTSTRAP";
/// A `-toolexec` of the user's `GOFLAGS`, which Forge's wrapper runs the tools through.
const NEXT_TOOLEXEC_ENV: &str = "__FORGE_GO_TOOLEXEC_NEXT";
const CACHEPROG_FLAG: &str = "--forge-internal-cacheprog";
const TOOLEXEC_FLAG: &str = "--forge-internal-toolexec";
/// The flag of the code generation helper the patched compiler starts.
const CODEGEN_FLAG: &str = "--forge-internal-codegen";
const RUN_FLAG: &str = "--forge-internal-run";
const RUN_ENV: [(&str, &str); 2] = [("GOFLAGS", "__FORGE_GO_ORIGINAL_FLAGS"), ("GOCACHEPROG", "__FORGE_GO_ORIGINAL_CACHEPROG")];
const INTERNAL: &[&str] = &[
    STORE_ENV,
    BOOTSTRAP_ENV,
    STATS_ENV,
    NEXT_TOOLEXEC_ENV,
    COMPILE_ENV,
    MARK_ENV,
    VERSION_ENV,
    CODEGEN_ENV,
    FAILED_ENV,
    profile::ONLY_ENV,
    profile::PROFILE_ENV,
    profile::DIGEST_ENV,
    "__FORGE_GO_RELINK",
    "__FORGE_GO_DRIVER",
    "__FORGE_GO_ASM",
    "__FORGE_GO_LINKER_ID",
];
/// For Forge's wrapper, in `forge` mode: the compiler with Forge's code
/// generation, and the mark of the compiles it runs.
const COMPILE_ENV: &str = "__FORGE_GO_COMPILE";
const MARK_ENV: &str = "__FORGE_GO_MARK";
/// The Go version that compiler is: it compiles for no other.
const VERSION_ENV: &str = "__FORGE_GO_OVERLAY_VERSION";
/// For that compiler: the helper to start, and the file it creates when the
/// helper fails.
const CODEGEN_ENV: &str = "__FORGE_GO_CODEGEN";
const FAILED_ENV: &str = "__FORGE_GO_FAILED";
/// The compiler flag of the mark (`-gcflags`), which Forge's wrapper removes.
const MARK_FLAG: &str = "-forge=";

/// Bumped when what the store keeps for an action changes.
const NAMESPACE: &str = "go-v1";
const DEFAULT_SCOPE: &str = "local";
/// The directory of `GOCACHE` the outputs are staged in.
const STAGE_DIR: &str = "forge-go-v1";
/// What marks a manifest of this cache.
const CRATE: &str = "go";
const OUTPUT_NAME: &str = "go-output";
const OUTPUT_ID_KEY: &str = "GO_OUTPUT_ID";
const ACTION_ID_KEY: &str = "GO_ACTION_ID";
const STAGED_KEY: &str = "GO_STAGED_FILE";
const OUTPUT_CHECK: &str = "GO_OUTPUT_CHECK";
/// Go's IDs are SHA-256 sized; a longer action ID is not Go's.
const MAX_ACTION_ID: usize = 64;
/// A request object of the protocol is a short line.
const MAX_REQUEST: usize = 1 << 20;
/// Base64 characters decoded at a time.
const BODY_CHUNK: usize = 256 << 10;
/// Staged outputs unused for this long go away.
const TRIM_AGE: Duration = Duration::from_secs(5 * 24 * 3600);
/// How often the staging directory is trimmed.
const TRIM_INTERVAL: Duration = Duration::from_secs(24 * 3600);
/// A staged output used again gets a new time once it is this old.
const REFRESH_AGE: Duration = Duration::from_secs(3600);

const BASE64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;
/// Go pads, but a writer that does not is not wrong about the bytes.
const BASE64_LENIENT: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::GeneralPurposeConfig::new().with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
);

// Do not bootstrap a compiler for metadata queries. An explicit forge
// setting still works with "go version" to prepare or verify the compiler.
fn default_mode(action: Option<&str>) -> Mode {
    match action {
        Some("build" | "test" | "run" | "install" | "vet") => Mode::Forge,
        _ => Mode::Cache,
    }
}

fn usage() -> &'static str {
    "usage: forge go [--forge-mode=off|cache|forge] [--forge-go-only=NAMES] [--forge-explain] <go command and arguments>

Runs the go command (`go` on PATH) with Forge's build store as Go's build cache
(GOCACHEPROG): a second checkout, an empty GOCACHE or a fresh CI worker reuses
what another build compiled. Everything after the Forge options goes to the go
command unchanged: `forge go build ./...`, `forge go test -run X ./...`.

  --forge-mode=MODE   forge (default for builds): cache and Forge code generation
                      for your packages on arm64 and amd64, Darwin or Linux,
                      Go 1.24 or later. The compiler builds once per toolchain.
                      If setup fails, Go compiles with the cache and a diagnostic.
                      cache: Go's compiler and the store. off: Go alone.
                      Environment: FORGE_GO, then FORGE_GO_MODE
  --forge-install-compiler DIR
                      install a compiler for this GOROOT in a new directory.
                      Set FORGE_GO_SDK to its absolute path for forge mode
  --forge-go-only=NAMES
                      in mode forge, Forge's code for these functions only: names
                      (`Sum`, `pkg.Sum`, `example.com/pkg.Sum`) with `*` for any
                      characters, separated by commas
  --forge-explain     end with what the cache served, what Forge compiled and the
                      compiles, assemblies and links that ran, on stderr
                      (FORGE_TIME=1 prints it too)

In mode forge, FORGE_GO_PROFILE=FILE (a CPU profile) keeps Forge's code for the hot
functions of the profile, as does one given to Go (-pgo, default.pgo). Without a
profile, or with FORGE_GO_PROFILE=off, every function that matches gets it.

A GOCACHEPROG of your own is kept. FORGE_GO_SCOPE names the trust scope of the
entries (default: local): builds of one scope never read what another wrote.
Help on the go command: forge go help."
}

#[derive(Debug, Default, PartialEq, Eq)]
struct GoArgs {
    mode: Option<Mode>,
    explain: bool,
    /// The patterns of `--forge-go-only`.
    only: Vec<String>,
    /// The go command's arguments, as given.
    rest: Vec<String>,
}

/// Forge's options come first. The first argument that is not one, and all
/// after it, are the go command's: `go run . --forge-explain` passes the flag
/// to the program. A `--` ends Forge's options and is dropped.
fn parse_args(args: &[String]) -> Result<GoArgs, String> {
    let mut parsed = GoArgs::default();
    let mut i = 0;
    while let Some(arg) = args.get(i) {
        let Some(option) = arg.strip_prefix("--forge-") else {
            if arg == "--" {
                i += 1;
            }
            break;
        };
        let mode = |value: &str| Mode::from_name(value).ok_or_else(|| format!("--forge-mode={value} is not `off`, `cache` or `forge`"));
        let only = |value: &str| Some(profile::patterns(value)).filter(|p| !p.is_empty()).ok_or("--forge-go-only needs the names of functions");
        match option.split_once('=') {
            None if option == "explain" => parsed.explain = true,
            None if option == "mode" => {
                i += 1;
                parsed.mode = Some(mode(args.get(i).ok_or("--forge-mode needs a value")?)?);
            }
            Some(("mode", value)) => parsed.mode = Some(mode(value)?),
            None if option == "go-only" => {
                i += 1;
                parsed.only.extend(only(args.get(i).map_or("", String::as_str))?);
            }
            Some(("go-only", value)) => parsed.only.extend(only(value)?),
            _ => return Err(format!("unknown option `{arg}`")),
        }
        i += 1;
    }
    parsed.rest = args[i..].to_vec();
    Ok(parsed)
}

// A leading -C belongs to cmd/go. A later one belongs to the command.
fn subcommand(args: &[String]) -> usize {
    match args.first().map(String::as_str) {
        Some("-C" | "--C") => 2,
        Some(arg) if arg.starts_with("-C=") || arg.starts_with("--C=") => 1,
        _ => 0,
    }
}

// cmd/go executes a run target with its original environment, including
// the temporary compiler switches we set for the build. Remove these in
// its -exec child, without parsing or quoting the program's arguments.
fn run_target(args: &[String]) -> i32 {
    let Some((exe, argv)) = args.split_first() else { return 2 };
    let mut cmd = Command::new(exe);
    cmd.args(argv);
    for name in INTERNAL {
        cmd.env_remove(name);
    }
    for (name, original) in RUN_ENV {
        cmd.env_remove(name).env_remove(original);
        if let Some(value) = std::env::var_os(original) {
            cmd.env(name, value);
        }
    }
    run(cmd)
}

// cmd/go consumes a separate value even if it looks like another flag.
// Unknown flags (including custom vet and test flags) may have either
// arity. Leave the whole invocation to Go instead of guessing.
fn takes_value(action: &str, name: &str) -> Option<bool> {
    match name {
        "C" | "p" | "asmflags" | "compiler" | "buildmode" | "gcflags" | "gccgoflags" | "mod" | "modfile" | "overlay"
        | "installsuffix" | "ldflags" | "pgo" | "pkgdir" | "tags" | "toolexec" | "debug-actiongraph" | "debug-runtime-trace" | "debug-trace" => Some(true),
        "a" | "n" | "v" | "x" | "asan" | "buildvcs" | "json" | "linkshared" | "modcacherw" | "msan" | "race" | "trimpath" | "work" => Some(false),
        "covermode" | "coverpkg" if action != "vet" => Some(true),
        "cover" if action != "vet" => Some(false),
        "o" if matches!(action, "build" | "test") => Some(true),
        "exec" if matches!(action, "run" | "test") => Some(true),
        "vet" if action == "test" => Some(true),
        "c" if action == "test" => Some(false),
        "c" | "vettool" if action == "vet" => Some(true),
        "diff" if action == "vet" => Some(false),
        _ if action == "test" => match name.strip_prefix("test.").unwrap_or(name) {
            "bench" | "benchtime" | "blockprofile" | "blockprofilerate" | "count" | "coverprofile" | "cpu" | "cpuprofile" | "fuzz"
            | "fuzzminimizetime" | "fuzztime" | "list" | "memprofile" | "memprofilerate" | "mutexprofile" | "mutexprofilefraction"
            | "outputdir" | "parallel" | "run" | "shuffle" | "skip" | "timeout" | "trace" => Some(true),
            "artifacts" | "benchmem" | "failfast" | "fullpath" | "short" | "v" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn flag_parts(arg: &str) -> Option<(&str, Option<&str>)> {
    let flag = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-'))?;
    let (name, value) = flag.split_once('=').map_or((flag, None), |(n, v)| (n, Some(v)));
    (!name.is_empty() && !name.starts_with('-')).then_some((name, value))
}

fn go_bool(value: Option<&str>) -> Option<bool> {
    match value {
        None | Some("1" | "t" | "T" | "true" | "TRUE" | "True") => Some(true),
        Some("0" | "f" | "F" | "false" | "FALSE" | "False") => Some(false),
        _ => None,
    }
}

#[derive(Default)]
struct DriverFlags {
    dry_run: Option<bool>,
    trimpath: Option<bool>,
    help: bool,
    toolexec: bool,
    native_run: bool,
    // Indices of the flags themselves, never their separate values.
    gcflags: Vec<usize>,
}

impl DriverFlags {
    fn record(&mut self, name: &str, value: Option<&str>) -> Option<()> {
        match name {
            "n" => self.dry_run = Some(go_bool(value)?),
            "trimpath" => self.trimpath = Some(go_bool(value)?),
            "h" | "help" => self.help = true,
            "toolexec" => self.toolexec = true,
            "exec" | "x" => self.native_run = true,
            _ => {}
        }
        Some(())
    }

    fn parse(args: &[String]) -> Option<Self> {
        let mut flags = Self::default();
        let cmd = subcommand(args);
        let action = args.get(cmd).map(String::as_str);
        if default_mode(action) != Mode::Forge {
            flags.toolexec = args.iter().any(|arg| is_toolexec_flag(arg));
            return Some(flags);
        }
        let action = action?;
        let mut i = cmd + 1;
        let mut packages = false;
        while let Some(arg) = args.get(i) {
            if arg == "--" || (action == "test" && matches!(arg.as_str(), "-args" | "--args")) {
                break;
            }
            if !arg.starts_with('-') || arg == "-" {
                // Only test accepts flags after its package list. A second
                // positional group belongs to the test binary.
                if action != "test" || packages {
                    break;
                }
                packages = true;
                while args.get(i).is_some_and(|s| !s.starts_with('-') || s == "-") {
                    i += 1;
                }
                continue;
            }
            let (name, value) = flag_parts(arg)?;
            flags.record(name, value)?;
            if flags.help {
                break;
            }
            if name == "gcflags" {
                flags.gcflags.push(i);
            }
            // An unknown test flag also changes where the package list ends.
            let separate = match takes_value(action, name) {
                Some(takes_value) => takes_value && value.is_none(),
                None if action == "vet" && value.is_some() => false, // Analyzer option with an explicit value.
                None => return None,
            };
            if separate {
                i += 1;
                args.get(i)?;
            }
            i += 1;
        }
        Some(flags)
    }

    // GOFLAGS has one quoted word per option. Go applies these defaults
    // before explicit flags, including an explicit -n=false.
    fn apply_defaults(&mut self, goflags: &str) -> Option<()> {
        let mut defaults = Self::default();
        for arg in quoted_split(goflags)? {
            let (name, value) = flag_parts(&arg)?;
            defaults.record(name, value)?;
        }
        self.dry_run = self.dry_run.or(defaults.dry_run);
        self.trimpath = self.trimpath.or(defaults.trimpath);
        self.help |= defaults.help;
        self.native_run |= defaults.native_run || defaults.toolexec;
        Some(())
    }

    fn skip_setup(&self) -> bool {
        self.help || self.dry_run == Some(true)
    }

    fn mark_args(&self, args: &[String], mark: &str) -> Vec<String> {
        let mut out = args.to_vec();
        for &i in &self.gcflags {
            if let Some((flag, value)) = args[i].split_once('=') {
                out[i] = format!("{flag}={}", mark_gcflags(value, mark));
            } else {
                out[i + 1] = mark_gcflags(&args[i + 1], mark);
            }
        }
        out
    }
}

fn host_target(name: &str, value: &str) -> bool {
    match name {
        "GOOS" => value == if cfg!(target_os = "macos") { "darwin" } else { std::env::consts::OS },
        "GOARCH" => {
            value
                == match std::env::consts::ARCH {
                    "aarch64" => "arm64",
                    "x86_64" => "amd64",
                    "x86" => "386",
                    other => other,
                }
        }
        _ => false,
    }
}

fn run_prefix(exe: Option<&str>, flags: &DriverFlags, file: &GoEnvFile) -> Option<String> {
    // Don't override a user runner, automatic cross-target execution or printed commands.
    if flags.native_run || flags.toolexec || flags.skip_setup()
        || ["GOOS", "GOARCH"].iter().any(|k| go_setting(&env_var, file, k).is_some_and(|v| !host_target(k, &v)))
    {
        return None;
    }
    quoted_join(&[exe?, "go", RUN_FLAG]).map(|text| format!("-exec={text}"))
}

/// `forge go`, and the helpers the go command runs.
pub(crate) fn cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("--forge-install-compiler") if args.len() == 2 => {
            return match overlay::install_compiler(Path::new(&args[1])) {
                Ok(()) => 0,
                Err(why) => {
                    eprintln!("forge go: {why}");
                    1
                }
            };
        }
        Some(RUN_FLAG) => return run_target(&args[1..]),
        Some(CACHEPROG_FLAG) => return cacheprog(&args[1..]),
        Some(TOOLEXEC_FLAG) => return toolexec(&args[1..]),
        Some(CODEGEN_FLAG) if args.len() == 1 => return codegen::serve(),
        Some("-h" | "--help" | "--forge-help") => {
            println!("{}", usage());
            return 0;
        }
        _ => {}
    }
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("forge: {e}\n{}", usage());
            return 2;
        }
    };
    let index = subcommand(&parsed.rest);
    let action = parsed.rest.get(index).map(String::as_str);
    let default = default_mode(action);
    let mode = driver_mode(parsed.mode, MODE_ENV, MODE_ALIAS, default);
    if mode == Mode::Off {
        if parsed.explain {
            eprintln!("forge go: mode off: the go command runs alone");
        }
        let mut command = Command::new("go");
        command.args(&parsed.rest);
        return run(command);
    }
    let started = Instant::now();
    let report = parsed.explain || forge::ir::time::enabled();
    let exe = std::env::current_exe().ok().and_then(|exe| exe.into_os_string().into_string().ok());
    let at = if index == 0 { 1 } else { 0 };
    let dir = match parsed.rest.get(at).map(String::as_str) {
        Some("-C" | "--C") => parsed.rest.get(at + 1).map(String::as_str),
        Some(arg) => arg.strip_prefix("-C=").or_else(|| arg.strip_prefix("--C=")),
        _ => None,
    };
    let native = || {
        let mut command = Command::new("go");
        command.args(&parsed.rest);
        if report {
            eprintln!("forge go: this command uses the original Go environment");
        }
        run(command)
    };
    if matches!(action, Some("generate" | "tool")) {
        return native();
    }
    let Some(mut flags) = DriverFlags::parse(&parsed.rest) else { return native() };
    let goflags = env_var("GOFLAGS");
    // Avoid even the toolchain probe for explicit help and dry runs.
    if default == Mode::Forge && (goflags.as_deref().is_some_and(|s| flags.apply_defaults(s).is_none()) || flags.skip_setup()) {
        return native();
    }
    // A launcher or automatic toolchain selection can change GOROOT.
    // Reuse the selected compiler's query for the distribution defaults
    // before exporting GOFLAGS. Never run this probe in a cache helper.
    let compiler_env =
        (mode == Mode::Forge).then(|| if flags.toolexec { Err("-toolexec is on the command line".into()) } else { overlay::GoEnv::query(dir) });
    let launched = std::cell::OnceCell::new();
    let launch = || launched.get_or_init(|| launcher_root(dir)).clone();
    let selected = match &compiler_env {
        Some(Ok(env)) => Some(env.goroot.clone()),
        _ if env_var("GOTOOLCHAIN").as_deref() != Some("local") && (report || action == Some("run") || mode == Mode::Cache) => launch(),
        _ => None,
    };
    let file = GoEnvFile::in_dir(&env_var, Path::new(dir.unwrap_or(".")), selected, launch);
    // The selected toolchain or the user's go env file may also supply GOFLAGS.
    if default == Mode::Forge && goflags.is_none()
        && let Some(value) = go_setting(&env_var, &file, "GOFLAGS")
        && (flags.apply_defaults(&value).is_none() || flags.skip_setup())
    {
        return native();
    }
    let runner = match action {
        Some("run") => match run_prefix(exe.as_deref(), &flags, &file) {
            Some(prefix) => Some(prefix),
            None => return native(),
        },
        _ => None,
    };
    let mut forge = Err(String::new());
    if let Some(env) = compiler_env {
        forge = env.and_then(|env| forge_run(exe.as_deref(), &parsed, flags.trimpath.unwrap_or(false), env));
    } else if !parsed.only.is_empty() {
        eprintln!("forge: note: --forge-go-only does nothing in mode {}", mode.name());
    }
    let mark = forge.as_ref().ok().map(|f| f.mark.as_str());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let stock_link = mode == Mode::Cache
        && go_setting(&env_var, &file, "GOCACHEPROG").is_none()
        && relink::stock(&parsed.rest, &go_setting(&env_var, &file, "GOFLAGS").unwrap_or_default());
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let stock_link = false;
    let mut plan = setup(exe.as_deref(), |name| go_setting(&env_var, &file, name), report || mark.is_some() || stock_link, mark, flags.toolexec);
    if forge.is_ok() && plan.goflags.is_none() {
        forge = Err("GOFLAGS cannot carry Forge's -toolexec".into());
    }
    let mut command = Command::new("go");
    let mut argv = match &forge {
        Ok(f) => flags.mark_args(&parsed.rest, &f.mark),
        Err(_) => parsed.rest.clone(),
    };
    if let Some(prefix) = runner {
        let at = index + 1 + subcommand(&argv[index + 1..]);
        if at > argv.len() {
            return native();
        }
        argv.insert(at, prefix);
        for (name, original) in RUN_ENV {
            command.env_remove(original);
            if let Some(value) = std::env::var_os(name) {
                command.env(original, value);
            }
        }
    }
    command.args(argv);
    for name in INTERNAL {
        command.env_remove(name);
    }
    let store = std::path::absolute(Store::default_root()).ok();
    if let (Some(prog), Some(store)) = (&plan.cacheprog, &store) {
        command.env("GOCACHEPROG", prog).env(STORE_ENV, store);
        if let Ok(f) = &forge
            && let Some(tmp) = &f.bootstrap
        {
            command.env(BOOTSTRAP_ENV, tmp.path().join("gocache"));
        }
    }
    if let Some(flags) = &plan.goflags {
        command.env("GOFLAGS", flags);
    }
    if let Some(next) = &plan.next_toolexec {
        command.env(NEXT_TOOLEXEC_ENV, next);
    }
    if let Ok(f) = &forge {
        command.env(COMPILE_ENV, &f.compile).env(MARK_ENV, &f.mark).env(VERSION_ENV, &f.version);
        command.envs(f.choice.env.iter().map(|(name, value)| (name, value)));
        plan.notes.extend(f.choice.notes.iter().cloned());
    }
    let forge_state = match (mode, &forge) {
        (Mode::Forge, Ok(f)) => Some(ForgeState::On { version: &f.version, built: f.built, only: f.choice.text.as_deref() }),
        (Mode::Forge, Err(why)) => Some(ForgeState::Off(why)),
        _ => None,
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    relink::configure(
        &mut command,
        &parsed.rest,
        &go_setting(&env_var, &file, "GOFLAGS").unwrap_or_default(),
        (forge.is_ok() || stock_link) && plan.goflags.is_some() && plan.cacheprog.is_some() && plan.next_toolexec.is_none() && store.is_some(),
        stock_link,
    );
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let receipt =
        forge.as_ref().ok().and_then(|run| unchanged::Receipt::new(&parsed.rest, run, &plan, &go_setting(&env_var, &file, "GOFLAGS").unwrap_or_default()));
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let checking = receipt.is_some();
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let checking = false;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(receipt) = &receipt {
        if forge.as_ref().is_ok_and(|f| f.built.is_none()) && receipt.hit().is_some() {
            if report {
                eprintln!("forge go: verified unchanged executable in {:.1} ms, no tools run", started.elapsed().as_secs_f64() * 1000.0);
            }
            return 0;
        }
        command.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if parsed.explain && command.get_program() != "go" {
        eprintln!("forge go: verified native Go driver {}", Path::new(command.get_program()).display());
    }
    let stats = if report {
        PrivateDir::new("go").map_err(|e| plan.notes.push(format!("no directory for the counts ({e}): nothing to report"))).ok()
    } else {
        None
    };
    if let Some(stats) = &stats {
        command.env(STATS_ENV, stats.path());
    } else {
        if let Some(ForgeState::Off(why)) = forge_state {
            eprintln!("forge go: note: Forge's code generation is off for this command ({why}): falling back to cache mode with Go's compiler");
        }
        for note in &plan.notes {
            eprintln!("forge go: {note}");
        }
        // An exec would abandon the fresh compiler's private GOCACHE.
        if !checking && !forge.as_ref().is_ok_and(|f| f.bootstrap.is_some()) {
            return run(command);
        }
    }
    let status = match crate::child::spawn(&mut command) {
        Ok(mut child) => {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(receipt) = receipt {
                receipt.finish(&mut child)
            } else {
                wait(&mut child)
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            wait(&mut child)
        }
        Err(e) => return not_run(&command, &e),
    };
    if let Some(stats) = &stats {
        let report = Report {
            mode,
            store: plan.cacheprog.as_ref().and(store.as_deref()),
            scope: env_var(SCOPE_ENV).unwrap_or_else(|| DEFAULT_SCOPE.into()),
            kept_cacheprog: plan.kept_cacheprog.as_deref(),
            counted: plan.goflags.is_some(),
            forge: forge_state,
            notes: &plan.notes,
            wall: started.elapsed(),
        };
        eprint!("{}", report.render(&Stats::read(stats.path())));
    }
    drop(stats);
    // exit_code may re-raise the signal before destructors run.
    drop(forge);
    match status {
        Ok(status) => exit_code(status),
        Err(e) => {
            eprintln!("forge: waiting for the go command: {e}");
            1
        }
    }
}

/// Forge's code generation for one go command.
#[derive(Debug)]
struct ForgeRun {
    compile: PathBuf,
    mark: String,
    version: String,
    built: Option<Duration>,
    bootstrap: Option<PrivateDir>,
    /// Which functions get Forge's code.
    choice: profile::Choice,
}

/// Forge's compiler for the toolchain the go command would use, built if
/// needed, or why there is none for this command.
fn forge_run(exe: Option<&str>, args: &GoArgs, trim: bool, env: overlay::GoEnv) -> Result<ForgeRun, String> {
    let (only, explain) = (&args.only, args.explain);
    let exe = exe.ok_or("the path of forge is not Unicode")?;
    if let Some(why) = env.unsupported() {
        return Err(why);
    }
    let home = std::path::absolute(store::forge_home()).map_err(|e| format!("FORGE_HOME: {e}"))?;
    let compiler = overlay::ensure(&env, &home, trim)?;
    if explain && compiler.installed {
        eprintln!("forge go: installed compiler {}", compiler.path.display());
    }
    let exe_digest = overlay::exe_digest(Path::new(exe), &home).map_err(|e| format!("cannot read forge: {e}"))?;
    let choice = profile::choose(only, env_var(PROFILE_ENV).as_deref());
    let mark = overlay::marker(&compiler, &exe_digest, &choice.mark, std::env::vars_os());
    Ok(ForgeRun { mark, compile: compiler.path, version: env.version, built: compiler.built, bootstrap: compiler.bootstrap, choice })
}

/// A `-gcflags` value (`[pattern=]flags`) with the mark among its flags. An
/// empty one, which clears the flags, stays empty: what it matches is left
/// to Go.
fn mark_gcflags(value: &str, mark: &str) -> String {
    if value.trim().is_empty() { value.to_string() } else { format!("{value} {MARK_FLAG}{mark}") }
}

/// The user's `GOFLAGS` behind the mark for all packages but the standard
/// library, with the mark in their own `-gcflags`, which come later and win.
fn mark_goflags(user: &str, mark: &str) -> Option<String> {
    let mut flags = vec![format!("-gcflags=all={MARK_FLAG}{mark}"), "-gcflags=std=".to_string()];
    for flag in quoted_split(user)? {
        match flag.strip_prefix("-gcflags=").or_else(|| flag.strip_prefix("--gcflags=")) {
            Some(value) => flags.push(format!("-gcflags={}", mark_gcflags(value, mark))),
            None => flags.push(flag),
        }
    }
    let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
    quoted_join(&flags)
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// Replaces this process with `command` (Unix), or runs it and returns its
/// exit code.
fn run(mut command: Command) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        let error = command.exec();
        not_run(&command, &error)
    }
    #[cfg(not(unix))]
    match crate::child::status(&mut command) {
        Ok(status) => exit_code(status),
        Err(e) => not_run(&command, &e),
    }
}

fn not_run(command: &Command, error: &io::Error) -> i32 {
    eprintln!("forge: cannot run {}: {error}", command.get_program().to_string_lossy());
    if error.kind() == io::ErrorKind::NotFound { 127 } else { 126 }
}

/// Waits for a child that shares the terminal: the interrupts of the
/// terminal reach it already, and a termination sent to this process only is
/// passed on, so the child is never left behind.
fn wait(child: &mut std::process::Child) -> io::Result<ExitStatus> {
    wait_held(child, None)
}

/// [`wait`], with the terminations `held` keeps back let through for as long
/// as the child runs and this process passes them on.
fn wait_held(child: &mut std::process::Child, held: Option<&Held>) -> io::Result<ExitStatus> {
    #[cfg(unix)]
    {
        use std::sync::atomic::AtomicI32;
        static PID: AtomicI32 = AtomicI32::new(0);
        extern "C" fn forward(signal: libc::c_int) {
            let pid = PID.load(Ordering::SeqCst);
            if pid > 0 {
                // SAFETY: `kill` is async-signal-safe.
                unsafe { libc::kill(pid, signal) };
            }
        }
        PID.store(child.id() as i32, Ordering::SeqCst);
        let handler = forward as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // An interrupt from before the child ran did not reach it, and is
        // about to be ignored here.
        if held.is_some_and(|held| held.has(libc::SIGINT)) {
            forward(libc::SIGINT);
        }
        // SAFETY: the handler only reads an atomic and calls `kill`. The child
        // runs already, so it does not inherit the ignored interrupts.
        let saved = unsafe {
            [
                (libc::SIGINT, libc::signal(libc::SIGINT, libc::SIG_IGN)),
                (libc::SIGQUIT, libc::signal(libc::SIGQUIT, libc::SIG_IGN)),
                (libc::SIGTERM, libc::signal(libc::SIGTERM, handler)),
                (libc::SIGHUP, libc::signal(libc::SIGHUP, handler)),
            ]
        };
        if let Some(held) = held {
            held.set(false);
        }
        let status = child.wait();
        if let Some(held) = held {
            held.set(true);
        }
        for (signal, previous) in saved {
            // SAFETY: puts back the dispositions read above.
            unsafe { libc::signal(signal, previous) };
        }
        PID.store(0, Ordering::SeqCst);
        status
    }
    #[cfg(not(unix))]
    {
        let _ = held;
        child.wait()
    }
}

/// Keeps the signals that end this process back while it has something to
/// clean up: they arrive once this is dropped.
struct Held {
    /// The signals this process kept back before, and those and ours.
    #[cfg(unix)]
    masks: [libc::sigset_t; 2],
}

impl Held {
    fn new() -> Held {
        #[cfg(unix)]
        {
            // SAFETY: `pthread_sigmask` fills the set with the current mask.
            let before = unsafe {
                let mut mask: libc::sigset_t = std::mem::zeroed();
                libc::pthread_sigmask(libc::SIG_BLOCK, std::ptr::null(), &mut mask);
                mask
            };
            let mut ours = before;
            for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                // SAFETY: a valid set and signal.
                unsafe { libc::sigaddset(&mut ours, signal) };
            }
            let held = Held { masks: [before, ours] };
            held.set(true);
            held
        }
        #[cfg(not(unix))]
        Held {}
    }

    /// Keeps the signals back, or lets them through.
    #[cfg(unix)]
    fn set(&self, held: bool) {
        // SAFETY: a valid mask.
        unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &self.masks[usize::from(held)], std::ptr::null_mut()) };
    }

    /// Lets them through to `command`, which would start with the mask of
    /// this process: Ctrl-C would not stop a compile.
    fn spare(&self, command: &mut Command) {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            let before = self.masks[0];
            // SAFETY: the closure only calls `pthread_sigmask`, which is
            // async-signal-safe.
            unsafe {
                command.pre_exec(move || {
                    libc::pthread_sigmask(libc::SIG_SETMASK, &before, std::ptr::null_mut());
                    Ok(())
                })
            };
        }
        #[cfg(not(unix))]
        let _ = command;
    }

    /// Whether `signal` waits.
    #[cfg(unix)]
    fn has(&self, signal: libc::c_int) -> bool {
        // SAFETY: `sigpending` fills the set.
        unsafe {
            let mut waiting: libc::sigset_t = std::mem::zeroed();
            libc::sigpending(&mut waiting) == 0 && libc::sigismember(&waiting, signal) == 1
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        #[cfg(unix)]
        self.set(false);
    }
}

/// Runs `command` to its end, and collects what it prints.
fn output_held(command: &mut Command, held: &Held) -> io::Result<std::process::Output> {
    use std::process::Stdio;
    fn all(mut from: impl io::Read) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        from.read_to_end(&mut out).map(|_| out)
    }
    held.spare(command);
    let mut child = crate::child::spawn(command.stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
    std::thread::scope(|s| {
        let stdout = s.spawn(|| stdout.map_or(Ok(Vec::new()), all));
        let stderr = s.spawn(|| stderr.map_or(Ok(Vec::new()), all));
        let status = wait_held(&mut child, Some(held));
        let broken = |_| io::Error::other("a reader panicked");
        Ok(std::process::Output { status: status?, stdout: stdout.join().map_err(broken)??, stderr: stderr.join().map_err(broken)?? })
    })
}

/// The exit code of a child. One a signal ended dies of the same signal
/// here when that is a termination, so the shell sees what it would have
/// seen without Forge (an interrupted loop stops).
fn exit_code(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(signal) = status.signal() {
            if [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGPIPE, libc::SIGKILL].contains(&signal) {
                let _ = io::stderr().flush();
                // SAFETY: restores the default action, then signals this process.
                unsafe {
                    libc::signal(signal, libc::SIG_DFL);
                    libc::kill(libc::getpid(), signal);
                }
            }
            return 128 + signal;
        }
    }
    status.code().unwrap_or(1)
}

// ------------------------------------------------------------ environment

/// What `forge go` changes in the environment of the go command.
#[derive(Debug, Default, PartialEq, Eq)]
struct Setup {
    /// The `GOCACHEPROG` to set: Forge's helper.
    cacheprog: Option<String>,
    /// The user's `GOCACHEPROG`, which runs instead.
    kept_cacheprog: Option<String>,
    /// `GOFLAGS` with Forge's `-toolexec`.
    goflags: Option<String>,
    /// A `-toolexec` the user's `GOFLAGS` had, which Forge's runs the tools through.
    next_toolexec: Option<String>,
    notes: Vec<String>,
}

/// `user(name)`: the value of a setting of the go command, as `go env`
/// would say (the environment, then the go env file). `toolexec`: run the
/// tools through Forge's wrapper; `mark`: Forge's mark in `forge` mode.
fn setup(exe: Option<&str>, user: impl Fn(&str) -> Option<String>, toolexec: bool, mark: Option<&str>, has_toolexec: bool) -> Setup {
    let mut s = Setup::default();
    let Some(exe) = exe else {
        s.notes.push("the path of forge is not Unicode: the go command keeps its own cache".into());
        return s;
    };
    match user("GOCACHEPROG") {
        Some(theirs) => s.kept_cacheprog = Some(theirs),
        None => match quoted_join(&[exe, "go", CACHEPROG_FLAG]) {
            Some(prog) => s.cacheprog = Some(prog),
            None => s.notes.push("the path of forge has both kinds of quotes: the go command keeps its own cache".into()),
        },
    }
    if !toolexec {
        return s;
    }
    if has_toolexec {
        s.notes.push("-toolexec is on the command line: the tools that ran are not counted".into());
        return s;
    }
    let goflags = user("GOFLAGS").unwrap_or_default();
    let goflags = match mark {
        Some(mark) => mark_goflags(&goflags, mark),
        None => Some(goflags),
    };
    let toolexec = quoted_join(&[exe, "go", TOOLEXEC_FLAG]);
    match toolexec.zip(goflags).and_then(|(toolexec, goflags)| goflags_with_toolexec(&goflags, &toolexec)) {
        Some((flags, next)) => {
            s.goflags = Some(flags);
            s.next_toolexec = next;
        }
        None => s.notes.push("GOFLAGS cannot carry Forge's -toolexec: the tools that ran are not counted".into()),
    }
    s
}

/// `-toolexec`, `-toolexec=X` and their `--` forms.
fn is_toolexec_flag(arg: &str) -> bool {
    let name = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-')).unwrap_or("");
    name == "toolexec" || name.starts_with("toolexec=")
}

/// `GOFLAGS` (`user`) with Forge's `-toolexec` instead of the user's, which
/// it returns for Forge's wrapper to run the tools through. `None` when they
/// cannot be written back (`cmd/internal/quoted`).
fn goflags_with_toolexec(user: &str, toolexec: &str) -> Option<(String, Option<String>)> {
    let mut next = None;
    let mut flags = Vec::new();
    for flag in quoted_split(user)? {
        match flag.strip_prefix("-toolexec=").or_else(|| flag.strip_prefix("--toolexec=")) {
            Some(value) => next = Some(value.to_string()).filter(|value| !value.trim().is_empty()),
            None => flags.push(flag),
        }
    }
    flags.push(format!("-toolexec={toolexec}"));
    let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
    Some((quoted_join(&flags)?, next))
}

fn is_go_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

/// `cmd/internal/quoted.Split`: fields between spaces, each maybe in `''` or
/// `""`, without escapes. `None` for an unterminated quote.
pub(crate) fn quoted_split(s: &str) -> Option<Vec<String>> {
    let mut fields = Vec::new();
    let mut rest = s;
    loop {
        rest = rest.trim_start_matches(is_go_space);
        let Some(first) = rest.chars().next() else { return Some(fields) };
        if first == '\'' || first == '"' {
            let end = rest[1..].find(first)? + 1;
            fields.push(rest[1..end].to_string());
            rest = &rest[end + 1..];
        } else {
            let end = rest.find(is_go_space).unwrap_or(rest.len());
            fields.push(rest[..end].to_string());
            rest = &rest[end..];
        }
    }
}

/// What [`quoted_split`] reads back as `fields`, or `None` when a field
/// needs quotes and has both kinds.
pub(crate) fn quoted_join(fields: &[&str]) -> Option<String> {
    let mut out = String::new();
    for field in fields {
        if !out.is_empty() {
            out.push(' ');
        }
        if !field.is_empty() && !field.contains(is_go_space) && !field.starts_with(['\'', '"']) {
            out.push_str(field);
        } else {
            let quote = if !field.contains('"') {
                '"'
            } else if !field.contains('\'') {
                '\''
            } else {
                return None;
            };
            out.push(quote);
            out.push_str(field);
            out.push(quote);
        }
    }
    Some(out)
}

/// The two files read by cmd/go/internal/cfg.initEnvCache. GOENV=off
/// disables only the user's file, never the distribution defaults.
#[derive(Debug, Default)]
struct GoEnvFile(HashMap<String, String>);

impl GoEnvFile {
    fn load(var: &dyn Fn(&str) -> Option<String>) -> GoEnvFile {
        // The cache helper is already a child of cmd/go. Never start a
        // nested Go command from the cache protocol.
        Self::in_dir(var, Path::new("."), None, || None)
    }

    fn in_dir(var: &dyn Fn(&str) -> Option<String>, dir: &Path, selected: Option<PathBuf>, fallback: impl FnOnce() -> Option<PathBuf>) -> GoEnvFile {
        let mut file = go_env_file(var).and_then(|path| fs::read(dir.join(path)).ok()).map(|data| Self::parse(&data)).unwrap_or_default();
        // findGOROOT consults the user's recorded root before the environment.
        // cmd/go changes directory before opening either settings file.
        let root = selected
            .or_else(|| file.0.get("GOROOT").filter(|s| !s.is_empty()).cloned().or_else(|| var("GOROOT")).map(|path| dir.join(path)))
            .or_else(|| installed_root(&var("PATH")?))
            .or_else(fallback);
        if let Some(data) = root.and_then(|path| fs::read(path.join("go.env")).ok()) {
            file.read(&data, true);
        }
        file
    }

    fn parse(data: &[u8]) -> GoEnvFile {
        let mut file = Self::default();
        file.read(data, false);
        file
    }

    fn read(&mut self, data: &[u8], defaults: bool) {
        for line in data.split(|&b| b == b'\n') {
            let Some(eq) = line.iter().position(|&b| b == b'=') else { continue };
            if !line[0].is_ascii_uppercase() {
                continue;
            }
            let key = String::from_utf8_lossy(&line[..eq]).into_owned();
            let value = String::from_utf8_lossy(&line[eq + 1..]).into_owned();
            if !defaults {
                self.0.insert(key, value);
            } else if key != "GOROOT" {
                // Even an empty user setting wins. The first installed
                // default wins over later duplicates, as in readEnvFile.
                self.0.entry(key).or_insert(value);
            }
        }
    }
}

/// cmd/go looks above bin/go and bin/GOOS_GOARCH/go, first as
/// invoked, then with symlinks resolved. A GOPATH is not a GOROOT.
fn installed_root(path: &str) -> Option<PathBuf> {
    let name = if cfg!(windows) { "go.exe" } else { "go" };
    let exe = std::env::split_paths(path).map(|p| p.join(name)).find(|p| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            p.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        p.is_file()
    })?;
    let root = |exe: &Path| exe.ancestors().skip(2).take(2).find(|p| p.join("pkg/tool").is_dir()).map(Path::to_owned);
    root(&exe).or_else(|| root(&exe.canonicalize().ok()?))
}

/// Ask before installing our own GOFLAGS when the selected toolchain
/// might be different from the one found on PATH.
fn launcher_root(dir: Option<&str>) -> Option<PathBuf> {
    let mut go = Command::new("go");
    if let Some(dir) = dir {
        go.args(["-C", dir]);
    }
    let out = go.args(["env", "GOROOT"]).output().ok()?;
    let root = std::str::from_utf8(&out.stdout).ok()?.trim_end_matches(['\r', '\n']);
    (out.status.success() && Path::new(root).is_absolute() && !root.contains(['\r', '\n'])).then(|| PathBuf::from(root))
}

/// A nonempty environment variable overrides both files.
fn go_setting(var: &dyn Fn(&str) -> Option<String>, file: &GoEnvFile, name: &str) -> Option<String> {
    var(name).filter(|v| !v.is_empty()).or_else(|| file.0.get(name).filter(|v| !v.is_empty()).cloned())
}

/// `os.UserConfigDir()` + `go/env`, or `GOENV` (`off`: none).
fn go_env_file(var: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(file) = var("GOENV") {
        return (file != "off").then(|| PathBuf::from(file));
    }
    let dir = if cfg!(windows) {
        PathBuf::from(var("AppData")?)
    } else if cfg!(target_os = "macos") {
        Path::new(&var("HOME")?).join("Library/Application Support")
    } else {
        match var("XDG_CONFIG_HOME") {
            Some(dir) => Some(PathBuf::from(dir)).filter(|dir| dir.is_absolute())?,
            None => Path::new(&var("HOME")?).join(".config"),
        }
    };
    Some(dir.join("go").join("env"))
}

/// The cache directory of the go command (`cmd/go/internal/cache.DefaultDir`),
/// `None` when it has none.
fn gocache_dir(var: &dyn Fn(&str) -> Option<String>, file: &GoEnvFile) -> Option<PathBuf> {
    let dir = match go_setting(var, file, "GOCACHE") {
        Some(dir) => PathBuf::from(dir),
        None => {
            let base = if cfg!(windows) {
                PathBuf::from(var("LocalAppData")?)
            } else if cfg!(target_os = "macos") {
                Path::new(&var("HOME")?).join("Library/Caches")
            } else {
                match var("XDG_CACHE_HOME") {
                    Some(dir) => Some(PathBuf::from(dir)).filter(|dir| dir.is_absolute())?,
                    None => Path::new(&var("HOME")?).join(".cache"),
                }
            };
            base.join("go-build")
        }
    };
    dir.is_absolute().then_some(dir)
}

// ------------------------------------------------------------ the report

/// The counts the helpers left.
#[derive(Debug, Default, PartialEq, Eq)]
struct Stats {
    /// How many cache helpers reported.
    helpers: u64,
    cache: BTreeMap<String, u64>,
    /// Per tool: the runs and their milliseconds.
    tools: BTreeMap<String, (u64, u64)>,
    /// The compiles of Forge's wrapper, in `forge` mode, by how they ran:
    /// `forge`, `stock <reason>` (Go's compiler) or `fallback <reason>`
    /// (Go's compiler, after a failure of Forge's compiler or its helper).
    compiles: BTreeMap<String, u64>,
    /// What became of each function Forge's compiler saw, by outcome
    /// (`emitted`, `cold`, `rejected` or `fallback`), shape (`-` for none) and
    /// detail.
    functions: BTreeMap<(String, String, String), u64>,
}

impl Stats {
    fn read(dir: &Path) -> Stats {
        let mut stats = Stats::default();
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = entry.file_name();
            let text = fs::read_to_string(entry.path()).unwrap_or_default();
            if name == "actions.log" {
                stats.add_actions(&text);
            } else if name == "compiles.log" {
                stats.add_compiles(&text);
            } else if name.to_str().is_some_and(|name| name.starts_with("cacheprog-")) {
                stats.add_cache(&text);
            } else if name.to_str().is_some_and(|name| name.starts_with("codegen-")) {
                stats.add_functions(&text);
            }
        }
        stats
    }

    fn add_cache(&mut self, text: &str) {
        self.helpers += 1;
        for (key, value) in text.lines().filter_map(|line| line.split_once(' ')) {
            *self.cache.entry(key.to_string()).or_default() += value.trim().parse::<u64>().unwrap_or(0);
        }
    }

    fn add_actions(&mut self, text: &str) {
        for line in text.lines() {
            let mut fields = line.split('\t');
            let (Some(tool), Some(ms)) = (fields.next(), fields.next().and_then(|ms| ms.parse::<u64>().ok())) else { continue };
            let entry = self.tools.entry(tool.to_string()).or_default();
            entry.0 += 1;
            entry.1 += ms;
        }
    }

    fn add_compiles(&mut self, text: &str) {
        for line in text.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            let key = match fields[..] {
                ["forge", _] => "forge".to_string(),
                [how @ ("stock" | "fallback"), why, _] => format!("{how} {why}"),
                _ => continue,
            };
            *self.compiles.entry(key).or_default() += 1;
        }
    }

    fn add_functions(&mut self, text: &str) {
        for line in text.lines() {
            if let [outcome @ ("emitted" | "cold" | "rejected" | "fallback" | "note"), shape, detail, _] = line.split('\t').collect::<Vec<_>>()[..] {
                *self.functions.entry((outcome.into(), shape.into(), detail.into())).or_default() += 1;
            }
        }
    }

    /// The functions with `outcome`, counted by `key`.
    fn functions_by(&self, outcome: &str, key: impl Fn(&str, &str) -> String) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        for ((o, shape, detail), n) in &self.functions {
            if o == outcome {
                *out.entry(key(shape, detail)).or_default() += n;
            }
        }
        out
    }

    fn cache(&self, key: &str) -> u64 {
        self.cache.get(key).copied().unwrap_or(0)
    }
}

/// What became of Forge's code generation in `forge` mode.
#[derive(Clone, Copy, Debug)]
enum ForgeState<'a> {
    /// Go's compiler for this version, with Forge's addition, built by this
    /// command (and how long it took) or earlier, and which functions it is
    /// for when not for all.
    On { version: &'a str, built: Option<Duration>, only: Option<&'a str> },
    /// Not for this command, and why.
    Off(&'a str),
}

/// `a 3, b 1`: the largest counts first, the rest as `others`.
fn counts(by: &BTreeMap<String, u64>, most: usize) -> String {
    let mut sorted: Vec<(&String, &u64)> = by.iter().collect();
    sorted.sort_by_key(|&(name, n)| (Reverse(*n), name.clone()));
    let mut parts: Vec<String> = sorted.iter().take(most).map(|(name, n)| format!("{name} {n}")).collect();
    let rest: u64 = sorted.iter().skip(most).map(|(_, n)| **n).sum();
    if rest > 0 {
        parts.push(format!("others {rest}"));
    }
    parts.join(", ")
}

struct Report<'a> {
    mode: Mode,
    /// The store, when it was Go's cache.
    store: Option<&'a Path>,
    scope: String,
    kept_cacheprog: Option<&'a str>,
    /// Whether the tools ran through Forge's wrapper.
    counted: bool,
    forge: Option<ForgeState<'a>>,
    notes: &'a [String],
    wall: Duration,
}

fn seconds(ms: u64) -> String {
    format!("{:.2} s", ms as f64 / 1000.0)
}

impl Report<'_> {
    fn render(&self, stats: &Stats) -> String {
        let mut out = String::new();
        let mut line = |text: String| {
            out.push_str("forge go: ");
            out.push_str(&text);
            out.push('\n');
        };
        let mode = self.mode.name();
        match self.forge {
            Some(ForgeState::On { version, built, only }) => {
                line(match built {
                    Some(took) => format!("mode forge: Go's compiler for {version} with Forge's code generation, built in {}", seconds(took.as_millis() as u64)),
                    None => format!("mode forge: Go's compiler for {version} with Forge's code generation"),
                });
                if let Some(only) = only {
                    line(format!("codegen: for {only} only"));
                }
            }
            Some(ForgeState::Off(why)) => line(format!("mode forge: Forge's code generation is off for this command ({why}): fell back to cache mode with Go's compiler")),
            None => {}
        }
        match (self.kept_cacheprog, self.store) {
            (Some(theirs), _) => line(format!("mode {mode}: your GOCACHEPROG is Go's build cache ({theirs}), not the Forge store")),
            (None, Some(store)) => line(format!("mode {mode}: Go's build cache is the Forge store {} (scope {})", store.display(), self.scope)),
            (None, None) => line(format!("mode {mode}: the go command kept its own cache")),
        }
        if self.kept_cacheprog.is_none() && self.store.is_some() {
            if stats.helpers == 0 {
                line("cache: not used by this command".into());
            } else {
                line(format!(
                    "cache: {} hits ({}), {} misses, {} puts ({}), {} errors",
                    stats.cache("hits"),
                    store::human(stats.cache("hit-bytes")),
                    stats.cache("misses"),
                    stats.cache("puts"),
                    store::human(stats.cache("put-bytes")),
                    stats.cache("errors"),
                ));
            }
        }
        if let Some(ForgeState::On { .. }) = self.forge {
            self.render_codegen(stats, &mut line);
        }
        let mut tool_ms = 0;
        if self.counted {
            let mut parts = Vec::new();
            for tool in ["compile", "asm", "link"] {
                let (runs, ms) = stats.tools.get(tool).copied().unwrap_or_default();
                parts.push(if runs == 0 { format!("{tool} 0") } else { format!("{tool} {runs} ({})", seconds(ms)) });
            }
            for (tool, (runs, ms)) in stats.tools.iter().filter(|(tool, _)| !["compile", "asm", "link"].contains(&tool.as_str())) {
                parts.push(format!("{tool} {runs} ({})", seconds(*ms)));
            }
            tool_ms = stats.tools.values().map(|(_, ms)| ms).sum();
            let tools = if matches!(self.forge, Some(ForgeState::On { .. })) { "tools" } else { "stock tools" };
            line(format!("{tools}: {}", parts.join(", ")));
        }
        for note in self.notes {
            line(note.clone());
        }
        let wall = seconds(self.wall.as_millis() as u64);
        line(if self.counted { format!("{wall} in all, {} of tool time", seconds(tool_ms)) } else { format!("{wall} in all") });
        out
    }

    /// The compiles Forge's compiler ran, and what became of the functions.
    fn render_codegen(&self, stats: &Stats, line: &mut impl FnMut(String)) {
        let forge = stats.compiles.get("forge").copied().unwrap_or(0);
        let left: BTreeMap<String, u64> = stats.compiles.iter().filter(|(k, _)| *k != "forge").map(|(k, n)| (k.clone(), *n)).collect();
        let left_count: u64 = left.values().sum();
        let left = if left.is_empty() { String::new() } else { format!(" ({})", counts(&left, 4)) };
        line(format!("codegen: {forge} compiles with Forge's code generation, {left_count} with Go's alone{left}"));
        let emitted = stats.functions_by("emitted", |shape, _| shape.to_string());
        let rejected = stats.functions_by("rejected", |shape, detail| if shape == "-" { String::new() } else { format!("{shape}: {detail}") });
        let declined = stats.functions_by("rejected", |shape, detail| if shape == "-" { detail.to_string() } else { String::new() });
        let rejected: BTreeMap<String, u64> = rejected.into_iter().filter(|(k, _)| !k.is_empty()).collect();
        let declined: BTreeMap<String, u64> = declined.into_iter().filter(|(k, _)| !k.is_empty()).collect();
        let fallbacks = stats.functions_by("fallback", |_, detail| detail.to_string());
        let sum = |m: &BTreeMap<String, u64>| m.values().sum::<u64>();
        let cold = stats.functions_by("cold", |_, detail| detail.to_string());
        let (n_emitted, n_rejected, n_cold) = (sum(&emitted), sum(&rejected), sum(&cold));
        let mut text = format!("codegen: {} functions matched a shape, {n_emitted} verified and emitted", n_emitted + n_rejected + n_cold);
        if n_emitted > 0 {
            text += &format!(" ({})", counts(&emitted, 8));
        }
        text += &format!(", {n_cold} skipped as cold");
        if n_cold > 0 {
            text += &format!(" ({})", counts(&cold, 2));
        }
        text += &format!(", {n_rejected} rejected");
        if n_rejected > 0 {
            text += &format!(" ({})", counts(&rejected, 4));
        }
        line(text);
        let mut text = format!("codegen: {} functions left to Go", sum(&declined));
        if !declined.is_empty() {
            text += &format!(" ({})", counts(&declined, 5));
        }
        text += &format!(", {} stock fallbacks", sum(&fallbacks));
        if !fallbacks.is_empty() {
            text += &format!(" ({})", counts(&fallbacks, 2));
        }
        line(text);
        let notes = stats.functions_by("note", |_, detail| detail.to_string());
        if !notes.is_empty() {
            line(format!("codegen: {} functions emitted with a limit ({})", sum(&notes), counts(&notes, 3)));
        }
    }
}

// ------------------------------------------------------------ -toolexec

/// `forge go --forge-internal-toolexec TOOL ARGS...`: runs the tool (through
/// the user's own `-toolexec`, if `GOFLAGS` had one) and notes how long it
/// took. A compile with Forge's mark runs with Forge's compiler.
fn toolexec(args: &[String]) -> i32 {
    let Some((tool, rest)) = args.split_first() else {
        eprintln!("forge: {TOOLEXEC_FLAG} needs a tool to run");
        return 2;
    };
    let mut rest = rest.to_vec();
    let mark = take_mark(&mut rest);
    // `-V=full` asks the tool for its identity (`cmd/go`'s `toolID`), and
    // `-###` the C compiler for its: probes, not work.
    let probe = rest.iter().any(|arg| arg == "-V=full" || arg == "-V" || arg == "-###");
    let name = Path::new(tool).file_stem().and_then(OsStr::to_str).unwrap_or("other").to_string();
    let stats = std::env::var_os(STATS_ENV).filter(|dir| !dir.is_empty()).map(PathBuf::from);
    if let (Some(mark), "compile", false) = (&mark, name.as_str(), probe) {
        return forge_compile(tool, &rest, mark, stats.as_deref());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if mark.is_none()
        && rest == ["-V=full"]
        && let Some(code) = probes::version(Path::new(tool), &name)
    {
        return code;
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if name == "link"
        && mark.is_none()
        && let Some(code) = relink::link(Path::new(tool), &rest, stats.as_deref())
    {
        return code;
    }
    let mut command = through_next(tool);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if name == "compile" && !probe && mark.is_none() {
        relink::stock_heap(&mut command, &rest);
    }
    command.args(&rest);
    let Some(stats) = stats else { return run(command) };
    if probe {
        return run(command);
    }
    let started = Instant::now();
    let code = status_of(command);
    note(&stats, "actions.log", &format!("{name}\t{}\n", started.elapsed().as_millis()));
    code
}

/// Takes Forge's mark out of a tool's arguments: the last one, if any.
fn take_mark(args: &mut Vec<String>) -> Option<String> {
    let mut mark = None;
    args.retain(|arg| match arg.strip_prefix(MARK_FLAG) {
        Some(value) => {
            mark = Some(value.to_string());
            false
        }
        None => true,
    });
    mark
}

/// The command that runs `tool`: through the user's own `-toolexec`, if
/// `GOFLAGS` had one.
fn through_next(tool: &str) -> Command {
    match env_var(NEXT_TOOLEXEC_ENV).and_then(|next| quoted_split(&next)).filter(|next| !next.is_empty()) {
        Some(next) => {
            let mut command = Command::new(&next[0]);
            command.args(&next[1..]).arg(tool);
            command
        }
        None => Command::new(tool),
    }
}

/// Runs `command` to its end: its exit code.
fn status_of(mut command: Command) -> i32 {
    match crate::child::spawn(&mut command) {
        Ok(mut child) => match wait(&mut child) {
            Ok(status) => exit_code(status),
            Err(e) => {
                eprintln!("forge: waiting for {}: {e}", command.get_program().to_string_lossy());
                1
            }
        },
        Err(e) => not_run(&command, &e),
    }
}

/// Appends one line to a file of the counts. One write of a short line:
/// lines of parallel tools do not mix.
fn note(stats: &Path, file: &str, line: &str) {
    let mut options = fs::File::options();
    options.create(true).append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let _ = options.open(stats.join(file)).and_then(|mut f| f.write_all(line.as_bytes()));
}

/// Why a compile is Go's alone: instrumented, unoptimized, for shared
/// libraries (`-linkshared`) or of the standard library. The standard
/// library has the mark when a `-gcflags` of the user's gives it, and under
/// `go test` for the packages only the tests import: `cmd/go` computes their
/// flags before it knows they are standard. (`-shared`, position-independent
/// code, is the default on darwin/arm64: a fast path has no relocations.)
fn left_to_go(args: &[String]) -> Option<&'static str> {
    for arg in args {
        let why = match arg.as_str() {
            "-race" => "-race",
            "-msan" => "-msan",
            "-asan" => "-asan",
            "-N" => "-N",
            "-std" | "-+" | "-compiling-runtime" => "standard library",
            "-dynlink" | "-linkshared" => "shared library",
            a if a.starts_with("-coveragecfg") => "coverage",
            a if a.starts_with("-d=") && (a.contains("checkptr") || a.contains("libfuzzer")) => "instrumented",
            _ => continue,
        };
        return Some(why);
    }
    None
}

/// The Go version a compile is for (`-goversion`, which the go command gives
/// its own): the last one wins, as in Go's `flag`.
fn goversion(args: &[String]) -> Option<&str> {
    let mut version = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let Some(flag) = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-')) else { continue };
        if flag == "goversion" {
            version = args.next().map(String::as_str).or(version);
        } else if let Some(value) = flag.strip_prefix("goversion=") {
            version = Some(value);
        }
    }
    version
}

/// A compile with Forge's mark: with Forge's compiler, unless it is one Go
/// keeps, the mark is not this command's, or another Go runs it. The go
/// command may hand over to another version than the one Forge's compiler was
/// built for (`GOTOOLCHAIN`, `go run pkg@version`, a `go` that a test or
/// `go generate` starts with this command's environment).
fn forge_compile(tool: &str, args: &[String], mark: &str, stats: Option<&Path>) -> i32 {
    let package = args.iter().position(|arg| arg == "-p").and_then(|i| args.get(i + 1)).map_or("-", String::as_str);
    let compiler = env_var(COMPILE_ENV);
    let why = match left_to_go(args) {
        Some(why) => Some(why.to_string()),
        None if env_var(MARK_ENV).as_deref() != Some(mark) => Some("a mark of another command".into()),
        None if compiler.is_none() => Some("no compiler".into()),
        None => goversion(args).filter(|&v| env_var(VERSION_ENV).as_deref() != Some(v)).map(|v| format!("another Go version ({v})")),
    };
    let started = Instant::now();
    let code = match (why, compiler) {
        (None, Some(compiler)) => with_forge(tool, &compiler, args, package, stats),
        (why, _) => {
            if let Some(stats) = stats {
                note(stats, "compiles.log", &format!("stock\t{}\t{package}\n", why.as_deref().unwrap_or("-")));
            }
            let mut command = through_next(tool);
            command.args(args);
            status_of(command)
        }
    };
    if let Some(stats) = stats {
        note(stats, "actions.log", &format!("compile\t{}\n", started.elapsed().as_millis()));
    }
    code
}

/// Runs Forge's compiler with its helper. When the helper fails, the
/// compiler leaves Go's code for the rest of the package; the whole
/// package is then compiled again by Go's compiler `tool`, so its output
/// does not depend on when the helper failed. The same happens when Forge's
/// compiler does not start, crashes or reports an error: the errors and the
/// exit code the user sees are always those of Go's compiler.
fn with_forge(tool: &str, compiler: &str, args: &[String], package: &str, stats: Option<&Path>) -> i32 {
    let compiled = |how: &str| {
        if let Some(stats) = stats {
            note(stats, "compiles.log", &format!("{how}\t{package}\n"));
        }
    };
    let again = || {
        let mut command = through_next(tool);
        command.args(args);
        status_of(command)
    };
    let stock = |why: &str| {
        compiled(&format!("fallback\t{why}"));
        again()
    };
    let Some(exe) = std::env::current_exe().ok().filter(|exe| exe.is_absolute()) else { return stock("no path of forge") };
    // The directory is gone before anything ends this process: a signal, or
    // `exit_code` passing one on.
    let held = Held::new();
    let Ok(tmp) = PrivateDir::new("go-codegen") else {
        drop(held);
        return stock("no temporary directory");
    };
    let failed = tmp.path().join("failed");
    let mut command = through_next(compiler);
    command.args(args).env(CODEGEN_ENV, exe).env(FAILED_ENV, &failed);
    let out = output_held(&mut command, &held);
    let helper = failed.exists().then(|| fs::read_to_string(&failed).unwrap_or_default());
    drop(tmp);
    drop(held);
    let out = match out {
        Ok(out) => out,
        Err(e) => return stock(&format!("Forge's compiler did not start: {e}")),
    };
    if let Some(why) = helper {
        let why = why.lines().next().unwrap_or("").trim();
        return stock(&format!("helper failed: {}", if why.is_empty() { "-" } else { why }));
    }
    if !out.status.success() && !stopped(out.status) {
        let code = again();
        compiled(&if code == 0 { format!("fallback\tForge's compiler failed ({})", out.status) } else { "stock\tcompile error".into() });
        return code;
    }
    let _ = io::stdout().write_all(&out.stdout);
    let _ = io::stderr().write_all(&out.stderr);
    compiled("forge");
    exit_code(out.status)
}

/// Whether somebody stopped the child, which is no failure of its own.
fn stopped(status: ExitStatus) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        status.signal().is_some_and(|signal| [libc::SIGINT, libc::SIGTERM, libc::SIGHUP].contains(&signal))
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        false
    }
}

// ------------------------------------------------------------ GOCACHEPROG

/// `forge go --forge-internal-cacheprog`: the go command's cache helper, on
/// stdin and stdout until `close`.
fn cacheprog(args: &[String]) -> i32 {
    if !args.is_empty() {
        eprintln!("forge: {CACHEPROG_FLAG} takes no arguments");
        return 2;
    }
    let helper = Helper::from_env();
    let available = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = cache_workers(available, env_var("GOMAXPROCS").as_deref());
    match helper.serve(&mut io::stdin(), BufWriter::new(io::stdout()), workers) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge go: GOCACHEPROG: {e}");
            1
        }
    }
}

/// The reader handles puts and single gets. Workers take bursts and store writes.
fn cache_workers(available: usize, procs: Option<&str>) -> usize {
    let budget = procs.and_then(|s| s.parse::<usize>().ok()).filter(|n| *n != 0).unwrap_or(available);
    available.min(budget).saturating_sub(1).clamp(1, 8)
}

/// An output the go command can read: what a hit or a put leaves on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    output_id: [u8; 32],
    size: u64,
    path: PathBuf,
    /// When it was put (Unix seconds): `go clean -testcache` compares it.
    created: u64,
    /// Optional local shortcut. Absent for older records or unsettled writes.
    stamp: Option<String>,
}

#[derive(Default)]
struct Counters {
    hits: AtomicU64,
    hit_bytes: AtomicU64,
    misses: AtomicU64,
    puts: AtomicU64,
    put_bytes: AtomicU64,
    errors: AtomicU64,
}

/// One request, as the go command writes it.
#[derive(Debug, Default)]
struct Request {
    id: i64,
    command: String,
    action: Option<Vec<u8>>,
    output: Option<Vec<u8>>,
    body_size: u64,
    /// A field that is not what the protocol says: the request fails, and
    /// the stream goes on.
    problem: Option<String>,
}

impl Request {
    /// `Err` when the stream cannot go on: no ID to answer, or no size for
    /// the body that follows.
    fn parse(text: &[u8]) -> Result<Request, String> {
        let value: Value = serde_json::from_slice(text).map_err(|e| format!("a request is not JSON: {e}"))?;
        let object = value.as_object().ok_or("a request is not an object")?;
        let id = object.get("ID").and_then(Value::as_i64).ok_or("a request has no ID")?;
        let body_size = match object.get("BodySize") {
            None | Some(Value::Null) => 0,
            Some(size) => size.as_u64().ok_or("a request has a BodySize that is not a size")?,
        };
        let mut request = Request { id, body_size, ..Request::default() };
        request.command = object.get("Command").and_then(Value::as_str).unwrap_or_default().to_string();
        let mut bytes = |name: &str| match object.get(name) {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => BASE64_LENIENT.decode(text).map_err(|_| request.problem.get_or_insert(format!("{name} is not base64"))).ok(),
            Some(_) => {
                request.problem.get_or_insert(format!("{name} is not base64"));
                None
            }
        };
        let action = bytes("ActionID");
        // `ObjectID`: the name before Go 1.24.
        let output = bytes("OutputID").or_else(|| bytes("ObjectID"));
        request.action = action;
        request.output = output;
        Ok(request)
    }
}

enum Job {
    Get {
        id: i64,
        action: Option<Vec<u8>>,
    },
    Record(Hit),
    #[cfg(target_os = "macos")]
    Verify {
        bytes: std::sync::Arc<Vec<u8>>,
        expected: String,
        reply: mpsc::Sender<bool>,
    },
    Ingest {
        action: Vec<u8>,
        entry: Entry,
        blob: String,
    },
    #[cfg(target_os = "macos")]
    PutFile {
        id: i64,
        action: Vec<u8>,
        path: PathBuf,
    },
}

/// The jobs not done yet: `close` waits for them.
#[derive(Default)]
struct Pending {
    count: Mutex<usize>,
    idle: Condvar,
}

impl Pending {
    fn add(&self) {
        *self.count.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    }

    fn done(&self) {
        let mut count = self.count.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.idle.notify_all();
        }
    }

    fn wait_idle(&self) {
        let mut count = self.count.lock().unwrap_or_else(|e| e.into_inner());
        while *count > 0 {
            count = self.idle.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Marks a job done however it ends.
struct Done<'a>(&'a Pending);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.done();
    }
}

/// How the requests ended.
enum Ended {
    Close(i64),
    Eof,
}

struct Helper {
    bootstrap: Option<PathBuf>,
    /// The packaged driver asks, and may name files instead of sending them.
    #[cfg(target_os = "macos")]
    native: bool,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    ahead: ahead::Ahead,
    /// `None` when the store cannot be opened: puts still give the go
    /// command its files, and every get misses.
    store: Option<Store>,
    /// Where the outputs are staged (absolute).
    stage: PathBuf,
    scope: String,
    /// Where the counts go at the end.
    stats: Option<PathBuf>,
    /// This run's puts, for a get of the same action before the store has it.
    recent: Mutex<HashMap<Vec<u8>, (Entry, String)>>,
    counts: Counters,
    next_tmp: AtomicU64,
    warned: AtomicBool,
}

/// Store bookkeeping that can wait until Go has the file.
struct Hit {
    manifest: PathBuf,
    restored: Option<Restored>,
}

struct Restored {
    size: u64,
    method: store::Method,
    digest: Option<(PathBuf, String)>,
}

impl Hit {
    fn record(self, store: &Store) {
        store.touch(&self.manifest);
        if let Some(output) = self.restored {
            if let Some((path, text)) = output.digest {
                let _ = crate::ir_front_end::write_object(&path, text.as_bytes());
            }
            store.log_stat("hit", output.size, 0, output.method);
        }
    }
}

impl Helper {
    fn new(store: Option<Store>, stage: PathBuf, scope: String, stats: Option<PathBuf>) -> Helper {
        Helper {
            bootstrap: None,
            #[cfg(target_os = "macos")]
            native: false,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            ahead: ahead::Ahead::default(),
            store,
            stage,
            scope,
            stats,
            recent: Mutex::new(HashMap::new()),
            counts: Counters::default(),
            next_tmp: AtomicU64::new(0),
            warned: AtomicBool::new(false),
        }
    }

    fn from_env() -> Helper {
        let root = env_var(STORE_ENV).map(PathBuf::from).unwrap_or_else(Store::default_root);
        let store = match Store::open(&root) {
            Ok(store) => Some(store),
            Err(e) => {
                eprintln!("forge go: the store at {} cannot keep Go's outputs: {e}", root.display());
                None
            }
        };
        let file = GoEnvFile::load(&env_var);
        let stage = gocache_dir(&env_var, &file).map(|dir| dir.join(STAGE_DIR)).unwrap_or_else(|| {
            let dir = store::forge_home().join("cache").join(STAGE_DIR);
            std::path::absolute(&dir).unwrap_or(dir)
        });
        let scope = env_var(SCOPE_ENV).unwrap_or_else(|| DEFAULT_SCOPE.into());
        let mut helper = Helper::new(store, stage, scope, env_var(STATS_ENV).map(PathBuf::from));
        helper.bootstrap = std::env::var_os(BOOTSTRAP_ENV).map(PathBuf::from);
        #[cfg(target_os = "macos")]
        {
            helper.native = env_var("__FORGE_GO_DRIVER").is_some();
        }
        helper
    }

    /// Answers the requests of `input` on `output`: the capabilities at once,
    /// then requests in any order. The reader always consumes put bodies.
    fn serve<W: Write + Send>(&self, input: &mut impl io::Read, output: W, workers: usize) -> io::Result<()> {
        let mut input = BufReader::with_capacity(1 << 20, input);
        let out = Mutex::new(output);
        #[allow(unused_mut)]
        let mut commands = vec!["get", "put", "close"];
        #[cfg(target_os = "macos")]
        if self.native {
            commands.push(put_file::COMMAND);
        }
        respond(&out, &json!({ "ID": 0, "KnownCommands": commands }))?;
        self.trim();
        let (jobs, queue) = mpsc::channel::<Job>();
        let queue = Mutex::new(queue);
        let pending = Pending::default();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let hint = {
            // With two CPUs the reader answers every get. Its one worker
            // can still read ahead during package loading and record hits.
            let prefetch = workers > 1 || (env_var("GOMAXPROCS").as_deref() != Some("1") && std::thread::available_parallelism().is_ok_and(|n| n.get() > 1));
            prefetch.then(|| ahead::Ahead::slot(&self.stage, &self.scope)).flatten()
        };
        std::thread::scope(|scope| {
            for _index in 0..workers.max(1) {
                let (queue, pending, out) = (&queue, &pending, &out);
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let early = hint.as_deref().filter(|_| _index == 0).zip(self.store.as_ref());
                scope.spawn(move || {
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    if let Some((path, store)) = early {
                        self.ahead.read(path, store);
                    }
                    loop {
                        let job = queue.lock().unwrap_or_else(|e| e.into_inner()).recv();
                        let Ok(job) = job else { return };
                        let _done = Done(pending);
                        self.run(job, out);
                    }
                });
            }
            let ended = self.read_requests(&mut input, &out, &jobs, &pending, workers > 1);
            // Whatever ended the requests, the puts accepted so far reach the
            // store before the counts are written and `close` is answered.
            pending.wait_idle();
            drop(jobs);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(path) = hint.as_deref() {
                self.ahead.save(path);
            }
            self.write_stats();
            match ended? {
                Ended::Close(id) => respond(&out, &json!({ "ID": id })),
                Ended::Eof => Ok(()),
            }
        })
    }

    fn read_requests(
        &self,
        input: &mut BufReader<impl io::Read>,
        out: &Mutex<impl Write>,
        jobs: &mpsc::Sender<Job>,
        pending: &Pending,
        parallel: bool,
    ) -> io::Result<Ended> {
        let queue = |job: Job| {
            pending.add();
            if let Err(mpsc::SendError(job)) = jobs.send(job) {
                // No worker left: do it here.
                let _done = Done(pending);
                self.run(job, out);
            }
        };
        loop {
            let Some(text) = read_object(input)? else { return Ok(Ended::Eof) };
            let request = Request::parse(&text).map_err(io::Error::other)?;
            if request.command == "put" {
                match self.put(&request, input)? {
                    Ok((entry, blob)) => {
                        respond(out, &json!({ "ID": request.id, "DiskPath": entry.path.to_string_lossy() }))?;
                        if self.store.is_some()
                            && let Some(action) = request.action
                        {
                            queue(Job::Ingest { action, entry, blob });
                        }
                    }
                    Err(why) => {
                        self.counts.errors.fetch_add(1, Ordering::Relaxed);
                        respond(out, &json!({ "ID": request.id, "Err": why }))?;
                    }
                }
                continue;
            }
            #[cfg(target_os = "macos")]
            if self.native && request.command == put_file::COMMAND && request.body_size <= put_file::MAX_PATH {
                let mut path = Vec::new();
                let body = if request.body_size > 0 { read_body(input, &mut |data| path.extend_from_slice(data))? } else { Ok(()) };
                let whole = request.problem.is_none() && body.is_ok() && path.len() as u64 == request.body_size;
                match (whole, request.action) {
                    (true, Some(action)) => queue(Job::PutFile { id: request.id, action, path: put_file::path(path) }),
                    _ => {
                        self.put_failed();
                        respond(out, &json!({ "ID": request.id, "Err": "a put of a file needs an ActionID and its path" }))?;
                    }
                }
                continue;
            }
            if request.body_size > 0 {
                // Only puts have bodies, but the stream must stay in step.
                let _ = read_body(input, &mut |_| {})?;
            }
            match request.command.as_str() {
                "get" => {
                    let action = request.action.filter(|_| request.problem.is_none());
                    // When Go is waiting for one answer, a worker handoff is
                    // pure latency. Queue bursts only when a second worker
                    // can serve them independently of reads and GC touches.
                    if !parallel || input.buffer().iter().all(u8::is_ascii_whitespace) {
                        if let Some(hit) = self.answer_get(request.id, action, out, Some(&queue)) {
                            queue(Job::Record(hit));
                        }
                    } else {
                        queue(Job::Get { id: request.id, action });
                    }
                }
                "close" => return Ok(Ended::Close(request.id)),
                other => respond(out, &json!({ "ID": request.id, "Err": format!("unknown command {other:?}") }))?,
            }
        }
    }

    fn answer_get(&self, id: i64, action: Option<Vec<u8>>, out: &Mutex<impl Write>, reader: Option<&dyn Fn(Job)>) -> Option<Hit> {
        let mut hit = None;
        let response = match action.and_then(|action| self.get(&action, reader)) {
            Some((entry, source)) => {
                hit = source;
                self.counts.hits.fetch_add(1, Ordering::Relaxed);
                self.counts.hit_bytes.fetch_add(entry.size, Ordering::Relaxed);
                json!({
                    "ID": id,
                    "OutputID": BASE64.encode(entry.output_id),
                    "Size": entry.size,
                    "Time": rfc3339(entry.created),
                    "DiskPath": entry.path.to_string_lossy(),
                })
            }
            None => {
                self.counts.misses.fetch_add(1, Ordering::Relaxed);
                json!({ "ID": id, "Miss": true })
            }
        };
        // The go command is gone if this fails: the requests end.
        let _ = respond(out, &response);
        hit
    }

    fn run(&self, job: Job, out: &Mutex<impl Write>) {
        let hit = match job {
            Job::Get { id, action } => self.answer_get(id, action, out, None),
            Job::Record(hit) => Some(hit),
            #[cfg(target_os = "macos")]
            Job::Verify { bytes, expected, reply } => {
                let _ = reply.send(hash::matches(&bytes, &expected));
                return;
            }
            Job::Ingest { action, entry, blob } => return self.ingest(&action, &entry, &blob),
            #[cfg(target_os = "macos")]
            Job::PutFile { id, action, path } => {
                match self.put_file(&action, &path) {
                    Ok((entry, blob)) => {
                        let output = BASE64.encode(entry.output_id);
                        let _ = respond(out, &json!({ "ID": id, "OutputID": output, "Size": entry.size, "DiskPath": entry.path.to_string_lossy() }));
                        self.ingest(&action, &entry, &blob);
                    }
                    Err(why) => {
                        self.put_failed();
                        let _ = respond(out, &json!({ "ID": id, "Err": why }));
                    }
                }
                return;
            }
        };
        // Go can start reading the file while this worker updates
        // its GC time. A close still waits for the worker.
        if let (Some(store), Some(hit)) = (&self.store, hit) {
            hit.record(store);
        }
    }

    /// The file of the output whose ID is `output_id`.
    fn staged(&self, output_id: &[u8; 32]) -> PathBuf {
        let hex = hash::hex(output_id);
        self.stage.join(&hex[..2]).join(hex)
    }

    fn temp_path(&self) -> PathBuf {
        let n = self.next_tmp.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().subsec_nanos();
        self.stage.join("tmp").join(format!("put-{}-{n}-{nanos}", std::process::id()))
    }

    /// Reads the body of a put into a staged file, checked against its
    /// output ID. The outer error ends the stream; the inner one fails the
    /// put. `Ok(Ok((entry, BLAKE3 of the body)))` otherwise.
    fn put(&self, request: &Request, input: &mut impl BufRead) -> io::Result<Result<(Entry, String), String>> {
        let ids = match (&request.problem, &request.action, &request.output) {
            (Some(problem), _, _) => Err(problem.clone()),
            (None, Some(action), Some(output)) if !action.is_empty() && action.len() <= MAX_ACTION_ID => {
                <[u8; 32]>::try_from(output.as_slice()).map_err(|_| format!("an OutputID has {} bytes, not 32", output.len()))
            }
            (None, None | Some(_), _) => Err("a put needs an ActionID and an OutputID".into()),
        };
        let tmp = self.temp_path();
        let mut file = match &ids {
            Ok(_) => store::with_private_parent(&tmp, || store::create_private_file(&tmp)).map(BufWriter::new).map_err(|e| format!("cannot write {}: {e}", tmp.display())),
            Err(why) => Err(why.clone()),
        };
        let (mut sha, mut blake3, mut len) = (Sha256::new(), blake3::Hasher::new(), 0u64);
        let mut write_error = None;
        let body = if request.body_size > 0 {
            let result = read_body(input, &mut |data| {
                sha.update(data);
                blake3.update(data);
                len += data.len() as u64;
                if let Ok(file) = &mut file
                    && write_error.is_none()
                    && let Err(e) = file.write_all(data)
                {
                    write_error = Some(e);
                }
            });
            match result {
                Ok(body) => body,
                Err(e) => {
                    if let Ok(writer) = file {
                        drop(writer);
                        let _ = fs::remove_file(&tmp);
                    }
                    return Err(e);
                }
            }
        } else {
            Ok(())
        };
        let flushed = match file {
            Ok(mut file) => file.flush().map_err(|e| format!("cannot write {}: {e}", tmp.display())),
            Err(why) => Err(why),
        };
        let blob = blake3.finalize().to_hex().to_string();
        let checked = (|| {
            let output_id = ids?;
            flushed?;
            body?;
            if let Some(e) = write_error {
                return Err(format!("cannot write {}: {e}", tmp.display()));
            }
            if len != request.body_size {
                return Err(format!("the body has {len} bytes, not {}", request.body_size));
            }
            if sha.finish() != output_id {
                return Err("the body does not match its OutputID".into());
            }
            let path = self.staged(&output_id);
            if let Err(e) = store::with_private_parent(&path, || fs::rename(&tmp, &path)) {
                // The same output staged already (and open, on Windows) is as good.
                if !staged_whole(&path, len, &blob, None, None) {
                    return Err(format!("cannot stage {}: {e}", path.display()));
                }
                let _ = fs::remove_file(&tmp);
            }
            let stamp = fs::symlink_metadata(&path).ok().and_then(|md| stage_stamp(&path, &md, &blob));
            Ok(Entry { output_id, size: len, path, created: store::now_secs(), stamp })
        })();
        let entry = match checked {
            Ok(entry) => entry,
            Err(why) => {
                let _ = fs::remove_file(&tmp);
                return Ok(Err(why));
            }
        };
        if entry.path.to_str().is_none() {
            return Ok(Err(format!("{} is not Unicode", entry.path.display())));
        }
        if let Some(action) = &request.action {
            self.recent.lock().unwrap_or_else(|e| e.into_inner()).insert(action.clone(), (entry.clone(), blob.clone()));
        }
        Ok(Ok((entry, blob)))
    }

    /// Keeps a staged output in the store, under the GC lock: the blob, then
    /// the manifest that names it. A collection running now keeps it out.
    fn ingest(&self, action: &[u8], entry: &Entry, blob: &str) {
        let Some(store) = &self.store else { return };
        let kept = (|| -> io::Result<bool> {
            let Some(_lock) = store.write_lock()? else { return Ok(false) };
            let method = store.ingest_file(&entry.path, blob)?;
            let key = store_key(&self.scope, action);
            let manifest = Manifest {
                crate_name: CRATE.into(),
                created: entry.created,
                env: vec![
                    (OUTPUT_ID_KEY.into(), Some(hash::hex(&entry.output_id))),
                    (ACTION_ID_KEY.into(), Some(hash::hex(action))),
                    (STAGED_KEY.into(), entry.stamp.clone()),
                    (OUTPUT_CHECK.into(), Some(output_check(&key, &entry.output_id, entry.size, blob))),
                ],
                outputs: vec![Output { rel: OUTPUT_NAME.into(), sha: blob.into(), size: entry.size, exec: false }],
                stderr: store.ingest_replay(&[])?,
                ..Manifest::default()
            };
            store.write_manifest(&key, blob, &manifest)?;
            store.log_stat("put", entry.size, 0, method);
            Ok(true)
        })();
        match kept {
            Ok(true) => {
                self.counts.puts.fetch_add(1, Ordering::Relaxed);
                self.counts.put_bytes.fetch_add(entry.size, Ordering::Relaxed);
            }
            Ok(false) => {}
            Err(e) => {
                self.counts.errors.fetch_add(1, Ordering::Relaxed);
                if !self.warned.swap(true, Ordering::Relaxed) {
                    eprintln!("forge go: the store cannot keep Go's outputs: {e}");
                }
            }
        }
    }

    /// The output of `action`: this run's put, or the newest manifest whose
    /// blob is whole. Anything else is a miss.
    fn get(&self, action: &[u8], reader: Option<&dyn Fn(Job)>) -> Option<(Entry, Option<Hit>)> {
        if action.is_empty() || action.len() > MAX_ACTION_ID {
            return None;
        }
        let recent = self.recent.lock().unwrap_or_else(|e| e.into_inner()).get(action).cloned();
        if let Some((entry, blob)) = recent
            && staged_whole(&entry.path, entry.size, &blob, entry.stamp.as_deref(), None)
        {
            return Some((entry, None));
        }
        let store = self.store.as_ref()?;
        let key = store_key(&self.scope, action);
        let scan = || store.manifests(&key).collect::<Vec<_>>();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let mut found = self.ahead.take(&key).map(|p| vec![p]).unwrap_or_else(scan);
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let mut found = scan();
        found.sort_by_key(|(_, manifest)| Reverse(manifest.created));
        let hit = found.into_iter().find_map(|(path, manifest)| {
            let (output_id, output) = go_output(&manifest)?;
            // A valid record in the wrong directory or under the wrong
            // blob name must never answer this action.
            let recorded = manifest.env.iter().find(|(k, _)| k == ACTION_ID_KEY)?.1.as_deref()?;
            if recorded != hash::hex(action) || path.file_name()?.to_str()? != output.sha {
                return None;
            }
            let mut checks = manifest.env.iter().filter(|(k, _)| k == OUTPUT_CHECK);
            let legacy = match checks.next() {
                Some((_, Some(saved))) if *saved == output_check(&key, &output_id, output.size, &output.sha) && checks.next().is_none() => false,
                Some(_) => return None,
                None => true,
            };
            let dest = self.staged(&output_id);
            dest.to_str()?;
            let stamp = manifest.env.iter().find(|(k, _)| k == STAGED_KEY).and_then(|(_, v)| v.as_deref());
            let legacy_id = legacy.then_some(&output_id);
            let restored = if staged_whole(&dest, output.size, &output.sha, stamp, legacy_id) {
                None
            } else {
                Some(Self::restore(store, output, &dest, legacy_id, reader)?)
            };
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            self.ahead.record(&key, &output.sha);
            let entry = Entry { output_id, size: output.size, path: dest, created: manifest.created, stamp: None };
            Some((entry, Some(Hit { manifest: path, restored })))
        });
        hit.or_else(|| {
            let (entry, blob) = self.bootstrap_entry(action)?;
            if let Some(queue) = reader {
                queue(Job::Ingest { action: action.to_vec(), entry: entry.clone(), blob });
            } else {
                self.ingest(action, &entry, &blob);
            }
            Some((entry, None))
        })
    }

    /// Go can modify the file it receives, so never hardlink a store blob.
    /// For small raw files a private copy costs less than cloning and
    /// reopening the result. On macOS we can verify a medium-sized clone
    /// in one read. Keep large and compressed restores streaming and check
    /// both IDs before publishing any legacy output.
    fn restore(store: &Store, output: &Output, dest: &Path, legacy: Option<&[u8; 32]>, reader: Option<&dyn Fn(Job)>) -> Option<Restored> {
        let finish = |method, verified: Option<fs::Metadata>| Restored {
            size: output.size,
            method,
            digest: verified.as_ref().and_then(|md| restored_digest(dest, md, output, legacy)),
        };
        store::create_private_dir_all(dest.parent()?).ok()?;
        #[cfg(target_os = "macos")]
        if let Some((method, verified)) = restore::checked_clone(store, output, dest, legacy, reader) {
            return Some(finish(method, Some(verified)));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = reader;
        let temp = store::temp_sibling(dest);
        let (ready, method, verified) =
            if output.size < 1 << 20 && fs::symlink_metadata(store.blob_path(&output.sha)).is_ok_and(|md| md.is_file() && md.len() == output.size) {
                let bytes = store.read_blob(&output.sha).ok()?;
                if bytes.len() as u64 != output.size || legacy.is_some_and(|id| !crate::sha256::matches(&bytes, &hash::hex(id))) {
                    return None;
                }
                let mut file = store::create_private_file(&temp).ok()?;
                let write = file.write_all(&bytes);
                let verified = (output.size >= DIGEST_MIN).then(|| file.metadata().ok()).flatten();
                (write, store::Method::Copy, verified)
            } else {
                let target = if legacy.is_some() { &temp } else { dest };
                let staged = store.stage_output_with_policy(output, target.to_path_buf(), &mut Vec::new(), RestorePolicy::NoHardlink, None).ok()?;
                let (_, method, verified) = staged.publish_with_metadata().ok()?;
                let Some(id) = legacy else { return Some(finish(method, verified)) };
                (check_legacy_file(&temp, id, |_| {}), method, verified)
            };
        if ready.and_then(|()| fs::rename(&temp, dest)).is_err() {
            let _ = fs::remove_file(temp);
            return None;
        }
        Some(finish(method, verified))
    }

    fn write_stats(&self) {
        let Some(dir) = &self.stats else { return };
        let c = &self.counts;
        let text = format!(
            "hits {}\nhit-bytes {}\nmisses {}\nputs {}\nput-bytes {}\nerrors {}\n",
            c.hits.load(Ordering::Relaxed),
            c.hit_bytes.load(Ordering::Relaxed),
            c.misses.load(Ordering::Relaxed),
            c.puts.load(Ordering::Relaxed),
            c.put_bytes.load(Ordering::Relaxed),
            c.errors.load(Ordering::Relaxed),
        );
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let path = dir.join(format!("cacheprog-{}-{nanos}", std::process::id()));
        let _ = store::create_private_file(&path).and_then(|mut f| f.write_all(text.as_bytes()));
    }

    /// Once a day: staged outputs unused for five days, and temporary files
    /// a killed helper left, go away. Before any request, so that this
    /// helper never removes a file it gave out.
    fn trim(&self) {
        let stamp = self.stage.join("trim.txt");
        let now = SystemTime::now();
        let age = |path: &Path| fs::symlink_metadata(path).and_then(|md| md.modified()).map(|time| now.duration_since(time).unwrap_or_default());
        if age(&stamp).is_ok_and(|age| age < TRIM_INTERVAL) {
            return;
        }
        if store::with_private_parent(&stamp, || {
            let _ = fs::remove_file(&stamp);
            store::create_private_file(&stamp)
        })
        .is_err()
        {
            return;
        }
        let entries = |dir: &Path| fs::read_dir(dir).into_iter().flatten().flatten().collect::<Vec<_>>();
        for shard in entries(&self.stage) {
            let name = shard.file_name();
            let is_shard = name.len() == 2 && name.to_str().is_some_and(|name| name.bytes().all(|b| b.is_ascii_hexdigit()));
            let max_age = if is_shard {
                TRIM_AGE
            } else if name == "tmp" {
                TRIM_INTERVAL
            } else {
                continue;
            };
            if !shard.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            for file in entries(&shard.path()) {
                if file.file_type().is_ok_and(|t| t.is_file()) && age(&file.path()).is_ok_and(|age| age > max_age) {
                    let _ = fs::remove_file(file.path());
                }
            }
        }
    }
}

/// The store key of an action: the namespace, the trust scope and Go's ID.
fn store_key(scope: &str, action: &[u8]) -> String {
    let mut h = Hasher::derive_key("forge store v2 go build cache");
    h.field(NAMESPACE);
    h.field(scope);
    h.field(action);
    h.hex()
}

/// Old manifests did not bind Go's output ID to the blob. Verify it
/// before publishing a restored file or accepting a staged one.
fn check_legacy_file(path: &Path, expected: &[u8; 32], mut feed: impl FnMut(&[u8])) -> io::Result<()> {
    let mut reader = BufReader::with_capacity(64 << 10, fs::File::open(path)?);
    let mut sha = Sha256::new();
    loop {
        let bytes = reader.fill_buf()?;
        if bytes.is_empty() {
            break;
        }
        sha.update(bytes);
        feed(bytes);
        let n = bytes.len();
        reader.consume(n);
    }
    if &sha.finish() != expected {
        return Err(invalid("wrong Go output ID"));
    }
    Ok(())
}

fn file_digest(path: &Path, legacy: Option<&[u8; 32]>) -> io::Result<String> {
    let mut hasher = blake3::Hasher::new();
    if let Some(expected) = legacy {
        check_legacy_file(path, expected, |bytes| {
            hasher.update(bytes);
        })?;
    } else {
        io::copy(&mut fs::File::open(path)?, &mut hasher)?;
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn cached_digest(path: &Path, record: &Path) -> io::Result<String> {
    checked_digest(path, record, None)
}

const DIGEST_MIN: u64 = 16 << 10;

fn digest_stamp(id: &store::FileIdentity, legacy: Option<&[u8; 32]>) -> String {
    let mut stamp = id.stamp_string();
    if let Some(expected) = legacy {
        stamp.push(':');
        stamp.push_str(&hash::hex(expected));
    }
    stamp
}

/// Record the verified copy before handing its path to Go. The rename
/// can change ctime, so keep the published stamp only for the same file,
/// size and mtime. The worker must not sample a later version of the file.
fn restored_digest(path: &Path, verified: &fs::Metadata, output: &Output, legacy: Option<&[u8; 32]>) -> Option<(PathBuf, String)> {
    if output.size < DIGEST_MIN {
        return None;
    }
    let before = store::FileIdentity::from_path_with_metadata(path, verified)?;
    let now = SystemTime::now();
    let md = fs::symlink_metadata(path).ok()?;
    let id = store::FileIdentity::from_path_with_metadata(path, &md)?;
    if !md.is_file() || !id.same_file(&before) || id.len != output.size || id.mtime != before.mtime || id.mtime_nsec != before.mtime_nsec || !id.settled(now) {
        return None;
    }
    let text = format!("{}\t{}\n", digest_stamp(&id, legacy), output.sha);
    Some((path.with_extension("blake3"), text))
}

/// A size and mtime alone can survive an in-place rewrite. Only reuse
/// the digest for the same, settled file, including its change time.
fn checked_digest(path: &Path, record: &Path, legacy: Option<&[u8; 32]>) -> io::Result<String> {
    use crate::store::FileIdentity;
    let now = SystemTime::now();
    let Some(id) = FileIdentity::from_path(path) else { return file_digest(path, legacy) };
    let settled = id.settled(now);
    let stamp = digest_stamp(&id, legacy);
    if settled
        && let Ok(text) = fs::read_to_string(record)
        && let Some((seen, digest)) = text.trim_end().split_once('\t')
        && seen == stamp
        && crate::store::valid_blob_id(digest)
    {
        return Ok(digest.into());
    }
    let digest = file_digest(path, legacy)?;
    if FileIdentity::from_path(path) != Some(id) {
        return Err(io::Error::other("file changed while hashing"));
    }
    if settled {
        let _ = crate::ir_front_end::write_object(record, format!("{stamp}\t{digest}\n").as_bytes());
    }
    Ok(digest)
}

/// The put verified both digests on the same bytes. Keep that association
/// across copies of the manifest, independently of any local file stamp.
fn output_check(key: &str, id: &[u8; 32], size: u64, blob: &str) -> String {
    let mut h = Hasher::derive_key("forge go output check");
    h.field(key);
    h.field(id);
    h.field(size.to_le_bytes());
    h.field(blob);
    h.hex()
}

/// The output ID and the blob of a manifest of this cache.
fn go_output(manifest: &Manifest) -> Option<([u8; 32], &Output)> {
    let [output] = manifest.outputs.as_slice() else { return None };
    if manifest.crate_name != CRATE || output.rel != OUTPUT_NAME || output.exec {
        return None;
    }
    let hex = manifest.env.iter().find(|(name, _)| name == OUTPUT_ID_KEY)?.1.as_deref()?;
    Some((parse_hex32(hex)?, output))
}

fn parse_hex32(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let digit = |b: u8| (b as char).to_digit(16);
        out[i] = (digit(pair[0])? * 16 + digit(pair[1])?) as u8;
    }
    Some(out)
}

/// Bind the verified blob to this particular copy. The manifest contains
/// neither the local path nor the raw file identifiers.
fn stage_stamp(path: &Path, md: &fs::Metadata, blob: &str) -> Option<String> {
    let id = store::FileIdentity::from_path_with_metadata(path, md)?;
    if !id.settled(SystemTime::now()) {
        return None;
    }
    let mut h = Hasher::derive_key("forge go staged output");
    h.field(path.as_os_str().as_encoded_bytes());
    h.field(id.stamp_string());
    h.field(blob);
    Some(h.hex())
}

/// The go command can change its staged copy independently of the store.
/// Checking a small file directly is cheaper than keeping a second file.
fn staged_whole(path: &Path, size: u64, blob: &str, verified: Option<&str>, legacy: Option<&[u8; 32]>) -> bool {
    let Ok(md) = fs::symlink_metadata(path) else { return false };
    if !md.is_file() || md.len() != size {
        return false;
    }
    let whole = if verified.is_some() && stage_stamp(path, &md, blob).as_deref() == verified {
        true
    } else if size < DIGEST_MIN {
        fs::read(path).is_ok_and(|data| hash::matches(&data, blob) && legacy.is_none_or(|id| crate::sha256::matches(&data, &hash::hex(id))))
    } else {
        checked_digest(path, &path.with_extension("blake3"), legacy).is_ok_and(|digest| digest == blob)
    };
    // Refresh only a verified file, so trimming keeps it.
    if whole && md.modified().is_ok_and(|time| time.elapsed().unwrap_or_default() > REFRESH_AGE) {
        let _ = fs::File::options().write(true).open(path).and_then(|f| f.set_modified(SystemTime::now()));
    }
    whole
}

fn respond(out: &Mutex<impl Write>, value: &Value) -> io::Result<()> {
    let mut line = serde_json::to_vec(value).map_err(io::Error::other)?;
    line.push(b'\n');
    let mut out = out.lock().unwrap_or_else(|e| e.into_inner());
    out.write_all(&line)?;
    out.flush()
}

fn invalid(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}

/// Skips JSON whitespace. The next byte, not consumed, or `None` at the end.
fn skip_space(input: &mut impl BufRead) -> io::Result<Option<u8>> {
    loop {
        let buf = input.fill_buf()?;
        if buf.is_empty() {
            return Ok(None);
        }
        match buf.iter().position(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r')) {
            Some(i) => {
                let next = buf[i];
                input.consume(i);
                return Ok(Some(next));
            }
            None => {
                let n = buf.len();
                input.consume(n);
            }
        }
    }
}

/// The next JSON object of the stream, or `None` at its end.
fn read_object(input: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    match skip_space(input)? {
        None => return Ok(None),
        Some(b'{') => {}
        Some(other) => return Err(invalid(format!("expected a request, found {:?}", other as char))),
    }
    let mut text = Vec::with_capacity(256);
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    loop {
        let buf = input.fill_buf()?;
        if buf.is_empty() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the stream ends inside a request"));
        }
        let mut used = 0;
        let mut done = false;
        for &b in buf.iter().take(MAX_REQUEST + 1 - text.len()) {
            used += 1;
            if in_string {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_string = false;
                }
            } else {
                match b {
                    b'"' => in_string = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            done = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        if used > MAX_REQUEST - text.len() {
            return Err(invalid("a request is too long"));
        }
        text.extend_from_slice(&buf[..used]);
        input.consume(used);
        if done {
            return Ok(Some(text));
        }
    }
}

enum Escape {
    None,
    Backslash,
    /// `\u`: the value so far, and how many digits it had.
    Unicode(u32, u8),
}

/// Reads the base64 JSON string of a body, giving its bytes to `sink` as
/// they are decoded. The outer error ends the stream; the inner one is a
/// string that is not base64, read to its end all the same.
fn read_body(input: &mut impl BufRead, sink: &mut dyn FnMut(&[u8])) -> io::Result<Result<(), String>> {
    match skip_space(input)? {
        Some(b'"') => input.consume(1),
        Some(_) => return Err(invalid("the body of a put is not a string")),
        None => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the stream ends before a body")),
    }
    let mut chars = Vec::with_capacity(BODY_CHUNK + 4);
    let mut decoded = Vec::with_capacity(BODY_CHUNK / 4 * 3 + 3);
    let mut bad: Option<String> = None;
    let mut padded = false;
    let mut escape = Escape::None;
    loop {
        let buf = input.fill_buf()?;
        if buf.is_empty() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the stream ends inside a body"));
        }
        let (mut used, mut end) = (0, false);
        while used < buf.len() && !end {
            match escape {
                Escape::None => {
                    let run = memchr::memchr2(b'"', b'\\', &buf[used..]).unwrap_or(buf.len() - used);
                    chars.extend_from_slice(&buf[used..used + run]);
                    used += run;
                    if let Some(&b) = buf.get(used) {
                        used += 1;
                        if b == b'"' {
                            end = true;
                        } else {
                            escape = Escape::Backslash;
                        }
                    }
                }
                Escape::Backslash => {
                    let b = buf[used];
                    used += 1;
                    escape = Escape::None;
                    match b {
                        b'/' => chars.push(b'/'),
                        // Whitespace is no base64 character: skipped below.
                        b'n' | b'r' | b't' => {}
                        b'u' => escape = Escape::Unicode(0, 0),
                        _ => {
                            bad.get_or_insert_with(|| "the body is not base64".into());
                        }
                    }
                }
                Escape::Unicode(value, digits) => {
                    let b = buf[used];
                    used += 1;
                    match (b as char).to_digit(16) {
                        Some(d) if digits < 3 => escape = Escape::Unicode(value * 16 + d, digits + 1),
                        Some(d) => {
                            escape = Escape::None;
                            match u8::try_from(value * 16 + d) {
                                Ok(c) if c.is_ascii() => chars.push(c),
                                _ => {
                                    bad.get_or_insert_with(|| "the body is not base64".into());
                                }
                            }
                        }
                        None => {
                            escape = Escape::None;
                            bad.get_or_insert_with(|| "the body is not base64".into());
                        }
                    }
                }
            }
        }
        input.consume(used);
        // A pipe can split a block into many short reads. Scan it for
        // whitespace just once, when we can also drain complete groups.
        if !end && chars.len() < BODY_CHUNK {
            continue;
        }
        if chars.iter().any(u8::is_ascii_whitespace) {
            chars.retain(|c| !c.is_ascii_whitespace());
        }
        // Whole groups of four as they come, and the rest at the end.
        let ready = if end { chars.len() } else { chars.len() / 4 * 4 };
        if ready > 0 {
            if padded {
                bad.get_or_insert_with(|| "the body continues after base64 padding".into());
            }
            if bad.is_none() {
                padded = chars[ready - 1] == b'=';
                decoded.clear();
                match BASE64_LENIENT.decode_vec(&chars[..ready], &mut decoded) {
                    Ok(()) => sink(&decoded),
                    Err(_) => bad = Some("the body is not base64".into()),
                }
            }
            chars.drain(..ready);
        }
        if end {
            return Ok(bad.map_or(Ok(()), Err));
        }
    }
}

/// RFC 3339 in UTC, as Go's `time.Time` reads it from JSON.
fn rfc3339(secs: u64) -> String {
    let (days, rest) = ((secs / 86_400) as i64, secs % 86_400);
    // Howard Hinnant's `civil_from_days`.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest / 60 % 60, rest % 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn forge_options_come_first_and_the_rest_is_the_go_commands() {
        let parsed = parse_args(&strings(&["--forge-mode=off", "--forge-explain", "build", "-C", "dir", "./..."])).unwrap();
        assert_eq!(parsed, GoArgs { mode: Some(Mode::Off), explain: true, only: Vec::new(), rest: strings(&["build", "-C", "dir", "./..."]) });
        let parsed = parse_args(&strings(&["--forge-mode", "forge", "test", "-run", "X", "./..."])).unwrap();
        assert_eq!((parsed.mode, parsed.explain), (Some(Mode::Forge), false));
        assert_eq!(parsed.rest, strings(&["test", "-run", "X", "./..."]));
        // After the go command, a `--forge-*` argument is the go command's
        // (or the program's, with `go run`).
        let parsed = parse_args(&strings(&["run", ".", "--forge-explain", "--forge-mode=off"])).unwrap();
        assert_eq!(parsed, GoArgs { rest: strings(&["run", ".", "--forge-explain", "--forge-mode=off"]), ..GoArgs::default() });
        // `--` ends Forge's options and goes away; a later one is the go command's.
        let parsed = parse_args(&strings(&["--forge-explain", "--", "--forge-mode=off", "--"])).unwrap();
        assert_eq!(parsed.rest, strings(&["--forge-mode=off", "--"]));
        assert_eq!(parse_args(&[]).unwrap(), GoArgs::default());
        let parsed = parse_args(&strings(&["--forge-go-only=Sum*,k.Dot", "--forge-go-only", "Mix", "build"])).unwrap();
        assert_eq!((parsed.only, parsed.rest), (strings(&["Sum*", "k.Dot", "Mix"]), strings(&["build"])));
        assert_eq!(parse_args(&strings(&["-C", "x", "build"])).unwrap().rest, strings(&["-C", "x", "build"]));
        for bad in [&["--forge-mode=fast", "build"][..], &["--forge-mode"], &["--forge-explain=1"], &["--forge-go-only="], &["--forge-go-only"], &["--forge-lto=on", "build"]] {
            assert!(parse_args(&strings(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn builds_default_to_forge_and_queries_skip_compiler_setup() {
        for action in ["build", "test", "run", "install", "vet"] {
            assert_eq!(default_mode(Some(action)), Mode::Forge);
        }
        for action in ["version", "env", "help", "clean", "tool", "mod"] {
            assert_eq!(default_mode(Some(action)), Mode::Cache);
        }
        assert_eq!(default_mode(None), Mode::Cache);
    }

    #[test]
    fn quoting_is_cmd_internal_quoted() {
        assert_eq!(quoted_split("  -a  'b c' \"d 'e'\" f'g ").unwrap(), strings(&["-a", "b c", "d 'e'", "f'g"]));
        assert_eq!(quoted_split("'a'b").unwrap(), strings(&["a", "b"]));
        assert_eq!(quoted_split("").unwrap(), Vec::<String>::new());
        assert_eq!(quoted_split("-ldflags='-s").unwrap(), strings(&["-ldflags='-s"]));
        assert!(quoted_split("'unterminated").is_none());
        for fields in [&["/usr/bin/forge", "go", "--x"][..], &["/a b/forge", "go"], &["it's here", "x"], &["", "'q"]] {
            let joined = quoted_join(fields).unwrap();
            assert_eq!(quoted_split(&joined).unwrap(), strings(fields), "{joined}");
        }
        assert_eq!(quoted_join(&["/usr/bin/forge", "go", CACHEPROG_FLAG]).unwrap(), "/usr/bin/forge go --forge-internal-cacheprog");
        assert!(quoted_join(&["a \"b' c"]).is_none());
    }

    #[test]
    fn goflags_carry_forges_toolexec_and_chain_the_users() {
        let (flags, next) = goflags_with_toolexec("", "/f/forge go --forge-internal-toolexec").unwrap();
        assert_eq!(flags, "\"-toolexec=/f/forge go --forge-internal-toolexec\"");
        assert_eq!(next, None);
        assert_eq!(quoted_split(&flags).unwrap(), strings(&["-toolexec=/f/forge go --forge-internal-toolexec"]));
        let (flags, next) = goflags_with_toolexec("-trimpath \"-toolexec=mytool -v\" '-ldflags=-s -w'", "'/a b/forge' go x").unwrap();
        assert_eq!(next.as_deref(), Some("mytool -v"));
        assert_eq!(quoted_split(&flags).unwrap(), strings(&["-trimpath", "-ldflags=-s -w", "-toolexec='/a b/forge' go x"]));
        // The value itself reads back as Forge's wrapper.
        assert_eq!(quoted_split("'/a b/forge' go x").unwrap(), strings(&["/a b/forge", "go", "x"]));
        assert_eq!(goflags_with_toolexec("--toolexec=", "t").unwrap(), ("-toolexec=t".to_string(), None));
        assert!(goflags_with_toolexec("'broken", "t").is_none());
    }

    #[test]
    fn setup_keeps_the_users_helper_and_their_toolexec() {
        let none = |_: &str| None;
        let s = setup(Some("/f/forge"), none, false, None, false);
        assert_eq!(s.cacheprog.as_deref(), Some("/f/forge go --forge-internal-cacheprog"));
        assert_eq!((s.goflags, s.kept_cacheprog), (None, None));
        let theirs = |name: &str| (name == "GOCACHEPROG").then(|| "my-cacher --dir x".to_string());
        let s = setup(Some("/f/forge"), theirs, true, None, false);
        assert_eq!((s.cacheprog, s.kept_cacheprog.as_deref()), (None, Some("my-cacher --dir x")));
        assert_eq!(s.goflags.as_deref(), Some("\"-toolexec=/f/forge go --forge-internal-toolexec\""));
        let flags = |name: &str| (name == "GOFLAGS").then(|| "-toolexec=strace -mod=mod".to_string());
        let s = setup(Some("/f/forge"), flags, true, None, false);
        assert_eq!(s.next_toolexec.as_deref(), Some("strace"));
        assert_eq!(quoted_split(s.goflags.as_deref().unwrap()).unwrap(), strings(&["-mod=mod", "-toolexec=/f/forge go --forge-internal-toolexec"]));
        // On the command line it wins over GOFLAGS: nothing is counted.
        for flag in ["-toolexec=x", "--toolexec", "-toolexec"] {
            let s = setup(Some("/f/forge"), none, true, None, DriverFlags::parse(&strings(&["build", flag, "y", "."])).unwrap().toolexec);
            assert_eq!(s.goflags, None);
            assert!(s.notes[0].contains("-toolexec"), "{flag}");
        }
        assert!(!is_toolexec_flag("-toolexecx") && !is_toolexec_flag("toolexec"));
        let s = setup(None, none, true, None, false);
        assert_eq!((s.cacheprog, s.goflags), (None, None));
    }

    #[test]
    fn installed_go_env_is_used_even_with_goenv_off_and_never_overrides_user_settings() {
        let root = PrivateDir::new("go-settings").unwrap();
        let goroot = root.path().to_str().unwrap();
        let user = root.path().join("env");
        fs::write(root.path().join("go.env"), "GOFLAGS=-tags=corp -trimpath\nGOCACHEPROG=custom\nGOFLAGS=-ignored\n").unwrap();
        let var = |k: &str| match k {
            "GOENV" => Some("off".into()),
            "GOROOT" => Some(goroot.to_owned()),
            _ => None,
        };
        let file = GoEnvFile::load(&var);
        assert_eq!(go_setting(&var, &file, "GOFLAGS").as_deref(), Some("-tags=corp -trimpath"));
        assert_eq!(go_setting(&var, &file, "GOCACHEPROG").as_deref(), Some("custom"));
        assert_eq!(go_setting(&|_| Some("-v".into()), &file, "GOFLAGS").as_deref(), Some("-v"));

        // An explicitly empty user value also shadows the distribution default.
        fs::write(&user, format!("GOROOT={goroot}\nGOFLAGS=-v\nGOFLAGS=-tags=user\nGOCACHEPROG=\n")).unwrap();
        let var = |k: &str| (k == "GOENV").then(|| user.to_str().unwrap().to_string());
        let file = GoEnvFile::load(&var);
        assert_eq!(go_setting(&var, &file, "GOFLAGS").as_deref(), Some("-tags=user"));
        assert_eq!(go_setting(&var, &file, "GOCACHEPROG"), None);
    }

    #[test]
    fn bootstrap_matches_the_effective_build_trimpath_setting() {
        let check = |command: &str, defaults: &str| {
            let mut flags = DriverFlags::parse(&command.split_whitespace().map(str::to_string).collect::<Vec<_>>()).unwrap();
            flags.apply_defaults(defaults).unwrap();
            flags.trimpath.unwrap_or(false)
        };
        assert!(!check("build ./cmd", ""));
        assert!(check("build -p 2 -trimpath .", ""));
        assert!(check("-C pkg build ./cmd", "-p=2 '-trimpath'"));
        assert!(!check("build -C sub --trimpath=false .", "-trimpath"));
        assert!(check("build -trimpath=0 --trimpath=True .", ""));
        assert!(!check("run -ldflags -trimpath main.go -trimpath", ""));
        assert!(!check("test ./pkg -args -trimpath", ""));
    }

    #[test]
    fn go_settings_come_from_the_environment_then_the_go_env_file() {
        const FILE_CACHE: &str = if cfg!(windows) { "C:/from/file" } else { "/from/file" };
        const ENV_CACHE: &str = if cfg!(windows) { "C:/env/cache" } else { "/env/cache" };
        const ENV_FILE: &str = if cfg!(windows) { "C:/my/env" } else { "/my/env" };
        let file = GoEnvFile::parse(format!("GOFLAGS=-mod=mod\n# comment\nlower=x\nGOCACHEPROG=\nGOCACHE={FILE_CACHE}\nNOEQUALS\n").as_bytes());
        let env = |vars: &'static [(&'static str, &'static str)]| move |name: &str| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string());
        assert_eq!(go_setting(&env(&[]), &file, "GOFLAGS").as_deref(), Some("-mod=mod"));
        assert_eq!(go_setting(&env(&[("GOFLAGS", "-x")]), &file, "GOFLAGS").as_deref(), Some("-x"));
        assert_eq!(go_setting(&env(&[]), &file, "GOCACHEPROG"), None);
        assert_eq!(go_setting(&env(&[]), &file, "lower"), None);
        assert_eq!(gocache_dir(&env(&[]), &file), Some(PathBuf::from(FILE_CACHE)));
        assert_eq!(gocache_dir(&env(&[("GOCACHE", ENV_CACHE)]), &file), Some(PathBuf::from(ENV_CACHE)));
        assert_eq!(gocache_dir(&env(&[("GOCACHE", "relative")]), &file), None);
        assert_eq!(gocache_dir(&env(&[("GOCACHE", "off")]), &file), None);
        let empty = GoEnvFile::default();
        if cfg!(windows) {
            assert_eq!(gocache_dir(&env(&[("LocalAppData", "C:/local")]), &empty), Some(PathBuf::from("C:/local/go-build")));
            assert_eq!(go_env_file(&env(&[("AppData", "C:/roaming")])), Some(PathBuf::from("C:/roaming/go/env")));
        } else if cfg!(target_os = "macos") {
            assert_eq!(gocache_dir(&env(&[("HOME", "/h")]), &empty), Some(PathBuf::from("/h/Library/Caches/go-build")));
            assert_eq!(go_env_file(&env(&[("HOME", "/h")])), Some(PathBuf::from("/h/Library/Application Support/go/env")));
        } else if cfg!(unix) {
            assert_eq!(gocache_dir(&env(&[("HOME", "/h")]), &empty), Some(PathBuf::from("/h/.cache/go-build")));
            assert_eq!(gocache_dir(&env(&[("HOME", "/h"), ("XDG_CACHE_HOME", "/x")]), &empty), Some(PathBuf::from("/x/go-build")));
            assert_eq!(go_env_file(&env(&[("HOME", "/h")])), Some(PathBuf::from("/h/.config/go/env")));
        }
        assert_eq!(go_env_file(&env(&[("GOENV", "off"), ("HOME", "/h")])), None);
        assert_eq!(go_env_file(&env(&[("GOENV", ENV_FILE)])), Some(PathBuf::from(ENV_FILE)));
    }

    #[test]
    fn the_report_counts_what_the_helpers_left() {
        let mut stats = Stats::default();
        stats.add_cache("hits 86\nhit-bytes 19400000\nmisses 3\nputs 3\nput-bytes 317\nerrors 0\n");
        stats.add_actions("compile\t120\ncompile\t80\nlink\t410\ncgo\t5\nbroken line\n");
        let notes = vec!["a note".to_string()];
        let report = Report {
            mode: Mode::Cache,
            store: Some(Path::new("/s")),
            scope: "local".into(),
            kept_cacheprog: None,
            counted: true,
            forge: None,
            notes: &notes,
            wall: Duration::from_millis(1234),
        };
        let text = report.render(&stats);
        assert_eq!(
            text,
            "forge go: mode cache: Go's build cache is the Forge store /s (scope local)\n\
             forge go: cache: 86 hits (19.4 MB), 3 misses, 3 puts (317 B), 0 errors\n\
             forge go: stock tools: compile 2 (0.20 s), asm 0, link 1 (0.41 s), cgo 1 (0.01 s)\n\
             forge go: a note\n\
             forge go: 1.23 s in all, 0.61 s of tool time\n"
        );
        let off = Some(ForgeState::Off("GOARCH=riscv64 (Forge compiles Go for arm64 and amd64)"));
        let report = Report { mode: Mode::Forge, kept_cacheprog: Some("mine"), counted: false, forge: off, notes: &[], ..report };
        let text = report.render(&Stats::default());
        assert!(text.contains("mode forge: Forge's code generation is off for this command (GOARCH=riscv64"), "{text}");
        assert!(!text.contains("codegen:"), "{text}");
        assert!(text.contains("your GOCACHEPROG is Go's build cache (mine)"), "{text}");
        assert!(!text.contains("cache:") && !text.contains("stock tools:"), "{text}");
        let report = Report { mode: Mode::Cache, kept_cacheprog: None, ..report };
        assert!(report.render(&Stats::default()).contains("cache: not used by this command"));
    }

    #[test]
    fn the_report_says_what_forge_compiled() {
        let mut stats = Stats::default();
        stats.add_actions("compile\t300\ncompile\t100\nlink\t200\n");
        stats.add_compiles("forge\tk\nforge\tk/sub\nstock\t-race\tk/r\nfallback\thelper failed: EOF\tk/f\nbroken\n");
        stats.add_functions(
            "emitted\treduce\t-\tk.Sum\nemitted\treduce\t-\tk.Xor\nemitted\tdot\t-\tk.Dot\n\
             rejected\treduce\tcode check: a call (bl) at 4\tk.Odd\nrejected\t-\tcalls\tk.Main\nrejected\t-\tcalls\tk.F\n\
             rejected\t-\tloop body is not a supported reduction\tk.G\nfallback\t-\thelper: EOF\tk.H\nnoise\n\
             cold\treduce\tcold in the profile\tk.I\ncold\tmap\tcold in the profile\tk.J\n",
        );
        let report = Report {
            mode: Mode::Forge,
            store: Some(Path::new("/s")),
            scope: "local".into(),
            kept_cacheprog: None,
            counted: true,
            forge: Some(ForgeState::On { version: "go1.27.5", built: Some(Duration::from_millis(41_000)), only: None }),
            notes: &[],
            wall: Duration::from_millis(2000),
        };
        let text = report.render(&stats);
        assert_eq!(
            text,
            "forge go: mode forge: Go's compiler for go1.27.5 with Forge's code generation, built in 41.00 s\n\
             forge go: mode forge: Go's build cache is the Forge store /s (scope local)\n\
             forge go: cache: not used by this command\n\
             forge go: codegen: 2 compiles with Forge's code generation, 2 with Go's alone (fallback helper failed: EOF 1, stock -race 1)\n\
             forge go: codegen: 6 functions matched a shape, 3 verified and emitted (reduce 2, dot 1), 2 skipped as cold (cold in the profile 2), 1 rejected (reduce: code check: a call (bl) at 4 1)\n\
             forge go: codegen: 3 functions left to Go (calls 2, loop body is not a supported reduction 1), 1 stock fallbacks (helper: EOF 1)\n\
             forge go: tools: compile 2 (0.40 s), asm 0, link 1 (0.20 s)\n\
             forge go: 2.00 s in all, 0.60 s of tool time\n"
        );
        let report = Report { forge: Some(ForgeState::On { version: "go1.27.5", built: None, only: Some("the 2 hot functions of cpu.pprof") }), ..report };
        let text = report.render(&Stats::default());
        assert!(text.starts_with("forge go: mode forge: Go's compiler for go1.27.5 with Forge's code generation\n"), "{text}");
        assert!(text.contains("codegen: 0 compiles with Forge's code generation, 0 with Go's alone\n"), "{text}");
        assert!(text.contains("codegen: 0 functions matched a shape, 0 verified and emitted, 0 skipped as cold, 0 rejected\n"), "{text}");
        assert!(text.contains("codegen: for the 2 hot functions of cpu.pprof only\n"), "{text}");
    }

    #[test]
    fn only_driver_gcflags_get_marked() {
        let marked = |args: &[&str]| {
            let args = strings(args);
            DriverFlags::parse(&args).unwrap().mark_args(&args, "m")
        };
        for name in ["-gcflags=artifact", "-gcflags"] {
            let args = ["build", "-o", name, "."];
            assert_eq!(marked(&args), args);
        }
        assert_eq!(marked(&["build", "-o", "app", "-gcflags=-m", "."]), ["build", "-o", "app", "-gcflags=-m -forge=m", "."]);
        for (action, options) in [
            ("build", "C o tags ldflags asmflags pkgdir overlay pgo mod modfile buildmode compiler gccgoflags installsuffix toolexec coverpkg"),
            ("test", "o exec coverprofile cpuprofile memprofile outputdir vet run test.run test.coverprofile timeout"),
            ("run", "exec p covermode"),
            ("install", "tags coverpkg"),
            ("vet", "vettool c tags"),
        ] {
            for option in options.split_whitespace() {
                let option = format!("--{option}");
                let args = [action, &option, "-gcflags", "--gcflags", "-m", "."];
                assert_eq!(marked(&args), [action, &option, "-gcflags", "--gcflags", "-m -forge=m", "."], "{args:?}");
            }
        }
        assert_eq!(marked(&["-C", "-gcflags", "test", "-c", ".", "./pkg", "--gcflags=-m"])[6], "--gcflags=-m -forge=m");
        for args in [
            &["build", "--", "-gcflags=-m"][..],
            &["run", "-C", "dir", "-tags", "abc", "main.go", "-gcflags=-m"],
            &["test", ".", "-args", "-gcflags=-m"],
            &["test", ".", "-v", "literal", "-gcflags=-m"],
        ] {
            assert_eq!(marked(args), args);
        }
    }

    #[test]
    fn help_and_dry_run_respect_driver_boundaries_and_precedence() {
        let skip = |args: &[&str], goflags: &str| {
            let mut flags = DriverFlags::parse(&strings(args)).unwrap();
            flags.apply_defaults(goflags).unwrap();
            flags.skip_setup()
        };
        for action in ["build", "test", "run", "install", "vet"] {
            for flag in ["-n", "--n=True", "-h", "-help", "--help"] {
                assert!(skip(&[action, "-C", "dir", "-tags", "tag", flag, "."], ""));
                assert!(!skip(&["-C", "dir", action, "-ldflags", flag, "."], ""));
                assert!(!skip(&[action, "--", flag], ""));
            }
            assert!(skip(&[action, "."], "'-tags=a b' --n"));
            assert!(!skip(&[action, "-n=false", "."], "-n"));
            assert!(!skip(&[action, "-n", "--n=0", "."], "-n=true"));
            assert!(!skip(&[action, "."], "-n -n=false '-ldflags=-n -h'"));
        }
        assert!(skip(&["test", ".", "-n"], ""));
        assert!(skip(&["test", "-run", "-n", ".", "-help"], ""));
        for args in [
            &["build", "-o", "-n", "."][..],
            &["build", "-o", "--help", "."],
            &["run", ".", "-n", "-h"],
            &["test", "-run", "-n", ".", "--args", "--help"],
            &["test", ".", "-args", "-n"],
        ] {
            assert!(!skip(args, ""), "{args:?}");
        }
    }

    #[test]
    fn the_mark_goes_into_every_gcflags_and_out_of_the_compiles() {
        let m = "0123";
        let flags = mark_goflags("-mod=mod -gcflags=-m '-gcflags=all=-l -B' -gcflags=", m).unwrap();
        assert_eq!(
            quoted_split(&flags).unwrap(),
            strings(&["-gcflags=all=-forge=0123", "-gcflags=std=", "-mod=mod", "-gcflags=-m -forge=0123", "-gcflags=all=-l -B -forge=0123", "-gcflags="])
        );
        assert_eq!(quoted_split(&mark_goflags("", m).unwrap()).unwrap(), strings(&["-gcflags=all=-forge=0123", "-gcflags=std="]));
        assert!(mark_goflags("'broken", m).is_none());
        // On the command line: the subcommand's flags only.
        let mark_args = |args: &[String], mark: &str| DriverFlags::parse(args).unwrap().mark_args(args, mark);
        assert_eq!(
            mark_args(&strings(&["build", "-gcflags=-S", "--gcflags", "std=-N", "-o", "out", ".", "-gcflags=x"]), m),
            strings(&["build", "-gcflags=-S -forge=0123", "--gcflags", "std=-N -forge=0123", "-o", "out", ".", "-gcflags=x"])
        );
        assert_eq!(mark_args(&strings(&["-C", "dir", "test", "-gcflags=-S", "./..."]), m)[3], "-gcflags=-S -forge=0123");
        assert_eq!(mark_args(&strings(&["run", ".", "-gcflags=-S"]), m)[2], "-gcflags=-S");
        for separator in ["-args", "--args"] {
            let args = strings(&["-C", "dir", "test", "-gcflags=-m", separator, "-gcflags=literal", "--gcflags", "-N"]);
            let marked = mark_args(&args, m);
            assert_eq!(marked[3], "-gcflags=-m -forge=0123");
            assert_eq!(marked[4..], args[4..]);
        }
        // Forge's wrapper takes it out again.
        let mut args = strings(&["-o", "x.a", "-forge=0123", "-p", "k", "-forge=4567"]);
        assert_eq!(take_mark(&mut args).as_deref(), Some("4567"));
        assert_eq!(args, strings(&["-o", "x.a", "-p", "k"]));
        assert_eq!(take_mark(&mut args), None);
        // and leaves instrumented, unoptimized and standard compiles to Go.
        for (arg, why) in [("-race", "-race"), ("-N", "-N"), ("-std", "standard library"), ("-coveragecfg=/x", "coverage"), ("-d=checkptr", "instrumented")] {
            assert_eq!(left_to_go(&strings(&["-p", "k", arg])), Some(why), "{arg}");
        }
        assert_eq!(left_to_go(&strings(&["-p", "k", "-l", "-m", "-S"])), None);
        // The Go version a compile is for.
        for (args, version) in [
            (&["-p", "k", "-o", "x.a"][..], None),
            (&["-p", "k", "-goversion", "go1.27.5", "-o", "x.a"], Some("go1.27.5")),
            (&["-goversion=go1.28.0", "x.go"], Some("go1.28.0")),
            (&["--goversion", "go1.27.5", "--goversion=go1.28rc1"], Some("go1.28rc1")),
            (&["goversion", "go1.28.0", "-goversions=x"], None),
        ] {
            assert_eq!(goversion(&strings(args)), version, "{args:?}");
        }
    }

    #[test]
    fn times_are_rfc3339() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(rfc3339(4_107_542_399), "2100-02-28T23:59:59Z");
    }

    // ---------------------------------------------------------- the protocol

    struct Fixture {
        _dir: PrivateDir,
        root: PathBuf,
        helper: Helper,
    }

    fn fixture() -> Fixture {
        let dir = PrivateDir::new("go-test").unwrap();
        let root = std::path::absolute(dir.path()).unwrap();
        let store = Store::open(&root.join("store")).unwrap();
        fs::create_dir(root.join("stats")).unwrap();
        let helper = Helper::new(Some(store), root.join("gocache").join(STAGE_DIR), "test".into(), Some(root.join("stats")));
        Fixture { _dir: dir, root, helper }
    }

    fn sha256(data: &[u8]) -> [u8; 32] {
        let mut sha = Sha256::new();
        sha.update(data);
        sha.finish()
    }

    fn action(n: u8) -> Vec<u8> {
        vec![n; 32]
    }

    fn put(id: i64, action: &[u8], body: &[u8]) -> String {
        put_claiming(id, action, &sha256(body), body.len(), body)
    }

    fn put_claiming(id: i64, action: &[u8], output: &[u8], size: usize, body: &[u8]) -> String {
        let mut text = json!({ "ID": id, "Command": "put", "ActionID": BASE64.encode(action), "OutputID": BASE64.encode(output), "BodySize": size }).to_string();
        text.push_str("\n\n");
        if size > 0 {
            text.push_str(&format!("\"{}\"\n", BASE64.encode(body)));
        }
        text
    }

    fn get(id: i64, action: &[u8]) -> String {
        format!("{}\n\n", json!({ "ID": id, "Command": "get", "ActionID": BASE64.encode(action) }))
    }

    fn close(id: i64) -> String {
        format!("{}\n\n", json!({ "ID": id, "Command": "close" }))
    }

    /// Serves `input`; the responses by ID, checking each ID comes once and
    /// the capabilities come first.
    fn serve(helper: &Helper, input: &str) -> (HashMap<i64, Value>, Vec<i64>) {
        let mut out = Vec::new();
        helper.serve(&mut Cursor::new(input.as_bytes().to_vec()), &mut out, 4).unwrap();
        let text = String::from_utf8(out).unwrap();
        let mut by_id = HashMap::new();
        let mut order = Vec::new();
        for line in text.lines() {
            let value: Value = serde_json::from_str(line).unwrap();
            let id = value["ID"].as_i64().unwrap();
            assert!(by_id.insert(id, value).is_none(), "ID {id} answered twice");
            order.push(id);
        }
        assert_eq!(order.first(), Some(&0));
        #[allow(unused_mut)]
        let mut commands = vec!["get", "put", "close"];
        #[cfg(target_os = "macos")]
        if helper.native {
            commands.push(put_file::COMMAND);
        }
        assert_eq!(by_id[&0]["KnownCommands"], json!(commands));
        (by_id, order)
    }

    fn disk_path(response: &Value) -> PathBuf {
        let path = PathBuf::from(response["DiskPath"].as_str().unwrap());
        assert!(path.is_absolute() && path.extension().is_none(), "{path:?}");
        path
    }

    #[test]
    fn put_then_get_round_trips_through_the_store() {
        let f = fixture();
        let body = b"package archive bytes".repeat(1000);
        let (r, order) = serve(&f.helper, &(put(1, &action(1), &body) + &close(2)));
        assert_eq!(order.last(), Some(&2), "close is answered last");
        let staged = disk_path(&r[&1]);
        assert_eq!(fs::read(&staged).unwrap(), body);
        assert!(staged.starts_with(f.root.join("gocache")));
        // Another GOCACHE: only the store has it.
        let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("gocache2").join(STAGE_DIR), "test".into(), None);
        let (r, _) = serve(&other, &(get(1, &action(1)) + &get(2, &action(9)) + &close(3)));
        assert_eq!(r[&1]["Miss"], Value::Null);
        assert_eq!(r[&1]["Size"], json!(body.len()));
        assert_eq!(r[&1]["OutputID"], json!(BASE64.encode(sha256(&body))));
        assert!(r[&1]["Time"].as_str().unwrap().ends_with('Z'));
        let path = disk_path(&r[&1]);
        assert!(path.starts_with(f.root.join("gocache2")));
        assert_eq!(fs::read(&path).unwrap(), body);
        assert_eq!(r[&2]["Miss"], json!(true));
        // Another scope never sees it.
        let foreign = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("gocache3").join(STAGE_DIR), "ci-untrusted".into(), None);
        let (r, _) = serve(&foreign, &(get(1, &action(1)) + &close(2)));
        assert_eq!(r[&1]["Miss"], json!(true));
        // The counts reach the stats directory.
        let stats = Stats::read(&f.root.join("stats"));
        assert_eq!((stats.helpers, stats.cache("puts"), stats.cache("put-bytes")), (1, 1, body.len() as u64));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_packaged_driver_puts_files_by_name() {
        use std::os::unix::fs::PermissionsExt;
        let by_name = |id: i64, action: &[u8], path: &Path| {
            let path = path.to_str().unwrap();
            let request = json!({ "ID": id, "Command": put_file::COMMAND, "ActionID": BASE64.encode(action), "BodySize": path.len() });
            let body = if path.is_empty() { String::new() } else { format!("\"{}\"\n", BASE64.encode(path)) };
            format!("{request}\n\n{body}")
        };
        let mut f = fixture();
        f.helper.native = true;
        let body = b"package archive bytes".repeat(40_000);
        let (archive, empty, link) = (f.root.join("_pkg_.a"), f.root.join("empty"), f.root.join("link"));
        fs::write(&archive, &body).unwrap();
        fs::write(&empty, b"").unwrap();
        std::os::unix::fs::symlink(&archive, &link).unwrap();
        let input = by_name(1, &action(1), &archive)
            + &by_name(2, &action(2), &empty)
            // None of these is a file this side may name, and the stream
            // stays in step after each.
            + &by_name(3, &action(3), &link)
            + &by_name(4, &action(4), &f.root)
            + &by_name(5, &action(5), &f.root.join("missing"))
            + &by_name(6, &action(6), Path::new("_pkg_.a"))
            + &by_name(7, &[], &archive)
            + &by_name(8, &action(8), Path::new(""))
            + &by_name(9, &action(9), &PathBuf::from("/x".repeat(600)))
            + &put(10, &action(10), b"ok")
            + &close(11);
        let (r, order) = serve(&f.helper, &input);
        assert_eq!(order.last(), Some(&11));
        for (id, want) in [(1, &body[..]), (2, b"")] {
            assert_eq!(r[&id]["OutputID"], json!(BASE64.encode(sha256(want))));
            assert_eq!(r[&id]["Size"], json!(want.len()));
            assert_eq!(fs::read(disk_path(&r[&id])).unwrap(), want);
        }
        for id in 3..10 {
            assert!(r[&id]["Err"].is_string(), "{id}: {}", r[&id]);
        }
        assert_eq!(fs::read(disk_path(&r[&10])).unwrap(), b"ok");
        // The staged file is a private copy, not another name of the file.
        let staged = disk_path(&r[&1]);
        assert_eq!(fs::metadata(&staged).unwrap().permissions().mode() & 0o777, 0o600);
        fs::write(&archive, b"rewritten in place").unwrap();
        assert_eq!(fs::read(&staged).unwrap(), body);
        let tmp = f.root.join("gocache").join(STAGE_DIR).join("tmp");
        assert_eq!(fs::read_dir(&tmp).map(|d| d.count()).unwrap_or(0), 0);
        // Another GOCACHE finds the output in the store.
        let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("gocache2").join(STAGE_DIR), "test".into(), None);
        let (r, _) = serve(&other, &(get(1, &action(1)) + &get(2, &action(3)) + &close(3)));
        assert_eq!(fs::read(disk_path(&r[&1])).unwrap(), body);
        assert_eq!(r[&2]["Miss"], json!(true));
        // An unmodified cmd/go is neither offered the command nor obeyed.
        fs::write(&archive, &body).unwrap();
        let (r, _) = serve(&other, &(by_name(1, &action(12), &archive) + &put(2, &action(13), b"ok") + &close(3)));
        assert!(r[&1]["Err"].is_string());
        assert_eq!(fs::read(disk_path(&r[&2])).unwrap(), b"ok");
    }

    #[test]
    fn an_empty_body_is_a_file_too() {
        let f = fixture();
        let empty: &[u8] = b"";
        let (r, _) = serve(&f.helper, &(put(1, &action(2), empty) + &get(2, &action(2)) + &close(3)));
        let path = disk_path(&r[&1]);
        assert_eq!(fs::metadata(&path).unwrap().len(), 0);
        assert_eq!(r[&2]["OutputID"], json!(BASE64.encode(sha256(empty))));
        assert_eq!(r[&2]["Size"], json!(0));
        let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("other").join(STAGE_DIR), "test".into(), None);
        let (r, _) = serve(&other, &(get(1, &action(2)) + &close(2)));
        assert_eq!(fs::metadata(disk_path(&r[&1])).unwrap().len(), 0);
    }

    #[test]
    fn a_body_that_is_not_its_output_is_refused_and_misses() {
        let f = fixture();
        let body = b"compiled".to_vec();
        let input = put_claiming(1, &action(3), &sha256(b"something else"), body.len(), &body)
            + &put_claiming(2, &action(4), &sha256(&body), body.len() + 5, &body)
            + &put_claiming(3, &action(5), &[1, 2, 3], body.len(), &body)
            // The stream stays in step after each: this one is fine.
            + &put(4, &action(6), b"ok")
            + &get(5, &action(3))
            + &get(6, &action(4))
            + &get(7, &action(6))
            + &close(8);
        let (r, _) = serve(&f.helper, &input);
        assert!(r[&1]["Err"].as_str().unwrap().contains("OutputID"));
        assert!(r[&2]["Err"].as_str().unwrap().contains("bytes"));
        assert!(r[&3]["Err"].as_str().unwrap().contains("32"));
        assert_eq!(fs::read(disk_path(&r[&4])).unwrap(), b"ok");
        assert_eq!((&r[&5]["Miss"], &r[&6]["Miss"], &r[&7]["Miss"]), (&json!(true), &json!(true), &Value::Null));
        // Nothing half-written stays behind.
        let tmp = f.root.join("gocache").join(STAGE_DIR).join("tmp");
        assert_eq!(fs::read_dir(&tmp).map(|d| d.count()).unwrap_or(0), 0);
    }

    #[test]
    fn a_damaged_or_missing_blob_is_a_miss() {
        let f = fixture();
        let body = b"object code".repeat(100);
        serve(&f.helper, &(put(1, &action(7), &body) + &put(2, &action(8), &body[1..]) + &close(3)));
        let store = Store::open(&f.root.join("store")).unwrap();
        let blob = |data: &[u8]| store.blob_path(&hash::hex_of(data));
        // Same length, other bytes: the BLAKE3 check fails.
        let path = blob(&body);
        let mut damaged = body.clone();
        damaged[10] ^= 1;
        fs::remove_file(&path).unwrap();
        fs::write(&path, &damaged).unwrap();
        fs::remove_file(blob(&body[1..])).unwrap();
        let fresh = Helper::new(Some(store), f.root.join("fresh").join(STAGE_DIR), "test".into(), None);
        let (r, _) = serve(&fresh, &(get(1, &action(7)) + &get(2, &action(8)) + &close(3)));
        assert_eq!((&r[&1]["Miss"], &r[&2]["Miss"]), (&json!(true), &json!(true)));
        assert!(!fresh.staged(&sha256(&body)).exists());
    }

    #[test]
    fn a_stale_staged_file_is_staged_again() {
        let f = fixture();
        let body = b"archive".repeat(50);
        serve(&f.helper, &(put(1, &action(10), &body) + &close(2)));
        let fresh = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("fresh").join(STAGE_DIR), "test".into(), None);
        let path = fresh.staged(&sha256(&body));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"short").unwrap();
        let (r, _) = serve(&fresh, &(get(1, &action(10)) + &close(2)));
        assert_eq!(disk_path(&r[&1]), path);
        assert_eq!(fs::read(&path).unwrap(), body);
    }

    #[test]
    fn answer_an_isolated_go_get_and_queue_a_buffered_batch() {
        let f = fixture();
        serve(&f.helper, &(put(1, &action(7), b"package") + &close(2)));
        let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("other"), "test".into(), None);
        // Go flushes two newlines after every request. Only the first
        // get is alone in its read, followed by two gets and a close.
        let first = get(1, &action(7));
        let batch = get(2, &action(7)) + &get(3, &action(8)) + &close(4);
        let mut input = BufReader::new(io::Read::chain(first.as_bytes(), batch.as_bytes()));
        let out = Mutex::new(Vec::new());
        let (jobs, queue) = mpsc::channel();
        let pending = Pending::default();
        assert!(matches!(other.read_requests(&mut input, &out, &jobs, &pending, true), Ok(Ended::Close(4))));
        drop(jobs);
        let reply: Value = serde_json::from_slice(&out.lock().unwrap()).unwrap();
        assert_eq!(reply["ID"], 1);
        assert_eq!(fs::read(disk_path(&reply)).unwrap(), b"package");
        let jobs: Vec<_> = queue.into_iter().collect();
        assert!(matches!(jobs.as_slice(), [Job::Record(_), Job::Get { id: 2, .. }, Job::Get { id: 3, .. }]));
        for job in jobs {
            let _done = Done(&pending);
            other.run(job, &out);
        }
        pending.wait_idle();
        assert_eq!(other.counts.hits.load(Ordering::Relaxed), 2);
        assert_eq!(other.counts.misses.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_single_worker_never_blocks_a_buffered_cache_lookup() {
        let f = fixture();
        let data = get(1, &action(7)) + &get(2, &action(8)) + &close(3);
        let mut input = BufReader::new(data.as_bytes());
        let out = Mutex::new(Vec::new());
        let (jobs, queue) = mpsc::channel();
        let pending = Pending::default();
        assert!(matches!(f.helper.read_requests(&mut input, &out, &jobs, &pending, false), Ok(Ended::Close(3))));
        drop(jobs);
        assert!(queue.into_iter().next().is_none());
        let replies: Vec<_> = serde_json::Deserializer::from_slice(&out.into_inner().unwrap()).into_iter::<Value>().map(Result::unwrap).collect();
        assert_eq!(replies.len(), 2);
        assert!(replies.iter().all(|reply| reply["Miss"] == true));
    }

    #[test]
    fn pipelined_requests_are_each_answered_once() {
        let f = fixture();
        let mut input = String::new();
        for n in 0..40u8 {
            input += &put(i64::from(n) + 1, &action(100 + n), &vec![n; usize::from(n) * 37]);
        }
        for n in 0..40u8 {
            input += &get(i64::from(n) + 100, &action(100 + n));
        }
        input += &close(1000);
        let (r, order) = serve(&f.helper, &input);
        assert_eq!(r.len(), 82);
        assert_eq!(order.last(), Some(&1000));
        for n in 0..40u8 {
            let response = &r[&(i64::from(n) + 100)];
            assert_eq!(response["Size"], json!(usize::from(n) * 37), "{n}");
            assert_eq!(fs::read(disk_path(response)).unwrap(), vec![n; usize::from(n) * 37]);
        }
        let stats = Stats::read(&f.root.join("stats"));
        assert_eq!((stats.cache("hits"), stats.cache("puts"), stats.cache("errors")), (40, 40, 0));
    }

    #[test]
    fn the_stream_may_be_spaced_escaped_and_end_without_close() {
        let f = fixture();
        let body = b"slashes ///???>>>".to_vec();
        let encoded = BASE64.encode(&body).replace('/', "\\/");
        let request = json!({ "ID": 1, "Command": "put", "ActionID": BASE64.encode(action(20)), "ObjectID": BASE64.encode(sha256(&body)), "BodySize": body.len() });
        let input = format!("  \r\n\t{request}  \"{encoded}\"\n\n{}\n{{\"ID\":3,\"Command\":\"stats\"}}", get(2, &action(20)));
        let (r, _) = serve(&f.helper, &input);
        assert_eq!(fs::read(disk_path(&r[&1])).unwrap(), body);
        assert_eq!(r[&2]["Size"], json!(body.len()));
        assert!(r[&3]["Err"].as_str().unwrap().contains("unknown command"));
        // A broken stream is an error, never a panic.
        let mut out = Vec::new();
        assert!(f.helper.serve(&mut Cursor::new(b"{\"ID\":1,\"Command\":\"get\"".to_vec()), &mut out, 1).is_err());
        assert!(f.helper.serve(&mut Cursor::new(b"[1]".to_vec()), Vec::new(), 1).is_err());
        let partial = format!("{}\"{}", put(5, &action(21), b"x").split("\n\n").next().unwrap(), "eA");
        assert!(f.helper.serve(&mut Cursor::new(partial.into_bytes()), Vec::new(), 1).is_err());
        assert_eq!(fs::read_dir(f.helper.stage.join("tmp")).unwrap().count(), 0);
    }

    #[test]
    fn workers_share_the_go_budget_with_the_protocol_reader() {
        assert_eq!(cache_workers(14, Some("4")), 3);
        assert_eq!(cache_workers(14, Some("1")), 1);
        assert_eq!(cache_workers(2, Some("8")), 1);
        for limit in [None, Some("0"), Some("bad")] {
            assert_eq!(cache_workers(14, limit), 8);
        }
    }

    #[test]
    fn request_size_includes_the_last_input_buffer() {
        let input = |n: usize| Cursor::new(format!("{{\"id\":\"{}\"}}", "x".repeat(n - 9)));
        assert_eq!(read_object(&mut input(MAX_REQUEST)).unwrap().unwrap().len(), MAX_REQUEST);
        assert!(read_object(&mut input(MAX_REQUEST + 1)).is_err());
    }

    #[test]
    fn padding_can_only_end_the_last_base64_group_even_across_reads() {
        let block = "AQID".repeat(BODY_CHUNK / 4 - 1) + "BA==";
        for (tail, valid) in [("", true), (" \\n ", true), ("AQID", false), (" \\n AQID", false)] {
            let text = format!("\"{block}{tail}\" {{}}");
            let mut input = BufReader::with_capacity(BODY_CHUNK + 1, Cursor::new(text));
            assert_eq!(read_body(&mut input, &mut |_| {}).unwrap().is_ok(), valid, "{tail:?}");
            assert_eq!(read_object(&mut input).unwrap().as_deref(), Some(&b"{}"[..]));
        }
    }

    #[test]
    fn swapped_manifests_do_not_change_the_action_that_was_requested() {
        let f = fixture();
        let body = b"one";
        serve(&f.helper, &(put(1, &action(7), body) + &put(2, &action(8), b"two") + &close(3)));
        let store = f.helper.store.as_ref().unwrap();
        let manifest = |id| store.manifests(&store_key("test", &action(id))).next().unwrap().0;
        // A manifest copied to the wrong action, retaining its blob name.
        let original = manifest(8);
        let wrong = original.with_file_name(manifest(7).file_name().unwrap());
        fs::remove_file(original).unwrap();
        fs::copy(manifest(7), &wrong).unwrap();
        let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("stage"), "test".into(), None);
        assert!(other.get(&action(8), None).is_none());
        assert_eq!(other.get(&action(7), None).unwrap().0.output_id, sha256(body));
        let path = manifest(7);
        fs::rename(&path, path.with_file_name("0".repeat(64))).unwrap();
        assert!(other.get(&action(7), None).is_none());
    }

    #[test]
    fn a_mismatched_go_output_id_cannot_overwrite_another_package() {
        for (legacy, count) in [(false, 1), (true, 1), (false, 32768), (true, 32768), (false, 1 << 19), (true, 1 << 19)] {
            let one = b"one".repeat(count);
            let two = b"two".repeat(count);
            let f = fixture();
            let (r, _) = serve(&f.helper, &(put(1, &action(7), &one) + &put(2, &action(8), &two) + &close(3)));
            let store = f.helper.store.as_ref().unwrap();
            let (path, mut manifest) = store.manifests(&store_key("test", &action(7))).next().unwrap();
            if legacy {
                manifest.env.retain(|(k, _)| k == OUTPUT_ID_KEY || k == ACTION_ID_KEY);
            }
            manifest.env.iter_mut().find(|(k, _)| k == OUTPUT_ID_KEY).unwrap().1 = Some(hash::hex(&sha256(&two)));
            fs::write(&path, manifest.to_text()).unwrap();
            let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.helper.stage.clone(), "test".into(), None);
            let hit = other.get(&action(7), None);
            let other_file = disk_path(&r[&2]);
            assert!(fs::read(&other_file).unwrap() == two);
            let mut shard = fs::read_dir(other_file.parent().unwrap()).unwrap();
            assert!(shard.all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-tmp-")));
            assert!(hit.is_none());
            assert_eq!(fs::read_dir(f.helper.stage.join("tmp")).unwrap().count(), 0);
            assert_eq!(other.get(&action(8), None).unwrap().0.output_id, sha256(&two));
        }
    }

    #[test]
    fn an_old_stage_must_match_both_ids_even_after_a_digest_hit() {
        let f = fixture();
        for body in [b"abc".to_vec(), b"def".repeat(32 << 10)] {
            let path = f.root.join("staged");
            fs::write(&path, &body).unwrap();
            let size = body.len() as u64;
            let blob = hash::hex_of(&body);
            let actual = sha256(&body);
            let wrong = sha256(b"wrong");
            assert!(staged_whole(&path, size, &blob, None, None));
            assert!(!staged_whole(&path, size, &blob, None, Some(&wrong)));
            assert!(staged_whole(&path, size, &blob, None, Some(&actual)));
            assert!(staged_whole(&path, size, &blob, None, Some(&actual)));
            assert!(!staged_whole(&path, size, &blob, None, Some(&wrong)));
            assert!(!staged_whole(&path, size, &hash::hex_of(b"other"), None, Some(&actual)));
        }
    }

    #[test]
    fn a_verified_legacy_record_stays_readable_with_an_empty_stage() {
        let f = fixture();
        let body = b"legacy package";
        serve(&f.helper, &(put(1, &action(7), body) + &close(2)));
        let store = f.helper.store.as_ref().unwrap();
        let (path, mut manifest) = store.manifests(&store_key("test", &action(7))).next().unwrap();
        manifest.env.retain(|(k, _)| k == OUTPUT_ID_KEY || k == ACTION_ID_KEY);
        fs::write(&path, manifest.to_text()).unwrap();
        for dir in ["fresh", "again"] {
            let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join(dir), "test".into(), None);
            let (entry, _) = other.get(&action(7), None).unwrap();
            assert_eq!(entry.output_id, sha256(body));
            assert_eq!(entry.created, manifest.created);
            assert_eq!(fs::read(entry.path).unwrap(), body);
            assert_eq!(fs::read_to_string(&path).unwrap(), manifest.to_text());
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn an_isolated_legacy_restore_checks_the_clone_before_publication() {
        if store::link_mode() != store::LinkMode::Auto {
            return;
        }
        let f = fixture();
        let body = vec![b'x'; 1 << 20];
        serve(&f.helper, &(put(1, &action(7), &body) + &close(2)));
        let store = f.helper.store.as_ref().unwrap();
        let (path, mut manifest) = store.manifests(&store_key("test", &action(7))).next().unwrap();
        manifest.env.retain(|(k, _)| k == OUTPUT_ID_KEY || k == ACTION_ID_KEY);
        fs::write(&path, manifest.to_text()).unwrap();
        let reader = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("reader"), "test".into(), None);
        let dest = reader.staged(&sha256(&body));
        let out = Mutex::new(Vec::new());
        let pending = Pending::default();
        let (jobs, queue) = mpsc::channel();
        // One worker must suffice: it can help the reader verify the bytes
        // before publication, and do the usual bookkeeping after the reply.
        let checks = std::thread::scope(|s| {
            let (reader, out, pending) = (&reader, &out, &pending);
            let path = &dest;
            let worker = s.spawn(move || {
                let mut checks = 0;
                for job in queue {
                    let _done = Done(pending);
                    if !matches!(job, Job::Record(_)) {
                        assert!(!path.exists());
                        checks += 1;
                    }
                    reader.run(job, out);
                }
                checks
            });
            let request = get(1, &action(7));
            let mut input = BufReader::new(request.as_bytes());
            assert!(matches!(reader.read_requests(&mut input, out, &jobs, pending, true), Ok(Ended::Eof)));
            drop(jobs);
            worker.join().unwrap()
        });
        pending.wait_idle();
        let reply: Value = serde_json::from_slice(&out.lock().unwrap()).unwrap();
        assert_eq!(disk_path(&reply), dest);
        assert_eq!(fs::read(&dest).unwrap(), body);
        assert_eq!(checks, 1);
    }

    #[test]
    fn a_restored_package_remembers_the_verified_file_until_it_changes() {
        for (legacy, count) in [(false, 32 << 10), (true, 32 << 10), (false, 1 << 20), (true, 1 << 20)] {
            let f = fixture();
            let body = vec![b'a'; count];
            serve(&f.helper, &(put(1, &action(7), &body) + &close(2)));
            let store = f.helper.store.as_ref().unwrap();
            let (path, mut manifest) = store.manifests(&store_key("test", &action(7))).next().unwrap();
            if legacy {
                manifest.env.retain(|(k, _)| k == OUTPUT_ID_KEY || k == ACTION_ID_KEY);
                fs::write(&path, manifest.to_text()).unwrap();
            }
            let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.root.join("other"), "test".into(), None);
            let (response, _) = serve(&other, &(get(1, &action(7)) + &close(2)));
            let staged = disk_path(&response[&1]);
            assert_eq!(fs::read(&staged).unwrap(), body);
            let record = staged.with_extension("blake3");
            if cfg!(target_os = "macos")
                && let Some(id) = store::FileIdentity::from_path(&staged)
                && id.ctime_nsec != 0
            {
                let text = fs::read_to_string(&record).expect("a settled restore saves its checked digest before close");
                assert!(text.starts_with(&id.stamp_string()));
                assert!(text.trim_end().ends_with(&hash::hex_of(&body)));
            }
            let modified = fs::metadata(&staged).unwrap().modified().unwrap();
            fs::write(&staged, vec![b'b'; count]).unwrap();
            fs::File::options().write(true).open(&staged).unwrap().set_modified(modified).unwrap();
            let (response, _) = serve(&other, &(get(1, &action(7)) + &close(2)));
            assert_eq!(fs::read(disk_path(&response[&1])).unwrap(), body);
        }
    }

    #[test]
    fn same_length_staged_writes_do_not_replace_a_put_or_a_store_hit() {
        let f = fixture();
        let body = &b"good".repeat(32 << 10);
        let (r, _) = serve(&f.helper, &(put(1, &action(7), body) + &close(2)));
        let path = disk_path(&r[&1]);
        let other = Helper::new(Store::open(&f.root.join("store")).ok(), f.helper.stage.clone(), "test".into(), None);
        for helper in [&f.helper, &other] {
            assert_eq!(helper.get(&action(7), None).unwrap().0.path, path);
            let time = path.metadata().unwrap().modified().unwrap();
            fs::write(&path, b"oops".repeat(32 << 10)).unwrap();
            fs::File::options().write(true).open(&path).unwrap().set_modified(time).unwrap();
            assert!(fs::read(helper.get(&action(7), None).unwrap().0.path).unwrap().as_slice() == body);
        }
    }

    #[test]
    fn bodies_decode_across_chunks() {
        let body: Vec<u8> = (0..(BODY_CHUNK * 2 + 7)).map(|i| (i * 31 % 251) as u8).collect();
        let text = format!("\"{}\"", BASE64.encode(&body));
        let mut got = Vec::new();
        let mut input = BufReader::with_capacity(1000, Cursor::new(text.into_bytes()));
        read_body(&mut input, &mut |data| got.extend_from_slice(data)).unwrap().unwrap();
        assert_eq!(got, body);
        let mut input = Cursor::new(b"\"!!!!\" ".to_vec());
        assert!(read_body(&mut input, &mut |_| {}).unwrap().is_err());
        assert_eq!(skip_space(&mut input).unwrap(), None);
    }

    #[test]
    fn trimming_removes_only_old_unused_outputs() {
        let f = fixture();
        let stage = &f.helper.stage;
        let old = stage.join("ab").join("ab".repeat(32));
        let new = stage.join("cd").join("cd".repeat(32));
        let tmp = stage.join("tmp").join("put-1-2-3");
        let other = stage.join("keep-me");
        for path in [&old, &new, &tmp, &other] {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"x").unwrap();
        }
        let long_ago = SystemTime::now() - TRIM_AGE - Duration::from_secs(60);
        for path in [&old, &tmp, &other] {
            fs::File::options().write(true).open(path).unwrap().set_modified(long_ago).unwrap();
        }
        f.helper.trim();
        assert!(!old.exists() && !tmp.exists());
        assert!(new.exists() && other.exists());
        // Not again within the day.
        fs::write(&old, b"x").unwrap();
        fs::File::options().write(true).open(&old).unwrap().set_modified(long_ago).unwrap();
        f.helper.trim();
        assert!(old.exists());
    }

    #[test]
    fn manifests_of_other_kinds_are_not_go_outputs() {
        let output = Output { rel: OUTPUT_NAME.into(), sha: "a".repeat(64), size: 1, exec: false };
        let good = Manifest { crate_name: CRATE.into(), outputs: vec![output.clone()], env: vec![(OUTPUT_ID_KEY.into(), Some("0f".repeat(32)))], ..Manifest::default() };
        assert_eq!(go_output(&good).map(|(id, _)| id), Some([0x0f; 32]));
        let rust = Manifest { crate_name: "serde".into(), ..good.clone() };
        let short = Manifest { env: vec![(OUTPUT_ID_KEY.into(), Some("0f".into()))], ..good.clone() };
        let two = Manifest { outputs: vec![output.clone(), output], ..good.clone() };
        let bad_hex = Manifest { env: vec![(OUTPUT_ID_KEY.into(), Some("zz".repeat(32)))], ..good };
        for manifest in [rust, short, two, bad_hex] {
            assert!(go_output(&manifest).is_none(), "{manifest:?}");
        }
        assert_ne!(store_key("local", &action(1)), store_key("ci", &action(1)));
        assert_ne!(store_key("local", &action(1)), store_key("local", &action(2)));
    }

    #[test]
    fn go_settings_never_reach_rust_compilations() {
        // Every setting this file names is one of them.
        for line in include_str!("forge_go.rs").lines() {
            if let Some((_, name)) = line.split_once(": &str = \"FORGE_GO") {
                let name = format!("FORGE_GO{}", name.trim_end_matches("\";"));
                assert!(SETTINGS.contains(&name.as_str()), "{name} is not in SETTINGS");
            }
        }
        // The plugin's list of the settings that keep its object cache.
        let lto = bundled_str!("crates/rustc_codegen_forge/src/lto.rs");
        let known = lto.split_once("fn is_known_forge_env").and_then(|(_, rest)| rest.split_once("];")).expect("is_known_forge_env").0;
        for name in SETTINGS {
            assert!(name.starts_with("FORGE_GO"));
            assert!(!crate::wrapper::tracks_env(name) && !crate::wrapper::keys_env(name), "{name} is in the keys of Rust units");
            assert!(known.contains(&format!("\"{name}\"")), "{name} turns the plugin's object cache off");
        }
    }
}

#[test]
fn only_native_run_targets_without_a_runner_can_use_exec() {
    assert_eq!(subcommand(&["-C".into(), "m".into(), "run".into()]), 2);
    assert_eq!(subcommand(&["--C=m".into(), "run".into()]), 1);
    assert_eq!(subcommand(&["tool".into(), "run".into()]), 0);
    for flag in ["-exec=launcher", "--exec", "-n", "-x", "-toolexec=other"] {
        let flags = DriverFlags::parse(&["run".into(), flag.into(), ".".into()]).unwrap();
        assert!(run_prefix(Some("/forge"), &flags, &GoEnvFile::default()).is_none());
    }
}
