//! Blood plans and runs the build. Its BLOOD_CC jobs name the real
//! application IR and the exact objects going into its native link.
//! A database that no other compiler writes to lets Blood skip the jobs whose
//! results Forge can still vouch for (see `forge_blood/reuse.rs`). The Forge
//! store works one step later, on the actual IR bytes.

#[cfg(unix)]
use crate::ir_front_end::Args;
use crate::ir_front_end::{Mode, Say, env_var, mode_from_env, parse_args, program, run};
use std::process::Command;

mod pgo;
use pgo::Pgo;

#[cfg(unix)]
mod cc;
#[cfg(unix)]
mod checks;
#[cfg(unix)]
mod reuse;
#[cfg(unix)]
pub(crate) mod space;
#[cfg(unix)]
pub(crate) use cc::stand_in;

const MODE_ENV: &str = "FORGE_BLOOD";
const BIN_ENV: &str = "FORGE_BLOOD_BIN";
const UNDER: &str = "__FORGE_BLOOD_UNDER";
/// The system directories are mostly among the first ones of a `PATH`. WSL
/// appends dozens of slow ones.
#[cfg(unix)]
const NEAR: usize = 8;

const HELP: &str = "usage: forge blood [--forge-mode=off|cache|forge] [--forge-explain]
                   [--forge-frontend=BLOOD] [--forge-no-embed-ir] <blood arguments>

  forge blood build --release -o app
  forge blood run --release hello.blood -- arg
  forge blood check

Blood handles packages, type checking, the standard library, runtime and link.
  --forge-mode=forge       require Forge application objects (also FORGE_BLOOD=forge)
  --forge-mode=cache       store application objects compiled by Clang
  --forge-mode=off         run Blood unchanged
  --forge-frontend=PATH    use this blood (default FORGE_BLOOD_BIN or blood on PATH)
  --forge-explain          report object hashes, compiler, store hits and link
  --forge-no-embed-ir      omit the IR payload from optimized Forge objects
  --forge-help             this text. Use --help for Blood's own help.

Build and run host executables (and --emit staticlib archives) on macOS or
Linux with Blood 0.0.28, 0.0.26, 0.0.25 or 0.0.19. Forge keeps a private
database per directory and toolchain unless --slot, --read-only-store or
--frozen selects a frontend store. By default Blood handles other commands,
cross targets, instrumentation, native PGO, comptime, LTO, explicit databases
and other non-executable outputs. Select forge explicitly for Forge .fprof
profiles and strict compilation.";

/// Output kind supported by `forge blood`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmitKind {
    Exe,
    StaticLib,
}

/// Who selects the database for a package build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Database {
    Private,
    Frontend,
    ReadOnly,
}

/// What can run without any application object, and the two kinds of
/// executable. Consume option operands before looking for a verb or a file.
/// In particular the program's own `--help` or `--db` must stay opaque.
#[derive(Debug, PartialEq, Eq)]
enum Plan {
    Driver,
    Build {
        run: bool,
        script: bool,
        emit: EmitKind,
        output: Option<String>,
        database: Database,
        /// Blood reports in JSON. It refuses that for `run`, whose program has
        /// stdout.
        json: bool,
        pgo: Pgo,
        pgo_values: Vec<usize>,
    },
}

fn plan(args: &[String], automatic: bool) -> Result<Plan, String> {
    let mut verb = None;
    let mut script = false;
    let mut emit = EmitKind::Exe;
    let mut output = None;
    let mut saw_lib_option = false;
    let mut unsupported = None;
    let mut database = Database::Private;
    let mut json = false;
    let mut pgo = None;
    let mut pgo_values = Vec::new();
    let mut dev = false;
    let mut release = false;
    let count = args.len();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let (key, inline) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(k, v)| (k, Some(v)));
        let mut value = || {
            inline
                .or_else(|| args.next().map(String::as_str))
                .ok_or_else(|| format!("{key} needs a value"))
        };
        match key {
            "--" => break,
            "-h" | "--help" | "--help-all" | "-V" | "--version" => return Ok(Plan::Driver),
            // The last one counts.
            "--self-profile" | "--self-profile-json" | "--self-profile-trace" if automatic => {
                return Ok(Plan::Driver);
            }
            "--format" => json = value()? == "json",
            "--json" => json = true,
            "-o" => output = Some(value()?.to_owned()),
            "--color" | "--self-profile-trace" | "--std-store" | "--opt" => {
                value()?;
            }
            "--rt-prefix" | "--emit-header" => {
                value()?;
                saw_lib_option = true;
            }
            "--staticlib" => emit = EmitKind::StaticLib,
            "--pgo" => {
                let mode = Pgo::parse(value()?)?;
                if pgo.as_ref().is_some_and(|prev| prev != &mode) {
                    return Err("conflicting --pgo options".into());
                }
                pgo = Some(mode);
                pgo_values.push(count - args.len() - 1);
            }
            "--emit" => match value()? {
                "exe" => emit = EmitKind::Exe,
                "staticlib" => emit = EmitKind::StaticLib,
                _ => unsupported = Some(arg),
            },
            "--lto" => {
                if value()? != "off" {
                    unsupported = Some(arg);
                }
            }
            "--db" | "--store-branch" | "--target" => {
                value()?;
                unsupported = Some(arg);
            }
            "--slot" | "--frozen" => {
                if key == "--slot" {
                    value()?;
                }
                if database == Database::Private {
                    database = Database::Frontend;
                }
            }
            "--read-only-store" => database = Database::ReadOnly,
            "--dev" => dev = true,
            "--release" => release = true,
            "--strip-blame"
            | "--no-color"
            | "--all-errors"
            | "--offline"
            | "--self-profile"
            | "--self-profile-json" => {}
            _ if key.starts_with('-') => unsupported = Some(arg),
            _ if verb.is_none() => match key {
                "build" | "run" => verb = Some(key),
                "check" | "new" | "guide" | "map" | "show" | "pkg" | "toolchain" | "lint"
                | "cache" | "help" | "version" | "fmt" | "lsp" => return Ok(Plan::Driver),
                _ => return Err(format!("unsupported Blood command {arg}")),
            },
            _ => script |= verb == Some("run") && arg.ends_with(".blood"),
        }
    }
    if let Some(flag) = unsupported {
        return Err(format!("unsupported Blood option {flag}"));
    }
    let Some(verb) = verb else {
        return Ok(Plan::Driver);
    };
    if verb == "run" && (emit != EmitKind::Exe || saw_lib_option) {
        return Err("--emit staticlib, --rt-prefix and --emit-header are build-only options in Blood".into());
    }
    if saw_lib_option && emit != EmitKind::StaticLib {
        return Err("--rt-prefix and --emit-header require --emit staticlib".into());
    }
    if emit == EmitKind::StaticLib && output.is_none() {
        return Err("--emit staticlib requires -o OUT".into());
    }
    if verb == "run" && pgo.is_some() {
        return Err("--pgo is a build-only option in Blood".into());
    }
    let pgo = match pgo {
        Some(mode) => mode,
        None => Pgo::environment()?,
    };
    if emit == EmitKind::StaticLib && pgo != Pgo::Off {
        return Err("--pgo is unsupported with --emit staticlib".into());
    }
    if pgo != Pgo::Off && (dev || (verb == "run" && !release)) {
        return Err("--pgo, BLOOD_PGO_USE and BLOOD_PGO_GENERATE require release mode".into());
    }
    for key in ["BLOOD_COMPTIME_NATIVE", "BLOOD_COMPTIME_DIFF"] {
        if std::env::var_os(key).is_some_and(|v| v == "1") {
            return Err(format!("unsupported native comptime setting {key}"));
        }
    }
    Ok(Plan::Build {
        run: verb == "run",
        script,
        emit,
        output,
        database,
        json,
        pgo,
        pgo_values,
    })
}

pub(crate) fn cmd(args: &[String]) -> i32 {
    if args.first().is_some_and(|s| s == "--forge-help") {
        println!("{HELP}");
        return 0;
    }
    let opts = match parse_args(args) {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("forge blood: {e}\n{HELP}");
            return 2;
        }
    };
    let (default, note) =
        mode_from_env(MODE_ENV, Mode::Forge, std::env::var_os(MODE_ENV).as_deref());
    if let Some(note) = note {
        eprintln!("forge blood: {note}");
    }
    let mode = opts.mode.unwrap_or(default);
    // Only an explicit mode opts in to strict refusals and Forge profiles.
    let automatic = opts.mode.is_none() && env_var(MODE_ENV).is_none();
    let say = Say {
        command: "blood",
        on: opts.explain,
    };
    let frontend = opts.frontend.clone().or_else(|| env_var(BIN_ENV));
    let blood = program("blood", frontend.as_deref());
    if std::env::var_os(UNDER).is_some()
        || blood
            .canonicalize()
            .is_ok_and(|p| Some(p) == std::env::current_exe().ok())
    {
        eprintln!("forge blood: recursive driver, set {BIN_ENV} to the Blood compiler");
        return 126;
    }
    let mut command = Command::new(&blood);
    let native_options = [
        "BLOOD_NATIVE_TARGET",
        "BLOOD_COMPTIME_NATIVE",
        "BLOOD_COMPTIME_DIFF",
    ]
    .iter()
    .any(|key| env_var(key).is_some())
        || [
            ("BLOOD_LTO", "off"),
            ("BLOOD_OBJ_CACHE", "0"),
            ("BLOOD_DIRECT_LD", "0"),
            ("BLOOD_DAEMON", "0"),
            ("BLOOD_DEV_CC", "clang"),
            ("BLOOD_RELEASE_CC", "clang"),
            ("BLOOD_DEV_BACKEND", "llvm"),
        ]
        .iter()
        .any(|(key, selected)| env_var(key).is_some_and(|s| &s != selected));
    let plan = if mode == Mode::Off || (automatic && (native_options || !cfg!(unix))) {
        Ok(Plan::Driver)
    } else {
        plan(&opts.rest, automatic)
    };
    match plan {
        Ok(Plan::Build { ref pgo, .. })
            if (automatic || mode == Mode::Cache) && *pgo != Pgo::Off =>
        {
            say.line(format_args!("native PGO, Blood runs alone"));
            command.args(&opts.rest);
            run(command)
        }
        Ok(Plan::Driver) => {
            say.line(format_args!("Blood runs alone ({})", mode.name()));
            command.args(&opts.rest);
            run(command)
        }
        Err(e) if automatic || mode == Mode::Cache => {
            say.line(format_args!("{e}, Blood runs alone"));
            command.args(&opts.rest);
            run(command)
        }
        Err(e) => {
            eprintln!("forge blood: {e}. Use --forge-mode=off to run Blood alone");
            2
        }
        #[cfg(unix)]
        Ok(plan) => match build(command, plan, &opts, mode, automatic, say) {
            Ok(code) => code,
            Err(e) => {
                eprintln!("forge blood: {e}");
                1
            }
        },
        #[cfg(not(unix))]
        Ok(_) => {
            eprintln!("forge blood: use --forge-mode=off on this platform");
            2
        }
    }
}

#[cfg(unix)]
fn build(
    command: Command,
    plan: Plan,
    opts: &Args,
    mode: Mode,
    automatic: bool,
    say: Say,
) -> std::io::Result<i32> {
    use std::os::unix::process::ExitStatusExt as _;
    let _signals = crate::ir_front_end::Signals::catch();
    let Plan::Build {
        run,
        script,
        emit,
        output,
        database,
        json,
        pgo,
        pgo_values,
    } = plan
    else {
        unreachable!()
    };
    let blood = std::path::Path::new(command.get_program());
    let job = Job {
        blood,
        clang: cc::native_clang()?,
        run,
        script,
        emit,
        output,
        database,
        json,
        pgo,
        pgo_values,
        opts,
        mode,
        automatic,
        say,
    };
    let staticlib = job.emit == EmitKind::StaticLib;
    let output_lock = (!staticlib)
        .then(|| reuse::unchanged::output_lock(&job))
        .flatten();
    // Blood resolves explicit slots and validates accepted heads itself.
    // A native profile is invisible to Blood, so retain no state for it.
    let mut state = (database == Database::Private && job.pgo == Pgo::Off)
        .then(|| reuse::State::open(&job))
        .flatten();
    let mut inputs = (!staticlib)
        .then(|| {
            state
                .as_ref()
                .and_then(|_| reuse::unchanged::Inputs::read(&job))
                .filter(|i| !i.workspace() || output_lock.is_some())
        })
        .flatten();
    let mut linker = inputs.as_mut().and_then(|i| i.linker.take());
    let doubtful = state
        .as_ref()
        .is_some_and(|s| s.is_doubtful(inputs.as_ref()));
    use std::io::IsTerminal as _;
    let interactive = std::io::stdout().is_terminal() || std::io::stderr().is_terminal();
    let verified = match (&inputs, &state) {
        (Some(inputs), Some(s)) if !doubtful => inputs.hit(s, &job),
        _ => None,
    };
    // A terminal needs Blood's live report. Still let Blood check its own
    // receipt when all inputs of the retained build have been verified.
    if interactive {
        inputs = None;
    } else if let (Some(inputs), Some((objects, link))) = (&inputs, &verified) {
        say.line(format_args!("unchanged package inputs verified"));
        inputs.report();
        for line in cc::retained(objects, *link).lines() {
            say.line(format_args!("{line}"));
        }
        if let Some(state) = state {
            state.leave();
        }
        return Ok(crate::ir_front_end::caught_signal().map_or(0, crate::ir_front_end::exit_code));
    } else if let (Some(inputs), Some(s)) = (&inputs, &state)
        && s.is_fresh()
        && let Some(objects) = inputs.restore_objects(s, &job)
    {
        inputs.report();
        for (name, digest, by) in &objects {
            say.line(format_args!("{by} store hit {name} object={digest}"));
        }
        say.line(format_args!(
            "verified {} application object(s), relinked from verified objects",
            objects.len()
        ));
        if let Some(state) = state {
            state.leave();
        }
        return Ok(crate::ir_front_end::caught_signal().map_or(0, crate::ir_front_end::exit_code));
    }
    let mut keep_receipt = matches!(verified, Some((_, cc::Link::Native)));
    let mut everything = false;
    // How Blood ended with the database that is aside now.
    let mut suspect: Option<End> = None;
    let (result, report) = loop {
        let fresh = state.as_ref().is_none_or(reuse::State::is_fresh);
        let mut report = None;
        let result = attempt(
            &job,
            state.as_ref(),
            inputs.as_mut(),
            keep_receipt,
            linker.take(),
            &mut report,
        );
        let why = match &result {
            Ok(Err(why)) if !fresh => why.as_str(),
            // The program did not start, so another attempt repeats nothing.
            // A script does not use this database.
            Ok(Ok(end)) if !(fresh || script) && end.failed_to_build() => {
                everything = state.as_ref().is_some_and(reuse::State::is_damaged);
                if !everything && !doubtful {
                    break (result, report);
                }
                suspect = (!everything).then_some(*end);
                "Blood failed, and its database is not as the last build left it"
            }
            _ => break (result, report),
        };
        let dropped = state.as_mut().map(|state| match suspect {
            Some(_) => state.set_aside(),
            None => state.forget(everything),
        });
        // Stdout is for the report of the last attempt.
        if let Some(Err(e)) = dropped {
            tell(report, std::io::stdout());
            return Err(e);
        }
        tell(report, std::io::stderr());
        eprintln!("forge blood: {why}. Building again without retained results");
        // The retry must recompute every dependency with the new state.
        inputs = None;
        keep_receipt = false;
        everything = true;
    };
    if let Some(state) = &state
        && !script
    {
        let end = result.as_ref().ok().and_then(|end| end.as_ref().ok());
        if suspect.is_some_and(|first| !end.is_some_and(|end| end.got_past(first))) {
            // It fails without that database too. This does not show that the
            // database is whole, so the doubt stays.
            state.bring_back();
        } else if (state.is_fresh() || !doubtful) && end.is_some_and(End::left_the_database) {
            state.vouch(inputs.as_ref());
        }
    }
    tell(report, std::io::stdout());
    let end = result?.unwrap_or_else(|why| {
        eprintln!("forge blood: {why}");
        let status = std::process::ExitStatus::from_raw(1 << 8);
        End {
            status,
            started: false,
        }
    });
    // An interrupted build leaves at once, but Ctrl-C is how many programs of
    // `blood run` end.
    let interrupted = end.status.code().is_none() && !end.started;
    if interrupted {
        // A signal for Forge or Blood alone does not end Blood's compiler
        // jobs. They keep the lock, which dropping the state would end.
        std::mem::forget(state);
    } else if let Some(state) = state {
        state.leave();
    }
    // One that came just now has to stop what follows the build as well.
    let status = crate::ir_front_end::caught_signal().unwrap_or(end.status);
    // This may raise the signal again.
    Ok(crate::ir_front_end::exit_code(status))
}

/// Passes on what Blood said on stdout, if that had to wait.
#[cfg(unix)]
fn tell(report: Option<std::fs::File>, mut to: impl std::io::Write) {
    use std::io::Seek as _;
    // Blood does not mind either if this fails.
    if let Some(mut report) = report
        && report.rewind().is_ok()
    {
        let _ = std::io::copy(&mut report, &mut to).and_then(|_| to.flush());
    }
}

/// How Blood ended.
#[cfg(unix)]
#[derive(Clone, Copy)]
struct End {
    status: std::process::ExitStatus,
    /// The status is from the program that `blood run` started.
    started: bool,
}

#[cfg(unix)]
impl End {
    /// Not if a signal stopped it.
    fn failed_to_build(&self) -> bool {
        !self.started && !self.status.success() && !crate::ir_front_end::stopped(self.status)
    }

    /// Whether Blood left its database in order. It is done with it before it
    /// starts a program. It ends with 1 if it refuses the sources or a link
    /// fails, but with 2 if it cannot read or write what it needs. A signal can
    /// stop it at any time: what it adds only counts once it has replaced
    /// `HEAD`, which it does last.
    fn left_the_database(&self) -> bool {
        self.started
            || crate::ir_front_end::stopped(self.status)
            || matches!(self.status.code(), Some(0 | 1))
    }

    /// Whether Blood did better than in `first`, which only had another
    /// database: it built, or it refused what it could not even read then. That
    /// database can also be behind an exit code of 1, but so can the sources.
    fn got_past(&self, first: End) -> bool {
        self.started
            || self.status.success()
            || (first.status.code(), self.status.code()) == (Some(2), Some(1))
    }
}

#[cfg(unix)]
struct Job<'a> {
    blood: &'a std::path::Path,
    clang: std::path::PathBuf,
    run: bool,
    script: bool,
    emit: EmitKind,
    output: Option<String>,
    database: Database,
    json: bool,
    pgo: Pgo,
    /// The arguments that hold its settings.
    pgo_values: Vec<usize>,
    opts: &'a Args,
    mode: Mode,
    automatic: bool,
    say: Say,
}

/// Runs Blood once. The inner error is about a result that nothing vouches
/// for: another attempt can do without what an earlier build left.
///
/// Blood ends with one JSON document on stdout if it is asked for any, and so
/// does each attempt. If there can be another, this one's goes to `report`.
#[cfg(unix)]
fn attempt(
    job: &Job,
    state: Option<&reuse::State>,
    mut inputs: Option<&mut reuse::unchanged::Inputs>,
    keep_receipt: bool,
    linker: Option<std::path::PathBuf>,
    report: &mut Option<std::fs::File>,
) -> std::io::Result<Result<End, String>> {
    use crate::ir_front_end::{not_run, spawn_and_wait};
    use crate::private_tmp::PrivateDir;
    use std::fs;
    use std::os::unix::process::ExitStatusExt as _;
    use std::process::ExitStatus;

    let scratch = PrivateDir::new("blood")?;
    let dir = scratch.path().canonicalize()?;
    let _alive = cc::alive(&dir);
    let mut command = Command::new(job.blood);
    if inputs.is_some() {
        command.stderr(fs::File::create(dir.join("diagnostics"))?);
    }
    if inputs.is_some() || (job.json && state.is_some_and(|state| !state.is_fresh())) {
        let mut options = fs::File::options();
        let file = options
            .read(true)
            .write(true)
            .create_new(true)
            .open(dir.join("report"))?;
        command.stdout(file.try_clone()?);
        *report = Some(file);
    }
    if let Some(state) = state {
        if let Some(inputs) = inputs.as_mut() {
            inputs.enable_workspace(&dir)?;
        }
        state.prepare(&mut command, job.script, keep_receipt, inputs.as_deref())?;
    } else if job.run && job.database == Database::Frontend {
        // --frozen in 0.0.25 governs dependency resolution. Unlike
        // --read-only-store, it may still publish a workspace launcher.
        // Keep it private. 0.0.19 ignores this cache-root setting.
        command.env("BLOOD_CACHE_DIR", dir.join("cache"));
    } else if job.script && job.database == Database::Private {
        // Script hits bypass CC even with a fresh database.
        command.arg("--frozen");
    } else if !job.script && job.database == Database::Private {
        command.arg("--db").arg(dir.join("db"));
    }
    let mut args = job.opts.rest.clone();
    if job.pgo != Pgo::Off {
        // Only rewrite the operands recognized by the driver parser. Blood owns
        // support code. Mixing its LLVM profiles with native counters is invalid.
        for &index in &job.pgo_values {
            args[index] = if args[index].starts_with("--pgo=") {
                "--pgo=off"
            } else {
                "off"
            }
            .into();
        }
        command
            .env("BLOOD_PGO_USE", "off")
            .env("BLOOD_PGO_GENERATE", "off");
    }
    let pgo = job.pgo.clone().prepare(&dir)?;
    command
        .env(UNDER, &dir)
        .env("TMPDIR", &dir)
        .args(args)
        .env("BLOOD_RELEASE_CC", "clang")
        .env("BLOOD_DEV_CC", "clang")
        .env("BLOOD_DEV_BACKEND", "llvm")
        .env("BLOOD_DIRECT_LD", "0")
        .env("BLOOD_LTO", "off")
        // A daemon runs its compiler jobs in its own environment.
        .env("BLOOD_DAEMON", "0");
    // 0.0.25 also disables the script cache when object reuse is off.
    // An ordinary script has its own cache under State::prepare.
    if !job.script || state.is_none() || std::env::var_os("BLOOD_OBJ_CACHE").is_some() {
        command.env("BLOOD_OBJ_CACHE", "0");
    }
    let runner = cc::install(job, &dir, state, &mut command, pgo, linker)?;
    // Hub moves the previous archive into its object directory. A native-only
    // edit can then produce a new archive without recompiling any Blood shard.
    let previous_archive = if job.emit == EmitKind::StaticLib {
        job.output.as_ref().and_then(|path| fs::symlink_metadata(path).ok())
    } else {
        None
    };
    let result = spawn_and_wait(&mut command);
    // Blood only exits once its compiler jobs are over. A signal that ends it
    // does not end them.
    let exited = result.as_ref().is_ok_and(|end| end.code().is_some());
    if let Some(state) = state
        && !exited
    {
        state.leave_lock();
    }
    if inputs.is_some() {
        tell(
            fs::File::open(dir.join("diagnostics")).ok(),
            std::io::stderr(),
        );
    }
    let mut receipt = fs::read_to_string(dir.join("linked")).ok();
    let started = dir.join("started").exists();
    let error = fs::read_to_string(dir.join("failure"));
    let stale = fs::read_to_string(dir.join("stale"));
    // Staticlib archiving runs ar/libtool/ld -r directly without BLOOD_CC.
    // Verify the produced archive and record its receipt before settling state.
    let staticlib_err = if job.emit == EmitKind::StaticLib
        && receipt.is_none()
        && error.is_err()
        && stale.is_err()
        && result.as_ref().is_ok_and(|status| status.success())
    {
        let out_path = std::path::Path::new(job.output.as_deref().unwrap());
        match cc::verify_staticlib(&dir, state, out_path, previous_archive, job.mode)? {
            Ok(verified) => {
                receipt = Some(verified);
                None
            }
            Err(why) => Some(why),
        }
    } else {
        None
    };
    // A script does not use the database. What a killed build of the package
    // left there is not from this one.
    let settled = match state {
        Some(state) if !job.script => state.settle(&dir),
        _ => Ok(()),
    };
    if let Err(e) = settled {
        // Once the program has run, its status is the result, as with Blood
        // alone. The next run does without what is missing now.
        if !started || result.is_err() || stale.is_ok() || error.is_ok() {
            // Nor does this hide why the build failed.
            if let Err(e) = &result {
                not_run(&command, e);
            }
            for why in stale.iter().chain(&error) {
                eprintln!("forge blood: {why}");
            }
            return Err(e);
        }
        eprintln!("forge blood: warning: cannot keep this build for the next run: {e}");
    }
    // A cold import can add hard links to the std store, changing the
    // recorded file identities. A subsequent verified hit can settle them.
    if let (Some(inputs), Some(state)) = (inputs, state)
        && (receipt.is_some() || state.retained().is_some())
        && error.is_err()
        && stale.is_err()
        && result.as_ref().is_ok_and(|status| status.success())
    {
        inputs.save(state, job, &dir);
    }
    drop(runner);
    drop(scratch);
    let end = |status| Ok(Ok(End { status, started }));
    let status = match result {
        Ok(status) => status,
        Err(e) => return end(ExitStatus::from_raw(not_run(&command, &e) << 8)),
    };
    if let Ok(why) = stale {
        return Ok(Err(why));
    }
    if let Ok(error) = error {
        eprintln!("forge blood: {error}");
        return end(if status.success() {
            ExitStatus::from_raw(1 << 8)
        } else {
            status
        });
    }
    if let Some(why) = staticlib_err {
        return Ok(Err(why));
    }
    if receipt.is_none() && status.success() {
        // Blood found its product up to date.
        let objects = state.and_then(reuse::State::retained);
        let Some(objects) = objects else {
            return Ok(Err(format!(
                "no verified application objects reached Blood's link (mode {})",
                job.mode.name()
            )));
        };
        receipt = Some(cc::retained(&objects, cc::Link::Native));
    }
    for line in receipt.iter().flat_map(|receipt| receipt.lines()) {
        job.say.line(format_args!("{line}"));
    }
    end(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_do_not_affect_rust() {
        for key in [MODE_ENV, BIN_ENV] {
            assert!(!crate::wrapper::tracks_env(key));
        }
    }

    #[test]
    fn only_driver_arguments_affect_the_plan() {
        let parse = |s: &str| {
            plan(
                &s.split_whitespace().map(str::to_owned).collect::<Vec<_>>(),
                false,
            )
        };
        assert_eq!(
            parse("--color auto run a.blood -- --db x --help"),
            Ok(Plan::Build {
                run: true,
                script: true,
                emit: EmitKind::Exe,
                output: None,
                database: Database::Private,
                json: false,
                pgo: Pgo::Off,
                pgo_values: vec![],
            })
        );
        assert_eq!(
            parse("run -- x.blood"),
            Ok(Plan::Build {
                run: true,
                script: false,
                emit: EmitKind::Exe,
                output: None,
                database: Database::Private,
                json: false,
                pgo: Pgo::Off,
                pgo_values: vec![],
            })
        );
        assert_eq!(
            parse("build -o --help --emit=exe --opt 2"),
            Ok(Plan::Build {
                run: false,
                script: false,
                emit: EmitKind::Exe,
                output: Some("--help".into()),
                database: Database::Private,
                json: false,
                pgo: Pgo::Off,
                pgo_values: vec![],
            })
        );
        assert_eq!(
            parse("build liba --release --emit staticlib --rt-prefix liba_rt --emit-header liba.h -o liba.a"),
            Ok(Plan::Build {
                run: false,
                script: false,
                emit: EmitKind::StaticLib,
                output: Some("liba.a".into()),
                database: Database::Private,
                json: false,
                pgo: Pgo::Off,
                pgo_values: vec![],
            })
        );
        assert_eq!(
            parse("build liba --staticlib -o=liba.a"),
            Ok(Plan::Build {
                run: false,
                script: false,
                emit: EmitKind::StaticLib,
                output: Some("liba.a".into()),
                database: Database::Private,
                json: false,
                pgo: Pgo::Off,
                pgo_values: vec![],
            })
        );
        let json = |s| match parse(s) {
            Ok(Plan::Build { json, .. }) => json,
            plan => panic!("{s}: {plan:?}"),
        };
        for s in [
            "--json build",
            "build --json -o a",
            "--format json build",
            "--format=tty build --format=json",
            "run --json a.blood",
        ] {
            assert!(json(s), "{s}");
        }
        for s in [
            "build -o --json",
            "--json build --format compact",
            "run a.blood -- --json",
        ] {
            assert!(!json(s), "{s}");
        }
        assert_eq!(parse("build --help"), Ok(Plan::Driver));
        assert_eq!(parse("--db x check"), Ok(Plan::Driver));
        assert_eq!(parse("--slot run check"), Ok(Plan::Driver));
        for (command, expected) in [
            ("run -- --slot tag", Database::Private),
            ("--slot test build", Database::Frontend),
            ("run --slot=main", Database::Frontend),
            ("--read-only-store build --slot tag", Database::ReadOnly),
            ("build --slot tag --read-only-store", Database::ReadOnly),
            ("--read-only-store run --frozen", Database::ReadOnly),
        ] {
            let Ok(Plan::Build { database, .. }) = parse(command) else {
                panic!("{command}");
            };
            assert_eq!(database, expected, "{command}");
        }
        assert_eq!(parse("build --release --offline -o a"), parse("build --release -o a"));
        assert_eq!(parse("run --offline a.blood"), parse("run a.blood"));
        // Blood keeps its own commands, and the program its arguments.
        assert_eq!(parse("check --offline"), Ok(Plan::Driver));
        assert_eq!(parse("pkg lock --offline"), Ok(Plan::Driver));
        assert_eq!(parse("run -- --offline"), parse("run"));
        assert!(parse("build --slot").is_err());
        for s in [
            "build --emit ir",
            "build --emit cdylib -o lib.so",
            "build --emit staticlib",
            "build --emit staticlib -o lib.a --pgo generate",
            "build --rt-prefix foo -o app",
            "build --emit-header foo.h -o app",
            "run --emit staticlib -o lib.a",
            "run --rt-prefix foo",
            "build --lto=thin",
            "build --target a",
            "build --asan",
            "build --offline --asan",
            "--db=x build",
            "test",
        ] {
            assert!(parse(s).is_err(), "{s}");
        }
    }
}
