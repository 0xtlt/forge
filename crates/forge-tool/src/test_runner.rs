//! `forge test --fast`: every test in its own process, many at a time.
//!
//! ```text
//! forge test --fast [runner options] [cargo test options] [TESTNAME] [-- harness options]
//! ```
//!
//! 1. `forge test --no-run --message-format=json-render-diagnostics` builds
//!    the test binaries (with the Forge backend and the store, like any
//!    `forge test`) and names them on its standard output.
//! 2. `<binary> --list --format terse` lists the tests of each binary, and
//!    the same with `--ignored` tells which ones are ignored.
//! 3. Each test runs alone, as `<binary> --exact <name> --nocapture`, in its
//!    own process group: a test that crashes, hangs or leaks a child takes
//!    nothing else with it. A pool of `-j` workers runs them.
//!
//! Plain `forge test` is cargo's own runner, untouched. Doctests have no
//! binary to list, and are not run here.

use std::collections::HashSet;
use std::ffi::OsString;
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::child;

/// The exit code when tests fail (cargo-nextest's): 101 is a build failure.
pub const FAILED_CODE: i32 = 100;

/// How long a test gets to end after the SIGTERM of a timeout.
const TIMEOUT_GRACE: Duration = Duration::from_millis(500);
/// How long the output of a test that ended may stay open (a child of the
/// test still writes) before that child is killed.
const LEAK_GRACE: Duration = Duration::from_millis(200);

/// The name of a binary run as one test.
const WHOLE: &str = "(the whole binary)";

const HELP: &str = "\
forge test --fast: every test in its own process, many at a time

usage: forge test --fast [runner options] [cargo test options] [TESTNAME] [-- harness options]
  -j, --test-threads <N>   tests running at once (default: the number of cores)
      --retries <N>        run a failing test up to N more times; one that then passes is FLAKY
      --timeout <SECS>     stop a test that runs longer, and count it as failed
      --slow <SECS>        report a test still running after SECS (default 60)
      --fail-fast          start no more tests after the first failure (the default)
      --no-fail-fast       run every test
      --junit <PATH>       write a JUnit XML report
      --filter <SUBSTR>    only tests whose name contains SUBSTR (like TESTNAME; may repeat)
      --ignored            only the ignored tests
      --include-ignored    the ignored tests too
      --list               list the tests, do not run them
      --no-capture         run the tests one at a time, with their output as it comes
      --build-jobs <N>     cargo's -j
  cargo's options (-p, --workspace, --lib, --test, --release, --features, ...) and forge's
  (--llvm, --no-store, --power) choose what is built; `-- --skip X --exact` work as usual.

exit code: 0 when every test passed, 100 when one failed, cargo's when the build failed.
doctests are not run: use `forge test --doc`.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ignored {
    /// Ignored tests are not run.
    Skip,
    /// `--ignored`: nothing else is run.
    Only,
    /// `--include-ignored`.
    Include,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub jobs: Option<usize>,
    pub retries: u32,
    pub timeout: Option<Duration>,
    pub slow: Duration,
    pub fail_fast: bool,
    pub junit: Option<PathBuf>,
    /// A test runs when it matches one of these (or there are none)...
    pub filters: Vec<String>,
    /// ... and none of these.
    pub skips: Vec<String>,
    /// Filters are whole names.
    pub exact: bool,
    pub ignored: Ignored,
    pub list: bool,
    pub no_capture: bool,
    /// `forge <these>` compiles the tests.
    pub cargo: Vec<String>,
    /// What every test binary gets after `--exact <name> --nocapture`.
    pub harness: Vec<String>,
    pub toolchain: Option<String>,
    pub no_run: bool,
    pub doc: bool,
    pub help: bool,
}

/// The options of cargo (and forge) whose value is the next argument.
const CARGO_VALUES: &[&str] = &[
    "-p", "--package", "--exclude", "--bin", "--example", "--test", "--bench", "-F", "--features", "--profile", "--target", "--target-dir", "--manifest-path", "--color", "--config",
    "-Z", "-C", "--lockfile-path", "--jobs", "--power", "--explain",
];

/// The options of the test harness whose value is the next argument.
const HARNESS_VALUES: &[&str] = &["--color", "--format", "--logfile", "-Z", "--shuffle-seed"];

fn seconds(flag: &str, text: &str) -> Result<Duration, String> {
    text.parse::<f64>().ok().filter(|s| s.is_finite() && *s >= 0.0).map(Duration::from_secs_f64).ok_or_else(|| format!("{flag}: `{text}` is not a number of seconds"))
}

fn number<T: std::str::FromStr>(flag: &str, text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{flag}: `{text}` is not a number"))
}

/// Splits `forge <args>` (a `test --fast` command line) into what the
/// runner, cargo and the test binaries get.
pub fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        jobs: None,
        retries: 0,
        timeout: None,
        slow: Duration::from_secs(60),
        fail_fast: true,
        junit: None,
        filters: Vec::new(),
        skips: Vec::new(),
        exact: false,
        ignored: Ignored::Skip,
        list: false,
        no_capture: false,
        cargo: Vec::new(),
        harness: Vec::new(),
        toolchain: None,
        no_run: false,
        doc: false,
        help: false,
    };
    let mut subcommand = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--" {
            break;
        }
        let (flag, attached) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
            _ => (arg, None),
        };
        let first = i == 1;
        let mut value = || match attached {
            Some(value) => Ok(value.to_string()),
            None => {
                i += 1;
                args.get(i - 1).cloned().ok_or_else(|| format!("{flag} needs a value"))
            }
        };
        match flag {
            "--fast" => {}
            "-j" | "--test-threads" => o.jobs = Some(number(flag, &value()?)?),
            "--build-jobs" => o.cargo.extend(["--jobs".to_string(), value()?]),
            "--retries" => o.retries = number(flag, &value()?)?,
            "--timeout" => o.timeout = Some(seconds(flag, &value()?)?),
            "--slow" => o.slow = seconds(flag, &value()?)?,
            "--fail-fast" => o.fail_fast = true,
            "--no-fail-fast" => o.fail_fast = false,
            "--junit" => o.junit = Some(PathBuf::from(value()?)),
            "--filter" => o.filters.push(value()?),
            "--ignored" => o.ignored = Ignored::Only,
            "--include-ignored" => o.ignored = Ignored::Include,
            "--list" => o.list = true,
            "--no-capture" | "--nocapture" => o.no_capture = true,
            "-h" | "--help" => o.help = true,
            // The runner needs cargo's JSON.
            "--message-format" => drop(value()?),
            _ if arg.len() > 2 && arg.starts_with("-j") && arg[2..].bytes().all(|b| b.is_ascii_digit()) => o.jobs = Some(number("-j", &arg[2..])?),
            _ if first && arg.starts_with('+') => {
                o.toolchain = Some(arg[1..].to_string());
                o.cargo.push(arg.to_string());
            }
            _ if !arg.starts_with('-') && subcommand => o.filters.push(arg.to_string()),
            _ => {
                subcommand |= !arg.starts_with('-');
                o.no_run |= arg == "--no-run";
                o.doc |= arg == "--doc";
                o.cargo.push(arg.to_string());
                if attached.is_none() && CARGO_VALUES.contains(&arg) {
                    o.cargo.push(value()?);
                }
            }
        }
    }
    // What `cargo test` passes to the harness.
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        let (flag, attached) = arg.split_once('=').map_or((arg, None), |(flag, value)| (flag, Some(value)));
        let mut value = || match attached {
            Some(value) => Ok(value.to_string()),
            None => {
                i += 1;
                args.get(i - 1).cloned().ok_or_else(|| format!("{flag} needs a value"))
            }
        };
        match flag {
            "--exact" => o.exact = true,
            "--skip" => o.skips.push(value()?),
            "--ignored" => o.ignored = Ignored::Only,
            "--include-ignored" => o.ignored = Ignored::Include,
            "--list" => o.list = true,
            "--nocapture" | "--no-capture" => o.no_capture = true,
            "--test-threads" => o.jobs = Some(number(flag, &value()?)?),
            // Every test is alone in its process: nothing to show or hide.
            "--show-output" | "-q" | "--quiet" => {}
            _ if !arg.starts_with('-') => o.filters.push(arg.to_string()),
            _ => {
                o.harness.push(arg.to_string());
                if attached.is_none() && HARNESS_VALUES.contains(&arg) {
                    o.harness.push(value()?);
                }
            }
        }
    }
    if o.jobs == Some(0) {
        return Err("-j: at least one test must run at a time".into());
    }
    Ok(o)
}

/// Is this `forge test ... --fast ...`?
pub fn wanted(args: &[String]) -> bool {
    args.iter().take_while(|a| *a != "--").any(|a| a == "--fast") && matches!(crate::front::parse_cargo_args(args).subcommand.as_deref(), Some("test" | "t"))
}

// ---------------------------------------------------------------------
// The test binaries and their tests.

/// A test binary cargo built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binary {
    /// `package`, `package::test`, `package::bin/name`: what the user reads.
    pub id: String,
    pub exe: PathBuf,
    /// Where cargo runs it: the package's directory.
    pub cwd: PathBuf,
    /// What cargo sets for it.
    pub env: Vec<(OsString, OsString)>,
}

/// `(name, version)` from a package id: `path+file:///work/app#0.1.0`,
/// `registry+https://...#serde@1.0.0`, or the older `app 0.1.0 (path+...)`.
fn package_of(id: &str) -> (String, String) {
    if let Some((url, fragment)) = id.rsplit_once('#') {
        if let Some((name, version)) = fragment.split_once('@') {
            return (name.to_string(), version.to_string());
        }
        let path = url.split('?').next().unwrap_or(url).trim_end_matches('/');
        return (path.rsplit('/').next().unwrap_or(path).to_string(), fragment.to_string());
    }
    let mut words = id.split(' ');
    (words.next().unwrap_or(id).to_string(), words.next().unwrap_or("").to_string())
}

/// The test binaries named by cargo's JSON messages, sorted by id.
pub fn parse_artifacts(stdout: &str) -> Vec<Binary> {
    let mut binaries: Vec<Binary> = Vec::new();
    for line in stdout.lines().filter(|l| l.starts_with('{')) {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        if message["reason"] != "compiler-artifact" || message["profile"]["test"] != true {
            continue;
        }
        // (A library that tests link has no executable.)
        let Some(exe) = message["executable"].as_str().map(PathBuf::from) else { continue };
        // The same binary again: forge ran cargo twice (a crate went back to LLVM).
        if binaries.iter().any(|b| b.exe == exe) {
            continue;
        }
        let (package, version) = package_of(message["package_id"].as_str().unwrap_or(""));
        let name = message["target"]["name"].as_str().unwrap_or("");
        let id = match message["target"]["kind"][0].as_str().unwrap_or("") {
            "test" => format!("{package}::{name}"),
            kind @ ("bin" | "example" | "bench") => format!("{package}::{kind}/{name}"),
            _ => package.clone(),
        };
        let manifest = Path::new(message["manifest_path"].as_str().unwrap_or(""));
        let cwd = manifest.parent().filter(|dir| dir.is_dir()).map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let env = vec![("CARGO_MANIFEST_DIR".into(), cwd.clone().into_os_string()), ("CARGO_PKG_NAME".into(), package.into()), ("CARGO_PKG_VERSION".into(), version.into())];
        binaries.push(Binary { id, exe, cwd, env });
    }
    binaries.sort_by(|a, b| (&a.id, &a.exe).cmp(&(&b.id, &b.exe)));
    binaries
}

/// Where the dynamic linker looks for libraries, with the toolchain's (a
/// test may link `std` or the compiler dynamically) and the binary's own
/// directory, as cargo does.
fn library_path(exe: &Path, sysroot: Option<(&Path, &str)>) -> (&'static str, OsString) {
    let var = if cfg!(windows) {
        "PATH"
    } else if cfg!(target_os = "macos") {
        "DYLD_FALLBACK_LIBRARY_PATH"
    } else {
        "LD_LIBRARY_PATH"
    };
    let mut dirs: Vec<PathBuf> = exe.parent().map(Path::to_path_buf).into_iter().collect();
    if let Some((sysroot, host)) = sysroot {
        dirs.push(sysroot.join("lib/rustlib").join(host).join("lib"));
        dirs.push(sysroot.join(if cfg!(windows) { "bin" } else { "lib" }));
    }
    match std::env::var_os(var) {
        Some(current) => dirs.extend(std::env::split_paths(&current)),
        // What dyld falls back to when the variable is not set.
        None if cfg!(target_os = "macos") => {
            dirs.extend(std::env::home_dir().map(|home| home.join("lib")));
            dirs.extend(["/usr/local/lib", "/usr/lib"].map(PathBuf::from));
        }
        None => {}
    }
    (var, std::env::join_paths(dirs).unwrap_or_default())
}

/// The names `<binary> --list --format terse` prints: `name: test` lines
/// (benchmarks, `name: benchmark`, are not tests).
pub fn parse_terse(output: &str) -> Vec<String> {
    output.lines().filter_map(|line| line.strip_suffix(": test")).map(str::to_string).collect()
}

/// A test to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    /// The index of its binary.
    pub binary: usize,
    pub name: String,
    pub ignored: bool,
    /// Not a test of the standard harness, which could not list any: the
    /// binary itself, run once (`harness = false`).
    pub whole: bool,
}

/// The tests of a binary, in the harness's order, each with whether it is
/// ignored.
fn list_tests(binary: &Binary) -> Result<Vec<(String, bool)>, String> {
    let list = |extra: &[&str]| -> Result<Vec<String>, String> {
        let mut cmd = Command::new(&binary.exe);
        cmd.args(["--list", "--format", "terse"]).args(extra).current_dir(&binary.cwd).envs(binary.env.iter().map(|(k, v)| (k, v))).stdin(Stdio::null());
        let out = cmd.output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(format!("`--list --format terse` ended with {}: {}", describe(out.status), String::from_utf8_lossy(&out.stderr).trim()));
        }
        Ok(parse_terse(&String::from_utf8_lossy(&out.stdout)))
    };
    let ignored: HashSet<String> = list(&["--ignored"])?.into_iter().collect();
    let all = list(&[])?;
    Ok(all.into_iter().map(|name| (ignored.contains(&name), name)).map(|(ignored, name)| (name, ignored)).collect())
}

/// Does the command line ask for this test?
fn selected(name: &str, ignored: bool, opts: &Options) -> bool {
    let matches = |pattern: &String| if opts.exact { name == pattern } else { name.contains(pattern.as_str()) };
    let mode = match opts.ignored {
        Ignored::Skip => !ignored,
        Ignored::Only => ignored,
        Ignored::Include => true,
    };
    mode && (opts.filters.is_empty() || opts.filters.iter().any(matches)) && !opts.skips.iter().any(matches)
}

/// Calls `work` on every item, `jobs` at a time. The results keep the
/// order of the items.
fn parallel<T: Sync, R: Send>(items: &[T], jobs: usize, work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let mut results: Vec<Option<R>> = items.iter().map(|_| None).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs.clamp(1, items.len().max(1)))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { break };
                        done.push((index, work(item)));
                    }
                    done
                })
            })
            .collect();
        for worker in workers {
            // A panic in `work` is this function's too: no result may be missing.
            for (index, result) in worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)) {
                results[index] = Some(result);
            }
        }
    });
    results.into_iter().flatten().collect()
}

// ---------------------------------------------------------------------
// Running one test.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    /// With why: an exit code, a signal, or what kept it from starting.
    Failed(String),
    TimedOut,
}

/// One run of one test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attempt {
    pub outcome: Outcome,
    pub duration: Duration,
    /// What it wrote, standard output and error together.
    pub output: Vec<u8>,
}

fn describe(status: ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("exit code {code}");
    }
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
        let name = match signal {
            libc::SIGABRT => " (SIGABRT)",
            libc::SIGBUS => " (SIGBUS)",
            libc::SIGILL => " (SIGILL)",
            libc::SIGKILL => " (SIGKILL)",
            libc::SIGSEGV => " (SIGSEGV)",
            libc::SIGTERM => " (SIGTERM)",
            libc::SIGTRAP => " (SIGTRAP)",
            _ => "",
        };
        return format!("signal {signal}{name}");
    }
    "an unknown status".to_string()
}

/// Runs `cmd` to its end, or to `timeout`. `slow` is called once if it
/// still runs after `slow_after`.
fn run_once(mut cmd: Command, capture: bool, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Attempt {
    let start = Instant::now();
    let failed = |why: String| Attempt { outcome: Outcome::Failed(why), duration: start.elapsed(), output: Vec::new() };
    cmd.stdin(Stdio::null());
    child::own_group(&mut cmd);
    let mut reader = None;
    if capture {
        // One pipe for both: the output reads as it would in a terminal.
        match std::io::pipe().and_then(|(reader, writer)| Ok((reader, writer.try_clone()?, writer))) {
            Ok((read, out, err)) => {
                cmd.stdout(out).stderr(err);
                reader = Some(read);
            }
            Err(e) => return failed(format!("cannot create a pipe: {e}")),
        }
    }
    let spawned = cmd.spawn();
    // The command holds the pipe's other end: the output would never end.
    drop(cmd);
    let mut child = match spawned {
        Ok(child) => child,
        Err(e) => return failed(format!("cannot start: {e}")),
    };
    let (sender, output_end) = mpsc::channel();
    if let Some(mut reader) = reader {
        std::thread::spawn(move || {
            let mut output = Vec::new();
            let _ = reader.read_to_end(&mut output);
            let _ = sender.send(output);
        });
    } else {
        drop(sender);
    }
    let mut output: Option<Vec<u8>> = None;
    let mut slow_due = Some(slow_after);
    let mut pause = Duration::from_micros(100);
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {}
            Err(_) => break None,
        }
        let elapsed = start.elapsed();
        if child::interrupted() {
            let _ = child::terminate(&mut child, TIMEOUT_GRACE);
            break None;
        }
        if timeout.is_some_and(|limit| elapsed >= limit) {
            timed_out = true;
            let _ = child::terminate(&mut child, TIMEOUT_GRACE);
            break None;
        }
        if slow_due.is_some_and(|due| elapsed >= due) {
            slow_due = None;
            slow(elapsed);
        }
        let next = [timeout, slow_due].into_iter().flatten().map(|at| at.saturating_sub(elapsed)).min();
        let wait = next.map_or(Duration::from_millis(50), |next| next.min(Duration::from_millis(50)));
        if output.is_none() {
            // The output ends when the test does: no need to poll for it.
            match output_end.recv_timeout(wait) {
                Ok(bytes) => output = Some(bytes),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => output = Some(Vec::new()),
            }
        } else {
            std::thread::sleep(pause.min(wait));
            pause = (pause * 2).min(Duration::from_millis(5));
        }
    };
    let duration = start.elapsed();
    let output = output.unwrap_or_else(|| {
        // The test is over, its output is not: something it started
        // still holds the pipe.
        output_end.recv_timeout(LEAK_GRACE).unwrap_or_else(|_| {
            child::kill_group(&mut child);
            output_end.recv_timeout(Duration::from_secs(2)).unwrap_or_default()
        })
    });
    let outcome = match status {
        _ if timed_out => Outcome::TimedOut,
        Some(status) if status.success() => Outcome::Passed,
        Some(status) => Outcome::Failed(describe(status)),
        None => Outcome::Failed("interrupted".to_string()),
    };
    Attempt { outcome, duration, output }
}

// ---------------------------------------------------------------------
// Running them all.

/// What the workers report.
#[derive(Debug)]
pub enum Event {
    /// A test (by index) is still running after this long.
    Slow(usize, Duration),
    /// A run (the first is 1) of a test (by index) ended; `retrying`: it
    /// failed and runs again.
    Ran { case: usize, run: u32, attempt: Attempt, retrying: bool },
}

fn test_command(binary: &Binary, case: &Case, opts: &Options) -> Command {
    let mut cmd = Command::new(&binary.exe);
    if !case.whole {
        cmd.args(["--exact", &case.name, "--nocapture"]);
    }
    if case.ignored {
        cmd.arg("--ignored");
    }
    cmd.args(&opts.harness).current_dir(&binary.cwd).envs(binary.env.iter().map(|(k, v)| (k, v)));
    cmd
}

/// Runs `cases`, `jobs` at a time. `report` sees every event as it
/// happens, on the calling thread. Returns the runs of each case: none for
/// a test that was not started (a failure with `--fail-fast`, an interrupt).
pub fn execute(binaries: &[Binary], cases: &[Case], opts: &Options, jobs: usize, report: &mut dyn FnMut(&Event)) -> Vec<Vec<Attempt>> {
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let mut runs: Vec<Vec<Attempt>> = cases.iter().map(|_| Vec::new()).collect();
    let (events, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, cases.len().max(1)) {
            let events = events.clone();
            let (next, stop) = (&next, &stop);
            scope.spawn(move || {
                while !stop.load(Ordering::SeqCst) && !child::interrupted() {
                    let index = next.fetch_add(1, Ordering::SeqCst);
                    let Some(case) = cases.get(index) else { break };
                    for run in 0..=opts.retries {
                        let cmd = test_command(&binaries[case.binary], case, opts);
                        let attempt = run_once(cmd, !opts.no_capture, opts.timeout, opts.slow, &mut |elapsed| drop(events.send(Event::Slow(index, elapsed))));
                        if child::interrupted() {
                            return;
                        }
                        let failed = attempt.outcome != Outcome::Passed;
                        let retrying = failed && run < opts.retries && !stop.load(Ordering::SeqCst);
                        if failed && !retrying && opts.fail_fast {
                            stop.store(true, Ordering::SeqCst);
                        }
                        let _ = events.send(Event::Ran { case: index, run: run + 1, attempt, retrying });
                        if !retrying {
                            break;
                        }
                    }
                }
            });
        }
        drop(events);
        for event in inbox {
            report(&event);
            if let Event::Ran { case, attempt, .. } = event {
                runs[case].push(attempt);
            }
        }
    });
    runs
}

/// How a test ended, all runs considered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Passed,
    /// Passed after failing.
    Flaky,
    Failed,
    TimedOut,
    NotRun,
}

pub fn verdict(runs: &[Attempt]) -> Verdict {
    match runs.last().map(|last| &last.outcome) {
        None => Verdict::NotRun,
        Some(Outcome::Passed) if runs.len() > 1 => Verdict::Flaky,
        Some(Outcome::Passed) => Verdict::Passed,
        Some(Outcome::Failed(_)) => Verdict::Failed,
        Some(Outcome::TimedOut) => Verdict::TimedOut,
    }
}

// ---------------------------------------------------------------------
// What the user reads.

struct Printer {
    color: bool,
}

impl Printer {
    fn new() -> Printer {
        Printer { color: std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none() }
    }

    /// `        PASS [   0.004s] app::tests adds`.
    fn line(&self, label: &str, color: &str, time: &str, what: &str) {
        eprintln!("{} {time}{what}", self.paint(&format!("{label:>12}"), color));
    }

    fn paint(&self, text: &str, color: &str) -> String {
        if self.color { format!("\x1b[{color}m{text}\x1b[0m") } else { text.to_string() }
    }
}

const GREEN: &str = "1;32";
const RED: &str = "1;31";
const YELLOW: &str = "1;33";

fn bracket(duration: Duration) -> String {
    format!("[{:>8.3}s] ", duration.as_secs_f64())
}

fn attempt_label(attempt: &Attempt) -> (&'static str, &'static str) {
    match attempt.outcome {
        Outcome::Passed => ("PASS", GREEN),
        Outcome::Failed(_) => ("FAIL", RED),
        Outcome::TimedOut => ("TIMEOUT", RED),
    }
}

/// `--- app::tests adds: exit code 101 ---`, what the test wrote, `---`.
fn failure_text(what: &str, attempt: &Attempt) -> String {
    let why = match &attempt.outcome {
        Outcome::Failed(why) => why.as_str(),
        Outcome::TimedOut => "timed out",
        Outcome::Passed => "passed",
    };
    let output = String::from_utf8_lossy(&attempt.output);
    // (The harness starts with an empty line.)
    let output = output.trim_start_matches(['\r', '\n']);
    let newline = if output.is_empty() || output.ends_with('\n') { "" } else { "\n" };
    format!("--- {what}: {why} ---\n{output}{newline}---")
}

/// The counts of a run.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub passed: usize,
    pub flaky: usize,
    pub failed: usize,
    pub timed_out: usize,
    pub not_run: usize,
}

impl Tally {
    pub fn of(runs: &[Vec<Attempt>]) -> Tally {
        let mut tally = Tally::default();
        for runs in runs {
            match verdict(runs) {
                Verdict::Passed => tally.passed += 1,
                Verdict::Flaky => {
                    tally.passed += 1;
                    tally.flaky += 1;
                }
                Verdict::Failed => tally.failed += 1,
                Verdict::TimedOut => {
                    tally.failed += 1;
                    tally.timed_out += 1;
                }
                Verdict::NotRun => tally.not_run += 1,
            }
        }
        tally
    }

    /// `5 tests run: 4 passed (1 flaky), 1 failed (1 timed out), 2 not run, 3 skipped`.
    pub fn summary(&self, skipped: usize) -> String {
        let run = self.passed + self.failed;
        let mut text = format!("{run} test{} run: {} passed", if run == 1 { "" } else { "s" }, self.passed);
        if self.flaky > 0 {
            text += &format!(" ({} flaky)", self.flaky);
        }
        if self.failed > 0 {
            text += &format!(", {} failed", self.failed);
        }
        if self.timed_out > 0 {
            text += &format!(" ({} timed out)", self.timed_out);
        }
        if self.not_run > 0 {
            text += &format!(", {} not run", self.not_run);
        }
        if skipped > 0 {
            text += &format!(", {skipped} skipped");
        }
        text
    }
}

/// Text for an XML attribute or element: escaped, without the terminal's
/// escape sequences or the characters XML 1.0 has no way to write.
fn xml_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => {
                if chars.next_if_eq(&'[').is_some() {
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
            }
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '"' => out += "&quot;",
            '\t' | '\n' | '\r' => out.push(c),
            c if c < ' ' || matches!(c, '\u{fffe}' | '\u{ffff}') => {}
            c => out.push(c),
        }
    }
    out
}

/// The JUnit XML report: one suite per binary; `skipped` are the tests
/// (binary index, name) the command line left out.
pub fn junit(binaries: &[Binary], cases: &[Case], runs: &[Vec<Attempt>], skipped: &[(usize, String)], elapsed: Duration) -> String {
    let time = |d: Duration| format!("{:.3}", d.as_secs_f64());
    let failure = |tag: &str, attempt: &Attempt| {
        let (message, kind) = match &attempt.outcome {
            Outcome::Failed(why) => (why.as_str(), "failure"),
            Outcome::TimedOut => ("timed out", "timeout"),
            Outcome::Passed => ("passed", "passed"),
        };
        format!("            <{tag} message=\"{}\" type=\"{kind}\" time=\"{}\">{}</{tag}>\n", xml_text(message), time(attempt.duration), xml_text(&String::from_utf8_lossy(&attempt.output)))
    };
    let mut suites = String::new();
    let (mut tests, mut failures) = (0, 0);
    for (index, binary) in binaries.iter().enumerate() {
        let mut body = String::new();
        let (mut suite_tests, mut suite_failures, mut suite_skipped, mut suite_time) = (0, 0, 0, Duration::ZERO);
        for (case, runs) in cases.iter().zip(runs).filter(|(case, runs)| case.binary == index && !runs.is_empty()) {
            let (last, earlier) = runs.split_last().expect("not empty");
            suite_tests += 1;
            suite_time += runs.iter().map(|a| a.duration).sum::<Duration>();
            body += &format!("        <testcase name=\"{}\" classname=\"{}\" time=\"{}\"", xml_text(&case.name), xml_text(&binary.id), time(last.duration));
            if runs.len() == 1 && last.outcome == Outcome::Passed {
                body += "/>\n";
                continue;
            }
            body += ">\n";
            if last.outcome == Outcome::Passed {
                // Maven Surefire's names for runs that did not decide.
                earlier.iter().for_each(|attempt| body += &failure("flakyFailure", attempt));
            } else {
                suite_failures += 1;
                body += &failure("failure", last);
                earlier.iter().for_each(|attempt| body += &failure("rerunFailure", attempt));
            }
            body += "        </testcase>\n";
        }
        for (_, name) in skipped.iter().filter(|(binary, _)| *binary == index) {
            suite_tests += 1;
            suite_skipped += 1;
            body += &format!("        <testcase name=\"{}\" classname=\"{}\" time=\"0.000\">\n            <skipped/>\n        </testcase>\n", xml_text(name), xml_text(&binary.id));
        }
        if suite_tests == 0 {
            continue;
        }
        tests += suite_tests;
        failures += suite_failures;
        suites += &format!(
            "    <testsuite name=\"{}\" tests=\"{suite_tests}\" failures=\"{suite_failures}\" errors=\"0\" skipped=\"{suite_skipped}\" time=\"{}\">\n{body}    </testsuite>\n",
            xml_text(&binary.id),
            time(suite_time)
        );
    }
    format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites name=\"forge-test\" tests=\"{tests}\" failures=\"{failures}\" errors=\"0\" time=\"{}\">\n{suites}</testsuites>\n", time(elapsed))
}

/// Builds the test binaries. Cargo's JSON messages, or the exit code of a
/// build that failed.
fn compile(opts: &Options) -> Result<String, i32> {
    let run = || -> std::io::Result<(ExitStatus, String)> {
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.args(&opts.cargo).args(["--no-run", "--message-format=json-render-diagnostics"]).stdout(Stdio::piped());
        let mut child = cmd.spawn()?;
        let mut stdout = Vec::new();
        if let Some(mut pipe) = child.stdout.take() {
            pipe.read_to_end(&mut stdout)?;
        }
        Ok((child.wait()?, String::from_utf8_lossy(&stdout).into_owned()))
    };
    match run() {
        Ok((status, stdout)) if status.success() => Ok(stdout),
        Ok((status, _)) => Err(status.code().unwrap_or(101)),
        Err(e) => {
            eprintln!("forge test --fast: cannot build the tests: {e}");
            Err(101)
        }
    }
}

/// `forge <args>`, a `test --fast` command line. Returns the exit code.
pub fn run(args: &[String]) -> i32 {
    let opts = match parse(args) {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("forge test --fast: {e}");
            return 2;
        }
    };
    if opts.help {
        println!("{HELP}");
        return 0;
    }
    if opts.doc {
        eprintln!("forge test --fast: doctests have no test binary; run them with `forge test --doc`");
        return 2;
    }
    if opts.no_run {
        // Nothing to run: this is `forge test --no-run`.
        return crate::front::cargo(&opts.cargo);
    }
    let start = Instant::now();
    let (built, toolchain) = std::thread::scope(|scope| {
        let toolchain = scope.spawn(|| crate::front::find_toolchain(opts.toolchain.as_deref()).ok());
        (compile(&opts), toolchain.join().ok().flatten())
    });
    let mut binaries = match built {
        Ok(stdout) => parse_artifacts(&stdout),
        Err(code) => return code,
    };
    let sysroot = toolchain.as_ref().map(|tc| (tc.sysroot(), tc.host()));
    for binary in &mut binaries {
        let (var, value) = library_path(&binary.exe, sysroot);
        binary.env.push((var.into(), value));
    }
    let printer = Printer::new();
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let jobs = if opts.no_capture { 1 } else { opts.jobs.unwrap_or(cores) };
    child::catch_interrupts();
    child::set_busy(true);

    let mut cases = Vec::new();
    let mut skipped = Vec::new();
    for (index, listed) in parallel(&binaries, opts.jobs.unwrap_or(cores), list_tests).into_iter().enumerate() {
        match listed {
            Ok(tests) => {
                for (name, ignored) in tests {
                    if selected(&name, ignored, &opts) {
                        cases.push(Case { binary: index, name, ignored, whole: false });
                    } else {
                        skipped.push((index, name));
                    }
                }
            }
            // Its own harness (`harness = false`): one test, the binary.
            Err(e) => {
                eprintln!("forge test --fast: {} is run as one test, it does not list its own: {e}", binaries[index].id);
                let name = WHOLE.to_string();
                if selected(&name, false, &opts) {
                    cases.push(Case { binary: index, name, ignored: false, whole: true });
                } else {
                    skipped.push((index, name));
                }
            }
        }
    }
    if child::interrupted() {
        return child::INTERRUPTED_CODE;
    }
    let name = |case: &Case| format!("{} {}", binaries[case.binary].id, case.name);
    if opts.list {
        for case in &cases {
            println!("{}", name(case));
        }
        return 0;
    }
    let plural = |n: usize, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
    let ies = |n: usize| format!("{n} binar{}", if n == 1 { "y" } else { "ies" });
    let mut starting = format!("{} in {}", plural(cases.len(), "test"), ies(binaries.len()));
    if !skipped.is_empty() {
        starting += &format!(" ({} skipped)", skipped.len());
    }
    printer.line("Starting", GREEN, "", &format!("{starting}, {jobs} at a time"));

    let run_start = Instant::now();
    let mut slow = HashSet::new();
    let runs = execute(&binaries, &cases, &opts, jobs, &mut |event| match event {
        Event::Slow(case, elapsed) => {
            slow.insert(*case);
            printer.line("SLOW", YELLOW, &format!("[>{:>7.3}s] ", elapsed.as_secs_f64()), &name(&cases[*case]));
        }
        Event::Ran { case, run, attempt, retrying } => {
            let what = name(&cases[*case]);
            let (label, color) = attempt_label(attempt);
            let (label, color) = match &attempt.outcome {
                Outcome::Passed if *run > 1 => (format!("FLAKY {run}/{}", opts.retries as u64 + 1), YELLOW),
                Outcome::TimedOut if *retrying => (format!("TRY {run} TMT"), YELLOW),
                Outcome::Failed(_) if *retrying => (format!("TRY {run} FAIL"), YELLOW),
                _ => (label.to_string(), color),
            };
            printer.line(&label, color, &bracket(attempt.duration), &what);
            if attempt.outcome != Outcome::Passed && !opts.no_capture {
                eprintln!("{}", failure_text(&what, attempt));
            }
        }
    });
    child::set_busy(false);

    let tally = Tally::of(&runs);
    eprintln!("------------");
    let color = if tally.failed > 0 { RED } else { GREEN };
    let mut summary = tally.summary(skipped.len());
    if !slow.is_empty() {
        summary += &format!(", {} slow", slow.len());
    }
    printer.line("Summary", color, &bracket(run_start.elapsed()), &summary);
    for (case, runs) in cases.iter().zip(&runs) {
        match (verdict(runs), runs.last()) {
            (Verdict::Flaky, Some(last)) => printer.line(&format!("FLAKY {}/{}", runs.len(), opts.retries as u64 + 1), YELLOW, &bracket(last.duration), &name(case)),
            (Verdict::Failed | Verdict::TimedOut, Some(last)) => printer.line(attempt_label(last).0, RED, &bracket(last.duration), &name(case)),
            _ => {}
        }
    }
    if let Some(path) = &opts.junit {
        let report = junit(&binaries, &cases, &runs, &skipped, start.elapsed());
        let written = path.parent().filter(|dir| !dir.as_os_str().is_empty()).map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(path, report));
        if let Err(e) = written {
            eprintln!("forge test --fast: cannot write {}: {e}", path.display());
            return 1;
        }
    }
    if child::interrupted() {
        child::INTERRUPTED_CODE
    } else if tally.failed > 0 {
        FAILED_CODE
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn options(list: &[&str]) -> Options {
        parse(&args(list)).unwrap()
    }

    #[test]
    fn the_command_line_is_split_three_ways() {
        let o = options(&["test", "--fast"]);
        assert_eq!(o.cargo, ["test"]);
        assert_eq!((o.jobs, o.retries, o.timeout, o.fail_fast, o.ignored, o.list, o.no_capture), (None, 0, None, true, Ignored::Skip, false, false));
        assert!(o.filters.is_empty() && o.harness.is_empty() && o.junit.is_none() && !o.no_run && !o.doc);

        let o = options(&[
            "+nightly", "--color", "always", "test", "--fast", "-j", "4", "--retries=2", "--timeout", "1.5", "--no-fail-fast", "--junit", "out/report.xml", "--filter", "parse", "--include-ignored",
            "-p", "app", "--release", "--features=a,b", "--llvm", "--build-jobs", "3", "adds", "--", "--skip", "slow", "--exact", "other", "--color", "never", "-Zunstable-options",
        ]);
        assert_eq!(o.toolchain.as_deref(), Some("nightly"));
        assert_eq!(o.cargo, ["+nightly", "--color", "always", "test", "-p", "app", "--release", "--features=a,b", "--llvm", "--jobs", "3"]);
        assert_eq!((o.jobs, o.retries, o.timeout, o.fail_fast, o.ignored), (Some(4), 2, Some(Duration::from_millis(1500)), false, Ignored::Include));
        assert_eq!(o.junit, Some(PathBuf::from("out/report.xml")));
        assert_eq!((o.filters, o.skips, o.exact), (args(&["parse", "adds", "other"]), args(&["slow"]), true));
        assert_eq!(o.harness, ["--color", "never", "-Zunstable-options"]);

        // A value that looks like a test name is not one.
        let o = options(&["t", "--fast", "--test", "it", "--package", "app", "-j8", "--list", "--no-capture", "--ignored", "--fail-fast", "--message-format", "json"]);
        assert_eq!(o.cargo, ["t", "--test", "it", "--package", "app"]);
        assert_eq!((o.jobs, o.list, o.no_capture, o.ignored, o.fail_fast), (Some(8), true, true, Ignored::Only, true));
        assert!(o.filters.is_empty());

        let o = options(&["test", "--fast", "--", "--test-threads=2", "--nocapture", "--ignored", "--show-output", "name"]);
        assert_eq!((o.jobs, o.no_capture, o.ignored, o.filters, o.harness.len()), (Some(2), true, Ignored::Only, args(&["name"]), 0));

        assert!(options(&["test", "--fast", "--no-run"]).no_run);
        assert!(options(&["test", "--fast", "--doc"]).doc);
        for bad in [&["test", "--fast", "-j"][..], &["test", "--fast", "-j", "many"], &["test", "--fast", "-j", "0"], &["test", "--fast", "--timeout", "-1"], &["test", "--fast", "--retries", "x"]] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn only_forge_test_fast_is_taken() {
        assert!(wanted(&args(&["test", "--fast"])));
        assert!(wanted(&args(&["+nightly", "--color", "always", "t", "-p", "app", "--fast", "--", "x"])));
        assert!(!wanted(&args(&["test"])));
        assert!(!wanted(&args(&["test", "--", "--fast"])));
        assert!(!wanted(&args(&["build", "--fast"])));
        assert!(!wanted(&args(&["--fast"])));
    }

    #[test]
    fn package_ids_are_read() {
        let pair = |name: &str, version: &str| (name.to_string(), version.to_string());
        assert_eq!(package_of("path+file:///work/app#0.1.0"), pair("app", "0.1.0"));
        assert_eq!(package_of("path+file:///work/dir#app@0.2.0"), pair("app", "0.2.0"));
        assert_eq!(package_of("registry+https://github.com/rust-lang/crates.io-index#serde@1.0.219"), pair("serde", "1.0.219"));
        assert_eq!(package_of("git+https://github.com/a/tool?branch=main#1.2.3"), pair("tool", "1.2.3"));
        assert_eq!(package_of("app 0.1.0 (path+file:///work/app)"), pair("app", "0.1.0"));
    }

    #[test]
    fn test_binaries_come_from_cargo_messages() {
        let dir = PrivateDir::new("runner-artifacts").unwrap();
        let root = dir.path().to_str().unwrap().replace('\\', "/");
        let artifact = |kind: &str, name: &str, test: bool, exe: Option<&str>| {
            let exe = exe.map_or("null".to_string(), |exe| format!("\"/t/debug/deps/{exe}\""));
            format!(
                r#"{{"reason":"compiler-artifact","package_id":"path+file://{root}#app@0.3.0","manifest_path":"{root}/Cargo.toml","target":{{"kind":["{kind}"],"crate_types":["bin"],"name":"{name}","src_path":"x.rs","edition":"2021","doc":true,"doctest":false,"test":true}},"profile":{{"opt_level":"0","debuginfo":2,"debug_assertions":true,"overflow_checks":true,"test":{test}}},"features":[],"filenames":["x"],"executable":{exe},"fresh":false}}"#
            )
        };
        let stdout = [
            "warning: not json".to_string(),
            r#"{"reason":"compiler-message","message":{"rendered":"x"}}"#.to_string(),
            r#"{"reason":"build-script-executed","package_id":"x"}"#.to_string(),
            artifact("lib", "app", false, None),
            artifact("test", "it", true, Some("it-1")),
            artifact("lib", "app", true, Some("app-1")),
            // Built for the integration tests, not a test itself.
            artifact("bin", "app", false, Some("app")),
            artifact("bin", "app", true, Some("app-2")),
            artifact("example", "demo", true, Some("demo-1")),
            artifact("bench", "speed", true, Some("speed-1")),
            artifact("proc-macro", "derive", true, Some("derive-1")),
            // forge ran cargo again.
            artifact("test", "it", true, Some("it-1")),
            "{not json either".to_string(),
            r#"{"reason":"build-finished","success":true}"#.to_string(),
        ]
        .join("\n");
        let binaries = parse_artifacts(&stdout);
        let ids: Vec<(&str, &str)> = binaries.iter().map(|b| (b.id.as_str(), b.exe.file_name().unwrap().to_str().unwrap())).collect();
        assert_eq!(ids, [("app", "app-1"), ("app", "derive-1"), ("app::bench/speed", "speed-1"), ("app::bin/app", "app-2"), ("app::example/demo", "demo-1"), ("app::it", "it-1")]);
        let it = binaries.last().unwrap();
        assert_eq!(it.cwd, Path::new(&root));
        let env = |name: &str| it.env.iter().find(|(k, _)| k == name).map(|(_, v)| v.to_str().unwrap().to_string());
        assert_eq!((env("CARGO_PKG_NAME").as_deref(), env("CARGO_PKG_VERSION").as_deref(), env("CARGO_MANIFEST_DIR")), (Some("app"), Some("0.3.0"), Some(root.clone())));
        assert!(parse_artifacts("").is_empty());
    }

    #[test]
    fn terse_lists_are_read() {
        let output = "tests::adds: test\ntests::with space: test\nbenches::fast: benchmark\nmod::test: test\n\n3 tests, 1 benchmark\n";
        assert_eq!(parse_terse(output), ["tests::adds", "tests::with space", "mod::test"]);
        assert!(parse_terse("0 tests, 0 benchmarks\n").is_empty());
    }

    #[test]
    fn tests_are_selected_like_the_harness_does() {
        let chosen = |list: &[&str], name: &str, ignored: bool| selected(name, ignored, &options(list));
        assert!(chosen(&["test", "--fast"], "a::b", false) && !chosen(&["test", "--fast"], "a::b", true));
        assert!(chosen(&["test", "--fast", "--ignored"], "a::b", true) && !chosen(&["test", "--fast", "--ignored"], "a::b", false));
        assert!(chosen(&["test", "--fast", "--include-ignored"], "a::b", true) && chosen(&["test", "--fast", "--include-ignored"], "a::b", false));
        // Any filter, no skip.
        let filtered = ["test", "--fast", "--filter", "parse", "lex", "--", "--skip", "slow"];
        assert!(chosen(&filtered, "parse::number", false) && chosen(&filtered, "a::lexer", false));
        assert!(!chosen(&filtered, "emit::code", false) && !chosen(&filtered, "parse::slow_path", false));
        let exact = ["test", "--fast", "a::b", "--", "--exact"];
        assert!(chosen(&exact, "a::b", false) && !chosen(&exact, "a::bc", false));
    }

    #[test]
    fn the_library_path_has_the_toolchain_and_the_binary() {
        let (var, value) = library_path(Path::new("/t/debug/deps/app-1"), Some((Path::new("/rust"), "host-triple")));
        assert_eq!(var, if cfg!(windows) { "PATH" } else if cfg!(target_os = "macos") { "DYLD_FALLBACK_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" });
        let dirs: Vec<PathBuf> = std::env::split_paths(&value).collect();
        assert_eq!(dirs[..2], [PathBuf::from("/t/debug/deps"), Path::new("/rust/lib/rustlib/host-triple/lib").to_path_buf()]);
        assert_eq!(dirs[2], Path::new("/rust").join(if cfg!(windows) { "bin" } else { "lib" }));
        assert_eq!(std::env::split_paths(&library_path(Path::new("/t/app"), None).1).next(), Some(PathBuf::from("/t")));
    }

    #[test]
    fn work_is_shared_and_stays_in_order() {
        let items: Vec<usize> = (0..100).collect();
        assert_eq!(parallel(&items, 8, |n| n * 2), items.iter().map(|n| n * 2).collect::<Vec<_>>());
        assert_eq!(parallel(&items[..3], 0, |n| n + 1), [1, 2, 3]);
        assert!(parallel(&[] as &[usize], 4, |n| *n).is_empty());
    }

    fn attempt(outcome: Outcome, millis: u64, output: &str) -> Attempt {
        Attempt { outcome, duration: Duration::from_millis(millis), output: output.as_bytes().to_vec() }
    }

    fn failed() -> Outcome {
        Outcome::Failed("exit code 101".into())
    }

    #[test]
    fn runs_are_counted() {
        let runs = vec![
            vec![attempt(Outcome::Passed, 1, "")],
            vec![attempt(failed(), 1, ""), attempt(Outcome::Passed, 1, "")],
            vec![attempt(failed(), 1, ""), attempt(failed(), 1, "")],
            vec![attempt(Outcome::TimedOut, 1, "")],
            vec![],
        ];
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Flaky, Verdict::Failed, Verdict::TimedOut, Verdict::NotRun]);
        let tally = Tally::of(&runs);
        assert_eq!(tally, Tally { passed: 2, flaky: 1, failed: 2, timed_out: 1, not_run: 1 });
        assert_eq!(tally.summary(3), "4 tests run: 2 passed (1 flaky), 2 failed (1 timed out), 1 not run, 3 skipped");
        assert_eq!(Tally::of(&runs[..1]).summary(0), "1 test run: 1 passed");
    }

    #[test]
    fn failures_are_shown_with_their_output() {
        assert_eq!(failure_text("app adds", &attempt(failed(), 1, "\nleft: 1\nright: 2")), "--- app adds: exit code 101 ---\nleft: 1\nright: 2\n---");
        assert_eq!(failure_text("app hangs", &attempt(Outcome::TimedOut, 1, "")), "--- app hangs: timed out ---\n---");
        assert_eq!(bracket(Duration::from_millis(4)), "[   0.004s] ");
    }

    #[test]
    fn xml_text_is_escaped_and_clean() {
        assert_eq!(xml_text("a < b && \"c\" > d"), "a &lt; b &amp;&amp; &quot;c&quot; &gt; d");
        assert_eq!(xml_text("\x1b[1;31merror\x1b[0m: bad\x07 byte\0\r\n\ttab é ✓"), "error: bad byte\r\n\ttab é ✓");
        assert_eq!(xml_text("lone \x1b escape, open \x1b[12"), "lone  escape, open ");
    }

    #[test]
    fn the_junit_report_has_every_test() {
        let binary = |id: &str| Binary { id: id.to_string(), exe: PathBuf::from(id), cwd: PathBuf::from("."), env: Vec::new() };
        let binaries = [binary("app"), binary("app::it"), binary("app::empty")];
        let case = |binary: usize, name: &str| Case { binary, name: name.to_string(), ignored: false, whole: false };
        let cases = [case(0, "tests::adds"), case(0, "tests::<T>::generic"), case(1, "fails"), case(1, "flaky"), case(1, "hangs"), case(1, "never_started")];
        let runs = vec![
            vec![attempt(Outcome::Passed, 4, "ok")],
            vec![attempt(Outcome::Passed, 1500, "")],
            vec![attempt(failed(), 10, "first <panic>"), attempt(failed(), 20, "second \x1b[31mpanic\x1b[0m & more")],
            vec![attempt(Outcome::Failed("signal 11 (SIGSEGV)".into()), 5, "crash"), attempt(Outcome::Passed, 6, "fine")],
            vec![attempt(Outcome::TimedOut, 2000, "waiting")],
            vec![],
        ];
        let skipped = vec![(1, "ignored_one".to_string())];
        let xml = junit(&binaries, &cases, &runs, &skipped, Duration::from_millis(3210));
        let expected = r#"<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="forge-test" tests="6" failures="2" errors="0" time="3.210">
    <testsuite name="app" tests="2" failures="0" errors="0" skipped="0" time="1.504">
        <testcase name="tests::adds" classname="app" time="0.004"/>
        <testcase name="tests::&lt;T&gt;::generic" classname="app" time="1.500"/>
    </testsuite>
    <testsuite name="app::it" tests="4" failures="2" errors="0" skipped="1" time="2.041">
        <testcase name="fails" classname="app::it" time="0.020">
            <failure message="exit code 101" type="failure" time="0.020">second panic &amp; more</failure>
            <rerunFailure message="exit code 101" type="failure" time="0.010">first &lt;panic&gt;</rerunFailure>
        </testcase>
        <testcase name="flaky" classname="app::it" time="0.006">
            <flakyFailure message="signal 11 (SIGSEGV)" type="failure" time="0.005">crash</flakyFailure>
        </testcase>
        <testcase name="hangs" classname="app::it" time="2.000">
            <failure message="timed out" type="timeout" time="2.000">waiting</failure>
        </testcase>
        <testcase name="ignored_one" classname="app::it" time="0.000">
            <skipped/>
        </testcase>
    </testsuite>
</testsuites>
"#;
        assert_eq!(xml, expected);
    }

    // -----------------------------------------------------------------
    // The runner on a real test binary: this one. The helpers below are
    // tests it lists and runs; they do nothing unless the runner asks.

    const HELPER: &str = "FORGE_RUNNER_HELPER";

    fn helper(name: &str) -> bool {
        std::env::var(HELPER).is_ok_and(|asked| asked == name)
    }

    #[test]
    fn helper_passes() {
        if helper("passes") {
            println!("helper output on stdout");
        }
    }

    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_fails() {
        if helper("fails") {
            println!("helper output on stdout");
            eprintln!("helper output on stderr");
            panic!("the helper failed as asked");
        }
    }

    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_hangs() {
        if helper("hangs") {
            println!("about to hang");
            std::thread::sleep(Duration::from_secs(600));
        }
    }

    /// Fails the first time: leaves a marker for the second.
    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_flaky() {
        if helper("flaky") {
            let marker = PathBuf::from(std::env::var_os("FORGE_RUNNER_MARKER").unwrap());
            if !marker.exists() {
                std::fs::write(&marker, "").unwrap();
                panic!("first run");
            }
        }
    }

    /// Passes only if another one runs at the same time.
    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_meets_another() {
        if helper("meets") {
            let dir = PathBuf::from(std::env::var_os("FORGE_RUNNER_MARKER").unwrap());
            std::fs::write(dir.join(std::process::id().to_string()), "").unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            while std::fs::read_dir(&dir).unwrap().count() < 2 {
                assert!(Instant::now() < deadline, "nobody else came");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// This test binary, asked to behave as `helper`.
    fn this_binary(helper: &str, marker: &Path) -> Binary {
        let exe = std::env::current_exe().unwrap();
        let env = vec![(OsString::from(HELPER), OsString::from(helper)), ("FORGE_RUNNER_MARKER".into(), marker.into())];
        Binary { id: "forge-tool".into(), exe, cwd: std::env::current_dir().unwrap(), env }
    }

    fn case(name: &str) -> Case {
        Case { binary: 0, name: format!("test_runner::tests::{name}"), ignored: name != "helper_passes", whole: false }
    }

    /// Runs `cases` of this binary, and returns the runs and the events' labels.
    fn execute_helpers(helper: &str, marker: &Path, cases: &[Case], flags: &[&str], jobs: usize) -> (Vec<Vec<Attempt>>, Vec<String>) {
        let mut list = vec!["test", "--fast"];
        list.extend(flags);
        let opts = options(&list);
        let mut events = Vec::new();
        let runs = execute(&[this_binary(helper, marker)], cases, &opts, jobs, &mut |event| {
            events.push(match event {
                Event::Slow(case, _) => format!("slow {case}"),
                Event::Ran { case, attempt, retrying, .. } => format!("{} {case}{}", attempt_label(attempt).0, if *retrying { " retrying" } else { "" }),
            })
        });
        (runs, events)
    }

    fn text(attempt: &Attempt) -> String {
        String::from_utf8_lossy(&attempt.output).into_owned()
    }

    #[test]
    fn the_tests_of_a_binary_are_listed() {
        let tests = list_tests(&this_binary("", Path::new(""))).unwrap();
        let find = |name: &str| tests.iter().find(|(n, _)| n == &format!("test_runner::tests::{name}")).map(|(_, ignored)| *ignored);
        assert_eq!((find("helper_passes"), find("helper_fails"), find("the_tests_of_a_binary_are_listed"), find("no_such_test")), (Some(false), Some(true), Some(false), None));
        assert!(tests.len() > 20, "{}", tests.len());
        // Not a test harness.
        let mut not_one = this_binary("", Path::new(""));
        not_one.exe = PathBuf::from("/no/such/binary");
        assert!(list_tests(&not_one).is_err());
    }

    #[test]
    fn a_test_passes_or_fails_with_its_output() {
        let cases = [case("helper_passes"), case("helper_fails")];
        let (runs, events) = execute_helpers("passes", Path::new(""), &cases, &["--no-fail-fast"], 2);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Passed]);
        assert!(text(&runs[0][0]).contains("helper output on stdout") && text(&runs[0][0]).contains("1 passed"));
        assert_eq!(events.len(), 2);

        let (runs, events) = execute_helpers("fails", Path::new(""), &cases, &["--no-fail-fast"], 2);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Failed]);
        assert_eq!(runs[1][0].outcome, Outcome::Failed("exit code 101".into()));
        // Both streams, in the order they were written.
        let output = text(&runs[1][0]);
        let at = |needle: &str| output.find(needle).unwrap_or_else(|| panic!("no `{needle}` in {output}"));
        assert!(at("helper output on stdout") < at("helper output on stderr") && at("helper output on stderr") < at("the helper failed as asked"));
        assert!(events.contains(&"FAIL 1".to_string()), "{events:?}");
    }

    #[test]
    fn a_test_that_hangs_is_stopped() {
        let start = Instant::now();
        let (runs, events) = execute_helpers("hangs", Path::new(""), &[case("helper_hangs")], &["--timeout", "0.5", "--slow", "0.1"], 1);
        assert_eq!(verdict(&runs[0]), Verdict::TimedOut);
        assert!(runs[0][0].duration >= Duration::from_millis(500) && start.elapsed() < Duration::from_secs(60), "{:?}", start.elapsed());
        assert!(text(&runs[0][0]).contains("about to hang"));
        assert_eq!(events, ["slow 0", "TIMEOUT 0"]);
    }

    #[test]
    fn a_flaky_test_is_run_again() {
        let dir = PrivateDir::new("runner-flaky").unwrap();
        let marker = dir.path().join("marker");
        let (runs, events) = execute_helpers("flaky", &marker, &[case("helper_flaky")], &["--retries", "3"], 1);
        assert_eq!((verdict(&runs[0]), runs[0].len()), (Verdict::Flaky, 2));
        assert!(text(&runs[0][0]).contains("first run"));
        assert_eq!(events, ["FAIL 0 retrying", "PASS 0"]);

        // Without retries left, it fails.
        let (runs, events) = execute_helpers("fails", &marker, &[case("helper_fails")], &["--retries", "2"], 1);
        assert_eq!((verdict(&runs[0]), runs[0].len()), (Verdict::Failed, 3));
        assert_eq!(events, ["FAIL 0 retrying", "FAIL 0 retrying", "FAIL 0"]);
    }

    #[test]
    fn tests_run_at_the_same_time() {
        let dir = PrivateDir::new("runner-parallel").unwrap();
        let cases = [case("helper_meets_another"), case("helper_meets_another")];
        let (runs, _) = execute_helpers("meets", dir.path(), &cases, &[], 2);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Passed], "{}", text(&runs[0][0]));
    }

    #[test]
    fn the_first_failure_stops_the_run() {
        let cases = [case("helper_fails"), case("helper_passes"), case("helper_passes")];
        let (runs, events) = execute_helpers("fails", Path::new(""), &cases, &[], 1);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Failed, Verdict::NotRun, Verdict::NotRun]);
        assert_eq!(events, ["FAIL 0"]);
        let (runs, _) = execute_helpers("fails", Path::new(""), &cases, &["--no-fail-fast"], 1);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Failed, Verdict::Passed, Verdict::Passed]);
    }

    #[test]
    fn a_binary_with_its_own_harness_is_one_test() {
        let whole = Case { binary: 0, name: WHOLE.into(), ignored: false, whole: true };
        let own = Binary { id: "app::custom".into(), exe: PathBuf::from("sh"), cwd: PathBuf::from("."), env: Vec::new() };
        let cmd = test_command(&own, &whole, &options(&["test", "--fast"]));
        assert_eq!(cmd.get_args().count(), 0);
        let cmd = test_command(&own, &case("helper_fails"), &options(&["test", "--fast", "--", "--color", "never"]));
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["--exact", "test_runner::tests::helper_fails", "--nocapture", "--ignored", "--color", "never"]);
    }

    /// A child of the test that outlives it does not hold the runner.
    #[cfg(unix)]
    #[test]
    fn a_leaked_child_is_killed() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo started; sleep 60 & exit 0"]);
        let start = Instant::now();
        let attempt = run_once(cmd, true, None, Duration::from_secs(60), &mut |_| {});
        assert_eq!((attempt.outcome, String::from_utf8_lossy(&attempt.output).trim()), (Outcome::Passed, "started"));
        assert!(start.elapsed() < Duration::from_secs(30), "{:?}", start.elapsed());

        let attempt = run_once(Command::new("/no/such/program"), true, None, Duration::from_secs(60), &mut |_| {});
        assert!(matches!(attempt.outcome, Outcome::Failed(why) if why.starts_with("cannot start")));
        let mut crash = Command::new("sh");
        crash.args(["-c", "kill -SEGV $$"]);
        assert_eq!(run_once(crash, true, None, Duration::from_secs(60), &mut |_| {}).outcome, Outcome::Failed("signal 11 (SIGSEGV)".into()));
    }
}
