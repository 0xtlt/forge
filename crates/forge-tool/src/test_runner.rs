//! `forge test --fast`: run every test in its own process in parallel via a worker pool.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::child;

/// Exit code when tests fail (101 is reserved for build failure).
pub const FAILED_CODE: i32 = 100;

const TIMEOUT_GRACE: Duration = Duration::from_millis(500);
const LEAK_GRACE: Duration = Duration::from_millis(200);
const LIST_TIMEOUT: Duration = Duration::from_secs(if cfg!(test) { 2 } else { 60 });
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
    Skip,
    Only,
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
    pub filters: Vec<String>,
    pub skips: Vec<String>,
    pub exact: bool,
    pub ignored: Ignored,
    pub list: bool,
    pub no_capture: bool,
    pub cargo: Vec<String>,
    pub harness: Vec<String>,
    pub whole_args: Vec<String>,
    pub toolchain: Option<String>,
    pub no_run: bool,
    pub doc: bool,
    pub help: bool,
}

const CARGO_VALUES: &[&str] = &[
    "-p", "--package", "--exclude", "--bin", "--example", "--test", "--bench", "-F", "--features", "--profile", "--target", "--target-dir", "-m", "--manifest-path", "--color", "--config",
    "-Z", "-C", "--lockfile-path", "--jobs", "--power", "--explain",
];

const HARNESS_VALUES: &[&str] = &["--color", "--format", "--logfile", "-Z", "--shuffle-seed"];

fn seconds(flag: &str, text: &str) -> Result<Duration, String> {
    text.parse::<f64>().ok().and_then(|s| Duration::try_from_secs_f64(s).ok()).ok_or_else(|| format!("{flag}: `{text}` is not a valid duration in seconds"))
}

fn number<T: std::str::FromStr>(flag: &str, text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{flag}: `{text}` is not a number"))
}

fn next_val(args: &[String], i: &mut usize, flag: &str, attached: Option<&str>) -> Result<String, String> {
    if let Some(value) = attached {
        return Ok(value.to_string());
    }
    *i += 1;
    args.get(*i - 1).cloned().ok_or_else(|| format!("{flag} needs a value"))
}

fn expand_short_options(args: &[String]) -> Vec<String> {
    crate::util::expand_short_options(args, &['q', 'v', 'r', 'h'], &['j', 'p', 'F', 'm', 'Z', 'C'])
}

/// Split `forge <args>` into runner, cargo, and test-harness options.
pub fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        jobs: None, retries: 0, timeout: None, slow: Duration::from_secs(60), fail_fast: true,
        junit: None, filters: Vec::new(), skips: Vec::new(), exact: false, ignored: Ignored::Skip,
        list: false, no_capture: false, cargo: Vec::new(), harness: Vec::new(), whole_args: Vec::new(),
        toolchain: None, no_run: false, doc: false, help: false,
    };
    let expanded = expand_short_options(args);
    let args = expanded.as_slice();
    let (mut subcommand, mut i) = (false, 0);
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--" {
            break;
        }
        let (flag, attached) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v)),
            _ => (arg, None),
        };
        let first = i == 1;
        if attached.is_some()
            && matches!(flag, "--fast" | "--fail-fast" | "--no-fail-fast" | "--ignored" | "--include-ignored" | "--list" | "--no-capture" | "--nocapture" | "-h" | "--help")
        {
            return Err(format!("{flag} does not take a value"));
        }
        match flag {
            "--fast" => {}
            "-j" | "--test-threads" => o.jobs = Some(number(flag, &next_val(args, &mut i, flag, attached)?)?),
            "--build-jobs" => o.cargo.extend(["--jobs".to_string(), next_val(args, &mut i, flag, attached)?]),
            "--retries" => o.retries = number(flag, &next_val(args, &mut i, flag, attached)?)?,
            "--timeout" => o.timeout = Some(seconds(flag, &next_val(args, &mut i, flag, attached)?)?),
            "--slow" => o.slow = seconds(flag, &next_val(args, &mut i, flag, attached)?)?,
            "--fail-fast" => o.fail_fast = true,
            "--no-fail-fast" => o.fail_fast = false,
            "--junit" => o.junit = Some(PathBuf::from(next_val(args, &mut i, flag, attached)?)),
            "--filter" => o.filters.push(next_val(args, &mut i, flag, attached)?),
            "--ignored" => o.ignored = Ignored::Only,
            "--include-ignored" => o.ignored = Ignored::Include,
            "--list" => o.list = true,
            "--no-capture" | "--nocapture" => o.no_capture = true,
            "-h" | "--help" => o.help = true,
            "--message-format" => drop(next_val(args, &mut i, flag, attached)?),
            _ if arg.len() > 2 && arg.starts_with("-j") && arg[2..].bytes().all(|b| b.is_ascii_digit()) => o.jobs = Some(number("-j", &arg[2..])?),
            _ if first && arg.len() > 1 && arg.starts_with('+') => {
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
                    o.cargo.push(next_val(args, &mut i, flag, None)?);
                }
            }
        }
    }
    // Preserve raw arguments after `--` for `harness = false` binaries before parsing libtest flags.
    o.whole_args.clone_from(&o.filters);
    match o.ignored {
        Ignored::Skip => {}
        Ignored::Only => o.whole_args.push("--ignored".into()),
        Ignored::Include => o.whole_args.push("--include-ignored".into()),
    }
    o.whole_args.extend_from_slice(&args[i..]);
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        let (flag, attached) = arg.split_once('=').map_or((arg, None), |(f, v)| (f, Some(v)));
        if attached.is_some() && matches!(flag, "--exact" | "--ignored" | "--include-ignored" | "--list" | "--nocapture" | "--no-capture" | "--show-output" | "-q" | "--quiet") {
            return Err(format!("{flag} does not take a value"));
        }
        match flag {
            "--exact" => o.exact = true,
            "--skip" => o.skips.push(next_val(args, &mut i, flag, attached)?),
            "--ignored" => o.ignored = Ignored::Only,
            "--include-ignored" => o.ignored = Ignored::Include,
            "--list" => o.list = true,
            "--nocapture" | "--no-capture" => o.no_capture = true,
            "--test-threads" => o.jobs = Some(number(flag, &next_val(args, &mut i, flag, attached)?)?),
            "--show-output" | "-q" | "--quiet" => {}
            _ if !arg.starts_with('-') => o.filters.push(arg.to_string()),
            _ => {
                o.harness.push(arg.to_string());
                if attached.is_none() && HARNESS_VALUES.contains(&arg) {
                    o.harness.push(next_val(args, &mut i, flag, None)?);
                }
            }
        }
    }
    if o.jobs == Some(0) {
        return Err("-j: at least one test must run at a time".into());
    }
    Ok(o)
}

pub fn wanted(args: &[String]) -> bool {
    args.iter().take_while(|a| *a != "--").any(|a| a == "--fast") && matches!(crate::front::parse_cargo_args(args).subcommand.as_deref(), Some("test" | "t"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binary {
    pub id: String,
    pub manifest: PathBuf,
    pub exe: PathBuf,
    pub proc_macro: bool,
    pub custom_harness: bool,
    pub cwd: PathBuf,
    pub env: Vec<(OsString, OsString)>,
    pub runner: Vec<String>,
}

impl Binary {
    fn command(&self) -> Command {
        let mut cmd = match self.runner.split_first() {
            Some((program, args)) => {
                let mut cmd = Command::new(program);
                cmd.args(args).arg(&self.exe);
                cmd
            }
            None => Command::new(&self.exe),
        };
        cmd.current_dir(&self.cwd).envs(self.env.iter().map(|(k, v)| (k, v)));
        cmd
    }

    fn target_dir(&self) -> Option<PathBuf> {
        self.exe.ancestors().skip(1).find(|dir| dir.join("CACHEDIR.TAG").is_file()).map(Path::to_path_buf)
    }
}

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

fn profile_dir_of_out_dir(out_dir: &Path) -> Option<PathBuf> {
    if !out_dir.ends_with("out") {
        return None;
    }
    [2, 3].into_iter().filter_map(|n| out_dir.ancestors().nth(n)).find(|p| p.ends_with("build")).and_then(Path::parent).map(Path::to_path_buf)
}

fn profile_dir_of_exe(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    if dir.ends_with("out") {
        profile_dir_of_out_dir(dir)
    } else {
        dir.parent().filter(|_| dir.ends_with("deps") || dir.ends_with("examples")).map(Path::to_path_buf)
    }
}

fn target_has_custom_harness(doc: Option<&toml_edit::Document<String>>, kind: &str, name: &str) -> bool {
    let Some(doc) = doc else { return false };
    if matches!(kind, "lib" | "proc-macro") {
        return doc.get("lib").and_then(|t| t.get("harness")).and_then(|h| h.as_bool()) == Some(false);
    }
    matches!(kind, "bin" | "test" | "bench" | "example")
        && doc
            .get(kind)
            .and_then(|t| t.as_array_of_tables())
            .into_iter()
            .flatten()
            .any(|t| t.get("name").and_then(|n| n.as_str()) == Some(name) && t.get("harness").and_then(|h| h.as_bool()) == Some(false))
}

/// Extract test binaries and build-script / `CARGO_BIN_EXE_*` env from Cargo JSON messages, sorted by id.
pub fn parse_artifacts(stdout: &str) -> Vec<Binary> {
    let messages: Vec<serde_json::Value> = stdout.lines().filter(|l| l.starts_with('{')).filter_map(|l| serde_json::from_str(l).ok()).collect();
    // Key build-script env and bin paths by `(package_id, profile_dir)` to isolate host vs target builds.
    let mut script_env: HashMap<(String, Option<PathBuf>), Vec<(OsString, OsString)>> = HashMap::new();
    let mut bin_exes: HashMap<(String, Option<PathBuf>), BTreeMap<OsString, OsString>> = HashMap::new();
    for message in &messages {
        if message["reason"] == "compiler-artifact"
            && message["profile"]["test"] == false
            && message["target"]["kind"].as_array().is_some_and(|kinds| kinds.iter().any(|k| k == "bin"))
            && let (Some(package_id), Some(name), Some(exe)) = (message["package_id"].as_str(), message["target"]["name"].as_str(), message["executable"].as_str())
        {
            let exe = Path::new(exe);
            let profile_dir = profile_dir_of_exe(exe).or_else(|| exe.parent().map(Path::to_path_buf));
            bin_exes.entry((package_id.to_string(), profile_dir)).or_default().insert(format!("CARGO_BIN_EXE_{name}").into(), exe.into());
        } else if message["reason"] == "build-script-executed"
            && let Some(package_id) = message["package_id"].as_str()
        {
            let out_dir = message["out_dir"].as_str();
            let profile_dir = out_dir.map(Path::new).and_then(profile_dir_of_out_dir);
            let vars = script_env.entry((package_id.to_string(), profile_dir)).or_default();
            if let Some(out_dir) = out_dir {
                vars.push(("OUT_DIR".into(), out_dir.into()));
            }
            for pair in message["env"].as_array().into_iter().flatten() {
                if let (Some(k), Some(v)) = (pair[0].as_str(), pair[1].as_str()) {
                    vars.push((k.into(), v.into()));
                }
            }
        }
    }
    let mut manifests: HashMap<PathBuf, Option<toml_edit::Document<String>>> = HashMap::new();
    let mut binaries: Vec<Binary> = Vec::new();
    for message in &messages {
        if message["reason"] != "compiler-artifact" || message["profile"]["test"] != true {
            continue;
        }
        let Some(exe) = message["executable"].as_str().map(PathBuf::from) else { continue };
        if binaries.iter().any(|b| b.exe == exe) {
            continue;
        }
        let package_id = message["package_id"].as_str().unwrap_or("");
        let (package, version) = package_of(package_id);
        let name = message["target"]["name"].as_str().unwrap_or("");
        let kind = message["target"]["kind"][0].as_str().unwrap_or("");
        let id = match kind {
            "test" => format!("{package}::{name}"),
            "bin" | "example" | "bench" => format!("{package}::{kind}/{name}"),
            _ => package.clone(),
        };
        let manifest = Path::new(message["manifest_path"].as_str().unwrap_or(""));
        let doc = if manifest.as_os_str().is_empty() {
            None
        } else {
            manifests
                .entry(manifest.to_path_buf())
                .or_insert_with(|| std::fs::read_to_string(manifest).ok().and_then(|s| toml_edit::Document::parse(s).ok()))
                .as_ref()
        };
        let custom_harness = target_has_custom_harness(doc, kind, name);
        let cwd = manifest.parent().filter(|dir| dir.is_dir()).map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let core = version.split('+').next().unwrap_or("");
        let (numbers, pre) = core.split_once('-').unwrap_or((core, ""));
        let mut parts = numbers.splitn(3, '.');
        let profile_dir = profile_dir_of_exe(&exe);
        // Apply build-script env before Cargo's own vars so scripts cannot override them.
        let mut env: Vec<(OsString, OsString)> = script_env
            .get(&(package_id.to_string(), profile_dir.clone()))
            .or_else(|| script_env.get(&(package_id.to_string(), None)))
            .into_iter()
            .flatten()
            .cloned()
            .collect();
        if matches!(kind, "test" | "bench") {
            env.extend(bin_exes.get(&(package_id.to_string(), profile_dir)).into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())));
        }
        env.extend([
            ("CARGO_MANIFEST_DIR".into(), cwd.clone().into_os_string()),
            ("CARGO_PKG_NAME".into(), package.into()),
            ("CARGO_PKG_VERSION_MAJOR".into(), parts.next().unwrap_or("").into()),
            ("CARGO_PKG_VERSION_MINOR".into(), parts.next().unwrap_or("").into()),
            ("CARGO_PKG_VERSION_PATCH".into(), parts.next().unwrap_or("").into()),
            ("CARGO_PKG_VERSION_PRE".into(), pre.into()),
            ("CARGO_PKG_VERSION".into(), version.into()),
        ]);
        if !manifest.as_os_str().is_empty() {
            env.push(("CARGO_MANIFEST_PATH".into(), manifest.as_os_str().to_owned()));
        }
        binaries.push(Binary { id, manifest: manifest.to_path_buf(), exe, proc_macro: kind == "proc-macro", custom_harness, cwd, env, runner: Vec::new() });
    }
    binaries.sort_by(|a, b| (&a.id, &a.exe).cmp(&(&b.id, &b.exe)));
    binaries
}

/// Library search directories reported by build scripts, deduplicated in order.
pub fn parse_linked_paths(stdout: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for line in stdout.lines().filter(|l| l.starts_with('{')) {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        if message["reason"] != "build-script-executed" {
            continue;
        }
        for path in message["linked_paths"].as_array().into_iter().flatten().filter_map(|p| p.as_str()) {
            let path = match path.split_once('=') {
                Some(("native" | "crate" | "dependency" | "framework" | "all", p)) => p,
                _ => path,
            };
            if !paths.iter().any(|p| p == Path::new(path)) {
                paths.push(PathBuf::from(path));
            }
        }
    }
    paths
}

fn target_name(target: &str) -> &str {
    if target.ends_with(".json") { Path::new(target).file_stem().and_then(OsStr::to_str).unwrap_or(target) } else { target }
}

fn triple_of<'a>(binary: &Binary, targets: &'a [String], host: &'a str) -> &'a str {
    if binary.proc_macro || targets.is_empty() {
        return host;
    }
    let triple = profile_dir_of_exe(&binary.exe).and_then(|p| p.parent()?.file_name().map(OsStr::to_os_string));
    targets.iter().map(|t| target_name(t)).find(|name| triple.as_deref() == Some(OsStr::new(name))).unwrap_or(host)
}

/// Build the platform dynamic library search path matching Cargo (filtering `linked` to `target_dir`).
fn library_path(binary: &Binary, target_dir: Option<&Path>, linked: &[PathBuf], sysroot: Option<&Path>, triple: &str) -> (&'static str, OsString) {
    let var = if cfg!(windows) { "PATH" } else if cfg!(target_os = "macos") { "DYLD_FALLBACK_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
    let mut dirs: Vec<PathBuf> = target_dir.into_iter().flat_map(|td| linked.iter().filter(move |d| d.starts_with(td)).cloned()).collect();
    dirs.extend(binary.exe.parent().map(Path::to_path_buf));
    if let Some((target_dir, mut below)) = target_dir.and_then(|td| Some((td, binary.exe.strip_prefix(td).ok()?.components())))
        && let Some(first) = below.next()
    {
        let mut root = target_dir.join(first);
        if first.as_os_str() == triple {
            root.extend(below.next());
        }
        if binary.exe.starts_with(root.join("examples")) {
            dirs.push(root.join("deps"));
        }
        dirs.push(root);
    }
    if let Some(sysroot) = sysroot {
        dirs.push(sysroot.join("lib/rustlib").join(triple).join("lib"));
        dirs.push(sysroot.join(if cfg!(windows) { "bin" } else { "lib" }));
    }
    match std::env::var_os(var) {
        Some(current) => dirs.extend(std::env::split_paths(&current)),
        None if cfg!(target_os = "macos") => {
            dirs.extend(std::env::home_dir().map(|home| home.join("lib")));
            dirs.extend(["/usr/local/lib", "/usr/lib"].map(PathBuf::from));
        }
        None => {}
    }
    let mut seen = HashSet::new();
    dirs.retain(|dir| seen.insert(dir.clone()));
    (var, std::env::join_paths(dirs).unwrap_or_default())
}

fn parse_list_summary(line: &str) -> Option<(usize, usize)> {
    let count = |text: &str, word: &str| {
        let (number, name) = text.split_once(' ')?;
        (name == word || name.strip_suffix('s') == Some(word)).then(|| number.parse::<usize>().ok())?
    };
    let (tests, benchmarks) = line.split_once(", ")?;
    Some((count(tests, "test")?, count(benchmarks, "benchmark")?))
}

#[derive(Debug, PartialEq, Eq)]
pub struct Listed {
    pub tests: Vec<String>,
    pub counted: bool,
}

/// Parse libtest `--list` output; returns `None` if the binary did not emit standard harness output.
pub fn parse_list(output: &str) -> Option<Listed> {
    let (mut tests, mut benchmarks, mut summary) = (Vec::new(), 0, None);
    for line in output.lines().map(|l| l.trim_end_matches('\r')).filter(|l| !l.is_empty()) {
        if summary.is_some() {
            return None;
        } else if let Some(name) = line.strip_suffix(": test") {
            tests.push(name.to_string());
        } else if let Some(name) = line.strip_suffix(": benchmark") {
            tests.push(name.to_string());
            benchmarks += 1;
        } else {
            summary = Some(parse_list_summary(line)?);
        }
    }
    if summary.is_some_and(|counts| counts != (tests.len() - benchmarks, benchmarks)) {
        return None;
    }
    Some(Listed { tests, counted: summary.is_some() })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    pub binary: usize,
    pub name: String,
    pub ignored: bool,
    pub whole: bool,
}

enum Discovery {
    Tests(Vec<(String, bool)>),
    CustomHarness(String),
    Failed(String),
}

/// Discover tests in `binary`, distinguishing `harness = false` fallbacks from hard discovery failures.
fn list_tests(binary: &Binary) -> Discovery {
    let list = |options: &[&str]| -> Result<Listed, Discovery> {
        let asked = format!("`--list{}`", options.iter().map(|o| format!(" {o}")).collect::<String>());
        let mut cmd = binary.command();
        cmd.arg("--list").args(options);
        let group = start(cmd, Capture::Apart).map_err(|e| if binary.runner.is_empty() { Discovery::Failed(e) } else { Discovery::CustomHarness(e) })?;
        let ended = group.wait(Some(LIST_TIMEOUT), LIST_TIMEOUT, &mut |_| {});
        match ended.status {
            _ if ended.timed_out && binary.custom_harness => Err(Discovery::CustomHarness(format!("{asked} did not end in {}s", LIST_TIMEOUT.as_secs()))),
            _ if ended.timed_out => Err(Discovery::Failed(format!("{asked} did not end in {}s", LIST_TIMEOUT.as_secs()))),
            _ if ended.interrupted => Err(Discovery::Failed("interrupted".to_string())),
            Some(status) if status.success() => parse_list(&String::from_utf8_lossy(&ended.output))
                .ok_or_else(|| Discovery::CustomHarness(format!("{asked} did not print a list of tests"))),
            Some(status) => Err(Discovery::CustomHarness(format!("{asked} ended with {}: {}", describe(status), String::from_utf8_lossy(&ended.errors).trim()))),
            None => Err(Discovery::Failed(format!("{asked}: its exit status was lost"))),
        }
    };
    let run = || -> Result<Vec<(String, bool)>, Discovery> {
        let all = list(&["--format", "terse"])?;
        if all.tests.is_empty() && !all.counted {
            // Distinguish an empty standard harness from a program that silently ignores `--list`.
            return if list(&[])?.counted { Ok(Vec::new()) } else { Err(Discovery::CustomHarness("`--list` did not print a list of tests".into())) };
        }
        let ignored: HashSet<String> = list(&["--format", "terse", "--ignored"])?.tests.into_iter().collect();
        Ok(all.tests.into_iter().map(|name| { let ig = ignored.contains(&name); (name, ig) }).collect())
    };
    match run() {
        Ok(tests) => Discovery::Tests(tests),
        Err(d) => d,
    }
}

fn selected(name: &str, ignored: bool, opts: &Options) -> bool {
    let matches = |pattern: &String| if opts.exact { name == pattern } else { name.contains(pattern.as_str()) };
    let mode = match opts.ignored { Ignored::Skip => !ignored, Ignored::Only => ignored, Ignored::Include => true };
    mode && (opts.filters.is_empty() || opts.filters.iter().any(matches)) && !opts.skips.iter().any(matches)
}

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
            for (index, result) in worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)) {
                results[index] = Some(result);
            }
        }
    });
    results.into_iter().flatten().collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    Failed(String),
    TimedOut,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attempt {
    pub outcome: Outcome,
    pub duration: Duration,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Capture {
    No,
    Together,
    Apart,
}

struct Running {
    group: child::Group,
    start: Instant,
    outputs: mpsc::Receiver<(usize, Vec<u8>)>,
    pipes: usize,
}

struct Ended {
    status: Option<ExitStatus>,
    timed_out: bool,
    interrupted: bool,
    duration: Duration,
    output: Vec<u8>,
    errors: Vec<u8>,
}

fn start(mut cmd: Command, capture: Capture) -> Result<Running, String> {
    let start = Instant::now();
    cmd.stdin(Stdio::null());
    let mut readers = Vec::new();
    let pipes = || std::io::pipe().map_err(|e| format!("cannot create a pipe: {e}"));
    match capture {
        Capture::No => {}
        Capture::Together => {
            let (reader, writer) = pipes()?;
            cmd.stdout(writer.try_clone().map_err(|e| format!("cannot create a pipe: {e}"))?).stderr(writer);
            readers.push(reader);
        }
        Capture::Apart => {
            let ((out_reader, out), (err_reader, err)) = (pipes()?, pipes()?);
            cmd.stdout(out).stderr(err);
            readers.extend([out_reader, err_reader]);
        }
    }
    let spawned = child::Group::spawn(&mut cmd);
    drop(cmd); // Close parent pipe write ends so readers observe EOF.
    let group = spawned.map_err(|e| format!("cannot start: {e}"))?;
    let (sender, outputs) = mpsc::channel();
    let pipes = readers.len();
    for (index, mut reader) in readers.into_iter().enumerate() {
        let sender = sender.clone();
        std::thread::spawn(move || {
            let mut output = Vec::new();
            let _ = reader.read_to_end(&mut output);
            let _ = sender.send((index, output));
        });
    }
    Ok(Running { group, start, outputs, pipes })
}

impl Running {
    /// Wait for the leader to exit or kill the process group on timeout/interrupt, reaping leaked descendants.
    fn wait(mut self, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Ended {
        let mut outputs: [Option<Vec<u8>>; 2] = [None, None];
        let (mut missing, mut slow_due, mut pause) = (self.pipes, Some(slow_after), Duration::from_micros(100));
        let (mut timed_out, mut interrupted) = (false, false);
        while !self.group.leader_exited() {
            let elapsed = self.start.elapsed();
            interrupted = child::interrupted();
            timed_out = !interrupted && timeout.is_some_and(|limit| elapsed >= limit);
            if interrupted || timed_out {
                let _ = self.group.stop(TIMEOUT_GRACE);
                break;
            }
            if slow_due.is_some_and(|due| elapsed >= due) {
                slow_due = None;
                slow(elapsed);
            }
            let next = [timeout, slow_due].into_iter().flatten().map(|at| at.saturating_sub(elapsed)).min();
            let wait = next.map_or(Duration::from_millis(50), |n| n.min(Duration::from_millis(50)));
            if missing > 0 {
                match self.outputs.recv_timeout(wait) {
                    Ok((index, bytes)) => { outputs[index] = Some(bytes); missing -= 1; }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => missing = 0,
                }
            } else {
                std::thread::sleep(pause.min(wait));
                pause = (pause * 2).min(Duration::from_millis(5));
            }
        }
        let duration = self.start.elapsed();
        let mut receive = |missing: &mut usize, patience: Duration| {
            let deadline = Instant::now() + patience;
            while *missing > 0 {
                match self.outputs.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                    Ok((index, bytes)) => { outputs[index] = Some(bytes); *missing -= 1; }
                    Err(_) => break,
                }
            }
        };
        receive(&mut missing, LEAK_GRACE);
        // Kill even quiet leaked children after the test leader exits.
        let status = if timed_out || interrupted { None } else { self.group.stop(LEAK_GRACE).ok() };
        receive(&mut missing, Duration::from_secs(2));
        let [output, errors] = outputs.map(Option::unwrap_or_default);
        Ended { status, timed_out, interrupted, duration, output, errors }
    }

    fn attempt(self, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Attempt {
        let ended = self.wait(timeout, slow_after, slow);
        let outcome = match ended.status {
            _ if ended.timed_out => Outcome::TimedOut,
            _ if ended.interrupted => Outcome::Failed("interrupted".to_string()),
            Some(status) if status.success() => Outcome::Passed,
            Some(status) => Outcome::Failed(describe(status)),
            None => Outcome::Failed("its exit status was lost".to_string()),
        };
        Attempt { outcome, duration: ended.duration, output: ended.output }
    }
}

fn finish(started: Result<Running, String>, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Attempt {
    match started {
        Ok(running) => running.attempt(timeout, slow_after, slow),
        Err(why) => Attempt { outcome: Outcome::Failed(why), duration: Duration::ZERO, output: Vec::new() },
    }
}

#[derive(Debug)]
pub enum Event {
    Slow(usize, Duration),
    Ran { case: usize, run: u32, attempt: Attempt, retrying: bool },
}

fn test_command(binary: &Binary, case: &Case, opts: &Options) -> Command {
    let mut cmd = binary.command();
    if case.whole {
        cmd.args(&opts.whole_args);
        return cmd;
    }
    cmd.args(["--exact", &case.name, "--nocapture"]);
    if case.ignored {
        cmd.arg("--ignored");
    }
    cmd.args(&opts.harness);
    cmd
}

/// Run `cases` across `jobs` worker threads, streaming events to `report` on the caller thread.
pub fn execute(binaries: &[Binary], cases: &[Case], opts: &Options, jobs: usize, report: &mut dyn FnMut(&Event)) -> Vec<Vec<Attempt>> {
    let next = AtomicUsize::new(0);
    // Serialize test/retry spawns with `--fail-fast` stop so nothing starts after the first final failure.
    let stopped = Mutex::new(false);
    let mut runs: Vec<Vec<Attempt>> = cases.iter().map(|_| Vec::new()).collect();
    let (events, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, cases.len().max(1)) {
            let events = events.clone();
            let (next, stopped) = (&next, &stopped);
            scope.spawn(move || {
                let capture = if opts.no_capture { Capture::No } else { Capture::Together };
                let begin = |case: &Case| start(test_command(&binaries[case.binary], case, opts), capture);
                loop {
                    let (index, case, mut started) = {
                        let stopped = stopped.lock().unwrap_or_else(PoisonError::into_inner);
                        if *stopped || child::interrupted() {
                            return;
                        }
                        let index = next.fetch_add(1, Ordering::SeqCst);
                        let Some(case) = cases.get(index) else { return };
                        (index, case, begin(case))
                    };
                    for run in 0..=opts.retries {
                        let attempt = finish(started, opts.timeout, opts.slow, &mut |elapsed| drop(events.send(Event::Slow(index, elapsed))));
                        if child::interrupted() {
                            return;
                        }
                        let again = if attempt.outcome == Outcome::Passed {
                            None
                        } else {
                            let mut stopped = stopped.lock().unwrap_or_else(PoisonError::into_inner);
                            if run < opts.retries && !*stopped {
                                Some(begin(case))
                            } else {
                                *stopped |= opts.fail_fast;
                                None
                            }
                        };
                        let _ = events.send(Event::Ran { case: index, run: run + 1, attempt, retrying: again.is_some() });
                        match again {
                            Some(retry) => started = retry,
                            None => break,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Passed,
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

struct Printer {
    color: bool,
}

impl Printer {
    fn new() -> Printer {
        Printer { color: std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none() }
    }

    fn line(&self, label: &str, color: &str, time: &str, what: &str) {
        let padded = format!("{label:>12}");
        if self.color {
            eprintln!("\x1b[{color}m{padded}\x1b[0m {time}{what}");
        } else {
            eprintln!("{padded} {time}{what}");
        }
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

fn failure_text(what: &str, attempt: &Attempt) -> String {
    let why = match &attempt.outcome {
        Outcome::Failed(why) => why.as_str(),
        Outcome::TimedOut => "timed out",
        Outcome::Passed => "passed",
    };
    let output = String::from_utf8_lossy(&attempt.output);
    let output = output.trim_start_matches(['\r', '\n']);
    let newline = if output.is_empty() || output.ends_with('\n') { "" } else { "\n" };
    format!("--- {what}: {why} ---\n{output}{newline}---")
}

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
                Verdict::Flaky => { tally.passed += 1; tally.flaky += 1; }
                Verdict::Failed => tally.failed += 1,
                Verdict::TimedOut => { tally.failed += 1; tally.timed_out += 1; }
                Verdict::NotRun => tally.not_run += 1,
            }
        }
        tally
    }

    pub fn summary(&self, skipped: usize) -> String {
        let run = self.passed + self.failed;
        let mut text = format!("{run} test{} run: {} passed", if run == 1 { "" } else { "s" }, self.passed);
        if self.flaky > 0 { text += &format!(" ({} flaky)", self.flaky); }
        if self.failed > 0 { text += &format!(", {} failed", self.failed); }
        if self.timed_out > 0 { text += &format!(" ({} timed out)", self.timed_out); }
        if self.not_run > 0 { text += &format!(", {} not run", self.not_run); }
        if skipped > 0 { text += &format!(", {skipped} skipped"); }
        text
    }
}

fn xml_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => {
                if chars.next_if_eq(&'[').is_some() {
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) { break; }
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
    let (mut suites, mut tests, mut failures) = (String::new(), 0, 0);
    for (index, binary) in binaries.iter().enumerate() {
        let (mut body, mut suite_tests, mut suite_failures, mut suite_skipped, mut suite_time) = (String::new(), 0, 0, 0, Duration::ZERO);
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

fn compile(opts: &Options) -> Result<String, i32> {
    let run = || -> std::io::Result<(ExitStatus, String)> {
        let mut child = Command::new(std::env::current_exe()?)
            .args(&opts.cargo)
            .args(["--no-run", "--message-format=json-render-diagnostics"])
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdout = Vec::new();
        if let Some(mut pipe) = child.stdout.take() {
            pipe.read_to_end(&mut stdout)?;
        }
        Ok((child.wait()?, String::from_utf8_lossy(&stdout).into_owned()))
    };
    match run() {
        Ok((status, stdout)) if status.success() => Ok(stdout),
        Ok((status, _)) => Err(status.code().unwrap_or(101)),
        Err(e) => { eprintln!("forge test --fast: cannot build the tests: {e}"); Err(101) }
    }
}

pub fn run(args: &[String]) -> i32 {
    let opts = match parse(args) {
        Ok(opts) => opts,
        Err(e) => { eprintln!("forge test --fast: {e}"); return 2; }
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
        return crate::front::cargo(&opts.cargo);
    }
    let parsed = crate::front::parse_cargo_args(&opts.cargo);
    let cwd = crate::front::invocation_dir(&parsed);
    let start = Instant::now();
    let (built, toolchain) = std::thread::scope(|scope| {
        let toolchain = scope.spawn(|| crate::front::find_toolchain_in(opts.toolchain.as_deref(), &cwd).ok());
        (compile(&opts), toolchain.join().ok().flatten())
    });
    let (mut binaries, linked) = match built {
        Ok(stdout) => (parse_artifacts(&stdout), parse_linked_paths(&stdout)),
        Err(code) => return code,
    };
    let targets = toolchain.as_ref().map_or_else(|| parsed.targets.clone(), |tc| crate::front::build_targets(&parsed, tc));
    let host = toolchain.as_ref().map_or("", |tc| tc.host());
    let mut runners: HashMap<&str, Vec<String>> = HashMap::new();
    let config_env: Vec<(OsString, OsString)> = match crate::front::config_env(&parsed, toolchain.as_ref()) {
        Ok(vars) => vars.into_iter().filter(|(name, _, force)| *force || std::env::var_os(name).is_none()).map(|(name, value, _)| (name.into(), value.into())).collect(),
        Err(e) => {
            eprintln!("forge test --fast: cannot read cargo's [env], tests run without it: {e}");
            Vec::new()
        }
    };
    let mut package_env = HashMap::new();
    for binary in &mut binaries {
        binary.env.splice(0..0, config_env.iter().cloned());
        if let Some(tc) = &toolchain {
            binary.env.push(("CARGO".into(), tc.cargo_path().as_os_str().to_owned()));
            if !package_env.contains_key(&binary.manifest) {
                package_env.extend(crate::front::package_env(&parsed, tc, &binary.manifest));
            }
            let vars = package_env.entry(binary.manifest.clone()).or_default();
            binary.env.extend(vars.iter().map(|(k, v)| (k.into(), v.into())));
        }
        let triple = triple_of(binary, &targets, host);
        let (var, value) = library_path(binary, binary.target_dir().as_deref(), &linked, toolchain.as_ref().map(|tc| tc.sysroot()), triple);
        binary.env.push((var.into(), value));
        binary.runner = runners
            .entry(triple)
            .or_insert_with(|| match crate::front::target_runner(&parsed, toolchain.as_ref(), triple) {
                Ok(runner) => runner.unwrap_or_default(),
                Err(e) => {
                    eprintln!("forge test --fast: cannot read the runner of {triple}, its tests run without one: {e}");
                    Vec::new()
                }
            })
            .clone();
    }
    let printer = Printer::new();
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let jobs = if opts.no_capture { 1 } else { opts.jobs.unwrap_or(cores) };
    child::catch_interrupts();
    child::set_busy(true);

    let (mut cases, mut skipped, mut discovery_failed) = (Vec::new(), Vec::new(), false);
    for (index, listed) in parallel(&binaries, opts.jobs.unwrap_or(cores), list_tests).into_iter().enumerate() {
        match listed {
            Discovery::Tests(tests) => {
                for (name, ignored) in tests {
                    if selected(&name, ignored, &opts) {
                        cases.push(Case { binary: index, name, ignored, whole: false });
                    } else {
                        skipped.push((index, name));
                    }
                }
            }
            Discovery::CustomHarness(e) => {
                eprintln!("forge test --fast: {} is run as one test, it does not list its own: {e}", binaries[index].id);
                cases.push(Case { binary: index, name: WHOLE.to_string(), ignored: false, whole: true });
            }
            Discovery::Failed(e) => {
                if !child::interrupted() {
                    eprintln!("forge test --fast: failed to list tests in {}: {e}", binaries[index].id);
                }
                discovery_failed = true;
            }
        }
    }
    if child::interrupted() {
        return child::interrupted_code();
    }
    if discovery_failed {
        return 101;
    }
    let name = |case: &Case| format!("{} {}", binaries[case.binary].id, case.name);
    if opts.list {
        for case in &cases {
            println!("{}", name(case));
        }
        return 0;
    }
    let mut starting = format!(
        "{} test{} in {} binar{}",
        cases.len(),
        if cases.len() == 1 { "" } else { "s" },
        binaries.len(),
        if binaries.len() == 1 { "y" } else { "ies" }
    );
    if !skipped.is_empty() {
        starting += &format!(" ({} skipped)", skipped.len());
    }
    printer.line("Starting", GREEN, "", &format!("{starting}, {jobs} at a time"));

    let (run_start, mut slow) = (Instant::now(), HashSet::new());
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
    let mut summary = tally.summary(skipped.len());
    if !slow.is_empty() {
        summary += &format!(", {} slow", slow.len());
    }
    printer.line("Summary", if tally.failed > 0 { RED } else { GREEN }, &bracket(run_start.elapsed()), &summary);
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
    if child::interrupted() { child::interrupted_code() } else if tally.failed > 0 { FAILED_CODE } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    fn args(list: &[&str]) -> Vec<String> { list.iter().map(|s| s.to_string()).collect() }
    fn options(list: &[&str]) -> Options { parse(&args(list)).unwrap() }
    fn binary_at(exe: &str) -> Binary { Binary { id: "app".into(), manifest: PathBuf::new(), exe: PathBuf::from(exe), proc_macro: false, custom_harness: false, cwd: PathBuf::from("."), env: Vec::new(), runner: Vec::new() } }
    fn attempt(outcome: Outcome, millis: u64, output: &str) -> Attempt { Attempt { outcome, duration: Duration::from_millis(millis), output: output.as_bytes().to_vec() } }
    fn failed() -> Outcome { Outcome::Failed("exit code 101".into()) }
    fn text(a: &Attempt) -> String { String::from_utf8_lossy(&a.output).into_owned() }
    fn verdicts(runs: &[Vec<Attempt>]) -> Vec<Verdict> { runs.iter().map(|r| verdict(r)).collect() }

    #[cfg(unix)]
    fn run_once(cmd: Command) -> Attempt { finish(start(cmd, Capture::Together), None, Duration::from_secs(60), &mut |_| {}) }

    #[cfg(any(unix, windows))]
    fn fs_pid<T: std::str::FromStr>(file: &Path) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(pid) = std::fs::read_to_string(file).ok().and_then(|s| s.trim().parse().ok()) { return pid; }
            assert!(Instant::now() < deadline, "no pid in {}", file.display());
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[cfg(unix)]
    fn assert_pid_dead(pid: i32) {
        assert!((0..1000).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            let dead = unsafe { libc::kill(pid, 0) != 0 };
            dead || std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| s.contains(") Z "))
        }));
    }

    #[test]
    fn cli_parsing_short_clusters_validation_and_wanted() {
        let o = options(&["test", "--fast"]);
        assert_eq!(o.cargo, ["test"]);
        assert_eq!((o.jobs, o.retries, o.timeout, o.fail_fast, o.ignored, o.list, o.no_capture), (None, 0, None, true, Ignored::Skip, false, false));
        assert!(o.filters.is_empty() && o.harness.is_empty() && o.junit.is_none() && !o.no_run && !o.doc);

        let o = options(&["+nightly", "--color", "always", "test", "--fast", "-j", "4", "--retries=2", "--timeout", "1.5", "--no-fail-fast", "--junit", "out/report.xml", "--filter", "parse", "--include-ignored", "-p", "app", "--release", "--features=a,b", "--llvm", "--build-jobs", "3", "adds", "--", "--skip", "slow", "--exact", "other", "--color", "never", "-Zunstable-options"]);
        assert_eq!((o.toolchain.as_deref(), o.jobs, o.retries, o.timeout, o.fail_fast, o.ignored, o.exact, o.junit), (Some("nightly"), Some(4), 2, Some(Duration::from_millis(1500)), false, Ignored::Include, true, Some(PathBuf::from("out/report.xml"))));
        assert_eq!((o.cargo, o.filters, o.skips, o.harness), (args(&["+nightly", "--color", "always", "test", "-p", "app", "--release", "--features=a,b", "--llvm", "--jobs", "3"]), args(&["parse", "adds", "other"]), args(&["slow"]), args(&["--color", "never", "-Zunstable-options"])));

        let o = options(&["test", "--fast", "-m", "../other project/Cargo.toml", "chosen_case"]);
        assert_eq!((o.cargo, o.filters), (args(&["test", "-m", "../other project/Cargo.toml"]), args(&["chosen_case"])));
        let o = options(&["t", "--fast", "--test", "it", "--package", "app", "-j8", "--list", "--no-capture", "--ignored", "--fail-fast", "--message-format", "json"]);
        assert_eq!((o.cargo, o.jobs, o.list, o.no_capture, o.ignored, o.fail_fast, o.filters.is_empty()), (args(&["t", "--test", "it", "--package", "app"]), Some(8), true, true, Ignored::Only, true, true));
        let o = options(&["test", "--fast", "--", "--test-threads=2", "--nocapture", "--ignored", "--show-output", "name"]);
        assert_eq!((o.jobs, o.no_capture, o.ignored, o.filters, o.harness.len()), (Some(2), true, Ignored::Only, args(&["name"]), 0));
        let o = options(&["test", "--fast", "--retries=2", "--filter=adds", "--", "--skip=slow", "--test-threads=3"]);
        assert_eq!((o.retries, o.jobs, o.filters, o.skips), (2, Some(3), args(&["adds"]), args(&["slow"])));
        assert!(options(&["test", "--fast", "--no-run"]).no_run && options(&["test", "--fast", "--doc"]).doc);

        type Cluster<'a> = (&'a [&'a str], &'a [&'a str], &'a [&'a str], Option<usize>);
        let table: &[Cluster] = &[
            (&["-qv"], &["test", "-q", "-v"], &[], None), (&["-qp", "app"], &["test", "-q", "-p", "app"], &[], None),
            (&["-qpapp"], &["test", "-q", "-p", "app"], &[], None), (&["-qp=app"], &["test", "-q", "-p", "app"], &[], None),
            (&["-qF", "serde", "adds"], &["test", "-q", "-F", "serde"], &["adds"], None), (&["-qm", "../app/Cargo.toml"], &["test", "-q", "-m", "../app/Cargo.toml"], &[], None),
            (&["-qj4"], &["test", "-q"], &[], Some(4)), (&["-qj", "4"], &["test", "-q"], &[], Some(4)), (&["-qj=4"], &["test", "-q"], &[], Some(4)),
            (&["-papp"], &["test", "-papp"], &[], None), (&["-pqv"], &["test", "-pqv"], &[], None), (&["-qx"], &["test", "-qx"], &[], None),
        ];
        for (argv, cargo, filters, jobs) in table {
            let mut list = vec!["test", "--fast"];
            list.extend_from_slice(argv);
            let o = options(&list);
            assert_eq!((o.cargo, o.filters, o.jobs), (args(cargo), args(filters), *jobs), "{argv:?}");
        }
        assert_eq!((expand_short_options(&args(&["-qv", "--", "-qv"])), expand_short_options(&args(&["-q", "-", "-pfoo"]))), (args(&["-q", "-v", "--", "-qv"]), args(&["-q", "-", "-pfoo"])));

        for bad in [
            &["-j"][..], &["-j", "many"], &["-j", "0"], &["--timeout", "-1"], &["--retries", "x"], &["-qj"], &["-qF"], &["--timeout", "1e30"], &["--slow", "1e30"],
            &["--fast=false"], &["--fail-fast=false"], &["--no-fail-fast=false"], &["--ignored=false"], &["--include-ignored=false"], &["--list=false"], &["--no-capture=false"], &["--nocapture=false"], &["--help=false"],
            &["--", "--exact=false"], &["--", "--ignored=false"], &["--", "--include-ignored=false"], &["--", "--list=false"], &["--", "--nocapture=false"], &["--", "--show-output=false"], &["--", "-q=false"],
        ] {
            let mut list = vec!["test", "--fast"];
            list.extend_from_slice(bad);
            assert!(parse(&args(&list)).is_err(), "{bad:?}");
        }
        assert!(wanted(&args(&["test", "--fast"])) && wanted(&args(&["+nightly", "--color", "always", "t", "-p", "app", "--fast", "--", "x"])) && !wanted(&args(&["test"])) && !wanted(&args(&["test", "--", "--fast"])) && !wanted(&args(&["build", "--fast"])) && !wanted(&args(&["--fast"])));
    }

    #[test]
    fn artifacts_package_ids_linked_paths_and_lists() {
        for (id, name, ver) in [("path+file:///work/app#0.1.0", "app", "0.1.0"), ("path+file:///work/dir#app@0.2.0", "app", "0.2.0"), ("registry+https://github.com/rust-lang/crates.io-index#serde@1.0.219", "serde", "1.0.219"), ("git+https://github.com/a/tool?branch=main#1.2.3", "tool", "1.2.3"), ("app 0.1.0 (path+file:///work/app)", "app", "0.1.0")] {
            assert_eq!(package_of(id), (name.to_string(), ver.to_string()));
        }
        let dir = PrivateDir::new("runner-artifacts").unwrap();
        let root = dir.path().to_str().unwrap().replace('\\', "/");
        let art = |kind: &str, name: &str, test: bool, exe: Option<&str>| format!(r#"{{"reason":"compiler-artifact","package_id":"path+file://{root}#app@0.3.0","manifest_path":"{root}/Cargo.toml","target":{{"kind":["{kind}"],"name":"{name}"}},"profile":{{"test":{test}}},"executable":{}}}"#, exe.map_or("null".to_string(), |e| format!("\"{e}\"")));
        let stdout = [
            "warning: not json".into(), r#"{"reason":"compiler-message","message":{"rendered":"x"}}"#.into(), r#"{"reason":"build-script-executed","package_id":"x"}"#.into(),
            art("lib", "app", false, None), art("test", "it", true, Some("/t/debug/deps/it-1")), art("lib", "app", true, Some("/t/debug/deps/app-1")),
            art("bin", "app", false, Some("/t/debug/deps/app")), art("bin", "my-app", false, Some("/t/debug/deps/my-app")), art("bin", "app", true, Some("/t/debug/deps/app-2")),
            art("example", "demo", true, Some("/t/debug/deps/demo-1")), art("bench", "speed", true, Some("/t/debug/deps/speed-1")), art("proc-macro", "derive", true, Some("/t/debug/deps/derive-1")),
            art("test", "it", true, Some("/t/debug/deps/it-1")), art("bin", "my-app", false, Some("/t/debug/deps/my-app")),
            format!(r#"{{"reason":"build-script-executed","package_id":"path+file://{root}#app@0.3.0","env":[["FROM_SCRIPT","yes"],["EMPTY",""],["CARGO_PKG_NAME","from-script"],["CARGO_MANIFEST_DIR","from-script"]],"out_dir":"/t/out"}}"#),
            r#"{"reason":"build-script-executed","package_id":"path+file:///other#dep@1.0.0","env":[["OTHER","no"]]}"#.into(), "{not json".into(), r#"{"reason":"build-finished","success":true}"#.into(),
        ].join("\n");
        let binaries = parse_artifacts(&stdout);
        assert!(binaries.iter().all(|b| b.proc_macro == b.exe.ends_with("derive-1")));
        assert_eq!(binaries.iter().map(|b| (b.id.as_str(), b.exe.file_name().unwrap().to_str().unwrap())).collect::<Vec<_>>(), [("app", "app-1"), ("app", "derive-1"), ("app::bench/speed", "speed-1"), ("app::bin/app", "app-2"), ("app::example/demo", "demo-1"), ("app::it", "it-1")]);
        let it = binaries.last().unwrap();
        let env = |n: &str| it.env.iter().rev().find(|(k, _)| k == n).map(|(_, v)| v.to_str().unwrap().to_string());
        assert_eq!((it.cwd.as_path(), env("CARGO_PKG_NAME").as_deref(), env("CARGO_PKG_VERSION").as_deref(), env("CARGO_MANIFEST_DIR"), env("CARGO_MANIFEST_PATH")), (Path::new(&root), Some("app"), Some("0.3.0"), Some(root.clone()), Some(format!("{root}/Cargo.toml"))));
        assert_eq!(["CARGO_PKG_VERSION_MAJOR", "CARGO_PKG_VERSION_MINOR", "CARGO_PKG_VERSION_PATCH", "CARGO_PKG_VERSION_PRE"].map(|k| env(k).unwrap()), ["0", "3", "0", ""]);
        assert_eq!((env("FROM_SCRIPT").as_deref(), env("EMPTY").as_deref(), env("OTHER"), env("OUT_DIR").as_deref()), (Some("yes"), Some(""), None, Some("/t/out")));
        let bin_exe = |id: &str| binaries.iter().find(|b| b.id == id).unwrap().env.iter().find(|(k, _)| k == "CARGO_BIN_EXE_app").map(|(_, v)| v.to_str().unwrap().to_string());
        assert_eq!(["app::it", "app::bench/speed", "app", "app::bin/app", "app::example/demo"].map(bin_exe), [Some("/t/debug/deps/app".into()), Some("/t/debug/deps/app".into()), None, None, None]);
        assert_eq!(it.env.iter().filter(|(k, _)| k == "CARGO_BIN_EXE_my-app").map(|(_, v)| v).collect::<Vec<_>>(), ["/t/debug/deps/my-app"]);
        let uplifted = stdout.replace("/t/debug/deps/app\"", "/t/debug/app\"");
        assert!(parse_artifacts(&uplifted).into_iter().find(|b| b.id == "app::it").unwrap().env.iter().any(|(k, v)| k == "CARGO_BIN_EXE_app" && v == "/t/debug/app"));

        let cross = [
            format!(r#"{{"reason":"build-script-executed","package_id":"path+file://{root}#app@0.3.0","env":[["HOST_ONLY","1"]],"out_dir":"/t/debug/build/app/h1/out"}}"#),
            format!(r#"{{"reason":"build-script-executed","package_id":"path+file://{root}#app@0.3.0","env":[["TARGET_ONLY","1"]],"out_dir":"/t/aarch64-unknown-linux-gnu/debug/build/app/t1/out"}}"#),
            art("test", "it", true, Some("/t/aarch64-unknown-linux-gnu/debug/deps/it-1")), art("bin", "app", false, Some("/t/debug/app")),
        ].join("\n");
        let cb = &parse_artifacts(&cross)[0];
        let ce = |n: &str| cb.env.iter().find(|(k, _)| k == n).map(|(_, v)| v.to_str().unwrap().to_string());
        assert_eq!((ce("TARGET_ONLY").as_deref(), ce("HOST_ONLY"), ce("OUT_DIR").as_deref(), ce("CARGO_BIN_EXE_app"), parse_artifacts("").is_empty()), (Some("1"), None, Some("/t/aarch64-unknown-linux-gnu/debug/build/app/t1/out"), None, true));

        let linked = [
            r#"{"reason":"build-script-executed","package_id":"a","linked_paths":["native=/t/debug/build/a-1/out","/t/debug/build/a-1/out/lib","framework=/Library/Frameworks"]}"#,
            r#"{"reason":"build-script-executed","package_id":"b","linked_paths":["dependency=/t/debug/build/a-1/out","all=/usr/local/lib","odd=/kept/as/it/is"]}"#,
            r#"{"reason":"compiler-artifact","linked_paths":["/not/a/build/script"]}"#, r#"{"reason":"build-script-executed","package_id":"c"}"#,
        ].join("\n");
        assert_eq!(parse_linked_paths(&linked), ["/t/debug/build/a-1/out", "/t/debug/build/a-1/out/lib", "/Library/Frameworks", "/usr/local/lib", "odd=/kept/as/it/is"].map(PathBuf::from));
        assert!(parse_linked_paths("").is_empty());

        let listed = |t: &[&str], counted| Some(Listed { tests: args(t), counted });
        let terse = "tests::adds: test\ntests::with space: test\nbenches::fast: benchmark\nmod::test: test\n";
        assert_eq!((parse_list(terse), parse_list(&format!("{terse}\n3 tests, 1 benchmark\n")), parse_list("a: test\r\n\r\n1 test, 0 benchmarks\r\n"), parse_list("0 tests, 0 benchmarks\n"), parse_list("b: benchmark\n\n0 tests, 1 benchmark\n"), parse_list("")), (listed(&["tests::adds", "tests::with space", "benches::fast", "mod::test"], false), listed(&["tests::adds", "tests::with space", "benches::fast", "mod::test"], true), listed(&["a"], true), listed(&[], true), listed(&["b"], true), listed(&[], false)));
        assert!(["b: benchmark\n\n1 test, 0 benchmarks\n", "custom harness ran\n", "a: test\nall good\n", "a: test\n\n2 tests, 0 benchmarks\n", "a: test\n\n1 test, 0 benchmarks\nmore\n", "1 test\n", "one test, 0 benchmarks\n", "1 tests passed, 0 benchmarks\n"].into_iter().all(|b| parse_list(b).is_none()));
    }

    #[test]
    fn selection_library_path_target_dir_triple_and_parallel() {
        let chosen = |list: &[&str], name: &str, ignored: bool| selected(name, ignored, &options(list));
        assert!(chosen(&["test", "--fast"], "a::b", false) && !chosen(&["test", "--fast"], "a::b", true) && chosen(&["test", "--fast", "--ignored"], "a::b", true) && !chosen(&["test", "--fast", "--ignored"], "a::b", false) && chosen(&["test", "--fast", "--include-ignored"], "a::b", true) && chosen(&["test", "--fast", "--include-ignored"], "a::b", false));
        let filtered = ["test", "--fast", "--filter", "parse", "lex", "--", "--skip", "slow"];
        assert!(chosen(&filtered, "parse::number", false) && chosen(&filtered, "a::lexer", false) && !chosen(&filtered, "emit::code", false) && !chosen(&filtered, "parse::slow_path", false) && chosen(&["test", "--fast", "a::b", "--", "--exact"], "a::b", false) && !chosen(&["test", "--fast", "a::b", "--", "--exact"], "a::bc", false));

        let paths = |list: &[&str]| list.iter().map(PathBuf::from).collect::<Vec<_>>();
        let td = Some(Path::new("/t"));
        let dirs = |exe: &str, td: Option<&Path>, linked: &[&str], sys: Option<&Path>, tr: &str| std::env::split_paths(&library_path(&binary_at(exe), td, &paths(linked), sys, tr).1).collect::<Vec<_>>();
        assert_eq!(library_path(&binary_at("/t/debug/deps/app-1"), td, &[], None, "host").0, if cfg!(windows) { "PATH" } else if cfg!(target_os = "macos") { "DYLD_FALLBACK_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" });
        let found = dirs("/t/debug/deps/app-1", td, &["/t/debug/build/z-1/out", "/usr/local/lib/not", "/t/debug/build/z-1/out", "/elsewhere/t/debug"], Some(Path::new("/rust")), "host-triple");
        assert_eq!((&found[..4], &found[4]), (paths(&["/t/debug/build/z-1/out", "/t/debug/deps", "/t/debug", "/rust/lib/rustlib/host-triple/lib"]).as_slice(), &Path::new("/rust").join(if cfg!(windows) { "bin" } else { "lib" })));
        assert!(!found.contains(&PathBuf::from("/elsewhere/t/debug")) && !found.contains(&PathBuf::from("/usr/local/lib/not")));
        assert_eq!(dirs("/t/debug/examples/demo", td, &[], None, "host")[..3], paths(&["/t/debug/examples", "/t/debug/deps", "/t/debug"]));
        assert_eq!(dirs("/t/debug/build/app/1a2b/out/app-1a2b", td, &["/t/debug/build/z/3c4d/out/lib"], None, "host")[..3], paths(&["/t/debug/build/z/3c4d/out/lib", "/t/debug/build/app/1a2b/out", "/t/debug"]));
        assert_eq!(dirs("/t/wasm32-wasip1/debug/deps/app-1.wasm", td, &["/t/debug/build/z-1/out", "/t/wasm32-wasip1/debug/build/y-1/out", "/opt/lib"], Some(Path::new("/rust")), "wasm32-wasip1")[..5], paths(&["/t/debug/build/z-1/out", "/t/wasm32-wasip1/debug/build/y-1/out", "/t/wasm32-wasip1/debug/deps", "/t/wasm32-wasip1/debug", "/rust/lib/rustlib/wasm32-wasip1/lib"]));
        assert_eq!(dirs("/t/board/debug/deps/app-1", td, &[], Some(Path::new("/rust")), "board")[..3], paths(&["/t/board/debug/deps", "/t/board/debug", "/rust/lib/rustlib/board/lib"]));
        let no_td = dirs("/t/app", None, &["/t/lib"], None, "host");
        assert!(no_td[0] == PathBuf::from("/t") && !no_td.contains(&PathBuf::from("/t/lib")));

        let dir = PrivateDir::new("runner-target").unwrap();
        let exe = dir.path().join("target/debug/deps/app-1");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        assert_eq!(binary_at(exe.to_str().unwrap()).target_dir(), None);
        std::fs::write(dir.path().join("target/CACHEDIR.TAG"), "Signature: 8a477f597d28d172789f06886806bc55\n").unwrap();
        assert_eq!(binary_at(exe.to_str().unwrap()).target_dir(), Some(dir.path().join("target")));

        let targets = args(&["wasm32-wasip1", "x86_64-unknown-linux-musl"]);
        for (exe, exp) in [("/t/wasm32-wasip1/debug/deps/app-1.wasm", "wasm32-wasip1"), ("/t/x86_64-unknown-linux-musl/release/deps/app-1", "x86_64-unknown-linux-musl"), ("/wasm32-wasip1/t/x86_64-unknown-linux-musl/debug/deps/app-1", "x86_64-unknown-linux-musl"), ("/t/x86_64-unknown-linux-musl/wasm32-wasip1/examples/app-1", "x86_64-unknown-linux-musl"), ("/wasm32-wasip1/t/x86_64-unknown-linux-musl/debug/build/probe/abcd/out/probe-abcd", "x86_64-unknown-linux-musl"), ("/t/debug/deps/app-1", "host")] {
            assert_eq!(triple_of(&binary_at(exe), &targets, "host"), exp, "{exe}");
        }
        let specs = args(&["specs/board.json", "/abs/path/wasm32-wasip1.json"]);
        assert_eq!((triple_of(&Binary { proc_macro: true, ..binary_at("/t/wasm32-wasip1/debug/deps/macros-1") }, &targets, "host"), triple_of(&binary_at("/t/debug/deps/app-1"), &[], "host"), triple_of(&binary_at("/t/board/debug/deps/app-1"), &specs, "host"), triple_of(&binary_at("/t/wasm32-wasip1/debug/build/probe/abcd/out/probe-abcd"), &specs, "host"), triple_of(&binary_at("/t/boardish/debug/deps/app-1"), &specs, "host")), ("host", "host", "board", "wasm32-wasip1", "host"));

        let items: Vec<usize> = (0..100).collect();
        assert!(parallel(&items, 8, |n| n * 2) == items.iter().map(|n| n * 2).collect::<Vec<_>>() && parallel(&items[..3], 0, |n| n + 1) == [1, 2, 3] && parallel(&[] as &[usize], 4, |n| *n).is_empty());
    }

    #[test]
    fn tally_formatting_xml_and_junit_report() {
        let runs = [vec![attempt(Outcome::Passed, 1, "")], vec![attempt(failed(), 1, ""), attempt(Outcome::Passed, 1, "")], vec![attempt(failed(), 1, ""), attempt(failed(), 1, "")], vec![attempt(Outcome::TimedOut, 1, "")], vec![]];
        assert_eq!(verdicts(&runs), [Verdict::Passed, Verdict::Flaky, Verdict::Failed, Verdict::TimedOut, Verdict::NotRun]);
        assert_eq!((Tally::of(&runs), Tally::of(&runs[..1]).summary(0), Tally::of(&runs).summary(3)), (Tally { passed: 2, flaky: 1, failed: 2, timed_out: 1, not_run: 1 }, "1 test run: 1 passed".into(), "4 tests run: 2 passed (1 flaky), 2 failed (1 timed out), 1 not run, 3 skipped".into()));
        assert_eq!((failure_text("app adds", &attempt(failed(), 1, "\nleft: 1\nright: 2")), failure_text("app hangs", &attempt(Outcome::TimedOut, 1, "")), bracket(Duration::from_millis(4))), ("--- app adds: exit code 101 ---\nleft: 1\nright: 2\n---".into(), "--- app hangs: timed out ---\n---".into(), "[   0.004s] ".into()));
        assert_eq!((xml_text("a < b && \"c\" > d"), xml_text("\x1b[1;31merror\x1b[0m: bad\x07 byte\0\r\n\ttab é ✓"), xml_text("lone \x1b escape, open \x1b[12")), ("a &lt; b &amp;&amp; &quot;c&quot; &gt; d".into(), "error: bad byte\r\n\ttab é ✓".into(), "lone  escape, open ".into()));

        let bin = |id: &str| Binary { id: id.into(), ..binary_at(id) };
        let c = |binary, name: &str| Case { binary, name: name.into(), ignored: false, whole: false };
        let xml = junit(&[bin("app"), bin("app::it"), bin("app::empty")], &[c(0, "tests::adds"), c(0, "tests::<T>::generic"), c(1, "fails"), c(1, "flaky"), c(1, "hangs"), c(1, "never_started")], &[vec![attempt(Outcome::Passed, 4, "ok")], vec![attempt(Outcome::Passed, 1500, "")], vec![attempt(failed(), 10, "first <panic>"), attempt(failed(), 20, "second \x1b[31mpanic\x1b[0m & more")], vec![attempt(Outcome::Failed("signal 11 (SIGSEGV)".into()), 5, "crash"), attempt(Outcome::Passed, 6, "fine")], vec![attempt(Outcome::TimedOut, 2000, "waiting")], vec![]], &[(1, "ignored_one".into())], Duration::from_millis(3210));
        assert_eq!(xml, r#"<?xml version="1.0" encoding="UTF-8"?>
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
"#);
    }

    const HELPER: &str = "FORGE_RUNNER_HELPER";
    fn helper(name: &str) -> bool { std::env::var(HELPER).is_ok_and(|asked| asked == name) }
    #[test] fn helper_passes() { if helper("passes") { println!("helper output on stdout"); } }
    #[test] #[ignore = "runner helper"] fn helper_fails() { if helper("fails") { println!("helper output on stdout"); eprintln!("helper output on stderr"); panic!("the helper failed as asked"); } }
    #[test] #[ignore = "runner helper"] fn helper_hangs() { if helper("hangs") { println!("about to hang"); std::thread::sleep(Duration::from_secs(600)); } }
    #[test] #[ignore = "runner helper"] fn helper_flaky() { if helper("flaky") { let m = PathBuf::from(std::env::var_os("FORGE_RUNNER_MARKER").unwrap()); if !m.exists() { std::fs::write(&m, "").unwrap(); panic!("first run"); } } }
    #[test] #[ignore = "runner helper"] fn helper_fails_late() { if helper("fails") { std::thread::sleep(Duration::from_millis(1500)); panic!("the helper failed late as asked"); } }
    #[test] #[ignore = "runner helper"] fn helper_meets_another() {
        if helper("meets") {
            let dir = PathBuf::from(std::env::var_os("FORGE_RUNNER_MARKER").unwrap());
            std::fs::write(dir.join(std::process::id().to_string()), "").unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            while std::fs::read_dir(&dir).unwrap().count() < 2 { assert!(Instant::now() < deadline, "nobody else came"); std::thread::sleep(Duration::from_millis(5)); }
        }
    }

    fn this_binary(helper: &str, marker: &Path) -> Binary { Binary { id: "forge-tool".into(), manifest: PathBuf::new(), exe: std::env::current_exe().unwrap(), proc_macro: false, custom_harness: false, cwd: std::env::current_dir().unwrap(), env: vec![(HELPER.into(), helper.into()), ("FORGE_RUNNER_MARKER".into(), marker.into())], runner: Vec::new() } }
    fn case(name: &str) -> Case { Case { binary: 0, name: format!("test_runner::tests::{name}"), ignored: name != "helper_passes", whole: false } }
    fn execute_helpers(helper: &str, marker: &Path, cases: &[Case], flags: &[&str], jobs: usize) -> (Vec<Vec<Attempt>>, Vec<String>) {
        let mut list = vec!["test", "--fast"];
        list.extend(flags);
        let mut events = Vec::new();
        let runs = execute(&[this_binary(helper, marker)], cases, &options(&list), jobs, &mut |e| events.push(match e { Event::Slow(c, _) => format!("slow {c}"), Event::Ran { case, attempt, retrying, .. } => format!("{} {case}{}", attempt_label(attempt).0, if *retrying { " retrying" } else { "" }) }));
        (runs, events)
    }

    #[test]
    fn the_tests_of_a_binary_are_listed() {
        let Discovery::Tests(tests) = list_tests(&this_binary("", Path::new(""))) else { panic!("expected test list") };
        let find = |n: &str| tests.iter().find(|(t, _)| t == &format!("test_runner::tests::{n}")).map(|(_, ig)| *ig);
        assert_eq!((find("helper_passes"), find("helper_fails"), find("the_tests_of_a_binary_are_listed"), find("no_such_test")), (Some(false), Some(true), Some(false), None));
        assert!(tests.len() > 20, "{}", tests.len());
        let Discovery::Failed(why) = list_tests(&Binary { exe: PathBuf::from("/no/such/binary"), ..this_binary("", Path::new("")) }) else { panic!("expected discovery failure") };
        assert!(why.starts_with("cannot start"), "{why}");
    }

    #[test]
    fn execution_output_timeout_retries_parallel_fail_fast_and_custom_harness() {
        let cases = [case("helper_passes"), case("helper_fails")];
        let (runs, events) = execute_helpers("passes", Path::new(""), &cases, &["--no-fail-fast"], 2);
        assert!(verdicts(&runs) == [Verdict::Passed, Verdict::Passed] && events.len() == 2 && text(&runs[0][0]).contains("helper output on stdout") && text(&runs[0][0]).contains("1 passed"));
        let (runs, events) = execute_helpers("fails", Path::new(""), &cases, &["--no-fail-fast"], 2);
        let out = text(&runs[1][0]);
        let at = |s: &str| out.find(s).unwrap_or_else(|| panic!("no `{s}` in {out}"));
        assert!(verdicts(&runs) == [Verdict::Passed, Verdict::Failed] && runs[1][0].outcome == failed() && at("helper output on stdout") < at("helper output on stderr") && at("helper output on stderr") < at("the helper failed as asked") && events.contains(&"FAIL 1".into()));

        let start = Instant::now();
        let (runs, events) = execute_helpers("hangs", Path::new(""), &[case("helper_hangs")], &["--timeout", "0.5", "--slow", "0.1"], 1);
        assert!(verdict(&runs[0]) == Verdict::TimedOut && runs[0][0].duration >= Duration::from_millis(500) && start.elapsed() < Duration::from_secs(60) && text(&runs[0][0]).contains("about to hang") && events == ["slow 0", "TIMEOUT 0"]);

        let (dir, pdir) = (PrivateDir::new("runner-flaky").unwrap(), PrivateDir::new("runner-parallel").unwrap());
        let marker = dir.path().join("marker");
        let (runs, events) = execute_helpers("flaky", &marker, &[case("helper_flaky")], &["--retries", "3"], 1);
        assert!(verdict(&runs[0]) == Verdict::Flaky && runs[0].len() == 2 && text(&runs[0][0]).contains("first run") && events == ["FAIL 0 retrying", "PASS 0"]);
        let (runs, events) = execute_helpers("fails", &marker, &[case("helper_fails")], &["--retries", "2"], 1);
        assert!(verdict(&runs[0]) == Verdict::Failed && runs[0].len() == 3 && events == ["FAIL 0 retrying", "FAIL 0 retrying", "FAIL 0"]);
        let (runs, _) = execute_helpers("meets", pdir.path(), &[case("helper_meets_another"), case("helper_meets_another")], &[], 2);
        assert_eq!(verdicts(&runs), [Verdict::Passed, Verdict::Passed], "{}", text(&runs[0][0]));

        let ff = [case("helper_fails"), case("helper_passes"), case("helper_passes")];
        let (runs, events) = execute_helpers("fails", Path::new(""), &ff, &[], 1);
        assert!(verdicts(&runs) == [Verdict::Failed, Verdict::NotRun, Verdict::NotRun] && events == ["FAIL 0"]);
        assert_eq!(verdicts(&execute_helpers("fails", Path::new(""), &ff, &["--no-fail-fast"], 1).0), [Verdict::Failed, Verdict::Passed, Verdict::Passed]);
        let race = [case("helper_fails"), case("helper_fails_late"), case("helper_passes"), case("helper_passes")];
        let (runs, events) = execute_helpers("fails", Path::new(""), &race, &["--retries", "1"], 2);
        assert!(runs.iter().map(Vec::len).collect::<Vec<_>>() == [2, 1, 0, 0] && events == ["FAIL 0 retrying", "FAIL 0", "FAIL 1"] && text(&runs[1][0]).contains("the helper failed late as asked"));
        assert_eq!(execute_helpers("fails", Path::new(""), &race, &["--retries", "1", "--no-fail-fast"], 2).0.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 1, 1]);

        let (whole, own) = (Case { binary: 0, name: WHOLE.into(), ignored: false, whole: true }, Binary { id: "app::custom".into(), ..binary_at("sh") });
        assert_eq!(test_command(&own, &whole, &options(&["test", "--fast"])).get_args().count(), 0);
        assert_eq!(test_command(&own, &whole, &options(&["test", "--fast", "--filter", "parse", "--ignored", "--", "--case", "broken", "--skip", "slow", "--exact"])).get_args().collect::<Vec<_>>(), ["parse", "--ignored", "--case", "broken", "--skip", "slow", "--exact"]);
        assert_eq!(test_command(&own, &case("helper_fails"), &options(&["test", "--fast", "--", "--color", "never"])).get_args().collect::<Vec<_>>(), ["--exact", "test_runner::tests::helper_fails", "--nocapture", "--ignored", "--color", "never"]);
    }

    #[cfg(unix)]
    #[test]
    fn unix_runner_discovery_timeouts_and_process_isolation() {
        let sh = |script: &str| { let mut c = Command::new("sh"); c.args(["-c", script]); c };
        let dir = PrivateDir::new("runner-unix").unwrap();
        let binary = Binary { cwd: dir.path().to_path_buf(), env: vec![("SAID".into(), "hello".into())], runner: args(&["sh", "-c", "echo \"$SAID $*\"; test \"$2\" != --list", "runner"]), ..binary_at("/no/such/dir/deps/app-1") };
        let (whole, named) = (Case { binary: 0, name: WHOLE.into(), ignored: false, whole: true }, Case { binary: 0, name: "tests::adds".into(), ignored: true, whole: false });
        let cmd = test_command(&binary, &named, &options(&["test", "--fast"]));
        assert!(cmd.get_program() == "sh" && cmd.get_args().skip(3).collect::<Vec<_>>() == ["/no/such/dir/deps/app-1", "--exact", "tests::adds", "--nocapture", "--ignored"]);
        let runs = execute(std::slice::from_ref(&binary), &[whole, named], &options(&["test", "--fast"]), 1, &mut |_| {});
        assert!(verdicts(&runs) == [Verdict::Passed, Verdict::Passed] && text(&runs[0][0]).trim() == "hello /no/such/dir/deps/app-1" && text(&runs[1][0]).trim() == "hello /no/such/dir/deps/app-1 --exact tests::adds --nocapture --ignored");
        assert!(matches!(list_tests(&binary), Discovery::CustomHarness(why) if why.starts_with("`--list --format terse` ended with exit code 1")));

        let root = dir.path().to_str().unwrap().replace('\\', "/");
        std::fs::write(dir.path().join("Cargo.toml"), "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[[test]]\nname = \"custom\"\nharness = false\n[[test]]\nname = \"it\"\n").unwrap();
        let art = |n: &str| format!(r#"{{"reason":"compiler-artifact","package_id":"path+file://{root}#app@0.1.0","manifest_path":"{root}/Cargo.toml","target":{{"kind":["test"],"name":"{n}"}},"profile":{{"test":true}},"executable":"/t/debug/deps/{n}-1"}}"#);
        assert_eq!(parse_artifacts(&format!("{}\n{}", art("custom"), art("it"))).iter().map(|b| (b.id.as_str(), b.custom_harness)).collect::<Vec<_>>(), [("app::custom", true), ("app::it", false)]);
        let mut custom = Binary { custom_harness: true, runner: args(&["sh", "-c", "sleep 30", "runner"]), ..binary_at("/no/such/dir/deps/custom-1") };
        let t0 = Instant::now();
        assert!(matches!(list_tests(&custom), Discovery::CustomHarness(why) if why.contains("did not end in")) && t0.elapsed() < Duration::from_secs(20));
        custom.custom_harness = false;
        assert!(matches!(list_tests(&custom), Discovery::Failed(why) if why.contains("did not end in")));

        let list_of = |script: &str| match list_tests(&Binary { runner: args(&["sh", "-c", script, "runner"]), ..binary_at("/no/such/dir/deps/custom-1") }) {
            Discovery::Tests(t) => Ok(t), Discovery::CustomHarness(w) | Discovery::Failed(w) => Err(w),
        };
        let not_a_list = Err("`--list` did not print a list of tests".to_string());
        assert_eq!((list_of("echo custom harness ran"), list_of("exit 0"), list_of("echo all good >&2"), list_of("case \"$*\" in *terse*) ;; *) echo 'a: test'; echo; echo '3 tests, 0 benchmarks';; esac"), list_of("echo boom >&2; exit 2")), (Err("`--list --format terse` did not print a list of tests".into()), not_a_list.clone(), not_a_list.clone(), not_a_list, Err("`--list --format terse` ended with exit code 2: boom".into())));
        assert_eq!((list_of("case \"$*\" in *terse*) ;; *) echo; echo '0 tests, 0 benchmarks';; esac"), list_of("case \"$*\" in *--ignored*) echo 'b: test';; *) echo 'a: test'; echo 'b: test';; esac")), (Ok(Vec::new()), Ok(vec![("a".into(), false), ("b".into(), true)])));

        let (pid_file, leak_pid, t0) = (dir.path().join("list-pid"), dir.path().join("leak-pid"), Instant::now());
        let ended = start(sh(&format!("sleep 600 & echo $! > '{}'; echo 'a: test'; wait", pid_file.display())), Capture::Apart).unwrap().wait(Some(Duration::from_millis(300)), Duration::from_secs(60), &mut |_| {});
        assert!(ended.timed_out && !ended.interrupted && ended.status.is_none() && String::from_utf8_lossy(&ended.output).trim() == "a: test" && ended.errors.is_empty() && ended.duration >= Duration::from_millis(300) && t0.elapsed() < Duration::from_secs(30));
        assert_pid_dead(fs_pid(&pid_file));
        let ended = start(sh("echo out; echo err >&2; exit 4"), Capture::Apart).unwrap().wait(None, Duration::from_secs(60), &mut |_| {});
        assert_eq!((ended.status.and_then(|s| s.code()), ended.output.as_slice(), ended.errors.as_slice()), (Some(4), &b"out\n"[..], &b"err\n"[..]));

        let t0 = Instant::now();
        let a = run_once(sh("echo started; sleep 60 & exit 0"));
        assert!(a.outcome == Outcome::Passed && text(&a).trim() == "started" && t0.elapsed() < Duration::from_secs(30));
        assert_eq!(run_once(sh(&format!("sleep 600 > /dev/null 2>&1 & echo $! > '{}'", leak_pid.display()))).outcome, Outcome::Passed);
        assert_pid_dead(fs_pid(&leak_pid));
        assert!(matches!(run_once(Command::new("/no/such/program")).outcome, Outcome::Failed(why) if why.starts_with("cannot start")));
        assert_eq!(run_once(sh("kill -KILL $$")).outcome, Outcome::Failed("signal 9 (SIGKILL)".into()));
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(describe(ExitStatus::from_raw(libc::SIGSEGV)), "signal 11 (SIGSEGV)");
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "runner helper"]
    fn helper_starts_ping() {
        if !(helper("wait") || helper("leave") || helper("quiet") || helper("spawning")) { return; }
        let mut cmd = Command::new("ping.exe");
        cmd.args(["-n", "60", "127.0.0.1"]);
        if !helper("wait") { cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()); }
        let mut ping = cmd.spawn().unwrap();
        let marker = std::env::var_os("FORGE_RUNNER_MARKER").unwrap();
        if helper("spawning") {
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut child = Command::new("cmd.exe");
            child.args(["/d", "/c", "exit 0"]).status().unwrap();
            std::fs::write(marker, ping.id().to_string()).unwrap();
            while Instant::now() < deadline { child.status().unwrap(); }
        } else {
            std::fs::write(marker, ping.id().to_string()).unwrap();
        }
        if helper("leave") { drop(ping); } else { ping.wait().unwrap(); }
    }

    #[cfg(windows)]
    fn check_descendant(mode: &str, capture: Capture, finish: impl FnOnce(Running), survives: bool) {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> RawHandle;
            fn WaitForSingleObject(handle: RawHandle, milliseconds: u32) -> u32;
            fn TerminateProcess(process: RawHandle, code: u32) -> i32;
        }
        const SYNCHRONIZE: u32 = 0x0010_0000;
        const PROCESS_TERMINATE: u32 = 1;
        const WAIT_TIMEOUT: u32 = 258;
        const WAIT_OBJECT_0: u32 = 0;

        let dir = PrivateDir::new("runner-tree").unwrap();
        let marker = dir.path().join("pid");
        let running = start(test_command(&this_binary(mode, &marker), &case("helper_starts_ping"), &options(&["test", "--fast"])), capture).unwrap();
        let pid = fs_pid(&marker);
        // SAFETY: OpenProcess takes only integer arguments.
        let raw = unsafe { OpenProcess(SYNCHRONIZE | PROCESS_TERMINATE, 0, pid) };
        assert!(!raw.is_null(), "cannot open ping {pid}: {}", std::io::Error::last_os_error());
        // SAFETY: OpenProcess returned a new handle owned by this test.
        let ping = unsafe { OwnedHandle::from_raw_handle(raw) };
        // SAFETY: the handle is live and has SYNCHRONIZE access.
        assert_eq!(unsafe { WaitForSingleObject(ping.as_raw_handle(), 0) }, WAIT_TIMEOUT);
        finish(running);
        // SAFETY: the same live handle has wait and terminate access.
        let state = unsafe { WaitForSingleObject(ping.as_raw_handle(), if survives { 200 } else { 0 }) };
        if state == WAIT_TIMEOUT {
            // SAFETY: clean up our own child, including on regression.
            unsafe {
                TerminateProcess(ping.as_raw_handle(), 1);
                assert_eq!(WaitForSingleObject(ping.as_raw_handle(), 5000), WAIT_OBJECT_0);
            }
        }
        assert_eq!(state, if survives { WAIT_TIMEOUT } else { WAIT_OBJECT_0 }, "ping {pid} after {mode}");
    }

    #[cfg(windows)]
    fn time_out(running: Running) { assert_eq!(running.attempt(Some(Duration::ZERO), Duration::from_secs(60), &mut |_| {}).outcome, Outcome::TimedOut); }

    #[cfg(windows)]
    #[test]
    fn windows_job_descendant_cleanup_and_watch_preservation() {
        check_descendant("leave", Capture::Together, |mut r| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !r.group.leader_exited() { assert!(Instant::now() < deadline); std::thread::sleep(Duration::from_millis(5)); }
            assert!(r.group.finish_step(Duration::ZERO).unwrap().success());
        }, true);
        check_descendant("wait", Capture::Together, time_out, false);
        check_descendant("leave", Capture::Together, |r| assert_eq!(r.attempt(Some(Duration::from_secs(10)), Duration::from_secs(60), &mut |_| {}).outcome, Outcome::Passed), false);
        check_descendant("quiet", Capture::No, time_out, false);
        let (done, result) = mpsc::channel();
        let worker = std::thread::spawn(move || { check_descendant("spawning", Capture::Together, time_out, false); done.send(()).unwrap(); });
        assert_ne!(result.recv_timeout(Duration::from_secs(15)), Err(RecvTimeoutError::Timeout), "job termination hung");
        worker.join().unwrap();
    }
}
