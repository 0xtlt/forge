//! `forge test --fast` on a real crate: built by forge, listed, and every
//! test run in its own process.
//!
//! Compiles with LLVM, or with the plugin `FORGE_BACKEND` names.
#![cfg(unix)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

const LIB: &str = r#"
use std::sync::atomic::{AtomicBool, Ordering};

pub fn add(a: u32, b: u32) -> u32 {
    a + b
}

/// What only one test of a process can take.
pub static TAKEN: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds() {
        assert_eq!(add(1, 2), 3);
        assert!(!TAKEN.swap(true, Ordering::SeqCst));
    }

    #[test]
    fn adds_again() {
        assert_eq!(add(2, 2), 4);
        assert!(!TAKEN.swap(true, Ordering::SeqCst));
    }

    #[test]
    #[ignore]
    fn hangs() {
        println!("about to hang");
        std::thread::sleep(std::time::Duration::from_secs(600));
    }
}
"#;

const IT: &str = r#"
use std::path::Path;

#[test]
fn a_fails() {
    println!("printed before the failure");
    assert_eq!(demo::add(1, 1), 3, "math is <hard> & \"quoted\"");
}

#[test]
fn runs_where_cargo_runs_it() {
    assert!(Path::new("Cargo.toml").exists() && Path::new("tests/it.rs").exists());
    assert_eq!(std::env::var("CARGO_PKG_NAME").unwrap(), "demo");
    assert_eq!(std::env::var("CARGO_PKG_VERSION").unwrap(), "0.3.1");
    assert_eq!(Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()), std::env::current_dir().unwrap());
}

#[test]
fn passes() {
    println!("output nobody sees");
}

/// Fails the first time it runs.
#[test]
#[ignore]
fn flaky() {
    let marker = Path::new("target/flaky-marker");
    if !marker.exists() {
        std::fs::write(marker, "").unwrap();
        panic!("not this time");
    }
}
"#;

/// Its own harness: `--list` means nothing to it.
const CUSTOM: &str = r#"
fn main() {
    if std::env::args().len() > 1 {
        eprintln!("custom harness: unknown arguments");
        std::process::exit(2);
    }
    println!("custom harness ran");
}
"#;

struct Project(PathBuf);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Project {
    fn new(name: &str, manifest_extra: &str) -> Project {
        let dir = std::env::temp_dir().join(format!("forge-fast-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let project = Project(dir.canonicalize().unwrap());
        project.write("Cargo.toml", &format!("[package]\nname = \"demo\"\nversion = \"0.3.1\"\nedition = \"2021\"\n{manifest_extra}"));
        project.write("src/lib.rs", LIB);
        project.write("tests/it.rs", IT);
        project
    }

    fn write(&self, file: &str, text: &str) {
        let path = self.0.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    /// `forge test <args>`, with `--fast` among them or not.
    fn test(&self, args: &[&str]) -> Run {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        let backend = std::env::var_os("FORGE_BACKEND");
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p)) && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.arg("test").current_dir(&self.0);
        match backend {
            Some(plugin) => drop(cmd.env("FORGE_BACKEND", plugin)),
            None => drop(cmd.arg("--llvm")),
        }
        cmd.env("FORGE_CARGO", std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true").env("NO_COLOR", "1");
        let out = cmd.args(args).output().unwrap();
        Run { code: out.status.code(), stdout: String::from_utf8(out.stdout).unwrap(), stderr: String::from_utf8(out.stderr).unwrap() }
    }
}

impl Run {
    /// The status lines (`PASS [ 0.004s] demo adds` as `PASS demo adds`), sorted.
    fn statuses(&self) -> Vec<String> {
        let mut lines: Vec<String> = self.stderr.lines().take_while(|l| !l.starts_with("------------")).filter_map(|l| l.trim_start().split_once(" [")).filter_map(|(label, rest)| Some(format!("{label} {}", rest.split_once("s] ")?.1))).collect();
        lines.sort();
        lines
    }

    fn summary(&self) -> &str {
        self.stderr.lines().find_map(|l| l.trim_start().strip_prefix("Summary [")).and_then(|l| l.split_once("s] ")).map_or("", |(_, text)| text)
    }
}

#[test]
fn every_test_runs_in_its_own_process() {
    let project = Project::new("run", "");

    // Listed without running anything.
    let listed = project.test(&["--fast", "--list", "--include-ignored"]);
    assert_eq!(listed.code, Some(0), "{}", listed.stderr);
    assert_eq!(listed.stdout.lines().collect::<Vec<_>>(), ["demo tests::adds", "demo tests::adds_again", "demo tests::hangs", "demo::it a_fails", "demo::it flaky", "demo::it passes", "demo::it runs_where_cargo_runs_it"]);
    assert_eq!(project.test(&["--fast", "--list", "--ignored"]).stdout.lines().collect::<Vec<_>>(), ["demo tests::hangs", "demo::it flaky"]);

    // Everything: one failure, its output, and a report.
    let all = project.test(&["--fast", "--no-fail-fast", "-j", "4", "--junit", "target/reports/junit.xml"]);
    assert_eq!(all.code, Some(100), "{}", all.stderr);
    assert_eq!(all.statuses(), ["FAIL demo::it a_fails", "PASS demo tests::adds", "PASS demo tests::adds_again", "PASS demo::it passes", "PASS demo::it runs_where_cargo_runs_it"], "{}", all.stderr);
    assert_eq!(all.summary(), "5 tests run: 4 passed, 1 failed, 2 skipped", "{}", all.stderr);
    assert!(all.stderr.contains("Starting 5 tests in 2 binaries (2 skipped), 4 at a time"), "{}", all.stderr);
    assert!(all.stderr.contains("--- demo::it a_fails: exit code 101 ---\nrunning 1 test\nprinted before the failure\n"), "{}", all.stderr);
    assert!(all.stderr.contains("math is <hard> & \"quoted\"") && !all.stderr.contains("output nobody sees"), "{}", all.stderr);
    assert_eq!(all.stderr.matches("FAIL [").count(), 2, "once live, once in the summary: {}", all.stderr);
    let report = fs::read_to_string(project.0.join("target/reports/junit.xml")).unwrap();
    assert!(report.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites name=\"forge-test\" tests=\"7\" failures=\"1\" errors=\"0\""), "{report}");
    assert!(report.contains("<testsuite name=\"demo\" tests=\"3\" failures=\"0\" errors=\"0\" skipped=\"1\"") && report.contains("<testsuite name=\"demo::it\" tests=\"4\" failures=\"1\" errors=\"0\" skipped=\"1\""), "{report}");
    assert!(report.contains("<testcase name=\"tests::adds\" classname=\"demo\" time=\"") && report.contains("<testcase name=\"a_fails\" classname=\"demo::it\""), "{report}");
    assert!(report.contains("<failure message=\"exit code 101\" type=\"failure\"") && report.contains("math is &lt;hard&gt; &amp; &quot;quoted&quot;"), "{report}");
    assert_eq!(report.matches("<skipped/>").count(), 2, "{report}");

    // The first failure stops the run, unless told otherwise.
    let stopped = project.test(&["--fast", "-j1"]);
    assert_eq!(stopped.code, Some(100), "{}", stopped.stderr);
    assert_eq!(stopped.summary(), "3 tests run: 2 passed, 1 failed, 2 not run, 2 skipped", "{}", stopped.stderr);

    // Filters: a name for cargo, --filter, and the harness's own.
    let adds = project.test(&["--fast", "adds"]);
    assert_eq!((adds.code, adds.statuses(), adds.summary()), (Some(0), vec!["PASS demo tests::adds".to_string(), "PASS demo tests::adds_again".to_string()], "2 tests run: 2 passed, 5 skipped"), "{}", adds.stderr);
    let exact = project.test(&["--fast", "--", "--exact", "tests::adds", "passes", "--skip", "again"]);
    assert_eq!((exact.code, exact.statuses()), (Some(0), vec!["PASS demo tests::adds".to_string(), "PASS demo::it passes".to_string()]), "{}", exact.stderr);
    let one_binary = project.test(&["--fast", "--test", "it", "--filter", "pass", "--filter", "cargo"]);
    assert_eq!((one_binary.code, one_binary.summary()), (Some(0), "2 tests run: 2 passed, 2 skipped"), "{}", one_binary.stderr);
    let nothing = project.test(&["--fast", "no_such_test"]);
    assert_eq!((nothing.code, nothing.summary()), (Some(0), "0 tests run: 0 passed, 7 skipped"), "{}", nothing.stderr);

    // A test that hangs is stopped, and reported with what it wrote.
    let hung = project.test(&["--fast", "--ignored", "--filter", "hangs", "--timeout", "1", "--slow", "0.2", "--junit", "timeout.xml"]);
    assert_eq!((hung.code, hung.summary()), (Some(100), "1 test run: 0 passed, 1 failed (1 timed out), 6 skipped, 1 slow"), "{}", hung.stderr);
    assert!(hung.stderr.contains("SLOW [>") && hung.stderr.contains("TIMEOUT [") && hung.stderr.contains("--- demo tests::hangs: timed out ---\nrunning 1 test\nabout to hang\n---"), "{}", hung.stderr);
    assert!(fs::read_to_string(project.0.join("timeout.xml")).unwrap().contains("<failure message=\"timed out\" type=\"timeout\""));

    // A flaky test passes on a retry.
    let flaky = project.test(&["--fast", "--ignored", "flaky", "--retries", "2"]);
    assert_eq!((flaky.code, flaky.summary()), (Some(0), "1 test run: 1 passed (1 flaky), 6 skipped"), "{}", flaky.stderr);
    assert!(flaky.stderr.contains("TRY 1 FAIL [") && flaky.stderr.contains("not this time") && flaky.stderr.contains("FLAKY 2/3 ["), "{}", flaky.stderr);

    // With the output as it comes: one test at a time, nothing captured.
    let shown = project.test(&["--fast", "--no-capture", "passes"]);
    assert_eq!(shown.code, Some(0), "{}", shown.stderr);
    assert!(shown.stdout.contains("output nobody sees") && shown.stderr.contains(", 1 at a time"), "{}{}", shown.stdout, shown.stderr);

    // Only a build.
    let built = project.test(&["--fast", "--no-run"]);
    assert!(built.code == Some(0) && !built.stderr.contains("Starting"), "{}", built.stderr);

    // Plain `forge test` is cargo's runner: one process per binary.
    let plain = project.test(&["--lib"]);
    assert!(plain.code == Some(101) && plain.stdout.contains("test result: FAILED. 1 passed; 1 failed; 1 ignored"), "{}{}", plain.stdout, plain.stderr);
}

#[test]
fn a_build_failure_runs_nothing() {
    let project = Project::new("broken", "");
    project.write("src/lib.rs", "pub fn add(a: u32, b: u32) -> u32 { a + c }\n");
    let run = project.test(&["--fast"]);
    assert_eq!(run.code, Some(101), "{}", run.stderr);
    assert!(run.stderr.contains("cannot find value `c`") && !run.stderr.contains("Starting") && !run.stderr.contains("Summary"), "{}", run.stderr);

    for (bad, message) in [(&["--fast", "--retries", "many"][..], "--retries: `many` is not a number"), (&["--fast", "-j", "0"], "at least one test"), (&["--fast", "--doc"], "doctests")] {
        let run = project.test(bad);
        assert!(run.code == Some(2) && run.stderr.contains(message), "{bad:?}: {}", run.stderr);
    }
    let help = project.test(&["--fast", "--help"]);
    assert!(help.code == Some(0) && help.stdout.contains("usage: forge test --fast"), "{}", help.stdout);
}

/// A test target with `harness = false` is one test: the binary.
#[test]
fn a_binary_with_its_own_harness_is_one_test() {
    let project = Project::new("custom", "\n[[test]]\nname = \"custom\"\nharness = false\n");
    project.write("tests/custom.rs", CUSTOM);
    let run = project.test(&["--fast", "--test", "custom"]);
    assert_eq!((run.code, run.statuses()), (Some(0), vec!["PASS demo::custom (the whole binary)".to_string()]), "{}", run.stderr);
    assert!(run.stderr.contains("demo::custom is run as one test"), "{}", run.stderr);
}
