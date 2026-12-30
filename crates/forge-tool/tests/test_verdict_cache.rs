//! End-to-end integration tests for `forge test` / `forge test --fast`
//! content-addressed test verdict caching.
#![cfg(unix)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

const LIB: &str = r#"
pub fn value() -> u32 {
    42
}

fn bump(tag: &str) {
    if let Ok(dir) = std::env::var("COUNTER_DIR") {
        let path = std::path::Path::new(&dir).join(format!("{tag}.count"));
        let prev: u64 = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        std::fs::write(&path, (prev + 1).to_string()).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_pass() {
        bump("unit_pass");
        let mode = std::env::var("TEST_MODE").unwrap_or_else(|_| "default".into());
        println!("unit stdout val={} mode={mode}", value());
        eprintln!("unit stderr val={} mode={mode}", value());
        assert_eq!(value(), 42);
    }

    #[test]
    fn unit_other() {
        bump("unit_other");
        println!("other stdout");
        assert_eq!(value() + 1, 43);
    }

    #[test]
    #[ignore]
    fn unit_ignored() {
        bump("unit_ignored");
        println!("ignored stdout");
    }

    #[test]
    #[ignore]
    fn unit_fail() {
        bump("unit_fail");
        panic!("intentional failure");
    }

    #[test]
    #[ignore]
    fn unit_flaky() {
        bump("unit_flaky");
        let marker = std::env::var("FLAKY_MARKER").unwrap();
        if !std::path::Path::new(&marker).exists() {
            std::fs::write(&marker, "tripped").unwrap();
            panic!("first attempt fails");
        }
        println!("flaky succeeded on retry");
    }
}
"#;

const MAIN: &str = r#"
fn main() {
    println!("app-bin v1");
}
"#;

const IT_BIN: &str = r#"
use std::process::Command;

#[test]
fn invokes_pkg_bin() {
    if let Ok(dir) = std::env::var("COUNTER_DIR") {
        let path = std::path::Path::new(&dir).join("it_bin.count");
        let prev: u64 = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        std::fs::write(&path, (prev + 1).to_string()).unwrap();
    }
    let exe = std::env::var("CARGO_BIN_EXE_demo").unwrap();
    let out = Command::new(exe).output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    println!("bin said: {}", text.trim());
    eprintln!("bin stderr marker");
    assert!(text.contains("app-bin"));
}
"#;

const CUSTOM_HARNESS: &str = r#"
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--list") {
        eprintln!("custom harness rejects --list");
        std::process::exit(2);
    }
    if let Ok(dir) = std::env::var("COUNTER_DIR") {
        let path = std::path::Path::new(&dir).join("custom.count");
        let prev: u64 = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        std::fs::write(&path, (prev + 1).to_string()).unwrap();
    }
    println!("custom-ok args={args:?}");
    eprintln!("custom-stderr args={args:?}");
}
"#;

struct Project {
    root: PathBuf,
    counter_dir: PathBuf,
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
    elapsed: Duration,
}

impl Project {
    fn new(name: &str, manifest_extra: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-verdict-cache-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let root = dir.canonicalize().unwrap();
        let counter_dir = root.join("counters");
        fs::create_dir_all(&counter_dir).unwrap();
        let proj = Self { root, counter_dir };
        proj.write(
            "Cargo.toml",
            &format!(
                "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{manifest_extra}"
            ),
        );
        proj.write("src/lib.rs", LIB);
        proj.write("src/main.rs", MAIN);
        proj.write("tests/it_bin.rs", IT_BIN);
        proj
    }

    fn write(&self, rel: &str, text: &str) {
        let path = self.root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn store_dir(&self) -> PathBuf {
        self.root.join("home/store")
    }

    fn verdicts_dir(&self) -> PathBuf {
        self.store_dir().join("v2/test-verdicts")
    }

    fn count(&self, tag: &str) -> u64 {
        fs::read_to_string(self.counter_dir.join(format!("{tag}.count")))
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    }

    fn forge_test(&self, args: &[&str], env: &[(&str, &str)]) -> Run {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        let backend = std::env::var_os("FORGE_BACKEND");
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if ["CARGO", "RUST", "FORGE_", "__FORGE_"]
                .iter()
                .any(|p| name.starts_with(p))
                && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME")
            {
                cmd.env_remove(name);
            }
        }
        cmd.arg("test").current_dir(&self.root);
        match backend {
            Some(plugin) => drop(cmd.env("FORGE_BACKEND", plugin)),
            None => drop(cmd.arg("--llvm")),
        }
        cmd.env(
            "FORGE_CARGO",
            std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()),
        )
        .env("FORGE_HOME", self.root.join("home"))
        .env("FORGE_NATIVE_CACHE", "0")
        .env("CARGO_NET_OFFLINE", "true")
        .env("NO_COLOR", "1")
        .env("COUNTER_DIR", &self.counter_dir)
        .args(args)
        .envs(env.iter().copied());
        let start = Instant::now();
        let out = cmd.output().unwrap();
        let elapsed = start.elapsed();
        Run {
            code: out.status.code(),
            stdout: String::from_utf8(out.stdout).unwrap(),
            stderr: String::from_utf8(out.stderr).unwrap(),
            elapsed,
        }
    }

    fn verdict_files(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let Ok(shards) = fs::read_dir(self.verdicts_dir()) else {
            return out;
        };
        for shard in shards.flatten() {
            if let Ok(files) = fs::read_dir(shard.path()) {
                for f in files.flatten() {
                    let p = f.path();
                    if p.extension().is_some_and(|e| e == "verdict") {
                        out.push(p);
                    }
                }
            }
        }
        out.sort();
        out
    }

    fn total_verdict_dir_bytes(&self) -> u64 {
        let mut total = 0u64;
        let Ok(shards) = fs::read_dir(self.verdicts_dir()) else {
            return 0;
        };
        for shard in shards.flatten() {
            if let Ok(files) = fs::read_dir(shard.path()) {
                for f in files.flatten() {
                    if let Ok(md) = fs::symlink_metadata(f.path())
                        && md.is_file()
                    {
                        total += md.len();
                    }
                }
            }
        }
        total
    }
}

impl Run {
    fn summary(&self) -> &str {
        self.stderr
            .lines()
            .find_map(|l| l.trim_start().strip_prefix("Summary ["))
            .and_then(|l| l.split_once("s] "))
            .map_or("", |(_, text)| text)
    }
}

#[test]
fn fast_mode_caches_passes_replays_output_and_invalidates_soundly() {
    let proj = Project::new(
        "fast-core",
        "\n[[test]]\nname = \"custom\"\nharness = false\n",
    );
    proj.write("tests/custom.rs", CUSTOM_HARNESS);

    // Default (without `--cache-tests` / `FORGE_TEST_CACHE=1`): executes every time.
    let r = proj.forge_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(r.code, Some(0), "{}", r.stderr);
    assert_eq!(proj.count("unit_pass"), 1);
    let r = proj.forge_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(r.code, Some(0), "{}", r.stderr);
    assert_eq!(proj.count("unit_pass"), 2, "default mode must not cache");

    // Run 1 with `--cache-tests` (cold miss): executes and writes verdict.
    let r1 = proj.forge_test(
        &["--fast", "--cache-tests", "--lib", "--junit", "target/junit-cold.xml"],
        &[],
    );
    assert_eq!(r1.code, Some(0), "{}", r1.stderr);
    assert_eq!(proj.count("unit_pass"), 3);
    assert_eq!(proj.count("unit_other"), 1);
    assert!(r1.stderr.contains("PASS ["), "{}", r1.stderr);
    assert!(!r1.stderr.contains("CACHED ["), "{}", r1.stderr);
    assert_eq!(r1.summary(), "2 tests run: 2 passed, 3 skipped", "{}", r1.stderr);

    // Run 2 with `FORGE_TEST_CACHE=1` (warm hit): MUST NOT execute binary!
    let r2 = proj.forge_test(
        &["--fast", "--lib", "--junit", "target/junit-warm.xml"],
        &[("FORGE_TEST_CACHE", "1")],
    );
    assert_eq!(r2.code, Some(0), "{}", r2.stderr);
    assert_eq!(proj.count("unit_pass"), 3, "cached hit must not re-run unit_pass");
    assert_eq!(proj.count("unit_other"), 1, "cached hit must not re-run unit_other");
    assert_eq!(r2.stderr.matches("CACHED [").count(), 2, "{}", r2.stderr);
    assert_eq!(
        r2.summary(),
        "2 tests run: 2 passed (2 cached), 3 skipped",
        "{}",
        r2.stderr
    );
    // JUnit XML remains clean and valid on cache hits.
    let junit_warm = fs::read_to_string(proj.root.join("target/junit-warm.xml")).unwrap();
    assert!(
        junit_warm.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites name=\"forge-test\" tests=\"5\" failures=\"0\" errors=\"0\""),
        "{junit_warm}"
    );
    assert!(junit_warm.contains("<testcase name=\"tests::unit_pass\" classname=\"demo\""), "{junit_warm}");
    assert!(!junit_warm.contains("CACHED"), "JUnit XML must not be polluted: {junit_warm}");

    // Changing `--no-capture` invalidates the key, re-runs, and next `--no-capture` hit replays exact stdout+stderr.
    let nc1 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "--no-capture", "unit_pass"], &[]);
    assert_eq!(nc1.code, Some(0), "{}", nc1.stderr);
    assert_eq!(proj.count("unit_pass"), 4, "--no-capture must miss merged-capture entry");
    assert!(nc1.stdout.contains("unit stdout val=42 mode=default"), "{}", nc1.stdout);
    assert!(nc1.stderr.contains("unit stderr val=42 mode=default"), "{}", nc1.stderr);

    let nc2 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "--no-capture", "unit_pass"], &[]);
    assert_eq!(nc2.code, Some(0), "{}", nc2.stderr);
    assert_eq!(proj.count("unit_pass"), 4, "second --no-capture run must hit cache");
    assert!(nc2.stderr.contains("CACHED ["), "{}", nc2.stderr);
    assert!(nc2.stdout.contains("unit stdout val=42 mode=default"), "replayed stdout: {}", nc2.stdout);
    assert!(nc2.stderr.contains("unit stderr val=42 mode=default"), "replayed stderr: {}", nc2.stderr);

    // Changing an environment variable invalidates the key and re-runs.
    let env_run = proj.forge_test(
        &["--fast", "--cache-tests", "--lib", "--no-capture", "unit_pass"],
        &[("TEST_MODE", "custom_env")],
    );
    assert_eq!(env_run.code, Some(0), "{}", env_run.stderr);
    assert_eq!(proj.count("unit_pass"), 5, "env var change must invalidate cache");
    assert!(env_run.stdout.contains("mode=custom_env"), "{}", env_run.stdout);

    // Whole-binary custom harness (`harness = false`): caches pass & invalidates on arg change.
    let ch1 = proj.forge_test(&["--fast", "--cache-tests", "--test", "custom", "--no-capture"], &[]);
    assert_eq!(ch1.code, Some(0), "{}", ch1.stderr);
    assert_eq!(proj.count("custom"), 1);
    assert!(ch1.stdout.contains("custom-ok args=[]"), "{}", ch1.stdout);
    assert!(ch1.stderr.contains("custom-stderr args=[]"), "{}", ch1.stderr);

    let ch2 = proj.forge_test(&["--fast", "--cache-tests", "--test", "custom", "--no-capture"], &[]);
    assert_eq!(ch2.code, Some(0), "{}", ch2.stderr);
    assert_eq!(proj.count("custom"), 1, "custom harness cache hit must not spawn binary");
    assert!(ch2.stderr.contains("CACHED ["), "{}", ch2.stderr);
    assert!(ch2.stdout.contains("custom-ok args=[]"), "{}", ch2.stdout);
    assert!(ch2.stderr.contains("custom-stderr args=[]"), "{}", ch2.stderr);

    // Changing CLI filter/arg for custom harness invalidates key.
    let ch3 = proj.forge_test(&["--fast", "--cache-tests", "--test", "custom", "--no-capture", "--", "--flag"], &[]);
    assert_eq!(ch3.code, Some(0), "{}", ch3.stderr);
    assert_eq!(proj.count("custom"), 2, "custom harness arg change must invalidate cache");
    assert!(ch3.stdout.contains("custom-ok args=[\"--flag\"]"), "{}", ch3.stdout);

    // `--no-cache` and `FORGE_TEST_CACHE=0` bypass cache completely.
    let bypass_flag = proj.forge_test(
        &["--fast", "--no-cache", "--lib", "unit_pass"],
        &[("FORGE_TEST_CACHE", "1")],
    );
    assert_eq!(bypass_flag.code, Some(0), "{}", bypass_flag.stderr);
    assert_eq!(proj.count("unit_pass"), 6, "--no-cache must bypass cache");
    assert!(!bypass_flag.stderr.contains("CACHED ["), "{}", bypass_flag.stderr);

    let bypass_env = proj.forge_test(
        &["--fast", "--cache-tests", "--lib", "unit_pass"],
        &[("FORGE_TEST_CACHE", "0")],
    );
    assert_eq!(bypass_env.code, Some(0), "{}", bypass_env.stderr);
    assert_eq!(proj.count("unit_pass"), 7, "FORGE_TEST_CACHE=0 must bypass cache");
    assert!(!bypass_env.stderr.contains("CACHED ["), "{}", bypass_env.stderr);

    // `FORGE_TEST_CACHE_SKIP` skips only matching tests.
    let skip_run = proj.forge_test(
        &["--fast", "--cache-tests", "--lib"],
        &[("FORGE_TEST_CACHE_SKIP", "unit_pass")],
    );
    assert_eq!(skip_run.code, Some(0), "{}", skip_run.stderr);
    assert_eq!(proj.count("unit_pass"), 8, "skipped test must execute");
    assert_eq!(proj.count("unit_other"), 1, "non-skipped test must hit cache");
    assert_eq!(skip_run.summary(), "2 tests run: 2 passed (1 cached), 3 skipped", "{}", skip_run.stderr);

    // Recompiling after editing source code invalidates the binary hash and re-runs.
    proj.write("src/lib.rs", &LIB.replace("println!(\"other stdout\")", "println!(\"other stdout v2\")"));
    let edited = proj.forge_test(&["--fast", "--cache-tests", "--lib"], &[]);
    assert_eq!(edited.code, Some(0), "{}", edited.stderr);
    assert_eq!(proj.count("unit_pass"), 9, "recompiled binary must miss cache");
    assert_eq!(proj.count("unit_other"), 2, "recompiled binary must miss cache");
    assert!(!edited.stderr.contains("CACHED ["), "{}", edited.stderr);
}

#[test]
fn plain_forge_test_caches_whole_binaries_and_tracks_cargo_bin_exe() {
    let proj = Project::new("plain-and-bin", "");

    // Run 1 (plain `forge test --cache-tests --test it_bin`): executes binary.
    let r1 = proj.forge_test(&["--cache-tests", "--test", "it_bin"], &[]);
    assert_eq!(r1.code, Some(0), "stdout: {}\nstderr: {}", r1.stdout, r1.stderr);
    assert_eq!(proj.count("it_bin"), 1);
    assert!(r1.stdout.contains("test invokes_pkg_bin ... ok"), "{}", r1.stdout);

    // Run 2 (warm hit): does NOT spawn binary; replays exact stdout & shows Cached on stderr.
    let r2 = proj.forge_test(&["--cache-tests", "--test", "it_bin"], &[]);
    assert_eq!(r2.code, Some(0), "stdout: {}\nstderr: {}", r2.stdout, r2.stderr);
    assert_eq!(proj.count("it_bin"), 1, "plain forge test hit must not execute binary");
    assert_eq!(r2.stdout, r1.stdout, "exact stdout must be replayed");
    assert!(r2.stderr.contains("Cached demo::it_bin"), "{}", r2.stderr);

    // Changing CLI filter invalidates key in plain mode.
    let r_filt = proj.forge_test(&["--cache-tests", "--test", "it_bin", "invokes_pkg_bin"], &[]);
    assert_eq!(r_filt.code, Some(0), "{}", r_filt.stderr);
    assert_eq!(proj.count("it_bin"), 2, "filter change must miss cache");

    // Changing `--nocapture` invalidates key and replays exact stdout + stderr on hit.
    let r_nc1 = proj.forge_test(&["--cache-tests", "--test", "it_bin", "--", "--nocapture"], &[]);
    assert_eq!(r_nc1.code, Some(0), "{}", r_nc1.stderr);
    assert_eq!(proj.count("it_bin"), 3);
    assert!(r_nc1.stdout.contains("bin said: app-bin v1"), "{}", r_nc1.stdout);
    assert!(r_nc1.stderr.contains("bin stderr marker"), "{}", r_nc1.stderr);

    let r_nc2 = proj.forge_test(&["--cache-tests", "--test", "it_bin", "--", "--nocapture"], &[]);
    assert_eq!(r_nc2.code, Some(0), "{}", r_nc2.stderr);
    assert_eq!(proj.count("it_bin"), 3, "second --nocapture plain run must hit");
    assert_eq!(r_nc2.stdout, r_nc1.stdout);
    assert!(r_nc2.stderr.contains("bin stderr marker"), "{}", r_nc2.stderr);
    assert!(r_nc2.stderr.contains("Cached demo::it_bin"), "{}", r_nc2.stderr);

    // `--format terse` stdout is never polluted by cache status lines.
    let fmt1 = proj.forge_test(&["--cache-tests", "--test", "it_bin", "--", "--format", "terse"], &[]);
    assert_eq!(fmt1.code, Some(0), "{}", fmt1.stderr);
    assert_eq!(proj.count("it_bin"), 4);
    let fmt2 = proj.forge_test(&["--cache-tests", "--test", "it_bin", "--", "--format", "terse"], &[]);
    assert_eq!(fmt2.code, Some(0), "{}", fmt2.stderr);
    assert_eq!(proj.count("it_bin"), 4);
    assert_eq!(fmt2.stdout, fmt1.stdout);
    assert!(!fmt2.stdout.contains("Cached"), "stdout must stay machine-clean: {}", fmt2.stdout);

    // Modifying ONLY `src/main.rs` (`CARGO_BIN_EXE_demo`) invalidates the integration test key
    // even though `tests/it_bin.rs` itself was untouched!
    proj.write("src/main.rs", "fn main() {\n    println!(\"app-bin v2\");\n}\n");
    let after_bin_edit = proj.forge_test(&["--cache-tests", "--test", "it_bin", "--", "--nocapture"], &[]);
    assert_eq!(after_bin_edit.code, Some(0), "{}", after_bin_edit.stderr);
    assert_eq!(proj.count("it_bin"), 5, "CARGO_BIN_EXE_demo change must invalidate cache");
    assert!(after_bin_edit.stdout.contains("bin said: app-bin v2"), "{}", after_bin_edit.stdout);

    // Bypass in plain mode via `--no-cache` and `FORGE_TEST_CACHE=0`.
    let nc_bypass = proj.forge_test(&["--no-cache", "--test", "it_bin"], &[("FORGE_TEST_CACHE", "1")]);
    assert_eq!(nc_bypass.code, Some(0), "{}", nc_bypass.stderr);
    assert_eq!(proj.count("it_bin"), 6);
    assert!(!nc_bypass.stderr.contains("Cached demo::it_bin"), "{}", nc_bypass.stderr);

    let env_bypass = proj.forge_test(&["--cache-tests", "--test", "it_bin"], &[("FORGE_TEST_CACHE", "0")]);
    assert_eq!(env_bypass.code, Some(0), "{}", env_bypass.stderr);
    assert_eq!(proj.count("it_bin"), 7);
    assert!(!env_bypass.stderr.contains("Cached demo::it_bin"), "{}", env_bypass.stderr);
}

#[test]
fn failures_flaky_passes_custom_runners_and_corruption_fail_closed() {
    let proj = Project::new("soundness", "");

    // 1. Failing tests are NEVER cached.
    let f1 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "--ignored", "unit_fail"], &[]);
    assert_eq!(f1.code, Some(100), "{}", f1.stderr);
    assert_eq!(proj.count("unit_fail"), 1);
    let f2 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "--ignored", "unit_fail"], &[]);
    assert_eq!(f2.code, Some(100), "{}", f2.stderr);
    assert_eq!(proj.count("unit_fail"), 2, "failing test must never be cached");
    assert!(!f2.stderr.contains("CACHED ["), "{}", f2.stderr);

    // Plain mode also never caches failing tests.
    let pf1 = proj.forge_test(&["--cache-tests", "--lib", "unit_fail", "--", "--ignored"], &[]);
    assert_eq!(pf1.code, Some(101), "{}", pf1.stderr);
    assert_eq!(proj.count("unit_fail"), 3);
    let pf2 = proj.forge_test(&["--cache-tests", "--lib", "unit_fail", "--", "--ignored"], &[]);
    assert_eq!(pf2.code, Some(101), "{}", pf2.stderr);
    assert_eq!(proj.count("unit_fail"), 4, "plain mode must never cache failures");

    // 2. Flaky test (fails attempt 1, passes retry 2) is NEVER cached.
    let marker = proj.root.join("flaky.marker");
    let marker_str = marker.to_str().unwrap();
    let fl1 = proj.forge_test(
        &["--fast", "--cache-tests", "--lib", "--ignored", "unit_flaky", "--retries", "2"],
        &[("FLAKY_MARKER", marker_str)],
    );
    assert_eq!(fl1.code, Some(0), "{}", fl1.stderr);
    assert_eq!(proj.count("unit_flaky"), 2, "failed try 1 + passed retry 2");
    assert!(fl1.stderr.contains("FLAKY 2/3 ["), "{}", fl1.stderr);

    // Remove marker so next run proves it re-executes rather than hitting cache.
    fs::remove_file(&marker).unwrap();
    let fl2 = proj.forge_test(
        &["--fast", "--cache-tests", "--lib", "--ignored", "unit_flaky", "--retries", "2"],
        &[("FLAKY_MARKER", marker_str)],
    );
    assert_eq!(fl2.code, Some(0), "{}", fl2.stderr);
    assert_eq!(proj.count("unit_flaky"), 4, "flaky pass must never be cached");
    assert!(!fl2.stderr.contains("CACHED ["), "{}", fl2.stderr);

    // 3. Corrupted / wrong-version verdict records fail closed cleanly without panicking.
    let warm = proj.forge_test(&["--fast", "--cache-tests", "--lib", "unit_pass"], &[]);
    assert_eq!(warm.code, Some(0), "{}", warm.stderr);
    assert_eq!(proj.count("unit_pass"), 1);
    let verdicts = proj.verdict_files();
    assert!(!verdicts.is_empty(), "expected at least one .verdict file");

    // Corrupt payload/magic.
    for v in &verdicts {
        fs::write(v, b"not-a-valid-verdict-record").unwrap();
    }
    let after_corrupt = proj.forge_test(&["--fast", "--cache-tests", "--lib", "unit_pass"], &[]);
    assert_eq!(after_corrupt.code, Some(0), "{}", after_corrupt.stderr);
    assert_eq!(proj.count("unit_pass"), 2, "corrupt record must fail closed and re-run");
    assert!(!after_corrupt.stderr.contains("CACHED ["), "{}", after_corrupt.stderr);

    // Wrong version in otherwise valid-sized record.
    for v in proj.verdict_files() {
        let mut bytes = fs::read(&v).unwrap();
        bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&v, bytes).unwrap();
    }
    let after_ver = proj.forge_test(&["--fast", "--cache-tests", "--lib", "unit_pass"], &[]);
    assert_eq!(after_ver.code, Some(0), "{}", after_ver.stderr);
    assert_eq!(proj.count("unit_pass"), 3, "wrong version must fail closed and re-run");

    // Subsequent run recovers cleanly to a cache hit.
    let recovered = proj.forge_test(&["--fast", "--cache-tests", "--lib", "unit_pass"], &[]);
    assert_eq!(recovered.code, Some(0), "{}", recovered.stderr);
    assert_eq!(proj.count("unit_pass"), 3);
    assert!(recovered.stderr.contains("CACHED ["), "{}", recovered.stderr);

    // 4. Custom target runner fails closed (never cached).
    proj.write("runner.sh", "#!/bin/sh\nexec \"$@\"\n");
    let runner_path = proj.root.join("runner.sh");
    proj.write(
        ".cargo/config.toml",
        &format!("[target.'cfg(unix)']\nrunner = [\"sh\", \"{}\"]\n", runner_path.display()),
    );
    let cr1 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "unit_pass"], &[]);
    assert_eq!(cr1.code, Some(0), "{}", cr1.stderr);
    assert_eq!(proj.count("unit_pass"), 4);
    let cr2 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "unit_pass"], &[]);
    assert_eq!(cr2.code, Some(0), "{}", cr2.stderr);
    assert_eq!(proj.count("unit_pass"), 5, "custom runner must fail closed");
    assert!(!cr2.stderr.contains("CACHED ["), "{}", cr2.stderr);
}

#[test]
fn bounded_size_eviction_and_store_gc_keep_cache_within_budget() {
    let proj = Project::new("eviction", "");
    proj.write(
        "src/lib.rs",
        r#"
#[cfg(test)]
mod tests {
    #[test]
    fn t_alpha() { println!("alpha-{}", std::env::var("SALT").unwrap_or_default()); }
    #[test]
    fn t_beta() { println!("beta-{}", std::env::var("SALT").unwrap_or_default()); }
}
"#,
    );

    // Populate several distinct verdict entries with distinct salts.
    for i in 0..4 {
        let salt = format!("s{i}");
        let r = proj.forge_test(&["--fast", "--cache-tests", "--lib"], &[("SALT", &salt)]);
        assert_eq!(r.code, Some(0), "{}", r.stderr);
    }
    let before_files = proj.verdict_files();
    assert!(before_files.len() >= 8, "expected >= 8 verdicts, got {}", before_files.len());
    let before_bytes = proj.total_verdict_dir_bytes();
    assert!(before_bytes > 800, "before_bytes={before_bytes}");

    // Stamp deterministic ascending mtimes so eviction order is strict.
    let base = SystemTime::now() - Duration::from_secs(1000);
    for (idx, p) in before_files.iter().enumerate() {
        fs::File::options()
            .write(true)
            .open(p)
            .unwrap()
            .set_modified(base + Duration::from_secs((idx as u64) * 10))
            .unwrap();
    }
    let oldest_path = before_files[0].clone();

    // Run one more cached test with a tight FORGE_TEST_CACHE_MAX_BYTES cap (~half of current size).
    let cap = (before_bytes / 2).max(500);
    let cap_str = cap.to_string();
    let bounded = proj.forge_test(
        &["--fast", "--cache-tests", "--lib", "t_alpha"],
        &[("SALT", "final"), ("FORGE_TEST_CACHE_MAX_BYTES", &cap_str)],
    );
    assert_eq!(bounded.code, Some(0), "{}", bounded.stderr);
    let after_bytes = proj.total_verdict_dir_bytes();
    assert!(
        after_bytes <= cap,
        "verdict cache must stay <= {cap} bytes after eviction, got {after_bytes}"
    );
    assert!(!oldest_path.exists(), "oldest verdict entry should have been evicted");

    // `forge store gc --all` cleans the verdict cache namespace cleanly.
    let gc = Command::new(env!("CARGO_BIN_EXE_forge"))
        .args(["store", "gc", "--all"])
        .current_dir(&proj.root)
        .env("FORGE_HOME", proj.root.join("home"))
        .env_remove("FORGE_STORE")
        .output()
        .unwrap();
    assert!(gc.status.success(), "{}", String::from_utf8_lossy(&gc.stderr));
    assert_eq!(proj.total_verdict_dir_bytes(), 0, "gc --all must clear test-verdicts");
}

#[test]
fn cached_run_skips_slow_test_execution_measurably() {
    let proj = Project::new("speedup", "");
    proj.write(
        "src/lib.rs",
        r#"
#[cfg(test)]
mod tests {
    #[test]
    fn slow_one() {
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    #[test]
    fn slow_two() {
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}
"#,
    );
    // Warm compilation first so we compare test execution time cleanly.
    let build = proj.forge_test(&["--no-run", "--lib"], &[]);
    assert_eq!(build.code, Some(0), "{}", build.stderr);

    let cold = proj.forge_test(&["--fast", "--cache-tests", "-j1", "--lib"], &[]);
    assert_eq!(cold.code, Some(0), "{}", cold.stderr);
    assert!(cold.elapsed >= Duration::from_millis(450), "cold={:?}", cold.elapsed);

    let warm = proj.forge_test(&["--fast", "--cache-tests", "-j1", "--lib"], &[]);
    assert_eq!(warm.code, Some(0), "{}", warm.stderr);
    assert_eq!(warm.summary(), "2 tests run: 2 passed (2 cached)", "{}", warm.stderr);
    assert!(
        warm.elapsed < cold.elapsed,
        "warm cached run ({:?}) should be faster than cold run ({:?})",
        warm.elapsed,
        cold.elapsed
    );
}

#[test]
fn local_shared_library_modification_invalidates_verdict_cache() {
    let proj = Project::new("dylib-invalidation", "build = \"build.rs\"\n");
    let lib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("liblocaldep.{lib_ext}");
    proj.write(
        "dep_src.rs",
        "#[no_mangle]\npub extern \"C\" fn dep_magic() -> i32 { 7 }\n",
    );
    proj.write(
        "build.rs",
        &format!(
            r#"
use std::path::PathBuf;
use std::process::Command;

fn main() {{
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let lib_dir = out.join("native-libs");
    std::fs::create_dir_all(&lib_dir).unwrap();
    let lib_path = lib_dir.join("{lib_name}");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let mut cmd = Command::new(rustc);
    cmd.args(["--crate-type", "cdylib", "dep_src.rs", "-o"]).arg(&lib_path);
    #[cfg(target_os = "macos")]
    cmd.args(["-C", "link-arg=-Wl,-install_name,@rpath/{lib_name}"]);
    let status = cmd.status().unwrap();
    assert!(status.success(), "building cdylib failed");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    std::fs::write(manifest_dir.join("dylib_path.txt"), lib_path.to_str().unwrap()).unwrap();
    println!("cargo:rustc-link-search=native={{}}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=localdep");
    println!("cargo:rerun-if-changed=dep_src.rs");
}}
"#
        ),
    );
    proj.write(
        "src/lib.rs",
        r#"
extern "C" {
    fn dep_magic() -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_local_dylib() {
        if let Ok(dir) = std::env::var("COUNTER_DIR") {
            let path = std::path::Path::new(&dir).join("dylib.count");
            let prev: u64 = std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            std::fs::write(&path, (prev + 1).to_string()).unwrap();
        }
        let val = unsafe { dep_magic() };
        println!("dep_magic={val}");
        assert!(val == 7 || val == 9, "unexpected val={val}");
    }
}
"#,
    );

    // Run 1: cold miss -> runs and caches.
    let r1 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "--no-capture"], &[]);
    assert_eq!(r1.code, Some(0), "stdout: {}\nstderr: {}", r1.stdout, r1.stderr);
    assert_eq!(proj.count("dylib"), 1);
    assert!(r1.stdout.contains("dep_magic=7"), "{}", r1.stdout);

    // Run 2: warm hit -> does NOT re-execute.
    let r2 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "--no-capture"], &[]);
    assert_eq!(r2.code, Some(0), "{}", r2.stderr);
    assert_eq!(proj.count("dylib"), 1, "expected cache hit with unchanged dylib");
    assert!(r2.stderr.contains("CACHED ["), "{}", r2.stderr);

    // Replace the local shared library in place WITHOUT recompiling the test binary!
    let dylib_path = PathBuf::from(
        fs::read_to_string(proj.root.join("dylib_path.txt"))
            .expect("build.rs should have recorded compiled local shared library path")
            .trim(),
    );
    assert!(dylib_path.is_file(), "missing {}", dylib_path.display());
    let v2_src = proj.root.join("dep_src_v2.rs");
    fs::write(&v2_src, "#[no_mangle]\npub extern \"C\" fn dep_magic() -> i32 { 9 }\n").unwrap();
    let mut rc = Command::new("rustc");
    rc.args(["--crate-type", "cdylib"])
        .arg(&v2_src)
        .arg("-o")
        .arg(&dylib_path);
    #[cfg(target_os = "macos")]
    rc.args(["-C", &format!("link-arg=-Wl,-install_name,@rpath/{lib_name}")]);
    assert!(rc.status().unwrap().success());

    // Run 3: test binary itself is unchanged, ONLY the local `.so`/`.dylib` changed ->
    // verdict cache key MUST invalidate and re-execute the test!
    let r3 = proj.forge_test(&["--fast", "--cache-tests", "--lib", "--no-capture"], &[]);
    assert_eq!(r3.code, Some(0), "stdout: {}\nstderr: {}", r3.stdout, r3.stderr);
    assert_eq!(proj.count("dylib"), 2, "local shared library change must invalidate verdict cache");
    assert!(r3.stdout.contains("dep_magic=9"), "{}", r3.stdout);
    assert!(!r3.stderr.contains("CACHED ["), "{}", r3.stderr);
}

#[test]
fn plain_forge_test_still_runs_doctests_uncached_while_caching_binaries() {
    let proj = Project::new("doctests", "");
    proj.write(
        "src/lib.rs",
        r#"
/// ```
/// assert_eq!(demo::double(21), 42);
/// ```
pub fn double(x: u32) -> u32 {
    x * 2
}

#[cfg(test)]
mod tests {
    #[test]
    fn unit_ok() {
        if let Ok(dir) = std::env::var("COUNTER_DIR") {
            let path = std::path::Path::new(&dir).join("doc_unit.count");
            let prev: u64 = std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            std::fs::write(&path, (prev + 1).to_string()).unwrap();
        }
        assert_eq!(super::double(3), 6);
    }
}
"#,
    );
    // Remove extra test/main so output is compact and focused.
    let _ = fs::remove_file(proj.root.join("src/main.rs"));
    let _ = fs::remove_file(proj.root.join("tests/it_bin.rs"));

    // Run 1: executes unit binary + doctests.
    let r1 = proj.forge_test(&["--cache-tests"], &[]);
    assert_eq!(r1.code, Some(0), "stdout: {}\nstderr: {}", r1.stdout, r1.stderr);
    assert_eq!(proj.count("doc_unit"), 1);
    assert!(r1.stdout.contains("Doc-tests demo") || r1.stderr.contains("Doc-tests demo"), "stdout:\n{}\nstderr:\n{}", r1.stdout, r1.stderr);

    // Run 2: unit binary hits cache (counter unchanged), doctests still run uncached.
    let r2 = proj.forge_test(&["--cache-tests"], &[]);
    assert_eq!(r2.code, Some(0), "stdout: {}\nstderr: {}", r2.stdout, r2.stderr);
    assert_eq!(proj.count("doc_unit"), 1, "unit binary must hit verdict cache");
    assert!(r2.stderr.contains("Cached demo"), "{}", r2.stderr);
    assert!(r2.stdout.contains("Doc-tests demo") || r2.stderr.contains("Doc-tests demo"), "stdout:\n{}\nstderr:\n{}", r2.stdout, r2.stderr);

    // Explicit `--doc` bypasses verdict cache cleanly.
    let doc_only = proj.forge_test(&["--cache-tests", "--doc"], &[]);
    assert_eq!(doc_only.code, Some(0), "{}", doc_only.stderr);
    assert!(!doc_only.stderr.contains("Cached demo"), "{}", doc_only.stderr);
}
