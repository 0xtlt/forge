//! End-to-end integration tests for `forge test` / `forge test --fast`
//! content-addressed test verdict caching.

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
        if let Ok(mode) = std::env::var("CHANGE_ON_LIST") {
            std::fs::write("fixture", "changed during discovery").unwrap();
            if mode == "list" {
                if !args.iter().any(|a| a == "--ignored") {
                    println!("one: test");
                }
                return;
            }
        }
        eprintln!("custom harness rejects --list");
        std::process::exit(2);
    }
    if args.iter().any(|a| a == "--exit-three") {
        std::process::exit(3);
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
    base: PathBuf,
    root: PathBuf,
    counter_dir: PathBuf,
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.base);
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
        // Keep instrumentation and the store outside the package under test.
        let base = dir.canonicalize().unwrap();
        let root = base.join("pkg");
        let counter_dir = base.join("counters");
        fs::create_dir_all(&counter_dir).unwrap();
        let proj = Self { base, root, counter_dir };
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
        self.base.join("home/store")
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

    fn cached_test(&self, args: &[&str], env: &[(&str, &str)]) -> Run {
        let mut settings = vec![("FORGE_EXPERIMENTAL_TEST_CACHE", "1")];
        settings.extend_from_slice(env);
        self.forge_test(args, &settings)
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
        .env("FORGE_HOME", self.base.join("home"))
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
    // Keep the profile's executable set stable when switching targets below.
    let built = proj.forge_test(&["--no-run", "--test", "custom"], &[]);
    assert_eq!(built.code, Some(0), "{}", built.stderr);

    // Without an explicit opt-in, tests run every time.
    let r = proj.forge_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(r.code, Some(0), "{}", r.stderr);
    assert_eq!(proj.count("unit_pass"), 1);
    let r = proj.forge_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(r.code, Some(0), "{}", r.stderr);
    assert_eq!(proj.count("unit_pass"), 2, "default mode must not cache");

    // The first opt-in run executes and writes verdicts.
    let r1 = proj.cached_test(&["--fast", "--lib", "--junit", "target/junit-cold.xml"], &[]);
    assert_eq!(r1.code, Some(0), "{}", r1.stderr);
    assert_eq!(proj.count("unit_pass"), 3);
    assert_eq!(proj.count("unit_other"), 1);
    assert!(r1.stderr.contains("PASS ["), "{}", r1.stderr);
    assert!(!r1.stderr.contains("CACHED ["), "{}", r1.stderr);
    assert_eq!(r1.summary(), "2 tests run: 2 passed, 3 skipped", "{}", r1.stderr);

    // A hit must avoid executing the binary.
    let r2 = proj.cached_test(&["--fast", "--lib", "--junit", "target/junit-warm.xml"], &[]);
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
    let nc1 = proj.cached_test(&["--fast", "--lib", "--no-capture", "unit_pass"], &[]);
    assert_eq!(nc1.code, Some(0), "{}", nc1.stderr);
    assert_eq!(proj.count("unit_pass"), 4, "--no-capture must miss merged-capture entry");
    assert!(nc1.stdout.contains("unit stdout val=42 mode=default"), "{}", nc1.stdout);
    assert!(nc1.stderr.contains("unit stderr val=42 mode=default"), "{}", nc1.stderr);

    let nc2 = proj.cached_test(&["--fast", "--lib", "--no-capture", "unit_pass"], &[]);
    assert_eq!(nc2.code, Some(0), "{}", nc2.stderr);
    assert_eq!(proj.count("unit_pass"), 4, "second --no-capture run must hit cache");
    assert!(nc2.stderr.contains("CACHED ["), "{}", nc2.stderr);
    assert!(nc2.stdout.contains("unit stdout val=42 mode=default"), "replayed stdout: {}", nc2.stdout);
    assert!(nc2.stderr.contains("unit stderr val=42 mode=default"), "replayed stderr: {}", nc2.stderr);

    // Changing an environment variable invalidates the key and re-runs.
    let env_run = proj.cached_test(
        &["--fast", "--lib", "--no-capture", "unit_pass"],
        &[("TEST_MODE", "custom_env")],
    );
    assert_eq!(env_run.code, Some(0), "{}", env_run.stderr);
    assert_eq!(proj.count("unit_pass"), 5, "env var change must invalidate cache");
    assert!(env_run.stdout.contains("mode=custom_env"), "{}", env_run.stdout);

    // Whole-binary custom harness (`harness = false`): caches pass & invalidates on arg change.
    let ch1 = proj.cached_test(&["--fast", "--test", "custom", "--no-capture"], &[]);
    assert_eq!(ch1.code, Some(0), "{}", ch1.stderr);
    assert_eq!(proj.count("custom"), 1);
    assert!(ch1.stdout.contains("custom-ok args=[]"), "{}", ch1.stdout);
    assert!(ch1.stderr.contains("custom-stderr args=[]"), "{}", ch1.stderr);

    let ch2 = proj.cached_test(&["--fast", "--test", "custom", "--no-capture"], &[]);
    assert_eq!(ch2.code, Some(0), "{}", ch2.stderr);
    assert_eq!(proj.count("custom"), 1, "custom harness cache hit must not spawn binary");
    assert!(ch2.stderr.contains("CACHED ["), "{}", ch2.stderr);
    assert!(ch2.stdout.contains("custom-ok args=[]"), "{}", ch2.stdout);
    assert!(ch2.stderr.contains("custom-stderr args=[]"), "{}", ch2.stderr);

    // Changing CLI filter/arg for custom harness invalidates key.
    let ch3 = proj.cached_test(&["--fast", "--test", "custom", "--no-capture", "--", "--flag"], &[]);
    assert_eq!(ch3.code, Some(0), "{}", ch3.stderr);
    assert_eq!(proj.count("custom"), 2, "custom harness arg change must invalidate cache");
    assert!(ch3.stdout.contains("custom-ok args=[\"--flag\"]"), "{}", ch3.stdout);

    let failed = proj.cached_test(&["--test", "custom", "--", "--exit-three"], &[]);
    assert_eq!(failed.code, Some(3), "{}", failed.stderr);
    let all = proj.cached_test(&["--no-fail-fast", "--test", "custom", "--", "--exit-three"], &[]);
    assert_eq!(all.code, Some(101), "{}", all.stderr);

    // Disabling the store takes precedence over the opt-in.
    let bypass_flag = proj.cached_test(&["--fast", "--no-store", "--lib", "unit_pass"], &[]);
    assert_eq!(bypass_flag.code, Some(0), "{}", bypass_flag.stderr);
    assert_eq!(proj.count("unit_pass"), 6, "--no-store must bypass cache");
    assert!(!bypass_flag.stderr.contains("CACHED ["), "{}", bypass_flag.stderr);

    let bypass_env = proj.forge_test(
        &["--fast", "--lib", "unit_pass"],
        &[("FORGE_EXPERIMENTAL_TEST_CACHE", "0")],
    );
    assert_eq!(bypass_env.code, Some(0), "{}", bypass_env.stderr);
    assert_eq!(proj.count("unit_pass"), 7, "FORGE_EXPERIMENTAL_TEST_CACHE=0 must bypass cache");
    assert!(!bypass_env.stderr.contains("CACHED ["), "{}", bypass_env.stderr);

    // Exclusions force only matching tests to execute.
    let skip_run = proj.cached_test(
        &["--fast", "--lib"],
        &[("FORGE_EXPERIMENTAL_TEST_CACHE_EXCLUDE", "unit_pass")],
    );
    assert_eq!(skip_run.code, Some(0), "{}", skip_run.stderr);
    assert_eq!(proj.count("unit_pass"), 8, "skipped test must execute");
    assert_eq!(proj.count("unit_other"), 1, "non-skipped test must hit cache");
    assert_eq!(skip_run.summary(), "2 tests run: 2 passed (1 cached), 3 skipped", "{}", skip_run.stderr);

    // Recompiling after editing source code invalidates the binary hash and re-runs.
    proj.write("src/lib.rs", &LIB.replace("println!(\"other stdout\")", "println!(\"other stdout v2\")"));
    let edited = proj.cached_test(&["--fast", "--lib"], &[]);
    assert_eq!(edited.code, Some(0), "{}", edited.stderr);
    assert_eq!(proj.count("unit_pass"), 9, "recompiled binary must miss cache");
    assert_eq!(proj.count("unit_other"), 2, "recompiled binary must miss cache");
    assert!(!edited.stderr.contains("CACHED ["), "{}", edited.stderr);

    // Neither form of discovery may publish a result for the old inputs.
    for mode in ["list", "custom"] {
        proj.write("fixture", "before");
        let before = proj.total_verdict_dir_bytes();
        let run = proj.cached_test(&["--fast", "--test", "custom"], &[("CHANGE_ON_LIST", mode)]);
        assert_eq!(run.code, Some(0), "{}", run.stderr);
        assert_eq!(fs::read_to_string(proj.root.join("fixture")).unwrap(), "changed during discovery");
        assert_eq!(proj.total_verdict_dir_bytes(), before, "{}", run.stderr);
    }
}

#[test]
fn plain_forge_test_caches_whole_binaries_and_tracks_cargo_bin_exe() {
    let proj = Project::new("plain-and-bin", "");

    // The first plain invocation executes the whole binary.
    let r1 = proj.cached_test(&["--test", "it_bin"], &[]);
    assert_eq!(r1.code, Some(0), "stdout: {}\nstderr: {}", r1.stdout, r1.stderr);
    assert_eq!(proj.count("it_bin"), 1);
    assert!(r1.stdout.contains("test invokes_pkg_bin ... ok"), "{}", r1.stdout);

    // Run 2 (warm hit): does NOT spawn binary; replays exact stdout & shows Cached on stderr.
    let r2 = proj.cached_test(&["--test", "it_bin"], &[]);
    assert_eq!(r2.code, Some(0), "stdout: {}\nstderr: {}", r2.stdout, r2.stderr);
    assert_eq!(proj.count("it_bin"), 1, "plain forge test hit must not execute binary");
    assert_eq!(r2.stdout, r1.stdout, "exact stdout must be replayed");
    assert!(r2.stderr.contains("Cached demo::it_bin"), "{}", r2.stderr);

    // Changing CLI filter invalidates key in plain mode.
    let r_filt = proj.cached_test(&["--test", "it_bin", "invokes_pkg_bin"], &[]);
    assert_eq!(r_filt.code, Some(0), "{}", r_filt.stderr);
    assert_eq!(proj.count("it_bin"), 2, "filter change must miss cache");

    // Changing `--nocapture` invalidates key and replays exact stdout + stderr on hit.
    let r_nc1 = proj.cached_test(&["--test", "it_bin", "--", "--nocapture"], &[]);
    assert_eq!(r_nc1.code, Some(0), "{}", r_nc1.stderr);
    assert_eq!(proj.count("it_bin"), 3);
    assert!(r_nc1.stdout.contains("bin said: app-bin v1"), "{}", r_nc1.stdout);
    assert!(r_nc1.stderr.contains("bin stderr marker"), "{}", r_nc1.stderr);

    let r_nc2 = proj.cached_test(&["--test", "it_bin", "--", "--nocapture"], &[]);
    assert_eq!(r_nc2.code, Some(0), "{}", r_nc2.stderr);
    assert_eq!(proj.count("it_bin"), 3, "second --nocapture plain run must hit");
    assert_eq!(r_nc2.stdout, r_nc1.stdout);
    assert!(r_nc2.stderr.contains("bin stderr marker"), "{}", r_nc2.stderr);
    assert!(r_nc2.stderr.contains("Cached demo::it_bin"), "{}", r_nc2.stderr);

    // `--format terse` stdout is never polluted by cache status lines.
    let fmt1 = proj.cached_test(&["--test", "it_bin", "--", "--format", "terse"], &[]);
    assert_eq!(fmt1.code, Some(0), "{}", fmt1.stderr);
    assert_eq!(proj.count("it_bin"), 4);
    let fmt2 = proj.cached_test(&["--test", "it_bin", "--", "--format", "terse"], &[]);
    assert_eq!(fmt2.code, Some(0), "{}", fmt2.stderr);
    assert_eq!(proj.count("it_bin"), 4);
    assert_eq!(fmt2.stdout, fmt1.stdout);
    assert!(!fmt2.stdout.contains("Cached"), "stdout must stay machine-clean: {}", fmt2.stdout);

    // Modifying ONLY `src/main.rs` (`CARGO_BIN_EXE_demo`) invalidates the integration test key
    // even though `tests/it_bin.rs` itself was untouched!
    proj.write("src/main.rs", "fn main() {\n    println!(\"app-bin v2\");\n}\n");
    let after_bin_edit = proj.cached_test(&["--test", "it_bin", "--", "--nocapture"], &[]);
    assert_eq!(after_bin_edit.code, Some(0), "{}", after_bin_edit.stderr);
    assert_eq!(proj.count("it_bin"), 5, "CARGO_BIN_EXE_demo change must invalidate cache");
    assert!(after_bin_edit.stdout.contains("bin said: app-bin v2"), "{}", after_bin_edit.stdout);

    // Exercise every bypass against the same warm entry.
    let args = ["--test", "it_bin", "--", "--nocapture"];
    let warm = proj.cached_test(&args, &[]);
    assert!(warm.stderr.contains("Cached demo::it_bin"), "{}", warm.stderr);
    let excluded = proj.cached_test(&args, &[("FORGE_EXPERIMENTAL_TEST_CACHE_EXCLUDE", "demo::it_*")]);
    let disabled = proj.forge_test(&args, &[("FORGE_EXPERIMENTAL_TEST_CACHE", "0")]);
    let default = proj.forge_test(&args, &[]);
    let no_store = proj.cached_test(&["--no-store", "--test", "it_bin", "--", "--nocapture"], &[]);
    for run in [excluded, disabled, default, no_store] {
        assert_eq!(run.code, Some(0), "{}", run.stderr);
        assert!(!run.stderr.contains("Cached demo::it_bin"), "{}", run.stderr);
    }
    assert_eq!(proj.count("it_bin"), 9);
}

#[test]
fn failures_flaky_passes_and_corruption_fail_closed() {
    let proj = Project::new("soundness", "");

    // 1. Failing tests are NEVER cached.
    let f1 = proj.cached_test(&["--fast", "--lib", "--ignored", "unit_fail"], &[]);
    assert_eq!(f1.code, Some(100), "{}", f1.stderr);
    assert_eq!(proj.count("unit_fail"), 1);
    let f2 = proj.cached_test(&["--fast", "--lib", "--ignored", "unit_fail"], &[]);
    assert_eq!(f2.code, Some(100), "{}", f2.stderr);
    assert_eq!(proj.count("unit_fail"), 2, "failing test must never be cached");
    assert!(!f2.stderr.contains("CACHED ["), "{}", f2.stderr);

    // Plain mode also never caches failing tests.
    let pf1 = proj.cached_test(&["--lib", "unit_fail", "--", "--ignored"], &[]);
    assert_eq!(pf1.code, Some(101), "{}", pf1.stderr);
    assert_eq!(proj.count("unit_fail"), 3);
    let pf2 = proj.cached_test(&["--lib", "unit_fail", "--", "--ignored"], &[]);
    assert_eq!(pf2.code, Some(101), "{}", pf2.stderr);
    assert_eq!(proj.count("unit_fail"), 4, "plain mode must never cache failures");

    // 2. Flaky test (fails attempt 1, passes retry 2) is NEVER cached.
    let marker = proj.base.join("flaky.marker");
    let marker_str = marker.to_str().unwrap();
    let fl1 = proj.cached_test(
        &["--fast", "--lib", "--ignored", "unit_flaky", "--retries", "2"],
        &[("FLAKY_MARKER", marker_str)],
    );
    assert_eq!(fl1.code, Some(0), "{}", fl1.stderr);
    assert_eq!(proj.count("unit_flaky"), 2, "failed try 1 + passed retry 2");
    assert!(fl1.stderr.contains("FLAKY 2/3 ["), "{}", fl1.stderr);

    // Remove marker so next run proves it re-executes rather than hitting cache.
    fs::remove_file(&marker).unwrap();
    let fl2 = proj.cached_test(
        &["--fast", "--lib", "--ignored", "unit_flaky", "--retries", "2"],
        &[("FLAKY_MARKER", marker_str)],
    );
    assert_eq!(fl2.code, Some(0), "{}", fl2.stderr);
    assert_eq!(proj.count("unit_flaky"), 4, "flaky pass must never be cached");
    assert!(!fl2.stderr.contains("CACHED ["), "{}", fl2.stderr);

    // 3. Corrupted / wrong-version verdict records fail closed cleanly without panicking.
    let warm = proj.cached_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(warm.code, Some(0), "{}", warm.stderr);
    assert_eq!(proj.count("unit_pass"), 1);
    let verdicts = proj.verdict_files();
    assert!(!verdicts.is_empty(), "expected at least one .verdict file");

    // Corrupt payload/magic.
    for v in &verdicts {
        fs::write(v, b"not-a-valid-verdict-record").unwrap();
    }
    let after_corrupt = proj.cached_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(after_corrupt.code, Some(0), "{}", after_corrupt.stderr);
    assert_eq!(proj.count("unit_pass"), 2, "corrupt record must fail closed and re-run");
    assert!(!after_corrupt.stderr.contains("CACHED ["), "{}", after_corrupt.stderr);

    // Wrong version in otherwise valid-sized record.
    for v in proj.verdict_files() {
        let mut bytes = fs::read(&v).unwrap();
        bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&v, bytes).unwrap();
    }
    let after_ver = proj.cached_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(after_ver.code, Some(0), "{}", after_ver.stderr);
    assert_eq!(proj.count("unit_pass"), 3, "wrong version must fail closed and re-run");

    // Subsequent run recovers cleanly to a cache hit.
    let recovered = proj.cached_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(recovered.code, Some(0), "{}", recovered.stderr);
    assert_eq!(proj.count("unit_pass"), 3);
    assert!(recovered.stderr.contains("CACHED ["), "{}", recovered.stderr);
}

#[cfg(unix)]
#[test]
fn custom_target_runner_is_never_cached() {
    let proj = Project::new("custom-runner", "");
    proj.write("runner.sh", "#!/bin/sh\nexec \"$@\"\n");
    let runner_path = proj.root.join("runner.sh");
    proj.write(
        ".cargo/config.toml",
        &format!("[target.'cfg(unix)']\nrunner = [\"sh\", \"{}\"]\n", runner_path.display()),
    );
    let cr1 = proj.cached_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(cr1.code, Some(0), "{}", cr1.stderr);
    assert_eq!(proj.count("unit_pass"), 1);
    let cr2 = proj.cached_test(&["--fast", "--lib", "unit_pass"], &[]);
    assert_eq!(cr2.code, Some(0), "{}", cr2.stderr);
    assert_eq!(proj.count("unit_pass"), 2, "custom runner must fail closed");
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
        let r = proj.cached_test(&["--fast", "--lib"], &[("SALT", &salt)]);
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

    // Run one more cached test with a tight FORGE_EXPERIMENTAL_TEST_CACHE_MAX_BYTES cap (~half of current size).
    let cap = (before_bytes / 2).max(500);
    let cap_str = cap.to_string();
    let bounded = proj.cached_test(
        &["--fast", "--lib", "t_alpha"],
        &[("SALT", "final"), ("FORGE_EXPERIMENTAL_TEST_CACHE_MAX_BYTES", &cap_str)],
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
        .env("FORGE_HOME", proj.base.join("home"))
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

    let cold = proj.cached_test(&["--fast", "-j1", "--lib"], &[]);
    assert_eq!(cold.code, Some(0), "{}", cold.stderr);
    assert!(cold.elapsed >= Duration::from_millis(450), "cold={:?}", cold.elapsed);

    let warm = proj.cached_test(&["--fast", "-j1", "--lib"], &[]);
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
    let lib_name = format!("{}localdep{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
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
    #[cfg(target_env = "msvc")]
    std::fs::copy(lib_path.with_extension("dll.lib"), lib_dir.join("localdep.lib")).unwrap();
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
    let r1 = proj.cached_test(&["--fast", "--lib", "--no-capture"], &[]);
    assert_eq!(r1.code, Some(0), "stdout: {}\nstderr: {}", r1.stdout, r1.stderr);
    assert_eq!(proj.count("dylib"), 1);
    assert!(r1.stdout.contains("dep_magic=7"), "{}", r1.stdout);

    // Run 2: warm hit -> does NOT re-execute.
    let r2 = proj.cached_test(&["--fast", "--lib", "--no-capture"], &[]);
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
    let v2_src = proj.base.join("dep_src_v2.rs");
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
    let r3 = proj.cached_test(&["--fast", "--lib", "--no-capture"], &[]);
    assert_eq!(r3.code, Some(0), "stdout: {}\nstderr: {}", r3.stdout, r3.stderr);
    assert_eq!(proj.count("dylib"), 2, "local shared library change must invalidate verdict cache");
    assert!(r3.stdout.contains("dep_magic=9"), "{}", r3.stdout);
    assert!(!r3.stderr.contains("CACHED ["), "{}", r3.stderr);
}

#[test]
fn profile_executable_changes_invalidate_unit_tests_without_a_bin_env_var() {
    let proj = Project::new("profile-helper", "");
    proj.write("src/lib.rs", r#"
#[test]
fn calls_helper() {
    let exe = format!("target/debug/tool{}", std::env::consts::EXE_SUFFIX);
    let replacement = std::path::Path::new("target/replacement");
    if replacement.exists() {
        std::fs::copy(replacement, &exe).unwrap();
        std::fs::remove_file(replacement).unwrap();
    }
    assert!(std::process::Command::new(exe).status().unwrap().success());
}
"#);
    let profile = proj.root.join("target/debug");
    fs::create_dir_all(&profile).unwrap();
    let helper = profile.join(format!("tool{}", std::env::consts::EXE_SUFFIX));
    let build = |code| {
        let source = proj.base.join("tool.rs");
        fs::write(&source, format!("fn main() {{ std::process::exit({code}) }}")).unwrap();
        assert!(Command::new("rustc").arg(source).arg("-o").arg(&helper).status().unwrap().success());
    };
    build(0);
    let args = ["--lib"];
    let cold = proj.cached_test(&args, &[]);
    assert_eq!(cold.code, Some(0), "{}", cold.stderr);
    let hit = proj.cached_test(&args, &[]);
    assert!(hit.stderr.contains("Cached demo"), "{}", hit.stderr);

    // Prepare with a failing helper, then replace it in place after hashing.
    // The resulting pass must never be published under the failing key.
    let passing = proj.base.join("passing");
    let failing = proj.base.join("failing");
    let replacement = proj.root.join("target/replacement");
    let before = proj.verdict_files();
    fs::copy(&helper, &passing).unwrap();
    build(1);
    fs::copy(&helper, &failing).unwrap();
    for (args, code) in [(&["--lib"][..], 101), (&["--fast", "--lib"], 100)] {
        fs::copy(&passing, &replacement).unwrap();
        let raced = proj.cached_test(args, &[]);
        assert_eq!(raced.code, Some(0), "{}\n{}", raced.stdout, raced.stderr);
        assert!(!replacement.exists(), "the test must execute after the helper changes");
        assert_eq!(proj.verdict_files(), before);
        fs::copy(&failing, &helper).unwrap();
        let changed = proj.cached_test(args, &[]);
        assert_eq!(changed.code, Some(code), "{}\n{}", changed.stdout, changed.stderr);
    }
}

#[cfg(unix)]
#[test]
fn incomplete_output_is_not_replayed_as_a_pass() {
    let proj = Project::new("incomplete", "");
    proj.write("src/lib.rs", r#"
#[test]
fn inherits_pipes() {
    let _child = std::process::Command::new("sleep").arg("3").spawn().unwrap();
}
"#);
    for args in [&["--lib"][..], &["--fast", "--lib"]] {
        let run = proj.cached_test(args, &[]);
        assert_eq!(run.code, Some(0), "{}", run.stderr);
        assert!(proj.verdict_files().is_empty(), "{}", run.stderr);
    }
}

#[test]
fn unseeded_shuffle_from_cargo_configuration_bypasses_the_cache() {
    let proj = Project::new("shuffle-env", "");
    proj.write(".cargo/config.toml", "[env]\nRUST_TEST_SHUFFLE = { value = '1', force = true }\n");
    for args in [&["--lib"][..], &["--fast", "--lib"]] {
        let run = proj.cached_test(args, &[]);
        assert_eq!(run.code, Some(0), "{}", run.stderr);
        assert_eq!(proj.total_verdict_dir_bytes(), 0, "{}", run.stderr);
    }
}

#[test]
fn changing_the_callers_pwd_invalidates_a_passing_verdict() {
    let proj = Project::new("caller-pwd", "");
    proj.write("src/lib.rs", r#"
#[test]
fn reads_pwd() {
    let pwd = std::env::var_os("PWD").unwrap();
    assert_eq!(std::fs::canonicalize(pwd).unwrap(), std::fs::canonicalize(".").unwrap());
}
"#);
    let root = proj.root.to_str().unwrap();
    let src = proj.root.join("src");
    for (args, hit, failure) in [(&["--lib"][..], "Cached demo", 101), (&["--fast", "--lib"], "CACHED [", 100)] {
        let cold = proj.cached_test(args, &[("PWD", root)]);
        assert_eq!(cold.code, Some(0), "{}", cold.stderr);
        let warm = proj.cached_test(args, &[("PWD", root)]);
        assert!(warm.stderr.contains(hit), "{}", warm.stderr);

        // The test still runs in the package root. Only the inherited PWD changes.
        let changed = proj.cached_test(args, &[("PWD", src.to_str().unwrap())]);
        assert_eq!(changed.code, Some(failure), "{}\n{}", changed.stdout, changed.stderr);
        assert!(!changed.stderr.contains(hit), "{}", changed.stderr);
    }
}

#[test]
fn package_fixture_edits_invalidate_plain_and_fast_verdicts() {
    let proj = Project::new("fixture", "");
    proj.write("fixtures/value.txt", "good");
    proj.write(
        "src/lib.rs",
        r#"
#[test]
fn reads_fixture() {
    assert_eq!(std::fs::read_to_string("fixtures/value.txt").unwrap(), "good");
}
"#,
    );
    let plain = &["--lib"][..];
    let fast = &["--fast", "--lib"][..];
    for (args, hit) in [(plain, "Cached demo"), (fast, "CACHED [")] {
        let cold = proj.cached_test(args, &[]);
        assert_eq!(cold.code, Some(0), "{}", cold.stderr);
        assert!(!cold.stderr.contains(hit), "{}", cold.stderr);
        let warm = proj.cached_test(args, &[]);
        assert_eq!(warm.code, Some(0), "{}", warm.stderr);
        assert!(warm.stderr.contains(hit), "{}", warm.stderr);
    }

    // Same size, read at runtime. Cargo has no reason to rebuild the binary.
    proj.write("fixtures/value.txt", "oops");
    for (args, code) in [(plain, 101), (fast, 100)] {
        let changed = proj.cached_test(args, &[]);
        assert_eq!(changed.code, Some(code), "{}\n{}", changed.stdout, changed.stderr);
        assert!(changed.stdout.contains("oops") || changed.stderr.contains("oops"));
    }
}

#[test]
fn an_input_changed_during_the_test_prevents_storing_a_pass() {
    let proj = Project::new("changed-during-test", "");
    proj.write("src/lib.rs", r#"
#[test]
fn changes_input() {
    std::fs::write("fixture", "changed while running").unwrap();
}
"#);
    for args in [&["--lib"][..], &["--fast", "--lib"]] {
        proj.write("fixture", "original");
        let run = proj.cached_test(args, &[]);
        assert_eq!(run.code, Some(0), "{}", run.stderr);
        assert!(proj.verdict_files().is_empty(), "{}", run.stderr);
    }
}

#[test]
fn workspace_doctests_keep_features_enabled_by_binary_members() {
    let proj = Project::new("workspace-doc-features", "");
    proj.write("Cargo.toml", "[workspace]\nmembers = ['a', 'cli']\nresolver = '2'\n");
    proj.write("a/Cargo.toml", "[package]\nname = 'a'\nversion = '0.1.0'\nedition = '2021'\n[features]\nfull = []\n");
    proj.write("a/src/lib.rs", r#"
#[cfg(feature = "full")]
/// ```
/// a::full();
/// let dir = std::env::var_os("COUNTER_DIR").unwrap();
/// std::fs::write(std::path::Path::new(&dir).join("full.count"), "1").unwrap();
/// ```
pub fn full() {}
"#);
    proj.write("cli/Cargo.toml", "[package]\nname = 'cli'\nversion = '0.1.0'\nedition = '2021'\n[dependencies]\na = { path = '../a', features = ['full'] }\n");
    proj.write("cli/src/main.rs", "fn main() { a::full(); }\n");

    for warm in [false, true] {
        let run = proj.cached_test(&["--workspace"], &[]);
        assert_eq!(run.code, Some(0), "{}\n{}", run.stdout, run.stderr);
        assert_eq!(run.stderr.contains("Cached cli"), warm, "{}", run.stderr);
        assert_eq!(proj.count("full"), 1, "{}\n{}", run.stdout, run.stderr);
        fs::remove_file(proj.counter_dir.join("full.count")).unwrap();
    }

    let excluded = proj.cached_test(&["--workspace", "--exclude", "cli"], &[]);
    assert_eq!(excluded.code, Some(0), "{}\n{}", excluded.stdout, excluded.stderr);
    assert_eq!(proj.count("full"), 0, "{}", excluded.stderr);
}

#[test]
fn workspace_doctests_preserve_selectors_when_a_dependency_has_the_same_name() {
    let proj = Project::new("workspace-doc-versions", "");
    proj.write("Cargo.toml", "[workspace]\nmembers = ['a']\nexclude = ['old']\nresolver = '2'\n");
    proj.write("old/Cargo.toml", "[package]\nname = 'a'\nversion = '0.1.0'\nedition = '2021'\n");
    proj.write("old/src/lib.rs", "pub fn value() -> u32 { 42 }\n");
    proj.write("a/Cargo.toml", "[package]\nname = 'a'\nversion = '1.0.0'\nedition = '2021'\n[dependencies]\nold = { package = 'a', path = '../old' }\n");
    proj.write("a/src/lib.rs", "/// ```\n/// assert_eq!(a::answer(), 42);\n/// ```\npub fn answer() -> u32 { old::value() }\n");

    // Both selections are valid, but rewriting either as `-p a` is ambiguous.
    for args in [&["--workspace"][..], &["-pa@1.0.0", "answer", "--", "--nocapture"]] {
        let run = proj.cached_test(args, &[]);
        assert_eq!(run.code, Some(0), "{args:?}\n{}\n{}", run.stdout, run.stderr);
        assert!(run.stdout.contains("answer"), "{}\n{}", run.stdout, run.stderr);
    }
}

#[test]
fn workspace_doctests_defer_mixed_library_settings_to_cargo() {
    let proj = Project::new("workspace-mixed-doc", "");
    proj.write("Cargo.toml", "[workspace]\nmembers = ['a', 'b']\nresolver = '2'\n");
    proj.write("a/Cargo.toml", "[package]\nname = 'a'\nversion = '0.1.0'\nedition = '2021'\n[features]\ncheck = []\n");
    proj.write("a/src/lib.rs", r#"
/// ```
/// let dir = std::env::var_os("COUNTER_DIR").unwrap();
/// std::fs::write(std::path::Path::new(&dir).join("doctest.count"), "1").unwrap();
/// ```
pub fn a() {}
"#);
    proj.write("b/Cargo.toml", "[package]\nname = 'b'\nversion = '0.1.0'\nedition = '2021'\n[lib]\ndoctest = false\n[features]\nextra = []\n");
    proj.write("b/src/lib.rs", "/// ```\n/// panic!(\"disabled doctest\");\n/// ```\npub fn b() {}\n");

    for args in [
        &["--workspace"][..],
        &["-pa", "--package=b"],
        &["--all", "--features", "a/check"],
        &["--workspace", "--features=b/extra"],
    ] {
        let run = proj.cached_test(args, &[]);
        assert_eq!(run.code, Some(0), "{args:?}\n{}\n{}", run.stdout, run.stderr);
        assert_eq!(proj.count("doctest"), 1, "{}", run.stderr);
        assert!(!run.stderr.contains("Doc-tests b"), "{}", run.stderr);
        assert!(proj.verdict_files().is_empty(), "{}", run.stderr);
        fs::remove_file(proj.counter_dir.join("doctest.count")).unwrap();
    }
}

#[test]
fn workspace_doctests_run_even_when_the_library_has_no_test_binary() {
    let proj = Project::new("workspace-doc", "");
    proj.write("Cargo.toml", "[workspace]\nmembers = ['a', 'b']\nresolver = '2'\n");
    proj.write("a/Cargo.toml", "[package]\nname = 'a'\nversion = '0.1.0'\nedition = '2021'\n");
    proj.write("a/src/main.rs", "fn main() {}\n");
    proj.write("b/Cargo.toml", "[package]\nname = 'b'\nversion = '0.1.0'\nedition = '2021'\n[lib]\ntest = false\n");
    proj.write("b/src/lib.rs", "/// ```\n/// panic!(\"broken doctest\");\n/// ```\npub fn b() {}\n");

    for args in [&[][..], &["--workspace"], &["-pb"]] {
        let run = proj.cached_test(args, &[]);
        assert_eq!(run.code, Some(101), "{}\n{}", run.stdout, run.stderr);
        assert!(run.stdout.contains("broken doctest"), "{}\n{}", run.stdout, run.stderr);
    }

    // A dependency is still compiled when only the binary package is selected.
    proj.write("Cargo.toml", "[workspace]\nmembers = ['a', 'b']\ndefault-members = ['a']\nresolver = '2'\n");
    proj.write("a/Cargo.toml", "[package]\nname = 'a'\nversion = '0.1.0'\nedition = '2021'\n[dependencies]\nb = { path = '../b' }\n");
    proj.write("a/src/main.rs", "fn main() { b::b(); }\n");
    let selected = proj.cached_test(&["--manifest-path", "b/Cargo.toml"], &[]);
    assert_eq!(selected.code, Some(101), "{}\n{}", selected.stdout, selected.stderr);
    assert!(selected.stdout.contains("broken doctest"), "{}", selected.stdout);
    for args in [
        &[][..],
        &["-p", "a"][..],
        &["--workspace", "--exclude=b"],
        &["--manifest-path=a/Cargo.toml"],
        &["--workspace", "--bins"],
    ] {
        let run = proj.cached_test(args, &[]);
        assert_eq!(run.code, Some(0), "{args:?}\n{}\n{}", run.stdout, run.stderr);
        assert!(!run.stderr.contains("Doc-tests b"), "{}", run.stderr);
    }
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
    let r1 = proj.cached_test(&[], &[]);
    assert_eq!(r1.code, Some(0), "stdout: {}\nstderr: {}", r1.stdout, r1.stderr);
    assert_eq!(proj.count("doc_unit"), 1);
    assert!(r1.stdout.contains("Doc-tests demo") || r1.stderr.contains("Doc-tests demo"), "stdout:\n{}\nstderr:\n{}", r1.stdout, r1.stderr);

    // Run 2: unit binary hits cache (counter unchanged), doctests still run uncached.
    let r2 = proj.cached_test(&[], &[]);
    assert_eq!(r2.code, Some(0), "stdout: {}\nstderr: {}", r2.stdout, r2.stderr);
    assert_eq!(proj.count("doc_unit"), 1, "unit binary must hit verdict cache");
    assert!(r2.stderr.contains("Cached demo"), "{}", r2.stderr);
    assert!(r2.stdout.contains("Doc-tests demo") || r2.stderr.contains("Doc-tests demo"), "stdout:\n{}\nstderr:\n{}", r2.stdout, r2.stderr);

    // Explicit `--doc` bypasses verdict cache cleanly.
    let doc_only = proj.cached_test(&["--doc"], &[]);
    assert_eq!(doc_only.code, Some(0), "{}", doc_only.stderr);
    assert!(!doc_only.stderr.contains("Cached demo"), "{}", doc_only.stderr);
}
