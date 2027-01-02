//! Verifies that changing Forge backend settings (`FORGE_OPT`, etc.) or an
//! in-place rebuilt plugin invalidates rustc's incremental session via
//! `-Aclippy::forge_config_<id>` so stale CGU objects are never reused, while
//! preserving full incremental reuse when the config id is unchanged.

#[cfg(unix)]
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(unix)]
use std::process::Output;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
const FORGE: &str = env!("CARGO_BIN_EXE_forge");

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let exe = if cfg!(windows) { "rustc.exe" } else { "rustc" };
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join(exe);
    if sibling.is_file() { sibling } else { PathBuf::from(exe) }
}

#[cfg(unix)]
fn find_matching_backend() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME")?;
    let plugin_name = if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let out = Command::new(toolchain_rustc()).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let current = String::from_utf8_lossy(&out.stdout);
    fn field<'a>(s: &'a str, name: &str) -> Option<&'a str> {
        s.lines().find_map(|l| l.strip_prefix(name)).map(str::trim)
    }
    let matches_rustc = |candidate: &Path| -> bool {
        if !candidate.is_file() {
            return false;
        }
        let Ok(recorded) = fs::read_to_string(candidate.with_extension("rustc-version")) else {
            return false;
        };
        let same = |name| field(&recorded, name).is_some() && field(&recorded, name) == field(&current, name);
        same("commit-hash: ") && same("host: ")
    };
    let backend_dir = PathBuf::from(home).join(".forge/backend");
    let direct = backend_dir.join(plugin_name);
    if matches_rustc(&direct) {
        return Some(direct);
    }
    for entry in fs::read_dir(&backend_dir).ok()?.flatten() {
        let candidate = entry.path().join(plugin_name);
        if matches_rustc(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn temp_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("forge-incr-cfg-{}-{}-{tag}", std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn rustc_incremental_session_drops_on_forge_config_lint_change_and_accepts_deny_warnings() {
    let dir = temp_dir("rustc-direct");
    let src_dir = dir.join("src");
    let out_dir = dir.join("out");
    let incr_dir = dir.join("incr");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&incr_dir).unwrap();

    fs::write(
        src_dir.join("lib.rs"),
        "#![forbid(warnings)]\n#![deny(unknown_lints)]\npub mod alpha;\npub mod beta;\npub fn both(x: u64) -> u64 { alpha::compute(x).wrapping_add(beta::compute(x)) }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("alpha.rs"),
        "#[inline(never)]\npub fn compute(x: u64) -> u64 { x.wrapping_mul(3).wrapping_add(11) }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("beta.rs"),
        "#[inline(never)]\npub fn compute(x: u64) -> u64 { x.wrapping_mul(7).wrapping_add(29) }\n",
    )
    .unwrap();

    let rustc = toolchain_rustc();

    // Plain rustc with -Dwarnings + -Dunknown-lints + -Aclippy::forge_config_<id> produces empty stderr.
    let warn_check = Command::new(&rustc)
        .args([
            "--crate-name",
            "two_mods",
            "--crate-type=lib",
            "--edition=2021",
            "-Dwarnings",
            "-Dunknown-lints",
            "-Aclippy::forge_config_0123456789abcdef",
        ])
        .arg(src_dir.join("lib.rs"))
        .arg("--out-dir")
        .arg(&out_dir)
        .env_remove("RUSTC_BOOTSTRAP")
        .output()
        .unwrap();
    let warn_stderr = String::from_utf8_lossy(&warn_check.stderr);
    assert!(warn_check.status.success(), "rustc -Dwarnings failed: {warn_stderr}");
    assert!(warn_stderr.is_empty(), "expected empty stderr with -Dwarnings, got:\n{warn_stderr}");

    let run_incr = |config_id: &str| -> String {
        let out = Command::new(&rustc)
            .args([
                "--crate-name",
                "two_mods",
                "--crate-type=lib",
                "--edition=2021",
                "-Ccodegen-units=16",
                "-Zincremental-info",
            ])
            .arg(format!("-Cincremental={}", incr_dir.display()))
            .arg(format!("-Aclippy::forge_config_{config_id}"))
            .arg(src_dir.join("lib.rs"))
            .arg("--out-dir")
            .arg(&out_dir)
            .env("RUSTC_BOOTSTRAP", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "rustc incremental build failed:\n{stderr}");
        stderr
    };

    // Build 1: warm incremental session under config A.
    let _b1 = run_incr("aaaaaaaaaaaaaaaa");

    // Build 2: config B drops the incremental session because lint_opts is tracked.
    let b2 = run_incr("bbbbbbbbbbbbbbbb");
    assert!(
        b2.contains("completely ignoring cache because of differing commandline arguments"),
        "expected rustc to drop incremental session on config id change:\n{b2}",
    );

    // Build 3: repeating config B keeps the incremental session without discarding cache.
    let b3 = run_incr("bbbbbbbbbbbbbbbb");
    assert!(
        !b3.contains("completely ignoring cache"),
        "expected rustc to keep incremental session for unchanged config id:\n{b3}",
    );
    assert!(
        b3.contains("DepGraph Statistics"),
        "expected rustc to load incremental dep-graph for unchanged config id:\n{b3}",
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn wrapper_passes_forge_config_lint_flag_only_to_non_clippy_forge_units() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("wrapper-argv");
    let out_dir = dir.join("target/debug/deps");
    fs::create_dir_all(&out_dir).unwrap();
    let seen = dir.join("seen.txt");

    let make_script = |name: &str| {
        let path = dir.join(name);
        let body = format!("#!/bin/sh\n[ \"$1\" = --ready ] && exit 0\nprintf '%s\\n' \"$@\" > '{}'\n", seen.display());
        fs::write(&path, body).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        while let Err(e) = Command::new(&path).arg("--ready").status() {
            assert_eq!(e.raw_os_error(), Some(libc::ETXTBSY), "{e}");
            std::thread::sleep(Duration::from_millis(10));
        }
        path
    };

    let fake_rustc = make_script("rustc");
    let fake_clippy = make_script("clippy-driver");
    let plugin = dir.join("librustc_codegen_forge.dylib");
    fs::write(&plugin, b"fake-plugin").unwrap();
    let src = dir.join("lib.rs");
    fs::write(&src, "pub fn f() -> u32 { 1 }\n").unwrap();

    let run_wrapper = |compiler: &[&Path], crate_type: &str, with_backend: bool| -> Vec<String> {
        let _ = fs::remove_file(&seen);
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p)) {
                cmd.env_remove(name);
            }
        }
        cmd.env("__FORGE_WRAPPER", "1")
            .env("__FORGE_NO_STORE", "1")
            .env("__FORGE_HOST", "aarch64-apple-darwin")
            .env("__FORGE_RUSTC_ID", "rustc-test-id")
            .env("__FORGE_BACKEND_ID", "backend-test-id")
            .env("__FORGE_STORE", dir.join("store"))
            .env("__FORGE_CONFIG_ID", "0123456789abcdef9999999999999999")
            .env("__FORGE_HOST_CONFIG_ID", "fedcba98765432109999999999999999")
            .env("__FORGE_CHECK_CONFIG_ID", "11112222333344445555666677778888");
        if with_backend {
            cmd.env("__FORGE_BACKEND", &plugin);
        }
        for c in compiler {
            cmd.arg(c);
        }
        cmd.args([
            "--crate-name",
            "demo",
            "--edition=2021",
            "--crate-type",
            crate_type,
            "--emit=dep-info,metadata,link",
            "-C",
            "panic=abort",
            "-C",
            "extra-filename=-abc123",
            "--out-dir",
        ])
        .arg(&out_dir)
        .arg(&src);
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "wrapper failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        fs::read_to_string(&seen)
            .unwrap()
            .lines()
            .filter(|l| l.starts_with("-Aclippy::forge_config_"))
            .map(str::to_owned)
            .collect()
    };

    // Non-clippy Forge unit gets exactly one config lint flag.
    assert_eq!(
        run_wrapper(&[&fake_rustc], "lib", true),
        vec!["-Aclippy::forge_config_0123456789abcdef".to_string()],
    );
    // LLVM unit (no backend) gets none.
    assert!(run_wrapper(&[&fake_rustc], "lib", false).is_empty());
    // Host-scope LLVM unit (proc-macro without host_macros) gets none.
    assert!(run_wrapper(&[&fake_rustc], "proc-macro", true).is_empty());
    // clippy-driver unit gets none.
    assert!(run_wrapper(&[&fake_clippy, &fake_rustc], "lib", true).is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
struct TwoModSandbox {
    root: PathBuf,
}

#[cfg(unix)]
impl TwoModSandbox {
    fn new(tag: &str) -> Self {
        let root = temp_dir(tag);
        let ws = root.join("ws");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"two_mods\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[profile.dev]\nincremental = true\ncodegen-units = 16\npanic = \"abort\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/lib.rs"),
            "pub mod alpha;\npub mod beta;\n\n#[inline(never)]\npub fn combined(x: u64) -> u64 {\n    alpha::compute(x).wrapping_add(beta::compute(x))\n}\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/alpha.rs"),
            "#[inline(never)]\npub fn compute(x: u64) -> u64 {\n    let mut acc = x;\n    for i in 0..8u64 {\n        acc = acc.wrapping_mul(3).wrapping_add(i + 11);\n    }\n    acc\n}\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/beta.rs"),
            "#[inline(never)]\npub fn compute(x: u64) -> u64 {\n    let mut acc = x;\n    for i in 0..8u64 {\n        acc = acc.wrapping_mul(7).wrapping_add(i + 29);\n    }\n    acc\n}\n",
        )
        .unwrap();
        Self { root }
    }

    fn ws(&self) -> PathBuf {
        self.root.join("ws")
    }

    fn build(&self, plugin: &Path, forge_opt: &str) -> Output {
        self.command(&self.ws(), plugin)
            .env("CARGO_INCREMENTAL", "1")
            .env("FORGE_OPT", forge_opt)
            .output()
            .unwrap()
    }

    fn command(&self, ws: &Path, plugin: &Path) -> Command {
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        for ci_var in [
            "CI",
            "GITHUB_ACTIONS",
            "GITLAB_CI",
            "BUILDKITE",
            "CIRCLECI",
            "JENKINS_URL",
            "TF_BUILD",
            "TRAVIS",
            "BITBUCKET_BUILD_NUMBER",
        ] {
            cmd.env_remove(ci_var);
        }
        cmd.args(["build", "--offline"])
            .current_dir(ws)
            .env("FORGE_BACKEND", plugin)
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.root.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("FORGE_TIME", "1")
            .env("CARGO_NET_OFFLINE", "true");
        cmd
    }
}

#[cfg(unix)]
impl Drop for TwoModSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Extracts lowered CGU names from `[forge] cgu <name>: MIR->IR ...` lines.
#[cfg(unix)]
fn lowered_cgus(stderr: &str) -> BTreeSet<String> {
    stderr
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("[forge] cgu ")?;
            let (name, phase) = rest.split_once(": ")?;
            phase.starts_with("MIR->IR").then(|| name.to_string())
        })
        .collect()
}

#[cfg(unix)]
#[test]
fn forge_opt_change_relowers_all_cgus_and_same_opt_reuses() {
    let Some(plugin) = find_matching_backend() else {
        return;
    };

    let sb = TwoModSandbox::new("e2e-opt");

    // Build 1: FORGE_OPT=0 with FORGE_TIME=1 lowers all CGUs and warms incremental cache.
    let out1 = sb.build(&plugin, "0");
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "build 1 (FORGE_OPT=0) failed:\n{stderr1}");
    let cgus1 = lowered_cgus(&stderr1);
    assert!(
        cgus1.len() >= 3 && cgus1.iter().all(|c| !c.contains("-cgu.")),
        "expected multiple incremental CGUs (root + alpha + beta) to be lowered in build 1, got {cgus1:?}\n{stderr1}",
    );
    assert!(
        sb.ws().join("target/debug/incremental").is_dir(),
        "expected build 1 to populate target/debug/incremental:\n{stderr1}",
    );

    // Build 2: FORGE_OPT=3 with FORGE_TIME=1 must drop the O0 incremental session and
    // re-lower EVERY CGU (zero stale O0 CGUs reused).
    let out2 = sb.build(&plugin, "3");
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "build 2 (FORGE_OPT=3) failed:\n{stderr2}");
    let cgus2 = lowered_cgus(&stderr2);
    assert_eq!(
        cgus2, cgus1,
        "expected EVERY CGU from build 1 to be re-lowered after FORGE_OPT=0 -> FORGE_OPT=3:\nbuild 1: {cgus1:?}\nbuild 2: {cgus2:?}\nstderr2:\n{stderr2}",
    );

    // Build 3a: unchanged FORGE_OPT=3 reuses everything (0 CGUs lowered).
    let out3a = sb.build(&plugin, "3");
    let stderr3a = String::from_utf8_lossy(&out3a.stderr);
    assert!(out3a.status.success(), "build 3a (unchanged FORGE_OPT=3) failed:\n{stderr3a}");
    assert!(
        lowered_cgus(&stderr3a).is_empty(),
        "expected 0 CGUs re-lowered on unchanged FORGE_OPT=3:\n{stderr3a}",
    );

    // Build 3b: trailing comment edit forces Cargo to invoke rustc with the same FORGE_OPT=3
    // without shifting debuginfo line numbers; rustc must keep the incremental session and
    // reuse all CGUs (0 CGUs re-lowered).
    std::thread::sleep(Duration::from_millis(50));
    let alpha_path = sb.ws().join("src/alpha.rs");
    let alpha_orig = fs::read_to_string(&alpha_path).unwrap();
    fs::write(&alpha_path, format!("{alpha_orig}\n// trailing comment\n")).unwrap();
    let out3b = sb.build(&plugin, "3");
    let stderr3b = String::from_utf8_lossy(&out3b.stderr);
    assert!(out3b.status.success(), "build 3b (comment edit FORGE_OPT=3) failed:\n{stderr3b}");
    assert!(
        stderr3b.contains("Compiling two_mods"),
        "expected comment edit to invoke rustc:\n{stderr3b}",
    );
    assert!(
        lowered_cgus(&stderr3b).is_empty(),
        "expected 0 CGUs re-lowered on comment-only edit with unchanged FORGE_OPT=3:\n{stderr3b}",
    );

    // Build 4: body edit in alpha only re-lowers a subset of CGUs while reusing untouched modules.
    std::thread::sleep(Duration::from_millis(50));
    fs::write(
        &alpha_path,
        "#[inline(never)]\npub fn compute(x: u64) -> u64 {\n    let mut acc = x;\n    for i in 0..8u64 {\n        acc = acc.wrapping_mul(5).wrapping_add(i + 17);\n    }\n    acc\n}\n",
    )
    .unwrap();
    let out4 = sb.build(&plugin, "3");
    let stderr4 = String::from_utf8_lossy(&out4.stderr);
    assert!(out4.status.success(), "build 4 (alpha body edit FORGE_OPT=3) failed:\n{stderr4}");
    let cgus4 = lowered_cgus(&stderr4);
    assert!(
        !cgus4.is_empty() && cgus4.len() < cgus1.len(),
        "expected only edited module CGUs to re-lower while untouched CGUs are reused: build1={} build4={} ({cgus4:?})\n{stderr4}",
        cgus1.len(),
        cgus4.len(),
    );
}

/// On macOS a small crate has at most 64 codegen units in a dev build, in the
/// cold build and in the edits after it, and a build without an incremental
/// session (CI) still finds the same crate in the store.
#[cfg(target_os = "macos")]
#[test]
fn a_small_dev_crate_has_few_units_from_its_cold_build_on() {
    const MODULES: usize = 100;
    let Some(plugin) = find_matching_backend() else {
        return;
    };
    let sb = TwoModSandbox::new("small-crate-units");
    let module = |i: usize, add: usize| {
        format!("#[inline(never)]\npub fn compute(x: u64) -> u64 {{\n    x.wrapping_mul({}).wrapping_add({add})\n}}\n", i + 3)
    };
    let write = |ws: &Path, profile: &str| {
        fs::create_dir_all(ws.join("src")).unwrap();
        let manifest = "[package]\nname = \"many_mods\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
        fs::write(ws.join("Cargo.toml"), format!("{manifest}{profile}")).unwrap();
        for i in 0..MODULES {
            fs::write(ws.join(format!("src/m{i}.rs")), module(i, 1)).unwrap();
        }
        let root: String = (0..MODULES).map(|i| format!("pub mod m{i};\n")).collect();
        fs::write(ws.join("src/lib.rs"), root).unwrap();
    };
    let build = |ws: &Path, session: &str| {
        let out = sb.command(ws, &plugin).env("FORGE_STORE_INCREMENTAL", session).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        (lowered_cgus(&stderr).len(), stderr)
    };

    let one = sb.root.join("one");
    write(&one, "");
    let (cold, stderr) = build(&one, "1");
    assert!((2..=64).contains(&cold), "{cold} units in the cold build:\n{stderr}");
    std::thread::sleep(Duration::from_millis(50));
    fs::write(one.join("src/m7.rs"), module(7, 2)).unwrap();
    let (edit, stderr) = build(&one, "1");
    assert!((1..=2).contains(&edit), "the edit compiled {edit} of {cold} units:\n{stderr}");

    let ci = sb.root.join("ci");
    write(&ci, "");
    let (compiled, stderr) = build(&ci, "0");
    assert_eq!(compiled, 0, "the store has this crate:\n{stderr}");

    // The profile's own number stands.
    let explicit = sb.root.join("explicit");
    write(&explicit, "\n[profile.dev]\ncodegen-units = 256\n");
    let (units, stderr) = build(&explicit, "1");
    assert!(units > 64, "{units} units with codegen-units = 256:\n{stderr}");
}
