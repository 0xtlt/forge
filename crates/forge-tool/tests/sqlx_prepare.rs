//! Scoped `sqlx_macros` online cache bypass and third-party Cargo subcommand
//! forwarding (`forge <subcmd> ...`).
#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Sandbox(PathBuf);

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-sqlx-prepare-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Sandbox(dir)
    }

    fn workspace(&self) -> PathBuf {
        let root = self.0.join("ws");
        let files: &[(&str, &str)] = &[
            (
                "Cargo.toml",
                "[workspace]\nmembers = [\"normal_dep\", \"other_crate\", \"sqlx_macros\", \"sqlx\", \"direct_app\", \"transitive_app\"]\nresolver = \"2\"\n",
            ),
            (
                "normal_dep/Cargo.toml",
                "[package]\nname = \"normal_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            ("normal_dep/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
            (
                "other_crate/Cargo.toml",
                "[package]\nname = \"other_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nnormal_dep = { path = \"../normal_dep\" }\n",
            ),
            (
                "other_crate/src/lib.rs",
                "pub fn doubled() -> u32 { normal_dep::answer() * 2 }\n",
            ),
            (
                "sqlx_macros/Cargo.toml",
                "[package]\nname = \"sqlx_macros\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
            ),
            (
                "sqlx_macros/src/lib.rs",
                r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::Path;

#[proc_macro]
pub fn query(input: TokenStream) -> TokenStream {
    let name = input.to_string().trim().trim_matches('"').to_string();
    let offline = std::env::var("SQLX_OFFLINE")
        .ok()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true") || v.trim() == "1");
    if !offline {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
        let ws_root = Path::new(&manifest).parent().expect("workspace root");
        let sqlx_dir = ws_root.join("target").join("sqlx");
        std::fs::create_dir_all(&sqlx_dir).expect("create target/sqlx");
        let file = sqlx_dir.join(format!("query-{name}.json"));
        let body = format!("{{\"query\":\"SELECT 1\",\"crate\":\"{name}\"}}");
        std::fs::write(file, body).expect("write target/sqlx json");
    }
    "\"SELECT 1\"".parse().unwrap()
}
"#,
            ),
            (
                "sqlx/Cargo.toml",
                "[package]\nname = \"sqlx\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nsqlx_macros = { path = \"../sqlx_macros\" }\n",
            ),
            ("sqlx/src/lib.rs", "pub use sqlx_macros::query;\n"),
            (
                "direct_app/Cargo.toml",
                "[package]\nname = \"direct_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nnormal_dep = { path = \"../normal_dep\" }\nsqlx_macros = { path = \"../sqlx_macros\" }\n",
            ),
            (
                "direct_app/src/lib.rs",
                "pub fn sql() -> (&'static str, u32) { (sqlx_macros::query!(\"direct\"), normal_dep::answer()) }\n",
            ),
            (
                "transitive_app/Cargo.toml",
                "[package]\nname = \"transitive_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nnormal_dep = { path = \"../normal_dep\" }\nsqlx = { path = \"../sqlx\" }\n",
            ),
            (
                "transitive_app/src/lib.rs",
                "pub fn sql() -> (&'static str, u32) { (sqlx::query!(\"transitive\"), normal_dep::answer()) }\n",
            ),
        ];
        for (rel, text) in files {
            let path = root.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        root
    }

    fn forge_cmd(&self, cwd: &Path) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = [
                "CARGO",
                "RUST",
                "FORGE_",
                "__FORGE_",
                "SOURCE_DATE_EPOCH",
                "SQLX_",
                "DATABASE_URL",
            ]
            .iter()
            .any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME" | "RUSTUP_TOOLCHAIN") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI");
        cmd.env("RUSTFLAGS", "");
        cmd.current_dir(cwd);
        cmd.env("FORGE_CARGO", std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
        cmd.env("CARGO_HOME", self.0.join("cargo-home"))
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_STORE", self.0.join("store"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("FORGE_VERBOSE", "1")
            .env("CARGO_NET_OFFLINE", "true");
        cmd
    }

    fn check(&self, cwd: &Path, env: &[(&str, &str)]) -> String {
        let mut cmd = self.forge_cmd(cwd);
        cmd.args(["check", "--workspace", "--llvm"]);
        let out = cmd.envs(env.iter().copied()).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "forge check failed:\n{stderr}");
        stderr
    }
}

fn has_hit(stderr: &str, crate_name: &str) -> bool {
    stderr.lines().any(|l| l.contains(&format!("hit {crate_name} ")))
}

fn has_online_miss(stderr: &str, crate_name: &str) -> bool {
    stderr
        .lines()
        .any(|l| l.contains(&format!("miss {crate_name} ")) && l.contains("sqlx online mode"))
}

#[test]
fn sqlx_online_bypasses_store_for_sqlx_macros_dependents_while_caching_other_crates() {
    let sb = Sandbox::new("bypass-and-offline");
    let ws = sb.workspace();
    let direct_json = ws.join("target/sqlx/query-direct.json");
    let transitive_json = ws.join("target/sqlx/query-transitive.json");

    // 1. Warm the shared store in offline mode (SQLX_OFFLINE=true) so every
    //    crate in the workspace, including `direct_app` and `transitive_app`,
    //    has a warm entry in the store.
    let _ = sb.check(&ws, &[("SQLX_OFFLINE", "true")]);
    assert!(!direct_json.exists(), "offline build should not write target/sqlx json");
    assert!(!transitive_json.exists(), "offline build should not write target/sqlx json");

    // 2. Test B: clean target/ and rebuild with SQLX_OFFLINE=true -> every
    //    crate (including sqlx_macros dependents) gets a warm store hit.
    fs::remove_dir_all(ws.join("target")).unwrap();
    let offline_stderr = sb.check(&ws, &[("SQLX_OFFLINE", "true")]);
    for name in ["normal_dep", "other_crate", "sqlx_macros", "sqlx", "direct_app", "transitive_app"] {
        assert!(has_hit(&offline_stderr, name), "expected offline store hit for `{name}`:\n{offline_stderr}");
        assert!(!has_online_miss(&offline_stderr, name), "unexpected sqlx bypass for `{name}`:\n{offline_stderr}");
    }
    assert!(!direct_json.exists());
    assert!(!transitive_json.exists());

    // 3. Test A (SQLX_OFFLINE=false): clean target/ (so target/sqlx/*.json is
    //    absent) and rebuild against the warm store. Both direct and transitive
    //    sqlx_macros dependents must re-execute and recreate target/sqlx/*.json,
    //    while unrelated crates and `sqlx_macros` itself still hit the store.
    fs::remove_dir_all(ws.join("target")).unwrap();
    let online_stderr = sb.check(&ws, &[("SQLX_OFFLINE", "false")]);
    assert!(direct_json.is_file(), "direct_app must recreate target/sqlx/query-direct.json:\n{online_stderr}");
    assert!(transitive_json.is_file(), "transitive_app must recreate target/sqlx/query-transitive.json:\n{online_stderr}");
    for name in ["normal_dep", "other_crate", "sqlx_macros"] {
        assert!(has_hit(&online_stderr, name), "expected warm store hit for `{name}`:\n{online_stderr}");
    }
    for name in ["sqlx", "direct_app", "transitive_app"] {
        assert!(has_online_miss(&online_stderr, name), "expected sqlx online bypass for `{name}`:\n{online_stderr}");
        assert!(!has_hit(&online_stderr, name), "must not serve warm store hit for `{name}` in online mode:\n{online_stderr}");
    }

    // 4. Test A (DATABASE_URL set, SQLX_OFFLINE unset): delete target/sqlx/*.json
    //    and target/, rebuild -> same scoped bypass + warm hits for non-sqlx crates.
    fs::remove_dir_all(ws.join("target")).unwrap();
    let db_url_stderr = sb.check(&ws, &[("DATABASE_URL", "postgres://localhost/test")]);
    assert!(direct_json.is_file(), "direct_app must recreate json with DATABASE_URL:\n{db_url_stderr}");
    assert!(transitive_json.is_file(), "transitive_app must recreate json with DATABASE_URL:\n{db_url_stderr}");
    for name in ["normal_dep", "other_crate", "sqlx_macros"] {
        assert!(has_hit(&db_url_stderr, name), "expected warm store hit for `{name}` with DATABASE_URL:\n{db_url_stderr}");
    }
    for name in ["sqlx", "direct_app", "transitive_app"] {
        assert!(has_online_miss(&db_url_stderr, name), "expected sqlx online bypass for `{name}` with DATABASE_URL:\n{db_url_stderr}");
    }

    // 5. Test `.env` with DATABASE_URL (and both env vars unset): triggers
    //    scoped bypass; adding `SQLX_OFFLINE=true` to `.env` restores warm hits.
    fs::write(ws.join(".env"), "DATABASE_URL=postgres://localhost/from_dotenv\n").unwrap();
    fs::remove_dir_all(ws.join("target")).unwrap();
    let dotenv_online = sb.check(&ws, &[]);
    assert!(direct_json.is_file(), ".env DATABASE_URL must bypass store:\n{dotenv_online}");
    assert!(transitive_json.is_file(), ".env DATABASE_URL must bypass store:\n{dotenv_online}");
    for name in ["normal_dep", "other_crate", "sqlx_macros"] {
        assert!(has_hit(&dotenv_online, name), "expected warm store hit for `{name}` with .env:\n{dotenv_online}");
    }

    fs::write(ws.join(".env"), "DATABASE_URL=postgres://localhost/from_dotenv\nSQLX_OFFLINE=true\n").unwrap();
    fs::remove_dir_all(ws.join("target")).unwrap();
    let dotenv_offline = sb.check(&ws, &[]);
    for name in ["normal_dep", "other_crate", "sqlx_macros", "sqlx", "direct_app", "transitive_app"] {
        assert!(has_hit(&dotenv_offline, name), "expected warm store hit for `{name}` when .env sets SQLX_OFFLINE=true:\n{dotenv_offline}");
    }
    assert!(!direct_json.exists());
    assert!(!transitive_json.exists());
    fs::remove_file(ws.join(".env")).unwrap();

    // 6. Verify online bypass runs did not poison the shared store: offline
    //    mode still hits the store cleanly for every crate.
    fs::remove_dir_all(ws.join("target")).unwrap();
    let post_online_offline = sb.check(&ws, &[("SQLX_OFFLINE", "true")]);
    for name in ["normal_dep", "other_crate", "sqlx_macros", "sqlx", "direct_app", "transitive_app"] {
        assert!(has_hit(&post_online_offline, name), "store should remain valid for `{name}`:\n{post_online_offline}");
    }

    // 7. Simulate `cargo sqlx prepare` on an already-built target directory:
    //    clean only the workspace crates (keeping deps in target/) and delete
    //    target/sqlx/, then run `forge check` with `SQLX_OFFLINE=false`.
    let clean = sb
        .forge_cmd(&ws)
        .args(["clean", "-p", "direct_app", "-p", "transitive_app"])
        .output()
        .unwrap();
    assert!(clean.status.success(), "forge clean failed: {}", String::from_utf8_lossy(&clean.stderr));
    let _ = fs::remove_dir_all(ws.join("target/sqlx"));
    let partial_online = sb.check(&ws, &[("SQLX_OFFLINE", "false")]);
    assert!(direct_json.is_file(), "direct_app must recreate json after partial clean:\n{partial_online}");
    assert!(transitive_json.is_file(), "transitive_app must recreate json after partial clean:\n{partial_online}");
    for name in ["direct_app", "transitive_app"] {
        assert!(has_online_miss(&partial_online, name), "expected sqlx online bypass for `{name}`:\n{partial_online}");
    }
}

#[test]
fn third_party_cargo_subcommand_forwards_args_and_routes_nested_builds_through_forge() {
    let sb = Sandbox::new("third-party-subcmd");
    let ws = sb.workspace();
    let bin_dir = sb.0.join("bin");
    let fake_subcmd = bin_dir.join("cargo-fake-subcmd");

    // Mock `cargo-fake-subcmd` behaving like `cargo-sqlx prepare --check`:
    // verifies argv (including flags that Forge recognizes on build commands),
    // checks `$CARGO`, runs `$CARGO metadata`, and runs `$CARGO check` with
    // `SQLX_OFFLINE=false`.
    common::write_executable(
        &fake_subcmd,
        r#"#!/bin/sh
set -eu
printf 'ARGV:'
for a in "$@"; do printf ' [%s]' "$a"; done
printf '\n'
printf 'CARGO=%s\n' "${CARGO:-}"
printf 'RUSTUP_TOOLCHAIN=%s\n' "${RUSTUP_TOOLCHAIN:-}"
"$CARGO" metadata --format-version=1 --no-deps >/dev/null
SQLX_OFFLINE=false "$CARGO" check --workspace --llvm
"#,
    );

    // Pre-warm the store so the nested `$CARGO check` demonstrates warm hits
    // for non-sqlx crates alongside online bypass for `sqlx_macros` dependents.
    let _ = sb.check(&ws, &[("SQLX_OFFLINE", "true")]);
    fs::remove_dir_all(ws.join("target")).unwrap();

    let path_env = {
        let mut dirs = vec![bin_dir];
        if let Some(existing) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&existing));
        }
        std::env::join_paths(dirs).unwrap()
    };

    let mut cmd = sb.forge_cmd(&ws);
    cmd.env("PATH", &path_env);
    cmd.args(["fake-subcmd", "prepare", "--check", "--llvm", "--power", "eco"]);
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "forge fake-subcmd failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");

    // All arguments after `forge` reach `cargo-fake-subcmd` untouched.
    assert!(
        stdout.contains("ARGV: [fake-subcmd] [prepare] [--check] [--llvm] [--power] [eco]"),
        "arguments were altered:\n{stdout}"
    );
    // `$CARGO` inside the plugin points to `forge` itself.
    let forge_exe = PathBuf::from(env!("CARGO_BIN_EXE_forge")).canonicalize().unwrap();
    let cargo_line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("CARGO="))
        .unwrap_or_else(|| panic!("missing CARGO= line:\n{stdout}"));
    assert_eq!(PathBuf::from(cargo_line).canonicalize().unwrap(), forge_exe);

    // Nested `$CARGO check` went through Forge: non-sqlx crates hit the warm
    // store while `sqlx_macros` dependents recreated `target/sqlx/*.json`.
    for name in ["normal_dep", "other_crate", "sqlx_macros"] {
        assert!(has_hit(&stderr, name), "expected nested Forge store hit for `{name}`:\n{stderr}");
    }
    for name in ["sqlx", "direct_app", "transitive_app"] {
        assert!(has_online_miss(&stderr, name), "expected nested sqlx online bypass for `{name}`:\n{stderr}");
    }
    assert!(ws.join("target/sqlx/query-direct.json").is_file());
    assert!(ws.join("target/sqlx/query-transitive.json").is_file());

    // Also verify `forge +toolchain fake-subcmd ...` forwards `RUSTUP_TOOLCHAIN`
    // without leaking `+toolchain` into the plugin's argv, and nested
    // `$CARGO --version` prints plain `cargo ...` (while direct `forge --version`
    // still prints `forge ...` first).
    let direct_ver = sb.forge_cmd(&ws).arg("--version").output().unwrap();
    assert!(direct_ver.status.success());
    let direct_ver_out = String::from_utf8_lossy(&direct_ver.stdout);
    assert!(
        direct_ver_out.lines().next().is_some_and(|l| l.starts_with("forge ")),
        "direct `forge --version` must print forge version first:\n{direct_ver_out}"
    );

    let probe_cmd = sb.0.join("bin/cargo-tc-probe");
    common::write_executable(
        &probe_cmd,
        "#!/bin/sh\nset -eu\nprintf 'ARGV:%s\\nTC:%s\\n' \"$*\" \"${RUSTUP_TOOLCHAIN:-}\"\nprintf 'VER:%s\\n' \"$(\"$CARGO\" --version | head -n1)\"\n",
    );
    let mut cmd2 = sb.forge_cmd(&ws);
    cmd2.env("PATH", &path_env);
    cmd2.args(["+1.100.1", "tc-probe", "subarg", "--flag"]);
    let out2 = cmd2.output().unwrap();
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "forge +1.100.1 tc-probe failed:\n{stderr2}");
    assert!(stdout2.contains("ARGV:tc-probe subarg --flag\n"), "{stdout2}");
    assert!(stdout2.contains("TC:1.100.1\n"), "{stdout2}");
    assert!(
        stdout2.contains("VER:cargo "),
        "nested `$CARGO --version` from a plugin must print plain cargo version:\n{stdout2}"
    );
}

#[test]
fn plugin_setting_rustc_wrapper_or_rustdoc_passes_through_without_clobbering() {
    let sb = Sandbox::new("plugin-custom-wrapper");
    let ws = sb.workspace();
    let bin_dir = sb.0.join("bin");
    let wrapper_log = sb.0.join("mock-wrapper.log");
    let rustdoc_log = sb.0.join("mock-rustdoc.log");

    let mock_wrapper = bin_dir.join("mock-rustc-wrapper");
    common::write_executable(
        &mock_wrapper,
        &format!(
            "#!/bin/sh\nprintf 'WRAPPED:%s\\n' \"$1\" >> '{}'\nexec \"$@\"\n",
            wrapper_log.display()
        ),
    );

    let real_rustdoc = PathBuf::from(std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()))
        .with_file_name(format!("rustdoc{}", std::env::consts::EXE_SUFFIX));
    let mock_rustdoc = bin_dir.join("mock-rustdoc");
    common::write_executable(
        &mock_rustdoc,
        &format!(
            "#!/bin/sh\nprintf 'RUSTDOC_RAN\\n' >> '{}'\nexec '{}' \"$@\"\n",
            rustdoc_log.display(),
            real_rustdoc.display()
        ),
    );

    let wrap_plugin = bin_dir.join("cargo-wrap-plugin");
    common::write_executable(
        &wrap_plugin,
        &format!(
            "#!/bin/sh\nset -eu\nexport RUSTC_WRAPPER='{}'\nexec \"$CARGO\" check -p normal_dep\n",
            mock_wrapper.display()
        ),
    );

    let doc_plugin = bin_dir.join("cargo-doc-plugin");
    common::write_executable(
        &doc_plugin,
        &format!(
            "#!/bin/sh\nset -eu\nexport RUSTDOC='{}'\nexec \"$CARGO\" test --doc -p normal_dep\n",
            mock_rustdoc.display()
        ),
    );

    let path_env = {
        let mut dirs = vec![bin_dir];
        if let Some(existing) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&existing));
        }
        std::env::join_paths(dirs).unwrap()
    };

    // 1. Plugin sets `RUSTC_WRAPPER=<mock-wrapper>` and runs `$CARGO check`:
    //    `<mock-wrapper>` must execute and NOT be clobbered by Forge.
    let mut cmd = sb.forge_cmd(&ws);
    cmd.env("PATH", &path_env);
    cmd.arg("wrap-plugin");
    let out = cmd.output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "forge wrap-plugin failed:\n{stderr}");
    let log = fs::read_to_string(&wrapper_log).unwrap_or_default();
    assert!(
        log.contains("WRAPPED:"),
        "plugin-installed RUSTC_WRAPPER was clobbered by Forge:\nlog={log:?}\nstderr:\n{stderr}"
    );

    // 2. Plugin sets `RUSTDOC=<mock-rustdoc>` and runs `$CARGO test --doc`:
    //    `<mock-rustdoc>` must execute and NOT be clobbered by Forge.
    if real_rustdoc.is_file() {
        let mut cmd2 = sb.forge_cmd(&ws);
        cmd2.env("PATH", &path_env);
        cmd2.arg("doc-plugin");
        let out2 = cmd2.output().unwrap();
        let stderr2 = String::from_utf8_lossy(&out2.stderr);
        assert!(out2.status.success(), "forge doc-plugin failed:\n{stderr2}");
        let dlog = fs::read_to_string(&rustdoc_log).unwrap_or_default();
        assert!(
            dlog.contains("RUSTDOC_RAN"),
            "plugin-installed RUSTDOC was clobbered by Forge:\nlog={dlog:?}\nstderr:\n{stderr2}"
        );
    }
    // 3. Plugin sets `RUSTC=<fake-driver>` and `RUSTC_WRAPPER=""` (matching
    //    `cargo-miri`'s sysroot build) and runs `$CARGO build`: `<fake-driver>`
    //    must actually run, Forge must NOT overwrite `RUSTC`, and Forge must
    //    NOT write anything to the shared store.
    let sb_miri = Sandbox::new("plugin-miri-rustc");
    let ws_miri = sb_miri.workspace();
    let miri_bin = sb_miri.0.join("bin");
    let driver_log = sb_miri.0.join("fake-driver.log");
    let real_rustc = PathBuf::from(std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()))
        .with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX));
    let fake_driver = miri_bin.join("fake-miri-driver");
    common::write_executable(
        &fake_driver,
        &format!(
            "#!/bin/sh\nprintf 'FAKE_DRIVER_RAN\\n' >> '{}'\nexec '{}' \"$@\"\n",
            driver_log.display(),
            real_rustc.display()
        ),
    );
    let miri_plugin = miri_bin.join("cargo-miri-like");
    common::write_executable(
        &miri_plugin,
        &format!(
            "#!/bin/sh\nset -eu\nRUSTC='{}' RUSTC_WRAPPER=\"\" exec \"$CARGO\" build -p normal_dep\n",
            fake_driver.display()
        ),
    );
    let miri_path = {
        let mut dirs = vec![miri_bin];
        if let Some(existing) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&existing));
        }
        std::env::join_paths(dirs).unwrap()
    };
    let mut cmd3 = sb_miri.forge_cmd(&ws_miri);
    cmd3.env("PATH", &miri_path);
    cmd3.arg("miri-like");
    let out3 = cmd3.output().unwrap();
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "forge miri-like failed:\n{stderr3}");
    let mlog = fs::read_to_string(&driver_log).unwrap_or_default();
    assert!(
        mlog.contains("FAKE_DRIVER_RAN"),
        "plugin-installed RUSTC + empty RUSTC_WRAPPER was clobbered by Forge:\nlog={mlog:?}\nstderr:\n{stderr3}"
    );
    let store_dir = sb_miri.0.join("store");
    let store_entries = fs::read_dir(&store_dir)
        .map(|rd| rd.filter_map(Result::ok).count())
        .unwrap_or(0);
    assert_eq!(
        store_entries, 0,
        "pass-through plugin build must not populate the Forge store:\nstderr:\n{stderr3}"
    );
}

#[test]
fn explicit_toolchain_on_third_party_plugin_is_honored_by_nested_builds() {
    let sb = Sandbox::new("explicit-tc-plugin");
    let ws = sb.0.join("ws");
    let tc_log = sb.0.join("build-tc.log");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"tc_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn ok() -> u32 { 1 }\n").unwrap();
    fs::write(
        ws.join("build.rs"),
        format!(
            r#"fn main() {{
    let tc = std::env::var("RUSTUP_TOOLCHAIN").unwrap_or_default();
    let rustc = std::env::var("RUSTC").unwrap_or_default();
    std::fs::write("{}", format!("{{tc}}|{{rustc}}\n")).unwrap();
}}
"#,
            tc_log.display()
        ),
    )
    .unwrap();

    // Locate real cargo and rustc binaries to back two distinct synthetic
    // rustup toolchains: `1.98.1-<host>` and `nightly-<host>` (default).
    let real_cargo = PathBuf::from(std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
    let real_rustc = real_cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX));
    let rustc_vv = Command::new(&real_rustc).arg("-vV").output().unwrap();
    assert!(rustc_vv.status.success());
    let host = String::from_utf8_lossy(&rustc_vv.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("host: "))
        .expect("rustc -vV host")
        .trim()
        .to_string();

    let rustup_home = sb.0.join("rustup");
    for tc_name in [format!("1.98.1-{host}"), format!("nightly-{host}")] {
        let bin = rustup_home.join("toolchains").join(&tc_name).join("bin");
        common::write_executable(&bin.join("cargo"), &format!("#!/bin/sh\nexec '{}' \"$@\"\n", real_cargo.display()));
        common::write_executable(&bin.join("rustc"), &format!("#!/bin/sh\nexec '{}' \"$@\"\n", real_rustc.display()));
    }
    fs::write(
        rustup_home.join("settings.toml"),
        format!("default_toolchain = \"nightly-{host}\"\n"),
    )
    .unwrap();

    let bin_dir = sb.0.join("bin");
    common::write_executable(
        &bin_dir.join("cargo-tc-build-plugin"),
        "#!/bin/sh\nset -eu\nexec \"$CARGO\" check --llvm\n",
    );
    let path_env = {
        let mut dirs = vec![bin_dir];
        if let Some(existing) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&existing));
        }
        std::env::join_paths(dirs).unwrap()
    };

    let mut cmd = sb.forge_cmd(&ws);
    // Remove FORGE_CARGO and RUSTUP_TOOLCHAIN so Forge resolves via RUSTUP_HOME.
    cmd.env_remove("FORGE_CARGO");
    cmd.env_remove("RUSTUP_TOOLCHAIN");
    cmd.env("RUSTUP_HOME", &rustup_home);
    cmd.env("PATH", &path_env);
    cmd.args(["+1.98.1", "tc-build-plugin"]);
    let out = cmd.output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "forge +1.98.1 tc-build-plugin failed:\n{stderr}");

    let recorded = fs::read_to_string(&tc_log).expect("build.rs did not write tc_log");
    assert!(
        recorded.contains(&format!("1.98.1-{host}")),
        "expected nested build.rs to run on explicit 1.98.1 toolchain, got: {recorded}\nstderr:\n{stderr}"
    );
    assert!(
        !recorded.contains("nightly"),
        "nested build.rs silently switched to nightly: {recorded}\nstderr:\n{stderr}"
    );
}

#[test]
fn offline_sqlx_query_cache_edits_invalidate_store_and_warm_rebuild_hits() {
    let sb = Sandbox::new("offline-cache-invalidation");
    let root = sb.0.join("ws");
    let files: &[(&str, &str)] = &[
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"normal_dep\", \"sqlx_macros\", \"offline_app\"]\nresolver = \"2\"\n",
        ),
        (
            "normal_dep/Cargo.toml",
            "[package]\nname = \"normal_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        ),
        ("normal_dep/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
        (
            "sqlx_macros/Cargo.toml",
            "[package]\nname = \"sqlx_macros\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
        ),
        (
            "sqlx_macros/src/lib.rs",
            r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::Path;

// Deliberately reads `.sqlx/query-x.json` directly WITHOUT emitting dep-info
// (matching `sqlx-macros-core` 0.8/0.9 on stable rustc).
#[proc_macro]
pub fn offline_query(_input: TokenStream) -> TokenStream {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let ws_root = Path::new(&manifest).parent().expect("workspace root");
    let json = std::fs::read_to_string(ws_root.join(".sqlx/query-x.json")).expect("read .sqlx/query-x.json");
    format!("{json:?}").parse().unwrap()
}
"#,
        ),
        (
            "offline_app/Cargo.toml",
            "[package]\nname = \"offline_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nnormal_dep = { path = \"../normal_dep\" }\nsqlx_macros = { path = \"../sqlx_macros\" }\n",
        ),
        (
            "offline_app/src/main.rs",
            "fn main() { println!(\"{}:{}\", sqlx_macros::offline_query!(\"x\"), normal_dep::answer()); }\n",
        ),
    ];
    for (rel, text) in files {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }
    let query_file = root.join(".sqlx/query-x.json");
    fs::create_dir_all(query_file.parent().unwrap()).unwrap();
    fs::write(&query_file, r#"{"nullable":[true]}"#).unwrap();

    let run_app = || {
        let mut cmd = sb.forge_cmd(&root);
        cmd.args(["run", "-p", "offline_app", "--llvm"]);
        cmd.env("SQLX_OFFLINE", "true");
        cmd.env("CARGO_INCREMENTAL", "0");
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "forge run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
        (stdout, stderr)
    };

    // 1. Initial offline build warms the shared store with `nullable:[true]`.
    let (out1, _) = run_app();
    assert!(out1.contains(r#"{"nullable":[true]}:42"#), "unexpected output 1:\n{out1}");

    // 2. Edit `.sqlx/query-x.json` -> `[false]`, delete `target/`, rebuild with warm store:
    //    `offline_app` must NOT serve the stale `[true]` artifact from the store,
    //    while `normal_dep` still gets a warm store hit.
    fs::write(&query_file, r#"{"nullable":[false]}"#).unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out2, err2) = run_app();
    assert!(
        out2.contains(r#"{"nullable":[false]}:42"#),
        "stale offline store hit after editing .sqlx/query-x.json:\nstdout:\n{out2}\nstderr:\n{err2}"
    );
    assert!(has_hit(&err2, "normal_dep"), "unrelated dep should still hit warm store:\n{err2}");
    assert!(!has_hit(&err2, "offline_app"), "offline_app must miss store after .sqlx edit:\n{err2}");

    // 3. Delete `target/` and rebuild AGAIN without changing `.sqlx/`:
    //    `offline_app` now gets a warm store hit and still prints `[false]`.
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out3, err3) = run_app();
    assert!(out3.contains(r#"{"nullable":[false]}:42"#), "unexpected output 3:\n{out3}");
    assert!(
        has_hit(&err3, "offline_app"),
        "rebuilding without modifying .sqlx/ should hit the warm store:\n{err3}"
    );
}

#[test]
fn cargo_alias_shadows_external_plugin() {
    let sb = Sandbox::new("alias-shadows-plugin");
    let ws = sb.workspace();
    fs::create_dir_all(ws.join(".cargo")).unwrap();
    fs::write(
        ws.join(".cargo/config.toml"),
        "[alias]\nshadowed = \"metadata --format-version=1 --no-deps\"\n",
    )
    .unwrap();

    let bin_dir = sb.0.join("bin");
    common::write_executable(
        &bin_dir.join("cargo-shadowed"),
        "#!/bin/sh\necho WRONG_PLUGIN\nexit 99\n",
    );
    let path_env = {
        let mut dirs = vec![bin_dir];
        if let Some(existing) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&existing));
        }
        std::env::join_paths(dirs).unwrap()
    };

    let mut cmd = sb.forge_cmd(&ws);
    cmd.env("PATH", &path_env);
    cmd.arg("shadowed");
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "forge shadowed alias failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(!stdout.contains("WRONG_PLUGIN"), "external plugin shadowed Cargo alias:\n{stdout}");
    assert!(stdout.contains("\"packages\""), "expected cargo metadata JSON from alias:\n{stdout}");
}

#[test]
fn offline_sqlx_cache_invalidates_across_all_candidate_locations() {
    let sb = Sandbox::new("offline-cache-all-candidates");
    let root = sb.0.join("ws");
    let files: &[(&str, &str)] = &[
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"normal_dep\", \"sqlx_macros\", \"offline_app\"]\nresolver = \"2\"\n",
        ),
        (
            "normal_dep/Cargo.toml",
            "[package]\nname = \"normal_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        ),
        ("normal_dep/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
        (
            "sqlx_macros/Cargo.toml",
            "[package]\nname = \"sqlx_macros\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
        ),
        (
            "sqlx_macros/src/lib.rs",
            r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::{Path, PathBuf};

fn read_dotenv_offline_dir(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join(".env")).ok()?;
    let mut found = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("SQLX_OFFLINE_DIR=") {
            found = Some(rest.trim().trim_matches('"').trim_matches('\'').to_string());
        }
    }
    found.filter(|s| !s.is_empty())
}

// Mirrors sqlx v0.8.6 / main per-query lookup order WITHOUT emitting dep-info:
// 1. SQLX_OFFLINE_DIR (from process env or .env, relative to rustc's cwd)
// 2. <CARGO_MANIFEST_DIR>/.sqlx
// 3. <workspace_root>/.sqlx
#[proc_macro]
pub fn offline_query(_input: TokenStream) -> TokenStream {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let ws_root = manifest.parent().expect("workspace root").to_path_buf();
    let cwd = std::env::current_dir().expect("cwd");

    let mut dirs = Vec::new();
    let offline_dir = std::env::var("SQLX_OFFLINE_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| read_dotenv_offline_dir(&manifest))
        .or_else(|| read_dotenv_offline_dir(&ws_root));
    if let Some(raw) = offline_dir {
        let p = PathBuf::from(raw);
        dirs.push(if p.is_absolute() { p } else { cwd.join(p) });
    }
    dirs.push(manifest.join(".sqlx"));
    dirs.push(ws_root.join(".sqlx"));

    for d in &dirs {
        let cand = d.join("query-x.json");
        if let Ok(json) = std::fs::read_to_string(&cand) {
            return format!("{json:?}").parse().unwrap();
        }
    }
    panic!("query-x.json not found in {dirs:?}");
}
"#,
        ),
        (
            "offline_app/Cargo.toml",
            "[package]\nname = \"offline_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nnormal_dep = { path = \"../normal_dep\" }\nsqlx_macros = { path = \"../sqlx_macros\" }\n",
        ),
        (
            "offline_app/src/main.rs",
            "fn main() { println!(\"{}:{}\", sqlx_macros::offline_query!(\"x\"), normal_dep::answer()); }\n",
        ),
    ];
    for (rel, text) in files {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    let run_app = |extra_env: &[(&str, &str)]| {
        let mut cmd = sb.forge_cmd(&root);
        cmd.args(["run", "-p", "offline_app", "--llvm"]);
        cmd.env("SQLX_OFFLINE", "true");
        cmd.env("CARGO_INCREMENTAL", "0");
        cmd.envs(extra_env.iter().copied());
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "forge run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
        (stdout, stderr)
    };

    // Repro 1: `offline_app/.sqlx/` has an unrelated query, real query is in `ws/.sqlx/`.
    // Editing `ws/.sqlx/query-x.json` must invalidate the store and output the new value.
    let app_sqlx = root.join("offline_app/.sqlx");
    let ws_sqlx = root.join(".sqlx");
    fs::create_dir_all(&app_sqlx).unwrap();
    fs::create_dir_all(&ws_sqlx).unwrap();
    fs::write(app_sqlx.join("query-unrelated.json"), r#"{"unrelated":1}"#).unwrap();
    fs::write(ws_sqlx.join("query-x.json"), r#"{"repro":1,"v":"old"}"#).unwrap();

    let (out1, _) = run_app(&[]);
    assert!(out1.contains(r#"{"repro":1,"v":"old"}:42"#), "repro 1 initial:\n{out1}");

    fs::write(ws_sqlx.join("query-x.json"), r#"{"repro":1,"v":"new"}"#).unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out1_new, err1_new) = run_app(&[]);
    assert!(
        out1_new.contains(r#"{"repro":1,"v":"new"}:42"#),
        "repro 1 served stale artifact after editing ws/.sqlx:\nstdout:\n{out1_new}\nstderr:\n{err1_new}"
    );
    assert!(has_hit(&err1_new, "normal_dep"), "normal_dep should hit warm store:\n{err1_new}");
    assert!(!has_hit(&err1_new, "offline_app"), "offline_app must miss after ws/.sqlx edit:\n{err1_new}");

    // Repro 2: `SQLX_OFFLINE_DIR` points to a missing dir so sqlx falls back to `ws/.sqlx/`.
    // Editing `ws/.sqlx/query-x.json` must still invalidate the store.
    fs::remove_dir_all(&app_sqlx).unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out2, _) = run_app(&[("SQLX_OFFLINE_DIR", "missing-offline-dir")]);
    assert!(out2.contains(r#"{"repro":1,"v":"new"}:42"#), "repro 2 initial:\n{out2}");

    fs::write(ws_sqlx.join("query-x.json"), r#"{"repro":2,"v":"updated"}"#).unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out2_new, err2_new) = run_app(&[("SQLX_OFFLINE_DIR", "missing-offline-dir")]);
    assert!(
        out2_new.contains(r#"{"repro":2,"v":"updated"}:42"#),
        "repro 2 served stale artifact when SQLX_OFFLINE_DIR was missing:\nstdout:\n{out2_new}\nstderr:\n{err2_new}"
    );
    assert!(!has_hit(&err2_new, "offline_app"), "offline_app must miss after fallback ws/.sqlx edit:\n{err2_new}");

    // Repro 3: `SQLX_OFFLINE_DIR` is set in `.env` (not process env).
    // Editing the query in that directory must invalidate the store.
    let env_cache = root.join("env-offline-cache");
    fs::create_dir_all(&env_cache).unwrap();
    fs::write(env_cache.join("query-x.json"), r#"{"repro":3,"v":"env-old"}"#).unwrap();
    fs::write(root.join(".env"), "SQLX_OFFLINE_DIR=env-offline-cache\n").unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out3, _) = run_app(&[]);
    assert!(out3.contains(r#"{"repro":3,"v":"env-old"}:42"#), "repro 3 initial:\n{out3}");

    fs::write(env_cache.join("query-x.json"), r#"{"repro":3,"v":"env-new"}"#).unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out3_new, err3_new) = run_app(&[]);
    assert!(
        out3_new.contains(r#"{"repro":3,"v":"env-new"}:42"#),
        "repro 3 served stale artifact after editing .env SQLX_OFFLINE_DIR:\nstdout:\n{out3_new}\nstderr:\n{err3_new}"
    );
    assert!(!has_hit(&err3_new, "offline_app"), "offline_app must miss after .env SQLX_OFFLINE_DIR edit:\n{err3_new}");
}

#[test]
fn sqlx_09_farthest_wins_dotenv_and_multi_source_offline_dirs() {
    let sb = Sandbox::new("sqlx-09-farthest-wins");
    let root = sb.0.join("ws");
    let files: &[(&str, &str)] = &[
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"normal_dep\", \"sqlx_macros\", \"app\"]\nresolver = \"2\"\n",
        ),
        (
            "normal_dep/Cargo.toml",
            "[package]\nname = \"normal_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        ),
        ("normal_dep/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
        (
            "sqlx_macros/Cargo.toml",
            "[package]\nname = \"sqlx_macros\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
        ),
        (
            "sqlx_macros/src/lib.rs",
            r##"extern crate proc_macro;
use proc_macro::TokenStream;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

// Mirrors `sqlx-macros-core` 0.9.1: reads `.env` from `CARGO_MANIFEST_DIR` up
// to `workspace_root` with the FARTHEST `.env` winning per key, while process
// env takes precedence over `.env`. Emits no dep-info for offline JSON files.
fn read_dotenv_09(manifest: &Path, ws_root: &Path) -> BTreeMap<String, String> {
    let mut vars = BTreeMap::new();
    let mut cur = Some(manifest);
    while let Some(dir) = cur {
        if let Ok(text) = std::fs::read_to_string(dir.join(".env")) {
            for raw_line in text.lines() {
                let line = raw_line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = line.split_once('=') {
                    let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
                    vars.insert(k.trim().to_string(), val);
                }
            }
        }
        if dir == ws_root {
            break;
        }
        cur = dir.parent();
    }
    vars
}

fn env_var(key: &str, dotenv: &BTreeMap<String, String>) -> Option<String> {
    std::env::var(key).ok().or_else(|| dotenv.get(key).cloned())
}

#[proc_macro]
pub fn query_09(_input: TokenStream) -> TokenStream {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let ws_root = manifest.parent().expect("workspace root").to_path_buf();
    let cwd = std::env::current_dir().expect("cwd");
    let dotenv = read_dotenv_09(&manifest, &ws_root);

    let is_online = match env_var("SQLX_OFFLINE", &dotenv) {
        Some(v) if v.trim().eq_ignore_ascii_case("true") || v.trim() == "1" => false,
        Some(v) if v.trim().eq_ignore_ascii_case("false") || v.trim() == "0" => true,
        _ => env_var("DATABASE_URL", &dotenv).is_some_and(|v| !v.trim().is_empty()),
    };

    if is_online {
        let sqlx_dir = ws_root.join("target").join("sqlx");
        std::fs::create_dir_all(&sqlx_dir).expect("create target/sqlx");
        std::fs::write(sqlx_dir.join("query-x.json"), r#"{"mode":"online"}"#).expect("write target/sqlx/query-x.json");
        return "\"ONLINE\"".parse().unwrap();
    }

    let mut dirs = Vec::new();
    if let Some(raw) = env_var("SQLX_OFFLINE_DIR", &dotenv).filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(raw.trim());
        dirs.push(if p.is_absolute() { p } else { cwd.join(p) });
    }
    dirs.push(manifest.join(".sqlx"));
    dirs.push(ws_root.join(".sqlx"));

    for d in &dirs {
        let cand = d.join("query-real.json");
        if let Ok(text) = std::fs::read_to_string(&cand) {
            return format!("{text:?}").parse().unwrap();
        }
    }
    panic!("query-real.json not found in {dirs:?}");
}
"##,
        ),
        (
            "app/Cargo.toml",
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nnormal_dep = { path = \"../normal_dep\" }\nsqlx_macros = { path = \"../sqlx_macros\" }\n",
        ),
        (
            "app/src/main.rs",
            "fn main() { println!(\"{}:{}\", sqlx_macros::query_09!(\"x\"), normal_dep::answer()); }\n",
        ),
    ];
    for (rel, text) in files {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    let dir_a = root.join("a-sqlx");
    let dir_b = root.join("b-sqlx");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    fs::write(dir_a.join("query-real.json"), "A1").unwrap();
    fs::write(dir_b.join("query-real.json"), "B1").unwrap();

    let run_app = |extra_env: &[(&str, &str)]| {
        let mut cmd = sb.forge_cmd(&root);
        cmd.args(["run", "-p", "app", "--llvm"]);
        cmd.env("CARGO_INCREMENTAL", "0");
        cmd.envs(extra_env.iter().copied());
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "forge run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
        (stdout, stderr)
    };

    // Case 1 (N1a): `app/.env` sets `SQLX_OFFLINE_DIR=a-sqlx`, `ws/.env` sets
    // `SQLX_OFFLINE_DIR=b-sqlx`. Under sqlx 0.9 farthest-wins, the macro reads
    // `ws/b-sqlx/query-real.json`. Editing `b-sqlx` from B1 to B2 MUST miss
    // and output B2; rebuilding unchanged MUST hit.
    fs::write(root.join("app/.env"), "SQLX_OFFLINE_DIR=a-sqlx\n").unwrap();
    fs::write(root.join(".env"), "SQLX_OFFLINE_DIR=b-sqlx\n").unwrap();

    let (out1, _) = run_app(&[("SQLX_OFFLINE", "true")]);
    assert!(out1.contains("B1:42"), "case 1 initial expected B1:42:\n{out1}");

    fs::write(dir_b.join("query-real.json"), "B2").unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out1_b2, err1_b2) = run_app(&[("SQLX_OFFLINE", "true")]);
    assert!(
        out1_b2.contains("B2:42"),
        "case 1 served stale artifact after editing ws/b-sqlx:\nstdout:\n{out1_b2}\nstderr:\n{err1_b2}"
    );
    assert!(has_hit(&err1_b2, "normal_dep"), "normal_dep should hit warm store:\n{err1_b2}");
    assert!(!has_hit(&err1_b2, "app"), "app must miss after editing ws/b-sqlx:\n{err1_b2}");

    fs::remove_dir_all(root.join("target")).unwrap();
    let (out1_hit, err1_hit) = run_app(&[("SQLX_OFFLINE", "true")]);
    assert!(out1_hit.contains("B2:42"), "case 1 warm hit expected B2:42:\n{out1_hit}");
    assert!(has_hit(&err1_hit, "app"), "unchanged rebuild must hit warm store:\n{err1_hit}");

    // Case 2 (N1b): Process env sets `SQLX_OFFLINE_DIR=a-sqlx` AND `.env` sets
    // `SQLX_OFFLINE_DIR=b-sqlx`. Editing `b-sqlx` MUST still miss (proving
    // every SQLX_OFFLINE_DIR source is hashed).
    fs::remove_file(root.join("app/.env")).unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out2, _) = run_app(&[("SQLX_OFFLINE", "true"), ("SQLX_OFFLINE_DIR", "a-sqlx")]);
    assert!(out2.contains("A1:42"), "case 2 initial expected A1:42:\n{out2}");

    fs::write(dir_b.join("query-real.json"), "B3").unwrap();
    fs::remove_dir_all(root.join("target")).unwrap();
    let (out2_miss, err2_miss) = run_app(&[("SQLX_OFFLINE", "true"), ("SQLX_OFFLINE_DIR", "a-sqlx")]);
    assert!(out2_miss.contains("A1:42"), "case 2 rebuild expected A1:42:\n{out2_miss}");
    assert!(has_hit(&err2_miss, "normal_dep"), "normal_dep should hit warm store:\n{err2_miss}");
    assert!(
        !has_hit(&err2_miss, "app"),
        "app must miss when .env SQLX_OFFLINE_DIR (b-sqlx) changes even with process SQLX_OFFLINE_DIR=a-sqlx:\n{err2_miss}"
    );

    // Case 3 (N2): `app/.env` sets `SQLX_OFFLINE=true`, `ws/.env` sets
    // `SQLX_OFFLINE=false` and `DATABASE_URL=postgres://...`. Rebuild MUST
    // bypass the store (`sqlx online mode` miss) and write `target/sqlx/query-x.json`.
    fs::write(root.join("app/.env"), "SQLX_OFFLINE=true\n").unwrap();
    fs::write(
        root.join(".env"),
        "SQLX_OFFLINE=false\nDATABASE_URL=postgres://localhost/test\n",
    )
    .unwrap();
    let target_query = root.join("target/sqlx/query-x.json");

    for round in 1..=2 {
        fs::remove_dir_all(root.join("target")).unwrap();
        let (out3, err3) = run_app(&[]);
        assert!(out3.contains("ONLINE:42"), "case 3 round {round} expected ONLINE:42:\n{out3}\nstderr:\n{err3}");
        assert!(
            has_online_miss(&err3, "app"),
            "case 3 round {round} must report sqlx online mode miss:\n{err3}"
        );
        assert!(!has_hit(&err3, "app"), "case 3 round {round} must not hit store:\n{err3}");
        assert!(
            target_query.is_file(),
            "case 3 round {round} must write target/sqlx/query-x.json:\n{err3}"
        );
        assert!(has_hit(&err3, "normal_dep"), "case 3 round {round} normal_dep should hit store:\n{err3}");
    }
}
