//! Shared `./target` interoperability between plain `cargo` and `forge`:
//! - `cargo build` -> `forge build` rebuilds target codegen units with Forge.
//! - `forge build` -> `forge build` (warm) performs 0 rebuilds.
//! - `forge build` -> `cargo build` rebuilds target units cleanly with LLVM.
//! - `cargo check` <-> `forge check` performs 0 rebuilds.
//! - `cargo check` (rust-analyzer) <-> `forge build` preserves build scripts
//!   and proc-macros with 0 rebuilds, whoever compiled the proc-macros: a
//!   `forge build` keeps cargo's, and after one `cargo check` the reverse
//!   order settles too.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

struct Sandbox(PathBuf);

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join("rustc");
    if sibling.is_file() {
        sibling
    } else {
        PathBuf::from("rustc")
    }
}

fn host_triple() -> String {
    let out = Command::new(toolchain_rustc()).arg("-vV").output().unwrap();
    assert!(out.status.success());
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("host: "))
        .unwrap()
        .trim()
        .to_owned()
}

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-shared-target-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("proj/src")).unwrap();
        fs::write(
            dir.join("proj/Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[profile.dist]\ninherits = \"release\"\n",
        )
        .unwrap();
        fs::write(
            dir.join("proj/src/main.rs"),
            "#[inline(never)]\nfn work(n: u64) -> u64 {\n    let mut s = 0u64;\n    for i in 1..=n {\n        s = s.wrapping_add(i.wrapping_mul(i ^ 0x55aa));\n    }\n    s\n}\nfn main() {\n    println!(\"{}\", work(std::hint::black_box(100)));\n}\n",
        )
        .unwrap();
        Sandbox(dir)
    }

    fn new_workspace(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-shared-target-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let proj = dir.join("proj");
        for sub in ["pm_helper/src", "build_helper/src", "pm/src", "mylib/src", "app/src"] {
            fs::create_dir_all(proj.join(sub)).unwrap();
        }
        fs::write(
            proj.join("Cargo.toml"),
            "[workspace]\nmembers = [\"pm_helper\", \"build_helper\", \"pm\", \"mylib\", \"app\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("pm_helper/Cargo.toml"),
            "[package]\nname = \"pm_helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(proj.join("pm_helper/src/lib.rs"), "pub fn literal() -> &'static str { \"42u64\" }\n").unwrap();
        fs::write(
            proj.join("build_helper/Cargo.toml"),
            "[package]\nname = \"build_helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(proj.join("build_helper/src/lib.rs"), "pub fn greeting() -> &'static str { \"hello\" }\n").unwrap();
        fs::write(
            proj.join("pm/Cargo.toml"),
            "[package]\nname = \"pm\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n[dependencies]\npm_helper = { path = \"../pm_helper\" }\n",
        )
        .unwrap();
        fs::write(
            proj.join("pm/src/lib.rs"),
            "extern crate proc_macro;\nuse proc_macro::TokenStream;\n#[proc_macro]\npub fn answer(_: TokenStream) -> TokenStream { pm_helper::literal().parse().unwrap() }\n",
        )
        .unwrap();
        fs::write(
            proj.join("mylib/Cargo.toml"),
            "[package]\nname = \"mylib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("mylib/src/lib.rs"),
            "#[inline(never)]\npub fn helper(n: u64) -> u64 { n.wrapping_mul(3).wrapping_add(1) }\n",
        )
        .unwrap();
        let log_file = dir.join("build_script_runs.log");
        fs::write(
            proj.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\npm = { path = \"../pm\" }\nmylib = { path = \"../mylib\" }\n[build-dependencies]\nbuild_helper = { path = \"../build_helper\" }\n",
        )
        .unwrap();
        fs::write(
            proj.join("app/build.rs"),
            format!(
                "use std::io::Write;\nfn main() {{\n    let mut f = std::fs::OpenOptions::new().create(true).append(true).open({:?}).unwrap();\n    writeln!(f, \"run\").unwrap();\n    println!(\"cargo:rustc-env=GREETING={{}}\", build_helper::greeting());\n    println!(\"cargo:rerun-if-changed=build.rs\");\n}}\n",
                log_file
            ),
        )
        .unwrap();
        fs::write(
            proj.join("app/src/main.rs"),
            "fn main() {\n    println!(\"{} {}\", env!(\"GREETING\"), mylib::helper(pm::answer!()));\n}\n",
        )
        .unwrap();
        Sandbox(dir)
    }

    fn new_shared_host_target_workspace(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-shared-target-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let proj = dir.join("proj");
        for sub in ["shared/src", "bh_real/src", "pm/src", "app/src"] {
            fs::create_dir_all(proj.join(sub)).unwrap();
        }
        fs::write(
            proj.join("Cargo.toml"),
            "[workspace]\nmembers = [\"shared\", \"bh_real\", \"pm\", \"app\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("shared/Cargo.toml"),
            "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("shared/src/lib.rs"),
            "#[inline(never)]\npub fn val(n: u64) -> u64 { n.wrapping_mul(7).wrapping_add(3) }\n",
        )
        .unwrap();
        fs::write(
            proj.join("bh_real/Cargo.toml"),
            "[package]\nname = \"bh_real\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("bh_real/src/lib.rs"),
            "pub fn tag() -> &'static str { \"renamed-host\" }\n",
        )
        .unwrap();
        fs::write(
            proj.join("pm/Cargo.toml"),
            "[package]\nname = \"pm\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n[dependencies]\nshared = { path = \"../shared\" }\n",
        )
        .unwrap();
        fs::write(
            proj.join("pm/src/lib.rs"),
            "extern crate proc_macro;\nuse proc_macro::TokenStream;\n#[proc_macro]\npub fn magic(_: TokenStream) -> TokenStream {\n    format!(\"{}u64\", shared::val(5)).parse().unwrap()\n}\n",
        )
        .unwrap();
        let log_file = dir.join("build_script_runs.log");
        fs::write(
            proj.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nshared = { path = \"../shared\" }\npm = { path = \"../pm\" }\n[build-dependencies]\nshared = { path = \"../shared\" }\nbhren = { package = \"bh_real\", path = \"../bh_real\" }\n",
        )
        .unwrap();
        fs::write(
            proj.join("app/build.rs"),
            format!(
                "use std::io::Write;\nfn main() {{\n    let mut f = std::fs::OpenOptions::new().create(true).append(true).open({:?}).unwrap();\n    writeln!(f, \"run\").unwrap();\n    println!(\"cargo:rustc-env=TAG={{}}-{{}}\", bhren::tag(), shared::val(2));\n    println!(\"cargo:rerun-if-changed=build.rs\");\n}}\n",
                log_file
            ),
        )
        .unwrap();
        fs::write(
            proj.join("app/src/main.rs"),
            "fn main() {\n    println!(\"{} {}\", env!(\"TAG\"), shared::val(std::hint::black_box(pm::magic!())));\n}\n",
        )
        .unwrap();
        Sandbox(dir)
    }

    fn clean_env(cmd: &mut Command) {
        // macOS adds this one to a process that did not inherit it.
        cmd.env_remove("__CF_USER_TEXT_ENCODING");
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI");
    }

    fn cargo(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO"));
        Self::clean_env(&mut cmd);
        cmd.env("RUSTC", toolchain_rustc())
            .args(args)
            .current_dir(self.0.join("proj"))
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn forge(&self, args: &[&str], backend: Option<&Path>, extra_env: &[(&str, &str)]) -> Output {
        self.forge_in("", args, backend, extra_env)
    }

    /// `forge` run in `sub`, a directory of the project.
    fn forge_in(&self, sub: &str, args: &[&str], backend: Option<&Path>, extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(FORGE);
        Self::clean_env(&mut cmd);
        cmd.args(args).current_dir(self.0.join("proj").join(sub));
        match backend {
            Some(plugin) => {
                cmd.env("FORGE_BACKEND", plugin);
            }
            None => {
                cmd.arg("--llvm");
            }
        }
        cmd.env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn binary_path(&self, rel: &str) -> PathBuf {
        self.0.join("proj").join(rel)
    }

    fn build_script_runs(&self) -> usize {
        fs::read_to_string(self.0.join("build_script_runs.log"))
            .map(|s| s.lines().count())
            .unwrap_or(0)
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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
    let candidate = PathBuf::from(home).join(".forge/backend").join(plugin_name);
    if !candidate.is_file() {
        return None;
    }
    let marker = candidate.with_extension("rustc-version");
    let recorded = fs::read_to_string(marker).ok()?;
    let out = Command::new(toolchain_rustc()).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let current = String::from_utf8_lossy(&out.stdout);
    // The same rustc for the same machine: an x64 and an Arm64 toolchain
    // share a commit.
    fn field<'a>(s: &'a str, name: &str) -> Option<&'a str> {
        s.lines().find_map(|l| l.strip_prefix(name)).map(str::trim)
    }
    let same = |name| field(&recorded, name).is_some() && field(&recorded, name) == field(&current, name);
    (same("commit-hash: ") && same("host: ")).then_some(candidate)
}

#[test]
fn cargo_and_forge_rebuild_when_sharing_target_dir() {
    let sb = Sandbox::new("release");
    let backend = find_matching_backend();
    let bin = sb.binary_path("target/release/demo");

    // 1. Plain `cargo build --release` populates `./target`.
    let cargo_first = sb.cargo(&["build", "--release", "--offline"], &[]);
    let cargo_first_err = String::from_utf8_lossy(&cargo_first.stderr);
    assert!(cargo_first.status.success(), "{cargo_first_err}");
    assert!(cargo_first_err.contains("Compiling demo"), "{cargo_first_err}");
    let cargo_bytes = fs::read(&bin).unwrap();
    let expected_out = Command::new(&bin).output().unwrap();
    assert!(expected_out.status.success());

    // 2. `forge build --release --llvm` must NOT invalidate Cargo's LLVM build.
    let forge_llvm = sb.forge(&["build", "--release", "--no-store", "--offline"], None, &[]);
    let forge_llvm_err = String::from_utf8_lossy(&forge_llvm.stderr);
    assert!(forge_llvm.status.success(), "{forge_llvm_err}");
    assert!(
        !forge_llvm_err.contains("Compiling demo"),
        "forge --llvm needlessly rebuilt plain cargo LLVM artifact:\n{forge_llvm_err}"
    );

    let Some(plugin) = backend.as_deref() else {
        return;
    };

    // 3. `forge build --release --no-store` in the SAME `./target` must rebuild
    //    with Forge instead of silently reusing Cargo's LLVM artifact.
    let forge_first = sb.forge(&["build", "--release", "--no-store", "--offline"], Some(plugin), &[]);
    let forge_first_err = String::from_utf8_lossy(&forge_first.stderr);
    assert!(forge_first.status.success(), "{forge_first_err}");
    assert!(forge_first_err.contains("Compiling demo"), "forge reused cargo's target artifact:\n{forge_first_err}");
    let forge_bytes = fs::read(&bin).unwrap();
    assert_ne!(forge_bytes, cargo_bytes, "expected distinct binary from Forge backend vs Cargo LLVM");
    let forge_run = Command::new(&bin).output().unwrap();
    assert_eq!(forge_run.stdout, expected_out.stdout);

    // 4. A second `forge build --release --no-store` is a warm no-op (0 rebuilds).
    let forge_warm = sb.forge(&["build", "--release", "--no-store", "--offline"], Some(plugin), &[]);
    let forge_warm_err = String::from_utf8_lossy(&forge_warm.stderr);
    assert!(forge_warm.status.success(), "{forge_warm_err}");
    assert!(!forge_warm_err.contains("Compiling demo"), "unexpected rebuild on warm forge build:\n{forge_warm_err}");

    // 5. Switching back from `forge` to plain `cargo` rebuilds cleanly with LLVM.
    let cargo_second = sb.cargo(&["build", "--release", "--offline"], &[]);
    let cargo_second_err = String::from_utf8_lossy(&cargo_second.stderr);
    assert!(cargo_second.status.success(), "{cargo_second_err}");
    assert!(cargo_second_err.contains("Compiling demo"), "cargo did not rebuild after forge:\n{cargo_second_err}");

    // 6. `FORGE_NO_PROBE_CACHE=1` also rebuilds with Forge.
    let forge_nocache = sb.forge(
        &["build", "--release", "--no-store", "--offline"],
        Some(plugin),
        &[("FORGE_NO_PROBE_CACHE", "1")],
    );
    let forge_nocache_err = String::from_utf8_lossy(&forge_nocache.stderr);
    assert!(forge_nocache.status.success(), "{forge_nocache_err}");
    assert!(
        forge_nocache_err.contains("Compiling demo"),
        "forge with FORGE_NO_PROBE_CACHE=1 reused cargo's artifact:\n{forge_nocache_err}"
    );
    assert_ne!(fs::read(&bin).unwrap(), cargo_bytes);
}

#[test]
fn cargo_check_and_forge_check_never_thrash() {
    let sb = Sandbox::new_workspace("check-loop");
    let backend = find_matching_backend();

    let first = sb.cargo(&["check", "--offline"], &[]);
    let first_err = String::from_utf8_lossy(&first.stderr);
    assert!(first.status.success(), "{first_err}");
    assert_eq!(sb.build_script_runs(), 1);

    for round in 0..2 {
        let fc = sb.forge(&["check", "--no-store", "--offline"], backend.as_deref(), &[]);
        let fc_err = String::from_utf8_lossy(&fc.stderr);
        assert!(fc.status.success(), "round {round} forge check failed:\n{fc_err}");
        assert!(
            !fc_err.contains("Compiling") && !fc_err.contains("Checking"),
            "round {round} forge check rebuilt after cargo check:\n{fc_err}"
        );

        let cc = sb.cargo(&["check", "--offline"], &[]);
        let cc_err = String::from_utf8_lossy(&cc.stderr);
        assert!(cc.status.success(), "round {round} cargo check failed:\n{cc_err}");
        assert!(
            !cc_err.contains("Compiling") && !cc_err.contains("Checking"),
            "round {round} cargo check rebuilt after forge check:\n{cc_err}"
        );
    }
    assert_eq!(sb.build_script_runs(), 1, "build.rs should never re-run across check switches");
}

#[test]
fn cargo_check_and_forge_build_share_build_scripts_and_proc_macros() {
    let sb = Sandbox::new_workspace("ra-build-loop");
    let backend = find_matching_backend();

    // 1. rust-analyzer (`cargo check -p app`) populates build.rs + proc-macro + check metadata.
    let cc1 = sb.cargo(&["check", "-p", "app", "--offline"], &[]);
    let cc1_err = String::from_utf8_lossy(&cc1.stderr);
    assert!(cc1.status.success(), "{cc1_err}");
    assert_eq!(sb.build_script_runs(), 1);

    // 2. `forge build -p app` compiles only target units (`mylib`, `app`) without
    //    rebuilding or re-running `build.rs` or recompiling `pm` / `pm_helper` / `build_helper`.
    let fb1 = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], backend.as_deref(), &[]);
    let fb1_err = String::from_utf8_lossy(&fb1.stderr);
    assert!(fb1.status.success(), "{fb1_err}");
    assert!(!fb1_err.contains("Compiling pm"), "proc-macro rebuilt on forge build:\n{fb1_err}");
    assert!(!fb1_err.contains("Compiling build_helper"), "build-dep rebuilt on forge build:\n{fb1_err}");
    assert_eq!(sb.build_script_runs(), 1, "build.rs re-ran on forge build:\n{fb1_err}");
    let out = Command::new(sb.binary_path("target/debug/app")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hello 127");

    // 3. Repeated `cargo check -p app` <-> `forge build -p app` switches must do 0 rebuilds.
    for round in 0..2 {
        let cc = sb.cargo(&["check", "-p", "app", "--offline"], &[]);
        let cc_err = String::from_utf8_lossy(&cc.stderr);
        assert!(cc.status.success(), "round {round} cargo check:\n{cc_err}");
        assert!(
            !cc_err.contains("Compiling") && !cc_err.contains("Checking"),
            "round {round} cargo check rebuilt after forge build:\n{cc_err}"
        );

        let fb = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], backend.as_deref(), &[]);
        let fb_err = String::from_utf8_lossy(&fb.stderr);
        assert!(fb.status.success(), "round {round} forge build:\n{fb_err}");
        assert!(
            !fb_err.contains("Compiling"),
            "round {round} warm forge build rebuilt after cargo check:\n{fb_err}"
        );
    }
    assert_eq!(sb.build_script_runs(), 1, "build.rs re-ran during check <-> build loop");

    let Some(plugin) = backend.as_deref() else {
        return;
    };

    // 4. Switching to plain `cargo build -p app` rebuilds target units with LLVM
    //    (still leaving build.rs and proc-macro untouched), and switching back to
    //    `forge build -p app` rebuilds only target units with Forge.
    let cb = sb.cargo(&["build", "-p", "app", "--offline"], &[]);
    let cb_err = String::from_utf8_lossy(&cb.stderr);
    assert!(cb.status.success(), "{cb_err}");
    assert!(cb_err.contains("Compiling mylib") && cb_err.contains("Compiling app"), "{cb_err}");
    assert!(!cb_err.contains("Compiling pm"), "{cb_err}");
    assert_eq!(sb.build_script_runs(), 1);
    let llvm_bytes = fs::read(sb.binary_path("target/debug/app")).unwrap();

    let fb2 = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], Some(plugin), &[]);
    let fb2_err = String::from_utf8_lossy(&fb2.stderr);
    assert!(fb2.status.success(), "{fb2_err}");
    assert!(fb2_err.contains("Compiling mylib") && fb2_err.contains("Compiling app"), "{fb2_err}");
    assert!(!fb2_err.contains("Compiling pm"), "proc-macro rebuilt on cargo->forge switch:\n{fb2_err}");
    assert!(!fb2_err.contains("Compiling build_helper"), "build-dep rebuilt on cargo->forge switch:\n{fb2_err}");
    assert_eq!(sb.build_script_runs(), 1, "build.rs re-ran on cargo->forge switch:\n{fb2_err}");
    assert_ne!(fs::read(sb.binary_path("target/debug/app")).unwrap(), llvm_bytes);
}

/// The other order, with Forge's proc-macros (the default where it can) and
/// with `--no-host-macros`: a cold `forge build` first, then rust-analyzer.
/// Plain `cargo check` compiles again, once, the host code Forge's build
/// compiled (it depends on Forge's configuration, which cargo does not
/// know); `forge build` then keeps cargo's, and from there no switch
/// compiles anything.
#[test]
fn forge_build_then_cargo_check_settle_after_one_round() {
    let Some(plugin) = find_matching_backend() else { return };
    for extra in [&[][..], &["--no-host-macros"]] {
        let sb = Sandbox::new_workspace(if extra.is_empty() { "fb-first" } else { "fb-first-no-host" });
        let forge = |cmd: &str| {
            let args: Vec<&str> = [cmd, "-p", "app", "--no-store", "--offline"].iter().chain(extra).copied().collect();
            let out = sb.forge(&args, Some(&plugin), &[]);
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert!(out.status.success(), "{args:?}:\n{err}");
            err
        };
        let cargo_check = || {
            let out = sb.cargo(&["check", "-p", "app", "--offline"], &[]);
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert!(out.status.success(), "{err}");
            err
        };
        let compiled = |err: &str| err.contains("Compiling") || err.contains("Checking");

        forge("build");
        cargo_check();
        let fb = forge("build");
        for host in ["pm", "pm_helper", "build_helper"] {
            assert!(!fb.contains(&format!("Compiling {host} ")), "{extra:?}: `{host}` is cargo's host code, and was compiled again:\n{fb}");
        }
        let runs = sb.build_script_runs();
        for round in 0..2 {
            let cc = cargo_check();
            assert!(!compiled(&cc), "{extra:?}: round {round}: cargo check after forge build:\n{cc}");
            let fb = forge("build");
            assert!(!compiled(&fb), "{extra:?}: round {round}: forge build after cargo check:\n{fb}");
            let fc = forge("check");
            assert!(!compiled(&fc), "{extra:?}: round {round}: forge check after forge build:\n{fc}");
        }
        assert_eq!(sb.build_script_runs(), runs, "{extra:?}: build.rs ran again during the check <-> build loop");
        let out = Command::new(sb.binary_path("target/debug/app")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hello 127");
    }
}

#[test]
fn shared_target_handles_custom_profile_target_triple_and_target_dir() {
    let Some(plugin) = find_matching_backend() else {
        return;
    };
    let sb = Sandbox::new("edge-cases");
    let triple = host_triple();

    // 1. Custom profile (`--profile dist`).
    let c_prof = sb.cargo(&["build", "--profile", "dist", "--offline"], &[]);
    assert!(c_prof.status.success(), "{}", String::from_utf8_lossy(&c_prof.stderr));
    let prof_bin = sb.binary_path("target/dist/demo");
    let c_prof_bytes = fs::read(&prof_bin).unwrap();
    let f_prof = sb.forge(&["build", "--profile", "dist", "--no-store", "--offline"], Some(&plugin), &[]);
    let f_prof_err = String::from_utf8_lossy(&f_prof.stderr);
    assert!(f_prof.status.success(), "{f_prof_err}");
    assert!(f_prof_err.contains("Compiling demo"), "custom profile reused cargo artifact:\n{f_prof_err}");
    assert_ne!(fs::read(&prof_bin).unwrap(), c_prof_bytes);
    let f_prof_warm = sb.forge(&["build", "--profile", "dist", "--no-store", "--offline"], Some(&plugin), &[]);
    assert!(!String::from_utf8_lossy(&f_prof_warm.stderr).contains("Compiling demo"));

    // 2. Explicit `--target <triple>`.
    let c_tgt = sb.cargo(&["build", "--release", "--target", &triple, "--offline"], &[]);
    assert!(c_tgt.status.success(), "{}", String::from_utf8_lossy(&c_tgt.stderr));
    let tgt_bin = sb.binary_path(&format!("target/{triple}/release/demo"));
    let c_tgt_bytes = fs::read(&tgt_bin).unwrap();
    let f_tgt = sb.forge(&["build", "--release", "--target", &triple, "--no-store", "--offline"], Some(&plugin), &[]);
    let f_tgt_err = String::from_utf8_lossy(&f_tgt.stderr);
    assert!(f_tgt.status.success(), "{f_tgt_err}");
    assert!(f_tgt_err.contains("Compiling demo"), "--target reused cargo artifact:\n{f_tgt_err}");
    assert_ne!(fs::read(&tgt_bin).unwrap(), c_tgt_bytes);
    let f_tgt_warm = sb.forge(&["build", "--release", "--target", &triple, "--no-store", "--offline"], Some(&plugin), &[]);
    assert!(!String::from_utf8_lossy(&f_tgt_warm.stderr).contains("Compiling demo"));

    // 3. Explicit `--target-dir` and `CARGO_TARGET_DIR`.
    let alt_dir = sb.0.join("alt-target");
    let alt_str = alt_dir.to_str().unwrap();
    let c_alt = sb.cargo(&["build", "--release", "--target-dir", alt_str, "--offline"], &[]);
    assert!(c_alt.status.success(), "{}", String::from_utf8_lossy(&c_alt.stderr));
    let alt_bin = alt_dir.join("release/demo");
    let c_alt_bytes = fs::read(&alt_bin).unwrap();
    let f_alt = sb.forge(
        &["build", "--release", "--no-store", "--offline"],
        Some(&plugin),
        &[("CARGO_TARGET_DIR", alt_str)],
    );
    let f_alt_err = String::from_utf8_lossy(&f_alt.stderr);
    assert!(f_alt.status.success(), "{f_alt_err}");
    assert!(f_alt_err.contains("Compiling demo"), "CARGO_TARGET_DIR reused cargo artifact:\n{f_alt_err}");
    assert_ne!(fs::read(&alt_bin).unwrap(), c_alt_bytes);
}

#[test]
fn configured_directories_are_found_from_any_directory_of_the_project() {
    let Some(plugin) = find_matching_backend() else {
        return;
    };
    let sb = Sandbox::new("config-dirs");
    fs::create_dir_all(sb.0.join("proj/.cargo")).unwrap();
    // Relative to the directory of `.cargo`, as Cargo reads it, from
    // `src` as from the project: there are plain cargo's units to rebuild.
    for (config, bin) in [
        ("[build]\ntarget-dir = \"tgt\"\n", "tgt/release/demo"),
        ("[build]\nbuild-dir = \"{workspace-root}/bd\"\ntarget-dir = \"tgt2\"\n", "tgt2/release/demo"),
    ] {
        fs::write(sb.0.join("proj/.cargo/config.toml"), config).unwrap();
        let cargo = sb.cargo(&["build", "--release", "--offline"], &[]);
        let cargo_err = String::from_utf8_lossy(&cargo.stderr);
        assert!(cargo.status.success(), "{cargo_err}");
        assert!(cargo_err.contains("Compiling demo"), "{config}\n{cargo_err}");
        let cargo_bytes = fs::read(sb.binary_path(bin)).unwrap();
        let forge = sb.forge_in("src", &["build", "--release", "--no-store", "--offline"], Some(&plugin), &[]);
        let forge_err = String::from_utf8_lossy(&forge.stderr);
        assert!(forge.status.success(), "{forge_err}");
        assert!(forge_err.contains("Compiling demo"), "{config}: forge reused cargo's artifact:\n{forge_err}");
        assert_ne!(fs::read(sb.binary_path(bin)).unwrap(), cargo_bytes, "{config}");
        let warm = sb.forge_in("src", &["build", "--release", "--no-store", "--offline"], Some(&plugin), &[]);
        let warm_err = String::from_utf8_lossy(&warm.stderr);
        assert!(warm.status.success() && !warm_err.contains("Compiling demo"), "{config}:\n{warm_err}");
    }
}

#[test]
fn shared_host_target_dep_and_renamed_build_dep_settle_in_one_run() {
    let Some(plugin) = find_matching_backend() else {
        return;
    };
    let sb = Sandbox::new_shared_host_target_workspace("shared-host-target");
    let bin = sb.binary_path("target/debug/app");

    // 1. Plain `cargo build -p app` compiles everything with LLVM.
    let cb = sb.cargo(&["build", "-p", "app", "--offline"], &[]);
    let cb_err = String::from_utf8_lossy(&cb.stderr);
    assert!(cb.status.success(), "{cb_err}");
    assert_eq!(sb.build_script_runs(), 1);
    let cargo_bytes = fs::read(&bin).unwrap();
    let expected = Command::new(&bin).output().unwrap();
    assert!(expected.status.success());
    assert_eq!(String::from_utf8_lossy(&expected.stdout).trim(), "renamed-host-17 269");

    // 2. First `forge build -p app`: rebuilds `shared` + `app` (and Cargo cascades
    //    `pm` and `build.rs` in the SAME run because both hash + dep files are deleted),
    //    while preserving the renamed host-only build-dep `bh_real`.
    let fb1 = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], Some(&plugin), &[]);
    let fb1_err = String::from_utf8_lossy(&fb1.stderr);
    assert!(fb1.status.success(), "{fb1_err}");
    assert!(fb1_err.contains("Compiling shared"), "expected shared to rebuild with Forge:\n{fb1_err}");
    assert!(fb1_err.contains("Compiling app"), "expected app to rebuild with Forge:\n{fb1_err}");
    assert!(
        !fb1_err.contains("Compiling bh_real"),
        "renamed host-only build-dep `bh_real` must not be invalidated/rebuilt:\n{fb1_err}"
    );
    let forge_bytes = fs::read(&bin).unwrap();
    assert_ne!(forge_bytes, cargo_bytes, "expected distinct binary from Forge backend vs Cargo LLVM");
    let forge_out = Command::new(&bin).output().unwrap();
    assert_eq!(forge_out.stdout, expected.stdout);
    let runs_after_fb1 = sb.build_script_runs();

    // 3. Second (warm) `forge build -p app`: MUST rebuild ZERO units and NOT re-run `build.rs`.
    let fb2 = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], Some(&plugin), &[]);
    let fb2_err = String::from_utf8_lossy(&fb2.stderr);
    assert!(fb2.status.success(), "{fb2_err}");
    assert!(
        !fb2_err.contains("Compiling") && !fb2_err.contains("Checking"),
        "warm forge build unexpectedly rebuilt units after shared host+target dep switch:\n{fb2_err}"
    );
    assert_eq!(
        sb.build_script_runs(),
        runs_after_fb1,
        "warm forge build unexpectedly re-ran build.rs:\n{fb2_err}"
    );
}

#[test]
fn forge_rebuilds_after_rustc_info_cache_disabled_and_killed_plain_cargo() {
    let Some(plugin) = find_matching_backend() else {
        return;
    };
    let sb = Sandbox::new_workspace("rustc-info-and-kill");
    let info_path = sb.0.join("proj/target/.rustc_info.json");

    // 1. Warm Forge build populates `target/debug`, `.forge-fp-scan`, and `.rustc_info.json`.
    let fb1 = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], Some(&plugin), &[]);
    let fb1_err = String::from_utf8_lossy(&fb1.stderr);
    assert!(fb1.status.success(), "{fb1_err}");
    assert!(info_path.is_file(), "expected .rustc_info.json after forge build");

    let fb_warm = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], Some(&plugin), &[]);
    let fb_warm_err = String::from_utf8_lossy(&fb_warm.stderr);
    assert!(fb_warm.status.success(), "{fb_warm_err}");
    assert!(
        !fb_warm_err.contains("Compiling"),
        "expected warm forge build to be a no-op:\n{fb_warm_err}"
    );

    // 2. Plain `cargo` with `CARGO_CACHE_RUSTC_INFO=0` rebuilds `mylib` without
    //    rewriting `.rustc_info.json`. The next `forge build` must rebuild `mylib`.
    let info_before = fs::read(&info_path).unwrap();
    fs::write(
        sb.0.join("proj/mylib/src/lib.rs"),
        "#[inline(never)]\npub fn helper(n: u64) -> u64 { n.wrapping_mul(5).wrapping_add(2) }\n",
    )
    .unwrap();
    let cb_nocache = sb.cargo(
        &["build", "-p", "mylib", "--offline"],
        &[("CARGO_CACHE_RUSTC_INFO", "0")],
    );
    let cb_nocache_err = String::from_utf8_lossy(&cb_nocache.stderr);
    assert!(cb_nocache.status.success(), "{cb_nocache_err}");
    assert!(cb_nocache_err.contains("Compiling mylib"), "{cb_nocache_err}");
    assert_eq!(
        fs::read(&info_path).unwrap(),
        info_before,
        "CARGO_CACHE_RUSTC_INFO=0 should leave .rustc_info.json untouched"
    );

    let fb_after_nocache = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], Some(&plugin), &[]);
    let fb_after_nocache_err = String::from_utf8_lossy(&fb_after_nocache.stderr);
    assert!(fb_after_nocache.status.success(), "{fb_after_nocache_err}");
    assert!(
        fb_after_nocache_err.contains("Compiling mylib"),
        "forge reused plain-cargo LLVM mylib built with CARGO_CACHE_RUSTC_INFO=0:\n{fb_after_nocache_err}"
    );

    // 3. Plain `cargo` exits/fails mid-run after compiling `mylib` (before `app`
    //    completes), with `CARGO_CACHE_RUSTC_INFO=0`. The next `forge build`
    //    must still invalidate and rebuild `mylib`.
    let orig_main = fs::read_to_string(sb.0.join("proj/app/src/main.rs")).unwrap();
    fs::write(
        sb.0.join("proj/mylib/src/lib.rs"),
        "#[inline(never)]\npub fn helper(n: u64) -> u64 { n.wrapping_mul(7).wrapping_add(3) }\n",
    )
    .unwrap();
    fs::write(
        sb.0.join("proj/app/src/main.rs"),
        "fn main() { compile_error!(\"stop mid-run\"); }\n",
    )
    .unwrap();
    let cb_partial = sb.cargo(
        &["build", "-p", "app", "--offline", "-j1"],
        &[("CARGO_CACHE_RUSTC_INFO", "0"), ("CARGO_BUILD_PIPELINING", "false")],
    );
    let cb_partial_err = String::from_utf8_lossy(&cb_partial.stderr);
    assert!(!cb_partial.status.success(), "expected partial plain cargo build to fail:\n{cb_partial_err}");
    assert!(cb_partial_err.contains("Compiling mylib"), "{cb_partial_err}");

    fs::write(sb.0.join("proj/app/src/main.rs"), orig_main).unwrap();
    let fb_after_partial = sb.forge(&["build", "-p", "app", "--no-store", "--offline"], Some(&plugin), &[]);
    let fb_after_partial_err = String::from_utf8_lossy(&fb_after_partial.stderr);
    assert!(fb_after_partial.status.success(), "{fb_after_partial_err}");
    assert!(
        fb_after_partial_err.contains("Compiling mylib"),
        "forge reused plain-cargo LLVM mylib from partial/aborted cargo build:\n{fb_after_partial_err}"
    );
}

/// Cargo and the direct compiler may both write the same test executable.
/// The results must be interchangeable even when Cargo cannot see an edit
/// by mtime, or when another process has modified the executable itself.
#[test]
fn offline_test_plan_and_plain_cargo_share_the_same_executable_safely() {
    let Some(backend) = find_matching_backend() else { return };
    let sb = Sandbox::new("test-plan");
    let main = sb.binary_path("src/main.rs");
    let base = "fn main() {}\n#[test] fn check() { assert_eq!(7, 7); }\n";
    fs::write(&main, base).unwrap();
    let stamp = fs::metadata(&main).unwrap().modified().unwrap();
    let target = sb.0.canonicalize().unwrap().join("build");
    let env = [
        ("FORGE_TRACE", "front,noop"),
        ("FORGE_NO_LLVM_FALLBACK", "1"),
        ("CARGO_TARGET_DIR", target.to_str().unwrap()),
    ];
    let args = ["test", "--offline", "--no-run", "--bin", "demo", "-j2"];
    let build = || {
        let run = sb.forge(&args, Some(&backend), &env);
        let output = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.success(), "{output}");
        assert!(run.stdout.is_empty(), "{}", String::from_utf8_lossy(&run.stdout));
        output
    };
    assert!(sb.cargo(&["generate-lockfile", "--offline"], &env).status.success());
    let seed = build();
    let path = seed.lines().find(|line| line.contains("Executable unittests"))
        .and_then(|line| line.rsplit_once(" ("))
        .and_then(|(_, path)| path.strip_suffix(')')).unwrap_or_else(|| panic!("{seed}"));
    let binary = sb.binary_path(path);
    let initial = fs::read(&binary).unwrap();
    let run = || Command::new(&binary).args(["--exact", "check"]).output().unwrap();
    assert!(run().status.success());
    // Classic layouts and older stable toolchains use the Cargo fallback.
    let active = seed.contains("recorded test plan");
    if cfg!(target_os = "macos") && binary.starts_with(target.join("debug/build")) {
        assert!(active, "{seed}");
    }
    let warm = build();
    if active {
        assert!(warm.contains("verified test binary") && !warm.contains("cargo_wait"), "{warm}");

        // Replace the file so that a hardlink cannot alter the clean copy.
        let time = fs::metadata(&binary).unwrap().modified().unwrap();
        let perms = fs::metadata(&binary).unwrap().permissions();
        let mut bytes = initial.clone();
        bytes[0] ^= 1;
        fs::remove_file(&binary).unwrap();
        fs::write(&binary, &bytes).unwrap();
        fs::set_permissions(&binary, perms).unwrap();
        fs::File::options().write(true).open(&binary).unwrap().set_modified(time).unwrap();
        let restored = build();
        assert!(restored.contains("restored test binary"), "{restored}");
        assert_eq!(fs::read(&binary).unwrap(), initial);
    }

    fs::write(&main, format!("{base}\n#[allow(dead_code)]\nfn double(value: u32) -> u32 {{ value.saturating_mul(2) }}\n")).unwrap();
    let addition = build();
    if addition.contains("verified private test additions") {
        assert_eq!(fs::read(&binary).unwrap(), initial);
    }
    let write = |text: &str| {
        fs::write(&main, text).unwrap();
        fs::File::options().write(true).open(&main).unwrap().set_modified(stamp).unwrap();
        assert_eq!(fs::metadata(&main).unwrap().modified().unwrap(), stamp);
    };
    write(&base.replace("7, 7", "7, 8"));
    let changed = build();
    if changed.contains("recompiled test leaf") {
        std::thread::sleep(std::time::Duration::from_millis(30));
        let unchanged = build();
        assert!(unchanged.contains("verified previous test edit"), "{unchanged}");
    }
    let failed = run();
    assert_eq!(failed.status.code(), Some(101), "{changed}");
    assert!(String::from_utf8_lossy(&failed.stdout).contains("1 failed"));
    write(base);
    let reverted = build();
    assert!(run().status.success(), "{reverted}");
    if changed.contains("recompiled test leaf") {
        assert_eq!(fs::read(&binary).unwrap(), initial);
    }

    fs::write(&main, format!("{base}\n#[allow(dead_code)]\nfn broken() -> bool {{ 42 }}\n")).unwrap();
    let bad = sb.forge(&args, Some(&backend), &env);
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("mismatched types"));
    write(base);
    let cargo = sb.cargo(&["test", "--bin", "demo", "--offline", "-j2"], &env);
    assert!(cargo.status.success(), "{}", String::from_utf8_lossy(&cargo.stderr));
    assert!(String::from_utf8_lossy(&cargo.stdout).contains("1 passed"));
}

/// The compiler runs beside the build script on the values of its previous
/// run. When the script then prints others, that executable must not appear.
#[test]
fn offline_test_edit_is_not_published_before_its_build_script_confirms() {
    let Some(backend) = find_matching_backend() else { return };
    let sb = Sandbox::new("test-plan-script");
    let main = sb.binary_path("src/main.rs");
    let value = sb.0.canonicalize().unwrap().join("value");
    fs::write(&value, "first").unwrap();
    // The file is outside the package and not declared to Cargo.
    fs::write(
        sb.binary_path("build.rs"),
        format!("fn main() {{ println!(\"cargo::rustc-env=VALUE={{}}\", std::fs::read_to_string({value:?}).unwrap()); }}\n"),
    )
    .unwrap();
    let write = |edit: &str| {
        let text = format!("fn main() {{}}\n#[test] fn check() {{ println!(\"<{{}} {edit}>\", env!(\"VALUE\")); }}\n");
        fs::write(&main, text).unwrap();
    };
    write("one");
    let target = sb.0.canonicalize().unwrap().join("build");
    let env = [
        ("FORGE_TRACE", "front,noop"),
        ("FORGE_NO_LLVM_FALLBACK", "1"),
        ("CARGO_TARGET_DIR", target.to_str().unwrap()),
    ];
    assert!(sb.cargo(&["generate-lockfile", "--offline"], &env).status.success());
    let build = |expected: &str| {
        let run = sb.forge(&["test", "--offline", "--no-run", "--bin", "demo", "-j2"], Some(&backend), &env);
        let output = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.success(), "{output}");
        let path = output.lines().find(|line| line.contains("Executable unittests"))
            .and_then(|line| line.rsplit_once(" ("))
            .and_then(|(_, path)| path.strip_suffix(')')).unwrap_or_else(|| panic!("{output}"));
        let test = Command::new(sb.binary_path(path)).args(["--nocapture", "check"]).output().unwrap();
        let printed = String::from_utf8_lossy(&test.stdout).into_owned();
        assert!(printed.contains(expected), "{expected}: {printed}\n{output}");
        output
    };
    let active = build("<first one>").contains("recorded test plan");
    write("two");
    let same = build("<first two>");
    fs::write(&value, "second").unwrap();
    write("three");
    let other = build("<second three>");
    if active {
        assert!(same.contains("recompiled test leaf"), "{same}");
        assert!(other.contains("test build script output changed"), "{other}");
        assert!(!other.contains("recompiled test leaf"), "{other}");
    }
    write("one");
    build("<second one>");
}

/// On macOS a debugger reads the lines of dependencies in their archives. A
/// worktree which gets its test executable from a sibling needs them too,
/// but an archive that is already there may be one that Cargo vouches for.
#[test]
#[cfg(target_os = "macos")]
fn offline_test_in_a_new_worktree_has_the_archives_of_its_debug_map() {
    let Some(backend) = find_matching_backend() else { return };
    let sb = Sandbox::new("test-plan-archives");
    let manifest = |name: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    let demo = manifest("demo") + "[dependencies]\nmylib = { path = \"mylib\" }\n[workspace]\nmembers = [\"mylib\"]\n";
    let test = |n: u64, value: u64| {
        format!("fn main() {{}}\n#[test] fn check() {{ assert_eq!(mylib::helper({n}), {value}); }}\n")
    };
    fs::create_dir_all(sb.binary_path("mylib/src")).unwrap();
    // A first build that creates it changes the directory of the package.
    fs::create_dir(sb.binary_path("target")).unwrap();
    for (path, text) in [
        ("Cargo.toml", demo),
        ("mylib/Cargo.toml", manifest("mylib")),
        ("mylib/src/lib.rs", "#[inline(never)]\npub fn helper(n: u64) -> u64 { n.wrapping_mul(3) }\n".into()),
        ("src/main.rs", test(2, 6)),
        (".gitignore", "/target\n".into()),
    ] {
        fs::write(sb.binary_path(path), text).unwrap();
    }
    assert!(sb.cargo(&["generate-lockfile", "--offline"], &[]).status.success());
    let git = |args: &[&str]| {
        let id = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"];
        let out = Command::new("git").args(id).args(args).current_dir(sb.binary_path("")).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    };
    git(&["init", "-q"]);
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "one"]);
    git(&["worktree", "add", "-q", "--detach", "../new"]);
    git(&["worktree", "add", "-q", "--detach", "../edited"]);
    let env = [("FORGE_TRACE", "front,noop"), ("FORGE_NO_LLVM_FALLBACK", "1")];
    let build = |sub: &str| {
        let run = sb.forge_in(sub, &["test", "--offline", "--no-run", "--bin", "demo", "-j2"], Some(&backend), &env);
        let output = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.success(), "{output}");
        let path = output.lines().find(|line| line.contains("Executable unittests"))
            .and_then(|line| line.rsplit_once(" ("))
            .and_then(|(_, path)| path.strip_suffix(')')).unwrap_or_else(|| panic!("{output}"));
        (output.clone(), sb.binary_path(sub).join(path))
    };
    // Every file that the debug map of `binary` names, without the toolchain's.
    let map = |sub: &str, binary: &Path| -> Vec<PathBuf> {
        let out = Command::new("nm").arg("-ap").arg(binary).output().unwrap();
        assert!(out.status.success());
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let names = text.lines().filter_map(|line| line.split_once(" OSO ")).map(|(_, name)| name);
        let names = names.map(|name| name.split('(').next().unwrap()).filter(|name| !name.contains("/rustlib/"));
        names.map(|name| sb.binary_path(sub).join("target").join(name)).collect()
    };
    let (seed, binary) = build("");
    // Classic layouts and older stable toolchains use the Cargo fallback.
    if !binary.starts_with(sb.binary_path("target/debug/build")) {
        return;
    }
    assert!(seed.contains("recorded test plan"), "{seed}");
    let is_archive = |path: &&PathBuf| path.extension().is_some_and(|ext| ext == "rlib");
    let original = map("", &binary);
    let original = original.iter().find(is_archive).expect("no archive in the debug map");
    let (first, binary) = build("../new");
    assert!(first.contains("restored test binary"), "{first}");
    let files = map("../new", &binary);
    let missing: Vec<_> = files.iter().filter(|path| !path.is_file()).collect();
    assert!(missing.is_empty(), "{missing:?}\n{first}");
    let archive = files.iter().find(is_archive).unwrap();
    assert_eq!(fs::read(archive).unwrap(), fs::read(original).unwrap());

    // The same for an edit, whether a sibling compiled it before or not.
    for (sub, n, how) in [
        ("", 3, "recompiled test leaf"),
        ("../edited", 3, "restored compiled test edit"),
        ("../edited", 4, "recompiled test leaf"),
    ] {
        fs::write(sb.binary_path(sub).join("src/main.rs"), test(n, 3 * n)).unwrap();
        let (edited, binary) = build(sub);
        assert!(edited.contains(how), "{edited}");
        let missing: Vec<_> = map(sub, &binary).into_iter().filter(|path| !path.is_file()).collect();
        assert!(missing.is_empty(), "{missing:?}\n{edited}");
        assert!(Command::new(&binary).output().unwrap().status.success());
    }

    // Neither replace an archive nor supply one that a fingerprint describes.
    fs::remove_file(&binary).unwrap();
    fs::write(archive, "another").unwrap();
    assert!(build("../new").0.contains("restored test binary"));
    assert_eq!(fs::read(archive).unwrap(), b"another");
    fs::remove_file(&binary).unwrap();
    fs::remove_file(archive).unwrap();
    let fingerprint = archive.parent().unwrap().with_file_name("fingerprint");
    fs::create_dir(&fingerprint).unwrap();
    assert!(build("../new").0.contains("restored test binary"));
    assert!(!archive.exists());
    fs::remove_dir(fingerprint).unwrap();

    // Cargo starts from its own fingerprints, not from the files we left.
    fs::remove_file(&binary).unwrap();
    assert!(build("../new").0.contains("archives of the debug map"));
    let lib = sb.binary_path("../new/mylib/src/lib.rs");
    fs::write(&lib, "#[inline(never)]\npub fn helper(n: u64) -> u64 { n.wrapping_mul(5) }\n").unwrap();
    fs::write(sb.binary_path("../new/src/main.rs"), test(2, 10)).unwrap();
    let (rebuilt, binary) = build("../new");
    assert!(rebuilt.contains("Compiling mylib"), "{rebuilt}");
    assert!(Command::new(&binary).output().unwrap().status.success(), "{rebuilt}");
}

/// A repository with a worktree on another branch at the same revision, and
/// the trace of an offline test build in one of them with what the test
/// prints.
#[cfg(target_os = "macos")]
struct Siblings {
    sb: Sandbox,
    backend: PathBuf,
}

#[cfg(target_os = "macos")]
impl Siblings {
    fn new(name: &str, script: &str) -> Option<Siblings> {
        let backend = find_matching_backend()?;
        let sb = Sandbox::new(name);
        fs::write(sb.binary_path("build.rs"), script).unwrap();
        fs::write(sb.binary_path("src/main.rs"), "fn main() {}\n#[test] fn check() { println!(\"<{}>\", env!(\"VALUE\")); }\n").unwrap();
        fs::write(sb.binary_path(".gitignore"), "/target\n").unwrap();
        fs::create_dir(sb.binary_path("target")).unwrap();
        assert!(sb.cargo(&["generate-lockfile", "--offline"], &[]).status.success());
        let siblings = Siblings { sb, backend };
        siblings.git("", &["init", "-q", "-b", "first"]);
        siblings.git("", &["add", "."]);
        siblings.git("", &["commit", "-q", "-m", "one"]);
        siblings.git("", &["worktree", "add", "-q", "-b", "second", "../new"]);
        Some(siblings)
    }

    fn git(&self, sub: &str, args: &[&str]) {
        let id = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"];
        let out = Command::new("git").args(id).args(args).current_dir(self.sb.binary_path(sub)).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }

    fn test(&self, sub: &str) -> (String, String) {
        let env = [("FORGE_TRACE", "front,noop"), ("FORGE_NO_LLVM_FALLBACK", "1")];
        let run = self.sb.forge_in(sub, &["test", "--offline", "--no-run", "--bin", "demo", "-j2"], Some(&self.backend), &env);
        let trace = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.success(), "{trace}");
        let path = trace.lines().find(|line| line.contains("Executable unittests"))
            .and_then(|line| line.rsplit_once(" ("))
            .and_then(|(_, path)| path.strip_suffix(')')).unwrap_or_else(|| panic!("{trace}"));
        let test = Command::new(self.sb.binary_path(sub).join(path)).args(["--nocapture", "check"]).output().unwrap();
        let printed = String::from_utf8_lossy(&test.stdout).into_owned();
        let value = printed.split_once('<').and_then(|(_, rest)| rest.split_once('>')).unwrap_or_else(|| panic!("{printed}")).0;
        (value.to_owned(), trace)
    }
}

/// Worktrees at one revision differ in their branch and in their directory,
/// which a build script may put in the program.
#[test]
#[cfg(target_os = "macos")]
fn offline_test_of_a_sibling_has_the_values_of_its_own_checkout() {
    let branch = r#"fn main() {
    let out = std::process::Command::new("git").args(["rev-parse", "--abbrev-ref", "HEAD"]).output().unwrap();
    println!("cargo:rustc-env=VALUE={}", String::from_utf8(out.stdout).unwrap().trim());
}
"#;
    let Some(repo) = Siblings::new("test-plan-branch", branch) else { return };
    let (value, first) = repo.test("");
    assert_eq!(value, "first", "{first}");
    let active = first.contains("recorded test plan");
    let (value, trace) = repo.test("../new");
    assert_eq!(value, "second", "{trace}");
    if active {
        assert!(trace.contains("test build script output changed") && !trace.contains("restored test binary"), "{trace}");
    }
    // Neither replaces the other's.
    for (sub, expected) in [("", "first"), ("../new", "second"), ("", "first")] {
        let (value, trace) = repo.test(sub);
        assert_eq!(value, expected, "{trace}");
    }
    // The same for a branch that changed between an edit and its revert.
    let main = repo.sb.binary_path("src/main.rs");
    let text = fs::read_to_string(&main).unwrap();
    fs::write(&main, text.replace("<{}>", "<{}> edited")).unwrap();
    assert_eq!(repo.test("").0, "first");
    repo.git("", &["switch", "-q", "-c", "third"]);
    fs::write(&main, &text).unwrap();
    let (value, trace) = repo.test("");
    assert_eq!(value, "third", "{trace}");

    let directory = r#"fn main() {
    let dir = std::env::current_dir().unwrap();
    println!("cargo:rustc-env=VALUE={}", dir.file_name().unwrap().to_str().unwrap());
}
"#;
    // The script of one checkout can also hold its path, or find it.
    let compiled = directory.replace("std::env::current_dir().unwrap()", "std::path::Path::new(env!(\"CARGO_MANIFEST_DIR\"))");
    let program = directory.replace(
        "std::env::current_dir().unwrap()",
        "std::env::current_exe().unwrap().ancestors().find(|dir| dir.join(\"Cargo.toml\").exists()).unwrap().to_owned()",
    );
    for (name, script) in [("directory", directory), ("compiled", &compiled), ("program", &program)] {
        let repo = Siblings::new(&format!("test-plan-{name}"), script).unwrap();
        assert_eq!(repo.test("").0, "proj");
        let (value, trace) = repo.test("../new");
        assert_eq!(value, "new", "{name}: {trace}");
    }

    // A script with the same answer everywhere does not prevent the reuse.
    let revision = branch.replace("\"--abbrev-ref\", ", "");
    let repo = Siblings::new("test-plan-revision", &revision).unwrap();
    let (value, _) = repo.test("");
    let (again, trace) = repo.test("../new");
    assert_eq!(value, again);
    if active {
        assert!(trace.contains("restored test binary") && !trace.contains("cargo_wait"), "{trace}");
        let tag = fs::read_to_string(repo.sb.binary_path("../new/target/CACHEDIR.TAG")).unwrap();
        assert!(tag.starts_with("Signature: 8a477f597d28d172789f06886806bc55"), "{tag}");
    }
}

/// `limit` is a pattern here, not a parameter: the function is correct in a
/// crate of its own only.
#[test]
#[cfg(target_os = "macos")]
fn offline_test_refuses_a_parameter_named_like_a_constant() {
    let Some(backend) = find_matching_backend() else { return };
    let sb = Sandbox::new("test-plan-pattern");
    let main = sb.binary_path("src/main.rs");
    let base = "#[allow(non_upper_case_globals)]\nconst limit: u32 = 7;\nfn main() { std::process::exit(limit as i32) }\n#[test] fn check() {}\n";
    fs::write(&main, base).unwrap();
    fs::create_dir(sb.binary_path("target")).unwrap();
    assert!(sb.cargo(&["generate-lockfile", "--offline"], &[]).status.success());
    let env = [("FORGE_TRACE", "front,noop"), ("FORGE_NO_LLVM_FALLBACK", "1")];
    let test = |param: &str| {
        fs::write(&main, format!("{base}\n#[allow(dead_code)]\nfn same({param}: u32) -> u32 {{ {param} }}\n")).unwrap();
        let run = sb.forge(&["test", "--offline", "--no-run", "--bin", "demo", "-j2"], Some(&backend), &env);
        (run.status.success(), String::from_utf8_lossy(&run.stderr).into_owned())
    };
    let seed = sb.forge(&["test", "--offline", "--no-run", "--bin", "demo", "-j2"], Some(&backend), &env);
    let seed = String::from_utf8_lossy(&seed.stderr).into_owned();
    let (done, trace) = test("value");
    assert!(done, "{trace}");
    if seed.contains("recorded test plan") {
        assert!(trace.contains("verified private test additions"), "{trace}");
    }
    let (done, trace) = test("limit");
    assert!(!done && trace.contains("E0005"), "{trace}");
}

/// Cargo compiled the old contents of a dependency outside the workspace,
/// which changed before the build ended. The next build must see that.
#[test]
#[cfg(target_os = "macos")]
fn offline_test_plan_refuses_a_dependency_edited_during_the_build() {
    let Some(backend) = find_matching_backend() else { return };
    // Forge keeps no plan for the first spelling, edited or not.
    edit_dependency_during_the_build(&backend, "relative", |_| "../shared".into());
    edit_dependency_during_the_build(&backend, "absolute", |shared| shared.to_str().unwrap().into());
}

#[cfg(target_os = "macos")]
fn edit_dependency_during_the_build(backend: &Path, name: &str, spelling: impl Fn(&Path) -> String) {
    let sb = Sandbox::new(&format!("test-plan-shared-{name}"));
    let shared = sb.0.canonicalize().unwrap().join("shared");
    fs::create_dir_all(shared.join("src")).unwrap();
    fs::write(shared.join("Cargo.toml"), "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    let library = shared.join("src/lib.rs");
    let text = |value: u32| format!("#[inline(never)]\npub fn value() -> u32 {{ {value} }}\n");
    fs::write(&library, text(111)).unwrap();
    let manifest = fs::read_to_string(sb.binary_path("Cargo.toml")).unwrap();
    fs::write(sb.binary_path("Cargo.toml"), format!("{manifest}\n[dependencies]\nshared = {{ path = {:?} }}\n", spelling(&shared))).unwrap();
    fs::write(sb.binary_path("src/main.rs"), "fn main() {}\n#[test] fn check() { println!(\"<{}>\", shared::value()); }\n").unwrap();
    fs::create_dir(sb.binary_path("target")).unwrap();
    // The script runs while Cargo compiles the library, and the test waits
    // for both. Once told to, it edits the library as soon as it exists.
    let (request, edit) = (sb.0.join("request"), text(222));
    let script = format!(
        r#"use std::{{fs, path::Path, thread, time::Duration}};
fn built(dir: &Path) -> bool {{
    fs::read_dir(dir).into_iter().flatten().flatten().any(|e| {{
        let name = e.file_name().into_string().unwrap();
        name.starts_with("libshared") && name.ends_with(".rlib") || e.file_type().unwrap().is_dir() && built(&e.path())
    }})
}}
fn main() {{
    println!("cargo::rustc-env=UNUSED=1");
    if fs::remove_file({request:?}).is_err() {{ return; }}
    for _ in 0..1200 {{
        if built(Path::new("target")) {{
            thread::sleep(Duration::from_millis(300));
            return fs::write({library:?}, {edit:?}).unwrap();
        }}
        thread::sleep(Duration::from_millis(25));
    }}
    panic!("the library was not compiled");
}}
"#
    );
    fs::write(sb.binary_path("build.rs"), script).unwrap();
    let env = [("FORGE_TRACE", "front,noop"), ("FORGE_NO_LLVM_FALLBACK", "1")];
    assert!(sb.cargo(&["generate-lockfile", "--offline"], &[]).status.success());
    let test = || {
        let run = sb.forge(&["test", "--offline", "--no-run", "--bin", "demo", "-j2"], Some(backend), &env);
        let trace = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.success(), "{trace}");
        let path = trace.lines().find(|line| line.contains("Executable unittests"))
            .and_then(|line| line.rsplit_once(" ("))
            .and_then(|(_, path)| path.strip_suffix(')')).unwrap_or_else(|| panic!("{trace}"));
        let out = Command::new(sb.binary_path(path)).args(["--nocapture", "check"]).output().unwrap();
        (String::from_utf8_lossy(&out.stdout).into_owned(), trace)
    };
    // Nothing else in this project prevents a plan.
    let (printed, trace) = test();
    assert!(printed.contains("<111>"), "{printed}\n{trace}");
    if name == "absolute" && trace.contains("/target/debug/build/") {
        assert!(trace.contains("recorded test plan"), "{trace}");
        assert!(test().1.contains("verified test binary"));
    }
    fs::remove_dir_all(sb.binary_path("target")).unwrap();
    fs::create_dir(sb.binary_path("target")).unwrap();
    fs::write(&library, text(100)).unwrap();
    fs::write(&request, "").unwrap();
    let (printed, trace) = test();
    assert!(printed.contains("<100>") && !request.exists(), "{printed}\n{trace}");
    assert_eq!(fs::read_to_string(&library).unwrap(), edit);
    for _ in 0..2 {
        let (printed, trace) = test();
        assert!(printed.contains("<222>"), "{printed}\n{trace}");
    }
    assert!(!trace.contains("recorded test plan"), "{trace}");
}
