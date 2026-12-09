//! `forge docker`: the recipe ignores sources, `cook` compiles the
//! dependencies only, and the real build after it compiles the workspace
//! only, whatever the modification times of the copied sources.
//!
//! Compiles with LLVM, or with the plugin `FORGE_BACKEND` names. The one
//! registry dependency comes from a local directory source: no network.
//! `init` writes a Dockerfile that compiles with the Forge backend, or with
//! LLVM for `--llvm`; `scripts/linux/docker-native.sh` builds one for real.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};

const PROJECT: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"app\", \"crates/*\"]\nresolver = \"2\"\n"),
    ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ntinydep = \"0.1\"\nutil = { path = \"../crates/util\" }\nmac = { path = \"../crates/mac\" }\n"),
    ("app/src/main.rs", "fn main() { println!(\"{} {} {}\", tinydep::greet(), util::number(), mac::answer!()); }\n"),
    ("crates/util/Cargo.toml", "[package]\nname = \"util\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/util/build.rs", "fn main() { println!(\"cargo:rustc-env=UTIL_NUMBER=7\"); }\n"),
    ("crates/util/src/lib.rs", "pub fn number() -> &'static str { env!(\"UTIL_NUMBER\") }\n"),
    ("crates/mac/Cargo.toml", "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
    ("crates/mac/src/lib.rs", "#[proc_macro]\npub fn answer(_: proc_macro::TokenStream) -> proc_macro::TokenStream { \"42\".parse().unwrap() }\n"),
];

const REGISTRY: &[(&str, &str)] = &[
    ("tinydep/Cargo.toml", "[package]\nname = \"tinydep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("tinydep/src/lib.rs", "pub fn greet() -> &'static str { \"dep\" }\n"),
    ("tinydep/.cargo-checksum.json", "{\"files\":{},\"package\":null}\n"),
];

struct Sandbox(PathBuf);

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-docker-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let s = Sandbox(dir);
        s.write("registry", REGISTRY);
        s.write("project", PROJECT);
        let config = format!(
            "[source.crates-io]\nreplace-with = \"vendored\"\n[source.vendored]\ndirectory = \"{}\"\n",
            s.0.join("registry").display()
        );
        s.write("project", &[(".cargo/config.toml", &config)]);
        s
    }

    fn write(&self, dir: &str, files: &[(&str, &str)]) {
        for (rel, text) in files {
            let p = self.0.join(dir).join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        }
    }

    fn forge(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME" | "FORGE_BACKEND") {
                cmd.env_remove(name);
            }
        }
        cmd.args(args).current_dir(cwd);
        cmd.env("FORGE_CARGO", std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true");
        cmd.envs(env.iter().copied()).output().unwrap()
    }

    /// `--llvm` unless a plugin is named.
    fn backend() -> &'static [&'static str] {
        if std::env::var_os("FORGE_BACKEND").is_some() { &[] } else { &["--llvm"] }
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ok(out: &Output) -> String {
    let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{log}");
    log
}

/// What `COPY . .` does: every file of `from`, with old modification times.
fn copy_tree(from: &Path, to: &Path, mtime: SystemTime) {
    for entry in fs::read_dir(from).unwrap().flatten() {
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if entry.file_name() == "target" {
            continue;
        }
        if src.is_dir() {
            fs::create_dir_all(&dst).unwrap();
            copy_tree(&src, &dst, mtime);
        } else {
            fs::copy(&src, &dst).unwrap();
            fs::File::options().write(true).open(&dst).unwrap().set_modified(mtime).unwrap();
        }
    }
}

fn compiled(log: &str, krate: &str) -> bool {
    log.lines().any(|l| l.trim_start().starts_with(&format!("Compiling {krate} v")))
}

#[test]
fn cook_compiles_dependencies_and_the_real_build_only_the_workspace() {
    let s = Sandbox::new("cook");
    let project = s.0.join("project");
    ok(&s.forge(&project, &["generate-lockfile", "--offline"], &[]));

    // The recipe: the same bytes after a source change.
    let recipe = s.0.join("recipe.json");
    let recipe_arg = recipe.to_str().unwrap();
    ok(&s.forge(&project, &["docker", "prepare", "--recipe-path", recipe_arg], &[]));
    let first = fs::read(&recipe).unwrap();
    s.write("project", &[("app/src/main.rs", "fn main() { println!(\"real {} {} {}\", tinydep::greet(), util::number(), mac::answer!()); }\n")]);
    ok(&s.forge(&project, &["docker", "prepare", "--recipe-path", recipe_arg], &[]));
    assert_eq!(fs::read(&recipe).unwrap(), first, "a source change must not change the recipe");
    let text = String::from_utf8(first).unwrap();
    assert!(!text.contains("println"), "{text}");

    // An empty directory, as in the Dockerfile's builder stage.
    let build = s.0.join("build");
    fs::create_dir_all(&build).unwrap();
    fs::copy(&recipe, build.join("recipe.json")).unwrap();
    let mut cook = vec!["docker", "cook", "--release", "--locked", "--recipe-path", "recipe.json"];
    cook.extend(Sandbox::backend());
    let out = s.forge(&build, &cook, &[]);
    let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(compiled(&log, "tinydep"), "{log}");
    if !out.status.success() {
        let outputs = files(&build.join("target/release"));
        assert!(
            !outputs.iter().any(|d| d.starts_with("libtinydep-") && d.ends_with(".rlib")),
            "cook failed despite leaving the dependency in the target directory: {outputs:?}"
        );
        assert_eq!(out.status.code(), Some(1), "{log}");
        assert!(
            log.contains("the build left no outputs of the 1 dependencies in ./target/release")
                && log.contains("the next build would compile them again")
                && log.contains("FORGE_CARGO selects the cargo"),
            "{log}"
        );
        return;
    }

    // The stubs are gone, the manifests stay.
    assert!(!build.join("app/src").exists());
    assert!(!build.join("crates/util/build.rs").exists());
    assert!(build.join("app/Cargo.toml").is_file() && build.join("Cargo.lock").is_file());
    // Cargo's two layouts: `deps/libtinydep-<hash>.rlib` and `build/tinydep/<hash>/out/...`.
    let outputs = files(&build.join("target/release"));
    assert!(outputs.iter().any(|d| d.starts_with("libtinydep-") && d.ends_with(".rlib")), "{outputs:?}");
    assert!(!outputs.iter().any(|d| d.starts_with("app-") || d.starts_with("libutil-") || d.starts_with("libmac-")), "{outputs:?}");
    assert!(!build.join("target/release/app").exists());

    // `COPY . .`: sources older than everything cook compiled.
    let old = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    copy_tree(&project, &build, old);
    let mut real = vec!["build", "--release", "--locked"];
    real.extend(Sandbox::backend());
    let log = ok(&s.forge(&build, &real, &[]));
    assert!(!compiled(&log, "tinydep"), "the dependency was compiled again:\n{log}");
    for krate in ["app", "util", "mac"] {
        assert!(compiled(&log, krate), "{krate} was not compiled:\n{log}");
    }
    let out = Command::new(build.join("target/release/app")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "real dep 7 42");
}

#[test]
fn init_writes_a_dockerfile_and_a_dockerignore() {
    let s = Sandbox::new("init");
    let project = s.0.join("project");
    let out = s.forge(&project, &["docker", "init", "--target", "gnu", "--base", "scratch"], &[]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("static"));

    for (base, target, from) in [
        ("scratch", "musl", "FROM scratch"),
        ("distroless", "musl", "FROM gcr.io/distroless/static-debian12:nonroot"),
        ("distroless", "gnu", "FROM gcr.io/distroless/cc-debian12:nonroot"),
        ("alpine", "musl", "FROM alpine:"),
        ("debian", "gnu", "FROM debian:bookworm-slim"),
        ("debian", "x86_64-unknown-linux-musl", "FROM debian:bookworm-slim"),
    ] {
        // The Forge backend unless `--llvm` asks for LLVM.
        for llvm in [false, true] {
            let _ = fs::remove_file(project.join("Dockerfile"));
            let _ = fs::remove_file(project.join(".dockerignore"));
            let mut args = vec!["docker", "init", "--base", base, "--target", target, "--port", "3000"];
            if llvm {
                args.push("--llvm");
            }
            let said = ok(&s.forge(&project, &args, &[]));
            assert!(said.contains(if llvm { "compiled with LLVM" } else { "compiled with the Forge backend" }), "{said}");
            let df = fs::read_to_string(project.join("Dockerfile")).unwrap();
            assert!(df.starts_with("# syntax=docker/dockerfile:1\n"));
            for id in ["forge-store,target=/root/.forge/store", "cargo-registry,target=/usr/local/cargo/registry", "cargo-git,target=/usr/local/cargo/git"] {
                assert_eq!(df.matches(&format!("--mount=type=cache,id={id}")).count(), if id.starts_with("forge-store") { 2 } else { 3 }, "{id}\n{df}");
            }
            // What Docker runs: not the comments.
            let commands: Vec<&str> = df.lines().filter(|l| !l.starts_with('#')).collect();
            let has = |needle: &str| commands.iter().any(|l| l.contains(needle));
            // No Cargo.lock: no --locked.
            assert!(!has("cook --release --locked") && !has("cook --release --llvm --locked"), "{df}");
            if llvm {
                assert!(has("forge docker cook --release --llvm ") && has("forge build --release --llvm "), "{df}");
                assert!(has("-p forge-tool \\") && !has("rustc_codegen_forge") && !has("forge setup"), "{df}");
                assert!(has("COPY --from=forge-build /root/.forge/bin/forge /root/.forge/bin/forge"), "{df}");
            } else {
                assert!(!has("--llvm"), "the Forge backend compiles, not LLVM\n{df}");
                assert!(has("forge docker cook --release --") && has("forge build --release --"), "{df}");
                assert!(has("-p forge-tool -p rustc_codegen_forge"), "{df}");
                assert!(has("/opt/forge/forge setup --backend /opt/forge/librustc_codegen_forge.so"), "{df}");
                assert!(has("&& forge doctor"), "{df}");
                assert!(has("rustup component add --toolchain \"$FORGE_TOOLCHAIN\" rustc-dev"), "{df}");
            }
            // The standard library of a `--target` goes to the toolchain that compiles.
            let musl = "\"$(uname -m)-unknown-linux-musl\"";
            let triple = if target == "musl" { musl } else { target };
            let add = if llvm { format!("RUN rustup target add {triple}") } else { format!("RUN rustup target add --toolchain \"$FORGE_TOOLCHAIN\" {triple}") };
            assert_eq!(commands.contains(&add.as_str()), target != "gnu", "{add}\n{df}");
            assert_eq!(has("rustup target add"), target != "gnu", "{df}");
            assert!(df.lines().any(|l| l.starts_with(from) && l.ends_with("AS runtime")), "{base} {target}\n{df}");
            assert!(df.contains("EXPOSE 3000") && df.contains("ENTRYPOINT [\"/usr/local/bin/app\"]"));
            // One file for linux/arm64 and linux/amd64, but for an explicit triple.
            assert!(target.starts_with("x86_64") || !commands.iter().any(|l| l.contains("x86_64") || l.contains("aarch64")), "{df}");
            let ignore = fs::read_to_string(project.join(".dockerignore")).unwrap();
            assert!(ignore.lines().any(|l| l == "target") && ignore.lines().any(|l| l == ".git"));
        }
    }
    // `--llvm` takes no value.
    let out = s.forge(&project, &["docker", "init", "--llvm=yes", "--output", "Dockerfile.bad"], &[]);
    assert!(!out.status.success() && !project.join("Dockerfile.bad").exists(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unexpected argument --llvm=yes"));

    // Not replaced without --force; a custom .dockerignore is kept.
    fs::write(project.join(".dockerignore"), "mine\n").unwrap();
    let out = s.forge(&project, &["docker", "init"], &[]);
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("--force"));
    ok(&s.forge(&project, &["docker", "init", "--output", "Dockerfile.prod"], &[]));
    assert_eq!(fs::read_to_string(project.join(".dockerignore")).unwrap(), "mine\n");
    assert!(project.join("Dockerfile.prod").is_file());
    // A lockfile: both commands of either Dockerfile are `--locked`.
    ok(&s.forge(&project, &["generate-lockfile", "--offline"], &[]));
    for (flag, cook, build) in [
        (None, "forge docker cook --release --locked --target", "forge build --release --locked --target"),
        (Some("--llvm"), "forge docker cook --release --llvm --locked --target", "forge build --release --llvm --locked --target"),
    ] {
        let mut args = vec!["docker", "init", "--output", "Dockerfile.locked", "--force"];
        args.extend(flag);
        ok(&s.forge(&project, &args, &[]));
        let df = fs::read_to_string(project.join("Dockerfile.locked")).unwrap();
        assert!(df.contains(cook) && df.contains(build), "{df}");
    }
    ok(&s.forge(&project, &["docker", "init", "--force"], &[]));
    assert!(fs::read_to_string(project.join(".dockerignore")).unwrap().contains("**/target"));
}

#[test]
fn build_runs_docker_with_buildkit() {
    let s = Sandbox::new("build");
    let project = s.0.join("project");
    // No Dockerfile yet.
    let out = s.forge(&project, &["docker", "build"], &[]);
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("forge docker init"));
    ok(&s.forge(&project, &["docker", "init"], &[]));

    let out = s.forge(&project, &["docker", "build"], &[("FORGE_DOCKER", "/nonexistent/docker")]);
    assert_eq!(out.status.code(), Some(127));
    assert!(String::from_utf8_lossy(&out.stderr).contains("install Docker"));

    let fake = s.0.join("fake-docker");
    let log = s.0.join("docker-args");
    fs::write(&fake, format!("#!/bin/sh\necho \"BUILDKIT=$DOCKER_BUILDKIT $*\" > {}\n", log.display())).unwrap();
    let mut perms = fs::metadata(&fake).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    fs::set_permissions(&fake, perms).unwrap();
    ok(&s.forge(&project, &["docker", "build", "--", "--no-cache"], &[("FORGE_DOCKER", fake.to_str().unwrap())]));
    let args = fs::read_to_string(&log).unwrap();
    // A virtual workspace: the tag comes from the directory.
    assert_eq!(args.trim(), "BUILDKIT=1 build --file ./Dockerfile --tag project:latest --no-cache .");
}

#[test]
fn symlinked_member_cooks_in_empty_dir_and_warnings_stay_accurate() {
    let s = Sandbox::new("symlink");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into());

    for (tag, pattern) in [("literal", "crates/x"), ("glob", "crates/*")] {
        let ws = s.0.join(format!("ws-{tag}"));
        s.write(
            &format!("ws-{tag}"),
            &[
                ("Cargo.toml", &format!("[workspace]\nmembers = [\"{pattern}\"]\nresolver = \"2\"\n")),
                ("shared/x/Cargo.toml", "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
                ("shared/x/src/lib.rs", "pub fn x() -> u32 { 1 }\n"),
            ],
        );
        fs::create_dir_all(ws.join("crates")).unwrap();
        std::os::unix::fs::symlink(ws.join("shared/x"), ws.join("crates/x")).unwrap();

        let recipe = s.0.join(format!("recipe-{tag}.json"));
        ok(&s.forge(&ws, &["docker", "prepare", "--recipe-path", recipe.to_str().unwrap()], &[]));

        // Cook in a genuinely empty directory without pre-creating any symlink.
        let build = s.0.join(format!("build-{tag}"));
        fs::create_dir_all(&build).unwrap();
        fs::copy(&recipe, build.join("recipe.json")).unwrap();
        ok(&s.forge(&build, &["docker", "cook", "--no-build", "--recipe-path", "recipe.json"], &[]));

        let meta = Command::new(&cargo)
            .args(["metadata", "--no-deps", "--offline", "--format-version", "1", "--manifest-path"])
            .arg(build.join("Cargo.toml"))
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&meta.stdout);
        let stderr = String::from_utf8_lossy(&meta.stderr);
        assert!(meta.status.success(), "{tag}: cargo metadata failed:\n{stdout}{stderr}");
        assert!(stdout.contains("\"name\":\"x\""), "{tag}: {stdout}");
    }

    // Missing path dependency warns "does not exist"; escaping symlink warns "outside the workspace".
    let outside = s.0.join("outside-pkg");
    s.write(
        "outside-pkg",
        &[
            ("Cargo.toml", "[package]\nname = \"ext\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            ("src/lib.rs", ""),
        ],
    );
    let warn_ws = s.0.join("ws-warn");
    s.write(
        "ws-warn",
        &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
            (
                "crates/ok/Cargo.toml",
                "[package]\nname = \"ok\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nghost = { path = \"../ghost\" }\n",
            ),
            ("crates/ok/src/lib.rs", ""),
        ],
    );
    std::os::unix::fs::symlink(&outside, warn_ws.join("crates/ext")).unwrap();

    let warn_recipe = s.0.join("recipe-warn.json");
    let out = s.forge(&warn_ws, &["docker", "prepare", "--recipe-path", warn_recipe.to_str().unwrap()], &[]);
    let log = ok(&out);
    assert!(log.contains("crates/ghost/Cargo.toml does not exist"), "{log}");
    assert!(log.contains("crates/ext is outside the workspace"), "{log}");
}

/// The names of the files under `dir`, at any depth.
fn files(dir: &Path) -> Vec<String> {
    let mut found = Vec::new();
    for e in fs::read_dir(dir).unwrap().flatten() {
        if e.path().is_dir() {
            found.extend(files(&e.path()));
        } else {
            found.push(e.file_name().to_string_lossy().into_owned());
        }
    }
    found
}
