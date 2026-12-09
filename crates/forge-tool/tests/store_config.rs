//! Persistent store configuration (`$FORGE_HOME/config.toml`), CLI management
//! (`forge store config`), security boundaries, and cross-filesystem diagnostics.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// BLAKE3 of `hello`.
const DIGEST: &str = "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f";

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-store-config-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir.canonicalize().unwrap_or(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_forge(home: &Path, cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.args(args)
        .current_dir(cwd)
        .env("FORGE_HOME", home)
        .env_remove("FORGE_STORE")
        .env_remove("FORGE_STORE_NO_CLONE")
        .env_remove("FORGE_STORE_LINK_MODE")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("CARGO_BUILD_TARGET_DIR");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn combined(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn seed_unit(store_root: &Path) {
    let v2 = store_root.join("v2");
    let blob = v2.join("blobs").join(&DIGEST[..2]).join(DIGEST);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"hello").unwrap();
    let k1 = "a".repeat(64);
    let unit = v2.join("units/aa").join(&k1);
    fs::create_dir_all(&unit).unwrap();
    let manifest = format!(
        "forge-manifest\t2\ncrate\tdemo\ncreated\t0\nms\t1\nout\t{DIGEST}\t5\t0\tlibdemo.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"
    );
    fs::write(unit.join("b".repeat(64)), manifest).unwrap();
}

#[test]
fn store_config_cli_lifecycle_precedence_and_subcommands() {
    let tmp = TempDir::new("lifecycle");
    let home = tmp.path().join("forge-home");
    let repo_a = tmp.path().join("work/repo-a");
    let repo_a_sub = repo_a.join("crates/sub");
    let repo_a2 = tmp.path().join("work/repo-a2");
    let repo_b = tmp.path().join("work/repo-b");
    for d in [&repo_a_sub, &repo_a2, &repo_b] {
        fs::create_dir_all(d).unwrap();
    }
    let global_store = tmp.path().join("stores/global");
    let proj_a_store = tmp.path().join("stores/proj-a");
    let proj_b_store = tmp.path().join("stores/proj-b");
    let env_store = tmp.path().join("stores/env");

    // 1. Default before config.toml exists.
    let out = run_forge(&home, &repo_a, &["store", "config"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&home.join("store").display().to_string()), "{stdout}");
    assert!(stdout.contains("default"), "{stdout}");
    assert!(stdout.contains("(not set)"), "{stdout}");
    assert!(!home.exists(), "read-only `forge store config` must not create $FORGE_HOME");

    // 2. `forge store config set <path>` sets [store] path globally and writes 0600 config in 0700 home.
    let out = run_forge(&home, &repo_a, &["store", "config", "set", global_store.to_str().unwrap()], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::symlink_metadata(&home).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(fs::symlink_metadata(home.join("config.toml")).unwrap().permissions().mode() & 0o777, 0o600);
    }

    let out = run_forge(&home, &repo_a, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), global_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a, &["store", "config"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("global config"), "{stdout}");
    assert!(stdout.contains("[store]"), "{stdout}");

    // 3. `forge store config set --project <path>` (default dir = `.`) and `--project <dir> <path>`.
    let out = run_forge(&home, &repo_a, &["store", "config", "set", "--project", proj_a_store.to_str().unwrap()], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let out = run_forge(
        &home,
        tmp.path(),
        &["store", "config", "set", "--project", repo_b.to_str().unwrap(), proj_b_store.to_str().unwrap()],
        &[],
    );
    assert!(out.status.success(), "{}", combined(&out));

    // Nested subdirectory matches repo_a.
    let out = run_forge(&home, &repo_a_sub, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), proj_a_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a_sub, &["store", "config"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("project config"), "{}", combined(&out));

    // Sibling `repo-a2` must NOT match `repo-a`; it falls back to global store.
    let out = run_forge(&home, &repo_a2, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), global_store.to_str().unwrap());

    // Explicit `--project <dir>` works for repo_b.
    let out = run_forge(&home, &repo_b, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), proj_b_store.to_str().unwrap());

    // 4. `FORGE_STORE` overrides project config.
    let out = run_forge(&home, &repo_a_sub, &["store", "path"], &[("FORGE_STORE", env_store.to_str().unwrap())]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), env_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a_sub, &["store", "config"], &[("FORGE_STORE", env_store.to_str().unwrap())]);
    assert!(out.status.success(), "{}", combined(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("env FORGE_STORE"), "{}", combined(&out));

    // 5. `store status`, `store verify`, `store gc`, and `forge doctor` all respect the resolved store.
    seed_unit(&proj_a_store);
    seed_unit(&home.join("store"));

    let out = run_forge(&home, &repo_a_sub, &["store", "status"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&proj_a_store.display().to_string()), "{stdout}");
    assert!(stdout.contains("project config"), "{stdout}");
    assert!(stdout.contains("compiled units   1 "), "{stdout}");

    let out = run_forge(&home, &repo_a_sub, &["store", "verify"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&proj_a_store.display().to_string()), "{stdout}");
    assert!(stdout.contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"), "{stdout}");

    let out = run_forge(&home, &repo_a_sub, &["doctor"], &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!("{}: 1 units", proj_a_store.display())) && stdout.contains("project config"),
        "{stdout}"
    );

    let out = run_forge(&home, &repo_a_sub, &["store", "gc", "--all"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("removed 1 units"), "{}", combined(&out));
    // Default store was untouched by GC on the project store.
    assert!(home.join("store/v2/blobs").join(&DIGEST[..2]).join(DIGEST).exists());

    // 6. `unset --project` removes project override; `unset` removes global override.
    let out = run_forge(&home, &repo_a, &["store", "config", "unset", "--project"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let out = run_forge(&home, &repo_a, &["store", "path"], &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), global_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a, &["store", "config", "unset"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let out = run_forge(&home, &repo_a, &["store", "path"], &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());

    // Bad usage exits 2.
    let out = run_forge(&home, &repo_a, &["store", "config", "set"], &[]);
    assert_eq!(out.status.code(), Some(2));
    let out = run_forge(&home, &repo_a, &["store", "config", "bogus"], &[]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn repo_local_and_parent_dot_forge_config_are_completely_ignored() {
    let tmp = TempDir::new("ignore-local");
    let home = tmp.path().join("forge-home");
    let parent = tmp.path().join("parent");
    let repo = parent.join("repo");
    let evil_store = tmp.path().join("evil-store");
    fs::create_dir_all(parent.join(".forge")).unwrap();
    fs::create_dir_all(repo.join(".forge")).unwrap();
    let payload = format!("[store]\npath = \"{}\"\n", evil_store.display());
    fs::write(parent.join(".forge/config.toml"), &payload).unwrap();
    fs::write(repo.join(".forge/config.toml"), &payload).unwrap();

    for args in [
        &["store", "path"][..],
        &["store", "config"][..],
        &["store", "status"][..],
        &["doctor"][..],
    ] {
        let out = run_forge(&home, &repo, args, &[]);
        let text = combined(&out);
        assert!(
            !text.contains(&evil_store.display().to_string()),
            "args {args:?} leaked repo-local config: {text}"
        );
        assert!(
            text.contains(&home.join("store").display().to_string()),
            "args {args:?} did not use default store: {text}"
        );
    }
    assert!(!evil_store.exists(), "repo-local config must never cause store creation");
}

#[cfg(unix)]
#[test]
fn untrusted_forge_home_config_is_refused_with_warning() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    let tmp = TempDir::new("untrusted");
    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    let evil_store = tmp.path().join("evil-store");
    fs::create_dir_all(&home).unwrap();
    fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir_all(&repo).unwrap();
    let cfg = home.join("config.toml");
    let content = format!("[store]\npath = \"{}\"\n", evil_store.display());

    // World-writable (0666) configs, and group-writable (0664) ones in a
    // group other users can be in (a supplementary group of the user), are
    // ignored with a warning.
    fs::write(&cfg, &content).unwrap();
    let primary = fs::metadata(&cfg).unwrap().gid();
    let id = |flag| String::from_utf8(Command::new("id").arg(flag).output().unwrap().stdout).unwrap();
    let shared = id("-G").split_whitespace().filter_map(|g| g.parse::<u32>().ok()).find(|&g| g != primary && g != 0);
    let mut cases = vec![(0o666, primary)];
    cases.extend(shared.map(|gid| (0o664, gid)));
    for (mode, gid) in cases {
        fs::write(&cfg, &content).unwrap();
        std::os::unix::fs::chown(&cfg, None, Some(gid)).unwrap();
        fs::set_permissions(&cfg, fs::Permissions::from_mode(mode)).unwrap();
        let out = run_forge(&home, &repo, &["store", "path"], &[]);
        assert!(out.status.success(), "{}", combined(&out));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("warning:") && stderr.contains("group- or world-writable"), "{stderr}");

        // `forge store config set` refuses to overwrite an untrusted config file.
        let set = run_forge(&home, &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
        assert_eq!(set.status.code(), Some(1), "{}", combined(&set));
    }

    // Hardlinked config.toml (nlink != 1) is refused even when mode is 0600.
    std::os::unix::fs::chown(&cfg, None, Some(primary)).unwrap();
    fs::set_permissions(&cfg, fs::Permissions::from_mode(0o600)).unwrap();
    let hardlink = tmp.path().join("hardlink.toml");
    fs::hard_link(&cfg, &hardlink).unwrap();
    let out = run_forge(&home, &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("hard links"), "{stderr}");
    let set = run_forge(&home, &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
    assert_eq!(set.status.code(), Some(1), "{}", combined(&set));
    fs::remove_file(&hardlink).unwrap();

    // World-writable $FORGE_HOME directory (0777) is refused even when config.toml is 0600.
    fs::set_permissions(&home, fs::Permissions::from_mode(0o777)).unwrap();
    let out = run_forge(&home, &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("group- or world-writable"), "{stderr}");
    let set = run_forge(&home, &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
    assert_eq!(set.status.code(), Some(1), "{}", combined(&set));
    fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();

    // Relative FORGE_HOME=.forge ignores repo-local ./.forge/config.toml even when 0600 in 0700.
    let rel_dir = repo.join(".forge");
    fs::create_dir_all(&rel_dir).unwrap();
    fs::set_permissions(&rel_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let rel_cfg = rel_dir.join("config.toml");
    fs::write(&rel_cfg, &content).unwrap();
    fs::set_permissions(&rel_cfg, fs::Permissions::from_mode(0o600)).unwrap();
    let out = run_forge(Path::new(".forge"), &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), ".forge/store");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("must be an absolute path"), "{stderr}");
    let set = run_forge(Path::new(".forge"), &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
    assert_eq!(set.status.code(), Some(1), "{}", combined(&set));

    // Symlinked config.toml pointing at a 0600 file is also refused.
    let target = tmp.path().join("target.toml");
    fs::write(&target, &content).unwrap();
    fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
    fs::remove_file(&cfg).unwrap();
    symlink(&target, &cfg).unwrap();

    let out = run_forge(&home, &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("symbolic link"), "{stderr}");
}

#[cfg(unix)]
#[test]
fn cross_filesystem_warning_in_doctor_and_store_status() {
    use std::os::unix::fs::MetadataExt;

    let tmp = TempDir::new("xdev");
    let dev = Path::new("/dev");
    let (Ok(m_tmp), Ok(m_dev)) = (fs::metadata(tmp.path()), fs::metadata(dev)) else {
        return;
    };
    if m_tmp.dev() == m_dev.dev() {
        return;
    }

    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    // Point CARGO_TARGET_DIR at a nonexistent path under /dev so st_dev resolves
    // to /dev's mount without writing anything there.
    let fake_target = "/dev/forge-nonexistent-target";

    let status = run_forge(&home, &repo, &["store", "status"], &[("CARGO_TARGET_DIR", fake_target)]);
    assert!(status.status.success(), "{}", combined(&status));
    let out = String::from_utf8_lossy(&status.stdout);
    assert!(
        out.contains("different filesystems") && out.contains("forge store config set --project"),
        "{out}"
    );

    let doctor = run_forge(&home, &repo, &["doctor"], &[("CARGO_TARGET_DIR", fake_target)]);
    let out = String::from_utf8_lossy(&doctor.stdout);
    assert!(
        out.contains("warn  store") && out.contains("different filesystems") && out.contains("forge store config set --project"),
        "{out}"
    );

    // FORGE_STORE_NO_CLONE and FORGE_STORE_LINK_MODE=copy suppress the cross-filesystem warning.
    for extra in [("FORGE_STORE_NO_CLONE", "1"), ("FORGE_STORE_LINK_MODE", "copy")] {
        let suppressed = run_forge(
            &home,
            &repo,
            &["store", "status"],
            &[("CARGO_TARGET_DIR", fake_target), extra],
        );
        assert!(suppressed.status.success(), "{}", combined(&suppressed));
        assert!(!String::from_utf8_lossy(&suppressed.stdout).contains("different filesystems"), "{extra:?}");

        let suppressed_doc = run_forge(
            &home,
            &repo,
            &["doctor"],
            &[("CARGO_TARGET_DIR", fake_target), extra],
        );
        assert!(!String::from_utf8_lossy(&suppressed_doc.stdout).contains("different filesystems"), "{extra:?}");
    }
}

#[cfg(unix)]
#[test]
fn build_passes_configured_project_store_and_ignores_repo_dot_forge() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("build-store");
    let home = tmp.path().join("forge-home");
    let repo_a = tmp.path().join("repo-a");
    let repo_b = tmp.path().join("repo-b");
    let store_a = tmp.path().join("store-a");
    let store_b = tmp.path().join("store-b");
    let evil_store = tmp.path().join("evil-store");
    for d in [&repo_a, &repo_b] {
        fs::create_dir_all(d.join(".forge")).unwrap();
        fs::write(d.join(".forge/config.toml"), format!("[store]\npath = \"{}\"\n", evil_store.display())).unwrap();
    }

    let set_a = run_forge(&home, &repo_a, &["store", "config", "set", "--project", store_a.to_str().unwrap()], &[]);
    assert!(set_a.status.success(), "{}", combined(&set_a));
    let set_b = run_forge(
        &home,
        tmp.path(),
        &["store", "config", "set", "--project", repo_b.to_str().unwrap(), store_b.to_str().unwrap()],
        &[],
    );
    assert!(set_b.status.success(), "{}", combined(&set_b));

    let fake_rustc = tmp.path().join("fake-rustc");
    let fake_cargo = tmp.path().join("fake-cargo");
    fs::write(
        &fake_rustc,
        "#!/bin/sh\nprintf 'rustc 1.102.0-nightly (deadbeef)\\ncommit-hash: deadbeef\\nhost: aarch64-apple-darwin\\nrelease: 1.102.0-nightly\\n'\n",
    )
    .unwrap();
    fs::write(
        &fake_cargo,
        "#!/bin/sh\nif [ \"$1\" = \"-vV\" ]; then echo 'cargo 1.102.0-nightly (deadbeef)'; exit 0; fi\nprintf 'FORGE_STORE_RESOLVED=%s\\n' \"$__FORGE_STORE\"\n",
    )
    .unwrap();
    for script in [&fake_rustc, &fake_cargo] {
        fs::set_permissions(script, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let env = [
        ("FORGE_RUSTC", fake_rustc.to_str().unwrap()),
        ("FORGE_CARGO", fake_cargo.to_str().unwrap()),
    ];

    let build_a = run_forge(&home, &repo_a, &["build", "--llvm"], &env);
    assert!(build_a.status.success(), "{}", combined(&build_a));
    assert!(
        String::from_utf8_lossy(&build_a.stdout).contains(&format!("FORGE_STORE_RESOLVED={}", store_a.display())),
        "{}",
        combined(&build_a)
    );

    // `-C <repo_b>` resolves repo_b's per-project store.
    let build_b = run_forge(&home, &repo_a, &["-C", repo_b.to_str().unwrap(), "build", "--llvm"], &env);
    assert!(build_b.status.success(), "{}", combined(&build_b));
    assert!(
        String::from_utf8_lossy(&build_b.stdout).contains(&format!("FORGE_STORE_RESOLVED={}", store_b.display())),
        "{}",
        combined(&build_b)
    );

    assert!(!evil_store.exists());
}

#[cfg(unix)]
#[test]
fn exdev_session_note_printed_once_by_front_and_suppressed_by_quiet() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("exdev-front");
    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();

    let fake_rustc = tmp.path().join("fake-rustc");
    let fake_cargo = tmp.path().join("fake-cargo");
    fs::write(
        &fake_rustc,
        "#!/bin/sh\nprintf 'rustc 1.102.0-nightly (deadbeef)\\ncommit-hash: deadbeef\\nhost: aarch64-apple-darwin\\nrelease: 1.102.0-nightly\\n'\n",
    )
    .unwrap();
    // Simulate two parallel wrapper processes hitting EXDEV and appending to
    // $__FORGE_SESSION while emitting nothing on stderr.
    fs::write(
        &fake_cargo,
        "#!/bin/sh\nif [ \"$1\" = \"-vV\" ]; then echo 'cargo 1.102.0-nightly (deadbeef)'; exit 0; fi\n\
         printf 'QUIET_ENV=%s\\n' \"${__FORGE_QUIET:-unset}\"\n\
         if [ -n \"$__FORGE_SESSION\" ] && [ -z \"$SIMULATE_NOOP\" ]; then\n\
           printf 'exdev\\t%s\\n' \"$__FORGE_STORE\" >> \"$__FORGE_SESSION\"\n\
           printf 'exdev\\t%s\\n' \"$__FORGE_STORE\" >> \"$__FORGE_SESSION\"\n\
         fi\n",
    )
    .unwrap();
    for script in [&fake_rustc, &fake_cargo] {
        fs::set_permissions(script, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let env = [
        ("FORGE_RUSTC", fake_rustc.to_str().unwrap()),
        ("FORGE_CARGO", fake_cargo.to_str().unwrap()),
    ];

    // Front-end prints the exdev hint exactly once on stderr.
    let build = run_forge(&home, &repo, &["build", "--llvm"], &env);
    assert!(build.status.success(), "{}", combined(&build));
    assert!(String::from_utf8_lossy(&build.stdout).contains("QUIET_ENV=unset"));
    let stderr = String::from_utf8_lossy(&build.stderr);
    assert_eq!(stderr.matches("different filesystems; reflinks disabled").count(), 1, "{stderr}");
    assert!(stderr.contains(&home.join("store").display().to_string()), "{stderr}");
    assert!(stderr.contains("forge store config set --project"), "{stderr}");

    // `-q` and `--quiet` suppress the note completely (without setting __FORGE_QUIET).
    for flag in ["-q", "--quiet"] {
        let quiet = run_forge(&home, &repo, &["build", flag, "--llvm"], &env);
        assert!(quiet.status.success(), "{}", combined(&quiet));
        assert!(String::from_utf8_lossy(&quiet.stdout).contains("QUIET_ENV=unset"));
        let stderr = String::from_utf8_lossy(&quiet.stderr);
        assert!(!stderr.contains("different filesystems"), "{flag}: {stderr}");
    }

    // No-op build (no exdev logged in session) emits no note.
    let noop_env = [
        ("FORGE_RUSTC", fake_rustc.to_str().unwrap()),
        ("FORGE_CARGO", fake_cargo.to_str().unwrap()),
        ("SIMULATE_NOOP", "1"),
    ];
    let noop = run_forge(&home, &repo, &["build", "--llvm"], &noop_env);
    assert!(noop.status.success(), "{}", combined(&noop));
    assert!(!String::from_utf8_lossy(&noop.stderr).contains("different filesystems"));
}
