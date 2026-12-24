//! Store configuration (`$FORGE_HOME/config.toml`), security boundaries, GC, verify, and diagnostics.

mod common;

use common::{FORGE, Sandbox, combined, stderr, stdout};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};

/// BLAKE3 of `hello`.
const DIGEST: &str = "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f";
/// BLAKE3 of 65,536 zero bytes.
const ZERO_64K: &str = "3bdeaf8f8e98780b318106aafdc3ca257f73df123d97b69112b26044c91a7d56";

fn run_forge(home: &Path, cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(FORGE);
    cmd.args(args)
        .current_dir(cwd)
        .env("FORGE_HOME", home)
        .env_remove("FORGE_STORE")
        .env_remove("FORGE_STORE_LINK_MODE")
        .env_remove("FORGE_STORE_VERIFY")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("CARGO_BUILD_TARGET_DIR");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn seed_unit(store_root: &Path) {
    let v2 = store_root.join("v2");
    let blob = v2.join("blobs").join(&DIGEST[..2]).join(DIGEST);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"hello").unwrap();
    let unit = v2.join("units/aa").join("a".repeat(64));
    fs::create_dir_all(&unit).unwrap();
    fs::write(
        unit.join("b".repeat(64)),
        format!("forge-manifest\t2\ncrate\tdemo\ncreated\t0\nms\t1\nout\t{DIGEST}\t5\t0\tlibdemo.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"),
    )
    .unwrap();
}

fn seed_sized_unit(store_root: &Path, n: u8, len: usize, age_secs: u64) -> PathBuf {
    let v2 = store_root.join("v2");
    let sha = format!("{n:02x}").repeat(32);
    let blob = v2.join("blobs").join(&sha[..2]).join(&sha);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, vec![n; len]).unwrap();
    let k1 = format!("{:02x}", n.wrapping_add(1)).repeat(32);
    let unit = v2.join("units").join(&k1[..2]).join(&k1);
    fs::create_dir_all(&unit).unwrap();
    let manifest = unit.join("b".repeat(64));
    fs::write(
        &manifest,
        format!("forge-manifest\t2\ncrate\tdemo{n}\ncreated\t0\nms\t1\nout\t{sha}\t{len}\t0\tlibdemo{n}.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"),
    )
    .unwrap();
    fs::File::options().write(true).open(&manifest).unwrap().set_modified(SystemTime::now() - Duration::from_secs(age_secs)).unwrap();
    manifest
}

#[test]
fn store_config_precedence_usage_and_incr_max_size() {
    let sb = Sandbox::new_canon("store-cfg");
    let home = sb.join("forge-home");
    let (repo_a, repo_a_sub, repo_a2, repo_b) = (sb.join("work/repo-a"), sb.join("work/repo-a/crates/sub"), sb.join("work/repo-a2"), sb.join("work/repo-b"));
    for d in [&repo_a_sub, &repo_a2, &repo_b] {
        fs::create_dir_all(d).unwrap();
    }
    let (global_s, proj_a_s, proj_b_s, env_s) = (sb.join("s/global"), sb.join("s/a"), sb.join("s/b"), sb.join("s/env"));

    // Unknown store subcommand lists every subcommand.
    let bogus = run_forge(&home, &repo_a, &["store", "bogus"], &[]);
    assert_eq!(bogus.status.code(), Some(2));
    for sub in ["status", "gc", "verify", "path", "config", "explain", "s3"] {
        assert!(stderr(&bogus).contains(sub), "{sub}: {}", stderr(&bogus));
    }

    // Default before config.toml exists does not create $FORGE_HOME.
    let out = run_forge(&home, &repo_a, &["store", "config"], &[]);
    assert!(out.status.success() && stdout(&out).contains("default") && !home.exists(), "{}", combined(&out));

    // Global set writes 0600 config in 0700 home.
    assert!(run_forge(&home, &repo_a, &["store", "config", "set", global_s.to_str().unwrap()], &[]).status.success());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::symlink_metadata(&home).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(fs::symlink_metadata(home.join("config.toml")).unwrap().permissions().mode() & 0o777, 0o600);
    }
    assert_eq!(stdout(&run_forge(&home, &repo_a, &["store", "path"], &[])).trim(), global_s.to_str().unwrap());

    // Project overrides match nested subdirs, not siblings (`repo-a2`), and FORGE_STORE wins.
    assert!(run_forge(&home, &repo_a, &["store", "config", "set", "--project", proj_a_s.to_str().unwrap()], &[]).status.success());
    assert!(run_forge(&home, sb.path(), &["store", "config", "set", "--project", repo_b.to_str().unwrap(), proj_b_s.to_str().unwrap()], &[]).status.success());
    assert_eq!(stdout(&run_forge(&home, &repo_a_sub, &["store", "path"], &[])).trim(), proj_a_s.to_str().unwrap());
    assert_eq!(stdout(&run_forge(&home, &repo_a2, &["store", "path"], &[])).trim(), global_s.to_str().unwrap());
    assert_eq!(stdout(&run_forge(&home, &repo_b, &["store", "path"], &[])).trim(), proj_b_s.to_str().unwrap());
    assert_eq!(stdout(&run_forge(&home, &repo_a_sub, &["store", "path"], &[("FORGE_STORE", env_s.to_str().unwrap())])).trim(), env_s.to_str().unwrap());

    // status, verify, doctor, and gc all act on the resolved project store without touching default.
    seed_unit(&proj_a_s);
    seed_unit(&home.join("store"));
    assert!(stdout(&run_forge(&home, &repo_a_sub, &["store", "status"], &[])).contains("compiled units   1 "));
    assert!(stdout(&run_forge(&home, &repo_a_sub, &["store", "verify"], &[])).contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"));
    assert!(stdout(&run_forge(&home, &repo_a_sub, &["doctor"], &[])).contains(&format!("{}: 1 units", proj_a_s.display())));
    assert!(stdout(&run_forge(&home, &repo_a_sub, &["store", "gc", "--all"], &[])).contains("removed 1 units"));
    assert!(home.join("store/v2/blobs").join(&DIGEST[..2]).join(DIGEST).exists());

    // Unset project -> global -> default; extra args rejected with exit 2.
    assert!(run_forge(&home, &repo_a, &["store", "config", "unset", "--project"], &[]).status.success());
    assert_eq!(stdout(&run_forge(&home, &repo_a, &["store", "path"], &[])).trim(), global_s.to_str().unwrap());
    assert!(run_forge(&home, &repo_a, &["store", "config", "unset"], &[]).status.success());
    assert_eq!(stdout(&run_forge(&home, &repo_a, &["store", "path"], &[])).trim(), home.join("store").to_str().unwrap());
    for bad in [&["store", "config", "set"][..], &["store", "config", "bogus"], &["store", "status", "--bogus"], &["store", "path", "--bogus"]] {
        assert_eq!(run_forge(&home, &repo_a, bad, &[]).status.code(), Some(2), "{bad:?}");
    }

    // `incr-max-size` get/set/env/disable/unset and bare-key rejection.
    assert!(stdout(&run_forge(&home, &repo_a, &["store", "config", "get", "incr-max-size"], &[])).contains("default"));
    assert!(run_forge(&home, &repo_a, &["store", "config", "set", "incr-max-size", "256M"], &[]).status.success());
    assert!(stdout(&run_forge(&home, &repo_a, &["store", "status"], &[])).contains("incremental      0 B / 256.0 MB (0 sessions)"));
    assert!(stdout(&run_forge(&home, &repo_a, &["store", "config", "get", "incr-max-size"], &[("FORGE_STORE_INCR_MAX_SIZE", "128M")])).contains("env FORGE_STORE_INCR_MAX_SIZE"));
    assert!(run_forge(&home, &repo_a, &["store", "config", "set", "incr-max-size", "0"], &[]).status.success());
    assert!(stdout(&run_forge(&home, &repo_a, &["store", "status"], &[])).contains("disabled"));
    assert!(run_forge(&home, &repo_a, &["store", "config", "unset", "incr-max-size"], &[]).status.success());
    for bare in ["incr-max-size", "incr_max_size", "--incr-max-size"] {
        assert_eq!(run_forge(&home, &repo_a, &["store", "config", "set", bare], &[]).status.code(), Some(2));
    }
    assert_eq!(stdout(&run_forge(&home, &repo_a, &["store", "path"], &[])).trim(), home.join("store").to_str().unwrap());
}

#[test]
fn security_ignores_repo_dot_forge_and_refuses_untrusted_config() {
    let sb = Sandbox::new_canon("sec");
    let home = sb.join("forge-home");
    let repo = sb.join("parent/repo");
    let evil = sb.join("evil-store");
    let payload = format!("[store]\npath = \"{}\"\n", evil.display());
    sb.write("parent/.forge/config.toml", &payload);
    sb.write("parent/repo/.forge/config.toml", &payload);

    for args in [&["store", "path"][..], &["store", "config"], &["store", "status"], &["doctor"]] {
        let text = combined(&run_forge(&home, &repo, args, &[]));
        assert!(!text.contains(&evil.display().to_string()) && text.contains(&home.join("store").display().to_string()), "{args:?}: {text}");
    }
    assert!(!evil.exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};
        fs::create_dir_all(&home).unwrap();
        fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
        let cfg = home.join("config.toml");
        let primary: u32 = stdout(&Command::new("id").arg("-g").output().unwrap()).trim().parse().unwrap();
        let check_refused = |h: &Path, needle: &str| {
            let out = run_forge(h, &repo, &["store", "path"], &[]);
            assert!(out.status.success() && stderr(&out).contains(needle), "expected {needle}: {}", combined(&out));
            assert_eq!(run_forge(h, &repo, &["store", "config", "set", sb.join("ok").to_str().unwrap()], &[]).status.code(), Some(1));
        };

        // World-writable config.
        fs::write(&cfg, &payload).unwrap();
        std::os::unix::fs::chown(&cfg, None, Some(primary)).unwrap();
        fs::set_permissions(&cfg, fs::Permissions::from_mode(0o666)).unwrap();
        check_refused(&home, "group- or world-writable");

        // Hardlinked config (nlink > 1) even at 0600.
        fs::set_permissions(&cfg, fs::Permissions::from_mode(0o600)).unwrap();
        let hl = sb.join("hardlink.toml");
        fs::hard_link(&cfg, &hl).unwrap();
        check_refused(&home, "hard links");
        fs::remove_file(&hl).unwrap();

        // World-writable FORGE_HOME.
        fs::set_permissions(&home, fs::Permissions::from_mode(0o777)).unwrap();
        check_refused(&home, "group- or world-writable");
        fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();

        // Relative FORGE_HOME=.forge.
        fs::set_permissions(repo.join(".forge"), fs::Permissions::from_mode(0o700)).unwrap();
        fs::set_permissions(repo.join(".forge/config.toml"), fs::Permissions::from_mode(0o600)).unwrap();
        check_refused(Path::new(".forge"), "must be an absolute path");

        // Symlinked config.toml.
        let target = sb.write("target.toml", &payload);
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        fs::remove_file(&cfg).unwrap();
        symlink(&target, &cfg).unwrap();
        let out = run_forge(&home, &repo, &["store", "path"], &[]);
        assert!(out.status.success() && stderr(&out).contains("symbolic link"), "{}", combined(&out));
    }
}

#[test]
fn verify_quarantines_tampered_blobs_cold_zst_unreadable_shards_and_corrupt_packs() {
    let sb = Sandbox::new("verify");
    let home = sb.join("home");
    let store = home.join("store");
    let v2 = store.join("v2");
    seed_unit(&store);
    let blob = v2.join("blobs").join(&DIGEST[..2]).join(DIGEST);

    // 1. Clean verify, then tampered blob dry-run & live quarantine.
    assert!(stdout(&run_forge(&home, sb.path(), &["store", "verify"], &[])).contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"));
    fs::write(&blob, b"HELLO").unwrap();
    let dry = run_forge(&home, sb.path(), &["store", "verify", "--dry-run"], &[]);
    assert!(dry.status.code() == Some(1) && combined(&dry).contains("does not match its BLAKE3 digest (found)") && blob.exists());
    let fix = run_forge(&home, sb.path(), &["store", "verify"], &[]);
    assert!(fix.status.code() == Some(1) && combined(&fix).contains("2 quarantined") && !blob.exists());
    assert_eq!(fs::read_dir(v2.join("quarantine")).unwrap().count(), 2);
    assert!(run_forge(&home, sb.path(), &["store", "verify"], &[]).status.success());
    assert!(run_forge(&home, sb.path(), &["store", "gc", "--all"], &[]).status.success() && !v2.join("quarantine").exists());

    // 2. Cold blob compression + verify + corrupt `.zst` quarantine.
    let cold_blob = sb.write(v2.join("blobs").join(&ZERO_64K[..2]).join(ZERO_64K), vec![0u8; 65536]);
    sb.write(v2.join("blobs").join(&DIGEST[..2]).join(DIGEST), b"hello");
    let manifest_path = sb.write(
        v2.join("units/11").join("1".repeat(64)).join("2".repeat(64)),
        format!("forge-manifest\t2\ncrate\tx\ncreated\t0\nms\t1\nout\t{ZERO_64K}\t65536\t0\tlibx.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"),
    );
    let cold = SystemTime::now() - Duration::from_secs(48 * 3600);
    for p in [&cold_blob, &manifest_path] {
        fs::File::options().write(true).open(p).unwrap().set_modified(cold).unwrap();
    }
    let gc = run_forge(&home, sb.path(), &["store", "gc"], &[]);
    assert!(gc.status.success() && combined(&gc).contains("compressed 1 cold files"), "{}", combined(&gc));
    let zst = v2.join("blobs").join(&ZERO_64K[..2]).join(format!("{ZERO_64K}.zst"));
    assert!(!cold_blob.exists() && zst.is_file());
    assert!(stdout(&run_forge(&home, sb.path(), &["store", "status"], &[])).contains("1 compressed"));
    assert!(run_forge(&home, sb.path(), &["store", "verify"], &[]).status.success());
    let mut bad_zst = fs::read(&zst).unwrap();
    bad_zst[0] ^= 0xff;
    fs::write(&zst, &bad_zst).unwrap();
    let bad = run_forge(&home, sb.path(), &["store", "verify"], &[]);
    assert!(bad.status.code() == Some(1) && !zst.exists() && combined(&bad).contains("2 quarantined"));

    // 3. Corrupt V2 incremental pack quarantines ONLY pack + incr record, keeping compiled unit intact.
    seed_unit(&store);
    let (k1, k2, psha) = ("a".repeat(64), "b".repeat(64), "7".repeat(64));
    let pack = sb.write(v2.join("incr-packs/77").join(format!("{psha}.zst")), b"corrupt-zstd");
    let incr = sb.write(v2.join("incr/aa").join(&k1).join(&k2), format!("forge-incr\t2\ncrate-dir\tx-1abc\nsession-dir\ts-1000-2000-abcdef\npack\t{psha}\t12\t128\t2\nend\n"));
    let unit = v2.join("units/aa").join(&k1).join(&k2);
    let fix = run_forge(&home, sb.path(), &["store", "verify"], &[]);
    assert!(fix.status.code() == Some(1) && combined(&fix).contains("1 units verified, 0 damaged") && combined(&fix).contains("2 quarantined"), "{}", combined(&fix));
    assert!(!pack.exists() && !incr.exists() && unit.is_file());
    assert!(run_forge(&home, sb.path(), &["store", "verify"], &[]).status.success());

    // 4. Unreadable shard fails audit without moving anything.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let shard = v2.join("blobs").join(&DIGEST[..2]);
        fs::set_permissions(&shard, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read_dir(&shard).is_err() {
            let out = run_forge(&home, sb.path(), &["store", "verify"], &[]);
            assert!(out.status.code() == Some(1) && combined(&out).contains("1 left in place"), "{}", combined(&out));
        }
        fs::set_permissions(&shard, fs::Permissions::from_mode(0o755)).unwrap();
    }
}

#[test]
fn gc_options_max_size_older_than_and_lock_timeout() {
    let sb = Sandbox::new("gc-opts");
    let home = sb.join("home");
    let store = home.join("store");
    let gc = |args: &[&str]| run_forge(&home, sb.path(), &[&["store", "gc"], args].concat(), &[]);

    // Bad flags exit 2 without touching store.
    for bad in [&["--lock-timeout=-1"][..], &["--auto", "--lock-timeout=0"], &["--older-than=bogus"], &["--max-size=lots"]] {
        assert_eq!(gc(bad).status.code(), Some(2), "{bad:?}");
    }
    assert!(!store.join("v2").exists());

    // `--older-than=AGE` works in `=` spelling.
    let two_days = seed_sized_unit(&store, 0x11, 100, 2 * 86400);
    let two_hours = seed_sized_unit(&store, 0x22, 100, 2 * 3600);
    assert!(gc(&["--older-than=1d"]).status.success() && !two_days.exists() && two_hours.exists());
    assert!(gc(&["--older-than=1h"]).status.success() && !two_hours.exists());

    // Configured `store.max_size` applies unless overridden by `--max-size`.
    assert!(run_forge(&home, sb.path(), &["store", "config", "set", "--max-size=20K"], &[]).status.success());
    let older = seed_sized_unit(&store, 0x22, 16_000, 4 * 3600);
    let old = seed_sized_unit(&store, 0x11, 16_000, 3 * 3600);
    let newest = seed_sized_unit(&store, 0x33, 16_000, 60);
    assert!(gc(&["--max-size=100K"]).status.success() && older.exists() && old.exists() && newest.exists());
    assert!(gc(&[]).status.success() && !older.exists() && !old.exists() && newest.exists());
    assert!(gc(&["--max-size", "10K"]).status.success() && !newest.exists());

    // `--lock-timeout 0` fails busy when gc.lock is held, while default waits until unlocked.
    let unit = seed_sized_unit(&store, 0x44, 4096, 60);
    let lock = fs::File::options().read(true).write(true).create(true).truncate(false).open(store.join("v2/gc.lock")).unwrap();
    lock.lock_shared().unwrap();
    let busy = gc(&["--max-size", "1K", "--older-than", "30", "--lock-timeout", "0"]);
    assert!(busy.status.code() == Some(1) && stderr(&busy).contains("busy") && unit.exists(), "{}", combined(&busy));
    drop(lock);
    assert!(gc(&["--max-size", "1K", "--older-than", "30"]).status.success() && !unit.exists());
}

#[cfg(unix)]
#[test]
fn diagnostics_exdev_xdev_warning_and_background_auto_gc() {
    use std::os::unix::fs::MetadataExt;
    let sb = Sandbox::new_canon("diag-bg");
    let home = sb.join("home");
    let repo = sb.join("repo");
    fs::create_dir_all(&repo).unwrap();

    // 1. Cross-filesystem warning in status/doctor, suppressed by FORGE_STORE_LINK_MODE=copy.
    if fs::metadata(sb.path()).ok().zip(fs::metadata("/dev").ok()).is_some_and(|(a, b)| a.dev() != b.dev()) {
        let target = "/dev/forge-nonexistent-target";
        assert!(stdout(&run_forge(&home, &repo, &["store", "status"], &[("CARGO_TARGET_DIR", target)])).contains("different filesystems"));
        assert!(stdout(&run_forge(&home, &repo, &["doctor"], &[("CARGO_TARGET_DIR", target)])).contains("warn  store"));
        assert!(!stdout(&run_forge(&home, &repo, &["store", "status"], &[("CARGO_TARGET_DIR", target), ("FORGE_STORE_LINK_MODE", "copy")])).contains("different filesystems"));
    }

    // 2. Build passes project store (including via `-C`), prints EXDEV note once, and suppresses with `-q`.
    let fake_rustc = sb.join("fake-rustc");
    let fake_cargo = sb.join("fake-cargo");
    common::fake_script(&fake_rustc, "printf 'rustc 1.102.0-nightly (deadbeef)\\ncommit-hash: deadbeef\\nhost: aarch64-apple-darwin\\nrelease: 1.102.0-nightly\\n'");
    common::fake_script(&fake_cargo, "if [ \"$1\" = \"-vV\" ]; then echo 'cargo 1.102.0-nightly (deadbeef)'; exit 0; fi\nprintf 'STORE=%s\\n' \"$__FORGE_STORE\"\n[ -n \"$__FORGE_SESSION\" ] && [ -n \"$LOG_EXDEV\" ] && printf 'exdev\\t%s\\nexdev\\t%s\\n' \"$__FORGE_STORE\" \"$__FORGE_STORE\" >> \"$__FORGE_SESSION\"\n[ -n \"$__FORGE_SESSION\" ] && printf 'miss\\tdemo\\t16000\\t5\\tstored\\n' >> \"$__FORGE_SESSION\"\nexit 0");
    let env = [("FORGE_RUSTC", fake_rustc.to_str().unwrap()), ("FORGE_CARGO", fake_cargo.to_str().unwrap())];

    let repo_b = sb.join("repo-b");
    let store_b = sb.join("store-b");
    fs::create_dir_all(&repo_b).unwrap();
    assert!(run_forge(&home, sb.path(), &["store", "config", "set", "--project", repo_b.to_str().unwrap(), store_b.to_str().unwrap()], &[]).status.success());
    let b = run_forge(&home, &repo, &["-C", repo_b.to_str().unwrap(), "build", "--llvm"], &env);
    assert!(b.status.success() && stdout(&b).contains(&format!("STORE={}", store_b.display())), "{}", combined(&b));

    let exdev = run_forge(&home, &repo, &["build", "--llvm"], &[env[0], env[1], ("LOG_EXDEV", "1")]);
    assert_eq!(stderr(&exdev).matches("different filesystems; reflinks disabled").count(), 1, "{}", stderr(&exdev));
    let quiet = run_forge(&home, &repo, &["build", "-q", "--llvm"], &[env[0], env[1], ("LOG_EXDEV", "1")]);
    assert!(!stderr(&quiet).contains("different filesystems"));

    // 3. Background auto-GC trims store to 90% of configured `store.max_size` after a build,
    //    respects lock contention & cooldown, and also collects `native-cache` independently.
    let store = home.join("store");
    assert!(run_forge(&home, &repo, &["store", "config", "set", "--max-size=20K"], &[]).status.success());
    let old = seed_sized_unit(&store, 0x11, 16_000, 3 * 3600);
    let older = seed_sized_unit(&store, 0x22, 16_000, 4 * 3600);
    let newest = seed_sized_unit(&store, 0x33, 16_000, 60);
    let build = run_forge(&home, &repo, &["build", "--llvm"], &env);
    assert!(build.status.success(), "{}", combined(&build));
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while (old.exists() || older.exists()) && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    let lock = fs::File::options().read(true).write(true).open(store.join("v2/gc.lock")).unwrap();
    lock.lock().unwrap();
    lock.unlock().unwrap();
    assert!(!old.exists() && !older.exists() && newest.exists());

    // Native object cache collects independently when only it is due.
    let cache = home.join("native-cache");
    let c_old = seed_sized_unit(&cache, 0x11, 16_000, 3 * 3600);
    let c_new = seed_sized_unit(&cache, 0x33, 16_000, 60);
    assert!(run_forge(&home, &repo, &["build", "--llvm"], &env).status.success());
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while c_old.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(!c_old.exists() && c_new.exists());
}
