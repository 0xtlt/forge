//! Multi-worktree hardlink deduplication tests (Phase 1: ingest hard-link-back,
//! `.forge-lto` sidecar eligibility, and late-checkout shared `.rlib` restore).
#![cfg(unix)]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

struct Sandbox {
    dir: PathBuf,
    forge_home: PathBuf,
    store_root: PathBuf,
    cargo: PathBuf,
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn write_file(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// Generates a non-trivial library source (~256 KiB of distinct code/data) so
/// `.rlib` files occupy enough filesystem blocks for `du -skc` deduplication
/// measurements to be unambiguous.
fn corelib_source() -> String {
    let mut s = String::from("pub static TABLE: [u64; 32768] = [\n");
    for i in 0..32768u64 {
        let v = i.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
        s.push_str(&format!("    0x{v:016x},\n"));
    }
    s.push_str("];\n\n#[inline(never)]\npub fn checksum(seed: u64) -> u64 {\n");
    s.push_str("    let mut acc = seed;\n");
    s.push_str("    for (i, &v) in TABLE.iter().enumerate() {\n");
    s.push_str("        acc = acc.wrapping_add(v.rotate_left((i & 63) as u32));\n");
    s.push_str("    }\n    acc\n}\n");
    s
}

fn supports_reflink(dir: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        let _ = dir;
        true
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let src = dir.join(".reflink-probe-src");
        let dst = dir.join(".reflink-probe-dst");
        let _ = fs::write(&src, b"probe");
        let ok = fs::File::open(&src)
            .and_then(|from| {
                let to = fs::File::create(&dst)?;
                let rc = unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE, from.as_raw_fd()) };
                Ok(rc == 0)
            })
            .unwrap_or(false);
        let _ = fs::remove_file(&src);
        let _ = fs::remove_file(&dst);
        ok
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = dir;
        false
    }
}

fn running_as_root() -> bool {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() == 0 }
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-ext4-dedup-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        let forge_home = dir.join("forge-home");
        fs::create_dir_all(&forge_home).unwrap();
        fs::set_permissions(&forge_home, fs::Permissions::from_mode(0o700)).unwrap();
        let store_root = forge_home.join("store");
        let cargo = std::env::var_os("CARGO")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO")));
        Self { dir, forge_home, store_root, cargo }
    }

    fn create_checkout(&self, name: &str, mtime: Option<SystemTime>) -> PathBuf {
        let root = self.dir.join(name);
        let files = [
            (
                "Cargo.toml",
                "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n".to_string(),
            ),
            (
                "crates/corelib/Cargo.toml",
                "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n".to_string(),
            ),
            ("crates/corelib/src/lib.rs", corelib_source()),
            (
                "crates/midlib/Cargo.toml",
                "[package]\nname = \"midlib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncorelib = { path = \"../corelib\" }\n".to_string(),
            ),
            (
                "crates/midlib/src/lib.rs",
                "#[inline(never)]\npub fn run(seed: u64) -> u64 { corelib::checksum(seed) ^ 0x55aa }\n".to_string(),
            ),
            (
                "crates/app/Cargo.toml",
                "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmidlib = { path = \"../midlib\" }\n".to_string(),
            ),
            (
                "crates/app/src/main.rs",
                "fn main() { println!(\"{}\", midlib::run(42)); }\n".to_string(),
            ),
        ];
        for (rel, body) in files {
            let path = root.join(rel);
            write_file(&path, &body);
            if let Some(ts) = mtime {
                fs::File::options().write(true).open(&path).unwrap().set_modified(ts).unwrap();
            }
        }
        root
    }

    fn clean_env(cmd: &mut Command) {
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI");
    }

    fn forge(&self, cwd: &Path, args: &[&str], force_hardlink: bool) -> Output {
        let mut cmd = Command::new(FORGE);
        Self::clean_env(&mut cmd);
        let backend = std::env::var_os("FORGE_BACKEND");
        cmd.args(args).current_dir(cwd);
        if args.first().copied() == Some("build") {
            match backend {
                Some(plugin) => {
                    cmd.env("FORGE_BACKEND", plugin);
                }
                None => {
                    cmd.arg("--llvm");
                }
            }
        }
        cmd.env("FORGE_CARGO", &self.cargo)
            .env("FORGE_HOME", &self.forge_home)
            .env("FORGE_STORE", &self.store_root)
            .env("FORGE_VERBOSE", "1")
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true");
        if force_hardlink {
            cmd.env("FORGE_STORE_LINK_MODE", "hardlink");
        }
        cmd.output().unwrap()
    }

    fn plain_cargo(&self, cwd: &Path, args: &[&str]) -> Output {
        let mut cmd = Command::new(&self.cargo);
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .current_dir(cwd)
            .env("CARGO_NET_OFFLINE", "true")
            .output()
            .unwrap()
    }
}

fn collect_ext_files_rec(root: &Path, dir: &Path, ext: &str, out: &mut BTreeMap<PathBuf, PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(md) = fs::symlink_metadata(&path) else {
            continue;
        };
        if md.is_dir() {
            if matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("incremental" | ".forge-ids" | ".fingerprint")
            ) {
                continue;
            }
            collect_ext_files_rec(root, &path, ext, out);
        } else if md.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some(ext)
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.insert(rel.to_path_buf(), path);
        }
    }
}

fn collect_ext_files(root: &Path, ext: &str) -> BTreeMap<PathBuf, PathBuf> {
    let mut out = BTreeMap::new();
    collect_ext_files_rec(root, root, ext, &mut out);
    out
}

fn store_blob_inodes(store_root: &Path) -> BTreeMap<(u64, u64), PathBuf> {
    let mut out = BTreeMap::new();
    let blobs = store_root.join("v2/blobs");
    let Ok(shards) = fs::read_dir(blobs) else {
        return out;
    };
    for shard in shards.flatten() {
        let Ok(entries) = fs::read_dir(shard.path()) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(md) = fs::symlink_metadata(&p)
                && md.is_file()
            {
                out.insert((md.dev(), md.ino()), p);
            }
        }
    }
    out
}

fn du_sk(path: &Path) -> u64 {
    let out = Command::new("du").args(["-sk"]).arg(path).output().unwrap();
    assert!(out.status.success(), "du -sk failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .parse::<u64>()
        .unwrap()
}

fn du_skc_total(paths: &[&Path]) -> u64 {
    let mut cmd = Command::new("du");
    cmd.args(["-skc"]);
    for p in paths {
        cmd.arg(p);
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "du -skc failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse::<u64>()
        .unwrap()
}

#[test]
fn multi_worktree_hardlink_dedup_freshness_and_store_integrity() {
    if running_as_root() {
        // Hardlink auto-dedup is intentionally disabled for root (`euid == 0`).
        return;
    }
    let sb = Sandbox::new("multi-wt");
    // On Linux non-reflink filesystems (e.g. ext4/tmpfs), leave
    // FORGE_STORE_LINK_MODE unset so we test the real default `auto` path.
    // On CoW filesystems (APFS/Btrfs/XFS with reflinks), force `hardlink` so
    // this test still exercises the full hardlink ingest+restore flow.
    let force_hardlink = supports_reflink(&sb.dir);

    let past = SystemTime::now() - Duration::from_secs(120);
    let wt1 = sb.create_checkout("wt1", Some(past));
    let wt2 = sb.create_checkout("wt2", Some(past));

    // 1. Build wt1 -> populates store via hard-link-back on `.rlib` (and
    //    `.forge-lto` when running with the Forge plugin).
    let out1 = sb.forge(&wt1, &["build"], force_hardlink);
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "wt1 build failed:\n{err1}");

    let wt1_profile = wt1.join("target/debug");
    let wt1_rlibs = collect_ext_files(&wt1_profile, "rlib");
    assert!(wt1_rlibs.len() >= 2, "expected corelib + midlib rlibs, got {wt1_rlibs:?}");
    let store_inodes = store_blob_inodes(&sb.store_root);

    let mut wt1_rlib_info = BTreeMap::new();
    for (rel, path) in &wt1_rlibs {
        let md = fs::symlink_metadata(path).unwrap();
        assert!(
            store_inodes.contains_key(&(md.dev(), md.ino())),
            "wt1 {} must share inode with store blob (nlink={}, mode={:o})",
            rel.display(),
            md.nlink(),
            md.permissions().mode() & 0o777
        );
        assert_eq!(md.nlink(), 2, "wt1 {} should have nlink=2 (wt1 + store)", rel.display());
        assert_eq!(md.permissions().mode() & 0o777, 0o444, "wt1 {} should be 0444", rel.display());
        wt1_rlib_info.insert(rel.clone(), (md.dev(), md.ino(), md.modified().unwrap()));
    }
    // `.rmeta` and final binary must never be hardlinked.
    for (rel, path) in collect_ext_files(&wt1_profile, "rmeta") {
        let md = fs::symlink_metadata(&path).unwrap();
        assert_eq!(md.nlink(), 1, "wt1 {} must not be hardlinked", rel.display());
        assert_eq!(md.permissions().mode() & 0o777, 0o644, "wt1 {} must be 0644", rel.display());
    }
    let wt1_bin = wt1_profile.join("app");
    let wt1_bin_md = fs::symlink_metadata(&wt1_bin).unwrap();
    // Cargo itself hardlinks `target/<profile>/<bin>` to its internal artifact
    // on Linux ext4 (`nlink == 2`), so check it never shares a store blob inode.
    assert!(
        !store_inodes.contains_key(&(wt1_bin_md.dev(), wt1_bin_md.ino())),
        "executable binary must not share a store blob inode"
    );
    assert_eq!(wt1_bin_md.permissions().mode() & 0o777, 0o755);

    // If Forge plugin ran and emitted `.forge-lto` sidecars, verify they are
    // also hardlinked into the store with mode 0444.
    let wt1_ltos = collect_ext_files(&wt1_profile, "forge-lto");
    for (rel, path) in &wt1_ltos {
        let md = fs::symlink_metadata(path).unwrap();
        assert!(store_inodes.contains_key(&(md.dev(), md.ino())), "wt1 {} must share store inode", rel.display());
        assert_eq!(md.nlink(), 2);
        assert_eq!(md.permissions().mode() & 0o777, 0o444);
    }

    // 2. Build wt2 -> restores libraries from store via hardlink without
    //    mutating wt1's `.rlib` mtime.
    let out2 = sb.forge(&wt2, &["build"], force_hardlink);
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "wt2 build failed:\n{err2}");
    assert!(err2.contains("forge:   hit corelib"), "expected corelib store hit in wt2:\n{err2}");
    assert!(err2.contains("forge:   hit midlib"), "expected midlib store hit in wt2:\n{err2}");

    let wt2_profile = wt2.join("target/debug");
    for (rel, &(dev, ino, orig_mtime)) in &wt1_rlib_info {
        let p2 = wt2_profile.join(rel);
        let md2 = fs::symlink_metadata(&p2).unwrap();
        assert_eq!((md2.dev(), md2.ino()), (dev, ino), "wt2 {} must share inode with wt1/store", rel.display());
        assert_eq!(md2.nlink(), 3, "wt2 {} should have nlink=3", rel.display());
        assert_eq!(md2.permissions().mode() & 0o777, 0o444);
        assert_eq!(md2.modified().unwrap(), orig_mtime, "wt2 restore must not mutate shared mtime");
    }
    for (rel, path1) in &wt1_ltos {
        let md1 = fs::symlink_metadata(path1).unwrap();
        let md2 = fs::symlink_metadata(wt2_profile.join(rel)).unwrap();
        assert_eq!((md2.dev(), md2.ino()), (md1.dev(), md1.ino()));
        assert_eq!(md2.nlink(), 3);
    }

    // 3. Late checkout `wt3` created strictly after `wt1` built its `.rlib`s
    //    (so `wt3`'s source mtimes are strictly newer than the shared `.rlib`
    //    blob mtimes, without being in the future): must STILL hardlink the
    //    shared `.rlib`s (and `.forge-lto` sidecars) without bumping `mtime`.
    std::thread::sleep(Duration::from_millis(1100));
    let wt3 = sb.create_checkout("wt3", None);
    let wt3_src_mtime = fs::metadata(wt3.join("crates/corelib/src/lib.rs")).unwrap().modified().unwrap();
    for (rel, &(_, _, orig_mtime)) in &wt1_rlib_info {
        assert!(
            wt3_src_mtime > orig_mtime,
            "expected wt3 source mtime ({wt3_src_mtime:?}) > wt1 {} mtime ({orig_mtime:?})",
            rel.display()
        );
    }
    let out3 = sb.forge(&wt3, &["build"], force_hardlink);
    let err3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "wt3 build failed:\n{err3}");
    assert!(err3.contains("forge:   hit corelib"), "expected corelib store hit in wt3:\n{err3}");
    assert!(err3.contains("forge:   hit midlib"), "expected midlib store hit in wt3:\n{err3}");

    let wt3_profile = wt3.join("target/debug");
    for (rel, &(dev, ino, orig_mtime)) in &wt1_rlib_info {
        let p3 = wt3_profile.join(rel);
        let md3 = fs::symlink_metadata(&p3).unwrap();
        assert_eq!((md3.dev(), md3.ino()), (dev, ino), "late wt3 {} must share inode with wt1/wt2/store", rel.display());
        assert_eq!(md3.nlink(), 4, "late wt3 {} should have nlink=4 (store + wt1 + wt2 + wt3)", rel.display());
        assert_eq!(md3.permissions().mode() & 0o777, 0o444);
        assert_eq!(md3.modified().unwrap(), orig_mtime, "late wt3 restore must not mutate shared mtime");
    }
    for (rel, path1) in &wt1_ltos {
        let md1 = fs::symlink_metadata(path1).unwrap();
        let md3 = fs::symlink_metadata(wt3_profile.join(rel)).unwrap();
        assert_eq!((md3.dev(), md3.ino()), (md1.dev(), md1.ino()));
        assert_eq!(md3.nlink(), 4);
    }

    // 4. Verify real hardlink disk deduplication via `du -skc` vs sum of `du -sk`.
    let targets = [
        wt1.join("target"),
        wt2.join("target"),
        wt3.join("target"),
        sb.store_root.clone(),
    ];
    let refs: Vec<&Path> = targets.iter().map(PathBuf::as_path).collect();
    let sum_kb: u64 = refs.iter().map(|p| du_sk(p)).sum();
    let dedup_kb = du_skc_total(&refs);
    assert!(
        dedup_kb < sum_kb,
        "expected hardlink dedup ({dedup_kb} KiB) < sum ({sum_kb} KiB)"
    );

    // 5. Warm rebuilds in wt1, wt2, and late wt3 must report all units Fresh
    //    (zero spurious rebuild loop).
    for (label, wt) in [("wt1", &wt1), ("wt2", &wt2), ("wt3", &wt3)] {
        let warm = sb.forge(wt, &["build", "-v"], force_hardlink);
        let err = String::from_utf8_lossy(&warm.stderr);
        assert!(warm.status.success(), "{label} warm forge build failed:\n{err}");
        assert!(!err.contains("Compiling "), "{label} warm forge build recompiled unexpectedly:\n{err}");
        assert!(err.contains("Fresh corelib"), "{label} missing Fresh corelib:\n{err}");
        assert!(err.contains("Fresh midlib"), "{label} missing Fresh midlib:\n{err}");
        assert!(err.contains("Fresh app"), "{label} missing Fresh app:\n{err}");
    }

    // 6. Plain `cargo build` over hard-linked 0444 `.rlib`s in wt2 succeeds
    //    cleanly, stays Fresh on a second `cargo build -v`, and leaves the
    //    store 100% clean under `forge store verify`.
    let plain1 = sb.plain_cargo(&wt2, &["build"]);
    let plain1_err = String::from_utf8_lossy(&plain1.stderr);
    assert!(plain1.status.success(), "plain cargo build over hardlinked rlibs failed:\n{plain1_err}");

    let plain2 = sb.plain_cargo(&wt2, &["build", "-v"]);
    let plain2_err = String::from_utf8_lossy(&plain2.stderr);
    assert!(plain2.status.success(), "second plain cargo build failed:\n{plain2_err}");
    assert!(!plain2_err.contains("Compiling "), "second plain cargo build recompiled:\n{plain2_err}");
    assert!(plain2_err.contains("Fresh corelib"), "{plain2_err}");
    assert!(plain2_err.contains("Fresh midlib"), "{plain2_err}");
    assert!(plain2_err.contains("Fresh app"), "{plain2_err}");

    let verify = sb.forge(&wt1, &["store", "verify"], force_hardlink);
    let verify_out = format!(
        "{}{}",
        String::from_utf8_lossy(&verify.stdout),
        String::from_utf8_lossy(&verify.stderr)
    );
    assert!(verify.status.success(), "forge store verify failed:\n{verify_out}");
    assert!(verify_out.contains("0 damaged"), "unexpected store verify output:\n{verify_out}");

    // wt1 and wt3 remain Fresh and runnable after plain cargo rebuilt wt2.
    let expected_app_out = Command::new(&wt1_bin).output().unwrap();
    assert!(expected_app_out.status.success());
    let wt3_app_out = Command::new(wt3.join("target/debug/app")).output().unwrap();
    assert!(wt3_app_out.status.success());
    assert_eq!(expected_app_out.stdout, wt3_app_out.stdout);
    let warm3 = sb.forge(&wt3, &["build", "-v"], force_hardlink);
    let warm3_err = String::from_utf8_lossy(&warm3.stderr);
    assert!(warm3.status.success() && !warm3_err.contains("Compiling "), "{warm3_err}");
}
