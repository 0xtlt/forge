//! Multi-worktree hardlink deduplication tests (ingest hard-link-back,
//! `.rlib` / `.forge-lto` `0444` sharing, build-script executable and
//! proc-macro `.so`/`.dylib` `0555` sharing, and late-checkout freshness).
#![cfg(unix)]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::process::CommandExt;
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
        // The assertions for writable Cargo outputs assume a 0022 umask.
        // SAFETY: umask is async-signal-safe and only changes the child.
        unsafe {
            cmd.pre_exec(|| {
                libc::umask(0o022);
                Ok(())
            });
        }
    }

    fn forge(&self, cwd: &Path, args: &[&str], force_hardlink: bool) -> Output {
        let extra: &[(&str, &str)] = if force_hardlink {
            &[("FORGE_STORE_LINK_MODE", "hardlink")]
        } else {
            &[]
        };
        self.forge_with_env(cwd, args, extra)
    }

    fn forge_with_env(&self, cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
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
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }

    fn plain_cargo(&self, cwd: &Path, args: &[&str]) -> Output {
        self.plain_cargo_with_env(cwd, args, &[])
    }

    fn plain_cargo_with_env(&self, cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(&self.cargo);
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .current_dir(cwd)
            .env("CARGO_NET_OFFLINE", "true");
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }

    fn host_triple(&self) -> String {
        let rustc = std::env::var_os("RUSTC")
            .map(PathBuf::from)
            .or_else(|| {
                let sibling = self.cargo.with_file_name("rustc");
                sibling.exists().then_some(sibling)
            })
            .unwrap_or_else(|| PathBuf::from("rustc"));
        let out = Command::new(rustc).arg("-vV").output().unwrap();
        assert!(out.status.success(), "rustc -vV failed: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .find_map(|l| l.strip_prefix("host: "))
            .expect("rustc -vV missing host line")
            .trim()
            .to_string()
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
                Some("incremental" | ".forge-ids" | ".fingerprint" | "fingerprint")
            ) || path.extension().and_then(|e| e.to_str()) == Some("dSYM")
            {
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
    // `.rmeta` and final binary must never be hardlinked into the store.
    // (With incremental warming active, rustc itself may hardlink `.rmeta` into
    // `target/<profile>/incremental/`, giving `nlink == 2` within the checkout.)
    for (rel, path) in collect_ext_files(&wt1_profile, "rmeta") {
        let md = fs::symlink_metadata(&path).unwrap();
        assert!(
            !store_inodes.contains_key(&(md.dev(), md.ino())),
            "wt1 {} must not share a store blob inode",
            rel.display()
        );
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

fn collect_build_scripts_rec(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, PathBuf>) {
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
                Some("incremental" | ".forge-ids" | ".fingerprint" | "fingerprint")
            ) || path.extension().and_then(|e| e.to_str()) == Some("dSYM")
            {
                continue;
            }
            collect_build_scripts_rec(root, &path, out);
        } else if md.is_file()
            && path.extension().is_none()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("build_script_"))
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.insert(rel.to_path_buf(), path);
        }
    }
}

fn collect_build_scripts(root: &Path) -> BTreeMap<PathBuf, PathBuf> {
    let mut out = BTreeMap::new();
    collect_build_scripts_rec(root, root, &mut out);
    out
}

fn create_full_workspace(sb: &Sandbox, name: &str, mtime: Option<SystemTime>) -> PathBuf {
    let root = sb.dir.join(name);
    let files = [
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n".to_string(),
        ),
        (
            "crates/helper/Cargo.toml",
            "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n".to_string(),
        ),
        (
            "crates/helper/src/lib.rs",
            "pub fn base_value() -> u64 { 40 }\n".to_string(),
        ),
        (
            "crates/mymacro/Cargo.toml",
            "[package]\nname = \"mymacro\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n\n[dependencies]\nhelper = { path = \"../helper\" }\n".to_string(),
        ),
        (
            "crates/mymacro/src/lib.rs",
            "use proc_macro::TokenStream;\n\n#[proc_macro]\npub fn magic_number(_input: TokenStream) -> TokenStream {\n    format!(\"{}u64\", helper::base_value() + 2).parse().unwrap()\n}\n".to_string(),
        ),
        (
            "crates/corelib/Cargo.toml",
            "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nmymacro = { path = \"../mymacro\" }\n\n[build-dependencies]\nhelper = { path = \"../helper\" }\n".to_string(),
        ),
        (
            "crates/corelib/build.rs",
            "fn main() {\n    println!(\"cargo:rustc-env=CORELIB_FROM_BUILD={}\", helper::base_value() + 100);\n}\n".to_string(),
        ),
        (
            "crates/corelib/src/lib.rs",
            "pub fn report() -> String {\n    format!(\"macro={},core_bs={}\", mymacro::magic_number!(), env!(\"CORELIB_FROM_BUILD\"))\n}\n".to_string(),
        ),
        (
            "crates/app/Cargo.toml",
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\ncorelib = { path = \"../corelib\" }\n".to_string(),
        ),
        (
            "crates/app/build.rs",
            "fn main() {\n    println!(\"cargo:rustc-env=APP_FROM_BUILD=777\");\n}\n".to_string(),
        ),
        (
            "crates/app/src/main.rs",
            "fn main() {\n    println!(\"{},app_bs={}\", corelib::report(), env!(\"APP_FROM_BUILD\"));\n}\n".to_string(),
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

#[test]
fn build_script_and_proc_macro_hardlink_dedup_across_worktrees() {
    if running_as_root() {
        return;
    }
    let sb = Sandbox::new("exec-0555-dedup");
    // `0555` hardlinking of build-script executables and proc-macro libraries
    // is opt-in via `FORGE_STORE_LINK_MODE=hardlink`.
    let force_hardlink = true;
    let dylib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };

    let past = SystemTime::now() - Duration::from_secs(120);
    let wt1 = create_full_workspace(&sb, "wt1", Some(past));

    // 1. Build wt1 (--release) -> populates store via 0444 (.rlib) and 0555 (build scripts & proc-macro).
    let out1 = sb.forge(&wt1, &["build", "--release"], force_hardlink);
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "wt1 build failed:\n{err1}");

    let wt1_profile = wt1.join("target/release");
    let store_inodes = store_blob_inodes(&sb.store_root);

    let wt1_bscripts = collect_build_scripts(&wt1_profile);
    assert!(
        wt1_bscripts.len() >= 2,
        "expected build scripts for corelib and app, got {wt1_bscripts:?}"
    );
    let mut wt1_bs_info = BTreeMap::new();
    for (rel, path) in &wt1_bscripts {
        let md = fs::symlink_metadata(path).unwrap();
        assert!(
            store_inodes.contains_key(&(md.dev(), md.ino())),
            "wt1 build script {} must share inode with store (nlink={}, mode={:o})",
            rel.display(),
            md.nlink(),
            md.permissions().mode() & 0o777,
        );
        assert!(md.nlink() >= 2, "wt1 {} expected nlink >= 2, got {}", rel.display(), md.nlink());
        assert_eq!(md.permissions().mode() & 0o777, 0o555, "wt1 {} must be 0555", rel.display());
        wt1_bs_info.insert(rel.clone(), (md.dev(), md.ino(), md.modified().unwrap()));
    }

    // Collect hashed proc-macro dylibs (ignore top-level uplifted `libmymacro.dylib` if copied).
    let wt1_dylibs: BTreeMap<PathBuf, PathBuf> = collect_ext_files(&wt1_profile, dylib_ext)
        .into_iter()
        .filter(|(rel, _)| {
            rel.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("libmymacro-"))
        })
        .collect();
    assert!(
        !wt1_dylibs.is_empty(),
        "expected hashed proc-macro .{dylib_ext} in {}",
        wt1_profile.display()
    );
    let mut wt1_pm_info = BTreeMap::new();
    for (rel, path) in &wt1_dylibs {
        let md = fs::symlink_metadata(path).unwrap();
        assert!(
            store_inodes.contains_key(&(md.dev(), md.ino())),
            "wt1 proc-macro {} must share inode with store (nlink={}, mode={:o})",
            rel.display(),
            md.nlink(),
            md.permissions().mode() & 0o777,
        );
        assert!(md.nlink() >= 2, "wt1 {} expected nlink >= 2, got {}", rel.display(), md.nlink());
        assert_eq!(md.permissions().mode() & 0o777, 0o555, "wt1 {} must be 0555", rel.display());
        wt1_pm_info.insert(rel.clone(), (md.dev(), md.ino(), md.modified().unwrap()));
    }

    let wt1_bin = wt1_profile.join("app");
    let wt1_bin_md = fs::symlink_metadata(&wt1_bin).unwrap();
    assert!(
        !store_inodes.contains_key(&(wt1_bin_md.dev(), wt1_bin_md.ino())),
        "wt1 final binary must never share a store blob inode"
    );
    assert_eq!(wt1_bin_md.permissions().mode() & 0o777, 0o755);
    let wt1_run = Command::new(&wt1_bin).output().unwrap();
    assert!(wt1_run.status.success());
    assert_eq!(String::from_utf8_lossy(&wt1_run.stdout).trim(), "macro=42,core_bs=140,app_bs=777");

    // 2. Create wt2 strictly AFTER wt1 built so wt2's source files (build.rs,
    //    mymacro/src/lib.rs, helper/src/lib.rs, corelib/src/lib.rs) are newer
    //    than the store blobs.
    std::thread::sleep(Duration::from_millis(1100));
    let wt2 = create_full_workspace(&sb, "wt2", None);
    let wt2_bs_src_mtime = fs::metadata(wt2.join("crates/corelib/build.rs")).unwrap().modified().unwrap();
    let wt2_pm_src_mtime = fs::metadata(wt2.join("crates/mymacro/src/lib.rs")).unwrap().modified().unwrap();
    for (rel, &(_, _, orig_mtime)) in &wt1_bs_info {
        assert!(wt2_bs_src_mtime > orig_mtime, "expected wt2 build.rs newer than wt1 {}", rel.display());
    }
    for (rel, &(_, _, orig_mtime)) in &wt1_pm_info {
        assert!(wt2_pm_src_mtime > orig_mtime, "expected wt2 mymacro src newer than wt1 {}", rel.display());
    }

    let out2 = sb.forge(&wt2, &["build", "--release"], force_hardlink);
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "wt2 build failed:\n{err2}");
    assert!(err2.contains("forge:   hit helper"), "expected helper hit in wt2:\n{err2}");
    assert!(err2.contains("forge:   hit mymacro"), "expected mymacro hit in wt2:\n{err2}");
    assert!(err2.contains("forge:   hit build_script_build"), "expected build_script_build hit in wt2:\n{err2}");
    assert!(err2.contains("forge:   hit corelib"), "expected corelib hit in wt2:\n{err2}");

    let wt2_profile = wt2.join("target/release");
    // Build-script executables in wt1, store, and wt2 share the same inode (`nlink >= 3`, mode `0555`).
    for (rel, &(dev, ino, orig_mtime)) in &wt1_bs_info {
        let p2 = wt2_profile.join(rel);
        let md2 = fs::symlink_metadata(&p2).unwrap();
        assert_eq!((md2.dev(), md2.ino()), (dev, ino), "wt2 build script {} must share inode with wt1/store", rel.display());
        assert!(md2.nlink() >= 3, "wt2 {} expected nlink >= 3, got {}", rel.display(), md2.nlink());
        assert_eq!(md2.permissions().mode() & 0o777, 0o555, "wt2 {} must be 0555", rel.display());
        assert_eq!(md2.modified().unwrap(), orig_mtime, "wt2 restore must not mutate shared build script mtime");
    }

    // Proc-macro shared library in wt1, store, and wt2 share the same inode (`nlink >= 3`, mode `0555`).
    for (rel, &(dev, ino, orig_mtime)) in &wt1_pm_info {
        let p2 = wt2_profile.join(rel);
        let md2 = fs::symlink_metadata(&p2).unwrap();
        assert_eq!((md2.dev(), md2.ino()), (dev, ino), "wt2 proc-macro {} must share inode with wt1/store", rel.display());
        assert!(md2.nlink() >= 3, "wt2 {} expected nlink >= 3, got {}", rel.display(), md2.nlink());
        assert_eq!(md2.permissions().mode() & 0o777, 0o555, "wt2 {} must be 0555", rel.display());
        assert_eq!(md2.modified().unwrap(), orig_mtime, "wt2 restore must not mutate shared proc-macro mtime");
    }

    // Final binary in wt2 is COPIED (distinct inode from store & wt1, writable 0755) and runs cleanly.
    let wt2_bin = wt2_profile.join("app");
    let wt2_bin_md = fs::symlink_metadata(&wt2_bin).unwrap();
    let store_inodes_after = store_blob_inodes(&sb.store_root);
    assert!(
        !store_inodes_after.contains_key(&(wt2_bin_md.dev(), wt2_bin_md.ino())),
        "wt2 final binary must not share a store blob inode"
    );
    assert_ne!(
        (wt2_bin_md.dev(), wt2_bin_md.ino()),
        (wt1_bin_md.dev(), wt1_bin_md.ino()),
        "wt2 final binary must have a distinct inode from wt1"
    );
    assert_eq!(wt2_bin_md.permissions().mode() & 0o777, 0o755);
    let wt2_run = Command::new(&wt2_bin).output().unwrap();
    assert!(wt2_run.status.success());
    assert_eq!(String::from_utf8_lossy(&wt2_run.stdout).trim(), "macro=42,core_bs=140,app_bs=777");

    // 3. Follow-up warm `forge build --release -v` in BOTH wt1 and wt2 must report 0 recompiles (all Fresh).
    for (label, wt) in [("wt1", &wt1), ("wt2", &wt2)] {
        let warm = sb.forge(wt, &["build", "--release", "-v"], force_hardlink);
        let err = String::from_utf8_lossy(&warm.stderr);
        assert!(warm.status.success(), "{label} warm build failed:\n{err}");
        assert!(!err.contains("Compiling "), "{label} warm build recompiled unexpectedly:\n{err}");
        assert!(err.contains("Fresh helper"), "{label} missing Fresh helper:\n{err}");
        assert!(err.contains("Fresh mymacro"), "{label} missing Fresh mymacro:\n{err}");
        assert!(err.contains("Fresh corelib"), "{label} missing Fresh corelib:\n{err}");
        assert!(err.contains("Fresh app"), "{label} missing Fresh app:\n{err}");
    }

    // 4. `forge store verify` passes 100% on the store containing both `0444` and `0555` blobs.
    let verify = sb.forge(&wt1, &["store", "verify"], force_hardlink);
    let verify_out = format!(
        "{}{}",
        String::from_utf8_lossy(&verify.stdout),
        String::from_utf8_lossy(&verify.stderr)
    );
    assert!(verify.status.success(), "forge store verify failed:\n{verify_out}");
    assert!(verify_out.contains("0 damaged"), "unexpected store verify output:\n{verify_out}");

    // 5. Editing build.rs and mymacro in wt2 and rebuilding with `forge build`
    //    cleanly unlinks 0555 hardlinks, updates outputs, and leaves wt1 + store intact.
    std::thread::sleep(Duration::from_millis(1100));
    write_file(
        &wt2.join("crates/app/build.rs"),
        "fn main() {\n    println!(\"cargo:rustc-env=APP_FROM_BUILD=888\");\n}\n",
    );
    write_file(
        &wt2.join("crates/mymacro/src/lib.rs"),
        "use proc_macro::TokenStream;\n\n#[proc_macro]\npub fn magic_number(_input: TokenStream) -> TokenStream {\n    format!(\"{}u64\", helper::base_value() + 9).parse().unwrap()\n}\n",
    );
    let edit_out = sb.forge(&wt2, &["build", "--release"], force_hardlink);
    let edit_err = String::from_utf8_lossy(&edit_out.stderr);
    assert!(edit_out.status.success(), "wt2 rebuild after editing build.rs & proc-macro failed:\n{edit_err}");
    let wt2_edited_run = Command::new(&wt2_bin).output().unwrap();
    assert!(wt2_edited_run.status.success());
    assert_eq!(String::from_utf8_lossy(&wt2_edited_run.stdout).trim(), "macro=49,core_bs=140,app_bs=888");

    // 6. Two-step revert in wt2 (`forge build --release -p helper` then `forge build --release -p app`)
    //    must rebuild downstream crates and never produce a stale binary.
    std::thread::sleep(Duration::from_millis(1100));
    write_file(&wt2.join("crates/helper/src/lib.rs"), "pub fn base_value() -> u64 { 50 }\n");
    let edit_helper = sb.forge(&wt2, &["build", "--release"], force_hardlink);
    assert!(edit_helper.status.success(), "{}", String::from_utf8_lossy(&edit_helper.stderr));
    let wt2_v2_run = Command::new(&wt2_bin).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&wt2_v2_run.stdout).trim(), "macro=59,core_bs=150,app_bs=888");

    std::thread::sleep(Duration::from_millis(1100));
    write_file(&wt2.join("crates/helper/src/lib.rs"), "pub fn base_value() -> u64 { 40 }\n");
    let rev_helper = sb.forge(&wt2, &["build", "--release", "-p", "helper"], force_hardlink);
    assert!(rev_helper.status.success(), "{}", String::from_utf8_lossy(&rev_helper.stderr));
    let rev_app = sb.forge(&wt2, &["build", "--release", "-p", "app"], force_hardlink);
    assert!(rev_app.status.success(), "{}", String::from_utf8_lossy(&rev_app.stderr));
    let wt2_rev_run = Command::new(&wt2_bin).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&wt2_rev_run.stdout).trim(), "macro=49,core_bs=140,app_bs=888");

    // wt1 remains untouched, Fresh, and runnable; store verify remains 100% clean.
    let wt1_after = sb.forge(&wt1, &["build", "--release", "-v"], force_hardlink);
    let wt1_after_err = String::from_utf8_lossy(&wt1_after.stderr);
    assert!(wt1_after.status.success() && !wt1_after_err.contains("Compiling "), "{wt1_after_err}");
    let wt1_run2 = Command::new(&wt1_bin).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&wt1_run2.stdout).trim(), "macro=42,core_bs=140,app_bs=777");

    let verify2 = sb.forge(&wt1, &["store", "verify"], force_hardlink);
    let verify2_out = format!(
        "{}{}",
        String::from_utf8_lossy(&verify2.stdout),
        String::from_utf8_lossy(&verify2.stderr)
    );
    assert!(verify2.status.success() && verify2_out.contains("0 damaged"), "{verify2_out}");
}

fn create_lib_chain_workspace(sb: &Sandbox, name: &str, helper_value: u64, mtime: Option<SystemTime>) -> PathBuf {
    let root = sb.dir.join(name);
    let files = [
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n".to_string(),
        ),
        (
            "crates/helper/Cargo.toml",
            "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n".to_string(),
        ),
        (
            "crates/helper/src/lib.rs",
            format!("#[inline(never)]\npub fn value() -> u64 {{ {helper_value} }}\n"),
        ),
        (
            "crates/mid/Cargo.toml",
            "[package]\nname = \"mid\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nhelper = { path = \"../helper\" }\n".to_string(),
        ),
        (
            "crates/mid/src/lib.rs",
            "#[inline(never)]\npub fn run() -> u64 { helper::value() }\n".to_string(),
        ),
        (
            "crates/app/Cargo.toml",
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmid = { path = \"../mid\" }\n".to_string(),
        ),
        (
            "crates/app/src/main.rs",
            "fn main() { println!(\"{}\", mid::run()); }\n".to_string(),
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

/// Regression test for `cargo clean -p helper` + split builds (`-p helper`,
/// then `-p app`) when the store already holds an older blob matching the
/// edited `helper`. The restored `.rmeta` must stay fresh (`>= now`) because
/// the profile directory already contains downstream fingerprints.
#[test]
fn cargo_clean_package_split_build_library_does_not_clamp_rmeta_stale() {
    if running_as_root() {
        return;
    }
    let sb = Sandbox::new("clean-pkg-rmeta");
    let force_hardlink = true;

    let past = SystemTime::now() - Duration::from_secs(120);
    let wt2 = create_lib_chain_workspace(&sb, "wt2", 50, Some(past));
    let out_wt2 = sb.forge(&wt2, &["build", "--release"], force_hardlink);
    assert!(out_wt2.status.success(), "wt2 build failed:\n{}", String::from_utf8_lossy(&out_wt2.stderr));

    std::thread::sleep(Duration::from_millis(1100));
    let wt1 = create_lib_chain_workspace(&sb, "wt1", 40, None);
    let out_wt1 = sb.forge(&wt1, &["build", "--release"], force_hardlink);
    assert!(out_wt1.status.success(), "wt1 build failed:\n{}", String::from_utf8_lossy(&out_wt1.stderr));
    let wt1_bin = wt1.join("target/release/app");
    let run1 = Command::new(&wt1_bin).output().unwrap();
    assert!(run1.status.success());
    assert_eq!(String::from_utf8_lossy(&run1.stdout).trim(), "40");

    std::thread::sleep(Duration::from_millis(1100));
    write_file(
        &wt1.join("crates/helper/src/lib.rs"),
        "#[inline(never)]\npub fn value() -> u64 { 50 }\n",
    );
    let clean = sb.plain_cargo(&wt1, &["clean", "--release", "-p", "helper"]);
    assert!(clean.status.success(), "cargo clean -p helper failed:\n{}", String::from_utf8_lossy(&clean.stderr));

    let build_helper = sb.forge(&wt1, &["build", "--release", "-p", "helper"], force_hardlink);
    let helper_err = String::from_utf8_lossy(&build_helper.stderr);
    assert!(build_helper.status.success(), "split build -p helper failed:\n{helper_err}");
    assert!(helper_err.contains("forge:   hit helper"), "expected helper store hit:\n{helper_err}");

    let build_app = sb.forge(&wt1, &["build", "--release", "-p", "app"], force_hardlink);
    let app_err = String::from_utf8_lossy(&build_app.stderr);
    assert!(build_app.status.success(), "split build -p app failed:\n{app_err}");

    let run2 = Command::new(&wt1_bin).output().unwrap();
    assert!(run2.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run2.stdout).trim(),
        "50",
        "stale binary after cargo clean -p helper + split build:\nhelper stderr:\n{helper_err}\napp stderr:\n{app_err}"
    );
}

fn create_macro_chain_workspace(sb: &Sandbox, name: &str, macro_value: u64, description: Option<&str>, mtime: Option<SystemTime>) -> PathBuf {
    let root = sb.dir.join(name);
    let desc_line = description.map_or_else(String::new, |d| format!("description = \"{d}\"\n"));
    let files = [
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n\n[profile.release.build-override]\nopt-level = 3\n".to_string(),
        ),
        (
            "crates/mymacro/Cargo.toml",
            format!("[package]\nname = \"mymacro\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{desc_line}\n[lib]\nproc-macro = true\n"),
        ),
        (
            "crates/mymacro/src/lib.rs",
            format!(
                "use proc_macro::TokenStream;\n\n#[proc_macro]\npub fn answer(_input: TokenStream) -> TokenStream {{\n    \"{macro_value}u64\".parse().unwrap()\n}}\n"
            ),
        ),
        (
            "crates/user/Cargo.toml",
            "[package]\nname = \"user\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmymacro = { path = \"../mymacro\" }\n".to_string(),
        ),
        (
            "crates/user/src/lib.rs",
            "#[inline(never)]\npub fn answer() -> u64 { mymacro::answer!() }\n".to_string(),
        ),
        (
            "crates/app/Cargo.toml",
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nuser = { path = \"../user\" }\n".to_string(),
        ),
        (
            "crates/app/src/main.rs",
            "fn main() { println!(\"{}\", user::answer()); }\n".to_string(),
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

/// Regression test for `cargo clean -p mymacro` + split builds (`-p mymacro`,
/// then `-p app`) on both:
/// 1. Cache miss producing bytes matching an older store blob (Case B ingest).
/// 2. Cache hit matching an older store blob (restore).
///
/// Neither path may install an older-than-now inode when downstream
/// fingerprints already exist in the target profile directory.
#[test]
fn cargo_clean_package_split_build_proc_macro_does_not_link_older_blob_stale() {
    if running_as_root() {
        return;
    }
    let sb = Sandbox::new("clean-pkg-macro");
    let force_hardlink = true;

    let past = SystemTime::now() - Duration::from_secs(120);
    let wt2 = create_macro_chain_workspace(&sb, "wt2", 43, None, Some(past));
    let out_wt2 = sb.forge(&wt2, &["build", "--release"], force_hardlink);
    assert!(out_wt2.status.success(), "wt2 build failed:\n{}", String::from_utf8_lossy(&out_wt2.stderr));

    // Subcase 1: cache miss in wt1 (`description` changes `CARGO_PKG_DESCRIPTION`
    // in the unit key while producing identical release dylib bytes matching
    // wt2's older store blob -> exercises Case B ingest).
    std::thread::sleep(Duration::from_millis(1100));
    let wt1 = create_macro_chain_workspace(&sb, "wt1", 42, None, None);
    let out_wt1 = sb.forge(&wt1, &["build", "--release"], force_hardlink);
    assert!(out_wt1.status.success(), "wt1 build failed:\n{}", String::from_utf8_lossy(&out_wt1.stderr));
    let wt1_bin = wt1.join("target/release/app");
    let run1 = Command::new(&wt1_bin).output().unwrap();
    assert!(run1.status.success());
    assert_eq!(String::from_utf8_lossy(&run1.stdout).trim(), "42");

    std::thread::sleep(Duration::from_millis(1100));
    write_file(
        &wt1.join("crates/mymacro/Cargo.toml"),
        "[package]\nname = \"mymacro\"\nversion = \"0.1.0\"\nedition = \"2021\"\ndescription = \"miss-trigger\"\n\n[lib]\nproc-macro = true\n",
    );
    write_file(
        &wt1.join("crates/mymacro/src/lib.rs"),
        "use proc_macro::TokenStream;\n\n#[proc_macro]\npub fn answer(_input: TokenStream) -> TokenStream {\n    \"43u64\".parse().unwrap()\n}\n",
    );
    let clean1 = sb.plain_cargo(&wt1, &["clean", "--release", "-p", "mymacro"]);
    assert!(clean1.status.success(), "cargo clean -p mymacro failed:\n{}", String::from_utf8_lossy(&clean1.stderr));

    let build_macro1 = sb.forge(&wt1, &["build", "--release", "-p", "mymacro"], force_hardlink);
    let macro1_err = String::from_utf8_lossy(&build_macro1.stderr);
    assert!(build_macro1.status.success(), "split build -p mymacro (miss) failed:\n{macro1_err}");
    assert!(!macro1_err.contains("forge:   hit mymacro"), "expected mymacro cache miss:\n{macro1_err}");

    let build_app1 = sb.forge(&wt1, &["build", "--release", "-p", "app"], force_hardlink);
    let app1_err = String::from_utf8_lossy(&build_app1.stderr);
    assert!(build_app1.status.success(), "split build -p app failed:\n{app1_err}");

    let run2 = Command::new(&wt1_bin).output().unwrap();
    assert!(run2.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run2.stdout).trim(),
        "43",
        "stale binary after cargo clean -p mymacro + Case B ingest:\nmacro stderr:\n{macro1_err}\napp stderr:\n{app1_err}"
    );

    // Subcase 2: cache hit in wt3 (exact source match with wt2's older blob).
    let wt3 = create_macro_chain_workspace(&sb, "wt3", 42, None, None);
    let out_wt3 = sb.forge(&wt3, &["build", "--release"], force_hardlink);
    assert!(out_wt3.status.success(), "wt3 build failed:\n{}", String::from_utf8_lossy(&out_wt3.stderr));
    let wt3_bin = wt3.join("target/release/app");
    assert_eq!(String::from_utf8_lossy(&Command::new(&wt3_bin).output().unwrap().stdout).trim(), "42");

    std::thread::sleep(Duration::from_millis(1100));
    write_file(
        &wt3.join("crates/mymacro/src/lib.rs"),
        "use proc_macro::TokenStream;\n\n#[proc_macro]\npub fn answer(_input: TokenStream) -> TokenStream {\n    \"43u64\".parse().unwrap()\n}\n",
    );
    let clean2 = sb.plain_cargo(&wt3, &["clean", "--release", "-p", "mymacro"]);
    assert!(clean2.status.success(), "cargo clean -p mymacro failed:\n{}", String::from_utf8_lossy(&clean2.stderr));

    let build_macro2 = sb.forge(&wt3, &["build", "--release", "-p", "mymacro"], force_hardlink);
    let macro2_err = String::from_utf8_lossy(&build_macro2.stderr);
    assert!(build_macro2.status.success(), "split build -p mymacro (hit) failed:\n{macro2_err}");
    assert!(macro2_err.contains("forge:   hit mymacro"), "expected mymacro store hit:\n{macro2_err}");

    let build_app2 = sb.forge(&wt3, &["build", "--release", "-p", "app"], force_hardlink);
    let app2_err = String::from_utf8_lossy(&build_app2.stderr);
    assert!(build_app2.status.success(), "split build -p app failed:\n{app2_err}");

    let run3 = Command::new(&wt3_bin).output().unwrap();
    assert!(run3.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run3.stdout).trim(),
        "43",
        "stale binary after cargo clean -p mymacro + cache hit restore:\nmacro stderr:\n{macro2_err}\napp stderr:\n{app2_err}"
    );
}

/// User `[[bin]]` targets whose name starts with `build_script_` (Cargo sets
/// `CARGO_BIN_NAME` for them, unlike real `build.rs` build scripts) must stay
/// copied with writable `0755` permissions and distinct inodes from the store.
#[test]
fn user_bin_named_build_script_tool_stays_copied() {
    if running_as_root() {
        return;
    }
    let sb = Sandbox::new("user-bin-build-script-prefix");
    let force_hardlink = true;

    let make_wt = |name: &str| {
        let root = sb.dir.join(name);
        write_file(
            &root.join("Cargo.toml"),
            "[package]\nname = \"toolpkg\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[[bin]]\nname = \"build_script_tool\"\npath = \"src/main.rs\"\n",
        );
        write_file(
            &root.join("src/main.rs"),
            "fn main() { println!(\"user-tool-ok\"); }\n",
        );
        root
    };

    let wt1 = make_wt("wt1");
    let wt2 = make_wt("wt2");

    let out1 = sb.forge(&wt1, &["build", "--release"], force_hardlink);
    assert!(out1.status.success(), "wt1 build failed:\n{}", String::from_utf8_lossy(&out1.stderr));
    let out2 = sb.forge(&wt2, &["build", "--release"], force_hardlink);
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "wt2 build failed:\n{err2}");
    assert!(err2.contains("forge:   hit build_script_tool"), "expected store hit in wt2:\n{err2}");

    let store_inodes = store_blob_inodes(&sb.store_root);
    let wt1_bin = wt1.join("target/release/build_script_tool");
    let wt2_bin = wt2.join("target/release/build_script_tool");
    let md1 = fs::symlink_metadata(&wt1_bin).unwrap();
    let md2 = fs::symlink_metadata(&wt2_bin).unwrap();

    for (label, bin, md) in [("wt1", &wt1_bin, &md1), ("wt2", &wt2_bin, &md2)] {
        assert!(
            !store_inodes.contains_key(&(md.dev(), md.ino())),
            "{label} user bin `build_script_tool` must NOT share a store blob inode (mode={:o}, nlink={})",
            md.permissions().mode() & 0o777,
            md.nlink(),
        );
        assert_eq!(
            md.permissions().mode() & 0o777,
            0o755,
            "{label} user bin `build_script_tool` must remain writable 0755",
        );
        let run = Command::new(bin).output().unwrap();
        assert!(run.status.success());
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "user-tool-ok");
    }
    assert_ne!(
        (md1.dev(), md1.ino()),
        (md2.dev(), md2.ino()),
        "wt1 and wt2 user binaries named `build_script_tool` must have distinct inodes",
    );

    // Also verify every internal artifact under target/release (whether in
    // `deps/` or Cargo's `build/<pkg>/<hash>/out/`) stays copied and writable.
    for (label, wt) in [("wt1", &wt1), ("wt2", &wt2)] {
        let artifacts = collect_build_scripts(&wt.join("target/release"));
        assert!(!artifacts.is_empty(), "{label} expected build_script_tool artifacts");
        for (rel, p) in artifacts {
            let md = fs::symlink_metadata(&p).unwrap();
            assert!(
                !store_inodes.contains_key(&(md.dev(), md.ino())),
                "{label} artifact {} must not share a store inode",
                rel.display()
            );
            assert_eq!(md.permissions().mode() & 0o777, 0o755);
        }
    }
}

/// Regression test: in `FORGE_STORE_LINK_MODE=auto`, build-script
/// executables and proc-macro shared libraries stay writable (`0755`, never
/// `0555`-hardlinked) so plain `cargo check` / `cargo build` / `rust-analyzer`
/// running in the same workspace after `forge build` never fail with
/// `output file ... is not writeable`.
#[test]
fn auto_mode_keeps_build_scripts_and_proc_macros_writable_for_plain_cargo() {
    if running_as_root() {
        return;
    }
    let sb = Sandbox::new("auto-mode-plain-cargo");
    let dylib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let auto_env = [("FORGE_STORE_LINK_MODE", "auto")];

    let wt1 = create_full_workspace(&sb, "wt1", None);
    let wt2 = create_full_workspace(&sb, "wt2", None);

    // 1. Cold ingest in wt1 and cache-hit restore in wt2 under `auto` mode
    //    (using `--release` so proc-macro dylibs are stored without debuginfo
    //    target paths and hit in wt2).
    let out1 = sb.forge_with_env(&wt1, &["build", "--release"], &auto_env);
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "wt1 forge build --release (auto) failed:\n{err1}");

    let out2 = sb.forge_with_env(&wt2, &["build", "--release"], &auto_env);
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "wt2 forge build --release (auto) failed:\n{err2}");
    assert!(err2.contains("forge:   hit mymacro"), "expected mymacro store hit in wt2:\n{err2}");
    assert!(err2.contains("forge:   hit build_script_build"), "expected build_script_build store hit in wt2:\n{err2}");

    let store_inodes = store_blob_inodes(&sb.store_root);
    for (label, wt) in [("wt1", &wt1), ("wt2", &wt2)] {
        let profile = wt.join("target/release");
        let bscripts = collect_build_scripts(&profile);
        assert!(bscripts.len() >= 2, "{label}: expected build scripts, got {bscripts:?}");
        for (rel, path) in bscripts {
            let md = fs::symlink_metadata(&path).unwrap();
            assert!(
                !store_inodes.contains_key(&(md.dev(), md.ino())),
                "{label} build script {} must not share store inode in auto mode",
                rel.display()
            );
            assert_eq!(
                md.permissions().mode() & 0o777,
                0o755,
                "{label} build script {} must stay writable 0755 in auto mode",
                rel.display()
            );
        }
        let dylibs: BTreeMap<PathBuf, PathBuf> = collect_ext_files(&profile, dylib_ext)
            .into_iter()
            .filter(|(rel, _)| {
                rel.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("libmymacro-"))
            })
            .collect();
        assert!(!dylibs.is_empty(), "{label}: expected proc-macro .{dylib_ext}");
        for (rel, path) in dylibs {
            let md = fs::symlink_metadata(&path).unwrap();
            assert!(
                !store_inodes.contains_key(&(md.dev(), md.ino())),
                "{label} proc-macro {} must not share store inode in auto mode",
                rel.display()
            );
            assert_eq!(
                md.permissions().mode() & 0o777,
                0o755,
                "{label} proc-macro {} must stay writable 0755 in auto mode",
                rel.display()
            );
        }

        // 2. Plain `cargo check --release` and `cargo build --release` in the
        //    same workspace with no edits must exit 0 (no `is not writeable`
        //    failure on build scripts or proc-macros).
        let check = sb.plain_cargo(wt, &["check", "--release"]);
        let check_err = String::from_utf8_lossy(&check.stderr);
        assert!(check.status.success(), "{label} plain cargo check --release failed:\n{check_err}");

        let build = sb.plain_cargo(wt, &["build", "--release"]);
        let build_err = String::from_utf8_lossy(&build.stderr);
        assert!(build.status.success(), "{label} plain cargo build --release failed:\n{build_err}");
    }

    // 3. Also verify default dev profile (`forge build` -> plain `cargo check`
    //    and `cargo build`) with `FORGE_STORE_LINK_MODE=auto`.
    let dev_forge = sb.forge_with_env(&wt1, &["build"], &auto_env);
    assert!(
        dev_forge.status.success(),
        "wt1 dev forge build (auto) failed:\n{}",
        String::from_utf8_lossy(&dev_forge.stderr)
    );
    let dev_check = sb.plain_cargo(&wt1, &["check"]);
    assert!(
        dev_check.status.success(),
        "wt1 plain cargo check failed:\n{}",
        String::from_utf8_lossy(&dev_check.stderr)
    );
    let dev_build = sb.plain_cargo(&wt1, &["build"]);
    assert!(
        dev_build.status.success(),
        "wt1 plain cargo build failed:\n{}",
        String::from_utf8_lossy(&dev_build.stderr)
    );
}

/// Regression test for `--target host-tuple` (as well as `CARGO_BUILD_TARGET=host-tuple`
/// and `.cargo/config.toml` `build.target = "host-tuple"`): `fresh_profile_target`
/// must resolve `"host-tuple"` to the host triple so a populated
/// `target/<host>/<profile>` is not treated as fresh after `cargo clean -p helper`,
/// keeping the restored `.rmeta` fresh and rebuilding `app` to print `50`.
#[test]
fn cargo_clean_package_split_build_host_tuple_does_not_clamp_rmeta_stale() {
    if running_as_root() {
        return;
    }
    let sb = Sandbox::new("clean-pkg-host-tuple");
    let host = sb.host_triple();

    enum HostTupleMode {
        CliFlag,
        EnvVar,
        CargoConfig,
    }

    for (label, mode) in [
        ("cli", HostTupleMode::CliFlag),
        ("env", HostTupleMode::EnvVar),
        ("cfg", HostTupleMode::CargoConfig),
    ] {
        let extra_target_args: &[&str] = match mode {
            HostTupleMode::CliFlag => &["--target", "host-tuple"],
            HostTupleMode::EnvVar | HostTupleMode::CargoConfig => &[],
        };
        let forge_env: &[(&str, &str)] = match mode {
            HostTupleMode::EnvVar => &[
                ("FORGE_STORE_LINK_MODE", "hardlink"),
                ("CARGO_BUILD_TARGET", "host-tuple"),
            ],
            HostTupleMode::CliFlag | HostTupleMode::CargoConfig => &[
                ("FORGE_STORE_LINK_MODE", "hardlink"),
            ],
        };
        let cargo_env: &[(&str, &str)] = match mode {
            HostTupleMode::EnvVar => &[("CARGO_BUILD_TARGET", "host-tuple")],
            HostTupleMode::CliFlag | HostTupleMode::CargoConfig => &[],
        };
        let configure_ws = |ws: &Path| {
            if matches!(mode, HostTupleMode::CargoConfig) {
                write_file(&ws.join(".cargo/config.toml"), "[build]\ntarget = \"host-tuple\"\n");
            }
        };

        let past = SystemTime::now() - Duration::from_secs(120);
        let wt2 = create_lib_chain_workspace(&sb, &format!("{label}-wt2"), 50, Some(past));
        configure_ws(&wt2);
        let mut build_wt2_args = vec!["build", "--release"];
        build_wt2_args.extend_from_slice(extra_target_args);
        let out_wt2 = sb.forge_with_env(&wt2, &build_wt2_args, forge_env);
        assert!(
            out_wt2.status.success(),
            "{label} wt2 build failed:\n{}",
            String::from_utf8_lossy(&out_wt2.stderr)
        );

        std::thread::sleep(Duration::from_millis(1100));
        let wt1 = create_lib_chain_workspace(&sb, &format!("{label}-wt1"), 40, None);
        configure_ws(&wt1);
        let out_wt1 = sb.forge_with_env(&wt1, &build_wt2_args, forge_env);
        assert!(
            out_wt1.status.success(),
            "{label} wt1 build failed:\n{}",
            String::from_utf8_lossy(&out_wt1.stderr)
        );
        let wt1_bin = wt1.join("target").join(&host).join("release/app");
        let run1 = Command::new(&wt1_bin).output().unwrap();
        assert!(run1.status.success(), "{label} run1 failed");
        assert_eq!(String::from_utf8_lossy(&run1.stdout).trim(), "40", "{label}");

        std::thread::sleep(Duration::from_millis(1100));
        write_file(
            &wt1.join("crates/helper/src/lib.rs"),
            "#[inline(never)]\npub fn value() -> u64 { 50 }\n",
        );
        let mut clean_args = vec!["clean", "--release"];
        clean_args.extend_from_slice(extra_target_args);
        clean_args.extend_from_slice(&["-p", "helper"]);
        let clean = sb.plain_cargo_with_env(&wt1, &clean_args, cargo_env);
        assert!(
            clean.status.success(),
            "{label} cargo clean -p helper failed:\n{}",
            String::from_utf8_lossy(&clean.stderr)
        );

        let mut helper_args = vec!["build", "--release"];
        helper_args.extend_from_slice(extra_target_args);
        helper_args.extend_from_slice(&["-p", "helper"]);
        let build_helper = sb.forge_with_env(&wt1, &helper_args, forge_env);
        let helper_err = String::from_utf8_lossy(&build_helper.stderr);
        assert!(build_helper.status.success(), "{label} split build -p helper failed:\n{helper_err}");
        assert!(helper_err.contains("forge:   hit helper"), "{label} expected helper store hit:\n{helper_err}");

        let mut app_args = vec!["build", "--release"];
        app_args.extend_from_slice(extra_target_args);
        app_args.extend_from_slice(&["-p", "app"]);
        let build_app = sb.forge_with_env(&wt1, &app_args, forge_env);
        let app_err = String::from_utf8_lossy(&build_app.stderr);
        assert!(build_app.status.success(), "{label} split build -p app failed:\n{app_err}");

        let run2 = Command::new(&wt1_bin).output().unwrap();
        assert!(run2.status.success(), "{label} run2 failed");
        assert_eq!(
            String::from_utf8_lossy(&run2.stdout).trim(),
            "50",
            "{label} stale binary after cargo clean -p helper + split build with host-tuple:\nhelper stderr:\n{helper_err}\napp stderr:\n{app_err}"
        );
    }
}

/// Full multi-worktree lifecycle for cold `.zst` compression:
/// 1. Build `wt1` with hardlink dedup (`nlink == 2` for `.rlib`, `nlink == 1` for `.rmeta`).
/// 2. Age store entries past 24h and run `forge store gc`:
///    - Active hardlinked `.rlib` (`nlink == 2`) stays RAW.
///    - Unshared `.rmeta` (`nlink == 1`, > 4 KiB) is compressed to `.zst`.
/// 3. Delete `wt1/target` (`nlink` drops to 1) and run `forge store gc`:
///    - Cold unshared `.rlib` blobs are now compressed to `.zst`.
/// 4. Build `wt2` -> hits cold `.zst` blobs, transparently promotes them back
///    to raw, and immediately hardlinks `.rlib` into `wt2` (`nlink == 2`, `0444`).
/// 5. Build `wt3` -> shares the exact promoted raw `.rlib` inode (`nlink == 3`).
/// 6. `forge store verify` passes with zero problems.
#[test]
fn cold_zstd_compression_skips_active_hardlinks_and_promotes_on_hit() {
    if running_as_root() {
        return;
    }
    let sb = Sandbox::new("cold-zstd-e2e");
    let force_hardlink = supports_reflink(&sb.dir);
    let past = SystemTime::now() - Duration::from_secs(120);
    // Use realistic compressible Rust functions/strings in `corelib` so its `.rlib`
    // compresses well with zstd (unlike `corelib_source()`'s high-entropy random table).
    let compressible_corelib = {
        let mut s = String::new();
        for i in 0..256u64 {
            s.push_str(&format!(
                "#[inline(never)]\npub fn handler_{i}(x: u64) -> u64 {{ x.wrapping_mul(3).wrapping_add({i}) ^ 0x55aa }}\n"
            ));
        }
        s.push_str("#[inline(never)]\npub fn checksum(seed: u64) -> u64 {\n    let mut acc = seed;\n");
        for i in 0..256u64 {
            s.push_str(&format!("    acc = acc.wrapping_add(handler_{i}(acc));\n"));
        }
        s.push_str("    acc\n}\n");
        s
    };
    let make_wt = |name: &str| {
        let root = sb.create_checkout(name, Some(past));
        let lib = root.join("crates/corelib/src/lib.rs");
        write_file(&lib, &compressible_corelib);
        fs::File::options().write(true).open(&lib).unwrap().set_modified(past).unwrap();
        root
    };
    let wt1 = make_wt("wt1");
    let wt2 = make_wt("wt2");
    let wt3 = make_wt("wt3");

    // 1. Build wt1 -> populates store with hardlinked `.rlib`s (`nlink == 2`) and copied `.rmeta`s (`nlink == 1`).
    let out1 = sb.forge(&wt1, &["build"], force_hardlink);
    assert!(out1.status.success(), "wt1 build failed:\n{}", String::from_utf8_lossy(&out1.stderr));

    let wt1_rlibs = collect_ext_files(&wt1.join("target/debug"), "rlib");
    assert!(wt1_rlibs.len() >= 2);
    let store_inodes = store_blob_inodes(&sb.store_root);
    let mut rlib_blob_paths = Vec::new();
    for (rel, path) in &wt1_rlibs {
        let md = fs::symlink_metadata(path).unwrap();
        let blob = store_inodes
            .get(&(md.dev(), md.ino()))
            .unwrap_or_else(|| panic!("wt1 {} must share inode with store", rel.display()));
        assert_eq!(md.nlink(), 2);
        rlib_blob_paths.push(blob.clone());
    }

    // Helper: age all manifests and blobs under `store/v2` to 48 hours ago.
    let age_store = |store_root: &Path| {
        let cold = SystemTime::now() - Duration::from_secs(48 * 3600);
        fn touch_rec(dir: &Path, ts: SystemTime) {
            let Ok(rd) = fs::read_dir(dir) else { return };
            for entry in rd.flatten() {
                let p = entry.path();
                let Ok(md) = fs::symlink_metadata(&p) else { continue };
                if md.is_dir() {
                    touch_rec(&p, ts);
                } else if md.is_file() {
                    let orig = md.permissions().mode() & 0o777;
                    if orig & 0o200 == 0 {
                        fs::set_permissions(&p, fs::Permissions::from_mode(orig | 0o200)).unwrap();
                        fs::File::options().write(true).open(&p).unwrap().set_modified(ts).unwrap();
                        fs::set_permissions(&p, fs::Permissions::from_mode(orig)).unwrap();
                    } else {
                        fs::File::options().write(true).open(&p).unwrap().set_modified(ts).unwrap();
                    }
                }
            }
        }
        touch_rec(&store_root.join("v2/units"), cold);
        touch_rec(&store_root.join("v2/blobs"), cold);
    };

    // 2. Age store and run `forge store gc` while `wt1` still holds hardlinks to `.rlib`s.
    age_store(&sb.store_root);
    let gc1 = sb.forge(&wt1, &["store", "gc"], force_hardlink);
    assert!(gc1.status.success(), "gc1 failed:\n{}", String::from_utf8_lossy(&gc1.stderr));
    for blob in &rlib_blob_paths {
        assert!(blob.is_file(), "active hardlinked .rlib {} must stay raw", blob.display());
        assert_eq!(fs::symlink_metadata(blob).unwrap().nlink(), 2);
        let zst = blob.with_file_name(format!("{}.zst", blob.file_name().unwrap().to_str().unwrap()));
        assert!(!zst.exists(), "active hardlinked .rlib must not have .zst");
    }

    // 3. Remove `wt1/target` -> `.rlib` blobs drop to `nlink == 1` -> `gc` compresses them!
    fs::remove_dir_all(wt1.join("target")).unwrap();
    for blob in &rlib_blob_paths {
        assert_eq!(fs::symlink_metadata(blob).unwrap().nlink(), 1);
    }
    let gc2 = sb.forge(&wt2, &["store", "gc"], force_hardlink);
    let gc2_stdout = String::from_utf8_lossy(&gc2.stdout);
    assert!(gc2.status.success(), "gc2 failed:\n{}", String::from_utf8_lossy(&gc2.stderr));
    assert!(gc2_stdout.contains("compressed "), "expected cold compression summary:\n{gc2_stdout}");

    let mut compressed_rlibs = 0usize;
    for blob in &rlib_blob_paths {
        let zst = blob.with_file_name(format!("{}.zst", blob.file_name().unwrap().to_str().unwrap()));
        if zst.is_file() {
            assert!(!blob.exists(), "raw .rlib should be replaced by .zst");
            compressed_rlibs += 1;
        }
    }
    assert!(compressed_rlibs >= 1, "expected at least corelib's large .rlib to be compressed");

    // `forge store status` and `forge store verify` both succeed on the compressed store.
    let status = sb.forge(&wt2, &["store", "status"], force_hardlink);
    assert!(status.status.success());
    assert!(
        String::from_utf8_lossy(&status.stdout).contains("compressed"),
        "status should report compressed blobs:\n{}",
        String::from_utf8_lossy(&status.stdout)
    );
    let verify1 = sb.forge(&wt2, &["store", "verify"], force_hardlink);
    assert!(
        verify1.status.success(),
        "verify on compressed store failed:\n{}{}",
        String::from_utf8_lossy(&verify1.stdout),
        String::from_utf8_lossy(&verify1.stderr)
    );

    // 4. Build `wt2`: cache hit on cold `.zst` blobs promotes them back to raw and
    //    immediately resumes read-only (`0444`) hardlinking!
    let out2 = sb.forge(&wt2, &["build"], force_hardlink);
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "wt2 build failed:\n{err2}");
    assert!(err2.contains("forge:   hit corelib"), "expected corelib hit in wt2:\n{err2}");
    assert!(err2.contains("forge:   hit midlib"), "expected midlib hit in wt2:\n{err2}");

    for blob in &rlib_blob_paths {
        assert!(blob.is_file(), "promoted .rlib {} must exist as raw again", blob.display());
        let zst = blob.with_file_name(format!("{}.zst", blob.file_name().unwrap().to_str().unwrap()));
        assert!(!zst.exists(), "promoted .zst {} should be removed", zst.display());
        let md = fs::symlink_metadata(blob).unwrap();
        assert_eq!(md.nlink(), 2, "promoted .rlib must be hardlinked into wt2 (nlink=2)");
        assert_eq!(md.permissions().mode() & 0o777, 0o444);
    }

    // 5. Build `wt3`: shares the exact promoted raw `.rlib` inodes (`nlink == 3`).
    let out3 = sb.forge(&wt3, &["build"], force_hardlink);
    let err3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "wt3 build failed:\n{err3}");
    assert!(err3.contains("forge:   hit corelib"), "expected corelib hit in wt3:\n{err3}");
    for blob in &rlib_blob_paths {
        assert_eq!(fs::symlink_metadata(blob).unwrap().nlink(), 3, "wt3 must share promoted inode (nlink=3)");
    }

    // 6. Final `forge store verify` is completely clean.
    let verify2 = sb.forge(&wt3, &["store", "verify"], force_hardlink);
    assert!(
        verify2.status.success(),
        "final verify failed:\n{}{}",
        String::from_utf8_lossy(&verify2.stdout),
        String::from_utf8_lossy(&verify2.stderr)
    );
}
