//! End-to-end multi-worktree hardlink dedup, 0444/0555 read-only safety,
//! `FORGE_STORE_LINK_MODE` (`auto`/`hardlink`/`copy`), split-build freshness,
//! tamper isolation, and cold `.zst` compression/promotion tests.
#![cfg(unix)]

mod common;

use common::{Sandbox, clean_env, combined, stderr, stdout, toolchain_cargo, toolchain_rustc};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};

const WS_TOML: &str = "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n";
const HL_ENV: &[(&str, &str)] = &[("FORGE_STORE_LINK_MODE", "hardlink")];

fn pkg(name: &str, extra: &str) -> String {
    format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{extra}")
}

fn running_as_root() -> bool {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() == 0 }
}

fn supports_reflink(dir: &Path) -> bool {
    #[cfg(target_os = "macos")]
    { let _ = dir; true }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let (src, dst) = (dir.join(".rf-s"), dir.join(".rf-d"));
        let _ = fs::write(&src, b"p");
        let ok = fs::File::open(&src).and_then(|f| {
            let t = fs::File::create(&dst)?;
            // SAFETY: both descriptors remain open for the duration of the ioctl.
            Ok(unsafe { libc::ioctl(t.as_raw_fd(), libc::FICLONE, f.as_raw_fd()) } == 0)
        }).unwrap_or(false);
        let _ = (fs::remove_file(&src), fs::remove_file(&dst));
        ok
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { let _ = dir; false }
}

fn new_sandbox(tag: &str) -> (Sandbox, PathBuf) {
    let sb = Sandbox::new_canon(tag);
    let home = sb.home();
    fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
    (sb, home.join("store"))
}
fn run_forge(sb: &Sandbox, store: &Path, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let backend = std::env::var_os("FORGE_BACKEND");
    let mut cmd = sb.forge_cmd(cwd, args, env);
    if args.first().copied() == Some("build") {
        if let Some(plugin) = backend { cmd.env("FORGE_BACKEND", plugin); } else { cmd.arg("--llvm"); }
    }
    cmd.env("FORGE_STORE", store).env("FORGE_VERBOSE", "1").env("FORGE_NATIVE_CACHE", "0").output().unwrap()
}
fn run_cargo(cwd: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(toolchain_cargo());
    clean_env(&mut cmd);
    cmd.args(args).current_dir(cwd).env("CARGO_HOME", cwd.parent().unwrap().join("cargo-home")).env("CARGO_NET_OFFLINE", "true").output().unwrap()
}
fn run_bin(path: &Path) -> String {
    let out = Command::new(path).output().unwrap();
    assert!(out.status.success(), "{} failed: {}", path.display(), stderr(&out));
    stdout(&out).trim().to_string()
}
fn write_ws(sb: &Sandbox, name: &str, files: &[(&str, &str)], mtime: Option<SystemTime>) -> PathBuf {
    let root = sb.write_files(name, files);
    if let Some(ts) = mtime {
        for (rel, _) in files { fs::File::options().write(true).open(root.join(rel)).unwrap().set_modified(ts).unwrap(); }
    }
    root
}
fn collect_files(root: &Path, pred: &impl Fn(&Path) -> bool) -> BTreeMap<PathBuf, PathBuf> {
    fn walk(root: &Path, dir: &Path, pred: &impl Fn(&Path) -> bool, out: &mut BTreeMap<PathBuf, PathBuf>) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = entry.path();
            let Ok(md) = fs::symlink_metadata(&p) else { continue };
            if md.is_dir() {
                if !matches!(p.file_name().and_then(|n| n.to_str()), Some("incremental" | ".forge-ids" | ".fingerprint" | "fingerprint"))
                    && p.extension().and_then(|e| e.to_str()) != Some("dSYM")
                { walk(root, &p, pred, out); }
            } else if md.is_file() && pred(&p) && let Ok(rel) = p.strip_prefix(root) { out.insert(rel.to_path_buf(), p); }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, pred, &mut out);
    out
}
fn collect_ext(root: &Path, ext: &str) -> BTreeMap<PathBuf, PathBuf> { collect_files(root, &|p| p.extension().and_then(|e| e.to_str()) == Some(ext)) }
fn collect_build_scripts(root: &Path) -> BTreeMap<PathBuf, PathBuf> {
    collect_files(root, &|p| p.extension().is_none() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("build_script_")))
}
fn store_blob_inodes(store: &Path) -> BTreeMap<(u64, u64), PathBuf> {
    let mut out = BTreeMap::new();
    for shard in fs::read_dir(store.join("v2/blobs")).into_iter().flatten().flatten() {
        for entry in fs::read_dir(shard.path()).into_iter().flatten().flatten() {
            let p = entry.path();
            if let Ok(md) = fs::symlink_metadata(&p) && md.is_file() { out.insert((md.dev(), md.ino()), p); }
        }
    }
    out
}
fn du_kb(args: &[&str], paths: &[&Path]) -> u64 {
    let out = Command::new("du").args(args).args(paths).output().unwrap();
    assert!(out.status.success(), "du failed: {}", stderr(&out));
    stdout(&out).lines().last().unwrap().split_whitespace().next().unwrap().parse().unwrap()
}
fn assert_verify_clean(sb: &Sandbox, store: &Path, cwd: &Path, env: &[(&str, &str)]) {
    let out = run_forge(sb, store, cwd, &["store", "verify"], env);
    assert!(out.status.success() && combined(&out).contains("0 damaged"), "store verify failed:\n{}", combined(&out));
}

fn make_chain_ws(sb: &Sandbox, name: &str, core_src: &str, mtime: Option<SystemTime>) -> PathBuf {
    let (c, m, a) = (pkg("corelib", ""), pkg("midlib", "[dependencies]\ncorelib = { path = \"../corelib\" }\n"), pkg("app", "[dependencies]\nmidlib = { path = \"../midlib\" }\n"));
    write_ws(sb, name, &[
        ("Cargo.toml", WS_TOML), ("crates/corelib/Cargo.toml", &c), ("crates/corelib/src/lib.rs", core_src),
        ("crates/midlib/Cargo.toml", &m), ("crates/midlib/src/lib.rs", "#[inline(never)]\npub fn run(s: u64) -> u64 { corelib::checksum(s) ^ 0x55aa }\n"),
        ("crates/app/Cargo.toml", &a), ("crates/app/src/main.rs", "fn main() { println!(\"{}\", midlib::run(42)); }\n"),
    ], mtime)
}

fn make_full_ws(sb: &Sandbox, name: &str, mtime: Option<SystemTime>) -> PathBuf {
    let helper = pkg("helper", "");
    let macro_toml = pkg("mymacro", "[lib]\nproc-macro = true\n[dependencies]\nhelper = { path = \"../helper\" }\n");
    let core = pkg("corelib", "[dependencies]\nmymacro = { path = \"../mymacro\" }\n[build-dependencies]\nhelper = { path = \"../helper\" }\n");
    let app = pkg("app", "[[bin]]\nname = \"app\"\npath = \"src/main.rs\"\n[[bin]]\nname = \"build_script_tool\"\npath = \"src/tool.rs\"\n[dependencies]\ncorelib = { path = \"../corelib\" }\n");
    write_ws(sb, name, &[
        ("Cargo.toml", WS_TOML), ("crates/helper/Cargo.toml", &helper), ("crates/helper/src/lib.rs", "pub fn base_value() -> u64 { 40 }\n"),
        ("crates/mymacro/Cargo.toml", &macro_toml), ("crates/mymacro/src/lib.rs", "use proc_macro::TokenStream;\n#[proc_macro]\npub fn magic_number(_: TokenStream) -> TokenStream { format!(\"{}u64\", helper::base_value() + 2).parse().unwrap() }\n"),
        ("crates/corelib/Cargo.toml", &core), ("crates/corelib/build.rs", "fn main() { println!(\"cargo:rustc-env=CORELIB_FROM_BUILD={}\", helper::base_value() + 100); }\n"),
        ("crates/corelib/src/lib.rs", "pub fn report() -> String { format!(\"macro={},core_bs={}\", mymacro::magic_number!(), env!(\"CORELIB_FROM_BUILD\")) }\n"),
        ("crates/app/Cargo.toml", &app), ("crates/app/build.rs", "fn main() { println!(\"cargo:rustc-env=APP_FROM_BUILD=777\"); }\n"),
        ("crates/app/src/main.rs", "fn main() { println!(\"{},app_bs={}\", corelib::report(), env!(\"APP_FROM_BUILD\")); }\n"),
        ("crates/app/src/tool.rs", "fn main() { println!(\"user-tool-ok\"); }\n"),
    ], mtime)
}

#[test]
fn multi_worktree_hardlink_dedup_freshness_and_copy_isolation() {
    if running_as_root() { return; }
    let (sb, store) = new_sandbox("multi-wt");
    let mode_env: &[(&str, &str)] = if supports_reflink(sb.path()) { HL_ENV } else { &[] };
    let past = SystemTime::now() - Duration::from_secs(120);
    let mut src = String::from("pub static TABLE: [u64; 32768] = [\n");
    for i in 0..32768u64 { src.push_str(&format!("    0x{:016x},\n", i.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1))); }
    src.push_str("];\n#[inline(never)]\npub fn checksum(mut a: u64) -> u64 { for (i, &v) in TABLE.iter().enumerate() { a = a.wrapping_add(v.rotate_left((i & 63) as u32)); } a }\n");

    let (wt1, wt2) = (make_chain_ws(&sb, "wt1", &src, Some(past)), make_chain_ws(&sb, "wt2", &src, Some(past)));
    let out1 = run_forge(&sb, &store, &wt1, &["build"], mode_env);
    assert!(out1.status.success(), "wt1 failed:\n{}", stderr(&out1));
    let wt1_prof = wt1.join("target/debug");
    let rlibs = collect_ext(&wt1_prof, "rlib");
    assert!(rlibs.len() >= 2);
    let inodes = store_blob_inodes(&store);
    let mut rlib_info = BTreeMap::new();
    for (rel, p) in &rlibs {
        let md = fs::symlink_metadata(p).unwrap();
        assert!(inodes.contains_key(&(md.dev(), md.ino())) && md.nlink() == 2 && (md.permissions().mode() & 0o777) == 0o444);
        rlib_info.insert(rel.clone(), (md.dev(), md.ino(), md.modified().unwrap()));
    }
    for p in collect_ext(&wt1_prof, "rmeta").into_values() {
        let md = fs::symlink_metadata(&p).unwrap();
        assert!(!inodes.contains_key(&(md.dev(), md.ino())) && (md.permissions().mode() & 0o777) == 0o644);
    }
    let bin_md = fs::symlink_metadata(wt1_prof.join("app")).unwrap();
    assert!(!inodes.contains_key(&(bin_md.dev(), bin_md.ino())) && (bin_md.permissions().mode() & 0o777) == 0o755);
    let ltos = collect_ext(&wt1_prof, "forge-lto");
    for p in ltos.values() {
        let md = fs::symlink_metadata(p).unwrap();
        assert!(inodes.contains_key(&(md.dev(), md.ino())) && md.nlink() == 2 && (md.permissions().mode() & 0o777) == 0o444);
    }

    // wt2 and late wt3 (sources newer than store blobs) share the 0444 inode without mutating mtime.
    std::thread::sleep(Duration::from_millis(1100));
    let wt3 = make_chain_ws(&sb, "wt3", &src, None);
    for (wt, nlink) in [(&wt2, 3u64), (&wt3, 4u64)] {
        let out = run_forge(&sb, &store, wt, &["build"], mode_env);
        let err = stderr(&out);
        assert!(out.status.success() && err.contains("forge:   hit corelib") && err.contains("forge:   hit midlib"), "{err}");
        let prof = wt.join("target/debug");
        for (rel, &(dev, ino, mtime)) in &rlib_info {
            let md = fs::symlink_metadata(prof.join(rel)).unwrap();
            assert_eq!((md.dev(), md.ino(), md.nlink(), md.permissions().mode() & 0o777, md.modified().unwrap()), (dev, ino, nlink, 0o444, mtime));
        }
        for (rel, p1) in &ltos {
            let (m1, m2) = (fs::symlink_metadata(p1).unwrap(), fs::symlink_metadata(prof.join(rel)).unwrap());
            assert_eq!((m2.dev(), m2.ino(), m2.nlink()), (m1.dev(), m1.ino(), nlink));
        }
    }

    // Real disk dedup (`du -skc`), warm Fresh rebuilds, plain `cargo build`, and `copy` mode tamper isolation.
    let dirs = [wt1.join("target"), wt2.join("target"), wt3.join("target"), store.clone()];
    let refs: Vec<&Path> = dirs.iter().map(PathBuf::as_path).collect();
    assert!(du_kb(&["-skc"], &refs) < refs.iter().map(|p| du_kb(&["-sk"], &[p])).sum::<u64>());
    for wt in [&wt1, &wt2, &wt3] {
        let warm = run_forge(&sb, &store, wt, &["build", "-v"], mode_env);
        assert!(warm.status.success() && !stderr(&warm).contains("Compiling ") && stderr(&warm).contains("Fresh app"));
    }
    assert!(run_cargo(&wt2, &["build"]).status.success());
    let plain2 = run_cargo(&wt2, &["build", "-v"]);
    assert!(plain2.status.success() && !stderr(&plain2).contains("Compiling "));

    let wt4 = make_chain_ws(&sb, "wt4", &src, Some(past));
    let out4 = run_forge(&sb, &store, &wt4, &["build"], &[("FORGE_STORE_LINK_MODE", "copy")]);
    assert!(out4.status.success() && stderr(&out4).contains("forge:   hit corelib"), "{}", stderr(&out4));
    for (rel, &(dev, ino, _)) in &rlib_info {
        let p4 = wt4.join("target/debug").join(rel);
        let md4 = fs::symlink_metadata(&p4).unwrap();
        assert_ne!((md4.dev(), md4.ino()), (dev, ino));
        assert_eq!((md4.nlink(), md4.permissions().mode() & 0o777), (1, 0o644));
        fs::write(&p4, b"tampered-local-copy").unwrap();
    }
    assert_eq!(run_bin(&wt1_prof.join("app")), run_bin(&wt3.join("target/debug/app")));
    assert_verify_clean(&sb, &store, &wt1, mode_env);
}

#[test]
fn exec_0555_hardlink_vs_auto_mode_and_user_bin_guard() {
    if running_as_root() { return; }
    let (sb, auto_store) = new_sandbox("exec-0555");
    let hl_store = sb.join("store-hl");
    let dylib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let proc_macros = |prof: &Path| -> BTreeMap<PathBuf, PathBuf> {
        collect_ext(prof, dylib_ext).into_iter().filter(|(r, _)| r.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("libmymacro-"))).collect()
    };

    // 1. `auto` mode keeps build scripts & proc-macros writable 0755 for plain `cargo check`/`build`.
    let auto_env = [("FORGE_STORE_LINK_MODE", "auto")];
    let (wt_a1, wt_a2) = (make_full_ws(&sb, "auto1", None), make_full_ws(&sb, "auto2", None));
    assert!(run_forge(&sb, &auto_store, &wt_a1, &["build", "--release"], &auto_env).status.success());
    let out_a2 = run_forge(&sb, &auto_store, &wt_a2, &["build", "--release"], &auto_env);
    assert!(out_a2.status.success() && stderr(&out_a2).contains("forge:   hit mymacro") && stderr(&out_a2).contains("forge:   hit build_script_build"));
    let auto_inodes = store_blob_inodes(&auto_store);
    for wt in [&wt_a1, &wt_a2] {
        let prof = wt.join("target/release");
        for p in collect_build_scripts(&prof).into_values().chain(proc_macros(&prof).into_values()) {
            let md = fs::symlink_metadata(&p).unwrap();
            assert!(!auto_inodes.contains_key(&(md.dev(), md.ino())) && (md.permissions().mode() & 0o777) == 0o755);
        }
        assert!(run_cargo(wt, &["check", "--release"]).status.success() && run_cargo(wt, &["build", "--release"]).status.success());
    }

    // 2. Explicit `hardlink` mode shares 0555 build scripts & proc-macros; user bins (`app`, `build_script_tool`) stay 0755 unshared.
    let wt1 = make_full_ws(&sb, "wt1", Some(SystemTime::now() - Duration::from_secs(120)));
    assert!(run_forge(&sb, &hl_store, &wt1, &["build", "--release"], HL_ENV).status.success());
    let prof1 = wt1.join("target/release");
    let inodes = store_blob_inodes(&hl_store);
    let real_bs = |prof: &Path| -> BTreeMap<PathBuf, PathBuf> {
        collect_build_scripts(prof).into_iter().filter(|(r, _)| !r.to_string_lossy().contains("build_script_tool")).collect()
    };
    let mut exec_info = BTreeMap::new();
    for (rel, p) in real_bs(&prof1).into_iter().chain(proc_macros(&prof1)) {
        let md = fs::symlink_metadata(&p).unwrap();
        assert!(inodes.contains_key(&(md.dev(), md.ino())) && md.nlink() >= 2 && (md.permissions().mode() & 0o777) == 0o555);
        exec_info.insert(rel, (md.dev(), md.ino(), md.modified().unwrap()));
    }
    assert!(exec_info.len() >= 3);

    std::thread::sleep(Duration::from_millis(1100));
    let wt2 = make_full_ws(&sb, "wt2", None);
    let out2 = run_forge(&sb, &hl_store, &wt2, &["build", "--release"], HL_ENV);
    assert!(out2.status.success() && stderr(&out2).contains("forge:   hit mymacro") && stderr(&out2).contains("forge:   hit build_script_build"));
    let prof2 = wt2.join("target/release");
    for (rel, &(dev, ino, mtime)) in &exec_info {
        let md = fs::symlink_metadata(prof2.join(rel)).unwrap();
        assert_eq!((md.dev(), md.ino(), md.permissions().mode() & 0o777, md.modified().unwrap()), (dev, ino, 0o555, mtime));
        assert!(md.nlink() >= 3);
    }
    let inodes_after = store_blob_inodes(&hl_store);
    for bin in ["app", "build_script_tool"] {
        let (m1, m2) = (fs::symlink_metadata(prof1.join(bin)).unwrap(), fs::symlink_metadata(prof2.join(bin)).unwrap());
        assert!(!inodes_after.contains_key(&(m1.dev(), m1.ino())) && !inodes_after.contains_key(&(m2.dev(), m2.ino())) && (m1.dev(), m1.ino()) != (m2.dev(), m2.ino()));
        assert_eq!((m1.permissions().mode() & 0o777, m2.permissions().mode() & 0o777), (0o755, 0o755));
    }
    assert_eq!(run_bin(&prof2.join("build_script_tool")), "user-tool-ok");
    for wt in [&wt1, &wt2] {
        let warm = run_forge(&sb, &hl_store, wt, &["build", "--release", "-v"], HL_ENV);
        assert!(warm.status.success() && !stderr(&warm).contains("Compiling "));
    }

    // 3. Edit + two-step revert rebuilds cleanly without mutating wt1 or store.
    std::thread::sleep(Duration::from_millis(1100));
    fs::write(wt2.join("crates/app/build.rs"), "fn main() { println!(\"cargo:rustc-env=APP_FROM_BUILD=888\"); }\n").unwrap();
    fs::write(wt2.join("crates/helper/src/lib.rs"), "pub fn base_value() -> u64 { 50 }\n").unwrap();
    assert!(run_forge(&sb, &hl_store, &wt2, &["build", "--release"], HL_ENV).status.success());
    assert_eq!(run_bin(&prof2.join("app")), "macro=52,core_bs=150,app_bs=888");
    std::thread::sleep(Duration::from_millis(1100));
    fs::write(wt2.join("crates/helper/src/lib.rs"), "pub fn base_value() -> u64 { 40 }\n").unwrap();
    assert!(run_forge(&sb, &hl_store, &wt2, &["build", "--release", "-p", "helper"], HL_ENV).status.success());
    assert!(run_forge(&sb, &hl_store, &wt2, &["build", "--release", "-p", "app"], HL_ENV).status.success());
    assert_eq!((run_bin(&prof2.join("app")), run_bin(&prof1.join("app"))), ("macro=42,core_bs=140,app_bs=888".into(), "macro=42,core_bs=140,app_bs=777".into()));
    assert_verify_clean(&sb, &hl_store, &wt1, HL_ENV);
}

#[test]
fn split_build_after_cargo_clean_preserves_freshness() {
    if running_as_root() { return; }
    let (sb, store) = new_sandbox("clean-split");
    let host = stdout(&Command::new(toolchain_rustc()).arg("-vV").output().unwrap()).lines().find_map(|l| l.strip_prefix("host: ")).unwrap().trim().to_string();
    let past = SystemTime::now() - Duration::from_secs(120);
    let val_src = |v: u64| format!("#[inline(never)]\npub fn checksum(_: u64) -> u64 {{ {v} }}\n");

    // Part A: library split-build after `cargo clean -p corelib` (default target + `--target host-tuple`).
    let lib_cases: [(&str, &[&str], PathBuf); 2] = [
        ("def", &[], PathBuf::from("target/release/app")),
        ("host", &["--target", "host-tuple"], PathBuf::from(format!("target/{host}/release/app"))),
    ];
    for (tag, extra, rel_bin) in lib_cases {
        let args = |base: &[&'static str], tail: &[&'static str]| [base, extra, tail].concat();
        let wt2 = make_chain_ws(&sb, &format!("{tag}-wt2"), &val_src(50), Some(past));
        assert!(run_forge(&sb, &store, &wt2, &args(&["build", "--release"], &[]), HL_ENV).status.success());
        std::thread::sleep(Duration::from_millis(1100));
        let wt1 = make_chain_ws(&sb, &format!("{tag}-wt1"), &val_src(40), None);
        assert!(run_forge(&sb, &store, &wt1, &args(&["build", "--release"], &[]), HL_ENV).status.success());
        assert_eq!(run_bin(&wt1.join(&rel_bin)), (40u64 ^ 0x55aa).to_string());
        std::thread::sleep(Duration::from_millis(1100));
        fs::write(wt1.join("crates/corelib/src/lib.rs"), val_src(50)).unwrap();
        assert!(run_cargo(&wt1, &args(&["clean", "--release"], &["-p", "corelib"])).status.success());
        let bc = run_forge(&sb, &store, &wt1, &args(&["build", "--release"], &["-p", "corelib"]), HL_ENV);
        assert!(bc.status.success() && stderr(&bc).contains("forge:   hit corelib"), "{tag}: {}", stderr(&bc));
        assert!(run_forge(&sb, &store, &wt1, &args(&["build", "--release"], &["-p", "app"]), HL_ENV).status.success());
        assert_eq!(run_bin(&wt1.join(&rel_bin)), (50u64 ^ 0x55aa).to_string(), "{tag}: stale binary");
    }

    // Part B: proc-macro split-build after `cargo clean -p mymacro` (Case B miss and cache hit).
    let make_pm_ws = |name: &str, val: u64, ts: Option<SystemTime>| {
        let ws = format!("{WS_TOML}[profile.release.build-override]\nopt-level = 3\n");
        let (pm_t, u_t, a_t) = (pkg("mymacro", "[lib]\nproc-macro = true\n"), pkg("user", "[dependencies]\nmymacro = { path = \"../mymacro\" }\n"), pkg("app", "[dependencies]\nuser = { path = \"../user\" }\n"));
        let pm_s = format!("use proc_macro::TokenStream;\n#[proc_macro]\npub fn answer(_: TokenStream) -> TokenStream {{ \"{val}u64\".parse().unwrap() }}\n");
        write_ws(&sb, name, &[
            ("Cargo.toml", &ws), ("crates/mymacro/Cargo.toml", &pm_t), ("crates/mymacro/src/lib.rs", &pm_s),
            ("crates/user/Cargo.toml", &u_t), ("crates/user/src/lib.rs", "#[inline(never)]\npub fn answer() -> u64 { mymacro::answer!() }\n"),
            ("crates/app/Cargo.toml", &a_t), ("crates/app/src/main.rs", "fn main() { println!(\"{}\", user::answer()); }\n"),
        ], ts)
    };
    assert!(run_forge(&sb, &store, &make_pm_ws("pm-seed", 43, Some(past)), &["build", "--release"], HL_ENV).status.success());
    for (tag, force_miss) in [("pm-miss", true), ("pm-hit", false)] {
        std::thread::sleep(Duration::from_millis(1100));
        let wt = make_pm_ws(tag, 42, None);
        assert!(run_forge(&sb, &store, &wt, &["build", "--release"], HL_ENV).status.success() && run_bin(&wt.join("target/release/app")) == "42");
        std::thread::sleep(Duration::from_millis(1100));
        if force_miss { fs::write(wt.join("crates/mymacro/Cargo.toml"), pkg("mymacro", "description = \"miss\"\n[lib]\nproc-macro = true\n")).unwrap(); }
        fs::write(wt.join("crates/mymacro/src/lib.rs"), "use proc_macro::TokenStream;\n#[proc_macro]\npub fn answer(_: TokenStream) -> TokenStream { \"43u64\".parse().unwrap() }\n").unwrap();
        assert!(run_cargo(&wt, &["clean", "--release", "-p", "mymacro"]).status.success());
        let bm = run_forge(&sb, &store, &wt, &["build", "--release", "-p", "mymacro"], HL_ENV);
        assert!(bm.status.success() && stderr(&bm).contains("forge:   hit mymacro") != force_miss);
        assert!(run_forge(&sb, &store, &wt, &["build", "--release", "-p", "app"], HL_ENV).status.success());
        assert_eq!(run_bin(&wt.join("target/release/app")), "43", "{tag}: stale binary");
    }
}

#[test]
fn cold_zstd_compression_skips_active_hardlinks_and_promotes_on_hit() {
    if running_as_root() { return; }
    let (sb, store) = new_sandbox("cold-zstd-e2e");
    let mode_env: &[(&str, &str)] = if supports_reflink(sb.path()) { HL_ENV } else { &[] };
    let past = SystemTime::now() - Duration::from_secs(120);
    let mut src = String::new();
    for i in 0..256u64 { src.push_str(&format!("#[inline(never)]\npub fn h_{i}(x: u64) -> u64 {{ x.wrapping_mul(3).wrapping_add({i}) ^ 0x55aa }}\n")); }
    src.push_str("#[inline(never)]\npub fn checksum(mut a: u64) -> u64 {\n");
    for i in 0..256u64 { src.push_str(&format!("    a = a.wrapping_add(h_{i}(a));\n")); }
    src.push_str("    a\n}\n");

    let [wt1, wt2, wt3] = ["wt1", "wt2", "wt3"].map(|n| make_chain_ws(&sb, n, &src, Some(past)));
    assert!(run_forge(&sb, &store, &wt1, &["build"], mode_env).status.success());
    let inodes = store_blob_inodes(&store);
    let rlib_blobs: Vec<PathBuf> = collect_ext(&wt1.join("target/debug"), "rlib").into_values().map(|p| {
        let md = fs::symlink_metadata(&p).unwrap();
        assert_eq!(md.nlink(), 2);
        inodes[&(md.dev(), md.ino())].clone()
    }).collect();
    assert!(rlib_blobs.len() >= 2);

    fn age_dir(dir: &Path, ts: SystemTime) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = entry.path();
            let Ok(md) = fs::symlink_metadata(&p) else { continue };
            if md.is_dir() {
                age_dir(&p, ts);
            } else if md.is_file() {
                let m = md.permissions().mode() & 0o777;
                if m & 0o200 == 0 { fs::set_permissions(&p, fs::Permissions::from_mode(m | 0o200)).unwrap(); }
                fs::File::options().write(true).open(&p).unwrap().set_modified(ts).unwrap();
                if m & 0o200 == 0 { fs::set_permissions(&p, fs::Permissions::from_mode(m)).unwrap(); }
            }
        }
    }
    let cold = SystemTime::now() - Duration::from_secs(48 * 3600);
    for sub in ["v2/units", "v2/blobs"] { age_dir(&store.join(sub), cold); }

    let zst_of = |b: &Path| b.with_file_name(format!("{}.zst", b.file_name().unwrap().to_str().unwrap()));
    assert!(run_forge(&sb, &store, &wt1, &["store", "gc"], mode_env).status.success());
    for b in &rlib_blobs { assert!(b.is_file() && fs::symlink_metadata(b).unwrap().nlink() == 2 && !zst_of(b).exists()); }
    fs::remove_dir_all(wt1.join("target")).unwrap();
    let gc2 = run_forge(&sb, &store, &wt2, &["store", "gc"], mode_env);
    assert!(gc2.status.success() && stdout(&gc2).contains("compressed ") && rlib_blobs.iter().any(|b| zst_of(b).is_file() && !b.exists()));
    assert!(stdout(&run_forge(&sb, &store, &wt2, &["store", "status"], mode_env)).contains("compressed"));
    assert_verify_clean(&sb, &store, &wt2, mode_env);

    for (wt, nlink) in [(&wt2, 2u64), (&wt3, 3u64)] {
        let out = run_forge(&sb, &store, wt, &["build"], mode_env);
        assert!(out.status.success() && stderr(&out).contains("forge:   hit corelib"), "{}", stderr(&out));
        for b in &rlib_blobs {
            let md = fs::symlink_metadata(b).unwrap();
            assert!(b.is_file() && !zst_of(b).exists() && md.nlink() == nlink && (md.permissions().mode() & 0o777) == 0o444);
        }
    }
    assert_verify_clean(&sb, &store, &wt3, mode_env);
}
