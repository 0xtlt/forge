//! Cross-toolchain isolation when `rustc` / `cargo` are reached through a
//! proxy or version-manager shim at a constant path and inode (issue #1292).
//!
//! Verifies that:
//! - Switching toolchains across worktrees (`rust-toolchain.toml`), bumping
//!   `rust-toolchain.toml` in place, or changing `RUSTUP_TOOLCHAIN` never
//!   returns a stale `rustc -vV` from `$FORGE_HOME/cache`.
//! - `__FORGE_RUSTC_ID`, `__FORGE_RUSTC_COMMIT`, and `FORGE_STORE` keys
//!   diverge cleanly across toolchains so units compiled by one toolchain are
//!   never restored into another toolchain's build.
//! - `forge -Z unstable-options -C <dir>` probes shims in `<dir>`, not in the
//!   caller's working directory.
#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

fn real_cargo() -> PathBuf {
    PathBuf::from(env!("CARGO"))
}

fn real_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = real_cargo().with_file_name("rustc");
    if sibling.is_file() { sibling } else { PathBuf::from("rustc") }
}

/// Resolves the host's direct `<sysroot>/bin/rustc` and `<sysroot>/bin/cargo`
/// binaries (never a rustup proxy) so tests can verify shim unwrapping.
fn direct_real_toolchain() -> (PathBuf, PathBuf) {
    let rustc = real_rustc();
    let out = Command::new(&rustc).args(["--print", "sysroot"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let sysroot = PathBuf::from(String::from_utf8(out.stdout).unwrap().trim());
    let direct_rustc = sysroot.join("bin/rustc");
    let direct_cargo = sysroot.join("bin/cargo");
    assert!(direct_rustc.is_file(), "expected direct rustc at {}", direct_rustc.display());
    let cargo = if direct_cargo.is_file() { direct_cargo } else { real_cargo() };
    (cargo, direct_rustc)
}

/// Exact pre-fix `v2` `tool_cache` filename (`forge store v2 tool version`)
/// for `tool`, matching how older Forge releases keyed `$FORGE_HOME/cache/`.
fn legacy_v2_tool_cache_name(tool: &Path, name: &str) -> String {
    use std::os::unix::fs::MetadataExt;
    let md = fs::metadata(tool).unwrap();
    let mut h = blake3::Hasher::new_derive_key("forge store v2 tool version");
    let mut field = |data: &[u8]| {
        h.update(&(data.len() as u64).to_le_bytes());
        h.update(data);
    };
    field(tool.as_os_str().as_encoded_bytes());
    field(format!("{} {:?} {:?}", md.len(), md.modified().ok(), md.permissions()).as_bytes());
    field(format!("{} {} {}.{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()).as_bytes());
    format!("{name}-{}", &h.finalize().to_hex()[..24])
}

struct Sandbox {
    dir: PathBuf,
    shim_cargo: PathBuf,
    shim_rustc: PathBuf,
    log: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-cross-tc-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        let log = dir.join("invocations.log");
        let shim_cargo = dir.join("shims/cargo");
        let shim_rustc = dir.join("shims/rustc");

        let real_cargo = real_cargo();
        let real_rustc = real_rustc();

        common::write_executable(
            &shim_cargo,
            &format!("#!/bin/sh\nexec {real_cargo:?} \"$@\"\n"),
        );

        // Constant-path, constant-inode shim that mimics a rustup proxy or
        // mise/asdf shim: selects the reported rustc version from
        // `RUSTUP_TOOLCHAIN` or the nearest ancestor `rust-toolchain.toml`.
        common::write_executable(
            &shim_rustc,
            &format!(
                r#"#!/bin/sh
set -eu
resolve_channel() {{
    if [ -n "${{RUSTUP_TOOLCHAIN:-}}" ]; then
        printf '%s' "$RUSTUP_TOOLCHAIN"
        return
    fi
    d="$PWD"
    while :; do
        if [ -f "$d/rust-toolchain.toml" ]; then
            sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$d/rust-toolchain.toml" | head -n 1
            return
        fi
        if [ -f "$d/rust-toolchain" ]; then
            head -n 1 "$d/rust-toolchain" | tr -d '[:space:]'
            return
        fi
        parent=$(dirname "$d")
        if [ "$parent" = "$d" ]; then
            printf '1.99.1'
            return
        fi
        d="$parent"
    done
}}
ch=$(resolve_channel)
case "$ch" in
    1.100.1*)
        rel="1.100.1"
        short="222222222"
        full="2222222222222222222222222222222222222222"
        date="2026-11-25"
        ;;
    *)
        rel="1.99.1"
        short="111111111"
        full="1111111111111111111111111111111111111111"
        date="2026-10-01"
        ;;
esac
if [ "$#" -eq 1 ] && [ "$1" = "-vV" ]; then
    {real_rustc:?} -vV | awk -v rel="$rel" -v short="$short" -v full="$full" -v date="$date" '
        NR == 1 {{ print "rustc " rel " (" short " " date ")"; next }}
        /^commit-hash: / {{ print "commit-hash: " full; next }}
        /^commit-date: / {{ print "commit-date: " date; next }}
        /^release: / {{ print "release: " rel; next }}
        {{ print }}
    '
    exit 0
fi
if [ -n "${{__FORGE_RUSTC_ID:-}}" ]; then
    printf 'ch=%s commit=%s id=%s\n' "$ch" "${{__FORGE_RUSTC_COMMIT:-}}" "${{__FORGE_RUSTC_ID:-}}" >> {log:?}
fi
exec {real_rustc:?} "$@"
"#
            ),
        );

        Sandbox { dir, shim_cargo, shim_rustc, log }
    }

    fn create_worktree(&self, name: &str, channel: Option<&str>) -> PathBuf {
        let wt = self.dir.join(name);
        fs::create_dir_all(wt.join("src")).unwrap();
        fs::write(
            wt.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            wt.join("src/lib.rs"),
            "pub fn answer() -> u32 { 42 }\n",
        )
        .unwrap();
        if let Some(ch) = channel {
            fs::write(
                wt.join("rust-toolchain.toml"),
                format!("[toolchain]\nchannel = \"{ch}\"\n"),
            )
            .unwrap();
        }
        wt
    }

    fn forge(&self, cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let _ = fs::remove_file(&self.log);
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI")
            .current_dir(cwd)
            .args(args)
            .env("FORGE_CARGO", &self.shim_cargo)
            .env("FORGE_RUSTC", &self.shim_rustc)
            .env("FORGE_HOME", self.dir.join("forge-home"))
            .env("FORGE_STORE", self.dir.join("forge-store"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("FORGE_VERBOSE", "1")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn last_rustc_env(&self) -> (String, String) {
        let text = fs::read_to_string(&self.log).unwrap_or_default();
        let line = text.lines().next().expect("expected at least one wrapped rustc invocation");
        let commit = line
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix("commit="))
            .unwrap()
            .to_owned();
        let id = line
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix("id="))
            .unwrap()
            .to_owned();
        (commit, id)
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn shim_does_not_reuse_stale_tool_cache_or_store_across_worktrees_and_bumps() {
    let sb = Sandbox::new("worktrees");
    let wt_199 = sb.create_worktree("wt-199", Some("1.99.1"));
    let wt_1100 = sb.create_worktree("wt-1100", Some("1.100.1"));

    // 1. Cold build in wt-199 (1.99.1): populates the shared store.
    let out1 = sb.forge(&wt_199, &["build", "--llvm", "--offline"], &[]);
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "{stderr1}");
    assert!(stderr1.contains("miss demo ") && stderr1.contains("stored"), "{stderr1}");
    let (commit_199, id_199) = sb.last_rustc_env();
    assert_eq!(commit_199, "1111111111111111111111111111111111111111");

    // 2. Cold build in wt-1100 (1.100.1) through the exact same shim path/inode:
    //    must NOT see stale 1.99.1 metadata and must NOT restore wt-199's unit.
    let out2 = sb.forge(&wt_1100, &["build", "--llvm", "--offline"], &[]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "{stderr2}");
    assert!(stderr2.contains("miss demo ") && stderr2.contains("stored"), "cross-toolchain store hit must not occur:\n{stderr2}");
    assert!(!stderr2.contains("hit demo "), "must not restore 1.99.1 unit into 1.100.1 build:\n{stderr2}");
    let (commit_1100, id_1100) = sb.last_rustc_env();
    assert_eq!(commit_1100, "2222222222222222222222222222222222222222");
    assert_ne!(id_199, id_1100, "__FORGE_RUSTC_ID must diverge across toolchains");

    // 3. In-place bump of wt-199's rust-toolchain.toml from 1.99.1 to 1.100.1:
    //    after cleaning target/, wt-199 must resolve 1.100.1 and hit wt-1100's store unit.
    fs::write(
        wt_199.join("rust-toolchain.toml"),
        "[toolchain]\nchannel = \"1.100.1\"\n",
    )
    .unwrap();
    fs::remove_dir_all(wt_199.join("target")).unwrap();
    let out3 = sb.forge(&wt_199, &["build", "--llvm", "--offline"], &[]);
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "{stderr3}");
    assert!(stderr3.contains("hit demo "), "bumped worktree should reuse 1.100.1 store unit:\n{stderr3}");
}

#[test]
fn shim_respects_rustup_toolchain_env_switches_without_stale_cache() {
    let sb = Sandbox::new("env-switch");
    let wt = sb.create_worktree("wt", None);

    let out1 = sb.forge(&wt, &["build", "--llvm", "--offline"], &[("RUSTUP_TOOLCHAIN", "1.99.1")]);
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "{stderr1}");
    let (commit_199, id_199) = sb.last_rustc_env();
    assert_eq!(commit_199, "1111111111111111111111111111111111111111");

    fs::remove_dir_all(wt.join("target")).unwrap();
    let out2 = sb.forge(&wt, &["build", "--llvm", "--offline"], &[("RUSTUP_TOOLCHAIN", "1.100.1")]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "{stderr2}");
    assert!(stderr2.contains("miss demo "), "must not hit 1.99.1 store entry under RUSTUP_TOOLCHAIN=1.100.1:\n{stderr2}");
    let (commit_1100, id_1100) = sb.last_rustc_env();
    assert_eq!(commit_1100, "2222222222222222222222222222222222222222");
    assert_ne!(id_199, id_1100);

    // Switching back to 1.99.1 cleanly hits the original 1.99.1 store entry.
    fs::remove_dir_all(wt.join("target")).unwrap();
    let out3 = sb.forge(&wt, &["build", "--llvm", "--offline"], &[("RUSTUP_TOOLCHAIN", "1.99.1")]);
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "{stderr3}");
    assert!(stderr3.contains("hit demo "), "switching back to 1.99.1 should hit 1.99.1 store entry:\n{stderr3}");
}

#[test]
fn forge_dash_c_probes_shim_in_target_directory() {
    let sb = Sandbox::new("dash-c");
    let wt_199 = sb.create_worktree("wt-199", Some("1.99.1"));
    let wt_1100 = sb.create_worktree("wt-1100", Some("1.100.1"));

    // Run from wt-199, targeting wt-1100 via Cargo's `-C <dir>`.
    let out = sb.forge(
        &wt_199,
        &["-Z", "unstable-options", "-C", wt_1100.to_str().unwrap(), "build", "--llvm", "--offline"],
        &[],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    // Skip gracefully if the host cargo does not support `-Z unstable-options -C`.
    if !out.status.success()
        && (stderr.contains("only accepted on the nightly channel")
            || stderr.contains("the `-C` flag is unstable"))
    {
        return;
    }
    assert!(out.status.success(), "{stderr}");
    let (commit, _) = sb.last_rustc_env();
    assert_eq!(
        commit,
        "2222222222222222222222222222222222222222",
        "forge -C <dir> must probe shims inside <dir>, not caller cwd"
    );
}

#[test]
fn stale_legacy_tool_cache_entry_cannot_poison_shim_build() {
    let sb = Sandbox::new("legacy-cache");
    let wt_1100 = sb.create_worktree("wt-1100", Some("1.100.1"));

    // Pre-populate `$FORGE_HOME/cache/` with a stale pre-fix `v2` `rustc-*`
    // entry keyed identically to older Forge releases for `sb.shim_rustc` and
    // claiming 1.99.1. Because proxies and shims now bypass `tool_cache` (and
    // direct binaries moved to the v3 cache domain), the build must ignore it
    // and resolve 1.100.1 live.
    let cache_dir = sb.dir.join("forge-home/cache");
    fs::create_dir_all(&cache_dir).unwrap();
    let legacy_name = legacy_v2_tool_cache_name(&sb.shim_rustc, "rustc");
    let stale_vv = "rustc 1.99.1 (111111111 2026-10-01)\nbinary: rustc\ncommit-hash: 1111111111111111111111111111111111111111\ncommit-date: 2026-10-01\nhost: x\nrelease: 1.99.1\n";
    fs::write(cache_dir.join(&legacy_name), stale_vv).unwrap();

    let out = sb.forge(&wt_1100, &["build", "--llvm", "--offline"], &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let (commit, _) = sb.last_rustc_env();
    assert_eq!(commit, "2222222222222222222222222222222222222222");

    // Verify the shim's mocked version was never written into `tool_cache`
    // (only direct toolchain binaries may populate `rustc-*` cache entries),
    // and that switching to another worktree still resolves its own toolchain.
    for entry in fs::read_dir(&cache_dir).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("rustc-") && name != legacy_name {
            let content = fs::read_to_string(entry.path()).unwrap_or_default();
            assert!(
                !content.contains("2222222222222222222222222222222222222222"),
                "shim output must not be written to tool_cache ({name}):\n{content}"
            );
        }
    }
    let wt_199 = sb.create_worktree("wt-199", Some("1.99.1"));
    let out2 = sb.forge(&wt_199, &["build", "--llvm", "--offline"], &[]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "{stderr2}");
    let (commit2, _) = sb.last_rustc_env();
    assert_eq!(commit2, "1111111111111111111111111111111111111111");
}

fn clean_forge_cmd(cwd: &Path, home: &Path, store: &Path, cargo: &Path, rustc: &Path) -> Command {
    let mut cmd = Command::new(FORGE);
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy().into_owned();
        let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
        if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
            cmd.env_remove(name);
        }
    }
    cmd.env_remove("CI")
        .current_dir(cwd)
        .env("FORGE_CARGO", cargo)
        .env("FORGE_RUSTC", rustc)
        .env("FORGE_HOME", home)
        .env("FORGE_STORE", store)
        .env("FORGE_NATIVE_CACHE", "0")
        .env("FORGE_VERBOSE", "1")
        .env("CARGO_NET_OFFLINE", "true");
    cmd
}

fn write_external_dep_workspace(root: &Path) -> PathBuf {
    // External path dep 1: explicitly pins toolchain-a.
    let ext_pinned = root.join("ext_pinned");
    fs::create_dir_all(ext_pinned.join("src")).unwrap();
    fs::write(
        ext_pinned.join("Cargo.toml"),
        "[package]\nname = \"ext_pinned\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ext_pinned.join("src/lib.rs"), "pub fn a() -> u32 { 20 }\n").unwrap();
    fs::write(
        ext_pinned.join("rust-toolchain.toml"),
        "[toolchain]\nchannel = \"toolchain-a\"\n",
    )
    .unwrap();

    // External path dep 2: has no rust-toolchain.toml (falls back to default toolchain-a).
    let ext_default = root.join("ext_default");
    fs::create_dir_all(ext_default.join("src")).unwrap();
    fs::write(
        ext_default.join("Cargo.toml"),
        "[package]\nname = \"ext_default\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ext_default.join("src/lib.rs"), "pub fn b() -> u32 { 22 }\n").unwrap();

    // Worktree pinned to toolchain-b depending on both external path deps.
    let wt = root.join("wt-b");
    fs::create_dir_all(wt.join("src")).unwrap();
    fs::write(
        wt.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\next_pinned = { path = \"../ext_pinned\" }\next_default = { path = \"../ext_default\" }\n",
    )
    .unwrap();
    fs::write(wt.join("src/lib.rs"), "pub fn total() -> u32 { ext_pinned::a() + ext_default::b() }\n").unwrap();
    fs::write(
        wt.join("rust-toolchain.toml"),
        "[toolchain]\nchannel = \"toolchain-b\"\n",
    )
    .unwrap();
    wt
}

/// Regression test for cwd-dependent shims (mise/asdf/rtx/volta/proto) when
/// compiling path dependencies outside the worktree: Forge must unwrap the
/// shim via `--print sysroot` in the worktree directory so Cargo invokes the
/// direct toolchain-b binary for external dependencies rather than re-running
/// the shim inside each dependency's `cwd` (which would pick toolchain-a).
#[test]
fn cwd_dependent_shim_unwraps_for_external_path_dependency() {
    let dir = std::env::temp_dir().join(format!("forge-cross-tc-{}-ext-dep-shim", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dir = dir.canonicalize().unwrap();

    let (direct_cargo, direct_rustc) = direct_real_toolchain();
    let wt = write_external_dep_workspace(&dir);

    let poison_log = dir.join("poison.log");
    let compile_via_shim_log = dir.join("compile-via-shim.log");
    let shim_cargo = dir.join("shims/cargo");
    let shim_rustc = dir.join("shims/rustc");

    common::write_executable(
        &shim_cargo,
        &format!("#!/bin/sh\nexec {direct_cargo:?} \"$@\"\n"),
    );

    // Faithful cwd-dependent shim:
    // - Inside wt-b (`toolchain-b`): dispatches to the real direct toolchain-b.
    // - Outside wt-b (`ext_pinned`, `ext_default`, `/`): picks `toolchain-a`
    //   and records a poison entry if ever executed there.
    common::write_executable(
        &shim_rustc,
        &format!(
            r#"#!/bin/sh
set -eu
resolve_channel() {{
    d="$PWD"
    while :; do
        if [ -f "$d/rust-toolchain.toml" ]; then
            sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$d/rust-toolchain.toml" | head -n 1
            return
        fi
        parent=$(dirname "$d")
        if [ "$parent" = "$d" ]; then
            printf 'toolchain-a'
            return
        fi
        d="$parent"
    done
}}
ch=$(resolve_channel)
if [ "$ch" != "toolchain-b" ]; then
    printf 'WRONG_TOOLCHAIN ch=%s pwd=%s args=%s\n' "$ch" "$PWD" "$*" >> {poison:?}
    exit 42
fi
for arg in "$@"; do
    if [ "$arg" = "--crate-name" ]; then
        printf 'COMPILE_VIA_SHIM pwd=%s args=%s\n' "$PWD" "$*" >> {compile_log:?}
        break
    fi
done
exec {direct_rustc:?} "$@"
"#,
            poison = poison_log,
            compile_log = compile_via_shim_log,
            direct_rustc = direct_rustc,
        ),
    );

    let home = dir.join("forge-home");
    let store = dir.join("forge-store");

    // 1. Cold build through the cwd-dependent shim in `wt-b`.
    let out1 = clean_forge_cmd(&wt, &home, &store, &shim_cargo, &shim_rustc)
        .args(["build", "--llvm", "--offline"])
        .output()
        .unwrap();
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "shim build failed:\n{stderr1}");
    assert!(
        !poison_log.exists(),
        "shim must never resolve toolchain-a inside external dep cwd:\n{}",
        fs::read_to_string(&poison_log).unwrap_or_default()
    );
    assert!(
        !compile_via_shim_log.exists(),
        "expected shim to unwrap to direct rustc before compiling:\n{}",
        fs::read_to_string(&compile_via_shim_log).unwrap_or_default()
    );

    // 2. Clean target/ and rebuild using direct toolchain-b directly: every
    //    crate (including external path deps) must hit the exact store entries
    //    produced by the unwrapped shim build (proving identical __FORGE_RUSTC_ID).
    fs::remove_dir_all(wt.join("target")).unwrap();
    let out2 = clean_forge_cmd(&wt, &home, &store, &direct_cargo, &direct_rustc)
        .args(["build", "--llvm", "--offline"])
        .output()
        .unwrap();
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "direct build failed:\n{stderr2}");
    for krate in ["ext_pinned", "ext_default", "app"] {
        assert!(
            stderr2.contains(&format!("hit {krate} ")),
            "expected direct toolchain-b build to hit store entry for `{krate}` from unwrapped shim build:\n{stderr2}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Same external path dependency scenario when the cwd-dependent wrapper lives
/// outside a `shims/` directory (e.g. a custom user script). Forge detects
/// cwd-dependence and unwraps it to the direct toolchain binary cleanly.
#[test]
fn cwd_dependent_custom_script_outside_shims_unwraps_for_external_dep() {
    let dir = std::env::temp_dir().join(format!("forge-cross-tc-{}-ext-dep-custom", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dir = dir.canonicalize().unwrap();

    let (direct_cargo, direct_rustc) = direct_real_toolchain();
    let wt = write_external_dep_workspace(&dir);

    let poison_log = dir.join("poison.log");
    let custom_rustc = dir.join("custom-bin/rustc");
    common::write_executable(
        &custom_rustc,
        &format!(
            r#"#!/bin/sh
set -eu
resolve_channel() {{
    d="$PWD"
    while :; do
        if [ -f "$d/rust-toolchain.toml" ]; then
            sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$d/rust-toolchain.toml" | head -n 1
            return
        fi
        parent=$(dirname "$d")
        if [ "$parent" = "$d" ]; then
            printf 'toolchain-a'
            return
        fi
        d="$parent"
    done
}}
ch=$(resolve_channel)
if [ "$ch" != "toolchain-b" ]; then
    if [ "$#" -eq 1 ] && [ "$1" = "-vV" ]; then
        printf 'rustc 1.99.1 (111111111 2026-10-01)\nbinary: rustc\ncommit-hash: 1111111111111111111111111111111111111111\ncommit-date: 2026-10-01\nhost: x\nrelease: 1.99.1\n'
        exit 0
    fi
    if [ "$#" -eq 2 ] && [ "$1" = "--print" ] && [ "$2" = "sysroot" ]; then
        printf '%s\n' {fake_a:?}
        exit 0
    fi
    printf 'WRONG_TOOLCHAIN ch=%s pwd=%s args=%s\n' "$ch" "$PWD" "$*" >> {poison:?}
    exit 42
fi
exec {direct_rustc:?} "$@"
"#,
            fake_a = dir.join("fake-sysroot-a"),
            poison = poison_log,
            direct_rustc = direct_rustc,
        ),
    );

    let home = dir.join("forge-home");
    let store = dir.join("forge-store");

    let out1 = clean_forge_cmd(&wt, &home, &store, &direct_cargo, &custom_rustc)
        .args(["build", "--llvm", "--offline"])
        .output()
        .unwrap();
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "custom cwd script build failed:\n{stderr1}");
    assert!(
        !poison_log.exists(),
        "custom cwd script must not invoke toolchain-a inside external dep cwd:\n{}",
        fs::read_to_string(&poison_log).unwrap_or_default()
    );

    fs::remove_dir_all(wt.join("target")).unwrap();
    let out2 = clean_forge_cmd(&wt, &home, &store, &direct_cargo, &direct_rustc)
        .args(["build", "--llvm", "--offline"])
        .output()
        .unwrap();
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "direct build failed:\n{stderr2}");
    for krate in ["ext_pinned", "ext_default", "app"] {
        assert!(
            stderr2.contains(&format!("hit {krate} ")),
            "expected direct build to hit store entry for `{krate}`:\n{stderr2}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Defense in depth: even if a cwd-dependent custom wrapper script cannot be
/// unwrapped (because its `-vV` is faked and does not match any direct binary),
/// `wrapper.rs` detects the version shift when Cargo changes `cwd` into an
/// external path dependency and refuses to store that unit under the
/// workspace's `__FORGE_RUSTC_ID`.
#[test]
fn unwrappable_cwd_dependent_wrapper_never_poisons_store_on_external_dep() {
    let sb = Sandbox::new("unwrappable-ext-dep");
    let ext = sb.create_worktree("ext_dep", Some("1.99.1"));
    fs::write(
        ext.join("Cargo.toml"),
        "[package]\nname = \"ext_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let wt = sb.create_worktree("wt-1100", Some("1.100.1"));
    fs::write(
        wt.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\next_dep = { path = \"../ext_dep\" }\n",
    )
    .unwrap();
    fs::write(wt.join("src/lib.rs"), "pub fn answer() -> u32 { ext_dep::answer() }\n").unwrap();

    let out = sb.forge(&wt, &["build", "--llvm", "--offline"], &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    // `demo` compiled in `wt-1100` (matching 1.100.1) is stored normally,
    // whereas `ext_dep` compiled in `ext_dep/` (where the fake shim reported
    // 1.99.1 instead of 1.100.1) must bypass the store and never be stored
    // under 1.100.1's `__FORGE_RUSTC_ID`.
    assert!(stderr.contains("miss demo ") && stderr.contains("stored"), "{stderr}");
    assert!(
        !stderr.lines().any(|l| l.contains("ext_dep") && l.contains("stored")),
        "mismatched cwd shim invocation must never store `ext_dep` under workspace rustc_id:\n{stderr}"
    );
}
