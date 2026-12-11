//! `forge self-update`: replace the installed `forge` and backend with a
//! release from GitHub, and `forge --forge-version`.
//!
//! ```text
//! forge self-update                    # latest stable release
//! forge self-update --version v0.1.0   # that release
//! forge self-update --nightly          # the rolling `nightly` pre-release
//! forge self-update --check            # what is installed and what is available
//! ```
//!
//! The release archives are the ones `install.sh` downloads:
//! `forge-<tag>-<target>.tar.gz`, with `bin/forge` (`bin/forge.exe` on
//! Windows), `backend/<plugin>` and
//! `manifest.json`, listed in the release's `SHA256SUMS.txt`. Downloads go
//! through `curl`, archives are unpacked by `tar`, and every archive is
//! checked against its SHA-256 before anything is replaced.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::file_lock::LockedFile;
use crate::front::PLUGIN;
use crate::install::Json;
use crate::{private_tmp, sha256, store};

/// The repository releases come from (`FORGE_REPO` overrides it).
pub const DEFAULT_REPO: &str = "0xtlt/forge";
/// The rolling pre-release tag.
pub const NIGHTLY: &str = "nightly";
/// The primary stable rustc toolchain Forge ships a prebuilt backend for.
pub const STABLE_TOOLCHAIN: &str = STABLE_TOOLCHAINS[0];
/// All stable rustc toolchains Forge ships prebuilt backends for (primary first).
pub const STABLE_TOOLCHAINS: &[&str] = &["1.100.1", "1.99.1"];
/// The hosts a release archive is built for.
pub const RELEASE_TARGETS: &[&str] =
    &["aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-pc-windows-msvc"];
const SUMS: &str = "SHA256SUMS.txt";
/// The prefix of the directory an update keeps the replaced files in.
const BACKUP_TAG: &str = "update-backup";
/// The prefix of the directory a failed rollback leaves the files it could
/// not put back in, for the user: old backups are removed, these are not.
const RECOVERY_TAG: &str = "update-recovery";
/// The file in the Forge home whose lock serializes updates.
const LOCK_FILE: &str = ".self-update.lock";

/// The `forge` binary, relative to an install (and to a release archive).
fn forge_bin() -> PathBuf {
    Path::new("bin").join(format!("forge{}", std::env::consts::EXE_SUFFIX))
}

/// What this binary is: set by the release workflows at build time.
#[derive(Debug, Clone, PartialEq)]
pub struct BuildInfo {
    /// The release tag (`v0.1.0`, `nightly`), or `v<crate version>` for a local build.
    pub version: String,
    pub git_sha: Option<String>,
    /// `stable`, `nightly`, `nix`, or `dev` for a local build.
    pub channel: String,
    /// The rustc nightly the backend is built with (`rust-toolchain.toml`).
    pub toolchain: Option<String>,
}

impl BuildInfo {
    pub fn current() -> BuildInfo {
        let nonempty = |v: Option<&str>| v.map(str::trim).filter(|v| !v.is_empty()).map(String::from);
        BuildInfo {
            version: nonempty(option_env!("FORGE_BUILD_TAG")).unwrap_or_else(|| format!("v{}", env!("CARGO_PKG_VERSION"))),
            git_sha: nonempty(option_env!("FORGE_BUILD_SHA")),
            channel: nonempty(option_env!("FORGE_BUILD_CHANNEL")).unwrap_or_else(|| "dev".into()),
            toolchain: toolchain_channel(include_str!("../../../rust-toolchain.toml")),
        }
    }

    /// The first line of [`BuildInfo::describe`]: `forge v0.2.0 (<commit>, stable channel)`.
    pub fn headline(&self) -> String {
        let mut extra = Vec::new();
        if let Some(sha) = &self.git_sha {
            extra.push(sha.chars().take(12).collect::<String>());
        }
        extra.push(format!("{} channel", self.channel));
        format!("forge {} ({})", self.version, extra.join(", "))
    }

    pub fn describe(&self) -> String {
        let mut s = self.headline();
        if let Some(tc) = &self.toolchain {
            s += &format!("\ntoolchain {} (stable), {tc}", STABLE_TOOLCHAINS.join(", "));
        }
        s += &format!("\nhost {}", crate::wrapper::HOST_TARGET);
        s
    }
}

/// The `channel = "..."` of a `rust-toolchain.toml`.
pub fn toolchain_channel(toml: &str) -> Option<String> {
    toml.lines().map(str::trim).filter(|l| !l.starts_with('#')).find_map(|l| {
        let rest = l.strip_prefix("channel")?.trim_start().strip_prefix('=')?.trim();
        let v = rest.strip_prefix('"')?.split('"').next()?;
        (!v.is_empty()).then(|| v.to_string())
    })
}

/// Which release to install.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Latest,
    Nightly,
    Tag(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub request: Request,
    pub check: bool,
    pub force: bool,
}

const USAGE: &str = "usage: forge self-update [--version vX.Y.Z | --nightly] [--check] [--force]\n\
    \x20 (no flag)        the latest stable release\n\
    \x20 --version TAG    that release (`0.1.0` means `v0.1.0`; `nightly` is --nightly)\n\
    \x20 --nightly        the rolling nightly pre-release\n\
    \x20 --check          print the installed and available versions, change nothing\n\
    \x20 --force          reinstall even if it is the installed version\n\
    environment: FORGE_HOME (default ~/.forge), FORGE_REPO (default 0xtlt/forge), FORGE_OFFLINE=1 (disable network)";

/// A tag as typed (`0.1.0`, `v0.1.0`, `nightly`) as the request it names.
pub fn normalize_tag(raw: &str) -> Result<Request, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("empty version".into());
    }
    if raw.eq_ignore_ascii_case(NIGHTLY) {
        return Ok(Request::Nightly);
    }
    if raw.eq_ignore_ascii_case("latest") || raw.eq_ignore_ascii_case("stable") {
        return Ok(Request::Latest);
    }
    if !raw.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+')) || raw.starts_with(['-', '.']) {
        return Err(format!("not a release tag: {raw}"));
    }
    let tag = if raw.as_bytes()[0].is_ascii_digit() { format!("v{raw}") } else { raw.to_string() };
    Ok(Request::Tag(tag))
}

pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options { request: Request::Latest, check: false, force: false };
    let mut chosen: Option<(&str, Request)> = None;
    let mut choose = |flag: &'static str, r: Request| -> Result<(), String> {
        match &chosen {
            Some((prev, req)) if *req != r => Err(format!("{prev} and {flag} name different releases")),
            _ => {
                chosen = Some((flag, r));
                Ok(())
            }
        }
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--check" => o.check = true,
            "--force" | "-f" => o.force = true,
            "--nightly" => choose("--nightly", Request::Nightly)?,
            "--stable" => choose("--stable", Request::Latest)?,
            "--version" | "-V" => choose("--version", normalize_tag(it.next().ok_or("--version needs a tag")?)?)?,
            _ if a.starts_with("--version=") => choose("--version", normalize_tag(&a["--version=".len()..])?)?,
            "-h" | "--help" => return Err(String::new()),
            _ => return Err(format!("unknown argument: {a}")),
        }
    }
    o.request = chosen.map_or(Request::Latest, |(_, r)| r);
    Ok(o)
}

/// The release archive of `tag` for `target`.
pub fn asset_name(tag: &str, target: &str) -> String {
    format!("forge-{tag}-{target}.tar.gz")
}

pub fn download_url(repo: &str, tag: &str, file: &str) -> String {
    format!("https://github.com/{repo}/releases/download/{tag}/{file}")
}

/// The tag `https://github.com/<repo>/releases/latest` redirects to.
pub fn tag_from_latest_url(url: &str) -> Option<String> {
    let tag = url.trim().split("/releases/tag/").nth(1)?.split(['?', '#', '/']).next()?;
    match normalize_tag(tag).ok()? {
        Request::Tag(t) => Some(t),
        _ => None,
    }
}

/// `SHA256SUMS.txt` lines: `<64 hex>  <name>` (or `<hex> *<name>`).
pub fn parse_sums(text: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let bad = || format!("{SUMS}:{}: malformed line: {line}", n + 1);
        let (hash, name) = line.split_once(' ').ok_or_else(bad)?;
        let name = name.trim_start_matches(' ').trim_start_matches('*');
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) || name.is_empty() {
            return Err(bad());
        }
        out.push((hash.to_ascii_lowercase(), name.to_string()));
    }
    Ok(out)
}

/// The SHA-256 `SHA256SUMS.txt` lists for `name`.
pub fn expected_sum(text: &str, name: &str) -> Result<String, String> {
    let sums = parse_sums(text)?;
    let mut found = sums.iter().filter(|(_, n)| n == name);
    match (found.next(), found.next()) {
        (Some((h, _)), None) => Ok(h.clone()),
        (Some(_), Some(_)) => Err(format!("{SUMS} lists {name} twice")),
        (None, _) => Err(format!("{SUMS} does not list {name}")),
    }
}

/// `data` hashes to the sum `SHA256SUMS.txt` lists for `name`.
pub fn verify(data: &[u8], sums: &str, name: &str) -> Result<(), String> {
    let expected = expected_sum(sums, name)?;
    if sha256::matches(data, &expected) {
        Ok(())
    } else {
        Err(format!("SHA-256 mismatch for {name}: expected {expected}, got {}", sha256::hex_of(data)))
    }
}

/// Whether the installed build already is what `request` resolved to.
pub fn up_to_date(current: &BuildInfo, request: &Request, tag: &str, remote_sha: Option<&str>) -> bool {
    match request {
        Request::Nightly => {
            current.channel == NIGHTLY
                && matches!((current.git_sha.as_deref(), remote_sha), (Some(a), Some(b)) if a == b)
        }
        _ => current.channel == "stable" && current.version == tag,
    }
}

/// What every download starts with. `-q` must come first: it keeps curl
/// from reading `~/.curlrc` (a proxy, `insecure`, extra output options).
/// The timeouts are `install.sh`'s, so a stalled server can't hang an update.
/// Retries happen in Rust so partial stdout from a timed-out attempt is never
/// concatenated onto the next attempt.
const CURL_ARGS: &[&str] = &["-q", "--proto", "=https", "--tlsv1.2", "-fsSL", "--connect-timeout", "15", "--max-time", "300"];

const CURL_RETRIES: u32 = 3;

fn curl_with(bin: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let mut last_err = String::new();
    for attempt in 0..=CURL_RETRIES {
        let out = Command::new(bin)
            .args(CURL_ARGS)
            .args(args)
            .output()
            .map_err(|e| format!("curl: {e} (self-update needs curl on PATH)"))?;
        if out.status.success() {
            return Ok(out.stdout);
        }
        last_err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if attempt < CURL_RETRIES && !cfg!(test) {
            std::thread::sleep(std::time::Duration::from_secs(1 << attempt));
        }
    }
    let url = args.last().copied().unwrap_or("");
    Err(format!("download failed: {url}: {last_err}"))
}

fn curl(args: &[&str]) -> Result<Vec<u8>, String> {
    curl_with(Path::new("curl"), args)
}

fn latest_tag(repo: &str) -> Result<String, String> {
    let url = format!("https://github.com/{repo}/releases/latest");
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let effective = curl(&["-o", null, "-w", "%{url_effective}", &url])?;
    tag_from_latest_url(&String::from_utf8_lossy(&effective))
        .ok_or_else(|| format!("{repo} has no stable release yet (try --nightly)"))
}

fn manifest_sha(json: &str) -> Option<String> {
    Json::parse(json)?.str("git_sha").map(String::from)
}

fn manifest_toolchain(json: &str) -> Option<String> {
    Json::parse(json)?.str("rustc_toolchain").map(str::trim).filter(|t| !t.is_empty()).map(String::from)
}

/// `owner/repo` with GitHub's name charset.
pub fn valid_repo(repo: &str) -> bool {
    let ok = |p: &str| !p.is_empty() && !p.starts_with('.') && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    matches!(repo.split_once('/'), Some((o, r)) if ok(o) && ok(r))
}

/// A rustup toolchain name: no spaces, flags or path separators.
fn valid_toolchain(tc: &str) -> bool {
    !tc.is_empty() && !tc.starts_with('-') && tc.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn cmd(args: &[String]) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return 0;
        }
        Err(e) => {
            eprintln!("forge self-update: {e}");
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match run(&opts) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge self-update: {e}");
            1
        }
    }
}

fn run(opts: &Options) -> Result<(), String> {
    let current = BuildInfo::current();
    if current.channel == "nix" {
        return Err("this Forge build is managed by Nix. Run `nix profile upgrade forge` or update the Forge input in your flake.".into());
    }
    if crate::front::offline_mode() {
        return Err("disabled because FORGE_OFFLINE is set (network access is blocked)".into());
    }
    let repo = std::env::var("FORGE_REPO").ok().filter(|r| !r.is_empty()).unwrap_or_else(|| DEFAULT_REPO.into());
    if !valid_repo(&repo) {
        return Err(format!("FORGE_REPO must look like owner/repo, got {repo:?}"));
    }
    let target = crate::wrapper::HOST_TARGET;
    if !RELEASE_TARGETS.contains(&target) {
        return Err(format!("no prebuilt release for {target}: build Forge from source (see README.md)"));
    }
    let tag = match &opts.request {
        Request::Latest => latest_tag(&repo)?,
        Request::Nightly => NIGHTLY.to_string(),
        Request::Tag(t) => t.clone(),
    };
    let remote_sha = match opts.request {
        Request::Nightly => {
            let json = curl(&[&download_url(&repo, &tag, "manifest.json")])?;
            manifest_sha(&String::from_utf8_lossy(&json))
        }
        _ => None,
    };
    let fresh = up_to_date(&current, &opts.request, &tag, remote_sha.as_deref());
    if opts.check {
        println!("installed  {}", current.headline());
        let short = remote_sha.as_deref().map(|s| format!(" ({})", s.chars().take(12).collect::<String>())).unwrap_or_default();
        println!("available  {tag}{short} for {target}");
        println!("{}", if fresh { "up to date" } else { "update available: forge self-update" });
        return Ok(());
    }
    if fresh && !opts.force {
        println!("forge {tag} is already installed (--force reinstalls it)");
        return Ok(());
    }
    install(&repo, &tag, target)
}

/// The rustup arguments that install `tc`: the toolchain the backend links
/// against, its build tools, and the clippy/rustfmt components `forge clippy`
/// and `forge fmt` run.
fn rustup_install_args(tc: &str) -> Vec<&str> {
    let components = ["llvm-tools", "clippy", "rustfmt"];
    let mut args = vec!["toolchain", "install", tc, "--profile", "minimal"];
    args.extend(components.into_iter().flat_map(|c| ["--component", c]));
    if tc.contains("nightly") {
        args.extend(["--component", "rustc-dev", "--component", "rust-src"]);
    }
    args
}

fn install(repo: &str, tag: &str, target: &str) -> Result<(), String> {
    let home = store::forge_home();
    store::create_private_dir_all(&home).map_err(|e| format!("{}: {e}", home.display()))?;
    // Staged inside FORGE_HOME, so the final renames stay on one file system.
    let stage = private_tmp::PrivateDir::new_in(&home, "self-update").map_err(|e| format!("{}: {e}", home.display()))?;
    let asset = asset_name(tag, target);
    eprintln!("forge: downloading {asset} from {repo}");
    let sums = curl(&[&download_url(repo, tag, SUMS)])?;
    let archive = curl(&[&download_url(repo, tag, &asset)])?;
    verify(&archive, &String::from_utf8_lossy(&sums), &asset)?;
    eprintln!("forge: SHA-256 verified");

    let tarball = stage.path().join(&asset);
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    stage.create_file(&asset).and_then(|mut f| std::io::Write::write_all(&mut f, &archive)).map_err(|e| io(&tarball, e))?;
    let unpacked = stage.path().join("unpacked");
    store::create_private_dir_all(&unpacked).map_err(|e| io(&unpacked, e))?;
    let status = Command::new("tar").arg("-xzf").arg(&tarball).arg("-C").arg(&unpacked).status().map_err(|e| format!("tar: {e}"))?;
    if !status.success() {
        return Err(format!("tar could not unpack {asset}"));
    }
    regular_dir(&unpacked.join("bin"))?;
    let unpacked_backend = regular_dir(&unpacked.join("backend"))?;
    let new_bin = regular_file(&unpacked.join(forge_bin()))?;
    regular_file(&unpacked_backend.join(PLUGIN))?;
    // Additional per-toolchain plugins packaged under `backend/<toolchain>/<PLUGIN>`.
    let mut plugins = vec![Path::new("backend").join(PLUGIN)];
    if let Ok(rd) = fs::read_dir(&unpacked_backend) {
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if !md.file_type().is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else { continue };
            if !valid_toolchain(&name) {
                return Err(format!("archive contains invalid backend directory {name:?}; nothing was changed"));
            }
            let candidate = path.join(PLUGIN);
            if candidate.exists() {
                regular_file(&candidate)?;
                plugins.push(Path::new("backend").join(name).join(PLUGIN));
            }
        }
    }
    // The new binary must at least start on this machine.
    let ok = Command::new(&new_bin).arg("--forge-version").output().is_ok_and(|o| o.status.success());
    if !ok {
        return Err(format!("the forge binary in {asset} does not run on this machine"));
    }

    // The primary backend loads into the rustc it was built against: install
    // that toolchain before touching the current install, so a failure leaves
    // the old Forge in place.
    let manifest = unpacked.join("manifest.json");
    let toolchain = fs::read_to_string(&manifest).ok().and_then(|j| manifest_toolchain(&j));
    if let Some(tc) = &toolchain {
        if !valid_toolchain(tc) {
            return Err(format!("manifest.json names an invalid toolchain {tc:?}; nothing was changed"));
        }
        eprintln!("forge: installing the {tc} toolchain the backend needs (rustup)");
        let ok = Command::new("rustup")
            .args(rustup_install_args(tc))
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            return Err(format!("rustup could not install the {tc} toolchain; nothing was changed"));
        }
    }

    let mut files = plugins.clone();
    files.push(forge_bin());
    let has_manifest = if manifest.is_file() {
        regular_file(&manifest)?;
        files.push(PathBuf::from("manifest.json"));
        true
    } else {
        false
    };
    // Give setup a clean release layout. It can write markers for several
    // toolchains before failing, so none of those writes may hit the live home.
    let prepared = stage.path().canonicalize().map_err(|e| io(stage.path(), e))?;
    for file in &files {
        let staged = prepared.join(file);
        let parent = staged.parent().expect("staged file has a parent");
        store::create_private_dir_all(parent).map_err(|e| io(parent, e))?;
        fs::rename(unpacked.join(file), &staged).map_err(|e| io(&staged, e))?;
    }
    let setup = Command::new(prepared.join(forge_bin()))
        .env("FORGE_HOME", &prepared)
        .env_remove("FORGE_BACKEND")
        .arg("setup")
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("could not run the new forge setup: {e}"))?;
    if !setup.status.success() {
        eprint!("{}", String::from_utf8_lossy(&setup.stdout));
        return Err(format!("the new forge setup failed ({}); the installed files were left in place", setup.status));
    }
    for plugin in plugins {
        let marker = crate::front::version_marker(&plugin);
        let staged = prepared.join(&marker);
        match fs::symlink_metadata(&staged) {
            Ok(m) if m.is_file() => files.push(marker),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("forge: setup produced no toolchain marker for {}", plugin.display());
            }
            Ok(_) => return Err(format!("{} is not a regular file", staged.display())),
            Err(e) => return Err(io(&staged, e)),
        }
    }
    let mut swaps = Vec::with_capacity(files.len() + usize::from(!has_manifest));
    for file in files {
        let dest = home.join(&file);
        if let Some(parent) = dest.parent().filter(|p| *p != home) {
            store::create_private_dir_all(parent).map_err(|e| io(parent, e))?;
            reject_symlink(parent)?;
        }
        swaps.push((Some(prepared.join(file)), dest));
    }
    if !has_manifest {
        // A release without a manifest must remove the previous release's copy.
        swaps.push((None, home.join("manifest.json")));
    }
    replace_files_atomically(&home, &swaps)?;
    println!("forge {tag} installed in {}", home.display());
    Ok(())
}

fn regular_dir(p: &Path) -> Result<PathBuf, String> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_dir() => Ok(p.to_path_buf()),
        Ok(_) => Err(format!("{} in the archive is not a directory", p.display())),
        Err(_) => Err(format!("the archive has no {} directory", p.file_name().and_then(|n| n.to_str()).unwrap_or("?"))),
    }
}

fn reject_symlink(p: &Path) -> Result<(), String> {
    if fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("refusing to install into symlinked directory {}", p.display()));
    }
    Ok(())
}

/// Back up every destination before the first rename, removing destinations
/// that have no replacement. If any step fails, put the earlier files back
/// and keep any backups that could not be restored.
fn replace_files_atomically(home: &Path, swaps: &[(Option<PathBuf>, PathBuf)]) -> Result<(), String> {
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    // Serialize the live swaps so rolling one update back cannot undo
    // another update that just succeeded. A regular file, because Windows
    // does not lock a directory; the file stays.
    let _lock = {
        let path = home.join(LOCK_FILE);
        let mut options = fs::File::options();
        options.read(true).write(true).create(true).truncate(false);
        // A symbolic link planted there is not followed.
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
        let file = options.open(&path).map_err(|e| io(&path, e))?;
        LockedFile::exclusive(file).map_err(|e| io(&path, e))?
    };
    #[cfg(windows)]
    remove_old_backups(home);
    let backup_dir = private_tmp::PrivateDir::new_in(home, BACKUP_TAG).map_err(|e| io(home, e))?;
    // Windows cannot rename a file over a running executable (the forge.exe
    // doing this update), but it can rename the executable away: there, the
    // backups are the destinations moved aside, and a failure puts all of
    // them back.
    let moved = cfg!(windows);
    let mut backups = Vec::with_capacity(swaps.len());
    for (idx, (_, to)) in swaps.iter().enumerate() {
        let dst = backup_dir.path().join(format!("old-{idx}"));
        match back_up(to, &dst, moved) {
            Ok(backup) => backups.push((to.as_path(), backup)),
            Err(e) if moved => return Err(restore_files(e, &backups, backup_dir)),
            Err(e) => return Err(e),
        }
    }
    for (idx, (from, to)) in swaps.iter().enumerate() {
        let result = match from {
            Some(from) => fs::rename(from, to),
            None => match fs::remove_file(to) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                result => result,
            },
        };
        if let Err(e) = result {
            let undo = if moved { backups.len() } else { idx };
            return Err(restore_files(io(to, e), &backups[..undo], backup_dir));
        }
    }
    Ok(())
}

/// Removes the backups earlier updates could not: Windows does not delete
/// an executable while it runs, and the forge.exe that ran an update is in
/// its backup. A backup less than a day old may belong to an update still
/// running, and is kept.
#[cfg(windows)]
fn remove_old_backups(home: &Path) {
    let prefix = format!("forge-{BACKUP_TAG}-");
    let Ok(entries) = fs::read_dir(home) else { return };
    for entry in entries.flatten() {
        let old = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > std::time::Duration::from_secs(24 * 60 * 60));
        if old && entry.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)) && entry.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// Backs up the installed file `to` as `dst`, moving it there when `moved`
/// (else linking or copying it). `None`: there is no such file.
fn back_up(to: &Path, dst: &Path, moved: bool) -> Result<Option<PathBuf>, String> {
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    match fs::symlink_metadata(to) {
        Ok(md) if md.file_type().is_file() && moved => fs::rename(to, dst).map_err(|e| io(to, e))?,
        Ok(md) if md.file_type().is_file() => {
            fs::hard_link(to, dst).or_else(|_| fs::copy(to, dst).map(|_| ())).map_err(|e| io(dst, e))?
        }
        Ok(md) if md.is_symlink() => fs::hard_link(to, dst).map_err(|e| io(dst, e))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(to, e)),
        Ok(_) => return Err(format!("{} is not an installed file", to.display())),
    }
    Ok(Some(dst.to_path_buf()))
}

fn restore_files(mut error: String, completed: &[(&Path, Option<PathBuf>)], backups: private_tmp::PrivateDir) -> String {
    let mut stuck = Vec::new();
    for (dest, backup) in completed.iter().rev() {
        let result = match backup {
            Some(b) => fs::rename(b, dest),
            None => match fs::remove_file(dest) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                result => result,
            },
        };
        if let Err(e) = result {
            stuck.push((dest, backup, e));
        }
    }
    if stuck.is_empty() {
        return error;
    }
    // A later update removes backup directories a day old. The one the user
    // needs to recover from is renamed out of their way, running executable
    // and all; if the rename fails, it keeps its name.
    let from = backups.keep();
    let to = recovery_dir(&from);
    let kept = match to.as_deref().map(|to| fs::rename(&from, to)) {
        Some(Ok(())) => to.unwrap_or_default(),
        _ => from.clone(),
    };
    for (dest, backup, e) in stuck {
        error.push_str(&format!("
could not restore {}: {e}", dest.display()));
        if let Some(b) = backup.as_deref().and_then(|b| b.strip_prefix(&from).ok()) {
            error.push_str(&format!(" (backup {})", kept.join(b).display()));
        }
    }
    error.push_str(&format!("
backups kept in {}", kept.display()));
    error
}

/// `forge-update-recovery-…` for the backup directory `forge-update-backup-…`.
fn recovery_dir(backups: &Path) -> Option<PathBuf> {
    let name = backups.file_name()?.to_str()?;
    let id = name.strip_prefix(&format!("forge-{BACKUP_TAG}-"))?;
    Some(backups.with_file_name(format!("forge-{RECOVERY_TAG}-{id}")))
}

fn regular_file(p: &Path) -> Result<PathBuf, String> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_file() => Ok(p.to_path_buf()),
        Ok(_) => Err(format!("{} in the archive is not a regular file", p.display())),
        Err(_) => Err(format!("the archive has no {}", p.file_name().and_then(|n| n.to_str()).unwrap_or("?"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn repo_and_toolchain_validation() {
        assert!(valid_repo("0xtlt/forge") && valid_repo("a-b/c_d.e"));
        for bad in ["", "forge", "a/b/c", "/b", "a/", "a b/c", "a/..", "a/b?x", "a/\"b"] {
            assert!(!valid_repo(bad), "{bad}");
        }
        assert_eq!(manifest_toolchain(r#"{"rustc_toolchain":"nightly-2026-11-01"}"#).as_deref(), Some("nightly-2026-11-01"));
        assert!(valid_toolchain("nightly-2026-11-01") && !valid_toolchain("--x") && !valid_toolchain("a b"));
    }

    #[test]
    fn cli_arguments() {
        let o = parse_args(&[]).unwrap();
        assert_eq!(o, Options { request: Request::Latest, check: false, force: false });
        assert_eq!(parse_args(&args(&["--nightly"])).unwrap().request, Request::Nightly);
        assert_eq!(parse_args(&args(&["--version", "v0.1.0"])).unwrap().request, Request::Tag("v0.1.0".into()));
        assert_eq!(parse_args(&args(&["--version=0.2.0"])).unwrap().request, Request::Tag("v0.2.0".into()));
        assert_eq!(parse_args(&args(&["--version", "nightly"])).unwrap().request, Request::Nightly);
        let o = parse_args(&args(&["--check", "--nightly", "--force"])).unwrap();
        assert!(o.check && o.force && o.request == Request::Nightly);
        assert!(parse_args(&args(&["--version"])).is_err());
        assert!(parse_args(&args(&["--nightly", "--version", "v0.1.0"])).is_err());
        assert_eq!(parse_args(&args(&["--stable", "--nightly"])), Err("--stable and --nightly name different releases".into()));
        assert_eq!(parse_args(&args(&["--nightly", "--stable"])), Err("--nightly and --stable name different releases".into()));
        assert_eq!(parse_args(&args(&["--version=v0.1.0", "--stable"])), Err("--version and --stable name different releases".into()));
        assert_eq!(parse_args(&args(&["--nightly", "--version", "v0.1.0"])), Err("--nightly and --version name different releases".into()));
        assert_eq!(parse_args(&args(&["--stable", "--version", "latest"])).unwrap().request, Request::Latest);
        assert!(parse_args(&args(&["--bogus"])).is_err());
        assert_eq!(parse_args(&args(&["--help"])), Err(String::new()));
    }

    #[test]
    fn tags_are_normalized() {
        assert_eq!(normalize_tag("0.1.0"), Ok(Request::Tag("v0.1.0".into())));
        assert_eq!(normalize_tag("v1.2.3-rc.1"), Ok(Request::Tag("v1.2.3-rc.1".into())));
        assert_eq!(normalize_tag("NIGHTLY"), Ok(Request::Nightly));
        assert_eq!(normalize_tag("latest"), Ok(Request::Latest));
        for bad in ["", "../x", "v1/2", "-v1", "v1 2", "a;b"] {
            assert!(normalize_tag(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn curl_ignores_curlrc_and_times_out() {
        assert_eq!(CURL_ARGS[0], "-q");
        assert!(CURL_ARGS.windows(2).any(|w| w == ["--connect-timeout", "15"]) && CURL_ARGS.windows(2).any(|w| w == ["--max-time", "300"]));
        assert!(!CURL_ARGS.contains(&"--retry"));
    }

    #[cfg(unix)]
    #[test]
    fn curl_retry_discards_partial_stdout_from_failed_attempt() {
        use std::os::unix::fs::PermissionsExt;
        let dir = private_tmp::PrivateDir::new("curl-retry").unwrap();
        let count = dir.path().join("count");
        let script = dir.path().join("fake-curl");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nc=\"{}\"\nn=0\n[ -f \"$c\" ] && n=$(cat \"$c\")\nn=$((n + 1))\necho \"$n\" > \"$c\"\nif [ \"$n\" -eq 1 ]; then\n  printf 'partial-bytes'\n  exit 28\nfi\nprintf 'complete-archive'\n",
                count.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
        let bytes = curl_with(&script, &["https://example.invalid/asset.tar.gz"]).unwrap();
        assert_eq!(bytes, b"complete-archive");
    }

    #[test]
    fn asset_and_urls() {
        assert_eq!(asset_name("v0.1.0", "aarch64-apple-darwin"), "forge-v0.1.0-aarch64-apple-darwin.tar.gz");
        assert_eq!(asset_name(NIGHTLY, "x86_64-unknown-linux-gnu"), "forge-nightly-x86_64-unknown-linux-gnu.tar.gz");
        assert_eq!(
            download_url("o/r", "v0.1.0", "SHA256SUMS.txt"),
            "https://github.com/o/r/releases/download/v0.1.0/SHA256SUMS.txt"
        );
        assert!(RELEASE_TARGETS.iter().all(|t| crate::wrapper::FORGE_TARGETS.contains(t) || crate::wrapper::is_experimental_windows(t)));
        assert!(RELEASE_TARGETS.iter().all(|t| crate::wrapper::host_supported(t)));
    }

    #[test]
    fn the_toolchain_install_includes_clippy_and_rustfmt() {
        let components = |args: &[&str]| -> Vec<String> {
            args.windows(2)
                .filter(|w| w[0] == "--component")
                .map(|w| w[1].to_string())
                .collect()
        };
        let stable = components(&rustup_install_args("1.100.1"));
        assert_eq!(stable, ["llvm-tools", "clippy", "rustfmt"], "{stable:?}");
        let nightly = components(&rustup_install_args("nightly-2026-11-13"));
        assert_eq!(
            nightly,
            ["llvm-tools", "clippy", "rustfmt", "rustc-dev", "rust-src"],
            "{nightly:?}"
        );
    }

    #[test]
    fn latest_redirect_names_the_tag() {
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases/tag/v0.3.1\n"), Some("v0.3.1".into()));
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases/tag/v0.3.1?x=1"), Some("v0.3.1".into()));
        // No release: GitHub stays on /releases.
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases"), None);
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases/tag/nightly"), None);
    }

    #[test]
    fn sums_are_parsed_and_checked() {
        let a = sha256::hex_of(b"archive a");
        let b = sha256::hex_of(b"archive b");
        let text = format!("{a}  forge-v0.1.0-aarch64-apple-darwin.tar.gz\r\n\n{} *b.tar.gz\n", b.to_uppercase());
        let sums = parse_sums(&text).unwrap();
        assert_eq!(sums, vec![(a.clone(), "forge-v0.1.0-aarch64-apple-darwin.tar.gz".into()), (b.clone(), "b.tar.gz".into())]);
        assert_eq!(expected_sum(&text, "b.tar.gz"), Ok(b));
        assert!(verify(b"archive a", &text, "forge-v0.1.0-aarch64-apple-darwin.tar.gz").is_ok());
        assert!(verify(b"archive b", &text, "b.tar.gz").is_ok());
        let err = verify(b"tampered", &text, "b.tar.gz").unwrap_err();
        assert!(err.contains("mismatch"), "{err}");
        assert!(verify(b"archive a", &text, "missing.tar.gz").unwrap_err().contains("does not list"));
        assert!(parse_sums("abc  x.tar.gz").is_err());
        assert!(parse_sums(&a).is_err());
        let twice = format!("{a}  x\n{a}  x\n");
        assert!(expected_sum(&twice, "x").unwrap_err().contains("twice"));
    }

    #[test]
    fn toolchain_and_build_info() {
        let toml = "# channel = \"old\"\n[toolchain]\nchannel = \"nightly-2026-11-13\"\ncomponents = []\n";
        assert_eq!(toolchain_channel(toml).as_deref(), Some("nightly-2026-11-13"));
        assert_eq!(toolchain_channel("[toolchain]\n"), None);
        let info = BuildInfo::current();
        assert!(info.version.starts_with('v') || info.version == NIGHTLY);
        assert!(info.toolchain.is_some());
        let desc = info.describe();
        assert!(desc.starts_with("forge "));
        assert_eq!(desc.lines().next(), Some(info.headline().as_str()));
        let full = BuildInfo { version: "v0.2.0".into(), git_sha: Some("0123456789abcdef".into()), channel: "stable".into(), toolchain: None };
        assert_eq!(full.headline(), "forge v0.2.0 (0123456789ab, stable channel)");
        let dev = BuildInfo { git_sha: None, channel: "dev".into(), ..full };
        assert_eq!(dev.headline(), "forge v0.2.0 (dev channel)");
        assert!(desc.contains("1.100.1") && desc.contains("1.99.1"), "{desc}");
        assert_eq!(manifest_sha(r#"{"version":"nightly","git_sha":"abc123"}"#).as_deref(), Some("abc123"));
    }

    #[test]
    fn up_to_date_compares_channel_and_version() {
        let mut cur = BuildInfo { version: "v0.1.0".into(), git_sha: Some("abc".into()), channel: "stable".into(), toolchain: None };
        assert!(up_to_date(&cur, &Request::Latest, "v0.1.0", None));
        assert!(!up_to_date(&cur, &Request::Latest, "v0.2.0", None));
        assert!(!up_to_date(&cur, &Request::Nightly, NIGHTLY, Some("abc")));
        cur.channel = "dev".into();
        assert!(!up_to_date(&cur, &Request::Tag("v0.1.0".into()), "v0.1.0", None));
        cur.channel = NIGHTLY.into();
        cur.version = NIGHTLY.into();
        assert!(up_to_date(&cur, &Request::Nightly, NIGHTLY, Some("abc")));
        assert!(!up_to_date(&cur, &Request::Nightly, NIGHTLY, Some("def")));
        assert!(!up_to_date(&cur, &Request::Nightly, NIGHTLY, None));
    }

    #[test]
    fn a_failed_restore_preserves_the_backup_and_continues() {
        let home = private_tmp::PrivateDir::new("update-restore").unwrap();
        let backups = private_tmp::PrivateDir::new_in(home.path(), BACKUP_TAG).unwrap();
        let saved = backups.path().join("old-1");
        fs::write(&saved, "original").unwrap();
        let blocked = home.path().join("blocked");
        fs::create_dir(&blocked).unwrap();
        fs::write(blocked.join("entry"), "").unwrap();
        let new_file = home.path().join("new-file");
        fs::write(&new_file, "").unwrap();
        let error = restore_files("update failed".into(), &[(&new_file, None), (&blocked, Some(saved.clone()))], backups);
        assert!(!new_file.exists());
        // The backup left the directory old backups are removed from, for
        // one they are not.
        assert!(!saved.exists());
        let kept: Vec<PathBuf> = fs::read_dir(home.path()).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir() && *p != blocked).collect();
        assert_eq!(kept.len(), 1, "{kept:?}");
        let name = kept[0].file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with(&format!("forge-{RECOVERY_TAG}-")) && !name.starts_with(&format!("forge-{BACKUP_TAG}-")), "{name}");
        let saved = kept[0].join("old-1");
        assert_eq!(fs::read_to_string(&saved).unwrap(), "original");
        assert!(error.contains(saved.to_string_lossy().as_ref()), "{error}");
        assert!(error.contains(&format!("backups kept in {}", kept[0].display())), "{error}");
    }

    #[test]
    fn updates_wait_for_the_lock_file() {
        let root = store::test_dir("self-update-lock");
        let (stage, dest) = (root.join("stage"), root.join("dest"));
        fs::create_dir_all(&stage).unwrap();
        // PrivateDir rejects a group-writable staging parent, whatever the umask.
        #[cfg(unix)]
        fs::set_permissions(&stage, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        fs::create_dir_all(&dest).unwrap();
        let file = dest.join("forge");
        fs::write(&file, "old").unwrap();
        fs::write(stage.join("new"), "new").unwrap();
        // Another update holds the lock.
        let held = fs::File::options().read(true).write(true).create(true).truncate(false).open(stage.join(LOCK_FILE)).unwrap();
        held.lock().unwrap();
        let update = {
            let (stage, file) = (stage.clone(), file.clone());
            std::thread::spawn(move || replace_files_atomically(&stage, &[(Some(stage.join("new")), file)]))
        };
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(fs::read_to_string(&file).unwrap(), "old");
        held.unlock().unwrap();
        update.join().unwrap().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "new");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(windows)]
    fn running_executables_are_replaced_and_restored() {
        let root = store::test_dir("self-update-running");
        let (stage, dest) = (root.join("stage"), root.join("dest"));
        fs::create_dir_all(&stage).unwrap();
        fs::create_dir_all(dest.join("bin")).unwrap();
        // A running copy of cmd.exe stands for the forge.exe doing the update.
        let exe = dest.join("bin").join("forge.exe");
        let system = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        fs::copy(system.join("System32").join("cmd.exe"), &exe).unwrap();
        let mut child = Command::new(&exe)
            .args(["/c", "ping", "-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(fs::rename(stage.join("missing"), &exe).is_err());
        let old_len = fs::metadata(&exe).unwrap().len();

        // A later failure (a directory in the way) puts the running one back.
        let blocked = dest.join("blocked");
        fs::create_dir_all(blocked.join("keep")).unwrap();
        fs::write(stage.join("new"), "new forge").unwrap();
        fs::write(stage.join("other"), "x").unwrap();
        let err = replace_files_atomically(&stage, &[(Some(stage.join("new")), exe.clone()), (Some(stage.join("other")), blocked.clone())]);
        assert!(err.is_err());
        assert_eq!(fs::metadata(&exe).unwrap().len(), old_len);

        // Replacing it while it runs succeeds.
        replace_files_atomically(&stage, &[(Some(stage.join("new")), exe.clone())]).unwrap();
        assert_eq!(fs::read_to_string(&exe).unwrap(), "new forge");
        child.kill().ok();
        child.wait().ok();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_swap_replaces_and_rolls_back_on_failure() {
        let root = store::test_dir("self-update-atomic");
        let stage = root.join("stage");
        let dest = root.join("dest");
        fs::create_dir_all(stage.join("new")).unwrap();
        // PrivateDir rejects a group-writable staging parent, whatever the umask.
        #[cfg(unix)]
        fs::set_permissions(&stage, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        fs::create_dir_all(&dest).unwrap();

        let existing = dest.join("existing");
        let brand_new = dest.join("brand-new");
        let blocked = dest.join("blocked");
        fs::write(&existing, "old-existing").unwrap();
        // A non-empty directory cannot be replaced by renaming a file over it.
        fs::create_dir_all(&blocked).unwrap();
        fs::write(blocked.join("keep"), "stay").unwrap();

        let s1 = stage.join("new/1");
        let s2 = stage.join("new/2");
        let s3 = stage.join("new/3");
        fs::write(&s1, "new-existing").unwrap();
        fs::write(&s2, "new-file").unwrap();
        fs::write(&s3, "wont-land").unwrap();

        let manifest = dest.join("manifest.json");
        fs::write(&manifest, "old-manifest").unwrap();
        let err = replace_files_atomically(
            &stage,
            &[(Some(s1), existing.clone()), (Some(s2), brand_new.clone()), (None, manifest.clone()), (Some(s3), blocked.clone())],
        );
        assert!(err.is_err());
        // Earlier swaps were rolled back: existing restored, newly created removed.
        assert_eq!(fs::read_to_string(&existing).unwrap(), "old-existing");
        assert!(!brand_new.exists());
        assert!(blocked.is_dir());
        assert_eq!(fs::read_to_string(&manifest).unwrap(), "old-manifest");

        // The last source disappeared after preparation. Undo the replacement,
        // the newly installed file, and the manifest removal.
        fs::write(stage.join("new/1"), "new-existing").unwrap();
        fs::write(stage.join("new/2"), "new-file").unwrap();
        let err = replace_files_atomically(&stage, &[
            (Some(stage.join("new/1")), existing.clone()),
            (Some(stage.join("new/2")), brand_new.clone()),
            (None, manifest.clone()),
            (None, dest.join("already-absent")),
            (Some(stage.join("new/missing")), dest.join("missing")),
        ]);
        assert!(err.is_err());
        assert!(!err.unwrap_err().contains("could not restore"));
        assert_eq!(fs::read_to_string(&existing).unwrap(), "old-existing");
        assert!(!brand_new.exists());
        assert_eq!(fs::read_to_string(&manifest).unwrap(), "old-manifest");

        // Happy path: all files land cleanly and stale manifest is removed.
        let ok1 = stage.join("new/ok1");
        let ok2 = stage.join("new/ok2");
        fs::write(&ok1, "v2-existing").unwrap();
        fs::write(&ok2, "v2-brand-new").unwrap();
        replace_files_atomically(&stage, &[(Some(ok1), existing.clone()), (Some(ok2), brand_new.clone()), (None, manifest.clone())]).unwrap();
        assert!(!manifest.exists());
        replace_files_atomically(&stage, &[(None, manifest)]).unwrap();
        assert_eq!(fs::read_to_string(&existing).unwrap(), "v2-existing");
        assert_eq!(fs::read_to_string(&brand_new).unwrap(), "v2-brand-new");

        let _ = fs::remove_dir_all(root);
    }
}
