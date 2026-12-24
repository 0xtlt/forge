//! `forge self-update` (replace `forge` and bundled backends from GitHub releases),
//! `forge --forge-version`, and backend downloads for `forge setup` ([`download_backend`]).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::file_lock::LockedFile;
use crate::front::PLUGIN;
use serde_json::Value;
use crate::{private_tmp, sha256, sshsig, store};

pub const DEFAULT_REPO: &str = "0xtlt/forge";
pub const NIGHTLY: &str = "nightly";
pub const STABLE_TOOLCHAIN: &str = STABLE_TOOLCHAINS[0];
/// Stable rustc toolchains Forge ships prebuilt backends for (primary first).
pub const STABLE_TOOLCHAINS: &[&str] = &["1.100.1", "1.99.1"];
pub const RELEASE_TARGETS: &[&str] =
    &["aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-pc-windows-msvc"];

const SUMS: &str = "SHA256SUMS.txt";
const BACKUP_TAG: &str = "update-backup";
/// Failed rollbacks rename their backup dir here so old-backup cleanup never deletes it.
const RECOVERY_TAG: &str = "update-recovery";
const LOCK_FILE: &str = ".self-update.lock";
const ALLOWED_SIGNERS: &str = include_str!("../../../keys/allowed_signers");
const SIGNER_IDENTITY: &str = "releases@forge.prismsdk.dev";
const SIGNATURE_NAMESPACE: &str = "file";

pub(crate) const DEFAULT_BIN_NAME: &str = "forge";
pub(crate) const ALIAS_BIN_NAME: &str = "rforge";
pub(crate) const BIN_NAME_FILE: &str = "bin-name";

fn io_err(p: &Path, e: std::io::Error) -> String { format!("{}: {e}", p.display()) }

fn remove_file_if_exists(path: &Path) -> std::io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        res => res,
    }
}

fn forge_bin() -> PathBuf {
    Path::new("bin").join(format!("{DEFAULT_BIN_NAME}{}", std::env::consts::EXE_SUFFIX))
}

fn strip_exe_suffix(name: &str) -> &str {
    if name.len() > 4 && name[name.len() - 4..].eq_ignore_ascii_case(".exe") { &name[..name.len() - 4] } else { name }
}

pub(crate) fn bin_name_stem(name: &str) -> &str {
    if cfg!(windows) { strip_exe_suffix(name) } else { name }
}

/// Reserved compiler drivers, Rust toolchain binaries, and Windows device names.
fn is_reserved_bin_name(name: &str) -> bool {
    let stem = strip_exe_suffix(name).to_ascii_lowercase();
    matches!(
        stem.as_str(),
        "cc" | "c++" | "gcc" | "g++" | "clang" | "clang++" | "ld" | "lld"
            | "cargo" | "rustc" | "rustup" | "con" | "prn" | "aux" | "nul"
            | "com1" | "com2" | "com3" | "com4" | "com5" | "com6" | "com7" | "com8" | "com9"
            | "lpt1" | "lpt2" | "lpt3" | "lpt4" | "lpt5" | "lpt6" | "lpt7" | "lpt8" | "lpt9"
    )
}

/// Checks `^[A-Za-z0-9][A-Za-z0-9._-]*$` (also after stripping `.exe` on Windows) and excludes reserved names.
pub(crate) fn valid_bin_name(name: &str) -> bool {
    let ok = |s: &str| {
        let bytes = s.as_bytes();
        !bytes.is_empty()
            && bytes[0].is_ascii_alphanumeric()
            && bytes[1..].iter().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    ok(name) && ok(bin_name_stem(name)) && !is_reserved_bin_name(name)
}

pub(crate) fn bin_file_name(name: &str) -> String {
    format!("{}{}", bin_name_stem(name), std::env::consts::EXE_SUFFIX)
}

fn normalize_bin_stem(raw: &str) -> Option<String> {
    if !valid_bin_name(raw) {
        return None;
    }
    let stem = bin_name_stem(raw);
    Some(if stem.eq_ignore_ascii_case(DEFAULT_BIN_NAME) { DEFAULT_BIN_NAME } else { stem }.to_string())
}

fn file_name_stem(path: &Path) -> Option<String> {
    normalize_bin_stem(path.file_name()?.to_str()?)
}

pub(crate) fn read_recorded_bin_name(home: &Path) -> Option<String> {
    let path = home.join(BIN_NAME_FILE);
    let md = fs::symlink_metadata(&path).ok()?;
    if !md.file_type().is_file() || md.len() > 256 {
        return None;
    }
    normalize_bin_stem(fs::read_to_string(&path).ok()?.trim())
}

pub(crate) fn write_recorded_bin_name(home: &Path, name: &str) -> std::io::Result<()> {
    let Some(stem) = normalize_bin_stem(name) else {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("invalid binary name: {name}")));
    };
    store::write_private_file_atomic(&home.join(BIN_NAME_FILE), format!("{stem}\n").as_bytes())
}

fn single_installed_bin(bin_dir: &Path) -> Option<String> {
    let mut found = None;
    for entry in fs::read_dir(bin_dir).ok()?.flatten() {
        let Ok(md) = fs::symlink_metadata(entry.path()) else { continue };
        if !md.file_type().is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else { continue };
        if name.starts_with('.') || name.ends_with(".debug") || (cfg!(windows) && !name.to_ascii_lowercase().ends_with(".exe")) {
            continue;
        }
        let Some(stem) = normalize_bin_stem(&name) else { continue };
        if stem == DEFAULT_BIN_NAME {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(stem);
    }
    found
}

/// Resolves the logical CLI binary name installed under `home`.
pub(crate) fn installed_bin_name_for(home: &Path, current_exe: Option<&Path>, argv0: Option<&Path>) -> String {
    if let Some(recorded) = read_recorded_bin_name(home) {
        return recorded;
    }
    let bin_dir = home.join("bin");
    if fs::symlink_metadata(bin_dir.join(bin_file_name(DEFAULT_BIN_NAME))).is_ok() {
        return DEFAULT_BIN_NAME.to_string();
    }
    if let (Ok(bin_canon), Some(exe_canon)) = (bin_dir.canonicalize(), current_exe.and_then(|p| p.canonicalize().ok()))
        && exe_canon.parent() == Some(bin_canon.as_path())
        && let Some(stem) = file_name_stem(&exe_canon)
    {
        return stem;
    }
    for cand in [argv0, current_exe] {
        if let Some(name) = cand.and_then(file_name_stem).filter(|n| n != DEFAULT_BIN_NAME) {
            return name;
        }
    }
    single_installed_bin(&bin_dir).unwrap_or_else(|| DEFAULT_BIN_NAME.to_string())
}

pub(crate) fn installed_bin_name(home: &Path) -> String {
    let exe = std::env::current_exe().ok();
    let argv0 = std::env::args_os().next().map(PathBuf::from);
    installed_bin_name_for(home, exe.as_deref(), argv0.as_deref())
}

#[derive(Debug, Clone, PartialEq)]
pub struct BuildInfo {
    pub version: String,
    pub git_sha: Option<String>,
    pub channel: String,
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

pub fn toolchain_channel(toml: &str) -> Option<String> {
    toml.lines().map(str::trim).filter(|l| !l.starts_with('#')).find_map(|l| {
        let v = l.strip_prefix("channel")?.trim_start().strip_prefix('=')?.trim().strip_prefix('"')?.split('"').next()?;
        (!v.is_empty()).then(|| v.to_string())
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Latest,
    Nightly,
    Tag(String),
}

impl Request {
    pub(crate) fn resolve(&self, repo: &str) -> Result<String, String> {
        match self {
            Request::Latest => latest_tag(repo),
            Request::Nightly => latest_nightly(repo, &fetch),
            Request::Tag(tag) => Ok(tag.clone()),
        }
    }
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
    \x20 --nightly        the latest nightly pre-release\n\
    \x20 --check          print the installed and available versions, change nothing\n\
    \x20 --force          reinstall even if it is the installed version\n\
    environment: FORGE_HOME (default ~/.forge), FORGE_REPO (default 0xtlt/forge), FORGE_OFFLINE=1 (disable network)";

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
    Ok(Request::Tag(if raw.as_bytes()[0].is_ascii_digit() { format!("v{raw}") } else { raw.to_string() }))
}

pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options { request: Request::Latest, check: false, force: false };
    let mut chosen: Option<(&str, Request)> = None;
    let mut choose = |flag: &'static str, r: Request| -> Result<(), String> {
        match &chosen {
            Some((prev, req)) if *req != r => Err(format!("{prev} and {flag} name different releases")),
            _ => { chosen = Some((flag, r)); Ok(()) }
        }
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--check" => o.check = true,
            "--force" | "-f" => o.force = true,
            "--nightly" => choose("--nightly", Request::Nightly)?,
            "--stable" => choose("--stable", Request::Latest)?,
            "--version" | "-V" => {
                let flag = if a == "-V" { "-V" } else { "--version" };
                choose(flag, normalize_tag(it.next().ok_or(format!("{flag} needs a tag"))?)?)?
            }
            _ if a.starts_with("--version=") => choose("--version", normalize_tag(&a["--version=".len()..])?)?,
            "-h" | "--help" => return Err(String::new()),
            _ => return Err(format!("unknown argument: {a}")),
        }
    }
    o.request = chosen.map_or(Request::Latest, |(_, r)| r);
    Ok(o)
}

pub fn asset_name(tag: &str, target: &str) -> String { format!("forge-{tag}-{target}.tar.gz") }

pub fn download_url(repo: &str, tag: &str, file: &str) -> String {
    format!("https://github.com/{repo}/releases/download/{tag}/{file}")
}

pub fn tag_from_latest_url(url: &str) -> Option<String> {
    let tag = url.trim().split("/releases/tag/").nth(1)?.split(['?', '#', '/']).next()?;
    match normalize_tag(tag).ok()? {
        Request::Tag(t) if nightly_date(&t).is_none() => Some(t),
        _ => None,
    }
}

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

pub fn expected_sum(text: &str, name: &str) -> Result<String, String> {
    let sums = parse_sums(text)?;
    let mut found = sums.iter().filter(|(_, n)| n == name);
    match (found.next(), found.next()) {
        (Some((h, _)), None) => Ok(h.clone()),
        (Some(_), Some(_)) => Err(format!("{SUMS} lists {name} twice")),
        (None, _) => Err(format!("{SUMS} does not list {name}")),
    }
}

pub fn verify(data: &[u8], sums: &str, name: &str) -> Result<(), String> {
    let expected = expected_sum(sums, name)?;
    if sha256::matches(data, &expected) {
        Ok(())
    } else {
        Err(format!("SHA-256 mismatch for {name}: expected {expected}, got {}", sha256::hex_of(data)))
    }
}

pub fn up_to_date(current: &BuildInfo, request: &Request, tag: &str, remote_sha: Option<&str>) -> bool {
    match request {
        Request::Nightly => {
            current.channel == NIGHTLY && matches!((current.git_sha.as_deref(), remote_sha), (Some(a), Some(b)) if a == b)
        }
        Request::Tag(_) if nightly_date(tag).is_some() => current.channel == NIGHTLY && current.version == tag,
        _ => current.channel == "stable" && current.version == tag,
    }
}

/// `-q` must be first to ignore `~/.curlrc`. Retries happen in Rust so partial stdout is never concatenated.
const CURL_ARGS: &[&str] = &["-q", "--proto", "=https", "--tlsv1.2", "-fsSL", "--connect-timeout", "15", "--max-time", "300"];
const CURL_RETRIES: u32 = 3;

fn curl_with(bin: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let mut last_err = String::new();
    for attempt in 0..=CURL_RETRIES {
        let out = crate::child::output(Command::new(bin).args(CURL_ARGS).args(args))
            .map_err(|e| format!("curl: {e} (self-update needs curl on PATH)"))?;
        if out.status.success() {
            return Ok(out.stdout);
        }
        last_err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if last_err.contains("returned error: 404") {
            break;
        }
        if attempt < CURL_RETRIES && !cfg!(test) {
            std::thread::sleep(std::time::Duration::from_secs(1 << attempt));
        }
    }
    Err(format!("download failed: {}: {last_err}", args.last().copied().unwrap_or("")))
}

fn curl(args: &[&str]) -> Result<Vec<u8>, String> { curl_with(Path::new("curl"), args) }

pub(crate) fn fetch(url: &str) -> Result<Vec<u8>, String> { curl(&[url]) }

pub(crate) fn release_repo() -> Result<String, String> {
    let repo = std::env::var("FORGE_REPO").ok().filter(|r| !r.is_empty()).unwrap_or_else(|| DEFAULT_REPO.into());
    if !valid_repo(&repo) {
        return Err(format!("FORGE_REPO must look like owner/repo, got {repo:?}"));
    }
    Ok(repo)
}

fn latest_tag(repo: &str) -> Result<String, String> {
    let url = format!("https://github.com/{repo}/releases/latest");
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let effective = curl(&["-o", null, "-w", "%{url_effective}", &url])?;
    tag_from_latest_url(&String::from_utf8_lossy(&effective))
        .ok_or_else(|| format!("{repo} has no stable release yet (try --nightly)"))
}

/// Keep syntax narrow: `Trust::for_tag` exempts these tags from the stable signature requirement.
fn nightly_date(tag: &str) -> Option<&str> {
    if tag == NIGHTLY {
        return Some("");
    }
    let (date, suffix) = tag.strip_prefix("nightly-")?.split_at_checked(10)?;
    if !suffix.is_empty() {
        let suffix = suffix.strip_prefix('-')?;
        if !suffix.as_bytes().first()?.is_ascii_alphanumeric()
            || !suffix.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
        {
            return None;
        }
    }
    if !date.bytes().enumerate().all(|(i, b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() }) {
        return None;
    }
    let (month, day) = (date[5..7].parse::<u8>().ok()?, date[8..].parse::<u8>().ok()?);
    ((1..=12).contains(&month) && (1..=31).contains(&day)).then_some(date)
}

/// Ranks nightly pre-releases by UTC date, then publication time and release ID.
fn latest_nightly(repo: &str, fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<String, String> {
    let mut best = None;
    for page in 1.. {
        let url = format!("https://api.github.com/repos/{repo}/releases?per_page=100&page={page}");
        let data = fetch(&url).map_err(|e| {
            format!("{e}. If GitHub rate-limited the request, pin a build with --version nightly-YYYY-MM-DD")
        })?;
        let releases: Vec<Value> = serde_json::from_slice(&data).map_err(|e| format!("invalid release list for {repo}: {e}"))?;
        for release in &releases {
            if release["draft"] != false || release["prerelease"] != true {
                continue;
            }
            let Some(tag) = release["tag_name"].as_str() else { continue };
            let Some(date) = nightly_date(tag) else { continue };
            let published = release["published_at"].as_str().unwrap_or_default();
            let id = release["id"].as_u64().unwrap_or_default();
            best = best.max(Some((date.to_owned(), published.to_owned(), id, tag.to_owned())));
        }
        if releases.len() < 100 {
            break;
        }
    }
    best.map(|(_, _, _, tag)| tag).ok_or_else(|| format!("{repo} has no nightly pre-release yet"))
}

fn manifest_sha(json: &str) -> Option<String> {
    serde_json::from_str::<Value>(json).ok()?["git_sha"].as_str().map(String::from)
}

fn manifest_toolchain(json: &str) -> Option<String> {
    serde_json::from_str::<Value>(json).ok()?["rustc_toolchain"].as_str().map(str::trim).filter(|t| !t.is_empty()).map(String::from)
}

pub fn valid_repo(repo: &str) -> bool {
    let ok = |p: &str| !p.is_empty() && !p.starts_with('.') && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    matches!(repo.split_once('/'), Some((o, r)) if ok(o) && ok(r))
}

fn valid_toolchain(tc: &str) -> bool {
    !tc.is_empty() && !tc.starts_with('-') && tc.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn cmd(args: &[String]) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(e) if e.is_empty() => { println!("{USAGE}"); return 0; }
        Err(e) => { eprintln!("forge self-update: {e}\n{USAGE}"); return 2; }
    };
    match run(&opts) {
        Ok(()) => 0,
        Err(e) => { eprintln!("forge self-update: {e}"); 1 }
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
    let repo = release_repo()?;
    let target = crate::wrapper::HOST_TARGET;
    if !RELEASE_TARGETS.contains(&target) {
        return Err(format!("no prebuilt release for {target}: build Forge from source (see README.md)"));
    }
    let tag = opts.request.resolve(&repo)?;
    let remote_sha = match opts.request {
        Request::Nightly => manifest_sha(&String::from_utf8_lossy(&curl(&[&download_url(&repo, &tag, "manifest.json")])?)),
        _ => None,
    };
    let fresh = up_to_date(&current, &opts.request, &tag, remote_sha.as_deref());
    if opts.check {
        let cmd_name = installed_bin_name(&store::forge_home());
        println!("installed  {}", current.headline());
        let short = remote_sha.as_deref().map(|s| format!(" ({})", s.chars().take(12).collect::<String>())).unwrap_or_default();
        println!("available  {tag}{short} for {target}");
        if fresh {
            println!("up to date");
        } else {
            let args = match &opts.request {
                Request::Latest => String::new(),
                Request::Nightly => " --nightly".into(),
                Request::Tag(tag) => format!(" --version {tag}"),
            };
            println!("update available: {cmd_name} self-update{args}");
        }
        return Ok(());
    }
    if fresh && !opts.force {
        println!("forge {tag} is already installed (--force reinstalls it)");
        return Ok(());
    }
    install(&repo, &tag, target)
}

pub(crate) fn rustup_install_args(tc: &str) -> Vec<&str> {
    let mut args = vec!["toolchain", "install", tc, "--profile", "minimal"];
    args.extend(["llvm-tools", "clippy", "rustfmt"].into_iter().flat_map(|c| ["--component", c]));
    if tc.contains("nightly") {
        args.extend(["--component", "rustc-dev", "--component", "rust-src"]);
    }
    args
}

fn install(repo: &str, tag: &str, target: &str) -> Result<(), String> {
    let home = store::forge_home();
    store::create_private_dir_all(&home).map_err(|e| io_err(&home, e))?;
    // Stage inside FORGE_HOME so final renames stay on one filesystem.
    let stage = private_tmp::PrivateDir::new_in(&home, "self-update").map_err(|e| io_err(&home, e))?;
    let asset = asset_name(tag, target);
    eprintln!("forge: downloading {asset} from {repo}");
    let archive = fetch_verified(&fetch, repo, tag, &asset, &Trust::ChecksumOnly)?;
    eprintln!("forge: SHA-256 verified");

    let unpacked = unpack_archive(&stage, &asset, &archive)?;
    regular_dir(&unpacked.join("bin"))?;
    let plugins = bundled_plugins(&unpacked)?;
    let new_bin = regular_file(&unpacked.join(forge_bin()))?;
    if !crate::child::output(Command::new(&new_bin).arg("--forge-version")).is_ok_and(|o| o.status.success()) {
        return Err(format!("the forge binary in {asset} does not run on this machine"));
    }

    let target_bin = installed_bin_name(&home);
    if target_bin != DEFAULT_BIN_NAME
        && !crate::child::output(Command::new(&new_bin).args(["setup", "--supports-bin-name"])).is_ok_and(|o| o.status.success())
    {
        return Err(format!(
            "Forge {tag} does not support custom binary name `{target_bin}`; try `{target_bin} self-update --nightly` or a release that supports --bin-name (nothing was changed)"
        ));
    }

    // Install required toolchain before touching the live installation.
    let manifest = unpacked.join("manifest.json");
    if let Some(tc) = fs::read_to_string(&manifest).ok().and_then(|j| manifest_toolchain(&j)) {
        if !valid_toolchain(&tc) {
            return Err(format!("manifest.json names an invalid toolchain {tc:?}; nothing was changed"));
        }
        eprintln!("forge: installing the {tc} toolchain the backend needs (rustup)");
        if !Command::new("rustup").args(rustup_install_args(&tc)).status().is_ok_and(|s| s.success()) {
            return Err(format!("rustup could not install the {tc} toolchain; nothing was changed"));
        }
    }

    let mut non_bin_files = plugins.clone();
    let has_manifest = if manifest.is_file() {
        regular_file(&manifest)?;
        non_bin_files.push(PathBuf::from("manifest.json"));
        true
    } else {
        false
    };
    // Run the new binary's `setup` inside the isolated staging dir so failed marker writes never touch live home.
    let prepared = stage.path().canonicalize().map_err(|e| io_err(stage.path(), e))?;
    for file in non_bin_files.iter().chain(std::iter::once(&forge_bin())) {
        let staged = prepared.join(file);
        let parent = staged.parent().expect("staged file has a parent");
        store::create_private_dir_all(parent).map_err(|e| io_err(parent, e))?;
        fs::rename(unpacked.join(file), &staged).map_err(|e| io_err(&staged, e))?;
    }
    let setup = crate::child::output(
        Command::new(prepared.join(forge_bin()))
            .env("FORGE_HOME", &prepared)
            .env_remove("FORGE_BACKEND")
            .env("FORGE_OFFLINE", "1")
            .arg("setup")
            .stderr(std::process::Stdio::inherit()),
    )
    .map_err(|e| format!("could not run the new forge setup: {e}"))?;
    if !setup.status.success() {
        eprint!("{}", String::from_utf8_lossy(&setup.stdout));
        return Err(format!("the new forge setup failed ({}); the installed files were left in place", setup.status));
    }
    for plugin in plugins {
        let marker = crate::front::version_marker(&plugin);
        let staged = prepared.join(&marker);
        match fs::symlink_metadata(&staged) {
            Ok(m) if m.is_file() => non_bin_files.push(marker),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("forge: setup produced no toolchain marker for {}", plugin.display());
            }
            Ok(_) => return Err(format!("{} is not a regular file", staged.display())),
            Err(e) => return Err(io_err(&staged, e)),
        }
    }
    let mut swaps = Vec::with_capacity(non_bin_files.len() + 3);
    for file in non_bin_files {
        let dest = home.join(&file);
        if let Some(parent) = dest.parent().filter(|p| *p != home) {
            store::create_private_dir_all(parent).map_err(|e| io_err(parent, e))?;
            reject_symlink(parent)?;
        }
        swaps.push((Some(prepared.join(file)), dest));
    }
    if !has_manifest {
        swaps.push((None, home.join("manifest.json")));
    }
    stage_binary_swaps(&home, &prepared, &target_bin, &mut swaps)?;
    replace_files_atomically(&home, &swaps)?;
    println!("forge {tag} installed in {}", home.display());
    Ok(())
}

fn stage_binary_swaps(
    home: &Path,
    prepared: &Path,
    target_bin: &str,
    swaps: &mut Vec<(Option<PathBuf>, PathBuf)>,
) -> Result<(), String> {
    let target_bin = normalize_bin_stem(target_bin).ok_or_else(|| format!("invalid binary name: {target_bin}"))?;
    let bin_dir = home.join("bin");
    store::create_private_dir_all(&bin_dir).map_err(|e| io_err(&bin_dir, e))?;
    reject_symlink(&bin_dir)?;

    let staged_bin = prepared.join(forge_bin());
    swaps.push((Some(staged_bin.clone()), bin_dir.join(bin_file_name(&target_bin))));

    if target_bin == DEFAULT_BIN_NAME {
        #[cfg(unix)]
        {
            let alias_staged = prepared.join("bin").join(ALIAS_BIN_NAME);
            let _ = fs::remove_file(&alias_staged);
            std::os::unix::fs::symlink(DEFAULT_BIN_NAME, &alias_staged).map_err(|e| io_err(&alias_staged, e))?;
            swaps.push((Some(alias_staged), bin_dir.join(ALIAS_BIN_NAME)));
        }
        #[cfg(windows)]
        {
            let alias_file = bin_file_name(ALIAS_BIN_NAME);
            let alias_staged = prepared.join("bin").join(&alias_file);
            fs::copy(&staged_bin, &alias_staged).map_err(|e| io_err(&alias_staged, e))?;
            swaps.push((Some(alias_staged), bin_dir.join(&alias_file)));
        }
        let bin_name_dest = home.join(BIN_NAME_FILE);
        if fs::symlink_metadata(&bin_name_dest).is_ok() {
            swaps.push((None, bin_name_dest));
        }
    } else {
        let staged_name = prepared.join(BIN_NAME_FILE);
        store::create_private_file(&staged_name)
            .and_then(|mut f| std::io::Write::write_all(&mut f, format!("{target_bin}\n").as_bytes()))
            .map_err(|e| io_err(&staged_name, e))?;
        swaps.push((Some(staged_name), home.join(BIN_NAME_FILE)));
    }
    Ok(())
}

pub(crate) enum Trust {
    Signed(Vec<sshsig::Signer>),
    ChecksumOnly,
}

impl Trust {
    /// Only nightly releases are unsigned (SECURITY.md).
    pub(crate) fn for_tag(tag: &str) -> Trust {
        if nightly_date(tag).is_some() { Trust::ChecksumOnly } else { Trust::Signed(sshsig::parse_allowed_signers(ALLOWED_SIGNERS)) }
    }
}

/// Checks signature (when `Trust::Signed`) before fetching the archive, then verifies SHA-256.
fn fetch_verified(fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>, repo: &str, tag: &str, asset: &str, trust: &Trust) -> Result<Vec<u8>, String> {
    let sums = fetch(&download_url(repo, tag, SUMS))?;
    if let Trust::Signed(signers) = trust {
        let name = format!("{SUMS}.sig");
        let sig = fetch(&download_url(repo, tag, &name)).map_err(|e| format!("the {tag} release has no signature ({name}): {e}"))?;
        sshsig::verify(&String::from_utf8_lossy(&sig), &sums, signers, SIGNER_IDENTITY, SIGNATURE_NAMESPACE)
            .map_err(|e| format!("{SUMS} of the {tag} release: {e}"))?;
    }
    let archive = fetch(&download_url(repo, tag, asset))?;
    verify(&archive, &String::from_utf8_lossy(&sums), asset)?;
    Ok(archive)
}

fn unpack_archive(stage: &private_tmp::PrivateDir, asset: &str, archive: &[u8]) -> Result<PathBuf, String> {
    let tarball = stage.path().join(asset);
    stage.create_file(asset).and_then(|mut f| std::io::Write::write_all(&mut f, archive)).map_err(|e| io_err(&tarball, e))?;
    let unpacked = stage.path().join("unpacked");
    store::create_private_dir_all(&unpacked).map_err(|e| io_err(&unpacked, e))?;
    let status = Command::new("tar").arg("-xzf").arg(&tarball).arg("-C").arg(&unpacked).status().map_err(|e| format!("tar: {e}"))?;
    if !status.success() {
        return Err(format!("tar could not unpack {asset}"));
    }
    Ok(unpacked)
}

fn bundled_plugins(unpacked: &Path) -> Result<Vec<PathBuf>, String> {
    let unpacked_backend = regular_dir(&unpacked.join("backend"))?;
    regular_file(&unpacked_backend.join(PLUGIN))?;
    let mut plugins = vec![Path::new("backend").join(PLUGIN)];
    if let Ok(rd) = fs::read_dir(&unpacked_backend) {
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            if !fs::symlink_metadata(&path).is_ok_and(|md| md.file_type().is_dir()) {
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
    Ok(plugins)
}

pub(crate) fn setup_release(build: &BuildInfo, requested: Option<&Request>) -> Result<Request, String> {
    match (requested, build.channel.as_str()) {
        (Some(Request::Latest), _) => Err("--version must name a release (vX.Y.Z or nightly)".into()),
        (Some(request), _) => Ok(request.clone()),
        // Pin implicit downloads to this binary's exact release even after a newer nightly ships.
        (None, "stable" | NIGHTLY) => Ok(Request::Tag(build.version.clone())),
        (None, "nix") => Err("this forge is managed by Nix, which provides its backend (FORGE_BACKEND)".into()),
        (None, _) => Err(format!("this forge ({}) was built from source, so no release is known to match it", build.version)),
    }
}

pub(crate) struct Downloaded {
    _stage: private_tmp::PrivateDir,
    pub tag: String,
    pub asset: String,
    pub signed: bool,
    pub unpacked: PathBuf,
    pub plugins: Vec<PathBuf>,
    pub manifest: Option<PathBuf>,
    pub toolchain: Option<String>,
}

pub(crate) fn download_backend(
    home: &Path,
    repo: &str,
    tag: &str,
    same_commit: Option<&str>,
    fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>,
    trust: &Trust,
) -> Result<Downloaded, String> {
    let target = crate::wrapper::HOST_TARGET;
    if !RELEASE_TARGETS.contains(&target) {
        return Err(format!("there is no prebuilt release for {target}"));
    }
    let asset = asset_name(tag, target);
    let stage = private_tmp::PrivateDir::new_in(home, "setup-download").map_err(|e| io_err(home, e))?;
    eprintln!("forge: downloading {asset} from {repo}");
    let archive = fetch_verified(fetch, repo, tag, &asset, trust)?;
    let signed = matches!(trust, Trust::Signed(_));
    eprintln!("forge: {}", if signed { "signature and SHA-256 verified" } else { "SHA-256 verified (nightly releases are not signed)" });
    let unpacked = unpack_archive(&stage, &asset, &archive)?;
    let plugins: Vec<PathBuf> = bundled_plugins(&unpacked)?.into_iter().map(|p| unpacked.join(p)).collect();
    // Tighten unpacked modes so only the owning user can modify backend dirs/plugins.
    #[cfg(unix)]
    for plugin in &plugins {
        use std::os::unix::fs::PermissionsExt;
        for dir in plugin.ancestors().skip(1).take_while(|d| d.starts_with(unpacked.join("backend"))) {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| io_err(dir, e))?;
        }
        fs::set_permissions(plugin, fs::Permissions::from_mode(0o644)).map_err(|e| io_err(plugin, e))?;
    }
    let path = unpacked.join("manifest.json");
    let manifest = fs::symlink_metadata(&path).is_ok().then(|| regular_file(&path)).transpose()?;
    let text = manifest.as_deref().and_then(|m| fs::read_to_string(m).ok());
    let toolchain = text.as_deref().and_then(manifest_toolchain);
    if let Some(tc) = toolchain.as_deref().filter(|tc| !valid_toolchain(tc)) {
        return Err(format!("manifest.json names an invalid toolchain {tc:?}"));
    }
    if let (Some(want), Some(got)) = (same_commit, text.as_deref().and_then(manifest_sha))
        && want != got
    {
        let short = |s: &str| s.chars().take(12).collect::<String>();
        return Err(format!(
            "the {tag} release is now built from {}, and this forge from {}: their backends may not match.\n\
             `forge self-update --nightly` installs the newer forge with its backend",
            short(&got),
            short(want)
        ));
    }
    Ok(Downloaded { _stage: stage, tag: tag.into(), asset, signed, unpacked, plugins, manifest, toolchain })
}

fn archive_entry(p: &Path, dir: bool) -> Result<PathBuf, String> {
    let name = || p.file_name().and_then(|n| n.to_str()).unwrap_or("?");
    match fs::symlink_metadata(p) {
        Ok(m) if (dir && m.file_type().is_dir()) || (!dir && m.file_type().is_file()) => Ok(p.to_path_buf()),
        Ok(_) if dir => Err(format!("{} in the archive is not a directory", p.display())),
        Ok(_) => Err(format!("{} in the archive is not a regular file", p.display())),
        Err(_) if dir => Err(format!("the archive has no {} directory", name())),
        Err(_) => Err(format!("the archive has no {}", name())),
    }
}

fn regular_dir(p: &Path) -> Result<PathBuf, String> { archive_entry(p, true) }
fn regular_file(p: &Path) -> Result<PathBuf, String> { archive_entry(p, false) }

fn reject_symlink(p: &Path) -> Result<(), String> {
    if fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("refusing to install into symlinked directory {}", p.display()));
    }
    Ok(())
}

/// Serializes updates via lock file, backs up all targets, and rolls back on any swap failure.
fn replace_files_atomically(home: &Path, swaps: &[(Option<PathBuf>, PathBuf)]) -> Result<(), String> {
    let _lock = {
        let path = home.join(LOCK_FILE);
        let mut options = fs::File::options();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
        let file = options.open(&path).map_err(|e| io_err(&path, e))?;
        LockedFile::exclusive(file).map_err(|e| io_err(&path, e))?
    };
    #[cfg(windows)]
    remove_old_backups(home);
    let backup_dir = private_tmp::PrivateDir::new_in(home, BACKUP_TAG).map_err(|e| io_err(home, e))?;
    // Windows cannot overwrite a running executable, so move destinations aside first.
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
            None => remove_file_if_exists(to),
        };
        if let Err(e) = result {
            let undo = if moved { backups.len() } else { idx };
            return Err(restore_files(io_err(to, e), &backups[..undo], backup_dir));
        }
    }
    Ok(())
}

/// Prunes Windows backup dirs older than 24h left behind when a running `forge.exe` prevented deletion.
#[cfg(windows)]
fn remove_old_backups(home: &Path) {
    let prefix = format!("forge-{BACKUP_TAG}-");
    let Ok(entries) = fs::read_dir(home) else { return };
    for entry in entries.flatten() {
        let old = entry.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > std::time::Duration::from_secs(24 * 60 * 60));
        if old && entry.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)) && entry.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn back_up(to: &Path, dst: &Path, moved: bool) -> Result<Option<PathBuf>, String> {
    match fs::symlink_metadata(to) {
        Ok(md) if md.file_type().is_file() && moved => fs::rename(to, dst).map_err(|e| io_err(to, e))?,
        Ok(md) if md.file_type().is_file() => {
            fs::hard_link(to, dst).or_else(|_| fs::copy(to, dst).map(|_| ())).map_err(|e| io_err(dst, e))?
        }
        Ok(md) if md.is_symlink() => {
            #[cfg(unix)]
            {
                let target = fs::read_link(to).map_err(|e| io_err(to, e))?;
                std::os::unix::fs::symlink(&target, dst).map_err(|e| io_err(dst, e))?;
            }
            #[cfg(not(unix))]
            if moved { fs::rename(to, dst).map_err(|e| io_err(to, e))?; } else { fs::hard_link(to, dst).map_err(|e| io_err(dst, e))?; }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_err(to, e)),
        Ok(_) => return Err(format!("{} is not an installed file", to.display())),
    }
    Ok(Some(dst.to_path_buf()))
}

fn restore_files(mut error: String, completed: &[(&Path, Option<PathBuf>)], backups: private_tmp::PrivateDir) -> String {
    let mut stuck = Vec::new();
    for (dest, backup) in completed.iter().rev() {
        let result = match backup {
            Some(b) => fs::rename(b, dest),
            None => remove_file_if_exists(dest),
        };
        if let Err(e) = result {
            stuck.push((dest, backup, e));
        }
    }
    if stuck.is_empty() {
        return error;
    }
    // Rename backup dir to recovery prefix so future 24h cleanup never removes it.
    let from = backups.keep();
    let to = recovery_dir(&from);
    let kept = match to.as_deref().map(|to| fs::rename(&from, to)) {
        Some(Ok(())) => to.unwrap_or_default(),
        _ => from.clone(),
    };
    for (dest, backup, e) in stuck {
        error.push_str(&format!("\ncould not restore {}: {e}", dest.display()));
        if let Some(b) = backup.as_deref().and_then(|b| b.strip_prefix(&from).ok()) {
            error.push_str(&format!(" (backup {})", kept.join(b).display()));
        }
    }
    error.push_str(&format!("\nbackups kept in {}", kept.display()));
    error
}

fn recovery_dir(backups: &Path) -> Option<PathBuf> {
    let id = backups.file_name()?.to_str()?.strip_prefix(&format!("forge-{BACKUP_TAG}-"))?;
    Some(backups.with_file_name(format!("forge-{RECOVERY_TAG}-{id}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_stage_dest(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let root = store::test_dir(name);
        let (stage, dest) = (root.join("stage"), root.join("dest"));
        for d in [&stage, &dest] { fs::create_dir_all(d).unwrap(); }
        #[cfg(unix)]
        fs::set_permissions(&stage, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        (root, stage, dest)
    }

    #[test]
    fn cli_tags_repo_urls_curl_and_rustup_args() {
        assert!(valid_repo("0xtlt/forge") && valid_repo("a-b/c_d.e") && ["", "forge", "a/b/c", "/b", "a/", "a b/c", "a/..", "a/b?x", "a/\"b"].iter().all(|b| !valid_repo(b)));
        assert!(manifest_toolchain(r#"{"rustc_toolchain":"nightly-2026-11-01"}"#).as_deref() == Some("nightly-2026-11-01") && valid_toolchain("nightly-2026-11-01") && !valid_toolchain("--x") && !valid_toolchain("a b"));

        let parse = |s: &[&str]| parse_args(&s.iter().map(|x| (*x).to_string()).collect::<Vec<_>>());
        let opt = |request, check, force| Options { request, check, force };
        for (argv, want) in [
            ([].as_slice(), opt(Request::Latest, false, false)), (["--nightly"].as_slice(), opt(Request::Nightly, false, false)),
            (["--version", "v0.1.0"].as_slice(), opt(Request::Tag("v0.1.0".into()), false, false)), (["--version=0.2.0"].as_slice(), opt(Request::Tag("v0.2.0".into()), false, false)),
            (["--stable", "--version", "latest"].as_slice(), opt(Request::Latest, false, false)), (["-V", "0.1.0"].as_slice(), opt(Request::Tag("v0.1.0".into()), false, false)),
            (["--check", "--nightly", "--force"].as_slice(), opt(Request::Nightly, true, true)),
        ] { assert_eq!(parse(argv), Ok(want), "{argv:?}"); }
        for (argv, want) in [
            (["--stable", "--nightly"].as_slice(), "--stable and --nightly name different releases"), (["-V", "0.1.0", "--nightly"].as_slice(), "-V and --nightly name different releases"),
            (["-V"].as_slice(), "-V needs a tag"), (["--version"].as_slice(), "--version needs a tag"), (["--bogus"].as_slice(), "unknown argument: --bogus"), (["--help"].as_slice(), ""),
        ] { assert_eq!(parse(argv), Err(want.into()), "{argv:?}"); }

        for (raw, want) in [("0.1.0", Request::Tag("v0.1.0".into())), ("v1.2.3-rc.1", Request::Tag("v1.2.3-rc.1".into())), ("NIGHTLY", Request::Nightly), ("latest", Request::Latest)] { assert_eq!(normalize_tag(raw), Ok(want)); }
        assert!(["", "../x", "v1/2", "-v1", "v1 2", "a;b"].iter().all(|b| normalize_tag(b).is_err()));
        assert_eq!([asset_name("v0.1.0", "aarch64-apple-darwin"), download_url("o/r", "v0.1.0", SUMS)],
            ["forge-v0.1.0-aarch64-apple-darwin.tar.gz", "https://github.com/o/r/releases/download/v0.1.0/SHA256SUMS.txt"]);
        assert!(RELEASE_TARGETS.iter().all(|t| crate::wrapper::host_supported(t) && (crate::wrapper::FORGE_TARGETS.contains(t) || crate::wrapper::is_experimental_windows(t))));
        let comps = |tc: &'static str| rustup_install_args(tc).windows(2).filter(|w| w[0] == "--component").map(|w| w[1]).collect::<Vec<_>>();
        assert_eq!((comps("1.100.1"), comps("nightly-2026-11-13")), (vec!["llvm-tools", "clippy", "rustfmt"], vec!["llvm-tools", "clippy", "rustfmt", "rustc-dev", "rust-src"]));
        for (url, want) in [("https://github.com/o/r/releases/tag/v0.3.1\n", Some("v0.3.1")), ("https://github.com/o/r/releases/tag/v0.3.1?x=1", Some("v0.3.1")), ("https://github.com/o/r/releases", None), ("https://github.com/o/r/releases/tag/nightly", None), ("https://github.com/o/r/releases/tag/nightly-2026-12-19", None)] {
            assert_eq!(tag_from_latest_url(url).as_deref(), want, "{url}");
        }
        assert!(CURL_ARGS[0] == "-q" && CURL_ARGS.windows(2).any(|w| w == ["--connect-timeout", "15"]) && CURL_ARGS.windows(2).any(|w| w == ["--max-time", "300"]) && !CURL_ARGS.contains(&"--retry"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir = private_tmp::PrivateDir::new("curl-test").unwrap();
            let mk = |n: &str, body: String| { let p = dir.path().join(n); fs::write(&p, body).unwrap(); fs::set_permissions(&p, fs::Permissions::from_mode(0o700)).unwrap(); p };
            let (c1, c2) = (dir.path().join("c1"), dir.path().join("c2"));
            let retry = mk("retry", format!("#!/bin/sh\nc=\"{}\"; n=0; [ -f \"$c\" ] && n=$(cat \"$c\"); n=$((n+1)); echo \"$n\" > \"$c\"\n[ \"$n\" -eq 1 ] && {{ printf 'partial'; exit 28; }}; printf 'complete-archive'\n", c1.display()));
            assert_eq!(curl_with(&retry, &["https://example.invalid/asset.tar.gz"]).unwrap(), b"complete-archive");
            let e404 = mk("e404", format!("#!/bin/sh\necho x >> \"{}\"; echo 'curl: (22) The requested URL returned error: 404' >&2; exit 22\n", c2.display()));
            let err = curl_with(&e404, &["https://example.invalid/SHA256SUMS.txt.sig"]).unwrap_err();
            assert!(err.contains("SHA256SUMS.txt.sig") && err.contains("404") && fs::read_to_string(&c2).unwrap().lines().count() == 1);
        }
    }

    #[test]
    fn nightly_resolution_setup_trust_build_info_and_sums() {
        assert_eq!(nightly_date("nightly"), Some(""));
        for tag in ["nightly-2026-12-09", "nightly-2026-12-09-f0123abc", "nightly-2026-12-09-f0123abc-2"] { assert_eq!((nightly_date(tag), normalize_tag(tag)), (Some("2026-12-09"), Ok(Request::Tag(tag.into())))); }
        assert!(["nightly-", "nightly-preview", "nightly-2026-1-02", "nightly-2026-13-01", "nightly-2026-01-00", "nightly-2026-01-02-", "nightly-2026-01-02-/foo", "nightly-2026-01-02x", "nightly-2026-01-0é"].iter().all(|b| nightly_date(b).is_none()));
        let rel = |tag, draft, pre, time, id| serde_json::json!({"tag_name": tag, "draft": draft, "prerelease": pre, "published_at": time, "id": id});
        let mut list = vec![rel("nightly-2026-12-31", true, true, "", 0), rel("nightly-2026-12-30", false, false, "", 0), rel("v3.0.0-rc1", false, true, "", 0), rel("nightly-broken", false, true, "", 0)];
        let resolve = |v: &[Value]| latest_nightly("o/r", &|_| Ok(serde_json::to_vec(v).unwrap()));
        assert!(resolve(&list).unwrap_err().contains("no nightly"));
        list.push(rel("nightly", false, true, "", 0));
        assert_eq!(resolve(&list).unwrap(), NIGHTLY);
        list.push(rel("nightly-2026-12-09", false, true, "", 0));
        let rl = latest_nightly("o/r", &|_| Err("rate limited".into())).unwrap_err();
        assert!(resolve(&list).unwrap() == "nightly-2026-12-09" && latest_nightly("o/r", &|_| Ok(b"invalid".to_vec())).is_err() && rl.contains("rate limited") && rl.contains("--version nightly-YYYY-MM-DD"));
        let mut p1 = vec![rel("nightly", false, true, "2026-12-31T12:00:00Z", 5); 100];
        p1[0] = rel("nightly-2026-12-10-ffff", false, true, "2026-12-10T01:00:00Z", 2);
        p1[1] = rel("nightly-2026-12-09", false, true, "2026-12-11T00:00:00Z", 4);
        let p2 = [rel("nightly-2026-12-10-aaaa", false, true, "2026-12-10T02:00:00Z", 3), rel("nightly-2026-12-10-bbbb", false, true, "2026-12-10T02:00:00Z", 1)];
        assert_eq!(latest_nightly("owner/repo", &|u| match u {
            "https://api.github.com/repos/owner/repo/releases?per_page=100&page=1" => Ok(serde_json::to_vec(&p1).unwrap()),
            "https://api.github.com/repos/owner/repo/releases?per_page=100&page=2" => Ok(serde_json::to_vec(&p2).unwrap()),
            _ => panic!("unexpected URL {u}"),
        }).unwrap(), "nightly-2026-12-10-aaaa");

        let build = |version: &str, channel: &str| BuildInfo { version: version.into(), git_sha: Some("abc".into()), channel: channel.into(), toolchain: None };
        let dated = "nightly-2026-12-19-abc123";
        for (ver, ch, req, want) in [
            ("v0.2.1", "stable", None, Request::Tag("v0.2.1".into())), (NIGHTLY, NIGHTLY, None, Request::Tag(NIGHTLY.into())), (dated, NIGHTLY, None, Request::Tag(dated.into())),
            ("v0.2.1", "dev", Some(Request::Tag("v0.2.0".into())), Request::Tag("v0.2.0".into())), ("v0.2.1", "stable", Some(Request::Nightly), Request::Nightly),
        ] { assert_eq!(setup_release(&build(ver, ch), req.as_ref()), Ok(want)); }
        assert!(setup_release(&build("v0.2.1", "stable"), Some(&Request::Latest)).is_err() && setup_release(&build("v0.2.1", "dev"), None).unwrap_err().contains("built from source")
            && setup_release(&build("v0.2.1", "nix"), None).unwrap_err().contains("Nix") && matches!(Trust::for_tag(dated), Trust::ChecksumOnly)
            && matches!(Trust::for_tag(NIGHTLY), Trust::ChecksumOnly) && matches!(Trust::for_tag("nightly-preview"), Trust::Signed(_)) && matches!(Trust::for_tag("v0.2.1"), Trust::Signed(k) if k.len() == 1));
        let (info, full) = (BuildInfo::current(), BuildInfo { version: "v0.2.0".into(), git_sha: Some("0123456789abcdef".into()), channel: "stable".into(), toolchain: None });
        let desc = info.describe();
        assert!(toolchain_channel("# channel = \"old\"\n[toolchain]\nchannel = \"nightly-2026-11-13\"\n").as_deref() == Some("nightly-2026-11-13") && toolchain_channel("[toolchain]\n").is_none()
            && manifest_sha(r#"{"version":"nightly","git_sha":"abc123"}"#).as_deref() == Some("abc123"));
        assert!((info.version.starts_with('v') || nightly_date(&info.version).is_some()) && info.toolchain.is_some() && desc.lines().next() == Some(info.headline().as_str()) && desc.contains("1.100.1") && desc.contains("1.99.1"));
        assert_eq!([full.headline(), BuildInfo { git_sha: None, channel: "dev".into(), ..full.clone() }.headline()],
            ["forge v0.2.0 (0123456789ab, stable channel)", "forge v0.2.0 (dev channel)"]);
        for (ver, ch, req, tag, sha, want) in [
            ("v0.1.0", "stable", Request::Latest, "v0.1.0", None, true), ("v0.1.0", "stable", Request::Latest, "v0.2.0", None, false), ("v0.1.0", "stable", Request::Nightly, NIGHTLY, Some("abc"), false),
            ("v0.1.0", "dev", Request::Tag("v0.1.0".into()), "v0.1.0", None, false), (NIGHTLY, NIGHTLY, Request::Nightly, NIGHTLY, Some("abc"), true), (NIGHTLY, NIGHTLY, Request::Nightly, NIGHTLY, Some("def"), false),
            (NIGHTLY, NIGHTLY, Request::Nightly, NIGHTLY, None, false), ("nightly-2026-12-18", NIGHTLY, Request::Nightly, "nightly-2026-12-19", Some("abc"), true),
            ("nightly-2026-12-18", NIGHTLY, Request::Tag("nightly-2026-12-18".into()), "nightly-2026-12-18", None, true), ("nightly-2026-12-18", NIGHTLY, Request::Tag("nightly-2026-12-18".into()), "nightly-2026-12-19", None, false),
        ] { assert_eq!(up_to_date(&build(ver, ch), &req, tag, sha), want, "{ver}/{ch}/{tag}"); }
        let (a, b) = (sha256::hex_of(b"archive a"), sha256::hex_of(b"archive b"));
        let text = format!("{a}  forge-v0.1.0-aarch64-apple-darwin.tar.gz\r\n\n{} *b.tar.gz\n", b.to_uppercase());
        assert_eq!((parse_sums(&text).unwrap(), expected_sum(&text, "b.tar.gz")), (vec![(a.clone(), "forge-v0.1.0-aarch64-apple-darwin.tar.gz".into()), (b.clone(), "b.tar.gz".into())], Ok(b)));
        assert!(verify(b"archive a", &text, "forge-v0.1.0-aarch64-apple-darwin.tar.gz").is_ok() && verify(b"archive b", &text, "b.tar.gz").is_ok()
            && verify(b"tampered", &text, "b.tar.gz").unwrap_err().contains("mismatch") && verify(b"archive a", &text, "missing.tar.gz").unwrap_err().contains("does not list")
            && parse_sums("abc  x.tar.gz").is_err() && parse_sums(&a).is_err() && expected_sum(&format!("{a}  x\n{a}  x\n"), "x").unwrap_err().contains("twice"));
    }

    #[cfg(unix)]
    struct Release { files: std::collections::HashMap<String, Vec<u8>>, asked: std::cell::RefCell<Vec<String>> }

    #[cfg(unix)]
    impl Release {
        fn new(dir: &Path, tag: &str, manifest: &str) -> (Release, String) {
            let tree = dir.join("tree");
            for d in ["bin", "backend/1.99.1"] { fs::create_dir_all(tree.join(d)).unwrap(); }
            for (p, b) in [(forge_bin(), "#!/bin/sh\n"), (Path::new("backend").join(PLUGIN), "primary plugin"), (Path::new("backend/1.99.1").join(PLUGIN), "older plugin"), (PathBuf::from("manifest.json"), manifest)] { fs::write(tree.join(p), b).unwrap(); }
            let asset = asset_name(tag, crate::wrapper::HOST_TARGET);
            let out = dir.join(&asset);
            assert!(Command::new("tar").arg("-czf").arg(&out).arg("-C").arg(&tree).args(["bin", "backend", "manifest.json"]).status().unwrap().success());
            let archive = fs::read(&out).unwrap();
            let sums = format!("{}  {asset}\n{}  forge-{tag}-other.tar.gz\n", sha256::hex_of(&archive), sha256::hex_of(b"other"));
            (Release { files: [(asset.clone(), archive), (SUMS.into(), sums.into_bytes())].into_iter().collect(), asked: Default::default() }, asset)
        }
        fn fetch(&self, url: &str) -> Result<Vec<u8>, String> {
            let name = url.strip_prefix("https://github.com/o/r/releases/download/").and_then(|r| r.split_once('/')).unwrap().1;
            self.asked.borrow_mut().push(name.to_string());
            self.files.get(name).cloned().ok_or_else(|| format!("download failed: {url}: curl: (22) The requested URL returned error: 404"))
        }
        fn sign(&mut self, key: &aws_lc_rs::signature::Ed25519KeyPair) {
            self.files.insert(format!("{SUMS}.sig"), sshsig::testing::sign(key, &self.files[SUMS], SIGNATURE_NAMESPACE, "sha512").into_bytes());
        }
    }

    #[cfg(unix)]
    #[test]
    fn download_backend_verifies_signatures_checksums_and_nightly_commit() {
        if !RELEASE_TARGETS.contains(&crate::wrapper::HOST_TARGET) { return; }
        let dir = private_tmp::PrivateDir::new("setup-download").unwrap();
        let home = dir.path().join("home");
        store::create_private_dir_all(&home).unwrap();
        let trusting = |k: &aws_lc_rs::signature::Ed25519KeyPair| Trust::Signed(sshsig::parse_allowed_signers(&sshsig::testing::allowed(k, SIGNER_IDENTITY, "namespaces=\"file\"")));
        let empty = || fs::read_dir(&home).unwrap().next().is_none();
        let manifest = r#"{"version":"v9.9.9","git_sha":"abc","rustc_toolchain":"1.100.1"}"#;
        let (mut rel, asset) = Release::new(dir.path(), "v9.9.9", manifest);
        let key = sshsig::testing::key_pair(11);
        rel.sign(&key);
        let got = download_backend(&home, "o/r", "v9.9.9", None, &|u| rel.fetch(u), &trusting(&key)).unwrap();
        assert_eq!(*rel.asked.borrow(), [SUMS.to_string(), format!("{SUMS}.sig"), asset.clone()]);
        assert!(got.signed && got.asset == asset && got.tag == "v9.9.9" && got.toolchain.as_deref() == Some("1.100.1") && got.unpacked.starts_with(&home) && got.plugins.iter().all(|p| crate::front::untrusted_plugin(p).is_none()));
        assert_eq!(got.plugins.iter().map(|p| p.strip_prefix(&got.unpacked).unwrap().to_path_buf()).collect::<Vec<_>>(), [Path::new("backend").join(PLUGIN), Path::new("backend/1.99.1").join(PLUGIN)]);
        assert_eq!([fs::read_to_string(&got.plugins[0]).unwrap(), fs::read_to_string(&got.plugins[1]).unwrap(), fs::read_to_string(got.manifest.as_ref().unwrap()).unwrap()], ["primary plugin", "older plugin", manifest]);
        drop(got);
        assert!(empty());

        let (nrel, _) = Release::new(&dir.path().join("nightly"), NIGHTLY, r#"{"git_sha":"0123456789abcdef"}"#);
        let ngot = download_backend(&home, "o/r", NIGHTLY, Some("0123456789abcdef"), &|u| nrel.fetch(u), &Trust::ChecksumOnly).unwrap();
        assert!(!ngot.signed);
        drop(ngot);
        let nerr = download_backend(&home, "o/r", NIGHTLY, Some("fedcba9876543210"), &|u| nrel.fetch(u), &Trust::ChecksumOnly).err().unwrap();
        assert!(nerr.contains("now built from 0123456789ab, and this forge from fedcba987654") && nerr.contains("self-update --nightly") && empty());

        let (mut bad, bad_asset) = Release::new(&dir.path().join("bad"), "v9.9.9", "{}");
        let k2 = sshsig::testing::key_pair(12);
        let attempt = |r: &Release, t: &Trust| { r.asked.borrow_mut().clear(); let e = download_backend(&home, "o/r", "v9.9.9", None, &|u| r.fetch(u), t).err().expect("refused"); assert!(empty(), "{e}"); e };
        assert!(attempt(&bad, &trusting(&k2)).contains("has no signature (SHA256SUMS.txt.sig)"));
        bad.sign(&sshsig::testing::key_pair(13));
        assert!(attempt(&bad, &trusting(&k2)).contains("not made with the key of") && !bad.asked.borrow().contains(&bad_asset));
        bad.sign(&k2);
        let sums = bad.files.get_mut(SUMS).unwrap();
        sums[0] = if sums[0] == b'0' { b'1' } else { b'0' };
        assert!(attempt(&bad, &trusting(&k2)).contains("BAD signature") && !bad.asked.borrow().contains(&bad_asset));
        let mut fresh = Release::new(&dir.path().join("tampered"), "v9.9.9", "{}").0;
        fresh.files.insert(bad_asset, b"tampered".to_vec());
        fresh.sign(&k2);
        assert!(attempt(&fresh, &trusting(&k2)).contains("SHA-256 mismatch") && attempt(&fresh, &Trust::ChecksumOnly).contains("SHA-256 mismatch")
            && !fresh.asked.borrow().contains(&format!("{SUMS}.sig")) && attempt(&Release { files: Default::default(), asked: Default::default() }, &trusting(&k2)).contains("404"));
    }

    #[test]
    fn atomic_swap_rollback_recovery_and_lock_serialization() {
        let home = private_tmp::PrivateDir::new("update-restore").unwrap();
        let backups = private_tmp::PrivateDir::new_in(home.path(), BACKUP_TAG).unwrap();
        let (saved, blocked, new_file) = (backups.path().join("old-1"), home.path().join("blocked"), home.path().join("new-file"));
        fs::create_dir(&blocked).unwrap();
        for (p, v) in [(saved.clone(), "original"), (blocked.join("entry"), ""), (new_file.clone(), "")] { fs::write(p, v).unwrap(); }
        let err = restore_files("update failed".into(), &[(&new_file, None), (&blocked, Some(saved.clone()))], backups);
        let kept: Vec<_> = fs::read_dir(home.path()).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir() && *p != blocked).collect();
        let rec_saved = kept[0].join("old-1");
        assert!(!new_file.exists() && !saved.exists() && kept.len() == 1 && kept[0].file_name().unwrap().to_str().unwrap().starts_with(&format!("forge-{RECOVERY_TAG}-"))
            && fs::read_to_string(&rec_saved).unwrap() == "original" && err.contains(rec_saved.to_string_lossy().as_ref()) && err.contains(&format!("backups kept in {}", kept[0].display())));

        let (lock_root, lock_stage, lock_dest) = test_stage_dest("self-update-lock");
        let file = lock_dest.join("forge");
        for (p, v) in [(file.clone(), "old"), (lock_stage.join("new"), "new")] { fs::write(p, v).unwrap(); }
        let held = fs::File::options().read(true).write(true).create(true).truncate(false).open(lock_stage.join(LOCK_FILE)).unwrap();
        held.lock().unwrap();
        let (s, f) = (lock_stage.clone(), file.clone());
        let update = std::thread::spawn(move || replace_files_atomically(&s, &[(Some(s.join("new")), f)]));
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(fs::read_to_string(&file).unwrap(), "old");
        held.unlock().unwrap();
        update.join().unwrap().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "new");

        let (root, stage, dest) = test_stage_dest("self-update-atomic");
        let (existing, brand_new, manifest, blocked_dir) = (dest.join("existing"), dest.join("brand-new"), dest.join("manifest.json"), dest.join("blocked"));
        for d in [stage.join("new"), blocked_dir.clone()] { fs::create_dir_all(d).unwrap(); }
        for (p, v) in [(existing.clone(), "old-existing"), (manifest.clone(), "old-manifest"), (blocked_dir.join("keep"), "stay")] { fs::write(p, v).unwrap(); }
        for extra in [(Some(stage.join("new/3")), blocked_dir.clone()), (Some(stage.join("new/missing")), dest.join("missing"))] {
            for (n, v) in [("new/1", "new-existing"), ("new/2", "new-file"), ("new/3", "wont-land")] { fs::write(stage.join(n), v).unwrap(); }
            let err = replace_files_atomically(&stage, &[(Some(stage.join("new/1")), existing.clone()), (Some(stage.join("new/2")), brand_new.clone()), (None, manifest.clone()), (None, dest.join("already-absent")), extra]).unwrap_err();
            assert!(!err.contains("could not restore") && !brand_new.exists() && blocked_dir.is_dir() && [fs::read_to_string(&existing).unwrap(), fs::read_to_string(&manifest).unwrap()] == ["old-existing", "old-manifest"]);
        }
        for (n, v) in [("new/ok1", "v2-existing"), ("new/ok2", "v2-brand-new")] { fs::write(stage.join(n), v).unwrap(); }
        replace_files_atomically(&stage, &[(Some(stage.join("new/ok1")), existing.clone()), (Some(stage.join("new/ok2")), brand_new.clone()), (None, manifest.clone())]).unwrap();
        assert!(!manifest.exists());
        replace_files_atomically(&stage, &[(None, manifest)]).unwrap();
        assert_eq!([fs::read_to_string(&existing).unwrap(), fs::read_to_string(&brand_new).unwrap()], ["v2-existing", "v2-brand-new"]);
        let _ = (fs::remove_dir_all(lock_root), fs::remove_dir_all(root));
    }

    #[test]
    #[cfg(windows)]
    fn running_executables_are_replaced_and_restored() {
        let (root, stage, dest) = test_stage_dest("self-update-running");
        let (exe, blocked) = (dest.join("bin").join("forge.exe"), dest.join("blocked"));
        for d in [dest.join("bin"), blocked.join("keep")] { fs::create_dir_all(d).unwrap(); }
        let system = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        fs::copy(system.join("System32").join("cmd.exe"), &exe).unwrap();
        let mut child = Command::new(&exe).args(["/c", "ping", "-n", "30", "127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let old_len = fs::metadata(&exe).unwrap().len();
        for (n, v) in [("new", "new forge"), ("other", "x")] { fs::write(stage.join(n), v).unwrap(); }
        assert!(fs::rename(stage.join("missing"), &exe).is_err() && replace_files_atomically(&stage, &[(Some(stage.join("new")), exe.clone()), (Some(stage.join("other")), blocked)]).is_err() && fs::metadata(&exe).unwrap().len() == old_len);
        replace_files_atomically(&stage, &[(Some(stage.join("new")), exe.clone())]).unwrap();
        assert_eq!(fs::read_to_string(&exe).unwrap(), "new forge");
        let _ = (child.kill(), child.wait(), fs::remove_dir_all(&root));
    }

    #[test]
    fn bin_name_validation_resolution_and_staged_swaps() {
        assert!(["forge", "Forge", "FORGE", "rforge", "RForge", "forge-rust", "forge_2.0", "a.b-c_1", "com0", "com10"].iter().all(|g| valid_bin_name(g)));
        assert_eq!((normalize_bin_stem("Forge").as_deref(), normalize_bin_stem("forge-rust").as_deref()), (Some("forge"), Some("forge-rust")));
        assert!([
            "", ".", "..", ".hidden", ".exe", "-f", "--nightly", "_leading", "../evil", "foo/bar", "foo\\bar", "foo bar", "foo\tbar", "foo\nbar", "a;b", "a$b",
            "cc", "CC", "cc.exe", "c++", "gcc", "GCC", "gcc.exe", "g++", "clang", "CLANG", "clang++", "ld", "LD", "lld", "LLD.exe",
            "cargo", "CARGO", "cargo.exe", "rustc", "RUSTC.EXE", "rustup", "RustUp",
            "con", "CON", "con.exe", "prn", "PRN.exe", "aux", "AUX", "nul", "NUL.EXE", "com1", "COM5", "com9", "com3.exe", "lpt1", "LPT4", "lpt9", "LPT9.exe",
        ].iter().all(|b| !valid_bin_name(b)));

        let root = store::test_dir("bin-name-all");
        let (fresh, def_h, cust_h, man_h, bad_h) = (root.join("fresh"), root.join("default"), root.join("custom"), root.join("manual"), root.join("bad"));
        for d in [fresh.clone(), bad_h.clone(), def_h.join("bin"), cust_h.join("bin"), man_h.join("bin")] { fs::create_dir_all(d).unwrap(); }
        for (exe, argv0, want) in [("/opt/bin/forge", "forge", "forge"), ("/opt/bin/FORGE", "FORGE", "forge"), ("/opt/bin/forge-rust", "/opt/bin/forge-rust", "forge-rust"), ("/opt/bin/forge", "/opt/bin/rforge", "rforge")] {
            assert_eq!(installed_bin_name_for(&fresh, Some(Path::new(exe)), Some(Path::new(argv0))), want);
        }
        let (def_exe, man_exe) = (def_h.join("bin").join(bin_file_name("forge")), man_h.join("bin").join(bin_file_name("forge-rust")));
        for (p, v) in [(def_exe.clone(), "exe"), (man_exe.clone(), "exe"), (bad_h.join(BIN_NAME_FILE), "../evil\n")] { fs::write(p, v).unwrap(); }
        write_recorded_bin_name(&cust_h, "forge-rust").unwrap();
        assert_eq!([installed_bin_name_for(&def_h, Some(&def_exe), Some(&def_exe)), installed_bin_name_for(&cust_h, Some(Path::new("/other/forge")), Some(Path::new("forge"))),
            installed_bin_name_for(&man_h, Some(&man_exe), Some(&man_exe)), installed_bin_name_for(&man_h, Some(Path::new("/other/forge")), Some(Path::new("forge")))], ["forge", "forge-rust", "forge-rust", "forge-rust"]);
        assert_eq!(read_recorded_bin_name(&bad_h), None);
        #[cfg(unix)]
        {
            let (alias, target, sym_h) = (def_h.join("bin/rforge"), root.join("outside-name"), root.join("sym"));
            fs::create_dir_all(&sym_h).unwrap();
            fs::write(&target, "forge-rust\n").unwrap();
            std::os::unix::fs::symlink("forge", &alias).unwrap();
            std::os::unix::fs::symlink(&target, sym_h.join(BIN_NAME_FILE)).unwrap();
            assert!(installed_bin_name_for(&def_h, Some(&alias), Some(&alias)) == "forge" && read_recorded_bin_name(&sym_h).is_none());
        }
        let run_swap = |label: &str, name: &str, body: &str| {
            let (h, p, mut swaps) = (root.join(format!("{label}-h")), root.join(format!("{label}-p")), Vec::new());
            store::create_private_dir_all(&h).unwrap();
            fs::create_dir_all(p.join("bin")).unwrap();
            fs::write(p.join(forge_bin()), body).unwrap();
            stage_binary_swaps(&h, &p, name, &mut swaps).unwrap();
            replace_files_atomically(&h, &swaps).unwrap();
            h
        };
        for (label, name, body) in [("def", DEFAULT_BIN_NAME, "new-default-bin"), ("case", "Forge", "case-default-bin")] {
            let h = run_swap(label, name, body);
            assert!(fs::read_to_string(h.join(forge_bin())).unwrap() == body && !h.join(BIN_NAME_FILE).exists());
            #[cfg(unix)] assert_eq!(fs::read_link(h.join("bin/rforge")).unwrap(), Path::new("forge"));
            #[cfg(windows)] assert_eq!(fs::read_to_string(h.join("bin/rforge.exe")).unwrap(), body);
        }
        #[cfg(unix)]
        {
            let (h, fp, mut swaps) = (root.join("def-h"), root.join("fail-p"), Vec::new());
            let (blocked, dummy) = (h.join("blocked"), fp.join("dummy"));
            for d in [fp.join("bin"), blocked.clone()] { fs::create_dir_all(d).unwrap(); }
            for (p, v) in [(fp.join(forge_bin()), "broken-release"), (blocked.join("keep"), "stay"), (dummy.clone(), "x")] { fs::write(p, v).unwrap(); }
            stage_binary_swaps(&h, &fp, DEFAULT_BIN_NAME, &mut swaps).unwrap();
            swaps.push((Some(dummy), blocked));
            assert!(replace_files_atomically(&h, &swaps).is_err() && fs::read_to_string(h.join(forge_bin())).unwrap() == "new-default-bin" && fs::read_link(h.join("bin/rforge")).unwrap() == Path::new("forge"));
        }
        let ch = run_swap("custom", "forge-rust", "new-custom-bin");
        assert!(fs::read_to_string(ch.join("bin").join(bin_file_name("forge-rust"))).unwrap() == "new-custom-bin"
            && read_recorded_bin_name(&ch).as_deref() == Some("forge-rust") && !ch.join(forge_bin()).exists() && !ch.join("bin").join(bin_file_name(ALIAS_BIN_NAME)).exists());
        let _ = fs::remove_dir_all(root);
    }
}
