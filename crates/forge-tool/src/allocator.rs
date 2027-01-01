//! Forge allocator (`--allocator=system|forge|forge-hardened|auto`, `FORGE_ALLOCATOR`) policy,
//! archive preparation, and `AllocPlanV1` content hashing.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use object::read::archive::ArchiveFile;

use crate::file_lock::LockedFile;
use crate::hash::Hasher;

pub const POLICY_VERSION: u32 = 1;
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ENV_ALLOCATOR: &str = "FORGE_ALLOCATOR";
pub const ENV_ALLOC_ARCHIVE: &str = "FORGE_ALLOC_ARCHIVE";
pub const ENV_ALLOC_MODE: &str = "__FORGE_ALLOC_MODE";
pub const ENV_ALLOC_LAYOUT_ID: &str = "__FORGE_ALLOC_LAYOUT_ID";
pub const ENV_NO_ALLOC_REDIRECT: &str = "FORGE_NO_ALLOC_REDIRECT";
pub const ENV_NO_ALLOC_FAST_PATH: &str = "FORGE_NO_ALLOC_FAST_PATH";

/// Targets eligible for `--allocator=forge` on final `bin` executables.
pub const ALLOCATOR_TARGETS: &[&str] = &[
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    crate::wrapper::WINDOWS_GNU,
    crate::wrapper::WINDOWS_MSVC,
];

fn archive_parts(target: &str) -> (&'static str, &'static str) {
    if target.ends_with("-windows-msvc") {
        ("", ".lib")
    } else {
        ("lib", ".a")
    }
}

fn archive_name(target: &str, name: &str) -> String {
    let (prefix, suffix) = archive_parts(target);
    format!("{prefix}{name}{suffix}")
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AllocatorPolicy {
    #[default]
    System,
    Forge,
    ForgeHardened,
    Auto,
}

impl AllocatorPolicy {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "system" => Some(Self::System),
            "forge" => Some(Self::Forge),
            "forge-hardened" => Some(Self::ForgeHardened),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Forge => "forge",
            Self::ForgeHardened => "forge-hardened",
            Self::Auto => "auto",
        }
    }

    pub fn is_forge(self) -> bool {
        matches!(self, Self::Forge | Self::ForgeHardened)
    }

    pub fn is_hardened(self) -> bool {
        matches!(self, Self::ForgeHardened)
    }

    pub fn expected_layout_id(self) -> Option<u64> {
        match self {
            Self::Forge => Some(forge_allocator_core::LAYOUT_ID_FAST),
            Self::ForgeHardened => Some(forge_allocator_core::LAYOUT_ID_HARDENED),
            Self::System | Self::Auto => None,
        }
    }

    pub fn profile_tag(self) -> &'static str {
        match self {
            Self::ForgeHardened => "hardened",
            _ => "fast",
        }
    }

    pub fn archive_lib_prefix(self) -> &'static str {
        match self {
            Self::ForgeHardened => "forge_alloc_hardened_",
            _ => "forge_alloc_",
        }
    }

    pub fn cargo_features(self) -> &'static str {
        match self {
            Self::ForgeHardened => "private-shims,panic-abort,hardened",
            _ => "private-shims,panic-abort",
        }
    }
}

pub fn is_eligible_target(target: &str) -> bool {
    ALLOCATOR_TARGETS.contains(&target)
}

/// Normalizes a target triple into an environment-variable suffix, e.g.
/// `x86_64-unknown-linux-musl` -> `X86_64_UNKNOWN_LINUX_MUSL`.
pub fn alloc_env_suffix(target: &str) -> String {
    target
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// Private Cargo env-dep variable recorded for candidate `bin` units targeting `target`.
pub fn alloc_id_env_name(target: &str) -> String {
    format!("__FORGE_ALLOC_ID_{}", alloc_env_suffix(target))
}

/// Private plan variable forwarded from `front.rs` to `wrapper.rs` for `target`.
pub fn alloc_plan_env_name(target: &str) -> String {
    format!("__FORGE_ALLOC_PLAN_{}", alloc_env_suffix(target))
}

/// Resolves `--allocator` CLI occurrences (before `--`) and `FORGE_ALLOCATOR` env var.
///
/// Precedence: CLI before `--` > `FORGE_ALLOCATOR` > `system`.
/// Rejects missing, invalid, or contradictory CLI values, and invalid env values
/// when CLI did not override.
pub fn resolve_policy(
    cli_flags: &[Option<String>],
    env_val: Option<&str>,
) -> Result<AllocatorPolicy, String> {
    let mut chosen: Option<AllocatorPolicy> = None;
    for raw in cli_flags {
        let val = match raw.as_deref() {
            Some(v) if !v.trim().is_empty() => v.trim(),
            _ => {
                return Err(
                    "--allocator requires a value (expected system, forge, forge-hardened, or auto)"
                        .into(),
                );
            }
        };
        let parsed = AllocatorPolicy::parse(val).ok_or_else(|| {
            format!(
                "invalid --allocator value `{val}` (expected system, forge, forge-hardened, or auto)"
            )
        })?;
        if let Some(prev) = chosen
            && prev != parsed
        {
            return Err(format!(
                "contradictory --allocator values: `{}` and `{}`",
                prev.as_str(),
                parsed.as_str()
            ));
        }
        chosen = Some(parsed);
    }
    if let Some(policy) = chosen {
        return Ok(policy);
    }
    if let Some(raw) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
        return AllocatorPolicy::parse(raw).ok_or_else(|| {
            format!(
                "invalid {ENV_ALLOCATOR} value `{raw}` (expected system, forge, forge-hardened, or auto)"
            )
        });
    }
    Ok(AllocatorPolicy::System)
}

/// Link-time sentinel symbol name encoding `layout_id`.
pub fn layout_sentinel_symbol(layout_id: u64) -> String {
    format!("__forge_v1_layout_{layout_id:016x}")
}

/// Files and directories that `noop_seal` must watch for a prepared allocator archive.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocSealInputs {
    /// Files whose exact BLAKE3 content hash must remain unchanged
    /// (the staged archive and any explicit `FORGE_ALLOC_ARCHIVE` source path).
    pub hashed_files: Vec<PathBuf>,
    /// Workspace source files scanned when building the archive from source.
    pub source_files: Vec<PathBuf>,
    /// Directories scanned when locating or building the archive.
    pub watched_dirs: Vec<PathBuf>,
}

impl AllocSealInputs {
    pub fn extend(&mut self, other: Self) {
        self.hashed_files.extend(other.hashed_files);
        self.source_files.extend(other.source_files);
        self.watched_dirs.extend(other.watched_dirs);
    }
}

/// A prepared content-addressed allocator archive for a target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedArchive {
    pub policy: AllocatorPolicy,
    pub target: String,
    pub archive_dir: PathBuf,
    pub lib_name: String,
    pub archive_path: PathBuf,
    pub archive_hash: String,
    pub layout_id: u64,
    pub abi_version: u32,
    pub engine_version: String,
}

impl PreparedArchive {
    pub fn encode_plan(&self) -> String {
        format!(
            "v2\t{}\t{}\t{}\t{}\t{}\t{:016x}\t{}\t{}",
            self.policy.as_str(),
            self.target,
            self.archive_dir.to_string_lossy(),
            self.lib_name,
            self.archive_hash,
            self.layout_id,
            self.abi_version,
            self.engine_version,
        )
    }

    pub fn decode_plan(encoded: &str) -> Option<Self> {
        let mut parts = encoded.split('\t');
        if parts.next()? != "v2" {
            return None;
        }
        let policy = AllocatorPolicy::parse(parts.next()?)?;
        if !policy.is_forge() {
            return None;
        }
        let target = parts.next()?.to_owned();
        let archive_dir = PathBuf::from(parts.next()?);
        let lib_name = parts.next()?.to_owned();
        let archive_hash = parts.next()?.to_owned();
        let layout_id = u64::from_str_radix(parts.next()?, 16).ok()?;
        let abi_version = parts.next()?.parse::<u32>().ok()?;
        let engine_version = parts.next()?.to_owned();
        if parts.next().is_some()
            || target.is_empty()
            || lib_name.is_empty()
            || archive_hash.len() != 64
        {
            return None;
        }
        let archive_path = archive_dir.join(archive_name(&target, &lib_name));
        Some(Self {
            policy,
            target,
            archive_dir,
            lib_name,
            archive_path,
            archive_hash,
            layout_id,
            abi_version,
            engine_version,
        })
    }
}

/// Computes `alloc_id = BLAKE3(AllocPlanV1)` over the normalized policy, target,
/// CRT linkage, engine version, actual archive content hash, `ABI_VERSION`,
/// `LAYOUT_ID`, and codegen kill switches.
#[allow(clippy::too_many_arguments)]
pub fn compute_alloc_id(
    policy: AllocatorPolicy,
    target: &str,
    crt_mode: &str,
    engine_version: &str,
    archive_hash: &str,
    abi_version: u32,
    layout_id: u64,
    no_redirect: bool,
    no_fast_path: bool,
) -> String {
    let mut h = Hasher::derive_key("forge allocator plan v1");
    h.field(POLICY_VERSION.to_le_bytes());
    h.field(policy.as_str());
    h.field(target);
    h.field(crt_mode);
    h.field(engine_version);
    h.field(archive_hash);
    h.field(abi_version.to_le_bytes());
    h.field(layout_id.to_le_bytes());
    h.field([u8::from(no_redirect), u8::from(no_fast_path)]);
    h.hex()
}

pub fn env_flag_set(val: Option<&OsStr>) -> bool {
    val.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Computes the BLAKE3 digest of a file's bytes.
pub fn hash_file(path: &Path) -> io::Result<[u8; 32]> {
    let bytes = fs::read(path)?;
    Ok(*blake3::hash(&bytes).as_bytes())
}

pub fn hash_file_hex(path: &Path) -> io::Result<String> {
    let bytes = fs::read(path)?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn find_workspace_root() -> Option<PathBuf> {
    let is_ws = |dir: &Path| {
        dir.join("crates/forge-allocator-abi/Cargo.toml").is_file()
            && dir.join("crates/forge-allocator-core/Cargo.toml").is_file()
            && dir.join("crates/forge-allocator-os/Cargo.toml").is_file()
    };
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if is_ws(anc) {
                return Some(anc.to_path_buf());
            }
        }
    }
    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        for anc in Path::new(manifest_dir).ancestors() {
            if is_ws(anc) {
                return Some(anc.to_path_buf());
            }
        }
    }
    None
}

fn collect_crate_files(
    dir: &Path,
    root: &Path,
    out_files: &mut Vec<(String, PathBuf)>,
    out_dirs: &mut Vec<PathBuf>,
) -> io::Result<()> {
    out_dirs.push(dir.to_path_buf());
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "target" || name_str.starts_with('.') {
            continue;
        }
        let kind = entry.file_type()?;
        if kind.is_dir() {
            collect_crate_files(&path, root, out_files, out_dirs)?;
        } else if kind.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out_files.push((rel, path));
        }
    }
    Ok(())
}

fn normalized_macosx_deployment_target(target: &str) -> Option<String> {
    if !target.contains("-apple-") {
        return None;
    }
    std::env::var("MACOSX_DEPLOYMENT_TARGET")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveKind {
    Private,
    Hub,
}

impl ArchiveKind {
    pub fn features(self, policy: AllocatorPolicy) -> &'static str {
        match self {
            Self::Private => policy.cargo_features(),
            Self::Hub if policy.is_hardened() => "staticlib,hardened",
            Self::Hub => "staticlib",
        }
    }
}

fn source_build_key_with_env(
    kind: ArchiveKind,
    ws_root: &Path,
    policy: AllocatorPolicy,
    target: &str,
    rustc_id: &str,
    macosx_deployment_target: Option<&str>,
) -> Result<(String, Vec<PathBuf>, Vec<PathBuf>), String> {
    let expected_layout_id = policy
        .expected_layout_id()
        .ok_or_else(|| format!("allocator policy `{}` does not build an archive", policy.as_str()))?;
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    for rel_crate in [
        "crates/forge-allocator-core",
        "crates/forge-allocator-os",
        "crates/forge-allocator-abi",
    ] {
        let crate_dir = ws_root.join(rel_crate);
        dirs.push(crate_dir.clone());
        let cargo_toml = crate_dir.join("Cargo.toml");
        if cargo_toml.is_file() {
            files.push((format!("{rel_crate}/Cargo.toml"), cargo_toml));
        }
        let src_dir = crate_dir.join("src");
        collect_crate_files(&src_dir, ws_root, &mut files, &mut dirs)
            .map_err(|e| format!("cannot scan {}: {e}", src_dir.display()))?;
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    dirs.sort();
    dirs.dedup();

    let mut h = Hasher::derive_key("forge allocator archive build v1");
    h.field(POLICY_VERSION.to_le_bytes());
    h.field(policy.as_str());
    h.field(kind.features(policy));
    h.field(ENGINE_VERSION);
    h.field(target);
    h.field(rustc_id);
    h.field(forge_allocator_core::classes::ABI_VERSION.to_le_bytes());
    h.field(expected_layout_id.to_le_bytes());
    h.field(if target.contains("-linux-") { "tls=initial-exec" } else { "tls=default" });
    if target.contains("-apple-") {
        h.field("macosx_deployment_target");
        h.field(macosx_deployment_target.unwrap_or(""));
    }
    let mut watched_files = Vec::with_capacity(files.len());
    for (rel, path) in files {
        let bytes = fs::read(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        h.field(&rel);
        h.field(&bytes);
        watched_files.push(path);
    }
    Ok((h.hex(), watched_files, dirs))
}

fn strip_leading_underscore(name: &str) -> &str {
    name.strip_prefix('_').unwrap_or(name)
}

fn matches_forbidden_rust_symbol(sym: &str, bad: &str) -> bool {
    if sym == bad || sym.ends_with(bad) {
        return true;
    }
    if sym.starts_with("_ZN") || sym.starts_with("_R") {
        let len = bad.len();
        let plain_seg = format!("{len}{bad}");
        let disambig_seg = format!("{len}_{bad}");
        if sym.contains(&plain_seg) || sym.contains(&disambig_seg) {
            return true;
        }
    }
    false
}

/// Validates that an archive exports all required `__forge_v1_*` symbols and
/// the exact `expected_layout_id` link sentinel, and does not define global libc
/// allocator or Rust panic/allocator symbols.
pub fn verify_archive_symbols(
    archive_bytes: &[u8],
    target: &str,
    expected_layout_id: u64,
) -> Result<(), String> {
    verify_symbols(archive_bytes, target, expected_layout_id, ArchiveKind::Private)
}

fn verify_symbols(
    archive_bytes: &[u8],
    target: &str,
    expected_layout_id: u64,
    kind: ArchiveKind,
) -> Result<(), String> {
    let archive = ArchiveFile::parse(archive_bytes).map_err(|e| format!("invalid allocator archive: {e}"))?;
    let is_darwin = target.contains("-apple-");
    let mut exported = Vec::<String>::new();
    let sym_iter = archive
        .symbols()
        .map_err(|e| format!("cannot read allocator archive symbol table: {e}"))?
        .ok_or_else(|| "allocator archive has no symbol index".to_owned())?;
    for sym in sym_iter {
        let sym = sym.map_err(|e| format!("corrupt allocator archive symbol: {e}"))?;
        if let Ok(raw) = std::str::from_utf8(sym.name()) {
            let norm = if is_darwin { strip_leading_underscore(raw) } else { raw };
            exported.push(norm.to_owned());
        }
    }
    const REQUIRED: &[&str] = &[
        "__forge_v1_alloc",
        "__forge_v1_zalloc",
        "__forge_v1_free_sized",
        "__forge_v1_realloc",
        "__forge_v1_alloc_class",
        "__forge_v1_alloc_zeroed_class",
        "__forge_v1_free_class",
        "__forge_v1_realloc_class",
        "fa_v1_layout_id",
    ];
    const SDK: &[&str] = &[
        "fa_v1_default_domain",
        "fa_v1_alloc",
        "fa_v1_free_sized",
        "fa_v1_domain_retain",
        "fa_v1_domain_release",
    ];
    let sdk = if kind == ArchiveKind::Hub { SDK } else { &[] };
    for req in REQUIRED.iter().chain(sdk) {
        let count = exported.iter().filter(|s| *s == req).count();
        if count > 1 {
            return Err(format!("duplicate allocator symbol {req}"));
        }
        if count == 0 {
            return Err(format!("allocator archive is missing required symbol `{req}`"));
        }
    }
    let expected_layout = layout_sentinel_symbol(expected_layout_id);
    const LAYOUT_PREFIX: &str = "__forge_v1_layout_";
    let mut found_expected_layout = false;
    for sym in &exported {
        if sym.starts_with(LAYOUT_PREFIX) {
            if sym == &expected_layout {
                if found_expected_layout {
                    return Err(format!("duplicate layout sentinel {sym}"));
                }
                found_expected_layout = true;
            } else {
                return Err(format!(
                    "allocator archive layout_id mismatch: found `{sym}`, expected `{expected_layout}`"
                ));
            }
        }
    }
    if !found_expected_layout {
        return Err(format!(
            "allocator archive is missing required layout sentinel symbol `{expected_layout}`"
        ));
    }
    const FORBIDDEN_EXACT: &[&str] = &["malloc", "free", "calloc", "realloc"];
    for bad in FORBIDDEN_EXACT {
        if exported.iter().any(|s| s == bad) {
            return Err(format!("allocator archive must not define `{bad}`"));
        }
    }
    const FORBIDDEN_RUST: &[&str] = &[
        "rust_begin_unwind",
        "__rust_alloc",
        "__rust_dealloc",
        "__rust_realloc",
        "__rust_alloc_zeroed",
    ];
    for bad in FORBIDDEN_RUST {
        if let Some(found) = exported.iter().find(|s| matches_forbidden_rust_symbol(s, bad)) {
            return Err(format!(
                "allocator archive must not define `{bad}` (found `{found}`)"
            ));
        }
    }
    Ok(())
}

fn find_cached_archive(
    kind: ArchiveKind,
    dir: &Path,
    policy: AllocatorPolicy,
    target: &str,
) -> Option<PreparedArchive> {
    let expected_layout_id = policy.expected_layout_id()?;
    let prefix = policy.archive_lib_prefix();
    let rd = fs::read_dir(dir).ok()?;
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        let (start, end) = archive_parts(target);
        let Some(lib_name) = name_str.strip_prefix(start).and_then(|s| s.strip_suffix(end))
        else {
            continue;
        };
        let Some(short_hash) = lib_name.strip_prefix(prefix) else {
            continue;
        };
        if short_hash.len() != 12 || !short_hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else { continue };
        let digest = blake3::hash(&bytes).to_hex().to_string();
        if &digest[..12] != short_hash {
            continue;
        }
        if verify_symbols(&bytes, target, expected_layout_id, kind).is_err() {
            continue;
        }
        return Some(PreparedArchive {
            policy,
            target: target.to_owned(),
            archive_dir: dir.to_path_buf(),
            lib_name: lib_name.to_owned(),
            archive_path: path,
            archive_hash: digest,
            layout_id: expected_layout_id,
            abi_version: forge_allocator_core::classes::ABI_VERSION,
            engine_version: ENGINE_VERSION.to_owned(),
        });
    }
    None
}

fn pack_archive(
    objects: &[PathBuf],
    out_path: &Path,
    target: &str,
    sysroot: &Path,
    host_target: &str,
) -> Result<(), String> {
    let llvm_ar = sysroot
        .join("lib/rustlib")
        .join(host_target)
        .join("bin")
        .join(format!("llvm-ar{}", std::env::consts::EXE_SUFFIX));
    let mut cmd = if llvm_ar.is_file() {
        let mut c = Command::new(&llvm_ar);
        let fmt = if target.contains("-apple-") { "darwin" } else { "gnu" };
        c.arg(format!("--format={fmt}")).arg("rcsD").arg(out_path);
        c
    } else if (target.contains("-apple-") && cfg!(target_os = "macos"))
        || (target.contains("-linux-") && cfg!(target_os = "linux"))
    {
        let mut c = Command::new("ar");
        c.arg("rcs").arg(out_path);
        c
    } else {
        return Err(format!(
            "cannot package allocator archive for `{target}`: `llvm-ar` not found at {}",
            llvm_ar.display()
        ));
    };
    for obj in objects {
        cmd.arg(obj);
    }
    let output = cmd
        .output()
        .map_err(|e| format!("failed to run archiver for allocator runtime: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "archiver failed packaging allocator runtime for `{target}`: {}",
            stderr.trim()
        ));
    }
    Ok(())
}

fn stage_verified_archive(
    kind: ArchiveKind,
    archive_bytes: &[u8],
    dest_dir: &Path,
    policy: AllocatorPolicy,
    target: &str,
) -> Result<PreparedArchive, String> {
    let expected_layout_id = policy
        .expected_layout_id()
        .ok_or_else(|| format!("allocator policy `{}` has no archive layout", policy.as_str()))?;
    verify_symbols(archive_bytes, target, expected_layout_id, kind)?;
    let archive_hash = blake3::hash(archive_bytes).to_hex().to_string();
    let short_hash = &archive_hash[..12];
    let lib_name = format!("{}{short_hash}", policy.archive_lib_prefix());
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("cannot create {}: {e}", dest_dir.display()))?;
    let file = archive_name(target, &lib_name);
    let final_path = dest_dir.join(&file);
    if !final_path.is_file() || hash_file_hex(&final_path).ok().as_deref() != Some(archive_hash.as_str()) {
        let tmp_path = dest_dir.join(format!(".{file}.tmp.{}", std::process::id()));
        fs::write(&tmp_path, archive_bytes)
            .map_err(|e| format!("cannot write {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &final_path)
            .map_err(|e| format!("cannot install {}: {e}", final_path.display()))?;
    }
    Ok(PreparedArchive {
        policy,
        target: target.to_owned(),
        archive_dir: dest_dir.to_path_buf(),
        lib_name,
        archive_path: final_path,
        archive_hash,
        layout_id: expected_layout_id,
        abi_version: forge_allocator_core::classes::ABI_VERSION,
        engine_version: ENGINE_VERSION.to_owned(),
    })
}

#[allow(clippy::too_many_arguments)]
fn archive_build_command(
    kind: ArchiveKind,
    cargo_path: &Path,
    ws_root: &Path,
    policy: AllocatorPolicy,
    target: &str,
    rustc_path: &Path,
    tmp_dir: &Path,
    macosx_deployment_target: Option<&str>,
) -> Command {
    let mut cmd = Command::new(cargo_path);
    cmd.current_dir(ws_root)
        .arg("rustc")
        .arg("--manifest-path")
        .arg(ws_root.join("Cargo.toml"))
        .arg("-p")
        .arg("forge-allocator-abi")
        .arg("--lib")
        .arg("--crate-type")
        .arg("staticlib")
        .arg("--no-default-features")
        .arg("--features")
        .arg(kind.features(policy))
        .arg("--release")
        .arg("--target")
        .arg(target)
        .arg("--config")
        .arg("profile.release.panic='abort'")
        .arg("--config")
        .arg("profile.release.lto='fat'")
        .arg("--config")
        .arg("profile.release.debug=false")
        .arg("--config")
        .arg("profile.release.codegen-units=1")
        .env("CARGO_TARGET_DIR", tmp_dir)
        .env("RUSTC", rustc_path)
        .env_remove("RUSTC_BOOTSTRAP")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_BUILD_RUSTFLAGS")
        .env_remove(format!("CARGO_TARGET_{}_RUSTFLAGS", alloc_env_suffix(target)))
        .env_remove(ENV_ALLOCATOR)
        .env_remove(ENV_ALLOC_MODE)
        .env_remove(ENV_ALLOC_LAYOUT_ID);

    for (k, _) in std::env::vars_os() {
        if k.to_str()
            .is_some_and(|s| s.starts_with("CARGO_TARGET_") && s.ends_with("_RUSTFLAGS"))
        {
            cmd.env_remove(k);
        }
    }

    // Always set CARGO_ENCODED_RUSTFLAGS explicitly so user .cargo/config.toml
    // or $CARGO_HOME/config.toml rustflags can never poison the cached archive.
    cmd.env("CARGO_ENCODED_RUSTFLAGS", "");

    if target.contains("-apple-") {
        if let Some(ver) = macosx_deployment_target {
            cmd.env("MACOSX_DEPLOYMENT_TARGET", ver);
        } else {
            cmd.env_remove("MACOSX_DEPLOYMENT_TARGET");
        }
    } else {
        cmd.env_remove("MACOSX_DEPLOYMENT_TARGET");
    }

    cmd
}

/// Ensures a content-addressed allocator archive exists for `target`. Only one
/// built from its sources asks for a `cargo`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_archive(
    kind: ArchiveKind,
    minimum_os: Option<&str>,
    policy: AllocatorPolicy,
    target: &str,
    forge_home: &Path,
    cwd: &Path,
    rustc_path: &Path,
    cargo: impl FnOnce() -> Result<PathBuf, String>,
    sysroot: &Path,
    host_target: &str,
    rustc_id: &str,
) -> Result<(PreparedArchive, AllocSealInputs), String> {
    if !policy.is_forge() {
        return Err(format!(
            "allocator policy `{}` does not require a Forge allocator archive",
            policy.as_str()
        ));
    }
    if !is_eligible_target(target) {
        return Err(format!(
            "target `{target}` is not supported by --allocator={} (supported: {})",
            policy.as_str(),
            ALLOCATOR_TARGETS.join(", ")
        ));
    }

    // Optional explicit archive override (useful for prebuilt packages and tests).
    if let Some(override_path) = std::env::var_os(ENV_ALLOC_ARCHIVE).filter(|v| !v.is_empty()) {
        let raw_path = PathBuf::from(override_path);
        let path = if raw_path.is_relative() {
            cwd.join(&raw_path)
        } else {
            raw_path
        };
        let bytes = fs::read(&path)
            .map_err(|e| format!("cannot read {ENV_ALLOC_ARCHIVE} ({}): {e}", path.display()))?;
        let digest = blake3::hash(&bytes).to_hex().to_string();
        let dest = forge_home
            .join("cache/allocator/v1/override")
            .join(policy.profile_tag())
            .join(target)
            .join(&digest[..12]);
        let prepared = stage_verified_archive(kind, &bytes, &dest, policy, target)?;
        let seal = AllocSealInputs {
            hashed_files: vec![path, prepared.archive_path.clone()],
            source_files: Vec::new(),
            watched_dirs: Vec::new(),
        };
        return Ok((prepared, seal));
    }

    // Check prebuilt archive under `$FORGE_HOME/allocator/<target>/` first when no
    // workspace sources are present; when workspace sources exist, build/cache by
    // source digest so local edits to `forge-allocator-*` always take effect immediately.
    let Some(ws_root) = find_workspace_root() else {
        let prebuilt_dir = forge_home.join("allocator").join(target);
        if let Some(found) = find_cached_archive(kind, &prebuilt_dir, policy, target) {
            let seal = AllocSealInputs {
                hashed_files: vec![found.archive_path.clone()],
                source_files: Vec::new(),
                watched_dirs: vec![prebuilt_dir],
            };
            return Ok((found, seal));
        }
        return Err(format!(
            "cannot find prebuilt {} archive under {} and forge-allocator-abi sources are unavailable",
            policy.as_str(),
            prebuilt_dir.display()
        ));
    };

    let macosx_target = minimum_os.map(str::to_owned)
        .or_else(|| normalized_macosx_deployment_target(target));
    let (build_key, source_files, watched_dirs) =
        source_build_key_with_env(kind, &ws_root, policy, target, rustc_id, macosx_target.as_deref())?;
    let cache_dir = forge_home
        .join("cache/allocator/v1")
        .join(policy.profile_tag())
        .join(target)
        .join(&build_key[..16]);

    let make_source_seal = |archive_path: PathBuf| AllocSealInputs {
        hashed_files: vec![archive_path],
        source_files: source_files.clone(),
        watched_dirs: watched_dirs.clone(),
    };

    if let Some(found) = find_cached_archive(kind, &cache_dir, policy, target) {
        let seal = make_source_seal(found.archive_path.clone());
        return Ok((found, seal));
    }

    fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("cannot create {}: {e}", cache_dir.display()))?;
    let lock_path = cache_dir.join(".build.lock");
    let lock_file = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("cannot open {}: {e}", lock_path.display()))?;
    let _lock = LockedFile::exclusive(lock_file)
        .map_err(|e| format!("cannot lock {}: {e}", lock_path.display()))?;

    // Re-check after acquiring the lock in case a concurrent build finished.
    if let Some(found) = find_cached_archive(kind, &cache_dir, policy, target) {
        let seal = make_source_seal(found.archive_path.clone());
        return Ok((found, seal));
    }

    let tmp_dir = cache_dir.join(format!(".build-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("cannot create {}: {e}", tmp_dir.display()))?;

    let build_result = (|| -> Result<PreparedArchive, String> {
        let mut cmd = archive_build_command(
            kind,
            &cargo()?,
            &ws_root,
            policy,
            target,
            rustc_path,
            &tmp_dir,
            macosx_target.as_deref(),
        );

        let output = cmd
            .output()
            .map_err(|e| format!("failed to build forge-allocator-abi for `{target}`: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "building forge-allocator-abi for `{target}` failed:\n{}",
                stderr.trim()
            ));
        }

        let raw_archive_path = tmp_dir
            .join(target)
            .join("release")
            .join(archive_name(target, "forge_allocator_abi"));
        let raw_bytes = fs::read(&raw_archive_path).map_err(|e| {
            format!(
                "cannot read built allocator archive {}: {e}",
                raw_archive_path.display()
            )
        })?;
        // Rust bundles raw-dylib import members for ProcessPrng and
        // RtlDllShutdownInProgress. Extracting only the LTO object would
        // discard them. Let the COFF linker pull the members it needs.
        if crate::wrapper::is_experimental_windows(target) {
            return stage_verified_archive(kind, &raw_bytes, &cache_dir, policy, target);
        }
        let archive = ArchiveFile::parse(&*raw_bytes)
            .map_err(|e| format!("cannot parse {}: {e}", raw_archive_path.display()))?;

        let repack_dir = tmp_dir.join("repack");
        fs::create_dir_all(&repack_dir)
            .map_err(|e| format!("cannot create {}: {e}", repack_dir.display()))?;
        let mut extracted = Vec::new();
        for member in archive.members() {
            let member = member.map_err(|e| format!("corrupt archive member: {e}"))?;
            let Ok(name) = std::str::from_utf8(member.name()) else {
                continue;
            };
            if name.starts_with("forge_allocator_abi") && name.ends_with(".o") {
                let data = member
                    .data(&*raw_bytes)
                    .map_err(|e| format!("cannot extract `{name}`: {e}"))?;
                let obj_path = repack_dir.join(format!("forge_allocator_abi.{}.o", extracted.len()));
                fs::write(&obj_path, data)
                    .map_err(|e| format!("cannot write {}: {e}", obj_path.display()))?;
                extracted.push(obj_path);
            }
        }
        if extracted.is_empty() {
            return Err(format!(
                "built {} contained no `forge_allocator_abi*.o` object member",
                raw_archive_path.display()
            ));
        }

        let repacked_path = repack_dir.join("libforge_alloc.a");
        pack_archive(&extracted, &repacked_path, target, sysroot, host_target)?;
        let repacked_bytes = fs::read(&repacked_path)
            .map_err(|e| format!("cannot read {}: {e}", repacked_path.display()))?;
        stage_verified_archive(kind, &repacked_bytes, &cache_dir, policy, target)
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    build_result.map(|prepared| {
        let seal = make_source_seal(prepared.archive_path.clone());
        (prepared, seal)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_resolution_precedence_and_errors() {
        assert_eq!(resolve_policy(&[], None).unwrap(), AllocatorPolicy::System);
        assert_eq!(
            resolve_policy(&[], Some("forge")).unwrap(),
            AllocatorPolicy::Forge
        );
        assert_eq!(
            resolve_policy(&[], Some("forge-hardened")).unwrap(),
            AllocatorPolicy::ForgeHardened
        );
        assert_eq!(
            resolve_policy(&[Some("forge-hardened".into())], Some("forge")).unwrap(),
            AllocatorPolicy::ForgeHardened
        );
        assert_eq!(
            resolve_policy(&[], Some("auto")).unwrap(),
            AllocatorPolicy::Auto
        );
        // CLI overrides env (even if env has another valid value).
        assert_eq!(
            resolve_policy(&[Some("system".into())], Some("forge")).unwrap(),
            AllocatorPolicy::System
        );
        // Duplicate identical CLI flags are accepted.
        assert_eq!(
            resolve_policy(&[Some("forge".into()), Some("forge".into())], None).unwrap(),
            AllocatorPolicy::Forge
        );
        // Contradictory CLI flags are rejected.
        assert!(
            resolve_policy(&[Some("forge".into()), Some("system".into())], None)
                .unwrap_err()
                .contains("contradictory")
        );
        assert!(
            resolve_policy(
                &[Some("forge".into()), Some("forge-hardened".into())],
                None
            )
            .unwrap_err()
            .contains("contradictory")
        );
        // Missing or empty value is rejected.
        assert!(resolve_policy(&[None], None).is_err());
        assert!(resolve_policy(&[Some(String::new())], None).is_err());
        // Invalid value in CLI or env is rejected.
        assert!(resolve_policy(&[Some("jemalloc".into())], None).is_err());
        assert!(resolve_policy(&[], Some("mimalloc")).is_err());
    }

    #[test]
    fn plan_roundtrip_and_alloc_id_sensitivity() {
        let hash = "a".repeat(64);
        let plan = PreparedArchive {
            policy: AllocatorPolicy::Forge,
            target: "x86_64-unknown-linux-musl".into(),
            archive_dir: PathBuf::from("/tmp/forge/cache"),
            lib_name: "forge_alloc_aaaaaaaaaaaa".into(),
            archive_path: PathBuf::from("/tmp/forge/cache/libforge_alloc_aaaaaaaaaaaa.a"),
            archive_hash: hash.clone(),
            layout_id: forge_allocator_core::LAYOUT_ID_FAST,
            abi_version: forge_allocator_core::classes::ABI_VERSION,
            engine_version: ENGINE_VERSION.into(),
        };
        let encoded = plan.encode_plan();
        assert_eq!(PreparedArchive::decode_plan(&encoded), Some(plan));

        let hardened_plan = PreparedArchive {
            policy: AllocatorPolicy::ForgeHardened,
            target: "x86_64-unknown-linux-musl".into(),
            archive_dir: PathBuf::from("/tmp/forge/cache"),
            lib_name: "forge_alloc_hardened_aaaaaaaaaaaa".into(),
            archive_path: PathBuf::from(
                "/tmp/forge/cache/libforge_alloc_hardened_aaaaaaaaaaaa.a",
            ),
            archive_hash: hash.clone(),
            layout_id: forge_allocator_core::LAYOUT_ID_HARDENED,
            abi_version: forge_allocator_core::classes::ABI_VERSION,
            engine_version: ENGINE_VERSION.into(),
        };
        let encoded_h = hardened_plan.encode_plan();
        assert_eq!(
            PreparedArchive::decode_plan(&encoded_h),
            Some(hardened_plan)
        );

        let base = compute_alloc_id(
            AllocatorPolicy::Forge,
            "x86_64-unknown-linux-musl",
            "crt-static",
            ENGINE_VERSION,
            &hash,
            forge_allocator_core::classes::ABI_VERSION,
            forge_allocator_core::LAYOUT_ID_FAST,
            false,
            false,
        );
        let hardened = compute_alloc_id(
            AllocatorPolicy::ForgeHardened,
            "x86_64-unknown-linux-musl",
            "crt-static",
            ENGINE_VERSION,
            &hash,
            forge_allocator_core::classes::ABI_VERSION,
            forge_allocator_core::LAYOUT_ID_HARDENED,
            false,
            true,
        );
        let diff_crt = compute_alloc_id(
            AllocatorPolicy::Forge,
            "x86_64-unknown-linux-musl",
            "crt-dynamic",
            ENGINE_VERSION,
            &hash,
            forge_allocator_core::classes::ABI_VERSION,
            forge_allocator_core::LAYOUT_ID_FAST,
            false,
            false,
        );
        let diff_hash = compute_alloc_id(
            AllocatorPolicy::Forge,
            "x86_64-unknown-linux-musl",
            "crt-static",
            ENGINE_VERSION,
            &"b".repeat(64),
            forge_allocator_core::classes::ABI_VERSION,
            forge_allocator_core::LAYOUT_ID_FAST,
            false,
            false,
        );
        let diff_fast = compute_alloc_id(
            AllocatorPolicy::Forge,
            "x86_64-unknown-linux-musl",
            "crt-static",
            ENGINE_VERSION,
            &hash,
            forge_allocator_core::classes::ABI_VERSION,
            forge_allocator_core::LAYOUT_ID_FAST,
            false,
            true,
        );
        assert_ne!(base, hardened);
        assert_ne!(base, diff_crt);
        assert_ne!(base, diff_hash);
        assert_ne!(base, diff_fast);
    }

    #[test]
    fn windows_archives_follow_the_target_abi() {
        for (target, file) in [
            (crate::wrapper::WINDOWS_GNU, "libforge_allocator_abi.a"),
            (crate::wrapper::WINDOWS_MSVC, "forge_allocator_abi.lib"),
        ] {
            assert!(is_eligible_target(target));
            assert_eq!(archive_name(target, "forge_allocator_abi"), file);
            for policy in [AllocatorPolicy::Forge, AllocatorPolicy::ForgeHardened] {
                let name = format!("{}abc123abc123", policy.archive_lib_prefix());
                let dir = PathBuf::from(r"C:\Forge Home\cache");
                let plan = PreparedArchive {
                    policy,
                    target: target.into(),
                    archive_path: dir.join(archive_name(target, &name)),
                    archive_dir: dir,
                    lib_name: name,
                    archive_hash: "a".repeat(64),
                    layout_id: policy.expected_layout_id().unwrap(),
                    abi_version: forge_allocator_core::classes::ABI_VERSION,
                    engine_version: ENGINE_VERSION.into(),
                };
                assert_eq!(PreparedArchive::decode_plan(&plan.encode_plan()), Some(plan));
            }
        }
        assert!(!is_eligible_target("i686-pc-windows-gnu"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_archives_link_and_run() {
        let home = crate::private_tmp::PrivateDir::new("alloc").unwrap();
        let rustc = Path::new(env!("CARGO")).with_file_name("rustc.exe");
        let target = crate::wrapper::HOST_TARGET;
        let src = home.path().join("client.rs");
        let exe = home.path().join("client.exe");
        fs::write(&src, r#"
            unsafe extern "C" {
                fn __forge_v1_alloc(n: usize, a: usize) -> *mut u8;
                fn __forge_v1_free_sized(p: *mut u8, n: usize, a: usize);
            }
            fn main() {
                unsafe {
                    let p = __forge_v1_alloc(64, 8);
                    assert!(!p.is_null());
                    p.write_bytes(1, 64);
                    __forge_v1_free_sized(p, 64, 8);
                }
            }
        "#).unwrap();
        for policy in [AllocatorPolicy::Forge, AllocatorPolicy::ForgeHardened] {
            let (archive, _) = prepare_archive(
                ArchiveKind::Private,
                None,
                policy,
                target,
                home.path(),
                home.path(),
                &rustc,
                || Ok(env!("CARGO").into()),
                home.path(),
                target,
                "test",
            )
            .unwrap();
            assert_eq!(
                find_cached_archive(ArchiveKind::Private, &archive.archive_dir, policy, target),
                Some(archive.clone())
            );
            assert!(
                Command::new(&rustc)
                    .arg(&src)
                    .arg(format!("-Lnative={}", archive.archive_dir.display()))
                    .arg(format!("-lstatic={}", archive.lib_name))
                    .arg("-o")
                    .arg(&exe)
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(Command::new(&exe).status().unwrap().success());
        }
    }

    #[test]
    fn env_names_normalize_target_triples() {
        assert_eq!(
            alloc_id_env_name("x86_64-unknown-linux-musl"),
            "__FORGE_ALLOC_ID_X86_64_UNKNOWN_LINUX_MUSL"
        );
        assert_eq!(
            alloc_plan_env_name("aarch64-apple-darwin"),
            "__FORGE_ALLOC_PLAN_AARCH64_APPLE_DARWIN"
        );
    }

    fn synthetic_gnu_archive(symbols: &[&str]) -> Vec<u8> {
        let mut symtab = Vec::new();
        symtab.extend_from_slice(&(symbols.len() as u32).to_be_bytes());
        let mut names = Vec::new();
        for s in symbols {
            names.extend_from_slice(s.as_bytes());
            names.push(0);
        }
        let symtab_body_len = 4 + symbols.len() * 4 + names.len();
        let symtab_padded = symtab_body_len + (symtab_body_len & 1);
        let obj_offset = (8 + 60 + symtab_padded) as u32;
        for _ in symbols {
            symtab.extend_from_slice(&obj_offset.to_be_bytes());
        }
        symtab.extend_from_slice(&names);

        let mut out = Vec::new();
        out.extend_from_slice(b"!<arch>\n");
        let hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "/", "0", "0", "0", "0", symtab.len()
        );
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&symtab);
        if out.len() % 2 == 1 {
            out.push(b'\n');
        }
        let obj_hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "stub.o/", "0", "0", "0", "100644", 4
        );
        out.extend_from_slice(obj_hdr.as_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out
    }

    #[test]
    fn verify_archive_enforces_layout_sentinel_and_mangled_forbidden_symbols() {
        let fast_id = forge_allocator_core::LAYOUT_ID_FAST;
        let hardened_id = forge_allocator_core::LAYOUT_ID_HARDENED;
        let expected_layout = layout_sentinel_symbol(fast_id);
        let hardened_layout = layout_sentinel_symbol(hardened_id);
        let base_linux = [
            "__forge_v1_alloc",
            "__forge_v1_zalloc",
            "__forge_v1_free_sized",
            "__forge_v1_realloc",
            "__forge_v1_alloc_class",
            "__forge_v1_alloc_zeroed_class",
            "__forge_v1_free_class",
            "__forge_v1_realloc_class",
            "fa_v1_layout_id",
            expected_layout.as_str(),
        ];
        let valid_linux = synthetic_gnu_archive(&base_linux);
        assert!(verify_archive_symbols(&valid_linux, "x86_64-unknown-linux-gnu", fast_id).is_ok());
        let target = "x86_64-unknown-linux-gnu";
        let err = verify_symbols(&valid_linux, target, fast_id, ArchiveKind::Hub).unwrap_err();
        assert!(err.contains("fa_v1_default_domain"));
        let mut hub = base_linux.to_vec();
        hub.extend([
            "fa_v1_default_domain",
            "fa_v1_alloc",
            "fa_v1_free_sized",
            "fa_v1_domain_retain",
            "fa_v1_domain_release",
        ]);
        let verify = |names: &[&str]| verify_symbols(&synthetic_gnu_archive(names), target, fast_id, ArchiveKind::Hub);
        verify(&hub).unwrap();
        hub.push(&expected_layout);
        assert!(verify(&hub).unwrap_err().contains("duplicate layout sentinel"));
        // Cross-profile mix (fast archive checked as hardened) must fail.
        assert!(
            verify_archive_symbols(&valid_linux, "x86_64-unknown-linux-gnu", hardened_id)
                .unwrap_err()
                .contains("layout_id mismatch")
        );

        let mut hardened_linux_syms = base_linux[..base_linux.len() - 1].to_vec();
        hardened_linux_syms.push(hardened_layout.as_str());
        let valid_hardened = synthetic_gnu_archive(&hardened_linux_syms);
        assert!(
            verify_archive_symbols(&valid_hardened, "x86_64-unknown-linux-gnu", hardened_id)
                .is_ok()
        );
        assert!(
            verify_archive_symbols(&valid_hardened, "x86_64-unknown-linux-gnu", fast_id)
                .unwrap_err()
                .contains("layout_id mismatch")
        );

        let base_darwin: Vec<String> = base_linux.iter().map(|s| format!("_{s}")).collect();
        let base_darwin_refs: Vec<&str> = base_darwin.iter().map(String::as_str).collect();
        let valid_darwin = synthetic_gnu_archive(&base_darwin_refs);
        assert!(verify_archive_symbols(&valid_darwin, "aarch64-apple-darwin", fast_id).is_ok());

        // Missing layout sentinel must fail.
        let missing_sentinel = synthetic_gnu_archive(&base_linux[..base_linux.len() - 1]);
        let err =
            verify_archive_symbols(&missing_sentinel, "x86_64-unknown-linux-gnu", fast_id)
                .unwrap_err();
        assert!(err.contains("layout sentinel"), "unexpected err: {err}");

        // Wrong layout sentinel must fail.
        let mut wrong_syms = base_linux[..base_linux.len() - 1].to_vec();
        wrong_syms.push("__forge_v1_layout_1111111111111111");
        let wrong_archive = synthetic_gnu_archive(&wrong_syms);
        let err = verify_archive_symbols(&wrong_archive, "x86_64-unknown-linux-gnu", fast_id)
            .unwrap_err();
        assert!(err.contains("layout_id mismatch"), "unexpected err: {err}");

        // Mangled Rust panic and allocator symbols must be rejected on Linux and Darwin.
        for bad in [
            "rust_begin_unwind",
            "_RNvCs1234_7___rustc17rust_begin_unwind",
            "_ZN4core9panicking17rust_begin_unwind17h0123456789abcdefE",
            "__rust_alloc",
            "_RNvCs1234_7___rustc12___rust_alloc",
            "_ZN7___rustc12__rust_allocE",
            "_ZN7___rustc14__rust_dealloc17h0123456789abcdefE",
            "_RNvCs1234_7___rustc14___rust_realloc",
            "_RNvCs1234_7___rustc19___rust_alloc_zeroed",
            "malloc",
            "free",
        ] {
            let mut syms = base_linux.to_vec();
            syms.push(bad);
            let bytes = synthetic_gnu_archive(&syms);
            let err = verify_archive_symbols(&bytes, "x86_64-unknown-linux-gnu", fast_id)
                .expect_err(&format!("must reject `{bad}`"));
            assert!(err.contains("must not define"), "unexpected err for `{bad}`: {err}");

            let darwin_syms: Vec<String> = syms.iter().map(|s| format!("_{s}")).collect();
            let darwin_refs: Vec<&str> = darwin_syms.iter().map(String::as_str).collect();
            let darwin_bytes = synthetic_gnu_archive(&darwin_refs);
            assert!(
                verify_archive_symbols(&darwin_bytes, "aarch64-apple-darwin", fast_id).is_err(),
                "must reject darwin `_{bad}`"
            );
        }
    }

    #[test]
    fn archive_build_command_isolates_cwd_rustflags_and_deployment_target() {
        let ws = Path::new("/tmp/forge-ws-example");
        let tmp = Path::new("/tmp/forge-tmp-example");
        let cargo = Path::new("/usr/bin/cargo");
        let rustc = Path::new("/usr/bin/rustc");

        let mac_cmd = archive_build_command(
            ArchiveKind::Private,
            cargo,
            ws,
            AllocatorPolicy::Forge,
            "aarch64-apple-darwin",
            rustc,
            tmp,
            Some("13.0"),
        );
        assert_eq!(mac_cmd.get_current_dir(), Some(ws));
        let mac_args: Vec<&OsStr> = mac_cmd.get_args().collect();
        assert!(mac_args.contains(&OsStr::new("private-shims,panic-abort")));
        let mac_envs: std::collections::HashMap<_, _> = mac_cmd.get_envs().collect();
        assert_eq!(mac_envs.get(OsStr::new("CARGO_ENCODED_RUSTFLAGS")), Some(&Some(OsStr::new(""))));
        assert_eq!(mac_envs.get(OsStr::new("RUSTFLAGS")), Some(&None));
        assert_eq!(mac_envs.get(OsStr::new("CARGO_BUILD_RUSTFLAGS")), Some(&None));
        assert_eq!(
            mac_envs.get(OsStr::new("CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS")),
            Some(&None)
        );
        assert_eq!(
            mac_envs.get(OsStr::new("MACOSX_DEPLOYMENT_TARGET")),
            Some(&Some(OsStr::new("13.0")))
        );

        let hardened_cmd = archive_build_command(
            ArchiveKind::Private,
            cargo,
            ws,
            AllocatorPolicy::ForgeHardened,
            "aarch64-apple-darwin",
            rustc,
            tmp,
            Some("13.0"),
        );
        let hardened_args: Vec<&OsStr> = hardened_cmd.get_args().collect();
        assert!(hardened_args.contains(&OsStr::new("private-shims,panic-abort,hardened")));

        let linux_cmd = archive_build_command(
            ArchiveKind::Private,
            cargo,
            ws,
            AllocatorPolicy::Forge,
            "x86_64-unknown-linux-musl",
            rustc,
            tmp,
            Some("13.0"),
        );
        assert_eq!(linux_cmd.get_current_dir(), Some(ws));
        let linux_envs: std::collections::HashMap<_, _> = linux_cmd.get_envs().collect();
        assert_eq!(
            linux_envs.get(OsStr::new("CARGO_ENCODED_RUSTFLAGS")),
            Some(&Some(OsStr::new("")))
        );
        assert_eq!(linux_envs.get(OsStr::new("RUSTC_BOOTSTRAP")), Some(&None));
        assert_eq!(linux_envs.get(OsStr::new("RUSTFLAGS")), Some(&None));
        assert_eq!(linux_envs.get(OsStr::new("CARGO_BUILD_RUSTFLAGS")), Some(&None));
        assert_eq!(linux_envs.get(OsStr::new("MACOSX_DEPLOYMENT_TARGET")), Some(&None));
    }

    #[test]
    fn source_build_key_tracks_macosx_deployment_target_on_darwin() {
        let Some(ws_root) = find_workspace_root() else {
            return;
        };
        let (k_none, files, dirs) = source_build_key_with_env(
            ArchiveKind::Private,
            &ws_root,
            AllocatorPolicy::Forge,
            "aarch64-apple-darwin",
            "rustc-test-id",
            None,
        )
        .unwrap();
        assert!(!files.is_empty());
        assert!(!dirs.is_empty());
        let (k_hardened, _, _) = source_build_key_with_env(
            ArchiveKind::Private,
            &ws_root,
            AllocatorPolicy::ForgeHardened,
            "aarch64-apple-darwin",
            "rustc-test-id",
            None,
        )
        .unwrap();
        assert_ne!(k_none, k_hardened, "fast and hardened build keys must differ");
        let (k_13, _, _) = source_build_key_with_env(
            ArchiveKind::Private,
            &ws_root,
            AllocatorPolicy::Forge,
            "aarch64-apple-darwin",
            "rustc-test-id",
            Some("13.0"),
        )
        .unwrap();
        let (k_14, _, _) = source_build_key_with_env(
            ArchiveKind::Private,
            &ws_root,
            AllocatorPolicy::Forge,
            "aarch64-apple-darwin",
            "rustc-test-id",
            Some("14.0"),
        )
        .unwrap();
        assert_ne!(k_none, k_13);
        assert_ne!(k_13, k_14);

        // Non-Darwin targets must ignore MACOSX_DEPLOYMENT_TARGET.
        let (l_none, _, _) = source_build_key_with_env(
            ArchiveKind::Private,
            &ws_root,
            AllocatorPolicy::Forge,
            "x86_64-unknown-linux-musl",
            "rustc-test-id",
            None,
        )
        .unwrap();
        let (l_14, _, _) = source_build_key_with_env(
            ArchiveKind::Private,
            &ws_root,
            AllocatorPolicy::Forge,
            "x86_64-unknown-linux-musl",
            "rustc-test-id",
            Some("14.0"),
        )
        .unwrap();
        assert_eq!(l_none, l_14);
    }
}
