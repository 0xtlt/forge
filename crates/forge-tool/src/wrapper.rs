//! `forge` as cargo's `RUSTC_WRAPPER` ([`run`]): selects the backend (Forge
//! for supported target code and, when `__FORGE_HOST_MACROS` is set, host
//! proc-macros/libs; LLVM otherwise), hashes level-1 (`K1`) and level-2
//! (dep-info sources + `env!`) inputs for relocatable store hits/misses,
//! manages sidecar dependency IDs and impurity/manifest-reader guards, and
//! coordinates inline LLVM/linker/dev-dylib and host-macro fallbacks.

#[cfg(unix)]
pub(crate) mod snapshot;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::explain;
use crate::hash::{self, Hasher};
use crate::store::{self, Manifest, Method, Output, Store};

#[cfg(not(any(
    all(windows, target_arch = "x86_64", any(target_env = "gnu", target_env = "msvc")),
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "x86_64"),
)))]
pub const HOST_TARGET: &str = "aarch64-apple-darwin";
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
pub const HOST_TARGET: &str = "x86_64-apple-darwin";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
pub const HOST_TARGET: &str = "aarch64-unknown-linux-gnu";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
pub const HOST_TARGET: &str = "x86_64-unknown-linux-gnu";
#[cfg(all(windows, target_arch = "x86_64", target_env = "gnu"))]
pub const HOST_TARGET: &str = "x86_64-pc-windows-gnu";
#[cfg(all(windows, target_arch = "x86_64", target_env = "msvc"))]
pub const HOST_TARGET: &str = "x86_64-pc-windows-msvc";

/// Targets accepted by both front-end and wrapper.
pub const FORGE_TARGETS: &[&str] = &[
    "aarch64-apple-darwin", "x86_64-apple-darwin",
    "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-musl", "x86_64-unknown-linux-musl",
    "aarch64-linux-android",
    "aarch64-apple-ios", "aarch64-apple-ios-sim", "aarch64-apple-ios-macabi",
    "aarch64-apple-tvos", "aarch64-apple-tvos-sim",
    "aarch64-apple-watchos", "aarch64-apple-watchos-sim",
    "aarch64-apple-visionos", "aarch64-apple-visionos-sim",
    "wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-wasip2",
];

/// Self-contained Linux musl targets cross-linkable with `rust-lld`.
pub const LINUX_MUSL_TARGETS: &[&str] = &["aarch64-unknown-linux-musl", "x86_64-unknown-linux-musl"];

pub const WINDOWS_GNU: &str = "x86_64-pc-windows-gnu";
pub const WINDOWS_MSVC: &str = "x86_64-pc-windows-msvc";
pub const WINDOWS_OPT_IN: &str = "enable the experimental x64 Windows backend with FORGE_EXPERIMENTAL_WINDOWS=1";

pub fn is_experimental_windows(target: &str) -> bool {
    matches!(target, WINDOWS_GNU | WINDOWS_MSVC)
}

pub(super) fn is_wasm32(target: &str) -> bool {
    target.starts_with("wasm32-")
}

pub(super) fn is_panic_abort(value: &str) -> bool {
    matches!(value, "abort" | "immediate-abort")
}

/// All supported `wasm32-*` targets default to `panic = "abort"` in `rustc`.
pub(super) fn default_panic_abort(target: &str) -> bool {
    is_wasm32(target)
}

/// True when Forge supports the unit's panic strategy (wasm32 unwinding requires `wasm_eh`).
pub(super) fn allows_forge_unwind(target: &str, explicit_panic: Option<&str>, wasm_eh: bool) -> bool {
    let panic_abort = explicit_panic.map_or_else(|| default_panic_abort(target), is_panic_abort);
    panic_abort || !is_wasm32(target) || wasm_eh
}

/// True when `-C target-cpu` / `-C target-feature` enable wasm32 `exception-handling`.
pub(super) fn wasm_exception_handling<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    let (mut cpu, mut flag) = ("generic", None);
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "target-cpu" => cpu = value.unwrap_or_default(),
            "target-feature" => {
                for f in value.unwrap_or_default().split(',') {
                    match f.trim() {
                        "+exception-handling" => flag = Some(true),
                        "-exception-handling" => flag = Some(false),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    flag.unwrap_or(cpu == "bleeding-edge")
}

/// Returns the first Wasm 2.0 feature disabled by `-C target-cpu`/`target-feature` (forces LLVM).
pub(super) fn wasm1_feature<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> Option<&'static str> {
    let (mut cpu, mut features) = ("generic", Vec::new());
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "target-cpu" => cpu = value.unwrap_or_default(),
            "target-feature" => features.push(value.unwrap_or_default()),
            _ => {}
        }
    }
    forge::wasm_features::resolve(cpu, features).missing()
}

pub const NATIVE_HOSTS: &[&str] =
    &["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"];

pub fn host_supported(host: &str) -> bool {
    NATIVE_HOSTS.contains(&host) || is_experimental_windows(host)
}

pub(crate) fn defers_native_code(lto: Option<&str>, lazy_libs: Option<&str>) -> bool {
    (lto == Some("auto") && lazy_libs != Some("0")) || (lto == Some("1") && lazy_libs == Some("1"))
}

pub fn is_linux_gnu_host(host: &str) -> bool {
    matches!(host, "aarch64-unknown-linux-gnu" | "x86_64-unknown-linux-gnu")
}

pub fn supported_target(target: &str) -> bool {
    FORGE_TARGETS.contains(&target)
        || (is_experimental_windows(target) && std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() == Ok("1"))
}

/// Front-end build context passed to each wrapper invocation via environment.
#[derive(Clone)]
pub struct Ctx {
    pub store_root: PathBuf,
    pub no_store: bool,
    pub rustc_id: String,
    /// `rustc -vV` digest for `--explain-misses` only (not hashed into K1).
    pub rustc_version_digest: String,
    pub backend: Option<String>,
    pub backend_id: String,
    pub unwind: bool,
    pub cross: bool,
    pub host: String,
    pub host_macros: bool,
    pub threads: Option<String>,
    pub llvm_threads: Option<String>,
    pub adaptive_threads: Option<AdaptiveThreads>,
    pub session: Option<PathBuf>,
    pub workspace_root: Option<PathBuf>,
    pub cold: bool,
    /// Fail-closed flag set only when the front-end verified every target profile dir was fresh.
    pub fresh_profile: bool,
    /// Set `RUSTC_BOOTSTRAP=1` only on wrapped `rustc` calls passing `-Zcodegen-backend=...`.
    pub rustc_bootstrap: bool,
    pub rustc_nightly: bool,
    pub allow_unstable_remap: bool,
    pub sysroot: Option<PathBuf>,
    pub no_lld: NoLld,
    pub linker: ForgeLinker,
    pub keep_host_linker: bool,
    pub no_llvm_fallback: bool,
    pub llvm_asked: bool,
    pub explain: bool,
    pub dev_dylib: bool,
    pub no_relocate: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NoLld {
    #[default]
    Off,
    SkipForge,
    DisableRustc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkerPreference {
    Auto,
    Wild,
    Mold,
    Lld,
    System,
}

impl LinkerPreference {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "wild" => Some(Self::Wild),
            "mold" => Some(Self::Mold),
            "lld" => Some(Self::Lld),
            "system" => Some(Self::System),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wild => "wild",
            Self::Mold => "mold",
            Self::Lld => "lld",
            Self::System => "system",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalLinkerKind {
    Wild,
    Mold,
}

impl ExternalLinkerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wild => "wild",
            Self::Mold => "mold",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wild" => Some(Self::Wild),
            "mold" => Some(Self::Mold),
            _ => None,
        }
    }
}

/// Active linker override passed via `__FORGE_LINKER`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ForgeLinker {
    #[default]
    Default,
    Lld,
    System { disable_rustc_lld: bool },
    External { kind: ExternalLinkerKind, shim_dir: PathBuf, version: String, disable_rustc_lld: bool },
}

const DISABLE_RUSTC_LLD_FLAG: &str = "disable-rustc-lld";
pub(crate) const HOST_LINKER_ENV: &str = "FORGE_HOST_LINKER";
pub(crate) const INTERNAL_HOST_LINKER_ENV: &str = "__FORGE_HOST_LINKER";

pub(crate) fn parse_keep_host_linker(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "keep" => Some(true),
        "auto" | "" => Some(false),
        _ => None,
    }
}

impl ForgeLinker {
    pub fn encode_env(&self) -> Option<String> {
        match self {
            Self::Default => None,
            Self::Lld => Some("lld".to_string()),
            Self::System { disable_rustc_lld: false } => Some("system".to_string()),
            Self::System { disable_rustc_lld: true } => Some(format!("system\t{DISABLE_RUSTC_LLD_FLAG}")),
            Self::External { kind, shim_dir, version, disable_rustc_lld } => {
                let dir = shim_dir.to_str()?;
                Some(if *disable_rustc_lld {
                    format!("{}\t{dir}\t{version}\t{DISABLE_RUSTC_LLD_FLAG}", kind.as_str())
                } else {
                    format!("{}\t{dir}\t{version}", kind.as_str())
                })
            }
        }
    }

    pub fn parse_env(raw: &str) -> Option<Self> {
        let mut parts = raw.split('\t');
        match parts.next()? {
            "lld" => parts.next().is_none().then_some(Self::Lld),
            "system" => match parts.next() {
                None => Some(Self::System { disable_rustc_lld: false }),
                Some(DISABLE_RUSTC_LLD_FLAG) if parts.next().is_none() => Some(Self::System { disable_rustc_lld: true }),
                _ => None,
            },
            kind_str => {
                let kind = ExternalLinkerKind::parse(kind_str)?;
                let shim_dir = parts.next().filter(|s| !s.is_empty())?;
                let version = parts.next().filter(|s| !s.is_empty())?;
                let disable_rustc_lld = match parts.next() {
                    None => false,
                    Some(DISABLE_RUSTC_LLD_FLAG) if parts.next().is_none() => true,
                    _ => return None,
                };
                Some(Self::External { kind, shim_dir: PathBuf::from(shim_dir), version: version.to_owned(), disable_rustc_lld })
            }
        }
    }
}

pub(crate) fn rustc_bootstrap_disabled() -> bool {
    std::env::var("RUSTC_BOOTSTRAP").as_deref() == Ok("-1")
}

fn parse_bool_opt_in(v: &str) -> bool {
    let v = v.trim();
    v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") || v.eq_ignore_ascii_case("on")
}

/// Whether bounded workspace incremental session caching (`v2/incr-packs/`) is enabled.
pub(crate) fn store_incremental_enabled_with(incr_max_size: u64, var: impl Fn(&str) -> Option<OsString>) -> bool {
    if incr_max_size == 0 {
        return false;
    }
    match var("FORGE_STORE_INCREMENTAL") {
        Some(v) => v.to_str().is_some_and(parse_bool_opt_in),
        None => !crate::power::ci_env(|name| var(name).and_then(|v| v.into_string().ok())),
    }
}

/// Returns `(incr_enabled, portable)`: local Forge builds keep checkout-local warming even if `incr_max_size == 0`.
fn resolve_incremental_warming(uses_forge: bool, incr_max_size: u64, var: impl Fn(&str) -> Option<OsString>) -> (bool, bool) {
    let setting = var("FORGE_STORE_INCREMENTAL");
    let portable = store_incremental_enabled_with(incr_max_size, &var);
    let in_ci = || crate::power::ci_env(|name| var(name).and_then(|v| v.into_string().ok()));
    let incr_enabled = portable || (uses_forge && setting.is_none() && !in_ci());
    (incr_enabled, portable)
}

impl Ctx {
    fn can_use_unstable_flag(&self, uses_forge: bool) -> bool {
        !rustc_bootstrap_disabled() && (self.rustc_nightly || (uses_forge && self.rustc_bootstrap))
    }

    fn can_use_remap_cwd_prefix(&self, uses_forge: bool) -> bool {
        self.allow_unstable_remap && self.can_use_unstable_flag(uses_forge)
    }

    fn can_use_frontend_threads(&self, uses_forge: bool) -> bool {
        self.can_use_unstable_flag(uses_forge)
    }

    pub(crate) fn can_use_dev_dylib_unstable(&self, uses_forge: bool) -> bool {
        self.can_use_unstable_flag(uses_forge)
    }

    pub fn from_env() -> Option<Ctx> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let boot_off = rustc_bootstrap_disabled();
        Some(Ctx {
            store_root: PathBuf::from(var("__FORGE_STORE")?),
            no_store: var("__FORGE_NO_STORE").is_some(),
            rustc_id: var("__FORGE_RUSTC_ID")?,
            rustc_version_digest: var("__FORGE_EXPLAIN_RUSTC_VERSION").unwrap_or_default(),
            backend: (!boot_off).then(|| var("__FORGE_BACKEND")).flatten(),
            backend_id: if boot_off { "llvm".into() } else { var("__FORGE_BACKEND_ID").unwrap_or_else(|| "llvm".into()) },
            unwind: var("__FORGE_UNWIND").is_some(),
            cross: var("__FORGE_CROSS").is_some(),
            host: var("__FORGE_HOST").unwrap_or_else(|| HOST_TARGET.to_string()),
            host_macros: var("__FORGE_HOST_MACROS").is_some(),
            threads: (!boot_off).then(|| var("__FORGE_THREADS")).flatten(),
            llvm_threads: (!boot_off).then(|| var("__FORGE_LLVM_THREADS")).flatten(),
            adaptive_threads: parse_adaptive_threads(var("__FORGE_ADAPTIVE_THREADS").as_deref()),
            session: var("__FORGE_SESSION").map(PathBuf::from),
            workspace_root: var("__FORGE_WORKSPACE_ROOT").map(PathBuf::from),
            cold: var("__FORGE_COLD_TARGET").is_some(),
            fresh_profile: var("__FORGE_FRESH_PROFILE").is_some(),
            rustc_bootstrap: !boot_off && var("__FORGE_RUSTC_BOOTSTRAP").is_some(),
            rustc_nightly: var("__FORGE_RUSTC_NIGHTLY").is_some(),
            allow_unstable_remap: !boot_off && var("__FORGE_ALLOW_UNSTABLE_REMAP").is_some(),
            sysroot: var("__FORGE_SYSROOT").map(PathBuf::from),
            explain: var("__FORGE_EXPLAIN").is_some(),
            no_lld: match var("__FORGE_NO_LLD").as_deref() {
                Some("disable-rustc") => NoLld::DisableRustc,
                Some(_) => NoLld::SkipForge,
                None if std::env::var_os("FORGE_NO_LLD").is_some_and(|v| !v.is_empty() && v != "0") => NoLld::SkipForge,
                None => NoLld::Off,
            },
            linker: var("__FORGE_LINKER")
                .as_deref()
                .and_then(ForgeLinker::parse_env)
                .unwrap_or_else(|| match var("FORGE_LINKER").as_deref().and_then(LinkerPreference::parse) {
                    Some(LinkerPreference::Lld) => ForgeLinker::Lld,
                    Some(LinkerPreference::System) => ForgeLinker::System { disable_rustc_lld: false },
                    _ => ForgeLinker::Default,
                }),
            keep_host_linker: var(INTERNAL_HOST_LINKER_ENV)
                .or_else(|| var(HOST_LINKER_ENV))
                .is_some_and(|v| parse_keep_host_linker(&v) == Some(true)),
            no_llvm_fallback: var("__FORGE_NO_LLVM_FALLBACK").is_some(),
            llvm_asked: var("__FORGE_LLVM_ASKED").is_some(),
            dev_dylib: crate::dev_dylib::parse_toggle(
                var(crate::dev_dylib::INTERNAL_ENV_FLAG)
                    .or_else(|| var(crate::dev_dylib::ENV_FLAG))
                    .as_deref(),
            ),
            no_relocate: var(crate::dev_dylib::INTERNAL_NO_RELOCATE_ENV).is_some(),
        })
    }
}

/// Configuration-id scope recorded in Cargo's dep-info so unrelated setting changes don't dirty units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConfigScope {
    Target,
    Host,
    Check,
}

impl ConfigScope {
    pub(crate) const ALL: [ConfigScope; 3] = [ConfigScope::Target, ConfigScope::Host, ConfigScope::Check];

    pub(crate) fn env(self) -> &'static str {
        match self {
            ConfigScope::Target => "__FORGE_CONFIG_ID",
            ConfigScope::Host => "__FORGE_HOST_CONFIG_ID",
            ConfigScope::Check => "__FORGE_CHECK_CONFIG_ID",
        }
    }

    pub(crate) fn recorded_in(dep_info: &[u8]) -> bool {
        Self::ALL.iter().any(|scope| contains(dep_info, scope.env().as_bytes()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extern<'a> {
    pub spec: &'a str,
    pub path: Option<&'a str>,
}

/// Parsed `rustc` compilation invocation.
#[derive(Debug, Clone)]
pub struct Invocation<'a> {
    pub crate_name: &'a str,
    pub crate_types: Vec<&'a str>,
    pub emit: Vec<&'a str>,
    pub out_dir: &'a Path,
    pub extra_filename: &'a str,
    pub externs: Vec<Extern<'a>>,
    pub search_dirs: Vec<(&'a str, &'a str)>,
    pub dep_dirs: Vec<&'a str>,
    pub target: Option<&'a str>,
    pub panic_abort: bool,
    pub explicit_panic: Option<&'a str>,
    /// True when `-C panic=abort` preceded a final `-C panic=unwind` (RUSTFLAGS override).
    pub abort_overridden: bool,
    pub is_test: bool,
    pub hashed: Vec<(&'a str, &'a str)>,
    pub rendering: Vec<(&'a str, &'a str)>,
    pub uncacheable: Option<&'static str>,
    loads_manifest_reader: OnceLock<bool>,
    loads_impure_macro: OnceLock<ImpureDep>,
    impure_provenance: OnceLock<Option<Provenance>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImpureDep {
    Clean,
    /// Verified via `--extern` sidecar or direct dylib scan; propagates `1` sidecar onto outputs.
    VerifiedImpure,
    /// Conservative `-L` fallback; bypasses store without marking unrelated non-dylib outputs.
    FallbackImpure,
}

impl ImpureDep {
    fn is_impure(self) -> bool { self != ImpureDep::Clean }
    fn is_verified_impure(self) -> bool { self == ImpureDep::VerifiedImpure }
}

/// Display-only provenance for `--explain-misses` on impure proc-macro exposure.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Provenance {
    provider: String,
    digest: String,
    symbols: Vec<String>,
    chain: Vec<String>,
}

impl Provenance {
    /// A field of a record: no separators, no control characters.
    fn field(s: &str) -> String {
        s.chars().map(|c| if c.is_control() || c == ',' { '_' } else { c }).collect()
    }

    fn to_record(&self) -> String {
        let list = |items: &[String]| items.iter().map(|i| Self::field(i)).collect::<Vec<_>>().join(",");
        format!("1\t{}\t{}\t{}\t{}\n", Self::field(&self.provider), Self::field(&self.digest), list(&self.symbols), list(&self.chain))
    }

    fn parse(text: &str) -> Option<Provenance> {
        let rest = text.strip_suffix('\n').unwrap_or(text).strip_prefix("1\t")?;
        let mut parts = rest.split('\t');
        let (provider, digest, symbols, chain) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        let list = |s: &str| s.split(',').filter(|i| !i.is_empty()).map(str::to_owned).collect::<Vec<_>>();
        (parts.next().is_none() && !provider.is_empty())
            .then(|| Provenance { provider: provider.to_owned(), digest: digest.to_owned(), symbols: list(symbols), chain: list(chain) })
    }

    /// The same provider, one dependency further away.
    fn via(mut self, dependency: &str) -> Provenance {
        self.chain.insert(0, dependency.to_owned());
        self
    }

    /// One session log field (no tabs): provider, digest, dependency chain
    /// and matched symbols.
    fn describe(&self) -> String {
        let digest = self.digest.get(..16).unwrap_or(&self.digest);
        let mut s = format!("{} (blake3 {digest})", self.provider);
        if !self.chain.is_empty() {
            s += &format!(" via {}", self.chain.join(" -> "));
        }
        if !self.symbols.is_empty() {
            s += &format!(", matched {}", self.symbols.join(", "));
        }
        s.replace(['\t', '\n', '\r'], " ")
    }
}

fn impure_why_file(artifact: &Path) -> PathBuf { sidecar_file(artifact, ".impure-why") }

fn read_impure_why(artifact: &Path) -> Option<Provenance> {
    Provenance::parse(&fs::read_to_string(impure_why_file(artifact)).ok()?)
}

fn extern_crate_name(e: &Extern) -> String {
    crate::util::extern_crate_name(e.spec).replace('-', "_")
}

fn dylib_crate_name(path: &Path) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let stem = stem.strip_prefix("lib").unwrap_or(stem);
    stem.rsplit_once('-').map_or(stem, |(name, _)| name).to_owned()
}

fn own_provenance(name: &str, bytes: &[u8]) -> Option<Provenance> {
    let symbols = crate::macro_scan::impure_symbols(bytes);
    (!symbols.is_empty()).then(|| Provenance {
        provider: name.to_owned(),
        digest: hash::hex_of(bytes),
        symbols,
        chain: vec![name.to_owned()],
    })
}

fn recorded_impure_flag(artifact: &Path) -> Option<bool> {
    let text = fs::read_to_string(impure_macro_file(artifact)).ok()?;
    match text.strip_prefix("2\t")?.split('\t').next()? {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

fn note_impure_provenance(artifact: &Path, inv: &Invocation, data: Option<&[u8]>) {
    let dylib = is_dylib_path(artifact);
    if (!is_rlib_or_rmeta(artifact) && !dylib) || (!dylib && !inv.loads_impure_macro().is_verified_impure()) {
        return;
    }
    let why = impure_why_file(artifact);
    if recorded_impure_flag(artifact) != Some(true) {
        let _ = fs::remove_file(&why);
        return;
    }
    let own = if dylib {
        match data {
            Some(bytes) => own_provenance(inv.crate_name, bytes),
            None => fs::read(artifact).ok().and_then(|bytes| own_provenance(inv.crate_name, &bytes)),
        }
    } else {
        None
    };
    match own.or_else(|| inv.impure_provenance().cloned()) {
        Some(p) => drop(write_artifact_record(&why, &p.to_record())),
        None => drop(fs::remove_file(&why)),
    }
}

/// Matches a `-C`/`-Z` option name, accepting `_` where `canonical_dash` has `-`.
pub(crate) fn same_flag_name(actual: &str, canonical_dash: &str) -> bool {
    actual.len() == canonical_dash.len()
        && actual.bytes().zip(canonical_dash.bytes()).all(|(a, b)| a == b || (a == b'_' && b == b'-'))
}

/// Long rustc options that consume the next argument as their value (from `rustc_optgroups`).
const LONG_WITH_VALUE: &[&str] = &[
    "--cfg", "--check-cfg", "--crate-name", "--crate-type", "--edition", "--emit", "--print", "--extern", "--sysroot",
    "--error-format", "--json", "--color", "--diagnostic-width", "--remap-path-prefix", "--remap-path-scope", "--cap-lints",
    "--codegen", "--out-dir", "--explain", "--target", "--jobs", "--jobs-frontend", "--jobs-backend", "--jobs-linker",
    "--allow", "--warn", "--deny", "--forbid", "--force-warn", "--env-set",
];

const SHORT_WITH_VALUE: &[&str] = &["-C", "-Z", "-L", "-l", "-A", "-W", "-D", "-F", "-o", "-j"];

impl<'a> Invocation<'a> {
    /// Parses a cargo rustc invocation; `None` for probes, stdin, `@argfile`, or `-o`.
    pub fn parse(args: impl IntoIterator<Item = &'a str>) -> Option<Self> {
        let mut args = args.into_iter();
        let mut inv = Invocation {
            crate_name: "",
            crate_types: Vec::new(),
            emit: Vec::new(),
            out_dir: Path::new(""),
            extra_filename: "",
            externs: Vec::new(),
            search_dirs: Vec::new(),
            dep_dirs: Vec::new(),
            target: None,
            panic_abort: false,
            explicit_panic: None,
            abort_overridden: false,
            is_test: false,
            hashed: Vec::with_capacity(args.size_hint().0),
            rendering: Vec::new(),
            uncacheable: None,
            loads_manifest_reader: OnceLock::new(),
            loads_impure_macro: OnceLock::new(),
            impure_provenance: OnceLock::new(),
        };
        let (mut input, mut incremental, mut positional_only) = (None, false, false);
        while let Some(a) = args.next() {
            if a.starts_with('@') || a == "-" {
                return None;
            }
            if positional_only || !a.starts_with('-') {
                if input.replace(a).is_some() {
                    return None;
                }
                inv.hashed.push(("input", a));
                continue;
            }
            if a == "--" {
                positional_only = true;
                continue;
            }
            let (flag, value) = if a.starts_with("--") {
                match a.split_once('=') {
                    Some(pair) => pair,
                    None if LONG_WITH_VALUE.contains(&a) => (a, args.next()?),
                    None => (a, ""),
                }
            } else {
                let (f, rest) = a.split_at_checked(2)?;
                if !rest.is_empty() { (f, rest) } else if SHORT_WITH_VALUE.contains(&f) { (f, args.next()?) } else { (f, "") }
            };
            match flag {
                "--print" | "--explain" | "--version" | "-V" | "-h" | "--help" | "-o" => return None,
                "--crate-name" => inv.crate_name = value,
                "--crate-type" => inv.crate_types.extend(value.split(',')),
                "--emit" => {
                    if value.contains('=') {
                        return None;
                    }
                    inv.emit.extend(value.split(','));
                }
                "--target" => inv.target = Some(value),
                "--test" => inv.is_test = true,
                "--out-dir" => {
                    inv.out_dir = Path::new(value);
                    continue;
                }
                "--extern" => {
                    let (spec, path) = value.split_once('=').map_or((value, None), |(s, p)| (s, Some(p)));
                    inv.externs.push(Extern { spec, path });
                    continue;
                }
                "-L" => {
                    let (kind, path) = value.split_once('=').unwrap_or(("all", value));
                    if kind != "dependency" { inv.search_dirs.push((kind, path)); } else { inv.dep_dirs.push(path); }
                    continue;
                }
                "--diagnostic-width" | "--color" => {
                    inv.rendering.push((flag, value));
                    continue;
                }
                "-C" | "--codegen" => {
                    let (k, v) = value.split_once('=').unwrap_or((value, ""));
                    match k {
                        _ if same_flag_name(k, "extra-filename") => inv.extra_filename = v,
                        "panic" => {
                            let abort_before = inv.panic_abort || inv.abort_overridden;
                            inv.explicit_panic = Some(v);
                            inv.panic_abort = is_panic_abort(v);
                            inv.abort_overridden = abort_before && !inv.panic_abort;
                        }
                        "incremental" => {
                            incremental = true;
                            continue;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            inv.hashed.push((flag, value));
        }
        input?;
        if inv.crate_name.is_empty() || inv.out_dir.as_os_str().is_empty() || !inv.out_dir.is_absolute() {
            return None;
        }
        if incremental && !inv.is_check() {
            inv.uncacheable = Some("incremental");
        }
        if !inv.emit.contains(&"dep-info") {
            inv.uncacheable = Some("no dep-info");
        }
        Some(inv)
    }

    fn is_check(&self) -> bool {
        self.emit.contains(&"metadata") && self.emit.iter().all(|e| matches!(*e, "dep-info" | "metadata"))
    }

    pub fn is_link(&self) -> bool {
        let links = self.is_test || self.crate_types.is_empty() || self.crate_types.iter().any(|t| !matches!(*t, "lib" | "rlib"));
        links && self.emit.contains(&"link")
    }

    fn effective_target(&self) -> &str {
        self.target.unwrap_or(HOST_TARGET)
    }

    fn last_codegen_opt(&self, name: &str) -> Option<&'a str> {
        codegen_options(self.hashed.iter().copied())
            .filter(|(k, _)| k.as_ref() == name)
            .last()
            .and_then(|(_, v)| v)
    }

    fn panic_allows_forge(&self) -> bool {
        let target = self.effective_target();
        let wasm_eh = is_wasm32(target) && wasm_exception_handling(self.hashed.iter().copied());
        allows_forge_unwind(target, self.explicit_panic, wasm_eh)
    }

    fn wasm1_feature(&self) -> Option<&'static str> {
        is_wasm32(self.effective_target()).then(|| wasm1_feature(self.hashed.iter().copied())).flatten()
    }

    /// True when the effective `-C target-cpu` is `native` (never shared via S3).
    pub fn is_target_cpu_native(&self) -> bool {
        self.last_codegen_opt("target-cpu") == Some("native")
    }

    fn has_debuginfo(&self) -> bool {
        let options = codegen_options(self.hashed.iter().copied()).filter(|(key, _)| key == "debuginfo");
        self.hashed.iter().any(|(flag, _)| *flag == "-g") || options.last().is_some_and(|(_, level)| !matches!(level, Some("0" | "none")))
    }

    fn strips_debuginfo(&self) -> bool {
        matches!(self.last_codegen_opt("strip"), Some("debuginfo" | "symbols"))
    }

    fn target_panic(&self, ctx: &Ctx) -> bool {
        self.panic_abort || self.abort_overridden || ctx.unwind
    }

    fn target_code(&self, ctx: &Ctx) -> bool {
        !self.crate_types.contains(&"proc-macro") && (!ctx.cross || self.target.is_some()) && self.target_panic(ctx)
    }

    /// Under `--no-llvm-fallback`, explains why a Forge-covered unit would go to another backend.
    fn refused(&self, ctx: &Ctx) -> Option<String> {
        let covered = self.target_code(ctx) || (ctx.host_macros && self.host_code(ctx));
        if !(ctx.no_llvm_fallback && covered && self.target.is_none_or(supported_target) && self.emit.contains(&"link")) {
            return None;
        }
        let forge = ctx.backend.as_deref()?;
        if let (None, Some(arg)) = (self.explicit_codegen_backend(), self.wasm_pic_link_arg()) {
            return Some(format!(
                "would be compiled with LLVM, as its link arguments ask for a position-independent link (`{arg}`) and Forge compiles wasm32 code only for a static link"
            ));
        }
        match self.explicit_codegen_backend() {
            Some(backend) if backend != forge => {
                Some(format!("would be compiled with the codegen backend its flags select (-Zcodegen-backend={backend})"))
            }
            Some(_) => None,
            None if !self.panic_allows_forge() => Some(
                "would be compiled with LLVM, as it unwinds (-C panic=unwind) and Forge compiles wasm32 code that unwinds only with -Ctarget-feature=+exception-handling"
                    .into(),
            ),
            None => self.wasm1_feature().map(|feature| {
                format!(
                    "would be compiled with LLVM, as its flags turn `{feature}` off (-C target-cpu or -C target-feature) and Forge compiles wasm32 code only for WebAssembly 2.0"
                )
            }),
        }
    }

    fn has_explicit_linker(&self) -> bool {
        has_linker_or_flavor(self.hashed.iter().copied())
    }

    fn has_explicit_codegen_backend(&self) -> bool {
        self.explicit_codegen_backend().is_some()
    }

    fn explicit_codegen_backend(&self) -> Option<&'a str> {
        self.hashed.iter().rev().find_map(|&(flag, value)| {
            let (name, backend) = value.split_once('=').unwrap_or((value, ""));
            (flag == "-Z" && same_flag_name(name, "codegen-backend")).then_some(backend)
        })
    }

    fn input_is_relative(&self) -> bool {
        self.hashed.iter().any(|&(flag, value)| flag == "input" && Path::new(value).is_relative())
    }

    pub(crate) fn has_explicit_lto(&self) -> bool {
        codegen_options(self.hashed.iter().copied()).any(|(key, val)| {
            key == "lto" && !matches!(val, Some("false" | "off" | "no" | "n"))
        })
    }

    fn is_optimized(&self) -> bool {
        matches!(self.last_codegen_opt("opt-level"), Some("2" | "3" | "s" | "z"))
    }

    fn wasm_pic_link_arg(&self) -> Option<&str> {
        is_wasm32(self.effective_target()).then(|| wasm_pic_link_arg(self.hashed.iter().copied())).flatten()
    }

    fn link_cache_blocker(&self, lib: Option<&OsStr>) -> Option<&'static str> {
        // MSVC linker resolves explicit inputs and /DEFAULTLIB via LIB.
        (self.effective_target() == WINDOWS_MSVC && self.is_link() && lib.is_some())
            .then_some("MSVC LIB search paths are not tracked")
    }

    fn blocks_workspace_relocation(&self) -> bool {
        self.hashed.iter().any(|(flag, value)| {
            let key = value.split_once('=').map_or(*value, |(k, _)| k);
            match *flag {
                "--remap-path-prefix" | "--remap-path-scope" => true,
                "-C" | "--codegen" => same_flag_name(key, "instrument-coverage"),
                "-Z" => same_flag_name(key, "remap-cwd-prefix"),
                _ => false,
            }
        })
    }

    /// Strip Cargo's `-C incremental` on cold builds only for cross-checkout shareable units.
    fn strip_cold_incremental(&self, lib: Option<&OsStr>) -> bool {
        self.link_cache_blocker(lib).is_none() && !self.blocks_workspace_relocation() && !self.loads_manifest_reader()
    }

    fn kept_incremental_reason(&self, lib: Option<&OsStr>, is_response_file: bool, user_asks_incremental: bool) -> &'static str {
        if is_response_file {
            "cargo gives its arguments in a response file"
        } else if user_asks_incremental {
            "the rustflags name an incremental directory"
        } else if let Some(why) = self.link_cache_blocker(lib) {
            why
        } else if self.blocks_workspace_relocation() {
            "its flags map paths or instrument coverage"
        } else if self.loads_manifest_reader() {
            "loads a proc-macro that reads CARGO_MANIFEST_DIR"
        } else if self.loads_impure_macro().is_impure() {
            "loads impure proc-macro"
        } else {
            "its incremental directory is not the profile's own"
        }
    }

    /// True when libraries on this unit's side can defer native codegen to link time.
    pub fn deferred_side(&self) -> bool {
        self.deferred_side_with(std::env::var("FORGE_LTO").ok().as_deref(), std::env::var("FORGE_LAZY_LIBS").ok().as_deref())
    }

    fn deferred_side_with(&self, lto: Option<&str>, lazy_libs: Option<&str>) -> bool {
        (self.target.is_some() || self.panic_abort || self.per_unit_dirs()) && defers_native_code(lto, lazy_libs)
    }

    /// Cargo fine-grained layout: `<profile>/build/<package>/<hash>/out`.
    pub fn per_unit_dirs(&self) -> bool {
        self.out_dir.file_name().is_some_and(|n| n == "out")
            && self.out_dir.parent().and_then(Path::parent).and_then(Path::parent).and_then(Path::file_name).is_some_and(|n| n == "build")
    }

    pub fn links_deferred(&self) -> bool {
        let dirs = self.dep_dirs.iter().map(Path::new).chain(self.externs.iter().filter_map(|e| Path::new(e.path?).parent()));
        let mut seen = HashSet::new();
        for dir in dirs.filter(|d| seen.insert(*d)) {
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for e in rd.flatten() {
                if Path::new(&e.file_name()).extension().is_some_and(|x| x == "rlib") && forge::deferred_symbol(&e.path(), None).is_some() {
                    return true;
                }
            }
        }
        false
    }

    fn llvm_link_needs_whole_libraries(&self, marked: bool) -> bool {
        if !self.is_link() || !self.deferred_side() {
            return false;
        }
        if self.per_unit_dirs() { self.links_deferred() } else { marked }
    }

    pub fn deferred_library(&self, uses_forge: bool) -> bool {
        self.plain_library(uses_forge) && self.deferred_side() && !self.is_eager_crate()
    }

    fn is_eager_crate(&self) -> bool {
        let Ok(list) = std::env::var("__FORGE_EAGER_CRATES") else { return false };
        let pkg = std::env::var("CARGO_PKG_NAME").ok();
        list.split(',').filter(|s| !s.is_empty()).any(|entry| {
            entry == self.crate_name || pkg.as_deref() == Some(entry) || entry.replace('-', "_") == self.crate_name
        })
    }

    fn plain_library(&self, uses_forge: bool) -> bool {
        uses_forge && !self.is_test && !self.crate_types.is_empty() && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"))
    }

    /// True when Forge compiles this unit (target code, plus host code under `host_macros`).
    pub fn uses_forge(&self, ctx: &Ctx) -> bool {
        ctx.backend.is_some()
            && !self.has_explicit_codegen_backend()
            && self.panic_allows_forge()
            && self.wasm1_feature().is_none()
            && (self.target_code(ctx) || (ctx.host_macros && self.host_code(ctx)))
            && !(self.crate_name == "compiler_builtins" && self.target.is_some_and(|t| t.starts_with("wasm32")))
            && self.wasm_pic_link_arg().is_none()
            && !(self.crate_name == "proc_macro" && self.target.is_some_and(|t| {
                !t.starts_with("aarch64") && !t.starts_with("arm64")
                    && !matches!(t, "x86_64-unknown-linux-gnu" | "x86_64-unknown-linux-musl")
            }))
            && self.target.is_none_or(supported_target)
            && self.emit.contains(&"link")
    }

    pub(crate) fn config_scope(&self, ctx: &Ctx) -> ConfigScope {
        if self.is_check() {
            ConfigScope::Check
        } else if ctx.backend.is_some() && !self.target_code(ctx) && !(ctx.host_macros && self.host_code(ctx)) {
            ConfigScope::Host
        } else {
            ConfigScope::Target
        }
    }

    /// Proc-macros and host-side libraries eligible for `FORGE_HOST_MACROS`.
    pub fn host_code(&self, ctx: &Ctx) -> bool {
        let proc_macro = self.crate_types.contains(&"proc-macro");
        let library = !self.crate_types.is_empty() && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"));
        let host_side = ctx.cross || !self.target_panic(ctx);
        self.target.is_none() && !self.is_test && (proc_macro || (library && host_side))
    }

    /// Units run during the build (proc-macros, build scripts, host-only libs) excluded from PGO.
    fn pgo_host_code(&self, ctx: &Ctx, has_cargo_bin_name: bool, host: Option<&str>) -> bool {
        if self.is_test {
            return false;
        }
        if self.is_proc_macro() || self.is_build_script(has_cargo_bin_name) || self.host_code(ctx) {
            return true;
        }
        let library = !self.crate_types.is_empty() && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib" | "dylib"));
        library
            && self.target.is_none()
            && match host {
                Some(PGO_HOST_NO_TARGET) => true,
                Some(PGO_HOST_NO_OPT) => codegen_options(self.hashed.iter().copied())
                    .filter(|(key, _)| key == "opt-level")
                    .last()
                    .is_none_or(|(_, level)| level == Some("0")),
                _ => false,
            }
    }

    fn host_recordable(&self) -> bool {
        let proc_macro = self.crate_types.contains(&"proc-macro");
        let library = !self.crate_types.is_empty() && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"));
        self.target.is_none()
            && !self.is_test
            && self.emit.contains(&"link")
            && (proc_macro || (library && !self.panic_abort && !self.abort_overridden))
    }

    fn bare_extern_name(spec: &str) -> Option<String> {
        let name = spec.rsplit(':').next().unwrap_or(spec).replace('-', "_");
        (!matches!(name.as_str(), "proc_macro" | "std" | "core" | "alloc" | "test")).then_some(name)
    }

    fn matching_dep_dylibs(&self, crate_name: &str) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for dir in &self.dep_dirs {
            if let Ok(rd) = fs::read_dir(dir) {
                out.extend(rd.flatten().map(|e| e.path()).filter(|p| is_dylib_path(p) && dylib_matches_crate(p, crate_name)));
            }
        }
        out
    }

    fn fallback_dylibs(&self, include_dep_dirs: bool) -> Vec<PathBuf> {
        let mut dirs: Vec<&str> = self
            .search_dirs
            .iter()
            .filter(|(kind, _)| matches!(*kind, "all" | "crate"))
            .map(|(_, dir)| *dir)
            .collect();
        if include_dep_dirs {
            dirs.extend(self.dep_dirs.iter().copied());
        }
        if dirs.is_empty() {
            return Vec::new();
        }
        let own_stem = self.output_stem();
        let mut files: Vec<PathBuf> = dirs
            .into_iter()
            .filter_map(|dir| fs::read_dir(dir).ok())
            .flat_map(|rd| rd.flatten().map(|e| e.path()))
            .filter(|p| is_dylib_path(p) && !is_own_output_dylib(p, &own_stem))
            .collect();
        files.sort_unstable();
        files.dedup();
        files
    }

    /// True if this unit can load a proc-macro reading `CARGO_MANIFEST_*` (direct or transitive).
    fn loads_manifest_reader(&self) -> bool {
        *self.loads_manifest_reader.get_or_init(|| self.compute_loads_manifest_reader())
    }

    fn compute_loads_manifest_reader(&self) -> bool {
        let mut need_dep_dir_scan = false;
        let check_dylib = |p: &Path, need_scan: &mut bool| match cached_manifest_reader(p) {
            Some(true) => true,
            Some(false) => false,
            None => {
                if dylib_reads_manifest(p) {
                    return true;
                }
                *need_scan = true;
                false
            }
        };
        for e in &self.externs {
            let Some(path) = e.path.map(Path::new) else {
                let Some(crate_name) = Self::bare_extern_name(e.spec) else { continue };
                let matched = self.matching_dep_dylibs(&crate_name);
                if matched.is_empty() {
                    need_dep_dir_scan = true;
                } else if matched.iter().any(|p| check_dylib(p, &mut need_dep_dir_scan)) {
                    return true;
                }
                continue;
            };
            if is_dylib_path(path) {
                if check_dylib(path, &mut need_dep_dir_scan) {
                    return true;
                }
            } else {
                match cached_manifest_reader(path) {
                    Some(true) => return true,
                    Some(false) => {}
                    None => need_dep_dir_scan = true,
                }
            }
        }
        self.fallback_dylibs(need_dep_dir_scan).iter().any(|p| dylib_reads_manifest(p))
    }

    /// True if this unit can load an impure proc-macro (network/fs writes), directly or transitively.
    fn loads_impure_macro(&self) -> ImpureDep {
        *self.loads_impure_macro.get_or_init(|| self.compute_loads_impure_macro())
    }

    fn compute_loads_impure_macro(&self) -> ImpureDep {
        let mut need_dep_dir_scan = false;
        let check_dylib = |p: &Path, need_scan: &mut bool| match cached_impure_macro(p) {
            Some(true) => true,
            Some(false) => false,
            None => match scan_dylib_cached(p) {
                DylibScan::Impure => true,
                // Pure proc-macros cannot re-export another proc-macro.
                DylibScan::Pure => false,
                DylibScan::Other => {
                    *need_scan = true;
                    false
                }
            },
        };
        for e in &self.externs {
            let Some(path) = e.path.map(Path::new) else {
                let Some(crate_name) = Self::bare_extern_name(e.spec) else { continue };
                let matched = self.matching_dep_dylibs(&crate_name);
                if matched.is_empty() {
                    need_dep_dir_scan = true;
                } else if matched.iter().any(|p| check_dylib(p, &mut need_dep_dir_scan)) {
                    return ImpureDep::VerifiedImpure;
                }
                continue;
            };
            if is_dylib_path(path) {
                if check_dylib(path, &mut need_dep_dir_scan) {
                    return ImpureDep::VerifiedImpure;
                }
            } else {
                match cached_impure_macro(path) {
                    Some(true) => return ImpureDep::VerifiedImpure,
                    Some(false) => {}
                    None => need_dep_dir_scan = true,
                }
            }
        }
        if self.fallback_dylibs(need_dep_dir_scan).iter().any(|p| dylib_is_impure_cached(p)) {
            ImpureDep::FallbackImpure
        } else {
            ImpureDep::Clean
        }
    }

    fn impure_provenance(&self) -> Option<&Provenance> {
        self.impure_provenance.get_or_init(|| self.compute_impure_provenance()).as_ref()
    }

    fn compute_impure_provenance(&self) -> Option<Provenance> {
        for e in &self.externs {
            let Some(path) = e.path.map(Path::new) else { continue };
            let name = extern_crate_name(e);
            if cached_impure_macro(path) != Some(true) && !(is_dylib_path(path) && dylib_is_impure_cached(path)) {
                continue;
            }
            if let Some(p) = read_impure_why(path) {
                return Some(if p.chain.first() == Some(&name) { p } else { p.via(&name) });
            }
            if is_dylib_path(path)
                && let Some(p) = fs::read(path).ok().and_then(|bytes| own_provenance(&name, &bytes))
            {
                return Some(p);
            }
            return Some(Provenance { provider: name.clone(), digest: String::new(), symbols: Vec::new(), chain: vec![name] });
        }
        let path = self.fallback_dylibs(true).into_iter().find(|p| dylib_is_impure_cached(p))?;
        let bytes = fs::read(&path).ok()?;
        own_provenance(&dylib_crate_name(&path), &bytes)
    }

    fn can_be_extern(&self) -> bool {
        !self.is_test && self.crate_types.iter().any(|t| matches!(*t, "lib" | "rlib" | "proc-macro" | "dylib"))
    }

    /// True for final executables/tests/cdylibs/staticlibs (evicted first by store GC).
    fn links_final_artifact(&self) -> bool {
        self.is_link() && !self.can_be_extern() && !self.crate_name.starts_with("build_script_")
    }

    fn output_stem(&self) -> String {
        format!("{}{}", self.crate_name, self.extra_filename)
    }

    pub(crate) fn is_build_script(&self, has_cargo_bin_name: bool) -> bool {
        !self.is_test
            && !has_cargo_bin_name
            && self.crate_types.as_slice() == ["bin"]
            && self.crate_name.starts_with("build_script_")
    }

    fn is_proc_macro(&self) -> bool {
        !self.is_test && self.crate_types.as_slice() == ["proc-macro"]
    }

    fn is_exec_hardlink_eligible_output_with_bin_name(&self, o: &Output, has_cargo_bin_name: bool) -> bool {
        if !o.exec || o.rel.contains('/') || o.rel.contains('\\') {
            return false;
        }
        if self.is_build_script(has_cargo_bin_name) {
            o.rel == self.output_stem() && Path::new(&o.rel).extension().is_none()
        } else if self.is_proc_macro() {
            is_ext(Path::new(&o.rel), "so") || is_ext(Path::new(&o.rel), "dylib")
        } else {
            false
        }
    }

    fn is_exec_hardlink_eligible_output(&self, o: &Output) -> bool {
        self.is_exec_hardlink_eligible_output_with_bin_name(o, std::env::var_os("CARGO_BIN_NAME").is_some())
    }

    fn job_profile(&self) -> crate::scheduler::JobProfile {
        let tag = if self.is_check() {
            "check".to_string()
        } else {
            let opt = self.last_codegen_opt("opt-level").unwrap_or("0");
            if self.is_link() { format!("opt{opt}-link") } else { format!("opt{opt}") }
        };
        crate::scheduler::JobProfile::new(self.crate_name, &tag)
    }
}

const WORKSPACE_KEY: &str = "/forge-workspace";
const WORKSPACE_REMAP_REL: &str = ".";

/// Root of a workspace whose crates can be shared across checkouts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Workspace {
    pub real: String,
    pub spelled: String,
    pub manifest_dir: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkspaceLeak {
    Hard,
    Checkout,
}

/// Strips Windows `\\?\` prefix when the stripped path canonicalizes identically (keeps `\\?\UNC\`).
fn strip_verbatim(path: &Path) -> &Path {
    #[cfg(windows)]
    if let Some(s) = path.to_str()
        && let Some(rest) = s.strip_prefix(r"\\?\")
        && !rest.starts_with(r"UNC\")
    {
        let stripped = Path::new(rest);
        if stripped.canonicalize().is_ok_and(|c| c == path) {
            return stripped;
        }
    }
    path
}

#[cfg(windows)]
fn win_utf16le(s: &str) -> Vec<u8> {
    s.encode_utf16().flat_map(u16::to_le_bytes).collect()
}

/// All byte encodings of a workspace root checked during leak scanning.
fn root_leak_needles(root: &str) -> Vec<Vec<u8>> {
    #[cfg(not(windows))]
    {
        vec![root.as_bytes().to_vec()]
    }
    #[cfg(windows)]
    {
        let mut needles = vec![root.as_bytes().to_vec()];
        if root.contains('\\') {
            let slash = root.replace('\\', "/");
            needles.push(root.replace('\\', r"\\").into_bytes());
            needles.push(win_utf16le(root));
            needles.push(win_utf16le(&slash));
            needles.push(slash.into_bytes());
        }
        needles
    }
}

struct WorkspaceLeakScanner {
    hard: Vec<Vec<u8>>,
    checkout: Vec<Vec<u8>>,
}

impl WorkspaceLeakScanner {
    fn classify(&self, data: &[u8]) -> Option<WorkspaceLeak> {
        if self.hard.iter().any(|n| contains(data, n)) {
            Some(WorkspaceLeak::Hard)
        } else if self.checkout.iter().any(|n| contains(data, n)) {
            Some(WorkspaceLeak::Checkout)
        } else {
            None
        }
    }
}

/// Detects non-portable target/session/workspace paths in incremental session files.
/// On Windows folds ASCII case + separators and also checks escaped and UTF-16LE spellings.
struct SessionLeakScanner {
    roots: Vec<(String, Vec<Vec<u8>>)>,
    windows: bool,
}

impl SessionLeakScanner {
    fn new(roots: impl IntoIterator<Item = String>, windows: bool) -> SessionLeakScanner {
        let mut found: Vec<(String, Vec<Vec<u8>>)> = Vec::new();
        let mut roots: Vec<(String, String)> = roots
            .into_iter()
            .map(|root| {
                let key = if windows { fold_windows_path(&root) } else { root.clone() };
                (root, key)
            })
            .filter(|(_, key)| !key.is_empty())
            .collect();
        roots.sort_by_key(|(_, key)| key.len());
        for (root, key) in roots {
            if found.iter().any(|(_, needles)| contains(key.as_bytes(), &needles[0])) {
                continue;
            }
            let mut needles = vec![key.clone().into_bytes()];
            if windows {
                let escaped = key.replace('\\', r"\\");
                let wide = |s: &str| s.encode_utf16().flat_map(u16::to_le_bytes).map(fold_windows_byte).collect();
                needles.extend([wide(&key), wide(&escaped), escaped.into_bytes()]);
            }
            found.push((root, needles));
        }
        SessionLeakScanner { roots: found, windows }
    }

    fn for_unit(paths: &Paths, session_dir: &Path) -> Option<SessionLeakScanner> {
        let mut roots = Vec::new();
        for dir in [Path::new(&paths.target_dir), Path::new(&paths.out_dir), session_dir] {
            roots.push(dir.to_str()?.to_owned());
            roots.push(dir.canonicalize().ok()?.into_os_string().into_string().ok()?);
        }
        if let Some(ws) = &paths.workspace {
            roots.extend([ws.spelled.clone(), ws.real.clone()]);
        }
        Some(SessionLeakScanner::new(roots, cfg!(windows)))
    }

    fn max_len(&self) -> usize {
        self.roots.iter().flat_map(|(_, needles)| needles).map(Vec::len).max().unwrap_or(0)
    }

    fn find(&self, data: &[u8]) -> Option<&str> {
        let folded: Cow<[u8]> = if self.windows { data.iter().map(|b| fold_windows_byte(*b)).collect() } else { data.into() };
        self.roots.iter().find(|(_, needles)| needles.iter().any(|n| contains(&folded, n))).map(|(root, _)| root.as_str())
    }
}

fn fold_windows_byte(b: u8) -> u8 {
    if b == b'/' { b'\\' } else { b.to_ascii_lowercase() }
}

fn fold_windows_path(path: &str) -> String {
    let folded: String = path.chars().map(|c| if c == '/' { '\\' } else { c.to_ascii_lowercase() }).collect();
    let plain = match folded.strip_prefix(r"\\?\") {
        Some(rest) => rest.strip_prefix(r"unc\").unwrap_or(rest),
        None => folded.trim_start_matches('\\'),
    };
    plain.trim_end_matches('\\').to_owned()
}

const WORKSPACE_MARKERS: [&str; 3] = ["$FORGE{WORKSPACE}", "$FORGE{WORKSPACE_JSON}", "$FORGE{WORKSPACE_SLASH}"];
const WORKSPACE_REAL_MARKERS: [&str; 3] =
    ["$FORGE{WORKSPACE_REAL}", "$FORGE{WORKSPACE_REAL_JSON}", "$FORGE{WORKSPACE_REAL_SLASH}"];

impl Workspace {
    fn of(ctx: &Ctx, inv: &Invocation, cwd: &Path, manifest_dir: Option<&str>) -> Option<Workspace> {
        if inv.uncacheable.is_some() {
            return None;
        }
        Self::of_relocatable(ctx, inv, cwd, manifest_dir)
    }

    /// Like [`Workspace::of`], also permitting warm incremental edits so `-Zremap-cwd-prefix` matches cold builds.
    fn of_relocatable(ctx: &Ctx, inv: &Invocation, cwd: &Path, manifest_dir: Option<&str>) -> Option<Workspace> {
        if ctx.no_relocate {
            return None;
        }
        let root = ctx.workspace_root.as_deref()?;
        if !matches!(inv.uncacheable, None | Some("incremental")) || root.parent().is_none() || inv.blocks_workspace_relocation() {
            return None;
        }
        let manifest = Path::new(manifest_dir?);
        if !manifest.is_absolute() || !manifest.canonicalize().ok()?.starts_with(root) || !cwd.canonicalize().ok()?.starts_with(root) {
            return None;
        }
        let real_path = strip_verbatim(root);
        let spelled = manifest
            .ancestors()
            .find(|a| *a == real_path || *a == root)
            .or_else(|| manifest.ancestors().find(|a| a.canonicalize().is_ok_and(|c| c == root)))?;
        let workspace = Workspace {
            real: real_path.to_str()?.to_owned(),
            spelled: spelled.to_str()?.to_owned(),
            manifest_dir: manifest_dir?.to_owned(),
        };
        (template_safe_path(&workspace.real) && template_safe_path(&workspace.spelled)).then_some(workspace)
    }

    /// Root spellings, longest first so narrower prefixes match before broader ones.
    fn spellings(&self) -> impl Iterator<Item = (&str, [&'static str; 3])> {
        let spelled = (self.spelled != self.real).then_some((self.spelled.as_str(), WORKSPACE_MARKERS));
        let real = (self.real.as_str(), if spelled.is_some() { WORKSPACE_REAL_MARKERS } else { WORKSPACE_MARKERS });
        let (first, second) = match spelled {
            Some(s) if s.0.len() > real.0.len() => (s, Some(real)),
            _ => (real, spelled),
        };
        std::iter::once(first).chain(second)
    }

    fn relative<'a>(&self, path: &'a str) -> Option<&'a str> {
        self.spellings().find_map(|(root, _)| {
            #[cfg(not(windows))]
            let rest = path.strip_prefix(root)?;
            #[cfg(windows)]
            let rest = path.strip_prefix(root).or_else(|| {
                (root.contains('\\') && path.len() >= root.len()).then(|| root.replace('\\', "/")).and_then(|s| path.strip_prefix(&s))
            })?;
            (rest.is_empty() || rest.starts_with(std::path::is_separator)).then_some(rest)
        })
    }

    fn contains_root(data: &[u8], root: &str) -> bool {
        root_leak_needles(root).iter().any(|n| contains(data, n))
    }

    fn leaks_into(&self, data: &[u8]) -> bool {
        self.spellings().any(|(root, _)| Self::contains_root(data, root))
    }

    fn leak_scanner(&self) -> WorkspaceLeakScanner {
        if self.spelled != self.real {
            WorkspaceLeakScanner { hard: root_leak_needles(&self.real), checkout: root_leak_needles(&self.spelled) }
        } else {
            WorkspaceLeakScanner { hard: Vec::new(), checkout: root_leak_needles(&self.real) }
        }
    }

    fn cwd_is_root(&self, cwd: &Path) -> bool {
        cwd.canonicalize().ok().is_some_and(|c| strip_verbatim(&c) == Path::new(&self.real))
    }

    fn remap_target(&self, cwd: &Path) -> &'static str {
        if self.cwd_is_root(cwd) { WORKSPACE_REMAP_REL } else { WORKSPACE_KEY }
    }

    fn remap_args(&self, cwd: &Path) -> impl Iterator<Item = String> {
        let target = self.remap_target(cwd);
        self.spellings().map(move |(root, _)| format!("--remap-path-prefix={root}={target}"))
    }

    /// Returns `(-Zremap-cwd-prefix=..., uses_rel_remap)` for `cwd` under the workspace root.
    fn remap_cwd_arg(&self, cwd: &Path) -> Option<(String, bool)> {
        let cwd_canon = cwd.canonicalize().ok()?;
        let rel = strip_verbatim(&cwd_canon).strip_prefix(&self.real).ok()?;
        if rel.as_os_str().is_empty() {
            Some((format!("-Zremap-cwd-prefix={WORKSPACE_REMAP_REL}"), true))
        } else {
            let rel_str = rel.to_str()?;
            #[cfg(windows)]
            let rel_str = rel_str.replace('\\', "/");
            Some((format!("-Zremap-cwd-prefix={WORKSPACE_KEY}/{rel_str}"), false))
        }
    }
}

/// Checkout-specific paths and their store placeholders.
#[derive(Clone)]
pub struct Paths {
    pub target_dir: String,
    pub out_dir: String,
    pub build_out: Option<(String, String)>,
    pub workspace: Option<Workspace>,
    pub unmap_workspace: Option<String>,
}

impl Paths {
    fn remapped(&self) -> impl Iterator<Item = (&str, &str)> {
        let out = self.build_out.as_ref().map(|(real, remapped)| (remapped.as_str(), real.as_str()));
        let ws = self.unmap_workspace.as_deref().map(|spelled| (WORKSPACE_KEY, spelled));
        out.into_iter().chain(ws)
    }

    fn unmap<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let json = text.trim_start().starts_with('{');
        self.remapped().fold(Cow::Borrowed(text), |text, (from, to)| {
            let to = if json && to.contains('\\') { Cow::Owned(to.replace('\\', r"\\")) } else { Cow::Borrowed(to) };
            replace_path_in(text, from, &to, Text::Message)
        })
    }

    fn unmap_depinfo(&self, text: &str) -> String {
        let dirs: Vec<_> = self.remapped().map(|(from, to)| (from, to.replace(' ', r"\ "))).collect();
        text.split_inclusive('\n').map(|line| {
            let dirs = if line.starts_with('#') { &[][..] } else { &dirs };
            dirs.iter().fold(Cow::Borrowed(line), |line, (from, to)| replace_path_in(line, from, to, Text::Inputs))
        }).collect()
    }

    fn norm_workspace<'a>(&self, path: &'a str) -> Cow<'a, str> {
        match (self.norm(path), &self.workspace) {
            (Cow::Borrowed(path), Some(ws)) => match ws.relative(path) {
                Some(rest) => Cow::Owned(format!("{WORKSPACE_KEY}{rest}")),
                None => Cow::Borrowed(path),
            },
            (other, _) => other,
        }
    }

    fn norm<'a>(&self, s: &'a str) -> Cow<'a, str> {
        replace_if_present(s, &self.target_dir, "$TARGET")
    }

    fn norm_input<'a>(&self, path: &'a str) -> Cow<'a, str> {
        if let Some((real, remapped)) = &self.build_out {
            for prefix in [real, remapped] {
                if let Some(rest) = path.strip_prefix(prefix.as_str()) {
                    return Cow::Owned(format!("$OUT_DIR{rest}"));
                }
            }
        }
        match (self.norm(path), &self.workspace) {
            (Cow::Borrowed(path), Some(ws)) => match ws.relative(path) {
                Some(rest) => Cow::Owned(format!("$WORKSPACE{rest}")),
                None => Cow::Borrowed(path),
            },
            (other, _) => other,
        }
    }

    fn resolve_input<'a>(&self, stored: &'a str) -> Option<Cow<'a, Path>> {
        if let Some(rest) = stored.strip_prefix("$OUT_DIR") {
            return Some(Cow::Owned(PathBuf::from(format!("{}{rest}", self.build_out.as_ref()?.0))));
        }
        if let Some(rest) = stored.strip_prefix("$WORKSPACE") {
            return Some(Cow::Owned(PathBuf::from(format!("{}{rest}", self.workspace.as_ref()?.spelled))));
        }
        Some(match replace_if_present(stored, "$TARGET", &self.target_dir) {
            Cow::Borrowed(path) => Cow::Borrowed(Path::new(path)),
            Cow::Owned(path) => Cow::Owned(PathBuf::from(path)),
        })
    }

    fn to_template<'a>(&self, text: &'a str) -> Option<Cow<'a, str>> {
        (!text.contains("$FORGE{")).then(|| self.template_paths(text, false, Text::Message))
    }

    fn expand_template<'a>(&self, text: &'a str) -> Option<Cow<'a, str>> {
        Some(self.template_paths(text, true, Text::Message)).filter(|text| !text.contains("$FORGE{"))
    }

    /// Relocates dep-info preserving rustc's raw output paths vs space-escaped input paths.
    fn depinfo_paths<'a>(&self, text: &'a str, expand: bool) -> Option<Cow<'a, str>> {
        if !expand && text.contains("$FORGE{") {
            return None;
        }
        let whole = |text: &str| !expand || !text.contains("$FORGE{");
        if !self.out_dir.contains(' ') && !self.build_out.as_ref().is_some_and(|b| b.0.contains(' ')) && self.workspace.is_none() {
            return Some(self.template_paths(text, expand, Text::Message)).filter(|text| whole(text));
        }
        let mut result = String::with_capacity(text.len());
        for line in text.split_inclusive('\n') {
            if line.starts_with('#') {
                result.push_str(&self.template_paths(line, expand, Text::Message));
            } else if let Some((output, inputs)) = line.split_once(": ") {
                if inputs.contains(": ") {
                    return None;
                }
                result.push_str(&self.template_paths(output, expand, Text::Output));
                result.push_str(": ");
                result.push_str(&self.template_paths(inputs, expand, Text::Inputs));
            } else if line.trim_end_matches(['\r', '\n']).ends_with(':') {
                result.push_str(&self.template_paths(line, expand, Text::Inputs));
            } else {
                result.push_str(line);
            }
        }
        Some(Cow::Owned(result)).filter(|text| whole(text))
    }

    fn template_paths<'a>(&self, text: &'a str, expand: bool, kind: Text) -> Cow<'a, str> {
        let make_input = kind == Text::Inputs;
        let mut result = Cow::Borrowed(text);
        let mut apply = |real: &str, [raw, json, slash]: [&str; 3], bounded: bool| {
            let mut replace = |spelling: &str, marker: &str| {
                let spelling = if make_input { replace_if_present(spelling, " ", r"\ ") } else { Cow::Borrowed(spelling) };
                let replaced = if bounded && !expand {
                    replace_path(&result, spelling.as_ref(), marker, kind)
                } else if expand {
                    replace_if_present(&result, marker, spelling.as_ref())
                } else {
                    replace_if_present(&result, spelling.as_ref(), marker)
                };
                if let Cow::Owned(replaced) = replaced {
                    result = Cow::Owned(replaced);
                }
            };
            if cfg!(windows) && real.contains('\\') {
                if !bounded || expand || kind == Text::Message {
                    replace(&real.replace('\\', r"\\"), json);
                }
                replace(&real.replace('\\', "/"), slash);
            }
            replace(real, raw);
        };
        apply(&self.out_dir, ["$FORGE{OUT}", "$FORGE{OUT_JSON}", "$FORGE{OUT_SLASH}"], false);
        if let Some((real, _)) = &self.build_out {
            apply(real, ["$FORGE{BUILD_OUT}", "$FORGE{BUILD_OUT_JSON}", "$FORGE{BUILD_OUT_SLASH}"], false);
        }
        apply(&self.target_dir, ["$FORGE{TARGET}", "$FORGE{TARGET_JSON}", "$FORGE{TARGET_SLASH}"], false);
        if let Some(ws) = &self.workspace {
            if expand {
                for (root, markers) in [(&ws.spelled, WORKSPACE_MARKERS), (&ws.real, WORKSPACE_REAL_MARKERS)] {
                    apply(root, markers, true);
                }
            } else {
                for (root, markers) in ws.spellings() {
                    apply(root, markers, true);
                }
            }
        }
        result
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Text {
    Message,
    Output,
    Inputs,
}

impl Text {
    fn starts_after(self, before: &str) -> bool {
        let Some(last) = before.chars().next_back() else { return true };
        match self {
            Text::Output => false,
            Text::Inputs => last.is_whitespace() && !before.ends_with(r"\ "),
            Text::Message => {
                let backslashes = |s: &str| s.len() - s.trim_end_matches('\\').len();
                let escape = || {
                    let (line, color) = (before.trim_end_matches(['n', 'r', 't']), before.strip_suffix('m'));
                    (before.len() - line.len() == 1 && backslashes(line) % 2 == 1)
                        || color.is_some_and(|c| c.trim_end_matches(|c: char| c.is_ascii_digit() || c == ';').ends_with(r"\u001b["))
                };
                last.is_whitespace() || "\"'`([{<=:,;|>".contains(last) || escape()
            }
        }
    }

    fn ends_before(self, after: &str) -> bool {
        let Some(first) = after.chars().next() else { return true };
        if std::path::is_separator(first) && !(first == '\\' && self == Text::Inputs && after.starts_with(r"\ ")) {
            return true;
        }
        match self {
            Text::Output => false,
            Text::Inputs => first.is_whitespace() || (first == ':' && after[1..].chars().next().is_none_or(char::is_whitespace)),
            Text::Message => {
                matches!(first, '\n' | '\r' | '"' | '\'' | '`') || ["\\\"", r"\n", r"\r", r"\t", r"\u001b"].iter().any(|e| after.starts_with(e))
            }
        }
    }
}

fn replace_path<'a>(text: &'a str, from: &str, to: &str, kind: Text) -> Cow<'a, str> {
    let (mut out, mut done) = (String::new(), 0);
    for (at, _) in text.match_indices(from) {
        let end = at + from.len();
        if kind.starts_after(&text[..at]) && kind.ends_before(&text[end..]) {
            out.push_str(&text[done..at]);
            out.push_str(to);
            done = end;
        }
    }
    if done == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[done..]);
    Cow::Owned(out)
}

fn replace_path_in<'a>(text: Cow<'a, str>, from: &str, to: &str, kind: Text) -> Cow<'a, str> {
    match replace_path(&text, from, to, kind) {
        Cow::Owned(replaced) => Cow::Owned(replaced),
        Cow::Borrowed(_) => text,
    }
}

fn replace_if_present<'a>(text: &'a str, from: &str, to: &str) -> Cow<'a, str> {
    if text.contains(from) { Cow::Owned(text.replace(from, to)) } else { Cow::Borrowed(text) }
}

pub(crate) fn find_target_dir(out_dir: &Path) -> Option<PathBuf> {
    if let Some(tagged) = out_dir.ancestors().skip(1).take(8).find(|d| d.join("CACHEDIR.TAG").is_file()) {
        return Some(tagged.to_owned());
    }
    let cwd = std::env::current_dir().ok()?;
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?);
    untagged_target(out_dir, &cwd, &manifest)
}

fn untagged_target(out: &Path, cwd: &Path, manifest: &Path) -> Option<PathBuf> {
    if !out.is_absolute() {
        return None;
    }
    let profile = out.ancestors().take(6).find_map(|dir| {
        let name = dir.file_name()?;
        if name != "build" && name != "deps" {
            return None;
        }
        let profile = dir.parent()?;
        (profile.join(".cargo-build-lock").is_file()
            || (profile.join(".cargo-lock").is_file() && profile.join(".fingerprint").is_dir()))
            .then_some(profile)
    })?;
    let root = profile.parent()?;
    let canonical = root.canonicalize().ok()?;
    if canonical.parent().is_none()
        || cwd.canonicalize().ok()?.starts_with(&canonical)
        || manifest.canonicalize().ok()?.starts_with(&canonical)
    {
        return None;
    }
    Some(root.to_owned())
}

fn template_safe_path(s: &str) -> bool {
    !s.is_empty() && !s.contains(": ") && !s.chars().any(|c| (c.is_whitespace() && c != ' ') || c.is_control() || matches!(c, '"' | '$' | '#') || (c == '\\' && !cfg!(windows)))
}

pub(super) const APPLE_TOOL_ENV: &[&str] = &[
    "SDKROOT", "DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET", "IPHONEOS_DEPLOYMENT_TARGET",
    "TVOS_DEPLOYMENT_TARGET", "WATCHOS_DEPLOYMENT_TARGET", "XROS_DEPLOYMENT_TARGET",
];

/// Front-end and subcommand settings never hashed into unit keys and stripped before plugin LTO cache.
pub(crate) const FRONT_END_ONLY_ENV: &[&str] = &[
    "FORGE_RELOCATE_WORKSPACE", "FORGE_HOST_MACROS", "FORGE_NO_LLD", "FORGE_LINKER", HOST_LINKER_ENV, "FORGE_DEV_DYLIB", "FORGE_NO_LLVM_FALLBACK", "FORGE_EXPLAIN_MISSES", "FORGE_OFFLINE",
    "FORGE_TURBO",
    "FORGE_WATCH_POLL", "FORGE_DOCKER", "FORGE_REPO", "FORGE_INDEX_URL", "FORGE_ADVISORY_DB_URL", "FORGE_CARGO_INSTALL",
    "FORGE_STORE_INCR_MAX_SIZE", "__FORGE_FRESH_PROFILE",
];

pub(crate) const PGO_GEN_ENV: &str = "FORGE_PGO_GEN";
pub(crate) const PGO_USE_ENV: &str = "FORGE_PGO_USE";
pub(crate) const PGO_GEN_OUT_ENV: &str = "FORGE_PGO_GEN_OUT";
pub(crate) const PGO_NOWHERE: &str = if cfg!(windows) { "NUL" } else { "/dev/null" };
pub(crate) const PGO_USE_ID_ENV: &str = "__FORGE_PGO_USE_ID";
pub(crate) const PGO_HOST_ENV: &str = "__FORGE_PGO_HOST";
pub(crate) const PGO_HOST_NO_TARGET: &str = "no-target";
pub(crate) const PGO_HOST_NO_OPT: &str = "no-opt";
const PGO_ENV: &[&str] = &[PGO_GEN_ENV, "FORGE_PGO_ATOMIC", PGO_USE_ENV, PGO_USE_ID_ENV];

pub(super) fn tracks_env(name: &str) -> bool {
    const EXACT: &[&str] = &[
        "CARGO_CRATE_NAME", "CARGO_BIN_NAME", "CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH", "CARGO_MANIFEST_LINKS",
        "CARGO_PRIMARY_PACKAGE", "OUT_DIR", "RUSTC_BOOTSTRAP", "SOURCE_DATE_EPOCH", "ZERO_AR_DATE",
    ];
    const PREFIX: &[&str] = &["CARGO_PKG_", "CARGO_CFG_", "CARGO_FEATURE_", "CARGO_BIN_EXE_", "FORGE_"];
    const NOT: &[&str] = &[
        "FORGE_STORE", "FORGE_STORE_LINK_MODE", "FORGE_STORE_INCREMENTAL", "FORGE_STORE_INCR_MAX_SIZE", "FORGE_HOME",
        "FORGE_BACKEND", "FORGE_CARGO", "FORGE_RUSTC", "FORGE_THREADS", "FORGE_VERBOSE", "FORGE_NO_PROBE_CACHE",
        "FORGE_NATIVE_CACHE", "FORGE_HOST_MACROS", "FORGE_POWER", "FORGE_JOBS", "FORGE_SCHEDULER", "FORGE_SCHEDULER_MEM",
        "FORGE_MAX_MEMORY", "FORGE_SINGLE_FLIGHT", "FORGE_CODEGEN_THREADS", "FORGE_RELOCATE_WORKSPACE", "FORGE_NO_LLD",
        "FORGE_LINKER", "FORGE_DEV_DYLIB", "FORGE_NO_LLVM_FALLBACK", "FORGE_STORE_VERIFY", "FORGE_ALLOW_UNTRUSTED_BACKEND",
        "FORGE_CGU_CACHE", PGO_GEN_OUT_ENV, crate::timings::ENV, forge::ir::time::ENV,
    ];
    if crate::s3::is_s3_env(name) {
        return false;
    }
    (EXACT.contains(&name) || APPLE_TOOL_ENV.contains(&name) || PREFIX.iter().any(|p| name.starts_with(p)))
        && !NOT.contains(&name)
        && !FRONT_END_ONLY_ENV.contains(&name)
}

/// Env vars hashed into K1 (`FORGE_LAZY_LIBS` is represented via `forge:deferred-native-code` instead).
pub(super) fn keys_env(name: &str) -> bool {
    (tracks_env(name) && name != "FORGE_LAZY_LIBS") || name == PGO_USE_ID_ENV
}

fn key_env(vars: impl Iterator<Item = (OsString, OsString)>) -> BTreeMap<String, String> {
    vars.filter_map(|(k, v)| {
        let k = k.into_string().ok().filter(|k| keys_env(k))?;
        Some((k, v.into_string().ok()?))
    }).collect()
}

fn file_sha(path: &Path) -> Option<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(fs::File::open(path).ok()?).ok()?;
    Some(hasher.finalize().to_hex().to_string())
}

/// One entry below a hashed directory: a link's spelling, or a file.
enum TreeEntry {
    File(PathBuf, Option<store::FileIdentity>),
    Link(String),
}

/// Every file and link below `dir`, in the order they are hashed. `None` for
/// a tree that cannot be identified (a cycle, a socket, an unreadable entry).
fn tree_entries(dir: &Path, need_identity: bool) -> Option<Vec<(String, TreeEntry)>> {
    fn walk(
        dir: PathBuf,
        rel: &str,
        need_identity: bool,
        parents: &mut Vec<PathBuf>,
        out: &mut Vec<(String, TreeEntry)>,
    ) -> Option<()> {
        if parents.contains(&dir) {
            return None;
        }
        let entries = fs::read_dir(&dir).ok()?;
        parents.push(dir);
        for entry in entries {
            let e = entry.ok()?;
            let name = format!("{rel}/{}", e.file_name().to_str()?);
            let mut path = e.path();
            let mut md = e.metadata().ok()?;
            if md.is_symlink() {
                let target = fs::read_link(&path).ok()?;
                out.push((name.clone(), TreeEntry::Link(format!("link:{target:?}"))));
                // The linker reads through the link. Its spelling alone
                // cannot identify a generated archive or library directory.
                path = match fs::canonicalize(path) {
                    Ok(p) => p,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(_) => return None,
                };
                md = fs::metadata(&path).ok()?;
            }
            if md.is_dir() {
                walk(path, &name, need_identity, parents, out)?;
            } else if md.is_file() {
                let id = need_identity
                    .then(|| store::FileIdentity::from_path_with_metadata(&path, &md))
                    .flatten();
                out.push((name, TreeEntry::File(path, id)));
            } else {
                return None;
            }
        }
        parents.pop();
        Some(())
    }
    let mut entries = Vec::new();
    walk(dir.to_owned(), "", need_identity, &mut Vec::new(), &mut entries)?;
    // A link and the file behind it share a name.
    entries.sort_by(|a, b| (&a.0, matches!(a.1, TreeEntry::Link(_))).cmp(&(&b.0, matches!(b.1, TreeEntry::Link(_)))));
    Some(entries)
}

fn memoized_tree_state(dir: &Path, memo: Option<&Path>) -> Option<(String, bool)> {
    tree_state(dir, memo, None)
}

/// Tree state for an `OUT_DIR` below target: strips `out_dir` from probe files and ignores `.forge-ids` records.
fn memoized_out_dir_state(out_dir: &str, memo: Option<&Path>) -> Option<(String, bool)> {
    tree_state(Path::new(out_dir), memo, Some(out_dir))
}

fn tree_state(dir: &Path, memo: Option<&Path>, out_dir: Option<&str>) -> Option<(String, bool)> {
    let dir = fs::canonicalize(dir).ok()?;
    let started = SystemTime::now();
    let entries = tree_entries(&dir, memo.is_some())?;
    let names = |entries: &[(String, TreeEntry)]| -> Option<(String, Option<String>)> {
        let stamp = tree_stamp(&dir, entries)?;
        let relative = out_dir.map(|spelled| {
            let mut h = Hasher::derive_key("forge store v2 out-dir stamp");
            h.field(&stamp);
            h.field(spelled);
            format!("out-dir-{}", h.hex())
        });
        Some((format!("tree-{stamp}"), relative))
    };
    let memo_names = memo.and_then(|_| names(&entries));
    if let (Some(memo), Some((plain_name, relative_name))) = (memo, &memo_names)
        && let Ok(text) = fs::read_to_string(memo.join(relative_name.as_ref().unwrap_or(plain_name)))
        && text.len() == 64
    {
        return Some((text, true));
    }
    let mut plain = Hasher::derive_key("forge store v2 tree content");
    let mut relative = out_dir.map(|_| Hasher::derive_key("forge store v2 tree content"));
    let mut complete = true;
    for (name, entry) in &entries {
        plain.field(name);
        match entry {
            TreeEntry::File(path, _) => {
                let bytes = fs::read(path).ok()?;
                if is_linker_script_or_thin_archive(path, name, &bytes) {
                    complete = false;
                }
                let digest = hash::hex_of(&bytes);
                if let (Some(h), Some(spelled)) = (&mut relative, out_dir)
                    && !is_artifact_record(name, &bytes)
                {
                    h.field(name);
                    h.field(out_dir_relative_digest(&bytes, spelled).as_ref().unwrap_or(&digest));
                }
                plain.field(digest);
            }
            TreeEntry::Link(target) => {
                plain.field(target);
                if let Some(h) = &mut relative {
                    h.field(name);
                    h.field(target);
                }
            }
        }
    }
    let (plain, relative) = (plain.hex(), relative.map(Hasher::hex));
    let settled = entries.iter().all(|(_, e)| match e {
        TreeEntry::File(_, Some(id)) => id.settled(started),
        TreeEntry::File(_, None) => false,
        TreeEntry::Link(_) => true,
    });
    if let (Some(memo), Some((plain_name, relative_name))) = (memo, memo_names)
        && complete
        && settled
        && tree_entries(&dir, true).is_some_and(|now| names(&now).as_ref() == Some(&(plain_name.clone(), relative_name.clone())))
    {
        let _ = write_artifact_record(&memo.join(plain_name), &plain);
        if let (Some(name), Some(digest)) = (relative_name, &relative) {
            let _ = write_artifact_record(&memo.join(name), digest);
        }
    }
    Some((relative.unwrap_or(plain), complete))
}

/// Hashes pieces surrounding every `out_dir` occurrence under its own domain key (`None` if absent).
fn out_dir_relative_digest(bytes: &[u8], out_dir: &str) -> Option<String> {
    let finder = memchr::memmem::Finder::new(out_dir.as_bytes());
    let mut at = finder.find(bytes).filter(|_| !out_dir.is_empty())?;
    let mut h = Hasher::derive_key("forge store v2 out-dir relative file");
    let mut rest = bytes;
    loop {
        h.field(&rest[..at]);
        rest = &rest[at + out_dir.len()..];
        match finder.find(rest) {
            Some(next) => at = next,
            None => break,
        }
    }
    h.field(rest);
    Some(h.hex())
}

/// True only for wrapper-written single-line records inside a `.forge-ids/` directory.
fn is_artifact_record(name: &str, bytes: &[u8]) -> bool {
    if crate::dev_dylib::is_graph_record(name, bytes) {
        return true;
    }
    let in_ids = name.rsplit_once('/').is_some_and(|(dir, _)| dir.rsplit('/').next() == Some(".forge-ids"));
    let Some(line) = std::str::from_utf8(bytes).ok().filter(|_| in_ids && bytes.len() <= 512).and_then(|text| text.strip_suffix('\n')) else {
        return false;
    };
    let mut fields = line.split('\t');
    let version = fields.next();
    let fields: Vec<_> = fields.collect();
    let is_stamp_or_hex = |f: &str| f.bytes().all(|b| b.is_ascii_hexdigit() || b == b':');
    match version {
        Some("1" | "2" | "3") => (2..=4).contains(&fields.len()) && fields.iter().all(|f| *f == "-" || is_stamp_or_hex(f)),
        Some("v4") => match fields.as_slice() {
            ["-", "-", "0"] => true,
            ["-", "-", "0", st] => !st.is_empty() && is_stamp_or_hex(st),
            _ => false,
        },
        _ => false,
    }
}

fn is_linker_script_or_thin_archive(path: &Path, name: &str, bytes: &[u8]) -> bool {
    if bytes.starts_with(b"!<thin>\n") {
        return true;
    }
    let script_name = |p: &Path| {
        p.extension().and_then(|e| e.to_str()).is_some_and(|ext| matches!(ext, "a" | "so" | "ld" | "lds" | "x"))
            || p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".so."))
    };
    if !(script_name(path) || script_name(Path::new(name))) {
        return false;
    }
    if bytes.starts_with(b"!<arch>\n") || bytes.starts_with(b"\x7fELF") {
        return false;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    if text.contains("/* GNU ld script") {
        return true;
    }
    ["GROUP", "INPUT", "INCLUDE"].iter().any(|kw| {
        text.match_indices(kw).any(|(idx, _)| {
            text[..idx].chars().next_back().is_none_or(|c| c.is_whitespace() || c == ';')
                && text[idx + kw.len()..].chars().next().is_some_and(|c| c.is_whitespace() || c == '(')
        })
    })
}

fn hash_file_identity(h: &mut Hasher, id: store::FileIdentity) {
    // On Unix, st_ctime cannot be backdated by user space. On Windows NTFS/ReFS,
    // ChangeTime catches ordinary file rewrites and mtime-preserving copies
    // (without defending against adversarial FILE_WRITE_ATTRIBUTES updates via
    // FILE_BASIC_INFO).
    h.field(id.dev.to_le_bytes());
    h.field(id.ino.to_le_bytes());
    h.field(id.len.to_le_bytes());
    h.field(id.mtime.to_le_bytes());
    h.field(id.mtime_nsec.to_le_bytes());
    h.field(id.ctime.to_le_bytes());
    h.field(id.ctime_nsec.to_le_bytes());
}

fn tree_stamp(dir: &Path, entries: &[(String, TreeEntry)]) -> Option<String> {
    let mut h = Hasher::derive_key("forge store v2 tree stamp");
    h.field(dir.as_os_str().as_encoded_bytes());
    for (name, entry) in entries {
        h.field(name);
        match entry {
            TreeEntry::File(path, id) => {
                let id = (*id)?;
                h.field(path.as_os_str().as_encoded_bytes());
                hash_file_identity(&mut h, id);
            }
            TreeEntry::Link(target) => h.field(target),
        }
    }
    Some(h.hex())
}

/// What the processes of one build remember for each other, next to the
/// session log. The front-end removes it when the build is over.
pub fn memo_dir(session: &Path) -> PathBuf {
    session.with_extension("memo")
}

#[cfg_attr(not(unix), allow(dead_code))]
fn is_system_lib_path(canon: &Path) -> bool {
    #[cfg(unix)]
    {
        crate::util::is_system_lib_path(canon, false)
    }
    #[cfg(not(unix))]
    {
        let _ = canon;
        false
    }
}

fn is_system_lib_dir(dir: &Path) -> bool {
    #[cfg(unix)]
    {
        if !dir.is_absolute() {
            return false;
        }
        let Ok(canon) = fs::canonicalize(dir) else { return false };
        is_system_lib_path(&canon)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        false
    }
}

fn is_valid_dylib_magic_bytes(bytes: &[u8], apple: bool) -> bool {
    bytes.get(..4).and_then(|b| <[u8; 4]>::try_from(b).ok()).is_some_and(|m| crate::binfmt::is_valid_dylib_magic(m, apple))
}

fn is_valid_dylib_magic(path: &Path, apple: bool) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() {
        return false;
    }
    is_valid_dylib_magic_bytes(&magic, apple)
}

/// Key a standard Unix system library search path without walking the entire
/// OS library directory. Any explicitly requested `-l` libraries found in `dir`
/// are hashed individually (rejecting `+verbatim`, thin archives, and linker
/// scripts such as GNU `ld` `.so` scripts).
fn system_lib_dir_key(dir: &Path, inv: &Invocation) -> Option<String> {
    if !is_system_lib_dir(dir) {
        return None;
    }
    let canon = fs::canonicalize(dir).ok()?;
    system_lib_dir_key_in(&canon, inv)
}

fn system_lib_dir_key_in(canon: &Path, inv: &Invocation) -> Option<String> {
    let apple = inv.effective_target().contains("-apple-");
    let dylib_ext = if apple { "dylib" } else { "so" };
    let mut h = Hasher::derive_key("forge store v2 system lib dir");
    h.field(canon.as_os_str().as_encoded_bytes());
    let hash_static = |h: &mut Hasher, tag: &str, path: &Path| -> Option<()> {
        let bytes = fs::read(path).ok()?;
        if !bytes.starts_with(b"!<arch>\n") {
            return None;
        }
        h.field(tag);
        h.field(hash::hex_of(&bytes));
        Some(())
    };
    for &(flag, val) in &inv.hashed {
        if flag != "-l" {
            continue;
        }
        let (kind, rest) = match val.split_once('=') {
            Some((k, r)) => (k, r),
            None => ("", val),
        };
        let mut kind_parts = kind.split(':');
        let base_kind = kind_parts.next().unwrap_or("");
        // `+verbatim` passes the filename directly to the linker without
        // adding `lib` prefix or `.a`/`.so` suffix; bail out so we never
        // record a verbatim archive as absent.
        if kind_parts.any(|mods| mods.split(',').any(|m| m == "+verbatim")) {
            return None;
        }
        if base_kind == "framework" {
            continue;
        }
        let (orig, rename) = match rest.split_once(':') {
            Some((o, r)) => (o, Some(r)),
            None => (rest, None),
        };
        let lib_name = rename.unwrap_or(orig);
        if orig.is_empty() || lib_name.is_empty() || lib_name.contains('/') || lib_name.contains('\\') {
            return None;
        }
        h.field(val);
        let archive = canon.join(format!("lib{lib_name}.a"));
        if matches!(base_kind, "static" | "static-nobundle" | "raw-dylib") {
            if archive.symlink_metadata().is_ok() {
                hash_static(&mut h, "static-archive", &archive)?;
            } else {
                h.field("static-absent");
            }
        } else {
            let dylib = canon.join(format!("lib{lib_name}.{dylib_ext}"));
            if dylib.symlink_metadata().is_ok() {
                let resolved = fs::canonicalize(&dylib).ok()?;
                if !is_valid_dylib_magic(&resolved, apple) {
                    return None;
                }
                let md = fs::metadata(&resolved).ok()?;
                h.field("dylib");
                h.field(resolved.as_os_str().as_encoded_bytes());
                h.field(stamp(&md));
            } else if archive.symlink_metadata().is_ok() {
                // GNU `ld` / `lld` / `ld64` fall back to `lib{name}.a` when no
                // shared library exists in the search directory.
                hash_static(&mut h, "dylib-static-fallback", &archive)?;
            } else {
                h.field("dylib-absent");
            }
        }
    }
    Some(h.hex())
}

/// Conservative check for `#[link(..., kind = "static" | "raw-dylib")]` (or
/// `+verbatim`) in Rust source files when a system search directory was keyed
/// lazily.
fn source_links_static_native(data: &[u8]) -> bool {
    let mut i = 0;
    while let Some(rel) = memchr::memmem::find(&data[i..], b"link") {
        let start = i + rel;
        let after_word = start + 4;
        i = after_word;
        // Skip identifier suffixes such as `hard_link(...)` or `symlink(...)`.
        if start > 0 && (data[start - 1].is_ascii_alphanumeric() || data[start - 1] == b'_') {
            continue;
        }
        let mut paren = after_word;
        while paren < data.len() && data[paren].is_ascii_whitespace() {
            paren += 1;
        }
        if paren >= data.len() || data[paren] != b'(' {
            continue;
        }
        let after = &data[paren + 1..];
        let window = &after[..after.len().min(512)];
        let end = memchr::memchr(b')', window).unwrap_or(window.len());
        let args = &window[..end];
        if memchr::memmem::find(args, b"static").is_some()
            || memchr::memmem::find(args, b"raw-dylib").is_some()
            || memchr::memmem::find(args, b"+verbatim").is_some()
        {
            return true;
        }
    }
    false
}

/// Upper bounds on external native library search directories before failing
/// closed to avoid unbounded build-time hashing on giant SDK or toolchain dirs.
const MAX_EXTERNAL_LIB_ENTRIES: usize = 512;
const MAX_EXTERNAL_LIB_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExternalLibKind {
    Archive,
    Dylib,
}

enum ExternalDirEntry {
    Dir,
    File { resolved: PathBuf, md: Box<fs::Metadata>, id: Option<store::FileIdentity> },
}

fn classify_library_header(header: &[u8], apple: bool) -> Option<ExternalLibKind> {
    if header.starts_with(b"!<thin>\n") {
        return None;
    }
    if header.starts_with(b"!<arch>\n") {
        Some(ExternalLibKind::Archive)
    } else if is_valid_dylib_magic_bytes(header, apple) {
        Some(ExternalLibKind::Dylib)
    } else {
        None
    }
}

fn open_library_file(path: &Path) -> io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Guard against a regular file being swapped for a FIFO between metadata
        // inspection and open.
        opts.custom_flags(libc::O_NONBLOCK);
    }
    opts.open(path)
}

fn peek_library_kind(path: &Path, apple: bool) -> Option<ExternalLibKind> {
    let mut file = open_library_file(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut header = [0u8; 8];
    let mut read = 0;
    while read < header.len() {
        match file.read(&mut header[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    classify_library_header(&header[..read], apple)
}

fn hash_library_streaming(
    path: &Path,
    expected_kind: ExternalLibKind,
    apple: bool,
    expected_md: &fs::Metadata,
    expected_id: Option<store::FileIdentity>,
    max_bytes: u64,
) -> Option<String> {
    let mut file = open_library_file(path).ok()?;
    let open_md = file.metadata().ok()?;
    if !open_md.is_file() || open_md.len() != expected_md.len() || open_md.len() > max_bytes {
        return None;
    }
    if let Some(expected_id) = expected_id
        && store::FileIdentity::from_file(&file) != Some(expected_id)
    {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut header = [0u8; 8];
    let mut header_len = 0usize;
    let mut total = 0u64;
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        total = total.checked_add(n as u64)?;
        if total > max_bytes {
            return None;
        }
        if header_len < header.len() {
            let take = (header.len() - header_len).min(n);
            header[header_len..header_len + take].copy_from_slice(&buf[..take]);
            header_len += take;
        }
        hasher.update(&buf[..n]);
    }
    if total != expected_md.len() || classify_library_header(&header[..header_len], apple) != Some(expected_kind) {
        return None;
    }
    Some(hasher.finalize().to_hex().to_string())
}

fn scan_external_lib_entries(
    canon_dir: &Path,
    max_entries: usize,
    max_bytes: u64,
    need_identity: bool,
) -> Option<Vec<(OsString, ExternalDirEntry)>> {
    let mut entries = Vec::new();
    let mut total_bytes = 0u64;
    for entry in fs::read_dir(canon_dir).ok()? {
        if entries.len() >= max_entries {
            return None;
        }
        let entry = entry.ok()?;
        let name = entry.file_name();
        let path = entry.path();
        let lmd = fs::symlink_metadata(&path).ok()?;
        let ft = lmd.file_type();
        if ft.is_dir() {
            entries.push((name, ExternalDirEntry::Dir));
        } else if ft.is_file() {
            total_bytes = total_bytes.checked_add(lmd.len())?;
            if total_bytes > max_bytes {
                return None;
            }
            let id = need_identity
                .then(|| store::FileIdentity::from_path_with_metadata(&path, &lmd))
                .flatten();
            entries.push((name, ExternalDirEntry::File { resolved: path, md: Box::new(lmd), id }));
        } else if ft.is_symlink() {
            let target_md = fs::metadata(&path).ok()?;
            if target_md.is_dir() {
                entries.push((name, ExternalDirEntry::Dir));
            } else if target_md.is_file() {
                let resolved = fs::canonicalize(&path).ok()?;
                let resolved_md = fs::metadata(&resolved).ok()?;
                if !resolved_md.is_file() {
                    return None;
                }
                total_bytes = total_bytes.checked_add(resolved_md.len())?;
                if total_bytes > max_bytes {
                    return None;
                }
                let id = need_identity
                    .then(|| store::FileIdentity::from_path_with_metadata(&resolved, &resolved_md))
                    .flatten();
                entries.push((name, ExternalDirEntry::File { resolved, md: Box::new(resolved_md), id }));
            } else {
                // Never open FIFOs, sockets, or devices.
                return None;
            }
        } else {
            // Never open FIFOs, sockets, or devices.
            return None;
        }
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Some(entries)
}

fn external_dir_stamp(
    context: &str,
    canon_dir: &Path,
    apple: Option<bool>,
    entries: &[(OsString, ExternalDirEntry)],
) -> Option<String> {
    let mut h = Hasher::derive_key(context);
    h.field(canon_dir.as_os_str().as_encoded_bytes());
    if let Some(apple) = apple {
        h.field([u8::from(apple)]);
    }
    for (name, entry) in entries {
        h.field(name.as_encoded_bytes());
        match entry {
            ExternalDirEntry::File { resolved, md, id } => {
                let id = (*id)?;
                h.field("file");
                h.field(resolved.as_os_str().as_encoded_bytes());
                h.field(stamp(md));
                hash_file_identity(&mut h, id);
            }
            ExternalDirEntry::Dir => {
                h.field("dir");
            }
        }
    }
    Some(h.hex())
}

fn read_memo_digest(memo: Option<&Path>, name: &str) -> Option<String> {
    let text = fs::read_to_string(memo?.join(name)).ok()?;
    (text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())).then_some(text)
}

fn external_entries_settled(entries: &[(OsString, ExternalDirEntry)], started: SystemTime) -> bool {
    entries.iter().all(|(_, e)| match e {
        ExternalDirEntry::File { id: Some(id), .. } => id.settled(started),
        ExternalDirEntry::File { id: None, .. } => false,
        ExternalDirEntry::Dir => true,
    })
}

/// Keys a flat external archive directory containing only regular `ar` archives.
fn external_archive_dir(dir: &Path, memo: Option<&Path>) -> Option<String> {
    const STAMP_CTX: &str = "forge store v2 external archive dir stamp";
    let canon_dir = fs::canonicalize(dir).ok()?;
    let started = SystemTime::now();
    let entries = scan_external_lib_entries(&canon_dir, MAX_EXTERNAL_LIB_ENTRIES, MAX_EXTERNAL_LIB_BYTES, memo.is_some() || cfg!(unix))?;
    if entries.iter().any(|(_, e)| !matches!(e, ExternalDirEntry::File { .. })) {
        return None;
    }
    let stamp_hex = memo.and_then(|_| external_dir_stamp(STAMP_CTX, &canon_dir, None, &entries));
    let memo_name = stamp_hex.as_ref().map(|s| format!("extarch-{s}"));
    if let Some(name) = &memo_name && let Some(digest) = read_memo_digest(memo, name) {
        return Some(digest);
    }
    for (_, entry) in &entries {
        if let ExternalDirEntry::File { resolved, .. } = entry && peek_library_kind(resolved, false) != Some(ExternalLibKind::Archive) {
            return None;
        }
    }
    let mut h = Hasher::derive_key("forge store v2 archive dir");
    let mut remaining_bytes = MAX_EXTERNAL_LIB_BYTES;
    for (name, entry) in &entries {
        let ExternalDirEntry::File { resolved, md, id } = entry else { return None };
        let digest = hash_library_streaming(resolved, ExternalLibKind::Archive, false, md, *id, remaining_bytes)?;
        remaining_bytes = remaining_bytes.checked_sub(md.len())?;
        h.field(name.as_encoded_bytes());
        h.field(digest);
    }
    let digest = h.hex();
    if let (Some(memo), Some(stamp_hex), Some(memo_name)) = (memo, stamp_hex, memo_name)
        && external_entries_settled(&entries, started)
        && scan_external_lib_entries(&canon_dir, MAX_EXTERNAL_LIB_ENTRIES, MAX_EXTERNAL_LIB_BYTES, true)
            .is_some_and(|now| external_dir_stamp(STAMP_CTX, &canon_dir, None, &now).as_deref() == Some(stamp_hex.as_str()))
    {
        let _ = write_artifact_record(&memo.join(&memo_name), &digest);
    }
    Some(digest)
}

/// Keys a bounded, non-system external native library dir (regular `ar` archives, target ELF/Mach-O
/// dylibs, and non-recursive subdirs). Fails closed in Pass 1 before hashing any full file.
fn external_lib_dir(dir: &Path, apple: bool, memo: Option<&Path>) -> Option<String> {
    external_lib_dir_with(dir, apple, memo, MAX_EXTERNAL_LIB_ENTRIES, MAX_EXTERNAL_LIB_BYTES, |path, kind, md, id, limit| {
        hash_library_streaming(path, kind, apple, md, id, limit)
    })
}

fn external_lib_dir_with(
    dir: &Path,
    apple: bool,
    memo: Option<&Path>,
    max_entries: usize,
    max_bytes: u64,
    mut hash_file: impl FnMut(&Path, ExternalLibKind, &fs::Metadata, Option<store::FileIdentity>, u64) -> Option<String>,
) -> Option<String> {
    const STAMP_CTX: &str = "forge store v2 external lib dir stamp";
    let canon_dir = fs::canonicalize(dir).ok()?;
    let started = SystemTime::now();
    let entries = scan_external_lib_entries(&canon_dir, max_entries, max_bytes, memo.is_some() || cfg!(unix))?;
    let stamp_hex = memo.and_then(|_| external_dir_stamp(STAMP_CTX, &canon_dir, Some(apple), &entries));
    let memo_name = stamp_hex.as_ref().map(|s| format!("extlib-{s}"));
    if let Some(name) = &memo_name && let Some(digest) = read_memo_digest(memo, name) {
        return Some(digest);
    }
    let mut kinds = Vec::with_capacity(entries.len());
    for (_, entry) in &entries {
        match entry {
            ExternalDirEntry::Dir => kinds.push(None),
            ExternalDirEntry::File { resolved, .. } => kinds.push(Some(peek_library_kind(resolved, apple)?)),
        }
    }
    let mut h = Hasher::derive_key("forge store v2 external lib dir");
    let mut remaining_bytes = max_bytes;
    for ((name, entry), kind) in entries.iter().zip(kinds) {
        h.field(name.as_encoded_bytes());
        match (entry, kind) {
            (ExternalDirEntry::File { resolved, md, id }, Some(expected_kind)) => {
                let digest = hash_file(resolved, expected_kind, md, *id, remaining_bytes)?;
                remaining_bytes = remaining_bytes.checked_sub(md.len())?;
                h.field("file");
                h.field(digest);
            }
            (ExternalDirEntry::Dir, None) => h.field("dir"),
            _ => return None,
        }
    }
    let digest = h.hex();
    if let (Some(memo), Some(stamp_hex), Some(memo_name)) = (memo, stamp_hex, memo_name)
        && external_entries_settled(&entries, started)
        && scan_external_lib_entries(&canon_dir, max_entries, max_bytes, true)
            .is_some_and(|now| external_dir_stamp(STAMP_CTX, &canon_dir, Some(apple), &now).as_deref() == Some(stamp_hex.as_str()))
    {
        let _ = write_artifact_record(&memo.join(&memo_name), &digest);
    }
    Some(digest)
}

/// Validates a rustc `-l` flag for [`external_lib_dir_key`] (rejects `+verbatim`, nested paths, unknown kinds/modifiers).
fn explicit_lib_is_local(val: &str) -> bool {
    let (kind, rest) = val.split_once('=').unwrap_or(("", val));
    let mut kind_parts = kind.split(':');
    let base_kind = kind_parts.next().unwrap_or("");
    if !matches!(base_kind, "" | "dylib" | "static" | "static-nobundle" | "raw-dylib" | "framework") {
        return false;
    }
    for modifiers in kind_parts {
        for modifier in modifiers.split(',') {
            if !matches!(
                modifier,
                "+whole-archive" | "-whole-archive" | "+bundle" | "-bundle" | "+as-needed" | "-as-needed" | "-verbatim"
            ) {
                return false;
            }
        }
    }
    let bad = |name: &str| name.is_empty() || name.contains(['/', '\\', ':']);
    match rest.split_once(':') {
        Some((orig, rename)) => !bad(orig) && !bad(rename),
        None => !bad(rest),
    }
}

/// Rejects raw linker `-l`/`--library`/ld64 library requests that name nested or verbatim paths.
fn raw_link_args_are_local(inv: &Invocation) -> bool {
    const LIB_PREFIXES: &[&str] = &["-l", "-weak-l", "-reexport-l", "-lazy-l", "-upward-l", "-needed-l", "-hidden-l"];
    let pathlike = |s: &str| s.is_empty() || s.contains(['/', '\\', ':']);
    let (mut expect_xlinker, mut expect_library) = (false, false);
    let mut handle_linker_token = |token: &str| -> bool {
        if expect_library {
            expect_library = false;
            return !pathlike(token);
        }
        if token == "--library" || LIB_PREFIXES.contains(&token) {
            expect_library = true;
            true
        } else if let Some(rest) = LIB_PREFIXES.iter().find_map(|prefix| token.strip_prefix(prefix)) {
            !pathlike(rest)
        } else if let Some(rest) = token.strip_prefix("--library=") {
            !pathlike(rest)
        } else {
            true
        }
    };
    let mut handle_raw = |raw: &str| -> bool {
        if expect_xlinker {
            expect_xlinker = false;
            return handle_linker_token(raw);
        }
        if raw == "-Xlinker" {
            expect_xlinker = true;
            true
        } else if let Some(wl) = raw.strip_prefix("-Wl,") {
            wl.split(',').all(&mut handle_linker_token)
        } else {
            handle_linker_token(raw)
        }
    };
    for &(flag, value) in &inv.hashed {
        if !matches!(flag, "-C" | "--codegen" | "-Z") {
            continue;
        }
        let (option, arg) = value.split_once('=').unwrap_or((value, ""));
        let multiple = match (flag, option) {
            ("-C" | "--codegen", "link-arg" | "link_arg") | ("-Z", "pre-link-arg" | "pre_link_arg") => false,
            ("-C" | "--codegen", "link-args" | "link_args") | ("-Z", "pre-link-args" | "pre_link_args") => true,
            _ => continue,
        };
        if multiple {
            if !arg.split_whitespace().all(&mut handle_raw) {
                return false;
            }
        } else if !handle_raw(arg) {
            return false;
        }
    }
    !expect_xlinker && !expect_library
}

fn external_lib_dir_key(dir: &Path, inv: &Invocation, memo: Option<&Path>, native: bool) -> Option<String> {
    if !native
        || is_system_lib_dir(dir)
        || inv.hashed.iter().any(|&(flag, value)| flag == "-l" && !explicit_lib_is_local(value))
        || !raw_link_args_are_local(inv)
    {
        return None;
    }
    external_lib_dir(dir, inv.effective_target().contains("-apple-"), memo)
}

/// Keys a library search directory: target tree -> content tree, system dir -> explicit `-l`,
/// flat archives -> legacy archive dir, otherwise validated external native dir.
fn search_dir_state(dir: &Path, paths: &Paths, inv: &Invocation, memo: Option<&Path>, native: bool) -> Option<(String, bool)> {
    if dir.starts_with(&paths.target_dir) {
        memoized_tree_state(dir, memo)
    } else {
        system_lib_dir_key(dir, inv)
            .or_else(|| external_archive_dir(dir, memo))
            .or_else(|| external_lib_dir_key(dir, inv, memo, native))
            .map(|digest| (digest, true))
    }
}

/// Local evidence of edits that left the original names and bytes in place.
/// Never include these paths, file identities or times in the portable key.
struct WatchEvidence {
    stamps: Hasher,
    compile_started: Option<SystemTime>,
}

impl WatchEvidence {
    fn record(&mut self, path: &Path, md: &fs::Metadata) -> Option<()> {
        md.modified().ok()?;
        self.stamps.field(path.as_os_str().as_encoded_bytes());
        self.stamps.field(artifact_stamp(md));
        // A rewrite within one filesystem clock tick might leave the same
        // stamp. Only a compilation needs evidence covering a time interval.
        if self.compile_started.is_some_and(|started| !store::settled(md, started)) {
            return None;
        }
        Some(())
    }
}

/// Check the package-resolved spelling before canonicalizing it. A link
/// can switch from A to B and back without changing either stamp on A.
/// Inspect even components before `..` and links followed by a trailing slash.
fn watched_directory_root(path: &Path) -> Option<PathBuf> {
    let mut prefix = PathBuf::new();
    for component in path.components() {
        prefix.push(component);
        if matches!(component, std::path::Component::Normal(_)) && !fs::symlink_metadata(&prefix).ok()?.is_dir() {
            return None;
        }
    }
    path.canonicalize().ok()
}

/// A proc-macro can enumerate a directory without leaving its membership in
/// dep-info. Unlike a linker search tree, even an empty subdirectory counts.
fn watched_directory_digest(dir: &Path, evidence: &mut WatchEvidence) -> Option<String> {
    let before = fs::symlink_metadata(dir).ok()?;
    if !before.is_dir() {
        return None;
    }
    evidence.record(dir, &before)?;
    let mut entries = fs::read_dir(dir).ok()?.collect::<io::Result<Vec<_>>>().ok()?;
    entries.sort_unstable_by_key(fs::DirEntry::file_name);
    let mut h = Hasher::derive_key("forge store v2 watched directory");
    for entry in entries {
        h.field(entry.file_name().as_encoded_bytes());
        let path = entry.path();
        let md = entry.metadata().ok()?;
        if md.is_dir() {
            h.field("dir");
            h.field(watched_directory_digest(&path, evidence)?);
        } else if md.is_file() {
            evidence.record(&path, &md)?;
            h.field("file");
            h.field(file_sha(&path)?);
            if artifact_stamp(&fs::symlink_metadata(&path).ok()?) != artifact_stamp(&md) {
                return None;
            }
        } else {
            // Neither skip links and special files nor follow cycles.
            return None;
        }
    }
    if artifact_stamp(&fs::symlink_metadata(dir).ok()?) != artifact_stamp(&before) {
        return None;
    }
    Some(h.hex())
}

/// Keep the exact inputs used for lookup, not a second snapshot taken
/// when rustc starts: a single-flight wait can separate those two events.
struct BuildScriptInputs {
    out: PathBuf,
    manifest_dir: Option<String>,
    fields: Vec<String>,
    local_stamp: String,
}

impl BuildScriptInputs {
    fn revalidate(&self, paths: &Paths, compile_started: Option<SystemTime>) -> Result<(), &'static str> {
        let current = build_script_inputs(&self.out, paths, self.manifest_dir.as_deref(), compile_started).ok_or("untracked build input")?;
        if current.fields != self.fields || current.local_stamp != self.local_stamp {
            return Err("build script inputs changed during the build");
        }
        Ok(())
    }
}

/// The fields after the OUT_DIR digest in K1. Check all watches before
/// walking any tree, including OUT_DIR itself.
fn build_script_inputs(out: &Path, paths: &Paths, manifest_dir: Option<&str>, compile_started: Option<SystemTime>) -> Option<BuildScriptInputs> {
    let unit_dir = out.parent()?;
    let mut evidence = WatchEvidence {
        stamps: Hasher::derive_key("forge local build script watches"),
        compile_started,
    };
    let mut fields = Vec::new();
    let mut watches = BTreeSet::new();
    let mut found = false;
    for output in ["run/stdout", "output"] {
        let path = unit_dir.join(output);
        match fs::symlink_metadata(&path) {
            Ok(md) if md.is_file() => found = true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fields.push(String::new());
                continue;
            }
            _ => return None,
        }
        let mut directives = String::new();
        for line in BufReader::new(fs::File::open(path).ok()?).lines() {
            let line = line.ok()?;
            // Cargo trims Unicode whitespace too (`str::trim`), not just ASCII.
            let Some(directive) = line.trim_start().strip_prefix("cargo:") else { continue };
            let instruction = directive.strip_prefix(':').unwrap_or(directive);
            if let Some(watch) = instruction.strip_prefix("rerun-if-changed=") {
                watches.insert(watch.trim_end().to_owned());
            } else if !instruction.starts_with("rerun-if-env-changed=") {
                // Linker arguments and other directives can depend on their order.
                directives.push_str(&line);
                directives.push('\n');
            }
        }
        fields.push(paths.norm(&directives).into_owned());
    }
    // An empty transcript is valid. Without either layout we cannot know
    // whether the script declared any watches.
    if !found {
        return None;
    }
    // Cargo runs build.rs in the package, not necessarily rustc's cwd.
    let mut directories = Vec::new();
    for watch in watches {
        let path = Path::new(&watch);
        let path = if path.is_absolute() { path.to_owned() } else { Path::new(manifest_dir?).join(path) };
        let md = fs::symlink_metadata(&path).ok()?;
        if md.is_file() {
            evidence.record(&path, &md)?;
            continue;
        }
        if !md.is_dir() {
            return None;
        }
        directories.push((paths.norm_workspace(&watch).into_owned(), watched_directory_root(&path)?));
    }
    if !directories.is_empty() {
        // A watch such as `.` can include the build in progress. Pruning
        // outputs would silently change the membership Cargo asked us to track.
        for output in [Path::new(&paths.target_dir), Path::new(&paths.out_dir), out] {
            let output = output.canonicalize().ok()?;
            if directories.iter().any(|(_, dir)| output.starts_with(dir) || dir.starts_with(&output)) {
                return None;
            }
        }
    }
    // An absolute workspace watch can sort on either side of an external
    // watch in different checkouts. Order the normalized records, not paths.
    let mut records = Vec::with_capacity(directories.len());
    for (name, dir) in directories {
        records.push((name, watched_directory_digest(&dir, &mut evidence)?));
    }
    records.sort_unstable();
    for (name, digest) in records {
        fields.push("rerun-if-changed".into());
        fields.push(name);
        fields.push(digest);
    }
    Some(BuildScriptInputs {
        out: out.to_owned(),
        manifest_dir: manifest_dir.map(str::to_owned),
        fields,
        local_stamp: evidence.stamps.hex(),
    })
}

/// True for a build-script feature probe launched into its own `OUT_DIR` without external crates.
fn is_build_script_probe(inv: &Invocation, cwd: &str, out_dir: &str, paths: &Paths) -> bool {
    if paths.target_dir.is_empty()
        || !inv.externs.is_empty()
        || !inv.dep_dirs.is_empty()
        || !inv.search_dirs.iter().all(|(kind, _)| matches!(*kind, "native" | "framework"))
    {
        return false;
    }
    let cwd = Path::new(cwd);
    let (Ok(target), Ok(build_out), Ok(rustc_out)) = (
        fs::canonicalize(cwd.join(&paths.target_dir)),
        fs::canonicalize(cwd.join(out_dir)),
        fs::canonicalize(cwd.join(inv.out_dir)),
    ) else {
        return false;
    };
    build_out != target
        && build_out.starts_with(&target)
        && build_out.file_name() == Some(OsStr::new("out"))
        && rustc_out.starts_with(&build_out)
}

fn mentioned_files<'a>(value: &'a str, cwd: &'a Path) -> impl Iterator<Item = PathBuf> + 'a {
    value
        .split([',', '='])
        .flat_map(|piece| piece.split_whitespace().chain(piece.contains(char::is_whitespace).then_some(piece)))
        .flat_map(|piece| [Some(piece), piece.strip_prefix("-T")])
        .flatten()
        .filter(|piece| piece.contains(['/', '\\', '.']) && !piece.starts_with('-'))
        .map(move |p| cwd.join(p))
        .filter(|p| p.is_file())
}

fn unquote(arg: &str) -> &str {
    arg.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(arg)
}

fn msvc_definition_file(arg: &str) -> Option<&str> {
    let arg = unquote(arg);
    let prefix = arg.get(..5)?;
    (prefix.eq_ignore_ascii_case("/def:") || prefix.eq_ignore_ascii_case("-def:"))
        .then(|| unquote(&arg[5..]))
}

fn sidecar_file(artifact: &Path, suffix: &str) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn is_ext(path: &Path, ext: &str) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn id_file(artifact: &Path) -> PathBuf { sidecar_file(artifact, "") }
fn manifest_reader_file(artifact: &Path) -> PathBuf { sidecar_file(artifact, ".manifest-reader") }
fn impure_macro_file(artifact: &Path) -> PathBuf { sidecar_file(artifact, ".impure-macro") }
fn proc_macro_marker_file(artifact: &Path) -> PathBuf { sidecar_file(artifact, ".proc-macro") }

fn retire_artifact_records(artifact: &Path) {
    let _ = fs::remove_file(id_file(artifact));
    let _ = fs::remove_file(manifest_reader_file(artifact));
    let _ = fs::remove_file(impure_macro_file(artifact));
    let _ = fs::remove_file(impure_why_file(artifact));
    let _ = fs::remove_file(proc_macro_marker_file(artifact));
    let _ = fs::remove_file(crate::dev_dylib::graph_file(artifact));
}

fn retire_warm_incr_records(inv: &Invocation) {
    let stem = inv.output_stem();
    retire_artifact_records(&inv.out_dir.join(format!("lib{stem}.rmeta")));
    retire_artifact_records(&inv.out_dir.join(format!("lib{stem}.rlib")));
    if inv.crate_types.iter().any(|t| matches!(*t, "proc-macro" | "dylib")) {
        for name in [
            format!("lib{stem}.dylib"),
            format!("lib{stem}.so"),
            format!("{stem}.dll"),
            format!("lib{stem}.dll"),
        ] {
            retire_artifact_records(&inv.out_dir.join(name));
        }
    }
}

fn write_warm_incr_records(inv: &Invocation, path: &Path, stamp: Option<&str>) {
    write_warm_incr_id_with_stamp(path, stamp);
    write_manifest_reader_stamp_only(path, inv.loads_manifest_reader(), stamp);
    write_impure_macro_stamp_only(path, inv.loads_impure_macro(), stamp);
    note_impure_provenance(path, inv, None);
}

fn is_rlib_or_rmeta(path: &Path) -> bool {
    path.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x == "rlib" || x == "rmeta")
}

pub(crate) fn is_dylib_path(path: &Path) -> bool {
    path.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x == "dylib" || x == "so" || x == "dll")
}

fn file_reads_manifest(path: &Path) -> bool {
    let Ok(data) = fs::read(path) else {
        return true;
    };
    contains(&data, b"CARGO_MANIFEST_")
}

fn dylib_matches_crate(path: &Path, crate_name: &str) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let rest = stem.strip_prefix("lib").unwrap_or(stem);
    rest == crate_name || rest.strip_prefix(crate_name).is_some_and(|tail| tail.starts_with('-'))
}

fn is_own_output_dylib(path: &Path, own_stem: &str) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let rest = stem.strip_prefix("lib").unwrap_or(stem);
    rest == own_stem
}

fn read_v2_flag_sidecar(sidecar: &Path, artifact: &Path) -> Option<bool> {
    let started = SystemTime::now();
    let text = fs::read_to_string(sidecar).ok()?;
    let mut parts = text.trim_end().strip_prefix("2\t")?.split('\t');
    let flag = match parts.next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    let recorded_sha = parts.next()?;
    let recorded_stamp = parts.next();
    if parts.next().is_some() {
        return None;
    }
    if recorded_stamp.is_some_and(|st| settled_extern_stamp(artifact, started).as_deref() == Some(st))
        || (recorded_sha != "-" && file_sha(artifact).as_deref() == Some(recorded_sha))
    {
        return Some(flag);
    }
    None
}

fn write_v2_flag_sidecar(sidecar: &Path, flag: bool, sha: &str, stamp: Option<&str>) {
    let record = match stamp {
        Some(st) => format!("2\t{}\t{sha}\t{st}\n", flag as u8),
        None => format!("2\t{}\t{sha}\n", flag as u8),
    };
    let _ = write_artifact_record(sidecar, &record);
}

fn read_v1_stamp_code(sidecar: &Path, cur_stamp: &str, has_sha: bool) -> Option<String> {
    let text = fs::read_to_string(sidecar).ok()?;
    let mut parts = text.trim_end().strip_prefix("1\t")?.split('\t');
    let code = parts.next()?;
    if has_sha {
        parts.next()?;
    }
    let recorded_stamp = parts.next()?;
    (parts.next().is_none() && recorded_stamp == cur_stamp).then(|| code.to_owned())
}

fn write_manifest_reader_with_stamp(
    artifact: &Path,
    reads: bool,
    sha: &str,
    stamp: Option<&str>,
    data: Option<&[u8]>,
) {
    let dylib = is_dylib_path(artifact);
    if !is_rlib_or_rmeta(artifact) && !dylib {
        return;
    }
    let combined = reads
        || (dylib
            && match data {
                Some(bytes) => contains(bytes, b"CARGO_MANIFEST_"),
                None => file_reads_manifest(artifact),
            });
    write_v2_flag_sidecar(&manifest_reader_file(artifact), combined, sha, stamp);
}

fn write_manifest_reader_stamp_only(artifact: &Path, reads: bool, stamp: Option<&str>) {
    let dylib = is_dylib_path(artifact);
    if !is_rlib_or_rmeta(artifact) && !dylib {
        return;
    }
    let Some(st) = stamp else {
        let _ = fs::remove_file(manifest_reader_file(artifact));
        return;
    };
    let combined = reads || (dylib && file_reads_manifest(artifact));
    write_v2_flag_sidecar(&manifest_reader_file(artifact), combined, "-", Some(st));
}

fn cached_manifest_reader(artifact: &Path) -> Option<bool> {
    read_v2_flag_sidecar(&manifest_reader_file(artifact), artifact)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DylibScan {
    Other,
    Pure,
    Impure,
}

fn write_proc_macro_marker(artifact: &Path, is_pm: bool, stamp: Option<&str>) {
    if let Some(st) = stamp {
        let _ = write_artifact_record(&proc_macro_marker_file(artifact), &format!("1\t{}\t{st}\n", is_pm as u8));
    }
}

fn existing_impure_flag_for_sha(artifact: &Path, sha: &str) -> Option<bool> {
    let text = fs::read_to_string(impure_macro_file(artifact)).ok()?;
    let mut parts = text.trim_end().strip_prefix("2\t")?.split('\t');
    let flag = match parts.next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    (parts.next()? == sha).then_some(flag)
}

fn write_impure_macro_with_stamp(
    artifact: &Path,
    dep: ImpureDep,
    sha: &str,
    stamp: Option<&str>,
    data: Option<&[u8]>,
) {
    let dylib = is_dylib_path(artifact);
    if (!is_rlib_or_rmeta(artifact) && !dylib) || (dep == ImpureDep::FallbackImpure && !dylib) {
        return;
    }
    let own_impure = if !dylib {
        false
    } else if let Some(bytes) = data {
        let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(bytes);
        write_proc_macro_marker(artifact, is_pm, stamp);
        is_pm && crate::macro_scan::dylib_is_impure(bytes)
    } else if let Some(prev) = existing_impure_flag_for_sha(artifact, sha) {
        prev
    } else {
        fs::read(artifact).ok().is_some_and(|bytes| {
            let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&bytes);
            write_proc_macro_marker(artifact, is_pm, stamp);
            is_pm && crate::macro_scan::dylib_is_impure(&bytes)
        })
    };
    if dep == ImpureDep::FallbackImpure && !own_impure {
        return;
    }
    write_v2_flag_sidecar(&impure_macro_file(artifact), dep.is_verified_impure() || own_impure, sha, stamp);
}

fn write_impure_macro_stamp_only(artifact: &Path, dep: ImpureDep, stamp: Option<&str>) {
    let dylib = is_dylib_path(artifact);
    if !is_rlib_or_rmeta(artifact) && !dylib {
        return;
    }
    let remove = || {
        let _ = fs::remove_file(impure_macro_file(artifact));
    };
    if dep == ImpureDep::FallbackImpure && !dylib {
        return remove();
    }
    let Some(st) = stamp else {
        return remove();
    };
    let own_impure = dylib
        && fs::read(artifact).ok().is_some_and(|bytes| {
            let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&bytes);
            write_proc_macro_marker(artifact, is_pm, Some(st));
            is_pm && crate::macro_scan::dylib_is_impure(&bytes)
        });
    if dep == ImpureDep::FallbackImpure && !own_impure {
        return remove();
    }
    write_v2_flag_sidecar(&impure_macro_file(artifact), dep.is_verified_impure() || own_impure, "-", Some(st));
}

fn cached_impure_macro(artifact: &Path) -> Option<bool> {
    read_v2_flag_sidecar(&impure_macro_file(artifact), artifact)
}

fn scan_dylib_cached(path: &Path) -> DylibScan {
    let started = SystemTime::now();
    let cache = impure_macro_file(path);
    if let Some(cur_stamp) = settled_extern_stamp(path, started)
        && let Some(code) = read_v1_stamp_code(&cache, &cur_stamp, true)
    {
        match code.as_str() {
            "0" => return DylibScan::Other,
            "1" => return DylibScan::Impure,
            "2" => return DylibScan::Pure,
            _ => {}
        }
    }
    if let Some(flag) = cached_impure_macro(path) {
        return if flag {
            DylibScan::Impure
        } else if is_proc_macro_dylib_fast(path) {
            DylibScan::Pure
        } else {
            DylibScan::Other
        };
    }
    let Ok((data, stamp)) = read_with_stamp(path) else {
        return DylibScan::Other;
    };
    let sha = hash::hex_of(&data);
    let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&data);
    let (scan, code) = if !is_pm {
        (DylibScan::Other, "0")
    } else if crate::macro_scan::dylib_is_impure(&data) {
        (DylibScan::Impure, "1")
    } else {
        (DylibScan::Pure, "2")
    };
    if let Some(st) = stamp {
        let _ = write_artifact_record(&cache, &format!("1\t{code}\t{sha}\t{st}\n"));
    }
    scan
}

/// Checks whether a proc-macro dylib has impure capabilities via static binary
/// inspection.
fn dylib_is_impure_cached(path: &Path) -> bool {
    scan_dylib_cached(path) == DylibScan::Impure
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SideEffectStamp {
    len: u64,
    mtime_nanos: u128,
    #[cfg(unix)]
    ctime_nanos: i128,
    #[cfg(unix)]
    ino: u64,
}

impl SideEffectStamp {
    fn from_metadata(md: &fs::Metadata) -> Self {
        let mtime_nanos = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let ctime_nanos = (md.ctime() as i128) * 1_000_000_000 + (md.ctime_nsec() as i128);
            Self { len: md.len(), mtime_nanos, ctime_nanos, ino: md.ino() }
        }
        #[cfg(not(unix))]
        {
            Self { len: md.len(), mtime_nanos }
        }
    }
}

const MAX_TARGET_SIDE_EFFECT_ENTRIES: usize = 4096;
const MAX_TARGET_SIDE_EFFECT_DEPTH: usize = 6;

struct TargetFileScan {
    files: HashMap<PathBuf, SideEffectStamp>,
    truncated: bool,
}

/// Before/after snapshot of non-Cargo `target/` subdirs on misses with direct proc-macro `--extern`s.
struct SideEffectSnapshot {
    target_dir: PathBuf,
    out_dir: PathBuf,
    target_files: HashMap<PathBuf, SideEffectStamp>,
}

fn is_standard_cargo_target_entry(name: &OsStr, path: &Path, out_dir: &Path) -> bool {
    if out_dir.starts_with(path) {
        return true;
    }
    if let Some(s) = name.to_str()
        && (matches!(
            s,
            "debug" | "release" | "doc" | "package" | "tmp" | "CACHEDIR.TAG" | ".rustc_info.json"
                | ".cargo-lock" | ".cargo-build-lock" | "cargo-timings" | "rls" | ".forge-ids"
        ) || s.starts_with("flycheck")
            || s.starts_with(".forge-")
            || s.starts_with(".rustc"))
    {
        return true;
    }
    let is_profile = |p: &Path| {
        p.join(".fingerprint").is_dir()
            || p.join("deps").is_dir()
            || p.join(".cargo-lock").is_file()
            || p.join(".cargo-build-lock").is_file()
    };
    if path.is_dir() {
        if is_profile(path) {
            return true;
        }
        if let Ok(rd) = fs::read_dir(path) {
            for entry in rd.flatten().take(16) {
                let child = entry.path();
                if child.is_dir() && is_profile(&child) {
                    return true;
                }
            }
        }
    }
    false
}

fn walk_target_side_effect_dir(
    root: &Path,
    max_depth: usize,
    max_entries: usize,
    out: &mut HashMap<PathBuf, SideEffectStamp>,
    truncated: &mut bool,
) {
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if *truncated || depth > max_depth {
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let name = entry.file_name();
            if let Some(s) = name.to_str()
                && matches!(s, ".git" | ".forge-ids")
            {
                continue;
            }
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if md.is_dir() {
                if depth < max_depth {
                    stack.push((path, depth + 1));
                }
            } else if md.is_file() {
                if out.len() >= max_entries {
                    *truncated = true;
                    return;
                }
                out.insert(path, SideEffectStamp::from_metadata(&md));
            }
        }
    }
}

fn scan_non_cargo_target_files(target_dir: &Path, out_dir: &Path, max_entries: usize) -> TargetFileScan {
    let mut files = HashMap::new();
    let mut truncated = false;
    let Ok(rd) = fs::read_dir(target_dir) else {
        return TargetFileScan { files, truncated };
    };
    for entry in rd.flatten() {
        if truncated {
            break;
        }
        let path = entry.path();
        if is_standard_cargo_target_entry(&entry.file_name(), &path, out_dir) {
            continue;
        }
        let Ok(md) = fs::symlink_metadata(&path) else { continue };
        if md.is_dir() {
            walk_target_side_effect_dir(&path, MAX_TARGET_SIDE_EFFECT_DEPTH, max_entries, &mut files, &mut truncated);
        } else if md.is_file() {
            if files.len() >= max_entries {
                truncated = true;
                break;
            }
            files.insert(path, SideEffectStamp::from_metadata(&md));
        }
    }
    TargetFileScan { files, truncated }
}

pub(crate) fn is_proc_macro_dylib_fast(path: &Path) -> bool {
    let started = SystemTime::now();
    if let Some(cur_stamp) = settled_extern_stamp(path, started) {
        if let Some(flag) = read_v1_stamp_code(&proc_macro_marker_file(path), &cur_stamp, false) {
            match flag.as_str() {
                "0" => return false,
                "1" => return true,
                _ => {}
            }
        }
        if let Some(code) = read_v1_stamp_code(&impure_macro_file(path), &cur_stamp, true) {
            match code.as_str() {
                "0" => return false,
                "1" | "2" => return true,
                _ => {}
            }
        }
    }
    let Ok((data, stamp)) = read_with_stamp(path) else { return false };
    let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&data);
    write_proc_macro_marker(path, is_pm, stamp.as_deref());
    is_pm
}

impl SideEffectSnapshot {
    fn capture(inv: &Invocation, target_dir: &Path) -> Option<Self> {
        let has_direct_pm = inv.externs.iter().any(|e| {
            e.path
                .map(Path::new)
                .is_some_and(|p| is_dylib_path(p) && is_proc_macro_dylib_fast(p))
        });
        if !has_direct_pm {
            return None;
        }
        let before = scan_non_cargo_target_files(target_dir, inv.out_dir, MAX_TARGET_SIDE_EFFECT_ENTRIES);
        if before.truncated {
            // Avoid cap-shift false positives if non-Cargo target/ subdirs
            // already hold more than MAX_TARGET_SIDE_EFFECT_ENTRIES files.
            return None;
        }
        Some(Self {
            target_dir: target_dir.to_path_buf(),
            out_dir: inv.out_dir.to_path_buf(),
            target_files: before.files,
        })
    }

    fn detect_mutations(&self) -> bool {
        let after = scan_non_cargo_target_files(&self.target_dir, &self.out_dir, MAX_TARGET_SIDE_EFFECT_ENTRIES);
        if after.truncated {
            // `before` was complete (<= MAX_TARGET_SIDE_EFFECT_ENTRIES), so
            // overflow on `after` proves new files were created.
            return true;
        }
        after
            .files
            .into_iter()
            .any(|(path, stamp)| self.target_files.get(&path) != Some(&stamp))
    }
}

/// Unlinks read-only (`0444`/`0555`) or shared hardlinked outputs before invoking `rustc`.
fn unlink_readonly_or_shared_outputs(out_dir: &Path, stem: &str) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let Ok(rd) = fs::read_dir(out_dir) else { return };
        for entry in rd.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let rest = name
                .strip_prefix("lib")
                .and_then(|n| n.strip_prefix(stem))
                .or_else(|| name.strip_prefix(stem));
            if !rest.is_some_and(|r| r.is_empty() || r.starts_with('.')) || name.contains(".forge-tmp-") {
                continue;
            }
            let path = entry.path();
            if let Ok(md) = fs::symlink_metadata(&path)
                && md.is_file()
                && (md.nlink() > 1 || (md.permissions().mode() & 0o222) == 0)
            {
                let _ = fs::remove_file(&path);
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (out_dir, stem);
    }
}

#[cfg(unix)]
fn max_extern_mtime(externs: &[Extern<'_>]) -> Option<SystemTime> {
    let mut max_ts: Option<SystemTime> = None;
    let mut observe = |path: &Path| {
        if let Ok(ts) = fs::metadata(path).and_then(|md| md.modified()) {
            max_ts = Some(max_ts.map_or(ts, |prev| prev.max(ts)));
        }
    };
    for e in externs {
        let Some(raw) = e.path else { continue };
        let p = Path::new(raw);
        observe(p);
        if is_ext(p, "rlib") {
            observe(&p.with_extension("rmeta"));
        }
    }
    max_ts
}

fn dylib_reads_manifest(path: &Path) -> bool {
    let started = SystemTime::now();
    let cache = manifest_reader_file(path);
    if let Some(cur_stamp) = settled_extern_stamp(path, started)
        && let Some(flag) = read_v1_stamp_code(&cache, &cur_stamp, false)
    {
        match flag.as_str() {
            "0" => return false,
            "1" => return true,
            _ => {}
        }
    }
    if let Some(flag) = cached_manifest_reader(path) {
        return flag;
    }
    let Ok((data, stamp)) = read_with_stamp(path) else {
        return true;
    };
    let reads = contains(&data, b"CARGO_MANIFEST_");
    if let Some(st) = stamp {
        let _ = write_artifact_record(&cache, &format!("1\t{}\t{st}\n", reads as u8));
    }
    reads
}

fn stamp(md: &fs::Metadata) -> String {
    let mtime = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{}\t{mtime}", md.len())
}

pub(crate) fn write_artifact_record(path: &Path, text: &str) -> io::Result<()> {
    store::write_file_atomic(path, text.as_bytes())
}

pub(crate) fn extern_stamp(md: &fs::Metadata) -> Option<String> {
    #[cfg(unix)]
    {
        store::FileIdentity::from_metadata(md).map(|id| id.stamp_string())
    }
    #[cfg(not(unix))]
    {
        let _ = md;
        None
    }
}

fn extern_stamp_path_with_metadata(path: &Path, md: &fs::Metadata) -> Option<String> {
    store::FileIdentity::from_path_with_metadata(path, md).map(|id| id.stamp_string())
}

fn settled_extern_stamp(path: &Path, at: SystemTime) -> Option<String> {
    let id = store::FileIdentity::from_path(path)?;
    id.settled(at).then(|| id.stamp_string())
}

fn settled_extern_stamp_with_metadata(path: &Path, md: &fs::Metadata, at: SystemTime) -> Option<String> {
    let id = store::FileIdentity::from_path_with_metadata(path, md)?;
    id.settled(at).then(|| id.stamp_string())
}

pub(crate) fn read_with_stamp(path: &Path) -> io::Result<(Vec<u8>, Option<String>)> {
    let (data, stamp, _) = read_with_stamp_and_metadata(path)?;
    Ok((data, stamp))
}

fn read_with_stamp_and_metadata(path: &Path) -> io::Result<(Vec<u8>, Option<String>, Option<fs::Metadata>)> {
    let mut file = fs::File::open(path)?;
    let md = file.metadata()?;
    #[cfg(unix)]
    let id_before = store::FileIdentity::from_metadata(&md);
    #[cfg(not(unix))]
    let id_before = store::FileIdentity::from_file(&file);
    let mut data = Vec::with_capacity(md.len() as usize);
    file.read_to_end(&mut data)?;
    let stamp = id_before
        .filter(|id| data.len() as u64 == id.len && store::FileIdentity::from_path(path) == Some(*id))
        .map(|id| id.stamp_string());
    #[cfg(unix)]
    let expected_md = (stamp.is_some()
        && md.is_file()
        && fs::symlink_metadata(path).is_ok_and(|now| now.is_file() && extern_stamp(&now) == stamp))
        .then_some(md);
    #[cfg(not(unix))]
    let expected_md = None;
    Ok((data, stamp, expected_md))
}

fn write_id_with_stamp(artifact: &Path, k1: &str, sha: &str, complete: bool, stamp: Option<&str>) {
    if artifact.extension().is_some_and(|ext| ext == "forge-lto") {
        return;
    }
    let record = match stamp {
        Some(st) => format!("3\t{sha}\t{k1}\t{}\t{st}\n", complete as u8),
        None => format!("2\t{sha}\t{k1}\t{}\n", complete as u8),
    };
    let _ = write_artifact_record(&id_file(artifact), &record);
}

fn write_warm_incr_id_with_stamp(artifact: &Path, stamp: Option<&str>) {
    if artifact.extension().is_some_and(|ext| ext == "forge-lto") {
        return;
    }
    let record = match stamp {
        Some(st) => format!("v4\t-\t-\t0\t{st}\n"),
        None => "v4\t-\t-\t0\n".to_string(),
    };
    let _ = write_artifact_record(&id_file(artifact), &record);
}

thread_local! {
    static EXTERN_HASH_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LAST_OUTPUT_HASH_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn reset_hash_counts() {
    EXTERN_HASH_COUNT.with(|c| c.set(0));
    LAST_OUTPUT_HASH_COUNT.with(|c| c.set(0));
}

fn take_extern_hash_count() -> usize { EXTERN_HASH_COUNT.with(|c| c.replace(0)) }
fn set_last_output_hash_count(n: usize) { LAST_OUTPUT_HASH_COUNT.with(|c| c.set(n)); }
fn last_output_hash_count() -> usize { LAST_OUTPUT_HASH_COUNT.with(|c| c.get()) }

fn log_hash_stats(ctx: &Ctx, inv: &Invocation, output_hashes: usize, extern_hashes: usize) {
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        session_log(ctx, "hash", inv, 0, 0, &format!("outputs={output_hashes} externs={extern_hashes}"));
    }
}

pub(crate) fn extern_id(artifact: &Path) -> (String, bool) {
    let started = SystemTime::now();
    let id_text = fs::read_to_string(id_file(artifact)).ok();
    if let Some(trimmed) = id_text.as_deref().map(str::trim_end) {
        if let Some(rest) = trimmed.strip_prefix("3\t") {
            let mut parts = rest.split('\t');
            if let (Some(recorded), Some(k1), Some(complete), Some(recorded_stamp), None) =
                (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
                && settled_extern_stamp(artifact, started).as_deref() == Some(recorded_stamp)
            {
                return (unit_id(k1, recorded), complete == "1");
            }
        } else if trimmed.starts_with("v4\t") {
            EXTERN_HASH_COUNT.with(|c| c.set(c.get() + 1));
            let Some(sha) = file_sha(artifact) else { return ("missing".into(), false) };
            return (format!("raw:{sha}"), false);
        }
    }
    EXTERN_HASH_COUNT.with(|c| c.set(c.get() + 1));
    let Some(sha) = file_sha(artifact) else { return ("missing".into(), false) };
    if let Some(rest) = id_text.as_deref().map(str::trim_end).and_then(|t| t.strip_prefix("3\t").or_else(|| t.strip_prefix("2\t"))) {
        let mut parts = rest.split('\t');
        if let (Some(recorded), Some(k1), Some(complete)) = (parts.next(), parts.next(), parts.next()) && recorded == sha {
            return (unit_id(k1, &sha), complete == "1");
        }
    }
    (format!("raw:{sha}"), false)
}

fn unit_id(k1: &str, content_sha: &str) -> String {
    let mut h = Hasher::derive_key("forge store v2 unit id");
    h.field(k1);
    h.field(content_sha);
    h.hex()
}

type Level1Key = (String, bool, Option<&'static str>, Option<BuildScriptInputs>);

fn level1_key(
    ctx: &Ctx,
    inv: &Invocation,
    cwd: &str,
    paths: &Paths,
    env: &BTreeMap<String, String>,
    extra: &[String],
    uses_forge: bool,
) -> Level1Key {
    key_with_items(ctx, inv, cwd, paths, env, extra, uses_forge, None)
}

#[allow(clippy::too_many_arguments)]
fn key_with_items(
    ctx: &Ctx,
    inv: &Invocation,
    cwd: &str,
    paths: &Paths,
    env: &BTreeMap<String, String>,
    extra: &[String],
    uses_forge: bool,
    items: Option<&mut Vec<explain::Item>>,
) -> Level1Key {
    struct KeyHasher {
        inner: Hasher,
        trace: Option<String>,
    }
    impl KeyHasher {
        fn field(&mut self, data: impl AsRef<[u8]>) {
            let data = data.as_ref();
            if let Some(t) = &mut self.trace {
                t.push_str(&String::from_utf8_lossy(data));
                t.push('\n');
            }
            self.inner.field(data);
        }
        fn hex(self) -> String { self.inner.hex() }
    }
    let explain = items.is_some();
    let mut h = KeyHasher { inner: Hasher::derive_key("forge store v2 unit"), trace: explain.then(String::new) };
    let (mut complete, mut uncacheable) = (true, None);
    let hash_inputs = |h: &mut KeyHasher, uncacheable: &mut Option<&'static str>, digest: Option<String>| match digest {
        Some(d) => h.field(d),
        None => *uncacheable = Some("untracked build input"),
    };
    let memo = ctx.session.as_deref().map(memo_dir);
    let hash_search_dir = |h: &mut KeyHasher, uncacheable: &mut Option<&'static str>, dir: &Path, native: bool| {
        match search_dir_state(dir, paths, inv, memo.as_deref(), native) {
            Some((digest, true)) => h.field(digest),
            Some((digest, false)) => {
                h.field(digest);
                *uncacheable = Some("untracked build input");
            }
            None => *uncacheable = Some("untracked build input"),
        }
    };
    let mut starts: Vec<((&'static str, String, String), usize)> = Vec::new();
    let mut input = |h: &KeyHasher, what: &dyn Fn() -> (&'static str, String, String)| {
        if explain {
            starts.push((what(), h.trace.as_ref().map_or(0, String::len)));
        }
    };
    let named = |dim, key: &str| (dim, key.to_owned(), String::new());
    let section = || ("", String::new(), String::new());
    input(&h, &|| (explain::RUSTC.0, explain::RUSTC.1.into(), ctx.rustc_version_digest.clone()));
    h.field(&ctx.rustc_id);
    input(&h, &|| ("backend", "backend".into(), if uses_forge { "forge" } else { "llvm" }.into()));
    h.field(if uses_forge { ctx.backend_id.as_str() } else { "llvm" });
    if inv.is_link() && inv.has_explicit_linker() {
        input(&h, &|| named("linker and files", "explicit linker"));
        h.field("explicit-linker");
    }
    input(&h, &|| named("package directory", "rustc's directory"));
    h.field(paths.norm_workspace(cwd).as_bytes());
    #[derive(Clone, Copy)]
    enum LinkerNext { SearchDir, SkipDyld }
    let is_dyld_token = |s: &str| {
        ["@rpath", "@loader_path", "@executable_path"]
            .iter()
            .any(|p| s.strip_prefix(p).is_some_and(|rest| rest.is_empty() || rest.starts_with('/')))
    };
    let mut linker_next = None;
    input(&h, &section);
    h.field("args");
    for (flag, value) in &inv.hashed {
        input(&h, &|| explain_flag(flag, value));
        h.field(flag);
        h.field(if *flag == "input" { paths.norm_workspace(value) } else { paths.norm(value) }.as_bytes());
        if matches!(*flag, "-C" | "--codegen" | "-Z" | "--target") {
            let mut hash_argument = |arg: &str, linker: bool| {
                if linker && let Some(def) = msvc_definition_file(arg) {
                    linker_next = None;
                    hash_inputs(&mut h, &mut uncacheable, file_sha(&Path::new(cwd).join(def)));
                    return;
                }
                for file in mentioned_files(arg, Path::new(cwd)) {
                    hash_inputs(&mut h, &mut uncacheable, file_sha(&file));
                }
                if !linker || !inv.is_link() {
                    return;
                }
                let mut handle_token = |piece: &str| {
                    let search_dir = match linker_next.take() {
                        Some(LinkerNext::SearchDir) => Some(piece),
                        Some(LinkerNext::SkipDyld) => return,
                        None if piece == "-L" => {
                            linker_next = Some(LinkerNext::SearchDir);
                            return;
                        }
                        None => piece.strip_prefix("-L"),
                    };
                    if let Some(dir) = search_dir {
                        let dir = unquote(dir);
                        if !dir.is_empty() {
                            hash_search_dir(&mut h, &mut uncacheable, &Path::new(cwd).join(dir), true);
                        }
                    } else if matches!(piece, "-rpath" | "-install_name" | "-id") {
                        linker_next = Some(LinkerNext::SkipDyld);
                    } else if let Some(rsp) = piece.strip_prefix('@') && !is_dyld_token(piece) {
                        let rsp = unquote(rsp);
                        if !rsp.is_empty() {
                            let rsp = Path::new(cwd).join(rsp);
                            if rsp.is_file() && let Some(sha) = file_sha(&rsp) {
                                h.field(sha);
                            }
                            uncacheable = Some("untracked build input");
                        }
                    }
                };
                if let Some(wl) = arg.strip_prefix("-Wl,") {
                    for piece in wl.split(',') {
                        handle_token(piece);
                    }
                } else {
                    handle_token(arg);
                }
            };
            let (option, arg) = value.split_once('=').unwrap_or((value, ""));
            match (*flag, option) {
                ("-C" | "--codegen", "link-arg" | "link_arg") | ("-Z", "pre-link-arg" | "pre_link_arg") => hash_argument(arg, true),
                ("-C" | "--codegen", "link-args" | "link_args") | ("-Z", "pre-link-args" | "pre_link_args") => {
                    for arg in arg.split_whitespace() {
                        hash_argument(arg, true);
                    }
                }
                _ => hash_argument(value, false),
            }
        }
    }
    input(&h, &section);
    h.field("extra");
    for e in extra {
        input(&h, &|| explain_extra(e));
        h.field(paths.norm(e).as_bytes());
    }
    input(&h, &section);
    h.field("externs");
    for e in &inv.externs {
        input(&h, &|| named("dependencies", e.spec));
        h.field(e.spec);
        match &e.path {
            Some(p) => {
                let p = Path::new(p);
                let (id, ok) = extern_id(p);
                complete &= ok;
                h.field(p.file_name().unwrap_or_default().as_encoded_bytes());
                h.field(id);
            }
            None => h.field("-"),
        }
    }
    // Computed before search dirs so one tree pass also populates memo for `-L native=$OUT_DIR`.
    let build_out = if let Some(out) = env.get("OUT_DIR") {
        let script = if is_build_script_probe(inv, cwd, out, paths) {
            None
        } else {
            let manifest_dir = env.get("CARGO_MANIFEST_DIR").map(String::as_str);
            let Some(script) = build_script_inputs(Path::new(out), paths, manifest_dir, None) else {
                return (h.hex(), false, Some("untracked build input"), None);
            };
            Some(script)
        };
        let below_target = !paths.target_dir.is_empty()
            && out.strip_prefix(paths.target_dir.as_str()).is_some_and(|rest| rest.starts_with(std::path::is_separator));
        let state = if below_target { memoized_out_dir_state(out, memo.as_deref()) } else { memoized_tree_state(Path::new(out), memo.as_deref()) };
        Some((state, script))
    } else {
        None
    };
    input(&h, &section);
    h.field("search");
    for (kind, path) in &inv.search_dirs {
        input(&h, &|| named("native library dirs", &format!("-L {kind}")));
        h.field(kind);
        h.field(paths.norm(path).as_bytes());
        hash_search_dir(&mut h, &mut uncacheable, &Path::new(cwd).join(path), matches!(*kind, "native"));
    }
    input(&h, &section);
    h.field("env");
    for (k, v) in env {
        input(&h, &|| explain_env(k, v));
        h.field(k);
        if k == "OUT_DIR" && let Some((state, script)) = &build_out {
            match state.clone() {
                Some((digest, ok)) => {
                    h.field(digest);
                    if !ok {
                        uncacheable = Some("untracked build input");
                    }
                }
                None => uncacheable = Some("untracked build input"),
            }
            if let Some(script) = script {
                for field in &script.fields {
                    h.field(field);
                }
            } else {
                h.field("forge:build-script-probe");
            }
        } else if matches!(k.as_str(), "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH") {
            h.field(paths.norm_workspace(v).as_bytes());
        } else {
            h.field(paths.norm(v).as_bytes());
        }
    }
    let trace = h.trace.take();
    let key = h.hex();
    if let (Some(items), Some(trace)) = (items, &trace) {
        let ends = starts.iter().skip(1).map(|(_, start)| *start).chain([trace.len()]).collect::<Vec<_>>();
        for (((dim, key, shown), start), end) in starts.into_iter().zip(ends).filter(|(((dim, ..), _), _)| !dim.is_empty()) {
            let digest = hash::hex_of(&trace.as_bytes()[start..end])[..16].to_owned();
            items.push(explain::Item { dim, key, digest, shown });
        }
    }
    (key, complete && uncacheable.is_none(), uncacheable, build_out.and_then(|(_, script)| script))
}

fn explain_flag(flag: &str, value: &str) -> (&'static str, String, String) {
    let named = |dim, key: &str| (dim, key.to_owned(), String::new());
    let shown = |dim, key: &str, value: &str| (dim, key.to_owned(), if value.contains(['/', '\\']) { String::new() } else { value.to_owned() });
    let cfg = |dim, value: &str| named(dim, if value.contains(['/', '\\']) { value.split('=').next().unwrap_or("") } else { value });
    match flag {
        "input" => named("source path", "root source file"),
        "--target" => shown("target", flag, value),
        "--edition" => shown("edition", flag, value),
        "--crate-type" => shown("crate type", flag, value),
        "--test" => named("crate type", flag),
        "--emit" => shown("emit", flag, value),
        "--crate-name" => shown("crate name", flag, value),
        "--cfg" if value.starts_with("feature=") => cfg("features", value),
        "--cfg" => cfg("cfg", value),
        "--check-cfg" => named("check-cfg", flag),
        "-C" | "--codegen" => {
            let (name, setting) = value.split_once('=').unwrap_or((value, ""));
            let key = format!("-C {}", name.replace('_', "-"));
            match key.as_str() {
                "-C metadata" | "-C extra-filename" => named("metadata", &key),
                "-C opt-level" | "-C debuginfo" | "-C debug-assertions" | "-C overflow-checks" | "-C lto" | "-C codegen-units"
                | "-C panic" | "-C strip" | "-C embed-bitcode" | "-C split-debuginfo" | "-C force-frame-pointers" | "-C rpath" => {
                    shown("profile", &key, setting)
                }
                "-C link-arg" | "-C link-args" | "-C linker" | "-C profile-use" | "-C profile-generate" | "-C remark" => named("linker and files", &key),
                _ if key.starts_with("-C link") => shown("linker and files", &key, setting),
                _ => shown("codegen flags", &key, setting),
            }
        }
        "-Z" => {
            let (name, setting) = value.split_once('=').unwrap_or((value, ""));
            shown("unstable flags", &format!("-Z {}", name.replace('_', "-")), setting)
        }
        "-l" => shown("native libraries", flag, value),
        "-A" | "-W" | "-D" | "-F" | "--allow" | "--warn" | "--deny" | "--forbid" | "--force-warn" | "--cap-lints" => {
            named("lints", &format!("{flag} {value}"))
        }
        "--error-format" | "--json" => shown("message format", flag, value),
        "--remap-path-prefix" => named("path remapping", flag),
        "--sysroot" => named("sysroot", flag),
        "--env-set" => named("env", &format!("--env-set {}", value.split('=').next().unwrap_or(""))),
        _ => named("other flags", flag),
    }
}

fn explain_source(path: &str, manifest_dir: &str, paths: &Paths) -> String {
    let in_package = Path::new(path).strip_prefix(manifest_dir).ok().filter(|_| !manifest_dir.is_empty() && Path::new(path).is_absolute());
    if let Some(rest) = in_package.and_then(Path::to_str) {
        return rest.replace('\\', "/");
    }
    let spelled = paths.norm_workspace(path);
    if !Path::new(spelled.as_ref()).is_absolute() || spelled.starts_with(WORKSPACE_KEY) {
        return spelled.into_owned();
    }
    format!("external:{}", &hash::hex_of(path.as_bytes())[..16])
}

fn explain_extra(arg: &str) -> (&'static str, String, String) {
    if let Some(mapping) = arg.strip_prefix("--remap-path-prefix=") {
        return if mapping.contains("=/forge-out-dir/") {
            ("metadata", "OUT_DIR's path".into(), String::new())
        } else {
            ("path remapping", "--remap-path-prefix (Forge)".into(), String::new())
        };
    }
    if arg.starts_with("forge:") {
        return ("Forge settings", arg.to_owned(), String::new());
    }
    if arg.starts_with("clippy:") {
        return ("clippy", "clippy-driver and its configuration".into(), String::new());
    }
    let (key, setting) = arg.split_once('=').unwrap_or((arg, ""));
    let shown = if setting.contains(['/', '\\']) || key.contains("link-arg") { String::new() } else { setting.to_owned() };
    ("Forge settings", key.to_owned(), shown)
}

fn explain_env(name: &str, value: &str) -> (&'static str, String, String) {
    let (dim, shown) = match name {
        "OUT_DIR" => ("build script output", false),
        "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH" => ("package directory", false),
        "CARGO_PKG_VERSION" | "CARGO_PKG_NAME" | "CARGO_PRIMARY_PACKAGE" | "RUSTC_BOOTSTRAP" => ("env", true),
        _ if name.starts_with("CARGO_PKG_") => ("package metadata", false),
        _ if name.starts_with("CARGO_FEATURE_") => ("features", false),
        _ if name.starts_with("CARGO_CFG_") => ("target cfg", false),
        _ if name.starts_with("FORGE_") => ("Forge settings", !value.contains(['/', '\\'])),
        _ => ("env", false),
    };
    (dim, name.to_owned(), if shown { value.to_owned() } else { String::new() })
}

/// `f` applied to each of `items` on up to `workers` threads (none of its
/// own for one), the results in the order of the items. Once `stop` holds
/// for a result, the items not started yet are left out (None).
fn parallel_map<T: Send, R: Send>(
    items: Vec<T>,
    workers: usize,
    f: impl Fn(T) -> R + Sync,
    stop: impl Fn(&R) -> bool + Sync,
) -> Vec<Option<R>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    if workers <= 1 || items.len() <= 1 {
        let mut out = Vec::with_capacity(items.len());
        let mut stopped = false;
        for item in items {
            out.push((!stopped).then(|| f(item)));
            stopped = stopped || out.last().and_then(Option::as_ref).is_some_and(&stop);
        }
        return out;
    }
    let n = items.len();
    let items: Vec<Mutex<Option<T>>> = items.into_iter().map(|x| Mutex::new(Some(x))).collect();
    let (next, stopped) = (AtomicUsize::new(0), AtomicBool::new(false));
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..workers.min(n))
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    while !stopped.load(Ordering::Relaxed) {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(k).and_then(|m| m.lock().unwrap().take()) else { break };
                        let r = f(item);
                        if stop(&r) {
                            stopped.store(true, Ordering::Relaxed);
                        }
                        done.push((k, r));
                    }
                    done
                })
            })
            .collect();
        for t in threads {
            for (k, r) in t.join().unwrap() {
                out[k] = Some(r);
            }
        }
    });
    out
}

/// A tracked environment variable and its value (None: unset).
type EnvDep = (String, Option<String>);

/// Source files and tracked environment variables from a rustc dep-info
/// file.
fn parse_depinfo(text: &str) -> (Vec<Cow<'_, str>>, Vec<EnvDep>) {
    let (mut files, mut env) = (Vec::new(), Vec::new());
    for line in text.lines() {
        if let Some(dep) = line.strip_prefix("# env-dep:") {
            match dep.split_once('=') {
                Some((k, v)) => env.push((k.to_string(), Some(store::unesc(v)))),
                None => env.push((dep.to_string(), None)),
            }
        } else if let Some(file) = line.strip_suffix(':') {
            // rustc adds an empty rule for every source file.
            if !line.starts_with('#') && !file.is_empty() {
                files.push(replace_if_present(file, "\\ ", " "));
            }
        }
    }
    (files, env)
}

fn level2_key(k1: &str, inputs: &[(String, String)], env: &[(String, Option<String>)]) -> String {
    let mut h = Hasher::derive_key("forge store v2 level2");
    h.field(k1);
    for (path, sha) in inputs {
        h.field(path);
        h.field(sha);
    }
    h.field("env");
    for (k, v) in env {
        h.field(k);
        h.field(v.as_deref().unwrap_or("\0unset"));
    }
    h.hex()
}

struct HashedInput {
    sha: String,
    stamp: Option<String>,
    read_started: SystemTime,
    cargo_lint: Option<bool>,
    static_native_link: Option<bool>,
}

fn needs_static_native_link_check(inv: &Invocation<'_>, paths: &Paths) -> bool {
    let cwd = std::env::current_dir().unwrap_or_default();
    inv.search_dirs.iter().any(|(_, path)| {
        let p = cwd.join(path);
        !p.starts_with(&paths.target_dir) && is_system_lib_dir(&p)
    })
}

/// Did rustc, for the unit recorded in `m`, read exactly what is on disk
/// and in the environment now? `hashes` remembers the files already hashed:
/// a crate edited many times has many manifests under one `K1`, and a miss
/// reuses those digests when storing the new build.
fn inputs_match(
    m: &Manifest,
    paths: &Paths,
    clippy: bool,
    check_static_link: bool,
    var: impl Fn(&str) -> Option<String>,
    hashes: &mut HashMap<String, Option<HashedInput>>,
) -> bool {
    if !m.env.iter().all(|(k, v)| {
        let now = var(k);
        now.as_deref().map(|x| paths.norm(x)).as_deref() == v.as_deref()
    }) {
        return false;
    }
    // Check already-hashed files first so a mismatch bails without extra I/O.
    let mut missing: Vec<usize> = Vec::new();
    for (idx, (stored, sha)) in m.inputs.iter().enumerate() {
        if let Some(now) = hashes.get(stored) {
            if now.as_ref().map(|h| h.sha.as_str()) != Some(sha.as_str()) {
                return false;
            }
        } else {
            missing.push(idx);
        }
    }
    // Hashing pays for its threads from 16 files on; the first mismatch
    // stops the rest. Every file hashed is remembered for the next manifest.
    let workers = if missing.len() >= 16 { missing.len().div_ceil(8).min(4) } else { 1 };
    let hash = |idx: usize| {
        let (stored, expected) = &m.inputs[idx];
        let now = paths.resolve_input(stored).and_then(|p| {
            let read_started = SystemTime::now();
            let (data, stamp) = read_with_stamp(&p).ok()?;
            let sha = hash::hex_of(&data);
            let cargo_lint = clippy.then(|| names_cargo_lint(&data));
            let static_native_link = check_static_link.then(|| source_links_static_native(&data));
            Some(HashedInput { sha, stamp, read_started, cargo_lint, static_native_link })
        });
        let ok = now.as_ref().map(|h| h.sha.as_str()) == Some(expected.as_str());
        (stored, now, ok)
    };
    let mut all_ok = true;
    for (stored, now, ok) in parallel_map(missing, workers, hash, |&(_, _, ok)| !ok).into_iter().flatten() {
        all_ok &= ok;
        hashes.insert(stored.clone(), now);
    }
    all_ok
}

/// Where a unit whose stderr holds diagnostics is stored: `K1` and the
/// flags they were rendered with.
fn rendered_key(k1: &str, inv: &Invocation) -> String {
    let mut h = Hasher::derive_key("forge store v2 rendered");
    h.field(k1);
    for (flag, value) in &inv.rendering {
        h.field(flag);
        h.field(value);
    }
    h.hex()
}

/// Does stderr hold nothing but artifact notifications?
fn is_quiet(stderr: &str) -> bool {
    stderr.lines().all(|line| line.starts_with("{\"$message_type\":\"artifact\""))
}

/// The path in one of rustc's JSON artifact notifications.
fn reported_artifact(line: &str) -> Option<PathBuf> {
    if !line.contains("\"$message_type\":\"artifact\"") {
        return None;
    }
    json_string_field(line, "artifact").map(PathBuf::from)
}

/// The files, relative to `--out-dir`, rustc says it wrote (except the
/// dep-info). `None` if one is somewhere else. Without JSON messages there
/// are no notifications: the metadata is known by its name.
fn reported_outputs(inv: &Invocation, stderr: &str) -> Option<HashSet<String>> {
    let depinfo = format!("{}.d", inv.output_stem());
    let mut reported = HashSet::new();
    for path in stderr.lines().filter_map(reported_artifact) {
        let rel = path.strip_prefix(inv.out_dir).ok()?.to_str()?.replace(std::path::MAIN_SEPARATOR, "/");
        if rel != depinfo {
            reported.insert(rel);
        }
    }
    if inv.is_check() {
        reported.insert(format!("lib{}.rmeta", inv.output_stem()));
    }
    Some(reported)
}

fn json_string_field(line: &str, key: &str) -> Option<String> {
    let (_, value) = line.split_once(&format!("\"{key}\":"))?;
    match serde_json::Deserializer::from_str(value).into_iter::<serde_json::Value>().next()? {
        Ok(serde_json::Value::String(text)) => Some(text),
        _ => None,
    }
}

pub(crate) fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && memchr::memmem::find(hay, needle).is_some()
}

struct OutputFile {
    rel: String,
    path: PathBuf,
    exec: bool,
    #[cfg(any(windows, target_os = "linux"))]
    modified: SystemTime,
}

/// The files rustc wrote for this unit. Other units may share the directory,
/// so files are matched by name and timestamp. A file rustc reported is an
/// output whatever its timestamp: one that incremental compilation reuses
/// is a hard link to the file an earlier session wrote.
fn collect_outputs(inv: &Invocation<'_>, since: SystemTime, reported: &HashSet<String>, before: Option<&HashMap<PathBuf, SystemTime>>) -> io::Result<Vec<OutputFile>> {
    fn add(path: PathBuf, rel: String, since: SystemTime, reported: &HashSet<String>, before: Option<&HashMap<PathBuf, SystemTime>>, out: &mut Vec<OutputFile>) -> io::Result<()> {
        let md = fs::symlink_metadata(&path)?;
        if md.is_dir() {
            for e in fs::read_dir(&path)? {
                let e = e?;
                add(e.path(), format!("{rel}/{}", e.file_name().to_string_lossy()), since, reported, before, out)?;
            }
        } else if md.is_file() {
            let modified = md.modified()?;
            if modified >= since || reported.contains(&rel) || before.is_some_and(|files| files.get(&path) != Some(&modified)) {
                #[cfg(unix)]
                let exec = std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o111 != 0;
                #[cfg(windows)]
                let exec = false;
                out.push(OutputFile { rel, path, exec, #[cfg(any(windows, target_os = "linux"))] modified });
            }
        } else {
            return Err(io::Error::other("unsupported file type in rustc output"));
        }
        Ok(())
    }
    let stem = inv.output_stem();
    let depinfo = format!("{stem}.d");
    let mut out = Vec::new();
    for e in fs::read_dir(inv.out_dir)? {
        let e = e?;
        let name = e.file_name();
        let name = name.to_string_lossy();
        let rest = name.strip_prefix("lib").and_then(|n| n.strip_prefix(&stem)).or_else(|| name.strip_prefix(&stem));
        let ours = rest.is_some_and(|r| r.is_empty() || r.starts_with('.')) && !name.contains(".forge-tmp-");
        if ours && name != depinfo {
            add(e.path(), name.into_owned(), since, reported, before, &mut out)?;
        }
    }
    out.sort_unstable_by(|a, b| (&a.rel, &a.path).cmp(&(&b.rel, &b.path)));
    Ok(out)
}

fn session_log(ctx: &Ctx, kind: &str, inv: &Invocation, bytes: u64, ms: u64, detail: &str) {
    session_line(ctx, kind, inv.crate_name, bytes, ms, detail);
}

fn session_line(ctx: &Ctx, kind: &str, crate_name: &str, bytes: u64, ms: u64, detail: &str) {
    crate::timings::note(kind, detail);
    let Some(path) = &ctx.session else { return };
    if let Ok(mut f) = fs::File::options().create(!cfg!(windows)).append(true).open(path) {
        let _ = f.write_all(format!("{kind}\t{crate_name}\t{bytes}\t{ms}\t{detail}\n").as_bytes());
    }
}

/// Splits the wrapper's arguments into the compiler and the compiler's
/// arguments. The compiler is `rustc`, or the two programs of a
/// `RUSTC_WORKSPACE_WRAPPER` chain: `clippy-driver path/to/rustc` or
/// `<wrapper> path/to/rustc`.
fn split_compiler(args: &[String]) -> Option<(&[String], &[String])> {
    // The test clippy-driver itself makes to skip its first argument, also
    // kept for a bare `[clippy-driver, rustc]`.
    let clippy = args.len() > 1 && is_clippy_driver(&args[0]) && is_rustc_program(&args[1]);
    let wrapped = clippy || is_wrapper_invocation(args);
    (!args.is_empty()).then(|| args.split_at(1 + wrapped as usize))
}

/// Whether Cargo gives us a `RUSTC_WORKSPACE_WRAPPER` chain other than the
/// lone compiler: `<wrapper> <rustc> <args...>`. Any wrapper name qualifies
/// (even `rustc` at another path) as long as it differs from the compiler.
pub(crate) fn is_wrapper_invocation(args: &[String]) -> bool {
    args.len() >= 3
        && args[0] != args[1]
        && is_rustc_program(&args[1])
        && (args[2].starts_with('-') || args[2].starts_with('@'))
}

fn is_rustc_program(program: &str) -> bool {
    let name = Path::new(program).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) { name.eq_ignore_ascii_case("rustc.exe") } else { name == "rustc" }
}

fn is_clippy_driver(program: &str) -> bool {
    let name = Path::new(program).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) { name.eq_ignore_ascii_case("clippy-driver.exe") } else { name == "clippy-driver" }
}

/// A workspace wrapper other than clippy-driver is opaque: it can read any
/// file or environment variable and rewrite the compiler's arguments, so its
/// outputs must not enter the store.
fn opaque_wrapper(compiler: &[String]) -> bool {
    compiler.len() == 2 && !is_clippy_driver(&compiler[0])
}

/// Whether `rustc -vV` / `--print` answers may be cached. A wrapper can alter
/// them, so only a lone compiler is probed through the cache.
fn probe_cacheable(compiler: &[String]) -> bool {
    compiler.len() == 1 && !is_clippy_driver(&compiler[0])
}

/// Whether a lint flag or a source file can enable one of the lints that
/// read what no key covers: the `clippy::cargo` group runs `cargo metadata`
/// and looks at every manifest of the workspace and at the lockfile.
fn names_cargo_lint(text: &[u8]) -> bool {
    const LINTS: &[&str] = &["cargo", "multiple_crate_versions", "wildcard_dependencies", "negative_feature_names", "redundant_feature_names"];
    // Not a lexer: looking for a path at every `clippy` finds the ones in
    // strings and comments too, but a string that holds `/*` hides nothing.
    let text = String::from_utf8_lossy(text);
    text.match_indices("clippy").any(|(at, tool)| {
        let path = skip_trivia(&text[at + tool.len()..]).strip_prefix("::");
        path.map(skip_trivia).is_some_and(|name| {
            let name = name.strip_prefix("r#").unwrap_or(name);
            // `clippy::$lint` in a macro can be any lint. Lints have dashes
            // for underscores on a command line.
            name.starts_with('$') || LINTS.iter().any(|lint| {
                name.get(..lint.len()).is_some_and(|n| n.replace('-', "_") == *lint)
            })
        })
    })
}

/// `text` without the whitespace and Rust comments at its start.
fn skip_trivia(mut text: &str) -> &str {
    loop {
        text = text.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '\u{200e}' | '\u{200f}'));
        if text.starts_with("//") {
            text = text.find('\n').map_or("", |end| &text[end..]);
        } else if text.starts_with("/*") {
            text = skip_block_comment(text);
        } else {
            return text;
        }
    }
}

/// What follows the (nested) block comment at the start of `text`.
fn skip_block_comment(text: &str) -> &str {
    let bytes = text.as_bytes();
    let (mut at, mut depth) = (0, 0);
    while at < bytes.len() {
        at += match &bytes[at..] {
            [b'/', b'*', ..] => { depth += 1; 2 }
            [b'*', b'/', ..] => { depth -= 1; 2 }
            _ => 1,
        };
        if depth == 0 {
            return &text[at..];
        }
    }
    ""
}

/// The file that runs as `program`: its name in the first directory of
/// `PATH` that has it, unless it is a path already. (How Windows looks for
/// a bare name also depends on the parent process: `None`.)
fn resolve_program(program: &str, cwd: &Path, path: Option<OsString>) -> Option<PathBuf> {
    if Path::new(program).components().count() > 1 || program.contains(std::path::MAIN_SEPARATOR) {
        return Some(cwd.join(program));
    }
    #[cfg(unix)]
    return std::env::split_paths(&path?).map(|dir| cwd.join(dir).join(program)).find(|file| {
        fs::metadata(file).is_ok_and(|md| md.is_file() && std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o111 != 0)
    });
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// The canonical path and the hash of the driver at `path`. `None` for
/// rustup's proxy, which runs the driver of a toolchain it chooses.
fn driver_id(path: &Path) -> Option<(PathBuf, String)> {
    let real = path.canonicalize().ok()?;
    let data = fs::read(&real).ok()?;
    let sha = hash::hex_of(&data);
    // The proxy is a symbolic link, a hard link or a copy.
    let rustup = real.with_file_name(format!("rustup{}", std::env::consts::EXE_SUFFIX));
    let copy = || fs::metadata(&rustup).is_ok_and(|md| md.len() == data.len() as u64) && file_sha(&rustup).as_ref() == Some(&sha);
    (real != rustup && !copy()).then_some((real, sha))
}

/// What determines the output of a clippy-driver unit besides what the key
/// of a rustc unit holds: the driver, what it reads from the environment,
/// its configuration file and the package's manifest. An error names what
/// cannot be keyed.
fn clippy_key(driver: Option<&Path>, inv: &Invocation, cwd: &Path, env: impl Fn(&str) -> Option<OsString>) -> Result<String, &'static str> {
    const UNTRACKED: &str = "untracked clippy input";
    let mut h = Hasher::derive_key("forge store v2 clippy");
    // `rustc -vV` says nothing of a driver that was rebuilt or replaced.
    let (driver, sha) = driver.and_then(driver_id).ok_or("unknown clippy-driver")?;
    h.field(driver.as_os_str().as_encoded_bytes());
    h.field(sha);
    for name in ["CLIPPY_ARGS", "CLIPPY_CONF_DIR", "CLIPPY_DISABLE_DOCS_LINKS", "SYSROOT"] {
        h.field(name);
        match env(name) {
            Some(value) => {
                h.field("set");
                h.field(value.as_encoded_bytes());
            }
            None => h.field("unset"),
        }
    }
    let args = env("CLIPPY_ARGS").unwrap_or_default();
    // rustc reads more arguments from the file.
    if args.to_string_lossy().split("__CLIPPY_HACKERY__").any(|arg| arg.starts_with('@')) {
        return Err("response file in CLIPPY_ARGS");
    }
    if names_cargo_lint(args.as_encoded_bytes()) || inv.hashed.iter().any(|(_, value)| names_cargo_lint(value.as_bytes())) {
        return Err(CARGO_LINTS);
    }
    // Clippy names the file by its canonical path in what it prints.
    // Returns whether the file was read.
    let mut file = |path: PathBuf| {
        let Ok(path) = path.canonicalize() else { return Ok(false) };
        h.field(path.as_os_str().as_encoded_bytes());
        match fs::read(&path) {
            Ok(data) => {
                h.field(hash::hex_of(&data));
                Ok(true)
            }
            Err(e)
                if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::IsADirectory | io::ErrorKind::NotADirectory)
                    // Windows reports access denied when reading a directory.
                    || (e.kind() == io::ErrorKind::PermissionDenied && path.is_dir()) =>
            {
                h.field("not a file");
                Ok(false)
            }
            Err(_) => Err(UNTRACKED),
        }
    };
    // Clippy (`conf.rs`) takes the file of the nearest directory that has
    // one, from CLIPPY_CONF_DIR, or else the manifest's directory, up to
    // the root. It warns about a directory that has both.
    let manifest_dir = env("CARGO_MANIFEST_DIR").map(|dir| cwd.join(dir));
    let start = env("CLIPPY_CONF_DIR").map(|dir| cwd.join(dir)).or_else(|| manifest_dir.clone()).unwrap_or_else(|| cwd.to_owned());
    for dir in start.canonicalize().map_err(|_| UNTRACKED)?.ancestors() {
        let (dotted, plain) = (file(dir.join(".clippy.toml"))?, file(dir.join("clippy.toml"))?);
        if dotted || plain {
            break;
        }
    }
    // `lint_groups_priority` reads it. Cargo may keep the unit's flags.
    if let Some(dir) = manifest_dir {
        file(dir.join("Cargo.toml"))?;
    }
    Ok(h.hex())
}

/// Why a unit that can run the `clippy::cargo` lints is not stored.
const CARGO_LINTS: &str = "clippy::cargo lints read the whole workspace";

/// The longest command line Windows starts a process with is 32 767 UTF-16
/// units; this leaves room for any wrapper overhead.
const WINDOWS_COMMAND_LINE: usize = 30_000;

/// UTF-16 units `arg` takes on a Windows command line after Rust std's
/// `CommandLineToArgvW` quoting.
fn windows_quoted_utf16_len(arg: &str, force_quote: bool) -> usize {
    let quote = force_quote || arg.is_empty() || arg.bytes().any(|b| matches!(b, b' ' | b'\t' | b'"'));
    let base = arg.encode_utf16().count();
    if !quote {
        return base;
    }
    let mut extra = 2;
    let mut backslashes = 0usize;
    for b in arg.bytes() {
        match b {
            b'\\' => backslashes += 1,
            b'"' => {
                extra += backslashes + 1;
                backslashes = 0;
            }
            _ => backslashes = 0,
        }
    }
    base + extra + backslashes
}

/// UTF-16 length of the Windows command line for `compiler` followed by `args`.
fn windows_command_line_utf16_len(compiler: &[&str], args: &[&str]) -> usize {
    let mut total = 0usize;
    for (idx, &part) in compiler.iter().chain(args.iter()).enumerate() {
        if idx > 0 {
            total += 1;
        }
        total += windows_quoted_utf16_len(part, idx == 0);
    }
    total
}

fn long_args_file(compiler: &[&str], args: &[&str], limit: usize) -> Option<(crate::private_tmp::PrivateDir, String)> {
    if args.is_empty()
        || windows_command_line_utf16_len(compiler, args) <= limit
        || args.iter().any(|a| a.contains('\n') || a.ends_with('\r') || a.starts_with('@'))
    {
        return None;
    }
    let dir = crate::private_tmp::PrivateDir::new("rustc-args").ok()?;
    let mut text = String::new();
    for arg in args {
        text.push_str(arg);
        text.push('\n');
    }
    dir.create_file("args").ok()?.write_all(text.as_bytes()).ok()?;
    let at = format!("@{}", dir.path().join("args").to_str()?);
    Some((dir, at))
}

/// Builds the compiler `Command` (using an `@argfile` on Windows if over `WINDOWS_COMMAND_LINE`).
fn command(compiler: &[String], args: &[String], extra: &[String], sdkroot: Option<&str>, bootstrap: bool) -> (Command, Option<crate::private_tmp::PrivateDir>) {
    let mut cmd = Command::new(&compiler[0]);
    cmd.args(&compiler[1..]);
    let end = args.iter().position(|arg| arg == "--").unwrap_or(args.len());
    let all: Vec<&str> = args[..end].iter().chain(extra).chain(&args[end..]).map(String::as_str).collect();
    let compiler_parts: Vec<&str> = compiler.iter().map(String::as_str).collect();
    let file = match if cfg!(windows) { long_args_file(&compiler_parts, &all, WINDOWS_COMMAND_LINE) } else { None } {
        Some((dir, at)) => {
            cmd.arg(at);
            Some(dir)
        }
        None => {
            cmd.args(&all);
            None
        }
    };
    if bootstrap {
        debug_assert!(extra.iter().any(|a| a.starts_with("-Zcodegen-backend=")));
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    if let Some(sdk) = sdkroot {
        cmd.env("SDKROOT", sdk);
    }
    cmd.env_remove(LLVM_CODEGEN_ENV);
    if crate::timings::enabled() {
        cmd.env(crate::timings::ID_ENV, crate::timings::invocation_id());
    }
    crate::s3::strip_child_env(&mut cmd);
    (if std::env::var_os("__FORGE_CLAMP").is_some() { crate::power::clamped(&cmd) } else { cmd }, file)
}

fn msvc_object_dir_remap(inv: &Invocation, remap: bool) -> Option<String> {
    let out_dir = inv.out_dir.to_str()?;
    (remap && inv.effective_target().ends_with("-windows-msvc") && template_safe_path(out_dir))
        .then(|| format!("--remap-path-prefix={out_dir}=/forge-objects"))
}

fn checkout_remaps(inv: &Invocation, build_out: Option<&(String, String)>, workspace: bool, primary: bool, uses_forge: bool) -> [Option<String>; 2] {
    let remap = workspace || !primary;
    let generated = build_out.filter(|(real, _)| remap && template_safe_path(real));
    [
        msvc_object_dir_remap(inv, remap && !uses_forge && inv.has_debuginfo()),
        generated.map(|(real, mapped)| format!("--remap-path-prefix={real}={mapped}")),
    ]
}

fn local_session_reason(windows_host: bool, target: &str, portable: bool, mappings: &[Option<String>; 2]) -> Option<&'static str> {
    let [objects, generated] = mappings;
    if !portable {
        Some("store.incr_max_size is 0")
    } else if windows_host && !target.ends_with("-windows-msvc") {
        Some("on Windows, only MSVC targets have portable sessions")
    } else if objects.is_some() {
        Some("LLVM names its MSVC objects by their path in the target directory")
    } else if generated.is_some() {
        Some("the crate has a build script, and its OUT_DIR is in the target directory")
    } else {
        None
    }
}

pub(crate) fn codegen_options<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> impl Iterator<Item = (Cow<'a, str>, Option<&'a str>)> {
    args.filter(|(flag, _)| matches!(*flag, "-C" | "--codegen")).map(|(_, option)| {
        let (key, value) = option.split_once('=').map_or((option, None), |(key, value)| (key, Some(value)));
        let key = if key.contains('_') { Cow::Owned(key.replace('_', "-")) } else { Cow::Borrowed(key) };
        (key, value)
    })
}

fn has_linker_or_flavor<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).any(|(key, _)| matches!(key.as_ref(), "linker" | "linker-flavor"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MsvcLinker {
    Known,
    Custom,
    Foreign,
}

fn msvc_linker<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> MsvcLinker {
    let (mut linker, mut flavor) = (None, None);
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "linker" => linker = value,
            "linker-flavor" => flavor = value,
            _ => {}
        }
    }
    if flavor.is_some_and(|f| !matches!(f, "msvc" | "msvc-lld" | "lld-link")) {
        return MsvcLinker::Foreign;
    }
    let known = linker.is_none_or(|v| {
        let name = v.rsplit(['/', '\\']).next().unwrap_or(v).to_ascii_lowercase();
        matches!(name.rsplit_once('.').map_or(name.as_str(), |(stem, _)| stem), "link" | "lld-link" | "rust-lld")
    });
    if known { MsvcLinker::Known } else { MsvcLinker::Custom }
}

/// Reproducible MSVC link args for build scripts and proc-macros (`/DEBUG:NONE` or `/PDBALTPATH:%_PDB%`, plus `/Brepro`).
fn msvc_host_tool_link_args(inv: &Invocation) -> Vec<String> {
    let mut flags = Vec::with_capacity(2);
    if inv.strips_debuginfo() {
        flags.push("-Clink-arg=/DEBUG:NONE".to_string());
    } else if !linker_args(inv.hashed.iter().copied()).any(names_pdb_path) {
        flags.push("-Clink-arg=/PDBALTPATH:%_PDB%".to_string());
    }
    flags.push("-Clink-arg=/Brepro".to_string());
    flags
}

fn names_pdb_path(arg: &str) -> bool {
    const OPTION: &str = "pdbaltpath:";
    arg.strip_prefix(['/', '-']).and_then(|a| a.get(..OPTION.len())).is_some_and(|a| a.eq_ignore_ascii_case(OPTION))
}

fn has_explicit_linker<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).any(|(key, value)| match key.as_ref() {
        "linker" | "linker-flavor" => true,
        "linker-features" => value.is_some_and(|v| v.split(',').any(|feature| feature == "-lld")),
        _ => false,
    })
}

fn disables_self_contained_musl<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    const BULK: u8 = 1;
    const CRTO: u8 = 2;
    const LINKER: u8 = 4;
    const LIBC: u8 = 8;
    const UNWIND: u8 = 16;
    let (mut enable_static, mut disable_static, mut off) = (false, false, 0u8);
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "target-feature" => {
                for feature in value.unwrap_or_default().split(',') {
                    enable_static |= feature == "+crt-static";
                    disable_static |= feature == "-crt-static";
                }
            }
            "link-self-contained" => {
                for part in value.unwrap_or("yes").split(',') {
                    match part {
                        "no" | "n" | "off" => off = BULK,
                        "yes" | "y" | "on" => off = 0,
                        "-crto" | "-crt-objects" => off |= CRTO,
                        "+crto" | "+crt-objects" => off &= !CRTO,
                        "-linker" => off |= LINKER,
                        "+linker" => off &= !LINKER,
                        "-libc" => off |= LIBC,
                        "+libc" => off &= !LIBC,
                        "-unwind" => off |= UNWIND,
                        "+unwind" => off &= !UNWIND,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    (disable_static && !enable_static) || off != 0
}

const MUSL_LINKER_FLAGS: [&str; 2] = ["-Clinker=rust-lld", "-Clinker-flavor=ld.lld"];

fn cross_musl_linker(host: &str, target: &str, args: &[(&str, &str)]) -> bool {
    target.ends_with("-linux-musl")
        && target != host
        && !has_explicit_linker(args.iter().copied())
        && !disables_self_contained_musl(args.iter().copied())
}

fn default_cross_linker(ctx: &Ctx, inv: &Invocation, extra: &mut Vec<String>) -> bool {
    if !inv.is_link()
        || !inv.target.is_some_and(|target| LINUX_MUSL_TARGETS.contains(&target) && cross_musl_linker(&ctx.host, target, &inv.hashed))
    {
        return false;
    }
    extra.extend(MUSL_LINKER_FLAGS.map(str::to_owned));
    true
}

fn linker_args<'a>(args: impl Iterator<Item = (&'a str, &'a str)> + 'a) -> impl Iterator<Item = &'a str> + 'a {
    args.flat_map(|(flag, value)| {
        let (key, val) = value.split_once('=').map_or((value, ""), |(k, v)| (k, v));
        let single = match flag {
            "-C" | "--codegen" => same_flag_name(key, "link-arg"),
            "-Z" => same_flag_name(key, "pre-link-arg"),
            _ => false,
        };
        let multi = match flag {
            "-C" | "--codegen" => same_flag_name(key, "link-args"),
            "-Z" => same_flag_name(key, "pre-link-args"),
            _ => false,
        };
        let one = (single && !val.is_empty()).then_some(val);
        let many = multi.then(|| val.split_whitespace()).into_iter().flatten();
        one.into_iter().chain(many)
    })
}

/// Returns the link arg requesting a position-independent wasm link (`-shared`, `-pie`, `--experimental-pic`).
fn wasm_pic_link_arg<'a>(args: impl Iterator<Item = (&'a str, &'a str)> + 'a) -> Option<&'a str> {
    let pic = |arg: &str| matches!(arg.strip_prefix("--").or_else(|| arg.strip_prefix('-')), Some("shared" | "pie" | "experimental-pic"));
    linker_args(args).find(|arg| match arg.strip_prefix("-Wl,") {
        Some(list) => list.split(',').any(pic),
        None => pic(arg),
    })
}

fn has_explicit_linux_gnu_linker(args: &[(&str, &str)]) -> bool {
    if has_explicit_linker(args.iter().copied()) {
        return true;
    }
    let mut self_contained_linker_off = false;
    for (flag, value) in args {
        let (key, val) = value.split_once('=').map_or((*value, None), |(k, v)| (k, Some(v)));
        if *flag == "-Z" && same_flag_name(key, "gcc-ld") {
            return true;
        }
        if matches!(*flag, "-C" | "--codegen") && same_flag_name(key, "link-self-contained") {
            for part in val.unwrap_or("yes").split(',') {
                match part {
                    "no" | "n" | "off" | "-linker" => self_contained_linker_off = true,
                    "yes" | "y" | "on" | "+linker" => self_contained_linker_off = false,
                    _ => {}
                }
            }
        }
    }
    self_contained_linker_off
        || args.iter().any(|(flag, _)| *flag == "-fuse-ld" || flag.starts_with("-fuse-ld="))
        || linker_args(args.iter().copied()).any(|arg| {
            arg == "-fuse-ld" || arg.starts_with("-fuse-ld=") || arg == "--ld-path" || arg.starts_with("--ld-path=") || arg.starts_with("-B")
        })
}

fn has_explicit_linker_features(args: &[(&str, &str)]) -> bool {
    codegen_options(args.iter().copied()).any(|(key, _)| key == "linker-features")
}

pub(crate) fn rustc_sysroot<'a>(ctx: &'a Ctx, inv: &'a Invocation, rustc: Option<&'a str>) -> Option<&'a Path> {
    if let Some((_, dir)) = inv.hashed.iter().rev().find(|(flag, _)| *flag == "--sysroot") {
        return Some(Path::new(dir));
    }
    ctx.sysroot.as_deref().or_else(|| rustc.and_then(|r| Path::new(r).parent().and_then(Path::parent)))
}

pub(crate) fn bundled_linux_lld_path(sysroot: &Path, target: &str) -> Option<PathBuf> {
    let ld_lld = sysroot.join("lib").join("rustlib").join(target).join("bin").join("gcc-ld").join("ld.lld");
    ld_lld.is_file().then_some(ld_lld)
}

pub(crate) fn bundled_windows_rust_lld_path(sysroot: &Path, target: &str) -> Option<PathBuf> {
    let bin = sysroot.join("lib").join("rustlib").join(target).join("bin");
    ["rust-lld.exe", "rust-lld"].into_iter().map(|n| bin.join(n)).find(|p| p.is_file())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkerFallbackSpec {
    primary_name: &'static str,
    fallback_name: &'static str,
    primary_flags: Vec<String>,
    fallback_flags: Vec<String>,
    primary_tag: String,
    fallback_tag: Option<&'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkerFallback {
    spec: LinkerFallbackSpec,
    marker_path: PathBuf,
}

impl LinkerFallbackSpec {
    fn with_marker(self, marker_path: PathBuf) -> LinkerFallback {
        LinkerFallback { spec: self, marker_path }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkerSelection {
    flags: Vec<String>,
    tag: String,
    fallback: Option<LinkerFallbackSpec>,
}

const LINKER_FALLBACK_PREFIX: &str = "linker-fallback-";
const LINKER_FALLBACK_TTL: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 3600);
const MAX_LINKER_FALLBACK_ENTRIES: usize = 256;

fn linker_fallback_marker_path(cache_dir: &Path, ctx: &Ctx, inv: &Invocation, primary_tag: &str) -> PathBuf {
    let mut h = Hasher::derive_key("forge linker fallback unit v1");
    h.field(&ctx.rustc_id);
    h.field(&ctx.host);
    h.field(inv.effective_target());
    h.field(inv.crate_name);
    for ty in &inv.crate_types {
        h.field(ty);
    }
    if inv.crate_name.starts_with("build_script_") {
        h.field(inv.extra_filename);
    }
    h.field(primary_tag);
    cache_dir.join(format!("{LINKER_FALLBACK_PREFIX}{}", &h.hex()[..24]))
}

fn has_fresh_linker_fallback_marker(path: &Path) -> bool {
    let Ok(md) = fs::metadata(path) else { return false };
    if !md.is_file() {
        return false;
    }
    if md.modified().ok().and_then(|t| SystemTime::now().duration_since(t).ok()).is_some_and(|age| age > LINKER_FALLBACK_TTL) {
        let _ = fs::remove_file(path);
        return false;
    }
    true
}

fn write_linker_fallback_marker(path: &Path, note: &str) {
    let Some(dir) = path.parent() else { return };
    if store::create_private_dir_all(dir).is_err() {
        return;
    }
    let Some(name) = path.file_name().and_then(OsStr::to_str) else { return };
    let tmp = dir.join(format!("{name}.tmp-{}", std::process::id()));
    if fs::write(&tmp, note.as_bytes()).is_ok() {
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
        prune_linker_fallback_cache(dir);
    }
}

fn prune_linker_fallback_cache(cache_dir: &Path) {
    let Ok(entries) = fs::read_dir(cache_dir) else { return };
    let now = SystemTime::now();
    let mut kept: Vec<(PathBuf, SystemTime)> = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        if !file_name.to_str().is_some_and(|n| n.starts_with(LINKER_FALLBACK_PREFIX) && !n.contains(".tmp-")) {
            continue;
        }
        let path = entry.path();
        let Ok(md) = entry.metadata() else { continue };
        if !md.is_file() {
            continue;
        }
        let mtime = md.modified().unwrap_or(UNIX_EPOCH);
        if now.duration_since(mtime).is_ok_and(|age| age > LINKER_FALLBACK_TTL) {
            let _ = fs::remove_file(&path);
        } else {
            kept.push((path, mtime));
        }
    }
    if kept.len() > MAX_LINKER_FALLBACK_ENTRIES {
        kept.sort_by_key(|(_, mtime)| *mtime);
        let drop_n = kept.len() - MAX_LINKER_FALLBACK_ENTRIES;
        for (path, _) in kept.into_iter().take(drop_n) {
            let _ = fs::remove_file(path);
        }
    }
}

fn bundled_linux_gnu_lld_flags(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>, target: &str) -> Option<Vec<String>> {
    let dir = bundled_linux_lld_path(rustc_sysroot(ctx, inv, rustc)?, target)?.parent()?.to_str()?.to_owned();
    Some(vec![format!("-Clink-arg=-B{dir}"), "-Clink-arg=-fuse-ld=lld".to_string()])
}

fn select_linux_gnu_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>) -> Option<LinkerSelection> {
    if !inv.is_link() {
        return None;
    }
    let target = inv.target.unwrap_or(ctx.host.as_str());
    if target != ctx.host || !target.ends_with("-unknown-linux-gnu") || has_explicit_linux_gnu_linker(&inv.hashed) {
        return None;
    }
    let can_disable_rustc_lld = target == "x86_64-unknown-linux-gnu" && !has_explicit_linker_features(&inv.hashed);
    let no_lld_sel = || {
        can_disable_rustc_lld.then(|| LinkerSelection {
            flags: vec!["-Clinker-features=-lld".to_string()],
            tag: "forge:linux-no-lld".to_string(),
            fallback: None,
        })
    };
    match &ctx.linker {
        ForgeLinker::External { kind, shim_dir, version, disable_rustc_lld } => {
            if shim_dir.join("ld").exists() && let Some(dir) = shim_dir.to_str() {
                let mut flags = Vec::with_capacity(2);
                if *disable_rustc_lld && can_disable_rustc_lld {
                    flags.push("-Clinker-features=-lld".to_string());
                }
                flags.push(format!("-Clink-arg=-B{dir}"));
                let tag = format!("forge:linux-linker={}:{version}", kind.as_str());
                let (fallback_name, fallback_flags, fallback_tag) = match bundled_linux_gnu_lld_flags(ctx, inv, rustc, target) {
                    Some(lld_flags) => ("rust-lld", lld_flags, Some("forge:linux-rust-lld")),
                    None => ("system linker", Vec::new(), None),
                };
                return Some(LinkerSelection {
                    fallback: Some(LinkerFallbackSpec {
                        primary_name: kind.as_str(),
                        fallback_name,
                        primary_flags: flags.clone(),
                        fallback_flags,
                        primary_tag: tag.clone(),
                        fallback_tag,
                    }),
                    flags,
                    tag,
                });
            }
        }
        ForgeLinker::System { disable_rustc_lld } => return disable_rustc_lld.then(no_lld_sel).flatten(),
        ForgeLinker::Default | ForgeLinker::Lld => {}
    }
    match ctx.no_lld {
        NoLld::SkipForge => return None,
        NoLld::DisableRustc => return no_lld_sel(),
        NoLld::Off => {}
    }
    Some(LinkerSelection {
        flags: bundled_linux_gnu_lld_flags(ctx, inv, rustc, target)?,
        tag: "forge:linux-rust-lld".to_string(),
        fallback: None,
    })
}

fn select_windows_msvc_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>) -> Option<LinkerSelection> {
    if ctx.linker != ForgeLinker::Lld || !inv.is_link() {
        return None;
    }
    let target = inv.target.unwrap_or(ctx.host.as_str());
    if target != ctx.host || !target.ends_with("-pc-windows-msvc") || has_explicit_linker(inv.hashed.iter().copied()) {
        return None;
    }
    bundled_windows_rust_lld_path(rustc_sysroot(ctx, inv, rustc)?, target)?;
    let flags = vec!["-Clinker=rust-lld".to_string()];
    let tag = "forge:windows-lld-link".to_string();
    Some(LinkerSelection {
        fallback: Some(LinkerFallbackSpec {
            primary_name: "lld-link",
            fallback_name: "link.exe",
            primary_flags: flags.clone(),
            fallback_flags: Vec::new(),
            primary_tag: tag.clone(),
            fallback_tag: None,
        }),
        flags,
        tag,
    })
}

/// Replaces custom Windows MSVC linkers with bundled `rust-lld` + reproducible flags for build scripts and proc-macros.
fn select_msvc_host_tool_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>, has_cargo_bin_name: bool) -> Option<LinkerSelection> {
    let system = matches!(ctx.linker, ForgeLinker::System { .. }) || (ctx.linker == ForgeLinker::Default && ctx.no_lld != NoLld::Off);
    if ctx.no_store || ctx.keep_host_linker || system || !inv.is_link() || !(inv.is_build_script(has_cargo_bin_name) || inv.is_proc_macro()) {
        return None;
    }
    let target = inv.target.unwrap_or(ctx.host.as_str());
    if target != ctx.host
        || !target.ends_with("-pc-windows-msvc")
        || msvc_linker(inv.hashed.iter().copied()) != MsvcLinker::Custom
        || has_explicit_linker_features(&inv.hashed)
    {
        return None;
    }
    bundled_windows_rust_lld_path(rustc_sysroot(ctx, inv, rustc)?, target)?;
    let mut flags = vec!["-Clinker=rust-lld".to_string()];
    if codegen_options(inv.hashed.iter().copied()).any(|(key, _)| key == "linker-flavor") {
        flags.push("-Clinker-flavor=lld-link".to_string());
    }
    flags.extend(msvc_host_tool_link_args(inv));
    let tag = "forge:windows-host-linker=rust-lld".to_string();
    Some(LinkerSelection {
        fallback: Some(LinkerFallbackSpec {
            primary_name: "rust-lld",
            fallback_name: "the configured linker",
            primary_flags: flags.clone(),
            fallback_flags: Vec::new(),
            primary_tag: tag.clone(),
            fallback_tag: None,
        }),
        flags,
        tag,
    })
}

fn select_host_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>) -> Option<LinkerSelection> {
    select_linux_gnu_linker(ctx, inv, rustc)
        .or_else(|| select_windows_msvc_linker(ctx, inv, rustc))
        .or_else(|| select_msvc_host_tool_linker(ctx, inv, rustc, std::env::var_os("CARGO_BIN_NAME").is_some()))
}

fn rustdoc_linker_flags<'a>(host: &str, mut args: impl Iterator<Item = &'a str>) -> &'static [&'static str] {
    let (mut target, mut test, mut codegen) = (None, false, Vec::new());
    while let Some(arg) = args.next() {
        match arg {
            "--" => break,
            "--test" => test = true,
            "--target" => target = args.next(),
            "--test-args" => { args.next(); }
            "-C" | "--codegen" => codegen.extend(args.next().map(|value| (arg, value))),
            _ => {
                if let Some(value) = arg.strip_prefix("--target=") {
                    target = Some(value);
                } else if let Some(value) = arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")) {
                    codegen.push(("-C", value));
                }
            }
        }
    }
    match target.filter(|_| test) {
        Some(WINDOWS_MSVC) if !host.split('-').any(|part| part == "windows") && !has_linker_or_flavor(codegen.iter().copied()) => &["-Clinker=rust-lld"],
        Some(target) if cross_musl_linker(host, target, &codegen) => &MUSL_LINKER_FLAGS,
        _ => &[],
    }
}

fn expand_rustdoc_argfiles(args: &[OsString]) -> Option<Vec<OsString>> {
    if !args.iter().any(|arg| arg.as_encoded_bytes().starts_with(b"@")) {
        return None;
    }
    let mut expanded = Vec::with_capacity(args.len());
    for arg in args {
        match arg.to_str().and_then(|arg| arg.strip_prefix('@')) {
            Some(path) => expanded.extend(fs::read_to_string(path).ok()?.lines().map(OsString::from)),
            None => expanded.push(arg.clone()),
        }
    }
    Some(expanded)
}

fn write_rustdoc_argfile(args: &[OsString]) -> io::Result<(crate::private_tmp::PrivateDir, OsString)> {
    let mut text = String::new();
    for arg in args {
        let Some(line) = arg.to_str().filter(|line| !line.contains('\n') && !line.ends_with('\r')) else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("argument `{}` is not one line", arg.to_string_lossy())));
        };
        text.push_str(line);
        text.push('\n');
    }
    let dir = crate::private_tmp::PrivateDir::new("rustdoc-args")?;
    dir.create_file("args")?.write_all(text.as_bytes())?;
    let mut arg = OsString::from("@");
    arg.push(dir.path().join("args"));
    Ok((dir, arg))
}

pub fn run_rustdoc(rustdoc: &OsStr, mut args: Vec<OsString>) -> i32 {
    let host = std::env::var("__FORGE_HOST").unwrap_or_else(|_| HOST_TARGET.to_owned());
    let bootstrap_disabled = rustc_bootstrap_disabled();
    let mut expanded = expand_rustdoc_argfiles(&args);
    let read = expanded.as_mut().unwrap_or(&mut args);
    let count = read.len();
    if let Some(flag) = std::env::var_os("__FORGE_RUSTDOC_BACKEND_FLAG") {
        if bootstrap_disabled {
            read.retain(|arg| arg != &flag);
        } else {
            crate::front::gate_doctest_backend(read, &flag, &host);
        }
    }
    let edited = read.len() != count;
    let extra = rustdoc_linker_flags(&host, read.iter().map(|arg| arg.to_str().unwrap_or_default()));
    let needs_bootstrap = !bootstrap_disabled
        && std::env::var_os("__FORGE_RUSTC_BOOTSTRAP").is_some()
        && read.iter().any(|a| a.to_str().is_some_and(|s| s.starts_with("-Zcodegen-backend=")));
    let argfile = match expanded {
        Some(expanded) if edited => match write_rustdoc_argfile(&expanded) {
            Ok(argfile) => Some(argfile),
            Err(e) => {
                eprintln!("forge: cannot write rustdoc's arguments to a file: {e}");
                return 1;
            }
        },
        _ => None,
    };
    let mut cmd = Command::new(rustdoc);
    cmd.args(extra);
    match &argfile {
        Some((_, arg)) => cmd.arg(arg),
        None => cmd.args(args),
    };
    cmd.env_remove("__FORGE_RUSTDOC")
        .env_remove("__FORGE_RUSTDOC_BACKEND_FLAG")
        .env_remove("__FORGE_RUSTC_BOOTSTRAP");
    if needs_bootstrap {
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    crate::s3::strip_child_env(&mut cmd);
    match crate::child::status(&mut cmd) {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run {}: {e}", Path::new(rustdoc).display());
            1
        }
    }
}

/// Applies non-keyed platform link fast paths (cross-MSVC `rust-lld`, reproducible MSVC host-tool
/// flags, macOS pre-resolved `cc`/`SDKROOT` from [`link_tools_file`] and `-Wl,-S`).
fn link_step(ctx: &Ctx, inv: &Invocation, args: &[String], extra: &mut Vec<String>) -> Option<String> {
    if !inv.is_link() {
        return None;
    }
    if !cfg!(windows) && inv.target == Some(WINDOWS_MSVC) {
        if !inv.has_explicit_linker() {
            extra.push("-Clinker=rust-lld".to_string());
        }
        return None;
    }
    let host_only = inv.crate_name.starts_with("build_script_") || inv.crate_types.contains(&"proc-macro");
    let strips = args.windows(2).any(|w| w[0] == "-C" && w[1] == "strip=debuginfo") || args.iter().any(|a| a == "-Cstrip=debuginfo");
    if inv.effective_target().ends_with("-windows-msvc") {
        let host_tool = inv.is_build_script(std::env::var_os("CARGO_BIN_NAME").is_some()) || inv.is_proc_macro();
        if host_tool && msvc_linker(inv.hashed.iter().copied()) == MsvcLinker::Known {
            extra.extend(msvc_host_tool_link_args(inv));
        }
        return None;
    }
    if !(cfg!(target_os = "macos") && inv.target.is_none_or(|t| t.ends_with("-apple-darwin"))) {
        return None;
    }
    if host_only && strips && macos_c_driver(inv).is_some() {
        extra.push("-Cstrip=none".to_string());
        extra.push("-Clink-arg=-Wl,-S".to_string());
    }
    let answers = fs::read_to_string(link_tools_file(ctx.session.as_deref()?)).ok()?;
    let mut answers = answers.lines().map(|l| Some(l.to_string()).filter(|l| l.starts_with('/')));
    let (cc, sdk) = (answers.next().flatten(), answers.next().flatten());
    if let (Some(cc), false) = (cc, has_explicit_linker(inv.hashed.iter().copied())) {
        extra.push(format!("-Clinker={cc}"));
    }
    sdk.filter(|_| std::env::var_os("SDKROOT").is_none())
}

fn macos_c_driver<'a>(inv: &Invocation<'a>) -> Option<&'a str> {
    if !cfg!(target_os = "macos") || !inv.effective_target().contains("-apple-") {
        return None;
    }
    let (mut linker, mut flavor) = ("cc", None);
    for (key, value) in codegen_options(inv.hashed.iter().copied()) {
        match key.as_ref() {
            "linker" => linker = value.unwrap_or_default(),
            "linker-flavor" => flavor = value,
            _ => {}
        }
    }
    let path = Path::new(linker);
    let name = path.file_name()?.to_str()?;
    if let Some(flavor) = flavor {
        return matches!(flavor, "darwin-cc" | "darwin-lld-cc" | "gcc").then_some(name);
    }
    let stem = forge::unversioned_linker_name(path.file_stem()?.to_str()?);
    let direct = matches!(stem, "ld" | "ld64" | "lld" | "rust-lld" | "lld-link" | "link" | "llvm-bitcode-linker") || stem.ends_with("-ld");
    (!direct).then_some(name)
}

fn macos_install_name(inv: &Invocation, no_store: bool) -> Option<String> {
    (inv.crate_types.contains(&"proc-macro") && !no_store && macos_c_driver(inv).is_some())
        .then(|| format!("-Clink-arg=-Wl,-install_name,@rpath/lib{}.dylib", inv.output_stem()))
}

/// Chooses macOS `-Wl,-oso_prefix` and optional K1 `forge:oso-rel=` tag for cacheable links.
fn macos_oso_prefix(
    inv: &Invocation,
    no_store: bool,
    target_dir: Option<&str>,
    workspace: Option<&Workspace>,
    cwd: &Path,
    rel_out_str: Option<&str>,
) -> Option<(String, Option<String>)> {
    if no_store || inv.uncacheable.is_some() || !inv.is_link() || forge::is_zig_driver(macos_c_driver(inv)?) {
        return None;
    }
    let t = target_dir?;
    let t_canon = fs::canonicalize(t).ok();
    let in_root = if let Some(ws) = workspace {
        t_canon
            .as_deref()
            .and_then(|tc| tc.strip_prefix(&ws.real).ok())
            .filter(|rel| !rel.as_os_str().is_empty())
            .and_then(|rel| rel.to_str())
            .map(|rel| (ws.cwd_is_root(cwd), ws.real.as_str(), rel))
    } else {
        let cwd_canon = cwd.canonicalize().ok();
        cwd_canon.as_deref().and_then(|cc| {
            let rel = t_canon.as_deref()?.strip_prefix(cc).ok()?;
            (!rel.as_os_str().is_empty()).then_some(rel)?.to_str().map(|rel| (true, "", rel))
        })
    };
    if let Some((at_root, root_real, rel_target)) = in_root {
        let flag = if at_root { "-Clink-arg=-Wl,-oso_prefix,.".to_string() } else { format!("-Clink-arg=-Wl,-oso_prefix,{root_real}/") };
        let key_tag = (!inv.strips_debuginfo()).then(|| format!("forge:oso-rel={}", rel_target.replace('\\', "/")));
        return Some((flag, key_tag));
    }
    let oso_dir = rel_out_str.and_then(|_| t_canon.and_then(|p| p.into_os_string().into_string().ok()));
    Some((format!("-Clink-arg=-Wl,-oso_prefix,{}/", oso_dir.as_deref().unwrap_or(t)), None))
}

pub fn link_tools_file(session: &Path) -> PathBuf {
    session.with_extension("link")
}

fn exec_plain(compiler: &[String], args: &[String], extra: &[String], sdkroot: Option<&str>, bootstrap: bool) -> i32 {
    exec_plain_with_job(compiler, args, extra, sdkroot, bootstrap, None)
}

fn exec_plain_with_job(
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
    job: Option<crate::scheduler::JobProfile>,
) -> i32 {
    let mut lease = crate::scheduler::Lease::acquire_for(job);
    let (mut cmd, _args_file) = command(compiler, args, extra, sdkroot, bootstrap);
    let spawned = lease.spawn(&mut cmd);
    match spawned.and_then(|child| lease.wait_and_record(child)) {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run {}: {e}", compiler[0]);
            1
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Exit {
    code: Option<i32>,
    signal: Option<i32>,
}

/// Stderr forwarding/buffering controls for [`run_rustc`] during inline retries and restored-session runs.
#[derive(Default)]
struct Forward<'a> {
    hold_failure: bool,
    hold_metadata: bool,
    seen: HashMap<&'a [u8], usize>,
    hidden: Option<&'a Path>,
    held: Option<Held>,
    llvm_codegen: bool,
}

/// Slice of stderr withheld from Cargo (from `from` onward, minus already-forwarded metadata `passed`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Held {
    from: usize,
    passed: Vec<std::ops::Range<usize>>,
}

impl Held {
    fn told<'s>(&self, stderr: &'s [u8]) -> impl Iterator<Item = &'s [u8]> {
        let before = stderr.get(..self.from).unwrap_or(stderr);
        before.split_inclusive(|&b| b == b'\n').chain(self.passed.iter().filter_map(|r| stderr.get(r.clone())))
    }

    fn kept(&self, stderr: &[u8]) -> Vec<u8> {
        let mut kept = Vec::new();
        let mut at = self.from.min(stderr.len());
        for r in &self.passed {
            kept.extend_from_slice(stderr.get(at..r.start).unwrap_or_default());
            at = r.end.max(at);
        }
        kept.extend_from_slice(stderr.get(at..).unwrap_or_default());
        kept
    }
}

fn announces_metadata(line: &[u8]) -> bool {
    line.starts_with(b"{\"$message_type\":\"artifact\"") && contains(line, b"\"emit\":\"metadata\"")
}

/// True if a stderr line begins a JSON error diagnostic, human-readable error, or rustc panic.
fn starts_failure(line: &[u8]) -> bool {
    if line.starts_with(b"{") {
        const LEVEL: &[u8] = b"\"level\":\"";
        return line.starts_with(b"{\"$message_type\":\"diagnostic\"")
            && memchr::memmem::find(line, LEVEL).is_some_and(|at| line[at + LEVEL.len()..].starts_with(b"error"));
    }
    line.starts_with(b"error") || (line.starts_with(b"thread '") && contains(line, b" panicked at "))
}

fn release_held(stderr: &[u8], held: Option<&Held>) {
    if let Some(kept) = held.map(|h| h.kept(stderr)).filter(|k| !k.is_empty()) {
        let mut err = io::stderr();
        let _ = err.write_all(&kept);
        let _ = err.flush();
    }
}

/// Runs `compiler`, forwarding stdout/stderr with path unmapping, retry deduplication, and pipelined hooks.
#[allow(clippy::too_many_arguments)]
fn run_rustc<T>(
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
    paths: Option<&Paths>,
    job: Option<crate::scheduler::JobProfile>,
    rel_out_dir: Option<(&str, &str)>,
    forward: &mut Forward<'_>,
    mut before_line: impl FnMut(&[u8]) -> T,
    mut after_line: impl FnMut(T),
) -> io::Result<(Exit, Vec<u8>, Vec<u8>)> {
    let mut lease = crate::scheduler::Lease::acquire_for(job);
    let (mut cmd, _args_file) = command(compiler, args, extra, sdkroot, bootstrap);
    if forward.llvm_codegen {
        cmd.env(LLVM_CODEGEN_ENV, "1");
    }
    let mut child = lease.spawn(cmd.stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    let mut child_out = child.stdout.take().unwrap();
    let out_thread = std::thread::spawn(move || {
        let (mut all, mut buf) = (Vec::new(), [0u8; 8192]);
        while let Ok(n) = child_out.read(&mut buf) {
            if n == 0 {
                break;
            }
            let _ = io::stdout().write_all(&buf[..n]);
            all.extend_from_slice(&buf[..n]);
        }
        all
    });
    let mut stderr_all = Vec::new();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut line = Vec::new();
    let mut blank_from: Option<usize> = None;
    let mut tell = |line: &[u8]| {
        let deferred = before_line(line);
        let mut err = io::stderr();
        let _ = err.write_all(line);
        let _ = err.flush();
        after_line(deferred);
    };
    forward.held = None;
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if let Some((rel, abs)) = rel_out_dir
            && let Some(expanded) = expand_rel_out_dir_in_artifact(&line, rel, abs)
        {
            line = expanded;
        }
        if let Some(paths) = paths
            && paths.remapped().any(|(dir, _)| contains(&line, dir.as_bytes()))
            && let Ok(text) = std::str::from_utf8(&line)
            && let Cow::Owned(text) = paths.unmap(text)
        {
            line = text.into_bytes();
        }
        if forward.hold_failure && forward.held.is_none() {
            if starts_failure(&line) || (forward.hold_metadata && announces_metadata(&line)) {
                forward.held = Some(Held { from: blank_from.take().unwrap_or(stderr_all.len()), passed: Vec::new() });
            } else if line.iter().all(u8::is_ascii_whitespace) {
                // Buffer blank lines in case a rustc panic follows immediately.
                blank_from.get_or_insert(stderr_all.len());
                stderr_all.extend_from_slice(&line);
                continue;
            } else if let Some(at) = blank_from.take() {
                let _ = io::stderr().write_all(&stderr_all[at..]);
            }
        }
        let mut seen = false;
        if !forward.seen.is_empty()
            && let Some(n) = forward.seen.get_mut(line.as_slice())
        {
            seen = true;
            *n -= 1;
            if *n == 0 {
                forward.seen.remove(line.as_slice());
            }
        }
        if let Some(dir) = forward.hidden
            && line.starts_with(b"{\"$message_type\":\"artifact\"")
            && std::str::from_utf8(&line).ok().and_then(reported_artifact).is_some_and(|p| p.starts_with(dir))
        {
            seen = true;
        }
        let pass = !seen
            && match forward.held.as_mut() {
                None => true,
                Some(held) if announces_metadata(&line) && !forward.hold_metadata => {
                    held.passed.push(stderr_all.len()..stderr_all.len() + line.len());
                    true
                }
                Some(_) => false,
            };
        if pass {
            tell(&line);
        }
        stderr_all.extend_from_slice(&line);
    }
    if let Some(at) = blank_from {
        let _ = io::stderr().write_all(&stderr_all[at..]);
    }
    let status = lease.wait_and_record(child)?;
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status);
    #[cfg(windows)]
    let signal = None;
    let exit = Exit { code: status.code(), signal };
    if forward.hold_metadata
        && exit.code == Some(0)
        && let Some(held) = forward.held.take()
    {
        held.kept(&stderr_all).split_inclusive(|&b| b == b'\n').for_each(&mut tell);
    }
    Ok((exit, stderr_all, out_thread.join().unwrap_or_default()))
}

fn llvm_only_marker(ctx: &Ctx, inv: &Invocation) -> PathBuf {
    let mut h = Hasher::derive_key("forge store v2 llvm only");
    h.field(&ctx.rustc_id);
    h.field(&ctx.backend_id);
    for (flag, value) in &inv.hashed {
        h.field(flag);
        h.field(value);
    }
    ctx.store_root.join(store::STORE_VERSION).join("llvm-only").join(h.hex())
}

pub const PANIC_REASON: &str = "the backend panicked at ";

fn panic_message(stderr: &str) -> Option<String> {
    let mut lines = stderr.lines();
    let at = lines.by_ref().find_map(|l| l.strip_prefix("thread '")?.split_once(" panicked at ").map(|(_, at)| at))?;
    let msg = lines.next().unwrap_or("").trim();
    let msg: String = if msg.chars().count() > 300 { msg.chars().take(300).chain("...".chars()).collect() } else { msg.into() };
    Some(format!("{} {msg}", at.trim()).trim_end().to_string())
}

fn marker_store(ctx: &Ctx) -> store::Store {
    store::Store::new(&ctx.store_root)
}

fn marker_reason(marker: &Path) -> String {
    let text = fs::read_to_string(marker).unwrap_or_default();
    let line = text.lines().next().unwrap_or("");
    line.split_once(": ").map_or(line, |(_, r)| r).to_string()
}

fn note_backend_failure(ctx: &Ctx, inv: &Invocation, marker: &Path, code: Option<i32>, stderr: &[u8]) {
    let Some(reason) = backend_failure_reason(code, stderr) else { return };
    if marker_store(ctx).write_file(marker, format!("{}: {reason}\n", inv.crate_name).as_bytes()).is_ok() {
        session_log(ctx, "fallback", inv, 0, 0, &reason);
        if inv.llvm_link_needs_whole_libraries(true) {
            session_log(ctx, "eager", inv, 0, 0, "");
        }
    }
}

fn backend_failure_reason(code: Option<i32>, stderr: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(stderr);
    let blamed = text.lines().find(|l| l.contains("rustc_codegen_forge") || l.contains("forge failed to compile "));
    let crashed = code.is_none() || text.contains("internal compiler error") || text.contains("the compiler unexpectedly panicked");
    if blamed.is_none() && !crashed {
        return None;
    }
    let reason = match panic_message(&text) {
        Some(p) => format!("{PANIC_REASON}{p}"),
        None => blamed.and_then(|l| json_string_field(l, "message")).unwrap_or_else(|| "the backend crashed".into()),
    };
    Some(reason.replace(['\t', '\n', '\\'], " "))
}

pub const RESTORED_REASON: &str = "on a restored incremental session, rustc ";
pub(crate) const RESTORED_CRASH: &str = "restored-crash";
pub(crate) const RESTORED_KEPT: &str = "restored-kept";
pub(crate) const RESTORED_RETRY: &str = "restored-retry";

#[derive(Clone, Debug, PartialEq, Eq)]
struct RestoredCrash {
    reason: String,
    kept: bool,
}

/// Detects rustc crashes when started from a store-restored incremental session (never written to llvm-only markers).
fn restored_crash(exit: Exit, stderr: &[u8]) -> Option<RestoredCrash> {
    let text = String::from_utf8_lossy(stderr);
    let crashed = exit.code != Some(0)
        && (exit.code == Some(101)
            || exit.signal.is_some_and(|s| CRASH_SIGNALS.contains(&s))
            || text.contains("internal compiler error")
            || text.contains("the compiler unexpectedly panicked"));
    crashed.then(|| {
        let how = panic_message(&text).map_or_else(|| how_it_died(exit), |p| format!("panicked at {p}"));
        RestoredCrash { reason: format!("{RESTORED_REASON}{how}").replace(['\t', '\n', '\\'], " "), kept: false }
    })
}

fn forget_restored(path: &Path) -> bool {
    let _ = if fs::symlink_metadata(path).is_ok_and(|md| md.is_dir()) { fs::remove_dir_all(path) } else { fs::remove_file(path) };
    fs::symlink_metadata(path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
}

pub const HOST_REASON: &str = "as a proc-macro compiled by Forge, it ";
pub const HOST_LIB_REASON: &str = "a host library of the proc-macro ";

/// Metadata record under `<out-dir>/.forge-host/` tracking Forge-compiled host code and LLVM pass-through nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HostRecord {
    dir: PathBuf,
    lib: String,
    proc_macro: bool,
    crate_name: String,
    marker: Option<String>,
    llvm_marker: Option<String>,
    externs: Vec<PathBuf>,
}

fn artifact_stamp(md: &fs::Metadata) -> String {
    extern_stamp(md).unwrap_or_else(|| portable_artifact_stamp(md))
}

fn artifact_stamp_path(path: &Path) -> Option<String> {
    let md = fs::metadata(path).ok()?;
    Some(extern_stamp_path_with_metadata(path, &md).unwrap_or_else(|| portable_artifact_stamp(&md)))
}

fn portable_artifact_stamp(md: &fs::Metadata) -> String {
    stamp(md).replace('\t', ":")
}

impl HostRecord {
    fn of(inv: &Invocation, marker: Option<&Path>) -> HostRecord {
        HostRecord {
            dir: inv.out_dir.to_owned(),
            lib: format!("lib{}", inv.output_stem()),
            proc_macro: inv.crate_types.contains(&"proc-macro"),
            crate_name: inv.crate_name.to_owned(),
            marker: marker.map(|m| m.file_name().unwrap_or_default().to_string_lossy().into_owned()),
            llvm_marker: None,
            externs: inv.externs.iter().filter_map(|e| e.path.map(PathBuf::from)).collect(),
        }
    }

    fn with_llvm_marker(mut self, marker: Option<&Path>) -> HostRecord {
        if self.marker.is_none() {
            self.llvm_marker = marker.map(|m| m.file_name().unwrap_or_default().to_string_lossy().into_owned());
        }
        self
    }

    fn file(dir: &Path, lib: &str) -> PathBuf {
        dir.join(".forge-host").join(lib)
    }

    fn artifact(&self) -> PathBuf {
        self.dir.join(format!("{}.{}", self.lib, if self.proc_macro { std::env::consts::DLL_EXTENSION } else { "rlib" }))
    }

    fn text(&self, stamp: &str) -> String {
        debug_assert!(!stamp.contains(['\t', '\n']), "{stamp:?} would split the record's head");
        let kind = if self.proc_macro { "proc-macro" } else { "lib" };
        let marker_field: Cow<'_, str> = match (self.marker.as_deref(), self.llvm_marker.as_deref()) {
            (Some(m), _) => Cow::Borrowed(m),
            (None, Some(m)) => Cow::Owned(format!("llvm:{m}")),
            (None, None) => Cow::Borrowed("-"),
        };
        let mut text = format!("2\t{kind}\t{}\t{marker_field}\t{stamp}\n", self.crate_name);
        for e in &self.externs {
            text += &format!("{}\n", e.display());
        }
        text
    }

    fn parse<'t>(dir: &Path, lib: &str, text: &'t str) -> Option<(HostRecord, &'t str)> {
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next()?.split('\t').collect();
        let [version, kind, crate_name, marker, stamp] = head[..] else { return None };
        if version != "2" {
            return None;
        }
        let is_hex64 = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let (marker, llvm_marker) = if marker == "-" {
            (None, None)
        } else if let Some(m) = marker.strip_prefix("llvm:")
            && is_hex64(m)
        {
            (None, Some(m.to_string()))
        } else if is_hex64(marker) {
            (Some(marker.to_string()), None)
        } else {
            return None;
        };
        let record = HostRecord {
            dir: dir.to_path_buf(),
            lib: lib.to_string(),
            proc_macro: kind == "proc-macro",
            crate_name: crate_name.to_string(),
            marker,
            llvm_marker,
            externs: lines.map(PathBuf::from).collect(),
        };
        Some((record, stamp))
    }

    fn read(dir: &Path, lib: &str) -> Option<HostRecord> {
        let text = fs::read_to_string(Self::file(dir, lib)).ok()?;
        let (record, stamp) = Self::parse(dir, lib, &text)?;
        (artifact_stamp_path(&record.artifact()).as_deref() == Some(stamp)).then_some(record)
    }

    fn of_artifact(artifact: &Path) -> Option<HostRecord> {
        Self::read(artifact.parent()?, artifact.file_stem()?.to_str()?)
    }

    fn has_forge_code(&self) -> bool {
        if self.marker.is_some() {
            return true;
        }
        let mut seen = HashSet::new();
        let mut queue = self.externs.clone();
        while let Some(artifact) = queue.pop() {
            if seen.insert(artifact.clone())
                && let Some(lib) = Self::of_artifact(&artifact)
            {
                if lib.marker.is_some() {
                    return true;
                }
                queue.extend(lib.externs);
            }
        }
        false
    }

    fn write(&self) {
        let Some(stamp) = artifact_stamp_path(&self.artifact()) else { return };
        let _ = write_artifact_record(&Self::file(&self.dir, &self.lib), &self.text(&stamp));
    }
}

fn host_unit_done_with_llvm(ctx: &Ctx, inv: &Invocation, forge_marker: Option<&Path>, llvm_marker: Option<&Path>) {
    if !ctx.host_macros {
        return;
    }
    if inv.host_recordable() {
        HostRecord::of(inv, forge_marker).with_llvm_marker(llvm_marker).write();
    }
    let _ = fs::remove_file(host_state(ctx, inv, "pending"));
    let _ = fs::remove_file(host_state(ctx, inv, "cleared"));
}

fn scan_host_llvm_fallbacks_in(out_dir: &Path, llvm_only: &Path, out: &mut Vec<(String, String)>) {
    let Ok(rd) = fs::read_dir(out_dir.join(".forge-host")) else { return };
    let mut names: Vec<String> = rd.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
    names.sort();
    for lib in names {
        let Some(rec) = HostRecord::read(out_dir, &lib) else { continue };
        let Some(hex) = rec.llvm_marker.as_deref() else { continue };
        let marker = llvm_only.join(hex);
        if fs::symlink_metadata(&marker).is_ok_and(|md| md.is_file()) {
            out.push((rec.crate_name, marker_reason(&marker)));
        }
    }
}

/// Host proc-macros/libraries in `profile_dir` whose current artifact was compiled via a still-present `llvm-only` marker.
pub fn persisted_host_llvm_fallbacks(profile_dir: &Path, store_root: &Path) -> Vec<(String, String)> {
    let llvm_only = store_root.join(store::STORE_VERSION).join("llvm-only");
    let mut out = Vec::new();
    let sorted_entries = |dir: &Path| -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
        paths.sort();
        paths
    };
    scan_host_llvm_fallbacks_in(&profile_dir.join("deps"), &llvm_only, &mut out);
    for pkg_dir in sorted_entries(&profile_dir.join("build")) {
        scan_host_llvm_fallbacks_in(&pkg_dir.join("out"), &llvm_only, &mut out);
        for hash_dir in sorted_entries(&pkg_dir) {
            scan_host_llvm_fallbacks_in(&hash_dir.join("out"), &llvm_only, &mut out);
        }
    }
    out
}

fn host_macros_in_reach(inv: &Invocation) -> Vec<HostRecord> {
    let mut dirs = Vec::new();
    let externs = inv.externs.iter().filter_map(|e| Path::new(e.path?).parent());
    for dir in inv.dep_dirs.iter().map(Path::new).chain(externs) {
        if !dirs.iter().any(|d| d == dir) {
            dirs.push(dir.to_path_buf());
        }
    }
    let mut found = Vec::new();
    for dir in dirs {
        let Ok(rd) = fs::read_dir(dir.join(".forge-host")) else { continue };
        let mut names: Vec<String> = rd.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
        names.sort();
        found.extend(names.iter().filter_map(|lib| HostRecord::read(&dir, lib)).filter(|r| r.proc_macro && r.has_forge_code()));
    }
    found
}

fn host_log(store_root: &Path, rustc_id: &str, backend_id: &str) -> PathBuf {
    let mut h = Hasher::derive_key("forge store v2 host log");
    h.field(rustc_id);
    h.field(backend_id);
    store_root.join(store::STORE_VERSION).join("llvm-only").join(format!("host-log-{}", &h.hex()[..32]))
}

fn host_log_append(ctx: &Ctx, lines: &str) {
    let _ = marker_store(ctx).append_private(&host_log(&ctx.store_root, &ctx.rustc_id, &ctx.backend_id), lines.as_bytes());
}

/// Generation value for `__FORGE_HOST_MACROS`; changes whenever host code demotes to or clears from LLVM.
pub fn host_generation(store_root: &Path, rustc_id: &str, backend_id: &str) -> String {
    match fs::read(host_log(store_root, rustc_id, backend_id)) {
        Ok(log) if !log.is_empty() => format!("1-{}", &hash::hex_of(&log)[..16]),
        _ => "1".to_string(),
    }
}

fn host_state(ctx: &Ctx, inv: &Invocation, what: &str) -> PathBuf {
    let marker = llvm_only_marker(ctx, inv);
    marker.with_file_name(format!("host-{what}-{}", marker.file_name().unwrap_or_default().to_string_lossy()))
}

#[derive(Default)]
struct Demotion {
    macros: Vec<String>,
    markers: Vec<String>,
    already: bool,
}

fn demote_host_macros(ctx: &Ctx, macros: &[HostRecord], reason: &str) -> Demotion {
    let markers = marker_store(ctx);
    let dir = ctx.store_root.join(store::STORE_VERSION).join("llvm-only");
    let mut done = Demotion::default();
    let mut mark = |r: &HostRecord, reason: &str| -> (bool, bool) {
        let Some(name) = r.marker.as_deref() else { return (false, false) };
        let marker = dir.join(name);
        if fs::symlink_metadata(&marker).is_ok_and(|md| md.is_file()) {
            return (false, true);
        }
        let new = markers.write_file(&marker, format!("{}: {reason}\n", r.crate_name).as_bytes()).is_ok();
        if new {
            done.markers.push(name.to_string());
        }
        (new, false)
    };
    let (mut log, mut names, mut already, mut seen) = (String::new(), Vec::new(), false, HashSet::new());
    for m in macros {
        let (marked_macro, macro_already) = mark(m, reason);
        already |= macro_already;
        if marked_macro {
            log += &format!("{}\t{reason}\n", m.crate_name);
        }
        // Traverse LLVM pass-through records (`marker: None`) to reach Forge-compiled transitive libraries.
        let mut marked_any_lib = false;
        let mut queue = m.externs.clone();
        while let Some(artifact) = queue.pop() {
            if !seen.insert(artifact.clone()) {
                continue;
            }
            let Some(lib) = HostRecord::of_artifact(&artifact) else { continue };
            let why = format!("{HOST_LIB_REASON}`{}`", m.crate_name);
            let (marked_lib, lib_already) = mark(&lib, &why);
            already |= lib_already;
            if marked_lib {
                log += &format!("{}\t{why}\n", lib.crate_name);
                marked_any_lib = true;
            }
            queue.extend(lib.externs);
        }
        if marked_macro || marked_any_lib {
            names.push(m.crate_name.clone());
        }
    }
    if !log.is_empty() {
        host_log_append(ctx, &log);
    }
    done.macros = names;
    done.already = already;
    done
}

fn unloadable_crates(stderr: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for what in ["can't find crate for `", "found invalid metadata files for crate `"] {
        for (at, _) in stderr.match_indices(what) {
            let name = &stderr[at + what.len()..];
            if let Some(end) = name.find('`')
                && !found.iter().any(|(n, _)| n == &name[..end])
            {
                found.push((name[..end].to_string(), format!("{what}{}`", &name[..end])));
            }
        }
    }
    found
}

#[cfg(unix)]
const CRASH_SIGNALS: [i32; 8] = [libc::SIGILL, libc::SIGTRAP, libc::SIGABRT, libc::SIGFPE, libc::SIGKILL, libc::SIGBUS, libc::SIGSEGV, libc::SIGSYS];
#[cfg(not(unix))]
const CRASH_SIGNALS: [i32; 8] = [4, 5, 6, 8, 9, 10, 11, 12];

fn crashed_expanding(inv: &Invocation, exit: Exit, stderr: &str, started: SystemTime) -> bool {
    let crashed = exit.signal.is_some_and(|s| CRASH_SIGNALS.contains(&s))
        || stderr.contains("internal compiler error")
        || stderr.contains("the compiler unexpectedly panicked");
    let dep_info = inv.out_dir.join(format!("{}.d", inv.output_stem()));
    let expanded = stderr.contains("\"emit\":\"dep-info\"") || fs::metadata(dep_info).and_then(|md| md.modified()).is_ok_and(|t| t >= started);
    crashed && !expanded
}

fn crash_to_confirm(ctx: &Ctx, inv: &Invocation, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    ctx.host_macros
        && ctx.backend.is_some()
        && crashed_expanding(inv, exit, &String::from_utf8_lossy(stderr), started)
        && !host_state(ctx, inv, "pending").exists()
        && !host_state(ctx, inv, "cleared").exists()
        && !host_macros_in_reach(inv).is_empty()
}

fn how_it_died(exit: Exit) -> String {
    match exit.signal {
        Some(n) => format!("was killed by signal {n}"),
        None => "crashed".to_string(),
    }
}

/// Blames and demotes Forge-compiled proc-macros on link/load/expansion crashes, clearing false positives on repeat failure.
fn note_host_failure(ctx: &Ctx, inv: &Invocation, own_marker: Option<&Path>, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    if !ctx.host_macros || ctx.backend.is_none() {
        return false;
    }
    let text = String::from_utf8_lossy(stderr);
    let one_line = |s: String| {
        let s = s.replace(['\t', '\n', '\\'], " ");
        if s.chars().count() > 300 { s.chars().take(300).chain("...".chars()).collect() } else { s }
    };
    let reach = host_macros_in_reach(inv);
    let proc_macro = inv.crate_types.contains(&"proc-macro");
    let link_error = text.lines().find(|l| l.contains("linking with `") && l.contains("` failed"));
    let unloadable = unloadable_crates(&text);
    let (kind, suspects, why): (String, Vec<HostRecord>, String) = if let Some(line) = link_error.filter(|_| proc_macro && inv.host_code(ctx)) {
        let said = json_string_field(line, "message").unwrap_or_else(|| line.trim().to_string());
        let record = HostRecord::of(inv, own_marker);
        ("link".into(), record.has_forge_code().then_some(record).into_iter().collect(), format!("did not link ({said})"))
    } else if !unloadable.is_empty() {
        let names = |r: &HostRecord, name: &str| {
            r.crate_name == name
                || inv.externs.iter().any(|e| e.spec.rsplit(':').next() == Some(name) && e.path.map(Path::new) == Some(r.artifact().as_path()))
        };
        let named: Vec<HostRecord> = reach.iter().filter(|r| unloadable.iter().any(|(name, _)| names(r, name))).cloned().collect();
        let said: Vec<&str> = unloadable.iter().filter(|(name, _)| reach.iter().any(|r| names(r, name))).map(|(_, s)| s.as_str()).collect();
        let crates: Vec<&str> = unloadable.iter().map(|(n, _)| n.as_str()).collect();
        (format!("load {}", crates.join(" ")), named, format!("could not be loaded by rustc ({}, compiling `{}`)", said.join(", "), inv.crate_name))
    } else if crashed_expanding(inv, exit, &text, started) {
        let image = |r: &HostRecord| format!("{}.{}", r.lib, std::env::consts::DLL_EXTENSION).chars().take(35).collect::<String>();
        let on_stack: Vec<HostRecord> = reach.iter().filter(|r| text.contains(&image(r))).cloned().collect();
        let why = format!("was loaded by a rustc that {}, twice, before macro expansion was over (compiling `{}`)", how_it_died(exit), inv.crate_name);
        ("crash".into(), if on_stack.is_empty() { reach.clone() } else { on_stack }, why)
    } else {
        let _ = fs::remove_file(host_state(ctx, inv, "pending"));
        if ["proc macro panicked", "proc-macro derive panicked", "custom attribute panicked"].iter().any(|p| text.contains(p)) && !reach.is_empty() {
            let mut names: Vec<&str> = reach.iter().map(|r| r.crate_name.as_str()).collect();
            names.dedup();
            let more = names.len().saturating_sub(5);
            let list = names.iter().take(5).map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
            session_log(ctx, "hostnote", inv, 0, 0, &if more > 0 { format!("{list} and {more} more") } else { list });
        }
        return false;
    };
    let pending = host_state(ctx, inv, "pending");
    let cleared = host_state(ctx, inv, "cleared");
    if suspects.is_empty() {
        if let Ok(text) = fs::read_to_string(&pending)
            && let Some((before, markers)) = text.split_once('\n')
            && same_failure(before, &kind)
        {
            let mut log = String::new();
            for marker in markers.lines().filter(|m| m.len() == 64 && m.bytes().all(|b| b.is_ascii_hexdigit())) {
                let _ = fs::remove_file(pending.with_file_name(marker));
                log += &format!("{marker}\tnot to blame for `{}`\n", inv.crate_name);
            }
            host_log_append(ctx, &log);
            let _ = fs::remove_file(&pending);
            let _ = marker_store(ctx).write_file(&cleared, b"");
            session_log(ctx, "hostclear", inv, 0, 0, "");
        }
        return false;
    }
    if cleared.exists() {
        return false;
    }
    let reason = one_line(format!("{HOST_REASON}{why}"));
    if ctx.no_llvm_fallback {
        let mut seen = HashSet::new();
        for m in &suspects {
            if seen.insert(m.crate_name.as_str()) {
                session_line(ctx, "refused", &m.crate_name, 0, 0, &reason);
            }
        }
        return true;
    }
    let done = demote_host_macros(ctx, &suspects, &reason);
    if !done.markers.is_empty() {
        let mut text = fs::read_to_string(&pending).ok().filter(|t| t.contains('\n')).unwrap_or_else(|| format!("{kind}\n"));
        text += &(done.markers.join("\n") + "\n");
        let _ = marker_store(ctx).write_file(&pending, text.as_bytes());
    }
    for name in &done.macros {
        session_line(ctx, "fallback", name, 0, 0, &reason);
    }
    !done.macros.is_empty() || done.already
}

fn same_failure(before: &str, now: &str) -> bool {
    match (before.strip_prefix("load "), now.strip_prefix("load ")) {
        (Some(before), Some(now)) => before.split(' ').any(|b| now.split(' ').any(|n| n == b)),
        _ => before == now,
    }
}

fn note_failure(ctx: &Ctx, inv: &Invocation, marker: Option<&Path>, exit: Exit, stderr: &[u8], started: SystemTime) {
    if note_host_failure(ctx, inv, marker, exit, stderr, started) {
        return;
    }
    let Some(marker) = marker else { return };
    if refuses_llvm(ctx, inv) {
        if let Some(reason) = backend_failure_reason(exit.code, stderr) {
            session_log(ctx, "refused", inv, 0, 0, &reason);
        }
    } else {
        note_backend_failure(ctx, inv, marker, exit.code, stderr);
    }
}

pub(crate) const LLVM_CODEGEN_ENV: &str = "__FORGE_LLVM_CODEGEN";
pub(crate) const LLVM_RETRY: &str = "llvm-retry";

fn retries_inline(ctx: &Ctx, inv: &Invocation, uses_forge: bool) -> bool {
    uses_forge && !refuses_llvm(ctx, inv) && !(ctx.host_macros && inv.host_code(ctx))
}

fn host_may_be_to_blame(ctx: &Ctx, inv: &Invocation, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    if !ctx.host_macros {
        return false;
    }
    let text = String::from_utf8_lossy(stderr);
    (crashed_expanding(inv, exit, &text, started) || !unloadable_crates(&text).is_empty()) && !host_macros_in_reach(inv).is_empty()
}

struct Rerun<'a> {
    compiler: &'a [String],
    args: &'a [String],
    extra: &'a [String],
    sdkroot: Option<&'a str>,
    bootstrap: bool,
    paths: Option<&'a Paths>,
    job: Option<crate::scheduler::JobProfile>,
    rel_out_dir: Option<(&'a str, &'a str)>,
}

/// Handles a failed rustc run: attempts inline LLVM retry when eligible, else releases held stderr and logs failure.
#[allow(clippy::too_many_arguments)]
fn after_failure(
    ctx: &Ctx,
    inv: &Invocation,
    marker: Option<&Path>,
    exit: Exit,
    stderr: &[u8],
    held: Option<&Held>,
    started: SystemTime,
    retry: Option<&Rerun<'_>>,
    restored: Option<&RestoredCrash>,
) -> bool {
    let mut shown = false;
    if let (Some(rerun), Some(marker)) = (retry, marker)
        && !inv.llvm_link_needs_whole_libraries(true)
        && (restored.is_some() || !host_may_be_to_blame(ctx, inv, exit, stderr, started))
        && let Some(reason) = restored.map(|crash| crash.reason.clone()).or_else(|| backend_failure_reason(exit.code, stderr))
    {
        if restored.is_none() {
            let _ = marker_store(ctx).write_file(marker, format!("{}: {reason}\n", inv.crate_name).as_bytes());
        }
        let all_told = Held { from: stderr.len(), passed: Vec::new() };
        let held_back = held.unwrap_or(&all_told);
        match retry_with_llvm(inv, rerun, stderr, held_back) {
            Retry::Compiled => {
                if let Some(report) = ice_report(&held_back.kept(stderr)) {
                    let _ = fs::remove_file(report);
                }
                session_log(ctx, LLVM_RETRY, inv, 0, 0, &reason);
                return true;
            }
            Retry::Failed => shown = true,
            Retry::NotRun => {}
        }
    }
    if !shown {
        release_held(stderr, held);
    }
    match restored {
        Some(crash) => session_log(ctx, if crash.kept { RESTORED_KEPT } else { RESTORED_CRASH }, inv, 0, 0, &crash.reason),
        None => note_failure(ctx, inv, marker, exit, stderr, started),
    }
    false
}

#[derive(Debug, PartialEq, Eq)]
enum Retry {
    Compiled,
    Failed,
    NotRun,
}

struct HiddenRerun {
    exit: Exit,
    stderr: Vec<u8>,
    held: Option<Held>,
    own_meta: Option<(crate::private_tmp::PrivateDir, PathBuf, PathBuf)>,
}

/// Shared retry driver: redirects already-announced metadata/dep-info into a private temp dir, deduplicates stderr, and reruns rustc.
#[allow(clippy::too_many_arguments)]
fn rerun_hiding_metadata(
    inv: &Invocation,
    rerun: &Rerun<'_>,
    mut extra: Vec<String>,
    first: &[u8],
    held: &Held,
    tag: &str,
    llvm_codegen: bool,
    hold_failure: bool,
) -> Option<HiddenRerun> {
    let told: Vec<&[u8]> = held.told(first).collect();
    let announced = told
        .iter()
        .rev()
        .find(|line| announces_metadata(line))
        .and_then(|line| std::str::from_utf8(line).ok().and_then(reported_artifact));
    let own_meta = match announced {
        Some(metadata) => {
            let dir = crate::private_tmp::PrivateDir::new(tag).ok()?;
            if dir.path().to_str().is_none_or(|d| d.contains(',')) {
                return None;
            }
            let path = dir.path().join(metadata.file_name().unwrap_or(OsStr::new("lib.rmeta")));
            let mut emit = format!("--emit=metadata={}", path.display());
            if inv.emit.contains(&"dep-info") {
                emit.push_str(&format!(",dep-info={}", dir.path().join(format!("{}.d", inv.output_stem())).display()));
            }
            extra.push(emit);
            Some((dir, path, metadata))
        }
        None => None,
    };
    let mut forward = Forward {
        llvm_codegen,
        hold_failure,
        hidden: own_meta.as_ref().map(|(dir, ..)| dir.path()),
        ..Forward::default()
    };
    for line in told {
        *forward.seen.entry(line).or_default() += 1;
    }
    remove_partial_outputs(inv);
    let (exit, stderr, _) = run_rustc(
        rerun.compiler,
        rerun.args,
        &extra,
        rerun.sdkroot,
        rerun.bootstrap,
        rerun.paths,
        rerun.job.clone(),
        rerun.rel_out_dir,
        &mut forward,
        |_| {},
        |_| {},
    )
    .ok()?;
    Some(HiddenRerun { exit, stderr, held: forward.held.take(), own_meta })
}

/// Retries a failed Forge unit in-place with LLVM codegen (`LLVM_CODEGEN_ENV`), verifying identical metadata if pipelined.
fn retry_with_llvm(inv: &Invocation, rerun: &Rerun<'_>, first: &[u8], held: &Held) -> Retry {
    let mut extra = rerun.extra.to_vec();
    let incremental = match incremental_dir(rerun.extra).or_else(|| incremental_dir(rerun.args)) {
        Some(dir) => {
            let forge_s = dir.file_name().is_some_and(|name| name.to_string_lossy().starts_with(FRESH_INCREMENTAL_PREFIX));
            let cargo_s = if forge_s { dir.parent().map_or(dir.clone(), Path::to_path_buf) } else { dir };
            match FreshIncrementalDir::create(&cargo_s) {
                Ok(fresh) => Some(fresh),
                Err(_) => return Retry::NotRun,
            }
        }
        None => None,
    };
    if let Some(fresh) = &incremental {
        extra.push(format!("-Cincremental={}", fresh.tmp.display()));
    }
    let Some(res) = rerun_hiding_metadata(inv, rerun, extra, first, held, "llvm-retry", true, false) else {
        return Retry::NotRun;
    };
    drop(incremental);
    if res.exit.code != Some(0) {
        return Retry::Failed;
    }
    if let Some((_dir, ours, metadata)) = &res.own_meta {
        if !matches!((fs::read(metadata), fs::read(ours)), (Ok(a), Ok(b)) if a == b) {
            eprintln!("forge: `{}` compiled with LLVM, but its metadata is not the one cargo already used: compiling it again in a new cargo run", inv.crate_name);
            return Retry::NotRun;
        }
        let _ = fs::remove_file(id_file(metadata));
    }
    Retry::Compiled
}

pub(crate) fn is_linker_failure(stderr: &[u8]) -> bool {
    let text = String::from_utf8_lossy(stderr);
    text.lines().any(|line| {
        (line.contains("linking with `") && line.contains("` failed"))
            || (line.contains("linker `") && line.contains("` not found"))
    })
}

fn replace_linker_flags(extra: &[String], from: &[String], to: &[String]) -> Option<Vec<String>> {
    if from.is_empty() || from.len() > extra.len() {
        return None;
    }
    let pos = extra.windows(from.len()).position(|w| w == from)?;
    let mut out = Vec::with_capacity(extra.len() - from.len() + to.len());
    out.extend_from_slice(&extra[..pos]);
    out.extend_from_slice(to);
    out.extend_from_slice(&extra[pos + from.len()..]);
    Some(out)
}

fn linker_fallback_note(spec: &LinkerFallbackSpec) -> String {
    let failed = if spec.primary_name == "lld-link" { "lld-link".to_string() } else { format!("{} link", spec.primary_name) };
    format!("forge: {failed} failed, retried with {}", spec.fallback_name)
}

fn linker_fallback_failed_note(spec: &LinkerFallbackSpec) -> String {
    let failed = if spec.primary_name == "lld-link" { "lld-link".to_string() } else { format!("{} link", spec.primary_name) };
    format!("forge: {failed} failed; retry with {} also failed", spec.fallback_name)
}

fn apply_linker_fallback_if_cached(
    spec: LinkerFallbackSpec,
    marker_path: PathBuf,
    extra: &mut Vec<String>,
    hashed_extra: Option<&mut Vec<String>>,
) -> Option<LinkerFallback> {
    if has_fresh_linker_fallback_marker(&marker_path) {
        if let Some(updated) = replace_linker_flags(extra, &spec.primary_flags, &spec.fallback_flags) {
            *extra = updated;
            if let Some(hashed) = hashed_extra
                && let Some(pos) = hashed.iter().rposition(|t| t == &spec.primary_tag)
            {
                match spec.fallback_tag {
                    Some(tag) => hashed[pos] = tag.to_string(),
                    None => {
                        hashed.remove(pos);
                    }
                }
            }
        }
        None
    } else {
        Some(spec.with_marker(marker_path))
    }
}

fn retry_with_linker_fallback(
    ctx: &Ctx,
    inv: &Invocation,
    rerun: &Rerun<'_>,
    fb: &LinkerFallback,
    first: &[u8],
    held: &Held,
) -> Retry {
    let Some(extra) = replace_linker_flags(rerun.extra, &fb.spec.primary_flags, &fb.spec.fallback_flags) else {
        return Retry::NotRun;
    };
    let Some(res) = rerun_hiding_metadata(inv, rerun, extra, first, held, "linker-retry", false, false) else {
        return Retry::NotRun;
    };
    if res.exit.code == Some(0) {
        let note = linker_fallback_note(&fb.spec);
        write_linker_fallback_marker(&fb.marker_path, &format!("{note}\n"));
        eprintln!("{note}");
        session_log(ctx, "linker-fallback", inv, 0, 0, &note);
        Retry::Compiled
    } else {
        let note = linker_fallback_failed_note(&fb.spec);
        eprintln!("{note}");
        session_log(ctx, "linker-fallback-failed", inv, 0, 0, &note);
        Retry::Failed
    }
}

#[allow(clippy::too_many_arguments)]
fn retry_with_dev_dylib_fallback(
    ctx: &Ctx,
    inv: &Invocation,
    rerun: &Rerun<'_>,
    fb: &crate::dev_dylib::DevDylibFallback,
    linker_fallback: Option<&LinkerFallback>,
    first: &[u8],
    held: &Held,
    started: SystemTime,
) -> Retry {
    let Some(stripped) = crate::dev_dylib::strip_injected_flags(rerun.extra, &fb.injected_flags) else {
        return Retry::NotRun;
    };
    let Some(res) = rerun_hiding_metadata(inv, rerun, stripped.clone(), first, held, "dev-dylib-retry", false, linker_fallback.is_some()) else {
        return Retry::NotRun;
    };
    if res.exit.code == Some(0) {
        release_held(&res.stderr, res.held.as_ref());
        let note = format!("forge: dev-dylib link failed for `{}`, retried statically", inv.crate_name);
        crate::dev_dylib::write_fallback_marker(&fb.marker_path, &format!("{note}\n"));
        eprintln!("{note}");
        session_log(ctx, "dev-dylib-fallback", inv, 0, 0, &fb.dylib_hash);
        return Retry::Compiled;
    }
    if let Some(lfb) = linker_fallback
        && is_linker_failure(&res.stderr)
        && backend_failure_reason(res.exit.code, &res.stderr).is_none()
        && !host_may_be_to_blame(ctx, inv, res.exit, &res.stderr, started)
    {
        let static_rerun = Rerun { extra: &stripped, job: rerun.job.clone(), ..*rerun };
        let all_told = Held { from: res.stderr.len(), passed: Vec::new() };
        let held_back = res.held.as_ref().unwrap_or(&all_told);
        let chained = retry_with_linker_fallback(ctx, inv, &static_rerun, lfb, &res.stderr, held_back);
        if chained != Retry::NotRun {
            return chained;
        }
    }
    release_held(&res.stderr, res.held.as_ref());
    Retry::Failed
}

enum FailureOutcome {
    RetriedLlvm,
    RetriedLinker,
    Failed(i32),
}

/// Failure fallback ladder: dev-dylib static retry -> linker fallback -> LLVM inline/deferred fallback.
#[allow(clippy::too_many_arguments)]
fn handle_compile_failure(
    ctx: &Ctx,
    inv: &Invocation,
    marker: Option<&Path>,
    rerun: &Rerun<'_>,
    exit: Exit,
    stderr: &[u8],
    held: Option<&Held>,
    started: SystemTime,
    inline_retry: bool,
    crashed_on_restored: Option<&RestoredCrash>,
    linker_fallback: Option<&LinkerFallback>,
    dev_dylib_fallback: Option<&crate::dev_dylib::DevDylibFallback>,
) -> FailureOutcome {
    let not_backend_or_host = || {
        backend_failure_reason(exit.code, stderr).is_none() && !host_may_be_to_blame(ctx, inv, exit, stderr, started)
    };
    let all_told = Held { from: stderr.len(), passed: Vec::new() };
    let held_back = held.unwrap_or(&all_told);
    if let Some(fb) = dev_dylib_fallback
        && crate::dev_dylib::is_dev_dylib_failure(stderr)
        && not_backend_or_host()
    {
        match retry_with_dev_dylib_fallback(ctx, inv, rerun, fb, linker_fallback, stderr, held_back, started) {
            Retry::Compiled => return FailureOutcome::RetriedLinker,
            Retry::Failed => return FailureOutcome::Failed(exit.code.unwrap_or(1)),
            Retry::NotRun => {}
        }
    }
    if let Some(fb) = linker_fallback
        && is_linker_failure(stderr)
        && not_backend_or_host()
    {
        match retry_with_linker_fallback(ctx, inv, rerun, fb, stderr, held_back) {
            Retry::Compiled => return FailureOutcome::RetriedLinker,
            Retry::Failed => return FailureOutcome::Failed(exit.code.unwrap_or(1)),
            Retry::NotRun => {}
        }
    }
    if after_failure(ctx, inv, marker, exit, stderr, held, started, inline_retry.then_some(rerun), crashed_on_restored) {
        FailureOutcome::RetriedLlvm
    } else {
        FailureOutcome::Failed(exit.code.unwrap_or(1))
    }
}

fn record_rlib_graph_for_unit(ctx: &Ctx, inv: &Invocation<'_>) {
    if ctx.dev_dylib && inv.crate_types.iter().any(|t| matches!(*t, "lib" | "rlib")) && inv.emit.contains(&"link") {
        let rlib = inv.out_dir.join(format!("lib{}.rlib", inv.output_stem()));
        if rlib.is_file() {
            crate::dev_dylib::record_rlib_graph(ctx, inv, &rlib);
        }
    }
}

fn remove_partial_outputs(inv: &Invocation) {
    let stem = inv.output_stem();
    let _ = fs::remove_file(inv.out_dir.join(format!("lib{stem}.forge-lto")));
    let Ok(dir) = fs::read_dir(inv.out_dir) else { return };
    let prefix = format!("{stem}.");
    for entry in dir.flatten() {
        if entry.file_name().to_str().is_some_and(|name| name.starts_with(&prefix) && name.contains(".rcgu.")) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn ice_report(stderr: &[u8]) -> Option<PathBuf> {
    let text = String::from_utf8_lossy(stderr);
    let at = text.find("rustc-ice-")?;
    let start = text[..at].rfind('`')? + 1;
    let end = at + text[at..].find('`')?;
    let path = PathBuf::from(&text[start..end]);
    let name = path.file_name()?.to_str()?;
    (name.starts_with("rustc-ice-") && name.ends_with(".txt")).then_some(path)
}

fn incremental_dir(args: &[String]) -> Option<PathBuf> {
    if let [arg] = args
        && let Some(path) = arg.strip_prefix('@')
    {
        return incremental_dir(&fs::read_to_string(path).ok()?.lines().map(str::to_owned).collect::<Vec<_>>());
    }
    let (mut after_flag, mut dir) = (false, None);
    for arg in args {
        let option = if after_flag { Some(arg.as_str()) } else { arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")) };
        after_flag = arg == "-C" || arg == "--codegen";
        if let Some(path) = option.and_then(|o| o.strip_prefix("incremental=")) {
            dir = Some(PathBuf::from(path));
        }
    }
    dir
}

fn refuses_llvm(ctx: &Ctx, _inv: &Invocation) -> bool {
    ctx.no_llvm_fallback
}

pub(crate) const REFUSED_UNIT: &str = "refused-unit";

const PENDING_INCR_DIR: &str = ".forge-pending";
const PENDING_INCR_HEADER: &str = "forge-pending-incr\t1";

pub(crate) const PACK_EVENT: &str = "incr-pack";
pub(crate) const PACK_STORED: &str = "stored";
pub(crate) const PACK_RESTORED: &str = "restored";
pub(crate) const PACK_SKIPPED: &str = "skipped: ";

fn log_pack_skipped(ctx: &Ctx, inv: &Invocation, why: &str) {
    session_log(ctx, PACK_EVENT, inv, 0, 0, &format!("{PACK_SKIPPED}{}", why.replace(['\t', '\r', '\n'], " ")));
}

#[derive(Clone, Copy, Default)]
struct IncrementalPlan<'a> {
    cargo_dir: Option<&'a Path>,
    stage_pending: bool,
    fresh_on_miss: bool,
    store_session: bool,
    local_only: Option<&'static str>,
    materialize_pending: bool,
    max_bytes: u64,
    rel_out_dir: Option<(&'a str, &'a str)>,
}

impl<'a> IncrementalPlan<'a> {
    fn new(
        cargo_dir: Option<&'a Path>,
        cold_session: bool,
        warm_session: bool,
        local_only: Option<&'static str>,
        max_bytes: u64,
        rel_out_dir: Option<(&'a str, &'a str)>,
    ) -> Self {
        let portable = local_only.is_none() && max_bytes > 0;
        IncrementalPlan {
            cargo_dir,
            stage_pending: cold_session && portable,
            fresh_on_miss: cold_session,
            store_session: cold_session && portable,
            local_only: local_only.filter(|_| cold_session),
            materialize_pending: warm_session && portable,
            max_bytes,
            rel_out_dir,
        }
    }
}

struct PendingIncrementalPtr {
    k1: String,
    k2: String,
    crate_dir: String,
}

fn pending_ptr_path(incr_dir: &Path, stem: &str) -> Option<PathBuf> {
    let name = format!("{stem}.ptr");
    store::valid_single_component(&name).then(|| incr_dir.join(PENDING_INCR_DIR).join(name))
}

fn parse_pending_incremental_ptr(text: &str) -> Option<PendingIncrementalPtr> {
    let mut lines = text.lines();
    if lines.next()? != PENDING_INCR_HEADER {
        return None;
    }
    let is_lower_hex64 = |v: &str| v.len() == 64 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    let (mut k1, mut k2, mut crate_dir) = (None, None, None);
    for line in lines {
        let (key, val) = line.split_once('\t')?;
        match key {
            "k1" if k1.is_none() && is_lower_hex64(val) => k1 = Some(val.to_string()),
            "k2" if k2.is_none() && is_lower_hex64(val) => k2 = Some(val.to_string()),
            "crate-dir" if crate_dir.is_none() && store::valid_single_component(val) => crate_dir = Some(val.to_string()),
            _ => return None,
        }
    }
    Some(PendingIncrementalPtr { k1: k1?, k2: k2?, crate_dir: crate_dir? })
}

fn write_pending_incremental_ptr(incr_dir: &Path, stem: &str, k1: &str, k2: &str, crate_dir: &str) -> io::Result<()> {
    static PTR_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dest = pending_ptr_path(incr_dir, stem).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid pending pointer name"))?;
    let pending_dir = dest.parent().unwrap();
    fs::create_dir_all(pending_dir)?;
    let content = format!("{PENDING_INCR_HEADER}\nk1\t{k1}\nk2\t{k2}\ncrate-dir\t{crate_dir}\n");
    let n = PTR_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = pending_dir.join(format!(".tmp-{}-{n}", std::process::id()));
    let write_res = fs::write(&tmp, content.as_bytes()).and_then(|()| fs::rename(&tmp, &dest));
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

fn stage_pending_incremental(store: &Store, incr_dir: &Path, stem: &str, k1: &str, k2: &str) {
    let Some(crate_dir) = store.peek_incremental_crate_dir(k1, k2) else { return };
    store.touch(&store.incr_path(k1, k2));
    if !store::has_finalized_incremental_session(&incr_dir.join(&crate_dir)) {
        let _ = write_pending_incremental_ptr(incr_dir, stem, k1, k2, &crate_dir);
    }
}

fn materialize_pending_incremental(store: &Store, incr_dir: &Path, stem: &str) -> Option<PathBuf> {
    let ptr_path = pending_ptr_path(incr_dir, stem)?;
    let mut text = String::new();
    store::open_regular(&ptr_path).and_then(|f| f.take(4096).read_to_string(&mut text)).ok()?;
    let _ = fs::remove_file(&ptr_path);
    let _ = fs::remove_dir(incr_dir.join(PENDING_INCR_DIR));
    let ptr = parse_pending_incremental_ptr(&text)?;
    let crate_dir = incr_dir.join(&ptr.crate_dir);
    if store::has_finalized_incremental_session(&crate_dir) {
        return None;
    }
    let session = store.read_incremental(&ptr.k1, &ptr.k2)?;
    if session.crate_dir != ptr.crate_dir {
        return None;
    }
    let restored = store.restore_incremental_session(&session, incr_dir).unwrap_or(false);
    if restored {
        store.touch(&store.incr_path(&ptr.k1, &ptr.k2));
    }
    restored.then_some(crate_dir)
}

const FRESH_INCREMENTAL_PREFIX: &str = ".forge-fresh-";

struct FreshIncrementalDir {
    tmp: PathBuf,
    real_incr_dir: PathBuf,
}

impl FreshIncrementalDir {
    fn create(real_incr_dir: &Path) -> io::Result<Self> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        fs::create_dir_all(real_incr_dir)?;
        store::cleanup_stale_temp_dirs(real_incr_dir, FRESH_INCREMENTAL_PREFIX, std::time::Duration::from_secs(3600));
        let tmp = loop {
            let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let candidate = real_incr_dir.join(format!("{FRESH_INCREMENTAL_PREFIX}{}-{n}", std::process::id()));
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        Ok(Self { tmp, real_incr_dir: real_incr_dir.to_path_buf() })
    }

    fn reset(&self) -> io::Result<()> {
        let _ = fs::remove_dir_all(&self.tmp);
        fs::create_dir_all(&self.tmp)
    }
}

impl Drop for FreshIncrementalDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.tmp);
    }
}

/// Returns the sole finalized incremental session in `fresh_tmp`, or `None` if zero or ambiguous.
fn locate_finalized_session(fresh_tmp: &Path) -> Option<(String, String, PathBuf)> {
    let mut crate_dirs: Vec<_> = fs::read_dir(fresh_tmp).ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .collect();
    if crate_dirs.len() != 1 {
        return None;
    }
    let crate_entry = crate_dirs.pop()?;
    let crate_dir = crate_entry.file_name().into_string().ok()?;
    let mut sessions = Vec::new();
    for entry in fs::read_dir(crate_entry.path()).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name().into_string().ok()?;
        if entry.file_type().ok()?.is_dir() && store::is_finalized_session_name(&name) {
            sessions.push((name, entry.path()));
        }
    }
    if sessions.len() != 1 {
        return None;
    }
    let (session_dir, session_path) = sessions.pop()?;
    Some((crate_dir, session_dir, session_path))
}

#[cfg(unix)]
fn drop_restored_session(restored: &Path) {
    let _ = fs::remove_dir_all(restored);
}

/// Compresses and hashes a finalized incremental session into `<store>/v2/tmp/` outside all locks.
fn collect_incremental_session_for_store(
    store: &Store,
    k1: &str,
    crate_dir: &str,
    session_dir: &str,
    session_path: &Path,
    incr_max_bytes: u64,
    leaks: &SessionLeakScanner,
) -> Result<store::StagedIncrementalPack, String> {
    const UNREADABLE: &str = "the session cannot be read";
    fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, PathBuf, u64)>) -> Result<(), &'static str> {
        for entry in fs::read_dir(dir).map_err(|_| UNREADABLE)? {
            let entry = entry.map_err(|_| UNREADABLE)?;
            let name = entry.file_name().into_string().map_err(|_| UNREADABLE)?;
            if name.ends_with(".lock") || name.ends_with("-working") {
                continue;
            }
            let path = entry.path();
            let md = fs::symlink_metadata(&path).map_err(|_| UNREADABLE)?;
            let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
            if md.is_dir() {
                walk(&path, &rel, out)?;
            } else if md.is_file() {
                if out.len() >= store::MAX_INCR_FILES as usize {
                    return Err("the session has too many files");
                }
                out.push((rel, path, md.len()));
            } else {
                return Err("the session holds something other than files");
            }
        }
        Ok(())
    }

    let max_pack_bytes = store::max_incremental_pack_bytes(incr_max_bytes);
    let mut raw_files = Vec::new();
    walk(session_path, "", &mut raw_files)?;
    if raw_files.is_empty() {
        return Err("rustc left an empty session".to_owned());
    }
    let total_bytes = raw_files.iter().fold(0u64, |sum, (_, _, size)| sum.saturating_add(*size));
    let session_limit = store::MAX_INCREMENTAL_RAW_BYTES;
    if total_bytes > session_limit {
        return Err(format!("the session has {}, over the limit of {}", crate::size::human(total_bytes), crate::size::human(session_limit)));
    }
    raw_files.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let leaked = std::cell::RefCell::new(None);
    let staged = store.stage_incremental_pack(k1, crate_dir, session_dir, &raw_files, max_pack_bytes, leaks.max_len(), |data| {
        let found = leaks.find(data);
        if let Some(root) = found {
            *leaked.borrow_mut() = Some(root.to_owned());
        }
        found.is_some()
    });
    match staged {
        Ok(Ok(pack)) => Ok(pack),
        Ok(Err(store::PackRefusal::Leak)) => Err(format!("the session names {}", leaked.take().unwrap_or_default())),
        Ok(Err(store::PackRefusal::TooLarge)) => {
            Err(format!("the pack is over the limit of {} (a quarter of store.incr_max_size)", crate::size::human(max_pack_bytes)))
        }
        Ok(Err(store::PackRefusal::Unusable)) => Err(UNREADABLE.to_owned()),
        Err(e) => Err(format!("the store cannot take the pack: {e}")),
    }
}

fn install_fresh_session(real_incr_dir: &Path, crate_dir: &str, session_dir: &str, session_path: &Path) {
    let dest_crate = real_incr_dir.join(crate_dir);
    if store::has_finalized_incremental_session(&dest_crate) || fs::create_dir_all(&dest_crate).is_err()
        || store::has_finalized_incremental_session(&dest_crate)
    {
        return;
    }
    if let Some(lock_name) = store::incremental_session_lock_name(session_dir) {
        let mut opts = fs::File::options();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o644);
        let _ = opts.open(dest_crate.join(lock_name));
    }
    let dest = dest_crate.join(session_dir);
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    crate::cache_disk::record_install(session_path, &dest);
    let _ = fs::rename(session_path, dest);
}

fn expand_rel_out_dir_in_artifact(line: &[u8], rel: &str, abs: &str) -> Option<Vec<u8>> {
    if !contains(line, b"\"$message_type\":\"artifact\"") || !contains(line, rel.as_bytes()) {
        return None;
    }
    let text = std::str::from_utf8(line).ok()?;
    let abs_json = if cfg!(windows) && abs.contains('\\') { Cow::Owned(abs.replace('\\', r"\\")) } else { Cow::Borrowed(abs) };
    let (from_slash, to_slash) = (format!("\"artifact\":\"{rel}/"), format!("\"artifact\":\"{abs_json}/"));
    if text.contains(&from_slash) {
        return Some(text.replace(&from_slash, &to_slash).into_bytes());
    }
    let (from_exact, to_exact) = (format!("\"artifact\":\"{rel}\""), format!("\"artifact\":\"{abs_json}\""));
    text.contains(&from_exact).then(|| text.replace(&from_exact, &to_exact).into_bytes())
}

fn expand_rel_out_dir_in_depinfo<'a>(text: &'a str, rel: &str, abs: &str) -> Cow<'a, str> {
    let prefix = format!("{rel}/");
    if !text.contains(&prefix) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 128);
    let mut changed = false;
    for line in text.split_inclusive('\n') {
        if !line.starts_with('#')
            && let Some((lhs, rhs)) = line.split_once(": ")
            && let Some(rest) = lhs.strip_prefix(&prefix)
        {
            out.push_str(abs);
            out.push('/');
            out.push_str(rest);
            out.push_str(": ");
            out.push_str(rhs);
            changed = true;
        } else {
            out.push_str(line);
        }
    }
    if changed { Cow::Owned(out) } else { Cow::Borrowed(text) }
}

struct Unit<'a> {
    llvm_only_marker: Option<&'a Path>,
    uses_forge: bool,
    inline_retry: bool,
    ctx: &'a Ctx,
    inv: &'a Invocation<'a>,
    paths: &'a Paths,
    store: &'a Store,
    k1: String,
    complete: bool,
    build_script: Option<BuildScriptInputs>,
    sdkroot: Option<&'a str>,
    clippy: bool,
    incr: IncrementalPlan<'a>,
    key_parts: Option<KeyParts<'a>>,
    report: Option<&'a UnitReport>,
    guarded: bool,
}

struct KeyParts<'a> {
    cwd: &'a str,
    env: &'a BTreeMap<String, String>,
    extra: &'a [String],
    key_known: AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnitBackend {
    Forge,
    Llvm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UnitResult {
    code: i32,
    backend: UnitBackend,
}

/// Per-invocation report written by `rustc_codegen_forge` (dylib guard verdict, incremental witness, backend reuse).
struct UnitReport {
    path: PathBuf,
    token: String,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ReportOutcome {
    guard: GuardVerdict,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    incremental: Option<crate::cache_disk::WorkingSession>,
    reused: Vec<(String, String)>,
}

#[derive(Debug, Default, PartialEq, Eq)]
enum GuardVerdict {
    Clean,
    DylibLoaded(String),
    #[default]
    Unproven,
}

impl UnitReport {
    fn new(store: &Store) -> Option<UnitReport> {
        let id = format!("{:032x}", crate::private_tmp::random_u128());
        let path = store.unit_report_path(&id).ok()?;
        if fs::symlink_metadata(&path).is_ok() {
            return None;
        }
        Some(UnitReport { path, token: format!("{:032x}", crate::private_tmp::random_u128()) })
    }

    fn export(&self) {
        // SAFETY: the wrapper has one thread.
        unsafe {
            std::env::set_var("__FORGE_UNIT_REPORT", &self.path);
            std::env::set_var("__FORGE_UNIT_TOKEN", &self.token);
        }
    }

    fn unexport() {
        // SAFETY: the wrapper has one thread.
        unsafe {
            std::env::remove_var("__FORGE_UNIT_REPORT");
            std::env::remove_var("__FORGE_UNIT_TOKEN");
        }
    }

    fn reset(&self) {
        let _ = fs::remove_file(&self.path);
    }

    fn read(&self) -> ReportOutcome {
        fs::read_to_string(&self.path).map_or_else(|_| ReportOutcome::default(), |t| parse_unit_report(&t, &self.token))
    }
}

impl Drop for UnitReport {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Strict parser for [`UnitReport`]: `Clean` requires `armed <token>` first, one `clean <token>`, no unknown lines, and no `dylib`.
fn parse_unit_report(text: &str, token: &str) -> ReportOutcome {
    let mut out = ReportOutcome::default();
    let (armed, clean) = (format!("armed {token}"), format!("clean {token}"));
    let (mut first, mut cleans, mut strange, mut dylib) = (true, 0, false, None);
    for line in text.lines() {
        let was_first = std::mem::replace(&mut first, false);
        if let Some(path) = line.strip_prefix("dylib\t") {
            dylib.get_or_insert_with(|| path.to_owned());
        } else if let Some(rest) = line.strip_prefix("reuse library ") {
            match rest.split_once(' ') {
                Some((source, module)) if matches!(source, "store" | "local") && !module.is_empty() => {
                    out.reused.push((source.to_owned(), module.to_owned()));
                }
                _ => strange = true,
            }
        } else if let Some(rest) = line.strip_prefix("incremental ") {
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            if out.incremental.is_none()
                && let Some(session) = crate::cache_disk::WorkingSession::parse(rest, token)
            {
                out.incremental = Some(session);
                continue;
            }
            let _ = rest;
            strange = true;
        } else if line == armed && was_first {
        } else if line == clean {
            cleans += 1;
        } else {
            strange = true;
        }
    }
    let armed_first = text.lines().next() == Some(armed.as_str());
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if !armed_first || strange {
        out.incremental = None;
    }
    out.guard = match dylib {
        Some(path) => GuardVerdict::DylibLoaded(path),
        None if armed_first && cleans == 1 && !strange => GuardVerdict::Clean,
        None => GuardVerdict::Unproven,
    };
    out
}

pub(crate) const BACKEND_REUSE_EVENT: &str = "backend-reuse";
pub(crate) const IMPURE_EVENT: &str = "impure";
const IMPURE_MACRO_RAN: &str = "loads impure proc-macro (rustc loaded a host dylib)";
const IMPURE_MACRO_UNPROVEN: &str = "loads impure proc-macro (the dylib guard proved nothing)";
const DYLIB_GUARD_KEY: &str = "forge:dylib-guard=1";

fn dylib_guard_applies(inv: &Invocation, uses_forge: bool, clippy: bool) -> bool {
    uses_forge
        && !clippy
        && !inv.is_test
        && !inv.crate_types.is_empty()
        && inv.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"))
        && !is_wasm32(inv.effective_target())
}

fn add_method_bytes(method: Method, size: u64, cloned: &mut u64, hardlinked: &mut u64, copied: &mut u64) {
    match method {
        Method::Clone => *cloned = cloned.saturating_add(size),
        Method::Hardlink => *hardlinked = hardlinked.saturating_add(size),
        Method::Copy => *copied = copied.saturating_add(size),
    }
}

fn dominant_method(cloned: u64, hardlinked: u64, copied: u64) -> Method {
    if hardlinked > 0 && hardlinked >= cloned && hardlinked >= copied {
        Method::Hardlink
    } else if copied > 0 && copied > cloned && copied > hardlinked {
        Method::Copy
    } else {
        Method::Clone
    }
}

impl Unit<'_> {
    fn write_unit_sidecars(
        &self,
        path: &Path,
        sha: &str,
        stamp: Option<&str>,
        loads_mr: bool,
        loads_impure: ImpureDep,
        bytes: Option<&[u8]>,
        note_provenance: bool,
    ) {
        write_id_with_stamp(path, &self.k1, sha, self.complete, stamp);
        write_manifest_reader_with_stamp(path, loads_mr, sha, stamp, bytes);
        write_impure_macro_with_stamp(path, loads_impure, sha, stamp, bytes);
        if note_provenance {
            note_impure_provenance(path, self.inv, bytes);
        }
    }

    fn package<'s>(&'s self, parts: &'s KeyParts<'_>) -> &'s str {
        parts.env.get("CARGO_PKG_NAME").map(String::as_str).filter(|p| !p.is_empty()).unwrap_or(self.inv.crate_name)
    }

    fn key_record<'s>(&'s self, parts: &'s KeyParts<'_>) -> (&'s str, explain::KeyRecord) {
        let mut items = Vec::new();
        key_with_items(self.ctx, self.inv, parts.cwd, self.paths, parts.env, parts.extra, self.uses_forge, Some(&mut items));
        let var = |name| parts.env.get(name).map_or("", String::as_str);
        let package = self.package(parts);
        let kind = [self.inv.crate_types.join(",").as_str(), if self.inv.is_test { "test" } else { "" }].join(" ");
        let source = self.inv.hashed.iter().find(|(flag, _)| *flag == "input").map_or(String::new(), |(_, path)| explain_source(path, var("CARGO_MANIFEST_DIR"), self.paths));
        (package, explain::KeyRecord::new(package, var("CARGO_PKG_VERSION"), self.inv.crate_name, kind.trim(), &source, items))
    }

    fn record_key(&self, key: &str, k2: &str, m: &Manifest) {
        let Some(parts) = &self.key_parts else { return };
        let (package, record) = self.key_record(parts);
        let changed = if parts.key_known.load(Ordering::Relaxed) { self.changed_source(k2, m) } else { None };
        let why = match changed {
            Some(changed) => explain::sources(&changed),
            None => {
                let rkey = rendered_key(&self.k1, self.inv);
                let stored: Vec<explain::KeyRecord> = self.store.key_records(package, explain::MAX_RECORDS).into_iter()
                    .filter(|(k, _, _)| *k != key && *k != self.k1 && *k != rkey)
                    .filter_map(|(_, _, text)| explain::KeyRecord::parse(&text))
                    .collect();
                match explain::closest(&record, &stored) {
                    None => explain::new_unit(package, &record.version),
                    Some(changes) if changes.is_empty() => explain::sources("same key inputs as a stored unit"),
                    Some(changes) => explain::encode(&changes),
                }
            }
        };
        session_log(self.ctx, "explain", self.inv, 0, 0, &why);
        let _ = self.store.write_key_record(package, key, &record.to_text());
    }

    fn record_hit(&self, key: &str, manifest: &Path) {
        let Some(parts) = &self.key_parts else { return };
        if self.store.has_key_record(self.package(parts), key) {
            return;
        }
        let (package, record) = self.key_record(parts);
        let Ok(Some(_lock)) = self.store.write_lock() else { return };
        if fs::symlink_metadata(manifest).is_ok_and(|md| md.is_file()) {
            let _ = self.store.write_key_record(package, key, &record.to_text());
        }
    }

    fn changed_source(&self, k2: &str, now: &Manifest) -> Option<String> {
        let short = |path: &str| path.rsplit(['/', '\\']).take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("/");
        let differences = |old: &Manifest| {
            let mut out = Vec::new();
            let before: HashMap<&str, &str> = old.inputs.iter().map(|(p, sha)| (p.as_str(), sha.as_str())).collect();
            for (path, sha) in &now.inputs {
                match before.get(path.as_str()) {
                    Some(old) if old == sha => {}
                    Some(_) => out.push(format!("{} changed", short(path))),
                    None => out.push(format!("{} added", short(path))),
                }
            }
            out.extend(old.inputs.iter().filter(|(p, _)| !now.inputs.iter().any(|(q, _)| q == p)).map(|(p, _)| format!("{} removed", short(p))));
            let env_before: HashMap<&str, &Option<String>> = old.env.iter().map(|(k, v)| (k.as_str(), v)).collect();
            for (name, value) in &now.env {
                if env_before.get(name.as_str()) != Some(&value) {
                    out.push(format!("env!({name}) changed"));
                }
            }
            out.extend(old.env.iter().filter(|(k, _)| !now.env.iter().any(|(n, _)| n == k)).map(|(name, _)| format!("env!({name}) changed")));
            out
        };
        let keys = [self.k1.clone(), rendered_key(&self.k1, self.inv)];
        let closest = keys
            .iter()
            .flat_map(|k| self.store.manifests(k))
            .filter(|(path, _)| path.file_name().is_none_or(|name| name != k2))
            .map(|(_, old)| (differences(&old), std::cmp::Reverse(old.created)))
            .min_by_key(|(differences, newest)| (differences.len(), *newest));
        match closest {
            Some((differences, _)) if differences.len() > 1 => Some(format!("{} (+{} other)", differences[0], differences.len() - 1)),
            Some((differences, _)) => Some(differences.into_iter().next().unwrap_or_else(|| "same sources and env!() values as a stored unit".to_owned())),
            None => None,
        }
    }

    fn stored_under(&self, stderr: &str) -> Cow<'_, str> {
        if is_quiet(stderr) { Cow::Borrowed(&self.k1) } else { Cow::Owned(rendered_key(&self.k1, self.inv)) }
    }

    fn revalidate_watches(&self, compile_started: Option<SystemTime>) -> Result<(), &'static str> {
        if let Some(script) = &self.build_script {
            script.revalidate(self.paths, compile_started)?;
        }
        Ok(())
    }

    /// Restores a cached unit (`Ok(false)` means local build-script watches changed before publishing).
    fn restore(&self, key: &str, manifest: &Path, m: &Manifest) -> io::Result<bool> {
        let stderr = String::from_utf8(self.store.read_replay(&m.stderr)?).map_err(io::Error::other)?;
        let stdout = if m.stdout.is_empty() { Vec::new() } else { self.store.read_replay(&m.stdout)? };
        let stderr = self.paths.expand_template(&stderr).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "unresolved path in diagnostics"))?;
        let template = m.depinfo.as_ref().map(|(_, sha)| {
            String::from_utf8(self.store.read_replay(sha)?).map_err(io::Error::other)
        }).transpose()?;
        let dep = template.as_deref().map(|text| {
            self.paths.depinfo_paths(text, true).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ambiguous or unresolved dep-info path"))
        }).transpose()?;
        let bad = |rel: &str| rel.is_empty() || Path::new(rel).components().any(|c| !matches!(c, std::path::Component::Normal(_)));
        if m.outputs.iter().any(|o| bad(&o.rel)) || m.depinfo.as_ref().is_some_and(|(name, _)| bad(name)) {
            return Err(io::Error::other("bad path in manifest"));
        }
        if self.stored_under(&stderr) != key {
            return Err(io::Error::other("diagnostics rendered with unknown flags"));
        }
        let reported = reported_outputs(self.inv, &stderr).ok_or_else(|| io::Error::other("bad artifact path in manifest"))?;
        if reported.iter().any(|rel| m.outputs.iter().all(|o| o.rel != *rel)) {
            return Err(io::Error::other("a reported artifact is missing from the manifest"));
        }
        let writes_fresh_rmeta = m.outputs.iter().any(|o| is_ext(Path::new(&o.rel), "rmeta"));
        let has_exec_hardlink_output = m.outputs.iter().any(|o| self.inv.is_exec_hardlink_eligible_output(o));
        // Only allow cold-mtime optimizations (`.rmeta` clamping, shared `0555` exec hardlinks) on genuinely fresh profiles with no prior unit outputs.
        let cold_restore = fs::symlink_metadata(self.inv.out_dir.join(format!("{}.d", self.inv.output_stem()))).is_err()
            && m.outputs.iter().all(|o| fs::symlink_metadata(self.inv.out_dir.join(&o.rel)).is_err());
        let allow_cold_mtime = self.ctx.fresh_profile && cold_restore;
        let allow_exec_hardlink = store::link_mode() == store::LinkMode::Hardlink;
        let output_policy = |o: &Output| -> store::RestorePolicy {
            if o.exec {
                if allow_exec_hardlink && allow_cold_mtime && self.inv.is_exec_hardlink_eligible_output(o) {
                    store::RestorePolicy::AllowSharedExecHardlink
                } else {
                    store::RestorePolicy::NoHardlink
                }
            } else if writes_fresh_rmeta {
                store::RestorePolicy::AllowSharedHardlink
            } else {
                store::RestorePolicy::ExclusiveHardlinkOnly
            }
        };
        #[cfg(unix)]
        let dep_max_mtime = if allow_exec_hardlink && allow_cold_mtime && (writes_fresh_rmeta || has_exec_hardlink_output) {
            if std::env::var_os("OUT_DIR").is_some() { Some(SystemTime::now()) } else { max_extern_mtime(&self.inv.externs) }
        } else {
            None
        };
        #[cfg(not(unix))]
        let dep_max_mtime: Option<SystemTime> = {
            let _ = has_exec_hardlink_output;
            None
        };
        let total_size = m.outputs.iter().fold(0u64, |total, o| total.saturating_add(o.size));
        let workers = if m.outputs.len() >= 2 && total_size >= 256 * 1024 { m.outputs.len().min(4) } else { 1 };
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut staged = parallel_map(
            m.outputs.iter().collect(),
            workers,
            |o| {
                let mut scratch = Vec::new();
                self.store.stage_output_with_policy(o, self.inv.out_dir.join(&o.rel), &mut scratch, output_policy(o), dep_max_mtime)
            },
            Result::is_err,
        )
        .into_iter()
        .flatten()
        .collect::<io::Result<Vec<_>>>()?;
        #[cfg(unix)]
        if allow_exec_hardlink && allow_cold_mtime && writes_fresh_rmeta {
            let hardlinked_rlib_mtime = m.outputs.iter().zip(&staged)
                .filter(|(o, s)| s.method() == Method::Hardlink && is_ext(Path::new(&o.rel), "rlib"))
                .filter_map(|(_, s)| s.verified_mtime())
                .max();
            if let Some(rlib_mtime) = hardlinked_rlib_mtime {
                let target_mtime = dep_max_mtime.map_or(rlib_mtime, |d| d.max(rlib_mtime));
                for (o, s) in m.outputs.iter().zip(&mut staged) {
                    if s.method() == Method::Copy
                        && is_ext(Path::new(&o.rel), "rmeta")
                        && s.verified_mtime().is_none_or(|cur| target_mtime < cur)
                    {
                        let _ = s.set_copied_mtime(target_mtime);
                    }
                }
            }
        }
        let loads_mr = self.inv.loads_manifest_reader();
        let loads_impure = self.inv.loads_impure_macro();
        if self.revalidate_watches(None).is_err() {
            return Ok(false);
        }
        let (mut cloned_bytes, mut hardlinked_bytes, mut copied_bytes) = (0u64, 0u64, 0u64);
        for (o, staged) in m.outputs.iter().zip(staged) {
            let (dest, restored, identity) = staged.publish_with_identity()?;
            add_method_bytes(restored, o.size, &mut cloned_bytes, &mut hardlinked_bytes, &mut copied_bytes);
            let stamp = identity.as_ref().map(store::FileIdentity::stamp_string);
            self.write_unit_sidecars(&dest, &o.sha, stamp.as_deref(), loads_mr, loads_impure, None, true);
            crate::dev_dylib::record_rlib_graph(self.ctx, self.inv, &dest);
        }
        let method = dominant_method(cloned_bytes, hardlinked_bytes, copied_bytes);
        if let (Some((name, _)), Some(text)) = (&m.depinfo, dep) {
            fs::write(self.inv.out_dir.join(name), text.as_bytes())?;
        }
        if self.incr.stage_pending
            && let Some(incr_dir) = self.incr.cargo_dir
            && let Some(k2) = manifest.file_name().and_then(|s| s.to_str())
        {
            stage_pending_incremental(self.store, incr_dir, &self.inv.output_stem(), key, k2);
            #[cfg(unix)]
            if self.complete {
                snapshot::record(self.store, incr_dir, key, k2);
            }
        }
        self.store.touch(manifest);
        self.store.log_stat("hit", total_size, m.compile_ms, method);
        session_log(self.ctx, "hit", self.inv, total_size, m.compile_ms, method.name());
        let _ = io::stdout().write_all(&stdout);
        let _ = io::stderr().write_all(stderr.as_bytes());
        Ok(true)
    }

    fn survives_restored_crash(&self) -> bool {
        !self.ctx.llvm_asked && !refuses_llvm(self.ctx, self.inv)
    }

    fn runs_again_without_session(&self) -> bool {
        self.survives_restored_crash() && (!self.inline_retry || self.inv.llvm_link_needs_whole_libraries(true))
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_with_outcome(
        &self,
        compiler: &[String],
        args: &[String],
        extra: &[String],
        mut why_not: Option<&'static str>,
        prev_hashes: &HashMap<String, Option<HashedInput>>,
        linker_fallback: Option<&LinkerFallback>,
        dev_dylib_fallback: Option<&crate::dev_dylib::DevDylibFallback>,
    ) -> (UnitResult, store::InflightOutcome) {
        set_last_output_hash_count(0);
        let initial_backend = if self.uses_forge { UnitBackend::Forge } else { UnitBackend::Llvm };
        let warm_incr_fast = why_not == Some("incremental") && !self.ctx.cold;
        let skip_outputs = why_not.is_some() && !self.inv.can_be_extern();
        let target_dir = Path::new(&self.paths.target_dir);
        let loads_mr = if skip_outputs || warm_incr_fast { false } else { self.inv.loads_manifest_reader() };
        let loads_impure = if skip_outputs || warm_incr_fast { ImpureDep::Clean } else { self.inv.loads_impure_macro() };
        let side_effect_snapshot = why_not.is_none().then(|| SideEffectSnapshot::capture(self.inv, target_dir)).flatten();
        unlink_readonly_or_shared_outputs(self.inv.out_dir, &self.inv.output_stem());
        if warm_incr_fast && !skip_outputs {
            retire_warm_incr_records(self.inv);
        }
        let started = SystemTime::now();
        // Snapshot pre-existing outputs on filesystems with coarse mtimes (NTFS / Linux CLOCK_REALTIME_COARSE).
        #[cfg(any(windows, target_os = "linux"))]
        let before = (!skip_outputs && !warm_incr_fast).then(|| {
            collect_outputs(self.inv, UNIX_EPOCH, &HashSet::new(), None).ok().map(|files| {
                files.into_iter().map(|file| (file.path, file.modified)).collect::<HashMap<_, _>>()
            })
        }).flatten();
        #[cfg(not(any(windows, target_os = "linux")))]
        let before = None;
        let clock = Instant::now();
        let needle = memchr::memmem::Finder::new(self.paths.target_dir.as_bytes());
        #[cfg(windows)]
        let other_spellings = {
            let slash = self.paths.target_dir.replace('\\', "/");
            [win_utf16le(&self.paths.target_dir), win_utf16le(&slash), slash.into_bytes()]
        };
        let ws_scanner = self.paths.workspace.as_ref().map(Workspace::leak_scanner);
        #[derive(Clone, Copy)]
        enum Leak {
            Target,
            WorkspaceHard,
            WorkspaceCheckout,
        }
        let check_leaks = |data: &[u8]| -> Option<Leak> {
            let embeds_target = !self.paths.target_dir.is_empty() && needle.find(data).is_some();
            #[cfg(windows)]
            let embeds_target = embeds_target || other_spellings.iter().any(|n| contains(data, n));
            if embeds_target {
                Some(Leak::Target)
            } else {
                ws_scanner.as_ref().and_then(|s| s.classify(data)).map(|leak| match leak {
                    WorkspaceLeak::Hard => Leak::WorkspaceHard,
                    WorkspaceLeak::Checkout => Leak::WorkspaceCheckout,
                })
            }
        };
        struct PipelinedMeta {
            sha: String,
            size: u64,
            stamp: String,
            read_started: SystemTime,
            leak: Option<Leak>,
            data: Option<store::HashedBytes>,
        }
        let pipelined: std::cell::RefCell<HashMap<PathBuf, PipelinedMeta>> = Default::default();
        let pipelined_fast: std::cell::RefCell<HashMap<PathBuf, store::FileIdentity>> = Default::default();
        let output_hashes = std::sync::atomic::AtomicUsize::new(0);
        // Write metadata sidecars before forwarding the artifact line so pipelined dependents start immediately; defer leak scan to `after_line`.
        let before_line = |line: &[u8]| -> Option<(PathBuf, store::HashedBytes, Option<String>, SystemTime)> {
            if skip_outputs {
                return None;
            }
            if contains(line, b"\"emit\":\"metadata\"")
                && let Some(path) = std::str::from_utf8(line).ok().and_then(reported_artifact)
            {
                if warm_incr_fast {
                    let id = store::FileIdentity::from_path(&path);
                    write_warm_incr_records(self.inv, &path, id.as_ref().map(store::FileIdentity::stamp_string).as_deref());
                    if let Some(id) = id {
                        pipelined_fast.borrow_mut().insert(path, id);
                    }
                    return None;
                }
                let read_started = SystemTime::now();
                let Ok((data, stamp)) = read_with_stamp(&path) else { return None };
                output_hashes.fetch_add(1, Ordering::Relaxed);
                let hashed = store::HashedBytes::new(data);
                self.write_unit_sidecars(&path, hashed.sha(), stamp.as_deref(), loads_mr, loads_impure, Some(hashed.bytes()), false);
                return Some((path, hashed, stamp, read_started));
            }
            None
        };
        const MAX_BUFFERED_INGEST_BYTES: usize = 64 << 20;
        let buffer_outputs = self.store.prefers_buffered_ingest(self.inv.out_dir);
        let after_line = |pending: Option<(PathBuf, store::HashedBytes, Option<String>, SystemTime)>| {
            if let Some((path, hashed, stamp, read_started)) = pending {
                note_impure_provenance(&path, self.inv, Some(hashed.bytes()));
                let Some(stamp) = stamp else { return };
                let leak = why_not.is_none().then(|| check_leaks(hashed.bytes())).flatten();
                let (sha, size) = (hashed.sha().to_owned(), hashed.len() as u64);
                let data = (buffer_outputs
                    && hashed.len() <= MAX_BUFFERED_INGEST_BYTES
                    && why_not.is_none()
                    && !matches!(leak, Some(Leak::Target | Leak::WorkspaceHard)))
                    .then_some(hashed);
                pipelined.borrow_mut().insert(path, PipelinedMeta { sha, size, stamp, read_started, leak, data });
            }
        };
        let mut restored = None;
        #[cfg(unix)]
        let mut restored_session = None;
        if self.incr.materialize_pending
            && let Some(real_dir) = self.incr.cargo_dir
        {
            let restoring = Instant::now();
            restored = materialize_pending_incremental(self.store, real_dir, &self.inv.output_stem());
            if restored.is_some() {
                session_log(self.ctx, PACK_EVENT, self.inv, 0, restoring.elapsed().as_millis() as u64, PACK_RESTORED);
            }
        }
        let fresh_incr = if self.incr.fresh_on_miss && let Some(real_dir) = self.incr.cargo_dir {
            FreshIncrementalDir::create(real_dir).ok()
        } else {
            None
        };
        #[cfg(unix)]
        if why_not.is_none() && self.incr.store_session && let Some(fresh) = &fresh_incr {
            let restoring = Instant::now();
            if let Some((reference, session)) = snapshot::restore(self, fresh) {
                restored = Some(reference);
                restored_session = Some(session);
                session_log(self.ctx, PACK_EVENT, self.inv, 0, restoring.elapsed().as_millis() as u64, PACK_RESTORED);
            }
        }
        let mut compile_extra_buf;
        let compile_extra: &[String] = if let Some(fresh) = &fresh_incr {
            compile_extra_buf = Vec::with_capacity(extra.len() + 2);
            compile_extra_buf.extend_from_slice(extra);
            compile_extra_buf.push("-C".to_string());
            compile_extra_buf.push(format!("incremental={}", fresh.tmp.display()));
            &compile_extra_buf
        } else {
            extra
        };
        let bootstrap = self.uses_forge && self.ctx.rustc_bootstrap;
        let job = self.inv.job_profile();
        let first_stderr: Vec<u8>;
        let mut forward = Forward {
            hold_failure: self.inline_retry || restored.is_some() || linker_fallback.is_some() || dev_dylib_fallback.is_some(),
            hold_metadata: restored.is_some() && self.survives_restored_crash(),
            ..Forward::default()
        };
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let check_session = if !self.inv.is_check() || self.ctx.no_store || user_asks_incremental() {
            None
        } else {
            cargo_incremental_dir(args, self.inv.out_dir).and_then(|incr| {
                crate::cache_disk::CheckSession::before(&incr, self.inv.crate_name, self.inv.out_dir, &self.inv.output_stem())
            })
        };
        let mut run = run_rustc(
            compiler, args, compile_extra, self.sdkroot, bootstrap, Some(self.paths), Some(job.clone()),
            self.incr.rel_out_dir, &mut forward, &before_line, &after_line,
        );
        let confirm = run.as_ref().is_ok_and(|(exit, stderr, _)| crash_to_confirm(self.ctx, self.inv, *exit, stderr, started));
        let mut again = confirm;
        let mut crashed_on_restored = None;
        if let (Some(path), Ok((exit, stderr, _))) = (&restored, &run) {
            crashed_on_restored = restored_crash(*exit, stderr);
            if let Some(crash) = &mut crashed_on_restored {
                crash.kept = !forget_restored(path);
                let clean = match &fresh_incr {
                    Some(fresh) => fresh.reset().is_ok(),
                    None => !crash.kept,
                };
                again = clean && (confirm || self.runs_again_without_session());
            }
        }
        if again && let Ok((exit, stderr, _)) = &run {
            let first = *exit;
            let first_report = crashed_on_restored.as_ref().and_then(|_| ice_report(stderr));
            if crashed_on_restored.is_some() {
                first_stderr = stderr.clone();
                let held = forward.held.take().unwrap_or(Held { from: first_stderr.len(), passed: Vec::new() });
                for line in held.told(&first_stderr) {
                    *forward.seen.entry(line).or_default() += 1;
                }
                remove_partial_outputs(self.inv);
                forward.hold_metadata = false;
            }
            if let Some(report) = self.report {
                report.reset();
            }
            pipelined.borrow_mut().clear();
            pipelined_fast.borrow_mut().clear();
            if warm_incr_fast && !skip_outputs {
                retire_warm_incr_records(self.inv);
            }
            if let Some(fresh) = &fresh_incr {
                let _ = fresh.reset();
            }
            let first_crash = crashed_on_restored.take();
            run = run_rustc(
                compiler, args, compile_extra, self.sdkroot, bootstrap, Some(self.paths), Some(job),
                self.incr.rel_out_dir, &mut forward, &before_line, &after_line,
            );
            let compiled = run.as_ref().is_ok_and(|r| r.0.code == Some(0));
            if compiled && let Some(report) = first_report {
                let _ = fs::remove_file(report);
            }
            if let Some(crash) = first_crash.filter(|_| !confirm) {
                session_log(self.ctx, RESTORED_RETRY, self.inv, 0, 0, &crash.reason);
            } else if compiled {
                session_log(self.ctx, "hostretry", self.inv, 0, 0, &how_it_died(first));
            }
        }
        let (exit, stderr_all, stdout_all) = match run {
            Ok(r) => r,
            Err(e) => {
                eprintln!("forge: cannot run {}: {e}", compiler[0]);
                return (UnitResult { code: 1, backend: initial_backend }, store::InflightOutcome::Failed);
            }
        };
        let (mut retried, mut linker_retried) = (false, false);
        if exit.code != Some(0) {
            let rerun = Rerun {
                compiler, args, extra: compile_extra, sdkroot: self.sdkroot, bootstrap,
                paths: Some(self.paths), job: Some(self.inv.job_profile()), rel_out_dir: self.incr.rel_out_dir,
            };
            match handle_compile_failure(
                self.ctx, self.inv, self.llvm_only_marker, &rerun, exit, &stderr_all, forward.held.as_ref(),
                started, self.inline_retry, crashed_on_restored.as_ref(), linker_fallback, dev_dylib_fallback,
            ) {
                FailureOutcome::RetriedLlvm => retried = true,
                FailureOutcome::RetriedLinker => linker_retried = true,
                FailureOutcome::Failed(code) => {
                    return (UnitResult { code, backend: initial_backend }, store::InflightOutcome::Failed);
                }
            }
        } else {
            release_held(&stderr_all, forward.held.as_ref());
        }
        let backend = if retried { UnitBackend::Llvm } else { initial_backend };
        let ms = clock.elapsed().as_millis() as u64;
        if self.paths.remapped().next().is_some() || self.incr.rel_out_dir.is_some() {
            let path = self.inv.out_dir.join(format!("{}.d", self.inv.output_stem()));
            if let Ok(text) = fs::read_to_string(&path) {
                let mut updated = Cow::Borrowed(text.as_str());
                if let Some((rel, abs)) = self.incr.rel_out_dir
                    && let Cow::Owned(expanded) = expand_rel_out_dir_in_depinfo(&updated, rel, abs)
                {
                    updated = Cow::Owned(expanded);
                }
                if self.paths.remapped().any(|(dir, _)| updated.contains(dir)) {
                    updated = Cow::Owned(self.paths.unmap_depinfo(&updated));
                }
                if matches!(updated, Cow::Owned(_))
                    && let Err(e) = fs::write(&path, updated.as_bytes())
                {
                    eprintln!("forge: cannot write {}: {e}", path.display());
                    return (UnitResult { code: 1, backend }, store::InflightOutcome::Failed);
                }
            }
        }
        if retried {
            record_rlib_graph_for_unit(self.ctx, self.inv);
            session_log(self.ctx, "miss", self.inv, 0, ms, if crashed_on_restored.is_some() {
                "compiled with LLVM: rustc crashed on a restored session"
            } else {
                "compiled with LLVM: the Forge backend failed"
            });
            return (UnitResult { code: 0, backend: UnitBackend::Llvm }, store::InflightOutcome::Unshareable);
        }
        if linker_retried {
            return (UnitResult { code: 0, backend: initial_backend }, store::InflightOutcome::Unshareable);
        }
        let report = self.report.map(UnitReport::read).unwrap_or_default();
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if fresh_incr.is_none() {
            if let (Some(witness), Some(incr)) = (&report.incremental, self.incr.cargo_dir) {
                witness.record(incr, self.inv.crate_name);
            } else if let Some(check) = check_session {
                check.record();
            }
        }
        for (source, module) in &report.reused {
            session_log(self.ctx, BACKEND_REUSE_EVENT, self.inv, 0, 0, &format!("{source} {module}"));
        }
        if !report.reused.is_empty() {
            self.store.log_stat(BACKEND_REUSE_EVENT, 0, ms, store::Method::Copy);
        }
        if self.guarded && why_not.is_none() {
            why_not = match &report.guard {
                GuardVerdict::Clean => None,
                GuardVerdict::DylibLoaded(_) => Some(IMPURE_MACRO_RAN),
                GuardVerdict::Unproven => Some(IMPURE_MACRO_UNPROVEN),
            };
        }
        if self.ctx.explain && !warm_incr_fast && self.inv.loads_impure_macro().is_impure() {
            let outcome = match (&report.guard, self.guarded) {
                (_, false) => "the dylib guard does not cover this unit".to_owned(),
                (GuardVerdict::Clean, true) => "rustc loaded no host dylib".to_owned(),
                (GuardVerdict::DylibLoaded(path), true) => {
                    format!("rustc loaded {}", Path::new(path).file_name().map_or(Cow::Borrowed(path.as_str()), |n| n.to_string_lossy()))
                }
                (GuardVerdict::Unproven, true) => "the dylib guard proved nothing".to_owned(),
            };
            let who = self.inv.impure_provenance().map_or_else(|| "an impure proc-macro".to_owned(), Provenance::describe);
            session_log(self.ctx, IMPURE_EVENT, self.inv, 0, 0, &format!("{who}\x1f{}", outcome.replace(['\t', '\n', '\r'], " ")));
        }
        if why_not.is_none() && side_effect_snapshot.as_ref().is_some_and(SideEffectSnapshot::detect_mutations) {
            why_not = Some("proc-macro wrote untracked side-effect files");
        }
        #[cfg(unix)]
        if let Some(session) = &restored_session {
            drop_restored_session(session);
        }
        let located_session = fresh_incr.as_ref().and_then(|fresh| locate_finalized_session(&fresh.tmp));
        if let Some(reason) = why_not && skip_outputs {
            if let (Some(fresh), Some((crate_dir, session_dir, session_path))) = (&fresh_incr, &located_session) {
                install_fresh_session(&fresh.real_incr_dir, crate_dir, session_dir, session_path);
            }
            set_last_output_hash_count(output_hashes.load(Ordering::Relaxed));
            session_log(self.ctx, "miss", self.inv, 0, ms, reason);
            if self.incr.fresh_on_miss {
                log_pack_skipped(self.ctx, self.inv, &format!("the crate is not stored ({reason})"));
            }
            return (UnitResult { code: 0, backend }, store::InflightOutcome::Unshareable);
        }
        if let Some(reason) = why_not && warm_incr_fast {
            let mut fast_outputs = Vec::new();
            fn push_unique(out: &mut Vec<PathBuf>, path: PathBuf) {
                if !out.contains(&path) {
                    out.push(path);
                }
            }
            if let Some(reported) = reported_outputs(self.inv, &String::from_utf8_lossy(&stderr_all)) {
                for path in reported.into_iter().map(|rel| self.inv.out_dir.join(rel)).filter(|p| is_rlib_or_rmeta(p) || is_dylib_path(p)) {
                    push_unique(&mut fast_outputs, path);
                }
            }
            if fast_outputs.is_empty() && let Ok(outputs) = collect_outputs(self.inv, started, &HashSet::new(), None) {
                for path in outputs.into_iter().map(|o| o.path).filter(|p| is_rlib_or_rmeta(p) || is_dylib_path(p)) {
                    push_unique(&mut fast_outputs, path);
                }
            }
            if fast_outputs.is_empty() {
                let stem = self.inv.output_stem();
                for name in [format!("lib{stem}.rmeta"), format!("lib{stem}.rlib"), format!("lib{stem}.dylib"), format!("lib{stem}.so"), format!("{stem}.dll"), format!("lib{stem}.dll")] {
                    let path = self.inv.out_dir.join(name);
                    if path.is_file() {
                        push_unique(&mut fast_outputs, path);
                    }
                }
            }
            let mut bytes = 0u64;
            if !fast_outputs.is_empty() {
                let pipelined_fast = pipelined_fast.into_inner();
                for path in &fast_outputs {
                    let id = store::FileIdentity::from_path(path);
                    bytes += id.map_or_else(|| fs::metadata(path).map_or(0, |md| md.len()), |id| id.len);
                    if id.is_some() && pipelined_fast.get(path) == id.as_ref() {
                        continue;
                    }
                    write_warm_incr_records(self.inv, path, id.as_ref().map(store::FileIdentity::stamp_string).as_deref());
                    crate::dev_dylib::record_rlib_graph(self.ctx, self.inv, path);
                }
            }
            if let (Some(fresh), Some((crate_dir, session_dir, session_path))) = (&fresh_incr, &located_session) {
                install_fresh_session(&fresh.real_incr_dir, crate_dir, session_dir, session_path);
            }
            set_last_output_hash_count(output_hashes.load(Ordering::Relaxed));
            session_log(self.ctx, "miss", self.inv, bytes, ms, reason);
            return (UnitResult { code: 0, backend }, store::InflightOutcome::Unshareable);
        }
        let reported = reported_outputs(self.inv, &String::from_utf8_lossy(&stderr_all));
        if reported.is_none() {
            why_not = why_not.or(Some("output outside the output directory"));
        }
        let reported = reported.unwrap_or_default();
        let outputs = match collect_outputs(self.inv, started, &reported, before.as_ref()) {
            Ok(o) => o,
            Err(_) => {
                session_log(self.ctx, "miss", self.inv, 0, ms, "unreadable outputs");
                return (UnitResult { code: 0, backend }, store::InflightOutcome::Unshareable);
            }
        };
        let output_count = outputs.len();
        if reported.iter().any(|rel| outputs.iter().all(|o| o.rel != *rel)) {
            why_not = why_not.or(Some("a reported artifact is missing"));
        }
        struct RecordedOutput {
            path: PathBuf,
            output: Output,
            data: Option<store::HashedBytes>,
            expected_md: Option<fs::Metadata>,
        }
        let mut recorded: Vec<RecordedOutput> = Vec::with_capacity(output_count);
        let mut bytes = 0;
        let mut pipelined = pipelined.into_inner();
        let need_leak_check = why_not.is_none();
        let mut workspace_leaked = false;
        let mut record_leak = |leak: Option<Leak>, why_not: &mut Option<&'static str>| match leak {
            Some(Leak::Target) => *why_not = why_not.or(Some("output embeds the target directory")),
            Some(Leak::WorkspaceHard) => *why_not = why_not.or(Some("output embeds the workspace path")),
            Some(Leak::WorkspaceCheckout) => workspace_leaked = true,
            None => {}
        };
        let mut pending_outputs = Vec::new();
        for OutputFile { rel, path, exec, .. } in outputs {
            if let Some(meta) = pipelined.remove(&path)
                && settled_extern_stamp(&path, meta.read_started).as_deref() == Some(meta.stamp.as_str())
            {
                record_leak(meta.leak, &mut why_not);
                bytes += meta.size;
                recorded.push(RecordedOutput { path, output: Output { rel, sha: meta.sha, size: meta.size, exec }, data: meta.data, expected_md: None });
                continue;
            }
            pending_outputs.push((rel, path, exec));
        }
        let process_output = |(rel, path, exec): (String, PathBuf, bool)| -> Option<(RecordedOutput, Option<Leak>)> {
            let (data, stamp, expected_md) = read_with_stamp_and_metadata(&path).ok()?;
            output_hashes.fetch_add(1, Ordering::Relaxed);
            let hashed = store::HashedBytes::new(data);
            self.write_unit_sidecars(&path, hashed.sha(), stamp.as_deref(), loads_mr, loads_impure, Some(hashed.bytes()), true);
            let (size, sha) = (hashed.len() as u64, hashed.sha().to_owned());
            let (leak, kept) = if need_leak_check {
                if path.extension().is_some_and(|ext| ext == "forge-lto") {
                    let decoded = forge::ir::sidecar::decode(hashed.into_bytes()).ok()?;
                    (check_leaks(&decoded), None)
                } else {
                    let leak = check_leaks(hashed.bytes());
                    let kept = (buffer_outputs
                        && hashed.len() <= MAX_BUFFERED_INGEST_BYTES
                        && !matches!(leak, Some(Leak::Target | Leak::WorkspaceHard)))
                        .then_some(hashed);
                    (leak, kept)
                }
            } else {
                (None, None)
            };
            Some((RecordedOutput { path, output: Output { rel, sha, size, exec }, data: kept, expected_md }, leak))
        };
        let workers = pending_outputs.len().min(4);
        for (rec, leak) in parallel_map(pending_outputs, workers, process_output, |_| false).into_iter().flatten().flatten() {
            record_leak(leak, &mut why_not);
            bytes += rec.output.size;
            recorded.push(rec);
        }
        if recorded.len() != output_count {
            why_not = why_not.or(Some("unreadable outputs"));
        }
        if self.ctx.dev_dylib {
            for rec in &recorded {
                crate::dev_dylib::record_rlib_graph(self.ctx, self.inv, &rec.path);
            }
        }
        let mut pack_refused = None;
        let pending_incremental = if why_not.is_none() && self.incr.store_session && let Some(fresh) = &fresh_incr {
            let pack = match &located_session {
                Some((crate_dir, session_dir, session_path)) => match SessionLeakScanner::for_unit(self.paths, &fresh.tmp) {
                    Some(leaks) => {
                        let key = self.stored_under(&String::from_utf8_lossy(&stderr_all));
                        collect_incremental_session_for_store(self.store, &key, crate_dir, session_dir, session_path, self.incr.max_bytes, &leaks)
                    }
                    None => Err("a directory the session may name cannot be resolved".to_owned()),
                },
                None => Err("rustc left no finished session".to_owned()),
            };
            pack.map_err(|why| pack_refused = Some(why)).ok()
        } else {
            None
        };
        let stored = match why_not {
            Some(reason) => Err(reason),
            None => self.put(
                started, ms, recorded.into_iter().map(|r| (r.path, r.output, r.data, r.expected_md)).collect(),
                &stderr_all, &stdout_all, prev_hashes, workspace_leaked, pending_incremental,
            ),
        };
        if let (Some(fresh), Some((crate_dir, session_dir, session_path))) = (&fresh_incr, &located_session) {
            install_fresh_session(&fresh.real_incr_dir, crate_dir, session_dir, session_path);
        }
        let stored_err = stored.as_ref().err().copied();
        let outcome = match stored {
            Ok((method, shared)) => {
                self.store.log_stat("put", bytes, ms, method);
                session_log(self.ctx, "miss", self.inv, bytes, ms, if shared { "stored" } else { "stored for this checkout only" });
                if shared { store::InflightOutcome::Shared } else { store::InflightOutcome::Unshareable }
            }
            Err(why) => {
                session_log(self.ctx, "miss", self.inv, bytes, ms, why);
                store::InflightOutcome::Unshareable
            }
        };
        if self.incr.fresh_on_miss
            && let Some(why) = stored_err.map(|why| format!("the crate is not stored ({why})"))
                .or(self.incr.local_only.map(str::to_owned))
                .or(pack_refused)
        {
            log_pack_skipped(self.ctx, self.inv, &why);
        }
        set_last_output_hash_count(output_hashes.load(Ordering::Relaxed));
        (UnitResult { code: 0, backend }, outcome)
    }

    #[allow(clippy::too_many_arguments)]
    fn put(
        &self,
        started: SystemTime,
        ms: u64,
        mut outputs: Vec<(PathBuf, Output, Option<store::HashedBytes>, Option<fs::Metadata>)>,
        stderr: &[u8],
        stdout: &[u8],
        prev_hashes: &HashMap<String, Option<HashedInput>>,
        workspace_leaked: bool,
        mut pending_incremental: Option<store::StagedIncrementalPack>,
    ) -> Result<(Method, bool), &'static str> {
        if forge::ir::time::on_stderr() {
            return Err("FORGE_TIME prints timings to rustc's stderr");
        }
        let dep_name = format!("{}.d", self.inv.output_stem());
        let dep_text = fs::read_to_string(self.inv.out_dir.join(&dep_name)).map_err(|_| "no dep-info")?;
        let (files, env_deps) = parse_depinfo(&dep_text);
        let check_static_link = needs_static_native_link_check(self.inv, self.paths);
        let hash_one_source = |file: &Cow<'_, str>| -> Result<(String, String), &'static str> {
            let stored = self.paths.norm_input(file);
            let real = self.paths.resolve_input(&stored).ok_or("unresolvable source path")?;
            let md = fs::metadata(&real).map_err(|_| "missing source file")?;
            if md.modified().map_or(true, |t| t >= started) {
                return Err("source changed during the build");
            }
            if let Some(Some(cached)) = prev_hashes.get(stored.as_ref())
                && let Some(cached_stamp) = cached.stamp.as_deref()
                && settled_extern_stamp_with_metadata(&real, &md, cached.read_started).as_deref() == Some(cached_stamp)
                && (!self.clippy || cached.cargo_lint.is_some())
                && (!check_static_link || cached.static_native_link.is_some())
            {
                if self.clippy && cached.cargo_lint == Some(true) {
                    return Err(CARGO_LINTS);
                }
                if check_static_link && cached.static_native_link == Some(true) {
                    return Err("untracked build input");
                }
                let stored = match stored { Cow::Borrowed(_) => file.as_ref().to_owned(), Cow::Owned(s) => s };
                return Ok((stored, cached.sha.clone()));
            }
            let data = fs::read(&real).map_err(|_| "unreadable source file")?;
            if self.clippy && names_cargo_lint(&data) {
                return Err(CARGO_LINTS);
            }
            if check_static_link && source_links_static_native(&data) {
                return Err("untracked build input");
            }
            let stored = match stored { Cow::Borrowed(_) => file.as_ref().to_owned(), Cow::Owned(s) => s };
            Ok((stored, hash::hex_of(&data)))
        };
        let workers = if files.len() >= 16 { files.len().div_ceil(8).min(4) } else { 1 };
        let inputs = parallel_map(files.iter().collect(), workers, hash_one_source, Result::is_err)
            .into_iter()
            .flatten()
            .collect::<Result<Vec<_>, _>>()?;
        let mut env: Vec<_> = env_deps.into_iter().filter(|(k, _)| k != "OUT_DIR").map(|(k, v)| {
            (k, v.map(|v| match self.paths.norm(&v) { Cow::Borrowed(_) => v, Cow::Owned(s) => s }))
        }).collect();
        let mut shared = true;
        if let Some(ws) = &self.paths.workspace {
            const CHECKOUT: [&str; 2] = ["CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH"];
            let read = env.iter().any(|(k, v)| CHECKOUT.contains(&k.as_str()) && v.is_some());
            let expected_leak = read || self.inv.loads_manifest_reader() || self.inv.is_link();
            if workspace_leaked && !expected_leak {
                return Err("output embeds the workspace path");
            }
            shared = !read && !self.inv.loads_manifest_reader() && !workspace_leaked;
            if !shared && !env.iter().any(|(k, _)| k == CHECKOUT[0]) {
                env.push((CHECKOUT[0].to_owned(), Some(ws.manifest_dir.clone())));
            }
        } else if workspace_leaked {
            return Err("output embeds the workspace path");
        }
        let k2 = level2_key(&self.k1, &inputs, &env);
        let stderr_str = std::str::from_utf8(stderr).map_err(|_| "non-UTF-8 diagnostics")?;
        let key = self.stored_under(stderr_str);
        let io = |_| "store write failed";
        let stderr = self.paths.to_template(stderr_str).ok_or("unrelocatable diagnostics")?;
        let dep = self.paths.depinfo_paths(&dep_text, false).ok_or("unrelocatable dep-info")?;
        if let Some(ws) = &self.paths.workspace
            && [stderr.as_bytes(), dep.as_bytes(), stdout].iter().any(|text| ws.leaks_into(text))
        {
            return Err("messages or dep-info embed the workspace path");
        }
        self.revalidate_watches(Some(started))?;
        let Some(_lock) = self.store.write_lock().map_err(io)? else { return Err("the store is being collected") };
        let writes_fresh_rmeta = outputs.iter().any(|(_, o, _, _)| is_ext(Path::new(&o.rel), "rmeta"));
        let allow_exec_hardlink = store::link_mode() == store::LinkMode::Hardlink;
        #[cfg(unix)]
        let exec_min_mtime = if allow_exec_hardlink && outputs.iter().any(|(_, o, _, _)| self.inv.is_exec_hardlink_eligible_output(o)) {
            max_extern_mtime(&self.inv.externs).map_or(started, |dep| dep.max(started))
        } else {
            started
        };
        #[cfg(not(unix))]
        let exec_min_mtime = started;
        let loads_mr = self.inv.loads_manifest_reader();
        let loads_impure = self.inv.loads_impure_macro();
        let (mut cloned_bytes, mut hardlinked_bytes, mut copied_bytes) = (0u64, 0u64, 0u64);
        for (path, o, data, expected_md) in &mut outputs {
            let ingest_policy = if o.exec {
                if allow_exec_hardlink && self.inv.is_exec_hardlink_eligible_output(o) {
                    store::IngestPolicy::AllowSharedExecHardlink(exec_min_mtime)
                } else {
                    store::IngestPolicy::NoHardlink
                }
            } else if !store::hardlink_eligible_path(path) {
                store::IngestPolicy::NoHardlink
            } else if writes_fresh_rmeta {
                store::IngestPolicy::AllowSharedHardlink
            } else {
                store::IngestPolicy::ExclusiveHardlinkOnly
            };
            let ingested = match data.take() {
                Some(hashed) => self.store.ingest_hashed_file_with_policy(path, &hashed, ingest_policy, expected_md.as_ref()),
                None => self.store.ingest_file_with_policy(path, &o.sha, ingest_policy, expected_md.as_ref()),
            }
            .map_err(io)?;
            add_method_bytes(ingested, o.size, &mut cloned_bytes, &mut hardlinked_bytes, &mut copied_bytes);
            // Refresh sidecar stamps after hardlink-back (whose chmod/link updates `st_ctime`).
            if ingested == Method::Hardlink
                && let Ok(md) = fs::symlink_metadata(path.as_path())
                && md.is_file()
                && md.len() == o.size
                && let Some(stamp) = extern_stamp_path_with_metadata(path, &md)
            {
                self.write_unit_sidecars(path, &o.sha, Some(&stamp), loads_mr, loads_impure, None, true);
            }
        }
        let method = dominant_method(cloned_bytes, hardlinked_bytes, copied_bytes);
        // Publish optional incremental pack under fixed lock order (`v2/gc.lock` -> `v2/incr.lock`) before writing the manifest.
        let mut wrote_incr_pack = false;
        if let Some(staged) = pending_incremental.take() {
            let bytes = staged.pack.compressed_bytes;
            match self.store.write_incremental_pack(&key, &k2, staged) {
                Ok(true) => {
                    wrote_incr_pack = true;
                    session_log(self.ctx, PACK_EVENT, self.inv, bytes, 0, PACK_STORED);
                }
                Ok(false) => log_pack_skipped(self.ctx, self.inv, "the incremental store lock is busy"),
                Err(e) => log_pack_skipped(self.ctx, self.inv, &format!("cannot publish incremental pack: {e}")),
            }
        }
        let m = Manifest {
            crate_name: self.inv.crate_name.to_owned(),
            created: store::now_secs(),
            compile_ms: ms,
            final_link: self.inv.links_final_artifact(),
            inputs,
            env,
            outputs: outputs.into_iter().map(|(_, o, _, _)| o).collect(),
            depinfo: Some((dep_name, self.store.ingest_replay(dep.as_bytes()).map_err(io)?)),
            stderr: self.store.ingest_replay(stderr.as_bytes()).map_err(io)?,
            stdout: if stdout.is_empty() { String::new() } else { self.store.ingest_replay(stdout).map_err(io)? },
        };
        self.store.write_manifest(&key, &k2, &m).map_err(io)?;
        self.record_key(&key, &k2, &m);
        drop(_lock);
        if wrote_incr_pack {
            #[cfg(unix)]
            if shared && self.complete && let Some(incr_dir) = self.incr.cargo_dir {
                snapshot::record(self.store, incr_dir, &key, &k2);
            }
            self.store.maybe_gc_incremental(self.incr.max_bytes);
        }
        self.upload_s3(&key, &k2, &m);
        Ok((method, shared))
    }

    fn resolve_s3_client(&self) -> Option<crate::s3::S3Client> {
        if self.ctx.no_store
            || self.inv.is_link()
            || self.inv.is_target_cpu_native()
            || crate::s3::is_offline()
            || crate::s3::is_breaker_tripped(self.ctx.session.as_deref())
        {
            return None;
        }
        match crate::s3::resolve_active_config(&store::forge_home()) {
            Ok(Some(cfg)) => Some(crate::s3::S3Client::new(cfg)),
            Ok(None) => None,
            Err(why) => {
                self.note_s3_error(&crate::s3::S3Error::TransportOrRemote(why));
                None
            }
        }
    }

    fn note_s3_error(&self, err: &crate::s3::S3Error) {
        self.store.log_stat("s3-err", 0, 0, Method::Copy);
        let detail = err.message().replace(['\t', '\r', '\n'], " ");
        if !err.should_trip_breaker() || crate::s3::trip_breaker(self.ctx.session.as_deref(), &detail) {
            session_log(self.ctx, "s3-err", self.inv, 0, 0, &detail);
        }
    }

    /// Queries the S3 L2 cache on local miss, verifies all blobs/digests, installs into L1, and restores. Fail-open.
    fn try_fetch_s3(&self, hashes: &mut HashMap<String, Option<HashedInput>>, check_static_link: bool) -> bool {
        let Some(client) = self.resolve_s3_client() else { return false };
        let rkey = rendered_key(&self.k1, self.inv);
        let mut tripped = false;

        for key in [self.k1.as_str(), rkey.as_str()] {
            let (remote_k2, manifest, manifest_wire_bytes) = match client.get_unit_manifest(key) {
                Ok(Some(found)) => found,
                Ok(None) => continue,
                Err(e) => {
                    self.note_s3_error(&e);
                    if e.should_trip_breaker() {
                        tripped = true;
                        break;
                    }
                    continue;
                }
            };
            if !inputs_match(&manifest, self.paths, self.clippy, check_static_link, |k| (!crate::s3::is_s3_env(k)).then(|| std::env::var(k).ok()).flatten(), hashes) {
                continue;
            }
            if level2_key(&self.k1, &manifest.inputs, &manifest.env) != remote_k2 {
                self.note_s3_error(&crate::s3::S3Error::Integrity("remote unit manifest k2 digest does not match inputs".into()));
                continue;
            }
            // Hold local shared write_lock so GC cannot sweep staged/published blobs before the manifest lands.
            let Ok(Some(_lock)) = self.store.write_lock() else { return false };
            struct StagedBlobs(Vec<(String, PathBuf)>);
            impl Drop for StagedBlobs {
                fn drop(&mut self) {
                    for (_, path) in self.0.drain(..) {
                        let _ = fs::remove_file(path);
                    }
                }
            }
            let referenced = crate::s3::manifest_referenced_blobs(&manifest);
            let (mut total_wire_bytes, mut staged, mut fetch_ok) = (manifest_wire_bytes, StagedBlobs(Vec::new()), true);
            for (sha, expected_size) in &referenced {
                if self.store.has_blob(sha, *expected_size) {
                    continue;
                }
                let Ok((tmp_path, file)) = self.store.create_staged_blob() else { return false };
                staged.0.push((sha.clone(), tmp_path));
                match client.get_blob_to_writer(sha, *expected_size, io::BufWriter::new(file)) {
                    Ok(Some(wire_bytes)) => total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes),
                    Ok(None) => {
                        fetch_ok = false;
                        break;
                    }
                    Err(crate::s3::BlobWriteError::S3(e)) => {
                        self.note_s3_error(&e);
                        tripped |= e.should_trip_breaker();
                        fetch_ok = false;
                        break;
                    }
                    Err(crate::s3::BlobWriteError::LocalIo) => return false,
                }
            }
            if !fetch_ok {
                drop(staged);
                drop(_lock);
                if tripped {
                    break;
                }
                continue;
            }
            while let Some((sha, tmp_path)) = staged.0.pop() {
                if self.store.publish_staged_blob(&sha, &tmp_path).is_err() {
                    return false;
                }
            }
            if self.store.write_manifest(key, &remote_k2, &manifest).is_err() {
                return false;
            }
            drop(_lock);

            let manifest_path = self.store.unit_manifest_path(key, &remote_k2);
            match self.restore(key, &manifest_path, &manifest) {
                Ok(false) => return false,
                Ok(true) => {
                    self.record_hit(key, &manifest_path);
                    self.store.log_stat("s3-hit", total_wire_bytes, manifest.compile_ms, Method::Copy);
                    session_log(self.ctx, "s3-hit", self.inv, total_wire_bytes, manifest.compile_ms, "s3");
                    return true;
                }
                Err(_) => {
                    let _ = fs::remove_file(&manifest_path);
                }
            }
        }
        if !tripped {
            self.store.log_stat("s3-miss", 0, 0, Method::Copy);
        }
        false
    }

    /// Uploads a newly stored L1 unit to S3 (blobs first, manifest last; HEAD before PUT). Fail-open.
    fn upload_s3(&self, key: &str, k2: &str, m: &Manifest) {
        let Some(client) = self.resolve_s3_client() else { return };
        if client.is_read_only() || !client.has_credentials() {
            return;
        }
        let referenced = crate::s3::manifest_referenced_blobs(m);
        if referenced.iter().any(|(sha, expected_size)| {
            expected_size.or_else(|| self.store.blob_size(sha)).is_some_and(|sz| sz > crate::s3::MAX_BLOB_DECOMPRESSED as u64)
        }) {
            return;
        }
        let mut total_wire_bytes = 0u64;
        for (sha, _) in &referenced {
            match client.head_blob(sha) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(e) => {
                    self.note_s3_error(&e);
                    return;
                }
            }
            let put_res = match self.store.read_verified_compressed_blob(sha, crate::s3::MAX_BLOB_DECOMPRESSED, crate::s3::MAX_BLOB_COMPRESSED) {
                Ok(Some(zst_bytes)) => client.put_compressed_blob(sha, zst_bytes),
                Ok(None) => {
                    let Ok(raw) = self.store.read_blob(sha) else { return };
                    if raw.len() > crate::s3::MAX_BLOB_DECOMPRESSED {
                        return;
                    }
                    client.put_blob(sha, &raw)
                }
                Err(_) => return,
            };
            match put_res {
                Ok(wire_bytes) => total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes),
                Err(crate::s3::S3Error::Integrity(_)) => return,
                Err(e) => {
                    self.note_s3_error(&e);
                    return;
                }
            }
        }
        match client.put_unit_manifest(key, k2, m) {
            Ok(wire_bytes) => {
                total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes);
                self.store.log_stat("s3-put", total_wire_bytes, 0, Method::Copy);
                session_log(self.ctx, "s3-put", self.inv, total_wire_bytes, 0, "s3");
            }
            Err(crate::s3::S3Error::Integrity(_)) => {}
            Err(e) => self.note_s3_error(&e),
        }
    }
}

pub(crate) fn is_sysroot_crate(args: &[String]) -> bool {
    args.windows(2).any(|w| w[0] == "-Z" && same_flag_name(&w[1], "force-unstable-if-unmarked"))
        || args.iter().any(|a| a.strip_prefix("-Z").is_some_and(|v| same_flag_name(v, "force-unstable-if-unmarked")))
}

fn rust_src_root(args: &[String]) -> Option<&str> {
    args.iter().filter(|a| a.ends_with(".rs")).find_map(|a| {
        ["/lib/rustlib/src/rust/library/", "\\lib\\rustlib\\src\\rust\\library\\"]
            .iter()
            .find_map(|marker| a.find(marker).map(|at| &a[..at + "/lib/rustlib/src/rust".len()]))
    })
}

#[cfg(windows)]
fn stdin_is_null() -> bool {
    use std::os::windows::io::AsRawHandle;
    windows_null_handle(io::stdin().as_raw_handle())
}

#[cfg(windows)]
fn windows_null_handle(handle: std::os::windows::io::RawHandle) -> bool {
    use std::ffi::c_void;
    // GetFileType also identifies consoles and serial ports as character
    // devices. Query the existing handle's object name without reading it.
    #[link(name = "kernel32")]
    unsafe extern "system" { fn GetFileType(handle: *mut c_void) -> u32; }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQueryObject(handle: *mut c_void, class: i32, info: *mut c_void, len: u32, returned: *mut u32) -> i32;
    }
    const FILE_TYPE_CHAR: u32 = 2;
    const OBJECT_NAME_INFORMATION: i32 = 1;
    #[repr(C)]
    struct Name {
        len: u16,
        capacity: u16,
        buffer: *const u16,
        text: [u16; 13],
    }
    let mut name = Name { len: 0, capacity: 0, buffer: std::ptr::null(), text: [0; 13] };
    // The synchronous call writes into this aligned buffer. Compare only
    // when the returned string designates the inline storage we provided.
    unsafe {
        GetFileType(handle) == FILE_TYPE_CHAR
            && NtQueryObject(handle, OBJECT_NAME_INFORMATION, (&raw mut name).cast(), size_of::<Name>() as u32, std::ptr::null_mut()) == 0
            && name.buffer == name.text.as_ptr()
            && name.len == 24
            && name.text[..12].iter().copied().eq(r"\Device\Null".encode_utf16())
    }
}

#[cfg(unix)]
fn stdin_is_null() -> bool {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    match (fs::metadata("/dev/fd/0"), fs::metadata("/dev/null")) {
        (Ok(a), Ok(b)) => a.file_type().is_char_device() && a.rdev() == b.rdev(),
        _ => false,
    }
}

fn probe_key(ctx: &Ctx, rustc: &str, args: &[String], env: impl Iterator<Item = (String, String)>) -> Option<String> {
    let version = matches!(args, [a] if a == "-vV");
    let (mut target_info, mut prints, mut i) = (args.first().is_some_and(|a| a == "-"), false, 1);
    while target_info && i < args.len() {
        let a = args[i].as_str();
        i += 1;
        if a == "--print" || a.starts_with("--print=") {
            let value = a.strip_prefix("--print=").or_else(|| {
                let v = args.get(i)?;
                i += 1;
                Some(v.as_str())
            });
            target_info = matches!(value, Some("file-names" | "sysroot" | "split-debuginfo" | "crate-name" | "cfg"));
            prints = true;
            continue;
        }
        if let Some(option) = a.strip_prefix("-Z") {
            let option = if option.is_empty() {
                let v = args.get(i)?;
                i += 1;
                v.as_str()
            } else {
                option
            };
            target_info = matches!(option.split('=').next(), Some("threads" | "unstable-options"));
            continue;
        }
        let two = matches!(a, "--crate-name" | "--crate-type" | "--target" | "--cfg" | "--check-cfg" | "-C");
        let one = ["--crate-type=", "--target=", "--cfg=", "--check-cfg=", "-C", "-W", "-A"].iter().any(|p| a.starts_with(p));
        if two && i < args.len() {
            i += 1;
        } else if !one {
            target_info = false;
        }
    }
    if !(version || (target_info && prints)) || args.iter().any(|a| a.contains("native")) {
        return None;
    }
    let mut h = Hasher::derive_key("forge store v3 probe");
    h.field(&ctx.rustc_id);
    h.field(rustc);
    let identity = fs::metadata(rustc)
        .map(|md| extern_stamp_path_with_metadata(Path::new(rustc), &md).unwrap_or_else(|| stamp(&md)))
        .unwrap_or_default();
    h.field(identity);
    for a in args {
        h.field(a);
        for file in mentioned_files(a, Path::new(".")) {
            h.field(file_sha(&file)?);
        }
    }
    #[cfg(windows)]
    let env = env.map(|(mut name, value)| {
        name.make_ascii_uppercase();
        (name, value)
    });
    let env: BTreeMap<String, String> = env.filter(|(k, _)| k.starts_with("RUST") || k.ends_with("_DEPLOYMENT_TARGET")).collect();
    if env.contains_key("RUST_TARGET_PATH") {
        return None;
    }
    for (k, v) in &env {
        h.field(k);
        h.field(v);
    }
    Some(h.hex())
}

fn probe_streams(record: &[u8]) -> Option<(&[u8], &[u8])> {
    let newline = record.iter().position(|&b| b == b'\n')?;
    let length = std::str::from_utf8(&record[..newline]).ok()?.parse().ok()?;
    record[newline + 1..].split_at_checked(length)
}

/// Caches Cargo's toolchain probe calls (`rustc -vV` and `rustc - --print=...`) in `$FORGE_HOME/cache`.
fn probe(ctx: &Ctx, rustc: &str, args: &[String]) -> Option<i32> {
    if !matches!(args.first().map(String::as_str), Some("-vV" | "-"))
        || std::env::var_os("FORGE_NO_PROBE_CACHE").is_some_and(|v| !v.is_empty() && v != "0")
    {
        return None;
    }
    let key = probe_key(ctx, rustc, args, std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?))))?;
    if args[0] == "-" && !stdin_is_null() {
        return None;
    }
    let dir = store::forge_home().join("cache");
    let file = dir.join(format!("probe-{}", &key[..32]));
    if let Ok(data) = fs::read(&file)
        && let Some((stdout, stderr)) = probe_streams(&data)
    {
        let _ = io::stdout().write_all(stdout);
        let _ = io::stderr().write_all(stderr);
        return Some(0);
    }
    let mut probe_cmd = Command::new(rustc);
    probe_cmd.args(args).stdin(Stdio::null());
    crate::s3::strip_child_env(&mut probe_cmd);
    let out = crate::child::output(&mut probe_cmd).ok()?;
    if out.status.success() {
        let mut data = format!("{}\n", out.stdout.len()).into_bytes();
        data.extend_from_slice(&out.stdout);
        data.extend_from_slice(&out.stderr);
        let tmp = dir.join(format!("probe-{}.tmp{}", &key[..32], std::process::id()));
        if store::create_private_dir_all(&dir).is_ok() && fs::write(&tmp, data).is_ok() {
            let _ = fs::rename(&tmp, &file);
        }
    }
    let _ = io::stdout().write_all(&out.stdout);
    let _ = io::stderr().write_all(&out.stderr);
    Some(out.status.code().unwrap_or(1))
}

/// Detects when an unwrapped non-direct `rustc` wrapper resolves a different `rustc -vV` from another `cwd`.
fn undirect_rustc_mismatched(rustc: &str) -> bool {
    let Some(expected_hash) = std::env::var("__FORGE_RUSTC_VERSION_HASH").ok().filter(|v| !v.is_empty()) else { return false };
    let Some(verified_dir) = std::env::var_os("__FORGE_RUSTC_UNDIRECT_DIR").filter(|v| !v.is_empty()) else { return false };
    if let Ok(cwd) = std::env::current_dir() {
        let verified = PathBuf::from(verified_dir);
        if cwd == verified || matches!((cwd.canonicalize(), verified.canonicalize()), (Ok(a), Ok(b)) if a == b) {
            return false;
        }
    }
    let mut cmd = Command::new(rustc);
    cmd.arg("-vV").stdin(Stdio::null());
    crate::s3::strip_child_env(&mut cmd);
    let Ok(out) = crate::child::output(&mut cmd) else { return true };
    if !out.status.success() {
        return true;
    }
    let Ok(version) = String::from_utf8(out.stdout) else { return true };
    let mut vh = Hasher::derive_key("forge store v3 rustc version");
    vh.field(&version);
    vh.hex() != expected_hash
}

fn drop_build_time_profiles() {
    if std::env::var_os(PGO_GEN_ENV).is_some_and(|v| !v.is_empty()) {
        // SAFETY: the wrapper has one thread.
        unsafe { std::env::set_var(PGO_GEN_OUT_ENV, PGO_NOWHERE) };
    }
}

/// Entry point for `RUSTC_WRAPPER`: `args` is `<rustc> <rustc args...>` (or `<wrapper> <rustc> <args...>`).
pub fn run(args: &[String]) -> i32 {
    let Some((compiler, rargs)) = split_compiler(args) else { return 2 };
    drop_build_time_profiles();
    let Some(mut ctx) = Ctx::from_env() else { return exec_plain(compiler, rargs, &[], None, false) };
    let undirect_mismatch = compiler.last().is_some_and(|rustc| undirect_rustc_mismatched(rustc));
    if undirect_mismatch || opaque_wrapper(compiler) {
        ctx.no_store = true;
    }
    if !undirect_mismatch && probe_cacheable(compiler) && let Some(code) = probe(&ctx, &compiler[0], rargs) {
        return code;
    }
    let file_args;
    let expanded = if let [arg] = rargs && let Some(path) = arg.strip_prefix('@') {
        let Ok(text) = fs::read_to_string(path) else { return exec_plain(compiler, rargs, &[], None, false) };
        file_args = text.lines().map(str::to_owned).collect::<Vec<_>>();
        &file_args
    } else {
        rargs
    };
    if !std::ptr::eq(expanded, rargs) && expanded.iter().any(|a| a == "--") {
        return exec_plain(compiler, rargs, &[], None, false);
    }
    let Some(mut inv) = Invocation::parse(expanded.iter().map(String::as_str)) else {
        return exec_plain(compiler, rargs, &[], None, false);
    };
    if inv.pgo_host_code(&ctx, std::env::var_os("CARGO_BIN_NAME").is_some(), std::env::var(PGO_HOST_ENV).ok().as_deref()) {
        for name in PGO_ENV {
            // SAFETY: the wrapper has one thread.
            unsafe { std::env::remove_var(name) };
        }
    }
    let is_response_file = !std::ptr::eq(expanded, rargs);
    let user_asks_incremental = user_asks_incremental();
    let lib_env = std::env::var_os("LIB");
    let whole_args;
    let (mut cargo_incr_dir, mut warm_cargo_incr) = (None, false);
    let eligible_incr = !ctx.no_store
        && inv.uncacheable == Some("incremental")
        && !is_response_file
        && !user_asks_incremental
        && inv.strip_cold_incremental(lib_env.as_deref())
        && !inv.loads_impure_macro().is_impure();
    let rargs = if ctx.cold && eligible_incr && let Some((args, incr_dir)) = take_cargo_incremental(rargs, inv.out_dir) {
        inv.uncacheable = None;
        cargo_incr_dir = Some(incr_dir);
        whole_args = args;
        &whole_args[..]
    } else {
        if !ctx.cold && eligible_incr && let Some(incr_dir) = cargo_incremental_dir(rargs, inv.out_dir) {
            cargo_incr_dir = Some(incr_dir);
            warm_cargo_incr = true;
        }
        rargs
    };

    let depinfo = inv.emit.contains(&"dep-info").then(|| inv.out_dir.join(format!("{}.d", inv.output_stem())));
    let apple = inv.target.map_or(cfg!(target_vendor = "apple"), |t| t.contains("-apple-"));
    let timed = crate::timings::enabled().then(|| {
        let target = inv.target.map_or_else(|| ctx.host.clone(), str::to_string);
        (crate::timings::now_us(), inv.crate_name.to_string(), target, inv.crate_types.join(","))
    });
    let scope = inv.config_scope(&ctx);
    let code = run_invocation(ctx, inv, compiler, rargs, expanded, is_response_file, cargo_incr_dir.as_deref(), warm_cargo_incr);
    if let Some((start, name, target, types)) = timed {
        crate::timings::record_unit(&name, &target, &types, start);
    }
    if code == 0 && let Some(path) = depinfo {
        let mut deps = vec![(scope.env(), std::env::var(scope.env()).ok())];
        if apple {
            deps.extend(APPLE_TOOL_ENV.iter().map(|&k| (k, std::env::var(k).ok())));
        }
        if is_clippy_driver(&compiler[0]) {
            const NAME: &str = "CLIPPY_DISABLE_DOCS_LINKS";
            deps.push((NAME, std::env::var(NAME).ok()));
        }
        if let Err(e) = record_config_dependencies(&path, &deps) {
            eprintln!("forge: cannot record compiler configuration in {}: {e}", path.display());
            return 1;
        }
    }
    code
}

fn user_asks_incremental() -> bool {
    std::env::vars_os().any(|(k, v)| asks_for_incremental(&k.to_string_lossy(), &v.to_string_lossy()))
}

fn asks_for_incremental(name: &str, value: &str) -> bool {
    name.ends_with("RUSTFLAGS") && value.contains("incremental=")
}

fn find_cargo_incremental(args: &[String], out_dir: &Path) -> Option<(usize, PathBuf)> {
    let mut found: Option<(usize, PathBuf)> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let inline = arg.strip_prefix("-Cincremental=").or_else(|| arg.strip_prefix("--codegen=incremental="));
        let separate = (arg == "-C" || arg == "--codegen").then(|| args.get(i + 1)?.strip_prefix("incremental=")).flatten();
        let Some(dir) = inline.or(separate).map(Path::new) else {
            i += 1;
            continue;
        };
        if inline.is_some() || dir.file_name()? != "incremental" || !out_dir.starts_with(dir.parent()?) {
            return None;
        }
        if found.replace((i, dir.to_path_buf())).is_some() {
            return None;
        }
        i += 2;
    }
    found
}

fn take_cargo_incremental(args: &[String], out_dir: &Path) -> Option<(Vec<String>, PathBuf)> {
    let (idx, dir) = find_cargo_incremental(args, out_dir)?;
    let mut out = Vec::with_capacity(args.len() - 2);
    out.extend_from_slice(&args[..idx]);
    out.extend_from_slice(&args[idx + 2..]);
    Some((out, dir))
}

fn cargo_incremental_dir(args: &[String], out_dir: &Path) -> Option<PathBuf> {
    find_cargo_incremental(args, out_dir).map(|(_, dir)| dir)
}

fn relative_out_dir(cwd: &Path, out_dir: &Path) -> Option<String> {
    let rel = if let Ok(rel) = out_dir.strip_prefix(cwd) {
        rel.to_path_buf()
    } else {
        out_dir.canonicalize().ok()?.strip_prefix(&cwd.canonicalize().ok()?).ok()?.to_path_buf()
    };
    if rel.as_os_str().is_empty() || !rel.components().all(|c| matches!(c, std::path::Component::Normal(_))) {
        return None;
    }
    (cwd.join(&rel).canonicalize().ok() == out_dir.canonicalize().ok()).then(|| rel.to_str().map(str::to_owned)).flatten()
}

fn rewrite_out_dir_arg(args: &[String], rel_out_dir: &str) -> Option<Vec<String>> {
    let (mut out, mut found, mut iter) = (Vec::with_capacity(args.len()), 0usize, args.iter());
    while let Some(arg) = iter.next() {
        if arg == "--out-dir" {
            let _old = iter.next()?;
            out.push("--out-dir".to_string());
            out.push(rel_out_dir.to_string());
            found += 1;
        } else if arg.starts_with("--out-dir=") {
            out.push(format!("--out-dir={rel_out_dir}"));
            found += 1;
        } else {
            out.push(arg.clone());
        }
    }
    (found == 1).then_some(out)
}

fn record_config_dependencies(path: &Path, deps: &[(&str, Option<String>)]) -> io::Result<()> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let mut out = String::with_capacity(text.len() + 256);
    for line in text.lines() {
        if let Some(dep) = line.strip_prefix("# env-dep:") {
            let name = dep.split('=').next().unwrap_or(dep);
            if deps.iter().any(|(k, _)| *k == name) || ConfigScope::ALL.iter().any(|scope| scope.env() == name) {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    for (name, value) in deps {
        out.push_str("# env-dep:");
        out.push_str(name);
        if let Some(value) = value {
            out.push('=');
            out.push_str(&value.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "\\r"));
        }
        out.push('\n');
    }
    fs::write(path, out)
}

#[allow(clippy::too_many_arguments)]
fn run_invocation(
    ctx: Ctx,
    inv: Invocation,
    compiler: &[String],
    rargs: &[String],
    expanded: &[String],
    is_response_file: bool,
    cargo_incr_dir: Option<&Path>,
    warm_cargo_incr: bool,
) -> i32 {
    if let Some(why) = inv.refused(&ctx) {
        session_log(&ctx, REFUSED_UNIT, &inv, 0, 0, &why);
        return 101;
    }
    let explicit_backend = inv.has_explicit_codegen_backend();
    let all_marker = inv.uses_forge(&ctx).then(|| llvm_only_marker(&ctx, &inv));
    let uses_forge = all_marker.as_ref().is_some_and(|m| refuses_llvm(&ctx, &inv) || !m.exists());
    crate::timings::note_backend(uses_forge);
    if let Some(m) = all_marker.as_ref().filter(|_| !uses_forge) {
        session_log(&ctx, "llvm", &inv, 0, 0, &marker_reason(m));
    }
    if !uses_forge && ctx.backend.is_some() && inv.llvm_link_needs_whole_libraries(all_marker.is_some() || explicit_backend) {
        session_log(&ctx, "eager", &inv, 0, 0, "");
        let backend = if explicit_backend { "the selected backend" } else { "LLVM" };
        eprintln!("forge: `{}` is linked by {backend}: compiling its dependencies' native code first", inv.crate_name);
        return 101;
    }
    let marker = all_marker.as_deref().filter(|_| uses_forge);
    // Retire stale `.forge-lto` sidecar before compilation or restore.
    if inv.crate_types.iter().any(|t| matches!(*t, "lib" | "rlib")) && inv.emit.contains(&"link") {
        let path = inv.out_dir.join(format!("lib{}.forge-lto", inv.output_stem()));
        if let Err(e) = fs::remove_file(&path) && e.kind() != io::ErrorKind::NotFound {
            eprintln!("forge: cannot remove {}: {e}", path.display());
            return 1;
        }
    }
    let res = run_unit(&ctx, &inv, compiler, rargs, expanded, marker, is_response_file, cargo_incr_dir, warm_cargo_incr);
    if res.code == 0 {
        let (forge_marker, llvm_marker) = match res.backend {
            UnitBackend::Forge => (marker, None),
            UnitBackend::Llvm => (None, all_marker.as_deref().filter(|m| m.exists())),
        };
        host_unit_done_with_llvm(&ctx, &inv, forge_marker, llvm_marker);
    }
    res.code
}

fn names_threads(args: &[String]) -> bool {
    let threads = |flag: &str| flag == "threads" || flag.starts_with("threads=");
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-Z" if iter.next().is_some_and(|next| threads(next)) => return true,
            a if a.strip_prefix("-Z").is_some_and(threads) => return true,
            _ => {}
        }
    }
    false
}

const SMALL_CRATE_SOURCE: u64 = crate::power::SMALL_CRATE_SOURCE;

/// Adaptive policy for dropping units to one front-end thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveThreads {
    MinBytes(u64),
    EarlyDeps(u64),
    FinalOnly(u64),
}

fn parse_adaptive_threads(val: Option<&str>) -> Option<AdaptiveThreads> {
    let val = val?.trim();
    if val.is_empty() || val == "0" {
        return None;
    }
    let (policy, bytes): (fn(u64) -> AdaptiveThreads, _) = if let Some(rest) = val.strip_prefix("final:") {
        (AdaptiveThreads::FinalOnly, rest.trim())
    } else if let Some(rest) = val.strip_prefix("early:") {
        (AdaptiveThreads::EarlyDeps, rest.trim())
    } else {
        (AdaptiveThreads::MinBytes, val)
    };
    match bytes.parse::<u64>() {
        Ok(0) => None,
        Ok(1) | Err(_) => Some(policy(SMALL_CRATE_SOURCE)),
        Ok(n) => Some(policy(n)),
    }
}

fn is_standalone_sibling_target(root: &Path) -> bool {
    if !root.extension().is_some_and(|e| e == "rs") {
        return false;
    }
    let Some(stem) = root.file_stem().and_then(|s| s.to_str()) else { return false };
    if matches!(stem, "lib" | "main" | "mod") {
        return false;
    }
    let Some(parent) = root.parent() else { return false };
    match parent.file_name().and_then(|n| n.to_str()) {
        Some("examples" | "tests" | "benches") => true,
        Some("bin") => parent.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some("src"),
        _ => false,
    }
}

/// Deterministic decision on whether `inv` should drop to a single frontend thread (never load-dependent: part of store key).
fn one_frontend_thread(inv: &Invocation, has_cargo_bin_name: bool, is_primary_package: bool, policy: AdaptiveThreads) -> bool {
    if inv.is_build_script(has_cargo_bin_name) {
        return true;
    }
    let Some(root) = inv.hashed.iter().find_map(|&(flag, value)| (flag == "input").then_some(value)) else {
        return false;
    };
    let root_path = Path::new(root);
    let standalone = is_standalone_sibling_target(root_path);
    let single_final = !inv.is_test && !standalone && inv.links_final_artifact();
    if single_final && inv.is_optimized() {
        return false;
    }
    match policy {
        AdaptiveThreads::FinalOnly(limit) => {
            let primary_or_final = !inv.is_test && !standalone && !inv.is_proc_macro() && (single_final || is_primary_package);
            if !primary_or_final {
                return true;
            }
            root_path.parent().is_some_and(|dir| !dir.as_os_str().is_empty() && small_source_inner(dir, limit, is_primary_package))
        }
        AdaptiveThreads::EarlyDeps(_) if !is_primary_package && inv.can_be_extern() && inv.emit.contains(&"link") && (inv.externs.is_empty() || !inv.is_optimized()) => true,
        AdaptiveThreads::MinBytes(limit) | AdaptiveThreads::EarlyDeps(limit) => {
            if standalone {
                return small_standalone_target(root_path, limit);
            }
            let count_derives = is_primary_package && !inv.is_test && !inv.is_proc_macro();
            root_path.parent().is_some_and(|dir| !dir.as_os_str().is_empty() && small_source_inner(dir, limit, count_derives))
        }
    }
}

const DERIVE_ATTR_EXPANSION_BYTES: u64 = 4_096;

fn count_derive_attrs(bytes: &[u8]) -> u64 {
    let mut count = 0u64;
    for pos in memchr::memchr_iter(b'#', bytes) {
        let rest = &bytes[pos + 1..];
        let rest = rest.strip_prefix(b"!").unwrap_or(rest);
        if let Some(after_bracket) = rest.strip_prefix(b"[") {
            let trimmed = after_bracket.iter().position(|&b| !b.is_ascii_whitespace()).map_or(&[][..], |i| &after_bracket[i..]);
            if trimmed.starts_with(b"derive(")
                || trimmed.starts_with(b"derive ")
                || (trimmed.starts_with(b"cfg_attr(") && trimmed.windows(7).take(64).any(|w| w == b"derive("))
            {
                count += 1;
            }
        }
    }
    count
}

fn walk_small_source(dir: &Path, left: &mut u64, entries: &mut u32, mut files: Option<&mut Vec<PathBuf>>) -> Option<()> {
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        *entries = entries.checked_sub(1)?;
        let kind = entry.file_type().ok()?;
        let path = entry.path();
        if kind.is_dir() {
            walk_small_source(&path, left, entries, files.as_deref_mut())?;
        } else if kind.is_file() && path.extension().is_some_and(|e| e == "rs") {
            *left = left.checked_sub(entry.metadata().ok()?.len()).filter(|&left| left > 0)?;
            if let Some(list) = files.as_deref_mut() {
                list.push(path);
            }
        }
    }
    Some(())
}

fn small_standalone_target(root: &Path, limit: u64) -> bool {
    let Ok(md) = fs::metadata(root) else { return false };
    let Some(mut left) = limit.checked_sub(md.len()).filter(|&left| left > 0) else { return false };
    let Some(parent) = root.parent() else { return false };
    let mut entries = 2_000u32;
    if let Some(stem) = root.file_stem() {
        let subdir = parent.join(stem);
        if subdir.is_dir() && walk_small_source(&subdir, &mut left, &mut entries, None).is_none() {
            return false;
        }
    }
    if root.file_stem().and_then(|s| s.to_str()) != Some("common") {
        let common_dir = parent.join("common");
        if common_dir.is_dir() && walk_small_source(&common_dir, &mut left, &mut entries, None).is_none() {
            return false;
        }
        let common_file = parent.join("common.rs");
        if let Ok(cmd) = fs::metadata(&common_file) && cmd.is_file() && left.checked_sub(cmd.len()).filter(|&l| l > 0).is_none() {
            return false;
        }
    }
    true
}

fn small_source_inner(dir: &Path, limit: u64, count_derives: bool) -> bool {
    let (mut left, mut entries) = (limit, 2_000);
    if !count_derives {
        return walk_small_source(dir, &mut left, &mut entries, None).is_some();
    }
    let mut files = Vec::new();
    if walk_small_source(dir, &mut left, &mut entries, Some(&mut files)).is_none() {
        return false;
    }
    for path in files {
        let Ok(bytes) = fs::read(&path) else { return false };
        let extra = count_derive_attrs(&bytes).saturating_mul(DERIVE_ATTR_EXPANSION_BYTES);
        match left.checked_sub(extra).filter(|&rem| rem > 0) {
            Some(rem) => left = rem,
            None => return false,
        }
    }
    true
}

fn frontend_threads_arg(threads: &str, args: &[String]) -> Option<String> {
    if names_threads(args) {
        return None;
    }
    let (mut limit, mut iter) = (None, args.iter());
    while let Some(arg) = iter.next() {
        let jobs = match arg.as_str() {
            "--jobs-frontend" => return None,
            a if a.starts_with("--jobs-frontend=") => return None,
            "--jobs" | "-j" => iter.next().map(String::as_str),
            a => a.strip_prefix("--jobs=").or_else(|| a.strip_prefix("-j")),
        };
        if let Some(jobs) = jobs {
            limit = Some(jobs.parse::<usize>().ok()?);
        }
    }
    let threads = match (threads.parse::<usize>(), limit) {
        (Ok(n), Some(limit)) => n.min(limit),
        _ if limit.is_some() => return None,
        _ => return Some(format!("-Zthreads={threads}")),
    };
    (threads > 1).then(|| format!("-Zthreads={threads}"))
}

fn single_flight_enabled() -> bool {
    std::env::var("FORGE_SINGLE_FLIGHT").ok().as_deref() != Some("0")
}

/// Cross-worktree single-flight key (`blake3("sf-v1\0" || k1 || root_src_bytes)` for workspace crates, else `k1`).
fn single_flight_key(k1: &str, inv: &Invocation, paths: &Paths) -> String {
    const MAX_ROOT_SRC_BYTES: u64 = 4 << 20;
    if paths.workspace.is_some()
        && let Some(input) = inv.hashed.iter().find_map(|&(flag, value)| (flag == "input").then_some(value))
        && let Some(bytes) = read_small_source(Path::new(input), MAX_ROOT_SRC_BYTES)
    {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"sf-v1\0");
        hasher.update(k1.as_bytes());
        hasher.update(&bytes);
        return hasher.finalize().to_hex().to_string();
    }
    k1.to_owned()
}

fn read_small_source(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    let file = fs::File::open(path).ok()?;
    let md = file.metadata().ok()?;
    if !md.is_file() || md.len() > max_bytes {
        return None;
    }
    let mut buf = Vec::with_capacity(md.len() as usize);
    file.take(max_bytes + 1).read_to_end(&mut buf).ok()?;
    (buf.len() as u64 <= max_bytes).then_some(buf)
}

/// Tracked-not-in-SVH lint flag invalidating stale rustc incremental sessions when Forge config changes.
fn forge_config_lint_flag(
    ctx: &Ctx,
    inv: &Invocation,
    uses_forge: bool,
    clippy: bool,
    env_var: impl FnOnce(&str) -> Option<String>,
) -> Option<String> {
    if !uses_forge || clippy {
        return None;
    }
    let id = env_var(inv.config_scope(ctx).env())?;
    let id = id.get(..16).filter(|id| id.bytes().all(|b| b.is_ascii_alphanumeric()))?;
    Some(format!("-Aclippy::forge_config_{id}"))
}

#[allow(clippy::too_many_arguments)]
fn run_unit(
    ctx: &Ctx,
    inv: &Invocation,
    compiler: &[String],
    rargs: &[String],
    expanded: &[String],
    marker: Option<&Path>,
    is_response_file: bool,
    cargo_incr_dir: Option<&Path>,
    warm_cargo_incr: bool,
) -> UnitResult {
    let uses_forge = marker.is_some();
    let initial_backend = if uses_forge { UnitBackend::Forge } else { UnitBackend::Llvm };
    let inline_retry = retries_inline(ctx, inv, uses_forge);
    let env = if ctx.no_store { BTreeMap::new() } else { key_env(std::env::vars_os()) };
    let mut extra = Vec::new();
    let codegen = inv.emit.iter().any(|e| !matches!(*e, "dep-info" | "metadata"));
    let clippy = is_clippy_driver(&compiler[0]);
    let base_threads = if uses_forge || !codegen { &ctx.threads } else { &ctx.llvm_threads };
    let threads = if !ctx.can_use_frontend_threads(uses_forge)
        || (!clippy
            && base_threads.is_some()
            && ctx.adaptive_threads.is_some_and(|policy| {
                one_frontend_thread(
                    inv,
                    std::env::var_os("CARGO_BIN_NAME").is_some(),
                    std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some(),
                    policy,
                )
            }))
    {
        &None
    } else {
        base_threads
    };
    if let Some(n) = threads.as_deref().filter(|_| !clippy).and_then(|n| frontend_threads_arg(n, expanded)) {
        extra.push(n);
    }
    let cwd_path = std::env::current_dir().unwrap_or_default();
    let target_dir = find_target_dir(inv.out_dir).map(|p| p.to_string_lossy().into_owned());
    let manifest_dir = env.get("CARGO_MANIFEST_DIR").map(String::as_str);
    let filter_ws = |ws: Workspace| {
        target_dir.as_ref().is_some_and(|t| !ws.spellings().any(|(root, _)| Path::new(root).starts_with(t)))
    };
    let workspace = if ctx.no_store || clippy {
        None
    } else {
        Workspace::of(ctx, inv, &cwd_path, manifest_dir).filter(|ws| filter_ws(ws.clone()))
    };
    let incr_max_size = store::resolve_incr_max_size(&store::forge_home());
    let (incr_enabled, portable) = resolve_incremental_warming(uses_forge, incr_max_size, |name| std::env::var_os(name));
    let warm_workspace = if warm_cargo_incr && incr_enabled && !ctx.no_store && !clippy && workspace.is_none() {
        Workspace::of_relocatable(ctx, inv, &cwd_path, manifest_dir).filter(|ws| filter_ws(ws.clone()))
    } else {
        None
    };
    let cwd = cwd_path.to_string_lossy().into_owned();
    let build_out = env.get("OUT_DIR").map(|real| (real.clone(), format!("/forge-out-dir/{}", inv.crate_name)));
    let can_warm = incr_enabled
        && !clippy
        && !inv.is_check()
        && inv.input_is_relative()
        && !inv.deferred_library(uses_forge)
        && !inv.has_explicit_lto()
        && ctx.can_use_remap_cwd_prefix(uses_forge);
    let cold_session = can_warm && !warm_cargo_incr && cargo_incr_dir.is_some() && workspace.is_some();
    let warm_session = can_warm && warm_workspace.is_some();
    let mut local_only = None;
    if !ctx.no_store {
        let primary = env.contains_key("CARGO_PRIMARY_PACKAGE");
        let mappings = checkout_remaps(inv, build_out.as_ref(), workspace.is_some() || warm_session, primary, uses_forge);
        local_only = local_session_reason(cfg!(windows), inv.effective_target(), portable, &mappings);
        extra.extend(mappings.into_iter().flatten());
    }
    let session_workspace = if cold_session { workspace.as_ref() } else if warm_session { warm_workspace.as_ref() } else { None };
    if portable && ctx.cold && !ctx.no_store && !clippy && !inv.is_check() && !cold_session {
        if inv.uncacheable == Some("incremental") {
            let lib = std::env::var_os("LIB");
            log_pack_skipped(ctx, inv, inv.kept_incremental_reason(lib.as_deref(), is_response_file, user_asks_incremental()));
        } else if cargo_incr_dir.is_some() {
            let why = if workspace.is_none() {
                "the crate cannot be shared between checkouts"
            } else if !ctx.can_use_remap_cwd_prefix(uses_forge) {
                "a stable rustc compiles it with LLVM"
            } else {
                "its link-time optimization or inputs do not allow it"
            };
            log_pack_skipped(ctx, inv, why);
        }
    }
    let cwd_remap_arg = session_workspace.filter(|_| local_only.is_none()).and_then(|ws| ws.remap_cwd_arg(&cwd_path));
    if cwd_remap_arg.is_none() {
        local_only = local_only.or(Some("the working directory cannot be mapped"));
    }
    let out_dir = inv.out_dir.to_string_lossy().into_owned();
    let rewritten_args;
    let mut rel_out_str: Option<String> = None;
    let rargs = if cfg!(unix)
        && cwd_remap_arg.is_some()
        && !is_response_file
        && let Some(rel) = relative_out_dir(&cwd_path, inv.out_dir)
        && let Some(new_args) = rewrite_out_dir_arg(rargs, &rel)
    {
        rel_out_str = Some(rel);
        rewritten_args = new_args;
        &rewritten_args[..]
    } else {
        rargs
    };
    if is_sysroot_crate(expanded)
        && let Some(src) = rust_src_root(expanded)
        && let Some(commit) = std::env::var("__FORGE_RUSTC_COMMIT").ok().filter(|c| !c.is_empty())
    {
        extra.push(format!("--remap-path-prefix={src}=/rustc/{commit}"));
    }
    extra.extend(macos_install_name(inv, ctx.no_store));
    // Compile `-Zbuild-std` sysroot crates at -O2 under Forge (generic code is monomorphized by callers).
    let sysroot = uses_forge && is_sysroot_crate(expanded);
    if sysroot && inv.hashed.iter().any(|(flag, val)| {
        matches!(*flag, "-C" | "--codegen") && val.split_once('=').is_some_and(|(k, v)| same_flag_name(k, "opt-level") && v == "3")
    }) {
        extra.push("-Copt-level=2".to_string());
    }
    default_cross_linker(ctx, inv, &mut extra);
    let mut hashed_extra = extra.clone();
    if let Some(flag) = forge_config_lint_flag(ctx, inv, uses_forge, clippy, |k| std::env::var(k).ok()) {
        extra.push(flag);
    }
    let mut linker_fallback_spec: Option<LinkerFallbackSpec> = None;
    if let Some(sel) = select_host_linker(ctx, inv, compiler.last().map(String::as_str)) {
        extra.extend(sel.flags);
        hashed_extra.push(sel.tag);
        linker_fallback_spec = sel.fallback;
    }
    if let Some((oso_flag, oso_key_tag)) = macos_oso_prefix(inv, ctx.no_store, target_dir.as_deref(), workspace.as_ref(), &cwd_path, rel_out_str.as_deref()) {
        extra.push(oso_flag);
        if let Some(tag) = oso_key_tag {
            hashed_extra.push(tag);
        }
    }
    let mut unmap_workspace = None;
    if let Some((cwd_flag, uses_rel)) = cwd_remap_arg {
        if let Some(ws) = &workspace {
            hashed_extra.push(if uses_rel { "forge:relocated-workspace=." } else { "forge:relocated-workspace" }.to_string());
            if !uses_rel {
                unmap_workspace = Some(ws.spelled.clone());
            }
        } else if let Some(ws) = &warm_workspace && !uses_rel {
            unmap_workspace = Some(ws.spelled.clone());
        }
        extra.push(cwd_flag);
    } else if let Some(ws) = &workspace {
        let uses_rel = ws.cwd_is_root(&cwd_path);
        hashed_extra.push(if uses_rel { "forge:relocated-workspace=." } else { "forge:relocated-workspace" }.to_string());
        if !uses_rel {
            unmap_workspace = Some(ws.spelled.clone());
        }
        extra.splice(0..0, ws.remap_args(&cwd_path));
    } else if warm_session && let Some(ws) = &warm_workspace {
        if !ws.cwd_is_root(&cwd_path) {
            unmap_workspace = Some(ws.spelled.clone());
        }
        extra.splice(0..0, ws.remap_args(&cwd_path));
    }
    if uses_forge {
        extra.push(format!("-Zcodegen-backend={}", ctx.backend.as_deref().unwrap()));
    }
    // SAFETY: the wrapper has one thread.
    if inv.deferred_library(uses_forge) && !sysroot {
        hashed_extra.push("forge:deferred-native-code".to_string());
        unsafe { std::env::set_var("__FORGE_LAZY_LIB", "1") };
    } else {
        unsafe { std::env::remove_var("__FORGE_LAZY_LIB") };
    }
    let sdkroot = link_step(ctx, inv, expanded, &mut extra);
    let sdkroot = sdkroot.as_deref();
    let bootstrap = uses_forge && ctx.rustc_bootstrap;
    let cache_dir = store::forge_home().join("cache");
    let mut dev_dylib_fallback: Option<crate::dev_dylib::DevDylibFallback> = None;
    if ctx.dev_dylib {
        match crate::dev_dylib::prepare_link(ctx, inv, compiler, expanded, &extra, sdkroot, uses_forge, bootstrap, clippy, &cache_dir) {
            crate::dev_dylib::PrepareOutcome::Inactive => {}
            crate::dev_dylib::PrepareOutcome::SkippedWithNote { note, detail } => {
                eprintln!("{note}");
                session_log(ctx, "dev-dylib-skip", inv, 0, 0, &detail);
            }
            crate::dev_dylib::PrepareOutcome::Ready { fallback, dylib_built, member_count } => {
                extra.extend(fallback.injected_flags.iter().cloned());
                session_log(ctx, if dylib_built { "dev-dylib-build" } else { "dev-dylib-hit" }, inv, 0, 0, &format!("{}:{member_count}", fallback.dylib_hash));
                dev_dylib_fallback = Some(fallback);
            }
        }
    }
    if ctx.no_store {
        unlink_readonly_or_shared_outputs(inv.out_dir, &inv.output_stem());
        let linker_fallback = linker_fallback_spec.and_then(|spec| {
            let marker_path = linker_fallback_marker_path(&cache_dir, ctx, inv, &spec.primary_tag);
            apply_linker_fallback_if_cached(spec, marker_path, &mut extra, None)
        });
        let job = inv.job_profile();
        let plain = || {
            let code = exec_plain_with_job(compiler, rargs, &extra, sdkroot, bootstrap, Some(job.clone()));
            if code == 0 {
                record_rlib_graph_for_unit(ctx, inv);
            }
            UnitResult { code, backend: initial_backend }
        };
        if marker.is_none() && !ctx.host_macros && linker_fallback.is_none() && dev_dylib_fallback.is_none() {
            return plain();
        }
        let started = SystemTime::now();
        let mut forward = Forward { hold_failure: inline_retry || linker_fallback.is_some() || dev_dylib_fallback.is_some(), ..Forward::default() };
        let mut run = run_rustc(compiler, rargs, &extra, sdkroot, bootstrap, None, Some(job.clone()), None, &mut forward, |_| {}, |_| {});
        if let Ok((exit, stderr, _)) = &run && crash_to_confirm(ctx, inv, *exit, stderr, started) {
            let first = *exit;
            run = run_rustc(compiler, rargs, &extra, sdkroot, bootstrap, None, Some(job.clone()), None, &mut forward, |_| {}, |_| {});
            if run.as_ref().is_ok_and(|r| r.0.code == Some(0)) {
                session_log(ctx, "hostretry", inv, 0, 0, &how_it_died(first));
            }
        }
        return match run {
            Ok((Exit { code: Some(0), .. }, stderr, _)) => {
                release_held(&stderr, forward.held.as_ref());
                record_rlib_graph_for_unit(ctx, inv);
                UnitResult { code: 0, backend: initial_backend }
            }
            Ok((exit, stderr, _)) => {
                let rerun = Rerun { compiler, args: rargs, extra: &extra, sdkroot, bootstrap, paths: None, job: Some(job), rel_out_dir: None };
                match handle_compile_failure(
                    ctx, inv, marker, &rerun, exit, &stderr, forward.held.as_ref(), started, inline_retry, None,
                    linker_fallback.as_ref(), dev_dylib_fallback.as_ref(),
                ) {
                    FailureOutcome::RetriedLlvm => {
                        record_rlib_graph_for_unit(ctx, inv);
                        UnitResult { code: 0, backend: UnitBackend::Llvm }
                    }
                    FailureOutcome::RetriedLinker => UnitResult { code: 0, backend: initial_backend },
                    FailureOutcome::Failed(code) => UnitResult { code, backend: initial_backend },
                }
            }
            Err(_) => plain(),
        };
    }

    reset_hash_counts();
    let mut why_not = inv.uncacheable.or_else(|| inv.link_cache_blocker(std::env::var_os("LIB").as_deref()));
    if dev_dylib_fallback.is_some() {
        why_not = why_not.or(Some("dev-dylib"));
    }
    let warm_incr_fast = why_not == Some("incremental") && !ctx.cold;
    let exposed = !warm_incr_fast && inv.loads_impure_macro().is_impure();
    let guarded = exposed && dylib_guard_applies(inv, uses_forge, clippy);
    if exposed && !guarded {
        why_not = why_not.or(Some("loads impure proc-macro"));
    }
    if guarded {
        hashed_extra.push(DYLIB_GUARD_KEY.to_owned());
    }
    if target_dir.is_none() {
        why_not = why_not.or(Some("no target directory"));
    }
    let paths = Paths {
        target_dir: target_dir.unwrap_or_else(|| out_dir.clone()),
        out_dir: out_dir.clone(),
        build_out,
        workspace,
        unmap_workspace,
    };
    if !template_safe_path(&paths.target_dir) || !template_safe_path(&paths.out_dir) || paths.build_out.as_ref().is_some_and(|b| !template_safe_path(&b.0)) {
        why_not = why_not.or(Some("special characters in the target path"));
    }
    let skip_store_work = (why_not.is_some() && !inv.can_be_extern()) || warm_incr_fast;
    let mut resolved = None;
    let (mut k1, mut complete, mut build_script) = if skip_store_work {
        (String::new(), false, None)
    } else {
        if clippy {
            let driver = resolve_program(&compiler[0], Path::new(&cwd), std::env::var_os("PATH"));
            if let Some(path) = driver.as_ref().and_then(|path| path.to_str()) {
                resolved = Some([&[path.to_owned()], &compiler[1..]].concat());
            }
            match clippy_key(driver.as_deref().filter(|_| resolved.is_some()), inv, Path::new(&cwd), |name| std::env::var_os(name)) {
                Ok(digest) => hashed_extra.push(format!("clippy:{digest}")),
                Err(reason) => why_not = why_not.or(Some(reason)),
            }
        }
        let (k1, complete, missing_inputs, build_script) = level1_key(ctx, inv, &cwd, &paths, &env, &hashed_extra, uses_forge);
        why_not = why_not.or(missing_inputs);
        if inv.is_link() && !complete {
            why_not = why_not.or(Some("a dependency was not built by forge"));
        }
        (k1, complete, build_script)
    };
    let linker_fallback = linker_fallback_spec.and_then(|spec| {
        let marker_path = linker_fallback_marker_path(&cache_dir, ctx, inv, &spec.primary_tag);
        let kept = apply_linker_fallback_if_cached(spec, marker_path, &mut extra, Some(&mut hashed_extra));
        if kept.is_none() && !skip_store_work {
            (k1, complete, _, build_script) = level1_key(ctx, inv, &cwd, &paths, &env, &hashed_extra, uses_forge);
        }
        kept
    });
    let extern_hashes = take_extern_hash_count();
    let store = Store::new(&ctx.store_root);
    let library = inv.crate_types.iter().any(|ty| matches!(*ty, "lib" | "rlib"));
    let local_library = library && inv.hashed.iter().any(|&(flag, value)| flag == "input" && Path::new(value).is_relative());
    let local_records = uses_forge && library && inv.uncacheable != Some("incremental") && (why_not.is_some() || guarded);
    // SAFETY: the wrapper has one thread.
    unsafe {
        if local_records {
            std::env::set_var("__FORGE_LTO_LOCAL", "1");
        } else {
            std::env::remove_var("__FORGE_LTO_LOCAL");
        }
    }
    if uses_forge && (inv.is_link() || local_library || local_records) {
        let mut h = Hasher::derive_key("forge store v2 lto cache");
        h.field(&ctx.rustc_id);
        h.field(&ctx.backend_id);
        // SAFETY: the wrapper has one thread.
        unsafe {
            std::env::set_var("__FORGE_LTO_CACHE", store.lto_dir());
            std::env::set_var("__FORGE_LTO_CACHE_ID", h.hex());
            for name in FRONT_END_ONLY_ENV {
                std::env::remove_var(name);
            }
        }
    }
    let incr = IncrementalPlan::new(
        cargo_incr_dir, cold_session, warm_session, local_only, incr_max_size,
        rel_out_str.as_deref().map(|rel| (rel, out_dir.as_str())),
    );
    let key_parts = ctx.explain.then(|| KeyParts { cwd: &cwd, env: &env, extra: &hashed_extra, key_known: AtomicBool::new(false) });
    let report = uses_forge.then(|| UnitReport::new(&store)).flatten();
    match &report {
        Some(report) => report.export(),
        None => UnitReport::unexport(),
    }
    let unit = Unit {
        llvm_only_marker: marker, uses_forge, inline_retry, ctx, inv, paths: &paths, store: &store, k1, complete, build_script, sdkroot, clippy, incr, key_parts,
        report: report.as_ref(), guarded,
    };
    let check_static_link = needs_static_native_link_check(inv, &paths);
    let mut hashes = HashMap::new();
    let compiler_cmd = resolved.as_deref().unwrap_or(compiler);
    let hit = || {
        log_hash_stats(ctx, inv, 0, extern_hashes);
        UnitResult { code: 0, backend: initial_backend }
    };
    if why_not.is_none() {
        let try_restore = |hashes: &mut HashMap<String, Option<HashedInput>>| -> bool {
            let mut try_key = |key: &str| -> bool {
                for (path, m) in store.manifests(key) {
                    if let Some(parts) = &unit.key_parts {
                        parts.key_known.store(true, Ordering::Relaxed);
                    }
                    if inputs_match(&m, &paths, clippy, check_static_link, |k| (!crate::s3::is_s3_env(k)).then(|| std::env::var(k).ok()).flatten(), hashes) {
                        match unit.restore(key, &path, &m) {
                            Ok(false) => return false,
                            Ok(true) => {
                                unit.record_hit(key, &path);
                                return true;
                            }
                            Err(e) if e.kind() == io::ErrorKind::NotFound => drop(fs::remove_file(&path)),
                            Err(_) => {}
                        }
                    }
                }
                false
            };
            try_key(&unit.k1) || try_key(&rendered_key(&unit.k1, inv))
        };
        if try_restore(&mut hashes) {
            return hit();
        }
        // Acquire cross-worktree single-flight lock before any scheduler slot so waiters hold no CPU/memory leases.
        if single_flight_enabled() {
            let sf_key = single_flight_key(&unit.k1, inv, &paths);
            for attempt in 0..2 {
                match store.try_inflight_lock(&sf_key) {
                    Ok(store::InflightLock::Leader(guard)) => {
                        if try_restore(&mut hashes) || unit.try_fetch_s3(&mut hashes, check_static_link) {
                            guard.finish(store::InflightOutcome::Shared);
                            return hit();
                        }
                        let (res, outcome) = unit.compile_with_outcome(compiler_cmd, rargs, &extra, why_not, &hashes, linker_fallback.as_ref(), dev_dylib_fallback.as_ref());
                        guard.finish(outcome);
                        if res.code == 0 {
                            log_hash_stats(ctx, inv, last_output_hash_count(), extern_hashes);
                        }
                        return res;
                    }
                    Ok(store::InflightLock::Waiter(waiter)) => {
                        let Ok(wait_res) = waiter.wait() else { break };
                        match wait_res {
                            store::WaitResult::Finished(outcome) => {
                                if outcome != store::InflightOutcome::Failed {
                                    hashes.clear();
                                    if try_restore(&mut hashes) {
                                        return hit();
                                    }
                                }
                                break;
                            }
                            store::WaitResult::TimedOutOrStopped => break,
                            store::WaitResult::LeaderCrashed => {
                                hashes.clear();
                                if try_restore(&mut hashes) {
                                    return hit();
                                }
                                if attempt == 1 {
                                    break;
                                }
                            }
                        }
                    }
                    Err(_) => {
                        if unit.try_fetch_s3(&mut hashes, check_static_link) {
                            return hit();
                        }
                        break;
                    }
                }
            }
        } else if unit.try_fetch_s3(&mut hashes, check_static_link) {
            return hit();
        }
    }
    let res = unit.compile_with_outcome(compiler_cmd, rargs, &extra, why_not, &hashes, linker_fallback.as_ref(), dev_dylib_fallback.as_ref()).0;
    if res.code == 0 {
        log_hash_stats(ctx, inv, last_output_hash_count(), extern_hashes);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    fn parse_invocation(cmdline: &str) -> Option<Invocation<'_>> {
        Invocation::parse(cmdline.split_whitespace())
    }

    fn extern_stamp_path(path: &Path) -> Option<String> {
        store::FileIdentity::from_path(path).map(|id| id.stamp_string())
    }

    fn write_id(artifact: &Path, k1: &str, sha: &str, complete: bool) {
        write_id_with_stamp(artifact, k1, sha, complete, extern_stamp_path(artifact).as_deref());
    }

    fn test_rustc() -> PathBuf {
        option_env!("RUSTC")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                let exe = if cfg!(windows) { "rustc.exe" } else { "rustc" };
                let sibling = Path::new(env!("CARGO")).parent()?.join(exe);
                sibling.is_file().then_some(sibling)
            })
            .unwrap_or_else(|| PathBuf::from("rustc"))
    }

    struct Fixture {
        dir: PathBuf,
        ctx: Ctx,
        paths: Paths,
        env: BTreeMap<String, String>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let result = fs::remove_dir_all(&self.dir);
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }

    impl Fixture {
        fn new(name: &str) -> Fixture {
            let dir = store::test_dir(name);
            let target = dir.join("proj/target");
            fs::create_dir_all(target.join("release/deps")).unwrap();
            fs::write(target.join("CACHEDIR.TAG"), "").unwrap();
            fs::write(target.join("release/deps/libdep-1.rmeta"), b"dep metadata").unwrap();
            let t = target.to_string_lossy().into_owned();
            Fixture {
                ctx: Ctx {
                    store_root: dir.join("store"),
                    no_store: false,
                    rustc_id: "rustc 1.0".into(),
                    rustc_version_digest: String::new(),
                    backend: Some("/plugin.dylib".into()),
                    backend_id: "plugin-hash-1".into(),
                    threads: None,
                    llvm_threads: None,
                    adaptive_threads: None,
                    session: None,
                    unwind: false,
                    cross: false,
                    host: HOST_TARGET.into(),
                    host_macros: false,
                    workspace_root: None,
                    cold: false,
                    fresh_profile: false,
                    rustc_bootstrap: false,
                    rustc_nightly: false,
                    allow_unstable_remap: false,
                    sysroot: None,
                    no_lld: NoLld::Off,
                    linker: ForgeLinker::Default,
                    keep_host_linker: false,
                    no_llvm_fallback: false,
                    llvm_asked: false,
                    explain: false,
                    dev_dylib: false,
                    no_relocate: false,
                },
                paths: Paths { out_dir: format!("{t}/release/deps"), target_dir: t, build_out: None, workspace: None, unmap_workspace: None },
                env: BTreeMap::from([("CARGO_PKG_VERSION".to_string(), "1.2.3".to_string())]),
                dir,
            }
        }

        fn cmdline(&self) -> String {
            let t = &self.paths.target_dir;
            format!(
                "--crate-name foo --edition=2021 /reg/foo-1.2.3/src/lib.rs --crate-type lib --emit=dep-info,metadata,link \
                 -C opt-level=3 -C panic=abort --cfg feature=\"std\" -C metadata=abc -C extra-filename=-abc \
                 --out-dir {t}/release/deps -L dependency={t}/release/deps --extern dep={t}/release/deps/libdep-1.rmeta"
            )
        }

        fn set_build_output(&mut self, out: &Path) {
            fs::create_dir_all(out).unwrap();
            fs::write(out.parent().unwrap().join("output"), "").unwrap();
            self.env.insert("OUT_DIR".into(), out.to_str().unwrap().into());
        }

        fn key_of(&self, cmdline: &str) -> String {
            let inv = parse_invocation(cmdline).expect("a compilation");
            let forge = inv.uses_forge(&self.ctx);
            level1_key(&self.ctx, &inv, "/reg/foo-1.2.3", &self.paths, &self.env, &[], forge).0
        }
    }

    fn test_unit<'a>(ctx: &'a Ctx, inv: &'a Invocation<'a>, paths: &'a Paths, store: &'a Store, k1: String) -> Unit<'a> {
        Unit {
            llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx, inv, paths, store, k1,
            complete: true, build_script: None, sdkroot: None, clippy: false, incr: IncrementalPlan::default(),
            key_parts: None, report: None, guarded: false,
        }
    }

    fn inc_check(f: &Fixture) -> String {
        format!("-C incremental=/x/incremental {}", f.cmdline().replace("dep-info,metadata,link", "dep-info,metadata"))
    }

    fn probe_depinfo(out: &Path, source: &str) -> String {
        let out = out.display();
        format!("{out}/probe.d: {source}\n\n{out}/libprobe.rmeta: {source}\n\n{source}:\n\n# env-dep:RUSTC_BOOTSTRAP\n")
    }

    fn probed_out_dir(f: &mut Fixture, inode: u32, generated: &str) -> PathBuf {
        let out = Path::new(&f.paths.target_dir).join("release/build/foo/caa5da4c52bfe0f3/out");
        f.set_build_output(&out);
        fs::write(out.join("probe.d"), probe_depinfo(&out, "build/probe.rs")).unwrap();
        let rmeta = out.join("libprobe.rmeta");
        fs::write(&rmeta, b"probe metadata").unwrap();
        let (sha, stamp) = (hash::hex_of(b"probe metadata"), format!("16777234:{inode}:14:1796887409:520383954:1796887409:520451913"));
        write_id_with_stamp(&rmeta, &"9".repeat(64), &sha, true, Some(&stamp));
        write_manifest_reader_with_stamp(&rmeta, false, &sha, Some(&stamp), None);
        fs::write(out.join("generated.rs"), generated).unwrap();
        out
    }

    fn host_cmdline(f: &Fixture, name: &str, kind: &str, externs: &[&str]) -> String {
        let t = &f.paths.target_dir;
        let emit = if kind == "proc-macro" { "dep-info,link -C prefer-dynamic" } else { "dep-info,metadata,link" };
        let externs: String = externs.iter().map(|e| format!(" --extern {e}={t}/release/build/{e}/out/lib{e}-1.rlib")).collect();
        format!(
            "--crate-name {name} --edition=2021 /src/{name}/lib.rs --crate-type {kind} --emit={emit} -C metadata={name} \
             -C extra-filename=-1 --out-dir {t}/release/build/{name}/out{externs}"
        )
    }

    fn host_unit(f: &Fixture, inv: &Invocation<'_>) {
        fs::create_dir_all(inv.out_dir).unwrap();
        let ext = if inv.crate_types.contains(&"proc-macro") { std::env::consts::DLL_EXTENSION } else { "rlib" };
        fs::write(inv.out_dir.join(format!("lib{}.{ext}", inv.output_stem())), inv.crate_name).unwrap();
        let marker = inv.uses_forge(&f.ctx).then(|| llvm_only_marker(&f.ctx, inv)).filter(|m| refuses_llvm(&f.ctx, inv) || !m.exists());
        host_unit_done_with_llvm(&f.ctx, inv, marker.as_deref(), None);
    }

    #[cfg(unix)]
    struct Checkout {
        f: Fixture,
        root: PathBuf,
        cmd: String,
    }

    #[cfg(unix)]
    impl Checkout {
        fn new(name: &str) -> Checkout {
            let mut f = Fixture::new(name);
            let root = f.dir.canonicalize().unwrap().join("proj");
            let member = root.join("crates/foo");
            fs::create_dir_all(member.join("src")).unwrap();
            fs::write(member.join("src/lib.rs"), "pub fn foo() {}\n").unwrap();
            let target = root.join("target").to_str().unwrap().to_owned();
            f.paths = Paths { out_dir: format!("{target}/release/deps"), target_dir: target, build_out: None, workspace: None, unmap_workspace: None };
            fs::remove_file(Path::new(&f.paths.out_dir).join("libdep-1.rmeta")).unwrap();
            f.ctx.workspace_root = Some(root.clone());
            f.env.insert("CARGO_MANIFEST_DIR".into(), member.to_str().unwrap().into());
            f.env.insert("CARGO_MANIFEST_PATH".into(), member.join("Cargo.toml").to_str().unwrap().into());
            let cmd = format!("--crate-name foo crates/foo/src/lib.rs --crate-type lib --emit=dep-info,metadata,link -C metadata=abc -C extra-filename=-abc --out-dir {}", f.paths.out_dir);
            let mut c = Checkout { f, root, cmd };
            c.f.paths.workspace = c.workspace(&c.cmd);
            c
        }

        fn workspace(&self, cmd: &str) -> Option<Workspace> {
            Workspace::of(&self.f.ctx, &parse_invocation(cmd).unwrap(), &self.root, self.f.env.get("CARGO_MANIFEST_DIR").map(String::as_str))
        }

        fn key_in(&self, cmd: &str, cwd: &Path) -> String {
            level1_key(&self.f.ctx, &parse_invocation(cmd).unwrap(), cwd.to_str().unwrap(), &self.f.paths, &self.f.env, &[], false).0
        }

        fn watch(&mut self, paths: &[&str]) {
            let build = self.root.join("target/release/build/foo");
            self.f.set_build_output(&build.join("out"));
            let transcript: String = paths.iter().map(|path| format!("cargo:rerun-if-changed={path}\n")).collect();
            fs::write(build.join("output"), transcript).unwrap();
        }

        fn watched_unit<'a>(&'a self, inv: &'a Invocation<'a>, store: &'a Store) -> Unit<'a> {
            let (k1, complete, reason, build_script) = level1_key(&self.f.ctx, inv, self.root.to_str().unwrap(), &self.f.paths, &self.f.env, &[], false);
            assert!(complete && reason.is_none() && build_script.is_some());
            Unit { build_script, ..test_unit(&self.f.ctx, inv, &self.f.paths, store, k1) }
        }
    }

    #[test]
    fn adaptive_frontend_threads_and_jobs_flags() {
        let f = Fixture::new("frontend-threads");
        let dir = &f.dir;
        let out_deps = dir.join("t/deps").to_string_lossy().into_owned();
        let out_build = dir.join("t/build").to_string_lossy().into_owned();
        let src = |name: &str, files: &[(&str, usize)]| {
            for (file, bytes) in files {
                let path = dir.join(name).join(file);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, vec![b' '; *bytes]).unwrap();
            }
            dir.join(name).join("src/lib.rs").to_string_lossy().into_owned()
        };
        let min_bytes = AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE);
        let final_only = AdaptiveThreads::FinalOnly(SMALL_CRATE_SOURCE);
        let early = parse_adaptive_threads(Some("early:150000")).unwrap();
        assert_eq!(early, AdaptiveThreads::EarlyDeps(SMALL_CRATE_SOURCE));
        for (raw, want) in [
            (None, None), (Some("0"), None), (Some("final:0"), None),
            (Some("1"), Some(min_bytes)), (Some("1000000"), Some(AdaptiveThreads::MinBytes(1_000_000))),
            (Some("final:1000000"), Some(AdaptiveThreads::FinalOnly(1_000_000))),
        ] {
            assert_eq!(parse_adaptive_threads(raw), want, "{raw:?}");
        }

        let unit = |root: &str, extra: &[&str], bin_name: bool, primary: bool, policy: AdaptiveThreads| {
            let mut a = vec!["--crate-name", "c", root, "--crate-type", "lib", "--emit=dep-info,metadata,link", "--out-dir", &out_deps];
            a.extend_from_slice(extra);
            one_frontend_thread(&Invocation::parse(a).unwrap(), bin_name, primary, policy)
        };
        let small = src("small", &[("src/lib.rs", 40_000), ("src/a/b.rs", 60_000), ("README.md", 400_000), ("src/data.bin", 400_000)]);
        let large = src("large", &[("src/lib.rs", 40_000), ("src/a/b/c/d.rs", 110_000)]);
        let exact = src("exact", &[("src/lib.rs", SMALL_CRATE_SOURCE as usize)]);
        assert!(unit(&small, &[], false, false, min_bytes));
        assert!(!unit(&large, &[], false, false, min_bytes));
        assert!(!unit(&exact, &[], false, false, min_bytes));
        assert!(unit(&large, &[], false, false, final_only));
        assert!(!unit(&large, &[], false, true, final_only));
        assert!(unit(&large, &["-Copt-level=3"], false, false, early));
        assert!(unit(&large, &["--extern", "dep=libdep.rlib"], false, false, early));
        assert!(!unit(&large, &["-Copt-level=3", "--extern", "dep=libdep.rlib"], false, false, early));
        assert!(!unit(&large, &["-Copt-level=3"], false, true, early));

        let pm = Invocation::parse(["--crate-name", "p", &large, "--crate-type", "proc-macro", "--emit=dep-info,link", "--out-dir", &out_deps]).unwrap();
        assert!(one_frontend_thread(&pm, false, true, final_only) && one_frontend_thread(&pm, false, false, early));
        let large_bin = src("large_bin", &[("src/main.rs", SMALL_CRATE_SOURCE as usize)]);
        let lb = Invocation::parse(["--crate-name", "lb", &large_bin, "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", &out_deps]).unwrap();
        let lb_test = Invocation::parse(["--crate-name", "lb", &large_bin, "--crate-type", "bin", "--emit=dep-info,link", "--test", "--out-dir", &out_deps]).unwrap();
        assert!(!one_frontend_thread(&lb, true, false, final_only) && one_frontend_thread(&lb_test, true, true, final_only));

        // 2,000-entry cap, package-root lib.rs, missing dir, build scripts vs binaries.
        let many_files: Vec<(String, usize)> = (0..2_001).map(|i| (format!("src/m{i}.txt"), 1)).collect();
        let many = src("many", &many_files.iter().map(|(p, b)| (p.as_str(), *b)).collect::<Vec<_>>());
        assert!(!unit(&many, &[], false, false, min_bytes));
        assert!(!unit("lib.rs", &[], false, false, min_bytes));
        assert!(!unit(&dir.join("missing/src/lib.rs").to_string_lossy(), &[], false, false, min_bytes));
        let build_rs = dir.join("large/build.rs").to_string_lossy().into_owned();
        let bs = Invocation::parse(["--crate-name", "build_script_build", &build_rs, "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", &out_build]).unwrap();
        assert!(one_frontend_thread(&bs, false, false, min_bytes) && !one_frontend_thread(&bs, true, false, min_bytes));

        // Standalone sibling targets ignore unrelated sibling `.rs` files; optimized main.rs keeps threads.
        let _ = src("multi", &[
            ("examples/btn.rs", 2_000), ("examples/other1.rs", 120_000), ("examples/other2.rs", 120_000),
            ("examples/big_ex.rs", 10_000), ("examples/big_ex/sub.rs", 150_000),
            ("tests/t1.rs", 2_000), ("tests/common.rs", 2_000), ("tests/common/mod.rs", 80_000), ("tests/t_big.rs", 200_000),
            ("benches/b1.rs", 2_000), ("benches/b_big.rs", 200_000),
            ("src/main.rs", 4_000),
        ]);
        let _ = src("bins", &[("src/bin/tool.rs", 2_000), ("src/bin/other.rs", 200_000)]);
        let bin_one = |sub: &str, rel: &str, extra: &[&str]| {
            let p = dir.join(sub).join(rel).to_string_lossy().into_owned();
            let mut a = vec!["--crate-name", "u", &p, "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", &out_deps];
            a.extend_from_slice(extra);
            one_frontend_thread(&Invocation::parse(a).unwrap(), true, false, min_bytes)
        };
        assert!(bin_one("multi", "examples/btn.rs", &["-C", "opt-level=3"]));
        assert!(!bin_one("multi", "examples/big_ex.rs", &[]));
        assert!(bin_one("multi", "tests/t1.rs", &["--test"]) && bin_one("multi", "tests/common.rs", &["--test"]));
        assert!(bin_one("multi", "benches/b1.rs", &["-C", "opt-level=3"]) && bin_one("bins", "src/bin/tool.rs", &["-C", "opt-level=3"]));
        assert!(bin_one("multi", "src/main.rs", &[]) && bin_one("multi", "src/main.rs", &["-C", "opt-level=1"]) && bin_one("multi", "src/main.rs", &["-C", "opt-level=3", "--test"]));
        for level in ["2", "3", "s", "z"] {
            assert!(!bin_one("multi", "src/main.rs", &["-C", &format!("opt-level={level}")]), "opt-level={level}");
        }

        // Derive-heavy primary package expands above 150 kB threshold.
        let derive_root = dir.join("derive_heavy/src/lib.rs");
        fs::create_dir_all(derive_root.parent().unwrap()).unwrap();
        let mut body = (0..32).map(|i| format!("#[derive(Serialize, Deserialize)]\npub struct S{i}(u64);\n")).collect::<String>();
        while body.len() < 40_000 { body.push_str("// padding\n"); }
        fs::write(&derive_root, body).unwrap();
        let dr = derive_root.to_string_lossy().into_owned();
        for p in [min_bytes, final_only] {
            assert!(!unit(&dr, &[], false, true, p) && unit(&dr, &[], false, false, p) && unit(&dr, &["--test"], false, true, p));
        }

        // `frontend_threads_arg` respects user `-Zthreads`, `--jobs-frontend`, and `--jobs`/`-j`.
        for (cmdline, want) in [
            ("--crate-name a src/lib.rs", Some("-Zthreads=4")),
            ("-Zunstable-options --jobs-frontend=6 src/lib.rs", None),
            ("-Zunstable-options --jobs-frontend 2 src/lib.rs", None),
            ("-Zunstable-options -Zthreads=2 src/lib.rs", None),
            ("-Zunstable-options -Z threads=2 src/lib.rs", None),
            ("-Zunstable-options --jobs=2 src/lib.rs", Some("-Zthreads=2")),
            ("-Zunstable-options --jobs 8 src/lib.rs", Some("-Zthreads=4")),
            ("-Zunstable-options -j 3", Some("-Zthreads=3")),
            ("-Zunstable-options -j3", Some("-Zthreads=3")),
            ("-Zunstable-options -j1", None),
            ("-Zunstable-options --jobs=auto", None),
            ("-C link-arg=-j2 --jobs-backend=1", Some("-Zthreads=4")),
        ] {
            assert_eq!(frontend_threads_arg("4", &args(cmdline)).as_deref(), want, "{cmdline}");
        }
    }

    #[test]
    fn untagged_target_and_config_scopes_and_depinfo_recording() {
        let dir = store::test_dir("untagged-target-scopes");
        let root = dir.join("target");
        let out = root.join("release/build/dep/hash/out");
        let source = root.join("workspace");
        fs::create_dir_all(&out).unwrap();
        fs::create_dir(&source).unwrap();
        assert!(untagged_target(&out, &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-lock"), []).unwrap();
        assert!(untagged_target(&out, &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-build-lock"), []).unwrap();
        assert_eq!(untagged_target(&out, &dir, &dir), Some(root.clone()));
        assert!(untagged_target(&out, &dir, &source).is_none() && untagged_target(&out, &source, &dir).is_none());
        assert!(untagged_target(&root.join("release/src"), &dir, &dir).is_none());
        fs::remove_file(root.join("release/.cargo-lock")).unwrap();
        assert_eq!(untagged_target(&root.join("release/deps"), &dir, &dir), Some(root.clone()));
        fs::remove_file(root.join("release/.cargo-build-lock")).unwrap();
        fs::create_dir(root.join("release/.fingerprint")).unwrap();
        assert!(untagged_target(&root.join("release/deps"), &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-lock"), []).unwrap();
        assert_eq!(untagged_target(&root.join("release/deps"), &dir, &dir), Some(root));

        let dep_path = dir.join("unit.d");
        let original = "unit.o: src/main.rs\nsrc/main.rs:\n# env-dep:USER_SETTING=value\n";
        fs::write(&dep_path, original).unwrap();
        for id in [Some("first"), Some("second"), None, Some("third")] {
            record_config_dependencies(&dep_path, &[("__FORGE_CONFIG_ID", id.map(str::to_owned))]).unwrap();
            let text = fs::read_to_string(&dep_path).unwrap();
            assert!(text.starts_with(original) && text.matches("# env-dep:__FORGE_CONFIG_ID").count() == 1);
            assert_eq!(parse_depinfo(&text).1, [("USER_SETTING".to_owned(), Some("value".to_owned())), ("__FORGE_CONFIG_ID".to_owned(), id.map(str::to_owned))]);
        }
        for scope in [ConfigScope::Host, ConfigScope::Check, ConfigScope::Target] {
            record_config_dependencies(&dep_path, &[(scope.env(), Some("id".into()))]).unwrap();
            assert_eq!(parse_depinfo(&fs::read_to_string(&dep_path).unwrap()).1, [("USER_SETTING".to_owned(), Some("value".to_owned())), (scope.env().to_owned(), Some("id".to_owned()))]);
            assert!(ConfigScope::recorded_in(format!("\u{1}main.rs\0{}\0deadbeef", scope.env()).as_bytes()));
        }
        assert!(!ConfigScope::recorded_in(b"\x01main.rs\0USER_SETTING\0value"));
        assert_eq!(ConfigScope::ALL.iter().map(|s| s.env()).collect::<HashSet<_>>().len(), ConfigScope::ALL.len());
        fs::remove_dir_all(dir).unwrap();

        let f = Fixture::new("config-scope");
        let t = &f.paths.target_dir;
        let scope = |ctx: &Ctx, flags: &str| {
            let a = args(&format!("--crate-name x src/lib.rs --out-dir {t}/debug/deps {flags}"));
            Invocation::parse(a.iter().map(String::as_str)).unwrap().config_scope(ctx)
        };
        let (lib, bin, pm, check) = (
            "--crate-type lib --emit=dep-info,metadata,link", "--crate-type bin --emit=dep-info,link",
            "--crate-type proc-macro --emit=dep-info,link", "--crate-type lib --emit=dep-info,metadata",
        );
        let unwind = Ctx { backend: Some("/plugin".into()), unwind: true, ..f.ctx.clone() };
        assert_eq!((scope(&unwind, lib), scope(&unwind, bin), scope(&unwind, pm), scope(&unwind, check)), (ConfigScope::Target, ConfigScope::Target, ConfigScope::Host, ConfigScope::Check));
        let host_mac = Ctx { host_macros: true, ..unwind.clone() };
        assert_eq!((scope(&host_mac, pm), scope(&host_mac, &format!("{pm} --test"))), (ConfigScope::Target, ConfigScope::Host));
        let abort = Ctx { unwind: false, ..unwind.clone() };
        assert_eq!((scope(&abort, lib), scope(&abort, &format!("{lib} -C panic=abort")), scope(&abort, bin)), (ConfigScope::Host, ConfigScope::Target, ConfigScope::Host));
        let abort_hm = Ctx { host_macros: true, ..abort };
        assert_eq!((scope(&abort_hm, lib), scope(&abort_hm, bin)), (ConfigScope::Target, ConfigScope::Host));
        let cross = Ctx { cross: true, ..unwind };
        assert_eq!((scope(&cross, lib), scope(&cross, &format!("{lib} --target aarch64-unknown-linux-gnu")), scope(&cross, &format!("{check} --target aarch64-unknown-linux-gnu"))), (ConfigScope::Host, ConfigScope::Target, ConfigScope::Check));
        let llvm = Ctx { backend: None, ..f.ctx.clone() };
        assert_eq!((scope(&llvm, lib), scope(&llvm, pm), scope(&llvm, check)), (ConfigScope::Target, ConfigScope::Target, ConfigScope::Check));
    }

    #[test]
    fn build_script_watches_directives_overlap_symlinks_and_revalidation() {
        // Directives ordering, dedup, package-relative directory watches, and Unicode whitespace.
        let mut f = Fixture::new("bs-watches");
        let root = f.dir.join("proj").canonicalize().unwrap();
        let pkg = root.join("crates/core");
        let (schema, migrations, unit) = (pkg.join("schema"), root.join("migrations"), root.join("target/release/build/foo"));
        for d in [&schema, &migrations, &unit.join("out"), &unit.join("run")] {
            fs::create_dir_all(d).unwrap();
        }
        f.env.insert("CARGO_MANIFEST_DIR".into(), pkg.to_str().unwrap().into());
        f.env.insert("OUT_DIR".into(), unit.join("out").to_str().unwrap().into());
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let key_with = |f: &Fixture| level1_key(&f.ctx, &inv, root.to_str().unwrap(), &f.paths, &f.env, &[], false);

        // Missing transcript -> blocked; `output` and `run/stdout` both work.
        let no_ext_inv = parse_invocation(cmd.split_once(" --extern").unwrap().0).unwrap();
        let status = || {
            let (_, c, r, _) = level1_key(&f.ctx, &no_ext_inv, root.to_str().unwrap(), &f.paths, &f.env, &[], false);
            (c, r)
        };
        assert_eq!(status(), (false, Some("untracked build input")));
        let stdout = unit.join("run/stdout");
        fs::write(&stdout, "").unwrap();
        assert_eq!(status(), (true, None));

        // Link-lib order matters; watch order/dedup/non-directives/unicode whitespace normalize.
        let s1 = "note\ncargo:rerun-if-env-changed=CC\ncargo::rustc-link-lib=alpha\ncargo:rerun-if-changed=schema\ncargo:rustc-link-lib=beta\ncargo::rerun-if-changed=../../migrations\n";
        let s2 = "\u{a0}cargo:rerun-if-changed=../../migrations\n\t\u{3000} cargo::rerun-if-changed=schema\ncargo:rerun-if-changed=schema\ncargo::rerun-if-env-changed=CC\ncargo::rustc-link-lib=alpha\ncargo:rustc-link-lib=beta\n";
        fs::write(&stdout, s1).unwrap();
        let k1 = key_with(&f).0;
        fs::write(&stdout, s2).unwrap();
        fs::write(root.join("unwatched.sql"), "select 1").unwrap();
        assert_eq!(key_with(&f).0, k1);
        fs::write(&stdout, s1.replace("=alpha", "=beta").replace("cargo:rustc-link-lib=beta", "cargo:rustc-link-lib=alpha")).unwrap();
        assert_ne!(key_with(&f).0, k1);
        fs::write(&stdout, s1).unwrap();
        fs::create_dir(schema.join("nested")).unwrap();
        let k_nested = key_with(&f).0;
        assert_ne!(k_nested, k1);
        fs::write(schema.join("nested/a.sql"), "select 1").unwrap();
        let k_file = key_with(&f).0;
        assert_ne!(k_file, k_nested);
        fs::write(migrations.join("001.sql"), "select 2").unwrap();
        assert_ne!(key_with(&f).0, k_file);
        fs::write(unit.join("out/gen.rs"), "const X: u32 = 1;").unwrap();
        assert_ne!(key_with(&f).0, k_file);

        // Overlapping build outputs or target tree and unreadable/missing watches are rejected.
        let out_ext = pkg.join("build/foo/out");
        f.set_build_output(&out_ext);
        let transcript = out_ext.parent().unwrap().join("output");
        let blocked = Some("untracked build input");
        for (m, watch, want) in [
            (&pkg, ".", blocked), (&pkg, "schema/..", blocked), (&pkg, "build/foo/out", blocked),
            (&pkg, "../../target", blocked), (&pkg, "../../target/release", blocked),
            (&pkg, "missing-dir", blocked), (&pkg, "schema", None),
        ] {
            let mut env = f.env.clone();
            env.insert("CARGO_MANIFEST_DIR".into(), m.to_str().unwrap().into());
            fs::write(&transcript, format!("cargo:rerun-if-changed={watch}\n")).unwrap();
            assert_eq!(level1_key(&f.ctx, &inv, root.to_str().unwrap(), &f.paths, &env, &[], false).2, want, "{watch}");
        }
        fs::write(&transcript, [0xff]).unwrap();
        assert_eq!(key_with(&f).2, blocked);

        // Unix-specific: symlinked watch roots, broken symlinks, mixed absolute watch sort, put/restore revalidation.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let mut c = Checkout::new("watch-unix");
            let (a, b, mig) = (c.root.join("a"), c.root.join("b"), c.root.join("migrations"));
            fs::create_dir_all(a.join("nested")).unwrap();
            fs::create_dir_all(b.join("nested")).unwrap();
            symlink(&a, &mig).unwrap();
            let reason = |c: &Checkout| level1_key(&c.f.ctx, &parse_invocation(&c.cmd).unwrap(), c.root.to_str().unwrap(), &c.f.paths, &c.f.env, &[], false).2;
            c.watch(&["../../a"]);
            assert_eq!(reason(&c), None);
            for w in ["../../migrations", "../../migrations/nested", "../../migrations/../a", mig.to_str().unwrap()] {
                c.watch(&[w]);
                assert_eq!(reason(&c), blocked, "{w}");
            }
            symlink("missing", a.join("broken.sql")).unwrap();
            c.watch(&["../../a"]);
            assert_eq!(reason(&c), blocked);
            fs::remove_file(a.join("broken.sql")).unwrap();

            // `Unit::put` and `Unit::restore` revalidate watches before publishing.
            let sql = a.join("nested/0042.sql");
            fs::write(&sql, "select 42;").unwrap();
            let past = SystemTime::now() - std::time::Duration::from_secs(60);
            for p in [&a.join("nested"), &sql] {
                fs::File::open(p).unwrap().set_modified(past).unwrap();
            }
            c.watch(&["../../a"]);
            let inv = parse_invocation(&c.cmd).unwrap();
            let store = Store::new(&c.f.ctx.store_root);
            let u = c.watched_unit(&inv, &store);
            let src = c.root.join("crates/foo/src/lib.rs");
            let lib = inv.out_dir.join("libfoo-abc.rlib");
            fs::write(inv.out_dir.join("foo-abc.d"), format!("{}: {}\n\n{}:\n", lib.display(), src.display(), src.display())).unwrap();
            let put = |u: &Unit<'_>, data: &[u8]| {
                fs::write(&lib, data).unwrap();
                let o = Output { rel: "libfoo-abc.rlib".into(), sha: hash::hex_of(data), size: data.len() as u64, exec: false };
                u.put(SystemTime::now() + std::time::Duration::from_secs(5), 1, vec![(lib.clone(), o, None, None)], b"", b"", &HashMap::new(), false, None)
            };
            fs::write(a.join("nested/0043.sql"), "select 43;").unwrap();
            assert_eq!(put(&u, b"v1").unwrap_err(), "build script inputs changed during the build");
            fs::remove_file(a.join("nested/0043.sql")).unwrap();
            assert_eq!(put(&u, b"v2").unwrap_err(), "build script inputs changed during the build");
            let fresh = c.watched_unit(&inv, &store);
            assert!(fresh.revalidate_watches(Some(UNIX_EPOCH)).is_err());
            put(&fresh, b"clean").unwrap();

            // Restore declines stale watch without touching existing outputs.
            let manifest = c.f.dir.join("manifest");
            let m = Manifest {
                stderr: store.ingest_replay(b"").unwrap(),
                depinfo: Some(("foo-abc.d".into(), store.ingest_replay(b"libfoo-abc.rlib: src/lib.rs\n").unwrap())),
                outputs: vec![Output { rel: "libfoo-abc.rlib".into(), sha: store.ingest_bytes(b"restored").unwrap(), size: 8, exec: false }],
                ..Manifest::default()
            };
            fs::write(&lib, b"prev").unwrap();
            fs::write(a.join("nested/0044.sql"), "x").unwrap();
            assert!(!fresh.restore(&fresh.k1, &manifest, &m).unwrap());
            assert_eq!(fs::read(&lib).unwrap(), b"prev");

            // Mixed absolute watches sort by portable name across checkouts.
            let (mut ca, shared, mut cz) = (Checkout::new("wo-a"), Fixture::new("wo-m"), Checkout::new("wo-z"));
            let ext = shared.dir.canonicalize().unwrap().join("external");
            fs::create_dir(&ext).unwrap();
            for co in [&mut ca, &mut cz] {
                let loc = co.root.join("schema");
                fs::create_dir(&loc).unwrap();
                fs::write(loc.join("t.sql"), "1").unwrap();
                co.watch(&[loc.to_str().unwrap(), ext.to_str().unwrap()]);
            }
            let ka = ca.watched_unit(&parse_invocation(&ca.cmd).unwrap(), &Store::new(&ca.f.ctx.store_root)).k1;
            let kz = cz.watched_unit(&parse_invocation(&cz.cmd).unwrap(), &Store::new(&cz.f.ctx.store_root)).k1;
            assert_eq!(ka, kz);
            fs::write(ext.join("x.sql"), "2").unwrap();
            assert_ne!(ka, cz.watched_unit(&parse_invocation(&cz.cmd).unwrap(), &Store::new(&cz.f.ctx.store_root)).k1);
        }
    }

    #[test]
    fn build_script_probes_exemption_and_boundaries() {
        let mut f = Fixture::new("bs-probe");
        let target = PathBuf::from(&f.paths.target_dir);
        let unit = target.join("release/build/foo-123");
        let (out, probe_sub, sibling, native) = (unit.join("out"), unit.join("out/probe"), target.join("release/build/foo-456/out"), f.dir.join("native"));
        for d in [&probe_sub, &sibling, &native] { fs::create_dir_all(d).unwrap(); }
        f.env.insert("OUT_DIR".into(), out.to_str().unwrap().into());

        let check = |f: &Fixture, out_dir: &Path, extra: &str| {
            let cmd = format!("--crate-name foo --edition=2021 src/probe.rs --crate-type lib --emit=dep-info,metadata --out-dir {} {extra}", out_dir.display());
            level1_key(&f.ctx, &parse_invocation(&cmd).unwrap(), f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false)
        };
        let (k_sub, c, r, s) = check(&f, &probe_sub, "");
        assert!(c && r.is_none() && s.is_none());
        assert!(check(&f, &out, "").2.is_none());
        assert!(check(&f, &probe_sub, &format!("-L native={}", native.display())).2.is_none());
        fs::write(unit.join("output"), "cargo:rerun-if-changed=deleted\ncargo:rustc-cfg=stale\n").unwrap();
        assert_eq!(check(&f, &probe_sub, "").0, k_sub);
        fs::write(out.join("gen.rs"), "pub const X: u32 = 1;").unwrap();
        assert_ne!(check(&f, &probe_sub, "").0, k_sub);

        let blocked = (false, Some("untracked build input"));
        let dep_rlib = target.join("release/deps/libdep-1.rmeta");
        for (dir, extra) in [
            (target.join("release/deps"), String::new()),
            (sibling, String::new()),
            (out.join("../../../../release/deps"), String::new()),
            (probe_sub.clone(), format!("--extern dep={}", dep_rlib.display())),
            (probe_sub.clone(), format!("-L dependency={}", native.display())),
            (probe_sub.clone(), format!("-L {}", native.display())),
            (probe_sub.clone(), format!("-L crate={}", native.display())),
        ] {
            let (_, c, r, _) = check(&f, &dir, &extra);
            assert_eq!((c, r), blocked, "{} {extra}", dir.display());
        }
        for bad_out in [target.clone(), f.dir.join("external/out"), target.join("release/build/foo-123/not_out")] {
            let p = bad_out.join("probe");
            fs::create_dir_all(&p).unwrap();
            let mut other = Fixture::new("bs-probe-bad");
            other.paths.target_dir = f.paths.target_dir.clone();
            other.env.insert("OUT_DIR".into(), bad_out.to_str().unwrap().into());
            let (_, c, r, _) = check(&other, &p, "");
            assert_eq!((c, r), blocked, "{}", bad_out.display());
        }
        #[cfg(unix)]
        {
            let link = out.join("escaped");
            std::os::unix::fs::symlink(target.join("release/deps"), &link).unwrap();
            let (_, c, r, _) = check(&f, &link, "");
            assert_eq!((c, r), blocked);
        }
    }

    #[test]
    fn out_dir_relative_digest_and_artifact_records() {
        let (a, b) = ("/work/a/target/release/build/foo/1/out", "/work/b/target/release/build/foo/1/out");
        let digest = |text: &str, out: &str| out_dir_relative_digest(text.as_bytes(), out);
        assert_eq!(digest("pub fn g() {}", a), None);
        assert_eq!(digest("", a), None);
        assert_eq!(digest("anything", ""), None);
        let file = |out: &str| format!("{out}/probe.d: build/probe.rs\n\n{out}/libprobe.rmeta: build/probe.rs\n");
        assert!(digest(&file(a), a).is_some() && digest(&file(a), a) == digest(&file(b), b));
        assert_eq!(digest(&file(a), b), None);
        for (in_a, in_b) in [
            (format!("{a} $OUT_DIR"), format!("$OUT_DIR {b}")), (format!("{a}{a}"), b.to_owned()),
            (format!("x{a}"), format!("{b}x")), (format!("ab{a}c"), format!("a{b}bc")), (format!("{a}/x"), format!("{b}/y")),
        ] {
            assert_ne!(digest(&in_a, a), digest(&in_b, b));
        }
        assert_ne!(digest(a, a), Some(hash::hex_of(a.as_bytes())));

        let sha = "a".repeat(64);
        let st = "16777234:410697468:6551:1796887409:520383954:1796887409:520451913";
        let id = format!("3\t{sha}\t{sha}\t1\t{st}\n");
        for ok in [
            id.as_str(), &format!("2\t{sha}\t{sha}\t0\n"), &format!("3\t{sha}\t\t0\t{st}\n"),
            &format!("2\t0\t{sha}\t{st}\n"), &format!("2\t1\t-\t{st}\n"), &format!("1\t0\t{st}\n"),
            &format!("v4\t-\t-\t0\t{st}\n"), "v4\t-\t-\t0\n",
        ] {
            assert!(is_artifact_record("/.forge-ids/libprobe.rmeta", ok.as_bytes()), "{ok:?}");
            assert!(is_artifact_record("/probe/.forge-ids/libprobe.rmeta.manifest-reader", ok.as_bytes()), "{ok:?}");
        }
        for bad_path in ["/libprobe.rmeta", "/.forge-ids", "/.forge-ids/sub/a", "/.forge-ids-2/a"] {
            assert!(!is_artifact_record(bad_path, id.as_bytes()), "{bad_path}");
        }
        let long = format!("3\t{}\t{sha}\n", "a".repeat(600));
        for bad in ["", "\n", "pub fn g() {}\n", "4\t0\t1:2:3\n", "v4\t-\t-\t1\t1:2:3\n", "v4\t-\t-\t0\t/work\n", "3\t0\t1:2:3\r\n", long.as_str()] {
            assert!(!is_artifact_record("/.forge-ids/a", bad.as_bytes()), "{bad:?}");
        }
        assert!(!is_artifact_record("/.forge-ids/a", b"3\t0\t\xff\n"));
    }

    #[test]
    fn out_dir_key_sharing_sensitivity_memo_and_k2() {
        let (mut a, mut b) = (Fixture::new("od-a"), Fixture::new("od-b"));
        let out_a = probed_out_dir(&mut a, 1, "pub fn g() {}");
        let out_b = probed_out_dir(&mut b, 2, "pub fn g() {}");
        assert_ne!(memoized_tree_state(&out_a, None), memoized_tree_state(&out_b, None));
        let shared = a.key_of(&a.cmdline());
        assert_eq!(shared, b.key_of(&b.cmdline()));

        // Different cargo hash directory name still shares K1.
        let moved = out_b.parent().unwrap().with_file_name("0123456789abcdef");
        fs::rename(out_b.parent().unwrap(), &moved).unwrap();
        let out_b = moved.join("out");
        fs::write(out_b.join("probe.d"), probe_depinfo(&out_b, "build/probe.rs")).unwrap();
        b.env.insert("OUT_DIR".into(), out_b.to_str().unwrap().into());
        assert_eq!(shared, b.key_of(&b.cmdline()));

        // Content/rename/subdir/binary/non-record mutations all change K1.
        let mut seen = HashSet::from([shared.clone()]);
        let mut differs = |what: &str, b: &Fixture| assert!(seen.insert(b.key_of(&b.cmdline())), "{what}");
        fs::write(out_b.join("generated.rs"), "pub fn g() -> u8 { 1 }").unwrap();
        differs("generated code", &b);
        fs::write(out_b.join("probe.d"), probe_depinfo(&out_b, "build/other.rs")).unwrap();
        differs("depinfo rest", &b);
        fs::copy(out_a.join("probe.d"), out_b.join("probe.d")).unwrap();
        differs("foreign OUT_DIR path", &b);
        fs::write(out_b.join("libprobe.rmeta"), b"other").unwrap();
        differs("probe metadata", &b);
        fs::create_dir_all(out_b.join("sub")).unwrap();
        fs::write(out_b.join("sub/t.bin"), [0u8, 159, 146]).unwrap();
        differs("subdir binary", &b);
        fs::write(out_b.join(".forge-ids/generated.rs"), "x").unwrap();
        differs("non-record in .forge-ids", &b);

        // Plain tree (no OUT_DIR mentions or records) matches `memoized_tree_state`.
        let mut plain_f = Fixture::new("od-plain");
        let plain_out = probed_out_dir(&mut plain_f, 1, "pub fn g() {}");
        fs::remove_dir_all(plain_out.join(".forge-ids")).unwrap();
        fs::remove_file(plain_out.join("probe.d")).unwrap();
        assert_eq!(memoized_out_dir_state(plain_out.to_str().unwrap(), None), memoized_tree_state(&plain_out, None));

        // OUT_DIR outside target_dir (or sibling prefix `target-2`) uses raw bytes.
        for suffix in ["elsewhere/out", "proj/target-2/out"] {
            for f in [&mut a, &mut b] {
                let out = f.dir.join(suffix);
                f.set_build_output(&out);
                fs::write(out.join("probe.d"), probe_depinfo(&out, "build/probe.rs")).unwrap();
            }
            assert_ne!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()), "{suffix}");
        }

        // Literal OUT_DIR in generated.rs shares K1 + `$OUT_DIR/...` name, diverges in K2.
        let k2_for = |f: &mut Fixture, ino| {
            let out = probed_out_dir(f, ino, "");
            fs::write(out.join("generated.rs"), format!("pub const D: &str = \"{}\";\n", out.display())).unwrap();
            let k1 = f.key_of(&f.cmdline());
            let p = Paths { build_out: Some((out.to_str().unwrap().into(), "/forge-out-dir/foo".into())), ..f.paths.clone() };
            let stored = p.norm_input(out.join("generated.rs").to_str().unwrap()).into_owned();
            let sha = file_sha(&p.resolve_input(&stored).unwrap()).unwrap();
            (k1.clone(), stored.clone(), level2_key(&k1, &[(stored, sha)], &[]))
        };
        let (k1a, sa, k2a) = k2_for(&mut a, 1);
        let (k1b, sb, k2b) = k2_for(&mut b, 2);
        assert_eq!((k1a, sa.clone()), (k1b, sb));
        assert!(sa.starts_with("$OUT_DIR") && k2a != k2b);

        #[cfg(unix)]
        {
            let mut m = Fixture::new("od-memo");
            let out = probed_out_dir(&mut m, 1, "pub fn g() {}");
            let sp = out.to_str().unwrap();
            let memo = m.dir.join("memo");
            std::thread::sleep(std::time::Duration::from_millis(50));
            let rel = memoized_out_dir_state(sp, None).unwrap();
            assert_eq!(memoized_out_dir_state(sp, Some(&memo)).unwrap(), rel);
            assert_eq!(fs::read_dir(&memo).unwrap().count(), 2);
            for e in fs::read_dir(&memo).unwrap() {
                let p = e.unwrap().path();
                let ch = if p.file_name().unwrap().to_str().unwrap().starts_with("out-dir-") { "1" } else { "0" };
                fs::write(p, ch.repeat(64)).unwrap();
            }
            assert_eq!(memoized_out_dir_state(sp, Some(&memo)).unwrap().0, "1".repeat(64));
            assert_eq!(memoized_tree_state(&out, Some(&memo)).unwrap().0, "0".repeat(64));
            fs::write(out.join("generated.rs"), "pub fn g() -> u8 { 2 }").unwrap();
            assert_eq!(memoized_out_dir_state(sp, Some(&memo)).unwrap(), memoized_out_dir_state(sp, None).unwrap());
        }
    }

    #[test]
    fn backend_failure_detection_held_stderr_and_retry_cleanup() {
        let mut f = Fixture::new("backend-fail");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();

        // Codegen, system assembler, and panic diagnostics blame Forge; user type errors do not.
        for (stderr, prefix) in [
            ("{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: register allocation failed\"}\n", "forge failed to compile foo.abc-cgu.0: register allocation failed"),
            ("{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: the system assembler failed on its assembly\"}\n", "forge failed to compile foo.abc-cgu.0: the system assembler failed"),
            ("{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: cannot run the system assembler: os error 2\"}\n", "forge failed to compile foo.abc-cgu.0: cannot run the system assembler"),
            ("\nthread '<unnamed>' (1) panicked at crates/forge-opt/src/lib.rs:390:13:\nverifier error\nthread 'lto' panicked at x.rs:1:1:\nsecond\nerror: the compiler unexpectedly panicked\n", "the backend panicked at crates/forge-opt/src/lib.rs:390:13: verifier error"),
        ] {
            let marker = llvm_only_marker(&f.ctx, &inv);
            let _ = fs::remove_file(&marker);
            note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
            assert!(marker_reason(&marker).starts_with(prefix), "{}", marker_reason(&marker));
        }
        let long_panic = panic_message(&format!("thread 'rustc' panicked at a.rs:1:2:\n{}\n", "x".repeat(1000))).unwrap();
        assert!(long_panic.ends_with("...") && long_panic.len() < 330 && !long_panic.contains('\n'));
        let other = Fixture::new("crate-err");
        let other_marker = llvm_only_marker(&other.ctx, &inv);
        note_backend_failure(&other.ctx, &inv, &other_marker, Some(1), b"{\"message\":\"mismatched types\"}\n");
        assert!(!other_marker.exists());

        // `starts_failure`, `announces_metadata`, and `Held::{told, kept}`.
        for yes in [
            br#"{"$message_type":"diagnostic","message":"m","level":"error","spans":[]}"#.as_slice(),
            br#"{"$message_type":"diagnostic","message":"ice","level":"error: internal compiler error"}"#,
            b"error[E0308]: mismatched types\n",
            b"thread 'rustc' (1) panicked at a.rs:1:1:\n",
        ] {
            assert!(starts_failure(yes));
        }
        for no in [
            br#"{"$message_type":"artifact","artifact":"x.rmeta","emit":"metadata"}"#.as_slice(),
            br#"{"$message_type":"diagnostic","level":"warning","children":[{"level":"error"}]}"#,
            br#"{"$message_type":"diagnostic","message":"say \"level\":\"error\"","level":"warning"}"#,
            b"warning: unused\n",
        ] {
            assert!(!starts_failure(no));
        }
        assert!(announces_metadata(br#"{"$message_type":"artifact","artifact":"x.rmeta","emit":"metadata"}"#));
        assert!(!announces_metadata(br#"{"$message_type":"artifact","artifact":"x.rlib","emit":"link"}"#));
        let stderr = b"warn\nerror: bad\nmeta\ntail\n";
        let held = Held { from: 5, passed: vec![16..21] };
        assert_eq!(held.told(stderr).collect::<Vec<_>>(), [&b"warn\n"[..], &b"meta\n"[..]]);
        assert_eq!(held.kept(stderr), b"error: bad\ntail\n");

        // `command` strips `LLVM_CODEGEN_ENV`; `retries_inline` & `restored_crash` & `forget_restored`.
        let (c, _) = command(&["rustc".into()], &[], &[], None, false);
        assert!(c.get_envs().any(|(k, v)| k == LLVM_CODEGEN_ENV && v.is_none()));
        assert!(retries_inline(&f.ctx, &inv, true));
        assert!(!retries_inline(&Ctx { no_llvm_fallback: true, ..f.ctx.clone() }, &inv, true));
        assert!(restored_crash(Exit { code: Some(0), signal: None }, b"internal compiler error").is_none());
        let rc = restored_crash(Exit { code: Some(101), signal: None }, b"thread 'rustc' panicked at a.rs:1:1:\nboom\n").unwrap();
        assert!(rc.reason.starts_with(RESTORED_REASON) && rc.reason.contains("panicked at a.rs:1:1: boom"));
        let drop_file = f.dir.join("restored-ref");
        fs::write(&drop_file, "x").unwrap();
        assert!(forget_restored(&drop_file) && !drop_file.exists());
        let store = Store::new(&f.ctx.store_root);
        let mut u = test_unit(&f.ctx, &inv, &f.paths, &store, "k1".into());
        assert!(u.runs_again_without_session());
        u.inline_retry = true;
        assert!(!u.runs_again_without_session());

        // Cleanup of partial outputs, `incremental_dir`, and `ice_report`.
        let out = Path::new(&f.paths.out_dir);
        let left = ["libfoo-abc.forge-lto", "foo-abc.foo.1a-cgu.0.rcgu.o", "foo-abc.foo.1a-cgu.1.rcgu.bc"];
        let kept = ["foo-abc.d", "libfoo-abc.rlib", "libfoo-abc.rmeta", "foo-abcd.x.rcgu.o"];
        for n in left.iter().chain(&kept) { fs::write(out.join(n), b"x").unwrap(); }
        remove_partial_outputs(&inv);
        assert!(left.iter().all(|n| !out.join(n).exists()) && kept.iter().all(|n| out.join(n).exists()));
        for set in ["-C incremental=/i", "-Cincremental=/i", "--codegen incremental=/i", "--codegen=incremental=/i", "-Cincremental=/x -C incremental=/i"] {
            assert_eq!(incremental_dir(&args(set)), Some(PathBuf::from("/i")), "{set}");
        }
        assert_eq!(incremental_dir(&args("-C opt-level=3")), None);
        let rsp = f.dir.join("args");
        fs::write(&rsp, "--crate-name\nfoo\n-C\nincremental=/i\n").unwrap();
        assert_eq!(incremental_dir(&[format!("@{}", rsp.display())]), Some(PathBuf::from("/i")));
        assert_eq!(ice_report(b"attach `/w/rustc-ice-2026-12-11-1.txt` to report\n"), Some(PathBuf::from("/w/rustc-ice-2026-12-11-1.txt")));
        assert_eq!(ice_report(b"see `/w/notes.txt` and rustc-ice-x\n"), None);
    }

    #[cfg(unix)]
    #[test]
    fn llvm_only_markers_are_private_and_never_written_through_a_link() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let stderr = b"{\"message\":\"forge failed to compile foo.abc-cgu.0: unsupported\"}\n";
        let reason = "forge failed to compile foo.abc-cgu.0: unsupported";
        let mode = |p: &Path| fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777;
        let f = Fixture::new("private-markers");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        let llvm_only = marker.parent().unwrap();

        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr);
        assert_eq!((marker_reason(&marker).as_str(), mode(llvm_only), mode(&marker)), (reason, 0o700, 0o600));
        let (victim, missing) = (f.dir.join("victim"), f.dir.join("missing"));
        fs::write(&victim, "kept").unwrap();
        for target in [&victim, &missing] {
            fs::remove_file(&marker).unwrap();
            symlink(target, &marker).unwrap();
            note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr);
            assert!(fs::symlink_metadata(&marker).unwrap().is_file() && mode(&marker) == 0o600);
        }
        fs::remove_file(&marker).unwrap();
        symlink(&missing, &marker).unwrap();
        let done = demote_host_macros(&f.ctx, &[HostRecord::of(&inv, Some(&marker))], "why");
        assert_eq!(done.markers, [marker.file_name().unwrap().to_string_lossy()]);
        let log = host_log(&f.ctx.store_root, &f.ctx.rustc_id, &f.ctx.backend_id);
        assert_eq!((fs::read_to_string(&log).unwrap().as_str(), mode(&log)), ("foo\twhy\n", 0o600));
        fs::remove_file(&log).unwrap();
        symlink(&victim, &log).unwrap();
        host_log_append(&f.ctx, "foo\twhy\n");
        assert_eq!(fs::read_to_string(&victim).unwrap(), "kept");
        assert!(!missing.exists());

        let elsewhere = f.dir.join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        fs::remove_dir_all(llvm_only).unwrap();
        symlink(&elsewhere, llvm_only).unwrap();
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr);
        host_log_append(&f.ctx, "foo\twhy\n");
        assert_eq!(fs::read_dir(&elsewhere).unwrap().count(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn late_wrapper_does_not_recreate_finished_session() {
        let mut f = Fixture::new("finished-session");
        let session = f.dir.join("session");
        f.ctx.session = Some(session.clone());
        session_line(&f.ctx, "hit", "foo", 1, 0, "");
        assert!(!session.exists());
    }

    #[test]
    fn borrowed_arguments_keep_the_key_format_and_order() {
        let f = Fixture::new("borrowed-arguments");
        let dep = format!("priv:dep={}/libdep-1.rmeta", f.paths.out_dir);
        let mut argv = [
            "--crate-name", "widget", "--crate-type=lib,rlib", "src/a b.rs",
            "--emit=dep-info,metadata,link", "-C", "panic=abort", "-Cextra-filename=-abc",
            "--cfg=feature=\"δ\"", "--target", "aarch64-apple-darwin", "--out-dir", &f.paths.out_dir,
            "--extern", &dep, "--extern=nop", "-L", "dependency=/deps", "--color=always",
        ];
        let key = |inv: &Invocation<'_>| level1_key(&f.ctx, inv, "/forge-fixture", &f.paths, &f.env, &["-Zthreads=4".into()], true);
        let inv = Invocation::parse(argv).unwrap();
        assert_eq!((inv.crate_types.as_slice(), inv.externs[0].spec, inv.dep_dirs.as_slice()), (["lib", "rlib"].as_slice(), "priv:dep", ["/deps"].as_slice()));
        let (digest, complete, uncacheable, _) = key(&inv);
        assert_eq!(digest, "45f43425d6eb22aaea5ddb6d5dd682ab4ca8db93e7e6f448d1f1965aa2a6e7b8");
        assert!(!complete && uncacheable.is_none());
        argv[2] = "--crate-type=rlib,lib";
        assert_ne!(key(&Invocation::parse(argv).unwrap()).0, digest);
        assert!(Invocation::parse(["-δ"]).is_none() && Invocation::parse(["@args"]).is_none() && Invocation::parse(["--crate-name"]).is_none());
    }

    #[test]
    fn invocation_parsing_extra_filename_and_rendering_keys() {
        let f = Fixture::new("parse-and-render");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        assert_eq!((inv.crate_name, inv.crate_types.as_slice(), inv.emit.as_slice(), inv.extra_filename), ("foo", &["lib"][..], &["dep-info", "metadata", "link"][..], "-abc"));
        assert!(inv.panic_abort && !inv.is_link() && inv.uncacheable.is_none() && inv.uses_forge(&f.ctx) && inv.can_be_extern());
        assert!(!parse_invocation(&format!("{cmd} --test")).unwrap().can_be_extern());
        assert!(parse_invocation("-vV").is_none() && parse_invocation("- --crate-name ___ --print=file-names --crate-type bin").is_none());
        assert_eq!(parse_invocation(&format!("{cmd} -C incremental=/x/incremental")).unwrap().uncacheable, Some("incremental"));
        let check = inc_check(&f);
        assert!(parse_invocation(&check).unwrap().is_check() && parse_invocation(&check).unwrap().uncacheable.is_none());
        assert_eq!(f.key_of(&check), f.key_of(&check.replace("/x/incremental", "/y/incremental")));

        for v in ["-C extra-filename=-abc", "-Cextra-filename=-abc", "-C extra_filename=-abc", "-Cextra_filename=-abc", "--codegen extra_filename=-abc", "--codegen=extra_filename=-abc", "--codegen=extra-filename=-abc"] {
            assert_eq!(parse_invocation(&cmd.replace("-C extra-filename=-abc", v)).unwrap().output_stem(), "foo-abc", "{v}");
        }
        let spec = f.dir.join("specs/my-target.json");
        fs::create_dir_all(spec.parent().unwrap()).unwrap();
        fs::write(&spec, "{\"arch\":\"x86_64\"}").unwrap();
        let spec_line = format!("{cmd} --target {}", spec.display());
        let k_spec = f.key_of(&spec_line);
        fs::write(&spec, "{\"arch\":\"aarch64\"}").unwrap();
        assert_ne!(k_spec, f.key_of(&spec_line));

        let rkey = |flags: &str| rendered_key("k1", &parse_invocation(&format!("{cmd} {flags}")).unwrap());
        let rkeys: HashSet<_> = ["", "--color=always", "--color=never", "--diagnostic-width=80", "--diagnostic-width 40"].into_iter().map(rkey).collect();
        assert_eq!(rkeys.len(), 5);
        assert_eq!(rkey("--color=always"), rkey("--color always"));
        assert!(is_quiet("") && is_quiet("{\"$message_type\":\"artifact\",\"artifact\":\"/a\"}\n") && !is_quiet("warning: unused\n"));

        for s in ["-Z force-unstable-if-unmarked", "-Zforce-unstable-if-unmarked", "-Z force_unstable_if_unmarked", "-Zforce_unstable_if_unmarked"] {
            assert!(is_sysroot_crate(&args(s)), "{s}");
        }
        assert!(!is_sysroot_crate(&args("-Z unstable-options")));
        assert_eq!(rust_src_root(&args("--crate-name std /h/.rustup/tc/lib/rustlib/src/rust/library/std/src/lib.rs")), Some("/h/.rustup/tc/lib/rustlib/src/rust"));
        assert_eq!(rust_src_root(&args("C:\\tc\\lib\\rustlib\\src\\rust\\library\\core\\src\\lib.rs")), Some("C:\\tc\\lib\\rustlib\\src\\rust"));
        assert_eq!(rust_src_root(&args("src/main.rs")), None);
    }

    #[test]
    fn rustc_option_tables_terminator_and_windows_argfiles() {
        const RUSTC_OPTIONS_WITH_VALUE: &[(&str, &str)] = &[
            ("--cfg", "feature=\"x\""), ("--check-cfg", "cfg(feature)"), ("-L", "native=/x"), ("-l", "foo"),
            ("--crate-type", "lib"), ("--crate-name", "w"), ("--edition", "2021"), ("--emit", "metadata"),
            ("--print", "crate-name"), ("-o", "out"), ("--out-dir", "/tmp/out"), ("--explain", "E0001"),
            ("--target", "x86_64-unknown-linux-gnu"), ("--allow", "warnings"), ("-A", "warnings"),
            ("--warn", "warnings"), ("-W", "warnings"), ("--force-warn", "warnings"), ("--deny", "warnings"),
            ("-D", "warnings"), ("--forbid", "warnings"), ("-F", "warnings"), ("--cap-lints", "allow"),
            ("--codegen", "opt-level=1"), ("-C", "opt-level=1"), ("--extern", "extra=/x/libextra.rlib"),
            ("--sysroot", "/sysroot"), ("-Z", "unstable-options"), ("--error-format", "json"), ("--json", "artifacts"),
            ("--color", "always"), ("--diagnostic-width", "80"), ("--remap-path-prefix", "/a=/b"),
            ("--remap-path-scope", "macro"), ("--jobs", "2"), ("-j", "2"), ("--jobs-frontend", "2"),
            ("--jobs-backend", "2"), ("--jobs-linker", "2"),
        ];
        const RUSTC_FLAGS: &[&str] = &["-h", "--help", "-g", "-O", "--test", "-V", "--version", "-v", "--verbose"];

        let f = Fixture::new("option-tables");
        let base = f.cmdline();
        let without_input = base.replace("/reg/foo-1.2.3/src/lib.rs", "");
        for &(flag, value) in RUSTC_OPTIONS_WITH_VALUE {
            assert!(if flag.starts_with("--") { LONG_WITH_VALUE.contains(&flag) } else { SHORT_WITH_VALUE.contains(&flag) }, "{flag}");
            assert!(parse_invocation(&format!("{without_input} -- {flag} {value}")).is_none(), "{flag}");
            if !matches!(flag, "--print" | "--explain" | "-o") {
                let val = if flag == "--out-dir" { f.paths.out_dir.as_str() } else { value };
                let sep_s = format!("{base} {flag} {val}");
                let sep = parse_invocation(&sep_s).unwrap();
                assert!(!sep.hashed.contains(&("input", val)), "{flag}");
                let attached = if flag.starts_with("--") { format!("{flag}={val}") } else { format!("{flag}{val}") };
                assert_eq!(sep.hashed, parse_invocation(&format!("{base} {attached}")).unwrap().hashed, "{flag}");
            }
        }
        for flag in RUSTC_OPTIONS_WITH_VALUE.iter().map(|&(fl, _)| fl).chain(RUSTC_FLAGS.iter().copied()) {
            assert_eq!(parse_invocation(&format!("{without_input} -- {flag}")).unwrap().hashed.last(), Some(&("input", flag)), "{flag}");
        }
        assert_eq!(parse_invocation(&base).unwrap().hashed, parse_invocation(&format!("{base} --")).unwrap().hashed);

        let ran = |a: &[String]| command(&["rustc".into()], a, &["-Zcodegen-backend=/p".into()], None, false).0.get_args().map(|x| x.to_string_lossy().into_owned()).collect::<Vec<_>>();
        assert_eq!(ran(&args("a.rs -- b.rs")), ["a.rs", "-Zcodegen-backend=/p", "--", "b.rs"]);

        let compiler = ["C:\\toolchains\\bin\\rustc.exe"];
        let many: Vec<String> = (0..2000).map(|k| format!("--extern=dep{k}=C:\\target\\release\\deps\\libdep{k}.rlib")).collect();
        let mut all: Vec<&str> = many.iter().map(String::as_str).collect();
        assert!(long_args_file(&compiler, &all[..10], WINDOWS_COMMAND_LINE).is_none());
        let (dir, at) = long_args_file(&compiler, &all, WINDOWS_COMMAND_LINE).unwrap();
        let path = at.strip_prefix('@').unwrap();
        assert!(Path::new(path).starts_with(dir.path()) && fs::read_to_string(path).unwrap().lines().collect::<Vec<_>>() == all);
        assert!(long_args_file(&compiler, &["a\nb"; 2000], WINDOWS_COMMAND_LINE).is_none());
        all.push("@C:\\extra\\rustc.rsp");
        assert!(long_args_file(&compiler, &all, WINDOWS_COMMAND_LINE).is_none());
        assert_eq!((windows_quoted_utf16_len("plain", false), windows_quoted_utf16_len("plain", true), windows_quoted_utf16_len("a\\\"b", false), windows_quoted_utf16_len("dir with space\\", false)), (5, 7, 8, 18));
        let exact = windows_command_line_utf16_len(&compiler, &["--cfg=foo"]);
        assert!(long_args_file(&compiler, &["--cfg=foo"], exact).is_none() && long_args_file(&compiler, &["--cfg=foo"], exact - 1).is_some());
    }

    #[test]
    fn clippy_splitting_key_cargo_lints_and_program_resolution() {
        let exe = std::env::consts::EXE_SUFFIX;
        let (driver, rustc) = (format!("/tc/bin/clippy-driver{exe}"), format!("/tc/bin/rustc{exe}"));
        let f = Fixture::new("clippy-all");
        let line = args(&f.cmdline());
        let with = |progs: &[&String]| progs.iter().copied().chain(&line).cloned().collect::<Vec<_>>();

        let argv = with(&[&driver, &rustc]);
        let (comp, rest) = split_compiler(&argv).unwrap();
        assert_eq!((comp, rest), (&[driver.clone(), rustc.clone()][..], line.as_slice()));
        assert!(!opaque_wrapper(comp) && !probe_cacheable(comp));
        assert!(is_clippy_driver(&driver) && !is_clippy_driver(&rustc) && !is_clippy_driver("/tc/bin/clippy-driver-old") && is_clippy_driver("Clippy-Driver.EXE") == cfg!(windows));
        assert!(is_rustc_program(&rustc) && !is_rustc_program(&driver) && !is_rustc_program("/tc/bin/rustc.exe.bak") && is_rustc_program("Rustc.EXE") == cfg!(windows));
        assert!(split_compiler(&[]).is_none() && split_compiler(&with(&[&rustc, &rustc])).unwrap().0.len() == 1);
        assert!(probe_cacheable(split_compiler(&with(&[&rustc])).unwrap().0));
        for wrapper in [format!("/tc/bin/my-wrapper{exe}"), format!("/tc/.cargo/rustc{exe}")] {
            let wargv = with(&[&wrapper, &rustc]);
            let (wc, _) = split_compiler(&wargv).unwrap();
            assert!(is_wrapper_invocation(&wargv) && opaque_wrapper(wc) && !probe_cacheable(wc));
        }

        // `clippy_key` sensitivity: env, clippy.toml/.clippy.toml shadowing, Cargo.toml, driver bytes, rustup proxy, @rsp, cargo lints.
        let (proj, member, conf, drv) = (f.dir.join("proj"), f.dir.join("proj/member"), f.dir.join("conf"), f.dir.join("clippy-driver"));
        fs::create_dir_all(&member).unwrap();
        fs::create_dir_all(&conf).unwrap();
        fs::write(member.join("Cargo.toml"), "[package]").unwrap();
        fs::write(&drv, "driver").unwrap();
        let chk = inc_check(&f);
        let ckey = |l: &str, vars: &[(&str, &str)]| {
            clippy_key(Some(&drv), &parse_invocation(l).unwrap(), &proj, |n| match n {
                "CARGO_MANIFEST_DIR" => Some(member.clone().into_os_string()),
                _ => vars.iter().find(|(k, _)| *k == n).map(|(_, v)| OsString::from(v)),
            })
        };
        let base = ckey(&chk, &[]).unwrap();
        let mut seen = HashSet::from([base.clone()]);
        let mut fresh = |r: Result<String, &'static str>| assert!(seen.insert(r.unwrap()));
        fresh(ckey(&chk, &[("CLIPPY_ARGS", "-Dwarnings__CLIPPY_HACKERY__")]));
        fresh(ckey(&chk, &[("CLIPPY_CONF_DIR", conf.to_str().unwrap())]));
        fresh(ckey(&chk, &[("CLIPPY_DISABLE_DOCS_LINKS", "1")]));
        fresh(ckey(&chk, &[("SYSROOT", "/other")]));
        fs::write(proj.join("clippy.toml"), "msrv = \"1.80\"").unwrap();
        fresh(ckey(&chk, &[]));
        fs::write(member.join(".clippy.toml"), "msrv = \"1.81\"").unwrap();
        let shadow = ckey(&chk, &[]);
        fresh(shadow.clone());
        fs::write(proj.join("clippy.toml"), "msrv = \"1.82\"").unwrap();
        assert_eq!(ckey(&chk, &[]), shadow);
        fs::write(member.join("Cargo.toml"), "[package]\n[lints]").unwrap();
        fresh(ckey(&chk, &[]));
        let mt = fs::metadata(&drv).unwrap().modified().unwrap();
        fs::write(&drv, "drivel").unwrap();
        fs::File::options().write(true).open(&drv).unwrap().set_modified(mt).unwrap();
        fresh(ckey(&chk, &[]));
        assert!(ckey(&chk, &[("CLIPPY_ARGS", "@flags")]).is_err() && ckey(&chk, &[("CLIPPY_ARGS", "--cfg=a@b__CLIPPY_HACKERY__")]).is_ok());
        assert_eq!(ckey(&chk, &[("CLIPPY_ARGS", "-Wclippy::cargo__CLIPPY_HACKERY__")]), Err(CARGO_LINTS));
        assert_eq!(ckey(&format!("{chk} --warn=clippy::multiple_crate_versions"), &[]), Err(CARGO_LINTS));
        assert!(ckey(&chk, &[("CLIPPY_CONF_DIR", "missing")]).is_err() && clippy_key(None, &parse_invocation(&chk).unwrap(), &proj, |_| None).is_err());
        fs::write(f.dir.join(format!("rustup{exe}")), "drivel").unwrap();
        assert!(ckey(&chk, &[]).is_err());

        // Lint flags in K1 & `names_cargo_lint`.
        let lint_keys: HashSet<_> = ["", "-Wunused", "-D unused", "-A unused", "-F unused", "--cap-lints=allow", "-Dwarnings"].into_iter().map(|fl| f.key_of(&format!("{chk} {fl}"))).collect();
        assert_eq!(lint_keys.len(), 7);
        assert_eq!(f.key_of(&format!("{chk} -D unused")), f.key_of(&format!("{chk} -Dunused")));
        for yes in ["-Wclippy::cargo", "#![warn(clippy /* c */ :: cargo)]", "clippy::wildcard-dependencies", "#![warn(clippy::r#cargo)]", "const A: &str = \"//\"; #[warn(clippy::cargo)]"] {
            assert!(names_cargo_lint(yes.as_bytes()), "{yes}");
        }
        for no in ["", "-Wclippy::pedantic", "use cargo::core;", "clippy::all // cargo", "clippy::/* cargo */all"] {
            assert!(!names_cargo_lint(no.as_bytes()), "{no}");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let write_bin = |d: &str, mode: u32| {
                let p = f.dir.join(d).join("clippy-driver");
                fs::create_dir_all(p.parent().unwrap()).unwrap();
                fs::write(&p, "#!/bin/sh\n").unwrap();
                fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
                p
            };
            write_bin("data", 0o644);
            let (one, two) = (write_bin("one", 0o755), write_bin("two", 0o755));
            let find = |dirs: &[&str]| resolve_program("clippy-driver", &f.dir, Some(std::env::join_paths(dirs).unwrap()));
            assert_eq!(find(&["missing", "data", "one", "two"]), Some(one.clone()));
            assert_eq!(find(&["two", "one"]), Some(two.clone()));
            assert_eq!(find(&["missing", "data"]), None);
            assert_eq!(resolve_program("./one/clippy-driver", &f.dir, None).unwrap().canonicalize().unwrap(), one.canonicalize().unwrap());
        }
    }

    #[test]
    fn deferred_native_code_and_lazy_libs_key() {
        let out = if cfg!(windows) { "C:/t/deps" } else { "/t/deps" };
        let base = format!("--crate-name foo --edition=2021 src/lib.rs --emit=dep-info,metadata,link -C opt-level=3 -C metadata=abc -C extra-filename=-abc --out-dir {out}");
        let target_lib_s = format!("{base} --crate-type lib --target aarch64-apple-darwin");
        let target_lib = parse_invocation(&target_lib_s).unwrap();
        assert!(target_lib.deferred_side_with(Some("auto"), None) && target_lib.plain_library(true));
        assert!(target_lib.deferred_side_with(Some("1"), Some("1")) && !target_lib.deferred_side_with(Some("1"), None));
        assert!(!target_lib.deferred_side_with(Some("auto"), Some("0")) && !target_lib.deferred_side_with(Some("0"), Some("1")) && !target_lib.plain_library(false));
        let shared_s = format!("{base} --crate-type lib");
        let shared = parse_invocation(&shared_s).unwrap();
        assert!(!shared.deferred_side_with(Some("auto"), None) && !shared.per_unit_dirs());
        let aborts_s = format!("{base} --crate-type lib -C panic=abort");
        let aborts = parse_invocation(&aborts_s).unwrap();
        assert!(aborts.deferred_side_with(Some("auto"), None) && aborts.plain_library(true));
        for types in ["cdylib", "staticlib", "dylib", "proc-macro", "bin", "cdylib --crate-type rlib", "lib,staticlib"] {
            assert!(!parse_invocation(&format!("{base} --crate-type {types} --target aarch64-apple-darwin")).unwrap().plain_library(true), "{types}");
        }
        assert!(!parse_invocation(&format!("{base} --crate-type lib --test --target aarch64-apple-darwin")).unwrap().plain_library(true));

        let f = Fixture::new("deferred-per-unit");
        let udir = |n: &str| f.dir.join(format!("release/build/{n}/0123/out"));
        for n in ["a", "b", "c", "mac"] { fs::create_dir_all(udir(n)).unwrap(); }
        let per_unit = |n: &str, rest: &str| format!("--crate-name {n} --edition=2021 src/lib.rs --emit=dep-info,metadata,link -C opt-level=3 -C metadata=abc -C extra-filename=-abc --out-dir {} {rest}", udir(n).display());
        let p_lib_s = per_unit("a", "--crate-type lib");
        let p_lib = parse_invocation(&p_lib_s).unwrap();
        assert!(p_lib.per_unit_dirs() && p_lib.deferred_side_with(Some("auto"), None) && !p_lib.deferred_side_with(Some("auto"), Some("0")));
        let mut sym = vec![0, 0, 0, 1, 0, 0, 0, 0];
        sym.extend_from_slice(b"___forge_deferred_native_code_b_1f\0");
        let mut ar = format!("!<arch>\n{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", "/", 0, 0, 0, 644, sym.len()).into_bytes();
        ar.extend_from_slice(&sym);
        ar.push(b'\n');
        fs::write(udir("b").join("libb-abc.rlib"), ar).unwrap();
        fs::write(udir("c").join("libc-abc.rlib"), "!<arch>\n").unwrap();
        let ext = |n: &str| format!("--extern {n}={}/lib{n}-abc.rlib", udir(n).display());
        let dep = |n: &str| format!("-L dependency={}", udir(n).display());
        let links_def = |rest: &str| parse_invocation(&per_unit("mac", &format!("--crate-type proc-macro {rest}"))).unwrap().links_deferred();
        assert!(!links_def(&format!("{} {}", ext("a"), dep("c"))) && links_def(&ext("b")) && links_def(&format!("{} {}", ext("a"), dep("b"))));

        assert!(tracks_env("FORGE_LAZY_LIBS") && !keys_env("FORGE_LAZY_LIBS"));
        let cmdline = f.cmdline();
        let inv = parse_invocation(&cmdline).unwrap();
        let lkey = |lazy: Option<&str>, deferred: bool| {
            let vars = [("FORGE_LTO", Some("auto")), ("FORGE_LAZY_LIBS", lazy), ("CARGO_PKG_VERSION", Some("1.2.3"))];
            let env = key_env(vars.iter().filter_map(|(k, v)| Some((OsString::from(k), OsString::from((*v)?)))));
            assert!(env.contains_key("FORGE_LTO") && !env.contains_key("FORGE_LAZY_LIBS"));
            let extra: Vec<String> = deferred.then(|| "forge:deferred-native-code".into()).into_iter().collect();
            level1_key(&f.ctx, &inv, "/reg/foo-1.2.3", &f.paths, &env, &extra, true).0
        };
        assert_eq!(lkey(None, false), lkey(Some("1"), false));
        assert_ne!(lkey(None, true), lkey(Some("0"), false));
    }

    #[test]
    fn backend_routing_wasm_and_no_llvm_fallback_matrix() {
        let mut f = Fixture::new("routing-wasm-strict");
        let base = f.cmdline();
        for flag in ["-Zcodegen-backend=cranelift", "-Z codegen-backend=cranelift", "-Zcodegen_backend=cranelift", "-Z codegen_backend=cranelift"] {
            assert!(!parse_invocation(&format!("{base} {flag}")).unwrap().uses_forge(&f.ctx), "{flag}");
        }
        assert_ne!(f.key_of(&format!("{base} -Zcodegen-backend=cranelift")), f.key_of(&format!("{base} -Zcodegen-backend=llvm")));

        let forge = |ctx: &Ctx, cmd: &str| parse_invocation(cmd).unwrap().uses_forge(ctx);
        let unwind = Ctx { unwind: true, ..f.ctx.clone() };
        let cross = Ctx { cross: true, ..unwind.clone() };
        let strict = Ctx { no_llvm_fallback: true, ..cross.clone() };
        assert!(forge(&f.ctx, &base) && !forge(&f.ctx, &base.replace("-C panic=abort", "")));
        assert!(forge(&unwind, &base.replace("-C panic=abort", "")) && !forge(&unwind, &base.replace("--crate-type lib", "--crate-type proc-macro")));
        assert!(forge(&cross, &format!("{base} --target aarch64-linux-android")) && !forge(&cross, &base));
        assert!(!forge(&f.ctx, &format!("{base} --target wasm32-wasip3")) && !forge(&f.ctx, &format!("{base} --target riscv64gc-unknown-linux-gnu")));
        assert!(!forge(&f.ctx, &base.replace("dep-info,metadata,link", "dep-info,metadata")));
        let cb = base.replace("--crate-name foo", "--crate-name compiler_builtins");
        assert!(forge(&f.ctx, &format!("{cb} --target aarch64-apple-darwin")) && !forge(&f.ctx, &format!("{cb} --target wasm32-wasip2")));
        assert!(is_experimental_windows(WINDOWS_GNU) && is_experimental_windows(WINDOWS_MSVC) && !is_experimental_windows("aarch64-apple-darwin"));

        // Wasm32 default abort, unwind+EH (`try_table`), WebAssembly 1.0 MVP/lime1/features, and PIC links.
        let eh = |fl: &str| wasm_exception_handling(fl.split_whitespace().map(|o| ("-C", o)));
        assert!(!eh("") && eh("target-feature=+exception-handling") && eh("target_feature=+simd128,+exception-handling") && eh("target-cpu=bleeding-edge"));
        assert!(!eh("target-cpu=bleeding-edge target-feature=-exception-handling") && !eh("target-feature=+exception-handling,-exception-handling") && eh("target-feature=-exception-handling,+exception-handling"));
        let all_wasm2 = "+bulk-memory,+multivalue,+mutable-globals,+nontrapping-fptoint,+reference-types,+sign-ext";
        for target in ["wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-wasip2", "wasm32-unknown-unknown"] {
            assert!(supported_target(target) && is_wasm32(target));
            let t_abort = format!("{base} --target {target}");
            let t_def = t_abort.replace("-C panic=abort", "");
            assert!(forge(&cross, &t_def) && parse_invocation(&t_def).unwrap().refused(&strict).is_none());
            assert!(forge(&cross, &format!("{t_def} -Cpanic=unwind -Cpanic=immediate-abort")));
            let t_unwind = format!("{t_def} -Cpanic=unwind");
            assert!(!forge(&cross, &t_unwind) && parse_invocation(&t_unwind).unwrap().refused(&strict).unwrap().ends_with("only with -Ctarget-feature=+exception-handling"));
            assert!(forge(&cross, &format!("{t_unwind} -Ctarget-feature=+exception-handling")));
            assert!(forge(&cross, &format!("{t_unwind} -C target-cpu=bleeding-edge")));
            assert!(!forge(&cross, &format!("{t_abort} -Ctarget-cpu=mvp")));
            assert!(forge(&cross, &format!("{t_abort} -Ctarget-cpu=mvp -Ctarget-feature={all_wasm2}")));
            assert!(!forge(&cross, &format!("{t_abort} -Ctarget-cpu=lime1")) && forge(&cross, &format!("{t_abort} -Ctarget-cpu=lime1 -Ctarget-feature=+bulk-memory,+reference-types")));
            for feat in ["bulk-memory", "bulk-memory-opt", "sign-ext", "nontrapping-fptoint", "mutable-globals", "multivalue", "reference-types", "call-indirect-overlong"] {
                let off_s = format!("{t_abort} -Ctarget-feature=-{feat}");
                let off = parse_invocation(&off_s).unwrap();
                assert!(!off.uses_forge(&cross) && off.refused(&strict).unwrap().contains(&format!("turn `{feat}` off")), "{target} {feat}");
            }
            assert!(forge(&cross, &format!("{t_abort} -Ctarget-feature=-bulk-memory,+bulk-memory")));
            for (pic, arg) in [
                ("-Clink-arg=-shared", "-shared"), ("-Clink-arg=--pie", "--pie"), ("-Clink_arg=--experimental-pic", "--experimental-pic"),
                ("-Zpre-link-arg=-shared", "-shared"), ("-Clink-arg=-Wl,--no-entry,-shared", "-Wl,--no-entry,-shared"),
            ] {
                let pic_s = format!("{t_abort} {pic}");
                let inv = parse_invocation(&pic_s).unwrap();
                assert!(!inv.uses_forge(&cross) && inv.refused(&strict).unwrap().contains(&format!("position-independent link (`{arg}`)")), "{pic}");
            }
            assert!(forge(&cross, &format!("{t_abort} -Crelocation-model=pic -Clink-arg=--export=shared")));
            // Wasm targets never receive a Forge linker override.
            let a = args(&t_abort.replace("--crate-type lib", "--crate-type bin"));
            let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            assert!(!default_cross_linker(&cross, &inv, &mut extra) && select_linux_gnu_linker(&cross, &inv, None).is_none() && extra.is_empty());
            assert!(rustdoc_linker_flags("aarch64-apple-darwin", ["--test", "--target", target].into_iter()).is_empty());
        }

        // MSVC unwind, `LIB` blocker, and `/DEF:` file keying.
        let msvc_bin = format!("{} --target={WINDOWS_MSVC}", base.replace("--crate-type lib", "--crate-type bin"));
        assert!(parse_invocation(&format!("{} --target={WINDOWS_MSVC}", base.replace("-C panic=abort", ""))).unwrap().panic_allows_forge());
        assert!(parse_invocation(&msvc_bin).unwrap().link_cache_blocker(Some(OsStr::new("sdk"))).is_some());
        assert!(parse_invocation(&msvc_bin).unwrap().link_cache_blocker(None).is_none());
        assert!(parse_invocation(&msvc_bin.replace(WINDOWS_MSVC, WINDOWS_GNU)).unwrap().link_cache_blocker(Some(OsStr::new("sdk"))).is_none());
        let bin_def_s = base.replace("--crate-type lib", "--crate-type bin");
        for (arg, name) in [("/DEF:exports,rel.def", "exports,rel.def"), (r#"-dEf:"foo = bar.def""#, "foo = bar.def")] {
            let opt = format!("link-arg={arg}");
            let inv = Invocation::parse(bin_def_s.split_whitespace().chain(["-C", &opt])).unwrap();
            assert_eq!(level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false).2, Some("untracked build input"));
            fs::write(f.dir.join(name), "EXPORTS\n foo\n").unwrap();
            let (k1, _, blocker, _) = level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false);
            assert!(blocker.is_none());
            fs::write(f.dir.join(name), "EXPORTS\n bar\n").unwrap();
            assert_ne!(k1, level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false).0);
        }
        assert_eq!(msvc_definition_file(r#"/DEF:"a"b.def""#), Some(r#"a"b.def"#));

        // `--no-llvm-fallback` invariant matrix + refused unit leaves `.forge-lto` intact.
        let ov_s = format!("{base} -Cpanic=unwind");
        let ov = parse_invocation(&ov_s).unwrap();
        assert!(ov.abort_overridden && ov.target_code(&f.ctx) && ov.uses_forge(&f.ctx));
        let plain = base.replace(" -C panic=abort", "");
        let targets = [String::new(), format!(" --target={HOST_TARGET}"), " --target=wasm32-wasip1".into(), format!(" --target={WINDOWS_MSVC}")];
        for (c, u) in [(false, false), (false, true), (true, false), (true, true)] {
            let ctx = Ctx { cross: c, unwind: u, no_llvm_fallback: true, ..f.ctx.clone() };
            for t in targets.iter().filter(|t| t.strip_prefix(" --target=").is_none_or(supported_target)) {
                for p in ["", " -C panic=abort", " -C panic=abort -Cpanic=unwind", " -Cpanic=unwind"] {
                    for b in ["", " -Zcodegen-backend=llvm"] {
                        let inv_s = format!("{plain}{t}{p}{b}");
                        let inv = parse_invocation(&inv_s).unwrap();
                        if inv.target_code(&ctx) {
                            assert_ne!(inv.uses_forge(&ctx), inv.refused(&ctx).is_some(), "c={c} u={u} {t}{p}{b}");
                        }
                    }
                }
            }
        }
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let refused_cmd = format!("{base} --target=wasm32-wasip1 -Cpanic=unwind");
        let refused_args = args(&refused_cmd);
        let sidecar = parse_invocation(&refused_cmd).unwrap().out_dir.join("libfoo-abc.forge-lto");
        fs::write(&sidecar, b"ir").unwrap();
        assert_eq!(run_invocation(Ctx { cross: true, no_llvm_fallback: true, ..f.ctx.clone() }, parse_invocation(&refused_cmd).unwrap(), &["false".into()], &refused_args, &refused_args, false, None, false), 101);
        assert!(fs::read_to_string(&session).unwrap().starts_with(&format!("{REFUSED_UNIT}\tfoo\t")) && fs::read(&sidecar).unwrap() == b"ir");
    }

    #[test]
    fn host_macros_routing_records_and_fallback_demotion() {
        const KILLED: Exit = Exit { code: None, signal: Some(9) };
        const FAILED: Exit = Exit { code: Some(1), signal: None };
        let mut f = Fixture::new("host-macros");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let lib_u = f.cmdline().replace("-C panic=abort ", "");
        let mac_u = lib_u.replace("--crate-type lib", "--crate-type proc-macro");
        let scr_u = lib_u.replace("--crate-type lib", "--crate-type bin").replace("--crate-name foo", "--crate-name build_script_build");
        let on = Ctx { host_macros: true, ..f.ctx.clone() };
        assert!(!parse_invocation(&mac_u).unwrap().uses_forge(&f.ctx) && parse_invocation(&mac_u).unwrap().uses_forge(&on) && !parse_invocation(&scr_u).unwrap().uses_forge(&on));
        assert!(!parse_invocation(&format!("{mac_u} --test")).unwrap().uses_forge(&on));

        // `HostRecord` v2 format, stamps, `llvm:` persisted fallback scan, and malformed rejection.
        let sample_cmd = host_cmdline(&f, "six", "proc-macro", &["seven"]);
        let sample_inv = parse_invocation(&sample_cmd).unwrap();
        let hex = "0123456789abcdef".repeat(4);
        let rec = HostRecord::of(&sample_inv, Some(Path::new(&hex)));
        let llvm_rec = HostRecord::of(&sample_inv, None);
        let fb_rec = HostRecord::of(&sample_inv, None).with_llvm_marker(Some(Path::new(&hex)));
        fs::create_dir_all(&rec.dir).unwrap();
        fs::write(rec.artifact(), "six").unwrap();
        let md = fs::metadata(rec.artifact()).unwrap();
        for st in extern_stamp_path(&rec.artifact()).into_iter().chain([portable_artifact_stamp(&md)]) {
            assert_eq!(HostRecord::parse(&rec.dir, &rec.lib, &rec.text(&st)), Some((rec.clone(), st.as_str())));
            assert_eq!(HostRecord::parse(&llvm_rec.dir, &llvm_rec.lib, &llvm_rec.text(&st)), Some((llvm_rec.clone(), st.as_str())));
            assert_eq!(HostRecord::parse(&fb_rec.dir, &fb_rec.lib, &fb_rec.text(&st)), Some((fb_rec.clone(), st.as_str())));
        }
        fb_rec.write();
        assert_eq!(HostRecord::of_artifact(&rec.artifact()), Some(fb_rec.clone()));
        assert!(!fb_rec.has_forge_code());
        let marker_file = f.ctx.store_root.join(store::STORE_VERSION).join("llvm-only").join(&hex);
        marker_store(&f.ctx).write_file(&marker_file, b"six: persisted reason\n").unwrap();
        assert_eq!(persisted_host_llvm_fallbacks(&Path::new(&f.paths.target_dir).join("release"), &f.ctx.store_root), vec![("six".to_owned(), "persisted reason".to_owned())]);
        assert!(HostRecord::parse(&rec.dir, &rec.lib, &format!("1\tproc-macro\tsix\t{hex}\t{}\n", stamp(&md))).is_none());
        assert!(HostRecord::parse(&rec.dir, &rec.lib, "2\tproc-macro\tsix\tllvm:bad\t1:2\n").is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            rec.write();
            let art = rec.artifact();
            let before = fs::metadata(&art).unwrap();
            let staged = art.with_extension("staged");
            fs::write(&staged, "SIX").unwrap();
            fs::File::options().write(true).open(&staged).unwrap().set_modified(before.modified().unwrap()).unwrap();
            fs::rename(&staged, &art).unwrap();
            assert_ne!(fs::metadata(&art).unwrap().ino(), before.ino());
            assert!(HostRecord::of_artifact(&art).is_none());
            let crashed = |sig| crashed_expanding(&parse_invocation(&f.cmdline()).unwrap(), Exit { code: None, signal: Some(sig) }, "", SystemTime::now());
            for sig in [libc::SIGILL, libc::SIGTRAP, libc::SIGABRT, libc::SIGFPE, libc::SIGKILL, libc::SIGBUS, libc::SIGSEGV, libc::SIGSYS] {
                assert!(crashed(sig));
            }
            for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGUSR1, libc::SIGPIPE] {
                assert!(!crashed(sig));
            }
        }

        // Demotion through transitive + LLVM-middle libraries, clearing false positives, and `--no-llvm-fallback` refusal.
        f.ctx.host_macros = true;
        f.ctx.unwind = true;
        let t = f.paths.target_dir.clone();
        let host_gen = |f: &Fixture| host_generation(&f.ctx.store_root, &f.ctx.rustc_id, &f.ctx.backend_id);
        let g0 = host_gen(&f);
        let cmds = [
            host_cmdline(&f, "base", "lib", &[]),
            host_cmdline(&f, "mid", "lib", &["base"]).replace("libbase-1.rlib", "libbase-1.rmeta"),
            host_cmdline(&f, "one", "proc-macro", &["mid"]),
            host_cmdline(&f, "two", "proc-macro", &[]),
        ];
        let [base, mid, one, two] = cmds.each_ref().map(|c| parse_invocation(c).unwrap());
        let mid_marker = llvm_only_marker(&f.ctx, &mid);
        marker_store(&f.ctx).write_file(&mid_marker, b"mid: pre-existing llvm\n").unwrap();
        for inv in [&base, &mid, &one, &two] { host_unit(&f, inv); }
        let user_cmd = format!(
            "{} --extern uno={t}/release/build/one/out/libone-1.{} -L dependency={t}/release/build/two/out",
            f.cmdline().replace("-C panic=abort ", "").replace("--crate-name foo", "--crate-name user"),
            std::env::consts::DLL_EXTENSION
        );
        let user = parse_invocation(&user_cmd).unwrap();
        fs::create_dir_all(user.out_dir).unwrap();
        let before = SystemTime::now();
        assert!(crash_to_confirm(&f.ctx, &user, KILLED, b"", before) && host_may_be_to_blame(&f.ctx, &user, KILLED, b"", before));
        assert!(!note_host_failure(&f.ctx, &user, None, FAILED, b"{\"message\":\"proc macro panicked\"}\n", before));
        assert!(fs::read_to_string(&session).unwrap().contains("hostnote\tuser\t"));

        // Unloadable `uno` demotes `one` AND `base` underneath LLVM `mid`, preserving `mid`'s pre-existing marker.
        assert!(note_host_failure(&f.ctx, &user, None, FAILED, b"can't find crate for `uno`\n", before));
        assert!(llvm_only_marker(&f.ctx, &one).exists() && llvm_only_marker(&f.ctx, &base).exists() && !llvm_only_marker(&f.ctx, &two).exists());
        assert_eq!(marker_reason(&mid_marker), "pre-existing llvm");
        assert_ne!(host_gen(&f), g0);
        for inv in [&base, &one] { host_unit(&f, inv); }
        host_unit_done_with_llvm(&f.ctx, &user, None, None);
        assert!(same_failure("crash", "crash") && same_failure("load a uno", "load uno b") && !same_failure("load uno", "load b"));

        // Crash blames `two`; repeating with LLVM clears `two` and logs `hostclear`; `--no-llvm-fallback` refuses without writing markers.
        assert!(note_host_failure(&f.ctx, &user, None, KILLED, b"", before) && llvm_only_marker(&f.ctx, &two).exists());
        host_unit(&f, &two);
        assert!(!note_host_failure(&f.ctx, &user, None, KILLED, b"", before) && !llvm_only_marker(&f.ctx, &two).exists());
        assert!(fs::read_to_string(&session).unwrap().ends_with("hostclear\tuser\t0\t0\t\n"));
        host_unit(&f, &two);
        host_unit_done_with_llvm(&f.ctx, &user, None, None);
        let strict = Ctx { no_llvm_fallback: true, ..f.ctx.clone() };
        fs::write(&session, b"").unwrap();
        let u_marker = llvm_only_marker(&strict, &user);
        note_failure(&strict, &user, Some(&u_marker), KILLED, b"", before);
        assert!(!llvm_only_marker(&strict, &two).exists() && !u_marker.exists() && fs::read_to_string(&session).unwrap().starts_with("refused\ttwo\t"));
    }

    #[test]
    fn key_sensitivity_explain_misses_and_env_exclusions() {
        let mut f = Fixture::new("key-all");
        let base = f.cmdline();
        let k0 = f.key_of(&base);
        let mut seen = HashSet::from([k0.clone()]);
        let mut differs = |w: &str, k: String| assert!(seen.insert(k), "{w}");
        for (w, cmd) in [
            ("opt", base.replace("opt-level=3", "opt-level=2")),
            ("feature", format!("{base} --cfg feature=\"alloc\"")),
            ("metadata", base.replace("metadata=abc", "metadata=abd")),
            ("target", format!("{base} --target aarch64-apple-darwin")),
            ("crate-type", base.replace("--crate-type lib", "--crate-type dylib")),
            ("panic", base.replace("-C panic=abort", "")),
            ("debuginfo", format!("{base} -C debuginfo=2")),
        ] {
            differs(w, f.key_of(&cmd));
        }
        f.ctx.rustc_id = "rustc 1.1".into(); differs("rustc", f.key_of(&base));
        f.ctx.backend_id = "plugin-2".into(); differs("plugin", f.key_of(&base));
        f.env.insert("FORGE_OPT".into(), "0".into()); differs("FORGE_OPT", f.key_of(&base));
        let script = f.dir.join("link.ld");
        fs::write(&script, "SECTIONS {}").unwrap();
        let linked = format!("{base} -C link-arg=-Wl,-T,{}", script.display());
        differs("ld", f.key_of(&linked));
        fs::write(&script, "SECTIONS { . = 0x1000; }").unwrap();
        differs("ld content", f.key_of(&linked));

        // Large explicit link inputs (> 16 MiB) are hashed by content even with preserved mtime.
        let big = f.dir.join("large.o");
        let mut file = fs::File::create(&big).unwrap();
        file.set_len((16 << 20) + 1).unwrap();
        let mt = file.metadata().unwrap().modified().unwrap();
        let big_s = format!("{base} -C link-arg=large.o");
        let big_inv = parse_invocation(&big_s).unwrap();
        let bk1 = level1_key(&f.ctx, &big_inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0;
        file.write_all(b"x").unwrap();
        file.set_modified(mt).unwrap();
        drop(file);
        assert_ne!(bk1, level1_key(&f.ctx, &big_inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0);

        // Relocatability across target dirs; path crates tied to cwd; rendering flags excluded.
        let (a, b) = (Fixture::new("reloc-a"), Fixture::new("reloc-b"));
        assert_eq!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()));
        assert_eq!(a.key_of(&a.cmdline()), a.key_of(&format!("{} --diagnostic-width=80", a.cmdline())));
        assert_ne!(
            level1_key(&a.ctx, &parse_invocation(&a.cmdline()).unwrap(), "/p1", &a.paths, &a.env, &[], true).0,
            level1_key(&a.ctx, &parse_invocation(&a.cmdline()).unwrap(), "/p2", &a.paths, &a.env, &[], true).0
        );

        // `--explain-misses`: `key_with_items`, secret redaction, `explain_source`, and `record_key`/`record_hit`.
        let items_of = |f: &Fixture, cmd: &str| {
            let inv = parse_invocation(cmd).unwrap();
            let mut items = Vec::new();
            assert_eq!(key_with_items(&f.ctx, &inv, "/reg/foo-1.2.3", &f.paths, &f.env, &[], inv.uses_forge(&f.ctx), Some(&mut items)).0, f.key_of(cmd));
            explain::KeyRecord::new("foo", "1.2.3", "foo", "lib", "src/lib.rs", items)
        };
        let before = items_of(&a, &a.cmdline());
        let diff = |now: &explain::KeyRecord| explain::diff(now, &before).into_iter().map(|c| (c.dim, c.what)).collect::<Vec<_>>();
        assert_eq!(diff(&items_of(&a, &a.cmdline().replace("opt-level=3", "opt-level=2"))), vec![("profile".to_owned(), vec!["-C opt-level: 3 → 2".to_owned()])]);
        let shown = items_of(&a, &format!("{} -C link-arg=/home/me/secret.ld --cfg d=\"/home/me/secret\"", a.cmdline())).to_text();
        assert!(!shown.contains("secret") && !shown.contains(&a.paths.target_dir));
        let root = if cfg!(windows) { "C:/home/me" } else { "/home/me" };
        assert_eq!(explain_source(&format!("{root}/p/src/lib.rs"), &format!("{root}/p"), &a.paths), "src/lib.rs");
        assert!(explain_source(&format!("{root}/secret/lib.rs"), &format!("{root}/p"), &a.paths).starts_with("external:"));

        let store = Store::open(&a.ctx.store_root).unwrap();
        let a_cmd = a.cmdline();
        let inv = parse_invocation(&a_cmd).unwrap();
        let mut u = test_unit(&a.ctx, &inv, &a.paths, &store, k0.clone());
        let parts = KeyParts { cwd: "/reg/foo-1.2.3", env: &a.env, extra: &[], key_known: AtomicBool::new(false) };
        u.key_parts = Some(parts);
        let mpath = store.unit_manifest_path(&k0, &"1".repeat(64));
        u.record_hit(&k0, &mpath);
        assert!(store.key_records("foo", 10).is_empty(), "must not record key when manifest is absent");
        let m = Manifest { crate_name: "foo".into(), stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
        store.write_manifest(&k0, &"1".repeat(64), &m).unwrap();
        u.record_hit(&k0, &mpath);
        assert_eq!(store.key_records("foo", 10).len(), 1);

        // Env exclusions (subcommands, timings, S3, PGO, dev-dylib, host-linker, front-end only).
        for name in [
            "FORGE_WATCH_POLL", "FORGE_DOCKER", "FORGE_REPO", "FORGE_INDEX_URL", "FORGE_ADVISORY_DB_URL", "FORGE_CARGO_INSTALL",
            "FORGE_RELOCATE_WORKSPACE", "__FORGE_WORKSPACE_ROOT", "FORGE_OFFLINE", "FORGE_SINGLE_FLIGHT", "FORGE_MAX_MEMORY",
            "FORGE_SCHEDULER_MEM", crate::timings::ENV, forge::ir::time::ENV, forge::ir::time::LOG_ENV,
            "FORGE_STORE_S3_BUCKET", "FORGE_STORE_S3_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID", "FORGE_DEV_DYLIB",
            "FORGE_LINKER", "FORGE_TURBO", "FORGE_CGU_CACHE", "FORGE_STORE_INCREMENTAL", "FORGE_STORE_INCR_MAX_SIZE",
            "__FORGE_FRESH_PROFILE", HOST_LINKER_ENV, INTERNAL_HOST_LINKER_ENV, PGO_GEN_OUT_ENV,
        ] {
            assert!(!tracks_env(name), "{name}");
        }
        assert!(FRONT_END_ONLY_ENV.iter().all(|n| !tracks_env(n)) && PGO_ENV.iter().all(|n| keys_env(n)) && !keys_env(PGO_HOST_ENV));
        assert!(tracks_env("FORGE_OPT") && tracks_env("FORGE_LTO"));

        // PGO host code detection, `is_target_cpu_native`, `is_link`, and `single_flight_key`.
        let pgo_ctx = Ctx { backend: Some("/p".into()), host_macros: true, unwind: true, cross: false, ..f.ctx.clone() };
        let pgo_host = |name: &str, extra: &str, bin: bool, hint: Option<&str>| {
            parse_invocation(&format!("--crate-name {name} src/lib.rs --emit=dep-info,link --out-dir {}/release/deps {extra}", f.paths.target_dir))
                .unwrap()
                .pgo_host_code(&pgo_ctx, bin, hint)
        };
        assert!(pgo_host("mac", "--crate-type proc-macro", false, None) && pgo_host("build_script_build", "--crate-type bin", false, None));
        assert!(!pgo_host("build_script_build", "--crate-type bin -C opt-level=3", true, None) && !pgo_host("mac", "--test", false, None));
        assert!(!pgo_host("x", "--crate-type lib", false, None) && pgo_host("x", "--crate-type lib", false, Some(PGO_HOST_NO_OPT)));
        assert!(!pgo_host("x", "--crate-type lib -C opt-level=3", false, Some(PGO_HOST_NO_OPT)) && pgo_host("x", "--crate-type lib -C opt-level=3", false, Some(PGO_HOST_NO_TARGET)));

        assert!(parse_invocation(&format!("{base} -C target-cpu=native")).unwrap().is_target_cpu_native());
        assert!(!parse_invocation(&format!("{base} -C target-cpu=native -C target-cpu=generic")).unwrap().is_target_cpu_native());
        assert!(parse_invocation(&base.replace("--crate-type lib", "--crate-type bin")).unwrap().is_link() && !parse_invocation(&base).unwrap().is_link());

        let (wt1, wt2, wt3) = (f.dir.join("wt1/lib.rs"), f.dir.join("wt2/lib.rs"), f.dir.join("wt3/lib.rs"));
        for (p, body) in [(&wt1, "pub fn v() -> u32 { 1 }"), (&wt2, "pub fn v() -> u32 { 1 }"), (&wt3, "pub fn v() -> u32 { 2 }")] {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, body).unwrap();
        }
        let ws_paths = Paths { workspace: Some(Workspace { real: f.dir.to_string_lossy().into(), spelled: f.dir.to_string_lossy().into(), manifest_dir: f.dir.to_string_lossy().into() }), ..f.paths.clone() };
        let sf = |p: &Path, paths: &Paths| single_flight_key(&k0, &parse_invocation(&format!("--crate-name d {} --crate-type lib --emit=dep-info,link --out-dir {}", p.display(), f.paths.out_dir)).unwrap(), paths);
        assert_eq!(sf(&wt1, &ws_paths), sf(&wt2, &ws_paths));
        assert_ne!(sf(&wt1, &ws_paths), sf(&wt3, &ws_paths));
        assert_eq!(sf(&wt1, &f.paths), k0);
    }

    #[test]
    fn unit_put_reuses_settled_hashes_and_skips_gc_and_restore_rolls_back() {
        let f = Fixture::new("put-restore-gc");
        let out = Path::new(&f.paths.out_dir);
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let store = Store::open(&f.ctx.store_root).unwrap();

        // `collect_outputs` by name, mtime, and explicit reported set.
        let before = SystemTime::now();
        for name in ["libfoo-abc.rlib", "libfoo-abc.rmeta", "foo-abc.d", "foo-abc.1.rcgu.o", "libfoo-abcd.rlib"] {
            fs::write(out.join(name), name).unwrap();
        }
        let names: Vec<_> = collect_outputs(&inv, before, &HashSet::new(), Some(&HashMap::new())).unwrap().into_iter().map(|o| o.rel).collect();
        assert_eq!(names, ["foo-abc.1.rcgu.o", "libfoo-abc.rlib", "libfoo-abc.rmeta"]);
        let later = SystemTime::now() + std::time::Duration::from_secs(5);
        assert!(collect_outputs(&inv, later, &HashSet::new(), None).unwrap().is_empty());
        assert_eq!(collect_outputs(&inv, later, &HashSet::from(["libfoo-abc.rmeta".into()]), None).unwrap().len(), 1);

        // `Unit::restore` rollback on corrupt/missing/oversized blobs leaves previous outputs intact & cleans staging files.
        let unit = test_unit(&f.ctx, &inv, &f.paths, &store, "k1".into());
        let mut m = Manifest { stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
        let (old, other) = (inv.out_dir.join("libfoo-abc.rlib"), inv.out_dir.join("libfoo-abc.rmeta"));
        let _ = fs::remove_file(&other);
        fs::write(&old, b"previous").unwrap();
        m.outputs.push(Output { rel: "libfoo-abc.rlib".into(), sha: store.ingest_bytes(b"new").unwrap(), size: 3, exec: false });
        let sha = store.ingest_bytes(b"meta").unwrap();
        let blob = store.blob_path(&sha);
        m.outputs.push(Output { rel: "libfoo-abc.rmeta".into(), sha, size: 4, exec: false });
        let manifest = f.dir.join("manifest");
        for bad in [Some(&b"bad!"[..]), None] {
            if let Some(b) = bad { fs::write(&blob, b).unwrap(); } else { fs::remove_file(&blob).unwrap(); }
            assert!(unit.restore("k1", &manifest, &m).is_err());
            assert_eq!(fs::read(&old).unwrap(), b"previous");
            assert!(!other.exists() && fs::read_dir(inv.out_dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-tmp-")));
        }
        store.ingest_bytes(b"meta").unwrap();
        m.outputs[1].size = u64::MAX;
        assert_eq!(unit.restore("k1", &manifest, &m).unwrap_err().kind(), io::ErrorKind::InvalidData);
        m.outputs[1].size = 4;
        assert!(unit.restore("k1", &manifest, &m).unwrap() && fs::read(&old).unwrap() == b"new" && fs::read(&other).unwrap() == b"meta");

        // `parallel_map` preserves order and short-circuits on failure.
        for workers in [1, 4] {
            assert_eq!(parallel_map((0..20).collect(), workers, |x: u32| x * 2, |_| false), (0..20).map(|x| Some(x * 2)).collect::<Vec<_>>());
            let stopped = parallel_map((0..20).collect(), workers, |x: u32| x, |&x| x == 5);
            assert!(stopped[..=5].iter().all(Option::is_some));
            if workers == 1 { assert!(stopped[6..].iter().all(Option::is_none)); }
        }

        // Direct `Unit::put` tests: reuses settled `prev_hashes` (incl. `system_lib_dir`), rejects unsettled/dirty/leaks, skips non-blocking `gc.lock`.
        #[cfg(unix)]
        {
            let c = Checkout::new("put-direct");
            let src = c.root.join("crates/foo/src/lib.rs");
            std::thread::sleep(std::time::Duration::from_millis(30));
            let read_started = SystemTime::now();
            let (data, st) = read_with_stamp(&src).unwrap();
            let real_sha = hash::hex_of(&data);
            let stored_key = c.f.paths.norm_input(src.to_str().unwrap()).into_owned();
            let sentinel = "f".repeat(64);
            let sys_cmd = format!("{} -L native=/usr/lib", c.cmd);
            let sys_inv = parse_invocation(&sys_cmd).unwrap();
            assert!(needs_static_native_link_check(&sys_inv, &c.f.paths));
            let lib = sys_inv.out_dir.join("libfoo-abc.rlib");
            fs::write(&lib, b"rlib").unwrap();
            fs::write(sys_inv.out_dir.join("foo-abc.d"), format!("{}: {}\n\n{}:\n", lib.display(), src.display(), src.display())).unwrap();
            let mk_out = || vec![(lib.clone(), Output { rel: "libfoo-abc.rlib".into(), sha: hash::hex_of(b"rlib"), size: 4, exec: false }, None, None)];
            let started = SystemTime::now() + std::time::Duration::from_secs(5);
            let st_store = Store::open(&c.f.ctx.store_root).unwrap();
            let k1 = c.key_in(&sys_cmd, &c.root);
            let u = test_unit(&c.f.ctx, &sys_inv, &c.f.paths, &st_store, k1.clone());

            // 1. Settled prev_hashes with static_native_link=Some(false) reuses sentinel without re-reading.
            let prev = HashMap::from([(stored_key.clone(), Some(HashedInput { sha: sentinel.clone(), stamp: st.clone(), read_started, cargo_lint: None, static_native_link: Some(false) }))]);
            assert!(u.put(started, 1, mk_out(), b"", b"", &prev, false, None).is_ok());
            assert_eq!(st_store.manifests(&k1).next().unwrap().1.inputs, vec![(stored_key.clone(), sentinel)]);

            // 2. static_native_link=Some(true) rejects without storing.
            let prev_bad = HashMap::from([(stored_key.clone(), Some(HashedInput { sha: "e".repeat(64), stamp: st.clone(), read_started, cargo_lint: None, static_native_link: Some(true) }))]);
            assert_eq!(u.put(started, 1, mk_out(), b"", b"", &prev_bad, false, None).unwrap_err(), "untracked build input");

            // 3. Unsettled prev_hashes (read_started=UNIX_EPOCH) re-hashes from disk.
            let s2 = Store::open(&c.root.join("store2")).unwrap();
            let u2 = test_unit(&c.f.ctx, &sys_inv, &c.f.paths, &s2, k1.clone());
            let prev_unset = HashMap::from([(stored_key.clone(), Some(HashedInput { sha: "e".repeat(64), stamp: st, read_started: UNIX_EPOCH, cargo_lint: None, static_native_link: Some(false) }))]);
            assert!(u2.put(started, 1, mk_out(), b"", b"", &prev_unset, false, None).is_ok());
            assert_eq!(s2.manifests(&k1).next().unwrap().1.inputs, vec![(stored_key, real_sha)]);

            // 4. Workspace leak in non-reader library is rejected; exclusive `gc.lock` returns immediately without blocking.
            assert_eq!(u2.put(started, 1, mk_out(), b"", b"", &HashMap::new(), true, None).unwrap_err(), "output embeds the workspace path");
            let gc = fs::File::options().read(true).write(true).create(true).truncate(false).open(c.root.join("store2/v2/gc.lock")).unwrap();
            gc.lock().unwrap();
            assert_eq!(u2.put(started, 1, mk_out(), b"", b"", &HashMap::new(), false, None).unwrap_err(), "the store is being collected");
            gc.unlock().unwrap();
        }
    }

    #[test]
    fn external_native_dir_validation_symlinks_bounds_fast_fail_and_memo() {
        let mut f = Fixture::new("ext-native-all");
        let dir = f.dir.join("ext-libs");
        let subdir = dir.join("pkgconfig");
        fs::create_dir_all(&subdir).unwrap();
        let (archive, dylib, nested) = (dir.join("libext.a"), dir.join("libext.dylib"), subdir.join("libext.pc"));

        // Mixed archives + Mach-O/ELF dylibs: subdir contents ignored, same-mtime rewrites & dir/file swaps tracked.
        for (target, magic, changed) in [
            ("aarch64-apple-darwin", b"\xcf\xfa\xed\xfe\x00\x00\x00\x00".as_slice(), b"\xcf\xfa\xed\xfe\x00\x00\x00\x01".as_slice()),
            ("x86_64-unknown-linux-gnu", b"\x7fELF\x02\x01\x01\x00".as_slice(), b"\x7fELF\x02\x01\x01\x01".as_slice()),
        ] {
            let cmd = format!("{} -L native={} --target={target}", f.cmdline(), dir.display());
            let inv = parse_invocation(&cmd).unwrap();
            let key = || level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
            fs::write(&archive, b"!<arch>\nv1").unwrap();
            fs::write(&dylib, magic).unwrap();
            fs::write(&nested, "v1").unwrap();
            let (k1, _, r, _) = key();
            assert!(r.is_none());
            fs::write(&nested, "v2").unwrap();
            assert_eq!(key().0, k1);
            let mt = fs::metadata(&archive).unwrap().modified().unwrap();
            fs::write(&archive, b"!<arch>\nv2").unwrap();
            fs::File::options().write(true).open(&archive).unwrap().set_modified(mt).unwrap();
            let k2 = key().0;
            assert_ne!(k2, k1);
            fs::write(&dylib, changed).unwrap();
            assert_ne!(key().0, k2);
        }

        // Reject thin archive, GNU ld script, wrong-OS dylib, plain file, and non-native search kinds.
        let _ = fs::remove_file(&dylib);
        fs::write(dir.join("libext.so"), b"\x7fELF\x02\x01\x01\x00").unwrap();
        let linux_cmd = format!("{} -L native={} --target=x86_64-unknown-linux-gnu", f.cmdline(), dir.display());
        let linux_inv = parse_invocation(&linux_cmd).unwrap();
        for (name, bytes) in [
            ("libthin.a", b"!<thin>\n/x/a.o/\n".as_slice()),
            ("libscript.so", b"/* GNU ld script */\nGROUP ( /x/a.so )\n".as_slice()),
            ("libmac.dylib", b"\xcf\xfa\xed\xfe\x00\x00\x00\x00".as_slice()),
            ("zzz.json", br#"{"v":1}"#.as_slice()),
        ] {
            let p = dir.join(name);
            fs::write(&p, bytes).unwrap();
            let mut hashed = 0usize;
            assert!(external_lib_dir_with(&dir, false, None, MAX_EXTERNAL_LIB_ENTRIES, MAX_EXTERNAL_LIB_BYTES, |pa, k, m, i, l| { hashed += 1; hash_library_streaming(pa, k, false, m, i, l) }).is_none());
            assert_eq!(hashed, 0, "Pass 1 must fast-fail before hashing for {name}");
            assert_eq!(level1_key(&f.ctx, &linux_inv, "/p", &f.paths, &f.env, &[], true).2, Some("untracked build input"));
            fs::remove_file(&p).unwrap();
        }
        for kind in ["framework", "crate", "all"] {
            let kind_s = format!("{} -L {kind}={} --target=x86_64-unknown-linux-gnu", f.cmdline(), dir.display());
            let inv = parse_invocation(&kind_s).unwrap();
            assert_eq!(level1_key(&f.ctx, &inv, "/p", &f.paths, &f.env, &[], true).2, Some("untracked build input"), "{kind}");
        }

        // Byte-count & entry-count bounds fail closed in Pass 1 before hashing.
        let mut big_a = b"!<arch>\n".to_vec(); big_a.resize(1024, b'x');
        let mut big_so = b"\x7fELF\x02\x01\x01\x00".to_vec(); big_so.resize(1024, b'y');
        fs::write(&archive, &big_a).unwrap();
        fs::write(dir.join("libext.so"), &big_so).unwrap();
        let mut hashed = 0usize;
        assert!(external_lib_dir_with(&dir, false, None, MAX_EXTERNAL_LIB_ENTRIES, 1500, |p, k, m, i, l| { hashed += 1; hash_library_streaming(p, k, false, m, i, l) }).is_none() && hashed == 0);
        assert!(external_lib_dir_with(&dir, false, None, MAX_EXTERNAL_LIB_ENTRIES, 4096, |p, k, m, i, l| { hashed += 1; hash_library_streaming(p, k, false, m, i, l) }).is_some() && hashed == 2);
        let cdir = f.dir.join("count-bound");
        fs::create_dir(&cdir).unwrap();
        fs::write(cdir.join("liba.a"), b"!<arch>\nv1").unwrap();
        for i in 0..MAX_EXTERNAL_LIB_ENTRIES { fs::create_dir(cdir.join(format!("s{i:04}"))).unwrap(); }
        let c_s = format!("{} -L native={} --target=x86_64-unknown-linux-gnu", f.cmdline(), cdir.display());
        let cinv = parse_invocation(&c_s).unwrap();
        assert_eq!(level1_key(&f.ctx, &cinv, "/p", &f.paths, &f.env, &[], true).2, Some("untracked build input"));
        fs::remove_dir(cdir.join(format!("s{:04}", MAX_EXTERNAL_LIB_ENTRIES - 1))).unwrap();
        assert_eq!(level1_key(&f.ctx, &cinv, "/p", &f.paths, &f.env, &[], true).2, None);

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            // System dir gate: external_lib_dir_key never digests `/usr/lib`.
            let verb_s = format!("{} -l static:+verbatim=/abs/libfoo.a --target=x86_64-unknown-linux-gnu", f.cmdline());
            let verb_inv = parse_invocation(&verb_s).unwrap();
            assert!(is_system_lib_dir(Path::new("/usr/lib")) && system_lib_dir_key(Path::new("/usr/lib"), &verb_inv).is_none() && external_lib_dir_key(Path::new("/usr/lib"), &verb_inv, None, true).is_none());
            // File & directory symlinks, broken symlink, and symlink to ld script.
            let real_so = f.dir.join("real.so");
            fs::write(&real_so, b"\x7fELF\x02\x01\x01\x00").unwrap();
            symlink(&real_so, dir.join("liblink.so")).unwrap();
            let k_sym = level1_key(&f.ctx, &linux_inv, "/p", &f.paths, &f.env, &[], true).0;
            fs::write(&real_so, b"\x7fELF\x02\x01\x01\x01").unwrap();
            assert_ne!(level1_key(&f.ctx, &linux_inv, "/p", &f.paths, &f.env, &[], true).0, k_sym);
            symlink(f.dir.join("missing"), dir.join("libbroken.so")).unwrap();
            assert_eq!(level1_key(&f.ctx, &linux_inv, "/p", &f.paths, &f.env, &[], true).2, Some("untracked build input"));
            fs::remove_file(dir.join("libbroken.so")).unwrap();
            fs::remove_file(dir.join("liblink.so")).unwrap();
        }

        #[cfg(any(unix, windows))]
        {
            f.ctx.session = Some(f.dir.join("forge-session"));
            let memo = memo_dir(f.ctx.session.as_ref().unwrap());
            std::thread::sleep(std::time::Duration::from_millis(50));
            let first = external_lib_dir(&dir, false, Some(&memo)).unwrap();
            let entry = fs::read_dir(&memo).unwrap().next().unwrap().unwrap().path();
            assert!(entry.file_name().unwrap().to_str().unwrap().starts_with("extlib-"));
            let planted = "0".repeat(64);
            fs::write(&entry, &planted).unwrap();
            assert_eq!(external_lib_dir(&dir, false, Some(&memo)).unwrap(), planted);
            let mt = fs::metadata(&archive).unwrap().modified().unwrap();
            fs::write(&archive, b"!<arch>\nchanged!").unwrap();
            fs::File::options().write(true).open(&archive).unwrap().set_modified(mt).unwrap();
            let updated = external_lib_dir(&dir, false, Some(&memo)).unwrap();
            assert!(updated != planted && updated != first && updated == external_lib_dir(&dir, false, None).unwrap());
        }
    }

    #[test]
    fn external_native_requests_linker_search_args_and_rsp() {
        let f = Fixture::new("ext-native-reqs");
        let dir = f.dir.join("ext-libs");
        fs::create_dir_all(dir.join("pkgconfig")).unwrap();
        let archive = dir.join("libfoo.a");
        fs::write(&archive, b"!<arch>\nv1").unwrap();
        fs::write(dir.join("libfoo.so"), b"\x7fELF\x02\x01\x01\x00").unwrap();
        let bin = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let d = dir.display().to_string();

        // All `-L` / `-Clink-arg=-L` / `-Zpre-link-arg=-L` search-dir spellings track archive content & reject ld scripts.
        for extra in [
            vec!["-C".into(), format!("link-arg=-L{d}")],
            vec!["-C".into(), format!("link-arg=-Wl,-L,{d}")],
            vec!["-C".into(), "link-arg=-L".into(), "-C".into(), format!("link-arg={d}")],
            vec!["-Z".into(), format!("pre-link-arg=-L{d}")],
        ] {
            let argv: Vec<String> = args(&bin).into_iter().chain(["--target=x86_64-unknown-linux-gnu".into()]).chain(extra.clone()).collect();
            let inv = Invocation::parse(argv.iter().map(String::as_str)).unwrap();
            let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true);
            fs::write(&archive, b"!<arch>\nv1").unwrap();
            let (k1, _, r, _) = key();
            assert!(r.is_none(), "{extra:?}");
            fs::write(&archive, b"!<arch>\nv2").unwrap();
            assert_ne!(key().0, k1, "{extra:?}");
            fs::write(&archive, b"!<thin>\n").unwrap();
            assert_eq!(key().2, Some("untracked build input"), "{extra:?}");
        }
        fs::write(&archive, b"!<arch>\nv1").unwrap();

        // Explicit `-l` & raw linker flags validation matrix.
        let run = |extra: &str| {
            let cmd = format!("{bin} -L native={d} --target=x86_64-unknown-linux-gnu {extra}");
            level1_key(&f.ctx, &parse_invocation(&cmd).unwrap(), "/p", &f.paths, &f.env, &[], true).2
        };
        for ok in [
            "-l static=foo", "-l dylib:+as-needed=foo", "-l framework=CoreFoundation",
            "-C link-arg=-Wl,-l,foo", "-C link-arg=-Wl,-weak-lfoo",
            "-C link-arg=-Xlinker -C link-arg=-l -C link-arg=-Xlinker -C link-arg=foo",
        ] {
            assert_eq!(run(ok), None, "{ok}");
        }
        for bad in [
            "-l static:+verbatim=/abs/libfoo.a", "-l static=../libfoo", "-l static=foo/bar", "-l static=:foo",
            "-l framework:+verbatim=CoreFoundation", "-l unknown=foo",
            "-C link-arg=-Wl,-l,../libfoo.a", "-C link-arg=-l:../libfoo.a", "-C link-arg=-l -C link-arg=../x",
            "-C link-arg=-Xlinker -C link-arg=-l:../x.a", "-C link-arg=-Xlinker",
            "-C link-arg=-reexport-l../x", "-C link-arg=-weak-l",
        ] {
            assert_eq!(run(bad), Some("untracked build input"), "{bad}");
        }

        // Linker `@rsp` files invalidate keys while macOS dyld `@rpath`/`@loader_path` tokens stay cacheable.
        let rsp = f.dir.join("link.rsp");
        for extra in ["-C link-arg=@link.rsp", "-C link-arg=-Wl,@link.rsp", "-Z pre-link-arg=@link.rsp"] {
            let rsp_s = format!("{bin} {extra}");
            let inv = parse_invocation(&rsp_s).unwrap();
            fs::write(&rsp, b"a.o\n").unwrap();
            let (k1, _, r1, _) = level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true);
            fs::write(&rsp, b"b.o\n").unwrap();
            let (k2, _, r2, _) = level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true);
            assert!(r1.is_some() && r2.is_some() && k1 != k2, "{extra}");
        }
        for dyld in ["-C link-arg=-Wl,-rpath,@loader_path/../lib", "-C link-arg=-Wl,-install_name,@rpath/a.dylib", "-C link-arg=@executable_path/h"] {
            let dyld_s = format!("{bin} {dyld}");
            let inv = parse_invocation(&dyld_s).unwrap();
            assert_eq!(level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).2, None, "{dyld}");
        }

        // Literal single quotes in `-C link-args` keep multiple files keyed.
        let (one, two) = (f.dir.join("'one.o'"), f.dir.join("'two.o'"));
        fs::write(&one, b"1a").unwrap();
        fs::write(&two, b"2a").unwrap();
        let base_a = args(&f.cmdline());
        let inv = Invocation::parse(base_a.iter().map(String::as_str).chain(["-C", "link-args='one.o' 'two.o'"])).unwrap();
        let k1 = level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0;
        fs::write(&two, b"2b").unwrap();
        assert_ne!(k1, level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0);
    }

    #[test]
    fn target_tree_hash_thin_archives_linker_scripts_and_system_lib_dirs() {
        let mut f = Fixture::new("tree-and-syslib");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        write_id(&dep, "id", &file_sha(&dep).unwrap(), true);
        let native = Path::new(&f.paths.target_dir).join("native");
        let out = Path::new(&f.paths.target_dir).join("release/build/foo-1/out");
        fs::create_dir_all(&native).unwrap();
        f.set_build_output(&out);
        let cmd = format!("{} -L native={}", f.cmdline(), native.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = |f: &Fixture| level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);

        // Benign files in tree-hashed target dirs remain cacheable; thin archives & external-ref linker scripts mark uncacheable while still tracking sibling `.so` changes.
        fs::write(native.join("libreal.a"), b"!<arch>\nINPUT(/ext/a.o)").unwrap();
        fs::write(native.join("link.ld"), "SECTIONS { . = 0x1000; }\n").unwrap();
        fs::write(out.join("gen.rs"), "const S: &str = \"GROUP ( /x )\";\n").unwrap();
        assert_eq!((key(&f).1, key(&f).2), (true, None));
        for (in_out, name, body) in [
            (false, "libthin.a", b"!<thin>\n/ext/a.o/\n".as_slice()),
            (false, "libfoo.so", b"/* GNU ld script */\nGROUP ( /ext/a.so )\n".as_slice()),
            (false, "link.x", b"INCLUDE memory.x\n".as_slice()),
            (true, "libout.so", b"GROUP ( /ext/b.so )\n".as_slice()),
        ] {
            let d = if in_out { &out } else { &native };
            let (p, sib) = (d.join(name), d.join("libnative.so"));
            fs::write(&p, body).unwrap();
            fs::write(&sib, b"\x7fELF-v1").unwrap();
            let (k1, c, r, _) = key(&f);
            assert!(!c && r == Some("untracked build input"), "{name}");
            fs::write(&sib, b"\x7fELF-v2").unwrap();
            assert_ne!(key(&f).0, k1, "{name}");
            fs::remove_file(&p).unwrap();
            fs::remove_file(&sib).unwrap();
        }

        // Memoized tree state & Unix symlink cycle detection.
        #[cfg(any(unix, windows))]
        {
            let memo = f.dir.join("tree-memo");
            std::thread::sleep(std::time::Duration::from_millis(50));
            let first = memoized_tree_state(&native, Some(&memo)).unwrap();
            assert!(first.1);
            let entry = fs::read_dir(&memo).unwrap().next().unwrap().unwrap().path();
            fs::write(&entry, "0".repeat(64)).unwrap();
            assert_eq!(memoized_tree_state(&native, Some(&memo)).unwrap().0, "0".repeat(64));
            let f1 = native.join("libreal.a");
            let mt = fs::metadata(&f1).unwrap().modified().unwrap();
            fs::write(&f1, b"!<arch>\nINPUT(/ext/b.o)").unwrap();
            fs::File::options().write(true).open(&f1).unwrap().set_modified(mt).unwrap();
            assert_eq!(memoized_tree_state(&native, Some(&memo)).unwrap(), memoized_tree_state(&native, None).unwrap());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let cyc = f.dir.join("cyc");
            fs::create_dir(&cyc).unwrap();
            symlink(&cyc, cyc.join("loop")).unwrap();
            assert!(memoized_tree_state(&cyc, None).is_none());
        }

        // Standard Unix system lib dir predicate, `system_lib_dir_key_in`, and `source_links_static_native`.
        for ok in ["/usr/lib", "/usr/lib64", "/lib", "/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-musl"] {
            assert!(is_system_lib_path(Path::new(ok)), "{ok}");
        }
        for bad in ["usr/lib", "/usr/local/lib", "/opt/homebrew/lib", "/usr/lib/pkgconfig", "/tmp/lib"] {
            assert!(!is_system_lib_path(Path::new(bad)), "{bad}");
        }
        let sys = f.dir.join("syslib");
        fs::create_dir(&sys).unwrap();
        let canon = fs::canonicalize(&sys).unwrap();
        let skey = |target: &str, flags: &str| {
            let cmd = format!("--crate-name foo --edition=2021 src/lib.rs --crate-type bin --emit=dep-info,link --out-dir {} --target {target} {flags}", f.paths.out_dir);
            system_lib_dir_key_in(&canon, &parse_invocation(&cmd).unwrap())
        };
        assert!(skey("x86_64-unknown-linux-gnu", "-l static:+verbatim=libfoo.a").is_none());
        assert!(skey("x86_64-unknown-linux-gnu", "-l static:-verbatim=missing").is_some());
        let absent = skey("x86_64-unknown-linux-gnu", "-l static=alpha").unwrap();
        fs::write(canon.join("libalpha.a"), b"!<arch>\nv1").unwrap();
        let pres1 = skey("x86_64-unknown-linux-gnu", "-l static=alpha").unwrap();
        fs::write(canon.join("libalpha.a"), b"!<arch>\nv2").unwrap();
        assert!(absent != pres1 && pres1 != skey("x86_64-unknown-linux-gnu", "-l static=alpha").unwrap());
        fs::write(canon.join("libalpha.a"), b"!<thin>\n").unwrap();
        assert!(skey("x86_64-unknown-linux-gnu", "-l static=alpha").is_none());
        // Dylib `.so` script rejected; fallback to `.a`; rename `-l orig:renamed`; Apple Mach-O `.dylib`.
        fs::write(canon.join("libbeta.so"), b"GROUP ( /lib/libc.so.6 )\n").unwrap();
        assert!(skey("x86_64-unknown-linux-gnu", "-l beta").is_none());
        fs::write(canon.join("libbeta.so"), b"\x7fELF\x02\x01\x01\x00").unwrap();
        assert!(skey("x86_64-unknown-linux-gnu", "-l beta").is_some());
        fs::write(canon.join("libgamma.a"), b"!<arch>\nv1").unwrap();
        let fb1 = skey("x86_64-unknown-linux-gnu", "-l gamma").unwrap();
        fs::write(canon.join("libgamma.a"), b"!<arch>\nv2").unwrap();
        assert_ne!(fb1, skey("x86_64-unknown-linux-gnu", "-l gamma").unwrap());
        assert!(skey("x86_64-unknown-linux-gnu", "-l static=orig:gamma").is_some());
        fs::write(canon.join("libdelta.dylib"), b"bad").unwrap();
        assert!(skey("aarch64-apple-darwin", "-l delta").is_none());
        fs::write(canon.join("libdelta.dylib"), b"\xcf\xfa\xed\xfe\x00\x00\x00\x00").unwrap();
        assert!(skey("aarch64-apple-darwin", "-l delta").is_some());

        for yes in [r#"#[link(name = "foo", kind = "static")]"#, r#"#[cfg_attr(unix, link(name = "f", kind = "static"))]"#, r#"#[link(name = "a", kind = "raw-dylib")]"#, r#"#[link(name = "liba.a", modifiers = "+verbatim")]"#] {
            assert!(source_links_static_native(yes.as_bytes()), "{yes}");
        }
        for no in [r#"#[link(name = "z")]"#, "std::fs::hard_link(a, static_b);", "fn link_static(x: &'static str) {}"] {
            assert!(!source_links_static_native(no.as_bytes()), "{no}");
        }
    }

    #[test]
    fn probes_key_streams_and_identity() {
        assert_eq!(probe_streams(b"2\nokwarning"), Some((&b"ok"[..], &b"warning"[..])));
        assert_eq!(probe_streams(b"0\n"), Some((&b""[..], &b""[..])));
        assert!(probe_streams(b"4\nabc").is_none() && probe_streams(format!("{}\n", usize::MAX).as_bytes()).is_none());

        let f = Fixture::new("probe");
        let key = |cmdline: &str, env: &[(&str, &str)]| {
            probe_key(&f.ctx, "/tc/bin/rustc", &args(cmdline), env.iter().map(|(k, v)| (k.to_string(), v.to_string())))
        };
        let info = "- --crate-name ___ --print=file-names --target aarch64-apple-darwin --crate-type rlib --print=sysroot --print=cfg -Wwarnings";
        let (ver, target) = (key("-vV", &[]).unwrap(), key(info, &[]).unwrap());
        assert_ne!(ver, target);
        assert_ne!(key(&format!("{info} -C target-feature=+neon"), &[]).unwrap(), target);
        assert_ne!(key(info, &[("RUSTC_BOOTSTRAP", "1")]).unwrap(), target);
        assert_eq!(key(info, &[("HOME", "/x"), ("CARGO_PKG_NAME", "y")]).unwrap(), target);
        assert!(key("- --print cfg -Zthreads=4 -Z unstable-options", &[]).is_some());
        let cmd = f.cmdline();
        for not_probe in [
            cmd.as_str(), "src/lib.rs --print=file-names", "- --print cfg -Z self-profile",
            "- --print=cfg=out.txt", "- --crate-type=bin", "--version", "-vV --sysroot /x", "- --print cfg -C target-cpu=native",
        ] {
            assert!(key(not_probe, &[]).is_none(), "{not_probe}");
        }
        assert!(key(info, &[("RUST_TARGET_PATH", "/specs")]).is_none());
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            assert!(key(info, &[("Rust_Target_Path", "/specs")]).is_none());
            assert!(windows_null_handle(fs::File::open("NUL").unwrap().as_raw_handle()));
            assert!(!windows_null_handle(fs::File::open(std::env::current_exe().unwrap()).unwrap().as_raw_handle()));
            let (pipe, _w) = io::pipe().unwrap();
            assert!(!windows_null_handle(pipe.as_raw_handle()));
        }
        #[cfg(unix)]
        {
            let rustc = f.dir.join("rustc");
            fs::write(&rustc, b"compiler-v1").unwrap();
            let k1 = probe_key(&f.ctx, rustc.to_str().unwrap(), &args("-vV"), std::iter::empty()).unwrap();
            let mt = fs::metadata(&rustc).unwrap().modified().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
            fs::write(&rustc, b"compiler-v2").unwrap();
            fs::File::options().write(true).open(&rustc).unwrap().set_modified(mt).unwrap();
            assert_ne!(probe_key(&f.ctx, rustc.to_str().unwrap(), &args("-vV"), std::iter::empty()).unwrap(), k1);
        }
    }

    #[test]
    fn depinfo_paths_templates_and_workspace_relocation() {
        let (files, env) = parse_depinfo("/t/out/a.rmeta: src/lib.rs src/a\\ b.rs /t/out/g.rs\n\nsrc/lib.rs:\nsrc/a\\ b.rs:\n/t/out/g.rs:\n# env-dep:K=v\n# env-dep:MISS\n# env-dep:ESC=a\\\\b\\nc\\rd\n");
        assert_eq!(files, ["src/lib.rs", "src/a b.rs", "/t/out/g.rs"]);
        assert!(matches!(files[0], Cow::Borrowed(_)) && matches!(files[1], Cow::Owned(_)));
        assert_eq!(env, [("K".to_owned(), Some("v".to_owned())), ("MISS".to_owned(), None), ("ESC".to_owned(), Some("a\\b\nc\rd".to_owned()))]);

        // `Paths` templates, `$OUT_DIR`, space-containing targets, whole-path boundary, and dual workspace spellings.
        let p = Paths { target_dir: "/a/target".into(), out_dir: "/a/target/release/deps".into(), build_out: Some(("/a/target/build/x/out".into(), "/forge-out-dir/x".into())), workspace: None, unmap_workspace: None };
        let q = Paths { target_dir: "/b/t".into(), out_dir: "/b/t/release/deps".into(), build_out: Some(("/b/t/build/x/out".into(), "/forge-out-dir/x".into())), workspace: None, unmap_workspace: None };
        let tmpl = p.to_template("/a/target/release/deps/libx.rmeta: /a/target/build/x/out/g.rs\n").unwrap();
        assert!(!tmpl.contains("/a/") && q.expand_template(&tmpl).unwrap() == "/b/t/release/deps/libx.rmeta: /b/t/build/x/out/g.rs\n");
        assert_eq!(p.norm_input("/forge-out-dir/x/g.rs"), "$OUT_DIR/g.rs");
        assert_eq!(q.resolve_input("$OUT_DIR/g.rs").unwrap().as_ref(), Path::new("/b/t/build/x/out/g.rs"));
        assert!(p.to_template("has $FORGE{OUT}").is_none());
        assert_eq!(p.unmap("--> /forge-out-dir/x/g.rs /forge-out-dir/xy/g.rs"), "--> /a/target/build/x/out/g.rs /forge-out-dir/xy/g.rs");

        // Space-containing target relocation & whole-path replacement boundaries.
        let sp = |r: &str| Paths { target_dir: r.into(), out_dir: format!("{r}/deps"), build_out: None, workspace: None, unmap_workspace: None };
        let rule = |r: &str| format!("{r}/deps/lib.rmeta: {}/g.rs\n\n{}/g.rs:\n", r.replace(' ', r"\ "), r.replace(' ', r"\ "));
        let saved = sp("/first worktree/target").depinfo_paths(&rule("/first worktree/target"), false).unwrap().into_owned();
        assert_eq!(sp("/another target").depinfo_paths(&saved, true).unwrap(), rule("/another target"));
        assert_eq!(replace_path("/tmp/proj/a.rs /tmp/proj~shared/a.rs /tmp/proj-2/a.rs", "/tmp/proj", "X", Text::Inputs), "X/a.rs /tmp/proj~shared/a.rs /tmp/proj-2/a.rs");
        assert_eq!(replace_path(r#"{"f":"/tmp/proj/a.rs","o":"/tmp/proj~s/a.rs"}"#, "/tmp/proj", "X", Text::Message), r#"{"f":"X/a.rs","o":"/tmp/proj~s/a.rs"}"#);

        // Dual real/spelled workspace root, warm unmap without affecting keys, and leak classification.
        let ws = Workspace { real: "/private/var/repo".into(), spelled: "/var/repo".into(), manifest_dir: "/var/repo/crates/a".into() };
        assert_eq!(ws.leak_scanner().classify(b"clean"), None);
        assert_eq!(ws.leak_scanner().classify(b"spelled /var/repo/a"), Some(WorkspaceLeak::Checkout));
        assert_eq!(ws.leak_scanner().classify(b"real /private/var/repo/a"), Some(WorkspaceLeak::Hard));
        let wp = Paths { target_dir: "/var/repo/target".into(), out_dir: "/var/repo/target/deps".into(), build_out: None, workspace: Some(ws), unmap_workspace: Some("/var/repo".into()) };
        let dep = "/var/repo/target/deps/x.d: /var/repo/a.rs /private/var/repo/b.rs\n\n/var/repo/a.rs:\n/private/var/repo/b.rs:\n";
        let s = wp.depinfo_paths(dep, false).unwrap();
        assert!(s.contains("$FORGE{WORKSPACE_REAL}"));
        let wp2 = Paths { target_dir: "/w/two/target".into(), out_dir: "/w/two/target/deps".into(), build_out: None, workspace: Some(Workspace { real: "/w/two".into(), spelled: "/w/two".into(), manifest_dir: "/w/two".into() }), unmap_workspace: None };
        assert_eq!(wp2.depinfo_paths(&s, true).unwrap(), "/w/two/target/deps/x.d: /w/two/a.rs /w/two/b.rs\n\n/w/two/a.rs:\n/w/two/b.rs:\n");
        assert!(wp2.depinfo_paths("x: $FORGE{BUILD_OUT}/a.rs\n", true).is_none());

        let warm = Paths { target_dir: "/t".into(), out_dir: "/t/deps".into(), build_out: None, workspace: None, unmap_workspace: Some("/w/one".into()) };
        assert_eq!(warm.unmap(" --> /forge-workspace/src/a.rs:1"), " --> /w/one/src/a.rs:1");
        assert_eq!(warm.norm_input("/w/one/src/a.rs"), "/w/one/src/a.rs");
        assert!(warm.resolve_input("$WORKSPACE/src/a.rs").is_none());

        // `Workspace::of` underscore/coverage/remap blockers and cross-checkout K1 equality.
        let mut f = Fixture::new("ws-blockers");
        let root = f.dir.canonicalize().unwrap().join("proj");
        fs::create_dir_all(root.join("crates/foo/src")).unwrap();
        f.ctx.workspace_root = Some(root.clone());
        let mf = root.join("crates").join("foo").to_string_lossy().into_owned();
        let base = format!("--crate-name foo crates/foo/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --out-dir {}", f.paths.out_dir);
        assert!(Workspace::of(&f.ctx, &parse_invocation(&base).unwrap(), &root, Some(&mf)).is_some());
        for flag in [
            "-C instrument-coverage", "-Cinstrument_coverage", "--codegen=instrument_coverage",
            "--remap-path-prefix=/a=/b", "--remap-path-scope=macro", "-Zremap-cwd-prefix=.", "-Z remap_cwd_prefix=.",
            "-C incremental=/x",
        ] {
            assert!(Workspace::of(&f.ctx, &parse_invocation(&format!("{base} {flag}")).unwrap(), &root, Some(&mf)).is_none(), "{flag}");
        }
        #[cfg(unix)]
        {
            let (ca, cb) = (Checkout::new("ck-a"), Checkout::new("ck-b-longer"));
            let ka = ca.key_in(&ca.cmd, &ca.root);
            assert_eq!(ka, cb.key_in(&cb.cmd, &cb.root));
            assert_ne!(ka, ca.key_in(&ca.cmd, &ca.root.join("crates")));
            let link = ca.f.dir.canonicalize().unwrap().join("link");
            std::os::unix::fs::symlink(&ca.root, &link).unwrap();
            let ws_l = Workspace::of(&ca.f.ctx, &parse_invocation(&ca.cmd).unwrap(), &ca.root, Some(link.join("crates/foo").to_str().unwrap())).unwrap();
            assert_eq!(ws_l.remap_args(&ca.root).count(), 2);
            assert_eq!(ws_l.remap_cwd_arg(&link), Some(("-Zremap-cwd-prefix=.".into(), true)));
            assert_eq!(ws_l.remap_cwd_arg(&ca.root.join("crates/foo")), Some(("-Zremap-cwd-prefix=/forge-workspace/crates/foo".into(), false)));
        }
    }

    #[test]
    #[cfg(windows)]
    fn windows_paths_json_verbatim_and_wide_leaks() {
        let p = Paths {
            target_dir: r"C:\work\repo\target".into(),
            out_dir: r"C:\work\repo\target\release\deps".into(),
            build_out: Some((r"C:\t d\build\x\out".into(), "/forge-out-dir/x".into())),
            workspace: Some(Workspace { real: r"C:\work\repo".into(), spelled: r"C:\work\repo".into(), manifest_dir: r"C:\work\repo".into() }),
            unmap_workspace: Some(r"C:\work\repo".into()),
        };
        assert_eq!(p.unmap(r"--> /forge-workspace\sub\mod.rs:1:2"), r"--> C:\work\repo\sub\mod.rs:1:2");
        assert_eq!(p.unmap(r#"{"f":"/forge-workspace\\sub\\mod.rs"}"#), r#"{"f":"C:\\work\\repo\\sub\\mod.rs"}"#);
        assert_eq!(p.unmap(r#"{"f":"/forge-out-dir/x\\gen.rs"}"#), r#"{"f":"C:\\t d\\build\\x\\out\\gen.rs"}"#);
        assert_eq!(p.unmap_depinfo("x: /forge-workspace\\a.rs /forge-out-dir/x\\g.rs\n"), "x: C:\\work\\repo\\a.rs C:\\t\\ d\\build\\x\\out\\g.rs\n");
        assert_eq!(replace_path(r"C:\proj\ 2\a.rs", r"C:\proj", "X", Text::Inputs), r"C:\proj\ 2\a.rs");

        // JSON diagnostics template roundtrip across checkouts.
        let ws_a = Workspace { real: r"C:\work\real_a".into(), spelled: r"C:\work\link_a".into(), manifest_dir: r"C:\work\link_a".into() };
        assert!(ws_a.leaks_into(br#"{"file_name":"C:\\work\\link_a\\sub\\mod.rs"}"#) && ws_a.leaks_into(br#"{"file_name":"C:\\work\\real_a\\sub\\mod.rs"}"#));
        let pa = Paths { target_dir: r"C:\work\link_a\target".into(), out_dir: r"C:\work\link_a\target\release\deps".into(), build_out: None, workspace: Some(ws_a), unmap_workspace: None };
        let pb = Paths { target_dir: r"C:\work\repo_b\target".into(), out_dir: r"C:\work\repo_b\target\release\deps".into(), build_out: None, workspace: Some(Workspace { real: r"C:\work\repo_b".into(), spelled: r"C:\work\repo_b".into(), manifest_dir: r"C:\work\repo_b".into() }), unmap_workspace: None };
        let t = pa.to_template(r#"{"file_name":"C:\\work\\link_a\\sub\\mod.rs","other":"C:\\work\\real_a\\sub\\other.rs"}"#).unwrap();
        assert!(!t.contains("link_a") && !t.contains("real_a"));
        assert_eq!(pb.expand_template(&t).unwrap(), r#"{"file_name":"C:\\work\\repo_b\\sub\\mod.rs","other":"C:\\work\\repo_b\\sub\\other.rs"}"#);

        // Verbatim `\\?\` stripping, lowercase drive letters, forward slashes, and UTF-16LE leaks.
        let f = Fixture::new("win-ws-relocate");
        let root = f.dir.join("repo");
        let pkg = root.join("crates").join("app");
        fs::create_dir_all(&pkg).unwrap();
        let canon = root.canonicalize().unwrap();
        let stripped = strip_verbatim(&canon);
        assert!(canon.to_str().unwrap().starts_with(r"\\?\") && !stripped.to_str().unwrap().starts_with(r"\\?\"));
        assert_eq!(strip_verbatim(Path::new(r"\\?\UNC\server\share\repo")), Path::new(r"\\?\UNC\server\share\repo"));
        let mut ctx = f.ctx.clone();
        ctx.workspace_root = Some(canon);
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let stripped_s = stripped.to_str().unwrap();
        let mut chars = stripped_s.chars();
        let lower_root = format!("{}{}", chars.next().unwrap().to_ascii_lowercase(), chars.as_str());
        let ws_l = Workspace::of_relocatable(&ctx, &inv, &stripped.join("crates").join("app"), Some(&format!(r"{lower_root}\crates\app"))).unwrap();
        assert_eq!((ws_l.real.as_str(), ws_l.spelled.as_str()), (stripped_s, lower_root.as_str()));
        assert_eq!(ws_l.leak_scanner().classify(lower_root.as_bytes()), Some(WorkspaceLeak::Checkout));
        assert_eq!(ws_l.leak_scanner().classify(stripped_s.as_bytes()), Some(WorkspaceLeak::Hard));
        assert!(ws_l.leaks_into(&win_utf16le(&lower_root)));

        let win_ws = Workspace { real: r"C:\work\with space".into(), spelled: r"C:\work\with space".into(), manifest_dir: r"C:\work\with space\crates\a".into() };
        assert_eq!(win_ws.relative("C:/work/with space/crates/a/src/lib.rs"), Some("/crates/a/src/lib.rs"));
        assert_eq!(win_ws.relative(r"C:/work\with space\crates\a\src\lib.rs"), None);
        assert!(win_ws.leaks_into(&win_utf16le("C:/work/with space/src/lib.rs")) && !win_ws.leaks_into(b"/forge-workspace/src/lib.rs"));
        let spa = Paths { target_dir: r"C:\work\with space\target".into(), out_dir: r"C:\work\with space\target\debug\deps".into(), build_out: None, workspace: Some(win_ws), unmap_workspace: None };
        let spb = Paths { target_dir: r"D:\other repo\target".into(), out_dir: r"D:\other repo\target\debug\deps".into(), build_out: None, workspace: Some(Workspace { real: r"D:\other repo".into(), spelled: r"D:\other repo".into(), manifest_dir: r"D:\other repo\crates\a".into() }), unmap_workspace: None };
        let dep_a = "C:\\work\\with space\\target\\debug\\deps\\a.d: C:/work/with\\ space/src/lib.rs\n";
        let st = spa.depinfo_paths(dep_a, false).unwrap();
        assert!(st.contains("$FORGE{WORKSPACE_SLASH}") && spb.depinfo_paths(&st, true).unwrap() == "D:\\other repo\\target\\debug\\deps\\a.d: D:/other\\ repo/src/lib.rs\n");
    }

    #[test]
    fn manifest_reader_and_impure_macro_graph_and_provenance() {
        let f = Fixture::new("purity-and-provenance");
        let deps = Path::new(&f.paths.out_dir);
        let dylib_ext = if cfg!(windows) { "dll" } else if cfg!(target_os = "macos") { "dylib" } else { "so" };

        // 1. `loads_manifest_reader` dependency-graph scoping + `#[cfg(unix)] dylib_reads_manifest` cache invalidation.
        let (reader_mac, plain_mac, unknown_dylib, reexport_dylib) = (
            deps.join(format!("libsqlx_macros-1.{dylib_ext}")),
            deps.join(format!("libserde_derive-1.{dylib_ext}")),
            deps.join(format!("libuntracked-1.{dylib_ext}")),
            deps.join(format!("libreexport-1.{dylib_ext}")),
        );
        let (clean_lib, reexport_lib) = (deps.join("libclean-1.rlib"), deps.join("libsqlx-1.rlib"));
        fs::write(&reader_mac, b"uses CARGO_MANIFEST_DIR").unwrap();
        fs::write(&plain_mac, b"plain proc macro").unwrap();
        fs::write(&unknown_dylib, b"untracked dylib").unwrap();
        fs::write(&reexport_dylib, b"reexport dylib").unwrap();
        fs::write(&clean_lib, b"clean bytes").unwrap();
        fs::write(&reexport_lib, b"sqlx bytes").unwrap();
        write_manifest_reader_with_stamp(&plain_mac, false, &hash::hex_of(b"plain proc macro"), None, None);
        write_manifest_reader_with_stamp(&reexport_dylib, true, &hash::hex_of(b"reexport dylib"), None, None);
        write_manifest_reader_with_stamp(&clean_lib, false, &hash::hex_of(b"clean bytes"), None, None);
        write_manifest_reader_with_stamp(&reexport_lib, true, &hash::hex_of(b"sqlx bytes"), None, None);
        let base = format!("--crate-name leaf --crate-type lib --emit=dep-info,link --out-dir {} src/lib.rs", f.paths.out_dir);
        let clean_cmd = format!("{base} --extern clean={} --extern serde_derive={} -L dependency={}", clean_lib.display(), plain_mac.display(), deps.display());
        assert!(!parse_invocation(&clean_cmd).unwrap().loads_manifest_reader());
        assert!(!parse_invocation(&format!("{base} --extern serde_derive -L dependency={}", deps.display())).unwrap().loads_manifest_reader());
        assert!(parse_invocation(&format!("{base} --extern sqlx_macros -L dependency={}", deps.display())).unwrap().loads_manifest_reader());
        assert!(parse_invocation(&format!("{base} --extern reexport={}", reexport_dylib.display())).unwrap().loads_manifest_reader());
        assert!(parse_invocation(&format!("{base} --extern untracked={} -L dependency={}", unknown_dylib.display(), deps.display())).unwrap().loads_manifest_reader());
        assert!(parse_invocation(&format!("{base} --extern sqlx={} -L dependency={}", reexport_lib.display(), deps.display())).unwrap().loads_manifest_reader());
        assert!(parse_invocation(&format!("{base} -L {}", deps.display())).unwrap().loads_manifest_reader());
        fs::write(&clean_lib, b"modified").unwrap();
        assert!(parse_invocation(&clean_cmd).unwrap().loads_manifest_reader());
        #[cfg(unix)]
        {
            let pm = deps.join("libcache_test-1.dylib");
            fs::write(&pm, b"plain").unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(!dylib_reads_manifest(&pm));
            let cache = manifest_reader_file(&pm);
            let rec = fs::read_to_string(&cache).unwrap();
            assert!(rec.starts_with("1\t0\t"));
            fs::write(&cache, rec.replacen("1\t0\t", "1\t1\t", 1)).unwrap();
            assert!(dylib_reads_manifest(&pm));
            let mt = fs::metadata(&pm).unwrap().modified().unwrap();
            fs::write(&pm, b"plain modified without ref!").unwrap();
            fs::File::options().write(true).open(&pm).unwrap().set_modified(mt).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(!dylib_reads_manifest(&pm));
            fs::write(&pm, b"CARGO_MANIFEST_DIR").unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(dylib_reads_manifest(&pm));
        }

        // 2. `loads_impure_macro` with minimal ELF64 proc-macro importing `socket@GLIBC_2.2.5`.
        let idir = f.dir.join("impure/deps");
        fs::create_dir_all(&idir).unwrap();
        let impure_elf = {
            let mut strtab = vec![0u8];
            let sym_name = strtab.len() as u32;
            strtab.extend_from_slice(b"socket@GLIBC_2.2.5\0__rustc_proc_macro_decls_2222__\0");
            let mut dynsym = vec![0u8; 24];
            dynsym.extend_from_slice(&sym_name.to_le_bytes());
            dynsym.extend_from_slice(&[0x12, 0, 0, 0]);
            dynsym.extend_from_slice(&[0u8; 16]);
            let (str_off, dyn_off) = (64usize, 64 + strtab.len());
            let sh_off = dyn_off + dynsym.len();
            let mut buf = vec![0u8; 64];
            buf[0..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
            buf[0x28..0x30].copy_from_slice(&(sh_off as u64).to_le_bytes());
            buf[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
            buf[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
            buf.extend_from_slice(&strtab);
            buf.extend_from_slice(&dynsym);
            for (sh_type, off, size, link, entsize) in [(0u32, 0usize, 0usize, 0u32, 0u64), (3, str_off, strtab.len(), 0, 0), (11, dyn_off, dynsym.len(), 1, 24)] {
                let mut sh = [0u8; 64];
                sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
                sh[0x18..0x20].copy_from_slice(&(off as u64).to_le_bytes());
                sh[0x20..0x28].copy_from_slice(&(size as u64).to_le_bytes());
                sh[0x28..0x2c].copy_from_slice(&link.to_le_bytes());
                sh[0x38..0x40].copy_from_slice(&entsize.to_le_bytes());
                buf.extend_from_slice(&sh);
            }
            buf
        };
        let (pure_m, impure_m, unside_m, clib, rlib, ulib, unrellib) = (
            idir.join(format!("libpure_mac.{dylib_ext}")), idir.join(format!("libimpure_mac.{dylib_ext}")),
            idir.join(format!("libunside.{dylib_ext}")), idir.join("libclean.rlib"), idir.join("libreexp.rlib"),
            idir.join("libunk.rlib"), idir.join("libunrel.rlib"),
        );
        fs::write(&pure_m, b"pure __rustc_proc_macro_decls_1111__").unwrap();
        fs::write(&impure_m, &impure_elf).unwrap();
        fs::write(&unside_m, b"pure __rustc_proc_macro_decls_3333__").unwrap();
        for (p, b) in [(&clib, b"c".as_slice()), (&rlib, b"r"), (&ulib, b"u"), (&unrellib, b"x")] { fs::write(p, b).unwrap(); }
        write_impure_macro_with_stamp(&pure_m, ImpureDep::Clean, &hash::hex_of(b"pure __rustc_proc_macro_decls_1111__"), None, None);
        write_impure_macro_with_stamp(&impure_m, ImpureDep::Clean, &hash::hex_of(&impure_elf), None, None);
        assert_eq!((cached_impure_macro(&pure_m), cached_impure_macro(&impure_m)), (Some(false), Some(true)));
        write_impure_macro_with_stamp(&clib, ImpureDep::Clean, &hash::hex_of(b"c"), None, None);
        write_impure_macro_with_stamp(&rlib, ImpureDep::VerifiedImpure, &hash::hex_of(b"r"), None, None);
        write_impure_macro_with_stamp(&unrellib, ImpureDep::FallbackImpure, &hash::hex_of(b"x"), None, None);
        assert_eq!(cached_impure_macro(&unrellib), None);
        assert!(!dylib_is_impure_cached(&idir.join(format!("libmissing.{dylib_ext}"))));
        let eval_impure = |exts: &[String]| {
            let mut cmd = vec!["--crate-name".into(), "app".into(), "--emit=dep-info,link".into(), "--out-dir".into(), idir.to_string_lossy().into(), "-L".into(), format!("dependency={}", idir.display())];
            for e in exts { cmd.push("--extern".into()); cmd.push(e.clone()); }
            cmd.push("src/lib.rs".into());
            Invocation::parse(cmd.iter().map(String::as_str)).unwrap().loads_impure_macro()
        };
        assert_eq!(eval_impure(&[format!("pure_mac={}", pure_m.display()), format!("clean={}", clib.display())]), ImpureDep::Clean);
        assert_eq!(eval_impure(&[format!("unside={}", unside_m.display())]), ImpureDep::Clean);
        assert_eq!(eval_impure(&[format!("impure_mac={}", impure_m.display())]), ImpureDep::VerifiedImpure);
        assert_eq!(eval_impure(&[format!("reexp={}", rlib.display())]), ImpureDep::VerifiedImpure);
        assert_eq!(eval_impure(&[format!("unk={}", ulib.display())]), ImpureDep::FallbackImpure);

        // 3. `Provenance` serialization, chaining, propagation, and retirement.
        let p = Provenance { provider: "writer_mac".into(), digest: "0123456789abcdef0123".into(), symbols: vec!["mkdir".into(), "std::fs::write".into()], chain: vec!["writer_mac".into()] };
        assert_eq!(Provenance::parse(&p.to_record()), Some(p.clone()));
        assert!(Provenance::parse("1\t\t-\t\t\n").is_none() && Provenance::parse("2\tw\t-\t\t\n").is_none());
        assert_eq!(Provenance::parse(&Provenance { provider: "a,b\tc".into(), ..p.clone() }.to_record()).unwrap().provider, "a_b_c");
        let via = p.clone().via("reexp");
        assert_eq!(via.describe(), "writer_mac (blake3 0123456789abcdef) via reexp -> writer_mac, matched mkdir, std::fs::write");
        write_artifact_record(&impure_why_file(&rlib), &p.to_record()).unwrap();
        let prov_args = vec!["--crate-name".into(), "q".into(), "--crate-type".into(), "lib".into(), "--emit=dep-info,link".into(), "--out-dir".into(), idir.display().to_string(), "--extern".into(), format!("reexp={}", rlib.display()), "src/lib.rs".into()];
        let prov_inv = Invocation::parse(prov_args.iter().map(String::as_str)).unwrap();
        assert_eq!(prov_inv.impure_provenance(), Some(&via));
        let qlib = idir.join("libq.rlib");
        fs::write(&qlib, b"q").unwrap();
        write_impure_macro_with_stamp(&qlib, ImpureDep::VerifiedImpure, &hash::hex_of(b"q"), None, None);
        note_impure_provenance(&qlib, &prov_inv, None);
        assert_eq!(read_impure_why(&qlib), Some(via));
        retire_artifact_records(&qlib);
        assert!(!impure_why_file(&qlib).exists());

        // 4. `SideEffectSnapshot`: only captures on direct proc-macro `--extern`, ignores Cargo dirs, detects non-Cargo writes, caps entries.
        let s_target = f.dir.join("se-target");
        let s_out = s_target.join("debug/deps");
        fs::create_dir_all(&s_out).unwrap();
        let pm = s_out.join(format!("libdemo_mac.{dylib_ext}"));
        fs::write(&pm, b"__rustc_proc_macro_decls_deadbeef__").unwrap();
        let no_pm_s = format!("--crate-name u --emit=dep-info,link --out-dir {} -L dependency={} src/lib.rs", s_out.display(), s_out.display());
        let no_pm = parse_invocation(&no_pm_s).unwrap();
        assert!(SideEffectSnapshot::capture(&no_pm, &s_target).is_none());
        let with_pm_s = format!("--crate-name app --emit=dep-info,link --out-dir {} --extern demo_mac={} src/lib.rs", s_out.display(), pm.display());
        let snap = SideEffectSnapshot::capture(&parse_invocation(&with_pm_s).unwrap(), &s_target).unwrap();
        fs::write(s_out.join("libapp.rlib"), b"ok").unwrap();
        fs::create_dir_all(s_target.join(".forge-ids")).unwrap();
        fs::write(s_target.join(".forge-ids/demo"), b"1\n").unwrap();
        assert!(!snap.detect_mutations());
        let gen_dir = s_target.join("gen-out");
        fs::create_dir_all(&gen_dir).unwrap();
        for i in 0..6 { fs::write(gen_dir.join(format!("f{i}.txt")), b"x").unwrap(); }
        assert!(snap.detect_mutations());
        let capped = scan_non_cargo_target_files(&s_target, &s_out, 3);
        assert!(capped.truncated && capped.files.len() == 3);
        let uncapped = scan_non_cargo_target_files(&s_target, &s_out, 32);
        assert!(!uncapped.truncated && uncapped.files.len() == 6);
    }

    #[test]
    fn unit_report_and_dylib_guard() {
        let (t, other) = ("ab".repeat(16), "cd".repeat(16));
        assert_eq!(parse_unit_report(&format!("armed {t}\nclean {t}\n"), &t).guard, GuardVerdict::Clean);
        let both = parse_unit_report(&format!("armed {t}\nreuse library local a.cgu.0\nreuse library store b.cgu.0\nclean {t}\n"), &t);
        assert_eq!(both.guard, GuardVerdict::Clean);
        assert_eq!(both.reused, [("local".to_owned(), "a.cgu.0".to_owned()), ("store".to_owned(), "b.cgu.0".to_owned())]);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let sess = format!("incremental {t} 1 2 demo-123 s-abc-123");
            assert!(parse_unit_report(&format!("armed {t}\n{sess}\nclean {t}\n"), &t).incremental.is_some());
            for bad in [format!("{sess}\n"), format!("armed {other}\n{sess}\n"), format!("armed {t}\n{sess}\n{sess}\n"), format!("armed {t}\nincremental {other} 1 2 d s\n")] {
                assert!(parse_unit_report(&bad, &t).incremental.is_none());
            }
        }
        for veto in [format!("armed {t}\ndylib\t/d/m.so\nclean {t}\n"), format!("armed {t}\nclean {t}\ndylib\t/d/m.so\n")] {
            assert_eq!(parse_unit_report(&veto, &t).guard, GuardVerdict::DylibLoaded("/d/m.so".into()));
        }
        for bad in [String::new(), format!("armed {t}\n"), format!("clean {t}\n"), format!("armed {t}\nclean {t}\nclean {t}\n"), format!("armed {t}\nclean {other}\n"), format!("armed {t}\nclean {t}\nextra\n")] {
            assert_eq!(parse_unit_report(&bad, &t).guard, GuardVerdict::Unproven, "{bad:?}");
        }

        let dir = store::test_dir("unit-report");
        let store = Store::new(&dir.join("store"));
        let report = UnitReport::new(&store).unwrap();
        assert!(!report.path.exists() && report.read() == ReportOutcome::default());
        fs::write(&report.path, format!("armed {}\nclean {}\n", report.token, report.token)).unwrap();
        assert_eq!(report.read().guard, GuardVerdict::Clean);
        report.reset();
        assert_eq!(report.read().guard, GuardVerdict::Unproven);
        let rpath = report.path.clone();
        fs::write(&rpath, "x").unwrap();
        drop(report);
        assert!(!rpath.exists());
        fs::remove_dir_all(dir).unwrap();

        fn parse<'a>(extra: &[&'a str]) -> Invocation<'a> {
            let out = if cfg!(windows) { "C:/t/deps" } else { "/t/deps" };
            let mut c = vec!["--crate-name", "q", "--edition=2021", "--emit=dep-info,metadata,link", "--out-dir", out];
            c.extend_from_slice(extra);
            c.push("src/lib.rs");
            Invocation::parse(c).unwrap()
        }
        assert!(dylib_guard_applies(&parse(&["--crate-type", "lib"]), true, false));
        assert!(!dylib_guard_applies(&parse(&["--crate-type", "lib"]), false, false));
        assert!(!dylib_guard_applies(&parse(&["--crate-type", "lib"]), true, true));
        for bad in [&["--crate-type", "bin"][..], &["--test"], &["--crate-type", "proc-macro"], &["--crate-type", "lib", "--target", "wasm32-unknown-unknown"]] {
            assert!(!dylib_guard_applies(&parse(bad), true, false), "{bad:?}");
        }
    }

    #[test]
    fn extern_ids_hardlink_eligibility_and_pre_unlink() {
        let f = Fixture::new("extern-ids-hardlink");
        let out = Path::new(&f.paths.out_dir);

        // Full-length names & mtime-preserving rewrite invalidation & legacy v1 record rejection.
        let long_dep = out.join(format!("{}.rlib", "x".repeat(250)));
        fs::write(&long_dep, b"metadata").unwrap();
        let lsha = file_sha(&long_dep).unwrap();
        write_id(&long_dep, "prod", &lsha, true);
        assert_eq!(extern_id(&long_dep), (unit_id("prod", &lsha), true));
        let dep = out.join("libdep-1.rmeta");
        fs::write(&dep, b"old").unwrap();
        let osha = file_sha(&dep).unwrap();
        write_id(&dep, "prod", &osha, true);
        let md = dep.metadata().unwrap();
        fs::write(&dep, b"new").unwrap();
        fs::OpenOptions::new().write(true).open(&dep).unwrap().set_modified(md.modified().unwrap()).unwrap();
        let raw = (format!("raw:{}", file_sha(&dep).unwrap()), false);
        assert_eq!(extern_id(&dep), raw);
        fs::write(id_file(&dep), format!("1\t{}\tlegacy\t1\n", stamp(&md))).unwrap();
        assert_eq!(extern_id(&dep), raw);

        // Link steps require complete dependency IDs.
        let bin_cmd = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let bin_inv = parse_invocation(&bin_cmd).unwrap();
        let complete = |f: &Fixture| level1_key(&f.ctx, &bin_inv, "/p", &f.paths, &f.env, &[], true).1;
        assert!(!complete(&f));
        write_id(&dep, "id", &file_sha(&dep).unwrap(), false);
        assert!(!complete(&f));
        write_id(&dep, "id", &file_sha(&dep).unwrap(), true);
        assert!(complete(&f));

        // Settled v3 stamp hit avoids BLAKE3 re-hash, mtime-preserving rewrite invalidates, and v4 warm-incr hashes on demand + retire/write helpers.
        #[cfg(any(unix, windows))]
        {
            let rlib = out.join("libfoo-abc.rlib");
            fs::write(&rlib, b"first-content").unwrap();
            let (bytes, st) = read_with_stamp(&rlib).unwrap();
            let st = st.unwrap();
            let sha = hash::hex_of(&bytes);
            let k1 = "1".repeat(64);
            write_id_with_stamp(&rlib, &k1, &sha, true, Some(&st));
            write_manifest_reader_stamp_only(&rlib, true, Some(&st));
            write_impure_macro_stamp_only(&rlib, ImpureDep::VerifiedImpure, Some(&st));
            std::thread::sleep(std::time::Duration::from_millis(50));
            let _ = take_extern_hash_count();
            assert_eq!(extern_id(&rlib), (unit_id(&k1, &sha), true));
            assert_eq!((take_extern_hash_count(), cached_manifest_reader(&rlib), cached_impure_macro(&rlib)), (0, Some(true), Some(true)));

            let old_mt = fs::metadata(&rlib).unwrap().modified().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(25));
            let mut rf = fs::File::options().write(true).truncate(true).open(&rlib).unwrap();
            rf.write_all(b"other-content").unwrap();
            rf.set_modified(old_mt).unwrap();
            drop(rf);
            let _ = take_extern_hash_count();
            assert_eq!(extern_id(&rlib), (format!("raw:{}", hash::hex_of(b"other-content")), false));
            assert_eq!((take_extern_hash_count(), cached_manifest_reader(&rlib), cached_impure_macro(&rlib)), (1, None, None));

            let cmd = f.cmdline();
            let inv = parse_invocation(&cmd).unwrap();
            retire_warm_incr_records(&inv);
            assert!(!id_file(&rlib).exists() && !manifest_reader_file(&rlib).exists() && !impure_macro_file(&rlib).exists());
            let st2 = extern_stamp_path(&rlib).unwrap();
            write_warm_incr_records(&inv, &rlib, Some(&st2));
            let raw_rec = fs::read_to_string(id_file(&rlib)).unwrap();
            assert_eq!(raw_rec, format!("v4\t-\t-\t0\t{st2}\n"));
            assert!(is_artifact_record("/.forge-ids/libfoo-abc.rlib", raw_rec.as_bytes()));
            let _ = take_extern_hash_count();
            assert_eq!(extern_id(&rlib), (format!("raw:{}", hash::hex_of(b"other-content")), false));
            assert_eq!(take_extern_hash_count(), 1);
        }

        // Exec hardlink eligibility & `links_final_artifact`.
        let t = if cfg!(windows) { "C:/t" } else { "/t" };
        let elig = |flags: &str, rel: &str, exec: bool, bin_name: bool| {
            parse_invocation(&format!("{flags} --emit=dep-info,link --out-dir {t}/debug/deps src/lib.rs"))
                .unwrap()
                .is_exec_hardlink_eligible_output_with_bin_name(&Output { rel: rel.into(), sha: "0".repeat(64), size: 64, exec }, bin_name)
        };
        assert!(elig("--crate-name build_script_build --crate-type bin", "build_script_build", true, false));
        assert!(!elig("--crate-name build_script_build --crate-type bin", "build_script_build", false, false));
        assert!(!elig("--crate-name build_script_build --crate-type bin", "build_script_build", true, true));
        assert!(elig("--crate-name pm --crate-type proc-macro -C extra-filename=-1", "libpm-1.so", true, false));
        assert!(!elig("--crate-name pm --crate-type proc-macro -C extra-filename=-1", "libpm-1.rlib", true, false));
        assert!(!elig("--crate-name rg --crate-type bin", "rg", true, false));
        assert!(!elig("--crate-name native --crate-type cdylib", "libnative.so", true, false));
        let fl = |unit: &str, emit: &str| parse_invocation(&format!("{unit} --emit={emit} --out-dir {t}/debug/deps src/lib.rs")).unwrap().links_final_artifact();
        for yes in ["--crate-name app --crate-type bin", "--crate-name lib --test", "--crate-name p --crate-type cdylib", "--crate-name s --crate-type staticlib"] {
            assert!(fl(yes, "dep-info,link") && !fl(yes, "dep-info,metadata"), "{yes}");
        }
        for no in ["--crate-name lib --crate-type lib", "--crate-name pm --crate-type proc-macro", "--crate-name d --crate-type dylib", "--crate-name build_script_build --crate-type bin"] {
            assert!(!fl(no, "dep-info,metadata,link"), "{no}");
        }

        // Unix pre-unlink unlinks readonly/hardlinked outputs without touching blobs or other crates, and `-o` bypass never unlinks user files.
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let blob = f.dir.join("blob.rlib");
            fs::write(&blob, b"orig").unwrap();
            fs::set_permissions(&blob, fs::Permissions::from_mode(0o444)).unwrap();
            let (own, other) = (out.join("libfoo-abc.rlib"), out.join("libother-xyz.rlib"));
            let _ = fs::remove_file(&own);
            fs::hard_link(&blob, &own).unwrap();
            fs::hard_link(&blob, &other).unwrap();
            unlink_readonly_or_shared_outputs(out, "foo-abc");
            assert!(!own.exists() && other.exists() && fs::symlink_metadata(&blob).unwrap().nlink() == 2);

            let user_out = f.dir.join("user_readonly");
            fs::write(&user_out, b"precious").unwrap();
            fs::set_permissions(&user_out, fs::Permissions::from_mode(0o444)).unwrap();
            assert_eq!(run(&["true".into(), "--crate-name".into(), "demo".into(), "-o".into(), user_out.to_string_lossy().into(), "src/lib.rs".into()]), 0);
            assert!(user_out.exists() && fs::read(&user_out).unwrap() == b"precious");
        }
    }

    #[test]
    fn linux_gnu_and_musl_linker_selection_and_forge_linker_env() {
        // `ForgeLinker` roundtrip and malformed rejection.
        assert_eq!(ForgeLinker::Default.encode_env(), None);
        for case in [
            ForgeLinker::Lld,
            ForgeLinker::System { disable_rustc_lld: false },
            ForgeLinker::System { disable_rustc_lld: true },
            ForgeLinker::External { kind: ExternalLinkerKind::Wild, shim_dir: PathBuf::from("/tmp/wild"), version: "Wild 0.4".into(), disable_rustc_lld: true },
            ForgeLinker::External { kind: ExternalLinkerKind::Mold, shim_dir: PathBuf::from("/tmp/mold"), version: "mold 2.34".into(), disable_rustc_lld: false },
        ] {
            assert_eq!(ForgeLinker::parse_env(&case.encode_env().unwrap()), Some(case));
        }
        for bad in ["", "gold", "lld\textra", "wild\t/only-dir", "wild\t\tver", "wild\t/d\tv\tbad"] {
            assert_eq!(ForgeLinker::parse_env(bad), None, "{bad}");
        }

        // Native Linux GNU bundled `rust-lld`, `wild`, `mold`, degraded fallback, opt-outs, and store keys.
        let f = Fixture::new("linux-linkers");
        let (sysroot, shim) = (f.dir.join("sysroot"), f.dir.join("linkers/wild-shim"));
        fs::create_dir_all(&shim).unwrap();
        fs::write(shim.join("ld"), b"wild").unwrap();
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let (inv_lib, inv_bin) = (parse_invocation(&lib).unwrap(), parse_invocation(&bin).unwrap());

        for host in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
            let gcc_ld = sysroot.join("lib/rustlib").join(host).join("bin/gcc-ld");
            let base_ctx = Ctx { host: host.into(), sysroot: Some(sysroot.clone()), no_lld: NoLld::Off, ..f.ctx.clone() };
            assert_eq!(select_linux_gnu_linker(&base_ctx, &inv_bin, None), None);
            let dis = Ctx { no_lld: NoLld::DisableRustc, ..base_ctx.clone() };
            assert_eq!(select_linux_gnu_linker(&dis, &inv_bin, None).map(|s| s.tag), (host == "x86_64-unknown-linux-gnu").then(|| "forge:linux-no-lld".into()));

            fs::create_dir_all(&gcc_ld).unwrap();
            fs::write(gcc_ld.join("ld.lld"), b"lld").unwrap();
            let sel = select_linux_gnu_linker(&base_ctx, &inv_bin, None).unwrap();
            assert_eq!((sel.tag.as_str(), sel.flags.as_slice()), ("forge:linux-rust-lld", &[format!("-Clink-arg=-B{}", gcc_ld.display()), "-Clink-arg=-fuse-ld=lld".into()][..]));
            assert!(select_linux_gnu_linker(&base_ctx, &inv_lib, None).is_none());
            assert!(select_linux_gnu_linker(&Ctx { no_lld: NoLld::SkipForge, ..base_ctx.clone() }, &inv_bin, None).is_none());
            assert_eq!(select_linux_gnu_linker(&Ctx { sysroot: None, ..base_ctx.clone() }, &inv_bin, sysroot.join("bin/rustc").to_str()).unwrap().tag, "forge:linux-rust-lld");
            for opt_out in [
                "-Clinker=clang", "-Clinker-flavor=gcc", "-Clinker-features=-lld", "-Clink-arg=-fuse-ld=mold",
                "-Clink-arg=--ld-path=/opt/ld", "-Clink-arg=-B/usr/libexec/mold", "-Zgcc-ld=disabled",
                "-Clink-self-contained=-linker", "-Clink-self-contained=no",
            ] {
                assert!(select_linux_gnu_linker(&base_ctx, &parse_invocation(&format!("{bin} {opt_out}")).unwrap(), None).is_none(), "{host} {opt_out}");
            }
            let space_b = args(&bin).into_iter().chain(["-Clink-args=-B /usr/libexec/mold".into()]).collect::<Vec<_>>();
            assert!(select_linux_gnu_linker(&base_ctx, &Invocation::parse(space_b.iter().map(String::as_str)).unwrap(), None).is_none());
            assert!(select_linux_gnu_linker(&base_ctx, &parse_invocation(&format!("{bin} -Clink-arg=-Wl,-Bsymbolic")).unwrap(), None).is_some());

            let wild_ctx = Ctx {
                linker: ForgeLinker::External { kind: ExternalLinkerKind::Wild, shim_dir: shim.clone(), version: "Wild 0.4".into(), disable_rustc_lld: host == "x86_64-unknown-linux-gnu" },
                ..base_ctx.clone()
            };
            let wsel = select_linux_gnu_linker(&wild_ctx, &inv_bin, None).unwrap();
            assert_eq!(wsel.tag, "forge:linux-linker=wild:Wild 0.4");
            let fb = wsel.fallback.unwrap();
            assert_eq!((fb.primary_name, fb.fallback_name, fb.fallback_tag), ("wild", "rust-lld", Some("forge:linux-rust-lld")));
            let mold_ctx = Ctx { linker: ForgeLinker::External { kind: ExternalLinkerKind::Mold, shim_dir: shim.clone(), version: "mold 2.34".into(), disable_rustc_lld: false }, ..base_ctx.clone() };
            let lkey = |ctx: &Ctx, inv: &Invocation| {
                let extra: Vec<_> = select_host_linker(ctx, inv, None).map(|s| s.tag).into_iter().collect();
                level1_key(ctx, inv, "/p", &f.paths, &f.env, &extra, true).0
            };
            assert_ne!(lkey(&wild_ctx, &inv_bin), lkey(&mold_ctx, &inv_bin));
            assert_ne!(lkey(&wild_ctx, &inv_bin), lkey(&base_ctx, &inv_bin));
            assert_eq!(lkey(&wild_ctx, &inv_lib), lkey(&base_ctx, &inv_lib));
        }
        // Missing shim binary degrades cleanly to bundled `rust-lld`.
        fs::remove_file(shim.join("ld")).unwrap();
        let degraded = Ctx { host: "x86_64-unknown-linux-gnu".into(), sysroot: Some(sysroot), linker: ForgeLinker::External { kind: ExternalLinkerKind::Wild, shim_dir: shim, version: "Wild 0.4".into(), disable_rustc_lld: true }, ..f.ctx.clone() };
        let dsel = select_linux_gnu_linker(&degraded, &inv_bin, None).unwrap();
        assert!(dsel.tag == "forge:linux-rust-lld" && dsel.fallback.is_none());

        // Linux musl cross-linking defaults + `disables_self_contained_musl` + rustdoc flags & argfiles.
        let cross = Ctx { cross: true, unwind: true, ..f.ctx.clone() };
        for target in ["x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"] {
            assert!(supported_target(target));
            let t_bin = format!("{bin} --target {target}");
            let pick = |ctx: &Ctx, cmd: &str| {
                let mut ex = Vec::new();
                let u = default_cross_linker(ctx, &parse_invocation(cmd).unwrap(), &mut ex);
                (u, ex)
            };
            let want = vec!["-Clinker=rust-lld".to_owned(), "-Clinker-flavor=ld.lld".to_owned()];
            assert_eq!(pick(&cross, &t_bin), (true, want.clone()));
            assert_eq!(pick(&cross, &format!("{lib} --target {target}")), (false, vec![]));
            assert_eq!(pick(&Ctx { host: target.into(), ..cross.clone() }, &t_bin), (false, vec![]));
            for off in ["-Clinker=musl-gcc", "-Clinker-flavor=gnu-cc", "-Ctarget-feature=-crt-static", "-Clink-self-contained=no", "-Clink-self-contained=-libc", "-Clink-self-contained=-crto", "-Clink-self-contained=-linker", "-Clinker-features=-lld"] {
                assert_eq!(pick(&cross, &format!("{t_bin} {off}")), (false, vec![]), "{off}");
            }
            for on in ["-Ctarget-feature=-crt-static,+crt-static", "-Clink-self-contained=no -Clink-self-contained=yes", "-Clink-self-contained=-crto -Clink-self-contained=+crto", "-Clinker-features=+lld"] {
                assert_eq!(pick(&cross, &format!("{t_bin} {on}")), (true, want.clone()), "{on}");
            }
            assert_eq!(rustdoc_linker_flags("aarch64-apple-darwin", ["--test", "--target", target, "src/lib.rs"].into_iter()), MUSL_LINKER_FLAGS);
            assert!(rustdoc_linker_flags(target, ["--test", "--target", target].into_iter()).is_empty());
            assert!(rustdoc_linker_flags("aarch64-apple-darwin", ["--test", "--target", target, "-Clinker=musl-gcc"].into_iter()).is_empty());
        }
        assert_eq!(rustdoc_linker_flags("aarch64-apple-darwin", ["--test", "--target=x86_64-pc-windows-msvc"].into_iter()), ["-Clinker=rust-lld"]);
        assert!(rustdoc_linker_flags("aarch64-apple-darwin", ["--test", "--target=x86_64-pc-windows-msvc", "-Clinker=lld-link"].into_iter()).is_empty());

        let rdir = crate::private_tmp::PrivateDir::new("rustdoc-argfile-test").unwrap();
        fs::write(rdir.path().join("cargo"), "--test\r\nsrc/lib.rs\n--target\nx86_64-pc-windows-msvc\n\n@nested\n").unwrap();
        let at = OsString::from(format!("@{}", rdir.path().join("cargo").display()));
        let exp = expand_rustdoc_argfiles(&[at]).unwrap();
        assert_eq!(exp, ["--test", "src/lib.rs", "--target", "x86_64-pc-windows-msvc", "", "@nested"].map(OsString::from));
        let (written, arg) = write_rustdoc_argfile(&exp).unwrap();
        assert_eq!(expand_rustdoc_argfiles(std::slice::from_ref(&arg)), Some(exp));
        drop(written);
        assert_eq!(write_rustdoc_argfile(&[OsString::from("a\nb")]).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn windows_msvc_linker_selection_host_tools_and_objname() {
        let f = Fixture::new("windows-msvc-linkers");
        let sysroot = f.dir.join("sysroot");
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let pm = lib.replace("--crate-type lib", "--crate-type proc-macro");
        let script = bin.replace("--crate-name foo", "--crate-name build_script_build");

        // `msvc_linker`, `msvc_host_tool_link_args`, `parse_keep_host_linker`, `msvc_object_dir_remap`.
        let ml = |opts: &str| msvc_linker(parse_invocation(&format!("{lib} {opts}")).unwrap().hashed.iter().copied());
        for k in ["", "-Clinker=rust-lld.exe", r"-Clinker=C:\VS\bin\LINK.EXE", "-Clinker=lld-link", "-Clinker=radlink.exe -Clinker=link.exe"] {
            assert_eq!(ml(k), MsvcLinker::Known, "{k}");
        }
        assert_eq!(ml("-Clinker=radlink.exe"), MsvcLinker::Custom);
        assert_eq!(ml("-Clinker-flavor=gnu-lld"), MsvcLinker::Foreign);
        assert_eq!(msvc_host_tool_link_args(&parse_invocation(&format!("{pm} -Clinker=link.exe -C strip=debuginfo")).unwrap()), ["-Clink-arg=/DEBUG:NONE", "-Clink-arg=/Brepro"]);
        assert_eq!(msvc_host_tool_link_args(&parse_invocation(&format!("{pm} -Clinker=link.exe -C debuginfo=1")).unwrap()), ["-Clink-arg=/PDBALTPATH:%_PDB%", "-Clink-arg=/Brepro"]);
        assert_eq!(msvc_host_tool_link_args(&parse_invocation(&format!("{pm} -Clinker=link.exe -Clink-arg=/PDBALTPATH:a.pdb")).unwrap()), ["-Clink-arg=/Brepro"]);
        for (raw, want) in [("keep", Some(true)), (" KEEP ", Some(true)), ("auto", Some(false)), ("", Some(false)), ("1", None)] {
            assert_eq!(parse_keep_host_linker(raw), want, "{raw}");
        }
        let msvc_lib = format!("{lib} --target {WINDOWS_MSVC}");
        assert_eq!(msvc_object_dir_remap(&parse_invocation(&msvc_lib).unwrap(), true), Some(format!("--remap-path-prefix={}/release/deps=/forge-objects", f.paths.target_dir)));
        assert_eq!(msvc_object_dir_remap(&parse_invocation(&msvc_lib).unwrap(), false), None);
        assert_eq!(msvc_object_dir_remap(&parse_invocation(&format!("{lib} --target {WINDOWS_GNU}")).unwrap(), true), None);

        // Opt-in `FORGE_LINKER=lld` + custom host tool replacement on `WINDOWS_MSVC`.
        let bin_dir = sysroot.join("lib/rustlib").join(WINDOWS_MSVC).join("bin");
        let base_ctx = Ctx { host: WINDOWS_MSVC.into(), sysroot: Some(sysroot.clone()), ..f.ctx.clone() };
        let lld_ctx = Ctx { linker: ForgeLinker::Lld, ..base_ctx.clone() };
        let (inv_bin, inv_lib, inv_pm) = (parse_invocation(&bin).unwrap(), parse_invocation(&lib).unwrap(), parse_invocation(&pm).unwrap());
        assert!(select_windows_msvc_linker(&lld_ctx, &inv_bin, None).is_none());
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(bin_dir.join("rust-lld.exe"), b"lld").unwrap();
        assert!(select_windows_msvc_linker(&base_ctx, &inv_bin, None).is_none());
        let sel = select_windows_msvc_linker(&lld_ctx, &inv_bin, None).unwrap();
        assert_eq!((sel.tag.as_str(), sel.flags.as_slice()), ("forge:windows-lld-link", &["-Clinker=rust-lld".to_string()][..]));
        assert_eq!(sel.fallback.unwrap().fallback_name, "link.exe");
        assert!(select_windows_msvc_linker(&lld_ctx, &inv_pm, None).is_some() && select_windows_msvc_linker(&lld_ctx, &inv_lib, None).is_none());
        assert!(select_windows_msvc_linker(&lld_ctx, &parse_invocation(&format!("{bin} -Clinker=link.exe")).unwrap(), None).is_none());

        let custom_pm = format!("{pm} -Clinker=radlink.exe -C strip=debuginfo");
        let hsel = select_msvc_host_tool_linker(&base_ctx, &parse_invocation(&custom_pm).unwrap(), None, false).unwrap();
        assert_eq!((hsel.tag.as_str(), hsel.flags.join(" ").as_str()), ("forge:windows-host-linker=rust-lld", "-Clinker=rust-lld -Clink-arg=/DEBUG:NONE -Clink-arg=/Brepro"));
        assert!(hsel.fallback.unwrap().fallback_flags.is_empty());
        assert!(select_msvc_host_tool_linker(&Ctx { keep_host_linker: true, ..base_ctx.clone() }, &parse_invocation(&custom_pm).unwrap(), None, false).is_none());
        assert!(select_msvc_host_tool_linker(&base_ctx, &parse_invocation(&format!("{script} -Clinker=radlink.exe")).unwrap(), None, true).is_none());
        assert!(select_msvc_host_tool_linker(&base_ctx, &parse_invocation(&format!("{bin} -Clinker=radlink.exe")).unwrap(), None, false).is_none());

        #[cfg(not(windows))]
        {
            let step = |cmd: &str| {
                let a = args(cmd);
                let mut ex = Vec::new();
                assert_eq!(link_step(&f.ctx, &Invocation::parse(a.iter().map(String::as_str)).unwrap(), &a, &mut ex), None);
                ex
            };
            let cross_msvc_bin = format!("{bin} --target={WINDOWS_MSVC}");
            assert_eq!(step(&cross_msvc_bin), ["-Clinker=rust-lld"]);
            assert!(step(&format!("{cross_msvc_bin} -Clinker=lld-link")).is_empty());
            assert!(step(&format!("{cross_msvc_bin} -Clinker-flavor=msvc")).is_empty());
        }
        #[cfg(windows)]
        if HOST_TARGET.ends_with("-windows-msvc") {
            let step = |cmd: &str| {
                let a = args(cmd);
                let mut ex = Vec::new();
                assert_eq!(link_step(&f.ctx, &Invocation::parse(a.iter().map(String::as_str)).unwrap(), &a, &mut ex), None);
                ex.join(" ")
            };
            assert_eq!(step(&format!("{pm} -C strip=debuginfo")), "-Clink-arg=/DEBUG:NONE -Clink-arg=/Brepro");
            assert_eq!(step(&format!("{script} -C debuginfo=2")), "-Clink-arg=/PDBALTPATH:%_PDB% -Clink-arg=/Brepro");
            assert_eq!(step(&format!("{script} -Clinker=C:/tools/my-linker.exe")), "");
        }
    }

    #[test]
    #[cfg(windows)]
    fn msvc_proc_macro_links_do_not_depend_on_the_target_directory() {
        if !HOST_TARGET.ends_with("-windows-msvc") {
            return;
        }
        let dir = store::test_dir("msvc-real-host-link");
        let src = dir.join("lib.rs");
        fs::write(&src, "extern crate proc_macro;\nuse proc_macro::TokenStream;\n#[proc_macro]\npub fn same(input: TokenStream) -> TokenStream { input.to_string().parse().unwrap() }\n").unwrap();
        let rustc = test_rustc();
        let sysroot = Command::new(&rustc).args(["--print", "sysroot"]).output().unwrap().stdout;
        let f = Fixture::new("msvc-real-ctx");
        let ctx = Ctx { host: HOST_TARGET.into(), sysroot: Some(PathBuf::from(String::from_utf8(sysroot).unwrap().trim())), ..f.ctx.clone() };
        let link = |target: &str, opts: &[&str]| {
            let out = dir.join(target);
            fs::create_dir_all(&out).unwrap();
            let a: Vec<String> = ["--crate-name", "same", src.to_str().unwrap(), "--crate-type", "proc-macro", "--emit=dep-info,link", "--out-dir", out.to_str().unwrap(), "-C", "extra-filename=-abc"]
                .into_iter().chain(opts.iter().copied()).map(str::to_owned).collect();
            let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
            let mut extra: Vec<String> = select_host_linker(&ctx, &inv, None).map(|s| s.flags).unwrap_or_default();
            assert_eq!(link_step(&ctx, &inv, &a, &mut extra), None);
            extra.push(msvc_object_dir_remap(&inv, true).unwrap());
            let run = Command::new(&rustc).args(&a).args(&extra).output().unwrap();
            assert!(run.status.success(), "{extra:?}: {}", String::from_utf8_lossy(&run.stderr));
            let lld = a.iter().chain(&extra).any(|x| x == "-Clinker=rust-lld");
            let needle = out.to_str().unwrap();
            for entry in fs::read_dir(&out).unwrap().flatten() {
                let p = entry.path();
                if !p.extension().is_some_and(|ext| ext == "d" || ext == "pdb" || (ext == "exp" && !lld)) {
                    let data = fs::read(&p).unwrap();
                    assert!(!contains(&data, needle.as_bytes()) && !contains(&data, &win_utf16le(needle)), "{}", p.display());
                }
            }
            (fs::read(out.join("same-abc.dll")).unwrap(), extra.join(" "))
        };
        for linker in ["-Clinker=forge-no-such-linker.exe", "-Clinker=rust-lld", "-Cmetadata=default-linker"] {
            let (a, flags) = link("a", &[linker, "-Cstrip=debuginfo"]);
            let (b, _) = link("b", &[linker, "-Cstrip=debuginfo"]);
            assert!(a == b && !crate::macro_scan::dylib_is_impure(&a) && flags.contains("-Clinker=rust-lld") == linker.contains("no-such"));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn linker_fallback_cache_apply_and_notes() {
        let f = Fixture::new("linker-fb-cache");
        let dir = f.dir.join("cache");
        let marker = dir.join(format!("{LINKER_FALLBACK_PREFIX}0123456789abcdef01234567"));
        assert!(!has_fresh_linker_fallback_marker(&marker));
        write_linker_fallback_marker(&marker, "forge: wild link failed\n");
        assert!(has_fresh_linker_fallback_marker(&marker));
        let expired = dir.join(format!("{LINKER_FALLBACK_PREFIX}fedcba9876543210fedcba98"));
        fs::write(&expired, b"old\n").unwrap();
        fs::File::options().write(true).open(&expired).unwrap().set_modified(SystemTime::now() - LINKER_FALLBACK_TTL - std::time::Duration::from_secs(60)).unwrap();
        assert!(!has_fresh_linker_fallback_marker(&expired) && !expired.exists());

        let keep = dir.join("probe-keepme");
        fs::write(&keep, b"k").unwrap();
        for i in 0..(MAX_LINKER_FALLBACK_ENTRIES + 8) {
            fs::write(dir.join(format!("{LINKER_FALLBACK_PREFIX}{i:024x}")), b"x").unwrap();
        }
        prune_linker_fallback_cache(&dir);
        assert_eq!(fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(LINKER_FALLBACK_PREFIX))).count(), MAX_LINKER_FALLBACK_ENTRIES);
        assert!(keep.exists());

        // `is_linker_failure`, `replace_linker_flags`, notes, marker key stability, and cached swap.
        assert!(is_linker_failure(b"error: linking with `cc` failed: exit status: 1\n") && is_linker_failure(b"error: linker `wild` not found\n") && !is_linker_failure(b"error[E0308]: mismatched types\n"));
        let spec = LinkerFallbackSpec {
            primary_name: "wild", fallback_name: "rust-lld",
            primary_flags: vec!["-Clinker-features=-lld".into(), "-Clink-arg=-B/shim-wild".into()],
            fallback_flags: vec!["-Clink-arg=-B/sysroot/gcc-ld".into(), "-Clink-arg=-fuse-ld=lld".into()],
            primary_tag: "forge:linux-linker=wild:0.4".into(), fallback_tag: Some("forge:linux-rust-lld"),
        };
        assert_eq!(linker_fallback_note(&spec), "forge: wild link failed, retried with rust-lld");
        assert_eq!(linker_fallback_failed_note(&spec), "forge: wild link failed; retry with rust-lld also failed");
        let win_spec = LinkerFallbackSpec { primary_name: "lld-link", fallback_name: "link.exe", fallback_flags: vec![], fallback_tag: None, ..spec.clone() };
        assert_eq!(linker_fallback_failed_note(&win_spec), "forge: lld-link failed; retry with link.exe also failed");
        assert_eq!(replace_linker_flags(&spec.primary_flags, &spec.primary_flags, &spec.fallback_flags), Some(spec.fallback_flags.clone()));

        let bin = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let inv = parse_invocation(&bin).unwrap();
        let m1 = linker_fallback_marker_path(&dir, &f.ctx, &inv, &spec.primary_tag);
        assert_eq!(m1, linker_fallback_marker_path(&dir, &f.ctx, &parse_invocation(&bin.replace("lib.rs", "other.rs")).unwrap(), &spec.primary_tag));
        let bs = bin.replace("--crate-name foo", "--crate-name build_script_build");
        let m_bs = linker_fallback_marker_path(&dir, &f.ctx, &parse_invocation(&bs).unwrap(), &spec.primary_tag);
        assert_ne!(m_bs, linker_fallback_marker_path(&dir, &f.ctx, &parse_invocation(&bs.replace("extra-filename=-abc", "extra-filename=-def")).unwrap(), &spec.primary_tag));
        write_linker_fallback_marker(&m1, "ok\n");
        let (mut extra, mut hashed) = (spec.primary_flags.clone(), vec![spec.primary_tag.clone()]);
        assert!(apply_linker_fallback_if_cached(spec.clone(), m1.clone(), &mut extra, Some(&mut hashed)).is_none());
        assert_eq!((extra, hashed), (spec.fallback_flags.clone(), vec!["forge:linux-rust-lld".to_owned()]));
        let (mut unmatched, mut uh) = (vec!["-Copt-level=2".to_owned()], vec![spec.primary_tag.clone()]);
        assert!(apply_linker_fallback_if_cached(spec.clone(), m1, &mut unmatched, Some(&mut uh)).is_none());
        assert_eq!(uh, vec![spec.primary_tag.clone()]);

        // Minimal Unix retry check: wild fails -> retries with rust-lld -> writes marker; compile error does not retry.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let (log, script) = (f.dir.join("inv.log"), f.dir.join("fake-rustc.sh"));
            fs::write(&script, format!(
                "#!/bin/sh\necho \"$*\" >> '{}'\nfor a in \"$@\"; do\n \
                 [ \"$a\" = -Clink-arg=-B/shim-wild ] && {{ echo 'error: linking with `cc` failed: exit status: 1' >&2; exit 1; }}\n \
                 [ \"$a\" = --fail-compile ] && {{ echo 'error[E0308]: bad' >&2; exit 1; }}\ndone\nexit 0\n",
                log.display()
            )).unwrap();
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
            let store = Store::new(&f.ctx.store_root);
            let unit = test_unit(&f.ctx, &inv, &f.paths, &store, "0".repeat(64));
            let comp = [script.to_string_lossy().into_owned()];
            let retry_marker = dir.join(format!("{LINKER_FALLBACK_PREFIX}111111111111111111111111"));
            let fb = spec.clone().with_marker(retry_marker.clone());
            let (res, out) = unit.compile_with_outcome(&comp, &[], &spec.primary_flags, Some("test"), &HashMap::new(), Some(&fb), None);
            assert_eq!((res.code, out, has_fresh_linker_fallback_marker(&retry_marker)), (0, store::InflightOutcome::Unshareable, true));
            assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 2);
            let _ = fs::remove_file(&log);
            let no_retry_marker = dir.join(format!("{LINKER_FALLBACK_PREFIX}222222222222222222222222"));
            let fb2 = spec.with_marker(no_retry_marker.clone());
            let (res2, out2) = unit.compile_with_outcome(&comp, &["--fail-compile".into()], &fb2.spec.primary_flags, Some("test"), &HashMap::new(), Some(&fb2), None);
            assert_eq!((res2.code, out2, no_retry_marker.exists(), fs::read_to_string(&log).unwrap().lines().count()), (1, store::InflightOutcome::Failed, false, 1));
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn macos_link_step_install_name_and_oso_prefix() {
        let mut f = Fixture::new("macos-links");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let step = |f: &Fixture, cmd: &str| {
            let a = args(cmd);
            let mut ex = Vec::new();
            let sdk = link_step(&f.ctx, &Invocation::parse(a.iter().map(String::as_str)).unwrap(), &a, &mut ex);
            (ex.join(" "), sdk)
        };
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin") + " -C strip=debuginfo";
        let script = bin.replace("--crate-name foo", "--crate-name build_script_build");
        let mac = lib.replace("--crate-type lib", "--crate-type proc-macro") + " -C strip=debuginfo";
        assert_eq!(step(&f, &bin), (String::new(), None));
        assert_eq!(step(&f, &script), ("-Cstrip=none -Clink-arg=-Wl,-S".into(), None));
        fs::write(link_tools_file(&session), "/tools/cc\n/sdks/MacOSX.sdk\n").unwrap();
        let sdk = std::env::var_os("SDKROOT").is_none().then(|| "/sdks/MacOSX.sdk".to_string());
        assert_eq!(step(&f, &bin), ("-Clinker=/tools/cc".into(), sdk.clone()));
        assert_eq!(step(&f, &mac), ("-Cstrip=none -Clink-arg=-Wl,-S -Clinker=/tools/cc".into(), sdk.clone()));
        assert_eq!(step(&f, &format!("{mac} -Clinker=rust-lld")), (String::new(), sdk));

        // Driver-aware install_name and `-oso_prefix` (C driver vs zig vs direct ld).
        for (opt, driver, oso) in [
            ("", true, true), ("-Clinker=clang-21", true, true), ("-Clink-arg=-fuse-ld=lld", true, true),
            ("-Clinker=zig", true, false), ("-Clinker=/tmp/zigcc-aarch64.sh", true, false),
            ("-Clinker=/usr/bin/ld", false, false), ("-Clinker=ld64.lld", false, false), ("-Clinker-flavor=darwin-lld", false, false),
        ] {
            let inv_s = format!("{mac} {opt}");
            let inv = parse_invocation(&inv_s).unwrap();
            assert_eq!(macos_install_name(&inv, false).as_deref(), driver.then_some("-Clink-arg=-Wl,-install_name,@rpath/libfoo-abc.dylib"), "{opt}");
            assert_eq!(macos_install_name(&inv, true), None);
            assert_eq!(macos_oso_prefix(&inv, false, Some(&f.paths.target_dir), None, &f.dir, None), oso.then(|| ("-Clink-arg=-Wl,-oso_prefix,.".into(), None)), "{opt}");
        }

        // In-workspace vs subdir vs external target vs stripped vs warm incremental `-oso_prefix`.
        let (ws_root, subdir, t_in, t_alt, t_out) = (f.dir.join("ws"), f.dir.join("ws/crates/app"), f.dir.join("ws/target"), f.dir.join("ws/target-alt"), f.dir.join("outside-target"));
        for p in [&subdir, &t_in, &t_alt, &t_out] { fs::create_dir_all(p).unwrap(); }
        let ws_real = ws_root.canonicalize().unwrap();
        let ws = Workspace { real: ws_real.to_str().unwrap().into(), spelled: ws_root.to_str().unwrap().into(), manifest_dir: subdir.to_str().unwrap().into() };
        let dbg_s = format!("--crate-name app --crate-type bin --emit=dep-info,link -C debuginfo=2 --out-dir {}/debug/deps src/main.rs", t_in.display());
        let dbg = parse_invocation(&dbg_s).unwrap();
        assert_eq!(macos_oso_prefix(&dbg, false, Some(t_in.to_str().unwrap()), Some(&ws), &ws_real, None), Some(("-Clink-arg=-Wl,-oso_prefix,.".into(), Some("forge:oso-rel=target".into()))));
        assert_eq!(macos_oso_prefix(&dbg, false, Some(t_alt.to_str().unwrap()), Some(&ws), &ws_real, None), Some(("-Clink-arg=-Wl,-oso_prefix,.".into(), Some("forge:oso-rel=target-alt".into()))));
        assert_eq!(macos_oso_prefix(&dbg, false, Some(t_in.to_str().unwrap()), Some(&ws), &subdir, None), Some((format!("-Clink-arg=-Wl,-oso_prefix,{}/", ws.real), Some("forge:oso-rel=target".into()))));
        assert_eq!(macos_oso_prefix(&dbg, false, Some(t_out.to_str().unwrap()), Some(&ws), &ws_real, None), Some((format!("-Clink-arg=-Wl,-oso_prefix,{}/", t_out.display()), None)));
        let stripped_s = format!("{dbg_s} -C strip=debuginfo");
        let stripped = parse_invocation(&stripped_s).unwrap();
        assert_eq!(macos_oso_prefix(&stripped, false, Some(t_in.to_str().unwrap()), Some(&ws), &ws_real, None), Some(("-Clink-arg=-Wl,-oso_prefix,.".into(), None)));
        let warm_s = format!("{dbg_s} -C incremental={}/debug/incremental", t_in.display());
        let warm = parse_invocation(&warm_s).unwrap();
        assert_eq!(macos_oso_prefix(&warm, false, Some(t_in.to_str().unwrap()), Some(&ws), &ws_real, None), None);
        assert_eq!(macos_oso_prefix(&dbg, true, Some(t_in.to_str().unwrap()), Some(&ws), &ws_real, None), None);
    }

    #[test]
    fn cold_incremental_stripping_and_warming_policy() {
        let cargo_s = "--crate-name a -C opt-level=0 -C incremental=/t/debug/incremental -C debuginfo=2 src/lib.rs";
        let without = args("--crate-name a -C opt-level=0 -C debuginfo=2 src/lib.rs");
        for out in ["/t/debug/deps", "/t/debug/build/a/0123/out", "/t/debug/examples"] {
            assert_eq!(take_cargo_incremental(&args(cargo_s), Path::new(out)), Some((without.clone(), PathBuf::from("/t/debug/incremental"))));
            assert_eq!(cargo_incremental_dir(&args(cargo_s), Path::new(out)), Some(PathBuf::from("/t/debug/incremental")));
        }
        for bad in ["-Cincremental=/t/debug/incremental", "--codegen=incremental=/x", "-C incremental=/x/incremental"] {
            assert!(take_cargo_incremental(&args(&format!("--crate-name a {bad} src/lib.rs")), Path::new("/t/debug/deps")).is_none(), "{bad}");
            assert!(take_cargo_incremental(&args(&format!("{cargo_s} {bad}")), Path::new("/t/debug/deps")).is_none(), "{bad}");
        }
        assert!(asks_for_incremental("CARGO_ENCODED_RUSTFLAGS", "-C\x1fincremental=/x") && !asks_for_incremental("RUSTDOC", "incremental=/x"));

        // `strip_cold_incremental`: MSVC `LIB` blocker, relocation blockers, and manifest-reading proc-macros.
        let f = Fixture::new("cold-incr-strip");
        let deps = Path::new(&f.paths.out_dir);
        let reader_mac = deps.join("libsqlx_macros-1.so");
        let dirty_lib = deps.join("libsqlx-1.rmeta");
        fs::write(&reader_mac, b"reads CARGO_MANIFEST_DIR").unwrap();
        fs::write(&dirty_lib, b"sqlx").unwrap();
        write_manifest_reader_with_stamp(&dirty_lib, true, &hash::hex_of(b"sqlx"), None, None);
        let base = format!("--crate-name app --emit=dep-info,link --out-dir {} -C incremental={}/release/incremental src/lib.rs", f.paths.out_dir, f.paths.target_dir);
        let strips = |extra: &str, lib: Option<&str>| parse_invocation(&format!("{base} {extra}")).unwrap().strip_cold_incremental(lib.map(OsStr::new));
        assert!(strips("--crate-type bin", None) && strips("--crate-type rlib --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
        assert!(!strips("--crate-type bin --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
        for b in ["--remap-path-prefix=/a=/b", "-C instrument-coverage", "-Cinstrument_coverage", "-Z remap-cwd-prefix=."] {
            assert!(!strips(b, None), "{b}");
        }
        assert!(strips(&format!("-L dependency={}", deps.display()), None));
        assert!(!strips(&format!("--extern sqlx_macros={}", reader_mac.display()), None));
        assert!(!strips(&format!("--extern sqlx={} -L dependency={}", dirty_lib.display(), deps.display()), None));

        // `parse_bool_opt_in`, unstable flag gating, `resolve_incremental_warming`, `IncrementalPlan`, `local_session_reason`, `checkout_remaps`.
        for on in ["1", "true", "TRUE", "yes", "on", " true "] { assert!(parse_bool_opt_in(on), "{on}"); }
        for off in ["", "0", "false", "no", "off", "2"] { assert!(!parse_bool_opt_in(off), "{off}"); }
        let stable = Ctx { rustc_bootstrap: true, rustc_nightly: false, allow_unstable_remap: true, ..f.ctx.clone() };
        let nightly = Ctx { rustc_bootstrap: false, rustc_nightly: true, allow_unstable_remap: true, ..f.ctx.clone() };
        assert!(!stable.can_use_remap_cwd_prefix(false) && stable.can_use_remap_cwd_prefix(true) && nightly.can_use_remap_cwd_prefix(false));
        assert!(!stable.can_use_frontend_threads(false) && stable.can_use_frontend_threads(true) && nightly.can_use_frontend_threads(false));
        assert!(!Ctx { rustc_bootstrap: false, ..stable }.can_use_frontend_threads(true));

        let budget = store::DEFAULT_INCR_MAX_BYTES;
        let resolve = |forge, max, env: &[(&str, &str)]| resolve_incremental_warming(forge, max, |n| env.iter().find_map(|(k, v)| (*k == n).then(|| OsString::from(v))));
        assert_eq!((resolve(true, budget, &[]), resolve(true, 0, &[]), resolve(false, 0, &[])), ((true, true), (true, false), (false, false)));
        assert_eq!((resolve(true, budget, &[("CI", "false")]), resolve(true, budget, &[("CI", "true")]), resolve(true, budget, &[("GITHUB_ACTIONS", "true")])), ((true, true), (false, false), (false, false)));
        assert_eq!((resolve(true, budget, &[("FORGE_STORE_INCREMENTAL", "0")]), resolve(true, budget, &[("FORGE_STORE_INCREMENTAL", "1"), ("CI", "true")]), resolve(true, 0, &[("FORGE_STORE_INCREMENTAL", "1")])), ((false, false), (true, true), (false, false)));

        let incr = Path::new("/t/debug/incremental");
        let cold = IncrementalPlan::new(Some(incr), true, false, None, budget, None);
        assert!(cold.fresh_on_miss && cold.store_session && cold.stage_pending && !cold.materialize_pending);
        let warm = IncrementalPlan::new(Some(incr), false, true, None, budget, None);
        assert!(warm.materialize_pending && !warm.fresh_on_miss && !warm.store_session);
        let local = IncrementalPlan::new(Some(incr), true, false, Some("local"), budget, None);
        assert!(local.fresh_on_miss && !local.store_session && !local.stage_pending);

        let map = Some("--remap-path-prefix=/t=/m".to_owned());
        assert_eq!(local_session_reason(false, "x86_64-unknown-linux-gnu", true, &[None, None]), None);
        assert_eq!(local_session_reason(true, WINDOWS_MSVC, true, &[None, None]), None);
        assert!(local_session_reason(true, WINDOWS_GNU, true, &[None, None]).unwrap().contains("MSVC"));
        assert!(local_session_reason(false, "x86_64-unknown-linux-gnu", false, &[None, None]).unwrap().contains("incr_max_size"));
        assert!(local_session_reason(false, "x86_64-unknown-linux-gnu", true, &[map.clone(), None]).unwrap().contains("LLVM"));
        assert!(local_session_reason(false, "x86_64-unknown-linux-gnu", true, &[None, map]).unwrap().contains("OUT_DIR"));

        let out_dir = if cfg!(windows) { r"C:\t\debug\deps" } else { "/t/debug/deps" };
        let unix_inv = Invocation::parse(["--crate-name", "f", "--target", "x86_64-unknown-linux-gnu", "--out-dir", out_dir, "src/lib.rs"]).unwrap();
        let msvc_dbg = Invocation::parse(["--crate-name", "f", "--target", WINDOWS_MSVC, "--out-dir", out_dir, "-C", "debuginfo=2", "src/lib.rs"]).unwrap();
        let msvc_no = Invocation::parse(["--crate-name", "f", "--target", WINDOWS_MSVC, "--out-dir", out_dir, "-C", "debuginfo=0", "src/lib.rs"]).unwrap();
        let safe_out = (out_dir.to_string(), "/forge-out-dir/f".to_string());
        assert!(checkout_remaps(&unix_inv, Some(&safe_out), true, true, false)[1].is_some());
        assert_eq!(checkout_remaps(&unix_inv, Some(&(format!("{out_dir}$bad"), "/forge-out-dir/f".into())), true, true, false), [None, None]);
        assert!(checkout_remaps(&msvc_dbg, None, true, true, false)[0].is_some() && checkout_remaps(&msvc_dbg, None, true, true, true) == [None, None]);
        assert_eq!(checkout_remaps(&msvc_no, None, true, true, false), [None, None]);
    }

    #[test]
    fn session_leak_scanner_and_relative_out_dir_helpers() {
        let utf16 = |s: &str| s.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
        let win = SessionLeakScanner::new([r"D:\Temp\Forge-Target-1".into(), r"\\?\C:\Users\Me\Game".into()], true);
        for hit in [r"d:\temp\forge-target-1\debug", "D:/Temp/Forge-Target-1/x", r"\\?\D:\Temp\Forge-Target-1", r"{'p':'D:\\Temp\\Forge-Target-1'}"] {
            assert_eq!(win.find(hit.as_bytes()), Some(r"D:\Temp\Forge-Target-1"), "{hit}");
            assert_eq!(win.find(&utf16(hit)), Some(r"D:\Temp\Forge-Target-1"), "UTF-16 {hit}");
        }
        assert_eq!(win.find(b"c:/users/me/game/src"), Some(r"\\?\C:\Users\Me\Game"));
        assert!(win.find(br".\crates\game\src\lib.rs").is_none());
        assert_eq!(win.max_len(), utf16(r"D:\\Temp\\Forge-Target-1").len());
        let unc = SessionLeakScanner::new([r"\\?\UNC\Server\Share\target\".into()], true);
        assert!(unc.find(b"//SERVER/share/target/x").is_some() && unc.find(&utf16(r"\\server\share\target")).is_some());

        let unix = SessionLeakScanner::new(["/ext/Target".into(), "/ext/Target/sub".into(), String::new(), "/ws".into()], false);
        assert_eq!((unix.find(b"/ext/Target/sub/x"), unix.find(b"/ws/lib.rs"), unix.find(b"/ext/target"), unix.max_len()), (Some("/ext/Target"), Some("/ws"), None, "/ext/Target".len()));
        #[cfg(unix)]
        {
            let f = Fixture::new("leak-real-target");
            let (real, link) = (f.dir.join("real-target"), f.dir.join("linked-target"));
            fs::create_dir_all(real.join("debug/deps")).unwrap();
            std::os::unix::fs::symlink(&real, &link).unwrap();
            let paths = Paths { target_dir: link.to_str().unwrap().into(), out_dir: link.join("debug/deps").to_str().unwrap().into(), build_out: None, workspace: None, unmap_workspace: None };
            let sess = link.join("debug/incremental/.forge-fresh-1-0");
            assert!(SessionLeakScanner::for_unit(&paths, &sess).is_none());
            fs::create_dir_all(&sess).unwrap();
            let sc = SessionLeakScanner::for_unit(&paths, &sess).unwrap();
            assert!(sc.find(format!("{}/x", link.display()).as_bytes()).is_some() && sc.find(format!("{}/x", real.canonicalize().unwrap().display()).as_bytes()).is_some());
        }

        let dir = store::test_dir("rel-out-dir");
        let (ws, outside) = (dir.join("ws"), dir.join("other/deps"));
        let out = ws.join("target/debug/deps");
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&outside).unwrap();
        assert_eq!((relative_out_dir(&ws, &out), relative_out_dir(&ws, &outside)), (Some("target/debug/deps".into()), None));
        assert_eq!(rewrite_out_dir_arg(&args("--out-dir /abs/ws/target/debug/deps a.rs"), "target/debug/deps"), Some(args("--out-dir target/debug/deps a.rs")));
        assert_eq!(rewrite_out_dir_arg(&args("--out-dir=/abs/ws/target/debug/deps a.rs"), "target/debug/deps"), Some(args("--out-dir=target/debug/deps a.rs")));
        let art = br#"{"$message_type":"artifact","artifact":"target/debug/deps/libfoo-1.rmeta","emit":"metadata"}"#;
        assert_eq!(String::from_utf8(expand_rel_out_dir_in_artifact(art, "target/debug/deps", "/abs/target/debug/deps").unwrap()).unwrap(), r#"{"$message_type":"artifact","artifact":"/abs/target/debug/deps/libfoo-1.rmeta","emit":"metadata"}"#);
        assert_eq!(expand_rel_out_dir_in_depinfo("target/debug/deps/a.rlib: src/lib.rs\n# c\n", "target/debug/deps", "/abs/target/debug/deps"), "/abs/target/debug/deps/a.rlib: src/lib.rs\n# c\n");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_session_capture_install_lazy_ptr_and_degradation() {
        let f = Fixture::new("incr-session-all");
        let store = Store::open(&f.ctx.store_root).unwrap();
        let fresh = f.dir.join("fresh");
        let (crate_dir, session_dir) = ("foo-1r88w697il4xo", "s-1000-2000-abcdef");
        let session_path = fresh.join(crate_dir).join(session_dir);
        fs::create_dir_all(session_path.join("s-1000-2000-working")).unwrap();
        fs::write(session_path.join("dep-graph.bin"), b"clean-dep-graph").unwrap();
        fs::write(session_path.join("query-cache.bin"), b"clean-query-cache").unwrap();
        fs::write(session_path.join("stale.lock"), b"ignored").unwrap();
        fs::write(fresh.join(crate_dir).join("s-1000-2000.lock"), b"").unwrap();
        fs::create_dir_all(fresh.join(crate_dir).join("s-9999-9999-working")).unwrap();

        assert_eq!(locate_finalized_session(&fresh), Some((crate_dir.into(), session_dir.into(), session_path.clone())));
        let budget = store::DEFAULT_INCR_MAX_BYTES;
        let collect = |b: u64, roots: &[&str]| {
            let leaks = SessionLeakScanner::new(roots.iter().map(|r| r.to_string()), cfg!(windows));
            collect_incremental_session_for_store(&store, &"1".repeat(64), crate_dir, session_dir, &session_path, b, &leaks)
        };
        let cap = collect(budget, &["/ext/target", "/ws"]).unwrap();
        assert_eq!((cap.pack.file_count, cap.pack.raw_bytes), (2, (b"clean-dep-graph".len() + b"clean-query-cache".len()) as u64));
        drop(cap);

        // Path leak & size/budget limits refuse capture cleanly.
        let cache = session_path.join("query-cache.bin");
        fs::write(&cache, b"\0/ext/target/debug/deps/foo.o\0").unwrap();
        assert_eq!(collect(budget, &["/ws", "/ext/target"]).err().as_deref(), Some("the session names /ext/target"));
        fs::File::options().write(true).open(&cache).unwrap().set_len(store::MAX_INCREMENTAL_RAW_BYTES + 1).unwrap();
        assert_eq!(collect(budget, &[]).err().as_deref(), Some("the session has 1.0 GiB, over the limit of 1.0 GiB"));
        fs::write(&cache, b"clean-query-cache").unwrap();
        assert!(collect(0, &[]).is_err() && fs::read_dir(f.ctx.store_root.join("v2/tmp")).map_or(0, Iterator::count) == 0);

        // Install moves session + creates empty .lock; second install does not clobber.
        let real_incr = f.dir.join("real-incr");
        install_fresh_session(&real_incr, crate_dir, session_dir, &session_path);
        assert!(real_incr.join(crate_dir).join(session_dir).join("dep-graph.bin").is_file() && real_incr.join(crate_dir).join("s-1000-2000.lock").is_file());
        let second = f.dir.join("second-session");
        fs::create_dir_all(&second).unwrap();
        install_fresh_session(&real_incr, crate_dir, "s-3000-4000-fedcba", &second);
        assert!(!real_incr.join(crate_dir).join("s-3000-4000-fedcba").exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let d = f.dir.join("drop-restored");
            let mk = |n: &str| { let p = d.join("foo-1abc").join(n); fs::create_dir_all(&p).unwrap(); fs::write(p.join("dep-graph.bin"), n).unwrap(); p };
            let (old, new) = (mk("s-1-2-old"), mk("s-3-4-new"));
            fs::write(old.join("a.o"), b"obj").unwrap();
            fs::hard_link(old.join("a.o"), new.join("a.o")).unwrap();
            assert!(locate_finalized_session(&d).is_none());
            drop_restored_session(&old);
            assert_eq!(locate_finalized_session(&d).unwrap().1, "s-3-4-new");
            assert_eq!(fs::metadata(new.join("a.o")).unwrap().nlink(), 1);
            let _other = mk("s-5-6-other");
            assert!(locate_finalized_session(&d).is_none());
        }

        // V3 automatic chunking + cold fallback on deleted packs.
        let chunk_src = f.dir.join("chunk-src");
        fs::create_dir_all(&chunk_src).unwrap();
        fs::write(chunk_src.join("dep-graph.bin"), vec![7; 8 << 20]).unwrap();
        let (ck1, ck2) = ("1".repeat(64), "2".repeat(64));
        let staged_v3 = collect_incremental_session_for_store(&store, &ck1, "demo-1abc", "s-1-2-abc", &chunk_src, budget, &SessionLeakScanner::new(std::iter::empty(), cfg!(windows))).unwrap();
        assert!(store.write_incremental_pack(&ck1, &ck2, staged_v3).unwrap());
        assert!(matches!(store.read_incremental(&ck1, &ck2).unwrap().payload, store::IncrementalPayload::V3(..)));

        // `Unit::restore` stages lazy `.forge-pending` ptr, touches LRU mtime on hit & materialization, and degrades gracefully on missing pack.
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let rlib = inv.out_dir.join("libfoo-abc.rlib");
        fs::write(&rlib, b"good-rlib").unwrap();
        let rlib_sha = hash::hex_of(b"good-rlib");
        store.ingest_file_with_policy(&rlib, &rlib_sha, store::IngestPolicy::NoHardlink, None).unwrap();
        fs::remove_file(&rlib).unwrap();
        let dep_src = f.dir.join("v2-dep.bin");
        fs::write(&dep_src, b"dep-graph-data").unwrap();
        let (k1, k2) = ("a".repeat(64), "b".repeat(64));
        let m = Manifest { crate_name: "foo".into(), outputs: vec![Output { rel: "libfoo-abc.rlib".into(), sha: rlib_sha, size: 9, exec: false }], stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
        let staged_v2 = store.stage_incremental_pack(&k1, "foo-1abc", session_dir, &[("dep-graph.bin".into(), dep_src, 14)], 16 << 20, 0, |_| false).unwrap().unwrap();
        store.write_manifest(&k1, &k2, &m).unwrap();
        assert!(store.write_incremental_pack(&k1, &k2, staged_v2).unwrap());
        let incr_rec = store.incr_path(&k1, &k2);
        let old_time = SystemTime::now() - std::time::Duration::from_secs(600);
        fs::File::options().write(true).open(&incr_rec).unwrap().set_modified(old_time).unwrap();

        let incr_dir = f.dir.join("proj/target/release/incremental");
        let mpath = store.unit_manifest_path(&k1, &k2);
        let unit = Unit { incr: IncrementalPlan { cargo_dir: Some(&incr_dir), stage_pending: true, ..IncrementalPlan::default() }, ..test_unit(&f.ctx, &inv, &f.paths, &store, k1.clone()) };
        assert!(unit.restore(&k1, &mpath, &m).unwrap() && fs::read(&rlib).unwrap() == b"good-rlib");
        assert!(fs::metadata(&incr_rec).unwrap().modified().unwrap() > old_time);
        assert!(!store::has_finalized_incremental_session(&incr_dir.join("foo-1abc")));
        let ptr = pending_ptr_path(&incr_dir, &inv.output_stem()).unwrap();
        assert!(ptr.is_file());
        fs::File::options().write(true).open(&incr_rec).unwrap().set_modified(old_time).unwrap();
        assert_eq!(materialize_pending_incremental(&store, &incr_dir, &inv.output_stem()), Some(incr_dir.join("foo-1abc")));
        assert!(!ptr.exists() && store::has_finalized_incremental_session(&incr_dir.join("foo-1abc")) && fs::metadata(&incr_rec).unwrap().modified().unwrap() > old_time);

        // Missing pack degrades gracefully without failing restore.
        let k2_bad = "c".repeat(64);
        store.write_manifest(&k1, &k2_bad, &m).unwrap();
        store.write_incremental(&k1, &k2_bad, &store::IncrementalSession { crate_dir: "foo-missing".into(), session_dir: session_dir.into(), payload: store::IncrementalPayload::V2(store::IncrementalPack { sha: "9".repeat(64), compressed_bytes: 16, raw_bytes: 10, file_count: 1 }) }).unwrap();
        let incr2 = f.dir.join("proj2/target/release/incremental");
        let unit2 = Unit { incr: IncrementalPlan { cargo_dir: Some(&incr2), stage_pending: true, ..IncrementalPlan::default() }, ..unit };
        assert!(unit2.restore(&k1, &store.unit_manifest_path(&k1, &k2_bad), &m).unwrap());
        assert_eq!(materialize_pending_incremental(&store, &incr2, &inv.output_stem()), None);
        assert!(!pending_ptr_path(&incr2, &inv.output_stem()).unwrap().exists());
    }

    #[test]
    fn forge_config_lint_flag_and_rustc_acceptance() {
        let mut f = Fixture::new("forge-config-lint");
        f.ctx.backend = Some("/plugin/librustc_codegen_forge.dylib".into());
        let cmd = f.cmdline();
        let target_inv = parse_invocation(&cmd).unwrap();
        let host_cmd = cmd.replace("--crate-type lib", "--crate-type proc-macro");
        let host_inv = parse_invocation(&host_cmd).unwrap();
        let env = |k: &str| (k == "__FORGE_CONFIG_ID").then(|| "0123456789abcdef9999999999999999".to_owned());
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, true, false, env).as_deref(), Some("-Aclippy::forge_config_0123456789abcdef"));
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, false, false, env), None);
        assert_eq!(forge_config_lint_flag(&f.ctx, &host_inv, false, false, env), None);
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, true, true, env), None);
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, true, false, |_| Some("0123456789abcde".into())), None);
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, true, false, |_| Some("0123456789abcd-f".into())), None);

        let src = f.dir.join("lint_lib.rs");
        fs::write(&src, "#![forbid(warnings)]\n#![deny(unknown_lints)]\npub fn answer() -> u32 { 42 }\n").unwrap();
        let out = Command::new(test_rustc())
            .args(["--crate-type=lib", "--edition=2021", "-Dwarnings", "-Dunknown-lints", "-Aclippy::forge_config_0123456789abcdef"])
            .arg(&src)
            .arg("--out-dir")
            .arg(&f.dir)
            .output()
            .unwrap();
        assert!(out.status.success() && out.stderr.is_empty(), "rustc stderr: {}", String::from_utf8_lossy(&out.stderr));
    }
}
