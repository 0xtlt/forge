//! Direct No-Op Seal: skip spawning Cargo when provably clean.
//!
//! Replays Cargo's own no-op verdict once `I_pre == I_post` and every watched
//! `FileIdentity` (including absent-path sentinels) still matches; any ambiguity,
//! unsettled file, unsupported fs, held lock, or warning fails closed to Cargo.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

use crate::hash::Hasher;
use crate::store::{self, DirIdentity, FileIdentity};
use crate::util::{
    BinReader as Reader, decode_os_bytes, encode_file_identity as encode_identity,
    encode_len_bytes as encode_bytes, is_hex16,
};

/// Fast no-op seal mode (`0`/unset = off, `shadow`, `1` = enforce); stripped from Cargo's env.
pub(crate) const FORGE_FAST_NOOP_ENV: &str = "FORGE_FAST_NOOP";

const SEAL_MAGIC: &[u8; 8] = b"FNOOPSL1";
const SCHEMA_VERSION: u32 = 1;
const SEAL_TTL: Duration = Duration::from_secs(24 * 60 * 60);
const SEAL_LRU_LIMIT: usize = 8;
const MAX_BUILD_SCRIPT_ENTRIES: usize = 5_000;
const MAX_SEAL_ENTRIES: usize = 50_000;
const MAX_PATH_DEP_MANIFESTS: usize = 2_048;
const MAX_SEAL_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_PTR_FILE_BYTES: u64 = 64 * 1024;
const MAX_CAPTURED_STDERR_BYTES: usize = 256 * 1024;
const PARALLEL_THRESHOLD: usize = 128;
const PARALLEL_MAX_THREADS: usize = 8;
const PARALLEL_MIN_PER_THREAD: usize = 32;
const SHADOW_LOG_FILE: &str = "noop-shadow.log";
const NOOP_DIR_NAME: &str = ".forge-noop";
const NOOP_INDEX_DIR: &str = "noop-index";

/// Shell-noise denylist excluded from the bulk env digest (re-tracked via `extra_env_checks`
/// if referenced by dep-info/build-script; `FORGE_TURBO` is intentionally NOT denylisted).
const ENV_DENYLIST: &[&str] = &[
    "_", "OLDPWD", "SHLVL", "PS1", "PROMPT", "TERM_SESSION_ID",
    "WINDOWID", "SECURITYSESSIONID", FORGE_FAST_NOOP_ENV, "FORGE_TRACE",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    Enforce,
}

impl Mode {
    pub(crate) fn from_env() -> Self {
        Self::from_vars(
            std::env::var_os(FORGE_FAST_NOOP_ENV).as_deref(),
            std::env::var_os(crate::front::FORGE_TURBO_ENV).as_deref(),
        )
    }

    /// Resolve effective mode; any non-empty `FORGE_FAST_NOOP` overrides `FORGE_TURBO`.
    pub(crate) fn from_vars(fast_noop: Option<&OsStr>, turbo: Option<&OsStr>) -> Self {
        if let Some(val) = fast_noop
            && val.to_str().is_none_or(|s| !s.trim().is_empty())
        {
            return match val.to_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("1" | "true" | "yes" | "on" | "enforce") => Self::Enforce,
                Some("shadow") => Self::Shadow,
                _ => Self::Off,
            };
        }
        if crate::front::parse_turbo_var(turbo).0 { Self::Enforce } else { Self::Off }
    }

    pub(crate) fn is_active(self) -> bool {
        self != Self::Off
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorChoice {
    Auto = 0,
    Always = 1,
    Never = 2,
}

impl ColorChoice {
    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Auto,
            1 => Self::Always,
            2 => Self::Never,
            _ => return None,
        })
    }

    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "auto" => Self::Auto,
            "always" => Self::Always,
            "never" => Self::Never,
            _ => return None,
        })
    }
}

/// Information extracted from raw `argv` before alias expansion or TOML parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EligibleInvocation {
    pub mode: Mode,
    pub quiet: bool,
    pub color: Option<ColorChoice>,
    pub release: bool,
    pub profile_arg: Option<String>,
    pub cwd: PathBuf,
    pub forge_exe: PathBuf,
    pub forge_exe_id: FileIdentity,
    pub raw_argv: Vec<String>,
    pub env_digest: [u8; 32],
    pub key: [u8; 32],
    pub key_hex: String,
    pub started: Instant,
}

/// Pre-alias fast-path eligibility check (runs before toolchain/plugin/TOML work).
pub(crate) fn check_eligible(args: &[String], timings_log: Option<&Path>) -> Option<EligibleInvocation> {
    let mode = Mode::from_env();
    if !mode.is_active()
        || timings_log.is_some()
        || crate::front::from_plugin()
        || forge::ir::time::enabled()
        || std::env::var_os("FORGE_VERBOSE").is_some()
        || std::env::var_os("FORGE_EXPLAIN_MISSES").is_some_and(|v| !v.is_empty() && v != "0")
        || env_cargo_term_verbose()
        || std::env::var_os(crate::wrapper::PGO_USE_ENV).is_some_and(|v| !v.is_empty())
    {
        return None;
    }

    let parsed = parse_raw_eligibility(args)?;
    let cwd = std::env::current_dir().ok()?;
    let forge_exe = std::env::current_exe().ok()?;
    let forge_exe_id = FileIdentity::from_path(&forge_exe)?;
    let env_digest = compute_env_digest(std::env::vars_os());
    let key = compute_seal_key(&cwd, args, &forge_exe, &forge_exe_id, &env_digest);
    let key_hex = crate::hash::hex(&key[..16]);

    Some(EligibleInvocation {
        mode,
        quiet: parsed.quiet,
        color: parsed.color,
        release: parsed.release,
        profile_arg: parsed.profile_arg,
        cwd,
        forge_exe,
        forge_exe_id,
        raw_argv: args.to_vec(),
        env_digest,
        key,
        key_hex,
        started: Instant::now(),
    })
}

#[derive(Debug, PartialEq, Eq)]
struct RawEligibility {
    quiet: bool,
    color: Option<ColorChoice>,
    release: bool,
    profile_arg: Option<String>,
}

/// Pure argument scanner for fast-path eligibility (pre-alias, zero I/O).
fn parse_raw_eligibility(args: &[String]) -> Option<RawEligibility> {
    let mut i = 0;
    if let Some(first) = args.first().filter(|a| a.starts_with('+')) {
        if first.len() == 1 {
            return None;
        }
        i = 1;
    }

    let (mut subcommand, mut quiet, mut color, mut release, mut profile_arg) =
        (None, false, None, false, None);

    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;

        if matches!(
            arg,
            "--" | "--message-format" | "--verbose" | "--timings" | "--unit-graph"
                | "--build-plan" | "--artifact-dir" | "--out-dir" | "--future-incompat-report"
                | "--help" | "-h" | "--version" | "-V" | "--explain-misses"
        ) || ["--message-format=", "--timings=", "--artifact-dir=", "--out-dir=", "-Z"]
            .iter()
            .any(|p| arg.starts_with(p))
        {
            return None;
        }

        if let Some(val) = arg.strip_prefix("--color=") {
            color = Some(ColorChoice::parse(val)?);
        } else if arg == "--color" {
            color = Some(ColorChoice::parse(args.get(i)?.as_str())?);
            i += 1;
        } else if let Some(val) = arg.strip_prefix("--profile=") {
            profile_arg = Some(val.to_string());
        } else if arg == "--profile" {
            profile_arg = Some(args.get(i)?.clone());
            i += 1;
        } else if arg == "--release" {
            release = true;
        } else if arg == "--quiet" {
            quiet = true;
        } else if matches!(
            arg,
            "--config" | "--package" | "--exclude" | "--bin" | "--example" | "--test"
                | "--bench" | "--features" | "--jobs" | "--target" | "--target-dir"
                | "--manifest-path" | "--lockfile-path" | "--power"
        ) {
            args.get(i)?;
            i += 1;
        } else if arg.starts_with("--") {
            continue;
        } else if let Some(short) = arg.strip_prefix('-').filter(|s| !s.is_empty()) {
            let bytes = short.as_bytes();
            for (idx, &b) in bytes.iter().enumerate() {
                match b {
                    b'v' | b'h' | b'V' | b'Z' => return None,
                    b'q' => quiet = true,
                    b'r' => release = true,
                    b'p' | b'j' | b'F' | b'C' => {
                        if idx + 1 == bytes.len() {
                            args.get(i)?;
                            i += 1;
                        }
                        break;
                    }
                    _ => return None,
                }
            }
        } else if subcommand.is_none() && matches!(arg, "build" | "b" | "check" | "c") {
            subcommand = Some(arg);
        } else {
            return None;
        }
    }

    subcommand?;
    Some(RawEligibility { quiet, color, release, profile_arg })
}

/// BLAKE3 digest of all env vars sorted by key, excluding `ENV_DENYLIST`.
pub(crate) fn compute_env_digest(vars: impl Iterator<Item = (OsString, OsString)>) -> [u8; 32] {
    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = vars
        .filter(|(k, _)| !k.to_str().is_some_and(|s| ENV_DENYLIST.contains(&s)))
        .map(|(k, v)| (encode_os_bytes(&k), encode_os_bytes(&v)))
        .collect();
    entries.sort();
    let mut h = Hasher::derive_key("forge noop seal v1 env");
    for (k, v) in entries {
        h.field(k);
        h.field(v);
    }
    hex_to_32(&h.hex())
}

fn hex_to_32(hex: &str) -> [u8; 32] {
    let nib = |b| match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    };
    let bytes = hex.as_bytes();
    std::array::from_fn(|i| {
        (nib(bytes.get(i * 2).copied().unwrap_or(b'0')) << 4)
            | nib(bytes.get(i * 2 + 1).copied().unwrap_or(b'0'))
    })
}

fn compute_seal_key(
    cwd: &Path,
    argv: &[String],
    forge_exe: &Path,
    forge_exe_id: &FileIdentity,
    env_digest: &[u8; 32],
) -> [u8; 32] {
    let mut h = Hasher::derive_key("forge noop seal v1 key");
    h.field(SCHEMA_VERSION.to_le_bytes());
    h.field(encode_os_bytes(cwd.as_os_str()));
    h.field((argv.len() as u64).to_le_bytes());
    for a in argv {
        h.field(a.as_bytes());
    }
    h.field(encode_os_bytes(forge_exe.as_os_str()));
    let mut id_buf = Vec::with_capacity(64);
    encode_identity(forge_exe_id, &mut id_buf);
    h.field(&id_buf);
    h.field(env_digest);
    hex_to_32(&h.hex())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EntryExpect {
    Absent,
    Present(FileIdentity),
    PresentDir(FileIdentity),
    /// Uplifted copy whose inode/ctime may refresh on no-op; verified like `Present` on fast path.
    PresentUplift(FileIdentity),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WatchedEntry {
    pub path: PathBuf,
    pub expect: EntryExpect,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NoopSeal {
    pub pending: bool,
    pub term_quiet: bool,
    pub term_color: ColorChoice,
    pub created_unix_secs: u64,
    pub key: [u8; 32],
    pub env_digest: [u8; 32],
    pub forge_exe_id: FileIdentity,
    pub cwd: PathBuf,
    pub seal_path: PathBuf,
    pub profile_name: String,
    pub profile_desc: String,
    pub raw_argv: Vec<String>,
    pub lock_paths: Vec<PathBuf>,
    pub replay_notes: Vec<String>,
    pub extra_env_checks: Vec<(String, Option<Vec<u8>>)>,
    pub entries: Vec<WatchedEntry>,
}

fn encode_vec<T>(
    items: &[T],
    out: &mut Vec<u8>,
    mut f: impl FnMut(&T, &mut Vec<u8>) -> Option<()>,
) -> Option<()> {
    out.extend_from_slice(&u32::try_from(items.len()).ok()?.to_le_bytes());
    for item in items {
        f(item, out)?;
    }
    Some(())
}

fn decode_vec<'a, T>(
    r: &mut Reader<'a>,
    max: usize,
    mut f: impl FnMut(&mut Reader<'a>) -> Option<T>,
) -> Option<Vec<T>> {
    let len = r.take_u32()? as usize;
    if len > max {
        return None;
    }
    (0..len).map(|_| f(r)).collect()
}

impl NoopSeal {
    /// Deterministic state digest used to verify `I_pre == I_post` when promoting `pending -> active`.
    pub(crate) fn state_digest(&self) -> [u8; 32] {
        let mut h = Hasher::derive_key("forge noop seal v1 state");
        h.field(self.profile_name.as_bytes());
        h.field(self.profile_desc.as_bytes());
        h.field([self.term_quiet as u8, self.term_color as u8]);
        h.field((self.replay_notes.len() as u64).to_le_bytes());
        for note in &self.replay_notes {
            h.field(note.as_bytes());
        }
        h.field((self.extra_env_checks.len() as u64).to_le_bytes());
        for (k, v) in &self.extra_env_checks {
            h.field(k.as_bytes());
            match v {
                Some(bytes) => {
                    h.field([1u8]);
                    h.field(bytes);
                }
                None => h.field([0u8]),
            }
        }
        h.field((self.entries.len() as u64).to_le_bytes());
        let mut id_buf = Vec::with_capacity(64);
        for e in &self.entries {
            h.field(encode_os_bytes(e.path.as_os_str()));
            match e.expect {
                EntryExpect::Absent => h.field([0u8]),
                EntryExpect::Present(id) | EntryExpect::PresentDir(id) => {
                    h.field([if matches!(e.expect, EntryExpect::Present(_)) { 1u8 } else { 2u8 }]);
                    id_buf.clear();
                    encode_identity(&id, &mut id_buf);
                    h.field(&id_buf);
                }
                EntryExpect::PresentUplift(_) => h.field([3u8]),
            }
        }
        hex_to_32(&h.hex())
    }

    pub(crate) fn encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(self.entries.len() * 128 + 512);
        out.extend_from_slice(SEAL_MAGIC);
        out.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
        let flags = (self.pending as u8) | ((self.term_quiet as u8) << 1) | ((self.term_color as u8) << 2);
        out.push(flags);
        out.extend_from_slice(&self.created_unix_secs.to_le_bytes());
        out.extend_from_slice(&self.key);
        out.extend_from_slice(&self.env_digest);
        encode_identity(&self.forge_exe_id, &mut out);
        encode_path(&self.cwd, &mut out)?;
        encode_path(&self.seal_path, &mut out)?;
        encode_str(&self.profile_name, &mut out)?;
        encode_str(&self.profile_desc, &mut out)?;
        encode_vec(&self.raw_argv, &mut out, |a, o| encode_str(a, o))?;
        encode_vec(&self.lock_paths, &mut out, |p, o| encode_path(p, o))?;
        encode_vec(&self.replay_notes, &mut out, |n, o| encode_str(n, o))?;
        encode_vec(&self.extra_env_checks, &mut out, |(k, v), o| {
            encode_str(k, o)?;
            match v {
                None => o.push(0),
                Some(bytes) => {
                    o.push(1);
                    encode_bytes(bytes, o)?;
                }
            }
            Some(())
        })?;
        encode_vec(&self.entries, &mut out, |e, o| {
            encode_path(&e.path, o)?;
            match e.expect {
                EntryExpect::Absent => o.push(0),
                EntryExpect::Present(id) => {
                    o.push(1);
                    encode_identity(&id, o);
                }
                EntryExpect::PresentDir(id) => {
                    o.push(2);
                    encode_identity(&id, o);
                }
                EntryExpect::PresentUplift(id) => {
                    o.push(3);
                    encode_identity(&id, o);
                }
            }
            Some(())
        })?;
        out.extend_from_slice(blake3::hash(&out).as_bytes());
        Some(out)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let payload = bytes.get(..bytes.len().checked_sub(32)?)?;
        if payload.len() < SEAL_MAGIC.len() + 4
            || blake3::hash(payload).as_bytes() != &bytes[payload.len()..]
            || !payload.starts_with(SEAL_MAGIC)
        {
            return None;
        }
        let mut r = Reader::new(&payload[SEAL_MAGIC.len()..]);
        if r.take_u32()? != SCHEMA_VERSION {
            return None;
        }
        let flags = r.take_u8()?;
        let seal = Self {
            pending: (flags & 1) != 0,
            term_quiet: (flags & 2) != 0,
            term_color: ColorChoice::from_u8((flags >> 2) & 3)?,
            created_unix_secs: r.take_u64()?,
            key: r.take_32()?,
            env_digest: r.take_32()?,
            forge_exe_id: r.take_identity()?,
            cwd: r.take_path()?,
            seal_path: r.take_path()?,
            profile_name: r.take_string()?,
            profile_desc: r.take_string()?,
            raw_argv: decode_vec(&mut r, 4096, |r| r.take_string())?,
            lock_paths: decode_vec(&mut r, 64, |r| r.take_path())?,
            replay_notes: decode_vec(&mut r, 256, |r| r.take_string())?,
            extra_env_checks: decode_vec(&mut r, 256, |r| {
                let k = r.take_string()?;
                let v = match r.take_u8()? {
                    0 => None,
                    1 => Some(r.take_bytes()?.to_vec()),
                    _ => return None,
                };
                Some((k, v))
            })?,
            entries: decode_vec(&mut r, MAX_SEAL_ENTRIES, |r| {
                let path = r.take_path()?;
                let expect = match r.take_u8()? {
                    0 => EntryExpect::Absent,
                    1 => EntryExpect::Present(r.take_identity()?),
                    2 => EntryExpect::PresentDir(r.take_identity()?),
                    3 => EntryExpect::PresentUplift(r.take_identity()?),
                    _ => return None,
                };
                Some(WatchedEntry { path, expect })
            })?,
        };
        r.is_eof().then_some(seal)
    }
}

#[derive(Debug)]
pub(crate) enum FastPathProbe {
    HitExitZero,
    RunNormal(Box<NormalRunState>),
}

/// Probe state carried into `run_cargo_traced` for promotion and shadow checks.
#[derive(Clone, Debug)]
pub(crate) struct NormalRunState {
    pub inv: EligibleInvocation,
    pub pre_verified_digest: Option<[u8; 32]>,
    pub shadow_would_skip: bool,
    pub existing_seal_path: Option<PathBuf>,
}

fn noop_trace_enabled() -> bool {
    std::env::var_os("FORGE_TRACE").is_some_and(|v| v.to_string_lossy().contains("noop"))
}

fn noop_trace(msg: impl AsRef<str>) {
    if noop_trace_enabled() {
        eprintln!("forge: noop-seal: {}", msg.as_ref());
    }
}

fn env_cargo_bool_true(name: &str) -> bool {
    std::env::var_os(name)
        .and_then(|v| v.into_string().ok())
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1"))
}

/// Fails closed on unrecognized `CARGO_TERM_VERBOSE` values.
fn env_cargo_term_verbose() -> bool {
    std::env::var_os("CARGO_TERM_VERBOSE").is_some_and(|v| {
        v.to_str().is_none_or(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "" | "false" | "0"))
    })
}

fn read_capped(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    if len > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file exceeds {max_bytes}-byte cap ({len} bytes)"),
        ));
    }
    let mut buf = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    file.take(max_bytes + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file grew past {max_bytes}-byte cap while reading"),
        ));
    }
    Ok(buf)
}

/// Rebuild path components so `/` becomes native `\` on Windows verbatim prefixes.
fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        out.push(comp.as_os_str());
    }
    out
}

fn join_rel_normalized(base: &Path, rel: &Path) -> PathBuf {
    if rel.is_absolute() {
        return normalize_path(rel);
    }
    let mut out = base.to_path_buf();
    for comp in rel.components() {
        if !matches!(comp, Component::CurDir) {
            out.push(comp.as_os_str());
        }
    }
    out
}

/// Try the O(1) direct no-op seal fast path before alias/toolchain/TOML work.
pub(crate) fn try_fast_path(inv: EligibleInvocation) -> FastPathProbe {
    let run_normal = |inv, pre_verified_digest, shadow_would_skip, existing_seal_path| {
        FastPathProbe::RunNormal(Box::new(NormalRunState {
            inv,
            pre_verified_digest,
            shadow_would_skip,
            existing_seal_path,
        }))
    };

    let Some(seal_path) = locate_seal_path(&inv) else {
        noop_trace("miss: no seal file located");
        return run_normal(inv, None, false, None);
    };
    let Ok(bytes) = read_capped(&seal_path, MAX_SEAL_FILE_BYTES) else {
        noop_trace(format!("miss: failed to read seal {}", seal_path.display()));
        return run_normal(inv, None, false, None);
    };
    let Some(seal) = NoopSeal::decode(&bytes) else {
        noop_trace(format!("miss: seal decode/checksum failed {}", seal_path.display()));
        return run_normal(inv, None, false, Some(seal_path));
    };

    if seal.key != inv.key
        || seal.env_digest != inv.env_digest
        || seal.forge_exe_id != inv.forge_exe_id
        || seal.cwd != inv.cwd
        || seal.raw_argv != inv.raw_argv
        || seal.seal_path != seal_path
    {
        noop_trace("miss: seal header mismatch");
        return run_normal(inv, None, false, Some(seal_path));
    }

    let now = SystemTime::now();
    let now_secs = now.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if now_secs < seal.created_unix_secs || now_secs - seal.created_unix_secs > SEAL_TTL.as_secs() {
        noop_trace("miss: seal TTL expired");
        return run_normal(inv, None, false, Some(seal_path));
    }
    if !verify_extra_env(&seal.extra_env_checks) {
        noop_trace("miss: extra env dep changed");
        return run_normal(inv, None, false, Some(seal_path));
    }
    let Some(_locks) = try_lock_cargo_locks(&seal.lock_paths) else {
        noop_trace("miss: cargo build-dir lock busy or missing");
        return run_normal(inv, None, false, Some(seal_path));
    };
    if !verify_entries(&seal.entries, now) {
        if noop_trace_enabled()
            && let Some(e) = seal.entries.iter().find(|e| !verify_one(e, now))
        {
            noop_trace(format!("miss: entry failed verification: {} (expected {:?})", e.path.display(), e.expect));
        }
        return run_normal(inv, None, false, Some(seal_path));
    }

    if seal.pending {
        noop_trace("pending seal verified cleanly before Cargo; promoting on post-run match");
        return run_normal(inv, Some(seal.state_digest()), false, Some(seal_path));
    }
    match inv.mode {
        Mode::Enforce => {
            emit_replay_output(&inv, &seal);
            FastPathProbe::HitExitZero
        }
        Mode::Shadow => run_normal(inv, Some(seal.state_digest()), true, Some(seal_path)),
        Mode::Off => unreachable!(),
    }
}

fn pointer_path(forge_home: &Path, key_hex: &str) -> PathBuf {
    forge_home.join("cache").join(NOOP_INDEX_DIR).join(format!("{key_hex}.ptr"))
}

fn locate_seal_path(inv: &EligibleInvocation) -> Option<PathBuf> {
    let ptr = pointer_path(&store::forge_home(), &inv.key_hex);
    if let Ok(bytes) = read_capped(&ptr, MAX_PTR_FILE_BYTES)
        && let Some(path) = decode_os_bytes(&bytes).map(PathBuf::from)
        && path.is_file()
    {
        return Some(path);
    }
    let profile_dir = match inv.profile_arg.as_deref() {
        Some("dev" | "test") => "debug",
        Some("release" | "bench") => "release",
        Some(other) => other,
        None if inv.release => "release",
        None => "debug",
    };
    let candidate = inv
        .cwd
        .join("target")
        .join(profile_dir)
        .join(NOOP_DIR_NAME)
        .join(format!("{}.seal", inv.key_hex));
    candidate.is_file().then_some(candidate)
}

fn verify_extra_env(checks: &[(String, Option<Vec<u8>>)]) -> bool {
    checks
        .iter()
        .all(|(name, expected)| &std::env::var_os(name).map(|v| encode_os_bytes(&v)) == expected)
}

struct LockGuard(Vec<File>);

impl Drop for LockGuard {
    fn drop(&mut self) {
        for f in &self.0 {
            let _ = f.unlock();
        }
    }
}

/// Non-blocking exclusive `try_lock` on Cargo's build-dir locks; fails closed on any error.
fn try_lock_cargo_locks(paths: &[PathBuf]) -> Option<LockGuard> {
    let mut guard = LockGuard(Vec::with_capacity(paths.len()));
    for path in paths {
        let file = File::options().read(true).write(true).open(path).ok()?;
        file.try_lock().ok()?;
        guard.0.push(file);
    }
    Some(guard)
}

fn verify_one(entry: &WatchedEntry, now: SystemTime) -> bool {
    match entry.expect {
        EntryExpect::Absent => {
            matches!(fs::symlink_metadata(&entry.path), Err(e) if e.kind() == io::ErrorKind::NotFound)
        }
        EntryExpect::Present(expected) | EntryExpect::PresentUplift(expected) => {
            FileIdentity::from_path(&entry.path).is_some_and(|id| id == expected && id.settled(now))
        }
        EntryExpect::PresentDir(expected) => matches!(
            FileIdentity::dir_from_path(&entry.path),
            DirIdentity::Dir(Some(id)) if id == expected && id.settled(now)
        ),
    }
}

fn verify_slice(slice: &[WatchedEntry], now: SystemTime, failed: &AtomicBool) {
    for entry in slice {
        if failed.load(Ordering::Relaxed) {
            return;
        }
        if !verify_one(entry, now) {
            failed.store(true, Ordering::Relaxed);
            return;
        }
    }
}

pub(crate) fn verify_entries(entries: &[WatchedEntry], now: SystemTime) -> bool {
    if entries.len() < PARALLEL_THRESHOLD {
        return entries.iter().all(|e| verify_one(e, now));
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(PARALLEL_MAX_THREADS)
        .min(entries.len() / PARALLEL_MIN_PER_THREAD)
        .max(1);
    if threads <= 1 {
        return entries.iter().all(|e| verify_one(e, now));
    }

    let failed = AtomicBool::new(false);
    let chunk = entries.len().div_ceil(threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for slice in entries.chunks(chunk) {
            let failed = &failed;
            match std::thread::Builder::new().spawn_scoped(s, move || verify_slice(slice, now, failed)) {
                Ok(h) => handles.push(h),
                Err(_) => verify_slice(slice, now, failed),
            }
        }
        for h in handles {
            if h.join().is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        }
    });
    !failed.load(Ordering::Relaxed)
}

fn should_use_color(cli_color: Option<ColorChoice>, config_color: ColorChoice) -> bool {
    use std::io::IsTerminal;
    let choice = cli_color
        .or_else(|| std::env::var("CARGO_TERM_COLOR").ok().and_then(|v| ColorChoice::parse(v.trim())))
        .unwrap_or(config_color);
    match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => {
            if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
                return false;
            }
            if std::env::var_os("CLICOLOR_FORCE").is_some_and(|v| !v.is_empty() && v != "0") {
                return true;
            }
            if std::env::var_os("CLICOLOR").is_some_and(|v| v == "0") {
                return false;
            }
            match std::env::var_os("TERM") {
                Some(t) if t == "dumb" => false,
                #[cfg(unix)]
                None => false,
                _ => io::stderr().is_terminal(),
            }
        }
    }
}

fn format_finished_line(profile_name: &str, profile_desc: &str, elapsed: Duration, color: bool) -> String {
    let secs = elapsed.as_secs_f64();
    if color {
        format!("\x1b[1m\x1b[92m    Finished\x1b[0m `{profile_name}` profile [{profile_desc}] target(s) in {secs:.2}s\n")
    } else {
        format!("    Finished `{profile_name}` profile [{profile_desc}] target(s) in {secs:.2}s\n")
    }
}

fn emit_replay_output(inv: &EligibleInvocation, seal: &NoopSeal) {
    let mut err = io::stderr().lock();
    for line in &seal.replay_notes {
        let _ = writeln!(err, "{line}");
    }
    if !(inv.quiet || env_cargo_bool_true("CARGO_TERM_QUIET") || seal.term_quiet) {
        let color = should_use_color(inv.color, seal.term_color);
        let finished = format_finished_line(&seal.profile_name, &seal.profile_desc, inv.started.elapsed(), color);
        let _ = err.write_all(finished.as_bytes());
    }
}

fn write_all_retry_eintr(out: &mut impl Write, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        match out.write(buf) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "failed to write whole buffer")),
            Ok(n) => buf = &buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn forward_best_effort(out: &mut impl Write, closed: &mut bool, buf: &[u8]) {
    if !*closed
        && let Err(e) = write_all_retry_eintr(out, buf).and_then(|()| out.flush())
        && e.kind() == io::ErrorKind::BrokenPipe
    {
        *closed = true;
    }
}

/// Stream Cargo's stderr to our stderr while capturing up to `MAX_CAPTURED_STDERR_BYTES`.
pub(crate) fn tee_stderr<R: io::Read>(
    mut reader: R,
    captured: &mut Vec<u8>,
    truncated: &mut bool,
) -> io::Result<()> {
    let (mut buf, mut stderr, mut stderr_closed) = ([0u8; 4096], io::stderr(), false);
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let chunk = &buf[..n];
        forward_best_effort(&mut stderr, &mut stderr_closed, chunk);
        if !*truncated {
            let remaining = MAX_CAPTURED_STDERR_BYTES.saturating_sub(captured.len());
            if chunk.len() <= remaining {
                captured.extend_from_slice(chunk);
            } else {
                captured.extend_from_slice(&chunk[..remaining]);
                *truncated = true;
            }
        }
    }
    Ok(())
}

fn strip_ansi_csi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b && bytes.get(i + 1) == Some(&b'[') {
            i += 2;
            while i < bytes.len() {
                let b = bytes[i];
                i += 1;
                if (0x40..=0x7e).contains(&b) {
                    break;
                }
            }
            continue;
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Accept only silence or a single standard `Finished ... target(s) in ...` line; reject warnings.
pub(crate) fn cargo_stderr_is_clean_noop(raw: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(raw).map_err(|_| "cargo stderr was non-utf8".to_string())?;
    let stripped = strip_ansi_csi(text);
    let mut finished_count = 0usize;
    for raw_line in stripped.split('\n') {
        let visible = if let Some((before, last)) = raw_line.rsplit_once('\r') {
            for seg in before.split('\r') {
                let s = seg.trim();
                if s.contains("warning:") || s.contains("error:") || s.contains("note:") {
                    return Err(format!("cargo stderr had diagnostic before CR: {s}"));
                }
            }
            last
        } else {
            raw_line
        };
        let trimmed = visible.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("Finished ") && trimmed.contains(" target(s) in ") {
            finished_count += 1;
            if finished_count > 1 {
                return Err("cargo stderr had multiple Finished lines".into());
            }
            continue;
        }
        return Err(format!("cargo stderr had extra line: {trimmed}"));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct CapturedArtifact {
    pub fresh: bool,
    pub package_id: String,
    pub manifest_path: PathBuf,
    pub target_kinds: Vec<String>,
    pub target_name: String,
    pub profile_test: bool,
    pub filenames: Vec<PathBuf>,
    pub executable: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub(crate) struct CapturedBuildScript {
    pub package_id: String,
    pub out_dir: PathBuf,
}

#[derive(Default, Debug)]
pub(crate) struct CargoJsonCapture {
    pub artifacts: Vec<CapturedArtifact>,
    pub build_scripts: Vec<CapturedBuildScript>,
    pub build_finished_success: Option<bool>,
    pub saw_compiler_message: bool,
}

fn json_str_iter(v: Option<&serde_json::Value>) -> impl Iterator<Item = &str> {
    v.and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
}

impl CargoJsonCapture {
    /// Drain Cargo's JSON stdout without leaking Cargo JSON; pass through non-JSON lines unchanged.
    pub(crate) fn read_stream<R: io::Read>(&mut self, reader: R) -> io::Result<()> {
        let (mut buf, mut line, mut stdout, mut stdout_closed) =
            (BufReader::new(reader), Vec::new(), io::stdout(), false);
        loop {
            line.clear();
            match buf.read_until(b'\n', &mut line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
            if let Ok(text) = std::str::from_utf8(&line) {
                let trimmed = text.trim_end_matches(['\r', '\n']);
                if trimmed.starts_with('{')
                    && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
                    && let Some(reason) = val.get("reason").and_then(serde_json::Value::as_str)
                {
                    self.consume_message(reason, &val);
                    continue;
                }
            }
            forward_best_effort(&mut stdout, &mut stdout_closed, &line);
        }
        Ok(())
    }

    fn consume_message(&mut self, reason: &str, val: &serde_json::Value) {
        fn str_field<'a>(v: &'a serde_json::Value, k: &str) -> Option<&'a str> {
            v.get(k).and_then(serde_json::Value::as_str)
        }
        match reason {
            "compiler-artifact" => {
                let (Some(fresh), Some(package_id), Some(manifest_path)) = (
                    val.get("fresh").and_then(serde_json::Value::as_bool),
                    str_field(val, "package_id"),
                    str_field(val, "manifest_path"),
                ) else {
                    return;
                };
                let target = val.get("target");
                self.artifacts.push(CapturedArtifact {
                    fresh,
                    package_id: package_id.to_string(),
                    manifest_path: PathBuf::from(manifest_path),
                    target_kinds: json_str_iter(target.and_then(|t| t.get("kind")))
                        .map(str::to_owned)
                        .collect(),
                    target_name: target.and_then(|t| str_field(t, "name")).unwrap_or("").to_string(),
                    profile_test: val
                        .get("profile")
                        .and_then(|p| p.get("test"))
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false),
                    filenames: json_str_iter(val.get("filenames")).map(PathBuf::from).collect(),
                    executable: str_field(val, "executable").map(PathBuf::from),
                });
            }
            "build-script-executed" => {
                if let (Some(package_id), Some(out_dir)) = (str_field(val, "package_id"), str_field(val, "out_dir")) {
                    self.build_scripts.push(CapturedBuildScript {
                        package_id: package_id.to_string(),
                        out_dir: PathBuf::from(out_dir),
                    });
                }
            }
            "build-finished" => {
                self.build_finished_success = val.get("success").and_then(serde_json::Value::as_bool);
            }
            "compiler-message" => self.saw_compiler_message = true,
            _ => {}
        }
    }
}

/// Context supplied by `front::run_cargo_traced` after Cargo finishes.
pub(crate) struct SealContext<'a> {
    pub state: &'a NormalRunState,
    pub run_started: SystemTime,
    pub cargo_success: bool,
    pub capture: &'a CargoJsonCapture,
    pub captured_stderr: &'a [u8],
    pub stderr_truncated: bool,
    pub session_log: &'a str,
    pub cwd: &'a Path,
    pub project_dir: &'a Path,
    pub ws_root: Option<&'a Path>,
    pub build_dir: Option<&'a Path>,
    pub profile_name: &'a str,
    pub profile_dir_name: &'a str,
    pub profile_desc: String,
    pub targets: &'a [String],
    pub config_overrides: &'a [String],
    pub rustc_path: &'a Path,
    pub cargo_path: &'a Path,
    pub rustdoc_path: &'a Path,
    pub sysroot: &'a Path,
    pub host_target: &'a str,
    pub plugin_path: Option<&'a Path>,
    pub store_root: &'a Path,
    pub rustc_id: &'a str,
    pub backend_id: Option<&'a str>,
    pub eager_note: Option<&'a Path>,
    pub linker_env: Option<&'a str>,
    pub replay_notes: Vec<String>,
}

/// Complete post-run shadow comparison and seal update (`pending` / `active`).
pub(crate) fn finalize_after_cargo(ctx: &SealContext<'_>) {
    let cargo_noop_reason = check_cargo_was_noop(ctx);
    let cargo_was_noop = cargo_noop_reason.is_none();

    if ctx.state.inv.mode == Mode::Shadow && ctx.state.shadow_would_skip && !cargo_was_noop {
        let reason = cargo_noop_reason.as_deref().unwrap_or("unknown");
        log_shadow_disagreement(&store::forge_home(), ctx.cwd, &ctx.state.inv.raw_argv, reason);
    }

    let remove_stale = || {
        if let Some(old) = &ctx.state.existing_seal_path {
            let _ = fs::remove_file(old);
        }
    };
    if let Some(reason) = cargo_noop_reason {
        noop_trace(format!("not noop: {reason}"));
        remove_stale();
        return;
    }

    let mut seal = match build_seal(ctx) {
        Ok(seal) => seal,
        Err(why) => {
            noop_trace(format!("skip: {why}"));
            remove_stale();
            return;
        }
    };

    // Promote pending -> active only when pre-run and post-run state digests match (`I_pre == I_post`).
    seal.pending = ctx.state.pre_verified_digest != Some(seal.state_digest());
    noop_trace(if seal.pending {
        format!("wrote pending seal ({} entries, pre_verified={})", seal.entries.len(), ctx.state.pre_verified_digest.is_some())
    } else {
        format!("promoted active seal ({} entries)", seal.entries.len())
    });
    write_seal_atomic(&seal, &ctx.state.inv.key_hex);
}

fn check_cargo_was_noop(ctx: &SealContext<'_>) -> Option<String> {
    if !ctx.cargo_success {
        return Some("cargo exited non-zero".into());
    }
    if ctx.capture.build_finished_success == Some(false) {
        return Some("cargo build-finished reported success=false".into());
    }
    if ctx.capture.saw_compiler_message {
        return Some("cargo emitted compiler-message".into());
    }
    if ctx.stderr_truncated {
        return Some("cargo stderr exceeded capture cap".into());
    }
    if let Err(why) = cargo_stderr_is_clean_noop(ctx.captured_stderr) {
        return Some(why);
    }
    if ctx.capture.artifacts.is_empty() {
        return Some("no compiler-artifact messages".into());
    }
    if !ctx.session_log.is_empty() {
        return Some("wrapper session log non-empty".into());
    }
    if let Some(dirty) = ctx.capture.artifacts.iter().find(|a| !a.fresh) {
        return Some(format!("artifact not fresh: {} ({})", dirty.target_name, dirty.package_id));
    }
    for bs in &ctx.capture.build_scripts {
        let Some(paths) = resolve_build_script_paths(&bs.out_dir) else {
            return Some(format!("unrecognized build script out_dir: {}", bs.out_dir.display()));
        };
        for (label, path, settled_msg) in [
            ("invoked.timestamp", &paths.invoked_ts, "build script ran during build"),
            ("output", &paths.output, "build script output updated during build"),
        ] {
            let Some(id) = FileIdentity::from_path(path) else {
                return Some(format!("missing build script {label}: {}", path.display()));
            };
            if !id.settled(ctx.run_started) {
                return Some(format!("{settled_msg}: {}", bs.package_id));
            }
        }
    }
    None
}

struct SealBuilder {
    run_started: SystemTime,
    entries: BTreeMap<PathBuf, EntryExpect>,
    extra_env_names: BTreeSet<String>,
    fs_ok_cache: HashMap<u64, bool>,
    failed: Option<String>,
}

impl SealBuilder {
    fn new(run_started: SystemTime) -> Self {
        Self {
            run_started,
            entries: BTreeMap::new(),
            extra_env_names: BTreeSet::new(),
            fs_ok_cache: HashMap::new(),
            failed: None,
        }
    }

    fn fail(&mut self, msg: impl Into<String>) {
        if self.failed.is_none() {
            self.failed = Some(msg.into());
        }
    }

    fn is_present(&self, path: &Path) -> bool {
        matches!(self.entries.get(path), Some(EntryExpect::Present(_)))
    }

    fn insert(&mut self, path: PathBuf, expect: EntryExpect) {
        if self.failed.is_some() {
            return;
        }
        if self.entries.len() >= MAX_SEAL_ENTRIES {
            return self.fail("entry limit exceeded");
        }
        match self.entries.get(&path) {
            Some(prev) if prev == &expect => {}
            Some(_) => self.fail(format!("conflicting expectations for {}", path.display())),
            None => {
                self.entries.insert(path, expect);
            }
        }
    }

    fn check_fs(&mut self, path: &Path, dev: u64) -> bool {
        *self.fs_ok_cache.entry(dev).or_insert_with(|| is_identity_capable_fs(path))
    }

    fn record_file(&mut self, path: &Path, uplift: bool) {
        if self.failed.is_some() {
            return;
        }
        let Some(id) = FileIdentity::from_path(path) else {
            return self.fail(format!("missing/unidentifiable file {}", path.display()));
        };
        if !uplift && !id.settled(self.run_started) {
            return self.fail(format!("unsettled file {}", path.display()));
        }
        if !self.check_fs(path, id.dev) {
            return self.fail(format!("unsupported fs for {}", path.display()));
        }
        let expect = if uplift { EntryExpect::PresentUplift(id) } else { EntryExpect::Present(id) };
        self.insert(path.to_path_buf(), expect);
    }

    fn record_required_file(&mut self, path: &Path) {
        self.record_file(path, false);
    }

    fn record_file_or_absent(&mut self, path: &Path) {
        if self.failed.is_some() {
            return;
        }
        match fs::symlink_metadata(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => self.insert(path.to_path_buf(), EntryExpect::Absent),
            Ok(md) if md.is_dir() => self.record_dir(path, true),
            Ok(_) => self.record_required_file(path),
            Err(e) => self.fail(format!("metadata error on {}: {e}", path.display())),
        }
    }

    fn record_dir(&mut self, path: &Path, allow_absent: bool) {
        if self.failed.is_some() {
            return;
        }
        match FileIdentity::dir_from_path(path) {
            DirIdentity::Dir(Some(id)) if id.settled(self.run_started) && self.check_fs(path, id.dev) => {
                self.insert(path.to_path_buf(), EntryExpect::PresentDir(id));
            }
            DirIdentity::NotFound if allow_absent => self.insert(path.to_path_buf(), EntryExpect::Absent),
            other => self.fail(format!("dir {:?} on {}", other, path.display())),
        }
    }

    fn record_dir_and_immediate_subdirs(&mut self, dir: &Path) {
        self.record_dir(dir, true);
        if self.failed.is_some() || !matches!(self.entries.get(dir), Some(EntryExpect::PresentDir(_))) {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            return self.fail(format!("read_dir failed on {}", dir.display()));
        };
        for entry in rd {
            let Ok(entry) = entry else {
                return self.fail(format!("read_dir entry error in {}", dir.display()));
            };
            let Ok(ft) = entry.file_type() else {
                return self.fail(format!("file_type error in {}", dir.display()));
            };
            if ft.is_dir() {
                self.record_dir(&entry.path(), false);
            }
        }
    }

    fn parse_toml(&mut self, path: &Path) -> Option<toml_edit::Document<String>> {
        let text = fs::read_to_string(path).inspect_err(|e| self.fail(format!("read {} failed: {e}", path.display()))).ok()?;
        toml_edit::Document::parse(text).inspect_err(|e| self.fail(format!("parse {} failed: {e}", path.display()))).ok()
    }

    fn parse_json(&mut self, path: &Path) -> Option<serde_json::Value> {
        let text = fs::read_to_string(path).inspect_err(|e| self.fail(format!("read {} failed: {e}", path.display()))).ok()?;
        serde_json::from_str(&text).inspect_err(|e| self.fail(format!("parse {} failed: {e}", path.display()))).ok()
    }

    fn note_env_dep(&mut self, var: &str) {
        if var != FORGE_FAST_NOOP_ENV && var != "FORGE_TRACE" && ENV_DENYLIST.contains(&var) {
            self.extra_env_names.insert(var.to_string());
        }
    }
}

fn build_seal(ctx: &SealContext<'_>) -> Result<NoopSeal, String> {
    let build_dir = ctx.build_dir.ok_or("build_dir unresolved")?;
    let primary_profile_dir = ctx
        .targets
        .first()
        .map_or_else(|| build_dir.join(ctx.profile_dir_name), |t| build_dir.join(t).join(ctx.profile_dir_name));
    if !primary_profile_dir.is_dir() {
        return Err(format!("primary_profile_dir missing: {}", primary_profile_dir.display()));
    }

    let mut b = SealBuilder::new(ctx.run_started);
    let (forge_home, cargo_home, rustup_home) =
        (store::forge_home(), crate::audit::cargo_home(), crate::front::rustup_home());

    // 1–2. Forge binary and toolchain files, sysroot rustlib dirs, rustup & toolchain overrides.
    b.record_required_file(&ctx.state.inv.forge_exe);
    b.record_required_file(ctx.rustc_path);
    b.record_required_file(ctx.cargo_path);
    b.record_file_or_absent(ctx.rustdoc_path);
    if let Some(plugin) = ctx.plugin_path {
        b.record_required_file(plugin);
        b.record_file_or_absent(&crate::front::version_marker(plugin));
    } else {
        b.record_file_or_absent(&forge_home.join("backend").join(crate::front::PLUGIN));
    }
    if !ctx.sysroot.as_os_str().is_empty() {
        let sys_targets: BTreeSet<&str> = std::iter::once(ctx.host_target)
            .chain(ctx.targets.iter().map(String::as_str))
            .collect();
        for t in sys_targets {
            b.record_dir(&ctx.sysroot.join("lib").join("rustlib").join(t).join("lib"), true);
        }
    }
    b.record_file_or_absent(&rustup_home.join("settings.toml"));
    record_ancestor_files(&mut b, ctx.cwd, &["rust-toolchain", "rust-toolchain.toml"]);
    if ctx.project_dir != ctx.cwd {
        record_ancestor_files(&mut b, ctx.project_dir, &["rust-toolchain", "rust-toolchain.toml"]);
    }

    // 3. Cargo config chain, --config overrides, and included files.
    let mut config_patch_manifests = Vec::new();
    let term_cfg = record_cargo_configs(
        &mut b,
        ctx.cwd,
        ctx.project_dir,
        &cargo_home,
        ctx.config_overrides,
        &mut config_patch_manifests,
    )
    .ok_or_else(|| b.failed.clone().unwrap_or_else(|| "cargo config scan failed".into()))?;
    if term_cfg.verbose {
        return Err("term.verbose=true".into());
    }

    // 4. Workspace, ancestor Cargo.toml sentinels, and recursive path-dep manifests.
    record_ancestor_files(&mut b, ctx.cwd, &["Cargo.toml"]);
    if ctx.project_dir != ctx.cwd {
        record_ancestor_files(&mut b, ctx.project_dir, &["Cargo.toml"]);
    }
    if let Some(ws) = ctx.ws_root.filter(|&ws| ws != ctx.cwd && ws != ctx.project_dir) {
        record_ancestor_files(&mut b, ws, &["Cargo.toml"]);
    }

    let (mut seen_manifests, mut manifest_budget, mut manifests_to_walk) =
        (HashSet::new(), MAX_PATH_DEP_MANIFESTS, Vec::new());
    if let Some(ws) = ctx.ws_root {
        let ws_manifest = ws.join("Cargo.toml");
        b.record_required_file(&ws_manifest);
        b.record_file_or_absent(&ws.join("Cargo.lock"));
        manifests_to_walk.push(ws_manifest);
        record_workspace_members(&mut b, ws, &mut manifests_to_walk);
    }
    let proj_manifest = ctx.project_dir.join("Cargo.toml");
    b.record_file_or_absent(&proj_manifest);
    b.record_file_or_absent(&ctx.project_dir.join("Cargo.lock"));
    manifests_to_walk.push(proj_manifest);
    for m in config_patch_manifests {
        b.record_file_or_absent(&m);
        manifests_to_walk.push(m);
    }
    for m in &manifests_to_walk {
        if b.is_present(m) {
            record_manifest_path_deps(&mut b, m, &mut seen_manifests, &mut manifest_budget);
        }
    }

    // 5–6. Forge state feeding Cargo env, plus registry/git directory sentinels.
    b.record_file_or_absent(&forge_home.join("config.toml"));
    if let Some(backend_id) = ctx.backend_id {
        b.record_file_or_absent(&host_log_path(ctx.store_root, ctx.rustc_id, backend_id));
    }
    b.record_dir(&ctx.store_root.join(store::STORE_VERSION).join("llvm-only"), true);
    if let Some(eager) = ctx.eager_note {
        b.record_file_or_absent(eager);
    }
    record_external_linker_shim(&mut b, ctx.linker_env);
    record_forge_cache_files(&mut b, &forge_home);
    b.record_dir_and_immediate_subdirs(&cargo_home.join("registry").join("src"));
    b.record_dir_and_immediate_subdirs(&cargo_home.join("git").join("checkouts"));

    let mut profile_dirs = vec![primary_profile_dir.clone()];
    for d in std::iter::once(build_dir.join(ctx.profile_dir_name))
        .chain(ctx.targets.iter().map(|t| build_dir.join(t).join(ctx.profile_dir_name)))
    {
        if !profile_dirs.contains(&d) && d.is_dir() {
            profile_dirs.push(d);
        }
    }
    for pdir in &profile_dirs {
        b.record_dir(&pdir.join("deps").join(".forge-host"), true);
    }

    let fp_index = FingerprintIndex::scan(&profile_dirs);
    let uplift_dirs = UpliftDirs::new(&profile_dirs);
    let (mut pkg_roots, mut seen_path_pkgs, mut dep_dir_budget) =
        (HashMap::new(), HashSet::new(), MAX_BUILD_SCRIPT_ENTRIES);

    // 7. Per-unit outputs, fingerprints, dep-info sources, and target auto-discovery dirs.
    for art in &ctx.capture.artifacts {
        if let Some(err) = b.failed.take() {
            return Err(err);
        }
        let is_path_pkg = classify_package(&art.package_id, &art.manifest_path, &cargo_home)?;
        if let Some(pkg_root) = art.manifest_path.parent() {
            pkg_roots.insert(art.package_id.clone(), pkg_root.to_path_buf());
            if is_path_pkg && seen_path_pkgs.insert(pkg_root.to_path_buf()) {
                b.record_required_file(&art.manifest_path);
                record_target_autodiscovery_dirs(&mut b, pkg_root);
                record_manifest_path_deps(&mut b, &art.manifest_path, &mut seen_manifests, &mut manifest_budget);
            }
        } else if is_path_pkg {
            return Err("path pkg missing manifest parent".into());
        }

        let is_custom_build = art.target_kinds.iter().any(|k| k == "custom-build");
        for f in art.filenames.iter().chain(art.executable.iter()) {
            record_output_and_siblings(&mut b, f, &uplift_dirs, is_custom_build);
        }

        let matched = fp_index.match_artifact(art);
        if matched.is_empty() {
            return Err(format!("fingerprint not found for {} ({})", art.target_name, art.package_id));
        }
        for unit in matched {
            if !unit.fine_grained {
                record_classic_unit_backing(&mut b, unit, art, &uplift_dirs);
                if let Some(err) = b.failed.take() {
                    return Err(err);
                }
            }
            record_fingerprint_unit(
                &mut b,
                unit,
                is_path_pkg,
                art.manifest_path.parent(),
                build_dir,
                ctx.ws_root,
                &mut dep_dir_budget,
            )
            .ok_or_else(|| b.failed.clone().unwrap_or_else(|| format!("fp unit failed for {}", unit.stem)))?;
        }
    }

    // 8. Build scripts (RunCustomBuild).
    let mut build_script_entry_budget = MAX_BUILD_SCRIPT_ENTRIES;
    for bs in &ctx.capture.build_scripts {
        if let Some(err) = b.failed.take() {
            return Err(err);
        }
        let pkg_root = pkg_roots.get(&bs.package_id).map(PathBuf::as_path);
        let is_path_pkg = match pkg_root {
            Some(r) => classify_package(&bs.package_id, &r.join("Cargo.toml"), &cargo_home)?,
            None => false,
        };
        record_build_script(&mut b, bs, pkg_root, is_path_pkg, &mut build_script_entry_budget)
            .ok_or_else(|| b.failed.clone().unwrap_or_else(|| format!("build script failed for {}", bs.package_id)))?;
    }

    if let Some(err) = b.failed.take() {
        return Err(err);
    }

    let mut lock_paths = Vec::new();
    for p in profile_dirs
        .iter()
        .flat_map(|d| [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"].into_iter().map(move |n| d.join(n)))
        .chain(std::iter::once(build_dir.join(".cargo-lock")))
    {
        if p.is_file() && !lock_paths.contains(&p) {
            lock_paths.push(p);
        }
    }

    Ok(NoopSeal {
        pending: true,
        term_quiet: term_cfg.quiet,
        term_color: term_cfg.color,
        created_unix_secs: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        key: ctx.state.inv.key,
        env_digest: ctx.state.inv.env_digest,
        forge_exe_id: ctx.state.inv.forge_exe_id,
        cwd: ctx.state.inv.cwd.clone(),
        seal_path: primary_profile_dir.join(NOOP_DIR_NAME).join(format!("{}.seal", ctx.state.inv.key_hex)),
        profile_name: ctx.profile_name.to_string(),
        profile_desc: ctx.profile_desc.clone(),
        raw_argv: ctx.state.inv.raw_argv.clone(),
        lock_paths,
        replay_notes: ctx.replay_notes.clone(),
        extra_env_checks: b
            .extra_env_names
            .into_iter()
            .map(|name| {
                let val = std::env::var_os(&name).map(|v| encode_os_bytes(&v));
                (name, val)
            })
            .collect(),
        entries: b
            .entries
            .into_iter()
            .map(|(path, expect)| WatchedEntry { path, expect })
            .collect(),
    })
}

fn host_log_path(store_root: &Path, rustc_id: &str, backend_id: &str) -> PathBuf {
    let mut h = Hasher::derive_key("forge store v2 host log");
    h.field(rustc_id);
    h.field(backend_id);
    store_root.join(store::STORE_VERSION).join("llvm-only").join(format!("host-log-{}", &h.hex()[..32]))
}

fn record_ancestor_files(b: &mut SealBuilder, start: &Path, names: &[&str]) {
    for dir in start.ancestors() {
        for name in names {
            b.record_file_or_absent(&dir.join(name));
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CargoTermConfig {
    quiet: bool,
    verbose: bool,
    color: ColorChoice,
}

impl Default for CargoTermConfig {
    fn default() -> Self {
        Self { quiet: false, verbose: false, color: ColorChoice::Auto }
    }
}

struct ConfigScan<'a> {
    term: CargoTermConfig,
    active_stack: HashSet<PathBuf>,
    processed: HashSet<PathBuf>,
    patch_manifests: &'a mut Vec<PathBuf>,
}

impl ConfigScan<'_> {
    fn visit_file(&mut self, b: &mut SealBuilder, path: &Path) -> Option<()> {
        b.record_file_or_absent(path);
        if b.failed.is_some() {
            return None;
        }
        if b.is_present(path) {
            self.process_file(b, path)?;
        }
        Some(())
    }

    fn process_file(&mut self, b: &mut SealBuilder, path: &Path) -> Option<()> {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !self.active_stack.insert(canon.clone()) {
            b.fail(format!("cycle in cargo config include {}", path.display()));
            return None;
        }
        if !self.processed.insert(canon.clone()) {
            // Already processed via symlink alias or diamond include.
            self.active_stack.remove(&canon);
            return Some(());
        }
        let result = self.process_file_inner(b, path);
        self.active_stack.remove(&canon);
        result
    }

    fn process_file_inner(&mut self, b: &mut SealBuilder, path: &Path) -> Option<()> {
        let doc = b.parse_toml(path)?;
        if let Some(inc) = doc.get("include") {
            let base = path.parent().unwrap_or(Path::new("."));
            let Some(items) = parse_config_includes(inc) else {
                b.fail(format!("unsupported cargo config include in {}", path.display()));
                return None;
            };
            for (rel, optional) in items {
                let inc_path = join_rel_normalized(base, Path::new(&rel));
                b.record_file_or_absent(&inc_path);
                if b.failed.is_some() {
                    return None;
                }
                match b.entries.get(&inc_path) {
                    Some(EntryExpect::Present(_)) => self.process_file(b, &inc_path)?,
                    Some(EntryExpect::Absent) if optional => {}
                    _ => {
                        b.fail(format!("missing required cargo config include {}", inc_path.display()));
                        return None;
                    }
                }
            }
        }
        apply_term_from_doc(&doc, &mut self.term);
        collect_patch_manifests_from_doc(&doc, config_patch_base_dir(path), self.patch_manifests);
        Some(())
    }
}

/// Record Cargo configs (ancestors, `CARGO_HOME`, `--config`, `include`s) and extract `term` + `[patch.*]`.
fn record_cargo_configs(
    b: &mut SealBuilder,
    cwd: &Path,
    project_dir: &Path,
    cargo_home: &Path,
    overrides: &[String],
    patch_manifests: &mut Vec<PathBuf>,
) -> Option<CargoTermConfig> {
    let mut raw_dirs: Vec<PathBuf> = cwd.ancestors().map(|d| d.join(".cargo")).collect();
    raw_dirs.push(cargo_home.to_path_buf());
    raw_dirs.reverse();
    if project_dir != cwd {
        raw_dirs.extend(project_dir.ancestors().map(|d| d.join(".cargo")));
    }

    // Deduplicate by canonical path, keeping highest-precedence position when CARGO_HOME aliases an ancestor.
    let mut seen_dirs = HashSet::new();
    let mut dirs: Vec<PathBuf> = raw_dirs
        .into_iter()
        .rev()
        .filter(|dir| seen_dirs.insert(fs::canonicalize(dir).unwrap_or_else(|_| dir.clone())))
        .collect();
    dirs.reverse();

    let mut scan = ConfigScan {
        term: CargoTermConfig::default(),
        active_stack: HashSet::new(),
        processed: HashSet::new(),
        patch_manifests,
    };
    for dir in &dirs {
        for name in ["config.toml", "config"] {
            scan.visit_file(b, &dir.join(name))?;
        }
    }
    for spec in overrides {
        let candidate = join_rel_normalized(cwd, Path::new(spec));
        if candidate.is_file() || !spec.contains('=') {
            scan.visit_file(b, &candidate)?;
        } else if let Ok(doc) = toml_edit::Document::parse(spec.clone()) {
            apply_term_from_doc(&doc, &mut scan.term);
            collect_patch_manifests_from_doc(&doc, cwd, scan.patch_manifests);
        }
    }
    Some(scan.term)
}

fn config_patch_base_dir(config_path: &Path) -> &Path {
    let parent = config_path.parent().unwrap_or(Path::new("."));
    if parent.file_name() == Some(OsStr::new(".cargo")) {
        parent.parent().unwrap_or(parent)
    } else {
        parent
    }
}

fn parse_config_includes(item: &toml_edit::Item) -> Option<Vec<(String, bool)>> {
    if let Some(s) = item.as_str() {
        return Some(vec![(s.to_string(), false)]);
    }
    if let Some(arr) = item.as_array() {
        return arr
            .iter()
            .map(|elem| {
                if let Some(s) = elem.as_str() {
                    Some((s.to_string(), false))
                } else {
                    let tbl = elem.as_inline_table()?;
                    Some((
                        tbl.get("path")?.as_str()?.to_string(),
                        tbl.get("optional").and_then(|v| v.as_bool()).unwrap_or(false),
                    ))
                }
            })
            .collect();
    }
    item.as_array_of_tables()?
        .iter()
        .map(|tbl| {
            Some((
                tbl.get("path")?.as_str()?.to_string(),
                tbl.get("optional").and_then(|v| v.as_bool()).unwrap_or(false),
            ))
        })
        .collect()
}

fn apply_term_from_doc(doc: &toml_edit::Document<String>, term: &mut CargoTermConfig) {
    let Some(t) = doc.get("term").and_then(|v| v.as_table_like()) else { return };
    if let Some(q) = t.get("quiet").and_then(|v| v.as_bool()) {
        term.quiet = q;
    }
    if let Some(v) = t.get("verbose").and_then(|v| v.as_bool()) {
        term.verbose = v;
    }
    if let Some(c) = t.get("color").and_then(|v| v.as_str()).and_then(ColorChoice::parse) {
        term.color = c;
    }
}

fn collect_patch_manifests_from_doc(doc: &toml_edit::Document<String>, base_dir: &Path, out: &mut Vec<PathBuf>) {
    if let Some(patch) = doc.get("patch").and_then(|p| p.as_table_like()) {
        for (_, registry) in patch.iter() {
            collect_dep_table_path_manifests(Some(registry), base_dir, out);
        }
    }
}

fn collect_dep_table_path_manifests(item: Option<&toml_edit::Item>, base_dir: &Path, out: &mut Vec<PathBuf>) {
    let Some(tbl) = item.and_then(|v| v.as_table_like()) else { return };
    for (_, dep) in tbl.iter() {
        if let Some(rel) = dep.get("path").and_then(|p| p.as_str()) {
            out.push(join_rel_normalized(base_dir, Path::new(rel)).join("Cargo.toml"));
        }
    }
}

/// Extract every `{ path = "..." }` dependency manifest across all Cargo dependency/patch/replace tables.
fn collect_all_path_dep_manifests(doc: &toml_edit::Document<String>, manifest_dir: &Path, out: &mut Vec<PathBuf>) {
    const DEP_SECTIONS: &[&str] = &[
        "dependencies", "dev-dependencies", "dev_dependencies", "build-dependencies", "build_dependencies",
    ];
    for section in DEP_SECTIONS {
        collect_dep_table_path_manifests(doc.get(section), manifest_dir, out);
    }
    if let Some(targets) = doc.get("target").and_then(|t| t.as_table_like()) {
        for (_, target_cfg) in targets.iter() {
            let Some(target_tbl) = target_cfg.as_table_like() else { continue };
            for section in DEP_SECTIONS {
                collect_dep_table_path_manifests(target_tbl.get(section), manifest_dir, out);
            }
        }
    }
    if let Some(ws_tbl) = doc.get("workspace").and_then(|w| w.as_table_like()) {
        collect_dep_table_path_manifests(ws_tbl.get("dependencies"), manifest_dir, out);
    }
    collect_dep_table_path_manifests(doc.get("replace"), manifest_dir, out);
    collect_patch_manifests_from_doc(doc, manifest_dir, out);
}

fn record_manifest_path_deps(
    b: &mut SealBuilder,
    manifest_path: &Path,
    seen: &mut HashSet<PathBuf>,
    budget: &mut usize,
) {
    if b.failed.is_some() {
        return;
    }
    let canon = fs::canonicalize(manifest_path).unwrap_or_else(|_| manifest_path.to_path_buf());
    if !seen.insert(canon) {
        return;
    }
    let Some(next) = budget.checked_sub(1) else {
        return b.fail("path dependency manifest limit exceeded");
    };
    *budget = next;
    let Some(doc) = b.parse_toml(manifest_path) else {
        return;
    };
    let Some(manifest_dir) = manifest_path.parent() else {
        return;
    };
    let mut path_deps = Vec::new();
    collect_all_path_dep_manifests(&doc, manifest_dir, &mut path_deps);
    for dep_manifest in path_deps {
        b.record_required_file(&dep_manifest);
        record_manifest_path_deps(b, &dep_manifest, seen, budget);
        if b.failed.is_some() {
            return;
        }
    }
}

fn record_workspace_members(b: &mut SealBuilder, ws_root: &Path, member_manifests: &mut Vec<PathBuf>) {
    let Some(doc) = b.parse_toml(&ws_root.join("Cargo.toml")) else {
        return;
    };
    let Some(members) = doc.get("workspace").and_then(|w| w.get("members")).and_then(|m| m.as_array()) else {
        return;
    };
    for pattern in members.iter().filter_map(|e| e.as_str()) {
        if pattern.contains(['*', '?', '[']) {
            if pattern.contains("**") {
                return b.fail("workspace glob ** unsupported");
            }
            let mut static_prefix = ws_root.to_path_buf();
            for comp in Path::new(pattern).components() {
                if comp.as_os_str().to_string_lossy().contains(['*', '?', '[']) {
                    break;
                }
                static_prefix.push(comp.as_os_str());
            }
            b.record_dir(&static_prefix, true);
            if let Ok(rd) = fs::read_dir(&static_prefix) {
                for entry in rd.flatten() {
                    if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                        let m = entry.path().join("Cargo.toml");
                        if m.is_file() {
                            b.record_required_file(&m);
                            member_manifests.push(m);
                        }
                    }
                }
            }
        } else {
            let m = join_rel_normalized(ws_root, Path::new(pattern)).join("Cargo.toml");
            b.record_file_or_absent(&m);
            member_manifests.push(m);
        }
    }
}

fn record_external_linker_shim(b: &mut SealBuilder, linker_env: Option<&str>) {
    if let Some(crate::wrapper::ForgeLinker::External { shim_dir, .. }) =
        linker_env.and_then(crate::wrapper::ForgeLinker::parse_env)
    {
        b.record_required_file(&shim_dir.join("ld"));
    }
}

fn record_forge_cache_files(b: &mut SealBuilder, forge_home: &Path) {
    let Ok(rd) = fs::read_dir(forge_home.join("cache")) else { return };
    for entry in rd.flatten() {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|s| s.starts_with("plugin-meta-") || s.starts_with("tool-version-"))
        {
            b.record_required_file(&entry.path());
        }
    }
}

fn manifest_is_under_cargo_home(manifest_path: &Path, cargo_home: &Path) -> bool {
    if let (Ok(canon_manifest), Ok(canon_home)) = (fs::canonicalize(manifest_path), fs::canonicalize(cargo_home)) {
        return canon_manifest.starts_with(&canon_home);
    }
    normalize_path(manifest_path).starts_with(normalize_path(cargo_home))
}

/// Returns `Ok(true)` for path packages, `Ok(false)` for `$CARGO_HOME` external packages,
/// and `Err` for vendored/non-`CARGO_HOME` external packages.
fn classify_package(package_id: &str, manifest_path: &Path, cargo_home: &Path) -> Result<bool, String> {
    if is_path_package(package_id, manifest_path, cargo_home) {
        return Ok(true);
    }
    if !manifest_is_under_cargo_home(manifest_path, cargo_home) {
        return Err(format!("vendored or non-CARGO_HOME external package: {package_id} ({})", manifest_path.display()));
    }
    Ok(false)
}

fn is_path_package(package_id: &str, manifest_path: &Path, cargo_home: &Path) -> bool {
    if package_id.starts_with("path+") {
        true
    } else if package_id.starts_with("registry+") || package_id.starts_with("git+") {
        false
    } else if package_id.contains("(path+") {
        true
    } else if package_id.contains("(registry+") || package_id.contains("(git+") {
        false
    } else {
        !manifest_is_under_cargo_home(manifest_path, &cargo_home.join("registry"))
            && !manifest_is_under_cargo_home(manifest_path, &cargo_home.join("git"))
    }
}

fn record_target_autodiscovery_dirs(b: &mut SealBuilder, pkg_root: &Path) {
    b.record_dir(pkg_root, false);
    b.record_dir(&pkg_root.join("src"), true);
    b.record_dir_and_immediate_subdirs(&pkg_root.join("src").join("bin"));
    b.record_dir_and_immediate_subdirs(&pkg_root.join("examples"));
    b.record_dir_and_immediate_subdirs(&pkg_root.join("tests"));
    b.record_dir_and_immediate_subdirs(&pkg_root.join("benches"));
}

struct UpliftDirs {
    paths: Vec<PathBuf>,
    ids: Vec<FileIdentity>,
}

impl UpliftDirs {
    fn new(profile_dirs: &[PathBuf]) -> Self {
        let mut paths = Vec::with_capacity(profile_dirs.len() * 2);
        let mut ids = Vec::with_capacity(profile_dirs.len() * 2);
        for pdir in profile_dirs {
            for candidate in [pdir.clone(), pdir.join("examples")] {
                if let DirIdentity::Dir(Some(id)) = FileIdentity::dir_from_path(&candidate) {
                    ids.push(id);
                }
                paths.push(candidate);
            }
        }
        Self { paths, ids }
    }

    fn is_uplift_path(&self, path: &Path) -> bool {
        let Some(parent) = path.parent() else { return false };
        self.paths.iter().any(|d| d == parent)
            || matches!(FileIdentity::dir_from_path(parent), DirIdentity::Dir(Some(pid)) if self.ids.iter().any(|id| id.same_file(&pid)))
    }
}

fn is_classic_custom_build_uplift(path: &Path, is_custom_build: bool) -> bool {
    is_custom_build && path.parent().and_then(Path::parent).and_then(Path::file_name) == Some(OsStr::new("build"))
}

fn record_output_and_siblings(b: &mut SealBuilder, artifact: &Path, uplift_dirs: &UpliftDirs, is_custom_build: bool) {
    let norm = normalize_path(artifact);
    let uplifted = uplift_dirs.is_uplift_path(&norm) || is_classic_custom_build_uplift(&norm, is_custom_build);
    record_output_and_siblings_with_uplift(b, &norm, uplifted);
}

fn record_output_and_siblings_with_uplift(b: &mut SealBuilder, artifact: &Path, uplifted: bool) {
    b.record_file(artifact, uplifted);
    for ext in ["d", "rmeta", "pdb"] {
        if (ext == "rmeta" && artifact.extension().and_then(OsStr::to_str) != Some("rlib"))
            || (ext == "pdb" && !cfg!(windows))
        {
            continue;
        }
        let sib = artifact.with_extension(ext);
        if sib != artifact && sib.is_file() {
            b.record_file(&sib, uplifted);
        }
    }
}

/// Record classic-layout backing artifacts under `deps/`/`examples/`/`build/` (fail closed if missing).
fn record_classic_unit_backing(
    b: &mut SealBuilder,
    unit: &IndexedFpUnit,
    art: &CapturedArtifact,
    uplift_dirs: &UpliftDirs,
) {
    let is_example = art.target_kinds.iter().any(|k| k == "example");
    let is_custom_build = art.target_kinds.iter().any(|k| k == "custom-build");
    let mut seen = HashSet::new();
    for path in art.executable.iter().chain(art.filenames.iter()) {
        let norm = normalize_path(path);
        if !seen.insert(norm.clone()) {
            continue;
        }
        let Some(name) = norm.file_name() else { continue };
        if uplift_dirs.is_uplift_path(&norm) {
            match candidate_backing_path(unit, name, is_example) {
                Some(backing) => record_output_and_siblings_with_uplift(b, &backing, false),
                None => return b.fail(format!("missing classic backing artifact for {}", norm.display())),
            }
        } else if is_classic_custom_build_uplift(&norm, is_custom_build) {
            match norm.parent().and_then(|p| classic_custom_build_backing_path(p, unit, &art.target_name)) {
                Some(backing) => record_output_and_siblings_with_uplift(b, &backing, false),
                None => return b.fail(format!("missing classic custom-build backing artifact for {}", norm.display())),
            }
        }
    }
}

fn classic_custom_build_backing_path(build_unit_dir: &Path, unit: &IndexedFpUnit, target_name: &str) -> Option<PathBuf> {
    let suffix = std::env::consts::EXE_SUFFIX;
    let underscored = target_name.replace('-', "_");
    [underscored.as_str(), target_name]
        .into_iter()
        .map(|n| build_unit_dir.join(format!("{n}-{}{suffix}", unit.unit_hash)))
        .find(|p| p.is_file())
}

#[derive(Clone, Debug)]
struct IndexedFpUnit {
    unit_hash: String,
    stem: String,
    fp_dir: PathBuf,
    out_dir: Option<PathBuf>,
    profile_dir: PathBuf,
    fine_grained: bool,
}

struct FingerprintIndex {
    by_hash: HashMap<String, Vec<IndexedFpUnit>>,
    by_pkg_stem: HashMap<(String, String), Vec<IndexedFpUnit>>,
}

impl FingerprintIndex {
    fn scan(profile_dirs: &[PathBuf]) -> Self {
        let (mut by_hash, mut by_pkg_stem): (
            HashMap<String, Vec<IndexedFpUnit>>,
            HashMap<(String, String), Vec<IndexedFpUnit>>,
        ) = (HashMap::new(), HashMap::new());
        let mut add_dir = |pkg: &str, hash: &str, fp_dir: PathBuf, out_dir: Option<PathBuf>, pdir: &Path, fg: bool| {
            for stem in fp_stems_in_dir(&fp_dir) {
                let unit = IndexedFpUnit {
                    unit_hash: hash.to_string(),
                    stem: stem.clone(),
                    fp_dir: fp_dir.clone(),
                    out_dir: out_dir.clone(),
                    profile_dir: pdir.to_path_buf(),
                    fine_grained: fg,
                };
                by_hash.entry(hash.to_string()).or_default().push(unit.clone());
                by_pkg_stem.entry((pkg.to_string(), stem)).or_default().push(unit);
            }
        };

        for pdir in profile_dirs {
            // Cargo 1.100 fine-grained layout: `<profile>/build/<pkg>/<hash>/fingerprint/`
            if let Ok(pkgs) = fs::read_dir(pdir.join("build")) {
                for pkg_entry in pkgs.flatten().filter(|e| e.path().is_dir()) {
                    let pkg_name = pkg_entry.file_name().to_string_lossy().into_owned();
                    let Ok(hashes) = fs::read_dir(pkg_entry.path()) else { continue };
                    for hash_entry in hashes.flatten() {
                        let hash_name = hash_entry.file_name().to_string_lossy().into_owned();
                        let hash_dir = hash_entry.path();
                        let fp_dir = hash_dir.join("fingerprint");
                        if is_hex16(&hash_name) && fp_dir.is_dir() {
                            let out_dir = hash_dir.join("out");
                            add_dir(&pkg_name, &hash_name, fp_dir, out_dir.is_dir().then_some(out_dir), pdir, true);
                        }
                    }
                }
            }
            // Classic layout: `<profile>/.fingerprint/<pkg>-<hash>/`
            if let Ok(fps) = fs::read_dir(pdir.join(".fingerprint")) {
                for entry in fps.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let fp_dir = entry.path();
                    if let Some((pkg_name, unit_hash)) = name.rsplit_once('-')
                        && is_hex16(unit_hash)
                        && fp_dir.is_dir()
                    {
                        add_dir(pkg_name, unit_hash, fp_dir, None, pdir, false);
                    }
                }
            }
        }
        Self { by_hash, by_pkg_stem }
    }

    fn match_artifact(&self, art: &CapturedArtifact) -> Vec<&IndexedFpUnit> {
        let expected_stem = expected_fp_stem(art);
        for f in &art.filenames {
            if let Some(hash) = extract_unit_hash_from_artifact_path(f)
                && let Some(units) = self.by_hash.get(&hash)
            {
                let matching: Vec<&IndexedFpUnit> = units
                    .iter()
                    .filter(|u| expected_stem.as_deref().is_none_or(|s| u.stem == s))
                    .collect();
                return if !matching.is_empty() { matching } else { units.iter().collect() };
            }
        }

        // Uplifted artifacts lack a hash in the filename; narrow by `(pkg, stem)` and backing identity.
        let (Some(pkg_name), Some(stem)) = (package_name_from_id(&art.package_id), expected_stem) else {
            return Vec::new();
        };
        let Some(candidates) = self.by_pkg_stem.get(&(pkg_name, stem)) else {
            return Vec::new();
        };
        if candidates.len() == 1 {
            return candidates.iter().collect();
        }
        let uplift = art.executable.as_deref().or_else(|| art.filenames.first().map(PathBuf::as_path));
        let is_example = art.target_kinds.iter().any(|k| k == "example");
        if let Some(uplift) = uplift
            && let Some(uplift_name) = uplift.file_name()
            && let Some(uplift_id) = FileIdentity::from_path(uplift)
        {
            let (mut exact, mut size_match) = (Vec::new(), Vec::new());
            for u in candidates {
                if let Some(bid) = candidate_backing_path(u, uplift_name, is_example).and_then(|p| FileIdentity::from_path(&p)) {
                    if bid.same_file(&uplift_id)
                        || (bid.len == uplift_id.len && bid.mtime == uplift_id.mtime && bid.mtime_nsec == uplift_id.mtime_nsec)
                    {
                        exact.push(u);
                    } else if bid.len == uplift_id.len {
                        size_match.push(u);
                    }
                }
            }
            if !exact.is_empty() {
                return exact;
            }
            if !size_match.is_empty() {
                return size_match;
            }
        }
        let with_out: Vec<&IndexedFpUnit> = candidates
            .iter()
            .filter(|u| {
                uplift
                    .and_then(Path::file_name)
                    .is_none_or(|name| candidate_backing_path(u, name, is_example).is_some_and(|p| p.is_file()))
            })
            .collect();
        if !with_out.is_empty() { with_out } else { candidates.iter().collect() }
    }
}

fn candidate_backing_path(u: &IndexedFpUnit, uplift_name: &OsStr, is_example: bool) -> Option<PathBuf> {
    let raw = uplift_name.to_string_lossy();
    let underscored = raw.replace('-', "_");
    if u.fine_grained {
        let out_dir = u.out_dir.as_ref()?;
        let direct = out_dir.join(uplift_name);
        if direct.is_file() {
            return Some(direct);
        }
        let alt = out_dir.join(&underscored);
        return alt.is_file().then_some(alt);
    }
    let dir = u.profile_dir.join(if is_example { "examples" } else { "deps" });
    let hashed = |name: &str| match name.rsplit_once('.') {
        Some((base, ext)) => format!("{base}-{}.{ext}", u.unit_hash),
        None => format!("{name}-{}", u.unit_hash),
    };
    let mut names = vec![OsString::from(hashed(&underscored))];
    if raw != underscored {
        names.push(OsString::from(hashed(&raw)));
    }
    names.push(uplift_name.to_os_string());
    if raw != underscored {
        names.push(OsString::from(&underscored));
    }
    names.into_iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

fn fp_stems_in_dir(fp_dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(fp_dir) else { return Vec::new() };
    rd.flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let stem = name.to_str()?.strip_suffix(".json")?;
            (!stem.starts_with("run-build-script-")).then(|| stem.to_string())
        })
        .collect()
}

fn expected_fp_stem(art: &CapturedArtifact) -> Option<String> {
    let kind = art.target_kinds.first()?.as_str();
    let prefix = match (art.profile_test, kind) {
        (false, "custom-build") => "build-script",
        (test, "lib" | "rlib" | "dylib" | "cdylib" | "staticlib" | "proc-macro") => if test { "test-lib" } else { "lib" },
        (test, "bin") => if test { "test-bin" } else { "bin" },
        (test, "example") => if test { "test-example" } else { "example" },
        (test, "test") => if test { "test-integration-test" } else { "integration-test" },
        (test, "bench") => if test { "test-bench" } else { "bench" },
        _ => return None,
    };
    Some(format!("{prefix}-{}", art.target_name))
}

fn extract_unit_hash_from_artifact_path(path: &Path) -> Option<String> {
    // Fine-grained: `.../build/<pkg>/<16hex>/out/<file>`
    if let Some(out_dir) = path.parent()
        && out_dir.file_name() == Some(OsStr::new("out"))
        && let Some(hash) = out_dir.parent().and_then(Path::file_name).and_then(OsStr::to_str)
        && is_hex16(hash)
    {
        return Some(hash.to_string());
    }
    // Classic custom-build uplift: `.../build/<pkg>-<16hex>/build-script-*`
    if let Some(unit_dir) = path.parent()
        && unit_dir.parent().and_then(Path::file_name) == Some(OsStr::new("build"))
        && let Some((_, hash)) = unit_dir.file_name().and_then(OsStr::to_str).and_then(|s| s.rsplit_once('-'))
        && is_hex16(hash)
    {
        return Some(hash.to_string());
    }
    // Classic: `.../deps/libfoo-<16hex>.rlib`
    let (_, hash) = path.file_stem()?.to_str()?.rsplit_once('-')?;
    is_hex16(hash).then(|| hash.to_string())
}

fn package_name_from_id(package_id: &str) -> Option<String> {
    if let Some((before, frag)) = package_id.rsplit_once('#') {
        if let Some((name, _)) = frag.split_once('@') {
            return Some(name.to_string());
        }
        if let Some(last) = before.rsplit('/').next().filter(|s| !s.is_empty()) {
            return Some(last.to_string());
        }
    }
    package_id.split_whitespace().next().map(str::to_owned)
}

fn record_fingerprint_unit(
    b: &mut SealBuilder,
    unit: &IndexedFpUnit,
    is_path_pkg: bool,
    pkg_root: Option<&Path>,
    build_dir: &Path,
    ws_root: Option<&Path>,
    dep_dir_budget: &mut usize,
) -> Option<()> {
    let hash_file = unit.fp_dir.join(&unit.stem);
    let json_file = unit.fp_dir.join(format!("{}.json", unit.stem));
    let dep_file = unit.fp_dir.join(format!("dep-{}", unit.stem));
    let output_file = unit.fp_dir.join(format!("output-{}", unit.stem));
    let invoked_ts = unit.fp_dir.join("invoked.timestamp");

    b.record_required_file(&hash_file);
    b.record_required_file(&json_file);
    b.record_file_or_absent(&dep_file);
    b.record_file_or_absent(&output_file);
    b.record_file_or_absent(&invoked_ts);
    if b.failed.is_some() {
        return None;
    }

    if b.is_present(&output_file) && output_cache_has_diagnostics(&output_file) != Some(false) {
        b.fail(format!("cached diagnostics or unreadable output cache {}", output_file.display()));
        return None;
    }

    if let Some(out_dir) = &unit.out_dir
        && let Ok(rd) = fs::read_dir(out_dir)
    {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if !s.ends_with(".rcgu.o") && !s.ends_with(".rcgu.obj") {
                    b.record_required_file(&p);
                }
            }
        }
        b.record_dir(&out_dir.join(".forge-host"), true);
    }

    let fp_val = b.parse_json(&json_file)?;
    for local in fp_val.get("local").and_then(serde_json::Value::as_array).into_iter().flatten() {
        if let Some(dep_rel) = local
            .get("CheckDepInfo")
            .and_then(|c| c.get("dep_info"))
            .and_then(serde_json::Value::as_str)
        {
            let dep_path = join_rel_normalized(build_dir, Path::new(dep_rel));
            b.record_required_file(&dep_path);
            if b.failed.is_some() {
                return None;
            }
            if is_path_pkg {
                let Some(pkg_root) = pkg_root else {
                    b.fail(format!("missing pkg_root for {}", unit.stem));
                    return None;
                };
                let dep_bytes = fs::read(&dep_path)
                    .inspect_err(|e| b.fail(format!("read dep-info {} failed: {e}", dep_path.display())))
                    .ok()?;
                let Some(parsed) = parse_cargo_dep_info(&dep_bytes, pkg_root, build_dir, ws_root) else {
                    b.fail(format!("parse dep-info {} failed", dep_path.display()));
                    return None;
                };
                for src_path in parsed.files {
                    // Dep-info sources must exist; fail closed rather than recording Absent.
                    match fs::metadata(&src_path) {
                        Ok(md) if md.is_dir() => {
                            if walk_tree_capped(b, &src_path, false, dep_dir_budget).is_none() {
                                b.fail(format!("dep-info dir walk failed on {}", src_path.display()));
                                return None;
                            }
                        }
                        Ok(_) => b.record_required_file(&src_path),
                        Err(e) => {
                            b.fail(format!("missing/unreadable dep-info source {}: {e}", src_path.display()));
                            return None;
                        }
                    }
                    if b.failed.is_some() {
                        return None;
                    }
                }
                for env_name in parsed.env_vars {
                    b.note_env_dep(&env_name);
                }
            }
        } else if local.get("Precalculated").is_some() {
            if is_path_pkg {
                b.fail(format!("path unit {} has Precalculated local fp", unit.stem));
                return None;
            }
        } else if let Some(env_obj) = local.get("RerunIfEnvChanged") {
            if let Some(var) = env_obj.get("var").and_then(serde_json::Value::as_str) {
                b.note_env_dep(var);
            }
        } else if local.get("RerunIfChanged").is_none() {
            b.fail(format!("unknown local fp variant in {}", json_file.display()));
            return None;
        }
    }

    Some(())
}

/// Returns `Some(true)` if `output-<stem>` has replayable diagnostics, `Some(false)` if clean, `None` on I/O error.
pub(crate) fn output_cache_has_diagnostics(path: &Path) -> Option<bool> {
    let text = fs::read_to_string(path).ok()?;
    Some(text.lines().map(str::trim).filter(|l| !l.is_empty()).any(|line| {
        serde_json::from_str::<serde_json::Value>(line)
            .ok()
            .and_then(|v| v.get("$message_type").and_then(serde_json::Value::as_str).map(|s| s == "unused_extern"))
            != Some(true)
    }))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ParsedDepInfo {
    pub files: Vec<PathBuf>,
    pub env_vars: Vec<String>,
}

/// Parse Cargo's binary `dep-*` file (classic v1 and checksum-extended `0xff 0x01`); fails closed on unknowns.
pub(crate) fn parse_cargo_dep_info(
    data: &[u8],
    pkg_root: &Path,
    build_root: &Path,
    ws_root: Option<&Path>,
) -> Option<ParsedDepInfo> {
    let mut r = Reader::new(data);
    if r.take_u32()? != 1 {
        return None;
    }
    let has_checksum_flags = r.peek_u8() == Some(0xff);
    if has_checksum_flags {
        let _ = r.take_u8()?;
        if r.take_u8()? != 1 {
            return None;
        }
    }

    let files = decode_vec(&mut r, MAX_SEAL_ENTRIES, |r| {
        let base = match r.take_u8()? {
            0 => pkg_root,
            1 => build_root,
            2 => ws_root?,
            _ => return None,
        };
        let rel_os = decode_os_bytes(r.take_bytes()?)?;
        if has_checksum_flags && r.take_u8()? != 0 {
            return None;
        }
        Some(join_rel_normalized(base, Path::new(&rel_os)))
    })?;

    let env_vars = decode_vec(&mut r, 4096, |r| {
        let k = r.take_string()?;
        match r.take_u8()? {
            0 => {}
            1 => {
                let _ = r.take_bytes()?;
            }
            _ => return None,
        }
        Some(k)
    })?;

    r.is_eof().then_some(ParsedDepInfo { files, env_vars })
}

struct BuildScriptPaths {
    fp_dir: PathBuf,
    output: PathBuf,
    stderr: PathBuf,
    root_output: PathBuf,
    invoked_ts: PathBuf,
}

fn resolve_build_script_paths(out_dir: &Path) -> Option<BuildScriptPaths> {
    let out_dir = normalize_path(out_dir);
    if out_dir.file_name() != Some(OsStr::new("out")) {
        return None;
    }
    let unit_dir = out_dir.parent()?;
    let (fp_dir, run_dir, output_name) = if unit_dir.join("fingerprint").is_dir() && unit_dir.join("run").is_dir() {
        (unit_dir.join("fingerprint"), unit_dir.join("run"), "stdout")
    } else {
        let pkg_hash = unit_dir.file_name()?;
        let build_parent = unit_dir.parent()?;
        if build_parent.file_name() != Some(OsStr::new("build")) {
            return None;
        }
        let classic_fp = build_parent.parent()?.join(".fingerprint").join(pkg_hash);
        if !classic_fp.is_dir() {
            return None;
        }
        (classic_fp, unit_dir.to_path_buf(), "output")
    };
    let run_ts = run_dir.join("invoked.timestamp");
    let invoked_ts = if run_ts.is_file() { run_ts } else { fp_dir.join("invoked.timestamp") };
    Some(BuildScriptPaths {
        output: run_dir.join(output_name),
        stderr: run_dir.join("stderr"),
        root_output: run_dir.join("root-output"),
        invoked_ts,
        fp_dir,
    })
}

fn build_script_has_warnings(output: &Path, stderr: &Path) -> Option<bool> {
    if fs::metadata(stderr).is_ok_and(|md| md.len() > 0) {
        return Some(true);
    }
    let text = fs::read_to_string(output).ok()?;
    Some(text.lines().any(|l| {
        l.starts_with("cargo:warning=") || l.starts_with("cargo::warning=") || l.starts_with("cargo::error=")
    }))
}

fn record_build_script(
    b: &mut SealBuilder,
    bs: &CapturedBuildScript,
    pkg_root: Option<&Path>,
    is_path_pkg: bool,
    budget: &mut usize,
) -> Option<()> {
    let Some(paths) = resolve_build_script_paths(&bs.out_dir) else {
        b.fail(format!("unrecognized build script out_dir {}", bs.out_dir.display()));
        return None;
    };
    // Cargo replays build-script warnings only for path packages.
    if is_path_pkg && build_script_has_warnings(&paths.output, &paths.stderr) != Some(false) {
        b.fail(format!("build script {} emitted warning/stderr or output unreadable", bs.package_id));
        return None;
    }

    b.record_required_file(&paths.output);
    b.record_required_file(&paths.root_output);
    b.record_required_file(&paths.invoked_ts);
    b.record_file_or_absent(&paths.stderr);
    b.record_dir(&paths.fp_dir, false);

    let rd = fs::read_dir(&paths.fp_dir)
        .inspect_err(|e| b.fail(format!("read_dir {} failed: {e}", paths.fp_dir.display())))
        .ok()?;
    let Some((hash_file, json_file)) = rd.flatten().find_map(|e| {
        let name = e.file_name();
        let s = name.to_str()?;
        let stem = s.strip_suffix(".json").filter(|_| s.starts_with("run-build-script-"))?;
        Some((paths.fp_dir.join(stem), e.path()))
    }) else {
        b.fail(format!("missing run-build-script-*.json in {}", paths.fp_dir.display()));
        return None;
    };
    b.record_required_file(&hash_file);
    b.record_required_file(&json_file);
    if b.failed.is_some() {
        return None;
    }

    let val = b.parse_json(&json_file)?;
    let Some(locals) = val.get("local").and_then(serde_json::Value::as_array) else {
        b.fail(format!("missing local array in {}", json_file.display()));
        return None;
    };

    for local in locals {
        if let Some(ric) = local.get("RerunIfChanged") {
            for item in ric.get("paths").and_then(serde_json::Value::as_array).into_iter().flatten() {
                let Some(raw) = item.as_str() else {
                    b.fail(format!("non-string rerun-if-changed path in {}", json_file.display()));
                    return None;
                };
                let raw = raw.trim_end_matches('\r');
                let is_abs = Path::new(raw).is_absolute();
                // Skip relative paths inside immutable `$CARGO_HOME`; still track absolute external paths.
                if !is_path_pkg && !is_abs {
                    continue;
                }
                let resolved = if is_abs {
                    normalize_path(Path::new(raw))
                } else {
                    let Some(root) = pkg_root else {
                        b.fail(format!("missing pkg_root for rerun-if-changed {raw}"));
                        return None;
                    };
                    join_rel_normalized(root, Path::new(raw))
                };
                if record_rerun_path(b, &resolved, budget).is_none() {
                    b.fail(format!("record_rerun_path failed on {}", resolved.display()));
                    return None;
                }
            }
        } else if let Some(env_obj) = local.get("RerunIfEnvChanged") {
            if let Some(var) = env_obj.get("var").and_then(serde_json::Value::as_str) {
                b.note_env_dep(var);
            }
        } else if local.get("Precalculated").is_some() {
            if is_path_pkg {
                let Some(root) = pkg_root else {
                    b.fail(format!("missing pkg_root for legacy build script {}", bs.package_id));
                    return None;
                };
                if walk_tree_capped(b, root, true, budget).is_none() {
                    b.fail(format!("legacy build script tree walk failed on {}", root.display()));
                    return None;
                }
            }
        } else {
            b.fail(format!("unknown build script local fp variant in {}", json_file.display()));
            return None;
        }
    }

    Some(())
}

fn take_budget(budget: &mut usize) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    Some(())
}

fn record_rerun_path(b: &mut SealBuilder, path: &Path, budget: &mut usize) -> Option<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            take_budget(budget)?;
            b.record_file_or_absent(path);
            b.failed.is_none().then_some(())
        }
        Ok(md) if md.is_dir() => walk_tree_capped(b, path, false, budget),
        Ok(_) => {
            take_budget(budget)?;
            b.record_required_file(path);
            b.failed.is_none().then_some(())
        }
        Err(_) => None,
    }
}

fn walk_tree_capped(b: &mut SealBuilder, root: &Path, skip_vcs_and_target: bool, budget: &mut usize) -> Option<()> {
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        take_budget(budget)?;
        b.record_dir(&dir, false);
        if b.failed.is_some() {
            return None;
        }
        for entry in fs::read_dir(&dir).ok()? {
            let entry = entry.ok()?;
            let name = entry.file_name();
            if skip_vcs_and_target && (name == ".git" || (depth == 0 && name == "target")) {
                continue;
            }
            let ft = entry.file_type().ok()?;
            let p = entry.path();
            if ft.is_dir() {
                stack.push((p, depth + 1));
            } else {
                // Fail closed on symlinked directories (avoids loops/unbounded escapes).
                if ft.is_symlink() && p.is_dir() {
                    return None;
                }
                take_budget(budget)?;
                b.record_required_file(&p);
                if b.failed.is_some() {
                    return None;
                }
            }
        }
    }
    Some(())
}

fn write_seal_atomic(seal: &NoopSeal, key_hex: &str) {
    let (Some(bytes), Some(dir)) = (seal.encode(), seal.seal_path.parent()) else { return };
    if store::write_file_atomic(&seal.seal_path, &bytes).is_err() {
        return;
    }
    evict_seal_lru(dir);
    let ptr = pointer_path(&store::forge_home(), key_hex);
    let _ = store::write_file_atomic(&ptr, &encode_os_bytes(seal.seal_path.as_os_str()));
}

fn evict_seal_lru(dir: &Path) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut seals: Vec<(SystemTime, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.extension().and_then(OsStr::to_str) != Some("seal") {
                return None;
            }
            Some((e.metadata().ok()?.modified().ok()?, p))
        })
        .collect();
    if seals.len() <= SEAL_LRU_LIMIT {
        return;
    }
    seals.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, old) in seals.into_iter().skip(SEAL_LRU_LIMIT) {
        let _ = fs::remove_file(old);
    }
}

pub(crate) fn shadow_log_path(forge_home: &Path) -> PathBuf {
    forge_home.join(SHADOW_LOG_FILE)
}

pub(crate) fn log_shadow_disagreement(forge_home: &Path, cwd: &Path, argv: &[String], detail: &str) {
    let path = shadow_log_path(forge_home);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let clean = |s: &str| s.replace(['\t', '\r', '\n'], " ");
    let line = format!(
        "FALSE_FRESH\t{ts}\tcwd={}\targv={}\tdetail={}\n",
        clean(&cwd.display().to_string()),
        clean(&argv.join(" ")),
        clean(detail),
    );
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Format shadow disagreement summary for `forge doctor`, if any exist.
pub(crate) fn format_doctor_shadow_status(forge_home: &Path) -> Option<String> {
    let path = shadow_log_path(forge_home);
    let text = fs::read_to_string(&path).ok()?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let latest = *lines.last()?;
    let count = lines.len();
    Some(format!(
        "warn  noop-seal  {count} shadow disagreement{} in {}\n                 latest: {latest}",
        if count == 1 { "" } else { "s" },
        path.display(),
    ))
}

pub(crate) fn print_doctor_shadow_status(forge_home: &Path) {
    if let Some(msg) = format_doctor_shadow_status(forge_home) {
        println!("{msg}");
    }
}

/// Compute Cargo's `Finished` profile description from manifest, defaults, env, and `--config`.
pub(crate) fn resolve_profile_description(
    manifest: Option<&toml_edit::Document<String>>,
    profile_name: &str,
    config_overrides: &[String],
) -> String {
    let mut chain = Vec::new();
    let mut cur = profile_name.to_string();
    for _ in 0..8 {
        if chain.contains(&cur) {
            break;
        }
        chain.push(cur.clone());
        match manifest
            .and_then(|d| d.get("profile"))
            .and_then(|p| p.get(&cur))
            .and_then(|p| p.get("inherits"))
            .and_then(|i| i.as_str())
        {
            Some(inh) => cur = inh.to_string(),
            None => break,
        }
    }

    let (mut opt_level, mut debug_on) = match chain.last().map(String::as_str) {
        Some("release" | "bench") => ("3".to_string(), false),
        _ => ("0".to_string(), true),
    };
    if let Some(doc) = manifest {
        for name in chain.iter().rev() {
            apply_profile_table(doc, name, &mut opt_level, &mut debug_on);
        }
    }

    let env_prefix = format!("CARGO_PROFILE_{}", profile_name.to_ascii_uppercase().replace('-', "_"));
    if let Ok(ol) = std::env::var(format!("{env_prefix}_OPT_LEVEL"))
        && !ol.is_empty()
    {
        opt_level = ol;
    }
    if let Ok(dbg) = std::env::var(format!("{env_prefix}_DEBUG"))
        && !dbg.is_empty()
    {
        debug_on = parse_debug_str(&dbg);
    }

    for spec in config_overrides {
        if spec.contains('=')
            && let Ok(doc) = toml_edit::Document::parse(spec.clone())
        {
            apply_profile_table(&doc, profile_name, &mut opt_level, &mut debug_on);
        }
    }

    let opt_str = if opt_level == "0" { "unoptimized" } else { "optimized" };
    if debug_on { format!("{opt_str} + debuginfo") } else { opt_str.to_string() }
}

fn apply_profile_table(doc: &toml_edit::Document<String>, name: &str, opt_level: &mut String, debug_on: &mut bool) {
    let Some(tbl) = doc.get("profile").and_then(|p| p.get(name)).and_then(|p| p.as_table_like()) else {
        return;
    };
    if let Some(ol) = tbl.get("opt-level") {
        if let Some(i) = ol.as_integer() {
            *opt_level = i.to_string();
        } else if let Some(s) = ol.as_str() {
            *opt_level = s.to_string();
        }
    }
    if let Some(dbg) = tbl.get("debug") {
        *debug_on = parse_debug_enabled(dbg);
    }
}

fn parse_debug_enabled(item: &toml_edit::Item) -> bool {
    item.as_bool()
        .or_else(|| item.as_integer().map(|i| i != 0))
        .or_else(|| item.as_str().map(parse_debug_str))
        .unwrap_or(true)
}

fn parse_debug_str(s: &str) -> bool {
    !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "none")
}

/// Allowlist of filesystems with reliable file IDs and `ctime`/`ChangeTime` semantics (fails closed otherwise).
pub(crate) fn is_identity_capable_fs(path: &Path) -> bool {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let Ok(cpath) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statfs(cpath.as_ptr(), &mut st) } != 0 {
            return false;
        }
        #[cfg(target_os = "macos")]
        {
            let fstype = unsafe { std::ffi::CStr::from_ptr(st.f_fstypename.as_ptr()) };
            matches!(fstype.to_str(), Ok("apfs" | "hfs"))
        }
        #[cfg(target_os = "linux")]
        {
            // ext2/3/4, XFS, Btrfs, ZFS, tmpfs, overlayfs, bcachefs
            matches!(
                st.f_type as i64,
                0xEF53 | 0x5846_5342 | 0x9123_683E | 0x2FC1_2FC1 | 0x0102_1994 | 0x794C_7630 | 0xCA45_1A4E
            )
        }
    }
    #[cfg(windows)]
    {
        win_fs_allowlist::is_ntfs_or_refs(path)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = path;
        false
    }
}

#[cfg(windows)]
mod win_fs_allowlist {
    use std::ffi::c_void;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;

    unsafe extern "system" {
        fn GetVolumeInformationByHandleW(
            file: *mut c_void,
            vol_name: *mut u16,
            vol_name_size: u32,
            vol_serial: *mut u32,
            max_comp_len: *mut u32,
            fs_flags: *mut u32,
            fs_name: *mut u16,
            fs_name_size: u32,
        ) -> i32;
    }

    pub(super) fn is_ntfs_or_refs(path: &Path) -> bool {
        let Ok(file) = std::fs::OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
        else {
            return false;
        };
        let mut fs_name = [0u16; 64];
        let ok = unsafe {
            GetVolumeInformationByHandleW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                fs_name.as_mut_ptr(),
                fs_name.len() as u32,
            )
        };
        if ok == 0 {
            return false;
        }
        let len = fs_name.iter().position(|&c| c == 0).unwrap_or(fs_name.len());
        let name = String::from_utf16_lossy(&fs_name[..len]);
        name.eq_ignore_ascii_case("NTFS") || name.eq_ignore_ascii_case("ReFS")
    }
}

fn encode_os_bytes(s: &OsStr) -> Vec<u8> {
    #[cfg(unix)]
    {
        s.as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        s.to_string_lossy().as_bytes().to_vec()
    }
}

fn encode_str(s: &str, out: &mut Vec<u8>) -> Option<()> {
    encode_bytes(s.as_bytes(), out)
}

fn encode_path(p: &Path, out: &mut Vec<u8>) -> Option<()> {
    encode_bytes(crate::util::os_str_bytes(p.as_os_str())?, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = store::test_dir(name);
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, rel: &str, data: impl AsRef<[u8]>) -> PathBuf {
            let p = self.0.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&p, data).unwrap();
            p
        }
    }

    impl std::ops::Deref for TempDir {
        type Target = Path;
        fn deref(&self) -> &Path { &self.0 }
    }

    impl Drop for TempDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    fn settle() {
        std::thread::sleep(Duration::from_millis(if cfg!(target_os = "macos") { 5 } else { 40 }));
    }

    fn env_digest(vars: &[(&str, &str)]) -> [u8; 32] {
        compute_env_digest(vars.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    #[test]
    fn mode_from_vars_parsing_and_turbo_precedence() {
        let os = |v: &'static str| Some(OsStr::new(v));
        for (fast, turbo, expected) in [
            (None, None, Mode::Off), (os("0"), None, Mode::Off), (os(""), None, Mode::Off),
            (os("bogus"), None, Mode::Off), (os("shadow"), None, Mode::Shadow), (os("SHADOW"), None, Mode::Shadow),
            (os("1"), None, Mode::Enforce), (os("true"), None, Mode::Enforce),
            (None, os("0"), Mode::Off), (None, os("false"), Mode::Off), (None, os("off"), Mode::Off),
            (None, os("no"), Mode::Off), (None, os(""), Mode::Off),
            // Explicit FORGE_FAST_NOOP always wins over FORGE_TURBO.
            (os("0"), os("true"), Mode::Off), (os("false"), os("1"), Mode::Off), (os("off"), os("true"), Mode::Off),
            (os("shadow"), os("true"), Mode::Shadow), (os("1"), os("0"), Mode::Enforce),
        ] {
            assert_eq!(Mode::from_vars(fast, turbo), expected, "fast={fast:?} turbo={turbo:?}");
        }
        for val in ["1", "true", "TRUE", " yes ", "ON"] {
            assert_eq!(Mode::from_vars(None, os(val)), Mode::Enforce, "turbo={val}");
            assert_eq!(Mode::from_vars(os(""), os(val)), Mode::Enforce, "empty+turbo={val}");
        }
    }

    #[test]
    fn eligibility_accepts_and_rejects_expected_invocations() {
        for ok in [
            &["build"][..], &["b"], &["check"], &["c"], &["+nightly", "build", "--release"],
            &["build", "-p", "foo-v", "--all-targets"], &["build", "-q", "--color=never"],
            &["build", "--profile", "custom", "--offline"], &["-q", "check", "--workspace"], &["build", "-qr"],
        ] {
            assert!(parse_raw_eligibility(&s(ok)).is_some(), "expected eligible: {ok:?}");
        }
        let qr = parse_raw_eligibility(&s(&["build", "-qr"])).unwrap();
        assert!(qr.quiet && qr.release);

        for bad in [
            &[][..], &["test"], &["run"], &["bench"], &["doc"], &["clippy"],
            &["build", "--message-format=json"], &["build", "--message-format", "short"],
            &["build", "-v"], &["build", "-vv"], &["build", "--verbose"], &["build", "-qv"],
            &["build", "--timings"], &["build", "--timings=html"], &["build", "--unit-graph"],
            &["build", "--build-plan"], &["build", "--artifact-dir", "out"], &["build", "--out-dir=out"],
            &["build", "-Z", "unstable-options"], &["build", "-Zthreads=4"], &["build", "--future-incompat-report"],
            &["build", "--help"], &["build", "-h"], &["build", "-V"], &["build", "--version"],
            &["build", "--explain-misses"], &["+", "build"], &["build", "--", "extra"],
        ] {
            assert!(parse_raw_eligibility(&s(bad)).is_none(), "expected ineligible: {bad:?}");
        }
    }

    #[test]
    fn env_digest_denylist_and_tracked_vars() {
        let base = env_digest(&[("A", "1"), ("B", "2")]);
        assert_eq!(base, env_digest(&[
            ("A", "1"), ("B", "2"), ("SHLVL", "4"), ("OLDPWD", "/tmp"),
            ("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("TERM_SESSION_ID", "xyz"),
        ]));
        for (k, v) in [
            ("CUSTOM_VAR", "hello"), ("FORGE_TURBO", "true"),
            (crate::dev_dylib::ENV_FLAG, "1"), (crate::wrapper::HOST_LINKER_ENV, "keep"),
        ] {
            assert_ne!(base, env_digest(&[("A", "1"), ("B", "2"), (k, v)]), "env {k} must be tracked");
        }
        assert!(!ENV_DENYLIST.contains(&crate::dev_dylib::ENV_FLAG));
    }

    #[test]
    fn seal_binary_roundtrip_and_corruption_detection() {
        let id = FileIdentity {
            dev: 7, ino: 42, len: 100, mtime: 1_700_000_000, mtime_nsec: 123, ctime: 1_700_000_000, ctime_nsec: 456,
        };
        let seal = NoopSeal {
            pending: false, term_quiet: false, term_color: ColorChoice::Auto, created_unix_secs: 1_700_000_100,
            key: [0x11; 32], env_digest: [0x22; 32], forge_exe_id: id, cwd: PathBuf::from("/workspace"),
            seal_path: PathBuf::from("/workspace/target/debug/.forge-noop/abc.seal"),
            profile_name: "dev".into(), profile_desc: "unoptimized + debuginfo".into(), raw_argv: s(&["build"]),
            lock_paths: vec![PathBuf::from("/workspace/target/debug/.cargo-lock")],
            replay_notes: vec!["forge: note".into()],
            extra_env_checks: vec![("SHLVL".into(), Some(b"2".to_vec())), ("PS1".into(), None)],
            entries: vec![
                WatchedEntry { path: PathBuf::from("/workspace/Cargo.toml"), expect: EntryExpect::Present(id) },
                WatchedEntry { path: PathBuf::from("/workspace/src"), expect: EntryExpect::PresentDir(id) },
                WatchedEntry { path: PathBuf::from("/workspace/rust-toolchain.toml"), expect: EntryExpect::Absent },
                WatchedEntry { path: PathBuf::from("/workspace/target/debug/app"), expect: EntryExpect::PresentUplift(id) },
            ],
        };
        let mut bytes = seal.encode().unwrap();
        assert_eq!(NoopSeal::decode(&bytes), Some(seal));
        bytes[20] ^= 1;
        assert_eq!(NoopSeal::decode(&bytes), None);
    }

    #[test]
    fn parse_cargo_dep_info_handles_v1_checksum_extended_and_classic() {
        let data = b"\x01\x00\x00\x00\xff\x01\x03\x00\x00\x00\x00\x0b\x00\x00\x00src/main.rs\x00\x02\x0a\x00\x00\x00Cargo.toml\x00\x01\x2e\x00\x00\x00debug/build/probe/192fe062d52bdd28/out/gen.txt\x00\x02\x00\x00\x00\x07\x00\x00\x00SET_VAR\x01\x03\x00\x00\x00abc\x09\x00\x00\x00UNSET_VAR\x00";
        let (pkg, target, ws) = (Path::new("/ws/pkg"), Path::new("/ws/target"), Some(Path::new("/ws")));
        let parsed = parse_cargo_dep_info(data, pkg, target, ws).unwrap();
        assert_eq!(parsed.files, vec![
            PathBuf::from("/ws/pkg/src/main.rs"),
            PathBuf::from("/ws/Cargo.toml"),
            PathBuf::from("/ws/target/debug/build/probe/192fe062d52bdd28/out/gen.txt"),
        ]);
        assert_eq!(parsed.env_vars, vec!["SET_VAR", "UNSET_VAR"]);
        let mut bad = data.to_vec();
        bad.push(0);
        assert!(parse_cargo_dep_info(&bad, pkg, target, ws).is_none());
    }

    #[test]
    fn output_cache_distinguishes_silent_unused_extern_from_warnings() {
        let dir = TempDir::new("noop-output-cache");
        let silent = "{\"$message_type\":\"unused_extern\",\"lint_level\":\"force-warn\",\"unused_extern_names\":[]}\n";
        let warn = format!("{silent}{{\"$message_type\":\"diagnostic\",\"message\":\"unused variable\",\"level\":\"warning\"}}\n");
        for (name, content, expected) in [("empty", "", Some(false)), ("silent", silent, Some(false)), ("warn", warn.as_str(), Some(true))] {
            assert_eq!(output_cache_has_diagnostics(&dir.write(name, content)), expected, "case={name}");
        }
    }

    #[test]
    fn shadow_log_and_doctor_status() {
        let dir = TempDir::new("noop-shadow-log");
        assert_eq!(format_doctor_shadow_status(&dir), None);
        log_shadow_disagreement(&dir, Path::new("/ws/app"), &s(&["build"]), "artifact not fresh: app");
        let status = format_doctor_shadow_status(&dir).unwrap();
        assert!(status.contains("1 shadow disagreement in") && status.contains("FALSE_FRESH") && status.contains("artifact not fresh: app"), "{status}");
    }

    #[test]
    fn profile_description_matches_cargo_defaults_and_overrides() {
        let doc = toml_edit::Document::parse(
            "[profile.custom]\ninherits = \"dev\"\nopt-level = 1\n[profile.nodebug]\ninherits = \"dev\"\ndebug = false\n".to_string(),
        ).unwrap();
        for (p, exp) in [("dev", "unoptimized + debuginfo"), ("release", "optimized"), ("custom", "optimized + debuginfo"), ("nodebug", "unoptimized")] {
            assert_eq!(resolve_profile_description(Some(&doc), p, &[]), exp);
        }
    }

    #[test]
    fn identity_capable_fs_allows_temp_dir() {
        assert!(is_identity_capable_fs(&std::env::temp_dir()));
    }

    #[test]
    fn parallel_verify_entries_matches_and_detects_single_mutation() {
        let dir = TempDir::new("noop-par-verify");
        let count = PARALLEL_THRESHOLD + 64;
        let entries: Vec<WatchedEntry> = (0..count)
            .map(|i| {
                let path = dir.write(&format!("f-{i:04}.txt"), format!("payload-{i}"));
                WatchedEntry { expect: EntryExpect::Present(FileIdentity::from_path(&path).unwrap()), path }
            })
            .collect();
        settle();
        assert!(verify_entries(&entries, SystemTime::now()));
        fs::write(&entries[count - 7].path, "changed").unwrap();
        assert!(!verify_entries(&entries, SystemTime::now()));
    }

    #[test]
    fn lru_eviction_keeps_at_most_eight_seals() {
        let dir = TempDir::new("noop-lru");
        for i in 0..12 {
            dir.write(&format!("seal-{i:02}.seal"), b"data");
            std::thread::sleep(Duration::from_millis(5));
        }
        evict_seal_lru(&dir.0);
        let kept = fs::read_dir(&dir.0).unwrap().flatten()
            .filter(|e| e.path().extension().and_then(OsStr::to_str) == Some("seal"))
            .count();
        assert_eq!(kept, SEAL_LRU_LIMIT);
    }

    #[test]
    fn build_script_warning_detection() {
        let dir = TempDir::new("noop-bs-warn");
        for (stdout, stderr, expected) in [
            ("cargo::rerun-if-changed=build.rs\n", "", Some(false)),
            ("cargo::warning=watch out\n", "", Some(true)),
            ("cargo:warning=legacy warning\n", "", Some(true)),
            ("cargo::rerun-if-changed=build.rs\n", "some stderr", Some(true)),
        ] {
            let (out, err) = (dir.write("stdout", stdout), dir.write("stderr", stderr));
            assert_eq!(build_script_has_warnings(&out, &err), expected);
        }
    }

    #[test]
    fn cargo_config_dedup_diamond_cycle_and_equals_filename() {
        let dir = TempDir::new("noop-cfg-f1");
        let (cargo_home, proj) = (dir.join(".cargo"), dir.join("work/app"));
        fs::create_dir_all(&proj).unwrap();

        let scan = |overrides: &[String]| {
            settle();
            let (mut b, mut patches) = (SealBuilder::new(SystemTime::now()), Vec::new());
            let term = record_cargo_configs(&mut b, &proj, &proj, &cargo_home, overrides, &mut patches);
            (term, b)
        };

        // 1. Ancestor CARGO_HOME dedup must not fail as a cycle.
        dir.write(".cargo/config.toml", "[build]\njobs = 2\n");
        let (term, b) = scan(&[]);
        assert!(term.is_some(), "ancestor CARGO_HOME failed: {:?}", b.failed);

        // 2. Diamond include: config.toml -> [a.toml, b.toml], b.toml -> a.toml.
        dir.write(".cargo/a.toml", "[term]\nquiet = true\n");
        dir.write(".cargo/b.toml", "include = [\"a.toml\"]\n");
        dir.write(".cargo/config.toml", "include = [\"a.toml\", \"b.toml\"]\n");
        let (term, b) = scan(&[]);
        assert!(term.unwrap_or_else(|| panic!("diamond failed: {:?}", b.failed)).quiet);

        // 3. Genuine include cycle: a.toml -> b.toml -> a.toml fails closed.
        dir.write(".cargo/a.toml", "include = [\"b.toml\"]\n");
        assert!(scan(&[]).0.is_none(), "genuine cycle must fail closed");

        // 4. Existing `--config` file containing `=` is loaded as a file and watched.
        dir.write(".cargo/config.toml", "");
        let cfg_file = dir.write("work/app/cfg=1.toml", "[term]\nquiet = true\n");
        let (term, b) = scan(&s(&["cfg=1.toml"]));
        assert!(term.unwrap().quiet && b.entries.contains_key(&cfg_file));
    }

    #[test]
    fn dep_info_missing_source_fails_closed() {
        let dir = TempDir::new("noop-dep-b3");
        let stem = "bin-demo";
        let fp_rel = "target/debug/build/demo/0123456789abcdef/fingerprint";
        dir.write(&format!("{fp_rel}/{stem}"), "12345");
        dir.write(
            &format!("{fp_rel}/{stem}.json"),
            "{\"local\":[{\"CheckDepInfo\":{\"dep_info\":\"debug/build/demo/0123456789abcdef/fingerprint/dep-bin-demo\",\"fingerprint\":\"mtime\"}}]}",
        );
        let mut dep_bytes = [1u32.to_le_bytes(), 1u32.to_le_bytes()].concat();
        dep_bytes.push(0u8); // PackageRootRelative
        encode_bytes(b"src/missing.rs", &mut dep_bytes).unwrap();
        dep_bytes.extend_from_slice(&0u32.to_le_bytes());
        dir.write(&format!("{fp_rel}/dep-{stem}"), dep_bytes);

        settle();
        let unit = IndexedFpUnit {
            unit_hash: "0123456789abcdef".into(), stem: stem.into(), fp_dir: dir.join(fp_rel),
            out_dir: None, profile_dir: dir.join("target/debug"), fine_grained: true,
        };
        let (mut b, mut budget) = (SealBuilder::new(SystemTime::now()), MAX_BUILD_SCRIPT_ENTRIES);
        assert!(record_fingerprint_unit(&mut b, &unit, true, Some(&*dir), &dir.join("target"), Some(&*dir), &mut budget).is_none());
        assert!(b.failed.is_some() && !b.entries.contains_key(&dir.join("src/missing.rs")));
    }

    #[test]
    fn cargo_stderr_clean_noop_accepts_finished_and_rejects_warnings() {
        let cases: &[(&[u8], bool)] = &[
            (b"", true),
            (b"    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n", true),
            (b"\x1b[1m\x1b[92m    Finished\x1b[0m `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n", true),
            (b"warning: unused manifest key: bogus\n    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n", false),
            (b"\x1b[1m\x1b[93mwarning\x1b[0m: `.cargo/config` is deprecated\n    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n", false),
            (&[0xff, 0xfe], false),
        ];
        for &(raw, ok) in cases {
            assert_eq!(cargo_stderr_is_clean_noop(raw).is_ok(), ok);
        }
    }

    #[test]
    fn read_capped_and_reader_overflow_and_non_utf8_stdout() {
        let dir = TempDir::new("noop-nits");
        let p = dir.write("big.bin", vec![0x42u8; 128]);
        assert!(read_capped(&p, 128).is_ok() && read_capped(&p, 64).is_err());

        let mut raw = u32::MAX.to_le_bytes().to_vec();
        raw.extend_from_slice(&[1, 2, 3, 4]);
        assert!(Reader::new(&raw).take_bytes().is_none());

        let mut cap = CargoJsonCapture::default();
        assert!(cap.read_stream(&b"\xff\xfe\n{\"reason\":\"build-finished\",\"success\":true}\n"[..]).is_ok());
        assert_eq!(cap.build_finished_success, Some(true));
    }

    #[test]
    fn collect_all_path_dep_manifests_covers_all_sections() {
        let doc = toml_edit::Document::parse(
            "[dependencies]\na = { path = \"crates/a\" }\n[dev-dependencies]\nb = { path = \"crates/b\" }\n\
             [dev_dependencies]\nb2 = { path = \"crates/b2\" }\n[build-dependencies]\nc = { path = \"crates/c\" }\n\
             [build_dependencies]\nc2 = { path = \"crates/c2\" }\n[target.'cfg(unix)'.dev-dependencies]\nd = { path = \"crates/d\" }\n\
             [target.'cfg(unix)'.build_dependencies]\nd2 = { path = \"crates/d2\" }\n[workspace.dependencies]\ne = { path = \"crates/e\" }\n\
             [patch.crates-io]\nf = { path = \"crates/f\" }\n[replace]\n\"g:0.1.0\" = { path = \"crates/g\" }\n"
                .to_string(),
        )
        .unwrap();
        let mut out = Vec::new();
        collect_all_path_dep_manifests(&doc, Path::new("/ws"), &mut out);
        for name in ["a", "b", "b2", "c", "c2", "d", "d2", "e", "f", "g"] {
            assert!(out.contains(&PathBuf::from(format!("/ws/crates/{name}/Cargo.toml"))));
        }
    }

    #[test]
    fn classic_backing_path_hashed_unhashed_and_fail_closed() {
        let dir = TempDir::new("noop-classic-b4");
        let profile_dir = dir.join("target/debug");
        let fp_dir = profile_dir.join(".fingerprint/demo-0123456789abcdef");
        fs::create_dir_all(&fp_dir).unwrap();

        let hashed_bin = dir.write("target/debug/deps/demo-0123456789abcdef", b"bin");
        dir.write("target/debug/deps/demo-0123456789abcdef.d", b"dep");
        dir.write("target/debug/demo", b"bin");
        let unhashed_dylib = dir.write("target/debug/deps/libfoo.dylib", b"dylib");
        let uplifted_dylib = dir.write("target/debug/libfoo.dylib", b"dylib");
        let unhashed_exe = dir.write("target/debug/deps/my_bin.exe", b"exe");

        let unit = IndexedFpUnit {
            unit_hash: "0123456789abcdef".into(), stem: "lib-foo".into(), fp_dir,
            out_dir: None, profile_dir: profile_dir.clone(), fine_grained: false,
        };
        for (name, expected) in [("demo", &hashed_bin), ("libfoo.dylib", &unhashed_dylib), ("my-bin.exe", &unhashed_exe)] {
            assert_eq!(candidate_backing_path(&unit, OsStr::new(name), false), Some(expected.clone()));
        }

        settle();
        let uplift_dirs = UpliftDirs::new(std::slice::from_ref(&profile_dir));
        let art = CapturedArtifact {
            fresh: true, package_id: "path+file:///ws#foo@0.1.0".into(), manifest_path: dir.join("Cargo.toml"),
            target_kinds: vec!["dylib".into()], target_name: "foo".into(), profile_test: false,
            filenames: vec![uplifted_dylib], executable: None,
        };
        let mut b = SealBuilder::new(SystemTime::now());
        record_classic_unit_backing(&mut b, &unit, &art, &uplift_dirs);
        assert!(b.failed.is_none() && b.entries.contains_key(&unhashed_dylib), "{:?}", b.failed);

        fs::remove_file(&unhashed_dylib).unwrap();
        let mut b_missing = SealBuilder::new(SystemTime::now());
        record_classic_unit_backing(&mut b_missing, &unit, &art, &uplift_dirs);
        assert!(b_missing.failed.is_some());
    }

    #[test]
    fn classify_package_rejects_vendored_outside_cargo_home() {
        let dir = TempDir::new("noop-vendor-classify");
        let cargo_home = dir.join("cargo_home");
        let reg = dir.write("cargo_home/registry/src/index/serde-1.0.0/Cargo.toml", "");
        let vendor = dir.write("proj/vendor/serde/Cargo.toml", "");
        let local = dir.write("proj/Cargo.toml", "");
        let reg_id = "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0";
        assert_eq!(classify_package("path+file:///proj#demo@0.1.0", &local, &cargo_home), Ok(true));
        assert_eq!(classify_package(reg_id, &reg, &cargo_home), Ok(false));
        assert!(classify_package(reg_id, &vendor, &cargo_home).is_err());
    }

    #[test]
    fn walk_tree_capped_skips_root_target_only_not_nested_target() {
        let dir = TempDir::new("noop-nested-target");
        let root_t = dir.write("target/ignored.txt", "ignore");
        let nested_t = dir.write("src/target/data.txt", "track");
        settle();
        let (mut b, mut budget) = (SealBuilder::new(SystemTime::now()), MAX_BUILD_SCRIPT_ENTRIES);
        assert!(walk_tree_capped(&mut b, &dir, true, &mut budget).is_some() && b.failed.is_none());
        assert!(!b.entries.contains_key(&root_t) && b.entries.contains_key(&nested_t));
    }

    #[test]
    fn tee_stderr_retries_on_interrupted() {
        struct EintrReader<'a>(&'a [u8], usize, usize);
        impl io::Read for EintrReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.2 > 0 {
                    self.2 -= 1;
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR"));
                }
                let n = (self.0.len() - self.1).min(buf.len());
                buf[..n].copy_from_slice(&self.0[self.1..self.1 + n]);
                self.1 += n;
                Ok(n)
            }
        }
        let mut r = EintrReader(b"    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n", 0, 2);
        let (mut cap, mut trunc) = (Vec::new(), false);
        assert!(tee_stderr(&mut r, &mut cap, &mut trunc).is_ok());
        assert!(!trunc && cargo_stderr_is_clean_noop(&cap).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn external_linker_shim_in_seal_invalidates_on_upgrade_or_removal() {
        let dir = TempDir::new("noop-seal-linker-shim");
        let (bin, shim_dir) = (dir.write("wild", b"wild-v1"), dir.join("shim"));
        fs::create_dir_all(&shim_dir).unwrap();
        std::os::unix::fs::symlink(&bin, shim_dir.join("ld")).unwrap();

        let run_started = SystemTime::now() + Duration::from_secs(3);
        let mut b = SealBuilder::new(run_started);
        record_external_linker_shim(&mut b, Some(&format!("wild\t{}\tWild 0.4.0", shim_dir.display())));
        assert!(b.failed.is_none(), "{:?}", b.failed);
        let entries: Vec<WatchedEntry> = b.entries.into_iter().map(|(path, expect)| WatchedEntry { path, expect }).collect();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].path == shim_dir.join("ld") && verify_entries(&entries, run_started));

        fs::write(&bin, b"wild-v2-upgraded").unwrap();
        assert!(!verify_entries(&entries, SystemTime::now() + Duration::from_secs(6)));
        fs::remove_file(&bin).unwrap();
        assert!(!verify_entries(&entries, SystemTime::now() + Duration::from_secs(6)));
    }
}
