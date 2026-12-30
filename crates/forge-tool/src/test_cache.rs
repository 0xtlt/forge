//! Content-addressed verdict caching for `forge test` and `forge test --fast`.
//!
//! Passing test verdicts are stored under `<store>/v2/test-verdicts/<ab>/<key>.verdict`
//! and cached test-list discovery records for `--fast` under `<key>.list`.
//!
//! Soundness invariants:
//! - Opt-in by default (`--cache-tests` or `FORGE_TEST_CACHE=1`); bypassed
//!   completely on `--no-cache`, `FORGE_TEST_CACHE=0`, `--no-store`, or when
//!   matched by `FORGE_TEST_CACHE_SKIP`.
//! - Only clean first-attempt `PASS` verdicts are cached; failures, timeouts,
//!   and flaky retry passes are never stored.
//! - Cache keys are domain-separated, versioned BLAKE3 digests over the test
//!   binary contents, transitive non-system dynamic library dependencies,
//!   `CARGO_BIN_EXE_*` binary contents, effective child environment, execution
//!   context (OS, arch, target triple, profile, working directory), and
//!   normalized CLI/harness arguments.
//! - Fails closed whenever an invocation is not provably cacheable (custom
//!   target runner, unresolved non-system dynamic library, `LD_PRELOAD` /
//!   `LD_AUDIT` / `DYLD_INSERT_LIBRARIES`, `--logfile`, unseeded `--shuffle`,
//!   `--list`, `--no-run`, `--doc`, unreadable/unrecognized binary, or
//!   corrupted/wrong-version cache files).
//! - Records carry a magic header, format version, size bounds, and a full
//!   BLAKE3 integrity checksum, written atomically via private temp-file +
//!   rename and bounded by `FORGE_TEST_CACHE_MAX_BYTES` (default 256 MiB) with
//!   LRU/mtime eviction.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use object::read::elf::{Dyn as _, ElfFile32, ElfFile64, ProgramHeader as _, SectionTable};
use object::read::macho::{MachOFile32, MachOFile64};
use object::read::pe::{PeFile32, PeFile64};
use object::{Endian, Endianness, File as ObjectFile};

use crate::hash::{self, Hasher};
use crate::store::{self, Store};
use crate::test_runner::Binary;

/// Subdirectory inside `<store>/v2/` holding test verdict and discovery records.
pub const VERDICT_DIR_NAME: &str = "test-verdicts";

/// Default maximum total on-disk size for the test verdict cache (256 MiB).
pub const DEFAULT_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Default maximum number of cached records kept in `v2/test-verdicts/`.
pub const DEFAULT_MAX_ENTRIES: usize = 100_000;

/// Maximum combined uncompressed `stdout + stderr` size stored in a single
/// verdict record (8 MiB). Larger outputs fail closed (not cached).
pub const MAX_RECORD_COMBINED_BYTES: usize = 8 * 1024 * 1024;

/// Maximum uncompressed payload size for a test-list discovery record (4 MiB).
const MAX_DISCOVERY_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of discovered test names accepted from a discovery record.
const MAX_DISCOVERY_TEST_COUNT: usize = 250_000;

/// Maximum transitive local dynamic library dependencies hashed per binary.
const MAX_TRANSITIVE_DEPS: usize = 256;

/// Version baked into cache keys so incompatible key schema changes never collide.
const CACHE_KEY_VERSION: u32 = 1;

/// Magic header and version for `.verdict` files.
const VERDICT_MAGIC: &[u8; 8] = b"FGTV0001";
const VERDICT_FORMAT_VERSION: u32 = 1;
const VERDICT_HEADER_LEN: usize = 80;
const FLAG_COMPRESSED: u32 = 1 << 0;

/// Magic header and version for `.list` discovery files.
const DISCOVERY_MAGIC: &[u8; 8] = b"FGTD0001";
const DISCOVERY_FORMAT_VERSION: u32 = 1;
const DISCOVERY_HEADER_LEN: usize = 60;
const DISCOVERY_FLAG_CUSTOM_HARNESS: u32 = 1 << 1;

/// Minimum combined output length before attempting zstd compression.
const MIN_COMPRESS_BYTES: usize = 512;

/// Stale temporary files older than this are swept during budget enforcement.
const STALE_TMP_AGE: Duration = Duration::from_secs(60 * 60);

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------
// Policy & configuration

/// Parses a boolean environment variable (`1`/`true`/`yes`/`on` vs
/// `0`/`false`/`no`/`off`). Unset, empty, or unrecognized values return `None`.
pub fn parse_env_bool(val: Option<&OsStr>) -> Option<bool> {
    let raw = val?.to_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    if raw.eq_ignore_ascii_case("1")
        || raw.eq_ignore_ascii_case("true")
        || raw.eq_ignore_ascii_case("yes")
        || raw.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if raw.eq_ignore_ascii_case("0")
        || raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("no")
        || raw.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

/// Whether `FORGE_TEST_CACHE` explicitly enables verdict caching.
pub fn env_cache_enabled() -> bool {
    parse_env_bool(std::env::var_os("FORGE_TEST_CACHE").as_deref()) == Some(true)
}

/// Resolves whether test verdict caching is active for an invocation.
///
/// Policy:
/// - Opt-in by default (`false` when neither `--cache-tests` nor `FORGE_TEST_CACHE=1`).
/// - `--no-store` always disables caching.
/// - `FORGE_TEST_CACHE=0` (or `false`/`no`/`off`) always bypasses caching.
/// - `--no-cache` (`Some(false)`) always bypasses caching.
/// - `--cache-tests` (`Some(true)`) or `FORGE_TEST_CACHE=1` enables caching.
pub fn resolve_enabled(cli_flag: Option<bool>, no_store: bool, env_val: Option<&OsStr>) -> bool {
    if no_store {
        return false;
    }
    if parse_env_bool(env_val) == Some(false) {
        return false;
    }
    match cli_flag {
        Some(enabled) => enabled,
        None => parse_env_bool(env_val) == Some(true),
    }
}

/// Parses `FORGE_TEST_CACHE_MAX_BYTES`, accepting plain bytes, decimal `K`/`M`/`G`
/// (and `KB`/`MB`/`GB`), or binary `KiB`/`MiB`/`GiB`. Falls back to
/// [`DEFAULT_MAX_BYTES`] when unset or invalid.
pub fn parse_max_bytes(raw: Option<&str>) -> u64 {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_MAX_BYTES;
    };
    let upper = text.to_ascii_uppercase();
    let binary_suffixes: [(&str, u64); 3] = [
        ("GIB", 1024 * 1024 * 1024),
        ("MIB", 1024 * 1024),
        ("KIB", 1024),
    ];
    for (suffix, mult) in binary_suffixes {
        if let Some(num) = upper.strip_suffix(suffix) {
            if let Ok(n) = num.trim().parse::<u64>() {
                return n.saturating_mul(mult);
            }
            return DEFAULT_MAX_BYTES;
        }
    }
    let trimmed = upper
        .strip_suffix("GB")
        .map(|n| format!("{n}G"))
        .or_else(|| upper.strip_suffix("MB").map(|n| format!("{n}M")))
        .or_else(|| upper.strip_suffix("KB").map(|n| format!("{n}K")))
        .or_else(|| upper.strip_suffix('B').map(str::to_string));
    let candidate = trimmed.as_deref().unwrap_or(text);
    store::parse_size(candidate).unwrap_or(DEFAULT_MAX_BYTES)
}

/// Reads `FORGE_TEST_CACHE_MAX_BYTES` from the current process environment.
pub fn configured_max_bytes() -> u64 {
    parse_max_bytes(std::env::var("FORGE_TEST_CACHE_MAX_BYTES").ok().as_deref())
}

/// Matches tests or binaries opted out of caching via `FORGE_TEST_CACHE_SKIP`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkipMatcher {
    patterns: Vec<String>,
}

impl SkipMatcher {
    pub fn from_env() -> Self {
        Self::parse(std::env::var("FORGE_TEST_CACHE_SKIP").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        let Some(raw) = raw else {
            return Self::default();
        };
        let patterns = raw
            .split([',', '\n'])
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect();
        Self { patterns }
    }

    /// True if any skip pattern matches `binary_id` itself.
    pub fn matches_binary(&self, binary_id: &str) -> bool {
        self.patterns.iter().any(|pat| pattern_matches(pat, binary_id))
    }

    /// True if any skip pattern matches `binary_id`, `case_name`, or
    /// `"{binary_id} {case_name}"`.
    pub fn matches_case(&self, binary_id: &str, case_name: &str) -> bool {
        if self.patterns.is_empty() {
            return false;
        }
        let full = format!("{binary_id} {case_name}");
        self.patterns.iter().any(|pat| {
            pattern_matches(pat, binary_id)
                || pattern_matches(pat, case_name)
                || pattern_matches(pat, &full)
        })
    }

    /// True if any skip pattern matches a plain whole-binary invocation
    /// (`binary_id` or `"{binary_id} <arg>"`).
    pub fn matches_plain(&self, binary_id: &str, args: &[String]) -> bool {
        if self.patterns.is_empty() {
            return false;
        }
        if self.matches_binary(binary_id) {
            return true;
        }
        args.iter().any(|arg| {
            let full = format!("{binary_id} {arg}");
            self.patterns
                .iter()
                .any(|pat| pattern_matches(pat, arg) || pattern_matches(pat, &full))
        })
    }
}

/// Wildcard (`*`) match when `pattern` contains `*`, otherwise substring match.
fn pattern_matches(pattern: &str, text: &str) -> bool {
    if !pattern.contains('*') {
        return text.contains(pattern);
    }
    glob_match(pattern.as_bytes(), text.as_bytes())
}

/// Linear-time wildcard matcher supporting `*` (zero or more bytes).
fn glob_match(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < text.len() {
        if pi < pat.len() && pat[pi] == text[ti] {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

/// Returns a fail-closed reason if harness arguments make caching unsound.
pub fn harness_args_ineligible(args: &[String]) -> Option<&'static str> {
    let mut has_shuffle = false;
    let mut has_shuffle_seed = false;
    for arg in args {
        if arg == "--logfile" || arg.starts_with("--logfile=") {
            return Some("test harness writes an external --logfile");
        }
        if arg == "--list" {
            return Some("--list does not produce a test verdict");
        }
        if arg == "--shuffle" {
            has_shuffle = true;
        }
        if arg == "--shuffle-seed" || arg.starts_with("--shuffle-seed=") {
            has_shuffle_seed = true;
        }
    }
    if has_shuffle && !has_shuffle_seed {
        return Some("--shuffle without --shuffle-seed is non-deterministic");
    }
    None
}

// ---------------------------------------------------------------------
// Binary & dynamic library dependency fingerprinting

/// Content digest of an executable and all transitive non-system local shared
/// libraries it dynamically loads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryFingerprint {
    pub exe_hash: String,
    pub local_deps: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
enum ParsedDeps {
    Elf {
        needed: Vec<String>,
        rpaths: Vec<String>,
        runpaths: Vec<String>,
    },
    MachO {
        /// `(install_name, weak)`
        dylibs: Vec<(String, bool)>,
        rpaths: Vec<String>,
    },
    Pe {
        imports: Vec<String>,
    },
}

#[derive(Debug, Clone)]
struct ParsedBinary {
    hash: String,
    deps: ParsedDeps,
}

/// Per-invocation cache of hashed/parsed executables and shared libraries so
/// repeated lookups across binaries or test cases avoid re-reading files.
#[derive(Default)]
pub struct DepHashMemo {
    files: Mutex<HashMap<PathBuf, Result<ParsedBinary, String>>>,
}

impl DepHashMemo {
    pub fn new() -> Self {
        Self::default()
    }

    fn load_and_parse(&self, path: &Path) -> Result<ParsedBinary, String> {
        let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Some(cached) = self
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
        {
            return cached.clone();
        }
        let parsed = read_and_parse_binary(&key);
        self.files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, parsed.clone());
        parsed
    }
}

fn read_and_parse_binary(path: &Path) -> Result<ParsedBinary, String> {
    let mut file = store::open_nonblocking(path, false)
        .map_err(|e| format!("cannot open binary {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read binary {}: {e}", path.display()))?;
    let digest = hash::hex_of(&bytes);
    let deps = parse_dynamic_deps(&bytes)
        .map_err(|why| format!("{}: {why}", path.display()))?;
    Ok(ParsedBinary { hash: digest, deps })
}

fn parse_elf_dynamic<E: Endian, H: object::read::elf::FileHeader<Endian = E>>(
    endian: E,
    header: &H,
    sections: &SectionTable<'_, H>,
    bytes: &[u8],
) -> Result<ParsedDeps, String> {
    if let Some((entries, strtab_idx)) = sections
        .dynamic(endian, bytes)
        .map_err(|e| format!("malformed ELF dynamic section: {e}"))?
    {
        let strings = sections
            .strings(endian, bytes, strtab_idx)
            .map_err(|e| format!("malformed ELF dynamic string table: {e}"))?;
        let mut needed = Vec::new();
        let mut rpaths = Vec::new();
        let mut runpaths = Vec::new();
        for entry in entries {
            match entry.tag32(endian) {
                Some(object::elf::DT_NEEDED) => {
                    let s = entry
                        .string(endian, strings)
                        .map_err(|e| format!("malformed DT_NEEDED entry: {e}"))?;
                    let name = std::str::from_utf8(s)
                        .map_err(|_| "non-UTF-8 DT_NEEDED entry".to_string())?;
                    needed.push(name.to_string());
                }
                Some(object::elf::DT_RPATH) => {
                    let s = entry
                        .string(endian, strings)
                        .map_err(|e| format!("malformed DT_RPATH entry: {e}"))?;
                    let val = std::str::from_utf8(s)
                        .map_err(|_| "non-UTF-8 DT_RPATH entry".to_string())?;
                    rpaths.extend(val.split(':').map(str::to_string));
                }
                Some(object::elf::DT_RUNPATH) => {
                    let s = entry
                        .string(endian, strings)
                        .map_err(|e| format!("malformed DT_RUNPATH entry: {e}"))?;
                    let val = std::str::from_utf8(s)
                        .map_err(|_| "non-UTF-8 DT_RUNPATH entry".to_string())?;
                    runpaths.extend(val.split(':').map(str::to_string));
                }
                _ => {}
            }
        }
        return Ok(ParsedDeps::Elf { needed, rpaths, runpaths });
    }
    // Fail closed if section headers are stripped on a dynamically linked ELF.
    let phdrs = header
        .program_headers(endian, bytes)
        .map_err(|e| format!("malformed ELF program headers: {e}"))?;
    if phdrs
        .iter()
        .any(|p| p.p_type(endian) == object::elf::PT_DYNAMIC)
    {
        return Err("dynamically linked ELF binary has stripped dynamic section headers".into());
    }
    Ok(ParsedDeps::Elf {
        needed: Vec::new(),
        rpaths: Vec::new(),
        runpaths: Vec::new(),
    })
}

fn parse_macho_dynamic<M: object::read::macho::MachHeader<Endian = Endianness>>(
    endian: Endianness,
    mut commands: object::read::macho::LoadCommandIterator<'_, Endianness>,
) -> Result<ParsedDeps, String> {
    let _ = std::marker::PhantomData::<M>;
    let mut dylibs = Vec::new();
    let mut rpaths = Vec::new();
    while let Some(command) = commands
        .next()
        .map_err(|e| format!("malformed Mach-O load commands: {e}"))?
    {
        match command.cmd() {
            object::macho::LC_LOAD_DYLIB
            | object::macho::LC_REEXPORT_DYLIB
            | object::macho::LC_LAZY_LOAD_DYLIB
            | object::macho::LC_LOAD_UPWARD_DYLIB => {
                if let Some(dylib) = command
                    .dylib()
                    .map_err(|e| format!("malformed Mach-O dylib command: {e}"))?
                {
                    let raw = command
                        .string(endian, dylib.dylib.name)
                        .map_err(|e| format!("malformed Mach-O dylib name: {e}"))?;
                    let name = std::str::from_utf8(raw)
                        .map_err(|_| "non-UTF-8 Mach-O dylib name".to_string())?;
                    dylibs.push((name.to_string(), false));
                }
            }
            object::macho::LC_LOAD_WEAK_DYLIB => {
                if let Some(dylib) = command
                    .dylib()
                    .map_err(|e| format!("malformed Mach-O weak dylib command: {e}"))?
                {
                    let raw = command
                        .string(endian, dylib.dylib.name)
                        .map_err(|e| format!("malformed Mach-O weak dylib name: {e}"))?;
                    let name = std::str::from_utf8(raw)
                        .map_err(|_| "non-UTF-8 Mach-O weak dylib name".to_string())?;
                    dylibs.push((name.to_string(), true));
                }
            }
            object::macho::LC_RPATH => {
                let rpath: &object::macho::RpathCommand<Endianness> = command
                    .data()
                    .map_err(|e| format!("malformed Mach-O LC_RPATH: {e}"))?;
                let raw = command
                    .string(endian, rpath.path)
                    .map_err(|e| format!("malformed Mach-O LC_RPATH string: {e}"))?;
                let val = std::str::from_utf8(raw)
                    .map_err(|_| "non-UTF-8 Mach-O LC_RPATH".to_string())?;
                rpaths.push(val.to_string());
            }
            _ => {}
        }
    }
    Ok(ParsedDeps::MachO { dylibs, rpaths })
}

fn parse_pe_imports_from_table(
    table: Option<object::read::pe::ImportTable<'_>>,
) -> Result<ParsedDeps, String> {
    let mut imports = Vec::new();
    if let Some(table) = table {
        let mut descs = table
            .descriptors()
            .map_err(|e| format!("malformed PE import descriptors: {e}"))?;
        while let Some(desc) = descs
            .next()
            .map_err(|e| format!("malformed PE import descriptor: {e}"))?
        {
            let raw = table
                .name(desc.name.get(object::LittleEndian))
                .map_err(|e| format!("malformed PE import DLL name: {e}"))?;
            let name = std::str::from_utf8(raw)
                .map_err(|_| "non-UTF-8 PE import DLL name".to_string())?;
            imports.push(name.to_string());
        }
    }
    Ok(ParsedDeps::Pe { imports })
}

fn parse_dynamic_deps(bytes: &[u8]) -> Result<ParsedDeps, String> {
    let obj = ObjectFile::parse(bytes)
        .map_err(|e| format!("unrecognized executable format: {e}"))?;
    match obj {
        ObjectFile::Elf64(file) => parse_elf_64(&file, bytes),
        ObjectFile::Elf32(file) => parse_elf_32(&file, bytes),
        ObjectFile::MachO64(file) => parse_macho_64(&file),
        ObjectFile::MachO32(file) => parse_macho_32(&file),
        ObjectFile::Pe64(file) => parse_pe_64(&file),
        ObjectFile::Pe32(file) => parse_pe_32(&file),
        _ => Err("unsupported executable binary format for verdict caching".into()),
    }
}

fn parse_elf_64(file: &ElfFile64<'_, Endianness>, bytes: &[u8]) -> Result<ParsedDeps, String> {
    parse_elf_dynamic(file.endian(), file.elf_header(), file.elf_section_table(), bytes)
}

fn parse_elf_32(file: &ElfFile32<'_, Endianness>, bytes: &[u8]) -> Result<ParsedDeps, String> {
    parse_elf_dynamic(file.endian(), file.elf_header(), file.elf_section_table(), bytes)
}

fn parse_macho_64(file: &MachOFile64<'_, Endianness>) -> Result<ParsedDeps, String> {
    let commands = file
        .macho_load_commands()
        .map_err(|e| format!("malformed Mach-O64 load commands: {e}"))?;
    parse_macho_dynamic::<object::macho::MachHeader64<Endianness>>(file.endian(), commands)
}

fn parse_macho_32(file: &MachOFile32<'_, Endianness>) -> Result<ParsedDeps, String> {
    let commands = file
        .macho_load_commands()
        .map_err(|e| format!("malformed Mach-O32 load commands: {e}"))?;
    parse_macho_dynamic::<object::macho::MachHeader32<Endianness>>(file.endian(), commands)
}

fn parse_pe_64(file: &PeFile64<'_>) -> Result<ParsedDeps, String> {
    let table = file
        .import_table()
        .map_err(|e| format!("malformed PE64 import table: {e}"))?;
    parse_pe_imports_from_table(table)
}

fn parse_pe_32(file: &PeFile32<'_>) -> Result<ParsedDeps, String> {
    let table = file
        .import_table()
        .map_err(|e| format!("malformed PE32 import table: {e}"))?;
    parse_pe_imports_from_table(table)
}

/// Returns true if an environment variable that injects arbitrary libraries
/// into the child process is set and non-empty.
fn has_loader_injection_env(env: &BTreeMap<OsString, OsString>) -> Option<&'static str> {
    ["LD_PRELOAD", "LD_AUDIT", "DYLD_INSERT_LIBRARIES"]
        .into_iter()
        .find(|&var| env.get(OsStr::new(var)).is_some_and(|v| !v.is_empty()))
}

fn env_search_dirs(env: &BTreeMap<OsString, OsString>, key: &str, cwd: &Path) -> Vec<PathBuf> {
    let Some(val) = env.get(OsStr::new(key)) else {
        return Vec::new();
    };
    if val.is_empty() {
        return Vec::new();
    }
    std::env::split_paths(val)
        .map(|p| if p.as_os_str().is_empty() { cwd.to_path_buf() } else { p })
        .collect()
}

fn expand_elf_rpath_entry(raw: &str, origin: &Path, cwd: &Path) -> Result<PathBuf, String> {
    if raw.is_empty() {
        return Ok(cwd.to_path_buf());
    }
    let origin_str = origin
        .to_str()
        .ok_or_else(|| "non-UTF-8 binary directory for $ORIGIN expansion".to_string())?;
    let expanded = raw
        .replace("${ORIGIN}", origin_str)
        .replace("$ORIGIN", origin_str);
    if expanded.contains('$') {
        return Err(format!("unsupported ELF dynamic linker token in `{raw}`"));
    }
    let p = PathBuf::from(expanded);
    Ok(if p.is_absolute() { p } else { cwd.join(p) })
}

fn is_elf_system_dir(dir: &Path) -> bool {
    let norm = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let Some(s) = norm.to_str() else {
        return false;
    };
    let s = s.trim_end_matches('/');
    if matches!(s, "/lib" | "/lib64" | "/usr/lib" | "/usr/lib64") {
        return true;
    }
    for prefix in ["/lib/", "/usr/lib/"] {
        if let Some(rest) = s.strip_prefix(prefix)
            && !rest.contains('/')
            && (rest.ends_with("-linux-gnu") || rest.ends_with("-linux-musl"))
        {
            return true;
        }
    }
    false
}

fn is_standard_elf_system_lib(name: &str) -> bool {
    if name.contains('/') || name.contains('\\') || matches!(name, "" | "." | "..") {
        return false;
    }
    const PREFIXES: &[&str] = &[
        "libc.so",
        "libm.so",
        "libpthread.so",
        "libdl.so",
        "librt.so",
        "libgcc_s.so",
        "libstdc++.so",
        "libutil.so",
        "libresolv.so",
        "libnsl.so",
        "ld-linux",
        "ld-musl",
        "linux-vdso.so",
    ];
    if PREFIXES.iter().any(|p| name.starts_with(p)) {
        return true;
    }
    // Check standard OS system library directories as a fallback for system
    // libraries like `libz.so.1`, `libcrypto.so.3`, etc.
    const SYSTEM_DIRS: &[&str] = &[
        "/lib",
        "/lib64",
        "/usr/lib",
        "/usr/lib64",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/aarch64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/lib/x86_64-linux-musl",
        "/usr/lib/x86_64-linux-musl",
        "/lib/aarch64-linux-musl",
        "/usr/lib/aarch64-linux-musl",
    ];
    SYSTEM_DIRS
        .iter()
        .any(|dir| Path::new(dir).join(name).is_file())
}

fn is_macho_system_path(path: &str) -> bool {
    path.starts_with("/usr/lib/") || path.starts_with("/System/Library/")
}

fn is_windows_system_dll(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const EXACT: &[&str] = &[
        "kernel32.dll",
        "ntdll.dll",
        "bcrypt.dll",
        "bcryptprimitives.dll",
        "advapi32.dll",
        "ws2_32.dll",
        "userenv.dll",
        "user32.dll",
        "shell32.dll",
        "ole32.dll",
        "crypt32.dll",
        "secur32.dll",
        "ucrtbase.dll",
        "msvcrt.dll",
        "dbghelp.dll",
        "Synchronization.dll",
        "synchronization.dll",
    ];
    if EXACT.contains(&lower.as_str())
        || lower.starts_with("api-ms-win-")
        || lower.starts_with("ext-ms-win-")
        || lower.starts_with("vcruntime")
        || lower.starts_with("msvcp")
    {
        return true;
    }
    if let Some(root) = std::env::var_os("SystemRoot").or_else(|| std::env::var_os("WINDIR")) {
        let sys32 = PathBuf::from(root).join("System32");
        if sys32.join(name).is_file() {
            return true;
        }
    }
    false
}

/// Computes the BLAKE3 digest of `exe` and all transitive non-system local
/// dynamic library dependencies reachable in the child's effective environment.
/// Fails closed if `exe` is unreadable/unrecognized, loader injection env vars
/// are set, or any non-system dynamic library cannot be resolved.
pub fn fingerprint_binary(
    exe: &Path,
    env: &BTreeMap<OsString, OsString>,
    cwd: &Path,
    memo: Option<&DepHashMemo>,
) -> Result<BinaryFingerprint, String> {
    if let Some(var) = has_loader_injection_env(env) {
        return Err(format!("loader injection variable {var} is set"));
    }
    let local_memo;
    let memo = match memo {
        Some(m) => m,
        None => {
            local_memo = DepHashMemo::new();
            &local_memo
        }
    };
    let root_canon = fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let root_parsed = memo.load_and_parse(&root_canon)?;
    let exe_hash = root_parsed.hash.clone();
    let exe_dir = root_canon.parent().unwrap_or(cwd).to_path_buf();

    let ld_dirs = env_search_dirs(env, "LD_LIBRARY_PATH", cwd);
    let dyld_dirs = env_search_dirs(env, "DYLD_LIBRARY_PATH", cwd);
    let dyld_fallback_dirs = env_search_dirs(env, "DYLD_FALLBACK_LIBRARY_PATH", cwd);
    let path_dirs = env_search_dirs(env, "PATH", cwd);

    let mut visited: HashSet<PathBuf> = HashSet::new();
    visited.insert(root_canon.clone());
    let mut local_deps: BTreeMap<String, String> = BTreeMap::new();
    // Queue items: `(file_path, parsed, accumulated_rpaths)`
    let mut queue: VecDeque<(PathBuf, ParsedBinary, Vec<PathBuf>)> = VecDeque::new();
    queue.push_back((root_canon, root_parsed, Vec::new()));

    while let Some((current_path, parsed, inherited_rpaths)) = queue.pop_front() {
        let current_dir = current_path.parent().unwrap_or(cwd);
        match parsed.deps {
            ParsedDeps::Elf {
                needed,
                rpaths,
                runpaths,
            } => {
                let mut resolved_rpaths = Vec::with_capacity(rpaths.len());
                for r in &rpaths {
                    resolved_rpaths.push(expand_elf_rpath_entry(r, current_dir, cwd)?);
                }
                let mut resolved_runpaths = Vec::with_capacity(runpaths.len());
                for r in &runpaths {
                    resolved_runpaths.push(expand_elf_rpath_entry(r, current_dir, cwd)?);
                }
                let mut search_dirs: Vec<PathBuf> = Vec::new();
                if resolved_runpaths.is_empty() {
                    search_dirs.extend(resolved_rpaths.iter().cloned());
                    search_dirs.extend(inherited_rpaths.iter().cloned());
                    search_dirs.extend(ld_dirs.iter().cloned());
                } else {
                    search_dirs.extend(ld_dirs.iter().cloned());
                    search_dirs.extend(resolved_runpaths.iter().cloned());
                }
                let next_inherited = if resolved_runpaths.is_empty() {
                    let mut combined = resolved_rpaths;
                    combined.extend(inherited_rpaths);
                    combined
                } else {
                    Vec::new()
                };

                for lib in needed {
                    let found: Option<(PathBuf, bool)> = if lib.contains('/') {
                        let p = PathBuf::from(&lib);
                        let p = if p.is_absolute() { p } else { cwd.join(p) };
                        let sys = p.parent().is_some_and(is_elf_system_dir);
                        if p.is_file() {
                            Some((p, sys))
                        } else if sys {
                            None
                        } else {
                            return Err(format!("missing linked shared library `{lib}`"));
                        }
                    } else {
                        let mut hit = None;
                        for dir in &search_dirs {
                            let candidate = dir.join(&lib);
                            if candidate.is_file() {
                                hit = Some((candidate, is_elf_system_dir(dir)));
                                break;
                            }
                        }
                        hit
                    };

                    match found {
                        Some((_, true)) => {
                            // Resolved inside a standard system directory.
                        }
                        Some((path, false)) => {
                            let canon = fs::canonicalize(&path).unwrap_or(path);
                            if visited.insert(canon.clone()) {
                                if local_deps.len() >= MAX_TRANSITIVE_DEPS {
                                    return Err("exceeded maximum transitive shared library limit".into());
                                }
                                let dep_parsed = memo.load_and_parse(&canon)?;
                                local_deps.insert(
                                    format!("{lib}::{}", canon.to_string_lossy()),
                                    dep_parsed.hash.clone(),
                                );
                                queue.push_back((canon, dep_parsed, next_inherited.clone()));
                            }
                        }
                        None => {
                            if !is_standard_elf_system_lib(&lib) {
                                return Err(format!("unresolved dynamic library `{lib}`"));
                            }
                        }
                    }
                }
            }
            ParsedDeps::MachO { dylibs, rpaths } => {
                let mut active_rpaths = inherited_rpaths;
                for raw in rpaths {
                    let expanded = expand_macho_path(&raw, current_dir, &exe_dir)?;
                    active_rpaths.push(expanded);
                }
                for (lib, weak) in dylibs {
                    let basename = Path::new(&lib).file_name().and_then(OsStr::to_str);
                    // `DYLD_LIBRARY_PATH` overrides even system paths by basename.
                    let mut hit: Option<PathBuf> = None;
                    if let Some(base) = basename {
                        for dir in &dyld_dirs {
                            let cand = dir.join(base);
                            if cand.is_file() {
                                hit = Some(cand);
                                break;
                            }
                        }
                    }
                    if hit.is_none() && is_macho_system_path(&lib) {
                        continue;
                    }
                    if hit.is_none() {
                        if let Some(rest) = lib.strip_prefix("@rpath/") {
                            for dir in active_rpaths.iter().chain(dyld_fallback_dirs.iter()) {
                                let cand = dir.join(rest);
                                if cand.is_file() {
                                    hit = Some(cand);
                                    break;
                                }
                            }
                        } else if lib.starts_with("@loader_path/")
                            || lib.starts_with("@executable_path/")
                        {
                            let cand = expand_macho_path(&lib, current_dir, &exe_dir)?;
                            if cand.is_file() {
                                hit = Some(cand);
                            }
                        } else {
                            let cand = PathBuf::from(&lib);
                            if cand.is_absolute() && cand.is_file() {
                                hit = Some(cand);
                            } else if let Some(base) = basename {
                                for dir in dyld_fallback_dirs.iter() {
                                    let c = dir.join(base);
                                    if c.is_file() {
                                        hit = Some(c);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    match hit {
                        Some(path) => {
                            let path_str = path.to_string_lossy();
                            if is_macho_system_path(&path_str) {
                                continue;
                            }
                            let canon = fs::canonicalize(&path).unwrap_or(path);
                            if visited.insert(canon.clone()) {
                                if local_deps.len() >= MAX_TRANSITIVE_DEPS {
                                    return Err("exceeded maximum transitive dylib limit".into());
                                }
                                let dep_parsed = memo.load_and_parse(&canon)?;
                                local_deps.insert(
                                    format!("{lib}::{}", canon.to_string_lossy()),
                                    dep_parsed.hash.clone(),
                                );
                                queue.push_back((canon, dep_parsed, active_rpaths.clone()));
                            }
                        }
                        None if weak => {}
                        None => return Err(format!("unresolved Mach-O dynamic library `{lib}`")),
                    }
                }
            }
            ParsedDeps::Pe { imports } => {
                let win_root = std::env::var_os("SystemRoot")
                    .or_else(|| std::env::var_os("WINDIR"))
                    .map(|v| PathBuf::from(v).to_string_lossy().to_ascii_lowercase());
                let is_win_sys_dir = |dir: &Path| {
                    win_root.as_deref().is_some_and(|root| {
                        dir.to_string_lossy().to_ascii_lowercase().starts_with(root)
                    })
                };
                for dll in imports {
                    let mut hit: Option<PathBuf> = None;
                    for dir in std::iter::once(&exe_dir).chain(path_dirs.iter()) {
                        if is_win_sys_dir(dir) {
                            continue;
                        }
                        let cand = dir.join(&dll);
                        if cand.is_file() {
                            hit = Some(cand);
                            break;
                        }
                    }
                    match hit {
                        Some(path) => {
                            let canon = fs::canonicalize(&path).unwrap_or(path);
                            if visited.insert(canon.clone()) {
                                if local_deps.len() >= MAX_TRANSITIVE_DEPS {
                                    return Err("exceeded maximum transitive DLL limit".into());
                                }
                                let dep_parsed = memo.load_and_parse(&canon)?;
                                local_deps.insert(
                                    format!("{}::{}", dll.to_ascii_lowercase(), canon.to_string_lossy()),
                                    dep_parsed.hash.clone(),
                                );
                                queue.push_back((canon, dep_parsed, Vec::new()));
                            }
                        }
                        None => {
                            if !is_windows_system_dll(&dll) {
                                return Err(format!("unresolved PE dynamic library `{dll}`"));
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(BinaryFingerprint {
        exe_hash,
        local_deps: local_deps.into_iter().collect(),
    })
}

fn expand_macho_path(raw: &str, loader_dir: &Path, exe_dir: &Path) -> Result<PathBuf, String> {
    if let Some(rest) = raw.strip_prefix("@loader_path/") {
        return Ok(loader_dir.join(rest));
    }
    if raw == "@loader_path" {
        return Ok(loader_dir.to_path_buf());
    }
    if let Some(rest) = raw.strip_prefix("@executable_path/") {
        return Ok(exe_dir.join(rest));
    }
    if raw == "@executable_path" {
        return Ok(exe_dir.to_path_buf());
    }
    if raw.starts_with('@') {
        return Err(format!("unsupported Mach-O path token in `{raw}`"));
    }
    Ok(PathBuf::from(raw))
}

// ---------------------------------------------------------------------
// Effective child environment & key derivation

/// Builds the exact environment a child test binary inherits: current process
/// environment overlaid by `overrides` in order (last value wins).
pub fn effective_child_env<I>(inherited: I, overrides: &[(OsString, OsString)]) -> BTreeMap<OsString, OsString>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut map: BTreeMap<OsString, OsString> = inherited.into_iter().collect();
    for (k, v) in overrides {
        map.insert(k.clone(), v.clone());
    }
    map
}

/// Strictly vetted environment variables excluded from the verdict cache key.
///
/// Conservative by design: only Forge's own test-cache control variables,
/// jobserver pipe descriptors, and shell parent-cwd metadata (the test's real
/// working directory is hashed explicitly) are excluded. Every variable that
/// could alter test behavior (`CARGO_*`, `RUST_*`, user vars, `NO_COLOR`,
/// `PATH`, `LD_LIBRARY_PATH`, etc.) is preserved verbatim.
pub fn is_excluded_volatile_env(key: &OsStr) -> bool {
    let Some(name) = key.to_str() else {
        return false;
    };
    matches!(
        name,
        "FORGE_TEST_CACHE"
            | "FORGE_TEST_CACHE_MAX_BYTES"
            | "FORGE_TEST_CACHE_SKIP"
            | "CARGO_MAKEFLAGS"
            | "MAKEFLAGS"
            | "MFLAGS"
            | "SHLVL"
            | "_"
            | "OLDPWD"
            | "PWD"
    )
}

/// Computes a deterministic digest of the child environment plus content hashes
/// of every `CARGO_BIN_EXE_*` binary present in the environment.
pub fn hash_effective_env_and_bin_exes(
    env: &BTreeMap<OsString, OsString>,
    cwd: &Path,
    memo: Option<&DepHashMemo>,
) -> Result<String, String> {
    let mut h = Hasher::derive_key("forge test verdict env v1");
    h.field(CACHE_KEY_VERSION.to_le_bytes());

    // 1. All effective child environment variables in sorted key order.
    let mut count = 0u64;
    let mut bin_exes: Vec<(&OsStr, &OsStr)> = Vec::new();
    for (k, v) in env {
        if is_excluded_volatile_env(k) {
            continue;
        }
        h.field(k.as_encoded_bytes());
        h.field(v.as_encoded_bytes());
        count += 1;
        if k.to_str().is_some_and(|s| s.starts_with("CARGO_BIN_EXE_")) {
            bin_exes.push((k.as_os_str(), v.as_os_str()));
        }
    }
    h.field(count.to_le_bytes());

    // 2. Content hashes (and local shared lib deps) of every `CARGO_BIN_EXE_*`.
    h.field((bin_exes.len() as u64).to_le_bytes());
    for (k, v) in bin_exes {
        let raw_path = Path::new(v);
        let bin_path = if raw_path.is_absolute() {
            raw_path.to_path_buf()
        } else {
            cwd.join(raw_path)
        };
        let fp = fingerprint_binary(&bin_path, env, cwd, memo).map_err(|why| {
            format!(
                "cannot fingerprint {} ({}): {why}",
                k.to_string_lossy(),
                bin_path.display()
            )
        })?;
        h.field(k.as_encoded_bytes());
        h.field(&fp.exe_hash);
        h.field((fp.local_deps.len() as u64).to_le_bytes());
        for (dep_name, dep_hash) in &fp.local_deps {
            h.field(dep_name);
            h.field(dep_hash);
        }
    }

    Ok(h.hex())
}

/// Precomputed per-binary inputs shared across all test cases of that binary.
#[derive(Debug, Clone)]
pub struct PreparedBinary {
    pub binary_id: String,
    pub target_triple: String,
    pub profile: String,
    pub cwd_bytes: Vec<u8>,
    pub custom_harness: bool,
    pub proc_macro: bool,
    pub binary_fp: BinaryFingerprint,
    pub env_digest: String,
}

/// Whether a test binary is eligible for verdict caching.
#[derive(Debug, Clone)]
pub enum BinaryCacheState {
    Eligible(PreparedBinary),
    Ineligible(String),
}

impl PreparedBinary {
    fn feed_common(&self, h: &mut Hasher) {
        h.field(CACHE_KEY_VERSION.to_le_bytes());
        h.field(std::env::consts::OS);
        h.field(std::env::consts::ARCH);
        h.field(std::env::consts::FAMILY);
        h.field(&self.target_triple);
        h.field(&self.profile);
        h.field(&self.binary_id);
        h.field(&self.cwd_bytes);
        h.field([u8::from(self.custom_harness), u8::from(self.proc_macro)]);
        h.field(&self.binary_fp.exe_hash);
        h.field((self.binary_fp.local_deps.len() as u64).to_le_bytes());
        for (dep_name, dep_hash) in &self.binary_fp.local_deps {
            h.field(dep_name);
            h.field(dep_hash);
        }
        h.field(&self.env_digest);
    }
}

impl BinaryCacheState {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn ineligible_reason(&self) -> Option<&str> {
        match self {
            Self::Eligible(_) => None,
            Self::Ineligible(why) => Some(why.as_str()),
        }
    }
}

/// Prepares a test binary for caching, failing closed if it uses a custom
/// runner, is skipped by `FORGE_TEST_CACHE_SKIP`, or cannot be fingerprinted.
pub fn prepare_binary(
    binary: &Binary,
    target_triple: &str,
    profile: &str,
    skip: &SkipMatcher,
    memo: &DepHashMemo,
) -> BinaryCacheState {
    prepare_binary_with_env(binary, target_triple, profile, skip, memo, std::env::vars_os())
}

/// Like [`prepare_binary`] with an explicit inherited environment (for tests).
pub fn prepare_binary_with_env<I>(
    binary: &Binary,
    target_triple: &str,
    profile: &str,
    skip: &SkipMatcher,
    memo: &DepHashMemo,
    inherited_env: I,
) -> BinaryCacheState
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    if !binary.runner.is_empty() {
        return BinaryCacheState::Ineligible("custom target runner configured".into());
    }
    if skip.matches_binary(&binary.id) {
        return BinaryCacheState::Ineligible("matched FORGE_TEST_CACHE_SKIP".into());
    }
    let cwd_canon = fs::canonicalize(&binary.cwd).unwrap_or_else(|_| binary.cwd.clone());
    let env = effective_child_env(inherited_env, &binary.env);
    let binary_fp = match fingerprint_binary(&binary.exe, &env, &cwd_canon, Some(memo)) {
        Ok(fp) => fp,
        Err(why) => return BinaryCacheState::Ineligible(why),
    };
    let env_digest = match hash_effective_env_and_bin_exes(&env, &cwd_canon, Some(memo)) {
        Ok(d) => d,
        Err(why) => return BinaryCacheState::Ineligible(why),
    };
    BinaryCacheState::Eligible(PreparedBinary {
        binary_id: binary.id.clone(),
        target_triple: target_triple.to_string(),
        profile: profile.to_string(),
        cwd_bytes: cwd_canon.as_os_str().as_encoded_bytes().to_vec(),
        custom_harness: binary.custom_harness,
        proc_macro: binary.proc_macro,
        binary_fp,
        env_digest,
    })
}

/// Verdict cache key for a single test case in `forge test --fast`.
pub fn fast_case_key(
    bin: &PreparedBinary,
    case_name: &str,
    ignored: bool,
    no_capture: bool,
    show_output: bool,
    quiet: bool,
    harness: &[String],
) -> String {
    let mut h = Hasher::derive_key("forge test verdict cache v1");
    h.field("fast-case");
    h.field(if no_capture { "split" } else { "merged" });
    bin.feed_common(&mut h);
    h.field(case_name);
    h.field([
        u8::from(ignored),
        u8::from(no_capture),
        u8::from(show_output),
        u8::from(quiet),
    ]);
    h.field((harness.len() as u64).to_le_bytes());
    for arg in harness {
        h.field(arg);
    }
    h.hex()
}

/// Verdict cache key for a whole-binary custom harness in `forge test --fast`.
pub fn fast_whole_key(bin: &PreparedBinary, whole_args: &[String], no_capture: bool) -> String {
    let mut h = Hasher::derive_key("forge test verdict cache v1");
    h.field("fast-whole");
    h.field(if no_capture { "split" } else { "merged" });
    bin.feed_common(&mut h);
    h.field([u8::from(no_capture)]);
    h.field((whole_args.len() as u64).to_le_bytes());
    for arg in whole_args {
        h.field(arg);
    }
    h.hex()
}

/// Verdict cache key for a test binary run in plain `forge test`.
pub fn plain_binary_key(bin: &PreparedBinary, args: &[String]) -> String {
    let mut h = Hasher::derive_key("forge test verdict cache v1");
    h.field("plain-binary");
    h.field("split");
    bin.feed_common(&mut h);
    h.field((args.len() as u64).to_le_bytes());
    for arg in args {
        h.field(arg);
    }
    h.hex()
}

/// Cache key for test-list discovery (`<binary> --list`) in `forge test --fast`.
pub fn discovery_key(bin: &PreparedBinary) -> String {
    let mut h = Hasher::derive_key("forge test discovery cache v1");
    bin.feed_common(&mut h);
    h.hex()
}

// ---------------------------------------------------------------------
// Record encoding / decoding (integrity-checked)

/// Stored record of a passing test execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerdictRecord {
    pub duration_ns: u64,
    pub created_secs: u64,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Stored record of test discovery for one binary in `forge test --fast`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CachedDiscovery {
    Tests(Vec<(String, bool)>),
    CustomHarness(String),
}

fn compute_checksum(header_prefix: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(header_prefix);
    h.update(payload);
    *h.finalize().as_bytes()
}

/// Serializes a passing [`VerdictRecord`] with magic, version, optional zstd
/// compression, and a full BLAKE3 integrity checksum. Returns `None` if the
/// combined output exceeds [`MAX_RECORD_COMBINED_BYTES`].
pub fn encode_verdict(rec: &VerdictRecord) -> Option<Vec<u8>> {
    let combined_len = rec.stdout.len().checked_add(rec.stderr.len())?;
    if combined_len > MAX_RECORD_COMBINED_BYTES {
        return None;
    }
    let stdout_len = u32::try_from(rec.stdout.len()).ok()?;
    let stderr_len = u32::try_from(rec.stderr.len()).ok()?;

    let mut raw = Vec::with_capacity(combined_len);
    raw.extend_from_slice(&rec.stdout);
    raw.extend_from_slice(&rec.stderr);

    let (flags, payload) = if combined_len >= MIN_COMPRESS_BYTES {
        match zstd::bulk::compress(&raw, 3) {
            Ok(compressed) if compressed.len() < raw.len() => (FLAG_COMPRESSED, compressed),
            _ => (0u32, raw),
        }
    } else {
        (0u32, raw)
    };
    let payload_len = u32::try_from(payload.len()).ok()?;

    let mut out = Vec::with_capacity(VERDICT_HEADER_LEN + payload.len());
    out.extend_from_slice(VERDICT_MAGIC);
    out.extend_from_slice(&VERDICT_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&rec.duration_ns.to_le_bytes());
    out.extend_from_slice(&rec.created_secs.to_le_bytes());
    out.extend_from_slice(&stdout_len.to_le_bytes());
    out.extend_from_slice(&stderr_len.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    debug_assert_eq!(out.len(), 48);

    let checksum = compute_checksum(&out[..48], &payload);
    out.extend_from_slice(&checksum);
    debug_assert_eq!(out.len(), VERDICT_HEADER_LEN);
    out.extend_from_slice(&payload);
    Some(out)
}

/// Validates and decodes a `.verdict` record, failing closed on any bad magic,
/// version, flag, size bound, checksum mismatch, or decompression error.
pub fn decode_verdict(bytes: &[u8]) -> Result<VerdictRecord, &'static str> {
    if bytes.len() < VERDICT_HEADER_LEN {
        return Err("verdict record truncated");
    }
    if &bytes[0..8] != VERDICT_MAGIC {
        return Err("verdict magic mismatch");
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != VERDICT_FORMAT_VERSION {
        return Err("unsupported verdict format version");
    }
    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if flags & !FLAG_COMPRESSED != 0 {
        return Err("unknown verdict flags");
    }
    let duration_ns = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let created_secs = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let stdout_len = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    let stderr_len = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
    let reserved = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    if reserved != 0 {
        return Err("non-zero verdict reserved field");
    }
    let combined_len = stdout_len
        .checked_add(stderr_len)
        .ok_or("verdict length overflow")?;
    if combined_len > MAX_RECORD_COMBINED_BYTES {
        return Err("verdict uncompressed length exceeds cap");
    }
    if bytes.len() != VERDICT_HEADER_LEN.saturating_add(payload_len) {
        return Err("verdict payload length mismatch");
    }
    let payload = &bytes[VERDICT_HEADER_LEN..];
    let expected = compute_checksum(&bytes[0..48], payload);
    if bytes[48..80] != expected {
        return Err("verdict checksum mismatch");
    }

    let raw = if flags & FLAG_COMPRESSED != 0 {
        let decompressed = zstd::bulk::decompress(payload, combined_len)
            .map_err(|_| "verdict zstd decompression failed")?;
        if decompressed.len() != combined_len {
            return Err("verdict decompressed length mismatch");
        }
        decompressed
    } else {
        if payload.len() != combined_len {
            return Err("verdict raw payload length mismatch");
        }
        payload.to_vec()
    };

    let mut stdout = raw;
    let stderr = stdout.split_off(stdout_len);
    Ok(VerdictRecord {
        duration_ns,
        created_secs,
        stdout,
        stderr,
    })
}

/// Serializes a [`CachedDiscovery`] record. Returns `None` if it exceeds caps.
pub fn encode_discovery(disc: &CachedDiscovery) -> Option<Vec<u8>> {
    let mut raw = Vec::new();
    let kind_flag = match disc {
        CachedDiscovery::Tests(tests) => {
            if tests.len() > MAX_DISCOVERY_TEST_COUNT {
                return None;
            }
            raw.extend_from_slice(&u32::try_from(tests.len()).ok()?.to_le_bytes());
            for (name, ignored) in tests {
                raw.push(u8::from(*ignored));
                raw.extend_from_slice(&u32::try_from(name.len()).ok()?.to_le_bytes());
                raw.extend_from_slice(name.as_bytes());
                if raw.len() > MAX_DISCOVERY_PAYLOAD_BYTES {
                    return None;
                }
            }
            0u32
        }
        CachedDiscovery::CustomHarness(why) => {
            if why.len() > MAX_DISCOVERY_PAYLOAD_BYTES {
                return None;
            }
            raw.extend_from_slice(why.as_bytes());
            DISCOVERY_FLAG_CUSTOM_HARNESS
        }
    };
    let uncompressed_len = u32::try_from(raw.len()).ok()?;
    let (comp_flag, payload) = if raw.len() >= MIN_COMPRESS_BYTES {
        match zstd::bulk::compress(&raw, 3) {
            Ok(compressed) if compressed.len() < raw.len() => (FLAG_COMPRESSED, compressed),
            _ => (0u32, raw),
        }
    } else {
        (0u32, raw)
    };
    let flags = kind_flag | comp_flag;
    let payload_len = u32::try_from(payload.len()).ok()?;

    let mut out = Vec::with_capacity(DISCOVERY_HEADER_LEN + payload.len());
    out.extend_from_slice(DISCOVERY_MAGIC);
    out.extend_from_slice(&DISCOVERY_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&uncompressed_len.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    debug_assert_eq!(out.len(), 28);

    let checksum = compute_checksum(&out[..28], &payload);
    out.extend_from_slice(&checksum);
    debug_assert_eq!(out.len(), DISCOVERY_HEADER_LEN);
    out.extend_from_slice(&payload);
    Some(out)
}

/// Validates and decodes a `.list` discovery record.
pub fn decode_discovery(bytes: &[u8]) -> Result<CachedDiscovery, &'static str> {
    if bytes.len() < DISCOVERY_HEADER_LEN {
        return Err("discovery record truncated");
    }
    if &bytes[0..8] != DISCOVERY_MAGIC {
        return Err("discovery magic mismatch");
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != DISCOVERY_FORMAT_VERSION {
        return Err("unsupported discovery format version");
    }
    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if flags & !(FLAG_COMPRESSED | DISCOVERY_FLAG_CUSTOM_HARNESS) != 0 {
        return Err("unknown discovery flags");
    }
    let uncompressed_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let reserved = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    if reserved != 0 {
        return Err("non-zero discovery reserved field");
    }
    if uncompressed_len > MAX_DISCOVERY_PAYLOAD_BYTES {
        return Err("discovery uncompressed length exceeds cap");
    }
    if bytes.len() != DISCOVERY_HEADER_LEN.saturating_add(payload_len) {
        return Err("discovery payload length mismatch");
    }
    let payload = &bytes[DISCOVERY_HEADER_LEN..];
    let expected = compute_checksum(&bytes[0..28], payload);
    if bytes[28..60] != expected {
        return Err("discovery checksum mismatch");
    }

    let raw = if flags & FLAG_COMPRESSED != 0 {
        let decompressed = zstd::bulk::decompress(payload, uncompressed_len)
            .map_err(|_| "discovery zstd decompression failed")?;
        if decompressed.len() != uncompressed_len {
            return Err("discovery decompressed length mismatch");
        }
        decompressed
    } else {
        if payload.len() != uncompressed_len {
            return Err("discovery raw payload length mismatch");
        }
        payload.to_vec()
    };

    if flags & DISCOVERY_FLAG_CUSTOM_HARNESS != 0 {
        let why = String::from_utf8(raw).map_err(|_| "non-UTF-8 discovery custom harness message")?;
        return Ok(CachedDiscovery::CustomHarness(why));
    }

    if raw.len() < 4 {
        return Err("discovery test list truncated");
    }
    let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    if count > MAX_DISCOVERY_TEST_COUNT {
        return Err("discovery test count exceeds cap");
    }
    let mut pos = 4usize;
    let mut tests = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        if pos + 5 > raw.len() {
            return Err("discovery test entry truncated");
        }
        let ignored = match raw[pos] {
            0 => false,
            1 => true,
            _ => return Err("invalid discovery ignored flag"),
        };
        let len = u32::from_le_bytes(raw[pos + 1..pos + 5].try_into().unwrap()) as usize;
        pos += 5;
        if pos + len > raw.len() {
            return Err("discovery test name truncated");
        }
        let name = std::str::from_utf8(&raw[pos..pos + len])
            .map_err(|_| "non-UTF-8 discovery test name")?
            .to_string();
        pos += len;
        tests.push((name, ignored));
    }
    if pos != raw.len() {
        return Err("trailing bytes in discovery record");
    }
    Ok(CachedDiscovery::Tests(tests))
}

// ---------------------------------------------------------------------
// Disk store with atomic writes & bounded LRU/mtime eviction

/// Summary of an LRU eviction sweep over `v2/test-verdicts/`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EvictionStats {
    pub removed_entries: usize,
    pub bytes_freed: u64,
    pub kept_entries: usize,
    pub bytes_left: u64,
}

/// Content-addressed on-disk store for test verdicts and discovery records.
pub struct VerdictStore {
    v2_root: PathBuf,
    dir: PathBuf,
    max_bytes: u64,
    max_entries: usize,
    written_bytes: AtomicU64,
    writes: AtomicUsize,
}

struct TempGuard(Option<PathBuf>);

impl TempGuard {
    fn new(path: PathBuf) -> Self {
        Self(Some(path))
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

impl VerdictStore {
    /// Opens a verdict store backed by `store_root` (`<store_root>/v2/test-verdicts`).
    pub fn open(store_root: &Path, max_bytes: u64) -> Self {
        Self::open_with_limits(store_root, max_bytes, DEFAULT_MAX_ENTRIES)
    }

    pub fn open_with_limits(store_root: &Path, max_bytes: u64, max_entries: usize) -> Self {
        let v2_root = store_root.join(store::STORE_VERSION);
        let dir = v2_root.join(VERDICT_DIR_NAME);
        Self {
            v2_root,
            dir,
            max_bytes,
            max_entries,
            written_bytes: AtomicU64::new(0),
            writes: AtomicUsize::new(0),
        }
    }

    /// Resolves Forge's configured store root (`FORGE_STORE` / config /
    /// `$FORGE_HOME/store`) and `FORGE_TEST_CACHE_MAX_BYTES`.
    pub fn open_default(cwd: &Path) -> Self {
        let resolved = Store::resolve_root(cwd);
        Self::open(&resolved.path, configured_max_bytes())
    }

    pub fn verdict_path(&self, key: &str) -> Option<PathBuf> {
        if !store::valid_blob_id(key) {
            return None;
        }
        Some(self.dir.join(&key[..2]).join(format!("{key}.verdict")))
    }

    pub fn discovery_path(&self, key: &str) -> Option<PathBuf> {
        if !store::valid_blob_id(key) {
            return None;
        }
        Some(self.dir.join(&key[..2]).join(format!("{key}.list")))
    }

    /// Verifies that every existing directory between `v2_root` and `dir` is a
    /// real directory (never a symlink).
    fn check_dirs(&self, dir: &Path) -> io::Result<()> {
        let rel = dir
            .strip_prefix(&self.v2_root)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path outside store"))?;
        let mut current = self.v2_root.clone();
        for part in std::iter::once(None).chain(rel.components().map(Some)) {
            match part {
                None => {}
                Some(std::path::Component::Normal(name)) => current.push(name),
                Some(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "path outside store",
                    ));
                }
            }
            match fs::symlink_metadata(&current) {
                Ok(md) if md.is_dir() => {}
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "store path component is not a real directory",
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn read_checked_file(&self, path: &Path, max_on_disk: usize) -> Option<(Vec<u8>, fs::File)> {
        let parent = path.parent()?;
        if self.check_dirs(parent).is_err() {
            return None;
        }
        let file = store::open_regular(path).ok()?;
        let mut buf = Vec::new();
        let mut limited = (&file).take((max_on_disk as u64).saturating_add(1));
        if limited.read_to_end(&mut buf).is_err() || buf.len() > max_on_disk {
            drop(file);
            let _ = fs::remove_file(path);
            return None;
        }
        Some((buf, file))
    }

    fn touch_lru(&self, file: &fs::File, path: &Path) {
        #[cfg(unix)]
        {
            let _ = path;
            // `futimens(fd, NULL)` works on an already-verified open descriptor
            // without reopening the path (eliminating TOCTOU symlink races).
            let _ = store::touch_file_now(file);
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            if let Ok(writable) = fs::File::options().write(true).open(path) {
                let _ = store::touch_file_now(&writable);
            }
        }
    }

    fn write_atomic(&self, dest: &Path, data: &[u8]) -> bool {
        if self.max_bytes == 0 || self.max_entries == 0 {
            return false;
        }
        let len = data.len() as u64;
        if len > self.max_bytes {
            return false;
        }
        let Some(parent) = dest.parent() else {
            return false;
        };
        if self.check_dirs(parent).is_err() {
            return false;
        }
        if store::create_private_dir_all(parent).is_err() || self.check_dirs(parent).is_err() {
            return false;
        }
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".tmp.{}.{seq}", std::process::id()));
        let mut guard = TempGuard::new(tmp.clone());
        let mut file = match store::create_private_file(&tmp) {
            Ok(f) => f,
            Err(_) => return false,
        };
        if file.write_all(data).is_err() || file.flush().is_err() {
            return false;
        }
        drop(file);
        if fs::rename(&tmp, dest).is_err() {
            return false;
        }
        guard.disarm();

        let prev_bytes = self.written_bytes.fetch_add(len, Ordering::Relaxed) + len;
        let writes = self.writes.fetch_add(1, Ordering::Relaxed) + 1;
        let threshold = (self.max_bytes / 10).max(1);
        if prev_bytes >= threshold || writes.is_multiple_of(128) {
            let _ = self.enforce_budget();
        }
        true
    }

    /// Reads and verifies a cached `PASS` verdict record. Fails closed (and
    /// removes damaged entries best-effort) on any error or corruption.
    pub fn get_verdict(&self, key: &str) -> Option<VerdictRecord> {
        if self.max_bytes == 0 || self.max_entries == 0 {
            return None;
        }
        let path = self.verdict_path(key)?;
        let max_on_disk = VERDICT_HEADER_LEN + MAX_RECORD_COMBINED_BYTES;
        let (bytes, file) = self.read_checked_file(&path, max_on_disk)?;
        match decode_verdict(&bytes) {
            Ok(rec) => {
                self.touch_lru(&file, &path);
                Some(rec)
            }
            Err(_) => {
                drop(file);
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    /// Atomically writes a passing [`VerdictRecord`] to disk.
    pub fn put_verdict(&self, key: &str, rec: &VerdictRecord) -> bool {
        let Some(path) = self.verdict_path(key) else {
            return false;
        };
        let Some(encoded) = encode_verdict(rec) else {
            return false;
        };
        self.write_atomic(&path, &encoded)
    }

    /// Reads and verifies a cached test-list discovery record.
    pub fn get_discovery(&self, key: &str) -> Option<CachedDiscovery> {
        if self.max_bytes == 0 || self.max_entries == 0 {
            return None;
        }
        let path = self.discovery_path(key)?;
        let max_on_disk = DISCOVERY_HEADER_LEN + MAX_DISCOVERY_PAYLOAD_BYTES;
        let (bytes, file) = self.read_checked_file(&path, max_on_disk)?;
        match decode_discovery(&bytes) {
            Ok(disc) => {
                self.touch_lru(&file, &path);
                Some(disc)
            }
            Err(_) => {
                drop(file);
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    /// Atomically writes a [`CachedDiscovery`] record to disk.
    pub fn put_discovery(&self, key: &str, disc: &CachedDiscovery) -> bool {
        let Some(path) = self.discovery_path(key) else {
            return false;
        };
        let Some(encoded) = encode_discovery(disc) else {
            return false;
        };
        self.write_atomic(&path, &encoded)
    }

    /// Enforces `max_bytes` and `max_entries` across `v2/test-verdicts/` using
    /// oldest-mtime-first LRU eviction, also sweeping stale temp files and
    /// pruning empty shard directories.
    pub fn enforce_budget(&self) -> EvictionStats {
        let mut stats = EvictionStats::default();
        self.written_bytes.store(0, Ordering::Relaxed);
        if self.check_dirs(&self.dir).is_err() {
            return stats;
        }
        let Ok(shards) = fs::read_dir(&self.dir) else {
            return stats;
        };
        let now = SystemTime::now();
        let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut shard_dirs: Vec<PathBuf> = Vec::new();
        let mut total_bytes = 0u64;

        for shard in shards.flatten() {
            let shard_path = shard.path();
            let Ok(md) = fs::symlink_metadata(&shard_path) else {
                continue;
            };
            if !md.is_dir() {
                continue;
            }
            shard_dirs.push(shard_path.clone());
            let Ok(files) = fs::read_dir(&shard_path) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                let Ok(fmd) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !fmd.is_file() {
                    continue;
                }
                let name = file.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                let mtime = fmd.modified().unwrap_or(UNIX_EPOCH);
                if name_str.starts_with(".tmp.") {
                    if now.duration_since(mtime).is_ok_and(|age| age >= STALE_TMP_AGE) {
                        let _ = fs::remove_file(&path);
                    }
                    continue;
                }
                if !(name_str.ends_with(".verdict") || name_str.ends_with(".list")) {
                    continue;
                }
                let len = fmd.len();
                total_bytes = total_bytes.saturating_add(len);
                entries.push((path, len, mtime));
            }
        }

        if total_bytes > self.max_bytes || entries.len() > self.max_entries {
            // Keep 10% headroom for large budgets (>= 1 MiB) so subsequent runs
            // do not thrash; enforce exact cap for small budgets.
            let target_bytes = if self.max_bytes >= 1024 * 1024 {
                self.max_bytes - self.max_bytes / 10
            } else {
                self.max_bytes
            };
            entries.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
            let mut remaining = entries.len();
            for (path, len, _) in entries {
                if total_bytes <= target_bytes && remaining <= self.max_entries {
                    break;
                }
                if fs::remove_file(&path).is_ok() {
                    total_bytes = total_bytes.saturating_sub(len);
                    remaining = remaining.saturating_sub(1);
                    stats.removed_entries += 1;
                    stats.bytes_freed = stats.bytes_freed.saturating_add(len);
                }
            }
            stats.kept_entries = remaining;
            stats.bytes_left = total_bytes;
            for shard in shard_dirs {
                let _ = fs::remove_dir(shard);
            }
        } else {
            stats.kept_entries = entries.len();
            stats.bytes_left = total_bytes;
        }
        stats
    }

    /// Runs [`Self::enforce_budget`] if this instance wrote at least one record.
    pub fn flush_budget(&self) -> Option<EvictionStats> {
        if self.writes.load(Ordering::Relaxed) == 0 {
            return None;
        }
        Some(self.enforce_budget())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    #[test]
    fn policy_resolution_is_conservative_and_respects_kill_switches() {
        // Default off.
        assert!(!resolve_enabled(None, false, None));
        assert!(!resolve_enabled(None, false, Some(OsStr::new(""))));
        assert!(!resolve_enabled(None, false, Some(OsStr::new("maybe"))));

        // Opt-in via env or CLI.
        for truthy in ["1", "true", "TRUE", "yes", "on"] {
            assert!(resolve_enabled(None, false, Some(OsStr::new(truthy))), "{truthy}");
        }
        assert!(resolve_enabled(Some(true), false, None));

        // Kill switches always disable caching.
        for falsy in ["0", "false", "FALSE", "no", "off"] {
            assert!(!resolve_enabled(Some(true), false, Some(OsStr::new(falsy))), "{falsy}");
            assert!(!resolve_enabled(None, false, Some(OsStr::new(falsy))), "{falsy}");
        }
        assert!(!resolve_enabled(Some(false), false, Some(OsStr::new("1"))));
        assert!(!resolve_enabled(Some(true), true, Some(OsStr::new("1"))));
    }

    #[test]
    fn max_bytes_parser_handles_decimal_binary_and_fallback() {
        assert_eq!(parse_max_bytes(None), DEFAULT_MAX_BYTES);
        assert_eq!(parse_max_bytes(Some("")), DEFAULT_MAX_BYTES);
        assert_eq!(parse_max_bytes(Some("bogus")), DEFAULT_MAX_BYTES);
        assert_eq!(parse_max_bytes(Some("0")), 0);
        assert_eq!(parse_max_bytes(Some("4096")), 4096);
        assert_eq!(parse_max_bytes(Some("10K")), 10_000);
        assert_eq!(parse_max_bytes(Some("10KB")), 10_000);
        assert_eq!(parse_max_bytes(Some("10KiB")), 10 * 1024);
        assert_eq!(parse_max_bytes(Some("256M")), 256_000_000);
        assert_eq!(parse_max_bytes(Some("256MiB")), 256 * 1024 * 1024);
        assert_eq!(parse_max_bytes(Some("1GiB")), 1024 * 1024 * 1024);
    }

    #[test]
    fn skip_matcher_supports_substrings_and_globs() {
        let m = SkipMatcher::parse(Some("flaky, demo::net*, integration::*slow*\n"));
        assert!(m.matches_binary("demo::network"));
        assert!(!m.matches_binary("demo::core"));
        assert!(m.matches_case("demo", "tests::flaky_io"));
        assert!(m.matches_case("demo::net_a", "any"));
        assert!(m.matches_case("app", "integration::very_slow_case"));
        assert!(!m.matches_case("demo::core", "tests::fast_unit"));
        assert!(m.matches_plain("demo::network", &[]));
        assert!(m.matches_plain("demo", &["flaky_one".into()]));
        assert!(!m.matches_plain("demo", &["fast_one".into()]));
    }

    #[test]
    fn harness_args_reject_non_hermetic_options() {
        assert!(harness_args_ineligible(&[]).is_none());
        assert!(harness_args_ineligible(&["--color".into(), "never".into()]).is_none());
        assert!(harness_args_ineligible(&["--shuffle".into(), "--shuffle-seed=42".into()]).is_none());
        assert!(harness_args_ineligible(&["--shuffle".into(), "--shuffle-seed".into(), "42".into()]).is_none());
        assert!(harness_args_ineligible(&["--shuffle".into()]).is_some());
        assert!(harness_args_ineligible(&["--logfile".into(), "out.log".into()]).is_some());
        assert!(harness_args_ineligible(&["--logfile=out.log".into()]).is_some());
        assert!(harness_args_ineligible(&["--list".into()]).is_some());
    }

    #[test]
    fn verdict_record_round_trips_raw_and_compressed_and_rejects_corruption() {
        for (stdout, stderr) in [
            (b"short ok\n".to_vec(), b"warn\n".to_vec()),
            (b"repeated line of test output\n".repeat(120), b"err line\n".repeat(80)),
            (Vec::new(), Vec::new()),
        ] {
            let rec = VerdictRecord {
                duration_ns: 12_345_678,
                created_secs: 1_700_000_000,
                stdout,
                stderr,
            };
            let encoded = encode_verdict(&rec).unwrap();
            assert_eq!(decode_verdict(&encoded).unwrap(), rec);

            // Flip a byte in the header -> checksum fails.
            let mut bad_hdr = encoded.clone();
            bad_hdr[16] ^= 0x01;
            assert!(decode_verdict(&bad_hdr).is_err());

            // Wrong version -> rejected.
            let mut bad_ver = encoded.clone();
            bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
            assert!(decode_verdict(&bad_ver).is_err());

            // Wrong magic -> rejected.
            let mut bad_magic = encoded.clone();
            bad_magic[0] = b'X';
            assert!(decode_verdict(&bad_magic).is_err());

            // Truncated -> rejected.
            assert!(decode_verdict(&encoded[..encoded.len() - 1]).is_err());

            // Appended garbage -> rejected.
            let mut extra = encoded.clone();
            extra.push(0);
            assert!(decode_verdict(&extra).is_err());
        }

        // Oversized outputs fail closed.
        let huge = VerdictRecord {
            duration_ns: 1,
            created_secs: 1,
            stdout: vec![b'a'; MAX_RECORD_COMBINED_BYTES + 1],
            stderr: Vec::new(),
        };
        assert!(encode_verdict(&huge).is_none());
    }

    #[test]
    fn discovery_record_round_trips_and_rejects_corruption() {
        let cases = [
            CachedDiscovery::Tests(vec![
                ("tests::alpha".into(), false),
                ("tests::slow".into(), true),
            ]),
            CachedDiscovery::Tests(
                (0..100).map(|i| (format!("suite::case_{i}"), i % 5 == 0)).collect(),
            ),
            CachedDiscovery::CustomHarness("custom harness ignored --list".into()),
        ];
        for disc in cases {
            let encoded = encode_discovery(&disc).unwrap();
            assert_eq!(decode_discovery(&encoded).unwrap(), disc);
            let mut bad = encoded.clone();
            *bad.last_mut().unwrap() ^= 0xff;
            assert!(decode_discovery(&bad).is_err());
        }
    }

    #[test]
    fn store_handles_corrupt_files_and_lru_eviction() {
        let dir = PrivateDir::new("verdict-store-lru").unwrap();
        // Store 4 entries of ~150 bytes each under a 350-byte cap.
        let rec = VerdictRecord {
            duration_ns: 1000,
            created_secs: 100,
            stdout: b"x".repeat(64),
            stderr: b"y".repeat(16),
        };
        let encoded_len = encode_verdict(&rec).unwrap().len() as u64;
        assert!(encoded_len > 100 && encoded_len < 200, "encoded_len={encoded_len}");

        let store = VerdictStore::open(dir.path(), encoded_len * 2);
        let keys: Vec<String> = (0..4).map(|i| hash::hex_of(format!("key-{i}").as_bytes())).collect();

        // Write first two with distinct older mtimes.
        assert!(store.put_verdict(&keys[0], &rec));
        assert!(store.put_verdict(&keys[1], &rec));
        let base = SystemTime::now() - Duration::from_secs(600);
        for (idx, offset) in [(0usize, 0u64), (1, 100)] {
            let p = store.verdict_path(&keys[idx]).unwrap();
            fs::File::options()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(base + Duration::from_secs(offset))
                .unwrap();
        }
        // Touch key[0] by reading it -> key[1] becomes oldest!
        assert_eq!(store.get_verdict(&keys[0]), Some(rec.clone()));

        // Writing key[2] exceeds cap (3 * encoded_len > 2 * encoded_len) -> key[1] evicted!
        assert!(store.put_verdict(&keys[2], &rec));
        let stats = store.enforce_budget();
        assert!(stats.bytes_left <= encoded_len * 2, "{stats:?}");
        assert_eq!(store.get_verdict(&keys[1]), None, "oldest entry must be evicted");
        assert_eq!(store.get_verdict(&keys[0]), Some(rec.clone()), "recently hit entry kept");
        assert_eq!(store.get_verdict(&keys[2]), Some(rec.clone()), "newest entry kept");

        // Corrupt key[2] on disk -> fails closed and cleans up without panicking.
        let p2 = store.verdict_path(&keys[2]).unwrap();
        fs::write(&p2, b"corrupted garbage bytes").unwrap();
        assert_eq!(store.get_verdict(&keys[2]), None);
        assert!(!p2.exists(), "corrupt verdict should be removed on failed read");
    }

    #[test]
    fn key_invalidation_covers_env_args_and_bin_exes() {
        let dir = PrivateDir::new("verdict-keys").unwrap();
        let exe = std::env::current_exe().unwrap();
        let helper_bin = dir.path().join("helper-bin");
        fs::copy(&exe, &helper_bin).unwrap();

        let make_bin = |extra_env: Vec<(OsString, OsString)>| Binary {
            id: "demo::it".into(),
            manifest: dir.path().join("Cargo.toml"),
            exe: exe.clone(),
            proc_macro: false,
            custom_harness: false,
            cwd: dir.path().to_path_buf(),
            env: extra_env,
            runner: Vec::new(),
        };
        let memo = DepHashMemo::new();
        let skip = SkipMatcher::default();
        let base_env: Vec<(OsString, OsString)> = vec![
            ("CARGO_PKG_NAME".into(), "demo".into()),
            ("CARGO_BIN_EXE_helper".into(), helper_bin.clone().into_os_string()),
            ("RUST_LOG".into(), "info".into()),
            ("MY_FLAG".into(), "a".into()),
        ];

        let BinaryCacheState::Eligible(p1) =
            prepare_binary_with_env(&make_bin(base_env.clone()), "x86_64-unknown-linux-gnu", "dev", &skip, &memo, vec![])
        else {
            panic!("expected eligible binary");
        };
        // Volatile env differences (`PWD`, `FORGE_TEST_CACHE`, `CARGO_MAKEFLAGS`) do not invalidate key.
        let BinaryCacheState::Eligible(p1_volatile) = prepare_binary_with_env(
            &make_bin(base_env.clone()),
            "x86_64-unknown-linux-gnu",
            "dev",
            &skip,
            &memo,
            vec![
                ("PWD".into(), "/elsewhere".into()),
                ("FORGE_TEST_CACHE".into(), "1".into()),
                ("CARGO_MAKEFLAGS".into(), "--jobserver-fds=9,10".into()),
            ],
        ) else {
            panic!("expected eligible binary");
        };
        assert_eq!(
            fast_case_key(&p1, "t1", false, false, false, false, &[]),
            fast_case_key(&p1_volatile, "t1", false, false, false, false, &[])
        );

        // Changing any test-visible env var invalidates key.
        let mut changed_env = base_env.clone();
        changed_env.push(("MY_FLAG".into(), "b".into()));
        let BinaryCacheState::Eligible(p2) =
            prepare_binary_with_env(&make_bin(changed_env), "x86_64-unknown-linux-gnu", "dev", &skip, &memo, vec![])
        else {
            panic!("expected eligible binary");
        };
        assert_ne!(
            fast_case_key(&p1, "t1", false, false, false, false, &[]),
            fast_case_key(&p2, "t1", false, false, false, false, &[])
        );

        // Changing `--nocapture`, `--show-output`, `--ignored`, test name, or harness args invalidates key.
        let k_base = fast_case_key(&p1, "t1", false, false, false, false, &[]);
        assert_ne!(k_base, fast_case_key(&p1, "t2", false, false, false, false, &[]));
        assert_ne!(k_base, fast_case_key(&p1, "t1", true, false, false, false, &[]));
        assert_ne!(k_base, fast_case_key(&p1, "t1", false, true, false, false, &[]));
        assert_ne!(k_base, fast_case_key(&p1, "t1", false, false, true, false, &[]));
        assert_ne!(k_base, fast_case_key(&p1, "t1", false, false, false, false, &["--color".into(), "always".into()]));

        // Plain binary keys change on filter/arg edits.
        assert_ne!(
            plain_binary_key(&p1, &[]),
            plain_binary_key(&p1, &["filter_a".into()])
        );
        assert_ne!(
            plain_binary_key(&p1, &["--nocapture".into()]),
            plain_binary_key(&p1, &[])
        );

        // Mutating `CARGO_BIN_EXE_*` binary bytes invalidates key!
        let mut bytes = fs::read(&helper_bin).unwrap();
        bytes.push(0x90);
        fs::write(&helper_bin, bytes).unwrap();
        let fresh_memo = DepHashMemo::new();
        let BinaryCacheState::Eligible(p_bin_changed) =
            prepare_binary_with_env(&make_bin(base_env.clone()), "x86_64-unknown-linux-gnu", "dev", &skip, &fresh_memo, vec![])
        else {
            panic!("expected eligible binary after helper edit");
        };
        assert_ne!(p1.env_digest, p_bin_changed.env_digest);

        // Missing `CARGO_BIN_EXE_*` binary fails closed.
        fs::remove_file(&helper_bin).unwrap();
        let fresh_memo2 = DepHashMemo::new();
        assert!(matches!(
            prepare_binary_with_env(&make_bin(base_env.clone()), "x86_64-unknown-linux-gnu", "dev", &skip, &fresh_memo2, vec![]),
            BinaryCacheState::Ineligible(_)
        ));

        // Custom runner fails closed.
        let mut with_runner = make_bin(vec![]);
        with_runner.runner = vec!["sh".into(), "-c".into(), "exec \"$@\"".into()];
        assert!(matches!(
            prepare_binary_with_env(&with_runner, "x86_64-unknown-linux-gnu", "dev", &skip, &DepHashMemo::new(), vec![]),
            BinaryCacheState::Ineligible(_)
        ));

        // `LD_PRELOAD` fails closed.
        assert!(matches!(
            prepare_binary_with_env(
                &make_bin(vec![("LD_PRELOAD".into(), "/tmp/libinject.so".into())]),
                "x86_64-unknown-linux-gnu",
                "dev",
                &skip,
                &DepHashMemo::new(),
                vec![],
            ),
            BinaryCacheState::Ineligible(_)
        ));

        // Unrecognized non-executable script fails closed.
        let script = dir.path().join("fake-test");
        fs::write(&script, "#!/bin/sh\necho hi\n").unwrap();
        let mut script_bin = make_bin(vec![]);
        script_bin.exe = script;
        let state = prepare_binary_with_env(&script_bin, "x86_64-unknown-linux-gnu", "dev", &skip, &DepHashMemo::new(), vec![]);
        assert!(state.ineligible_reason().is_some_and(|r| r.contains("unrecognized executable format")));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unresolved_elf_dt_needed_fails_closed() {
        // Minimal valid 64-bit little-endian ELF with a dynamic section listing
        // a non-system DT_NEEDED library that does not exist anywhere.
        let dir = PrivateDir::new("verdict-unresolved-so").unwrap();
        let elf_path = dir.path().join("needs_missing");
        let missing_lib = b"\0libforge_missing_verdict_dep_999.so\0";

        let ehdr_size: usize = 64;
        let shstrtab: &[u8] = b"\0.dynstr\0.dynamic\0.shstrtab\0";
        let dynstr_off = ehdr_size;
        let dynamic_off = (dynstr_off + missing_lib.len() + 7) & !7;
        // Two Elf64_Dyn entries (16 bytes each): DT_NEEDED + DT_NULL.
        let dynamic_size = 32usize;
        let shstrtab_off = dynamic_off + dynamic_size;
        let shoff = (shstrtab_off + shstrtab.len() + 7) & !7;

        let mut buf = vec![0u8; shoff + 4 * 64];
        // ELF64 header
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes()); // e_shoff
        buf[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes()); // e_ehsize
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&4u16.to_le_bytes()); // e_shnum
        buf[62..64].copy_from_slice(&3u16.to_le_bytes()); // e_shstrndx = 3

        // .dynstr
        buf[dynstr_off..dynstr_off + missing_lib.len()].copy_from_slice(missing_lib);
        // .dynamic: DT_NEEDED (tag=1, val=1), DT_NULL (tag=0, val=0)
        buf[dynamic_off..dynamic_off + 8].copy_from_slice(&1u64.to_le_bytes());
        buf[dynamic_off + 8..dynamic_off + 16].copy_from_slice(&1u64.to_le_bytes());
        // .shstrtab
        buf[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(shstrtab);

        let write_shdr = |buf: &mut [u8], idx: usize, name: u32, ty: u32, off: usize, size: usize, link: u32, entsize: u64| {
            let base = shoff + idx * 64;
            buf[base..base + 4].copy_from_slice(&name.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&ty.to_le_bytes());
            buf[base + 24..base + 32].copy_from_slice(&(off as u64).to_le_bytes());
            buf[base + 32..base + 40].copy_from_slice(&(size as u64).to_le_bytes());
            buf[base + 40..base + 44].copy_from_slice(&link.to_le_bytes());
            buf[base + 56..base + 64].copy_from_slice(&entsize.to_le_bytes());
        };
        // Section 1: .dynstr (SHT_STRTAB = 3)
        write_shdr(&mut buf, 1, 1, 3, dynstr_off, missing_lib.len(), 0, 0);
        // Section 2: .dynamic (SHT_DYNAMIC = 6, sh_link = 1, sh_entsize = 16)
        write_shdr(&mut buf, 2, 9, 6, dynamic_off, dynamic_size, 1, 16);
        // Section 3: .shstrtab (SHT_STRTAB = 3)
        write_shdr(&mut buf, 3, 18, 3, shstrtab_off, shstrtab.len(), 0, 0);

        fs::write(&elf_path, &buf).unwrap();
        let err = fingerprint_binary(&elf_path, &BTreeMap::new(), dir.path(), None).unwrap_err();
        assert!(
            err.contains("unresolved dynamic library `libforge_missing_verdict_dep_999.so`"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn store_gc_and_status_account_for_test_verdicts() {
        let dir = PrivateDir::new("verdict-store-gc").unwrap();
        let vstore = VerdictStore::open(dir.path(), DEFAULT_MAX_BYTES);
        let rec = VerdictRecord {
            duration_ns: 500,
            created_secs: 100,
            stdout: b"hello from cached test\n".to_vec(),
            stderr: Vec::new(),
        };
        let k1 = hash::hex_of(b"verdict-gc-1");
        let k2 = hash::hex_of(b"verdict-gc-2");
        assert!(vstore.put_verdict(&k1, &rec));
        assert!(vstore.put_verdict(&k2, &rec));

        let store = Store::open(dir.path()).unwrap();
        let st = store.status();
        assert_eq!(st.test_verdicts, 2);
        assert!(st.test_verdict_bytes > 0);
        assert!(st.bytes() >= st.test_verdict_bytes);

        // Age k1 so `--older-than` evicts only k1.
        let p1 = vstore.verdict_path(&k1).unwrap();
        fs::File::options()
            .write(true)
            .open(&p1)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(7200))
            .unwrap();
        let rep = store
            .gc(&store::GcOpts {
                older_than: Some(Duration::from_secs(3600)),
                max_bytes: None,
                all: false,
            })
            .unwrap();
        assert!(rep.bytes_freed > 0);
        assert_eq!(store.status().test_verdicts, 1);

        // `gc --all` removes the rest and the directory.
        let rep_all = store
            .gc(&store::GcOpts {
                older_than: None,
                max_bytes: None,
                all: true,
            })
            .unwrap();
        assert!(rep_all.bytes_freed > 0);
        assert_eq!(store.status().test_verdicts, 0);
        assert_eq!(store.status().test_verdict_bytes, 0);
    }
}
