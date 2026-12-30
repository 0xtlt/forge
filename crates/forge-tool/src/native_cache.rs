//! Let an object cache intercept compiler names resolved through Cargo's
//! PATH: ccache, or the built-in one (see `native_objects.rs`) without it.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, symlink};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use crate::native_objects::forge_cc;
use crate::hash::Hasher;
use crate::{native_objects, zig_cache};

const DRIVERS: &[&str] = &["cc", "c++", "clang", "clang++", "gcc", "g++"];
const CHECK: &str = "forge-ccache-compiler-check";
const CHECK_COMMAND: &str = "forge-ccache-compiler-check %compiler%";
const WRAPPERS: &str = "__FORGE_NATIVE_WRAPPERS";
/// The directory, below the Forge home's `cache`, of the alias directories.
pub(super) const WRAPPER_DIR: &str = "native-wrappers";
/// What the environment says about the toolchain.
pub(super) const TOOL_ENV: [&[&str]; 2] = [crate::wrapper::APPLE_TOOL_ENV, &["TOOLCHAINS", "DRIVERKIT_DEPLOYMENT_TARGET"]];
/// File selectors in libxcselect order after DEVELOPER_DIR.
pub(super) const XCODE_SELECTORS: [&str; 4] = [
    "/var/select/developer_dir",
    "/var/db/xcode_select_link",
    "/usr/share/xcode-select/xcode_dir_link",
    "/usr/share/xcode-select/xcode_dir_path",
];
const XCODE_DEVELOPER: &str = "__FORGE_NATIVE_DEVELOPER_DIR";
const XCODE_SDK: &str = "__FORGE_NATIVE_SDKROOT";

pub(super) fn find(path: &[PathBuf], name: &OsStr) -> Option<PathBuf> {
    path.iter()
        .map(|dir| dir.join(name))
        .find(|file| fs::metadata(file).is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0))
        .and_then(|file| std::path::absolute(file).ok())
}

pub(super) fn configure(cmd: &mut Command, path: OsString, no_store: bool) -> Option<PathBuf> {
    let inherited = std::env::var_os(WRAPPERS);
    let enabled = !no_store
        && !zig_cache::disabled()
        && std::env::var_os("FORGE_NATIVE_CACHE").as_deref() != Some(OsStr::new("0"));
    let modes = forge_cc::configure(cmd, enabled);
    let enabled = enabled && !modes.off();
    cmd.env_remove(XCODE_DEVELOPER)
        .env_remove(XCODE_SDK)
        .env_remove(native_objects::STORE)
        .env_remove(zig_cache::REAL);
    if !enabled && inherited.is_none() {
        cmd.env("PATH", path);
        return None;
    }
    let dirs: Vec<_> = std::env::split_paths(&path)
        .filter(|dir| Some(dir.as_os_str()) != inherited.as_deref())
        .collect();
    let path = if inherited.is_some() {
        cmd.env_remove(WRAPPERS);
        if std::env::var_os("CCACHE_COMPILERCHECK").as_deref() == Some(OsStr::new(CHECK_COMMAND)) {
            cmd.env_remove("CCACHE_COMPILERCHECK")
                .env_remove("CCACHE_NODIRECT");
        }
        std::env::join_paths(&dirs).unwrap_or(path)
    } else {
        path
    };
    // Resolve Zig before adding any aliases. A user-supplied launcher
    // stays in charge, even if a different Zig is also on PATH.
    let zig = if enabled && std::env::var_os("ZIG").is_none() {
        find(&dirs, OsStr::new("zig")).filter(|path| zig_cache::distribution(path).is_some())
    } else {
        None
    };
    let cache = find(&dirs, OsStr::new("ccache"));
    let forge = modes.forge();
    if enabled && (cache.is_none() || forge || std::env::var_os("FORGE_NATIVE_CACHE").as_deref() == Some(OsStr::new("1"))) {
        if let Ok(executable) = std::env::current_exe()
            && let Ok(root) = std::path::absolute(native_objects::default_root())
            && let Some(wrappers) = make_wrappers(&dirs, &executable, zig.as_deref())
            && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
        {
            if let Some(binary) = zig {
                cmd.env(zig_cache::REAL, binary);
            }
            cmd.env(WRAPPERS, &wrappers).env("PATH", path).env(native_objects::STORE, &root);
            if forge {
                forge_cc::wrap_compilers(cmd, wrappers, &dirs, &executable, modes);
            }
            return Some(root);
        }
    } else if enabled
        && let Some(cache) = cache
        && respects_path(&cache, &path)
        && let Some(wrappers) = make_wrappers(&dirs, &cache, zig.as_deref())
        && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
    {
        if let Some(binary) = zig {
            cmd.env(zig_cache::REAL, binary);
        }
        // Preprocess even on hits so the appearance of a previously absent
        // header affects the result. The check identifies the Xcode compiler
        // behind /usr/bin/cc without bypassing that launcher's SDK selection.
        cmd.env(WRAPPERS, wrappers)
            .env("PATH", path)
            .env("CCACHE_NODIRECT", "1")
            .env_remove("CCACHE_DIRECT")
            .env("CCACHE_COMPILERCHECK", CHECK_COMMAND);
        if let Some((developer, sdk)) = pinned_xcode() {
            cmd.env(XCODE_DEVELOPER, developer).env(XCODE_SDK, sdk);
        }
        return None;
    }
    cmd.env("PATH", path);
    None
}

pub(super) fn hash_metadata(hash: &mut Hasher, md: &fs::Metadata) {
    for value in [
        md.dev(),
        md.ino(),
        md.size(),
        md.mtime() as u64,
        md.mtime_nsec() as u64,
        md.ctime() as u64,
        md.ctime_nsec() as u64,
    ] {
        hash.field(value.to_le_bytes());
    }
}

fn respects_path_cache_key(cache: &Path, path: &OsStr) -> Option<String> {
    let canon = cache.canonicalize().ok()?;
    let md = fs::metadata(&canon).ok()?;
    let mut hash = Hasher::derive_key("forge store v2 ccache respects path");
    hash.field(canon.as_os_str().as_encoded_bytes());
    hash_metadata(&mut hash, &md);
    hash.field(path.as_encoded_bytes());
    let mut env_vars: Vec<(OsString, OsString)> = std::env::vars_os()
        .filter(|(k, _)| {
            k.to_str().is_some_and(|name| {
                name.starts_with("CCACHE_") || matches!(name, "HOME" | "XDG_CONFIG_HOME")
            })
        })
        .collect();
    env_vars.sort_unstable();
    for (k, v) in &env_vars {
        hash.field(k.as_encoded_bytes());
        hash.field(v.as_encoded_bytes());
    }
    let mut config_paths: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("CCACHE_CONFIGPATH") {
        config_paths.push(PathBuf::from(p));
    }
    if let Some(p) = std::env::var_os("CCACHE_DIR") {
        config_paths.push(PathBuf::from(p).join("ccache.conf"));
    }
    if let Some(p) = std::env::var_os("XDG_CONFIG_HOME") {
        config_paths.push(PathBuf::from(p).join("ccache/ccache.conf"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        config_paths.push(home.join(".config/ccache/ccache.conf"));
        config_paths.push(home.join("Library/Preferences/ccache/ccache.conf"));
        config_paths.push(home.join(".ccache/ccache.conf"));
    }
    config_paths.push(PathBuf::from("/etc/ccache.conf"));
    if let Some(prefix) = canon.parent().and_then(Path::parent) {
        config_paths.push(prefix.join("etc/ccache.conf"));
    }
    for cfg in config_paths {
        hash.field(cfg.as_os_str().as_encoded_bytes());
        match fs::metadata(&cfg) {
            Ok(md) => {
                hash.field("file");
                hash_metadata(&mut hash, &md);
            }
            Err(_) => hash.field("absent"),
        }
    }
    Some(hash.hex())
}

const RESPECTS_CACHE_FILE: &str = "ccache-respects";
const MAX_RESPECTS_ENTRIES: usize = 16;
const BINARY_HASH_CACHE_FILE: &str = "native-binary-hashes";
const MAX_BINARY_HASH_ENTRIES: usize = 64;
const BINARY_HASH_BUF_SIZE: usize = 64 * 1024;

pub(super) fn binary_content_hash(path: &Path, file: &mut fs::File) -> Option<String> {
    let cache_dir = crate::store::forge_home().join("cache");
    binary_content_hash_in(path, file, &cache_dir, SystemTime::now())
}

fn binary_content_hash_in(
    path: &Path,
    file: &mut fs::File,
    cache_dir: &Path,
    started: SystemTime,
) -> Option<String> {
    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    let md = file.metadata().ok()?;
    if !md.is_file() {
        return None;
    }
    let before = crate::store::FileIdentity::from_metadata(&md)?;
    let settled = before.settled(started);
    let mut key_h = Hasher::derive_key("forge store v2 native binary hash memo");
    key_h.field(path.as_os_str().as_encoded_bytes());
    hash_metadata(&mut key_h, &md);
    let memo_key = key_h.hex();
    let cache_file = cache_dir.join(BINARY_HASH_CACHE_FILE);
    if settled
        && let Ok(text) = fs::read_to_string(&cache_file)
    {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('\t')
                && k == memo_key
                && crate::store::valid_blob_id(v)
            {
                return Some(v.to_string());
            }
        }
    }

    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; BINARY_HASH_BUF_SIZE];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let after = crate::store::FileIdentity::from_file(file)?;
    if after != before {
        return None;
    }
    let digest = hasher.finalize().to_hex().to_string();

    if settled {
        // Independent compiler processes can miss together. Serialize only
        // the merge and rename, so hashing and all hits remain concurrent.
        let Ok(_lock) = crate::file_lock::LockedFile::cache_entry(&cache_file) else {
            return Some(digest);
        };
        let mut entries = Vec::with_capacity(MAX_BINARY_HASH_ENTRIES);
        entries.push(format!("{memo_key}\t{digest}"));
        if let Ok(existing) = fs::read_to_string(&cache_file) {
            for line in existing.lines() {
                if entries.len() >= MAX_BINARY_HASH_ENTRIES {
                    break;
                }
                if let Some((k, v)) = line.split_once('\t')
                    && k != memo_key
                    && crate::store::valid_blob_id(v)
                {
                    entries.push(format!("{k}\t{v}"));
                }
            }
        }
        let body = format!("{}\n", entries.join("\n"));
        let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let tmp = cache_dir.join(format!(".{BINARY_HASH_CACHE_FILE}.tmp.{}.{seq}", std::process::id()));
        if crate::store::with_private_parent(&tmp, || fs::write(&tmp, &body)).is_ok()
            && fs::rename(&tmp, &cache_file).is_err()
        {
            let _ = fs::remove_file(&tmp);
        }
    }
    Some(digest)
}

const MAX_TOOLCHAIN_SHARED_LIBS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BinaryFormat {
    Elf,
    MachO,
}

struct NeededLib {
    name: String,
    weak: bool,
}

struct DynamicDeps {
    format: BinaryFormat,
    needed: Vec<NeededLib>,
    rpaths: Vec<String>,
    runpaths: Vec<String>,
}

fn read_up_to(file: &mut fs::File, max_len: usize) -> Option<Vec<u8>> {
    let mut buf = Vec::with_capacity(max_len.min(4096));
    let mut chunk = [0u8; 4096];
    while buf.len() < max_len {
        let to_read = (max_len - buf.len()).min(chunk.len());
        let n = file.read(&mut chunk[..to_read]).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Some(buf)
}

fn read_cstr_from_slice(bytes: &[u8]) -> Option<String> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let s = std::str::from_utf8(&bytes[..end]).ok()?;
    (!s.is_empty()).then(|| s.to_string())
}

fn read_cstr_at(file: &mut fs::File, base_off: u64, max_strsz: u64, str_off: u64) -> Option<String> {
    if str_off >= max_strsz {
        return None;
    }
    let pos = base_off.checked_add(str_off)?;
    let limit = usize::try_from((max_strsz - str_off).min(4096)).ok()?;
    file.seek(SeekFrom::Start(pos)).ok()?;
    let mut out = Vec::new();
    let mut chunk = [0u8; 256];
    while out.len() < limit {
        let to_read = (limit - out.len()).min(chunk.len());
        let n = file.read(&mut chunk[..to_read]).ok()?;
        if n == 0 {
            break;
        }
        if let Some(nul) = chunk[..n].iter().position(|&b| b == 0) {
            out.extend_from_slice(&chunk[..nul]);
            let s = std::str::from_utf8(&out).ok()?;
            return (!s.is_empty()).then(|| s.to_string());
        }
        out.extend_from_slice(&chunk[..n]);
    }
    None
}

fn parse_dynamic_deps(file: &mut fs::File) -> Option<DynamicDeps> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).ok()?;
    match magic {
        [0x7f, b'E', b'L', b'F'] => parse_elf_deps(file),
        [0xCA, 0xFE, 0xBA, 0xBE] | [0xCA, 0xFE, 0xBA, 0xBF] => parse_fat_macho_deps(file, magic),
        [0xFE, 0xED, 0xFA, 0xCE]
        | [0xCE, 0xFA, 0xED, 0xFE]
        | [0xFE, 0xED, 0xFA, 0xCF]
        | [0xCF, 0xFA, 0xED, 0xFE] => parse_thin_macho_deps(file, 0),
        _ => None,
    }
}

fn parse_elf_deps(file: &mut fs::File) -> Option<DynamicDeps> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hdr = [0u8; 64];
    file.read_exact(&mut hdr[..52]).ok()?;
    let is_64 = match hdr[4] {
        1 => false,
        2 => {
            file.read_exact(&mut hdr[52..64]).ok()?;
            true
        }
        _ => return None,
    };
    let big_endian = match hdr[5] {
        1 => false,
        2 => true,
        _ => return None,
    };
    let u16_at = |b: &[u8], off: usize| -> u16 {
        let arr: [u8; 2] = [b[off], b[off + 1]];
        if big_endian { u16::from_be_bytes(arr) } else { u16::from_le_bytes(arr) }
    };
    let u32_at = |b: &[u8], off: usize| -> u32 {
        let arr: [u8; 4] = [b[off], b[off + 1], b[off + 2], b[off + 3]];
        if big_endian { u32::from_be_bytes(arr) } else { u32::from_le_bytes(arr) }
    };
    let u64_at = |b: &[u8], off: usize| -> u64 {
        let arr: [u8; 8] = [
            b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7],
        ];
        if big_endian { u64::from_be_bytes(arr) } else { u64::from_le_bytes(arr) }
    };

    let (phoff, shoff, phentsize, phnum, shentsize, shnum) = if is_64 {
        (
            u64_at(&hdr, 32),
            u64_at(&hdr, 40),
            usize::from(u16_at(&hdr, 54)),
            usize::from(u16_at(&hdr, 56)),
            usize::from(u16_at(&hdr, 58)),
            usize::from(u16_at(&hdr, 60)),
        )
    } else {
        (
            u64::from(u32_at(&hdr, 28)),
            u64::from(u32_at(&hdr, 32)),
            usize::from(u16_at(&hdr, 42)),
            usize::from(u16_at(&hdr, 44)),
            usize::from(u16_at(&hdr, 46)),
            usize::from(u16_at(&hdr, 48)),
        )
    };

    let mut loads: Vec<(u64, u64, u64)> = Vec::new();
    let mut dyn_seg: Option<(u64, u64)> = None;
    let min_phent = if is_64 { 56 } else { 32 };
    if phoff > 0 && phnum > 0 {
        if phnum > 1024 || phentsize < min_phent || phentsize > 1024 {
            return None;
        }
        let table_len = phnum.checked_mul(phentsize)?;
        file.seek(SeekFrom::Start(phoff)).ok()?;
        let mut ph_bytes = vec![0u8; table_len];
        file.read_exact(&mut ph_bytes).ok()?;
        for chunk in ph_bytes.chunks_exact(phentsize) {
            let p_type = u32_at(chunk, 0);
            let (p_offset, p_vaddr, p_filesz) = if is_64 {
                (u64_at(chunk, 8), u64_at(chunk, 16), u64_at(chunk, 32))
            } else {
                (
                    u64::from(u32_at(chunk, 4)),
                    u64::from(u32_at(chunk, 8)),
                    u64::from(u32_at(chunk, 16)),
                )
            };
            match p_type {
                1 => loads.push((p_vaddr, p_offset, p_filesz)),
                2 => dyn_seg = Some((p_offset, p_filesz)),
                _ => {}
            }
        }
    }

    let Some((dyn_offset, dyn_filesz)) = dyn_seg else {
        return Some(DynamicDeps {
            format: BinaryFormat::Elf,
            needed: Vec::new(),
            rpaths: Vec::new(),
            runpaths: Vec::new(),
        });
    };

    let entry_size = if is_64 { 16 } else { 8 };
    let dyn_len = usize::try_from(dyn_filesz.min(1024 * 1024)).ok()?;
    file.seek(SeekFrom::Start(dyn_offset)).ok()?;
    let dyn_bytes = read_up_to(file, dyn_len)?;

    let mut needed_offs = Vec::new();
    let mut rpath_offs = Vec::new();
    let mut runpath_offs = Vec::new();
    let mut strtab_vaddr: Option<u64> = None;
    let mut strsz: Option<u64> = None;

    for chunk in dyn_bytes.chunks_exact(entry_size) {
        let (tag, val) = if is_64 {
            (u64_at(chunk, 0), u64_at(chunk, 8))
        } else {
            (u64::from(u32_at(chunk, 0)), u64::from(u32_at(chunk, 4)))
        };
        match tag {
            0 => break,                        // DT_NULL
            1 => needed_offs.push(val),        // DT_NEEDED
            5 => strtab_vaddr = Some(val),     // DT_STRTAB
            10 => strsz = Some(val),           // DT_STRSZ
            15 => rpath_offs.push(val),        // DT_RPATH
            29 => runpath_offs.push(val),      // DT_RUNPATH
            _ => {}
        }
    }

    if needed_offs.is_empty() {
        return Some(DynamicDeps {
            format: BinaryFormat::Elf,
            needed: Vec::new(),
            rpaths: Vec::new(),
            runpaths: Vec::new(),
        });
    }

    let mut strtab_loc: Option<(u64, u64)> = strtab_vaddr.and_then(|vaddr| {
        loads.iter().find_map(|&(seg_vaddr, seg_off, seg_filesz)| {
            let rel = vaddr.checked_sub(seg_vaddr)?;
            if rel < seg_filesz {
                let avail = seg_filesz - rel;
                let max_sz = strsz.map_or(avail, |s| s.min(avail));
                Some((seg_off.checked_add(rel)?, max_sz))
            } else {
                None
            }
        })
    });

    // Fallback to section headers if PT_LOAD did not cover DT_STRTAB.
    let min_shent = if is_64 { 64 } else { 40 };
    if strtab_loc.is_none()
        && shoff > 0
        && shnum > 0
        && shnum <= 4096
        && shentsize >= min_shent
        && shentsize <= 1024
        && let Some(sh_len) = shnum.checked_mul(shentsize)
        && file.seek(SeekFrom::Start(shoff)).is_ok()
    {
        let mut sh_bytes = vec![0u8; sh_len];
        if file.read_exact(&mut sh_bytes).is_ok() {
            for chunk in sh_bytes.chunks_exact(shentsize) {
                let sh_type = u32_at(chunk, 4);
                if sh_type == 6 {
                    // SHT_DYNAMIC
                    let sh_link = usize::try_from(u32_at(chunk, if is_64 { 40 } else { 24 })).ok();
                    if let Some(link) = sh_link
                        && link < shnum
                    {
                        let str_sh = &sh_bytes[link * shentsize..(link + 1) * shentsize];
                        let (off, sz) = if is_64 {
                            (u64_at(str_sh, 24), u64_at(str_sh, 32))
                        } else {
                            (u64::from(u32_at(str_sh, 16)), u64::from(u32_at(str_sh, 20)))
                        };
                        strtab_loc = Some((off, strsz.map_or(sz, |s| s.min(sz))));
                    }
                    break;
                }
            }
        }
    }

    let (strtab_off, max_strsz) = strtab_loc?;
    let mut needed = Vec::with_capacity(needed_offs.len());
    for off in needed_offs {
        if let Some(name) = read_cstr_at(file, strtab_off, max_strsz, off) {
            needed.push(NeededLib { name, weak: false });
        }
    }
    let mut rpaths = Vec::new();
    for off in rpath_offs {
        if let Some(raw) = read_cstr_at(file, strtab_off, max_strsz, off) {
            rpaths.extend(raw.split(':').filter(|s| !s.is_empty()).map(str::to_string));
        }
    }
    let mut runpaths = Vec::new();
    for off in runpath_offs {
        if let Some(raw) = read_cstr_at(file, strtab_off, max_strsz, off) {
            runpaths.extend(raw.split(':').filter(|s| !s.is_empty()).map(str::to_string));
        }
    }

    Some(DynamicDeps { format: BinaryFormat::Elf, needed, rpaths, runpaths })
}

fn parse_fat_macho_deps(file: &mut fs::File, magic: [u8; 4]) -> Option<DynamicDeps> {
    let is_64 = magic[3] == 0xBF;
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hdr = [0u8; 8];
    file.read_exact(&mut hdr).ok()?;
    let nfat = usize::try_from(u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]])).ok()?;
    if nfat == 0 || nfat > 32 {
        return None;
    }
    let entry_size = if is_64 { 32 } else { 20 };
    let mut arch_bytes = vec![0u8; nfat.checked_mul(entry_size)?];
    file.read_exact(&mut arch_bytes).ok()?;

    let mut slices = Vec::with_capacity(nfat);
    for chunk in arch_bytes.chunks_exact(entry_size) {
        let cputype = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let offset = if is_64 {
            u64::from_be_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
            ])
        } else {
            u64::from(u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]))
        };
        slices.push((cputype, offset));
    }

    let host_cputype: Option<u32> = if cfg!(target_arch = "aarch64") {
        Some(0x0100_000C)
    } else if cfg!(target_arch = "x86_64") {
        Some(0x0100_0007)
    } else {
        None
    };

    if let Some(target) = host_cputype
        && let Some(&(_, offset)) = slices.iter().find(|&&(cpu, _)| cpu == target)
    {
        return parse_thin_macho_deps(file, offset);
    }

    let mut merged = DynamicDeps {
        format: BinaryFormat::MachO,
        needed: Vec::new(),
        rpaths: Vec::new(),
        runpaths: Vec::new(),
    };
    let mut parsed_any = false;
    for &(_, offset) in &slices {
        if let Some(deps) = parse_thin_macho_deps(file, offset) {
            parsed_any = true;
            merged.needed.extend(deps.needed);
            merged.rpaths.extend(deps.rpaths);
        }
    }
    parsed_any.then_some(merged)
}

fn parse_thin_macho_deps(file: &mut fs::File, slice_offset: u64) -> Option<DynamicDeps> {
    file.seek(SeekFrom::Start(slice_offset)).ok()?;
    let mut hdr = [0u8; 32];
    file.read_exact(&mut hdr[..28]).ok()?;
    let (is_64, big_endian) = match [hdr[0], hdr[1], hdr[2], hdr[3]] {
        [0xFE, 0xED, 0xFA, 0xCE] => (false, true),
        [0xCE, 0xFA, 0xED, 0xFE] => (false, false),
        [0xFE, 0xED, 0xFA, 0xCF] => {
            file.read_exact(&mut hdr[28..32]).ok()?;
            (true, true)
        }
        [0xCF, 0xFA, 0xED, 0xFE] => {
            file.read_exact(&mut hdr[28..32]).ok()?;
            (true, false)
        }
        _ => return None,
    };
    let u32_at = |b: &[u8], off: usize| -> u32 {
        let arr: [u8; 4] = [b[off], b[off + 1], b[off + 2], b[off + 3]];
        if big_endian { u32::from_be_bytes(arr) } else { u32::from_le_bytes(arr) }
    };
    let header_size = if is_64 { 32u64 } else { 28u64 };
    let ncmds = usize::try_from(u32_at(&hdr, 16)).ok()?;
    let sizeofcmds = usize::try_from(u32_at(&hdr, 20)).ok()?;
    if ncmds > 4096 || sizeofcmds > 4 * 1024 * 1024 {
        return None;
    }

    file.seek(SeekFrom::Start(slice_offset.checked_add(header_size)?)).ok()?;
    let mut cmds = vec![0u8; sizeofcmds];
    file.read_exact(&mut cmds).ok()?;

    let mut needed = Vec::new();
    let mut rpaths = Vec::new();
    let mut off = 0usize;
    for _ in 0..ncmds {
        if off + 8 > cmds.len() {
            break;
        }
        let cmd = u32_at(&cmds, off);
        let cmdsize = usize::try_from(u32_at(&cmds, off + 4)).ok()?;
        if cmdsize < 8 || off + cmdsize > cmds.len() {
            break;
        }
        match cmd {
            // LC_LOAD_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB | LC_LOAD_UPWARD_DYLIB
            0x0000_000C | 0x8000_001F | 0x0000_0020 | 0x8000_0023 if cmdsize >= 24 => {
                let str_off = usize::try_from(u32_at(&cmds, off + 8)).ok()?;
                if str_off >= 24
                    && str_off < cmdsize
                    && let Some(name) = read_cstr_from_slice(&cmds[off + str_off..off + cmdsize])
                {
                    needed.push(NeededLib { name, weak: false });
                }
            }
            // LC_LOAD_WEAK_DYLIB
            0x8000_0018 if cmdsize >= 24 => {
                let str_off = usize::try_from(u32_at(&cmds, off + 8)).ok()?;
                if str_off >= 24
                    && str_off < cmdsize
                    && let Some(name) = read_cstr_from_slice(&cmds[off + str_off..off + cmdsize])
                {
                    needed.push(NeededLib { name, weak: true });
                }
            }
            // LC_RPATH
            0x8000_001C if cmdsize >= 12 => {
                let str_off = usize::try_from(u32_at(&cmds, off + 8)).ok()?;
                if str_off >= 12
                    && str_off < cmdsize
                    && let Some(path) = read_cstr_from_slice(&cmds[off + str_off..off + cmdsize])
                {
                    rpaths.push(path);
                }
            }
            _ => {}
        }
        off += cmdsize;
    }

    Some(DynamicDeps {
        format: BinaryFormat::MachO,
        needed,
        rpaths,
        runpaths: Vec::new(),
    })
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn is_compiler_backend_lib(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("libllvm")
        || lower.starts_with("libclang")
        || lower.starts_with("liblto")
        || lower.starts_with("libmlir")
        || lower.starts_with("libpolly")
        || lower.starts_with("libbfd")
        || lower.starts_with("libopcodes")
}

fn is_system_lib_dir(dir: &Path) -> bool {
    let norm = fs::canonicalize(dir).unwrap_or_else(|_| lexical_normalize(dir));
    let s = norm.to_string_lossy();
    let trimmed = s.trim_end_matches('/');
    matches!(trimmed, "/lib" | "/lib64" | "/usr/lib" | "/usr/lib64")
        || trimmed.starts_with("/System/Library/")
        || trimmed
            .strip_prefix("/usr/lib/")
            .or_else(|| trimmed.strip_prefix("/lib/"))
            .is_some_and(|sub| !sub.contains('/') && sub.contains("-linux-"))
}

fn expand_elf_rpath_entry(raw: &str, origin: &Path) -> Vec<PathBuf> {
    if raw.is_empty() {
        return Vec::new();
    }
    let origin_str = origin.to_string_lossy();
    let base = raw.replace("${ORIGIN}", &origin_str).replace("$ORIGIN", &origin_str);
    if base.contains("${LIB}") || base.contains("$LIB") {
        ["lib64", "lib"]
            .into_iter()
            .map(|lib| PathBuf::from(base.replace("${LIB}", lib).replace("$LIB", lib)))
            .collect()
    } else {
        vec![PathBuf::from(base)]
    }
}

fn expand_macho_path(raw: &str, loader_dir: &Path, exec_dir: &Path) -> Option<PathBuf> {
    if let Some(rest) = raw.strip_prefix("@loader_path") {
        if rest.is_empty() {
            return Some(loader_dir.to_path_buf());
        }
        return rest.strip_prefix('/').map(|rel| loader_dir.join(rel));
    }
    if let Some(rest) = raw.strip_prefix("@executable_path") {
        if rest.is_empty() {
            return Some(exec_dir.to_path_buf());
        }
        return rest.strip_prefix('/').map(|rel| exec_dir.join(rel));
    }
    Some(PathBuf::from(raw))
}

fn host_linux_multiarch() -> Option<&'static str> {
    if cfg!(target_arch = "x86_64") {
        Some("x86_64-linux-gnu")
    } else if cfg!(target_arch = "aarch64") {
        Some("aarch64-linux-gnu")
    } else if cfg!(target_arch = "riscv64") {
        Some("riscv64-linux-gnu")
    } else if cfg!(target_arch = "s390x") {
        Some("s390x-linux-gnu")
    } else if cfg!(target_arch = "arm") {
        Some("arm-linux-gnueabihf")
    } else if cfg!(target_arch = "x86") {
        Some("i386-linux-gnu")
    } else {
        None
    }
}

pub(super) fn ld_so_conf_dirs() -> Vec<PathBuf> {
    fn collect_from(path: &Path, depth: u8, out: &mut Vec<PathBuf>) {
        if depth > 2 {
            return;
        }
        let Ok(text) = fs::read_to_string(path) else {
            return;
        };
        let base_dir = path.parent().unwrap_or_else(|| Path::new("/etc"));
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(pattern) = line.strip_prefix("include").and_then(|s| s.strip_prefix(char::is_whitespace)) {
                let pattern = pattern.trim();
                let full = if Path::new(pattern).is_absolute() {
                    PathBuf::from(pattern)
                } else {
                    base_dir.join(pattern)
                };
                if let Some(file_pat) = full.file_name().and_then(|s| s.to_str())
                    && file_pat.contains('*')
                    && let Some(parent) = full.parent()
                    && let Ok(entries) = fs::read_dir(parent)
                {
                    let (prefix, suffix) = file_pat.split_once('*').unwrap_or(("", ""));
                    let mut matches: Vec<PathBuf> = entries
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| {
                            p.file_name()
                                .and_then(|s| s.to_str())
                                .is_some_and(|n| n.starts_with(prefix) && n.ends_with(suffix))
                        })
                        .collect();
                    matches.sort();
                    for m in matches {
                        collect_from(&m, depth + 1, out);
                    }
                } else {
                    collect_from(&full, depth + 1, out);
                }
            } else if Path::new(line).is_absolute() {
                out.push(PathBuf::from(line));
            }
        }
    }
    let mut dirs = Vec::new();
    if cfg!(target_os = "linux") {
        collect_from(Path::new("/etc/ld.so.conf"), 0, &mut dirs);
    }
    dirs
}

fn is_under_non_system_prefix(path: &Path, root_prefix: Option<&Path>) -> bool {
    let Some(prefix) = root_prefix else {
        return false;
    };
    let s = prefix.to_string_lossy();
    let trimmed = s.trim_end_matches('/');
    if matches!(trimmed, "" | "/" | "/usr" | "/usr/local") {
        return false;
    }
    path.starts_with(prefix)
}

fn env_lib_paths(var: &str) -> Vec<PathBuf> {
    std::env::var_os(var)
        .map(|val| std::env::split_paths(&val).filter(|p| !p.as_os_str().is_empty()).collect())
        .unwrap_or_default()
}

fn push_prefix_lib_dirs(prefix: &Path, out: &mut Vec<PathBuf>) {
    out.push(prefix.join("lib"));
    out.push(prefix.join("lib64"));
    if let Some(multi) = host_linux_multiarch() {
        out.push(prefix.join("lib").join(multi));
    }
}

/// Discover and content-hash toolchain-local and compiler-backend shared
/// libraries (such as `libLLVM.so` / `libclang-cpp.so` / `libLLVM.dylib`)
/// referenced by `binary`. Each discovered library's digest is memoized in
/// `cache_dir` alongside the driver binary itself.
pub(super) fn toolchain_shared_lib_hashes(
    binary: &Path,
    file: &mut fs::File,
) -> Option<Vec<(PathBuf, String)>> {
    let cache_dir = crate::store::forge_home().join("cache");
    toolchain_shared_lib_hashes_in(binary, file, &cache_dir, SystemTime::now())
}

fn toolchain_shared_lib_hashes_in(
    root_binary: &Path,
    root_file: &mut fs::File,
    cache_dir: &Path,
    started: SystemTime,
) -> Option<Vec<(PathBuf, String)>> {
    let Some(root_deps) = parse_dynamic_deps(root_file) else {
        return Some(Vec::new());
    };
    let Some(root_dir) = root_binary.parent() else {
        return Some(Vec::new());
    };
    let root_prefix = root_dir.parent();

    let mut visited: HashSet<PathBuf> = HashSet::new();
    visited.insert(root_binary.to_path_buf());
    let mut found_libs: BTreeMap<PathBuf, String> = BTreeMap::new();
    let mut queue: VecDeque<(PathBuf, DynamicDeps)> = VecDeque::new();

    let inherited_rpaths: Vec<PathBuf> = match root_deps.format {
        BinaryFormat::Elf => {
            if root_deps.runpaths.is_empty() {
                root_deps
                    .rpaths
                    .iter()
                    .flat_map(|r| expand_elf_rpath_entry(r, root_dir))
                    .collect()
            } else {
                Vec::new()
            }
        }
        BinaryFormat::MachO => root_deps
            .rpaths
            .iter()
            .filter_map(|r| expand_macho_path(r, root_dir, root_dir))
            .collect(),
    };

    let ld_library_path = env_lib_paths("LD_LIBRARY_PATH");
    let dyld_library_path = env_lib_paths("DYLD_LIBRARY_PATH");
    let mut ld_conf_cache: Option<Vec<PathBuf>> = None;

    queue.push_back((root_binary.to_path_buf(), root_deps));

    while let Some((current_path, deps)) = queue.pop_front() {
        let Some(current_dir) = current_path.parent() else {
            continue;
        };
        let current_prefix = current_dir.parent();

        for dep in &deps.needed {
            let basename = Path::new(&dep.name)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&dep.name);
            let is_backend = is_compiler_backend_lib(basename);

            let resolved_cand: Option<PathBuf> = match deps.format {
                BinaryFormat::Elf => {
                    if dep.name.contains('/') {
                        let cand = if Path::new(&dep.name).is_absolute() {
                            PathBuf::from(&dep.name)
                        } else {
                            current_dir.join(&dep.name)
                        };
                        if fs::metadata(&cand).is_ok_and(|m| m.is_file())
                            && (is_backend || !cand.parent().is_some_and(is_system_lib_dir))
                        {
                            Some(cand)
                        } else {
                            None
                        }
                    } else {
                        // ELF dynamic loader search order: DT_RPATH (if no DT_RUNPATH),
                        // LD_LIBRARY_PATH, DT_RUNPATH, then sibling/system dirs for backend libs.
                        let mut dirs: Vec<(PathBuf, bool)> = Vec::new();
                        if deps.runpaths.is_empty() {
                            for raw in &deps.rpaths {
                                for d in expand_elf_rpath_entry(raw, current_dir) {
                                    dirs.push((d, true));
                                }
                            }
                            for d in &inherited_rpaths {
                                dirs.push((d.clone(), true));
                            }
                        }
                        for d in &ld_library_path {
                            dirs.push((d.clone(), false));
                        }
                        for raw in &deps.runpaths {
                            for d in expand_elf_rpath_entry(raw, current_dir) {
                                dirs.push((d, true));
                            }
                        }
                        let mut hit: Option<PathBuf> = None;
                        for (dir, explicit_rpath) in &dirs {
                            let cand = dir.join(&dep.name);
                            if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                                if is_backend || (*explicit_rpath && !is_system_lib_dir(dir)) {
                                    hit = Some(cand);
                                }
                                break;
                            }
                        }
                        if hit.is_none() && is_backend {
                            let mut extra = vec![current_dir.to_path_buf()];
                            if let Some(p) = current_prefix {
                                push_prefix_lib_dirs(p, &mut extra);
                            }
                            if let Some(p) = root_prefix
                                && Some(p) != current_prefix
                            {
                                push_prefix_lib_dirs(p, &mut extra);
                            }
                            if let Some(multi) = host_linux_multiarch() {
                                extra.push(PathBuf::from("/usr/lib").join(multi));
                                extra.push(PathBuf::from("/lib").join(multi));
                            }
                            for std_dir in ["/usr/lib64", "/usr/lib", "/lib64", "/lib"] {
                                extra.push(PathBuf::from(std_dir));
                            }
                            for dir in &extra {
                                let cand = dir.join(&dep.name);
                                if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                                    hit = Some(cand);
                                    break;
                                }
                            }
                            if hit.is_none() {
                                let conf_dirs = ld_conf_cache.get_or_insert_with(ld_so_conf_dirs);
                                for dir in conf_dirs.iter() {
                                    let cand = dir.join(&dep.name);
                                    if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                                        hit = Some(cand);
                                        break;
                                    }
                                }
                            }
                        }
                        hit
                    }
                }
                BinaryFormat::MachO => {
                    if dep.name.starts_with("@loader_path") || dep.name.starts_with("@executable_path") {
                        expand_macho_path(&dep.name, current_dir, root_dir).filter(|cand| {
                            fs::metadata(cand).is_ok_and(|m| m.is_file())
                                && (is_backend || !cand.parent().is_some_and(is_system_lib_dir))
                        })
                    } else if let Some(rel) = dep.name.strip_prefix("@rpath/") {
                        let mut hit = None;
                        for dir in &dyld_library_path {
                            for cand in [dir.join(rel), dir.join(basename)] {
                                if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                                    if is_backend || !is_system_lib_dir(dir) {
                                        hit = Some(cand);
                                    }
                                    break;
                                }
                            }
                            if hit.is_some() {
                                break;
                            }
                        }
                        if hit.is_none() {
                            let mut rpaths: Vec<PathBuf> = deps
                                .rpaths
                                .iter()
                                .filter_map(|r| expand_macho_path(r, current_dir, root_dir))
                                .collect();
                            rpaths.extend(inherited_rpaths.iter().cloned());
                            for dir in &rpaths {
                                let cand = dir.join(rel);
                                if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                                    if is_backend || !is_system_lib_dir(dir) {
                                        hit = Some(cand);
                                    }
                                    break;
                                }
                            }
                        }
                        if hit.is_none() && is_backend {
                            let mut extra = vec![current_dir.to_path_buf()];
                            if let Some(p) = current_prefix {
                                push_prefix_lib_dirs(p, &mut extra);
                            }
                            if let Some(p) = root_prefix
                                && Some(p) != current_prefix
                            {
                                push_prefix_lib_dirs(p, &mut extra);
                            }
                            for dir in &extra {
                                let cand = dir.join(rel);
                                if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                                    hit = Some(cand);
                                    break;
                                }
                            }
                        }
                        hit
                    } else if Path::new(&dep.name).is_absolute() {
                        let mut hit = None;
                        if is_backend {
                            for dir in &dyld_library_path {
                                let cand = dir.join(basename);
                                if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                                    hit = Some(cand);
                                    break;
                                }
                            }
                        }
                        if hit.is_none() {
                            let cand = PathBuf::from(&dep.name);
                            if fs::metadata(&cand).is_ok_and(|m| m.is_file())
                                && (is_backend
                                    || (!cand.parent().is_some_and(is_system_lib_dir)
                                        && is_under_non_system_prefix(&cand, root_prefix)))
                            {
                                hit = Some(cand);
                            }
                        }
                        hit
                    } else {
                        None
                    }
                }
            };

            let Some(cand) = resolved_cand else {
                if is_backend && !dep.weak {
                    // Fail closed if a required compiler backend shared library
                    // cannot be resolved on disk.
                    return None;
                }
                continue;
            };

            let canon = cand.canonicalize().ok()?;
            if !visited.insert(canon.clone()) {
                continue;
            }
            if found_libs.len() >= MAX_TOOLCHAIN_SHARED_LIBS {
                return None;
            }
            let mut lib_file = fs::File::open(&canon).ok()?;
            let lib_sha = binary_content_hash_in(&canon, &mut lib_file, cache_dir, started)?;
            found_libs.insert(canon.clone(), lib_sha);
            if let Some(sub_deps) = parse_dynamic_deps(&mut lib_file) {
                queue.push_back((canon, sub_deps));
            }
        }
    }

    Some(found_libs.into_iter().collect())
}

fn respects_path(cache: &Path, path: &OsStr) -> bool {
    let cache_dir = crate::store::forge_home().join("cache");
    respects_path_in(cache, path, &cache_dir)
}

fn respects_path_in(cache: &Path, path: &OsStr, cache_dir: &Path) -> bool {
    let key = respects_path_cache_key(cache, path);
    let cache_file = cache_dir.join(RESPECTS_CACHE_FILE);
    if let Some(key) = key.as_deref()
        && let Ok(text) = fs::read_to_string(&cache_file)
    {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('\t')
                && k == key
            {
                match v {
                    "1" => return true,
                    "0" => return false,
                    _ => {}
                }
            }
        }
    }
    // These settings override standard ccache compiler lookup. Keep explicit
    // ccache configurations in charge instead of installing aliases.
    let mut cmd = Command::new(cache);
    cmd.env("PATH", path).args(["--get-config=compiler", "--get-config=path"]);
    let Ok(out) = crate::child::output(&mut cmd) else {
        return false;
    };
    let ok = out.status.success() && out.stdout == b"\n\n";
    if out.status.success()
        && let Some(key) = key
    {
        let mut entries = Vec::with_capacity(MAX_RESPECTS_ENTRIES);
        entries.push(format!("{key}\t{}", ok as u8));
        if let Ok(existing) = fs::read_to_string(&cache_file) {
            for line in existing.lines() {
                if entries.len() >= MAX_RESPECTS_ENTRIES {
                    break;
                }
                if let Some((k, v)) = line.split_once('\t')
                    && k != key
                    && matches!(v, "0" | "1")
                {
                    entries.push(format!("{k}\t{v}"));
                }
            }
        }
        let body = format!("{}\n", entries.join("\n"));
        let tmp = cache_dir.join(format!("{RESPECTS_CACHE_FILE}.tmp.{}", std::process::id()));
        if crate::store::with_private_parent(&tmp, || fs::write(&tmp, &body)).is_ok() {
            let _ = fs::rename(&tmp, &cache_file);
        }
    }
    ok
}

fn make_wrappers(path: &[PathBuf], cache: &Path, zig: Option<&Path>) -> Option<PathBuf> {
    let executable = std::env::current_exe().ok()?;
    let cache_binary = cache.canonicalize().ok()?;
    let drivers: Vec<_> = DRIVERS
        .iter()
        .copied()
        .filter(|name| {
            let Some(compiler) = find(path, name.as_ref()).and_then(|p| p.canonicalize().ok())
            else {
                return false;
            };
            compiler != cache_binary && compiler_file(&compiler).is_some()
        })
        .collect();
    if drivers.is_empty() && zig.is_none() {
        return None;
    }
    // Stable paths keep PATH lookups reproducible across runs. ccache can
    // recognize its own symlinks and skip them when explicitly invoked.
    let mut hash = Hasher::derive_key("forge store v2 native wrapper dir");
    hash.field(executable.as_os_str().as_encoded_bytes());
    hash.field(cache.as_os_str().as_encoded_bytes());
    if let Some(zig) = zig {
        hash.field("zig");
        hash.field(zig.as_os_str().as_encoded_bytes());
    }
    for driver in &drivers {
        hash.field(driver);
    }
    let dir = std::path::absolute(crate::store::forge_home())
        .ok()?
        .join("cache")
        .join(WRAPPER_DIR)
        .join(hash.hex());
    let fresh = match crate::store::with_private_parent(&dir, || fs::DirBuilder::new().mode(0o700).create(&dir)) {
        Ok(()) => true,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => false,
        Err(_) => return None,
    };
    for (name, target) in drivers
        .into_iter()
        .map(|name| (name, cache))
        .chain([(CHECK, executable.as_path())])
        .chain(zig.map(|_| ("zig", executable.as_path())))
    {
        if !ensure_alias(&dir.join(name), target, fresh) {
            return None;
        }
    }
    Some(dir)
}

pub(super) fn ensure_alias(link: &Path, target: &Path, fresh: bool) -> bool {
    let matches = || fs::read_link(link).is_ok_and(|p| p == target);
    // Warm directories normally need a single readlink. Another process
    // may be populating a new directory at the same time.
    (!fresh && matches()) || symlink(target, link).is_ok() || matches()
}

/// Is this a compiler to have an alias of `executable` for?
pub(super) fn is_compiler(path: &Path, executable: &Path) -> bool {
    let Ok(file) = path.canonicalize() else { return false };
    executable.canonicalize().is_ok_and(|own| own != file) && compiler_file(&file).is_some()
}

/// Script-based launchers can dispatch to a compiler whose identity we
/// cannot check. Keep them in charge.
fn compiler_file(path: &Path) -> Option<fs::File> {
    if matches!(
        path.file_name()?.to_str()?,
        "ccache" | "sccache" | "distcc" | "icecc" | "cachepot" | "buildcache" | "kache"
    ) {
        return None;
    }
    let mut magic = [0; 2];
    let mut file = fs::File::open(path).ok()?;
    file.read_exact(&mut magic).ok()?;
    if &magic == b"#!" {
        return None;
    }
    Some(file)
}

fn pinned_xcode() -> Option<(OsString, OsString)> {
    if !cfg!(target_os = "macos")
        || ["TOOLCHAINS", "xcrun_nocache", "xcrun_log", "xcrun_verbose"]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
    {
        return None;
    }
    let developer = std::env::var_os("DEVELOPER_DIR")?;
    let sdk = std::env::var_os("SDKROOT")?;
    (Path::new(&developer).is_absolute() && Path::new(&sdk).is_absolute())
        .then_some((developer, sdk))
}

fn session_cc() -> Option<PathBuf> {
    let (developer, sdk) = pinned_xcode()?;
    // Cargo and build scripts can override the toolchain environment.
    if std::env::var_os(XCODE_DEVELOPER).as_ref() != Some(&developer)
        || std::env::var_os(XCODE_SDK).as_ref() != Some(&sdk)
        || !Path::new(&sdk).is_dir()
    {
        return None;
    }
    let session = PathBuf::from(std::env::var_os("__FORGE_SESSION")?);
    let tools = fs::read_to_string(crate::wrapper::link_tools_file(&session)).ok()?;
    let cc = Path::new(&developer).join("Toolchains/XcodeDefault.xctoolchain/usr/bin/cc");
    // The linker lookup runs in parallel with Cargo and may not be ready.
    (Path::new(tools.lines().next()?) == cc)
        .then(|| cc.canonicalize().ok())
        .flatten()
}

pub(super) fn xcode_sdk_identity(root: &Path, hash: &mut Hasher) -> Option<()> {
    let canonical = root.canonicalize().ok()?;
    hash.field(root.as_os_str().as_encoded_bytes());
    hash.field(canonical.as_os_str().as_encoded_bytes());
    // Xcode can replace an SDK at the same path. ccache preprocesses the
    // headers; include the SDK release and system build read by the driver.
    let mut settings = false;
    for name in ["SDKSettings.json", "SDKSettings.plist", "System/Library/CoreServices/SystemVersion.plist"] {
        hash.field(name);
        match fs::read(canonical.join(name)) {
            Ok(data) => {
                settings |= name.starts_with("SDKSettings.");
                hash.field(data);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => hash.field([]),
            Err(_) => return None,
        }
    }
    settings.then_some(())
}

pub(super) fn compiler_identity(compiler: &Path) -> Option<String> {
    let cache_dir = crate::store::forge_home().join("cache");
    compiler_identity_in(compiler, &cache_dir, SystemTime::now())
}

fn compiler_identity_in(compiler: &Path, cache_dir: &Path, started: SystemTime) -> Option<String> {
    let resolved = if cfg!(target_os = "macos") && compiler.parent() == Some(Path::new("/usr/bin"))
    {
        (compiler == Path::new("/usr/bin/cc"))
            .then(session_cc)
            .flatten()
            .or_else(|| {
                let driver = crate::front::xcrun(&["--find", compiler.file_name()?.to_str()?])?;
                Path::new(&driver).canonicalize().ok()
            })?
    } else {
        compiler.canonicalize().ok()?
    };
    let mut file = compiler_file(&resolved)?;
    let content_sha = binary_content_hash_in(&resolved, &mut file, cache_dir, started)?;
    let shared_libs = toolchain_shared_lib_hashes_in(&resolved, &mut file, cache_dir, started)?;
    let mut hash = Hasher::derive_key("forge store v3 native compiler");
    #[cfg(target_os = "macos")]
    let sdk = std::env::var_os("SDKROOT").map(PathBuf::from).filter(|p| p.is_absolute());
    #[cfg(target_os = "macos")]
    if sdk.is_some()
        || compiler.parent() == Some(Path::new("/usr/bin"))
        || resolved.ancestors().any(|p| p.extension() == Some(OsStr::new("xctoolchain")))
    {
        // Standalone Clang reads SDKROOT too. Query the implicit Xcode
        // SDK without setting SDKROOT for the actual compilation.
        let root = sdk.or_else(|| crate::front::xcrun(&["--show-sdk-path"]).map(PathBuf::from))?;
        xcode_sdk_identity(&root, &mut hash)?;
    }
    hash.field(resolved.as_os_str().as_encoded_bytes());
    hash.field(&content_sha);
    for (lib_path, lib_sha) in shared_libs {
        hash.field("shared-lib");
        hash.field(lib_path.as_os_str().as_encoded_bytes());
        hash.field(&lib_sha);
    }
    for &name in TOOL_ENV.iter().flat_map(|names| names.iter()) {
        hash.field(name);
        hash.field(
            std::env::var_os(name)
                .unwrap_or_default()
                .as_encoded_bytes(),
        );
    }
    Some(hash.hex())
}

/// Called by ccache with the original compiler path, where a failed check
/// makes ccache run the compiler without using the cache, or in the place of
/// a compiler. A build script can keep an alias's path (CMake does) and run
/// it in another environment: it is always a compiler.
pub(super) fn run(argv0: &OsStr, args: &mut impl Iterator<Item = OsString>) -> Option<u8> {
    if let Some(status) = forge_cc::run_alias(argv0, args) {
        return Some(status);
    }
    let name = Path::new(argv0).file_name()?;
    if name == "zig" {
        return Some(zig_cache::run(&args.collect::<Vec<_>>()));
    }
    if DRIVERS.iter().any(|driver| name == *driver) || forge_cc::is_driver(name) {
        return Some(native_objects::run(name, &args.collect::<Vec<_>>()));
    }
    if Path::new(argv0).file_name()? != CHECK || std::env::var_os(WRAPPERS).is_none() {
        return None;
    }
    let identity = args.next().and_then(|path| compiler_identity(Path::new(&path)));
    let Some(identity) = identity else {
        return Some(1);
    };
    println!("{identity}");
    Some(0)
}


#[cfg(test)]
pub(super) use tests::build_synthetic_macho64;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_aliases_can_be_reused_and_never_replace_a_different_link() {
        let dir = crate::store::test_dir("native-alias");
        let alias = dir.join("cc");
        let cache = dir.join("ccache");
        assert!(ensure_alias(&alias, &cache, true));
        assert!(ensure_alias(&alias, &cache, false));
        assert!(ensure_alias(&alias, &cache, true), "another process installed the same alias");
        assert!(!ensure_alias(&alias, &dir.join("other"), false));
        assert_eq!(fs::read_link(alias).unwrap(), cache);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unrelated_invocations_keep_all_their_arguments() {
        let mut args = std::iter::once(OsString::from("build"));
        assert!(run(OsStr::new("forge"), &mut args).is_none());
        assert_eq!(args.next().as_deref(), Some(OsStr::new("build")));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sdk_replacement_at_the_same_path_changes_native_identity() {
        let sdk = crate::store::test_dir("sdk-identity");
        let fingerprint = || {
            let mut hash = Hasher::derive_key("forge store v2 xcode sdk identity test");
            xcode_sdk_identity(&sdk, &mut hash)?;
            Some(hash.hex())
        };
        assert!(fingerprint().is_none());
        let settings = sdk.join("SDKSettings.json");
        fs::write(&settings, b"SDK build A").unwrap();
        let first = fingerprint().unwrap();
        fs::write(settings, b"SDK build B").unwrap();
        assert_ne!(fingerprint().unwrap(), first);
        fs::remove_dir_all(sdk).unwrap();
    }

    #[test]
    fn respects_path_caches_and_invalidates_on_binary_change() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::store::test_dir("ccache-respects");
        let cache_dir = dir.join("cache");
        let log = dir.join("calls");
        let fake = dir.join("ccache");
        let write_fake = |out: &str| {
            fs::write(&fake, format!("#!/bin/sh\necho call >> '{}'\nprintf '{out}'\n", log.display())).unwrap();
            fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();
        };
        write_fake("\\n\\n");
        let path = OsStr::new("/usr/bin:/bin");
        assert!(respects_path_in(&fake, path, &cache_dir));
        assert!(respects_path_in(&fake, path, &cache_dir));
        assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 1);

        // Replacing the binary changes its identity metadata and invalidates the cache.
        let replaced = dir.join("ccache.new");
        fs::write(&replaced, format!("#!/bin/sh\necho call >> '{}'\nprintf 'custom\\n\\n'\n", log.display())).unwrap();
        fs::set_permissions(&replaced, fs::Permissions::from_mode(0o755)).unwrap();
        fs::rename(&replaced, &fake).unwrap();
        assert!(!respects_path_in(&fake, path, &cache_dir));
        assert!(!respects_path_in(&fake, path, &cache_dir));
        assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 2);

        // Distinct PATH values share one bounded cache file instead of
        // accumulating per-key files on disk.
        for i in 0..24 {
            let p = OsString::from(format!("/usr/bin:/bin:/opt/p{i}"));
            assert!(!respects_path_in(&fake, &p, &cache_dir));
        }
        let cache_files: Vec<_> = fs::read_dir(&cache_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(cache_files, vec![OsString::from(RESPECTS_CACHE_FILE)]);
        let recorded = fs::read_to_string(cache_dir.join(RESPECTS_CACHE_FILE)).unwrap();
        assert_eq!(recorded.lines().count(), MAX_RESPECTS_ENTRIES);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compiler_identity_is_stable_across_inode_changes_and_invalidates_on_content_change() {
        let dir = crate::store::test_dir("compiler-identity-content");
        let bin = dir.join("fake-cc");
        let copy = dir.join("fake-cc.copy");
        fs::write(&bin, b"\x7fELFfake-compiler-v1").unwrap();
        let ino1 = fs::metadata(&bin).unwrap().ino();
        let id1 = compiler_identity(&bin).unwrap();

        // Replacing the file with identical bytes gives a fresh inode and
        // ctime (as happens across ephemeral container overlayfs mounts); the
        // portable compiler identity must remain identical.
        fs::write(&copy, b"\x7fELFfake-compiler-v1").unwrap();
        fs::rename(&copy, &bin).unwrap();
        let ino2 = fs::metadata(&bin).unwrap().ino();
        assert_ne!(ino2, ino1);
        assert_eq!(compiler_identity(&bin).unwrap(), id1);

        // Changing even a single byte (same length) must invalidate the identity.
        fs::write(&copy, b"\x7fELFfake-compiler-v2").unwrap();
        fs::rename(&copy, &bin).unwrap();
        assert_ne!(compiler_identity(&bin).unwrap(), id1);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_compilers_keep_each_others_digests() {
        let dir = crate::private_tmp::PrivateDir::new("compiler-digests").unwrap();
        let cache = dir.path().join("cache");
        let files = (0..8)
            .map(|i| {
                let path = dir.path().join(i.to_string());
                fs::write(&path, [i]).unwrap();
                path
            })
            .collect::<Vec<_>>();
        let started = SystemTime::now() + std::time::Duration::from_secs(10);
        let gate = std::sync::Barrier::new(files.len());
        std::thread::scope(|scope| {
            let (gate, cache) = (&gate, &cache);
            for path in &files {
                scope.spawn(move || {
                    gate.wait();
                    binary_content_hash_in(path, &mut fs::File::open(path).unwrap(), cache, started).unwrap();
                });
            }
        });
        let saved = fs::read_to_string(cache.join(BINARY_HASH_CACHE_FILE)).unwrap();
        assert_eq!(saved.lines().count(), files.len());
    }

    #[test]
    fn binary_content_hash_memoizes_settled_files_and_bounds_cache() {
        use std::time::Duration;

        let dir = crate::store::test_dir("binary-hash-memo");
        let cache_dir = dir.join("cache");
        let bin = dir.join("tool");
        let payload = b"\x7fELFbinary-payload-1";
        fs::write(&bin, payload).unwrap();
        // The simulated clock advances, but both same-size writes can land in
        // one filesystem tick. Give the first version a distinct timestamp.
        fs::File::open(&bin)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(30))
            .unwrap();

        // Unsettled files still return the exact BLAKE3 content hash without
        // writing a potentially racy memo entry.
        let expected = blake3::hash(payload).to_hex().to_string();
        let cache_file = cache_dir.join(BINARY_HASH_CACHE_FILE);
        let got = binary_content_hash_in(
            &bin,
            &mut fs::File::open(&bin).unwrap(),
            &cache_dir,
            SystemTime::UNIX_EPOCH,
        )
        .unwrap();
        assert_eq!(got, expected);
        assert!(!cache_file.exists(), "unsettled file must not write a memo entry");

        // Once settled (past the 2s coarse-filesystem settle margin), the memo
        // entry is written and reused, and a replacement binary immediately
        // computes the new digest.
        let settled_now = SystemTime::now() + Duration::from_secs(10);
        let got_settled =
            binary_content_hash_in(&bin, &mut fs::File::open(&bin).unwrap(), &cache_dir, settled_now).unwrap();
        assert_eq!(got_settled, expected);
        assert_eq!(fs::read_to_string(&cache_file).unwrap().lines().count(), 1);
        let got_cached =
            binary_content_hash_in(&bin, &mut fs::File::open(&bin).unwrap(), &cache_dir, settled_now).unwrap();
        assert_eq!(got_cached, expected);

        // The kernel stamps files with a clock that advances every few
        // milliseconds: without a pause, the new file, of the same length, can
        // have the ctime of the old one. `settled` excludes that for real
        // files; here the time given to the function is ahead of the clock.
        std::thread::sleep(Duration::from_millis(50));
        let payload2 = b"\x7fELFbinary-payload-2";
        // A simulated future clock does not advance the filesystem's
        // actual tick. Check an in-place write before the file settles,
        // then replace the inode while preserving size and mtime.
        let original_date = fs::metadata(&bin).unwrap().modified().unwrap();
        fs::write(&bin, payload2).unwrap();
        let same_tick = binary_content_hash_in(
            &bin,
            &mut fs::File::open(&bin).unwrap(),
            &cache_dir,
            SystemTime::UNIX_EPOCH,
        )
        .unwrap();
        assert_eq!(same_tick, blake3::hash(payload2).to_hex().to_string());
        let next = dir.join("replacement");
        fs::write(&next, payload2).unwrap();
        fs::File::open(&next)
            .unwrap()
            .set_modified(original_date)
            .unwrap();
        fs::rename(next, &bin).unwrap();
        let got2 = binary_content_hash_in(
            &bin,
            &mut fs::File::open(&bin).unwrap(),
            &cache_dir,
            SystemTime::now() + Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(got2, blake3::hash(payload2).to_hex().to_string());

        // Distinct settled files share one bounded memo file.
        let mut files = Vec::new();
        for i in 0..(MAX_BINARY_HASH_ENTRIES + 8) {
            let p = dir.join(format!("bin-{i}"));
            fs::write(&p, format!("\x7fELFtool-{i}")).unwrap();
            files.push(p);
        }
        let batch_settled = SystemTime::now() + Duration::from_secs(10);
        for p in &files {
            assert!(
                binary_content_hash_in(p, &mut fs::File::open(p).unwrap(), &cache_dir, batch_settled).is_some()
            );
        }
        let recorded = fs::read_to_string(&cache_file).unwrap();
        assert_eq!(recorded.lines().count(), MAX_BINARY_HASH_ENTRIES);
        fs::remove_dir_all(dir).unwrap();
    }

    fn build_synthetic_elf64(needed: &[&str], runpath: Option<&str>) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut push_str = |s: &str| -> u64 {
            let off = strtab.len() as u64;
            strtab.extend_from_slice(s.as_bytes());
            strtab.push(0);
            off
        };
        let needed_offs: Vec<u64> = needed.iter().map(|s| push_str(s)).collect();
        let runpath_off = runpath.map(&mut push_str);

        // Layout: [0..64] Ehdr | [64..176] 2 Phdrs | [176..dyn_end] PT_DYNAMIC | [strtab_off..] DT_STRTAB
        let ehdr_size = 64u64;
        let phdr_size = 56u64;
        let phnum = 2u16;
        let dyn_off = ehdr_size + u64::from(phnum) * phdr_size;
        let dyn_count = needed_offs.len() + usize::from(runpath_off.is_some()) + 3;
        let dyn_size = (dyn_count as u64) * 16;
        let strtab_off = dyn_off + dyn_size;
        let total_size = strtab_off + (strtab.len() as u64);

        let mut img = vec![0u8; total_size as usize];
        // ELF64 little-endian header
        img[0..4].copy_from_slice(b"\x7fELF");
        img[4] = 2; // ELFCLASS64
        img[5] = 1; // ELFDATA2LSB
        img[6] = 1; // EV_CURRENT
        img[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        img[32..40].copy_from_slice(&ehdr_size.to_le_bytes()); // e_phoff
        img[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes()); // e_ehsize
        img[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes()); // e_phentsize
        img[56..58].copy_from_slice(&phnum.to_le_bytes()); // e_phnum

        // Phdr 0: PT_LOAD covering the entire file at vaddr 0x1000
        let base_vaddr = 0x1000u64;
        let p0 = ehdr_size as usize;
        img[p0..p0 + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        img[p0 + 8..p0 + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
        img[p0 + 16..p0 + 24].copy_from_slice(&base_vaddr.to_le_bytes()); // p_vaddr
        img[p0 + 32..p0 + 40].copy_from_slice(&total_size.to_le_bytes()); // p_filesz
        img[p0 + 40..p0 + 48].copy_from_slice(&total_size.to_le_bytes()); // p_memsz

        // Phdr 1: PT_DYNAMIC
        let p1 = (ehdr_size + phdr_size) as usize;
        img[p1..p1 + 4].copy_from_slice(&2u32.to_le_bytes()); // PT_DYNAMIC
        img[p1 + 8..p1 + 16].copy_from_slice(&dyn_off.to_le_bytes()); // p_offset
        img[p1 + 16..p1 + 24].copy_from_slice(&(base_vaddr + dyn_off).to_le_bytes()); // p_vaddr
        img[p1 + 32..p1 + 40].copy_from_slice(&dyn_size.to_le_bytes()); // p_filesz
        img[p1 + 40..p1 + 48].copy_from_slice(&dyn_size.to_le_bytes()); // p_memsz

        // Dynamic entries
        let mut cursor = dyn_off as usize;
        let mut write_dyn = |tag: u64, val: u64| {
            img[cursor..cursor + 8].copy_from_slice(&tag.to_le_bytes());
            img[cursor + 8..cursor + 16].copy_from_slice(&val.to_le_bytes());
            cursor += 16;
        };
        for off in needed_offs {
            write_dyn(1, off); // DT_NEEDED
        }
        if let Some(off) = runpath_off {
            write_dyn(29, off); // DT_RUNPATH
        }
        write_dyn(5, base_vaddr + strtab_off); // DT_STRTAB
        write_dyn(10, strtab.len() as u64); // DT_STRSZ
        write_dyn(0, 0); // DT_NULL

        img[strtab_off as usize..].copy_from_slice(&strtab);
        img
    }

    pub(crate) fn build_synthetic_macho64(dylibs: &[&str], rpaths: &[&str]) -> Vec<u8> {
        let mut cmds = Vec::new();
        let mut ncmds = 0u32;
        for &name in dylibs {
            let raw_len = 24 + name.len() + 1;
            let cmdsize = (raw_len + 7) & !7;
            let start = cmds.len();
            cmds.resize(start + cmdsize, 0);
            cmds[start..start + 4].copy_from_slice(&0x0000_000Cu32.to_le_bytes()); // LC_LOAD_DYLIB
            cmds[start + 4..start + 8].copy_from_slice(&(cmdsize as u32).to_le_bytes());
            cmds[start + 8..start + 12].copy_from_slice(&24u32.to_le_bytes()); // name.offset
            cmds[start + 24..start + 24 + name.len()].copy_from_slice(name.as_bytes());
            ncmds += 1;
        }
        for &path in rpaths {
            let raw_len = 12 + path.len() + 1;
            let cmdsize = (raw_len + 7) & !7;
            let start = cmds.len();
            cmds.resize(start + cmdsize, 0);
            cmds[start..start + 4].copy_from_slice(&0x8000_001Cu32.to_le_bytes()); // LC_RPATH
            cmds[start + 4..start + 8].copy_from_slice(&(cmdsize as u32).to_le_bytes());
            cmds[start + 8..start + 12].copy_from_slice(&12u32.to_le_bytes()); // path.offset
            cmds[start + 12..start + 12 + path.len()].copy_from_slice(path.as_bytes());
            ncmds += 1;
        }
        let mut img = vec![0u8; 32 + cmds.len()];
        img[0..4].copy_from_slice(&[0xCF, 0xFA, 0xED, 0xFE]); // MH_MAGIC_64 LE
        img[16..20].copy_from_slice(&ncmds.to_le_bytes());
        img[20..24].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
        img[32..].copy_from_slice(&cmds);
        img
    }

    #[test]
    fn compiler_identity_hashes_elf_toolchain_shared_libs_and_memoizes() {
        use std::time::Duration;

        let dir = crate::store::test_dir("compiler-identity-elf-shlibs");
        let cache_dir = dir.join("cache");
        let bin_dir = dir.join("bin");
        let lib_dir = dir.join("lib");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let clang = bin_dir.join("clang");
        let libclang = lib_dir.join("libclang-cpp.so.18");
        let libllvm = lib_dir.join("libLLVM.so.18");

        // Driver -> libclang-cpp.so.18 -> libLLVM.so.18 (plus a system libc decoy).
        fs::write(&clang, build_synthetic_elf64(&["libclang-cpp.so.18", "libc.so.6"], Some("$ORIGIN/../lib"))).unwrap();
        fs::write(&libclang, build_synthetic_elf64(&["libLLVM.so.18"], Some("$ORIGIN"))).unwrap();
        fs::write(&libllvm, b"\x7fELFllvm-codegen-v1").unwrap();

        let settled_now = SystemTime::now() + Duration::from_secs(10);
        let id1 = compiler_identity_in(&clang, &cache_dir, settled_now).unwrap();

        // Driver + both transitive shared libraries must be memoized in the binary hash cache.
        let memo_text = fs::read_to_string(cache_dir.join(BINARY_HASH_CACHE_FILE)).unwrap();
        assert_eq!(memo_text.lines().count(), 3);

        // Replacing libLLVM.so.18 with identical bytes (new inode/ctime) keeps identity stable.
        let libllvm_copy = lib_dir.join("libLLVM.so.18.copy");
        let old_ino = fs::metadata(&libllvm).unwrap().ino();
        fs::write(&libllvm_copy, b"\x7fELFllvm-codegen-v1").unwrap();
        fs::rename(&libllvm_copy, &libllvm).unwrap();
        assert_ne!(fs::metadata(&libllvm).unwrap().ino(), old_ino);
        assert_eq!(compiler_identity_in(&clang, &cache_dir, settled_now).unwrap(), id1);

        // Changing a single byte in libLLVM.so.18 must invalidate compiler_identity
        // even though the driver binary itself is untouched.
        // Linux may stamp two writes a few milliseconds apart alike.
        std::thread::sleep(Duration::from_millis(25));
        fs::write(&libllvm_copy, b"\x7fELFllvm-codegen-v2").unwrap();
        fs::rename(&libllvm_copy, &libllvm).unwrap();
        let id2 = compiler_identity_in(&clang, &cache_dir, settled_now).unwrap();
        assert_ne!(id2, id1);

        // Removing a required compiler backend library fails closed rather than
        // risking a false cache hit.
        fs::remove_file(&libllvm).unwrap();
        assert!(compiler_identity_in(&clang, &cache_dir, settled_now).is_none());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compiler_identity_hashes_macho_toolchain_shared_libs() {
        use std::time::Duration;

        let dir = crate::store::test_dir("compiler-identity-macho-shlibs");
        let cache_dir = dir.join("cache");
        let bin_dir = dir.join("bin");
        let lib_dir = dir.join("lib");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let clang = bin_dir.join("clang");
        let libllvm = lib_dir.join("libLLVM.dylib");
        fs::write(
            &clang,
            build_synthetic_macho64(
                &["@rpath/libLLVM.dylib", "/usr/lib/libSystem.B.dylib"],
                &["@loader_path/../lib"],
            ),
        )
        .unwrap();
        fs::write(&libllvm, b"macho-llvm-backend-v1").unwrap();

        let settled_now = SystemTime::now() + Duration::from_secs(10);
        let id1 = compiler_identity_in(&clang, &cache_dir, settled_now).unwrap();

        // Re-inoding libLLVM.dylib with identical bytes preserves compiler identity.
        let copy = lib_dir.join("libLLVM.dylib.copy");
        let old_ino = fs::metadata(&libllvm).unwrap().ino();
        fs::write(&copy, b"macho-llvm-backend-v1").unwrap();
        fs::rename(&copy, &libllvm).unwrap();
        assert_ne!(fs::metadata(&libllvm).unwrap().ino(), old_ino);
        assert_eq!(compiler_identity_in(&clang, &cache_dir, settled_now).unwrap(), id1);

        // Updating libLLVM.dylib bytes invalidates compiler identity.
        // Linux may stamp two writes a few milliseconds apart alike.
        std::thread::sleep(Duration::from_millis(25));
        fs::write(&copy, b"macho-llvm-backend-v2").unwrap();
        fs::rename(&copy, &libllvm).unwrap();
        assert_ne!(compiler_identity_in(&clang, &cache_dir, settled_now).unwrap(), id1);

        fs::remove_dir_all(dir).unwrap();
    }
}
