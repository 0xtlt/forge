//! Let an object cache intercept compiler names resolved through Cargo's
//! PATH: ccache, or the built-in one (see `native_objects.rs`) without it.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use crate::native_objects;
use crate::hash::Hasher;

const DRIVERS: &[&str] = &["cc", "c++", "clang", "clang++", "gcc", "g++"];
const CHECK: &str = "forge-ccache-compiler-check";
const CHECK_COMMAND: &str = "forge-ccache-compiler-check %compiler%";
const WRAPPERS: &str = "__FORGE_NATIVE_WRAPPERS";
/// The directory, below the Forge home's `cache`, of the alias directories.
pub(super) const WRAPPER_DIR: &str = "native-wrappers";
/// What the environment says about the toolchain.
pub(super) const TOOL_ENV: [&[&str]; 2] = [crate::wrapper::APPLE_TOOL_ENV, &["TOOLCHAINS", "DRIVERKIT_DEPLOYMENT_TARGET"]];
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
    let enabled = !no_store && std::env::var_os("FORGE_NATIVE_CACHE").as_deref() != Some(OsStr::new("0"));
    cmd.env_remove(XCODE_DEVELOPER).env_remove(XCODE_SDK).env_remove(native_objects::STORE);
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
    let cache = find(&dirs, OsStr::new("ccache"));
    if enabled && (cache.is_none() || std::env::var_os("FORGE_NATIVE_CACHE").as_deref() == Some(OsStr::new("1"))) {
        if let Ok(executable) = std::env::current_exe()
            && let Ok(root) = std::path::absolute(native_objects::default_root())
            && let Some(wrappers) = make_wrappers(&dirs, &executable)
            && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
        {
            cmd.env(WRAPPERS, wrappers).env("PATH", path).env(native_objects::STORE, &root);
            return Some(root);
        }
    } else if enabled
        && let Some(cache) = cache
        && respects_path(&cache, &path)
        && let Some(wrappers) = make_wrappers(&dirs, &cache)
        && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
    {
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

fn hash_metadata(hash: &mut Hasher, md: &fs::Metadata) {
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
const MAX_BINARY_HASH_ENTRIES: usize = 256;
const BINARY_HASH_BUF_SIZE: usize = 64 * 1024;
const MAX_LINKED_LIBS: usize = 512;
const MAX_PHDR_BYTES: usize = 1 << 20;
const MAX_DYN_BYTES: usize = 4 << 20;
const MAX_LOAD_CMDS_BYTES: usize = 4 << 20;
const MAX_DYN_STR_BYTES: usize = 64 * 1024;

fn binary_content_hash(path: &Path, file: &mut fs::File) -> Option<String> {
    let cache_dir = crate::store::forge_home().join("cache");
    binary_content_hash_at(path, file, &cache_dir, SystemTime::now())
}

fn binary_content_hash_at(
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

#[derive(Debug)]
struct ElfDeps {
    is_64: bool,
    needed: Vec<String>,
    rpath: Vec<String>,
    runpath: Vec<String>,
}

#[derive(Debug)]
struct MachODep {
    name: String,
    weak: bool,
}

#[derive(Debug)]
struct MachODeps {
    needed: Vec<MachODep>,
    rpaths: Vec<String>,
}

#[derive(Debug)]
enum ParsedBinaryDeps {
    None,
    Elf(ElfDeps),
    MachO(MachODeps),
}

fn read_up_to(file: &mut fs::File, buf: &mut [u8]) -> Option<usize> {
    let mut got = 0;
    while got < buf.len() {
        match file.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some(got)
}

fn read_u16_end(buf: &[u8], off: usize, little: bool) -> Option<u16> {
    let bytes: [u8; 2] = buf.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(if little { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) })
}

fn read_u32_end(buf: &[u8], off: usize, little: bool) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(if little { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) })
}

fn read_u64_end(buf: &[u8], off: usize, little: bool) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(if little { u64::from_le_bytes(bytes) } else { u64::from_be_bytes(bytes) })
}

fn parse_binary_deps(file: &mut fs::File) -> Option<ParsedBinaryDeps> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut magic = [0u8; 4];
    if read_up_to(file, &mut magic)? < 4 {
        return Some(ParsedBinaryDeps::None);
    }
    if &magic == b"\x7fELF" {
        return parse_elf_deps(file).map(ParsedBinaryDeps::Elf);
    }
    let le = u32::from_le_bytes(magic);
    let be = u32::from_be_bytes(magic);
    if matches!(le, 0xfeed_face | 0xfeed_facf) || matches!(be, 0xfeed_face | 0xfeed_facf) {
        return parse_macho_slice_deps(file, 0).map(ParsedBinaryDeps::MachO);
    }
    if matches!(be, 0xcafe_babe | 0xcafe_babf) {
        return parse_fat_macho_deps(file, be == 0xcafe_babf).map(ParsedBinaryDeps::MachO);
    }
    Some(ParsedBinaryDeps::None)
}

fn read_elf_cstr(file: &mut fs::File, strtab_off: u64, strtab_len: u64, off: u64) -> Option<String> {
    if off >= strtab_len {
        return None;
    }
    let max_read = (strtab_len - off).min(MAX_DYN_STR_BYTES as u64) as usize;
    file.seek(SeekFrom::Start(strtab_off.checked_add(off)?)).ok()?;
    let mut buf = vec![0u8; max_read];
    let got = read_up_to(file, &mut buf)?;
    let nul = memchr::memchr(0, &buf[..got])?;
    std::str::from_utf8(&buf[..nul]).ok().map(str::to_owned)
}

fn parse_elf_deps(file: &mut fs::File) -> Option<ElfDeps> {
    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const DT_NULL: u64 = 0;
    const DT_NEEDED: u64 = 1;
    const DT_STRTAB: u64 = 5;
    const DT_STRSZ: u64 = 10;
    const DT_RPATH: u64 = 15;
    const DT_RUNPATH: u64 = 29;

    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hdr = [0u8; 64];
    let hdr_got = read_up_to(file, &mut hdr)?;
    if hdr_got < 52 || &hdr[..4] != b"\x7fELF" {
        return None;
    }
    let is_64 = match hdr[4] {
        1 => false,
        2 => {
            if hdr_got < 64 {
                return None;
            }
            true
        }
        _ => return None,
    };
    let little = match hdr[5] {
        1 => true,
        2 => false,
        _ => return None,
    };

    let (phoff, phentsize, phnum, min_phent) = if is_64 {
        (
            read_u64_end(&hdr, 0x20, little)?,
            usize::from(read_u16_end(&hdr, 0x36, little)?),
            usize::from(read_u16_end(&hdr, 0x38, little)?),
            56usize,
        )
    } else {
        (
            u64::from(read_u32_end(&hdr, 0x1c, little)?),
            usize::from(read_u16_end(&hdr, 0x2a, little)?),
            usize::from(read_u16_end(&hdr, 0x2c, little)?),
            32usize,
        )
    };
    if phnum == 0 {
        return Some(ElfDeps {
            is_64,
            needed: Vec::new(),
            rpath: Vec::new(),
            runpath: Vec::new(),
        });
    }
    if phnum == 0xffff || phentsize < min_phent {
        return None;
    }
    let ph_bytes = phnum.checked_mul(phentsize)?;
    if ph_bytes > MAX_PHDR_BYTES {
        return None;
    }
    file.seek(SeekFrom::Start(phoff)).ok()?;
    let mut phdrs = vec![0u8; ph_bytes];
    file.read_exact(&mut phdrs).ok()?;

    let mut loads = Vec::new();
    let mut dynamic = None;
    for i in 0..phnum {
        let base = i * phentsize;
        let p_type = read_u32_end(&phdrs, base, little)?;
        let (p_offset, p_vaddr, p_filesz) = if is_64 {
            (
                read_u64_end(&phdrs, base + 0x08, little)?,
                read_u64_end(&phdrs, base + 0x10, little)?,
                read_u64_end(&phdrs, base + 0x20, little)?,
            )
        } else {
            (
                u64::from(read_u32_end(&phdrs, base + 0x04, little)?),
                u64::from(read_u32_end(&phdrs, base + 0x08, little)?),
                u64::from(read_u32_end(&phdrs, base + 0x10, little)?),
            )
        };
        match p_type {
            PT_LOAD => loads.push((p_vaddr, p_offset, p_filesz)),
            PT_DYNAMIC => dynamic = Some((p_offset, p_filesz)),
            _ => {}
        }
    }

    let Some((dyn_off, dyn_sz)) = dynamic else {
        return Some(ElfDeps {
            is_64,
            needed: Vec::new(),
            rpath: Vec::new(),
            runpath: Vec::new(),
        });
    };
    let dyn_len = usize::try_from(dyn_sz).ok()?;
    if dyn_len > MAX_DYN_BYTES {
        return None;
    }
    file.seek(SeekFrom::Start(dyn_off)).ok()?;
    let mut dyn_buf = vec![0u8; dyn_len];
    file.read_exact(&mut dyn_buf).ok()?;

    let mut needed_offs = Vec::new();
    let mut rpath_offs = Vec::new();
    let mut runpath_offs = Vec::new();
    let mut strtab_vaddr = None;
    let mut strsz = None;
    let stride = if is_64 { 16 } else { 8 };
    let mut off = 0;
    while off + stride <= dyn_buf.len() {
        let (tag, val) = if is_64 {
            (
                read_u64_end(&dyn_buf, off, little)?,
                read_u64_end(&dyn_buf, off + 8, little)?,
            )
        } else {
            (
                u64::from(read_u32_end(&dyn_buf, off, little)?),
                u64::from(read_u32_end(&dyn_buf, off + 4, little)?),
            )
        };
        match tag {
            DT_NULL => break,
            DT_NEEDED => needed_offs.push(val),
            DT_STRTAB => strtab_vaddr = Some(val),
            DT_STRSZ => strsz = Some(val),
            DT_RPATH => rpath_offs.push(val),
            DT_RUNPATH => runpath_offs.push(val),
            _ => {}
        }
        off += stride;
    }
    if needed_offs.is_empty() && rpath_offs.is_empty() && runpath_offs.is_empty() {
        return Some(ElfDeps {
            is_64,
            needed: Vec::new(),
            rpath: Vec::new(),
            runpath: Vec::new(),
        });
    }

    let strtab_vaddr = strtab_vaddr?;
    let &(seg_vaddr, seg_off, seg_filesz) = loads
        .iter()
        .find(|&&(vaddr, _, filesz)| strtab_vaddr >= vaddr && strtab_vaddr - vaddr < filesz)?;
    let rel = strtab_vaddr - seg_vaddr;
    let strtab_off = seg_off.checked_add(rel)?;
    let avail = seg_filesz - rel;
    let strtab_len = match strsz {
        Some(sz) => sz.min(avail),
        None => avail,
    };

    let mut needed = Vec::with_capacity(needed_offs.len());
    for o in needed_offs {
        needed.push(read_elf_cstr(file, strtab_off, strtab_len, o)?);
    }
    let mut rpath = Vec::new();
    for o in rpath_offs {
        let raw = read_elf_cstr(file, strtab_off, strtab_len, o)?;
        rpath.extend(raw.split(':').filter(|s| !s.is_empty()).map(str::to_owned));
    }
    let mut runpath = Vec::new();
    for o in runpath_offs {
        let raw = read_elf_cstr(file, strtab_off, strtab_len, o)?;
        runpath.extend(raw.split(':').filter(|s| !s.is_empty()).map(str::to_owned));
    }
    Some(ElfDeps {
        is_64,
        needed,
        rpath,
        runpath,
    })
}

fn parse_fat_macho_deps(file: &mut fs::File, is_64: bool) -> Option<MachODeps> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hdr = [0u8; 8];
    file.read_exact(&mut hdr).ok()?;
    let nfat = usize::try_from(u32::from_be_bytes(hdr[4..8].try_into().ok()?)).ok()?;
    if nfat == 0 || nfat > 32 {
        return None;
    }
    let entry_size = if is_64 { 32 } else { 20 };
    let mut table = vec![0u8; nfat * entry_size];
    file.read_exact(&mut table).ok()?;

    let mut slices = Vec::with_capacity(nfat);
    for i in 0..nfat {
        let base = i * entry_size;
        let cputype = u32::from_be_bytes(table[base..base + 4].try_into().ok()?);
        let offset = if is_64 {
            u64::from_be_bytes(table[base + 8..base + 16].try_into().ok()?)
        } else {
            u64::from(u32::from_be_bytes(table[base + 8..base + 12].try_into().ok()?))
        };
        slices.push((cputype, offset));
    }

    let host_cpu: u32 = if cfg!(target_arch = "aarch64") {
        0x0100_000c
    } else if cfg!(target_arch = "x86_64") {
        0x0100_0007
    } else {
        0
    };
    if let Some(&(_, off)) = slices.iter().find(|&&(cpu, _)| cpu == host_cpu) {
        return parse_macho_slice_deps(file, off);
    }
    let mut needed = Vec::new();
    let mut rpaths = Vec::new();
    let mut seen_needed = HashSet::new();
    let mut seen_rpath = HashSet::new();
    for (_, off) in slices {
        let part = parse_macho_slice_deps(file, off)?;
        for dep in part.needed {
            if seen_needed.insert((dep.name.clone(), dep.weak)) {
                needed.push(dep);
            }
        }
        for rp in part.rpaths {
            if seen_rpath.insert(rp.clone()) {
                rpaths.push(rp);
            }
        }
    }
    Some(MachODeps { needed, rpaths })
}

fn parse_macho_slice_deps(file: &mut fs::File, slice_off: u64) -> Option<MachODeps> {
    const LC_LOAD_DYLIB: u32 = 0x0000_000c;
    const LC_LOAD_WEAK_DYLIB: u32 = 0x8000_0018;
    const LC_RPATH: u32 = 0x8000_001c;
    const LC_REEXPORT_DYLIB: u32 = 0x8000_001f;
    const LC_LAZY_LOAD_DYLIB: u32 = 0x0000_0020;
    const LC_LOAD_UPWARD_DYLIB: u32 = 0x8000_0023;

    file.seek(SeekFrom::Start(slice_off)).ok()?;
    let mut hdr = [0u8; 32];
    let got = read_up_to(file, &mut hdr)?;
    if got < 28 {
        return None;
    }
    let le = u32::from_le_bytes(hdr[..4].try_into().ok()?);
    let be = u32::from_be_bytes(hdr[..4].try_into().ok()?);
    let (is_64, little) = match (le, be) {
        (0xfeed_facf, _) => (true, true),
        (_, 0xfeed_facf) => (true, false),
        (0xfeed_face, _) => (false, true),
        (_, 0xfeed_face) => (false, false),
        _ => return None,
    };
    let hdr_len = if is_64 {
        if got < 32 {
            return None;
        }
        32u64
    } else {
        28u64
    };
    let ncmds = read_u32_end(&hdr, 16, little)?;
    let sizeofcmds = usize::try_from(read_u32_end(&hdr, 20, little)?).ok()?;
    if sizeofcmds > MAX_LOAD_CMDS_BYTES {
        return None;
    }
    file.seek(SeekFrom::Start(slice_off.checked_add(hdr_len)?)).ok()?;
    let mut cmds = vec![0u8; sizeofcmds];
    file.read_exact(&mut cmds).ok()?;

    let mut needed = Vec::new();
    let mut rpaths = Vec::new();
    let mut pos = 0usize;
    for _ in 0..ncmds {
        if pos.checked_add(8)? > cmds.len() {
            return None;
        }
        let cmd = read_u32_end(&cmds, pos, little)?;
        let cmdsize = usize::try_from(read_u32_end(&cmds, pos + 4, little)?).ok()?;
        if cmdsize < 8 || pos.checked_add(cmdsize)? > cmds.len() {
            return None;
        }
        let slice = &cmds[pos..pos + cmdsize];
        match cmd {
            LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB
            | LC_LOAD_UPWARD_DYLIB => {
                if cmdsize < 24 {
                    return None;
                }
                let name_off = usize::try_from(read_u32_end(slice, 8, little)?).ok()?;
                if name_off < 24 || name_off >= cmdsize {
                    return None;
                }
                let raw = &slice[name_off..];
                let end = memchr::memchr(0, raw).unwrap_or(raw.len());
                let name = std::str::from_utf8(&raw[..end]).ok()?.to_owned();
                needed.push(MachODep {
                    name,
                    weak: cmd == LC_LOAD_WEAK_DYLIB,
                });
            }
            LC_RPATH => {
                if cmdsize < 12 {
                    return None;
                }
                let path_off = usize::try_from(read_u32_end(slice, 8, little)?).ok()?;
                if path_off < 12 || path_off >= cmdsize {
                    return None;
                }
                let raw = &slice[path_off..];
                let end = memchr::memchr(0, raw).unwrap_or(raw.len());
                let path = std::str::from_utf8(&raw[..end]).ok()?.to_owned();
                if !path.is_empty() {
                    rpaths.push(path);
                }
            }
            _ => {}
        }
        pos += cmdsize;
    }
    Some(MachODeps { needed, rpaths })
}

fn is_compiler_backend_lib(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name);
    let lower = base.to_ascii_lowercase();
    const PREFIXES: &[&str] = &[
        "libllvm",
        "libclang",
        "liblld",
        "liblto",
        "libremarks",
        "libmlir",
        "libpolly",
        "libbfd",
        "libopcodes",
        "libctf",
        "libsframe",
        "libgccjit",
        "libcc1",
        "libisl",
    ];
    PREFIXES.iter().any(|p| lower.starts_with(p))
}

fn is_system_prefix(prefix: &Path) -> bool {
    matches!(
        prefix.to_str(),
        Some("/" | "/usr" | "/usr/local" | "/bin" | "/sbin" | "/lib" | "/lib64")
    )
}

fn is_system_lib_dir(dir: &Path) -> bool {
    let Some(s) = dir.to_str() else {
        return false;
    };
    if matches!(s, "/lib" | "/lib64" | "/usr/lib" | "/usr/lib64")
        || s.starts_with("/System/Library/")
    {
        return true;
    }
    if let Some(rest) = s.strip_prefix("/usr/lib/").or_else(|| s.strip_prefix("/lib/")) {
        return !rest.contains('/') && rest.contains("-linux-");
    }
    false
}

fn replace_elf_token(input: &str, token: &str, replacement: &str) -> String {
    let braced = format!("${{{token}}}");
    let plain = format!("${token}");
    let step1 = input.replace(&braced, replacement);
    let mut out = String::with_capacity(step1.len());
    let mut rest = step1.as_str();
    while let Some(idx) = rest.find(&plain) {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + plain.len()..];
        let boundary = after
            .as_bytes()
            .first()
            .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_');
        if boundary {
            out.push_str(replacement);
        } else {
            out.push_str(&plain);
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

fn expand_elf_dir(entry: &str, origin: &Path, is_64: bool) -> Vec<PathBuf> {
    let origin_str = origin.to_string_lossy();
    let expanded = replace_elf_token(entry, "ORIGIN", &origin_str);
    if expanded.contains("$LIB") || expanded.contains("${LIB}") {
        let libs: &[&str] = if is_64 { &["lib64", "lib"] } else { &["lib"] };
        libs.iter()
            .map(|lib| PathBuf::from(replace_elf_token(&expanded, "LIB", lib)))
            .collect()
    } else {
        vec![PathBuf::from(expanded)]
    }
}

fn elf_file_matches_class(path: &Path, expected_is_64: bool) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let Ok(md) = f.metadata() else {
        return false;
    };
    if !md.is_file() {
        return false;
    }
    let mut hdr = [0u8; 6];
    read_up_to(&mut f, &mut hdr) == Some(6)
        && &hdr[..4] == b"\x7fELF"
        && hdr[4] == if expected_is_64 { 2 } else { 1 }
}

fn env_search_dirs(var: &str) -> Vec<PathBuf> {
    std::env::var_os(var)
        .map(|val| {
            std::env::split_paths(&val)
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(any(target_os = "linux", test))]
fn glob_match(pattern: &str, text: &str) -> bool {
    let (p, t) = (pattern.as_bytes(), text.as_bytes());
    let (mut pi, mut ti) = (0, 0);
    let (mut star_p, mut star_t) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(any(target_os = "linux", test))]
fn parse_ld_so_conf_file(path: &Path, depth: u8, visited: &mut HashSet<PathBuf>, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let Ok(canon) = path.canonicalize() else {
        return;
    };
    if !visited.insert(canon.clone()) {
        return;
    }
    let Ok(text) = fs::read_to_string(&canon) else {
        return;
    };
    let parent = canon.parent().unwrap_or_else(|| Path::new("/etc"));
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with("hwcap ") || line.starts_with("hwcap\t") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("include").filter(|r| r.starts_with(char::is_whitespace)) {
            for pat in rest.split_whitespace() {
                let pat_path = if Path::new(pat).is_absolute() {
                    PathBuf::from(pat)
                } else {
                    parent.join(pat)
                };
                if let (Some(dir), Some(file_pat)) = (pat_path.parent(), pat_path.file_name().and_then(OsStr::to_str))
                    && file_pat.contains(['*', '?'])
                {
                    if let Ok(rd) = fs::read_dir(dir) {
                        let mut matches: Vec<PathBuf> = rd
                            .flatten()
                            .filter_map(|e| {
                                let name = e.file_name();
                                glob_match(file_pat, name.to_str()?).then(|| e.path())
                            })
                            .collect();
                        matches.sort();
                        for m in matches {
                            parse_ld_so_conf_file(&m, depth - 1, visited, out);
                        }
                    }
                } else {
                    parse_ld_so_conf_file(&pat_path, depth - 1, visited, out);
                }
            }
        } else if line.starts_with('/') {
            out.push(PathBuf::from(line));
        }
    }
}

fn elf_system_search_dirs(is_64: bool) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "linux")]
    {
        let mut visited = HashSet::new();
        parse_ld_so_conf_file(Path::new("/etc/ld.so.conf"), 4, &mut visited, &mut dirs);
    }
    let multiarch: &[&str] = if cfg!(target_arch = "x86_64") && is_64 {
        &["/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu"]
    } else if cfg!(target_arch = "aarch64") && is_64 {
        &["/usr/lib/aarch64-linux-gnu", "/lib/aarch64-linux-gnu"]
    } else if cfg!(target_arch = "riscv64") && is_64 {
        &["/usr/lib/riscv64-linux-gnu", "/lib/riscv64-linux-gnu"]
    } else if cfg!(target_arch = "powerpc64") && is_64 {
        &["/usr/lib/powerpc64le-linux-gnu", "/lib/powerpc64le-linux-gnu"]
    } else if cfg!(target_arch = "s390x") && is_64 {
        &["/usr/lib/s390x-linux-gnu", "/lib/s390x-linux-gnu"]
    } else if cfg!(target_arch = "arm") && !is_64 {
        &["/usr/lib/arm-linux-gnueabihf", "/lib/arm-linux-gnueabihf"]
    } else {
        &[]
    };
    for d in multiarch {
        dirs.push(PathBuf::from(d));
    }
    let defaults: &[&str] = if is_64 {
        &["/usr/lib64", "/usr/lib", "/lib64", "/lib", "/usr/local/lib64", "/usr/local/lib"]
    } else {
        &["/usr/lib", "/lib", "/usr/local/lib"]
    };
    for d in defaults {
        dirs.push(PathBuf::from(d));
    }
    dirs
}

fn try_elf_dirs(dirs: &[PathBuf], name: &str, is_64: bool) -> Option<PathBuf> {
    for dir in dirs {
        let cand = dir.join(name);
        if elf_file_matches_class(&cand, is_64) {
            return cand.canonicalize().ok();
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn resolve_elf_lib(
    name: &str,
    current_dir: &Path,
    is_64: bool,
    active_rpath: &[PathBuf],
    root_rpath: &[PathBuf],
    runpath: &[PathBuf],
    env_dirs: &[PathBuf],
    prefix_dirs: &[PathBuf],
    sys_dirs: &[PathBuf],
) -> Option<(PathBuf, bool)> {
    if name.contains('/') {
        for expanded in expand_elf_dir(name, current_dir, is_64) {
            let cand = if expanded.is_absolute() {
                expanded
            } else {
                current_dir.join(expanded)
            };
            if elf_file_matches_class(&cand, is_64) {
                return cand.canonicalize().ok().map(|p| (p, false));
            }
        }
        return None;
    }
    if runpath.is_empty()
        && let Some(found) = try_elf_dirs(active_rpath, name, is_64)
            .or_else(|| try_elf_dirs(root_rpath, name, is_64))
    {
        return Some((found, false));
    }
    if let Some(found) = try_elf_dirs(env_dirs, name, is_64) {
        return Some((found, true));
    }
    if let Some(found) = try_elf_dirs(runpath, name, is_64) {
        return Some((found, false));
    }
    if let Some(found) = try_elf_dirs(prefix_dirs, name, is_64) {
        return Some((found, false));
    }
    try_elf_dirs(sys_dirs, name, is_64).map(|p| (p, false))
}

fn expand_macho_path(raw: &str, loader_dir: &Path, exec_dir: &Path) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("@loader_path/") {
        loader_dir.join(rest)
    } else if raw == "@loader_path" {
        loader_dir.to_path_buf()
    } else if let Some(rest) = raw.strip_prefix("@executable_path/") {
        exec_dir.join(rest)
    } else if raw == "@executable_path" {
        exec_dir.to_path_buf()
    } else {
        PathBuf::from(raw)
    }
}

fn resolve_macho_lib(
    dep: &MachODep,
    current_dir: &Path,
    exec_dir: &Path,
    current_rpaths: &[PathBuf],
    root_rpaths: &[PathBuf],
    env_dirs: &[PathBuf],
    prefix_dirs: &[PathBuf],
) -> Option<Option<(PathBuf, bool)>> {
    let base = dep.name.rsplit('/').next().unwrap_or(&dep.name);
    for dir in env_dirs {
        let cand = dir.join(base);
        if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
            return cand.canonicalize().ok().map(|p| Some((p, true)));
        }
    }
    if let Some(suffix) = dep.name.strip_prefix("@rpath/") {
        for dir in current_rpaths.iter().chain(root_rpaths).chain(prefix_dirs) {
            let cand = dir.join(suffix);
            if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                return cand.canonicalize().ok().map(|p| Some((p, false)));
            }
        }
        return if dep.weak { Some(None) } else { None };
    }
    if dep.name.starts_with("@loader_path") || dep.name.starts_with("@executable_path") {
        let cand = expand_macho_path(&dep.name, current_dir, exec_dir);
        if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
            return cand.canonicalize().ok().map(|p| Some((p, false)));
        }
        return if dep.weak { Some(None) } else { None };
    }
    if dep.name.starts_with('/') {
        let path = Path::new(&dep.name);
        if (dep.name.starts_with("/usr/lib/") || dep.name.starts_with("/System/Library/"))
            && !is_compiler_backend_lib(&dep.name)
        {
            return Some(None);
        }
        if fs::metadata(path).is_ok_and(|m| m.is_file()) {
            return path.canonicalize().ok().map(|p| Some((p, false)));
        }
        return if dep.weak { Some(None) } else { None };
    }
    for dir in std::iter::once(current_dir).chain(prefix_dirs.iter().map(PathBuf::as_path)) {
        let cand = dir.join(&dep.name);
        if fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
            return cand.canonicalize().ok().map(|p| Some((p, false)));
        }
    }
    if is_compiler_backend_lib(&dep.name) && !dep.weak {
        None
    } else {
        Some(None)
    }
}

/// Content-hashes toolchain-local and compiler-backend shared libraries linked
/// by `root` (e.g. `libLLVM.so` / `libclang-cpp.so` for Clang built with
/// `LLVM_LINK_LLVM_DYLIB`, or `libbfd` / `libopcodes` for GNU `as`). Returns
/// `None` (failing closed) if binary headers are malformed or a required
/// compiler-backend or toolchain-local library cannot be resolved or hashed.
fn collect_linked_toolchain_libs(root: &Path, root_file: &mut fs::File) -> Option<Vec<(PathBuf, String)>> {
    let root_parsed = parse_binary_deps(root_file)?;
    let root_dir = root.parent()?;
    let prefix_dirs: Vec<PathBuf> = root_dir
        .parent()
        .filter(|prefix| !is_system_prefix(prefix))
        .map(|prefix| {
            let mut dirs = Vec::new();
            if matches!(root_parsed, ParsedBinaryDeps::Elf(ref e) if e.is_64) {
                dirs.push(prefix.join("lib64"));
            }
            dirs.push(prefix.join("lib"));
            dirs
        })
        .unwrap_or_default();

    let mut hashed: BTreeMap<PathBuf, String> = BTreeMap::new();
    match root_parsed {
        ParsedBinaryDeps::None => return Some(Vec::new()),
        ParsedBinaryDeps::Elf(root_elf) => {
            let is_64 = root_elf.is_64;
            let env_dirs = env_search_dirs("LD_LIBRARY_PATH");
            let sys_dirs = elf_system_search_dirs(is_64);
            let root_rpath: Vec<PathBuf> = if root_elf.runpath.is_empty() {
                root_elf
                    .rpath
                    .iter()
                    .flat_map(|e| expand_elf_dir(e, root_dir, is_64))
                    .collect()
            } else {
                Vec::new()
            };
            let mut queue: VecDeque<(PathBuf, ElfDeps)> = VecDeque::new();
            queue.push_back((root.to_path_buf(), root_elf));
            while let Some((cur_path, deps)) = queue.pop_front() {
                let cur_dir = cur_path.parent()?;
                let active_rpath: Vec<PathBuf> = deps
                    .rpath
                    .iter()
                    .flat_map(|e| expand_elf_dir(e, cur_dir, is_64))
                    .collect();
                let runpath: Vec<PathBuf> = deps
                    .runpath
                    .iter()
                    .flat_map(|e| expand_elf_dir(e, cur_dir, is_64))
                    .collect();
                for name in &deps.needed {
                    let resolved = resolve_elf_lib(
                        name,
                        cur_dir,
                        is_64,
                        &active_rpath,
                        &root_rpath,
                        &runpath,
                        &env_dirs,
                        &prefix_dirs,
                        &sys_dirs,
                    );
                    let Some((lib_path, via_env)) = resolved else {
                        if is_compiler_backend_lib(name) || name.contains('/') {
                            return None;
                        }
                        continue;
                    };
                    let include = via_env
                        || is_compiler_backend_lib(name)
                        || lib_path.parent().is_none_or(|p| !is_system_lib_dir(p));
                    if !include || lib_path == root || hashed.contains_key(&lib_path) {
                        continue;
                    }
                    if hashed.len() >= MAX_LINKED_LIBS {
                        return None;
                    }
                    let mut lib_file = fs::File::open(&lib_path).ok()?;
                    let before = crate::store::FileIdentity::from_file(&lib_file)?;
                    let sha = binary_content_hash(&lib_path, &mut lib_file)?;
                    let ParsedBinaryDeps::Elf(child_deps) = parse_binary_deps(&mut lib_file)? else {
                        return None;
                    };
                    if crate::store::FileIdentity::from_file(&lib_file)? != before {
                        return None;
                    }
                    hashed.insert(lib_path.clone(), sha);
                    queue.push_back((lib_path, child_deps));
                }
            }
        }
        ParsedBinaryDeps::MachO(root_macho) => {
            let env_dirs = env_search_dirs("DYLD_LIBRARY_PATH");
            let root_rpaths: Vec<PathBuf> = root_macho
                .rpaths
                .iter()
                .map(|r| expand_macho_path(r, root_dir, root_dir))
                .collect();
            let mut queue: VecDeque<(PathBuf, MachODeps)> = VecDeque::new();
            queue.push_back((root.to_path_buf(), root_macho));
            while let Some((cur_path, deps)) = queue.pop_front() {
                let cur_dir = cur_path.parent()?;
                let cur_rpaths: Vec<PathBuf> = deps
                    .rpaths
                    .iter()
                    .map(|r| expand_macho_path(r, cur_dir, root_dir))
                    .collect();
                for dep in &deps.needed {
                    let maybe_resolved = resolve_macho_lib(
                        dep,
                        cur_dir,
                        root_dir,
                        &cur_rpaths,
                        &root_rpaths,
                        &env_dirs,
                        &prefix_dirs,
                    )?;
                    let Some((lib_path, via_env)) = maybe_resolved else {
                        continue;
                    };
                    let include = via_env
                        || is_compiler_backend_lib(&dep.name)
                        || lib_path.parent().is_none_or(|p| !is_system_lib_dir(p));
                    if !include || lib_path == root || hashed.contains_key(&lib_path) {
                        continue;
                    }
                    if hashed.len() >= MAX_LINKED_LIBS {
                        return None;
                    }
                    let mut lib_file = fs::File::open(&lib_path).ok()?;
                    let before = crate::store::FileIdentity::from_file(&lib_file)?;
                    let sha = binary_content_hash(&lib_path, &mut lib_file)?;
                    let ParsedBinaryDeps::MachO(child_deps) = parse_binary_deps(&mut lib_file)? else {
                        return None;
                    };
                    if crate::store::FileIdentity::from_file(&lib_file)? != before {
                        return None;
                    }
                    hashed.insert(lib_path.clone(), sha);
                    queue.push_back((lib_path, child_deps));
                }
            }
        }
    }
    Some(hashed.into_iter().collect())
}

fn binary_identity(path: &Path, file: &mut fs::File) -> Option<(String, Vec<(PathBuf, String)>)> {
    let before = crate::store::FileIdentity::from_file(file)?;
    let content_sha = binary_content_hash(path, file)?;
    let linked = collect_linked_toolchain_libs(path, file)?;
    if crate::store::FileIdentity::from_file(file)? != before {
        return None;
    }
    Some((content_sha, linked))
}

/// Hashes a compiler helper binary (`cc1`, `cc1plus`, `as`) into `hash`.
/// Prefers a portable content + linked-library hash; falls back to stat
/// metadata when the helper is execute-only (`PermissionDenied`) so hardened
/// single-host toolchains keep the native cache working.
pub(super) fn hash_helper_binary(found: &Path, hash: &mut Hasher) -> Option<()> {
    let resolved = found.canonicalize().unwrap_or_else(|_| found.to_path_buf());
    match fs::File::open(&resolved) {
        Ok(mut file) => {
            let (content_sha, linked) = binary_identity(&resolved, &mut file)?;
            hash.field("present");
            hash.field(resolved.as_os_str().as_encoded_bytes());
            hash.field(&content_sha);
            hash.field((linked.len() as u64).to_le_bytes());
            for (lib_path, lib_sha) in &linked {
                hash.field(lib_path.as_os_str().as_encoded_bytes());
                hash.field(lib_sha);
            }
            Some(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
            let md = fs::metadata(&resolved).ok()?;
            hash.field("metadata");
            hash.field(resolved.as_os_str().as_encoded_bytes());
            hash_metadata(hash, &md);
            Some(())
        }
        Err(_) => None,
    }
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

fn make_wrappers(path: &[PathBuf], cache: &Path) -> Option<PathBuf> {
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
    if drivers.is_empty() {
        return None;
    }
    // Stable paths keep PATH lookups reproducible across runs. ccache can
    // recognize its own symlinks and skip them when explicitly invoked.
    let mut hash = Hasher::derive_key("forge store v2 native wrapper dir");
    hash.field(executable.as_os_str().as_encoded_bytes());
    hash.field(cache.as_os_str().as_encoded_bytes());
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
    {
        if !ensure_alias(&dir.join(name), target, fresh) {
            return None;
        }
    }
    Some(dir)
}

fn ensure_alias(link: &Path, target: &Path, fresh: bool) -> bool {
    let matches = || fs::read_link(link).is_ok_and(|p| p == target);
    // Warm directories normally need a single readlink. Another process
    // may be populating a new directory at the same time.
    (!fresh && matches()) || symlink(target, link).is_ok() || matches()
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

#[cfg(target_os = "macos")]
fn xcode_sdk_identity(root: &Path, hash: &mut Hasher) -> Option<()> {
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
    let (content_sha, linked_libs) = binary_identity(&resolved, &mut file)?;
    let mut hash = Hasher::derive_key("forge store v3 native compiler");
    #[cfg(target_os = "macos")]
    if compiler.parent() == Some(Path::new("/usr/bin"))
        || resolved.ancestors().any(|p| p.extension() == Some(OsStr::new("xctoolchain")))
    {
        // Query the implicit SDK without setting SDKROOT for the actual
        // compilation: setting it can change the resulting object bytes.
        let root = std::env::var_os("SDKROOT").map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| crate::front::xcrun(&["--show-sdk-path"]).map(PathBuf::from))?;
        xcode_sdk_identity(&root, &mut hash)?;
    }
    hash.field(resolved.as_os_str().as_encoded_bytes());
    hash.field(&content_sha);
    hash.field((linked_libs.len() as u64).to_le_bytes());
    for (lib_path, lib_sha) in &linked_libs {
        hash.field(lib_path.as_os_str().as_encoded_bytes());
        hash.field(lib_sha);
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
    let name = Path::new(argv0).file_name()?;
    if DRIVERS.iter().any(|driver| name == *driver) {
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

    fn make_elf64_binary(needed: &[&str], rpath: Option<&str>, runpath: Option<&str>, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; 64];
        out[0..6].copy_from_slice(b"\x7fELF\x02\x01");
        out[6] = 1;
        if needed.is_empty() && rpath.is_none() && runpath.is_none() {
            out.extend_from_slice(payload);
            return out;
        }
        // 2 program headers (PT_LOAD covering entire image + PT_DYNAMIC) at offset 64.
        let phoff: u64 = 64;
        let phentsize: u16 = 56;
        let phnum: u16 = 2;
        out[0x20..0x28].copy_from_slice(&phoff.to_le_bytes());
        out[0x36..0x38].copy_from_slice(&phentsize.to_le_bytes());
        out[0x38..0x3a].copy_from_slice(&phnum.to_le_bytes());

        let mut strtab = vec![0u8];
        let mut push_str = |s: &str| -> u64 {
            let off = strtab.len() as u64;
            strtab.extend_from_slice(s.as_bytes());
            strtab.push(0);
            off
        };
        let mut dyn_entries: Vec<(u64, u64)> = Vec::new();
        for &n in needed {
            dyn_entries.push((1, push_str(n))); // DT_NEEDED
        }
        if let Some(rp) = rpath {
            dyn_entries.push((15, push_str(rp))); // DT_RPATH
        }
        if let Some(rp) = runpath {
            dyn_entries.push((29, push_str(rp))); // DT_RUNPATH
        }
        let dyn_off = phoff + u64::from(phnum) * u64::from(phentsize);
        let dyn_sz = ((dyn_entries.len() + 3) * 16) as u64;
        let strtab_off = dyn_off + dyn_sz;
        let strtab_sz = strtab.len() as u64;
        dyn_entries.push((5, strtab_off)); // DT_STRTAB (vaddr == file offset)
        dyn_entries.push((10, strtab_sz)); // DT_STRSZ
        dyn_entries.push((0, 0)); // DT_NULL

        let total_sz = strtab_off + strtab_sz + payload.len() as u64;
        let write_phdr = |buf: &mut Vec<u8>, p_type: u32, offset: u64, vaddr: u64, filesz: u64| {
            let mut ph = [0u8; 56];
            ph[0..4].copy_from_slice(&p_type.to_le_bytes());
            ph[8..16].copy_from_slice(&offset.to_le_bytes());
            ph[16..24].copy_from_slice(&vaddr.to_le_bytes());
            ph[32..40].copy_from_slice(&filesz.to_le_bytes());
            buf.extend_from_slice(&ph);
        };
        write_phdr(&mut out, 1, 0, 0, total_sz); // PT_LOAD
        write_phdr(&mut out, 2, dyn_off, dyn_off, dyn_sz); // PT_DYNAMIC
        for (tag, val) in dyn_entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(&strtab);
        out.extend_from_slice(payload);
        out
    }

    fn make_macho64_binary(needed: &[(&str, bool)], rpaths: &[&str], payload: &[u8]) -> Vec<u8> {
        let mut cmds = Vec::new();
        let mut ncmds: u32 = 0;
        for &(name, weak) in needed {
            let mut body = Vec::new();
            let cmd: u32 = if weak { 0x8000_0018 } else { 0x0000_000c };
            let raw_len = 24 + name.len() + 1;
            let cmdsize = (raw_len + 7) & !7;
            body.extend_from_slice(&cmd.to_le_bytes());
            body.extend_from_slice(&(cmdsize as u32).to_le_bytes());
            body.extend_from_slice(&24u32.to_le_bytes()); // name offset
            body.extend_from_slice(&[0u8; 12]); // timestamp, current_version, compat_version
            body.extend_from_slice(name.as_bytes());
            body.resize(cmdsize, 0);
            cmds.extend_from_slice(&body);
            ncmds += 1;
        }
        for &rp in rpaths {
            let mut body = Vec::new();
            let cmd: u32 = 0x8000_001c; // LC_RPATH
            let raw_len = 12 + rp.len() + 1;
            let cmdsize = (raw_len + 7) & !7;
            body.extend_from_slice(&cmd.to_le_bytes());
            body.extend_from_slice(&(cmdsize as u32).to_le_bytes());
            body.extend_from_slice(&12u32.to_le_bytes()); // path offset
            body.extend_from_slice(rp.as_bytes());
            body.resize(cmdsize, 0);
            cmds.extend_from_slice(&body);
            ncmds += 1;
        }
        let mut out = vec![0u8; 32];
        out[0..4].copy_from_slice(&0xfeed_facfu32.to_le_bytes()); // MH_MAGIC_64
        out[16..20].copy_from_slice(&ncmds.to_le_bytes());
        out[20..24].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
        out.extend_from_slice(&cmds);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn compiler_identity_is_stable_across_inode_changes_and_invalidates_on_content_change() {
        let dir = crate::store::test_dir("compiler-identity-content");
        let bin = dir.join("fake-cc");
        let copy = dir.join("fake-cc.copy");
        let v1 = make_elf64_binary(&[], None, None, b"fake-compiler-v1");
        let v2 = make_elf64_binary(&[], None, None, b"fake-compiler-v2");
        fs::write(&bin, &v1).unwrap();
        let ino1 = fs::metadata(&bin).unwrap().ino();
        let id1 = compiler_identity(&bin).unwrap();

        // Replacing the file with identical bytes gives a fresh inode and
        // ctime (as happens across ephemeral container overlayfs mounts); the
        // portable compiler identity must remain identical.
        fs::write(&copy, &v1).unwrap();
        fs::rename(&copy, &bin).unwrap();
        let ino2 = fs::metadata(&bin).unwrap().ino();
        assert_ne!(ino2, ino1);
        assert_eq!(compiler_identity(&bin).unwrap(), id1);

        // Changing even a single byte (same length) must invalidate the identity.
        fs::write(&copy, &v2).unwrap();
        fs::rename(&copy, &bin).unwrap();
        assert_ne!(compiler_identity(&bin).unwrap(), id1);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compiler_identity_hashes_elf_toolchain_and_backend_shared_libraries() {
        let dir = crate::store::test_dir("compiler-identity-elf-dylibs");
        let bin_dir = dir.join("bin");
        let lib_dir = dir.join("lib");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let clang = bin_dir.join("clang");
        let libclang = lib_dir.join("libclang-cpp.so.18");
        let libllvm = lib_dir.join("libLLVM.so.18");
        let clang_bytes = make_elf64_binary(
            &["libclang-cpp.so.18", "libc.so.6"],
            None,
            Some("$ORIGIN/../lib"),
            b"clang-driver-v1",
        );
        let libclang_bytes = make_elf64_binary(&["libLLVM.so.18", "libc.so.6"], None, None, b"libclang-v1");
        let libllvm_v1 = make_elf64_binary(&["libc.so.6"], None, None, b"libLLVM-v1");
        let libllvm_v2 = make_elf64_binary(&["libc.so.6"], None, None, b"libLLVM-v2");

        fs::write(&clang, &clang_bytes).unwrap();
        fs::write(&libclang, &libclang_bytes).unwrap();
        fs::write(&libllvm, &libllvm_v1).unwrap();

        let id1 = compiler_identity(&clang).unwrap();

        // Re-inoding both the driver and libLLVM with identical bytes preserves identity.
        let tmp_clang = bin_dir.join("clang.tmp");
        fs::write(&tmp_clang, &clang_bytes).unwrap();
        fs::rename(&tmp_clang, &clang).unwrap();
        let tmp_llvm = lib_dir.join("libLLVM.tmp");
        fs::write(&tmp_llvm, &libllvm_v1).unwrap();
        fs::rename(&tmp_llvm, &libllvm).unwrap();
        assert_eq!(compiler_identity(&clang).unwrap(), id1);

        // Patching transitive libLLVM without touching the driver must invalidate identity.
        fs::write(&tmp_llvm, &libllvm_v2).unwrap();
        fs::rename(&tmp_llvm, &libllvm).unwrap();
        let id2 = compiler_identity(&clang).unwrap();
        assert_ne!(id2, id1);

        // Patching direct libclang-cpp must also invalidate identity.
        let libclang_v2 = make_elf64_binary(&["libLLVM.so.18", "libc.so.6"], None, None, b"libclang-v2");
        fs::write(&libclang, &libclang_v2).unwrap();
        let id3 = compiler_identity(&clang).unwrap();
        assert_ne!(id3, id2);

        // Missing compiler backend library must fail closed rather than risk a false hit.
        fs::remove_file(&libllvm).unwrap();
        assert!(compiler_identity(&clang).is_none());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compiler_identity_hashes_macho_rpath_shared_libraries() {
        let dir = crate::store::test_dir("compiler-identity-macho-dylibs");
        let bin_dir = dir.join("bin");
        let lib_dir = dir.join("lib");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let clang = bin_dir.join("clang");
        let libllvm = lib_dir.join("libLLVM.23.dylib");
        let clang_bytes = make_macho64_binary(
            &[
                ("@rpath/libLLVM.23.dylib", false),
                ("@rpath/liboptional.dylib", true),
                ("/usr/lib/libSystem.B.dylib", false),
            ],
            &["@loader_path/../lib"],
            b"macho-clang-v1",
        );
        let llvm_v1 = make_macho64_binary(&[("/usr/lib/libSystem.B.dylib", false)], &[], b"macho-llvm-v1");
        let llvm_v2 = make_macho64_binary(&[("/usr/lib/libSystem.B.dylib", false)], &[], b"macho-llvm-v2");

        fs::write(&clang, &clang_bytes).unwrap();
        fs::write(&libllvm, &llvm_v1).unwrap();

        let id1 = compiler_identity(&clang).unwrap();

        // Identical bytes with a fresh inode preserve identity.
        let tmp = lib_dir.join("libLLVM.tmp");
        fs::write(&tmp, &llvm_v1).unwrap();
        fs::rename(&tmp, &libllvm).unwrap();
        assert_eq!(compiler_identity(&clang).unwrap(), id1);

        // Patching libLLVM invalidates identity even when the driver is unchanged.
        fs::write(&tmp, &llvm_v2).unwrap();
        fs::rename(&tmp, &libllvm).unwrap();
        assert_ne!(compiler_identity(&clang).unwrap(), id1);

        // Removing a required @rpath library fails closed.
        fs::remove_file(&libllvm).unwrap();
        assert!(compiler_identity(&clang).is_none());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compiler_identity_rejects_malformed_elf_and_macho_binaries() {
        let dir = crate::store::test_dir("compiler-identity-malformed");
        let bad_elf = dir.join("bad-elf");
        fs::write(&bad_elf, b"\x7fELFtruncated").unwrap();
        assert!(compiler_identity(&bad_elf).is_none());

        let bad_macho = dir.join("bad-macho");
        fs::write(&bad_macho, b"\xcf\xfa\xed\xfetruncated").unwrap();
        assert!(compiler_identity(&bad_macho).is_none());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn hash_helper_binary_tolerates_execute_only_files() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::store::test_dir("helper-execute-only");
        let helper = dir.join("as");
        let copy = dir.join("as.copy");
        let v1 = make_elf64_binary(&[], None, None, b"as-v1");
        fs::write(&helper, &v1).unwrap();
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).unwrap();

        let digest = |path: &Path| -> Option<String> {
            let mut h = Hasher::derive_key("forge store test helper");
            hash_helper_binary(path, &mut h)?;
            Some(h.hex())
        };

        let id1 = digest(&helper).unwrap();
        // Readable helper uses portable content hash (stable across re-inode).
        fs::write(&copy, &v1).unwrap();
        fs::set_permissions(&copy, fs::Permissions::from_mode(0o755)).unwrap();
        fs::rename(&copy, &helper).unwrap();
        assert_eq!(digest(&helper).unwrap(), id1);

        // Execute-only (0o111) helper must not disable caching; it falls back to
        // metadata hashing when non-root cannot open the binary for reading.
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o111)).unwrap();
        let exec_only_id = digest(&helper);
        assert!(exec_only_id.is_some(), "execute-only helper must not disable caching");
        // SAFETY: geteuid has no preconditions or side effects.
        if unsafe { libc::geteuid() } != 0 {
            let exec_only_id = exec_only_id.unwrap();
            assert_ne!(exec_only_id, id1, "metadata fallback uses distinct domain tag");
            fs::write(&copy, make_elf64_binary(&[], None, None, b"as-v2")).unwrap();
            fs::set_permissions(&copy, fs::Permissions::from_mode(0o111)).unwrap();
            fs::rename(&copy, &helper).unwrap();
            assert_ne!(digest(&helper).unwrap(), exec_only_id);
        }

        let _ = fs::set_permissions(&helper, fs::Permissions::from_mode(0o644));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn parse_ld_so_conf_handles_includes_comments_and_cycles() {
        let dir = crate::store::test_dir("ld-so-conf");
        let conf_d = dir.join("ld.so.conf.d");
        fs::create_dir_all(&conf_d).unwrap();
        let root_conf = dir.join("ld.so.conf");
        fs::write(
            &root_conf,
            "# comment\nhwcap 0 nosegneg\ninclude ld.so.conf.d/*.conf\n/opt/custom/lib\n",
        )
        .unwrap();
        fs::write(
            conf_d.join("10-llvm.conf"),
            format!("/usr/lib/llvm-18/lib # inline comment\ninclude {}\n", root_conf.display()),
        )
        .unwrap();
        fs::write(conf_d.join("20-ignored.txt"), "/should/not/load\n").unwrap();

        let mut visited = HashSet::new();
        let mut out = Vec::new();
        parse_ld_so_conf_file(&root_conf, 4, &mut visited, &mut out);
        assert_eq!(
            out,
            vec![PathBuf::from("/usr/lib/llvm-18/lib"), PathBuf::from("/opt/custom/lib")]
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn binary_content_hash_memoizes_settled_files_and_bounds_cache() {
        use std::time::Duration;
        let dir = crate::store::test_dir("binary-hash-memo");
        let cache_dir = dir.join("cache");
        let bin = dir.join("tool");
        let payload = b"\x7fELFbinary-payload-1";
        fs::write(&bin, payload).unwrap();

        let cache_file = cache_dir.join(BINARY_HASH_CACHE_FILE);
        let unsettled = SystemTime::UNIX_EPOCH;
        let settled = SystemTime::now() + Duration::from_secs(3);

        // Unsettled files still return the exact BLAKE3 content hash without
        // writing a potentially racy memo entry.
        let expected = blake3::hash(payload).to_hex().to_string();
        let got = binary_content_hash_at(&bin, &mut fs::File::open(&bin).unwrap(), &cache_dir, unsettled).unwrap();
        assert_eq!(got, expected);
        assert!(!cache_file.exists(), "unsettled file must not write a memo entry");

        // Once settled (past the 2 s whole-second settle margin), the memo entry
        // is written and reused, and a replacement binary computes the new digest.
        let got_settled = binary_content_hash_at(&bin, &mut fs::File::open(&bin).unwrap(), &cache_dir, settled).unwrap();
        assert_eq!(got_settled, expected);
        assert_eq!(fs::read_to_string(&cache_file).unwrap().lines().count(), 1);

        let payload2 = b"\x7fELFbinary-payload-2";
        fs::write(&bin, payload2).unwrap();
        let got2 = binary_content_hash_at(&bin, &mut fs::File::open(&bin).unwrap(), &cache_dir, settled).unwrap();
        assert_eq!(got2, blake3::hash(payload2).to_hex().to_string());

        // Distinct settled files share one bounded memo file.
        let mut files = Vec::new();
        for i in 0..(MAX_BINARY_HASH_ENTRIES + 8) {
            let p = dir.join(format!("bin-{i}"));
            fs::write(&p, format!("\x7fELFtool-{i}")).unwrap();
            files.push(p);
        }
        let settled_batch = SystemTime::now() + Duration::from_secs(3);
        for p in &files {
            assert!(binary_content_hash_at(p, &mut fs::File::open(p).unwrap(), &cache_dir, settled_batch).is_some());
        }
        let recorded = fs::read_to_string(&cache_file).unwrap();
        assert_eq!(recorded.lines().count(), MAX_BINARY_HASH_ENTRIES);
        fs::remove_dir_all(dir).unwrap();
    }
}
