//! Cross-platform static capability scanner for compiled Rust proc-macro dylibs (Mach-O, ELF, PE/COFF).
//! Flags network/socket imports and filesystem mutation while allowing pure reads and child-process spawns.

use std::collections::HashSet;

use crate::binfmt::{self, Reader, StrTab, cstr_at};

const PROC_MACRO_DECLS_MARKER: &[u8] = b"__rustc_proc_macro_decls_";
/// Caps total symbol entries scanned per binary to prevent quadratic walks on crafted/aliased tables.
const MAX_SCANNED_SYMBOLS: usize = 524_288;
const MAX_REPORTED_SYMBOLS: usize = 4;

pub(crate) fn is_proc_macro_dylib_bytes(data: &[u8]) -> bool {
    memchr::memmem::find(data, PROC_MACRO_DECLS_MARKER).is_some()
}

pub(crate) fn dylib_is_impure(data: &[u8]) -> bool {
    scan(data, &mut |_| true)
}

/// First few distinct impure symbols in `data` (empty if pure or not a proc-macro).
pub(crate) fn impure_symbols(data: &[u8]) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    scan(data, &mut |sym| {
        if !found.iter().any(|f| f == sym) {
            found.push(sym.to_owned());
        }
        found.len() >= MAX_REPORTED_SYMBOLS
    });
    found
}

fn scan(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    if !is_proc_macro_dylib_bytes(data) {
        return false;
    }
    let mut any = false;
    let mut hit = |sym: &str| {
        any = true;
        hit(sym)
    };
    if data.starts_with(b"\x7fELF") {
        scan_elf(data, &mut hit);
    } else if data.starts_with(b"MZ") {
        scan_pe(data, &mut hit);
    } else if data.len() >= 4 {
        let le = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let be = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        if matches!(le, 0xfeed_facf | 0xfeed_face) {
            scan_macho(data, &mut hit);
        } else if matches!(be, 0xcafe_babe | 0xcafe_babf) {
            scan_fat_macho(data, &mut hit);
        }
    }
    any
}

/// Matches defined Rust `std::fs` mutating symbols (v0 and legacy mangling) and returns a readable label.
fn rust_symbol_label(sym: &str) -> Option<&'static str> {
    const LABELS: &[(&str, &str)] = &[
        ("3std2fs14create_dir_all", "std::fs::create_dir_all"),
        ("3std2fs14remove_dir_all", "std::fs::remove_dir_all"),
        ("3std2fs10create_dir", "std::fs::create_dir"),
        ("3std2fs10remove_dir", "std::fs::remove_dir"),
        ("3std2fs11remove_file", "std::fs::remove_file"),
        ("3std2fs6rename", "std::fs::rename"),
        ("3std2fs4copy", "std::fs::copy"),
        ("3std2fs5write", "std::fs::write"),
    ];
    if let Some((_, label)) = LABELS.iter().find(|(tok, _)| sym.contains(tok)) {
        return Some(label);
    }
    let file_write = (sym.contains("3std2fs") && sym.contains("4File") && (sym.contains("2io5write5Write") || sym.contains("2io5Write")))
        || (sym.contains("std..fs..File") && sym.contains("io..Write"));
    file_write.then_some("<std::fs::File as std::io::Write>")
}

fn normalize_posix_symbol(raw: &str) -> &str {
    let s = raw.strip_prefix('_').unwrap_or(raw);
    let s = s.split_once('@').map_or(s, |(base, _)| base);
    s.split_once('$').map_or(s, |(base, _)| base)
}

/// Excludes `socketpair`/`sendmsg`/`recvmsg` (used by Linux `std::process::Command`).
fn impure_posix_import(raw: &str) -> Option<&str> {
    let sym = normalize_posix_symbol(raw);
    matches!(
        sym,
        "socket" | "connect" | "bind" | "listen" | "accept" | "accept4" | "sendto" | "recvfrom"
            | "getaddrinfo" | "gethostbyname" | "gethostbyname2" | "gethostbyname_r" | "gethostbyaddr"
            | "mkdir" | "mkdirat" | "rename" | "renameat" | "renameat2" | "unlink" | "unlinkat"
            | "rmdir" | "symlink" | "symlinkat" | "link" | "linkat" | "truncate" | "ftruncate"
            | "creat" | "creat64" | "mkstemp" | "mkdtemp"
    )
    .then_some(sym)
}

fn is_impure_windows_dll(dll: &str) -> bool {
    const DLLS: &[&str] = &["ws2_32.dll", "wsock32.dll", "winhttp.dll", "wininet.dll", "dnsapi.dll", "mswsock.dll"];
    let trimmed = dll.trim();
    DLLS.iter().any(|d| trimmed.eq_ignore_ascii_case(d))
}

fn impure_windows_import(raw: &str) -> Option<&str> {
    let sym = raw.strip_prefix('_').unwrap_or(raw);
    matches!(
        sym,
        "WSASocketW" | "WSASocketA" | "WSAConnect" | "WSAStartup" | "GetAddrInfoW" | "GetAddrInfoExW"
            | "WinHttpOpen" | "InternetOpenW" | "InternetOpenA"
            | "socket" | "connect" | "bind" | "listen" | "accept" | "sendto" | "recvfrom" | "getaddrinfo"
            | "CreateDirectoryW" | "CreateDirectoryA" | "CreateDirectoryExW"
            | "RemoveDirectoryW" | "RemoveDirectoryA" | "DeleteFileW" | "DeleteFileA"
            | "MoveFileW" | "MoveFileA" | "MoveFileExW" | "MoveFileExA" | "ReplaceFileW"
            | "CreateSymbolicLinkW" | "CreateHardLinkW"
    )
    .then_some(sym)
}

// ------------------------------------------------------------------- Mach-O

fn scan_fat_macho(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    let Ok(arches) = binfmt::parse_fat_macho(data) else { return false };
    let mut visited = HashSet::new();
    for arch in arches {
        let (Ok(off), Ok(size)) = (usize::try_from(arch.offset), usize::try_from(arch.size)) else { continue };
        if visited.insert((off, size))
            && let Some(end) = off.checked_add(size)
            && let Some(slice) = data.get(off..end)
            && scan_macho(slice, hit)
        {
            return true;
        }
    }
    false
}

fn scan_macho(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    const LC_SYMTAB: u32 = 0x2;
    const N_STAB: u8 = 0xe0;
    const N_TYPE: u8 = 0x0e;
    const N_UNDF: u8 = 0x00;
    const N_SECT: u8 = 0x0e;
    const N_EXT: u8 = 0x01;

    let Ok(hdr) = binfmt::parse_macho_header(data) else { return false };
    if hdr.be {
        return false;
    }
    let r = Reader { d: data, be: false };
    let Ok(cmds) = r.sub(hdr.header_size, hdr.sizeofcmds) else { return false };
    let entry_size = if hdr.is64 { 16u64 } else { 12u64 };
    let mut visited = HashSet::new();
    let mut remaining = MAX_SCANNED_SYMBOLS;
    let mut matched = false;
    let _ = binfmt::for_each_macho_cmd(cmds, hdr.ncmds.min(4_096), |cmd, c| {
        if cmd == LC_SYMTAB
            && c.d.len() >= 24
            && let Ok(st) = binfmt::parse_macho_symtab(c)
            && visited.insert((st.symoff, st.nsyms, st.stroff, st.strsize))
            && let Ok(strtab) = r.bytes(st.stroff, st.strsize).map(StrTab)
            && let Ok(symtab) = binfmt::mul(st.nsyms, entry_size).and_then(|n| r.sub(st.symoff, n))
        {
            for i in 0..st.nsyms {
                if remaining == 0 {
                    return Ok(false);
                }
                remaining -= 1;
                let off = i * entry_size;
                let Ok(n_strx) = symtab.u32(off) else { continue };
                if n_strx == 0 {
                    continue;
                }
                let Ok(n_type) = symtab.u8(off + 4) else { continue };
                if (n_type & N_STAB) != 0 {
                    continue;
                }
                let Some(name) = strtab.get_str(n_strx as u64) else { continue };
                let kind = n_type & N_TYPE;
                let found = if kind == N_UNDF && (n_type & N_EXT) != 0 {
                    impure_posix_import(name)
                } else if kind == N_SECT {
                    rust_symbol_label(name)
                } else {
                    None
                };
                if let Some(sym) = found && hit(sym) {
                    matched = true;
                    return Ok(false);
                }
            }
        }
        Ok(true)
    });
    matched
}

// ------------------------------------------------------------------- ELF

fn scan_elf(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    const SHT_SYMTAB: u32 = 2;
    const SHT_DYNSYM: u32 = 11;

    let Ok(mut hdr) = binfmt::parse_elf_header(data) else { return false };
    let r = Reader { d: data, be: hdr.be };
    if binfmt::resolve_elf_sections(r, &mut hdr).is_err()
        || binfmt::mul(hdr.shnum, hdr.shentsize).and_then(|n| r.bytes(hdr.shoff, n)).is_err()
    {
        return false;
    }

    let scan_shnum = hdr.shnum.min(16_384);
    let min_sym = if hdr.is64 { 24 } else { 16 };
    let mut visited = HashSet::new();
    let mut remaining = MAX_SCANNED_SYMBOLS;

    for target_type in [SHT_DYNSYM, SHT_SYMTAB] {
        for idx in 0..scan_shnum {
            let Ok(sh) = binfmt::elf_section_header(r, &hdr, idx) else { continue };
            if sh.ty != target_type || sh.entsize < min_sym || !visited.insert((sh.ty, sh.offset, sh.size, sh.link)) {
                continue;
            }
            let Ok(symtab) = r.sub(sh.offset, sh.size) else { continue };
            if u64::from(sh.link) >= hdr.shnum {
                continue;
            }
            let Ok(str_sh) = binfmt::elf_section_header(r, &hdr, sh.link as u64) else { continue };
            let Ok(strtab) = r.bytes(str_sh.offset, str_sh.size).map(StrTab) else { continue };
            for i in 0..sh.size / sh.entsize {
                if remaining == 0 {
                    return false;
                }
                remaining -= 1;
                let off = i * sh.entsize;
                let Ok(st_name) = symtab.u32(off) else { continue };
                if st_name == 0 {
                    continue;
                }
                let st_shndx = symtab.u16(off + if hdr.is64 { 6 } else { 14 }).unwrap_or(0);
                let Some(name) = strtab.get_str(st_name as u64) else { continue };
                let found = if st_shndx == 0 {
                    impure_posix_import(name)
                } else if sh.ty == SHT_SYMTAB {
                    rust_symbol_label(name)
                } else {
                    None
                };
                if let Some(sym) = found && hit(sym) {
                    return true;
                }
            }
        }
    }
    false
}

// ------------------------------------------------------------------- PE

fn scan_pe(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    const MAX_PE_IMPORT_DESCRIPTORS: usize = 512;
    const MAX_PE_IMPORT_THUNKS: usize = 65_536;

    let Ok(hdr) = binfmt::parse_pe_header(data) else { return false };
    let r = Reader { d: data, be: false };
    let num_sections = hdr.num_sections.min(4_096);
    let mut sections: Vec<(u32, u32, u32)> = Vec::with_capacity(num_sections.min(128) as usize);
    for i in 0..num_sections {
        let Ok(sh) = r.sub(hdr.sec_off + i * 40, 40) else { break };
        let (Ok(vsize), Ok(vaddr), Ok(raw_size), Ok(raw_ptr)) = (sh.u32(8), sh.u32(12), sh.u32(16), sh.u32(20)) else { break };
        sections.push((vaddr, vsize.max(raw_size), raw_ptr));
    }

    let rva_to_off = |rva: u32| -> Option<usize> {
        (rva != 0).then(|| {
            sections.iter().find_map(|&(vaddr, span, raw_ptr)| {
                let rel = rva.checked_sub(vaddr)?;
                (rel < span).then(|| rel.checked_add(raw_ptr).map(|o| o as usize).filter(|&o| o < data.len())).flatten()
            })
        }).flatten()
    };

    let mut remaining_thunks = MAX_PE_IMPORT_THUNKS;
    let mut scan_thunks = |thunk_rva: u32, hit: &mut dyn FnMut(&str) -> bool| -> bool {
        let Some(mut thunk_off) = rva_to_off(thunk_rva) else { return false };
        let step = if hdr.is64 { 8usize } else { 4usize };
        while remaining_thunks > 0 && thunk_off.checked_add(step).is_some_and(|e| e <= data.len()) {
            remaining_thunks -= 1;
            let (entry, is_ordinal) = if hdr.is64 {
                let v = r.u64(thunk_off as u64).unwrap_or(0);
                (v, (v & (1u64 << 63)) != 0)
            } else {
                let v = r.u32(thunk_off as u64).unwrap_or(0) as u64;
                (v, (v & (1u64 << 31)) != 0)
            };
            if entry == 0 {
                break;
            }
            if !is_ordinal
                && let Some(hn_off) = rva_to_off((entry & 0x7fff_ffff) as u32)
                && let Some(sym_off) = hn_off.checked_add(2)
                && let Some(sym) = cstr_at(data, sym_off).and_then(impure_windows_import)
                && hit(sym)
            {
                return true;
            }
            thunk_off += step;
        }
        false
    };

    // Import Table (dir #1) and Delay-Load Import Table (dir #13).
    if hdr.opt_size >= 2 {
        let dd_rel = match r.u16(hdr.opt_off).ok() {
            Some(0x10b) => 96u64,
            Some(0x20b) => 112u64,
            _ => 0,
        };
        if dd_rel > 0 && hdr.opt_size >= dd_rel + 16 {
            let num_rvas = r.u32(hdr.opt_off + dd_rel - 4).unwrap_or(0) as usize;
            for (dir_idx, desc_size, delay) in [(1usize, 20usize, false), (13usize, 32usize, true)] {
                if num_rvas <= dir_idx || hdr.opt_size < dd_rel + ((dir_idx + 1) * 8) as u64 {
                    continue;
                }
                let dir_rva = r.u32(hdr.opt_off + dd_rel + (dir_idx * 8) as u64).unwrap_or(0);
                let Some(mut desc_off) = rva_to_off(dir_rva) else { continue };
                for _ in 0..MAX_PE_IMPORT_DESCRIPTORS {
                    let Ok(d) = r.sub(desc_off as u64, desc_size as u64) else { break };
                    let (dll_rva, thunk_rva) = if delay {
                        let (attrs, dll, int) = (d.u32(0).unwrap_or(0), d.u32(4).unwrap_or(0), d.u32(16).unwrap_or(0));
                        if dll == 0 && int == 0 {
                            break;
                        }
                        if (attrs & 1) == 0 {
                            desc_off += desc_size;
                            continue;
                        }
                        (dll, int)
                    } else {
                        let (orig, name, first) = (d.u32(0).unwrap_or(0), d.u32(12).unwrap_or(0), d.u32(16).unwrap_or(0));
                        if orig == 0 && name == 0 && first == 0 {
                            break;
                        }
                        (name, if orig != 0 { orig } else { first })
                    };
                    if let Some(name_off) = rva_to_off(dll_rva)
                        && let Some(dll) = cstr_at(data, name_off)
                        && is_impure_windows_dll(dll)
                        && hit(dll)
                    {
                        return true;
                    }
                    if scan_thunks(thunk_rva, hit) {
                        return true;
                    }
                    desc_off += desc_size;
                }
            }
        }
    }

    // Optional COFF symbol table (MinGW/GNU builds): defined Rust `std::fs` write symbols.
    if hdr.symtab_off > 0
        && hdr.num_syms > 0
        && let Ok(strtab_off) = binfmt::mul(hdr.num_syms, 18).and_then(|n| binfmt::add(hdr.symtab_off, n))
        && let Ok(strtab_size) = r.u32(strtab_off)
        && let Ok(strtab) = r.bytes(strtab_off, strtab_size as u64).map(StrTab)
    {
        let (mut i, mut remaining) = (0u64, MAX_SCANNED_SYMBOLS);
        while i < hdr.num_syms && remaining > 0 {
            remaining -= 1;
            let Ok(e) = r.sub(hdr.symtab_off + i * 18, 18) else { break };
            let aux = e.u8(17).unwrap_or(0) as u64;
            if e.u32(0).unwrap_or(1) == 0
                && let Ok(str_off) = e.u32(4)
                && let Some(label) = strtab.get_str(str_off as u64).and_then(rust_symbol_label)
                && hit(label)
            {
                return true;
            }
            i = i.saturating_add(1 + aux);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u16(b: &mut [u8], off: usize, v: u16) { b[off..off + 2].copy_from_slice(&v.to_le_bytes()); }
    fn put_u32(b: &mut [u8], off: usize, v: u32) { b[off..off + 4].copy_from_slice(&v.to_le_bytes()); }
    fn put_u64(b: &mut [u8], off: usize, v: u64) { b[off..off + 8].copy_from_slice(&v.to_le_bytes()); }

    fn push_cstr(tab: &mut Vec<u8>, s: &str) -> u32 {
        let off = tab.len() as u32;
        tab.extend_from_slice(s.as_bytes());
        tab.push(0);
        off
    }

    fn synthetic_macho(symbols: &[(&str, bool)], is_proc_macro: bool, repeat_cmds: u32) -> Vec<u8> {
        let (mut strtab, mut nlists) = (vec![0u8], Vec::new());
        for &(name, undef) in symbols {
            let strx = push_cstr(&mut strtab, name);
            nlists.extend_from_slice(&strx.to_le_bytes());
            nlists.extend_from_slice(&[if undef { 0x01 } else { 0x0e }, if undef { 0 } else { 1 }, 0, 0]);
            nlists.extend_from_slice(&[0u8; 8]);
        }
        if is_proc_macro {
            strtab.extend_from_slice(b"___rustc_proc_macro_decls_deadbeef__\0");
        }
        let sizeofcmds = repeat_cmds * 24;
        let symoff = 32 + sizeofcmds;
        let stroff = symoff + nlists.len() as u32;
        let mut out = Vec::new();
        for w in [0xfeed_facfu32, 0x0100_000c, 0, 6, repeat_cmds, sizeofcmds, 0, 0] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for _ in 0..repeat_cmds {
            for w in [2u32, 24, symoff, symbols.len() as u32, stroff, strtab.len() as u32] {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out.extend_from_slice(&nlists);
        out.extend_from_slice(&strtab);
        out
    }

    fn synthetic_elf(dynsyms: &[&str], defined: &[&str], is_proc_macro: bool, repeat_dynsym_sh: usize) -> Vec<u8> {
        let (mut strtab, mut dyn_bytes, mut sym_bytes) = (vec![0u8], vec![0u8; 24], vec![0u8; 24]);
        let mut push_sym = |buf: &mut Vec<u8>, name: &str, info: u8, shndx: u16, size: u64| {
            let st_name = push_cstr(&mut strtab, name);
            buf.extend_from_slice(&st_name.to_le_bytes());
            buf.extend_from_slice(&[info, 0]);
            buf.extend_from_slice(&shndx.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
        };
        for &name in dynsyms { push_sym(&mut dyn_bytes, name, 0x12, 0, 0); }
        for &name in defined { push_sym(&mut sym_bytes, name, 0x02, 1, 16); }
        if is_proc_macro {
            strtab.extend_from_slice(b"__rustc_proc_macro_decls_deadbeef__\0");
        }
        let (str_off, dyn_off) = (64usize, 64 + strtab.len());
        let sym_off = dyn_off + dyn_bytes.len();
        let sh_off = sym_off + sym_bytes.len();
        let shnum = (3 + repeat_dynsym_sh) as u16;
        let mut out = vec![0u8; 64];
        out[0..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put_u64(&mut out, 0x28, sh_off as u64);
        put_u16(&mut out, 0x3a, 64);
        put_u16(&mut out, 0x3c, shnum);
        out.extend_from_slice(&strtab);
        out.extend_from_slice(&dyn_bytes);
        out.extend_from_slice(&sym_bytes);
        let push_sh = |buf: &mut Vec<u8>, ty: u32, off: usize, size: usize, link: u32, ent: u64| {
            let mut sh = [0u8; 64];
            put_u32(&mut sh, 4, ty);
            put_u64(&mut sh, 0x18, off as u64);
            put_u64(&mut sh, 0x20, size as u64);
            put_u32(&mut sh, 0x28, link);
            put_u64(&mut sh, 0x38, ent);
            buf.extend_from_slice(&sh);
        };
        push_sh(&mut out, 0, 0, 0, 0, 0);
        push_sh(&mut out, 3, str_off, strtab.len(), 0, 0);
        for _ in 0..repeat_dynsym_sh {
            push_sh(&mut out, 11, dyn_off, dyn_bytes.len(), 1, 24);
        }
        push_sh(&mut out, 2, sym_off, sym_bytes.len(), 1, 24);
        out
    }

    fn synthetic_pe(dll_name: &str, funcs: &[&str], is_proc_macro: bool, repeat_descs: usize) -> Vec<u8> {
        let (pe_off, opt_size, rdata_raw, rdata_rva) = (0x40usize, 240usize, 0x200usize, 0x1000u32);
        let sec_off = pe_off + 4 + 20 + opt_size;
        let thunk_off = (repeat_descs + 1) * 20;
        let mut rdata = vec![0u8; thunk_off + (funcs.len() + 1) * 8];
        let thunk_rva = rdata_rva + thunk_off as u32;
        let dll_rva = rdata_rva + push_cstr(&mut rdata, dll_name);
        for (i, &func) in funcs.iter().enumerate() {
            let hn_rva = rdata_rva + rdata.len() as u32;
            rdata.extend_from_slice(&0u16.to_le_bytes());
            push_cstr(&mut rdata, func);
            put_u64(&mut rdata, thunk_off + i * 8, hn_rva as u64);
        }
        if is_proc_macro {
            rdata.extend_from_slice(b"__rustc_proc_macro_decls_deadbeef__\0");
        }
        for d in 0..repeat_descs {
            put_u32(&mut rdata, d * 20, thunk_rva);
            put_u32(&mut rdata, d * 20 + 12, dll_rva);
            put_u32(&mut rdata, d * 20 + 16, thunk_rva);
        }
        let mut out = vec![0u8; rdata_raw];
        out[0..2].copy_from_slice(b"MZ");
        put_u32(&mut out, 0x3c, pe_off as u32);
        out[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        let (coff, opt) = (pe_off + 4, pe_off + 24);
        put_u16(&mut out, coff + 2, 1);
        put_u16(&mut out, coff + 16, opt_size as u16);
        put_u16(&mut out, opt, 0x20b);
        put_u32(&mut out, opt + 108, 16);
        put_u32(&mut out, opt + 120, rdata_rva);
        put_u32(&mut out, opt + 124, ((repeat_descs + 1) * 20) as u32);
        out[sec_off..sec_off + 6].copy_from_slice(b".rdata");
        put_u32(&mut out, sec_off + 8, rdata.len() as u32);
        put_u32(&mut out, sec_off + 12, rdata_rva);
        put_u32(&mut out, sec_off + 16, rdata.len() as u32);
        put_u32(&mut out, sec_off + 20, rdata_raw as u32);
        out.extend_from_slice(&rdata);
        out
    }

    #[test]
    fn distinguishes_pure_from_impure_across_macho_elf_and_pe() {
        for &(syms, pm, want) in &[
            (&[("_open", true), ("_read", true), ("_write", true), ("_getenv", true), ("_stat", true)][..], true, false),
            (&[("_posix_spawnp", true), ("_posix_spawn", true), ("_fork", true), ("_execve", true), ("_socketpair", true), ("_sendmsg", true), ("_recvmsg", true)][..], true, false),
            (&[("_open", true), ("_socket", true), ("_connect", true)][..], true, true),
            (&[("_mkdir", true)][..], true, true),
            (&[("__RNvNvNtCs2kfvueaKveG_3std2fs5write5inner", false)][..], true, true),
            (&[("__RNvXsb_NtCs2kfvueaKveG_3std2fsNtB5_4FileNtNtNtCsjccnkZYuDsx_4core2io5write5Write5write", false)][..], true, true),
            (&[("_socket", true), ("_connect", true)][..], false, false),
        ] {
            assert_eq!(dylib_is_impure(&synthetic_macho(syms, pm, 1)), want, "macho {syms:?}");
        }
        for &(dyn_s, def_s, pm, want) in &[
            (&["open@GLIBC_2.2.5", "read@GLIBC_2.2.5", "write@GLIBC_2.2.5", "getenv@GLIBC_2.2.5"][..], &[][..], true, false),
            (&["posix_spawn@GLIBC_2.2.5", "fork@GLIBC_2.2.5", "execvp@GLIBC_2.2.5", "socketpair@GLIBC_2.2.5", "sendmsg@GLIBC_2.2.5", "recvmsg@GLIBC_2.2.5"][..], &[][..], true, false),
            (&["socket@GLIBC_2.2.5", "getaddrinfo@GLIBC_2.2.5"][..], &[][..], true, true),
            (&["rename@GLIBC_2.2.5"][..], &[][..], true, true),
            (&["open@GLIBC_2.2.5"][..], &["_RNvNvNtCs1234_3std2fs5write5inner"][..], true, true),
            (&["socket@GLIBC_2.2.5"][..], &[][..], false, false),
        ] {
            assert_eq!(dylib_is_impure(&synthetic_elf(dyn_s, def_s, pm, 1)), want, "elf {dyn_s:?}");
        }
        for &(dll, funcs, pm, want) in &[
            ("KERNEL32.dll", &["CreateFileW", "ReadFile", "WriteFile", "GetEnvironmentVariableW"][..], true, false),
            ("KERNEL32.dll", &["CreateProcessW", "CreateProcessA"][..], true, false),
            ("WS2_32.dll", &["WSAStartup"][..], true, true),
            ("KERNEL32.dll", &["CreateDirectoryW"][..], true, true),
            ("WS2_32.dll", &["connect"][..], false, false),
        ] {
            assert_eq!(dylib_is_impure(&synthetic_pe(dll, funcs, pm, 1)), want, "pe {dll}");
        }
    }

    #[test]
    fn impure_symbols_name_what_matched() {
        assert!(impure_symbols(&synthetic_macho(&[("_open", true), ("_read", true)], true, 1)).is_empty());
        assert_eq!(
            impure_symbols(&synthetic_macho(&[("_open", true), ("_mkdir", true), ("_connect$UNIX2003", true), ("_mkdir", true), ("__RNvNvNtCs2kfvueaKveG_3std2fs14create_dir_all5inner", false)], true, 1)),
            ["mkdir", "connect", "std::fs::create_dir_all"]
        );
        assert_eq!(impure_symbols(&synthetic_macho(&[("_socket", true), ("_bind", true), ("_listen", true), ("_accept", true), ("_unlink", true)], true, 1)), ["socket", "bind", "listen", "accept"]);
        assert_eq!(impure_symbols(&synthetic_macho(&[("__RNvXsb_NtCs2kfvueaKveG_3std2fsNtB5_4FileNtNtNtCsjccnkZYuDsx_4core2io5write5Write5write", false)], true, 1)), ["<std::fs::File as std::io::Write>"]);
        assert_eq!(impure_symbols(&synthetic_elf(&["open@GLIBC_2.2.5", "getaddrinfo@GLIBC_2.2.5"], &[], true, 1)), ["getaddrinfo"]);
        assert!(impure_symbols(&synthetic_macho(&[("_socket", true)], false, 1)).is_empty());
    }

    #[test]
    fn crafted_headers_do_not_overflow_or_walk_quadratically() {
        let mut elf64 = vec![0u8; 128];
        elf64[0..6].copy_from_slice(b"\x7fELF\x02\x01");
        put_u64(&mut elf64, 0x28, u64::MAX - 8);
        put_u16(&mut elf64, 0x3a, 64);
        elf64.extend_from_slice(PROC_MACRO_DECLS_MARKER);
        let mut elf32 = vec![0u8; 128];
        elf32[0..6].copy_from_slice(b"\x7fELF\x01\x01");
        put_u32(&mut elf32, 0x20, u32::MAX - 4);
        put_u16(&mut elf32, 0x2e, 40);
        elf32.extend_from_slice(PROC_MACRO_DECLS_MARKER);
        for crafted in [
            elf64, elf32,
            synthetic_pe("KERNEL32.dll", &["ReadFile"; 1000], true, 1000),
            synthetic_elf(&["read@GLIBC_2.2.5"; 256], &[], true, 8_000),
            synthetic_macho(&[("_read", true); 256], true, 4_000),
        ] {
            assert!(!dylib_is_impure(&crafted));
        }
    }
}
