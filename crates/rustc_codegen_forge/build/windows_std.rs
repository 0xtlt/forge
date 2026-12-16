//! Prepare a lazily extracted native archive of the toolchain's own std.
//! This runs while building Forge. Compiling user code uses only native
//! COFF archive members and the ordinary MinGW linker and import libraries.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::hash::Hasher;
use std::path::{Path, PathBuf};
use std::process::Command;

use ar_archive_writer::{ArchiveKind, DEFAULT_OBJECT_READER, NewArchiveMember, write_archive_to_stream};
use object::read::archive::ArchiveFile;
use object::write::{Object as Writer, Relocation, Symbol, SymbolSection};
use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget, SectionKind, SymbolKind, SymbolScope};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Members = Vec<NewArchiveMember<'static>>;

fn member(bytes: Vec<u8>, name: String) -> NewArchiveMember<'static> {
    NewArchiveMember::new(bytes, &DEFAULT_OBJECT_READER, name)
}

pub fn prepare() -> Result<()> {
    let result = Command::new(std::env::var_os("RUSTC").ok_or("missing RUSTC")?)
        .args(["--print", "target-libdir", "--target", "x86_64-pc-windows-gnu"])
        .output()?;
    if !result.status.success() {
        return Err("cannot locate target library".into());
    }
    let lib = PathBuf::from(std::str::from_utf8(&result.stdout)?.trim());
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let llc = lib.with_file_name("bin").join("llc.exe");
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rerun-if-changed={}", llc.parent().unwrap().display());
    if !llc.is_file() {
        return Err("llvm-tools unavailable at backend build time".into());
    }
    println!("cargo:rerun-if-changed={}", llc.display());
    let mut entries = Vec::new();
    for krate in ["std", "core", "alloc"] {
        let prefix = format!("lib{krate}-");
        let path = fs::read_dir(&lib)?.filter_map(|x| x.ok()).map(|x| x.path()).find(|p| {
            p.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.starts_with(&prefix) && s.ends_with(".rlib"))
        });
        let Some(path) = path else { continue };
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path.file_name().unwrap().to_str().ok_or("invalid rlib name")?;
        match prepare_archive(&path, &llc, &out, name) {
            Ok(id) => {
                entries.push(format!("({name:?}, {id}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}\")))"))
            }
            Err(e) => println!("cargo:warning=using original {krate} ({e})"),
        }
    }
    if entries.is_empty() {
        return Err("no matching native archives".into());
    }
    fs::write(out.join("native-archives.rs"), format!("&[{}]", entries.join(",\n")))?;
    Ok(())
}

fn prepare_archive(path: &Path, llc: &Path, out: &Path, archive: &str) -> Result<u64> {
    let bytes = fs::read(path)?;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    hash.write(&bytes);
    let id = hash.finish();
    let mut members = Vec::new();
    let mut found = false;
    for m in ArchiveFile::parse(&*bytes)?.members() {
        let m = m?;
        let name = std::str::from_utf8(m.name())?;
        let data = m.data(&*bytes)?;
        if name.ends_with(".rcgu.o") {
            if found {
                return Err("multiple native objects in rlib".into());
            }
            let native = object::File::parse(data)?;
            let bc = native.section_by_name(".llvmbc").ok_or("missing embedded std bitcode")?.data()?;
            fs::write(out.join("std.bc"), bc)?;
            let status = Command::new(llc)
                .current_dir(out)
                .args(["-O2", "-filetype=obj", "-function-sections", "-data-sections", "std.bc", "-o", "std.o"])
                .status()?;
            if !status.success() {
                return Err("cannot prepare native std sections".into());
            }
            split(&native, &fs::read(out.join("std.o"))?, id, &mut members)?;
            found = true;
        } else {
            members.push(member(data.to_vec(), name.into()));
        }
    }
    if !found {
        return Err("missing std object".into());
    }
    let mut file = std::io::BufWriter::new(fs::File::create(out.join(archive))?);
    write_archive_to_stream(&mut file, &members, ArchiveKind::Gnu, false, None)?;
    std::io::Write::flush(&mut file)?;
    Ok(id)
}

fn writer() -> Writer<'static> {
    Writer::new(object::BinaryFormat::Coff, object::Architecture::X86_64, object::Endianness::Little)
}

fn external(name: Vec<u8>, kind: SymbolKind, section: SymbolSection, value: u64) -> Symbol {
    Symbol {
        name,
        kind,
        section,
        value,
        size: 0,
        scope: SymbolScope::Linkage,
        weak: false,
        flags: object::SymbolFlags::None,
    }
}

fn exports(f: &object::File<'_>) -> Result<BTreeSet<Vec<u8>>> {
    f.symbols().filter(|s| s.is_global() && s.is_definition()).map(|s| Ok(s.name_bytes()?.to_vec())).collect()
}

fn split(native: &object::File<'_>, bytes: &[u8], id: u64, members: &mut Members) -> Result<()> {
    let f = object::File::parse(bytes)?;
    let mut associated = HashMap::new();
    for symbol in f.symbols() {
        if let object::SymbolFlags::CoffSection { selection, associative_section } = symbol.flags() {
            let index = symbol.section_index().ok_or("undefined section symbol")?;
            let sec = f.section_by_index(index)?;
            match selection {
                0 | object::pe::IMAGE_COMDAT_SELECT_NODUPLICATES => {}
                object::pe::IMAGE_COMDAT_SELECT_ASSOCIATIVE => {
                    let parent = associative_section.ok_or("missing COMDAT owner")?;
                    let owner = f.section_by_index(parent)?;
                    if !owner.name()?.starts_with(".text$") {
                        return Err("unexpected COMDAT association".into());
                    }
                    associated.insert(index, owner.name()?.to_owned());
                }
                object::pe::IMAGE_COMDAT_SELECT_ANY
                    if sec.name()?.starts_with(".pdata$") || sec.name()?.starts_with(".xdata$") => {}
                _ => return Err("unhandled std COMDAT selection".into()),
            }
        }
    }
    let mut groups = BTreeMap::<String, Vec<object::SectionIndex>>::new();
    let mut names = HashMap::new();
    let mut definitions = HashMap::<_, Vec<_>>::new();
    for sec in f.sections() {
        let name = sec.name()?;
        if name.starts_with(".debug") {
            continue;
        }
        let (kind, suffix) = name.split_once('$').unwrap_or((name, ""));
        if !matches!(kind, ".text" | ".data" | ".bss" | ".rdata" | ".tls" | ".pdata" | ".xdata") {
            return Err(format!("unhandled std section {name}").into());
        }
        if sec.size() == 0 {
            continue;
        }
        // The linker discovers a function's unwind entry by its presence
        // in .pdata, without any reference to it from the function.
        let key = if let Some(owner) = associated.get(&sec.index()) {
            format!("function/{}", owner.strip_prefix(".text$").unwrap())
        } else {
            match kind {
                ".text" | ".pdata" | ".xdata" => format!("function/{suffix}"),
                _ => format!("section/{}", sec.index().0),
            }
        };
        groups.entry(key).or_default().push(sec.index());
    }
    // LLVM's .pdata commonly refers to a section symbol at the same
    // address as the function. Keep one relocation target at that address.
    let mut named = HashMap::new();
    for sym in f.symbols().filter(|s| s.is_definition()) {
        let location = (sym.section_index(), sym.address());
        if sym.is_global() {
            named.insert(location, sym.index());
        } else if sym.kind() == SymbolKind::Text {
            named.entry(location).or_insert(sym.index());
        }
    }
    let owner: HashMap<_, _> = groups.values().enumerate()
        .flat_map(|(n, sections)| sections.iter().map(move |&s| (s, n))).collect();
    let mut canonical = HashMap::new();
    let mut targets = HashMap::<_, bool>::new();
    for (&sec, &source) in &owner {
        for (_, r) in f.section_by_index(sec)?.relocations() {
            let RelocationTarget::Symbol(i) = r.target() else {
                return Err("non-symbol relocation".into());
            };
            let sym = f.symbol_by_index(i)?;
            let target = if sym.is_local() {
                named.get(&(sym.section_index(), sym.address())).copied().unwrap_or(i)
            } else {
                i
            };
            canonical.insert(i, target);
            let cross_member = sym.section_index().and_then(|s| owner.get(&s)) != Some(&source);
            *targets.entry(target).or_default() |= cross_member;
        }
    }
    for sym in f.symbols() {
        let i = sym.index();
        if sym.is_weak() || sym.is_common() {
            return Err("unsupported weak or common symbol".into());
        }
        if sym.is_local() && !targets.contains_key(&i) {
            if sym.kind() == SymbolKind::Text && sym.is_definition() {
                definitions.entry(sym.section_index().unwrap()).or_default().push(i);
            }
            continue;
        }
        let name = if sym.is_local() && !targets[&i] {
            // Only cross-member references need an archive-index entry.
            if sym.kind() == SymbolKind::Text { sym.name_bytes()?.to_vec() } else { b".Ls".to_vec() }
        } else if sym.is_local() {
            format!("__forge_std_{id:x}_{:x}", i.0).into_bytes()
        } else {
            sym.name_bytes()?.to_vec()
        };
        names.insert(i, name);
        if let Some(sec) = sym.section_index() {
            definitions.entry(sec).or_default().push(i);
        }
    }
    for (n, (group, sections)) in groups.iter().enumerate() {
        if group.starts_with("function/")
            && !sections.iter().any(|&i| f.section_by_index(i).is_ok_and(|s| s.kind() == SectionKind::Text))
        {
            return Err("orphaned std unwind information".into());
        }
        let mut w = writer();
        let mut sections_out = Vec::new();
        let mut symbols = HashMap::new();
        for &index in sections {
            let s = f.section_by_index(index)?;
            let raw_name = s.name()?.split('$').next().unwrap();
            let name = if raw_name == ".tls" { s.name()? } else { raw_name };
            let dest = w.add_section(Vec::new(), name.as_bytes().into(), s.kind());
            if s.kind() == SectionKind::UninitializedData {
                w.append_section_bss(dest, s.size(), s.align());
            } else {
                w.append_section_data(dest, s.data()?, s.align());
            }
            for &i in definitions.get(&index).into_iter().flatten() {
                let sym = f.symbol_by_index(i)?;
                let kind = if s.kind() == SectionKind::Text { SymbolKind::Text } else { SymbolKind::Data };
                if sym.is_local() && sym.kind() == SymbolKind::Text && targets.get(&i) != Some(&false) {
                    let mut label =
                        external(sym.name_bytes()?.into(), kind, SymbolSection::Section(dest), sym.address());
                    label.scope = SymbolScope::Compilation;
                    w.add_symbol(label);
                }
                if let Some(name) = names.get(&i) {
                    let mut label = external(name.clone(), kind, SymbolSection::Section(dest), sym.address());
                    if sym.is_local() && !targets[&i] {
                        label.scope = SymbolScope::Compilation;
                    }
                    symbols.insert(i, w.add_symbol(label));
                }
            }
            sections_out.push((s, dest));
        }
        for (s, dest) in sections_out {
            for (offset, r) in s.relocations() {
                let RelocationTarget::Symbol(i) = r.target() else { unreachable!() };
                let i = canonical[&i];
                let name = names.get(&i).ok_or("unhandled relocation target")?;
                let sym = *symbols.entry(i).or_insert_with(|| {
                    w.add_symbol(external(name.clone(), SymbolKind::Unknown, SymbolSection::Undefined, 0))
                });
                // The implicit addend is already in the copied section.
                w.add_relocation(dest, Relocation { offset, symbol: sym, addend: r.addend(), flags: r.flags() })?;
            }
        }
        members.push(member(w.write()?, format!("s{n:x}.o")));
    }
    // rustc adds dllimport pointer cells for externally visible data after
    // emitting bitcode. Reproduce only cells verified in the native input.
    let original = exports(native)?;
    let sectioned = exports(&f)?;
    if !sectioned.is_subset(&original) {
        return Err("rlib exports changed".into());
    }
    for (n, name) in original.difference(&sectioned).enumerate() {
        let data = name.strip_prefix(b"__imp_").ok_or("missing original native definition")?;
        if !sectioned.contains(data) {
            return Err("missing import target".into());
        }
        let source = native.symbol_by_name_bytes(name).ok_or("missing import symbol")?;
        let s = native.section_by_index(source.section_index().ok_or("undefined import")?)?;
        let (_, r) =
            s.relocations().find(|(off, _)| *off == source.address()).ok_or("import cell has no relocation")?;
        let RelocationTarget::Symbol(i) = r.target() else {
            return Err("invalid import cell".into());
        };
        if native.symbol_by_index(i)?.name_bytes()? != data
            || r.size() != 64
            || r.kind() != object::RelocationKind::Absolute
            || s.data()?.get(source.address() as usize..).and_then(|b| b.get(..8)) != Some(&[0; 8])
        {
            return Err("nonstandard native import cell".into());
        }
        let mut w = writer();
        let dest = w.section_id(object::write::StandardSection::ReadOnlyData);
        w.append_section_data(dest, &[0; 8], 8);
        w.add_symbol(external(name.clone(), SymbolKind::Data, SymbolSection::Section(dest), 0));
        let sym = w.add_symbol(external(data.into(), SymbolKind::Data, SymbolSection::Undefined, 0));
        w.add_relocation(dest, Relocation { offset: 0, symbol: sym, addend: 0, flags: r.flags() })?;
        members.push(member(w.write()?, format!("iat{n}.o")));
    }
    Ok(())
}
