//! Whole-program LTO (`FORGE_LTO=1|auto`, `-C lto`, `FORGE_DYLIB_LTO=1`).

pub(crate) mod library;
mod pruned;

use std::path::{Path, PathBuf};

use rustc_hir::def_id::LOCAL_CRATE;
use rustc_middle::ty::TyCtxt;
use crate::CrateType;

use crate::backend::ir;

const MAGIC_WIRE: &str = "forge-lto 7";
pub(crate) const GENERATED_ASM_EXT: &str = "forge-helpers.asm.o";

#[derive(Clone, Debug)]
pub(crate) struct AssemblyHelper {
    pub module: PathBuf,
    pub bytes: Box<[u8]>,
}

/// Whole-program LTO role for a crate.
#[derive(Clone, Debug, Default)]
pub(crate) enum Role {
    #[default]
    None,
    Write(PathBuf),
    Link {
        paths: Vec<PathBuf>,
        helpers: Vec<AssemblyHelper>,
        localize_statics: bool,
        exports: Option<Exports>,
        opaque_crates: usize,
        is_dylib: bool,
    },
}

/// Canonical symbol pattern in `FORGE_DYLIB_EXPORTS` (exact or trailing-`*` prefix).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ExportPattern {
    Exact(String),
    Prefix(String),
}

impl ExportPattern {
    fn matches(&self, canonical_name: &str) -> bool {
        match self {
            ExportPattern::Exact(exact) => canonical_name == exact,
            ExportPattern::Prefix(prefix) => canonical_name.starts_with(prefix.as_str()),
        }
    }
}

impl std::fmt::Display for ExportPattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExportPattern::Exact(exact) => f.write_str(exact),
            ExportPattern::Prefix(prefix) => write!(f, "{prefix}*"),
        }
    }
}

/// Comma-separated canonical symbol filter parsed from `FORGE_DYLIB_EXPORTS`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DylibExportFilter {
    patterns: Vec<ExportPattern>,
}

impl DylibExportFilter {
    pub(crate) fn parse(raw: &str) -> Result<Option<Self>, String> {
        if raw.trim().is_empty() { return Ok(None); }
        let mut patterns = Vec::new();
        for s in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if s.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(format!("FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (whitespace and control characters are not allowed)"));
            }
            if s.contains(['?', '[', ']']) {
                return Err(format!("FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (only exact names and a single trailing `*` prefix wildcard are supported)"));
            }
            if let Some(prefix) = s.strip_suffix('*') {
                if prefix.contains('*') {
                    return Err(format!("FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (only a single trailing `*` prefix wildcard are supported)"));
                }
                patterns.push(ExportPattern::Prefix(prefix.to_string()));
            } else if s.contains('*') {
                return Err(format!("FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (`*` is only allowed as a trailing prefix wildcard)"));
            } else {
                patterns.push(ExportPattern::Exact(s.to_string()));
            }
        }
        if patterns.is_empty() {
            return Err(format!("FORGE_DYLIB_EXPORTS: value `{raw}` contains no symbol patterns"));
        }
        patterns.sort_unstable();
        patterns.dedup();
        Ok(Some(Self { patterns }))
    }

    pub(crate) fn from_env() -> Result<Option<Self>, String> {
        let Some(raw) = std::env::var_os("FORGE_DYLIB_EXPORTS") else { return Ok(None) };
        let raw = raw.into_string().map_err(|_| "FORGE_DYLIB_EXPORTS: value is not valid UTF-8".to_string())?;
        Self::parse(&raw)
    }

    pub(crate) fn matches(&self, canonical_name: &str) -> bool {
        self.patterns.iter().any(|p| p.matches(canonical_name))
    }

    pub(crate) fn matches_exported_symbol(&self, e: &rustc_codegen_ssa::SymbolExport, darwin: bool) -> bool {
        self.match_exported_symbol(e, darwin, None)
    }

    fn match_name(&self, canonical_name: &str, matched: Option<&mut [bool]>) -> bool {
        match matched {
            Some(hits) => {
                let mut any = false;
                for (p, hit) in self.patterns.iter().zip(hits.iter_mut()) {
                    if p.matches(canonical_name) { *hit = true; any = true; }
                }
                any
            }
            None => self.matches(canonical_name),
        }
    }

    fn match_exported_symbol(&self, e: &rustc_codegen_ssa::SymbolExport, darwin: bool, mut matched: Option<&mut [bool]>) -> bool {
        let name = crate::canonical_symbol_name_for_target(&e.name, darwin);
        let link = e.link_name.as_deref().map(|n| crate::canonical_symbol_name_for_target(n, darwin));
        // Evaluate both without short-circuiting so `link_name`-only patterns are still marked matched.
        let hit_name = self.match_name(name, matched.as_deref_mut());
        let hit_link = link.is_some_and(|l| self.match_name(l, matched));
        hit_name || hit_link
    }

    pub(crate) fn key_into(&self, k: &mut Key) {
        k.field(b"dylib export filter 1");
        k.field(&(self.patterns.len() as u64).to_le_bytes());
        for p in &self.patterns {
            let (tag, s): (&[u8], _) = match p { ExportPattern::Exact(s) => (b"exact", s), ExportPattern::Prefix(s) => (b"prefix", s) };
            k.field(tag);
            k.field(s.as_bytes());
        }
    }
}

pub(crate) fn check_dylib_exports() -> Result<(), String> { DylibExportFilter::from_env().map(|_| ()) }

/// Sorted, deduplicated symbols that must stay visible across the whole-program LTO boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Exports {
    names: Vec<String>,
    dylib_exports: Option<usize>,
    opaque_pins: usize,
    filter: Option<DylibExportFilter>,
}

impl Exports {
    pub(crate) fn new(names: impl IntoIterator<Item = String>) -> Exports {
        let names = Self::normalize(names);
        Exports { dylib_exports: Some(names.len()), names, opaque_pins: 0, filter: None }
    }

    pub(crate) fn opaque_boundary(names: impl IntoIterator<Item = String>) -> Exports {
        let names = Self::normalize(names);
        Exports { opaque_pins: names.len(), names, dylib_exports: None, filter: None }
    }

    fn with_filter(mut self, filter: DylibExportFilter) -> Exports { self.filter = Some(filter); self }

    #[cfg(test)]
    pub(crate) fn filter_with(self, filter: DylibExportFilter) -> Exports {
        let names: Vec<String> = self.names.into_iter().filter(|n| filter.matches(n)).collect();
        let dylib_exports = self.dylib_exports.map(|_| names.len());
        Exports { names, dylib_exports, opaque_pins: self.opaque_pins, filter: Some(filter) }
    }

    pub(crate) fn with_opaque_boundary(self, boundary_refs: impl IntoIterator<Item = String>) -> Exports {
        let pins = Self::normalize(boundary_refs);
        let opaque_pins = pins.len();
        let names = Self::normalize(self.names.into_iter().chain(pins));
        Exports { names, dylib_exports: self.dylib_exports, opaque_pins, filter: self.filter }
    }

    fn normalize(names: impl IntoIterator<Item = String>) -> Vec<String> {
        let mut names: Vec<String> = names.into_iter().filter(|n| !n.is_empty()).collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    pub(crate) fn contains(&self, name: &str) -> bool { self.names.binary_search_by(|n| n.as_str().cmp(name)).is_ok() }
    pub(crate) fn names(&self) -> &[String] { &self.names }
    pub(crate) fn dylib_export_count(&self) -> Option<usize> { self.dylib_exports }
    pub(crate) fn opaque_pin_count(&self) -> usize { self.opaque_pins }

    pub(crate) fn key_into(&self, k: &mut Key) {
        k.field(b"dylib exports 1");
        k.field(&(self.names.len() as u64).to_le_bytes());
        for n in &self.names { k.field(n.as_bytes()); }
        if let Some(filter) = &self.filter { filter.key_into(k); }
    }
}

pub(crate) fn internalizable<S: std::hash::BuildHasher>(
    name: &str,
    private: &std::collections::HashSet<String, S>,
    asm_syms: &std::collections::HashSet<String, S>,
    exports: Option<&Exports>,
) -> bool {
    private.contains(name) && !asm_syms.contains(name) && !exports.is_some_and(|e| e.contains(name))
}

const MAX_FROZEN_ZEROED: usize = 256;

/// Promotes unwritten Rust-private statics to read-only (and downgrades their atomic loads outside wasm atomics).
pub(crate) fn freeze_unwritten_statics<S: std::hash::BuildHasher>(
    m: &mut ir::Module,
    private: &std::collections::HashSet<String, S>,
    asm_syms: &std::collections::HashSet<String, S>,
    exports: Option<&Exports>,
) -> usize {
    use ir::{DataKind, InstData, Linkage, MemFlags, MemOpKind, Symbol};
    let datas = &m.decls.datas;
    let mut frozen: Vec<bool> = datas
        .iter()
        .map(|d| {
            // (A large zeroed one would take its size in the file.)
            (d.kind == DataKind::Writable || (d.kind == DataKind::Zeroed && d.bytes.len() <= MAX_FROZEN_ZEROED))
                && d.section.is_none()
                && matches!(d.linkage, Linkage::Local | Linkage::Hidden | Linkage::Export)
                && (d.linkage == Linkage::Local || internalizable(&d.name, private, asm_syms, exports))
        })
        .collect();
    // What the program can run (LLVM's `globaldce` before `globalopt`): a
    // store in a function nothing calls (std's `set_output_capture`, for
    // the test harness) writes nothing.
    let (live_f, live_d) = live(m);
    // An address held in data can be loaded and written through.
    for (_, d) in datas.iter().enumerate().filter(|(i, _)| live_d[*i]) {
        for r in &d.relocs {
            if let Symbol::Data(t) = r.target {
                frozen[t.index()] = false;
            }
        }
    }
    if !frozen.contains(&true) {
        return 0;
    }
    // Every use of each address must only read through it.
    let mut bad = Vec::new();
    for f in m.bodies.iter().enumerate().filter(|(i, _)| live_f[*i]).filter_map(|(_, b)| b.as_ref()) {
        let target = |v: ir::Value| match *f.inst(f.value_inst(v)?) {
            InstData::SymbolAddr { sym: Symbol::Data(d), .. } if frozen[d.index()] => Some(d),
            _ => None,
        };
        for (_, inst) in f.layout_insts() {
            let reads = |v: ir::Value| match *f.inst(inst) {
                // A volatile load is an access the program performs, not
                // a read to fold (LLVM's `globalopt` keeps those too).
                InstData::Load { addr, flags, .. } => !flags.contains(MemFlags::VOLATILE) && f.resolve(addr) == f.resolve(v),
                InstData::AtomicLoad { addr, .. } => f.resolve(addr) == f.resolve(v),
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, len] } => {
                    let v = f.resolve(v);
                    f.resolve(src) == v && f.resolve(dst) != v && f.resolve(len) != v
                }
                _ => false,
            };
            f.for_each_arg(inst, |v| {
                if let Some(d) = target(v)
                    && !reads(v)
                {
                    bad.push(d);
                }
            });
        }
    }
    for d in bad {
        frozen[d.index()] = false;
    }
    let mut count = 0;
    for (d, _) in frozen.iter().enumerate().filter(|(_, f)| **f) {
        let dd = &mut m.decls.datas[d];
        if dd.kind == DataKind::Zeroed {
            dd.bytes.iter_mut().for_each(|b| *b = 0);
        }
        dd.kind = DataKind::ReadOnly;
        // Constant folding only reads a definition no other object can
        // replace; only Rust code names it.
        if dd.linkage == Linkage::Export {
            dd.linkage = Linkage::Hidden;
        }
        count += 1;
    }
    if count == 0 {
        return 0;
    }
    // With wasm32 `atomics` an atomic access stays one, whatever it reads:
    // the memory may be shared, and no pass decides otherwise there.
    if m.decls.wasm_features.contains(ir::WasmFeatures::ATOMICS) {
        return count;
    }
    for f in m.bodies.iter_mut().flatten() {
        let loads: Vec<_> = f
            .layout_insts()
            .filter_map(|(_, inst)| match *f.inst(inst) {
                InstData::AtomicLoad { ty, addr, .. } => match *f.inst(f.value_inst(addr)?) {
                    InstData::SymbolAddr { sym: Symbol::Data(d), .. } if frozen[d.index()] => Some((inst, ty, addr)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        for (inst, ty, addr) in loads {
            *f.inst_mut(inst) = InstData::Load { ty, flags: MemFlags::NOTRAP.with(MemFlags::ALIGNED), addr, offset: 0 };
        }
    }
    count
}

/// The functions and data the roots of a whole program reach (what
/// another object can name, the personality routine, Mach-O
/// initializers): through calls, addresses taken and relocations.
fn live(m: &ir::Module) -> (Vec<bool>, Vec<bool>) {
    use ir::{InstData, Linkage, Symbol};
    let decls = &m.decls;
    let mut live_f = vec![false; decls.funcs.len()];
    let mut live_d = vec![false; decls.datas.len()];
    let mut work = Vec::new();
    let personality = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality"));
    for (i, d) in decls.funcs.iter().enumerate() {
        if d.linkage != Linkage::Local || personality.is_some_and(|p| p.index() == i) {
            work.push(Symbol::Func(ir::FuncId::new(i)));
        }
    }
    for (i, d) in decls.datas.iter().enumerate() {
        if d.is_root() {
            work.push(Symbol::Data(ir::DataId::new(i)));
        }
    }
    while let Some(sym) = work.pop() {
        match sym {
            Symbol::Func(g) => {
                if std::mem::replace(&mut live_f[g.index()], true) {
                    continue;
                }
                let Some(f) = m.bodies.get(g.index()).and_then(Option::as_ref) else { continue };
                for (_, inst) in f.layout_insts() {
                    match *f.inst(inst) {
                        InstData::Call { callee, .. } => work.push(Symbol::Func(callee)),
                        InstData::SymbolAddr { sym, .. } => work.push(sym),
                        InstData::TlsAddr { data } => work.push(Symbol::Data(data)),
                        _ => {}
                    }
                }
            }
            Symbol::Data(d) => {
                if !std::mem::replace(&mut live_d[d.index()], true) {
                    work.extend(decls.datas[d.index()].relocs.iter().map(|r| r.target));
                }
            }
        }
    }
    (live_f, live_d)
}

pub(crate) fn enabled() -> bool {
    std::env::var("FORGE_LTO").is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "local"))
}

/// `-C lto` (`yes`, `fat`, `thin`): what cargo passes the crate that links
/// for a profile with `lto = true`, "fat" or "thin". The whole-program
/// mode is on for it, as with `FORGE_LTO=1`, but a dependency without
/// Forge IR only means building without the step (as `FORGE_LTO=auto`).
pub(crate) fn cli_requested(sess: &rustc_session::Session) -> bool {
    use rustc_session::config::LtoCli;
    matches!(sess.opts.cg.lto, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin)
}

/// Validates crate types supported under `-C lto` (executables, rlibs, single-type cdylib/staticlib).
pub(crate) fn check_cli_crate_types(sess: &rustc_session::Session, types: &[CrateType]) -> Result<(), String> {
    if !cli_requested(sess) { return Ok(()); }
    check_cli_crate_types_list(types)
}

fn check_cli_crate_types_list(types: &[CrateType]) -> Result<(), String> {
    if types == [CrateType::StaticLib]
        || types == [CrateType::Cdylib]
        || types.iter().all(|&t| matches!(t, CrateType::Executable | CrateType::Rlib))
    {
        return Ok(());
    }
    if let Some(t) = types
        .iter()
        .find(|&&t| !matches!(t, CrateType::Executable | CrateType::Rlib | CrateType::Cdylib | CrateType::StaticLib))
    {
        return Err(format!(
            "rustc_codegen_forge: `-C lto` is supported for executables, single-type cdylibs and single-type staticlibs only, not for a `{t}`; \
             build without it (cargo: `lto = false`) or with `FORGE_LTO=1`",
        ));
    }
    let list = types.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
    Err(format!(
        "rustc_codegen_forge: `-C lto` is supported for executables, single-type cdylibs and single-type staticlibs only, not for multi-type crate `[{list}]`; \
         build without it (cargo: `lto = false`) or with `FORGE_LTO=1`",
    ))
}

fn native_cdylib_unmerged_error(dep: &str) -> String {
    format!(
        "rustc_codegen_forge: `-C lto` on a native `cdylib` requires every non-sysroot static dependency to merge into LTO, \
         but {dep} cannot be merged (unreferenced `#[no_mangle]`, `#[export_name]`, `#[used]`, or constructor items would be dropped without rustc's `symbols.o`); \
         build without `-C lto` (cargo: `lto = false`) or with `FORGE_LTO=1`",
    )
}

/// Raw LLVM bitcode stream magic (`"BC\xc0\xde"`).
const LLVM_BITCODE_MAGIC: &[u8; 4] = b"BC\xc0\xde";
/// Wrapped LLVM bitcode magic (little-endian `0x0B17C0DE`).
const LLVM_BITCODE_WRAPPER_MAGIC: &[u8; 4] = &[0xde, 0xc0, 0x17, 0x0b];

/// Converts an object-file symbol name back to its canonical Forge IR name.
pub(crate) fn object_symbol_to_canonical(name: &str, darwin: bool) -> String {
    if darwin { name.strip_prefix('_').map_or_else(|| format!("\x01{name}"), str::to_string) } else { name.to_string() }
}

/// Collects undefined external canonical symbol references from an opaque `.rlib`.
pub(crate) fn scan_opaque_rlib_refs(rlib: &Path, target: &rustc_target::spec::Target) -> Result<Vec<String>, ()> {
    let format = match target.binary_format {
        rustc_target::spec::BinaryFormat::Elf => object::BinaryFormat::Elf,
        rustc_target::spec::BinaryFormat::MachO => object::BinaryFormat::MachO,
        rustc_target::spec::BinaryFormat::Coff => object::BinaryFormat::Coff,
        _ => return Err(()),
    };
    scan_opaque_rlib_refs_for(rlib, format, target.is_like_darwin)
}

fn is_llvm_bitcode(bytes: &[u8]) -> bool {
    bytes.starts_with(LLVM_BITCODE_MAGIC) || bytes.starts_with(LLVM_BITCODE_WRAPPER_MAGIC)
}

fn scan_opaque_rlib_refs_for(rlib: &Path, format: object::BinaryFormat, darwin: bool) -> Result<Vec<String>, ()> {
    use object::read::{ReadCache, archive::ArchiveFile};
    use object::{Object as _, ObjectKind, ObjectSymbol as _, SymbolKind, SymbolSection};

    let f = std::fs::File::open(rlib).map_err(|_| ())?;
    let file = ReadCache::new(f);
    let archive = ArchiveFile::parse(&file).map_err(|_| ())?;
    if archive.is_thin() {
        return Err(());
    }

    let mut strong_defs = rustc_hash::FxHashSet::<String>::default();
    let mut undef_refs = rustc_hash::FxHashSet::<String>::default();

    for member in archive.members() {
        let member = member.map_err(|_| ())?;
        let name = member.name();
        if name == b"lib.rmeta"
            || name == b"rust.metadata.bin"
            || name == b"/"
            || name == b"//"
            || name == b"/SYM64/"
            || name.starts_with(b"__.SYMDEF")
        {
            continue;
        }
        let bytes = member.data(&file).map_err(|_| ())?;
        if is_llvm_bitcode(bytes) || bytes.starts_with(b"!<arch>\n") || bytes.starts_with(b"!<thin>\n") {
            return Err(());
        }
        // Windows COFF short import library entries (Sig1=0, Sig2=0xFFFF,
        // Version=0) carry no undefined references back into Rust crates.
        // AnonObject headers with Version >= 1 (e.g. MSVC `/GL` LTCG or
        // BigObj) fall through to `object::File::parse` so LTCG `.obj`
        // members are rejected instead of silently skipped.
        if format == object::BinaryFormat::Coff
            && bytes.starts_with(&[0x00, 0x00, 0xff, 0xff, 0x00, 0x00])
        {
            continue;
        }
        let is_object_member = name.ends_with(b".o") || name.ends_with(b".obj") || name.ends_with(b".bc");
        let obj = match object::File::parse(bytes) {
            Ok(obj) if obj.format() == format && obj.kind() == ObjectKind::Relocatable => obj,
            _ if is_object_member => return Err(()),
            _ => continue,
        };
        for sym in obj.symbols() {
            if matches!(sym.kind(), SymbolKind::File | SymbolKind::Section) {
                continue;
            }
            let name_bytes = sym.name_bytes().map_err(|_| ())?;
            if name_bytes.is_empty() {
                continue;
            }
            let is_undef_ref = (sym.is_undefined() || sym.section() == SymbolSection::Undefined)
                && !sym.is_definition()
                && !sym.is_local();
            let Ok(raw_name) = std::str::from_utf8(name_bytes) else {
                if is_undef_ref {
                    return Err(());
                }
                continue;
            };
            let canonical = object_symbol_to_canonical(raw_name, darwin);
            if sym.is_definition() {
                // A deferred Forge stub carries no real native objects, so its
                // archive does not contain the crate's true external references.
                if canonical.starts_with(DEFERRED_SYMBOL_PREFIX) {
                    return Err(());
                }
                if !sym.is_local() && !sym.is_weak() && !sym.is_common() {
                    strong_defs.insert(canonical);
                }
            } else if is_undef_ref {
                if format == object::BinaryFormat::Coff
                    && let Some(stripped) = canonical.strip_prefix("__imp_")
                {
                    undef_refs.insert(stripped.to_string());
                }
                undef_refs.insert(canonical);
            }
        }
    }

    let mut refs: Vec<String> = undef_refs.into_iter().filter(|n| !strong_defs.contains(n)).collect();
    refs.sort_unstable();
    Ok(refs)
}

/// Read the generated assembly member separately, or reject any assembly
/// that cannot accompany the merged Rust module.
fn assembly_helper(rlib: &Path, ir: &Path, allow_helpers: bool) -> Result<Option<Box<[u8]>>, ()> {
    use object::read::{ReadCache, archive::ArchiveFile};
    use std::io::{BufRead, Read};
    let mut line = String::new();
    let f = std::fs::File::open(ir).map_err(|_| ())?;
    std::io::BufReader::new(f).take(1024).read_line(&mut line).map_err(|_| ())?;
    if parse_header(line.trim_end_matches('\n')).is_none_or(|h| h.asm > 0) {
        return Err(());
    }
    let f = std::fs::File::open(rlib).map_err(|_| ())?;
    let file = ReadCache::new(f);
    let archive = ArchiveFile::parse(&file).map_err(|_| ())?;
    let mut helper = None;
    for member in archive.members() {
        let member = member.map_err(|_| ())?;
        if !member.name().ends_with(b".asm.o") {
            continue;
        }
        if !allow_helpers || !member.name().ends_with(GENERATED_ASM_EXT.as_bytes()) || helper.is_some() {
            return Err(());
        }
        let bytes = member.data(&file).map_err(|_| ())?;
        if !self_contained_helpers(bytes) {
            return Err(());
        }
        helper = Some(bytes.into());
    }
    Ok(helper)
}

fn self_contained_helpers(bytes: &[u8]) -> bool {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget, SectionFlags, SymbolKind, elf};
    let Ok(file) = object::File::parse(bytes) else { return false };
    if file.format() != object::BinaryFormat::Elf || file.architecture() != object::Architecture::X86_64
        || file.kind() != object::ObjectKind::Relocatable
    {
        return false;
    }
    let mut text = rustc_hash::FxHashSet::default();
    for sym in file.symbols() {
        if matches!(sym.kind(), SymbolKind::File | SymbolKind::Section) {
            continue;
        }
        if sym.kind() != SymbolKind::Text || !sym.is_weak() || !sym.is_definition() {
            return false;
        }
        let Ok(name) = sym.name() else { return false };
        let Some(index) = sym.section_index() else { return false };
        let Ok(section) = file.section_by_index(index) else { return false };
        if !name.starts_with("__forge_asm_x86_") || section.name().ok().and_then(|s| s.strip_prefix(".text.")) != Some(name)
            || !matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_GROUP) != 0)
        {
            return false;
        }
        text.insert(index);
    }
    // A helper must have no references into the Rust code or data being
    // merged. Its unwind records may refer back to its own text sections.
    // Some assemblers (including Zig cc) emit DWARF even in release builds.
    // References between those non-allocated sections, or back to the
    // helper's own code, do not require keeping the enclosing rlib opaque.
    let is_debug = |section: &object::Section<'_, '_>| {
        matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) == 0)
            && section.name().is_ok_and(|s| s.starts_with(".debug_"))
    };
    !text.is_empty() && file.sections().all(|section| {
        let name = section.name().ok();
        let alloc = matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) != 0);
        (!alloc || section.size() == 0 || text.contains(&section.index()) || matches!(name, Some(".eh_frame" | ".note.gnu.property")))
            && section.relocations().all(|(_, reloc)| {
                let target = match reloc.target() {
                    RelocationTarget::Section(index) => Some(index),
                    RelocationTarget::Symbol(index) => file.symbol_by_index(index).ok().and_then(|s| s.section_index()),
                    _ => None,
                };
                let Some(index) = target else { return false };
                if name == Some(".eh_frame") {
                    return text.contains(&index);
                }
                is_debug(&section) && (text.contains(&index) || file.section_by_index(index).is_ok_and(|s| is_debug(&s)))
            })
    })
}

/// Whether `FORGE_LTO=0` explicitly disabled whole-program LTO sidecars.
fn explicitly_disabled() -> bool {
    std::env::var("FORGE_LTO").is_ok_and(|v| v == "0")
}

/// Whether a library writes its module for a dependent that asked for LTO:
/// cargo builds the dependencies of a `lto = true` profile with
/// `-C linker-plugin-lto` (only for that dependent) or with bitcode
/// embedded (for it and others), and every other one with
/// `-C embed-bitcode=no`. Direct `rustc --crate-type=rlib` invocations
/// default to `-C embed-bitcode=yes`, matching LLVM so a downstream crate
/// compiled with `-C lto=thin`/`fat` can inline across the rlib boundary.
fn bitcode_requested(sess: &rustc_session::Session) -> bool {
    sess.opts.cg.linker_plugin_lto.enabled()
        || (sess.opts.cg.embed_bitcode && !explicitly_disabled())
}

/// A module the step cannot use leaves the crate to be built the usual
/// way, without a word: under `forge`'s automatic mode and under `-C lto`
/// (`FORGE_LTO=1` asks for the step by name and fails instead).
pub(crate) fn lenient() -> bool {
    auto() || !enabled()
}

/// `FORGE_DYLIB_LTO=1`: a Rust `dylib` (with `FORGE_LTO` on) links the
/// modules of the crates it links statically, like an executable, under
/// its export contract ([`Exports`]).
pub(crate) fn dylib_enabled() -> bool {
    crate::env_flag("FORGE_DYLIB_LTO")
}

/// The export contract of this `dylib` or `cdylib` (see [`Exports`]).
fn dylib_exports(tcx: TyCtxt<'_>, crate_type: CrateType, filter: Option<&DylibExportFilter>) -> Exports {
    let info = rustc_codegen_ssa::CrateInfo::new(tcx, tcx.sess.target.cpu.to_string());
    let listed = info.exported_symbols.get(&crate_type).into_iter().flatten();
    let darwin = tcx.sess.target.is_like_darwin;
    let mut names = Vec::new();
    for e in listed {
        if filter.is_none_or(|f| f.matches_exported_symbol(e, darwin)) {
            names.push(crate::canonical_symbol_name_for_target(&e.name, darwin).to_string());
            if let Some(link) = e.link_name.as_deref() {
                names.push(crate::canonical_symbol_name_for_target(link, darwin).to_string());
            }
        }
    }
    // (Listed already, outside wasm: the metadata section must survive unless
    // excluded by `FORGE_DYLIB_EXPORTS`.)
    let metadata = rustc_middle::middle::exported_symbols::metadata_symbol_name(tcx);
    if filter.is_none_or(|f| f.matches(&metadata)) {
        names.push(metadata);
    }
    let exports = Exports::new(names);
    match filter {
        Some(f) => exports.with_filter(f.clone()),
        None => exports,
    }
}

const LINKED_DROP_MAGIC: &[u8] = b"forge-linked-drop 1\n";

/// Companion `.forge-linked-drop` sidecar listing merged dylib symbols dropped/internalized by LTO.
pub(crate) fn linked_drop_path(object: &Path) -> PathBuf {
    let mut os = object.as_os_str().to_os_string();
    os.push(".forge-linked-drop");
    PathBuf::from(os)
}

pub(crate) fn cache_linked_drop_path(object: &Path) -> PathBuf { object.with_extension("linked-drop") }

pub(crate) fn encode_linked_drop(names: &[String]) -> Vec<u8> {
    let cap = LINKED_DROP_MAGIC.len() + names.iter().map(|n| n.len() + 1).sum::<usize>();
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(LINKED_DROP_MAGIC);
    for name in names { out.extend_from_slice(name.as_bytes()); out.push(b'\n'); }
    out
}

pub(crate) fn write_linked_drop_bytes(path: &Path, payload: &[u8]) -> Result<(), String> {
    if payload.len() <= LINKED_DROP_MAGIC.len() { let _ = std::fs::remove_file(path); return Ok(()); }
    std::fs::write(path, payload).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

pub(crate) fn cache_put_linked_drop(path: &Path, payload: &[u8]) -> bool {
    path.parent().is_some_and(|dir| std::fs::create_dir_all(dir).is_ok()) && store_object(path, payload).is_ok()
}

fn read_checked_blob(path: &Path) -> Option<Vec<u8>> {
    let mut bytes = std::fs::read(path).ok()?;
    let len = bytes.len().checked_sub(32)?;
    let (payload, digest) = bytes.split_at(len);
    (blake3::hash(payload).as_bytes() == digest).then(|| { bytes.truncate(len); bytes })
}

pub(crate) fn cache_get_linked_drop(path: &Path) -> Option<Vec<u8>> {
    read_checked_blob(path).filter(|b| b.starts_with(LINKED_DROP_MAGIC))
}

fn parse_linked_drop(bytes: &[u8]) -> Option<Vec<String>> {
    let text = std::str::from_utf8(bytes.strip_prefix(LINKED_DROP_MAGIC)?).ok()?;
    Some(text.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect())
}

fn read_linked_drop_sidecars(
    sess: &rustc_session::Session, compiled_modules: &rustc_codegen_ssa::CompiledModules,
) -> (rustc_hash::FxHashSet<String>, Vec<(PathBuf, PathBuf)>) {
    let (mut dropped, mut sidecars) = (rustc_hash::FxHashSet::default(), Vec::new());
    for m in compiled_modules.modules.iter().chain(compiled_modules.allocator_module.iter()) {
        let Some(obj_path) = m.object.as_deref() else { continue };
        let drop_path = linked_drop_path(obj_path);
        match std::fs::read(&drop_path) {
            Ok(bytes) => {
                let Some(names) = parse_linked_drop(&bytes) else {
                    sess.dcx().fatal(format!("rustc_codegen_forge: corrupt linked-symbol drop sidecar {}", drop_path.display()));
                };
                dropped.extend(names);
                sidecars.push((obj_path.to_path_buf(), drop_path));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => sess.dcx().fatal(format!("rustc_codegen_forge: cannot read {}: {e}", drop_path.display())),
        }
    }
    (dropped, sidecars)
}

/// Applies `.forge-linked-drop` sidecars and `FORGE_DYLIB_EXPORTS` filtering before `link_binary`.
pub(crate) fn filter_dylib_link_exports(
    sess: &rustc_session::Session,
    info: &mut rustc_codegen_ssa::CrateInfo,
    compiled_modules: &rustc_codegen_ssa::CompiledModules,
) -> Vec<(PathBuf, PathBuf)> {
    if info.crate_types != [CrateType::Dylib] {
        return Vec::new();
    }
    let darwin = sess.target.is_like_darwin;
    let (dropped_linked, drop_sidecars) = read_linked_drop_sidecars(sess, compiled_modules);
    if !dropped_linked.is_empty()
        && let Some(syms) = info.linked_symbols.get_mut(&CrateType::Dylib)
    {
        syms.retain(|(name, _)| !dropped_linked.contains(crate::canonical_symbol_name_for_target(name, darwin)));
    }
    if !dylib_enabled() {
        return drop_sidecars;
    }
    let filter = match DylibExportFilter::from_env() {
        Ok(Some(f)) => f,
        Ok(None) => return drop_sidecars,
        Err(e) => sess.dcx().fatal(e),
    };
    let mut matched = vec![false; filter.patterns.len()];
    if let Some(syms) = info.exported_symbols.get_mut(&CrateType::Dylib) {
        syms.retain(|e| filter.match_exported_symbol(e, darwin, Some(&mut matched)));
    }
    for (pattern, &hit) in filter.patterns.iter().zip(&matched) {
        if !hit {
            sess.dcx().warn(format!(
                "FORGE_DYLIB_EXPORTS: pattern `{pattern}` matched no exported symbols in crate `{}` \
                 (FORGE_DYLIB_EXPORTS uses canonical symbol names without a Mach-O leading `_`)",
                info.local_crate_name,
            ));
        }
    }
    drop_sidecars
}

/// `FORGE_LTO=auto`, what `forge` sets for a release build whose profile
/// does not ask for LTO: the mode is on for executables, not for test
/// harnesses (a package can have dozens, each one the whole program
/// again), and an executable that cannot use it is built without a word.
/// Only for the targets where the mode is measured and tested
/// ([`auto_target`]); elsewhere `FORGE_LTO=1` asks for it.
pub(crate) fn auto() -> bool {
    std::env::var("FORGE_LTO").is_ok_and(|v| v == "auto")
}

/// Targets supported by automatic release whole-program compilation.
fn auto_target(target: &rustc_target::spec::Target) -> bool {
    deferred_target(target) || target.arch == rustc_target::spec::Arch::Wasm32
}

/// Targets where the frontend can also defer native rlib code generation.
fn deferred_target(target: &rustc_target::spec::Target) -> bool {
    use rustc_abi::Endian;
    use rustc_target::spec::{Arch, Env, Os};
    target.is_like_darwin
        || crate::is_win64(target)
        || (matches!(target.os, Os::Linux)
            && matches!(target.env, Env::Gnu | Env::Musl)
            && matches!(target.arch, Arch::AArch64 | Arch::X86_64)
            && target.pointer_width == 64
            && target.options.endian == Endian::Little)
}

fn sidecar(rlib: &Path) -> PathBuf {
    rlib.with_extension("forge-lto")
}

/// The role of this crate's (whole-crate) module.
pub(crate) fn role(tcx: TyCtxt<'_>) -> Role {
    let types = tcx.crate_types();
    // A library: an rlib, alone or with the other forms cargo's
    // `crate-type` asks of the same compilation (`["staticlib", "rlib"]`,
    // `["cdylib", "rlib"]`: one object for all of them). What a Rust
    // dependent links is the rlib, and the module goes next to it.
    let library = types.contains(&CrateType::Rlib) && !types.contains(&CrateType::Executable);
    if library {
        let name = tcx.crate_name(LOCAL_CRATE);
        // A module left by an earlier build must not outlive this rlib.
        if let rustc_session::config::OutFileName::Real(p) =
            rustc_session::output::filename_for_input(tcx.sess, CrateType::Rlib, name, tcx.output_filenames(()))
        {
            let _ = std::fs::remove_file(sidecar(&p));
        }
    }
    let bitcode_lib = library && bitcode_requested(tcx.sess);
    let asked = enabled() || cli_requested(tcx.sess) || bitcode_lib;
    if !asked
        || (!bitcode_lib && tcx.sess.opts.optimize == rustc_session::config::OptLevel::No)
        || tcx.sess.opts.incremental.is_some()
    {
        return Role::None;
    }
    if auto() && !auto_target(&tcx.sess.target) {
        return Role::None;
    }
    if library {
        if tcx.is_compiler_builtins(LOCAL_CRATE) || rustc_attr_ir::find_attr!(tcx, crate, NoBuiltins) {
            return Role::None;
        }
        let name = tcx.crate_name(LOCAL_CRATE);
        let out = rustc_session::output::filename_for_input(tcx.sess, CrateType::Rlib, name, tcx.output_filenames(()));
        return match out {
            rustc_session::config::OutFileName::Real(p) => {
                if deferred_library(tcx) {
                    let name = format!("{}_{:x}", tcx.crate_name(LOCAL_CRATE), tcx.stable_crate_id(LOCAL_CRATE).as_u64());
                    *STUB.lock().unwrap() = Some(stub_marker(&name));
                }
                Role::Write(sidecar(&p))
            }
            _ => Role::None,
        };
    }
    let dylib = types == [CrateType::Dylib] && dylib_enabled();
    let drops_upstream = drops_upstream_objects(tcx.sess);
    // A WebAssembly `cdylib` (a module whose exports JavaScript or a host
    // calls) is a whole program under the contract of its exports. A native
    // `cdylib` only enters whole-program LTO when rustc drops upstream Rust
    // objects and `symbols.o` (fat LTO, or thin LTO without
    // `-C linker-plugin-lto`).
    let wasm = tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
    let cdylib = types == [CrateType::Cdylib] && (wasm || drops_upstream);
    let native_cdylib_cli_lto = cdylib && !wasm;
    // A `staticlib` when rustc drops upstream Rust objects (fat LTO, or thin
    // LTO without `-C linker-plugin-lto`): rustc bundles no Rust object of an
    // rlib into the archive, so the whole-program step is what puts the
    // dependencies' code in the crate's own object.
    let staticlib = types == [CrateType::StaticLib] && drops_upstream;
    if !dylib && !cdylib && !staticlib && (types != [CrateType::Executable] || (auto() && tcx.sess.opts.test)) {
        return Role::None;
    }
    let crate_type = if dylib { CrateType::Dylib } else if cdylib { CrateType::Cdylib } else if staticlib { CrateType::StaticLib } else { CrateType::Executable };
    use rustc_middle::middle::dependency_format::Linkage;
    let formats = tcx.dependency_formats(());
    let Some(list) = formats.get(&crate_type) else { return Role::None };
    let mut deps = Vec::new();
    let mut helpers = Vec::new();
    let mut boundary_refs = Vec::new();
    let mut opaque_crates = 0usize;
    let allow_helpers = tcx.sess.target.os == rustc_target::spec::Os::Linux
        && tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
        && tcx.sess.opts.output_types.should_link()
        && !tcx.sess.opts.output_types.contains_key(&rustc_session::config::OutputType::Object)
        && drops_upstream_objects(tcx.sess);
    let sysroot_libs = tcx.sess.opts.sysroot.path().join("lib").join("rustlib");
    let mut keep_opaque = |cnum, rlib: &Path, fatal_reason: &str, log_reason: &str, fallback_msg: String| -> Result<(), Role> {
        if native_cdylib_cli_lto {
            tcx.dcx().fatal(native_cdylib_unmerged_error(&format!("crate `{}` ({fatal_reason})", tcx.crate_name(cnum))));
        }
        match scan_opaque_rlib_refs(rlib, &tcx.sess.target) {
            Ok(refs) => {
                if forge_ir::time::enabled() {
                    forge_ir::time::print(format_args!(
                        "LTO: keeping crate `{}` opaque ({log_reason}; {} boundary refs)",
                        tcx.crate_name(cnum),
                        refs.len()
                    ));
                }
                boundary_refs.extend(refs);
                opaque_crates += 1;
                Ok(())
            }
            Err(()) => Err(note(tcx, &fallback_msg)),
        }
    };
    for &cnum in tcx.crates(()) {
        match list.get(cnum) {
            Some(Linkage::Static) => {}
            Some(Linkage::NotLinked) | None => continue,
            Some(Linkage::Dynamic | Linkage::IncludedFromDylib) if dylib => continue,
            Some(_) => return note(tcx, "a dependency is linked dynamically"),
        }
        let src = tcx.used_crate_source(cnum);
        let Some(rlib) = src.rlib.as_ref() else { continue };
        let ir = sidecar(rlib);
        if ir.is_file() {
            if cli_requested(tcx.sess) {
                match assembly_helper(rlib, &ir, allow_helpers) {
                    Ok(Some(bytes)) => {
                        helpers.push(AssemblyHelper { module: ir.clone(), bytes });
                        deps.push(ir);
                    }
                    Ok(None) => deps.push(ir),
                    Err(()) => {
                        if let Err(r) = keep_opaque(
                            cnum, rlib, "contains unmergeable assembly", "assembly",
                            format!("crate `{}` has assembly", tcx.crate_name(cnum)),
                        ) {
                            return r;
                        }
                    }
                }
            } else {
                deps.push(ir);
            }
        } else if !(rlib.starts_with(&sysroot_libs) || tcx.is_compiler_builtins(cnum))
            && let Err(r) = keep_opaque(
                cnum, rlib, "missing Forge LTO IR", "no Forge IR",
                format!("crate `{}` has no Forge IR", tcx.crate_name(cnum)),
            )
        {
            return r;
        }
    }
    deps.sort();
    helpers.sort_unstable_by(|a, b| a.module.cmp(&b.module));
    if deps.is_empty() { return Role::None; }
    if dylib || cdylib {
        // Statics keep their linkage: the export contract names data too,
        // and a dylib's import cells are not this step's to fold.
        let filter = if dylib {
            match DylibExportFilter::from_env() {
                Ok(f) => f,
                Err(e) => tcx.dcx().fatal(e),
            }
        } else {
            None
        };
        let mut exports = dylib_exports(tcx, crate_type, filter.as_ref());
        if opaque_crates > 0 {
            exports = exports.with_opaque_boundary(boundary_refs);
        }
        return Role::Link { paths: deps, helpers, localize_statics: false, exports: Some(exports), opaque_crates, is_dylib: dylib };
    }
    let localize_statics = crate::is_win64(&tcx.sess.target)
        && tcx.sess.opts.debuginfo == rustc_session::config::DebugInfo::None
        && tcx.sess.opts.cg.link_dead_code != Some(true)
        && !tcx.sess.opts.unstable_opts.export_executable_symbols
        && tcx.sess.opts.cg.link_args.is_empty();
    let exports = (!boundary_refs.is_empty()).then(|| Exports::opaque_boundary(boundary_refs));
    Role::Link { paths: deps, helpers, localize_statics, exports, opaque_crates, is_dylib: false }
}

// ---- deferred libraries (rlibs without native code) ----

static STUB: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

use crate::backend::{deferred_symbol, DEFERRED_SYMBOL_PREFIX};

fn stub_marker(name: &str) -> String {
    format!("{DEFERRED_SYMBOL_PREFIX}{name}")
}

/// See [`STUB`].
pub(crate) fn stub() -> Option<String> {
    STUB.lock().unwrap().clone()
}

fn deferred_mode_allows(lto: Option<&str>, lazy_libs: Option<&str>) -> bool {
    let is_auto = lto == Some("auto");
    let is_enabled = lto.is_some_and(|v| !matches!(v, "" | "0" | "local"));
    (is_auto && lazy_libs != Some("0")) || (is_enabled && lazy_libs == Some("1"))
}

fn deferred_library(tcx: TyCtxt<'_>) -> bool {
    use rustc_session::config::OutputType;
    let lto_env = std::env::var("FORGE_LTO").ok();
    let lazy_env = std::env::var("FORGE_LAZY_LIBS").ok();
    deferred_mode_allows(lto_env.as_deref(), lazy_env.as_deref())
        && deferred_target(&tcx.sess.target)
        && std::env::var_os("__FORGE_LAZY_LIB").is_some()
        && !tcx.sess.opts.cg.save_temps
        && tcx.crate_types() == [CrateType::Rlib]
        && tcx.sess.opts.optimize != rustc_session::config::OptLevel::No
        && tcx.sess.opts.output_types.keys().all(|t| matches!(t, OutputType::Exe | OutputType::Metadata | OutputType::DepInfo))
}

/// Empty identity denotes the old header, in which only the stub's crate
/// name and stable id were recorded in the archive.
fn deferred_identity(path: &Path) -> Option<String> {
    use std::io::{BufRead, Read};
    let mut line = String::new();
    std::io::BufReader::new(std::fs::File::open(path).ok()?).take(1024).read_line(&mut line).ok()?;
    parse_header(line.strip_suffix('\n')?)?.deferred.map(str::to_owned)
}

struct Header<'a> {
    private: usize,
    asm: usize,
    level: u8,
    opt_size: ir::OptSize,
    // Some("") denotes a deferred sidecar predating content identities.
    deferred: Option<&'a str>,
    target: Option<&'a str>,
}

fn format_opt_level(level: u8, opt_size: ir::OptSize) -> &'static str {
    match opt_size {
        ir::OptSize::Size => {
            debug_assert_eq!(level, 2, "size opt-level expects base level 2, got {level}");
            "s"
        }
        ir::OptSize::MinSize => {
            debug_assert_eq!(level, 2, "minsize opt-level expects base level 2, got {level}");
            "z"
        }
        ir::OptSize::None => match level {
            0 => "0",
            1 => "1",
            2 => "2",
            _ => "3",
        },
    }
}

fn parse_header(line: &str) -> Option<Header<'_>> {
    let rest = line.strip_prefix(MAGIC_WIRE)?;
    let mut fields = rest.strip_prefix(' ')?.split_ascii_whitespace();
    let private = fields.next()?.parse().ok()?;
    let asm = fields.next()?.parse().ok()?;
    let (level, opt_size) = match fields.next()? {
        "s" => (2, ir::OptSize::Size),
        "z" => (2, ir::OptSize::MinSize),
        s => (s.parse::<u8>().ok().filter(|&n| n <= 3)?, ir::OptSize::None),
    };
    let (deferred, target) = match fields.next() {
        None | Some("0") => (None, None),
        Some("1") => {
            let field = fields.next();
            let (id, target) = if let Some(id) = field.and_then(|s| s.strip_prefix("id=")) {
                if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) { return None; }
                (id, Some(fields.next()?))
            } else {
                ("", field)
            };
            let target = match target {
                Some(t) => Some(t.strip_prefix("target=").filter(|t| !t.is_empty() && !t.contains('='))?),
                None => None,
            };
            (Some(id), target)
        }
        _ => return None,
    };
    if fields.next().is_some() { return None; }
    Some(Header { private, asm, level, opt_size, deferred, target })
}

// The rlib's symbol table selects the sidecar generation required by this
// rustc invocation. Keep it through prefetch, native fallback and cache hits:
// the target directory can receive another complete sidecar in the meantime.
static ARCHIVE_IDS: std::sync::OnceLock<rustc_hash::FxHashMap<PathBuf, String>> = std::sync::OnceLock::new();

fn archive_id(path: &Path) -> Option<&str> {
    ARCHIVE_IDS.get()?.get(path).map(String::as_str)
}

/// The dependencies this crate links statically whose rlibs carry no
/// native code: (crate name, module). Empty for a crate that links
/// nothing (an rlib).
pub(crate) fn deferred_deps(tcx: TyCtxt<'_>) -> Vec<(String, PathBuf)> {
    use rustc_middle::middle::dependency_format::Linkage;
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    if !deferred_target(&tcx.sess.target) || !tcx.sess.opts.output_types.should_link() || tcx.crate_types() == [CrateType::Rlib] {
        return out;
    }
    let mut archive_ids = rustc_hash::FxHashMap::default();
    let formats = tcx.dependency_formats(());
    for ty in tcx.crate_types().iter().filter(|t| **t != CrateType::Rlib) {
        let Some(list) = formats.get(ty) else { continue };
        for &cnum in tcx.crates(()) {
            if !matches!(list.get(cnum), Some(Linkage::Static)) {
                continue;
            }
            let src = tcx.used_crate_source(cnum);
            let Some(rlib) = src.rlib.as_ref() else { continue };
            let ir = sidecar(rlib);
            if rlib.starts_with(tcx.sess.opts.sysroot.path()) || out.iter().any(|(_, p)| *p == ir) {
                continue;
            }
            let marker = stub_marker(&format!("{}_{:x}", tcx.crate_name(cnum), tcx.stable_crate_id(cnum).as_u64()));
            if let Some(actual) = deferred_symbol(rlib, Some(&marker)) {
                let Some(id) = deferred_identity(&ir).filter(|id| {
                    if id.is_empty() { actual == marker } else { actual == format!("{marker}_{id}") }
                }) else {
                    missing_native_code(tcx.sess, format!("{} requires a matching deferred module at {}", rlib.display(), ir.display()));
                };
                archive_ids.insert(ir.clone(), id);
                out.push((tcx.crate_name(cnum).to_string(), ir));
            }
        }
    }
    let _ = ARCHIVE_IDS.set(archive_ids);
    out.sort();
    out
}

/// Rustdoc links doctests outside the rustc wrapper. Notify the owning Forge
/// invocation directly so it can rebuild the producers with native code.
pub(crate) fn missing_native_code(sess: &rustc_session::Session, why: String) -> ! {
    use std::io::Write;
    if let Some(log) = std::env::var_os("__FORGE_SESSION")
        && let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(log) {
        let _ = f.write_all(b"repair\tdeferred library\n");
    }
    sess.dcx().fatal(why)
}

/// Compiles a deferred library sidecar into its native object at `out` (with lock-coordinated caching).
pub(crate) fn native_object(module: &Path, base: &crate::backend::CompileOptions, out: &Path, wait: bool, config: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    let scan = scan(module, true)?;
    let inline_policy = match scan.opt_size {
        ir::OptSize::None => crate::backend::InlinePolicy::Default,
        ir::OptSize::Size => crate::backend::InlinePolicy::Size,
        ir::OptSize::MinSize => crate::backend::InlinePolicy::MinSize,
    };
    let mut key = Key::new();
    key.field(scan.raw_bytes());
    key.field(base.triple.as_bytes());
    key.field(&[base.verify as u8, base.function_sections as u8, inline_policy as u8, base.static_reloc as u8, base.no_unique_section_names as u8, base.fold_identical as u8, base.relocatable_jump_tables as u8]);
    key_pgo_into(&base.pgo, &mut key);
    // The configuration includes the plugin identity and backend flags.
    // Outside the Forge driver no such identity is available.
    if let Some(id) = config {
        key.field(id.as_encoded_bytes());
    }
    let kept = module.with_extension(format!("forge-native-{}.o", key.hex()));
    let take = || config.is_some() && cache_get(&kept, out).is_some();
    if take() {
        return Ok(true);
    }
    // A lock that cannot be had (a filesystem without them) only costs
    // work done twice: the object is renamed into place whole.
    let lock = std::fs::File::options().create(true).truncate(false).write(true).open(module.with_extension("forge-native.lock")).ok();
    if let Some(l) = &lock {
        if wait {
            let _ = l.lock();
        } else if matches!(l.try_lock(), Err(std::fs::TryLockError::WouldBlock)) {
            return Ok(false);
        }
        if take() {
            return Ok(true);
        }
    }
    let target = scan.target.clone();
    let level = scan.level;
    let m = scan.into_module().map_err(|e| format!("{}: {e}", module.display()))?;
    let mut opts = base.clone();
    if let Some(target) = target {
        opts.triple = target;
    }
    opts.opt_level = match level {
        0 => crate::backend::OptLevel::O0,
        1 => crate::backend::OptLevel::O1,
        2 => crate::backend::OptLevel::O2,
        _ => crate::backend::OptLevel::O3,
    };
    opts.inline_policy = inline_policy;
    // What a library is compiled with (see `driver::compile_options`).
    opts.import_redirects = Vec::new();
    opts.system_alloc = None;
    opts.threads = 0;
    let bytes = crate::backend::compile_module(m, &opts).map_err(|e| format!("forge failed to compile {}: {e}", module.display()))?;
    std::fs::write(out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    if config.is_none() {
        return Ok(true);
    }
    // The objects of the module's earlier versions go; errors here are
    // not errors of the build.
    if let (Some(dir), Some(stem)) = (module.parent(), module.file_stem().and_then(|s| s.to_str())) {
        let prefix = format!("{stem}.forge-native-");
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if e.path() != kept && e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".o")) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
    }
    let _ = store_object(&kept, &bytes);
    drop(lock);
    Ok(true)
}

fn note(tcx: TyCtxt<'_>, why: &str) -> Role {
    if lenient() {
        return Role::None;
    }
    tcx.sess.dcx().warn(format!("FORGE_LTO: {why}: building without the whole-program step"));
    Role::None
}

/// Writes `module` (with the names of the functions only Rust code
/// references, and the ones assembly names) to `path`.
pub(crate) fn write(
    path: &Path,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
    level: u8,
    opt_size: ir::OptSize,
) -> Result<(), String> {
    write_as(path, module, private, asm_syms, level, opt_size, None).map(drop)
}

fn module_identity_bin<'a>(
    header: &str,
    target: &str,
    names: impl Iterator<Item = &'a [u8]>,
    payload: &[u8],
) -> String {
    use std::fmt::Write as _;
    let mut h = blake3::Hasher::new();
    let mut feed = |data: &[u8]| {
        h.update(&(data.len() as u64).to_le_bytes());
        h.update(data);
    };
    feed(header.as_bytes());
    feed(target.as_bytes());
    for name in names {
        feed(name);
    }
    feed(payload);
    let digest = h.finalize();
    let mut hex = String::with_capacity(32);
    for b in &digest.as_bytes()[..16] {
        write!(hex, "{b:02x}").unwrap();
    }
    hex
}

/// Return the identity to include in the archive symbol. The header also
/// records the producer's target for native fallback.
pub(crate) fn write_as(
    path: &Path,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
    level: u8,
    opt_size: ir::OptSize,
    deferred_target: Option<&str>,
) -> Result<String, String> {
    write_as_with_digest(path, module, private, asm_syms, level, opt_size, deferred_target, false).map(|(id, _)| id)
}

fn blake3_two_slices(a: &[u8], b: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(a);
    hasher.update(b);
    *hasher.finalize().as_bytes()
}

/// Like [`write_as`], optionally computing the on-disk BLAKE3 digest in memory
/// so the library cache can publish without re-reading the written sidecar.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_as_with_digest(
    path: &Path,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
    level: u8,
    opt_size: ir::OptSize,
    deferred_target: Option<&str>,
    compute_digest: bool,
) -> Result<(String, Option<[u8; 32]>), String> {
    use std::fmt::Write as _;
    use std::io::Write as _;
    let level_tag = format_opt_level(level, opt_size);
    let mut id = String::new();
    let tmp = path.with_extension(format!("forge-lto.tmp{}", std::process::id()));
    let payload = forge_ir::sidecar::encode_wire_module(module)
        .map_err(|e| format!("cannot encode {}: {e}", path.display()))?;
    let mut framed = Vec::new();
    forge_ir::sidecar::append_binary_body(&mut framed, &payload)
        .map_err(|e| format!("cannot compress {}: {e}", path.display()))?;
    drop(payload);
    let mut header = format!("{MAGIC_WIRE} {} {} {level_tag}", private.len(), asm_syms.len());
    if let Some(target) = deferred_target {
        id = module_identity_bin(
            &header,
            target,
            private.iter().chain(asm_syms).map(|s| s.as_bytes()),
            &framed,
        );
        write!(header, " 1 id={id} target={target}").unwrap();
    }
    header.push('\n');
    let extra_name_bytes: usize = private.iter().chain(asm_syms).map(|n| n.len() + 1).sum();
    header.reserve(extra_name_bytes);
    for n in private.iter().chain(asm_syms) {
        header.push_str(n);
        header.push('\n');
    }
    let digest = if compute_digest && header.len().saturating_add(framed.len()) <= library::MAX_RECORD {
        Some(blake3_two_slices(header.as_bytes(), &framed))
    } else {
        None
    };
    let save = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(header.as_bytes())?;
        f.write_all(&framed)?;
        std::fs::rename(&tmp, path)
    };
    if let Err(e) = save() {
        let _ = std::fs::remove_file(tmp);
        return Err(format!("cannot write {}: {e}", path.display()));
    }
    Ok((id, digest))
}

pub(crate) struct Loaded {
    pub module: ir::Module,
    pub private: Vec<String>,
    pub asm_syms: Vec<String>,
    /// The crate's optimization level (1 to 3).
    pub level: u8,
    /// The crate's size optimization level (`None`, `Size` for `-Os`, `MinSize` for `-Oz`).
    pub opt_size: ir::OptSize,
}

// ---- dependency sidecar scanning and prefetch ----

struct Sym { hash: u64, own: bool, root: bool }

struct FuncItem {
    sym: u32,
    refs: Vec<u32>,
}

struct Scan {
    bytes: Vec<u8>,
    /// Where the wire payload (`[index_len][BinIndex][bodies]`) begins in `bytes`.
    body_start: usize,
    /// Where the concatenated body bytes begin in `bytes` (set when `index` is `Some`).
    bodies_offset: usize,
    index: Option<Box<forge_ir::sidecar::BinIndex>>,
    private: Vec<String>,
    asm_syms: Vec<String>,
    level: u8,
    opt_size: ir::OptSize,
    target: Option<String>,
    syms: Vec<Sym>,
    funcs: Vec<FuncItem>,
    /// The data objects defined here: the symbol, what its relocations name.
    datas: Vec<(u32, Vec<u32>)>,
}

impl Scan {
    fn raw_bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn raw_len(&self) -> usize {
        self.bytes.len()
    }

    fn into_module(self) -> Result<ir::Module, String> {
        self.into_module_inner(true)
    }

    pub(super) fn into_module_for_merge(self) -> Result<ir::Module, String> {
        self.into_module_inner(false)
    }

    fn into_module_inner(self, rebuild_indices: bool) -> Result<ir::Module, String> {
        let (index, raw_bodies) = match self.index {
            Some(index) => (*index, self.bytes.get(self.bodies_offset..).ok_or_else(|| "truncated binary LTO module".to_string())?),
            None => forge_ir::sidecar::decode_wire_index(&self.bytes[self.body_start..]).map_err(|e| e.to_string())?,
        };
        forge_ir::sidecar::decode_wire_indexed_module(index, raw_bodies, None, rebuild_indices).map_err(|e| e.to_string())
    }
}

#[inline]
fn name_hash(name: &str) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write(name.as_bytes());
    h.finish()
}

fn is_mangled(name: &str) -> bool {
    name.starts_with("_R") || name.starts_with("_ZN")
}

fn intern<'a>(table: &mut rustc_hash::FxHashMap<&'a str, u32>, syms: &mut Vec<Sym>, name: &'a str) -> u32 {
    *table.entry(name).or_insert_with(|| {
        syms.push(Sym { hash: name_hash(name), own: false, root: false });
        syms.len() as u32 - 1
    })
}

fn name_count(private: usize, asm: usize, remaining_bytes: usize) -> Option<usize> {
    // Each declared name needs at least its newline.
    private.checked_add(asm).filter(|&count| count <= remaining_bytes)
}

fn scan(path: &Path, eager: bool) -> Result<Scan, String> {
    let (bytes, _) = read_bytes(path, false)?;
    scan_bytes_inner(path, bytes, eager, true)
}

/// The key describes exactly the bytes passed to the scanner, including
/// when another compiler replaces the path while we are reading it.
fn read_bytes(path: &Path, keyed: bool) -> Result<(Vec<u8>, Option<String>), String> {
    read_bytes_for(path, keyed, archive_id(path))
}

fn check_lto_magic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if !bytes.starts_with(b"forge-lto ") {
        return Err(format!("{}: not a Forge LTO module", path.display()));
    }
    Ok(())
}

fn verify_wire_deferred(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let bad = || format!("{}: invalid deferred Forge LTO header", path.display());
    let Some(nl) = bytes.iter().position(|&b| b == b'\n') else {
        return Ok(());
    };
    let Ok(header_str) = std::str::from_utf8(&bytes[..nl]) else {
        return Ok(());
    };
    let Some(h) = parse_header(header_str) else {
        return Ok(());
    };
    let Some(id) = h.deferred.filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let rest = &bytes[nl + 1..];
    let count = name_count(h.private, h.asm, rest.len()).ok_or_else(bad)?;
    let names_len = if count == 0 {
        0
    } else {
        let mut pos = 0usize;
        for _ in 0..count {
            let nl = rest[pos..].iter().position(|&b| b == b'\n').ok_or_else(bad)?;
            pos += nl + 1;
        }
        pos
    };
    let (names, payload) = rest.split_at(names_len);
    let name_slices = names.split(|&b| b == b'\n').take(count);
    let prefix = header_str.split_once(" 1 id=").ok_or_else(bad)?.0;
    let target = h.target.ok_or_else(bad)?;
    let expected = module_identity_bin(prefix, target, name_slices, payload);
    if id != expected {
        return Err(format!("{}: deferred module contents do not match the header", path.display()));
    }
    Ok(())
}

fn read_bytes_for(
    path: &Path,
    keyed: bool,
    expected: Option<&str>,
) -> Result<(Vec<u8>, Option<String>), String> {
    let err = |e| format!("cannot read {}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(err)?;
    let key = if keyed || expected.is_some() {
        let header = bytes.split(|&b| b == b'\n').next().unwrap_or_default();
        let id = std::str::from_utf8(header).ok().and_then(parse_header).and_then(|h| h.deferred);
        if expected.is_some() && id != expected {
            return Err(format!("{}: deferred module no longer matches its rlib", path.display()));
        }
        keyed.then(|| match id {
            Some(id) if !id.is_empty() => format!("deferred-{id}"),
            _ => file_key(&bytes),
        })
    } else { None };
    check_lto_magic(path, &bytes)?;
    verify_wire_deferred(path, &bytes)?;
    let bytes = forge_ir::sidecar::decode(bytes).map_err(err)?;
    Ok((bytes, key))
}

fn scan_bytes(path: &Path, bytes: Vec<u8>, eager: bool) -> Result<Scan, String> {
    scan_bytes_inner(path, bytes, eager, false)
}

fn scan_bytes_inner(
    path: &Path,
    bytes: Vec<u8>,
    eager: bool,
    wire_deferred_verified: bool,
) -> Result<Scan, String> {
    check_lto_magic(path, &bytes)?;
    let bad = || format!("{}: invalid Forge LTO module", path.display());
    let nl = bytes.iter().position(|&b| b == b'\n').ok_or_else(bad)?;
    let header_str = std::str::from_utf8(&bytes[..nl]).map_err(|_| bad())?;
    let Header { private: np, asm: na, level, opt_size, deferred, target } = parse_header(header_str).ok_or_else(bad)?;
    let mut pos = nl + 1;
    let count = name_count(np, na, bytes.len() - pos).ok_or_else(bad)?;
    let mut names = Vec::new();
    for _ in 0..count {
        let end = bytes[pos..].iter().position(|&b| b == b'\n').map(|n| pos + n).ok_or_else(bad)?;
        let name = std::str::from_utf8(&bytes[pos..end]).map_err(|_| bad())?;
        names.push(name.to_string());
        pos = end + 1;
    }
    let asm_syms = names.split_off(np);
    let private = names;
    let body_start = pos;
    if deferred.is_some_and(|s| !s.is_empty()) && !wire_deferred_verified {
        return Err(format!("{}: unverified deferred wire module", path.display()));
    }
    let target = target.map(str::to_owned);
    if eager {
        return Ok(Scan {
            bytes,
            body_start,
            bodies_offset: 0,
            index: None,
            private,
            asm_syms,
            level,
            opt_size,
            target,
            syms: Vec::new(),
            funcs: Vec::new(),
            datas: Vec::new(),
        });
    }
    let (index, raw_bodies) = forge_ir::sidecar::decode_wire_index(&bytes[body_start..])
        .map_err(|e| format!("{}: cannot decode Forge LTO index: {e}", path.display()))?;
    let bodies_offset = bytes.len() - raw_bodies.len();
    let internal: rustc_hash::FxHashSet<&str> = private.iter().map(|n| n.as_str()).collect();
    let mut table: rustc_hash::FxHashMap<&str, u32> = Default::default();
    let mut syms: Vec<Sym> = Vec::with_capacity(index.decls.funcs.len() + index.decls.datas.len());
    let mut func_sym: Vec<u32> = Vec::with_capacity(index.decls.funcs.len());
    for d in &index.decls.funcs {
        let id = intern(&mut table, &mut syms, &d.name);
        syms[id as usize].own = d.linkage == ir::Linkage::Local && !is_mangled(&d.name);
        func_sym.push(id);
    }
    let mut data_sym: Vec<u32> = Vec::with_capacity(index.decls.datas.len());
    let mut datas = Vec::new();
    for d in &index.decls.datas {
        let id = intern(&mut table, &mut syms, &d.name);
        let s = &mut syms[id as usize];
        s.own = d.linkage == ir::Linkage::Local;
        s.root |= d.linkage.is_definition() && d.is_root();
        data_sym.push(id);
    }
    for (di, d) in index.decls.datas.iter().enumerate() {
        if d.linkage.is_definition() {
            let refs = d.relocs.iter().map(|r| match r.target {
                ir::Symbol::Func(f) => func_sym.get(f.index()).copied().ok_or_else(bad),
                ir::Symbol::Data(da) => data_sym.get(da.index()).copied().ok_or_else(bad),
            }).collect::<Result<_, _>>()?;
            datas.push((data_sym[di], refs));
        }
    }
    let mut funcs = Vec::with_capacity(index.funcs.len());
    for entry in &index.funcs {
        let fi = entry.id.index();
        let d = index.decls.funcs.get(fi).ok_or_else(bad)?;
        let sid = func_sym[fi];
        let s = &mut syms[sid as usize];
        s.root |= match d.linkage {
            ir::Linkage::Local => false,
            ir::Linkage::Hidden | ir::Linkage::Export => !internal.contains(d.name.as_str()),
            _ => true,
        };
        let mut refs = Vec::with_capacity(entry.func_refs.len() + entry.data_refs.len());
        for &fr in &entry.func_refs {
            refs.push(*func_sym.get(fr.index()).ok_or_else(bad)?);
        }
        for &dr in &entry.data_refs {
            refs.push(*data_sym.get(dr.index()).ok_or_else(bad)?);
        }
        funcs.push(FuncItem { sym: sid, refs });
    }
    if let Some(p) = index.decls.personality {
        let sid = *func_sym.get(p.index()).ok_or_else(bad)?;
        syms[sid as usize].root = true;
    }
    for name in &asm_syms {
        let id = intern(&mut table, &mut syms, name);
        syms[id as usize].root = true;
    }
    Ok(Scan {
        bytes,
        body_start,
        bodies_offset,
        index: Some(Box::new(index)),
        private,
        asm_syms,
        level,
        opt_size,
        target,
        syms,
        funcs,
        datas,
    })
}

/// The modules of a program's dependencies, scanned.
pub(crate) struct Scans {
    files: Vec<Scan>,
    /// Per file and symbol, its node.
    nodes: Vec<Vec<u32>>,
    /// The node of a name that is not a module's own.
    by_name: rustc_hash::FxHashMap<u64, u32>,
    /// Per node: the functions (file, index) and data objects that define it.
    defs: Vec<SmallVec<[(u32, u32, bool); 1]>>,
    roots: Vec<u32>,
}

use smallvec::SmallVec;

/// `f(index, item)` for every item, on the threads this rustc was given
/// (`ir::threads`), the results in the order of the items (`None`: `f`
/// panicked). The items are the dependencies' modules, one file each: a
/// thread per file was three times 370 threads for carnet's bench, each one
/// new to the allocator.
fn par_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(usize, T) -> R + Sync) -> Vec<Option<R>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let n = items.len();
    let items: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let out: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            let Some(item) = items[k].lock().unwrap().take() else { continue };
            if let Ok(r) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(k, item))) {
                *out[k].lock().unwrap() = Some(r);
            }
        }
    };
    ir::threads::run(n, work);
    out.into_iter().map(|m| m.into_inner().ok().flatten()).collect()
}

fn make_scans(files: Vec<Scan>) -> Scans {
    let mut by_name: rustc_hash::FxHashMap<u64, u32> = Default::default();
    let mut nodes: Vec<Vec<u32>> = Vec::with_capacity(files.len());
    let mut n = 0u32;
    let mut roots = Vec::new();
    for f in &files {
        let mut of = Vec::with_capacity(f.syms.len());
        for s in &f.syms {
            let id = if s.own {
                n += 1;
                n - 1
            } else {
                *by_name.entry(s.hash).or_insert_with(|| {
                    n += 1;
                    n - 1
                })
            };
            if s.root {
                roots.push(id);
            }
            of.push(id);
        }
        nodes.push(of);
    }
    let mut defs: Vec<SmallVec<[(u32, u32, bool); 1]>> = vec![SmallVec::new(); n as usize];
    for (fi, f) in files.iter().enumerate() {
        for (k, item) in f.funcs.iter().enumerate() {
            defs[nodes[fi][item.sym as usize] as usize].push((fi as u32, k as u32, true));
        }
        for (k, (sym, _)) in f.datas.iter().enumerate() {
            defs[nodes[fi][*sym as usize] as usize].push((fi as u32, k as u32, false));
        }
    }
    Scans { files, nodes, by_name, defs, roots }
}

impl Scans {
    /// The nodes the program reaches: from the roots of the modules and
    /// from `own`, the names the executable's own module declares.
    fn live(&self, own: &mut dyn Iterator<Item = &str>) -> Vec<bool> {
        let mut live = vec![false; self.defs.len()];
        let mut work: Vec<u32> = Vec::new();
        for &r in &self.roots {
            if !std::mem::replace(&mut live[r as usize], true) {
                work.push(r);
            }
        }
        for name in own {
            if let Some(&r) = self.by_name.get(&name_hash(name))
                && !std::mem::replace(&mut live[r as usize], true)
            {
                work.push(r);
            }
        }
        while let Some(x) = work.pop() {
            for &(fi, k, func) in &self.defs[x as usize] {
                let f = &self.files[fi as usize];
                let refs = if func { &f.funcs[k as usize].refs } else { &f.datas[k as usize].1 };
                for &r in refs {
                    let y = self.nodes[fi as usize][r as usize];
                    if !std::mem::replace(&mut live[y as usize], true) {
                        work.push(y);
                    }
                }
            }
        }
        live
    }

    fn load(self, own: &[&str], snapshot: Option<pruned::Location>) -> Result<Vec<Loaded>, String> {
        let live = Some(self.live(&mut own.iter().copied()));
        self.parse(live, snapshot.map(|s| (s, pruned::root_key(own))))
    }

    fn parse(self, live: Option<Vec<bool>>, snapshot: Option<(pruned::Location, [u8; 32])>) -> Result<Vec<Loaded>, String> {
        let (live, nodes) = (&live, &self.nodes);
        let stream = snapshot.and_then(|(loc, roots)| loc.begin(roots, self.files.len()));
        let modules = par_map(self.files, |fi, f| {
            let dead = |item: &FuncItem| live.as_ref().is_some_and(|l| !l[nodes[fi][item.sym as usize] as usize]);
            let Scan { bytes, body_start, bodies_offset, index, private, asm_syms, level, opt_size, funcs, .. } = f;
            let res: Result<Loaded, String> = (|| {
                let (idx, raw_bodies) = match index {
                    Some(idx) => (*idx, bytes.get(bodies_offset..).ok_or_else(|| "truncated binary LTO module".to_string())?),
                    None => forge_ir::sidecar::decode_wire_index(&bytes[body_start..]).map_err(|e| format!("a Forge LTO module: {e}"))?,
                };
                let keep: Vec<bool> = if live.is_some() && funcs.len() == idx.funcs.len() {
                    funcs.iter().map(|item| !dead(item)).collect()
                } else {
                    vec![true; idx.funcs.len()]
                };
                if let Some(stream) = &stream {
                    let block = stream.packer().block_wire(&private, &asm_syms, level, opt_size, &idx.decls, &idx.funcs, raw_bodies, &keep);
                    stream.push(fi, block);
                }
                let module = forge_ir::sidecar::decode_wire_indexed_module(idx, raw_bodies, Some(&keep), false)
                    .map_err(|e| format!("a Forge LTO module: {e}"))?;
                Ok(Loaded { module, private, asm_syms, level, opt_size })
            })();
            if res.is_err()
                && let Some(stream) = &stream
            {
                stream.abort();
            }
            res
        }).into_iter().map(|r| r.unwrap_or_else(|| Err("reading a Forge LTO module panicked".into())))
            .collect::<Result<Vec<_>, String>>()?;
        if let Some(stream) = stream {
            stream.finish();
        }
        Ok(modules)
    }
}

/// The dependencies' modules, as the prefetch thread leaves them.
enum Deps {
    /// Parsed, every body.
    Parsed(Vec<Loaded>),
    /// Scanned: parsed once the executable's own module says what it
    /// reaches.
    Scanned(Scans),
}

/// Up to this much text, the modules are parsed whole by the prefetch
/// thread: that is hidden behind rustc's work on the executable's own
/// code (on synbench, 105 ms of reading behind 110 ms of mono item
/// collection), where parsing what is reached afterwards is not (half of
/// those 105 ms). Above, there is more to skip than that work hides
/// (carnet's perf bench: 636 MB, two thirds of it not reached).
const EAGER_MAX: u64 = 64 << 20;

/// Reads the modules at `paths` for [`prefetch`].
fn fetch(paths: &[PathBuf], keyed: bool, eager_max: u64) -> Result<(Option<String>, Deps), String> {
    let read = par_map(paths.iter().collect(), |_, path| read_bytes(path, keyed));
    let mut inputs = Vec::with_capacity(paths.len());
    let mut size = 0u64;
    let mut keys = Key::new();
    keys.field(MAGIC_WIRE.as_bytes());
    for (path, input) in paths.iter().zip(read) {
        let (bytes, key) = input.ok_or("reading a Forge LTO module panicked")??;
        size = size.saturating_add(bytes.len() as u64);
        if let Some(key) = key { keys.field(key.as_bytes()); }
        inputs.push((path, bytes));
    }
    let eager = !crate::env_flag("FORGE_LTO_PRUNE") && size <= eager_max;
    let files = par_map(inputs, |_, (p, bytes)| scan_bytes_inner(p, bytes, eager, true))
        .into_iter().map(|r| r.unwrap_or_else(|| Err("scanning a Forge LTO module panicked".into())))
        .collect::<Result<_, _>>()?;
    let scans = make_scans(files);
    let deps = if eager { Deps::Parsed(scans.parse(None, None)?) } else { Deps::Scanned(scans) };
    Ok((keyed.then(|| keys.hex()), deps))
}

/// What the prefetch thread found.
struct Fetched {
    /// The key of the dependencies' modules, when the build has a cache.
    deps_key: Option<String>,
    inputs: Inputs,
}

enum Inputs {
    ObjectHint,
    Pruned(pruned::Snapshot),
    Fresh(Result<Deps, String>),
}

enum Fetch {
    Running(std::thread::JoinHandle<Fetched>),
    Done(Fetched),
    /// This rustc had no thread to spare: whoever needs the modules reads
    /// them.
    Deferred(Request),
}

/// What [`prefetch`] is asked for.
#[derive(Clone)]
struct Request {
    paths: Vec<PathBuf>,
    hint: String,
    program: String,
}

impl Request {
    fn fetch(self) -> Fetched {
        let Request { paths, hint, program } = self;
        let root = cache_root();
        if let Some(root) = &root {
            let object_hint = std::fs::read_to_string(hint_path(root, &hint)).ok();
            let selection = std::fs::read_to_string(pruned::Location::hint(root, &program)).ok();
            if (object_hint.is_some() || selection.is_some()) && let Some(key) = deps_key_of(&paths) {
                if object_hint.as_deref() == Some(&key) {
                    return Fetched { deps_key: Some(key), inputs: Inputs::ObjectHint };
                }
                if selection.as_deref() == Some(&key)
                    && let Some(snapshot) = pruned::Location::for_deps(&key).and_then(|loc| loc.read(paths.len()))
                {
                    return Fetched { deps_key: Some(key), inputs: Inputs::Pruned(snapshot) };
                }
            }
        }
        match fetch(&paths, root.is_some(), EAGER_MAX) {
            Ok((deps_key, deps)) => Fetched { deps_key, inputs: Inputs::Fresh(Ok(deps)) },
            Err(e) => Fetched { deps_key: None, inputs: Inputs::Fresh(Err(e)) },
        }
    }
}

impl Fetch {
    fn wait(self) -> Fetched {
        match self {
            Fetch::Running(h) => h.join().unwrap_or_else(|_| Fetched { deps_key: None, inputs: Inputs::Fresh(Err("reading a Forge LTO module panicked".into())) }),
            Fetch::Done(f) => f,
            Fetch::Deferred(request) => request.fetch(),
        }
    }
}

/// The executable across source edits, and its current source generation.
static PROGRAM: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static HINT: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(crate) fn hint() -> &'static str {
    HINT.get().map_or("none", |h| h.as_str())
}

static PREFETCH: std::sync::Mutex<Option<(Vec<PathBuf>, Fetch)>> = std::sync::Mutex::new(None);

/// Starts reading and scanning the modules at `paths` on another thread, while rustc
/// collects and lowers the executable's own code (see [`EAGER_MAX`]), if
/// it has a thread to spare (`ir::threads`). If not, [`take_or_read`] does it.
/// With a cache ([`cache_root`]) the thread also hashes the files: while
/// it scans them, or, when the last build of the same source (`hint`)
/// left its result in the cache, before, and then it only scans them if
/// they are not the ones that build read.
pub(crate) fn prefetch(paths: &[PathBuf], hint: String, program: String) {
    let _ = PROGRAM.set(program.clone());
    let _ = HINT.set(hint.clone());
    let request = Request { paths: paths.to_vec(), hint, program };
    let ahead = request.clone();
    let fetch = match ir::threads::try_spawn(|| ahead.fetch()) {
        Some(thread) => Fetch::Running(thread),
        None => Fetch::Deferred(request),
    };
    *PREFETCH.lock().unwrap() = Some((paths.to_vec(), fetch));
}

/// The modules at `paths` (scanned ahead when they are the same files),
/// with the bodies a program can reach whose own module declares the
/// names `own`.
pub(crate) fn take_or_read(paths: &[PathBuf], own: &mut dyn Iterator<Item = &str>) -> Result<(Vec<Loaded>, Option<String>), String> {
    let pending = PREFETCH.lock().unwrap().take();
    let prepared = pending.filter(|(p, _)| p == paths).map(|(_, f)| f.wait());
    let own: Vec<_> = own.collect();
    let (key, deps) = match prepared {
        Some(Fetched { deps_key, inputs: Inputs::Fresh(result) }) => (deps_key, result?),
        Some(Fetched { deps_key, inputs: Inputs::Pruned(snapshot) }) => {
            if snapshot.roots == pruned::root_key(&own) && let Some(loaded) = snapshot.parse(paths) {
                if forge_ir::time::enabled() { forge_ir::time::print(format_args!("reused pruned dependency modules")); }
                return Ok((loaded, deps_key));
            }
            drop(snapshot);
            fetch(paths, cache_root().is_some(), EAGER_MAX)?
        }
        _ => fetch(paths, cache_root().is_some(), 0)?,
    };
    let loaded = match deps {
        Deps::Parsed(loaded) => loaded,
        Deps::Scanned(scans) => {
            let large = scans.files.iter().map(|f| f.raw_len() as u64).sum::<u64>() > EAGER_MAX;
            let snapshot = key.as_deref().filter(|_| large).and_then(pruned::Location::for_deps);
            scans.load(&own, snapshot)?
        }
    };
    Ok((loaded, key))
}

// ---- whole-program LTO object cache ----

pub(crate) fn cache_root() -> Option<PathBuf> {
    static ROOT: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    ROOT.get_or_init(|| {
        let dir = std::env::var_os("__FORGE_LTO_CACHE").filter(|d| !d.is_empty())?;
        std::env::var_os("__FORGE_LTO_CACHE_ID")?;
        if std::env::vars_os().any(|(k, _)| k.to_str().is_none_or(|k| k.starts_with("FORGE_") && !is_known_forge_env(k))) {
            return None;
        }
        Some(PathBuf::from(dir))
    })
    .clone()
}

fn is_known_forge_env(name: &str) -> bool {
    const KNOWN: &[&str] = &[
        "FORGE_LTO", "FORGE_DYLIB_LTO", "FORGE_DYLIB_EXPORTS", "FORGE_LAZY_LIBS", "FORGE_TIME", "FORGE_STORE", "FORGE_STORE_NO_CLONE", "FORGE_STORE_LINK_MODE", "FORGE_STORE_VERIFY", "FORGE_STORE_INCREMENTAL", "FORGE_HOME", "FORGE_BACKEND",
        "FORGE_ALLOW_UNTRUSTED_BACKEND", "FORGE_CARGO", "FORGE_RUSTC", "FORGE_TOOLCHAIN",
        "FORGE_THREADS", "FORGE_VERBOSE", "FORGE_KEY_TRACE", "FORGE_NO_PROBE_CACHE", "FORGE_BUILD_STD", "FORGE_EXPERIMENTAL_WINDOWS",
        // These configure Cargo's native compiler cache or the Docker linker
        // and runner. The cached object precedes native assembly and linking.
        "FORGE_NATIVE_CACHE", "FORGE_LINUX_ARCH", "FORGE_LINUX_CC", "FORGE_LINUX_RUN",
        "FORGE_LINUX_CONTAINER", "FORGE_LINUX_IMAGE", "FORGE_LINUX_MOUNTS",
        // How many threads run, not what they compile.
        "FORGE_POWER", "FORGE_JOBS", "FORGE_SCHEDULER", "FORGE_SCHEDULER_MEM", "FORGE_MAX_MEMORY", "FORGE_SINGLE_FLIGHT", "FORGE_CODEGEN_THREADS",
        // Where `forge timings` collects events.
        "FORGE_TIMINGS_LOG",
        // Native Forge PGO (hashed explicitly into LTO and library cache keys).
        "FORGE_PGO_GEN", "FORGE_PGO_ATOMIC", "FORGE_PGO_USE",
        // Where a program built with `FORGE_PGO_GEN` writes its profile.
        "FORGE_PGO_GEN_OUT",
        // Opt-in per-CGU function body/codegen cache (`1` or `verify`) and turbo meta-flag.
        "FORGE_CGU_CACHE", "FORGE_TURBO",
    ];
    KNOWN.contains(&name)
}

/// A 128-bit hash (two SipHash passes with different prefixes), in hex.
pub(crate) struct Key(std::hash::DefaultHasher, std::hash::DefaultHasher);

impl Key {
    pub(crate) fn new() -> Key {
        use std::hash::Hasher;
        let (a, mut b) = (std::hash::DefaultHasher::new(), std::hash::DefaultHasher::new());
        b.write(b"forge-lto-cache second half");
        Key(a, b)
    }

    /// Adds one field, with its length: fields do not run into each other.
    pub(crate) fn field(&mut self, data: &[u8]) {
        use std::hash::Hasher;
        for h in [&mut self.0, &mut self.1] {
            h.write_u64(data.len() as u64);
            h.write(data);
        }
    }

    pub(crate) fn hex(&self) -> String {
        use std::hash::Hasher;
        format!("{:016x}{:016x}", self.0.finish(), self.1.finish())
    }
}

/// Mixes the active PGO mode (and merged `.fprof` content hash for `FORGE_PGO_USE`)
/// into a cache [`Key`] so plain, instrumented, and profile-optimized objects never collide.
pub(crate) fn key_pgo_into(pgo: &crate::backend::PgoMode, k: &mut Key) {
    match pgo {
        crate::backend::PgoMode::Off => {}
        crate::backend::PgoMode::Gen { output_path, atomic } => {
            k.field(b"forge-pgo-gen 1");
            k.field(output_path.as_bytes());
            k.field(&[u8::from(*atomic)]);
        }
        crate::backend::PgoMode::Use(profile) => {
            k.field(b"forge-pgo-use 1");
            k.field(&profile.content_hash());
        }
    }
}

/// The key of the modules at `paths`: their contents, in this order (the
/// order they are linked in). `None` if one cannot be read.
fn file_key(bytes: &[u8]) -> String {
    let mut k = Key::new();
    k.field(bytes);
    k.hex()
}

fn deps_key_of(paths: &[PathBuf]) -> Option<String> {
    let hashes: Vec<Option<String>> = par_map(paths.iter().collect(), |_, p| {
        // The stub names this identity. A cache miss validates the body
        // in `scan` before compiling it. A hit uses the object for that
        // exact generation, so the IR need not be read again.
        let id = deferred_identity(p);
        let expected = archive_id(p);
        if expected.is_some() && expected != id.as_deref() { return None; }
        if let Some(id) = id.filter(|id| !id.is_empty()) {
            return Some(format!("deferred-{id}"));
        }
        Some(file_key(&std::fs::read(p).ok()?))
    })
    .into_iter()
    .map(|h| h.flatten())
    .collect();
    let mut k = Key::new();
    k.field(MAGIC_WIRE.as_bytes());
    for h in hashes {
        k.field(h?.as_bytes());
    }
    Some(k.hex())
}

/// The key of the modules at `paths` (from the prefetch thread when it
/// hashed these files), when the build has a cache.
pub(crate) fn deps_key(paths: &[PathBuf]) -> Option<String> {
    cache_root()?;
    let mut slot = PREFETCH.lock().unwrap();
    if let Some((p, f)) = slot.take() {
        // (The key alone does not need the modules read.)
        if p == paths && !matches!(f, Fetch::Deferred(_)) {
            let fetched = f.wait();
            let key = fetched.deps_key.clone();
            *slot = Some((p, Fetch::Done(fetched)));
            return key.or_else(|| deps_key_of(paths));
        }
        *slot = Some((p, f));
    }
    drop(slot);
    deps_key_of(paths)
}

fn hint_path(root: &Path, hint: &str) -> PathBuf {
    root.join("hints").join(hint)
}

/// Where the object for these keys is kept, and the file that tells the
/// next build of the same source (`hint`) which dependencies' modules gave
/// it.
pub(crate) fn cache_paths(deps_key: &str, own_key: &str, hint: &str) -> Option<(PathBuf, PathBuf)> {
    let root = cache_root()?;
    Some((root.join(deps_key).join(format!("{own_key}.o")), hint_path(&root, hint)))
}

/// Leaves the hint for the object at `object`.
pub(crate) fn cache_note(object: &Path, hint: &Path) {
    let deps_key = object.parent().and_then(|d| d.file_name()).and_then(|n| n.to_str()).unwrap_or_default();
    if std::fs::read_to_string(hint).is_ok_and(|old| old == deps_key) {
        return;
    }
    let tmp = hint.with_extension(format!("tmp{}", std::process::id()));
    if hint.parent().is_some_and(|d| std::fs::create_dir_all(d).is_ok()) && std::fs::write(&tmp, deps_key).is_ok() {
        let _ = std::fs::rename(&tmp, hint);
    }
}

/// Forge's object writer finishes ELF files with their section headers and
/// Mach-O and COFF files with their symbol string table. The parser bounds
/// checks the ELF headers. Its string tables are lazy: reading the first
/// entry checks the range of the entire table against the mapped slice.
pub(crate) fn complete_object(bytes: &[u8]) -> bool {
    use object::{File, Object as _, ObjectKind};
    #[cfg(feature = "backend")]
    if bytes.starts_with(b"\0asm") {
        return forge_wasm::shrink::complete_object(bytes);
    }
    let Ok(file) = File::parse(bytes) else { return false };
    if file.kind() != ObjectKind::Relocatable {
        return false;
    }
    match file {
        File::Elf64(f) => !f.elf_section_table().is_empty(),
        File::MachO64(f) => f.macho_symbol_table().strings().get(0).is_ok(),
        File::Coff(f) => f.coff_symbol_table().strings().get(0).is_ok(),
        _ => false,
    }
}

/// Restore the object to rustc's private output and check that it is
/// complete before handing it to the linker. A miss goes through codegen,
/// which atomically replaces a damaged entry in the store.
pub(crate) fn cache_get(object: &Path, out: &Path) -> Option<u64> {
    let _ = std::fs::remove_file(out);
    let len = std::fs::copy(object, out).ok()?.checked_sub(32)?;
    let file = std::fs::File::options().read(true).write(true).open(out).ok()?;
    {
        // The private copy cannot change under validation, even if a concurrent
        // writer replaces the entry. Release the mapping before truncating.
        let bytes = unsafe { rustc_data_structures::memmap::Mmap::map(file.try_clone().ok()?) }.ok()?;
        let (payload, digest) = bytes.split_at_checked(usize::try_from(len).ok()?)?;
        if blake3::hash(payload).as_bytes() != digest || !complete_object(payload) {
            return None;
        }
    }
    file.set_len(len).ok()?;
    Some(len)
}

pub(crate) fn cache_read(object: &Path) -> Option<Vec<u8>> {
    read_checked_blob(object).filter(|b| complete_object(b))
}

/// Publish the payload and its checksum as one generation, so a reader
/// cannot see a digest belonging to a different object.
pub(crate) fn store_object(object: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let tmp = object.with_extension(format!("tmp{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let mut f = std::fs::File::create_new(&tmp)?;
    let result = (|| {
        f.write_all(bytes)?;
        f.write_all(blake3::hash(bytes).as_bytes())?;
        drop(f);
        std::fs::rename(&tmp, object)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}

pub(crate) fn cache_put(object: &Path, hint: &Path, bytes: &[u8]) {
    if let Some(dir) = object.parent()
        && std::fs::create_dir_all(dir).is_ok()
        && store_object(object, bytes).is_ok()
    {
        cache_note(object, hint);
    }
}

fn drops_upstream_objects(sess: &rustc_session::Session) -> bool {
    use rustc_session::config::Lto;
    match sess.lto() {
        Lto::Fat => true,
        Lto::Thin => !sess.opts.cg.linker_plugin_lto.enabled(),
        _ => false,
    }
}

/// Relinks unmerged static `.rlib`s under `-C lto` (where rustc omits upstream Rust objects).
pub(crate) fn relink_upstream_objects(sess: &rustc_session::Session, info: &mut rustc_codegen_ssa::CrateInfo) -> Result<(), String> {
    use rustc_middle::middle::dependency_format::Linkage;
    use crate::NativeLibKind;
    if !drops_upstream_objects(sess) {
        return Ok(());
    }
    let merged = crate::driver::merged();
    let native_cdylib = info.crate_types == [CrateType::Cdylib]
        && sess.target.arch != rustc_target::spec::Arch::Wasm32;
    let sysroot_libs = sess.opts.sysroot.path().join("lib").join("rustlib");
    let mut rlibs: Vec<PathBuf> = Vec::new();
    for ty in info.crate_types.iter().filter(|t| !matches!(**t, CrateType::Rlib | CrateType::StaticLib)) {
        let Some(list) = info.dependency_formats.get(ty) else { continue };
        for &cnum in &info.used_crates {
            if list.get(cnum) != Some(&Linkage::Static) || info.compiler_builtins == Some(cnum) {
                continue;
            }
            let Some(rlib) = info.used_crate_source.get(&cnum).and_then(|s| s.rlib.clone()) else { continue };
            if merged.contains(&sidecar(&rlib)) {
                continue;
            }
            if native_cdylib && !rlib.starts_with(&sysroot_libs) {
                let name = rlib.file_name().unwrap_or(rlib.as_os_str()).to_string_lossy();
                return Err(native_cdylib_unmerged_error(&format!("`{name}`")));
            }
            if info.is_no_builtins.contains(&cnum) || rlibs.contains(&rlib) {
                // (rustc links no_builtins itself, LTO or not.)
                continue;
            }
            rlibs.push(rlib);
        }
    }
    if rlibs.is_empty() {
        return Ok(());
    }
    let target = &sess.target;
    // (GNU ld for ELF and for MinGW's COFF; not wasm-ld, ld64 or link.exe.)
    let group = target.arch != rustc_target::spec::Arch::Wasm32
        && (target.binary_format == rustc_target::spec::BinaryFormat::Elf
            || (target.binary_format == rustc_target::spec::BinaryFormat::Coff && !target.is_like_msvc));
    let arg = |a: &str| rustc_codegen_ssa::NativeLib {
        kind: NativeLibKind::LinkArg,
        name: rustc_span::Symbol::intern(a),
        cfg: None,
        verbatim: false,
        dll_imports: Vec::new(),
    };
    if group {
        info.used_libraries.push(arg("--start-group"));
    }
    for rlib in &rlibs {
        info.used_libraries.push(arg(&rlib.to_string_lossy()));
    }
    if group {
        info.used_libraries.push(arg("--end-group"));
    }
    Ok(())
}

fn read_rmeta_link(
    data: &[u8],
    rlib: &Path,
    is_like_aix: bool,
) -> Option<rustc_codegen_ssa::back::rmeta_link::RmetaLink> {
    #[cfg(forge_rustc_1_102)]
    {
        rustc_codegen_ssa::back::rmeta_link::read_from_data(data, rlib, is_like_aix)
    }
    #[cfg(not(forge_rustc_1_102))]
    {
        let _ = is_like_aix;
        rustc_codegen_ssa::back::rmeta_link::read_from_data(data, rlib)
    }
}

/// Extracts `lib.rmeta-link` Rust object members from an unmerged `.rlib` for `-C lto` staticlibs.
fn extract_rlib_cgu_objects(rlib: &Path, is_like_aix: bool) -> Result<Vec<Vec<u8>>, String> {
    let data = std::fs::read(rlib).map_err(|e| format!("rustc_codegen_forge: reading {}: {e}", rlib.display()))?;
    let archive = object::read::archive::ArchiveFile::parse(&*data)
        .map_err(|e| format!("rustc_codegen_forge: {} is not an archive: {e}", rlib.display()))?;
    if archive.is_thin() {
        return Err(format!(
            "rustc_codegen_forge: {} is a thin archive and cannot be bundled into a `staticlib` under `-C lto`",
            rlib.display(),
        ));
    }
    let Some(rmeta_link) = read_rmeta_link(&data, rlib, is_like_aix) else {
        return Err(format!(
            "rustc_codegen_forge: {} is missing valid `lib.rmeta-link` metadata and cannot be bundled into a `staticlib` under `-C lto`",
            rlib.display(),
        ));
    };
    let rust_objects: rustc_hash::FxHashSet<&[u8]> =
        rmeta_link.rust_object_files.iter().map(String::as_bytes).collect();
    let mut objects = Vec::new();
    for member in archive.members() {
        let member = member.map_err(|e| format!("rustc_codegen_forge: reading {}: {e}", rlib.display()))?;
        if !rust_objects.contains(member.name()) {
            continue;
        }
        let bytes = member
            .data(&*data)
            .map_err(|e| format!("rustc_codegen_forge: reading member of {}: {e}", rlib.display()))?;
        if is_llvm_bitcode(bytes) {
            return Err(format!(
                "rustc_codegen_forge: {} contains LLVM bitcode in `{}` instead of a native object; \
                 build without `-C lto` (cargo: `lto = false`) or with `FORGE_LTO=1`",
                rlib.display(),
                String::from_utf8_lossy(member.name()),
            ));
        }
        objects.push(bytes.to_vec());
    }
    Ok(objects)
}

/// Under `-C lto` rustc archives no Rust object listed in `lib.rmeta-link` of
/// upstream rlibs: the ones the whole-program step did not merge are handed to
/// the linker from their rlibs ([`relink_upstream_objects`]). A `staticlib`
/// has no linker invocation, so its archive takes those Rust objects as
/// modules of its own.
///
/// Only the plain `staticlib` output (`crate-type = ["staticlib"]`): a
/// multi-type compilation is rejected by [`check_cli_crate_types`].
pub(crate) fn upstream_archive_objects(
    sess: &rustc_session::Session,
    outputs: &rustc_session::config::OutputFilenames,
    info: &rustc_codegen_ssa::CrateInfo,
) -> Result<Vec<rustc_codegen_ssa::CompiledModule>, String> {
    use rustc_codegen_ssa::{CompiledModule, ModuleKind};
    use rustc_middle::middle::dependency_format::Linkage;
    use rustc_session::config::OutputType;
    if !drops_upstream_objects(sess) || info.crate_types != [CrateType::StaticLib] {
        return Ok(Vec::new());
    }
    let Some(list) = info.dependency_formats.get(&CrateType::StaticLib) else {
        return Ok(Vec::new());
    };
    let merged = crate::driver::merged();
    let mut rlibs: Vec<PathBuf> = Vec::new();
    for &cnum in &info.used_crates {
        // Match `rustc_codegen_ssa::back::link::ignored_for_lto`: when the
        // target lowers builtins, rustc keeps `compiler_builtins` and
        // `no_builtins` crates in the staticlib archive itself.
        if list.get(cnum) != Some(&Linkage::Static)
            || (!sess.target.no_builtins
                && (info.compiler_builtins == Some(cnum) || info.is_no_builtins.contains(&cnum)))
        {
            continue;
        }
        let Some(rlib) = info.used_crate_source.get(&cnum).and_then(|s| s.rlib.clone()) else {
            continue;
        };
        if merged.contains(&sidecar(&rlib)) || rlibs.contains(&rlib) {
            continue;
        }
        rlibs.push(rlib);
    }
    let mut modules = Vec::new();
    for rlib in &rlibs {
        for bytes in extract_rlib_cgu_objects(rlib, sess.target.is_like_aix)? {
            let i = modules.len();
            let path = outputs.temp_path_for_cgu(OutputType::Object, &format!("forge-upstream.{i}"));
            std::fs::write(&path, &bytes).map_err(|e| format!("rustc_codegen_forge: writing {}: {e}", path.display()))?;
            modules.push(CompiledModule {
                name: format!("forge-upstream.{i}"),
                kind: ModuleKind::Regular,
                object: Some(path),
                global_asm_object: None,
                dwarf_object: None,
                bytecode: None,
                assembly: None,
                llvm_ir: None,
                #[cfg(not(forge_rustc_1_100))]
                links_from_incr_cache: Vec::new(),
            });
        }
    }
    Ok(modules)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        ScratchDir, clean_rustc, forge_rustc, plugin, run_ok, run_stdout, workspace_root,
    };

    fn make_test_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = b"!<arch>\n".to_vec();
        for &(name, data) in members {
            out.extend_from_slice(format!("{name:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", 0, 0, 0, 644, data.len()).as_bytes());
            out.extend_from_slice(data);
            if data.len() % 2 != 0 {
                out.push(b'\n');
            }
        }
        out
    }

    fn make_test_rmeta_link(rust_objects: &[&str], native_libs: &[Option<&str>]) -> Vec<u8> {
        use rustc_serialize::Encodable as _;
        use rustc_serialize::opaque::{MAGIC_END_BYTES, mem_encoder::MemEncoder};
        let mut enc = MemEncoder::new();
        rust_objects.iter().map(|s| (*s).to_string()).collect::<Vec<_>>().encode(&mut enc);
        native_libs.iter().map(|s| s.map(str::to_string)).collect::<Vec<_>>().encode(&mut enc);
        let mut data = enc.finish();
        data.extend_from_slice(MAGIC_END_BYTES);
        data
    }

    #[cfg(unix)]
    fn target_libdir() -> String {
        String::from_utf8_lossy(&run_ok(clean_rustc().args(["--print", "target-libdir"]), "target-libdir").stdout)
            .trim()
            .to_string()
    }

    #[cfg(unix)]
    fn dylib_ext() -> &'static str {
        if cfg!(target_os = "macos") { "dylib" } else { "so" }
    }

    #[cfg(unix)]
    fn read_dylib_exports(path: &Path) -> Vec<String> {
        let bytes = std::fs::read(path).unwrap();
        let mut out: Vec<String> = if cfg!(target_os = "macos") {
            use object::macho::{MachHeader64, N_EXT, N_PEXT, N_SECT, N_STAB, N_TYPE};
            use object::read::macho::{MachHeader as _, Nlist as _};
            let hdr = MachHeader64::<object::Endianness>::parse(bytes.as_slice(), 0).unwrap();
            let e = hdr.endian().unwrap();
            let mut cmds = hdr.load_commands(e, bytes.as_slice(), 0).unwrap();
            let mut v = Vec::new();
            while let Some(cmd) = cmds.next().unwrap() {
                if let Some(st) = cmd.symtab().unwrap() {
                    let tbl = st.symbols::<MachHeader64<object::Endianness>, _>(e, bytes.as_slice()).unwrap();
                    for nl in tbl.iter() {
                        let t = nl.n_type();
                        if t & N_STAB == 0 && t & N_EXT != 0 && t & N_PEXT == 0 && (t & N_TYPE) == N_SECT {
                            let raw = std::str::from_utf8(nl.name(e, tbl.strings()).unwrap()).unwrap();
                            v.push(object_symbol_to_canonical(raw, true));
                        }
                    }
                }
            }
            v
        } else {
            use object::{Object as _, ObjectSymbol as _};
            object::File::parse(bytes.as_slice())
                .unwrap()
                .dynamic_symbols()
                .filter(|s| s.is_definition() && s.is_global())
                .filter_map(|s| s.name().ok().map(str::to_string))
                .collect()
        };
        out.sort();
        out
    }

    #[cfg(unix)]
    fn sym_section_in(paths: &[PathBuf], name: &str) -> String {
        if cfg!(target_os = "macos") {
            use object::macho::{MachHeader64, N_SECT, N_STAB, N_TYPE};
            use object::read::macho::{MachHeader as _, Nlist as _, Section as _, Segment as _};
            let bytes = std::fs::read(&paths[0]).unwrap();
            let hdr = MachHeader64::<object::Endianness>::parse(bytes.as_slice(), 0).unwrap();
            let e = hdr.endian().unwrap();
            let mut cmds = hdr.load_commands(e, bytes.as_slice(), 0).unwrap();
            let (mut secs, mut found) = (Vec::new(), None);
            let target = format!("_{name}");
            while let Some(cmd) = cmds.next().unwrap() {
                if let Some((seg, data)) = cmd.segment_64().unwrap() {
                    if seg.nsects(e) > 0 {
                        for s in seg.sections(e, data).unwrap() {
                            secs.push(String::from_utf8_lossy(s.name()).to_string());
                        }
                    }
                } else if let Some(st) = cmd.symtab().unwrap() {
                    let tbl = st.symbols::<MachHeader64<object::Endianness>, _>(e, bytes.as_slice()).unwrap();
                    for nl in tbl.iter() {
                        if nl.n_type() & N_STAB == 0
                            && (nl.n_type() & N_TYPE) == N_SECT
                            && nl.name(e, tbl.strings()).ok() == Some(target.as_bytes())
                        {
                            found = Some(nl.n_sect() as usize);
                        }
                    }
                }
            }
            secs[found.unwrap_or_else(|| panic!("missing `{target}`")) - 1].clone()
        } else {
            use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
            for p in paths {
                let bytes = std::fs::read(p).unwrap();
                let obj = object::File::parse(bytes.as_slice()).unwrap();
                if let Some(s) = obj.symbols().find(|s| s.name() == Ok(name) && s.section_index().is_some()) {
                    return obj.section_by_index(s.section_index().unwrap()).unwrap().name().unwrap().to_string();
                }
            }
            panic!("missing `{name}` across {paths:?}");
        }
    }

    #[test]
    fn store_link_mode_env_does_not_disable_lto_cache() {
        for known in [
            "FORGE_STORE_LINK_MODE", "FORGE_STORE_NO_CLONE", "FORGE_SINGLE_FLIGHT",
            "FORGE_MAX_MEMORY", "FORGE_SCHEDULER_MEM", "FORGE_STORE_INCREMENTAL",
            "FORGE_CGU_CACHE", "FORGE_TURBO", "FORGE_TOOLCHAIN",
        ] {
            assert!(is_known_forge_env(known), "{known}");
        }
        assert!(!is_known_forge_env("FORGE_OPT") && !is_known_forge_env("FORGE_UNKNOWN_DEBUG_SWITCH"));
    }

    #[test]
    fn cached_object_requires_the_whole_file() {
        use object::{Architecture, BinaryFormat, Endianness, Object as _, ObjectSection as _, write};
        let dir = ScratchDir::new("obj-integrity");
        for fmt in [BinaryFormat::MachO, BinaryFormat::Elf, BinaryFormat::Coff] {
            let mut obj = write::Object::new(fmt, Architecture::Aarch64, Endianness::Little);
            let text = obj.section_id(write::StandardSection::Text);
            obj.append_section_data(text, &[0; 16], 4);
            obj.add_symbol(write::Symbol {
                name: b"program_entry".to_vec(), value: 0, size: 16, kind: object::SymbolKind::Text,
                scope: object::SymbolScope::Dynamic, weak: false, section: write::SymbolSection::Section(text),
                flags: object::SymbolFlags::None,
            });
            let bytes = obj.write().unwrap();
            assert!(complete_object(&bytes), "{fmt:?}");
            let (entry, out) = (dir.join("entry.o"), dir.join("out.o"));
            store_object(&entry, &bytes).unwrap();
            assert_eq!(cache_get(&entry, &out), Some(bytes.len() as u64));
            assert_eq!(std::fs::read(&out).unwrap(), bytes);
            let off = object::File::parse(bytes.as_slice()).unwrap().sections()
                .find(|s| s.kind() == object::SectionKind::Text).unwrap().file_range().unwrap().0 as usize;
            let mut corrupt = std::fs::read(&entry).unwrap();
            corrupt[off] ^= 1;
            assert!(complete_object(&corrupt[..bytes.len()]));
            std::fs::write(&entry, corrupt).unwrap();
            assert_eq!(cache_get(&entry, &out), None);
            for end in 0..bytes.len() {
                assert!(!complete_object(&bytes[..end]), "{fmt:?} accepted {end}/{}", bytes.len());
            }
        }
    }

    #[test]
    fn sidecar_deferred_opt_size_stream_and_wire_names() {
        let dir = ScratchDir::new("lto-sidecar");
        let m = ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();

        // 1. Plain vs deferred identity, scan + integrity check on corruption.
        let (plain, deferred) = (dir.join("liba.forge-lto"), dir.join("libb.forge-lto"));
        write(&plain, &m, &["p".into()], &[], 3, ir::OptSize::None).unwrap();
        write_as(&deferred, &m, &["p".into()], &["a".into()], 2, ir::OptSize::None, Some("aarch64-apple-darwin")).unwrap();
        assert!(deferred_identity(&plain).is_none());
        assert!(deferred_identity(&deferred).is_some_and(|id| id.len() == 32));
        assert!(deferred_identity(&dir.join("missing.forge-lto")).is_none());
        for (p, lvl, asm) in [(&plain, 3, 0), (&deferred, 2, 1)] {
            let s = scan(p, true).unwrap();
            assert_eq!((s.level, s.private.len(), s.asm_syms.len()), (lvl, 1, asm));
            assert!(s.into_module().is_ok());
        }
        let mut corrupt = std::fs::read(&deferred).unwrap();
        *corrupt.last_mut().unwrap() ^= 1;
        std::fs::write(&deferred, corrupt).unwrap();
        assert!(scan(&deferred, false).is_err());

        // 2. OptSize round-trip across plain, deferred, headers, and pruned snapshots.
        let mut ids = Vec::new();
        for (tag, lvl, os) in [("o3", 3u8, ir::OptSize::None), ("o2", 2, ir::OptSize::None), ("os", 2, ir::OptSize::Size), ("oz", 2, ir::OptSize::MinSize)] {
            let (p, d) = (dir.join(format!("{tag}.forge-lto")), dir.join(format!("{tag}_d.forge-lto")));
            write(&p, &m, &["f".into()], &[], lvl, os).unwrap();
            ids.push(write_as(&d, &m, &["f".into()], &[], lvl, os, Some("aarch64-apple-darwin")).unwrap());
            for path in [&p, &d] {
                let s = scan(path, false).unwrap();
                assert_eq!((s.level, s.opt_size), (lvl, os));
                let loaded = make_scans(vec![s]).load(&["f"], None).unwrap();
                assert_eq!((loaded[0].level, loaded[0].opt_size), (lvl, os));
            }
        }
        assert!(ids[1] != ids[2] && ids[2] != ids[3]);
        for (tok, os) in [("s", ir::OptSize::Size), ("z", ir::OptSize::MinSize)] {
            let hdr_str = format!("{MAGIC_WIRE} 0 0 {tok}");
            let h = parse_header(&hdr_str).unwrap();
            assert_eq!((h.level, h.opt_size), (2, os));
            let p = dir.join(format!("pr_{tok}.forge-lto"));
            write(&p, &m, &["f".into()], &[], 2, os).unwrap();
            let loc = || pruned::Location::new(dir.path(), &format!("deps-{tok}"), "app", "compiler".as_ref());
            let loaded = make_scans(vec![scan(&p, false).unwrap()]).load(&["f"], Some(loc())).unwrap();
            let reparsed = loc().read(1).unwrap().parse(&[p]).unwrap();
            assert_eq!((loaded[0].opt_size, reparsed[0].opt_size), (os, os));
        }
        for bad in ["4", "S", "Z", "sz", "2s"] {
            assert!(parse_header(&format!("{MAGIC_WIRE} 0 0 {bad}")).is_none());
        }

        // 3. Streaming pruned snapshot & error cleanup.
        let m1 = ir::parse::parse_module("func @keep_a() -> i64 export {\nblock0:\n  v0 = iconst.i64 42\n  return v0\n}\nfunc @drop_a() -> i64 export {\nblock0:\n  v0 = iconst.i64 99\n  return v0\n}\n").unwrap();
        let m2 = ir::parse::parse_module("func @keep_b() -> i64 export {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\nfunc @drop_b() -> i64 export {\nblock0:\n  v0 = iconst.i64 8\n  return v0\n}\n").unwrap();
        let (p1, p2) = (dir.join("a.forge-lto"), dir.join("b.forge-lto"));
        write(&p1, &m1, &["keep_a".into()], &[], 2, ir::OptSize::None).unwrap();
        write(&p2, &m2, &["keep_b".into()], &[], 3, ir::OptSize::None).unwrap();
        let loc_ok = || pruned::Location::new(dir.path(), "deps-ok", "app", "compiler".as_ref());
        let loaded = make_scans(vec![scan(&p1, false).unwrap(), scan(&p2, false).unwrap()])
            .load(&["keep_a", "keep_b"], Some(loc_ok())).unwrap();
        let snap = loc_ok().read(2).unwrap();
        assert_eq!(snap.roots, pruned::root_key(&["keep_a", "keep_b"]));
        let reparsed = snap.parse(&[p1.clone(), p2]).unwrap();
        assert_eq!((reparsed[0].module.to_string(), reparsed[1].module.to_string()), (loaded[0].module.to_string(), loaded[1].module.to_string()));
        let mut bad_scan = scan(&p1, false).unwrap();
        bad_scan.bytes.truncate(bad_scan.bodies_offset);
        assert!(make_scans(vec![scan(&p1, false).unwrap(), bad_scan]).load(&["keep_a"], Some(pruned::Location::new(dir.path(), "deps-err", "app", "compiler".as_ref()))).is_err());
        assert_eq!(std::fs::read_dir(dir.join("deps-err")).unwrap().count(), 0);

        // 4. Wire delimiter symbol names + digest, header validation, and replaced sidecar rejection.
        let sym_p = dir.join("sym.forge-lto");
        let bad_sym = "a b".to_string();
        let (id, digest) = write_as_with_digest(&sym_p, &m, std::slice::from_ref(&bad_sym), &[], 2, ir::OptSize::None, Some("aarch64-apple-darwin"), true).unwrap();
        assert!(id.len() == 32 && digest.is_some());
        let s = scan(&sym_p, true).unwrap();
        assert_eq!(s.private, [bad_sym]);
        assert!(s.into_module().is_ok());

        let fid = "123456789abcdef0123456789abcdef0";
        for bad in [format!("0 0 3 1 target=x86_64-apple-darwin id={fid}"), format!("0 0 3 1 id={fid} id={fid} target=x86_64-apple-darwin"), "0 0 259".into(), "0 0 3 1 id= target=broken".into()] {
            let hdr = format!("{MAGIC_WIRE} {bad}");
            assert!(parse_header(&hdr).is_none() && scan_bytes(Path::new("m"), format!("{hdr}\n").into_bytes(), true).is_err());
        }
        for sfx in ["1", "1 target=aarch64-apple-darwin"] {
            let hdr = format!("{MAGIC_WIRE} 0 0 2 {sfx}");
            assert_eq!(parse_header(&hdr).unwrap().deferred, Some(""));
            assert!(scan_bytes(Path::new("m"), format!("{hdr}\n").into_bytes(), true).is_ok());
        }

        let repl = dir.join("repl");
        let pub_fn = |n| write_as(&repl, &ir::parse::parse_module(&format!("func @{n}() export {{\nblock0:\n  return\n}}\n")).unwrap(), &[], &[], 2, ir::OptSize::None, Some("aarch64-apple-darwin")).unwrap();
        let (orig, next) = (pub_fn("a"), pub_fn("b"));
        for keyed in [false, true] {
            assert!(read_bytes_for(&repl, keyed, Some(&orig)).is_err() && read_bytes_for(&repl, keyed, Some(&next)).is_ok());
        }
    }

    #[cfg(feature = "backend")]
    #[test]
    fn archive_stub_detection_and_native_cache_content_versioning() {
        let dir = ScratchDir::new("stub-native");
        let stub = dir.join("libb.rlib");
        let marker = stub_marker("b_1f");
        for sym in [marker.clone(), format!("_{marker}")] {
            let mut tbl = vec![0, 0, 0, 1, 0, 0, 0, 0];
            tbl.extend_from_slice(sym.as_bytes());
            tbl.push(0);
            std::fs::write(&stub, make_test_archive(&[("/", &tbl)])).unwrap();
            assert_eq!(deferred_symbol(&stub, Some(&marker)).as_deref(), Some(marker.as_str()));
            assert_eq!(deferred_symbol(&stub, Some(&stub_marker("other"))), None);
        }
        assert_eq!(deferred_symbol(&dir.join("absent.rlib"), None), None);

        let (module, output, stamp) = (dir.join("libtest.forge-lto"), dir.join("test.o"), std::time::SystemTime::now());
        let build = |v| {
            let m = ir::parse::parse_module(&format!("func @answer() -> i64 export {{\nblock0:\n  v0 = iconst.i64 {v}\n  return v0\n}}\n")).unwrap();
            write_as(&module, &m, &[], &[], 2, ir::OptSize::None, Some("aarch64-apple-darwin")).unwrap();
            std::fs::File::options().write(true).open(&module).unwrap().set_modified(stamp).unwrap();
            native_object(&module, &crate::backend::CompileOptions::default(), &output, true, Some("test".as_ref())).unwrap();
            std::fs::read(&output).unwrap()
        };
        assert_ne!(build(1), build(2));
    }

    #[test]
    fn sidecar_scan_errors_and_name_counts() {
        let path = Path::new("libtest.forge-lto");
        let scan_err = |index: &[u8]| {
            let mut framed = format!("{MAGIC_WIRE} 0 0 3\n").into_bytes();
            let mut payload = (index.len() as u32).to_le_bytes().to_vec();
            payload.extend_from_slice(index);
            forge_ir::sidecar::write_binary_body(&mut framed, &payload).unwrap();
            scan_bytes(path, forge_ir::sidecar::decode(framed).unwrap(), false).err().unwrap()
        };
        let (limit, size) = (512 << 20, std::mem::size_of::<ir::FuncDecl>());
        let count = limit / size + 1;
        let mut idx = vec![252];
        idx.extend_from_slice(&(count as u32).to_le_bytes());
        assert_eq!(
            scan_err(&idx),
            format!("libtest.forge-lto: cannot decode Forge LTO index: Forge IR decode budget exceeded: {} bytes required, limit {limit} bytes", count * size)
        );
        let err = scan_err(&[255]);
        assert!(err.contains("invalid Forge IR binary data") && !err.contains("not a Forge LTO module"));
        assert_eq!(scan_bytes(path, b"other data\n".to_vec(), false).err().unwrap(), "libtest.forge-lto: not a Forge LTO module");
        assert_eq!(scan_bytes(path, b"forge-lto 7 bad\n".to_vec(), false).err().unwrap(), "libtest.forge-lto: invalid Forge LTO module");
        assert_eq!((name_count(usize::MAX, 1, 100), name_count(2, 2, 3), name_count(2, 2, 4)), (None, None, Some(4)));
    }

    #[test]
    fn prefetch_uses_decoded_size_and_keys_the_parsed_generation() {
        let dir = ScratchDir::new("prefetch-gen");
        let path = dir.join("liba.forge-lto");
        let publish = |val| {
            let mut m = ir::parse::parse_module(&format!("func @answer() -> i64 export {{\nblock0:\n  v0 = iconst.i64 {val}\n  return v0\n}}\n")).unwrap();
            let pad = m.decls.declare_data("pad", ir::Linkage::Local, ir::DataKind::ReadOnly);
            m.decls.define_data(pad, 1, vec![b'A'; 64 << 10], Vec::new());
            write(&path, &m, &[], &[], 3, ir::OptSize::None).unwrap();
            assert!(std::fs::metadata(&path).unwrap().len() < 4096);
        };
        publish(1);
        let paths = std::slice::from_ref(&path);
        let old_key = deps_key_of(paths);
        let (key, old) = fetch(paths, true, 4096).unwrap();
        publish(2);
        let new_key = deps_key_of(paths);
        assert!(old_key != new_key && key == old_key);
        let Deps::Scanned(scans) = old else { panic!("eager budget must count uncompressed bytes") };
        assert!(scans.load(&[], None).unwrap()[0].module.to_string().contains("iconst.i64 1"));
        assert_eq!(fetch(paths, true, EAGER_MAX).unwrap().0, new_key);
    }

    #[test]
    fn helper_prefetches() {
        let Ok(expected) = std::env::var("__FORGE_TEST_PREFETCH") else { return };
        let dir = ScratchDir::new("prefetch-helper");
        let path = dir.join("liba.forge-lto");
        let m = ir::parse::parse_module("func @answer() -> i64 export {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n").unwrap();
        write(&path, &m, &[], &[], 3, ir::OptSize::None).unwrap();
        let paths = std::slice::from_ref(&path);
        prefetch(paths, "hint".into(), "program".into());
        let how = match PREFETCH.lock().unwrap().as_ref().unwrap().1 {
            Fetch::Running(_) => "running", Fetch::Done(_) => "done", Fetch::Deferred(_) => "deferred",
        };
        assert_eq!(how, expected);
        if how == "deferred" {
            assert!(deps_key(paths).is_some() && matches!(PREFETCH.lock().unwrap().as_ref().unwrap().1, Fetch::Deferred(_)));
        }
        let (loaded, key) = take_or_read(paths, &mut ["answer"].into_iter()).unwrap();
        assert!(key.is_some() && key == deps_key_of(paths) && loaded[0].module.to_string().contains("iconst.i64 7"));
        assert!(PREFETCH.lock().unwrap().is_none());
    }

    #[test]
    fn prefetch_stays_within_the_threads_of_this_rustc() {
        let run = |expected: &str, vars: &[(&str, &str)]| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            for (k, _) in std::env::vars_os() {
                if k.to_str().is_none_or(|n| n.starts_with("FORGE_") || ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].contains(&n)) {
                    cmd.env_remove(k);
                }
            }
            let out = cmd.env("__FORGE_LTO_CACHE", std::env::temp_dir().join("forge-prefetch-no-cache"))
                .env("__FORGE_LTO_CACHE_ID", "id")
                .args(["--exact", "lto::tests::helper_prefetches"])
                .env("__FORGE_TEST_PREFETCH", expected).envs(vars.iter().copied()).output().unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{vars:?}");
        };
        run("deferred", &[("FORGE_CODEGEN_THREADS", "1")]);
        run("running", &[("FORGE_CODEGEN_THREADS", "2")]);
        run("deferred", &[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=3,4")]);
        #[cfg(any(target_vendor = "apple", target_os = "linux"))]
        {
            let dir = ScratchDir::new("prefetch-fifo");
            let fifo = dir.join("fifo");
            assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
            run("deferred", &[("CARGO_MAKEFLAGS", &format!("-j --jobserver-auth=fifo:{}", fifo.display()))]);
        }
    }

    #[test]
    fn dylib_exports_seeding_and_used_static_roots() {
        let e = Exports::new(["b".into(), "a".into(), "b".into(), String::new()]);
        assert_eq!(e.names(), ["a", "b"]);
        assert!(e.contains("a") && e.contains("b") && !e.contains("c"));
        let set = |ns: &[&str]| -> rustc_hash::FxHashSet<String> { ns.iter().map(|s| s.to_string()).collect() };
        let (privs, asm) = (set(&["a", "c", "both"]), set(&["both"]));
        assert!(internalizable("a", &privs, &asm, None) && !internalizable("a", &privs, &asm, Some(&e)));
        assert!(internalizable("c", &privs, &asm, None) && internalizable("c", &privs, &asm, Some(&e)) && internalizable("c", &privs, &asm, Some(&Exports::default())));
        for bad in ["both", "b"] {
            assert!(!internalizable(bad, &privs, &asm, None) && !internalizable(bad, &privs, &asm, Some(&e)));
        }

        let dir = ScratchDir::new("dylib-seeds");
        let path = dir.join("libhelper.forge-lto");
        let m = ir::parse::parse_module(concat!(
            "func @inner() -> i64 export {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n",
            "func @api() -> i64 export {\nblock0:\n  v0 = call @inner()\n  return v0\n}\n",
            "func @unused() -> i64 export {\nblock0:\n  v0 = iconst.i64 9\n  return v0\n}\n",
        )).unwrap();
        write(&path, &m, &["api", "inner", "unused"].map(String::from), &[], 3, ir::OptSize::None).unwrap();
        let bodies = |own: &[&str]| {
            let loaded = make_scans(vec![scan(&path, false).unwrap()]).load(own, None).unwrap();
            let mut names: Vec<_> = loaded[0].module.defined_funcs().map(|(id, _)| loaded[0].module.decls.func(id).name.clone()).collect();
            names.sort();
            names
        };
        assert!(bodies(&["main"]).is_empty());
        let own = ["main", "api"];
        assert_eq!(bodies(&own), ["api", "inner"]);
        assert_ne!(pruned::root_key(&["main"]), pruned::root_key(&own));

        let wire = dir.join("used");
        write(&wire, &ir::parse::parse_module("data @marker local rodata align 1 = \"x\" used\n").unwrap(), &[], &[], 3, ir::OptSize::None).unwrap();
        let scans = make_scans(vec![scan(&wire, false).unwrap()]);
        let sym = scans.files[0].syms.iter().position(|s| s.hash == name_hash("marker")).unwrap();
        assert!(scans.live(&mut std::iter::empty())[scans.nodes[0][sym] as usize]);
    }

    #[test]
    fn freeze_unwritten_statics_respects_visibility_and_wasm_atomics() {
        let mut m = ir::parse::parse_module(concat!(
            "data @used local bss align 1 zero 1\n",
            "data @read hidden bss align 4 zero 4\n",
            "data @written local bss align 4 zero 4\n",
            "data @escapes local bss align 4 zero 4\n",
            "data @held local bss align 4 zero 4\n",
            "data @table local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @held\n",
            "data @public hidden bss align 4 zero 4\n",
            "data @big local bss align 1 zero 4096\n",
            "data @volatile local bss align 4 zero 4\n",
            "func @set_used() local {\nblock0:\n  v0 = symbol_addr @used\n  v1 = iconst.i8 1\n  atomic_store relaxed v1, v0\n  return\n}\n",
            "func @sink(i64) export {\nblock0(v0: i64):\n  return\n}\n",
            "func @main() -> i64 export {\nblock0:\n",
            "  v0 = symbol_addr @used\n  v1 = atomic_load.i8 relaxed v0\n",
            "  v2 = symbol_addr @read\n  v3 = load.i32 notrap aligned v2\n",
            "  v4 = symbol_addr @written\n  store aligned v3, v4\n",
            "  v5 = symbol_addr @escapes\n  call @sink(v5)\n",
            "  v6 = symbol_addr @table\n  v7 = load.i64 notrap aligned v6\n",
            "  v8 = symbol_addr @public\n  v9 = load.i32 notrap aligned v8\n",
            "  v10 = symbol_addr @big\n  v11 = load.i32 notrap aligned v10\n",
            "  v13 = symbol_addr @volatile\n  v14 = load.i32 volatile v13\n",
            "  v12 = iconst.i64 0\n  return v12\n}\n",
        )).unwrap();
        let private: std::collections::HashSet<String> = ["read"].map(String::from).into();
        assert_eq!(freeze_unwritten_statics(&mut m, &private, &Default::default(), None), 2);
        let kind = |n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).kind;
        assert_eq!((kind("used"), kind("read")), (ir::DataKind::ReadOnly, ir::DataKind::ReadOnly));
        for n in ["written", "escapes", "held", "public", "big", "volatile"] {
            assert_eq!(kind(n), ir::DataKind::Zeroed, "{n}");
        }
        assert!(ir::print::module_to_string(&m).contains("v1 = load.i8 notrap aligned v0"));

        let wtext = "data @used local bss align 4 zero 4\nfunc @main() -> i32 export {\nblock0:\n  v0 = symbol_addr @used\n  v1 = atomic_load.i32 seqcst v0\n  return v1\n}\n";
        for (atomics, load) in [(false, "v1 = load.i32 notrap aligned v0"), (true, "v1 = atomic_load.i32 seqcst v0")] {
            let mut wm = ir::parse::parse_module(&format!("{}{wtext}", if atomics { "ptr32\nwasm_atomics\n" } else { "ptr32\n" })).unwrap();
            assert_eq!(wm.decls.wasm_features.contains(ir::WasmFeatures::ATOMICS), atomics);
            let empty: std::collections::HashSet<String> = Default::default();
            assert_eq!(freeze_unwritten_statics(&mut wm, &empty, &Default::default(), None), 1);
            assert_eq!(wm.decls.data(wm.decls.data_by_name("used").unwrap()).kind, ir::DataKind::ReadOnly);
            assert!(ir::print::module_to_string(&wm).contains(load));
        }
    }

    #[test]
    fn dylib_export_filter_and_linked_drop_sidecar() {
        use rustc_middle::middle::exported_symbols::SymbolExportKind;
        assert_eq!(DylibExportFilter::parse("").unwrap(), None);
        assert_eq!(DylibExportFilter::parse("   \t ").unwrap(), None);
        let filter = DylibExportFilter::parse("  __rustc_codegen_backend , rust_metadata_* , ,  ").unwrap().unwrap();
        let norm = DylibExportFilter::parse("rust_metadata_*,__rustc_codegen_backend,__rustc_codegen_backend,").unwrap().unwrap();
        assert_eq!(filter, norm);
        assert!(filter.matches("__rustc_codegen_backend") && filter.matches("rust_metadata_foo") && filter.matches("rust_metadata_"));
        assert!(!filter.matches("__rustc_codegen_backend_extra") && !filter.matches("_rustc_codegen_backend") && !filter.matches("other_rust_metadata_foo"));
        let star = DylibExportFilter::parse("*").unwrap().unwrap();
        assert!(star.matches("anything") && star.matches("") && star.patterns[0].to_string() == "*");
        assert_eq!(ExportPattern::Exact("a".into()).to_string(), "a");
        assert_eq!(ExportPattern::Prefix("p_".into()).to_string(), "p_*");

        let s1 = rustc_codegen_ssa::SymbolExport::new("\x01___rustc_codegen_backend".into(), SymbolExportKind::Text);
        assert!(filter.matches_exported_symbol(&s1, true) && !filter.matches_exported_symbol(&s1, false));
        let s2 = rustc_codegen_ssa::SymbolExport::with_link_name("x".into(), SymbolExportKind::Text, "rust_metadata_d".into());
        assert!(filter.matches_exported_symbol(&s2, false) && filter.matches_exported_symbol(&s2, true));
        for bad in [",", " , , ", "*leading", "mid*dle", "double**", "glob?", "class[0]", "has space", "has\nnewline", "has\0nul"] {
            assert!(DylibExportFilter::parse(bad).is_err(), "{bad}");
        }

        let full = Exports::new(["__rustc_codegen_backend", "rust_metadata_demo_1234", "_RNvC3dep7pub_api", "_RNvC3dep10dep_writer", "opaque_dep_fn"].map(String::from));
        let filtered = full.clone().filter_with(filter.clone());
        let with_opaque = filtered.clone().with_opaque_boundary(["opaque_dep_fn".into(), "opaque_static".into()]);
        assert_eq!((filtered.dylib_export_count(), filtered.opaque_pin_count()), (Some(2), 0));
        assert_eq!((with_opaque.dylib_export_count(), with_opaque.opaque_pin_count()), (Some(2), 2));
        assert_eq!(with_opaque.names(), ["__rustc_codegen_backend", "opaque_dep_fn", "opaque_static", "rust_metadata_demo_1234"]);

        let privs: rustc_hash::FxHashSet<String> = ["__rustc_codegen_backend", "_RNvC3dep7pub_api", "_RNvC3dep10dep_writer", "opaque_dep_fn", "guarded_static", "opaque_static"].into_iter().map(String::from).collect();
        let asm = Default::default();
        assert!(!internalizable("_RNvC3dep7pub_api", &privs, &asm, Some(&full)) && internalizable("_RNvC3dep7pub_api", &privs, &asm, Some(&with_opaque)));
        assert!(!internalizable("opaque_dep_fn", &privs, &asm, Some(&with_opaque)) && !internalizable("opaque_static", &privs, &asm, Some(&with_opaque)));

        let ir_src = concat!(
            "data @guarded_static hidden bss align 4 zero 4\ndata @opaque_static hidden bss align 4 zero 4\n",
            "func @_RNvC3dep10dep_writer() export {\nblock0:\n  v0 = symbol_addr @guarded_static\n  v1 = iconst.i32 1\n  store aligned v1, v0\n  return\n}\n",
            "func @__rustc_codegen_backend() -> i64 export {\nblock0:\n  v0 = symbol_addr @guarded_static\n  v1 = load.i32 notrap aligned v0\n  v2 = symbol_addr @opaque_static\n  v3 = load.i32 notrap aligned v2\n  v4 = iadd v1, v3\n  v5 = sext.i64 v4\n  return v5\n}\n",
        );
        let full_op = full.clone().with_opaque_boundary(["opaque_dep_fn".into(), "opaque_static".into()]);
        assert_eq!(freeze_unwritten_statics(&mut ir::parse::parse_module(ir_src).unwrap(), &privs, &asm, Some(&full_op)), 0);
        let mut mf = ir::parse::parse_module(ir_src).unwrap();
        for d in &mut mf.decls.funcs { if internalizable(&d.name, &privs, &asm, Some(&with_opaque)) { d.linkage = ir::Linkage::Local; } }
        assert_eq!(freeze_unwritten_statics(&mut mf, &privs, &asm, Some(&with_opaque)), 1);
        assert_eq!(mf.decls.data(mf.decls.data_by_name("guarded_static").unwrap()).kind, ir::DataKind::ReadOnly);
        assert_eq!(mf.decls.data(mf.decls.data_by_name("opaque_static").unwrap()).kind, ir::DataKind::Zeroed);

        let key_of = |e: &Exports| { let mut k = Key::new(); e.key_into(&mut k); k.hex() };
        let same_unfilt = Exports::new(["__rustc_codegen_backend".into(), "rust_metadata_demo_1234".into()]);
        let alt = full.clone().filter_with(DylibExportFilter::parse("__rustc_codegen_backend,rust_metadata_demo_*").unwrap().unwrap());
        assert!(key_of(&full) != key_of(&filtered) && key_of(&same_unfilt) != key_of(&filtered) && key_of(&filtered) != key_of(&alt));
        assert_eq!(key_of(&filtered), key_of(&full.clone().filter_with(norm)));

        // Linked-drop sidecar round-trip + cache corruption detection.
        let dir = ScratchDir::new("linked-drop");
        let names = vec!["_RNvC3dep1a".to_string(), "_RNvC3dep1b".to_string()];
        let enc = encode_linked_drop(&names);
        assert_eq!((parse_linked_drop(&enc), parse_linked_drop(b"wrong\n")), (Some(names.clone()), None));
        let drop_p = linked_drop_path(&dir.join("cgu.rcgu.o"));
        write_linked_drop_bytes(&drop_p, &enc).unwrap();
        assert_eq!(parse_linked_drop(&std::fs::read(&drop_p).unwrap()), Some(names));
        write_linked_drop_bytes(&drop_p, &encode_linked_drop(&[])).unwrap();
        assert!(!drop_p.exists());
        let cdrop = cache_linked_drop_path(&dir.join("cache/entry.o"));
        assert!(cache_put_linked_drop(&cdrop, &enc) && cache_get_linked_drop(&cdrop) == Some(enc));
        let mut bad = std::fs::read(&cdrop).unwrap();
        bad[0] ^= 0xff;
        std::fs::write(&cdrop, bad).unwrap();
        assert_eq!(cache_get_linked_drop(&cdrop), None);
    }

    #[test]
    fn generated_helper_allows_only_local_debug_relocations() {
        use object::{Architecture, BinaryFormat, ComdatKind, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope, elf, write};
        let mut obj = write::Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let name = "__forge_asm_x86_test";
        let text = obj.add_section(Vec::new(), format!(".text.{name}").into_bytes(), SectionKind::Text);
        obj.section_mut(text).flags = object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_GROUP | elf::SHF_ALLOC | elf::SHF_EXECINSTR) };
        obj.append_section_data(text, &[0; 8], 1);
        let sym = obj.add_symbol(write::Symbol {
            name: name.as_bytes().to_vec(), value: 0, size: 8, kind: SymbolKind::Text,
            scope: SymbolScope::Linkage, weak: true, section: write::SymbolSection::Section(text), flags: SymbolFlags::None,
        });
        obj.add_comdat(write::Comdat { kind: ComdatKind::Any, symbol: sym, sections: vec![text] });
        let info = obj.add_section(Vec::new(), b".debug_info".to_vec(), SectionKind::Debug);
        let line = obj.add_section(Vec::new(), b".debug_line".to_vec(), SectionKind::Debug);
        obj.append_section_data(info, &[0; 16], 1);
        obj.append_section_data(line, &[0; 8], 1);
        let rel = |offset, symbol| write::Relocation { offset, symbol, addend: 0, flags: RelocationFlags::Elf { r_type: elf::R_X86_64_64 } };
        let (ls, ts) = (obj.section_symbol(line), obj.section_symbol(text));
        obj.add_relocation(info, rel(0, ls)).unwrap();
        obj.add_relocation(info, rel(8, ts)).unwrap();
        assert!(self_contained_helpers(&obj.write().unwrap()));
        obj.add_relocation(text, rel(0, ls)).unwrap();
        assert!(!self_contained_helpers(&obj.write().unwrap()));
    }

    #[test]
    fn scan_opaque_rlib_refs_and_boundary_exports() {
        use object::{Architecture, BinaryFormat, Endianness, SymbolFlags, SymbolKind, SymbolScope, write};
        for darwin in [false, true] {
            for raw in ["_ZN4dep1fE", "__ZN4dep1fE", "_plain", "raw_no_underscore"] {
                assert_eq!(crate::asm_symbol_name(&object_symbol_to_canonical(raw, darwin), darwin), raw);
            }
        }
        assert_eq!(object_symbol_to_canonical("raw_no_underscore", true), "\x01raw_no_underscore");

        let dir = ScratchDir::new("opaque-scan");
        for (fmt, arch, darwin) in [(BinaryFormat::Elf, Architecture::X86_64, false), (BinaryFormat::MachO, Architecture::Aarch64, true), (BinaryFormat::Coff, Architecture::X86_64, false)] {
            let sym = |n: &str| crate::asm_symbol_name(n, darwin).into_bytes();
            let mk_obj = |defs: &[(&str, SymbolScope, bool)], undefs: &[&str]| {
                let mut o = write::Object::new(fmt, arch, Endianness::Little);
                o.set_mangling(write::Mangling::None);
                let text = o.section_id(write::StandardSection::Text);
                o.append_section_data(text, &[0; 32], 4);
                for (i, &(n, scope, weak)) in defs.iter().enumerate() {
                    o.add_symbol(write::Symbol { name: sym(n), value: (i * 8) as u64, size: 8, kind: SymbolKind::Text, scope, weak, section: write::SymbolSection::Section(text), flags: SymbolFlags::None });
                }
                for &u in undefs {
                    o.add_symbol(write::Symbol { name: sym(u), value: 0, size: 0, kind: SymbolKind::Unknown, scope: SymbolScope::Dynamic, weak: false, section: write::SymbolSection::Undefined, flags: SymbolFlags::None });
                }
                o.write().unwrap()
            };
            let ext1: &[&str] = if darwin { &["_ZN9forge_dep10keep_aliveE", "forge_dep_static", "intra_weak", "\x01raw_verbatim"] } else { &["_ZN9forge_dep10keep_aliveE", "forge_dep_static", "intra_weak"] };
            let b1 = mk_obj(&[("intra_strong", SymbolScope::Dynamic, false), ("intra_weak", SymbolScope::Dynamic, true), ("intra_local", SymbolScope::Compilation, false)], ext1);
            let b2 = mk_obj(&[("other_strong", SymbolScope::Dynamic, false)], &["intra_strong", "_RNvC9forge_dep6helper"]);
            let rlib = dir.join(format!("op-{fmt:?}.rlib"));
            std::fs::write(&rlib, make_test_archive(&[("/", &[0; 4]), ("lib.rmeta", b"meta"), ("m1.rcgu.o", &b1), ("m2.rcgu.o", &b2)])).unwrap();
            let mut want = vec!["_RNvC9forge_dep6helper", "_ZN9forge_dep10keep_aliveE", "forge_dep_static", "intra_weak"];
            if darwin { want.insert(0, "\x01raw_verbatim"); }
            assert_eq!(scan_opaque_rlib_refs_for(&rlib, fmt, darwin), Ok(want.into_iter().map(String::from).collect()), "{fmt:?}");
        }

        for (name, bytes) in [("rawbc", b"BC\xc0\xde\x35\x14\x00\x00".as_slice()), ("wrapbc", b"\xde\xc0\x17\x0b\x00\x00\x00\x00"), ("corrupt", b"not obj")] {
            let p = dir.join(format!("{name}.rlib"));
            std::fs::write(&p, make_test_archive(&[("lib.rmeta", b"meta"), ("cgu0.rcgu.o", bytes)])).unwrap();
            assert_eq!(scan_opaque_rlib_refs_for(&p, BinaryFormat::Elf, false), Err(()), "{name}");
            assert_eq!(scan_opaque_rlib_refs_for(&p, BinaryFormat::MachO, true), Err(()), "{name}");
        }
        let mut stub_o = write::Object::new(BinaryFormat::MachO, Architecture::Aarch64, Endianness::Little);
        let t = stub_o.section_id(write::StandardSection::Text);
        stub_o.append_section_data(t, &[0; 4], 4);
        stub_o.add_symbol(write::Symbol { name: stub_marker("dep_dead").into_bytes(), value: 0, size: 4, kind: SymbolKind::Text, scope: SymbolScope::Dynamic, weak: false, section: write::SymbolSection::Section(t), flags: SymbolFlags::None });
        let stub_r = dir.join("stub.rlib");
        std::fs::write(&stub_r, make_test_archive(&[("lib.rmeta", b"meta"), ("stub.rcgu.o", &stub_o.write().unwrap())])).unwrap();
        assert_eq!(scan_opaque_rlib_refs_for(&stub_r, BinaryFormat::MachO, true), Err(()));
        let meta_r = dir.join("meta.rlib");
        std::fs::write(&meta_r, make_test_archive(&[("lib.rmeta", b"meta")])).unwrap();
        assert_eq!(scan_opaque_rlib_refs_for(&meta_r, BinaryFormat::Elf, false), Ok(Vec::new()));
        assert_eq!(scan_opaque_rlib_refs_for(&dir.join("missing.rlib"), BinaryFormat::Elf, false), Err(()));

        // Opaque boundary exports protect pinned statics and track counts distinctly.
        let mut m = ir::parse::parse_module("data @pinned hidden bss align 4 zero 4\ndata @free hidden bss align 4 zero 4\nfunc @main() -> i64 export {\nblock0:\n  v0 = symbol_addr @pinned\n  v1 = load.i32 notrap aligned v0\n  v2 = symbol_addr @free\n  v3 = load.i32 notrap aligned v2\n  v4 = iadd v1, v3\n  v5 = sext.i64 v4\n  return v5\n}\n").unwrap();
        let privs: std::collections::HashSet<String> = ["pinned", "free"].map(String::from).into();
        let bnd = Exports::opaque_boundary(["pinned".into(), "pinned".into()]);
        assert_eq!((bnd.dylib_export_count(), bnd.opaque_pin_count()), (None, 1));
        assert_eq!(freeze_unwritten_statics(&mut m, &privs, &Default::default(), Some(&bnd)), 1);
        assert_eq!(m.decls.data(m.decls.data_by_name("pinned").unwrap()).kind, ir::DataKind::Zeroed);
        assert_eq!(m.decls.data(m.decls.data_by_name("free").unwrap()).kind, ir::DataKind::ReadOnly);
        let comb = Exports::new(["api_a".into(), "api_b".into()]).with_opaque_boundary(["api_b".into(), "opaque_pin".into()]);
        assert_eq!((comb.dylib_export_count(), comb.opaque_pin_count()), (Some(2), 2));
        assert_eq!(comb.names(), ["api_a", "api_b", "opaque_pin"]);
    }

    #[test]
    fn deferred_library_mode_and_targets_match_frontend() {
        for (mode, lto, want) in [
            (Some("auto"), None, true), (Some("auto"), Some("1"), true), (Some("auto"), Some("0"), false),
            (Some("1"), Some("1"), true), (Some("1"), None, false), (Some("1"), Some("0"), false),
            (Some("0"), Some("1"), false), (Some(""), Some("1"), false), (None, Some("1"), false), (None, None, false),
        ] {
            assert_eq!(deferred_mode_allows(mode, lto), want, "{mode:?} {lto:?}");
        }
        use rustc_target::spec::{Target, TargetTuple};
        for yes in ["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-apple-ios", "x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl", "aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl", "x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu", "x86_64-pc-windows-gnullvm", "x86_64-uwp-windows-msvc"] {
            assert!(deferred_target(&Target::expect_builtin(&TargetTuple::from_tuple(yes))), "{yes}");
        }
        for no in ["x86_64-unknown-linux-gnux32", "aarch64_be-unknown-linux-gnu", "aarch64-unknown-linux-gnu_ilp32", "wasm32-unknown-unknown", "wasm32-wasip1", "i686-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
            assert!(!deferred_target(&Target::expect_builtin(&TargetTuple::from_tuple(no))), "{no}");
        }
    }

    #[test]
    fn check_cli_crate_types_and_extract_rlib_cgu_objects() {
        for ok in [&[CrateType::Executable][..], &[CrateType::Rlib], &[CrateType::Executable, CrateType::Rlib], &[CrateType::StaticLib], &[CrateType::Cdylib]] {
            assert!(check_cli_crate_types_list(ok).is_ok());
        }
        for bad in [&[CrateType::Dylib][..], &[CrateType::ProcMacro], &[CrateType::StaticLib, CrateType::Cdylib], &[CrateType::StaticLib, CrateType::Rlib], &[CrateType::Cdylib, CrateType::Rlib], &[CrateType::StaticLib, CrateType::Executable], &[CrateType::Cdylib, CrateType::Executable]] {
            assert!(check_cli_crate_types_list(bad).unwrap_err().contains("`-C lto` is supported for executables"));
        }

        let dir = ScratchDir::new("rlib-cgu");
        let (wasm, big, armnt, arm64ec, elf, macho, asm_o, c_o) = (
            b"\0asm\x01\x00\x00\x00".as_slice(), b"\x00\x00\xff\xff\x02\x00\x64\x86", b"\xc4\x01\x00\x00",
            b"\x41\xa6\x00\x00", b"\x7fELF\x02\x01\x01\x00", b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01",
            b"\x7fELFglobal-asm", b"\x7fELFbundled-c",
        );
        let rml = make_test_rmeta_link(&["g.rcgu.asm.o", "w.rcgu.o", "b.rcgu.o", "a.rcgu.o", "e.rcgu.o", "l.rcgu.o", "m.rcgu.o"], &[Some("c_helper.o")]);
        let rlib = dir.join("mixed.rlib");
        std::fs::write(&rlib, make_test_archive(&[
            ("lib.rmeta", b"meta"), ("lib.rmeta-link", &rml), ("c_helper.o", c_o), ("unlisted.rcgu.o", c_o),
            ("g.rcgu.asm.o", asm_o), ("w.rcgu.o", wasm), ("b.rcgu.o", big), ("a.rcgu.o", armnt),
            ("e.rcgu.o", arm64ec), ("l.rcgu.o", elf), ("m.rcgu.o", macho),
        ])).unwrap();
        assert_eq!(extract_rlib_cgu_objects(&rlib, false).unwrap(), [asm_o, wasm, big, armnt, arm64ec, elf, macho].map(|b| b.to_vec()));

        let bc_rml = make_test_rmeta_link(&["cgu0.rcgu.o"], &[]);
        for (name, bytes, needle) in [
            ("no_rml", make_test_archive(&[("lib.rmeta", b"m"), ("cgu0.rcgu.o", elf)]), "lib.rmeta-link"),
            ("bad_rml", make_test_archive(&[("lib.rmeta-link", b"bad"), ("cgu0.rcgu.o", elf)]), "lib.rmeta-link"),
            ("raw_bc", make_test_archive(&[("lib.rmeta-link", &bc_rml), ("cgu0.rcgu.o", b"BC\xc0\xde\x35\x14\x00\x00")]), "LLVM bitcode"),
            ("wrap_bc", make_test_archive(&[("lib.rmeta-link", &bc_rml), ("cgu0.rcgu.o", b"\xde\xc0\x17\x0b\x00\x00\x00\x00")]), "LLVM bitcode"),
            ("thin", b"!<thin>\n".to_vec(), "thin archive"),
        ] {
            let p = dir.join(format!("{name}.rlib"));
            std::fs::write(&p, bytes).unwrap();
            assert!(extract_rlib_cgu_objects(&p, false).unwrap_err().contains(needle), "{name}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_rust_dylib_links_its_rlibs_end_to_end() {
        let Some(plugin) = std::env::var_os("FORGE_BACKEND") else { return };
        let out = run_ok(
            std::process::Command::new("sh").arg(workspace_root().join("tests/run_forge_dylib_lto.sh")).arg(plugin),
            "run_forge_dylib_lto.sh",
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("all passed"));
    }

    /// End-to-end `FORGE_DYLIB_LTO=1` + `FORGE_DYLIB_EXPORTS=...`: malformed filter rejection, exact export table,
    /// `#[used]` constructors in opaque LLVM deps across fallback / merged-miss / merged-hit / `FORGE_LTO_PRUNE=1`,
    /// unmatched-pattern warnings, and `-Zno-link` + `-Zlink-only` `.forge-linked-drop` handling.
    #[cfg(unix)]
    #[test]
    fn dylib_filtered_exports_and_used_constructors_end_to_end() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("dylib-exports");
        let ext = dylib_ext();
        let init_sec = if cfg!(target_os = "macos") { "__DATA,__mod_init_func" } else { ".init_array" };

        let dep_rs = dir.write("forge_dep.rs", r#"
use std::sync::atomic::{AtomicU64, Ordering};
static CTR: AtomicU64 = AtomicU64::new(10);
#[inline] pub fn bump(d: u64) -> u64 { CTR.fetch_add(d, Ordering::SeqCst) }
#[inline] pub fn read() -> u64 { CTR.load(Ordering::SeqCst) }
#[inline(never)] pub fn pub_helper(x: u64) -> u64 { x.wrapping_mul(5).wrapping_add(3) }
#[inline(never)] pub fn for_opaque(x: u64) -> u64 { x.wrapping_mul(7).wrapping_add(1) }
#[inline(never)] pub fn unused_sentinel(x: u64) -> u64 { x.wrapping_mul(0x9e37_79b9) ^ 0xdead_beef }
#[unsafe(no_mangle)] pub extern "C" fn dep_unwanted(x: u64) -> u64 { x.wrapping_add(999) }
"#);
        let reg_state_rs = dir.write("reg_state.rs", "use std::sync::atomic::{AtomicUsize, Ordering};\npub static REG: AtomicUsize = AtomicUsize::new(0);\n#[inline(never)] pub fn reg() -> usize { REG.load(Ordering::SeqCst) }\n");
        let reg_rs = dir.write("reg.rs", &format!(r#"
use std::sync::atomic::Ordering;
extern "C" fn ctor() {{ reg_state::REG.store(1, Ordering::SeqCst); }}
#[used] #[unsafe(link_section = "{init_sec}")] static INIT: extern "C" fn() = ctor;
#[used] static MARKER: u8 = 0x42;
"#));
        let mid_rs = dir.write("opaque_mid.rs", "pub fn opaque_entry(x: u64) -> u64 { let prev = forge_dep::bump(32); forge_dep::for_opaque(x) + prev }\n");
        let dylib_rs = dir.write("my_plugin.rs", r#"
extern crate reg;
pub use forge_dep::pub_helper;
#[inline(never)] pub fn plugin_internal_pub(x: u64) -> u64 { forge_dep::pub_helper(x) + opaque_mid::opaque_entry(x) + forge_dep::read() }
#[unsafe(no_mangle)] pub extern "C" fn plugin_entry(x: u64) -> u64 { (reg_state::reg() as u64) * 1000 + plugin_internal_pub(x) }
#[unsafe(no_mangle)] pub extern "C" fn plugin_unwanted(x: u64) -> u64 { x ^ 0x55 }
"#);
        let fb_rs = dir.write("fb_plugin.rs", r#"
extern crate reg;
#[inline(never)] pub fn fb_internal(x: u64) -> u64 { x.wrapping_add(1) }
#[unsafe(no_mangle)] pub extern "C" fn plugin_entry(x: u64) -> u64 { (reg_state::reg() as u64) * 1000 + fb_internal(x) }
"#);
        let host_rs = dir.write("host.rs", "#[link(name = \"my_plugin\", kind = \"dylib\")] unsafe extern \"C\" { fn plugin_entry(x: u64) -> u64; }\nfn main() { println!(\"v={}\", unsafe { plugin_entry(7) }); }\n");

        let (dep_rlib, rs_rlib, reg_rlib, mid_rlib) = (dir.join("libforge_dep.rlib"), dir.join("libreg_state.rlib"), dir.join("libreg.rlib"), dir.join("libopaque_mid.rlib"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=forge_dep"]).arg(&dep_rs).arg("-o").arg(&dep_rlib).env("FORGE_LTO", "1"), "dep");
        assert!(sidecar(&dep_rlib).is_file());
        run_ok(clean_rustc().args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=reg_state"]).arg(&reg_state_rs).arg("-o").arg(&rs_rlib), "reg_state");
        run_ok(clean_rustc().args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=reg", "--extern", &format!("reg_state={}", rs_rlib.display())]).arg(&reg_rs).arg("-o").arg(&reg_rlib), "reg");
        run_ok(clean_rustc().args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=opaque_mid", "--extern", &format!("forge_dep={}", dep_rlib.display())]).arg(&mid_rs).arg("-o").arg(&mid_rlib), "mid");

        let libdir = target_libdir();
        let lib_var = if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
        let run_host = |sub: &Path, expected: &str| {
            let bin = sub.join("host");
            run_ok(clean_rustc().args(["--edition=2024", "-O", "-Cprefer-dynamic", "-L"]).arg(sub).arg(&host_rs).arg("-o").arg(&bin), "host");
            assert_eq!(run_stdout(&bin, &[], &[(lib_var, &format!("{}:{libdir}", sub.display()))]).trim(), expected);
        };
        let check_exports = |dylib: &Path| {
            let ex = read_dylib_exports(dylib);
            assert_eq!(ex.len(), 2, "{ex:?}");
            assert!(ex[0] == "plugin_entry" && ex[1].starts_with("rust_metadata_my_plugin_"), "{ex:?}");
        };

        // 1. Malformed FORGE_DYLIB_EXPORTS fails loudly.
        let bad = forge_rustc(&plugin).args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin", "-L"]).arg(dir.path())
            .args(["--extern", &format!("forge_dep={}", dep_rlib.display()), "--extern", &format!("opaque_mid={}", mid_rlib.display()), "--extern", &format!("reg_state={}", rs_rlib.display()), "--extern", &format!("reg={}", reg_rlib.display())])
            .arg(&dylib_rs).arg("-o").arg(dir.join(format!("bad.{ext}")))
            .env("FORGE_LTO", "1").env("FORGE_DYLIB_LTO", "1").env("FORGE_DYLIB_EXPORTS", "plugin_*_bad").output().unwrap();
        assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stderr).contains("FORGE_DYLIB_EXPORTS"));

        // 2. Merged + opaque (cache miss, cache hit, FORGE_LTO_PRUNE=1) + nm check.
        let cache = dir.join("lto-cache");
        std::fs::create_dir_all(&cache).unwrap();
        for (lbl, hit, prune) in [("miss", false, false), ("hit", true, false), ("prune", false, true)] {
            let sub = dir.join(lbl);
            std::fs::create_dir_all(&sub).unwrap();
            let dylib = sub.join(format!("libmy_plugin.{ext}"));
            let mut cmd = forge_rustc(&plugin);
            cmd.args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin", "-L"]).arg(dir.path())
                .args(["--extern", &format!("forge_dep={}", dep_rlib.display()), "--extern", &format!("opaque_mid={}", mid_rlib.display()), "--extern", &format!("reg_state={}", rs_rlib.display()), "--extern", &format!("reg={}", reg_rlib.display())])
                .arg(&dylib_rs).arg("-o").arg(&dylib)
                .env("FORGE_LTO", "1").env("FORGE_DYLIB_LTO", "1").env("FORGE_DYLIB_EXPORTS", "plugin_entry, rust_metadata_*").env("FORGE_TIME", "1");
            if prune { cmd.env("FORGE_LTO_PRUNE", "1"); } else { cmd.env("__FORGE_LTO_CACHE", &cache).env("__FORGE_LTO_CACHE_ID", "dylib-exp-v1"); }
            let out = run_ok(&mut cmd, lbl);
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(err.contains(if hit { "whole program from the store" } else { "whole program of 2 crates" }), "{lbl}: {err}");
            assert!(!err.contains("FORGE_DYLIB_EXPORTS: pattern"), "{lbl}: {err}");
            check_exports(&dylib);
            if lbl == "miss" {
                let nm_args: &[&str] = if cfg!(target_os = "macos") { &["-gU"] } else { &["-D", "--defined-only"] };
                let nm = String::from_utf8_lossy(&run_ok(std::process::Command::new("nm").args(nm_args).arg(&dylib), "nm").stdout).into_owned();
                for hidden in ["pub_helper", "for_opaque", "unused_sentinel", "dep_unwanted", "plugin_internal_pub", "plugin_unwanted", "opaque_entry"] {
                    assert!(!nm.contains(hidden), "leaked `{hidden}`:\n{nm}");
                }
            }
            run_host(&sub, "v=1140");
        }

        // 3. Fallback path (no Forge deps): `#[used]` ctor runs + unmatched-pattern warns once.
        let fb = dir.join("fb");
        std::fs::create_dir_all(&fb).unwrap();
        let fb_dylib = fb.join(format!("libmy_plugin.{ext}"));
        let fb_out = run_ok(
            forge_rustc(&plugin).args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin", "-L"]).arg(dir.path())
                .args(["--extern", &format!("reg_state={}", rs_rlib.display()), "--extern", &format!("reg={}", reg_rlib.display())])
                .arg(&fb_rs).arg("-o").arg(&fb_dylib)
                .env("FORGE_LTO", "1").env("FORGE_DYLIB_LTO", "1").env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*,_fb_typo"),
            "fb",
        );
        let fb_err = String::from_utf8_lossy(&fb_out.stderr);
        assert_eq!(fb_err.matches("FORGE_DYLIB_EXPORTS: pattern").count(), 1, "{fb_err}");
        assert!(fb_err.contains("`_fb_typo`") && fb_err.contains("canonical symbol names without a Mach-O leading `_`"));
        check_exports(&fb_dylib);
        run_host(&fb, "v=1008");

        // 4. Split `-Zno-link` + `-Zlink-only`: `.forge-linked-drop` created, applied, cleaned up; warning fires only at link time.
        let sp = dir.join("split");
        std::fs::create_dir_all(&sp).unwrap();
        let nl = run_ok(
            forge_rustc(&plugin).args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin", "-Zno-link", "-L"]).arg(dir.path())
                .args(["--extern", &format!("forge_dep={}", dep_rlib.display()), "--extern", &format!("opaque_mid={}", mid_rlib.display()), "--extern", &format!("reg_state={}", rs_rlib.display()), "--extern", &format!("reg={}", reg_rlib.display())])
                .arg(&dylib_rs).arg("--out-dir").arg(&sp)
                .env("FORGE_LTO", "1").env("FORGE_DYLIB_LTO", "1").env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*,_split_typo"),
            "no-link",
        );
        assert!(!String::from_utf8_lossy(&nl.stderr).contains("FORGE_DYLIB_EXPORTS: pattern"));
        assert!(std::fs::read_dir(&sp).unwrap().flatten().any(|e| e.path().to_string_lossy().ends_with(".forge-linked-drop")));
        let rlink = std::fs::read_dir(&sp).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|e| e == "rlink")).unwrap();
        let sp_dylib = sp.join(format!("libmy_plugin.{ext}"));
        let lo = run_ok(
            forge_rustc(&plugin).arg("-Zlink-only").arg(&rlink).arg("-o").arg(&sp_dylib)
                .env("FORGE_DYLIB_LTO", "1").env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*,_split_typo"),
            "link-only",
        );
        let lo_err = String::from_utf8_lossy(&lo.stderr);
        assert_eq!(lo_err.matches("FORGE_DYLIB_EXPORTS: pattern").count(), 1, "{lo_err}");
        assert!(!std::fs::read_dir(&sp).unwrap().flatten().any(|e| e.path().to_string_lossy().ends_with(".forge-linked-drop")));
        check_exports(&sp_dylib);
        run_host(&sp, "v=1140");
    }

    /// Native Forge PGO end-to-end: multi-crate (`rlib` + `bin`), `FORGE_PGO_GEN` validation, `FORGE_PGO_GEN_OUT`
    /// override, single `.fprof` vs dir `FORGE_PGO_USE`, hot/cold section placement, B3/B4 `*.cold.*` outlining,
    /// switch peeling, and `panic=unwind` + `Drop` across cold functions and outlined cold regions.
    #[cfg(unix)]
    #[test]
    fn native_pgo_executable_multicrate_and_b3_b4_end_to_end() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("pgo-exe-e2e");
        let (prof, ov, use_dir) = (dir.join("prof"), dir.join("ov"), dir.join("use"));
        std::fs::create_dir_all(&use_dir).unwrap();

        let lib_rs = dir.write("pgo_lib.rs", r#"
#[unsafe(no_mangle)] #[inline(never)] pub extern "C" fn lib_hot(x: u64) -> u64 { x.wrapping_mul(5).wrapping_add(11) }
#[unsafe(no_mangle)] #[inline(never)] pub extern "C" fn lib_cold(x: u64) -> u64 { x.wrapping_mul(97).wrapping_add(3) }
"#);
        let app_rs = dir.write("pgo_app.rs", r#"
use std::{hint::black_box, panic::{AssertUnwindSafe, catch_unwind}, sync::atomic::{AtomicU64, Ordering}};
static DROPS: AtomicU64 = AtomicU64::new(0);
struct Guard(u64);
impl Drop for Guard { #[inline(never)] fn drop(&mut self) { DROPS.fetch_add(self.0, Ordering::Relaxed); } }

#[unsafe(no_mangle)] #[inline(never)] pub extern "C" fn hot_caller(n: u64) -> u64 { (0..n).fold(0u64, |s, i| s.wrapping_add(pgo_lib::lib_hot(black_box(i)))) }
#[unsafe(no_mangle)] #[inline(never)] pub extern "C" fn cold_never(x: u64) -> u64 { pgo_lib::lib_cold(x).wrapping_add(1000) }
#[unsafe(no_mangle)] #[inline(never)] pub fn cold_panic(t: bool) -> u64 { let _g = Guard(1); if t { panic!("cold_boom"); } cold_never(5) }
#[unsafe(no_mangle)] #[inline(never)] pub fn hot_with_split(x: u64, mode: u32) -> u64 {
    let _g = Guard(1);
    if mode == 99 {
        let mut v = x.wrapping_mul(0x9e37_79b9).wrapping_add(17);
        v ^= v >> 7; v = v.wrapping_mul(0xbf58_476d) ^ (v >> 13);
        v = v.wrapping_add(x.rotate_left(9)).wrapping_mul(0x94d0_49bb) ^ (v >> 11);
        v = v.wrapping_add(black_box(v));
        if x & 1 == 1 { panic!("split_boom_{v}"); }
        return v.wrapping_add(12345);
    }
    match mode { 0 => x+11, 1 => x*3+7, 2 => x.wrapping_sub(5), 3 => x*5+1, 4 => x^0x55aa, 5 => x.rotate_left(3), _ => x+99 }
}
fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("cold") => println!("cold={} uc={}", cold_never(black_box(10)), catch_unwind(AssertUnwindSafe(|| cold_panic(true))).is_err()),
        Some("split_ret") => {
            let v = (0..32u64).find_map(|x| catch_unwind(AssertUnwindSafe(|| hot_with_split(black_box(x), black_box(99)))).ok()).unwrap();
            println!("sr={v} d={}", DROPS.load(Ordering::Relaxed));
        }
        Some("split_panic") => {
            let ok = (0..32u64).any(|x| catch_unwind(AssertUnwindSafe(|| hot_with_split(black_box(x), black_box(99)))).is_err());
            println!("sp={ok} d={}", DROPS.load(Ordering::Relaxed));
        }
        _ => {
            let mut s = hot_caller(black_box(200));
            for i in 0..400u64 { s = s.wrapping_add(hot_with_split(black_box(i), black_box(if i % 10 < 8 { 3 } else { (i % 6) as u32 }))); }
            println!("train={s}");
        }
    }
}
"#);

        // 1. Reject `.fprof` path and regular file for FORGE_PGO_GEN.
        let reg_file = dir.write("not_dir", "x");
        for bad in [dir.join("single.fprof"), reg_file] {
            let out = forge_rustc(&plugin).args(["--edition=2024", "--crate-name=pgo_lib", "--crate-type=rlib", "-O"]).arg(&lib_rs).arg("-o").arg(dir.join("bad.rlib")).env("FORGE_PGO_GEN", &bad).output().unwrap();
            assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("output directory"));
        }

        // 2. Build & train instrumented rlib + bin.
        let (gen_rlib, gen_bin) = (dir.join("libpgo_lib_gen.rlib"), dir.exe("pgo_gen"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "--crate-name=pgo_lib", "--crate-type=rlib", "-O"]).arg(&lib_rs).arg("-o").arg(&gen_rlib).env("FORGE_PGO_GEN", &prof), "lib gen");
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "--crate-name=pgo_app", "-O", "-Cpanic=unwind", "--extern", &format!("pgo_lib={}", gen_rlib.display())]).arg(&app_rs).arg("-o").arg(&gen_bin).env("FORGE_PGO_GEN", &prof), "bin gen");
        let exp_train = run_stdout(&gen_bin, &[], &[]).trim().to_string();
        let exp_cold = run_stdout(&gen_bin, &["cold"], &[]).trim().to_string();
        let exp_sr = run_stdout(&gen_bin, &["split_ret"], &[]).trim().to_string();
        let exp_sp = run_stdout(&gen_bin, &["split_panic"], &[]).trim().to_string();
        assert!(exp_cold.ends_with("uc=true") && exp_sp.starts_with("sp=true d="));

        // Clean profile & run ONLY hot training + FORGE_PGO_GEN_OUT override.
        let _ = std::fs::remove_dir_all(&prof);
        assert_eq!(run_stdout(&gen_bin, &[], &[]).trim(), exp_train);
        assert_eq!(run_stdout(&gen_bin, &[], &[("FORGE_PGO_GEN_OUT", ov.to_str().unwrap())]).trim(), exp_train);
        assert!(ir::pgo::PgoProfile::load(&ov).unwrap().files_loaded() >= 2);
        let profile = ir::pgo::PgoProfile::load(&prof).unwrap();
        assert!(profile.files_loaded() >= 2 && profile.files_ignored() == 0);
        let has_nz = |n: &str| profile.iter().find(|f| f.name == n).unwrap().counters.iter().any(|&c| c > 0);
        assert!(has_nz("lib_hot") && has_nz("hot_caller") && !has_nz("lib_cold") && !has_nz("cold_never") && !has_nz("cold_panic"));

        // 3. Rebuild with FORGE_PGO_USE (single .fprof for lib, dir for bin).
        let single_fprof = dir.join("merged.fprof");
        std::fs::write(&single_fprof, profile.write_bytes()).unwrap();
        let (use_rlib, use_bin) = (use_dir.join("libpgo_lib.rlib"), use_dir.join("pgo_use"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "--crate-name=pgo_lib", "--crate-type=rlib", "-O"]).arg(&lib_rs).arg("-o").arg(&use_rlib).env("FORGE_PGO_USE", &single_fprof), "lib use");
        let use_out = run_ok(
            forge_rustc(&plugin).args(["--edition=2024", "--crate-name=pgo_app", "-O", "-Cpanic=unwind", "-Csave-temps", "--extern", &format!("pgo_lib={}", use_rlib.display())])
                .arg(&app_rs).arg("-o").arg(&use_bin).env("FORGE_PGO_USE", &prof).env("FORGE_TIME", "1"),
            "bin use",
        );
        assert!(String::from_utf8_lossy(&use_out.stderr).contains("[forge] pgo: matched"));

        assert_eq!(run_stdout(&use_bin, &[], &[]).trim(), exp_train);
        assert_eq!(run_stdout(&use_bin, &["cold"], &[]).trim(), exp_cold);
        assert_eq!(run_stdout(&use_bin, &["split_ret"], &[]).trim(), exp_sr);
        assert_eq!(run_stdout(&use_bin, &["split_panic"], &[]).trim(), exp_sp);

        // 4. Verify hot/cold section separation + outlined `hot_with_split.cold.*`.
        let objs: Vec<PathBuf> = std::fs::read_dir(&use_dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "o")).collect();
        let inspect = if cfg!(target_os = "macos") { vec![use_bin] } else { objs.clone() };
        let (hs, cs, ps) = (sym_section_in(&inspect, "hot_caller"), sym_section_in(&inspect, "cold_never"), sym_section_in(&inspect, "cold_panic"));
        if cfg!(target_os = "macos") {
            assert_eq!((hs.as_str(), cs.as_str(), ps.as_str()), ("__text", "__text_cold", "__text_cold"));
        } else {
            assert!(hs.starts_with(".text") && !hs.starts_with(".text.unlikely"));
            assert_eq!((cs.as_str(), ps.as_str()), (".text.unlikely.cold_never", ".text.unlikely.cold_panic"));
        }
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        let mut found_split = false;
        for p in &objs {
            let b = std::fs::read(p).unwrap();
            let obj = object::File::parse(&*b).unwrap();
            for s in obj.symbols() {
                if let (Ok(n), Some(idx)) = (s.name(), s.section_index()) && n.contains("hot_with_split.cold.") {
                    let sec = obj.section_by_index(idx).unwrap().name().unwrap();
                    assert!(if cfg!(target_os = "macos") { sec == "__text_cold" } else { sec.starts_with(".text.unlikely.") }, "{n} in {sec}");
                    found_split = true;
                }
            }
        }
        assert!(found_split, "missing hot_with_split.cold.*");
    }

    #[cfg(unix)]
    #[test]
    fn native_pgo_rust_dylib_lto_end_to_end() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("pgo-dylib-e2e");
        let (prof, gen_d, use_d, ext) = (dir.join("prof"), dir.join("gen"), dir.join("use"), dylib_ext());
        std::fs::create_dir_all(&gen_d).unwrap();
        std::fs::create_dir_all(&use_d).unwrap();

        let dep_rs = dir.write("pgo_dep.rs", r#"
#[inline(never)] pub fn dep_hot(x: u64) -> u64 { (0..8u64).fold(x, |v, i| v.wrapping_mul(3).wrapping_add(i + 1)) }
#[inline(never)] pub fn dep_cold(x: u64) -> u64 { x.wrapping_mul(0x1234_5678).wrapping_add(99) }
"#);
        let dylib_rs = dir.write("pgo_plugin.rs", r#"
#[unsafe(no_mangle)] pub extern "C" fn pgo_plugin_entry(mode: u64, x: u64) -> u64 {
    if mode == 0 { (0..64u64).fold(0u64, |a, i| a.wrapping_add(pgo_dep::dep_hot(x.wrapping_add(i)))) } else { pgo_dep::dep_cold(x) }
}
"#);
        let host_rs = dir.write("host.rs", r#"
#[link(name = "pgo_plugin", kind = "dylib")] unsafe extern "C" { fn pgo_plugin_entry(mode: u64, x: u64) -> u64; }
fn main() { let m = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0); println!("r={}", unsafe { pgo_plugin_entry(m, 11) }); }
"#);
        let dep_rlib = dir.join("libpgo_dep.rlib");
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "--crate-name=pgo_dep", "--crate-type=rlib", "-O", "-Cprefer-dynamic"]).arg(&dep_rs).arg("-o").arg(&dep_rlib).env("FORGE_LTO", "1"), "dep");

        let build_dylib = |out_d: &Path, env_k: &str, extra: &[&str]| {
            let p = out_d.join(format!("libpgo_plugin.{ext}"));
            let out = run_ok(
                forge_rustc(&plugin).args(["--edition=2024", "--crate-name=pgo_plugin", "--crate-type=dylib", "-O", "-Cprefer-dynamic", "--extern", &format!("pgo_dep={}", dep_rlib.display())])
                    .args(extra).arg(&dylib_rs).arg("-o").arg(&p)
                    .env("FORGE_LTO", "1").env("FORGE_DYLIB_LTO", "1").env("FORGE_DYLIB_EXPORTS", "pgo_plugin_entry,rust_metadata_*").env(env_k, &prof).env("FORGE_TIME", "1"),
                env_k,
            );
            (p, String::from_utf8_lossy(&out.stderr).into_owned())
        };
        let libdir = target_libdir();
        let lib_var = if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
        let run_in = |d: &Path, mode: &str| {
            let bin = d.join("host");
            run_ok(clean_rustc().args(["--edition=2024", "-Cprefer-dynamic", "-L"]).arg(d).arg(&host_rs).arg("-o").arg(&bin), "host");
            run_stdout(&bin, &[mode], &[(lib_var, &format!("{}:{libdir}", d.display()))]).trim().to_string()
        };

        build_dylib(&gen_d, "FORGE_PGO_GEN", &[]);
        let train = run_in(&gen_d, "0");
        let profile = ir::pgo::PgoProfile::load(&prof).unwrap();
        assert!(profile.files_loaded() >= 1);
        assert!(profile.iter().any(|f| f.name == "pgo_plugin_entry" && f.counters.iter().any(|&c| c > 0)));
        assert!(profile.iter().any(|f| f.name.contains("dep_hot") && f.counters.iter().any(|&c| c > 0)));
        assert!(profile.iter().any(|f| f.name.contains("dep_cold") && f.counters.iter().all(|&c| c == 0)));

        let (use_dylib, use_err) = build_dylib(&use_d, "FORGE_PGO_USE", &["-Csave-temps"]);
        assert!(use_err.contains("[forge] pgo: matched"));
        assert_eq!(run_in(&use_d, "0"), train);
        assert_eq!(run_in(&use_d, "1"), format!("r={}", 11u64.wrapping_mul(0x1234_5678).wrapping_add(99)));

        let inspect = if cfg!(target_os = "macos") {
            vec![use_dylib]
        } else {
            std::fs::read_dir(&use_d).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "o")).collect()
        };
        let esec = sym_section_in(&inspect, "pgo_plugin_entry");
        assert!(if cfg!(target_os = "macos") { esec == "__text" } else { esec.starts_with(".text") && !esec.starts_with(".text.unlikely.") });
        use object::{Object as _, ObjectSection as _};
        let has_cold = inspect.iter().any(|p| {
            let b = std::fs::read(p).unwrap();
            object::File::parse(&*b).unwrap().sections().any(|s| {
                s.name().is_ok_and(|n| if cfg!(target_os = "macos") { n == "__text_cold" } else { n.starts_with(".text.unlikely.") })
                    && !s.data().unwrap().is_empty()
            })
        });
        assert!(has_cold, "expected non-empty cold text section in PGO dylib");
    }

    #[cfg(unix)]
    #[test]
    fn partial_lto_across_opaque_llvm_crate_end_to_end() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("partial-lto");
        let dep_rs = dir.write("forge_dep.rs", r#"
use std::sync::atomic::{AtomicU64, Ordering};
static PRIV_CTR: AtomicU64 = AtomicU64::new(10);
pub static SHARED: AtomicU64 = AtomicU64::new(100);
static UNTOUCHED: AtomicU64 = AtomicU64::new(77);
#[inline] pub fn bump(d: u64) -> u64 { PRIV_CTR.fetch_add(d, Ordering::SeqCst) }
#[inline] pub fn read_ctr() -> u64 { PRIV_CTR.load(Ordering::SeqCst) }
#[inline] pub fn read_unt() -> u64 { UNTOUCHED.load(Ordering::SeqCst) }
#[inline(never)] pub fn used_by_llvm_only(x: u64) -> u64 { x.wrapping_mul(7).wrapping_add(3) }
#[inline(never)] pub fn used_by_exe_only(x: u64) -> u64 { x.wrapping_mul(11).wrapping_add(5) }
#[inline(never)] pub fn generic_op<T: Copy + Into<u64>>(v: T) -> u64 { v.into().wrapping_mul(3).wrapping_add(1) }
#[inline(never)] pub fn unused_dead_sentinel(x: u64) -> u64 { x.wrapping_mul(0x9e37_79b9) ^ 0xdead_beef }
"#);
        let mid_rs = dir.write("llvm_mid.rs", r#"
use std::sync::atomic::Ordering;
pub use forge_dep::used_by_exe_only as reexported;
#[inline(never)] pub fn mid_entry(x: u64) -> u64 {
    let a = forge_dep::used_by_llvm_only(x) + forge_dep::generic_op(x as u32) + forge_dep::bump(32);
    forge_dep::SHARED.fetch_add(23, Ordering::SeqCst);
    a
}
"#);
        let exe_rs = dir.write("forge_exe.rs", r#"
use std::sync::atomic::Ordering;
fn main() {
    println!("{} {} {} {} {}", llvm_mid::mid_entry(7), llvm_mid::reexported(9) + forge_dep::generic_op(7u32),
        forge_dep::read_ctr(), forge_dep::SHARED.load(Ordering::SeqCst), forge_dep::read_unt());
}
"#);
        for (lbl, cli, lto_arg, prune) in [("env-eager", false, None, false), ("env-prune", false, None, true), ("cli-thin", true, Some("thin"), false), ("cli-fat", true, Some("fat"), false)] {
            let sub = dir.join(lbl);
            std::fs::create_dir_all(&sub).unwrap();
            let (dep, mid, bin) = (sub.join("libforge_dep.rlib"), sub.join("libllvm_mid.rlib"), sub.join("forge_exe"));
            let mut dc = forge_rustc(&plugin);
            dc.args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=forge_dep"]).arg(&dep_rs).arg("-o").arg(&dep);
            if cli { dc.arg("-Clinker-plugin-lto"); } else { dc.env("FORGE_LTO", "1"); }
            run_ok(&mut dc, lbl);
            assert!(sidecar(&dep).is_file());
            run_ok(clean_rustc().args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=llvm_mid", "--extern", &format!("forge_dep={}", dep.display())]).arg(&mid_rs).arg("-o").arg(&mid), lbl);
            assert!(!sidecar(&mid).is_file());

            let mut ec = forge_rustc(&plugin);
            ec.args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-name=forge_exe", "-L"]).arg(&sub)
                .args(["--extern", &format!("forge_dep={}", dep.display()), "--extern", &format!("llvm_mid={}", mid.display())])
                .arg(&exe_rs).arg("-o").arg(&bin).env("FORGE_TIME", "1");
            if let Some(a) = lto_arg { ec.arg(format!("-Clto={a}")); } else { ec.env("FORGE_LTO", "1"); }
            if prune { ec.env("FORGE_LTO_PRUNE", "1"); }
            let err = String::from_utf8_lossy(&run_ok(&mut ec, lbl).stderr).into_owned();
            assert!(!err.contains("has no Forge IR") && err.contains("whole program of 2 crates") && err.contains("1 opaque crate pinning") && !err.contains("dylib exporting"), "{lbl}: {err}");
            assert_eq!(run_stdout(&bin, &[], &[]).trim(), "84 126 42 123 77", "{lbl}");
            let nm = String::from_utf8_lossy(&run_ok(std::process::Command::new("nm").arg(&bin), "nm").stdout).into_owned();
            assert!(nm.contains("used_by_llvm_only") && !nm.contains("unused_dead_sentinel"), "{lbl}");
        }

        // Bitcode-only `-Clinker-plugin-lto` rlib fails scan and falls back cleanly.
        let bc = dir.join("bc");
        std::fs::create_dir_all(&bc).unwrap();
        let (dep, bc_rlib) = (dir.join("env-eager/libforge_dep.rlib"), bc.join("libllvm_mid.rlib"));
        run_ok(clean_rustc().args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clinker-plugin-lto", "--crate-type=rlib", "--crate-name=llvm_mid", "--extern", &format!("forge_dep={}", dep.display())]).arg(&mid_rs).arg("-o").arg(&bc_rlib), "bc");
        let fmt = if cfg!(target_os = "macos") { object::BinaryFormat::MachO } else { object::BinaryFormat::Elf };
        assert_eq!(scan_opaque_rlib_refs_for(&bc_rlib, fmt, cfg!(target_os = "macos")), Err(()));
        let fb = run_ok(
            forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clinker=true", "--crate-name=forge_exe", "-L"]).arg(dir.join("env-eager"))
                .args(["--extern", &format!("forge_dep={}", dep.display()), "--extern", &format!("llvm_mid={}", bc_rlib.display())])
                .arg(&exe_rs).arg("-o").arg(bc.join("exe")).env("FORGE_LTO", "1"),
            "bc-fb",
        );
        assert!(String::from_utf8_lossy(&fb.stderr).contains("FORGE_LTO: crate `llvm_mid` has no Forge IR: building without the whole-program step"));
    }

    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[test]
    fn lto_blocks_cross_target_feature_inlining_end_to_end() {
        let Some(plugin) = plugin() else { return };
        let feat = if cfg!(target_arch = "aarch64") { "dotprod" } else { "aes" };
        let dir = ScratchDir::new("lto-tf");
        let dep_rs = dir.write("tf_dep.rs", &format!(r#"
#[target_feature(enable = "{feat}")] #[inline] #[unsafe(no_mangle)] pub unsafe fn dep_feat_helper(x: u64) -> u64 {{ x.wrapping_mul(3).wrapping_add(11) }}
#[inline(always)] pub fn dep_base_helper(x: u64) -> u64 {{ x.wrapping_add(7) }}
"#));
        let exe_rs = dir.write("tf_exe.rs", &format!(r#"
#[inline(never)] #[unsafe(no_mangle)] fn tf_base_caller(x: u64) -> u64 {{ tf_dep::dep_base_helper(unsafe {{ tf_dep::dep_feat_helper(x) }}) }}
#[target_feature(enable = "{feat}")] #[inline(never)] #[unsafe(no_mangle)] unsafe fn tf_feat_caller(x: u64) -> u64 {{ tf_dep::dep_base_helper(unsafe {{ tf_dep::dep_feat_helper(x) }}) }}
fn main() {{ let x = std::hint::black_box(5u64); let _ = (tf_base_caller(x), unsafe {{ tf_feat_caller(x) }}); }}
"#));
        let dep_rlib = dir.join("libtf_dep.rlib");
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=tf_dep"]).arg(&dep_rs).arg("-o").arg(&dep_rlib).env("FORGE_LTO", "1"), "tf_dep");
        let (decoded, off) = ir::sidecar::decode_split(std::fs::read(sidecar(&dep_rlib)).unwrap()).unwrap();
        let dep_mod = ir::sidecar::decode_wire_module(&decoded[off..]).unwrap();
        let f = dep_mod.decls.funcs.iter().find(|f| f.name.ends_with("dep_feat_helper")).unwrap();
        assert!(f.target_features().iter().any(|x| x == feat));

        let out = run_ok(
            forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "--crate-name=tf_exe", "-L"]).arg(dir.path())
                .args(["--extern", &format!("tf_dep={}", dep_rlib.display())]).arg(&exe_rs).arg("-o").arg(dir.exe("tf_exe"))
                .env("FORGE_LTO", "1").env("FORGE_PRINT_AFTER", "compact").env("FORGE_PRINT_FUNC", "tf_"),
            "tf_exe",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        let last = |n: &str| stderr.split("; after compact\n").filter(|c| c.starts_with("func @") && c.lines().next().is_some_and(|l| l.contains(n))).last().unwrap();
        let (base_ir, feat_ir) = (last("tf_base_caller"), last("tf_feat_caller"));
        assert!(base_ir.contains("call @") && base_ir.contains("dep_feat_helper") && !base_ir.contains("dep_base_helper"), "{base_ir}");
        assert!(!feat_ir.contains("call @"), "{feat_ir}");
    }

    #[cfg(unix)]
    #[test]
    fn cli_lto_staticlib_end_to_end() {
        use object::{Object as _, ObjectSymbol as _, read::{ReadCache, archive::ArchiveFile}};
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("cli-lto-staticlib");
        let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
        let c_src = dir.write("c_helper.c", "unsigned forge_c_helper_add(unsigned x) { return x + 7; }\n");
        let (c_o, c_a) = (dir.join("c_helper.o"), dir.join("libforge_c_helper.a"));
        run_ok(std::process::Command::new(&cc).args(["-c", "-O2"]).arg(&c_src).arg("-o").arg(&c_o), "cc");
        run_ok(std::process::Command::new("ar").args(["rcs"]).arg(&c_a).arg(&c_o), "ar");

        let dep_rs = dir.write("forge_dep.rs", r#"
#[link(name = "forge_c_helper", kind = "static", modifiers = "+bundle")] unsafe extern "C" { fn forge_c_helper_add(x: u32) -> u32; }
#[unsafe(no_mangle)] pub extern "C" fn forge_dep_export(n: u32) -> u32 { unsafe { forge_c_helper_add(format!("dep:{n}").len() as u32 + n) } }
pub fn val(n: u32) -> u32 { (0..3).map(|i| format!("{}-{i}", n + i)).collect::<Vec<_>>().join(",").len() as u32 + unsafe { forge_c_helper_add(n) } }
"#);
        let op_rs = dir.write("opaque_dep.rs", r#"
#[unsafe(no_mangle)] pub extern "C" fn opaque_dep_export(n: u32) -> u32 { format!("opaque:{n}").len() as u32 + n }
#[used] #[unsafe(no_mangle)] pub static OPAQUE_USED_MAGIC: u32 = 0x55aa_1234;
pub fn val(n: u32) -> u32 { n.wrapping_mul(3) + 1 }
"#);
        let sl_rs = dir.write("forge_sl.rs", "#[unsafe(no_mangle)] pub extern \"C\" fn forge_sl_entry(n: u32) -> u32 { let v = dep::val(n) + opaque_dep::val(n); format!(\"sl:{v}\").len() as u32 + v }\n");
        let main_c = dir.write("main.c", r#"
#include <stdio.h>
#include <stdlib.h>
extern unsigned forge_sl_entry(unsigned); extern unsigned forge_dep_export(unsigned); extern unsigned opaque_dep_export(unsigned); extern const unsigned OPAQUE_USED_MAGIC;
int main(int c, char **v) { unsigned n = c > 1 ? (unsigned)strtoul(v[1], 0, 10) : 10u; printf("%u %u %u %x\n", forge_sl_entry(n), forge_dep_export(n), opaque_dep_export(n), OPAQUE_USED_MAGIC); return 0; }
"#);

        for (lbl, flags) in [
            ("unwind-thin", &["-Clto=thin"][..]), ("abort-thin", &["-Cpanic=abort", "-Clto=thin"]),
            ("abort-fat", &["-Cpanic=abort", "-Clto=fat"]), ("thin-lplto", &["-Clto=thin", "-Clinker-plugin-lto"]),
        ] {
            let sub = dir.join(lbl);
            std::fs::create_dir_all(&sub).unwrap();
            let abort = flags.contains(&"-Cpanic=abort").then_some("-Cpanic=abort");
            let (dep_rlib, op_rlib, archive) = (sub.join("libforge_dep.rlib"), sub.join("libopaque_dep.rlib"), sub.join("libforge_sl.a"));
            run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "--crate-type=rlib", "--crate-name=forge_dep", &format!("-Lnative={}", dir.display())]).args(abort).arg(&dep_rs).arg("-o").arg(&dep_rlib), lbl);
            run_ok(clean_rustc().args(["--edition=2024", "-Copt-level=2", "--crate-type=rlib", "--crate-name=opaque_dep"]).args(abort).arg(&op_rs).arg("-o").arg(&op_rlib), lbl);
            run_ok(
                forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "--crate-type=staticlib", "--crate-name=forge_sl"]).args(flags)
                    .args(["--extern", &format!("dep={}", dep_rlib.display()), "--extern", &format!("opaque_dep={}", op_rlib.display())])
                    .arg(&sl_rs).arg("-o").arg(&archive),
                lbl,
            );
            let f = ReadCache::new(std::fs::File::open(&archive).unwrap());
            let (mut c_defs, mut dep_defs, mut has_sl) = (0, 0, false);
            for m in ArchiveFile::parse(&f).unwrap().members().flatten() {
                if let Ok(d) = m.data(&f) && let Ok(o) = object::File::parse(d) {
                    for s in o.symbols().filter(|s| s.is_definition()).filter_map(|s| s.name().ok()) {
                        if s == "forge_c_helper_add" || s == "_forge_c_helper_add" { c_defs += 1; }
                        if s == "forge_dep_export" || s == "_forge_dep_export" { dep_defs += 1; }
                        if s.contains("forge_sl_entry") { has_sl = true; }
                    }
                }
            }
            assert!((c_defs, dep_defs, has_sl) == (1, 1, true), "{lbl}: c={c_defs} dep={dep_defs}");
            let exe = sub.join("prog");
            let mut cc_cmd = std::process::Command::new(&cc);
            cc_cmd.arg(&main_c).arg(&archive).arg("-o").arg(&exe);
            if !cfg!(target_os = "macos") { cc_cmd.args(["-lpthread", "-ldl", "-lm"]); }
            run_ok(&mut cc_cmd, lbl);
            // n=10: dep::val(10)=14+17=31, opaque_dep::val(10)=31 -> v=62, len("sl:62")+62=67; dep_export=23; opaque_export=19.
            assert_eq!(run_stdout(&exe, &["10"], &[]).trim(), "67 23 19 55aa1234", "{lbl}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn cli_lto_cdylib_and_crate_type_rejection_end_to_end() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("cli-lto-cdylib");
        let ext = dylib_ext();
        let init_sec = if cfg!(target_os = "macos") { "__DATA,__mod_init_func" } else { ".init_array" };

        let state_rs = dir.write("reg_state.rs", "use std::sync::atomic::{AtomicU32, Ordering};\npub static S: AtomicU32 = AtomicU32::new(0);\npub fn get() -> u32 { S.load(Ordering::SeqCst) }\n");
        let dep_rs = dir.write("forge_dep.rs", &format!(r#"
use std::sync::atomic::Ordering;
extern "C" fn ctor() {{ reg_state::S.store(7, Ordering::SeqCst); }}
#[used] #[unsafe(link_section = "{init_sec}")] static INIT: extern "C" fn() = ctor;
#[used] #[unsafe(no_mangle)] pub static FORGE_DEP_USED_MARKER: u32 = 0x1234_5678;
#[unsafe(no_mangle)] pub extern "C" fn forge_dep_export(n: u32) -> u32 {{ format!("nm:{{n}}").len() as u32 + n }}
#[unsafe(export_name = "forge_dep_custom_export")] pub extern "C" fn custom(n: u32) -> u32 {{ format!("exp:{{n}}").len() as u32 + n * 2 }}
pub fn val(n: u32) -> u32 {{ (1..=n).collect::<Vec<_>>().into_iter().sum() }}
"#));
        let op_rs = dir.write("opaque_dep.rs", "#[unsafe(no_mangle)] pub extern \"C\" fn op_exp() -> u32 { 99 }\npub fn val(n: u32) -> u32 { n + 1 }\n");
        let cd_rs = dir.write("forge_cd.rs", r#"
#[unsafe(no_mangle)] pub extern "C" fn forge_cd_entry(n: u32) -> u32 { dep::val(n) + reg_state::get() }
#[unsafe(export_name = "forge_cd_custom_entry")] pub extern "C" fn local(n: u32) -> u32 { format!("cd:{n}").len() as u32 + n }
"#);
        let cd_op_rs = dir.write("cd_op.rs", "#[unsafe(no_mangle)] pub extern \"C\" fn e(n: u32) -> u32 { opaque_dep::val(n) }\n");
        let main_c = dir.write("main.c", r#"
#include <stdio.h>
extern unsigned forge_cd_entry(unsigned); extern unsigned forge_cd_custom_entry(unsigned);
extern unsigned forge_dep_export(unsigned); extern unsigned forge_dep_custom_export(unsigned);
extern const unsigned FORGE_DEP_USED_MARKER;
int main(void) { printf("%u %u %u %u %x\n", forge_cd_entry(5), forge_cd_custom_entry(5), forge_dep_export(5), forge_dep_custom_export(5), FORGE_DEP_USED_MARKER); return 0; }
"#);

        let (state_rlib, dep_rlib, op_rlib) = (dir.join("libreg_state.rlib"), dir.join("libforge_dep.rlib"), dir.join("libopaque_dep.rlib"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=reg_state"]).arg(&state_rs).arg("-o").arg(&state_rlib), "state");
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=forge_dep", "--extern", &format!("reg_state={}", state_rlib.display())]).arg(&dep_rs).arg("-o").arg(&dep_rlib), "dep");
        run_ok(clean_rustc().args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=opaque_dep"]).arg(&op_rs).arg("-o").arg(&op_rlib), "op");

        // 1. `-C lto=thin` cdylib keeps exports, export_name, #[used], and ctor.
        let cdylib = dir.join(format!("libforge_cd.{ext}"));
        run_ok(
            forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clto=thin", "--crate-type=cdylib", "--crate-name=forge_cd", "-L"]).arg(dir.path())
                .args(["--extern", &format!("dep={}", dep_rlib.display()), "--extern", &format!("reg_state={}", state_rlib.display())]).arg(&cd_rs).arg("-o").arg(&cdylib),
            "cdylib",
        );
        let exe = dir.exe("cd_prog");
        let mut cc_cmd = std::process::Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()));
        cc_cmd.arg(&main_c).arg(format!("-L{}", dir.display())).arg("-lforge_cd").arg(format!("-Wl,-rpath,{}", dir.display())).arg("-o").arg(&exe);
        if !cfg!(target_os = "macos") { cc_cmd.args(["-lpthread", "-ldl", "-lm"]); }
        run_ok(&mut cc_cmd, "cc cdylib");
        assert_eq!(run_stdout(&exe, &[], &[]).trim(), "22 9 9 15 12345678");

        // 2. Without `-C lto`, FORGE_LTO={auto,1} does not opt native cdylib into whole-program LTO.
        for mode in ["auto", "1"] {
            let out = run_ok(
                forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=cdylib", "--crate-name=forge_cd", "-L"]).arg(dir.path())
                    .args(["--extern", &format!("dep={}", dep_rlib.display()), "--extern", &format!("reg_state={}", state_rlib.display())])
                    .arg(&cd_rs).arg("-o").arg(dir.join(format!("libnoncli_{mode}.{ext}"))).env("FORGE_LTO", mode).env("FORGE_TIME", "1"),
                mode,
            );
            assert!(!String::from_utf8_lossy(&out.stderr).contains("whole program of"));
        }

        // 3. Opaque dep and -O0 unmerged dep under `-C lto` fail cleanly; multi-crate-type & dylib rejected.
        let op_out = forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clto=thin", "--crate-type=cdylib", "--crate-name=cd_op", "--extern", &format!("opaque_dep={}", op_rlib.display())]).arg(&cd_op_rs).arg("-o").arg(dir.join(format!("op.{ext}"))).output().unwrap();
        assert!(!op_out.status.success() && String::from_utf8_lossy(&op_out.stderr).contains("requires every non-sysroot static dependency to merge into LTO"));
        let o0_out = forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=0", "-Cpanic=abort", "-Clto=thin", "--crate-type=cdylib", "--crate-name=forge_cd", "-L"]).arg(dir.path())
            .args(["--extern", &format!("dep={}", dep_rlib.display()), "--extern", &format!("reg_state={}", state_rlib.display())]).arg(&cd_rs).arg("-o").arg(dir.join(format!("o0.{ext}"))).output().unwrap();
        assert!(!o0_out.status.success() && String::from_utf8_lossy(&o0_out.stderr).contains("requires every non-sysroot static dependency to merge into LTO"));

        let multi = dir.write("multi.rs", "#[unsafe(no_mangle)] pub extern \"C\" fn e() -> u32 { 1 }\n");
        for types in [&["staticlib", "cdylib"][..], &["staticlib", "rlib"], &["cdylib", "rlib"], &["dylib"]] {
            let mut cmd = forge_rustc(&plugin);
            cmd.args(["--edition=2024", "-Copt-level=2", "-Clto=thin", "--crate-name=forge_multi", "--out-dir"]).arg(dir.path());
            for t in types { cmd.arg(format!("--crate-type={t}")); }
            let out = cmd.arg(&multi).output().unwrap();
            assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("`-C lto` is supported for executables"), "{types:?}");
        }
    }
}
