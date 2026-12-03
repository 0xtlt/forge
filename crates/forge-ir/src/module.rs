use rustc_hash::FxHashMap;

use crate::entity::*;
use crate::function::Function;
use crate::types::*;

/// Symbol linkage and visibility.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Linkage {
    /// Defined elsewhere.
    Import,
    /// An ELF undefined symbol whose address is zero when unresolved.
    WeakImport,
    /// Defined here, visible to other objects and dynamic linking.
    Export,
    /// Defined here, visible to other objects in the same link unit only.
    Hidden,
    /// Defined here, private to this object file.
    Local,
    /// Defined here, may be defined in other objects too; one copy is kept.
    Weak,
}

impl Linkage {
    pub fn is_definition(self) -> bool {
        !matches!(self, Self::Import | Self::WeakImport)
    }
    /// Linker precedence for declarations with the same external name.
    fn supersedes(self, old: Self) -> bool {
        match old {
            Self::WeakImport => self != Self::WeakImport,
            Self::Import => self.is_definition(),
            Self::Weak => self.is_definition() && self != Self::Weak,
            _ => false,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Linkage::Import => "import",
            Linkage::WeakImport => "weak_import",
            Linkage::Export => "export",
            Linkage::Hidden => "hidden",
            Linkage::Local => "local",
            Linkage::Weak => "weak",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "import" => Linkage::Import,
            "weak_import" => Linkage::WeakImport,
            "export" => Linkage::Export,
            "hidden" => Linkage::Hidden,
            "local" => Linkage::Local,
            "weak" => Linkage::Weak,
            _ => return None,
        })
    }
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum InlineHint {
    #[default]
    None,
    Hint,
    Always,
    Never,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct FuncDecl {
    pub name: String,
    pub sig: Signature,
    pub linkage: Linkage,
    pub inline: InlineHint,
    pub cold: bool,
    /// The function never returns (e.g. panics); calls to it end a path.
    pub noreturn: bool,
    /// Calls of the function never unwind (see [`ModuleDecls::unwind`]).
    pub nounwind: bool,
    /// Drop glue (`drop_in_place::<T>`): it destroys the value its
    /// argument points to, and is called wherever such a value dies.
    pub drop_glue: bool,
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum DataKind {
    /// Read-only constant data.
    ReadOnly,
    /// Writable initialized data.
    Writable,
    /// Zero-initialized writable data (contents bytes are ignored except length).
    Zeroed,
    /// A pointer table consumed by the Mach-O loader before main.
    MachOInitFuncs,
    /// An initializer table placed in __DATA_CONST.
    MachOConstInitFuncs,
    /// Thread-local data (initialized from contents).
    ThreadLocal,
}

impl DataKind {
    pub const fn is_macho_initializer(self) -> bool {
        matches!(self, Self::MachOInitFuncs | Self::MachOConstInitFuncs)
    }

    pub fn name(self) -> &'static str {
        match self {
            DataKind::ReadOnly => "rodata",
            DataKind::Writable => "data",
            DataKind::Zeroed => "bss",
            DataKind::MachOInitFuncs => "macho_init_funcs",
            DataKind::MachOConstInitFuncs => "macho_const_init_funcs",
            DataKind::ThreadLocal => "tls",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "rodata" => DataKind::ReadOnly,
            "data" => DataKind::Writable,
            "bss" => DataKind::Zeroed,
            "macho_init_funcs" => DataKind::MachOInitFuncs,
            "macho_const_init_funcs" => DataKind::MachOConstInitFuncs,
            "tls" => DataKind::ThreadLocal,
            _ => return None,
        })
    }
}

/// An absolute pointer-sized relocation inside a data object.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct DataReloc {
    pub offset: u32,
    pub target: Symbol,
    pub addend: i64,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct DataDecl {
    pub name: String,
    pub linkage: Linkage,
    pub kind: DataKind,
    pub align: u32,
    /// Initial contents (pointer slots covered by `relocs` should be zero).
    #[serde(with = "serde_bytes")]
    pub bytes: Vec<u8>,
    pub relocs: Vec<DataReloc>,
}

/// Source-level debug information of a module: what the object writer
/// turns into DWARF line tables.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct DebugInfo {
    pub producer: String,
    /// Name of the compile unit.
    pub name: String,
    /// Directory the file names are relative to.
    pub comp_dir: String,
    pub files: Vec<String>,
    /// Sorted by function.
    pub funcs: Vec<DebugFunc>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct DebugFunc {
    pub func: FuncId,
    /// Source-level name.
    pub name: String,
    pub linkage_name: String,
    /// Index into [`DebugInfo::files`].
    pub file: u32,
    /// Line of the definition (1-based; 0: unknown).
    pub line: u32,
}

/// A source location in 32 bits: file index (14 bits: a whole program has
/// the files of all its crates) and line (18 bits); 0 is "no location"
/// (lines are 1-based).
#[inline]
pub fn pack_loc(file: u32, line: u32) -> u32 {
    if file >= 1 << (32 - LINE_BITS) { 0 } else { file << LINE_BITS | line.min((1 << LINE_BITS) - 1) }
}

const LINE_BITS: u32 = 18;

#[inline]
pub fn unpack_loc(loc: u32) -> (u32, u32) {
    (loc >> LINE_BITS, loc & ((1 << LINE_BITS) - 1))
}

/// Declarations of everything a module can reference. Shared read-only by
/// all function compilations, so codegen can run on many threads at once.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct ModuleDecls {
    pub funcs: Vec<FuncDecl>,
    pub datas: Vec<DataDecl>,
    /// Panics unwind (`panic=unwind`): a call may leave its caller through
    /// an unwind edge ([`InstData::Invoke`](crate::InstData::Invoke)) or,
    /// without one, straight out of the function, unless the callee is
    /// `nounwind`. When false (the default) no call unwinds.
    pub unwind: bool,
    /// A `trap` right after the call of a `noreturn` function takes no
    /// code (what LLVM does for Rust: `NoTrapAfterNoreturn`). When false
    /// (the default) a callee that returns anyway runs into the trap.
    pub no_trap_after_noreturn: bool,
    /// `trap 1` marks a point the program never reaches (Rust's
    /// `unreachable`): a `switch` whose default only is that trap need not
    /// test for it. When false (the default) the trap is reached.
    pub unreachable_traps: bool,
    /// The personality routine of functions with landing pads
    /// (`rust_eh_personality` when not set).
    pub personality: Option<FuncId>,
    /// The module is a whole program (the whole-program mode linked every
    /// Rust crate into it): interprocedural passes that only pay off with
    /// most functions local run.
    pub whole_program: bool,
    /// After [`merge_modules`], by function: the number (in the merge) of
    /// the module its body comes from; [`HOME_SHARED`] when several modules
    /// had a body for it (copies of an `#[inline]` function, weak
    /// duplicates); `u32::MAX` without a body. Empty otherwise. See
    /// [`ModuleDecls::from_another_module`].
    pub home: Vec<u32>,
    /// Source-level debug information (`-Cdebuginfo`); `None` without it.
    pub debug: Option<Box<DebugInfo>>,
    #[serde(skip)]
    func_names: FxHashMap<String, FuncId>,
    #[serde(skip)]
    data_names: FxHashMap<String, DataId>,
}

/// [`ModuleDecls::home`] of a function several modules defined.
pub const HOME_SHARED: u32 = u32::MAX - 1;

impl ModuleDecls {
    /// In a merged module: the module that defined `caller` only had a
    /// declaration of `callee`, whose body another module brought. Nothing
    /// could inline that call before the merge.
    pub fn from_another_module(&self, caller: FuncId, callee: FuncId) -> bool {
        match (self.home.get(caller.index()), self.home.get(callee.index())) {
            (Some(&a), Some(&b)) => a != b && a < HOME_SHARED && b < HOME_SHARED,
            _ => false,
        }
    }

    /// Declares a function, or returns the existing declaration with this name.
    /// A definition linkage upgrades an existing `Import`.
    pub fn declare_func(&mut self, name: &str, sig: Signature, linkage: Linkage) -> FuncId {
        if let Some(&id) = self.func_names.get(name) {
            let d = &mut self.funcs[id.index()];
            if linkage.supersedes(d.linkage) {
                d.linkage = linkage;
                d.sig = sig;
            }
            return id;
        }
        let id = FuncId::new(self.funcs.len());
        self.funcs.push(FuncDecl {
            name: name.to_string(),
            sig,
            linkage,
            inline: InlineHint::None,
            cold: false,
            noreturn: false,
            nounwind: false,
            drop_glue: false,
        });
        self.func_names.insert(name.to_string(), id);
        id
    }

    pub fn declare_data(&mut self, name: &str, linkage: Linkage, kind: DataKind) -> DataId {
        if let Some(&id) = self.data_names.get(name) {
            let d = &mut self.datas[id.index()];
            if linkage.supersedes(d.linkage) {
                d.linkage = linkage;
                d.kind = kind;
            }
            return id;
        }
        let id = DataId::new(self.datas.len());
        self.datas.push(DataDecl {
            name: name.to_string(),
            linkage,
            kind,
            align: 1,
            bytes: Vec::new(),
            relocs: Vec::new(),
        });
        self.data_names.insert(name.to_string(), id);
        id
    }

    /// Defines (or redefines) the contents of a data object.
    pub fn define_data(&mut self, id: DataId, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) {
        let d = &mut self.datas[id.index()];
        d.align = align.max(1);
        d.bytes = bytes;
        d.relocs = relocs;
    }

    pub fn func_by_name(&self, name: &str) -> Option<FuncId> {
        self.func_names.get(name).copied()
    }
    pub fn data_by_name(&self, name: &str) -> Option<DataId> {
        self.data_names.get(name).copied()
    }
    /// Rebuilds the name-lookup maps from `funcs` and `datas` (e.g. after deserialization).
    pub fn rebuild_indices(&mut self) {
        self.func_names.clear();
        self.func_names.reserve(self.funcs.len());
        for (i, f) in self.funcs.iter().enumerate() {
            self.func_names.insert(f.name.clone(), FuncId::new(i));
        }
        self.data_names.clear();
        self.data_names.reserve(self.datas.len());
        for (i, d) in self.datas.iter().enumerate() {
            self.data_names.insert(d.name.clone(), DataId::new(i));
        }
    }
    /// Can a call of `id` unwind?
    #[inline]
    pub fn may_unwind(&self, id: FuncId) -> bool {
        self.unwind && !self.funcs[id.index()].nounwind
    }
    #[inline]
    pub fn func(&self, id: FuncId) -> &FuncDecl {
        &self.funcs[id.index()]
    }
    #[inline]
    pub fn data(&self, id: DataId) -> &DataDecl {
        &self.datas[id.index()]
    }
    pub fn symbol_name(&self, s: Symbol) -> &str {
        match s {
            Symbol::Func(f) => &self.funcs[f.index()].name,
            Symbol::Data(d) => &self.datas[d.index()].name,
        }
    }
    /// Anonymous private data object with a unique name.
    pub fn anon_data(&mut self, kind: DataKind, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) -> DataId {
        // Merged modules may already hold any `__forge_anon.N`.
        let name = (self.datas.len()..)
            .map(|n| format!("__forge_anon.{n}"))
            .find(|n| !self.data_names.contains_key(n))
            .unwrap();
        let id = self.declare_data(&name, Linkage::Local, kind);
        self.define_data(id, align, bytes, relocs);
        id
    }
}

/// A compilation unit: declarations plus function bodies.
#[derive(serde::Serialize, Clone, Debug, Default)]
pub struct Module {
    pub decls: ModuleDecls,
    /// Indexed by `FuncId`; `None` for imports and not-yet-defined functions.
    pub bodies: Vec<Option<Function>>,
}

impl Module {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn declare_func(&mut self, name: &str, sig: Signature, linkage: Linkage) -> FuncId {
        let id = self.decls.declare_func(name, sig, linkage);
        if self.bodies.len() <= id.index() {
            self.bodies.resize_with(id.index() + 1, || None);
        }
        id
    }

    pub fn declare_data(&mut self, name: &str, linkage: Linkage, kind: DataKind) -> DataId {
        self.decls.declare_data(name, linkage, kind)
    }

    pub fn define_func(&mut self, id: FuncId, body: Function) {
        if self.bodies.len() <= id.index() {
            self.bodies.resize_with(id.index() + 1, || None);
        }
        self.bodies[id.index()] = Some(body);
    }

    pub fn body(&self, id: FuncId) -> Option<&Function> {
        self.bodies.get(id.index()).and_then(|b| b.as_ref())
    }

    /// Iterates defined functions.
    pub fn defined_funcs(&self) -> impl Iterator<Item = (FuncId, &Function)> {
        self.bodies.iter().enumerate().filter_map(|(i, b)| b.as_ref().map(|b| (FuncId::new(i), b)))
    }
}

impl ModuleDecls {
    /// Makes the imported function `from` name the symbol `to` instead
    /// (a wrapper known to only forward to `to`). Nothing happens when
    /// `from` is not an import of this module or `to` is already declared.
    pub fn redirect_import(&mut self, from: &str, to: &str) -> bool {
        let Some(id) = self.func_by_name(from) else { return false };
        if self.funcs[id.index()].linkage != Linkage::Import || self.func_names.contains_key(to) {
            return false;
        }
        self.rename_func(id, to.to_string());
        true
    }
    /// Renames a declaration (references are by id, so they stay valid).
    fn rename_func(&mut self, id: FuncId, name: String) {
        let old = std::mem::replace(&mut self.funcs[id.index()].name, name.clone());
        self.func_names.remove(&old);
        self.func_names.insert(name, id);
    }
    fn rename_data(&mut self, id: DataId, name: String) {
        let old = std::mem::replace(&mut self.datas[id.index()].name, name.clone());
        self.data_names.remove(&old);
        self.data_names.insert(name, id);
    }
    fn push_func(&mut self, d: FuncDecl) -> FuncId {
        let id = FuncId::new(self.funcs.len());
        self.func_names.insert(d.name.clone(), id);
        self.funcs.push(d);
        id
    }
    fn push_data(&mut self, d: DataDecl) -> DataId {
        let id = DataId::new(self.datas.len());
        self.data_names.insert(d.name.clone(), id);
        self.datas.push(d);
        id
    }
}

/// During a merge, names stay occupied: renaming a local is immediately
/// followed by installing the new symbol at its former name. Resume suffix
/// searches where the previous collision with this base stopped.
fn fresh_name<I>(occupied: &FxHashMap<String, I>, next: &mut FxHashMap<String, usize>, base: &str) -> String {
    let suffix = match next.get_mut(base) {
        Some(k) => k,
        None => next.entry(base.to_owned()).or_insert(1),
    };
    loop {
        let name = format!("{base}.m{suffix}");
        *suffix += 1;
        if !occupied.contains_key(&name) { return name; }
    }
}

/// True for symbol names produced by rustc's mangler: two `local` copies with
/// the same such name are copies of the same instance (e.g. an `#[inline]`
/// function instantiated in several codegen units).
fn is_mangled(name: &str) -> bool {
    name.starts_with("_R") || name.starts_with("_ZN")
}

/// Links several modules into one, as the static linker would, so the
/// optimizer sees every body of a crate at once.
///
/// * Symbols with the same name are unified: an import resolves to the
///   definition from another module; duplicate `weak` definitions keep one.
/// * `local` symbols never clash: copies of the same mangled function are
///   deduplicated, anything else is renamed.
///
/// With debug info, the result has one table of files (the ones a kept
/// function names, by their full path) and the kept functions' entries.
pub fn merge_modules(mods: Vec<Module>) -> Module {
    let mut out = Module::new();
    let mut files: FxHashMap<String, u32> = FxHashMap::default();
    let mut home: Vec<u32> = Vec::new();
    let mut func_suffix = FxHashMap::default();
    let mut data_suffix = FxHashMap::default();
    let functions = mods.iter().map(|m| m.defined_funcs().count()).sum();
    let data = mods.iter().map(|m| m.decls.datas.iter().filter(|d| d.linkage == Linkage::Local).count()).sum();
    out.decls.funcs.reserve(functions);
    out.decls.func_names.reserve(functions);
    out.decls.datas.reserve(data);
    out.decls.data_names.reserve(data);
    for (number, m) in mods.into_iter().enumerate() {
        let Module { mut decls, mut bodies } = m;
        let debug = decls.debug.take();
        if let (Some(d), None) = (&debug, &out.decls.debug) {
            out.decls.debug = Some(Box::new(DebugInfo { producer: d.producer.clone(), name: d.name.clone(), comp_dir: d.comp_dir.clone(), ..Default::default() }));
        }
        // This module's file numbers in the result (`u32::MAX`: not seen yet).
        let mut file_map: Vec<u32> = vec![u32::MAX; debug.as_ref().map_or(0, |d| d.files.len())];
        out.decls.unwind |= decls.unwind;
        out.decls.no_trap_after_noreturn |= decls.no_trap_after_noreturn;
        out.decls.unreachable_traps |= decls.unreachable_traps;
        // Function declarations: moved into the result, not copied (a
        // whole program is half a million of them, most seen first here).
        let funcs = std::mem::take(&mut decls.funcs);
        bodies.resize_with(funcs.len(), || None);
        let mut fmap = Vec::with_capacity(funcs.len());
        let mut keep = vec![false; funcs.len()];
        for (i, d) in funcs.into_iter().enumerate() {
            let defined = bodies[i].is_some();
            let id = match out.decls.func_by_name(&d.name) {
                None => {
                    keep[i] = defined;
                    out.decls.push_func(d)
                }
                Some(e) => {
                    let ed = &out.decls.funcs[e.index()];
                    let (el, edef) = (ed.linkage, out.bodies.get(e.index()).is_some_and(|b| b.is_some()));
                    if d.linkage == Linkage::Local && el == Linkage::Local && is_mangled(&d.name) && defined && edef {
                        home[e.index()] = HOME_SHARED;
                        e
                    } else if d.linkage == Linkage::Local {
                        let name = fresh_name(&out.decls.func_names, &mut func_suffix, &d.name);
                        let mut nd = d;
                        nd.name = name;
                        keep[i] = defined;
                        out.decls.push_func(nd)
                    } else if el == Linkage::Local {
                        // Move the earlier private symbol out of the way.
                        let n = fresh_name(&out.decls.func_names, &mut func_suffix, &d.name);
                        out.decls.rename_func(e, n);
                        if let Some(body) = out.bodies.get_mut(e.index()).and_then(Option::as_mut) {
                            body.name.clone_from(&out.decls.funcs[e.index()].name);
                        }
                        keep[i] = defined;
                        out.decls.push_func(d)
                    } else if !d.linkage.is_definition() {
                        // A regular import makes an unresolved reference strong.
                        let ed = &mut out.decls.funcs[e.index()];
                        if d.linkage.supersedes(el) {
                            ed.linkage = d.linkage;
                            ed.sig = d.sig;
                        }
                        ed.noreturn |= d.noreturn;
                        ed.nounwind |= d.nounwind;
                        ed.cold |= d.cold;
                        ed.drop_glue |= d.drop_glue;
                        e
                    } else if d.linkage.supersedes(el) {
                        let ed = &mut out.decls.funcs[e.index()];
                        let mut replacement = d;
                        if !el.is_definition() {
                            replacement.noreturn |= ed.noreturn;
                            replacement.nounwind |= ed.nounwind;
                            replacement.cold |= ed.cold;
                            replacement.drop_glue |= ed.drop_glue;
                        } else if let Some(debug) = out.decls.debug.as_deref_mut() {
                            // The debug entry must describe the prevailing body.
                            debug.funcs.retain(|df| df.func != e);
                        }
                        *ed = replacement;
                        keep[i] = defined;
                        e
                    } else {
                        // Already defined (weak duplicate): keep the first.
                        if defined && el == d.linkage {
                            home[e.index()] = HOME_SHARED;
                        }
                        e
                    }
                }
            };
            home.resize(out.decls.funcs.len(), u32::MAX);
            if keep[i] {
                home[id.index()] = number as u32;
            }
            fmap.push(id);
        }
        if let Some(p) = decls.personality {
            out.decls.personality = Some(fmap[p.index()]);
        }
        // Move declarations now; remap the kept definitions once every ID is known.
        let mut dmap = Vec::with_capacity(decls.datas.len());
        let mut definitions = Vec::new();
        for mut d in decls.datas {
            let align = d.align;
            let bytes = std::mem::take(&mut d.bytes);
            let relocs = std::mem::take(&mut d.relocs);
            let mut keep = d.linkage.is_definition();
            let id = match out.decls.data_by_name(&d.name) {
                None => out.decls.push_data(d),
                Some(e) => {
                    let el = out.decls.datas[e.index()].linkage;
                    if d.linkage == Linkage::Local {
                        d.name = fresh_name(&out.decls.data_names, &mut data_suffix, &d.name);
                        out.decls.push_data(d)
                    } else if el == Linkage::Local {
                        let n = fresh_name(&out.decls.data_names, &mut data_suffix, &d.name);
                        out.decls.rename_data(e, n);
                        out.decls.push_data(d)
                    } else {
                        if d.linkage.supersedes(el) {
                            let ed = &mut out.decls.datas[e.index()];
                            ed.linkage = d.linkage;
                            ed.kind = d.kind;
                        } else {
                            keep = false;
                        }
                        e
                    }
                }
            };
            if keep { definitions.push((id, align, bytes, relocs)); }
            dmap.push(id);
        }
        let map_sym = |s: Symbol| match s {
            Symbol::Func(f) => Symbol::Func(fmap[f.index()]),
            Symbol::Data(d) => Symbol::Data(dmap[d.index()]),
        };
        for (id, align, bytes, mut relocs) in definitions {
            for r in &mut relocs { r.target = map_sym(r.target); }
            out.decls.define_data(id, align, bytes, relocs);
        }
        for (i, b) in bodies.into_iter().enumerate() {
            let (true, Some(mut body)) = (keep[i], b) else { continue };
            // DCE leaves instruction slots behind. Their symbols may already
            // have been removed from the declaration tables.
            let mut placed = BitSet::new(body.insts.len());
            for (_, inst) in body.layout_insts() {
                placed.insert(inst.index());
            }
            for (slot, inst) in body.insts.iter_mut().enumerate() {
                if !placed.contains(slot) {
                    if matches!(inst, crate::InstData::Call { .. } | crate::InstData::SymbolAddr { .. } | crate::InstData::TlsAddr { .. }) {
                        *inst = crate::InstData::Trap { code: crate::TrapCode(0) };
                    }
                    continue;
                }
                match inst {
                    crate::InstData::Call { callee, .. } => *callee = fmap[callee.index()],
                    crate::InstData::SymbolAddr { sym, .. } => *sym = map_sym(*sym),
                    crate::InstData::TlsAddr { data } => *data = dmap[data.index()],
                    _ => {}
                }
            }
            let name = &out.decls.funcs[fmap[i].index()].name;
            if body.name != *name { body.name.clone_from(name); }
            match (&debug, out.decls.debug.as_deref_mut()) {
                (Some(d), Some(od)) => {
                    for l in body.locs.iter_mut().filter(|l| **l != 0) {
                        let (file, line) = unpack_loc(*l);
                        *l = pack_loc(merged_file(od, &mut files, &mut file_map, d, file), line);
                    }
                }
                _ => body.locs = Vec::new(),
            }
            out.define_func(fmap[i], body);
        }
        if let (Some(d), Some(od)) = (debug, out.decls.debug.as_deref_mut()) {
            for df in &d.funcs {
                if keep[df.func.index()] {
                    let file = merged_file(od, &mut files, &mut file_map, &d, df.file);
                    od.funcs.push(DebugFunc { func: fmap[df.func.index()], file, ..df.clone() });
                }
            }
        }
    }
    if let Some(od) = out.decls.debug.as_deref_mut() {
        od.funcs.sort_by_key(|f| f.func);
    }
    let n = out.decls.funcs.len();
    out.bodies.resize_with(n, || None);
    home.resize(n, u32::MAX);
    out.decls.home = home;
    out
}

/// The number, in the merged module's debug info `od`, of file `file` of a
/// module whose debug info is `d` (`merge_modules`).
fn merged_file(od: &mut DebugInfo, files: &mut FxHashMap<String, u32>, file_map: &mut [u32], d: &DebugInfo, file: u32) -> u32 {
    let Some(slot) = file_map.get_mut(file as usize) else { return u32::MAX };
    if *slot == u32::MAX {
        let name = &d.files[file as usize];
        // A name relative to another directory than the result's.
        let full = if name.starts_with('/') || d.comp_dir == od.comp_dir { name.clone() } else { format!("{}/{name}", d.comp_dir) };
        *slot = *files.entry(full).or_insert_with_key(|full| {
            od.files.push(full.clone());
            od.files.len() as u32 - 1
        });
    }
    *slot
}

/// Removes the data objects of `dead` from the module and renumbers the
/// others. Nothing that stays may reference them: no body in its layout,
/// no relocation of a data object that is kept.
pub fn remove_datas(m: &mut Module, dead: &BitSet) -> usize {
    let n = m.decls.datas.len();
    let mut dmap: Vec<DataId> = Vec::with_capacity(n);
    let mut next = 0;
    for i in 0..n {
        // (An instruction outside the layouts may still name a removed
        // object: it gets a number that exists.)
        dmap.push(DataId::new(next));
        if !dead.contains(i) {
            next += 1;
        }
    }
    if next == n {
        return 0;
    }
    let old = std::mem::take(&mut m.decls.datas);
    m.decls.data_names.clear();
    for (i, mut d) in old.into_iter().enumerate() {
        if dead.contains(i) {
            continue;
        }
        for r in d.relocs.iter_mut() {
            if let Symbol::Data(t) = r.target {
                r.target = Symbol::Data(dmap[t.index()]);
            }
        }
        m.decls.push_data(d);
    }
    let last = next.saturating_sub(1);
    for body in m.bodies.iter_mut().flatten() {
        for inst in body.insts.iter_mut() {
            match inst {
                crate::InstData::SymbolAddr { sym: Symbol::Data(d), .. } => *d = DataId::new(dmap[d.index()].index().min(last)),
                crate::InstData::TlsAddr { data } => *data = DataId::new(dmap[data.index()].index().min(last)),
                _ => {}
            }
        }
    }
    n - next
}

/// True for the anonymous constants of the frontend (`__forge_alloc.N`,
/// possibly renamed `.mK` by [`merge_modules`]): promoted constants, string
/// literals, vtables. Their address identifies nothing, so two with the same
/// contents can be one object.
fn is_anon_const(d: &DataDecl) -> bool {
    d.linkage == Linkage::Local && d.kind == DataKind::ReadOnly && d.name.starts_with("__forge_alloc.")
}

/// Merges anonymous read-only constants with identical contents (bytes,
/// alignment and relocations), as LLVM's `ConstantMerge` does for
/// `unnamed_addr` constants. Every codegen unit of a crate holds its own copy
/// of each constant it mentions, so a merged module has duplicates: one copy
/// stays, the others are removed and their references redirected. Constants
/// that point to merged constants become identical in turn (a table of
/// slices). Returns the number of objects removed.
///
/// Besides the size, each pointer in such a table is a rebase the dynamic
/// loader applies at startup, on a page it has to copy.
pub fn merge_identical_consts(m: &mut Module) -> usize {
    let n = m.decls.datas.len();
    let cand: Vec<bool> = m.decls.datas.iter().map(is_anon_const).collect();
    // `rep[i]`: the object `i` is merged into (itself when it stays); always
    // an earlier object.
    let mut rep: Vec<u32> = (0..n as u32).collect();
    let mut removed = 0;
    let mut first = true;
    loop {
        let mut changed = false;
        {
            let datas = &m.decls.datas;
            type DataMergeKey<'a> = (u32, &'a [u8], Vec<(u32, Symbol, i64)>);
            let mut seen: FxHashMap<DataMergeKey<'_>, u32> = FxHashMap::default();
            for i in 0..n {
                let d = &datas[i];
                // After the first round only objects with pointers can
                // become equal to another one.
                if !cand[i] || rep[i] != i as u32 || (!first && d.relocs.is_empty()) {
                    continue;
                }
                let relocs: Vec<(u32, Symbol, i64)> = d
                    .relocs
                    .iter()
                    .map(|r| {
                        let t = match r.target {
                            Symbol::Data(t) => Symbol::Data(DataId::new(rep[t.index()] as usize)),
                            s => s,
                        };
                        (r.offset, t, r.addend)
                    })
                    .collect();
                match seen.entry((d.align, &d.bytes[..], relocs)) {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        rep[i] = *e.get();
                        removed += 1;
                        changed = true;
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(i as u32);
                    }
                }
            }
        }
        if !changed {
            break;
        }
        first = false;
        // What an object was merged into this round stays for the rest of
        // the round, so one step resolves the chains of earlier rounds.
        for i in 0..n {
            rep[i] = rep[rep[i] as usize];
        }
    }
    if removed == 0 {
        return 0;
    }
    // Compact the table and renumber the references.
    let mut dmap: Vec<DataId> = Vec::with_capacity(n);
    let mut next = 0;
    for i in 0..n {
        if rep[i] == i as u32 {
            dmap.push(DataId::new(next));
            next += 1;
        } else {
            dmap.push(dmap[rep[i] as usize]);
        }
    }
    let old = std::mem::take(&mut m.decls.datas);
    m.decls.data_names.clear();
    for (i, mut d) in old.into_iter().enumerate() {
        if rep[i] != i as u32 {
            continue;
        }
        for r in d.relocs.iter_mut() {
            if let Symbol::Data(t) = r.target {
                r.target = Symbol::Data(dmap[t.index()]);
            }
        }
        m.decls.push_data(d);
    }
    for body in m.bodies.iter_mut().flatten() {
        for inst in body.insts.iter_mut() {
            match inst {
                crate::InstData::SymbolAddr { sym: Symbol::Data(d), .. } => *d = dmap[d.index()],
                crate::InstData::TlsAddr { data } => *data = dmap[data.index()],
                _ => {}
            }
        }
    }
    removed
}
