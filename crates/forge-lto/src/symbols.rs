//! What the modules and the objects of C and C++ files define and use.

use forge_ir as ir;
use ir::{DataId, FuncId, InstData, Linkage, Symbol};
use rustc_hash::{FxHashMap, FxHashSet};

/// The function that initializes a C++ `thread_local`. Objects that use the
/// variable have a weak reference to it, next to a strong one to the variable.
pub const TLS_INIT: &str = "_ZTH";

/// The function through which objects use a C++ `thread_local` of another one.
pub const TLS_WRAPPER: &str = "_ZTW";

/// What the code generator calls for copies and comparisons. A library with
/// its own version keeps it in an object of its own: the optimizer would make
/// the loop in `memcpy` a call of `memcpy`.
pub const RUNTIME: [&str; 6] = ["memcpy", "memmove", "memset", "memcmp", "bcmp", "strlen"];

/// The symbols any object may define whose copy in `m` uses a variable of the
/// object's own, such as the constructor of a class of this one file that
/// counts in a `static` variable. A second copy would use a second variable,
/// and nothing would say whose constructors ran.
pub fn copies_with_state(m: &ir::Module) -> Vec<&str> {
    let is_local = |s: Symbol| linkage(m, s) == Linkage::Local;
    let mut users: FxHashMap<Symbol, Vec<Symbol>> = FxHashMap::default();
    let mut note = |user: Symbol, used: Symbol| {
        if is_local(used) {
            users.entry(used).or_default().push(user);
        }
    };
    for (i, body) in m.bodies.iter().enumerate() {
        if let Some(body) = body {
            body.for_each_symbol(|s| note(Symbol::Func(FuncId::new(i)), s));
        }
    }
    for (i, d) in m.decls.datas.iter().enumerate() {
        d.relocs.iter().for_each(|r| note(Symbol::Data(DataId::new(i)), r.target));
    }
    let state = m.decls.datas.iter().enumerate().filter(|(_, d)| {
        d.linkage == Linkage::Local && (d.kind != ir::DataKind::ReadOnly || d.is_root())
    });
    let mut work: Vec<Symbol> = state.map(|(i, _)| Symbol::Data(DataId::new(i))).collect();
    let mut found = Vec::new();
    while let Some(symbol) = work.pop() {
        // (Each local symbol is followed once.)
        for user in users.remove(&symbol).into_iter().flatten() {
            if is_local(user) {
                work.push(user);
            } else if linkage(m, user).is_odr() {
                found.push(match user {
                    Symbol::Func(f) => m.decls.funcs[f.index()].name.as_str(),
                    Symbol::Data(d) => m.decls.datas[d.index()].name.as_str(),
                });
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    found
}

/// The symbol an instruction names.
pub fn symbol_of(inst: &InstData) -> Option<Symbol> {
    match *inst {
        InstData::Call { callee, .. } => Some(Symbol::Func(callee)),
        InstData::SymbolAddr { sym, .. } => Some(sym),
        InstData::TlsAddr { data } => Some(Symbol::Data(data)),
        _ => None,
    }
}

/// What `m` defines for other objects.
pub fn globals(m: &ir::Module) -> impl Iterator<Item = (&str, Linkage)> {
    let funcs = m.decls.funcs.iter().map(|f| (f.name.as_str(), f.linkage));
    let datas = m.decls.datas.iter().map(|d| (d.name.as_str(), d.linkage));
    let aliases = m.decls.func_aliases.iter().map(|a| (a.name.as_str(), a.linkage));
    funcs.chain(datas).chain(aliases).filter(|(_, l)| l.is_definition() && *l != Linkage::Local)
}

/// The names `m` defines for other objects.
pub fn global_names(m: &ir::Module) -> impl Iterator<Item = &str> {
    globals(m).map(|(name, _)| name)
}

/// Those of [`global_names`] that no other object may define.
pub fn exclusive_names(m: &ir::Module) -> impl Iterator<Item = &str> {
    globals(m).filter(|(_, l)| !l.is_odr()).map(|(name, _)| name)
}

/// Converts an object-file symbol spelling back into its canonical Forge IR
/// symbol name.
///
/// * On Darwin/Mach-O, normal symbols carry a leading `_` prefix that Forge IR
///   omits, while verbatim non-underscored symbols carry a `\x01` marker in IR.
/// * On ELF and 64-bit COFF, object-file and canonical IR names match directly.
pub fn canonical_name(name: &str, darwin: bool) -> String {
    if darwin {
        match name.strip_prefix('_') {
            Some(stripped) => stripped.to_string(),
            None => format!("\x01{name}"),
        }
    } else {
        name.to_string()
    }
}

/// The names `object` defines for other objects, or those it wants them to
/// define. None for what is no object. (Not the slots of its unwind tables:
/// every object with such tables has its own copies.)
pub fn object_globals(object: &[u8], darwin: bool, undefined: bool) -> Vec<String> {
    use object::{Object as _, ObjectSymbol as _, SymbolKind};
    let Ok(file) = object::File::parse(object) else { return Vec::new() };
    let global = |s: &object::Symbol<'_, '_>| {
        s.is_undefined() == undefined && !s.is_local() && !matches!(s.kind(), SymbolKind::File | SymbolKind::Section)
    };
    let name = |s: object::Symbol<'_, '_>| canonical_name(&String::from_utf8_lossy(s.name_bytes().unwrap_or_default()), darwin);
    file.symbols().filter(global).map(name).filter(|n| !n.starts_with(ir::unwind::ELF_SLOT)).collect()
}

/// Whether `m` has all that its object defines for other objects. A symbol
/// missing from the merged module could make the linker load the object next
/// to it.
pub fn defines_all(m: &ir::Module, defined: &[String]) -> bool {
    let names: FxHashSet<&str> = global_names(m).collect();
    defined.iter().all(|n| names.contains(n.as_str()))
}

/// The names `m` uses and leaves to others to define, with `linkage`: an
/// `Import`, or a `WeakImport`, which is no reason to load the object that
/// defines it. A function `m` has a copy of (`AvailableExternally`) is an
/// `Import`: the calls the inliner leaves name the definition elsewhere.
pub fn used_names(m: &ir::Module, linkage: Linkage) -> impl Iterator<Item = &str> {
    let as_used = |l: Linkage| if l.is_available_externally() { Linkage::Import } else { l };
    let funcs = m.decls.funcs.iter().filter(move |f| as_used(f.linkage) == linkage).map(|f| f.name.as_str());
    funcs.chain(m.decls.datas.iter().filter(move |d| d.linkage == linkage).map(|d| d.name.as_str()))
}

pub fn linkage(m: &ir::Module, symbol: Symbol) -> Linkage {
    match symbol {
        Symbol::Func(f) => m.decls.funcs[f.index()].linkage,
        Symbol::Data(d) => m.decls.datas[d.index()].linkage,
    }
}

/// Takes what defines `symbol` out of `m`. For a local one, that is for the
/// dead code to do, once nothing names it any more.
pub fn undefine(m: &mut ir::Module, symbol: Symbol) {
    match symbol {
        Symbol::Func(f) if m.decls.funcs[f.index()].linkage == Linkage::Local => {}
        Symbol::Func(f) => {
            m.bodies[f.index()] = None;
            let d = &mut m.decls.funcs[f.index()];
            (d.linkage, d.comdat) = (Linkage::Import, None);
            if let Some(home) = m.decls.home.get_mut(f.index()) {
                *home = u32::MAX;
            }
        }
        Symbol::Data(d) => {
            let d = &mut m.decls.datas[d.index()];
            d.relocs.clear();
            (d.used, d.compiler_used, d.section) = (false, false, None);
            if d.linkage == Linkage::Local {
                if d.kind.is_macho_initializer() {
                    d.kind = ir::DataKind::ReadOnly;
                }
            } else {
                (d.linkage, d.comdat) = (Linkage::Import, None);
                d.bytes = Vec::new();
            }
        }
    }
}

/// The module of one object: of one C file, or of several that `ld -r`
/// joined. `None` for an object better left alone. `payload` is what its
/// payload section holds ([`forge_ir::c_payload`]).
pub fn read_member(payload: &[u8]) -> Result<Option<ir::Module>, String> {
    let mut units = Vec::new();
    for (lang, sidecar) in ir::c_payload::sidecars(payload).map_err(|e| e.to_string())? {
        // Even a Rust unit with only C-spelled exports needs its archive
        // identity and codegen constraints. A payload alone cannot supply them.
        if lang == ir::c_payload::SourceLang::Rust {
            return Ok(None);
        }
        units.push(read_unit(sidecar)?);
    }
    // Two symbols for one object: the merge would have to follow both, as it
    // does for functions.
    if units.iter().any(|u| !u.decls.data_aliases.is_empty()) {
        return Ok(None);
    }
    let module = match units.len() {
        0 => return Ok(None),
        1 => units.pop().unwrap(),
        _ => ir::try_merge_modules(units)?,
    };
    // (A name of Rust's: no C file has one, and the search for another
    // definition skips them.)
    let alone = |name: &str| RUNTIME.contains(&name) || ir::is_rust_mangled(name);
    let alone = global_names(&module).any(alone);
    Ok((!alone).then_some(module))
}

/// Decode one translation unit, independently of whole-program admission.
pub fn read_unit(sidecar: &[u8]) -> Result<ir::Module, String> {
    let (mut unit, level, size) = ir::c_payload::read_module_at_level(sidecar).map_err(|e| e.to_string())?;
    ir::verify::verify_module(&unit).map_err(|e| e.to_string())?;
    // The level is the file's: one module has the code of several.
    for body in unit.bodies.iter_mut().flatten() {
        body.opt_cap = if body.opt_cap == 0 { level } else { body.opt_cap.min(level) };
        body.inherit_opt_size(size);
    }
    Ok(unit)
}
