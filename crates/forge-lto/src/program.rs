//! One module from the objects of a link, for a linker driver (`forge cc
//! -flto`).
//!
//! The whole-program step of `rustc_codegen_forge` runs before anything knows
//! what the linker will load. This one starts from the answer: a link of the
//! objects' native code said which objects and archive members are in the
//! program, and in which order. Each of them is an [`Input`], and what is not
//! one (a member nothing needs) is in no module.
//!
//! An input is merged whole or not at all. One without a module, or that
//! [`leave_out`] finds a reason for, stays a native object of the link. The
//! merged module defines every symbol of the inputs merged into it that
//! anything else can name, so the linker has no reason to load one of them.
//!
//! What else can name a symbol: the native objects, which list it, and what
//! the caller says ([`Visible`]): the entry point, shared libraries, the
//! dynamic symbol table. Any other symbol is the program's own, like a
//! `static` one: the inliner moves the only use of such a function, and what
//! nothing uses goes.

use std::collections::BTreeMap;

use forge_ir as ir;
use ir::{DataKind, FuncId, InstData, Linkage, OptSize, Symbol};
use object::{Object as _, ObjectSection as _, ObjectSymbol as _, SectionFlags, SymbolKind, elf};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::calls::direct_calls;
use crate::symbols::{RUNTIME, TLS_INIT, TLS_WRAPPER, canonical_name, copies_with_state, defines_all, global_names, globals, undefine};

/// What an object defines for other objects, and wants them to define.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Symbols {
    /// Definitions no other object may have.
    pub strong: Vec<String>,
    /// Weak and tentative (`common`) ones.
    pub weak: Vec<String>,
    pub used: Vec<String>,
    /// It has functions that run before `main`, or after it.
    pub constructors: bool,
    /// The sections that count without a symbol of theirs, and their sizes:
    /// those of constructors, and those a source names, which the program can
    /// read from one end to the other. Not code and data in the usual places.
    /// And what a Mach-O object tells the linker
    /// ([`ir::LINKER_OPTION_SECTION`]), which the object of the program repeats.
    pub sections: BTreeMap<String, u64>,
    /// Code of another compiler is in it (`ld -r` joins objects): it names its
    /// source file (`STT_FILE`), which Forge's objects do not. GNU ld gives
    /// those the name of the object.
    pub foreign: bool,
}

impl Symbols {
    /// Those of the object file `bytes`. `None` for anything else.
    pub fn read(bytes: &[u8]) -> Option<Symbols> {
        let file = object::File::parse(bytes).ok()?;
        let darwin = file.format() == object::BinaryFormat::MachO;
        let mut symbols = Symbols::default();
        for s in file.symbols() {
            symbols.foreign |= file.format() == object::BinaryFormat::Elf && s.kind() == SymbolKind::File && !s.name_bytes().unwrap_or_default().ends_with(b".o");
            if s.is_local() || matches!(s.kind(), SymbolKind::File | SymbolKind::Section) {
                continue;
            }
            let name = canonical_name(&String::from_utf8_lossy(s.name_bytes().unwrap_or_default()), darwin);
            // (Every object with unwind tables has its own copies of these.)
            if name.is_empty() || name.starts_with(ir::unwind::ELF_SLOT) {
                continue;
            }
            // Mach-O uses a nonzero value on an undefined external for the
            // size of tentative storage. It participates in resolution.
            let common = darwin && s.is_undefined() && s.address() != 0;
            let list = if s.is_undefined() && !common {
                &mut symbols.used
            } else if common || s.is_weak() || s.is_common() || is_unique(&s) {
                &mut symbols.weak
            } else {
                &mut symbols.strong
            };
            list.push(name);
        }
        for s in file.sections().filter(|s| s.size() > 0) {
            // (A name that is not text is none of a module's.)
            let (name, segment) = (s.name().unwrap_or("?"), s.segment_name().ok().flatten().unwrap_or("?"));
            let name = match s.flags() {
                SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) == 0 => continue,
                SectionFlags::MachO { .. } if matches!(segment, "__DWARF" | "__LD") => continue,
                SectionFlags::MachO { .. } => format!("{segment},{name}"),
                _ => name.to_string(),
            };
            symbols.constructors |= runs(&name);
            if !is_usual(&name) {
                *symbols.sections.entry(name).or_default() += s.size();
            }
        }
        let options = linker_options(&file);
        if options > 0 {
            symbols.sections.insert(ir::LINKER_OPTION_SECTION.into(), options);
        }
        Some(symbols)
    }

    pub fn defined(&self) -> impl Iterator<Item = &String> {
        self.strong.iter().chain(&self.weak)
    }
}

/// The size of the arguments a Mach-O object gives the linker, each of its
/// `LC_LINKER_OPTION` commands counted once.
fn linker_options(file: &object::File<'_>) -> u64 {
    let object::File::MachO64(file) = file else { return 0 };
    let Ok(mut commands) = file.macho_load_commands() else { return 0 };
    let mut options = FxHashSet::default();
    while let Ok(Some(command)) = commands.next() {
        // The number of arguments, then each of them with its NUL.
        if command.cmd() == object::macho::LC_LINKER_OPTION
            && let Some((count, args)) = command.raw_data().get(8..).and_then(|data| data.split_first_chunk())
        {
            let ends = args.iter().enumerate().filter(|(_, b)| **b == 0).map(|(i, _)| i + 1);
            let count = u32::from_le_bytes(*count) as usize;
            options.insert(&args[..ends.take(count).last().unwrap_or(0)]);
        }
    }
    options.iter().map(|args| args.len() as u64).sum()
}

/// `STB_GNU_UNIQUE`, which `g++` gives the variables of inline functions and of
/// templates: one of several copies, like a weak symbol.
fn is_unique(symbol: &object::Symbol<'_, '_>) -> bool {
    matches!(symbol.flags(), object::SymbolFlags::Elf { st_info, .. } if st_info >> 4 == 10)
}

/// Whether the functions a section names, or has the code of, run before `main`
/// or after it.
fn runs(section: &str) -> bool {
    const ELF: &[&str] = &[".init", ".fini", ".init_array", ".fini_array", ".preinit_array", ".ctors", ".dtors"];
    let name = section.rsplit(',').next().unwrap_or(section);
    matches!(name, "__mod_init_func" | "__mod_term_func" | "__init_offsets") || ELF.iter().any(|base| is_part(section, base))
}

/// `.text` or `.text.f`, for `.text`.
fn is_part(section: &str, base: &str) -> bool {
    section.strip_prefix(base).is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

/// A section for code and data that only symbols lead to. The linker of `ld -r`
/// can add its build ID, of which the program has its own.
fn is_usual(section: &str) -> bool {
    const ELF: &[&str] = &[".text", ".rodata", ".data", ".bss", ".tdata", ".tbss", ".eh_frame", ".gcc_except_table", ".note.gnu.build-id"];
    const MACHO: &[&str] = &[
        "__TEXT,__text", "__TEXT,__text_cold", "__TEXT,__const", "__TEXT,__cstring", "__TEXT,__literal4", "__TEXT,__literal8", "__TEXT,__literal16",
        "__TEXT,__eh_frame", "__TEXT,__gcc_except_tab", "__DATA,__data", "__DATA,__bss", "__DATA,__common", "__DATA,__const", "__DATA_CONST,__const",
        "__DATA,__thread_data", "__DATA,__thread_bss", "__DATA,__thread_vars",
    ];
    MACHO.contains(&section) || ELF.iter().any(|base| is_part(section, base))
}

/// [`Symbols::sections`] of the object of a module.
fn sections(m: &ir::Module) -> BTreeMap<String, u64> {
    let mut sections: BTreeMap<String, u64> = BTreeMap::new();
    let mut options: FxHashSet<&[u8]> = FxHashSet::default();
    for d in m.decls.datas.iter().filter(|d| d.linkage.is_definition()) {
        let name = match (&d.section, d.kind) {
            (Some(name), _) if name == ir::LINKER_OPTION_SECTION => {
                if options.insert(&d.bytes) {
                    *sections.entry(name.clone()).or_default() += d.bytes.len() as u64;
                }
                continue;
            }
            // (`__DATA,__set,regular,no_dead_strip`.)
            (Some(name), _) => name.split(',').take(2).map(str::trim).collect::<Vec<_>>().join(","),
            (None, DataKind::MachOInitFuncs) => "__DATA,__mod_init_func".to_string(),
            (None, DataKind::MachOConstInitFuncs) => "__DATA_CONST,__mod_init_func".to_string(),
            _ => continue,
        };
        if !is_usual(&name) {
            let end = sections.entry(name).or_default();
            *end = end.next_multiple_of(u64::from(d.align.max(1))) + d.bytes.len() as u64;
        }
    }
    sections
}

/// A single owner can retain verified Swift address points without exposing
/// them to whole-program resolution. All other admission checks still apply.
pub fn check_unit(m: &ir::Module, symbols: &Symbols) -> Result<(), String> {
    let mut regular = symbols.clone();
    regular.strong.retain(|n| !m.decls.data_aliases.iter().any(|a| a.name == *n));
    if let Some(reason) = more_than_module(m, &regular) {
        return Err(reason);
    }
    if !agrees(m, &regular) || global_names(m).any(|n| is_runtime(n) || ir::is_rust_mangled(n)) {
        return Err("unsupported runtime or mismatched definitions".into());
    }
    Ok(())
}

/// What an object has that its module does not account for. `ld -r` joins
/// Forge's objects and those of other compilers, of which no module says
/// anything: the module alone would lose their constructors.
fn more_than_module(m: &ir::Module, symbols: &Symbols) -> Option<String> {
    if m.decls.datas.iter().any(|d| d.kind == ir::DataKind::Common) {
        return Some("the linker resolves the size and alignment of common symbols".into());
    }
    let defined: Vec<String> = symbols.defined().cloned().collect();
    if !defines_all(m, &defined) {
        return Some("its object defines more than its module".into());
    }
    if symbols.foreign {
        return Some("another compiler wrote a part of its object".into());
    }
    let of_module = sections(m);
    let names = symbols.sections.keys().chain(of_module.keys());
    if let Some(name) = names.into_iter().find(|n| symbols.sections.get(*n) != of_module.get(*n)) {
        return Some(format!("the section `{name}` of its object is not that of its module"));
    }
    let (funcs, datas) = (m.decls.funcs.iter().map(|f| &f.name), m.decls.datas.iter().map(|d| &d.name));
    // (macOS headers name `pthread_join` by its symbol: `\x01_pthread_join`.)
    let known: FxHashSet<&str> = funcs.chain(datas).chain(&m.decls.undefined).map(|n| n.strip_prefix("\x01_").unwrap_or(n)).collect();
    // (What the code generator adds: calls of the runtime, variables of threads.)
    let added = |name: &str| is_runtime(name) || matches!(name, "_tlv_bootstrap" | "_GLOBAL_OFFSET_TABLE_");
    let name = symbols.used.iter().find(|n| !known.contains(n.as_str()) && !added(n))?;
    Some(format!("its object uses `{name}`, which its module does not"))
}

/// Whether an object has the global symbols of its module, as strong or weak as
/// the module says. A tool can change them afterwards (`objcopy
/// --localize-symbol`, `--weaken`), and the module does not follow.
fn agrees(m: &ir::Module, symbols: &Symbols) -> bool {
    let (strong, weak): (FxHashSet<&String>, FxHashSet<&String>) = (symbols.strong.iter().collect(), symbols.weak.iter().collect());
    let has = |name: &str, list: &FxHashSet<&String>| list.contains(&name.to_owned());
    globals(m).all(|(name, linkage)| match linkage {
        l if l.is_discardable() => !has(name, &strong),
        l if l.is_weak() => has(name, &weak),
        _ => has(name, &strong),
    })
}

/// An object, or an archive member, that is in the program.
#[derive(Debug)]
pub struct Input {
    /// For the messages.
    pub name: String,
    pub symbols: Symbols,
    /// Its module ([`crate::symbols::read_member`]), if Forge compiled it.
    pub module: Option<ir::Module>,
}

/// What uses the program's symbols besides its objects.
#[derive(Debug, Default)]
pub struct Visible {
    /// The symbols something outside the objects names.
    pub names: FxHashSet<String>,
    /// Every symbol of default visibility is for other link units: a shared
    /// library, or a program that exports its symbols.
    pub exported: bool,
    /// The loader unites the copies of a C++ inline function that the program
    /// and its shared libraries have, and nothing says which of them do
    /// (macOS): the address of one can be compared with that of another.
    pub united: bool,
}

/// [`link`]'s result.
#[derive(Debug)]
pub struct Program {
    pub module: ir::Module,
    /// The inputs the module stands for.
    pub merged: Vec<usize>,
    /// Those that had a module and stay native objects, and why.
    pub left: Vec<(usize, String)>,
    /// Symbols the object of the module must define.
    pub defines: Vec<String>,
    /// Symbols it must not ask other objects for: the inputs defined them, and
    /// the linker could load one of these again.
    pub gone: FxHashSet<String>,
    /// How many symbols became the program's own.
    pub internalized: usize,
}

impl Program {
    /// Whether an object of the module with `symbols` can take the place of the
    /// inputs merged into it.
    pub fn check(&self, symbols: &Symbols) -> Result<(), String> {
        let defined: FxHashSet<&String> = symbols.defined().collect();
        if let Some(name) = self.defines.iter().find(|n| !defined.contains(n)) {
            return Err(format!("the optimized object does not define `{name}`"));
        }
        if let Some(name) = symbols.used.iter().find(|n| self.gone.contains(*n)) {
            return Err(format!("the optimized object asks for `{name}`, which is no symbol any more"));
        }
        Ok(())
    }
}

/// Functions compilers call, or know, by their names: a module with code for
/// one would give it to calls the optimizer makes up, and what the optimizer
/// knows about the name would be about that code. (The object alone has the
/// same calls, but each of them runs the linker's choice.)
pub fn is_runtime(name: &str) -> bool {
    const ALLOCATOR: &[&str] = &["malloc", "calloc", "realloc", "free", "aligned_alloc", "posix_memalign", "memalign", "valloc"];
    const RUNTIME_PREFIX: &[&str] = &[
        // Compiler-rt and libgcc.
        "__udiv", "__div", "__umod", "__mod", "__mul", "__add", "__sub", "__neg", "__ashl", "__ashr", "__lshr", "__clz", "__ctz",
        "__popcount", "__parity", "__ffs", "__bswap", "__fix", "__float", "__extend", "__trunc", "__powi", "__cmp", "__ucmp", "__unord",
        "__aarch64_", "__atomic_", "__sync_", "__cpu_", "__init_cpu_features", "__emutls_", "__tls_get_addr", "__chkstk", "__stack_chk_",
        // The C++ runtime, and the operators `new` and `delete`.
        "__cxa_", "__gxx_personality", "__gcc_personality", "_Unwind_", "_Znw", "_Zna", "_Zdl", "_Zda",
    ];
    let memory = name.strip_prefix("__").and_then(|n| n.strip_suffix("_chk")).is_some_and(|n| RUNTIME.contains(&n));
    RUNTIME.contains(&name) || memory || ALLOCATOR.contains(&name) || RUNTIME_PREFIX.iter().any(|p| name.starts_with(p))
}

/// How many definitions of a symbol the program's objects have.
#[derive(Debug, Clone, Copy, Default)]
struct Definitions {
    strong: u32,
    /// Weak ones that can mean something else each.
    interposable: u32,
    /// Copies that all mean the same ([`Linkage::is_odr`]).
    copies: u32,
    /// Weak ones of native objects, which do not say which of the two.
    native: u32,
}

/// The inputs whose module stays out, with the reasons.
fn leave_out(inputs: &mut [Input]) -> Vec<(usize, String)> {
    let mut left: Vec<(usize, String)> = Vec::new();
    let personality = |m: &ir::Module| m.decls.personality.map(|p| m.decls.func(p).name.clone());
    let common = inputs.iter().filter_map(|i| i.module.as_ref()).find_map(personality);
    for (i, input) in inputs.iter().enumerate() {
        let Some(m) = &input.module else { continue };
        let reason = if let Some(name) = global_names(m).find(|n| is_runtime(n)) {
            format!("it defines `{name}`, which compilers call by its name")
        } else if let Some(reason) = more_than_module(m, &input.symbols) {
            reason
        } else if !agrees(m, &input.symbols) {
            "its symbols are no longer those of its module".to_string()
        } else if personality(m).is_some_and(|p| common.as_ref() != Some(&p)) {
            "its exceptions have another personality routine".to_string()
        } else {
            continue;
        };
        left.push((i, reason));
    }
    for &(i, _) in &left {
        inputs[i].module = None;
    }

    let mut definitions: FxHashMap<&str, Definitions> = FxHashMap::default();
    for input in inputs.iter() {
        match &input.module {
            Some(m) => {
                for (name, linkage) in globals(m) {
                    let d = definitions.entry(name).or_default();
                    match () {
                        () if linkage.is_odr() => d.copies += 1,
                        () if linkage.is_weak() => d.interposable += 1,
                        () => d.strong += 1,
                    }
                }
            }
            None => {
                input.symbols.strong.iter().for_each(|n| definitions.entry(n).or_default().strong += 1);
                input.symbols.weak.iter().for_each(|n| definitions.entry(n).or_default().native += 1);
            }
        }
    }
    let mut clashes: Vec<(usize, String)> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        let Some(m) = &input.module else { continue };
        let targets: FxHashSet<&str> =
            m.decls.func_aliases.iter().flat_map(|a| [a.name.as_str(), m.decls.func(a.target).name.as_str()]).collect();
        let clash = globals(m).find(|(name, linkage)| {
            let d = definitions[name];
            let weak = d.interposable + d.native;
            match () {
                () if linkage.is_odr() => d.strong > 0 || d.interposable > 0,
                // The strong one replaces it ([`link`]). Which of several weak
                // ones the linker takes is not for this step to say.
                () if linkage.is_weak() => d.strong > 1 || d.strong == 0 && weak + d.copies > 1 || d.strong == 1 && targets.contains(name),
                () => d.strong > 1,
            }
        });
        if let Some((name, _)) = clash {
            clashes.push((i, format!("`{name}` has several definitions")));
        }
    }
    for &(i, _) in &clashes {
        inputs[i].module = None;
    }
    left.append(&mut clashes);

    // Copies that use a variable of their own object: the program has two of
    // it if one copy is a native object's.
    loop {
        let native: FxHashSet<&str> = inputs.iter().filter(|i| i.module.is_none()).flat_map(|i| &i.symbols.weak).map(String::as_str).collect();
        let found = inputs.iter().enumerate().find_map(|(i, input)| {
            let name = copies_with_state(input.module.as_ref()?).into_iter().find(|n| native.contains(n))?;
            Some((i, format!("its copy of `{name}` uses a variable of its own, and a native object has another copy")))
        });
        let Some((i, reason)) = found else { break };
        inputs[i].module = None;
        left.push((i, reason));
    }
    left.append(&mut constructors_after_native_ones(inputs));
    left.sort();
    left
}

/// The object of the program is where its first input was, so a constructor in
/// it runs before those of the native objects after that place. An input whose
/// constructors run after one of these stays where it is.
fn constructors_after_native_ones(inputs: &mut [Input]) -> Vec<(usize, String)> {
    let Some(first) = inputs.iter().position(|i| i.module.is_some()) else { return Vec::new() };
    let Some(native) = inputs[first..].iter().position(|i| i.module.is_none() && i.symbols.constructors) else { return Vec::new() };
    let native = first + native;
    let why = format!("its constructors run after those of {}", inputs[native].name);
    let after = inputs.iter_mut().enumerate().skip(native).filter(|(_, i)| i.module.is_some() && i.symbols.constructors);
    after.map(|(n, input)| {
        input.module = None;
        (n, why.clone())
    }).collect()
}

/// The module of the program, from the inputs in the order of the link. `Err`:
/// there is none, and the objects are to be linked as they are.
pub fn link(mut inputs: Vec<Input>, visible: &Visible) -> Result<Program, String> {
    let left = leave_out(&mut inputs);
    let mut needed = visible.names.clone();
    let mut strong: FxHashMap<String, usize> = FxHashMap::default();
    for (i, input) in inputs.iter().enumerate() {
        match &input.module {
            None => {
                needed.extend(input.symbols.used.iter().cloned());
                strong.extend(input.symbols.strong.iter().map(|n| (n.clone(), i)));
            }
            Some(m) => strong.extend(globals(m).filter(|(_, l)| !l.is_weak()).map(|(n, _)| (n.to_owned(), i))),
        }
    }
    let native: FxHashSet<String> = inputs.iter().filter(|i| i.module.is_none()).flat_map(|i| i.symbols.defined()).cloned().collect();
    let mut merged = Vec::new();
    let mut parts = Vec::new();
    let mut gone: FxHashSet<String> = FxHashSet::default();
    for (i, input) in inputs.into_iter().enumerate() {
        let Some(mut m) = input.module else { continue };
        gone.extend(global_names(&m).filter(|n| !native.contains(*n)).map(str::to_owned));
        // A weak definition gives way to the strong one, as in the linker.
        let replaced: Vec<String> = globals(&m)
            .filter(|(n, l)| l.is_interposable() && strong.get(*n).is_some_and(|&by| by != i))
            .map(|(n, _)| n.to_owned())
            .collect();
        for name in replaced {
            let symbol = m.decls.func_by_name(&name).map(Symbol::Func).or_else(|| m.decls.data_by_name(&name).map(Symbol::Data));
            undefine(&mut m, symbol.ok_or("a definition without a symbol")?);
        }
        merged.push(i);
        parts.push(m);
    }
    if parts.is_empty() {
        return Err(match left.first() {
            Some((_, reason)) => format!("no object can be merged ({reason})"),
            None => "no object has Forge's IR".into(),
        });
    }
    let mut m = ir::try_merge_modules(parts)?;
    for i in 0..m.bodies.len() {
        let Some(body) = &mut m.bodies[i] else { continue };
        if body.insts.iter().any(|inst| matches!(inst, InstData::CallIndirect { .. })) {
            direct_calls(body, &m.decls, |_| true);
        }
    }
    let internalized = internalize(&mut m, &Names { needed, native, exported: visible.exported, united: visible.united });
    m.decls.whole_program = true;
    ir::verify::verify_module(&m).map_err(|e| format!("invalid module: {e}"))?;
    let defines = globals(&m).filter(|(_, l)| !l.is_discardable()).map(|(n, _)| n.to_owned()).collect();
    Ok(Program { module: m, merged, left, defines, gone, internalized })
}

/// What [`internalize`] knows of the symbols something else names.
struct Names {
    /// The module must define them, if it does now.
    needed: FxHashSet<String>,
    /// Native objects define them too.
    native: FxHashSet<String>,
    exported: bool,
    /// [`Visible::united`]
    united: bool,
}

impl Names {
    /// Nothing but the module itself names the symbol.
    fn own(&self, name: &str, linkage: Linkage) -> bool {
        !self.needed.contains(name) && !self.native.contains(name) && (!self.exported || linkage.is_hidden())
    }

    fn linkage(&self, name: &str, linkage: Linkage) -> Linkage {
        if self.needed.contains(name) { linkage.kept() } else { linkage }
    }
}

/// Makes local the definitions that only the module uses. Returns how many. A
/// copy any object could have ([`Linkage::is_odr`]) that something else needs
/// stays in the object, used or not.
///
/// What is left alone is what the linker, or the C++ runtime, compares or
/// unites by name whatever the program does: the copies of data (type
/// information, inline variables and their guards), the functions behind a
/// `thread_local`, the symbols of a COMDAT group with several, and, where
/// shared libraries can have another copy ([`Visible::united`]), the functions
/// whose address the program takes.
fn internalize(m: &mut ir::Module, names: &Names) -> usize {
    // A call of the alias is already one of its target, unless it has another
    // signature.
    let mut used: FxHashSet<FuncId> = FxHashSet::default();
    if !m.decls.func_aliases.is_empty() {
        for body in m.bodies.iter().flatten() {
            body.for_each_symbol(|s| {
                if let Symbol::Func(f) = s {
                    used.insert(f);
                }
            });
        }
        used.extend(m.decls.datas.iter().flat_map(|d| &d.relocs).filter_map(|r| match r.target {
            Symbol::Func(f) => Some(f),
            Symbol::Data(_) => None,
        }));
    }
    let aliases = std::mem::take(&mut m.decls.func_aliases);
    let named = |a: &ir::FuncAlias| !names.own(&a.name, a.linkage) || m.decls.func_by_name(&a.name).is_some_and(|f| used.contains(&f));
    let (kept, dropped): (Vec<_>, Vec<_>) = aliases.into_iter().partition(named);
    let targets: FxHashSet<FuncId> = kept.iter().map(|a| a.target).collect();
    m.decls.func_aliases = kept;

    let mut groups: FxHashMap<String, u32> = FxHashMap::default();
    let keys = m.decls.funcs.iter().map(|f| f.group()).chain(m.decls.datas.iter().map(|d| d.group()));
    keys.flatten().for_each(|key| *groups.entry(key.to_owned()).or_default() += 1);
    let alone = |key: Option<&str>| key.is_none_or(|key| groups[key] == 1);

    let mut addresses: FxHashSet<FuncId> = FxHashSet::default();
    if names.united {
        let taken = m.bodies.iter().flatten().flat_map(|body| body.layout_insts().map(|(_, inst)| body.inst(inst))).filter_map(|inst| match *inst {
            InstData::SymbolAddr { sym: Symbol::Func(f), .. } => Some(f),
            _ => None,
        });
        addresses.extend(taken);
        addresses.extend(m.decls.datas.iter().flat_map(|d| &d.relocs).filter_map(|r| match r.target {
            Symbol::Func(f) => Some(f),
            Symbol::Data(_) => None,
        }));
    }
    let compared = |i: usize, f: &ir::FuncDecl| {
        f.linkage.is_odr() && !f.linkage.is_hidden() && f.addr_significant && addresses.contains(&FuncId::new(i))
    };

    let mut count = dropped.len();
    for (i, f) in m.decls.funcs.iter_mut().enumerate() {
        if !f.linkage.is_definition() || f.linkage == Linkage::Local {
            continue;
        }
        if !names.own(&f.name, f.linkage) {
            f.linkage = names.linkage(&f.name, f.linkage);
        } else if !targets.contains(&FuncId::new(i)) && !compared(i, f) && alone(f.group()) && ![TLS_INIT, TLS_WRAPPER].iter().any(|p| f.name.starts_with(p)) {
            (f.linkage, f.comdat) = (Linkage::Local, None);
            count += 1;
        }
    }
    for d in &mut m.decls.datas {
        if !d.linkage.is_definition() || d.linkage == Linkage::Local {
            continue;
        }
        if !names.own(&d.name, d.linkage) {
            d.linkage = names.linkage(&d.name, d.linkage);
        } else if !d.linkage.is_odr() && alone(d.group()) {
            (d.linkage, d.comdat) = (Linkage::Local, None);
            count += 1;
        }
    }
    count
}

/// The optimization level of a module made of files of several levels: the
/// highest, 1 to 3 (each function has its own file's), and the size all of
/// them favor.
pub fn level(m: &ir::Module) -> (u8, OptSize) {
    let bodies = || m.bodies.iter().flatten();
    (bodies().map(|b| b.opt_cap).max().unwrap_or(2).max(1), bodies().map(|b| b.opt_size).min().unwrap_or(OptSize::None))
}

#[cfg(test)]
mod tests;
