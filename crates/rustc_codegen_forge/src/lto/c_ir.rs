//! C in the whole-program step: the C that `forge cc` compiled for a build
//! script (`FORGE_CC=forge`), optimized together with the Rust that calls it.
//! So is the Zig that `forge zig` compiled: "C" below is any of the languages
//! of [`forge_ir::c_payload::SourceLang`] but Rust.
//!
//! * A library that bundles a static native library writes the C modules it
//!   finds in that archive (the payloads of its objects, see
//!   [`forge_ir::c_payload`]) next to its `.forge-lto`, as one module in the
//!   same format: `lib<name>.forge-c-ir` ([`write`]). Like the Rust module,
//!   it went through the first phase of the optimizer.
//! * What links reads those files as it reads its dependencies' modules and
//!   merges them ([`settle_definitions`], [`link`]). It writes one for the
//!   archives it links itself ([`write_own`]).
//!
//! The C stays in the rlib as well, and the linker can load any object of it.
//! What keeps a definition from being there twice is that an object is merged
//! whole or not at all. The merged module defines every global symbol of the
//! objects merged into it, so nothing is left undefined that would make the
//! linker load one of them. An object the program does not reach stays out,
//! as it would in an ordinary link: with its constructors, and with what it
//! needs of other libraries.
//!
//! Each object is a *member* here. [`MEMBER`] is how the file says which
//! symbols belong together.
//!
//! C++ has symbols that any number of objects define (`Linkage::is_odr`):
//! templates, inline functions and variables, virtual tables. They belong to
//! no member: one copy of each is in the merged module, as a weak symbol in a
//! COMDAT group, and the linker unites it with the copies of native objects.
//! Reaching one only brings a member where the linker would have loaded one,
//! that is when the code that uses it has no copy of its own. An inline
//! function that no one outside the module knows becomes one of the module's
//! own ([`Reach::private_copies`]).

use std::path::{Path, PathBuf};

use forge_ir as ir;
use forge_lto::calls::{direct_calls, known_callee};
use forge_lto::symbols::{
    TLS_INIT, TLS_WRAPPER, copies_with_state, defines_all, exclusive_names, global_names, globals, linkage, object_globals, read_member,
    symbol_of, undefine, used_names,
};
use ir::{DataId, FuncId, InstData, Linkage, Symbol};
use rustc_hash::{FxHashMap, FxHashSet};

/// The extension of a C module, next to the `.forge-lto` of the same crate.
pub(crate) const EXTENSION: &str = "forge-c-ir";

/// The name of the data objects that list what a member defines (one each,
/// with a suffix from the second on): a relocation to every function, to
/// every global data symbol, and to the data it keeps without a name, such as
/// its constructors.
/// Only the file has them: [`link`] removes them.
const MEMBER: &str = "__forge_c_member";

/// The name of the data object that lists what the crate's native objects
/// define, those [`merge_members`] leaves out: the names, separated by zeros.
/// Only the file has it: [`settle_definitions`] empties it.
const NATIVE: &str = "__forge_c_native";

/// Before a name of [`NATIVE`] that the native objects do not define but use,
/// for the names C++ mangles: a copy the merged module has of such a symbol
/// must stay in it.
const USED: char = '\x01';

/// Before a name of [`NATIVE`] that a member defines: the copy of a C++ symbol
/// that uses its object's own variables ([`copies_with_state`]), the only one
/// of the crate. Another crate may have another one.
const OWN: char = '\x02';

/// Where the C module of the crate whose module is at `lto` goes.
pub(crate) fn beside(lto: &Path) -> PathBuf {
    lto.with_extension(EXTENSION)
}

pub(crate) fn is_c(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == EXTENSION)
}

/// Whether a link merges its dependencies' C and C++. `FORGE_LTO_NATIVE=0`
/// turns it off, also under its first name, `FORGE_LTO_C`, and so do some
/// options of the linker ([`needs_objects_apart`]).
pub(crate) fn enabled(sess: &rustc_session::Session) -> bool {
    let mut args = sess.opts.unstable_opts.pre_link_args.iter().chain(&sess.opts.cg.link_args);
    let setting = std::env::var_os("FORGE_LTO_NATIVE").or_else(|| std::env::var_os("FORGE_LTO_C"));
    setting.is_none_or(|v| v != "0") && !args.any(|arg| needs_objects_apart(arg))
}

/// Whether `arg` makes the linker load every object of the libraries, so that
/// the merged ones would be there twice, or is `--wrap`, which redirects what
/// one object uses of another and no call inside the merged one.
fn needs_objects_apart(arg: &str) -> bool {
    let arg = arg.to_ascii_lowercase();
    let wrap = |option: &str| {
        let name = option.strip_prefix("--").or_else(|| option.strip_prefix('-'));
        name.is_some_and(|n| n.split(['=', ':']).next() == Some("wrap"))
    };
    ["whole-archive", "wholearchive", "all_load", "force_load"].iter().any(|w| arg.contains(w)) || arg.split(',').any(wrap)
}

// ---- the library's side ----

/// Writes the C module of this library, whose own module goes to `lto`, if an
/// archive it bundles has any. Whatever is wrong with an archive only means
/// that its crate's C stays out of the whole-program step.
pub(crate) fn write(tcx: rustc_middle::ty::TyCtxt<'_>, lto: &Path) {
    write_to(tcx, &beside(lto), false);
}

/// The C module of the archives that the program being linked (an executable
/// or a `cdylib`) has of its own, such as the ones its build script makes:
/// next to `output`, the program. `None` when there is none.
pub(crate) fn write_own(tcx: rustc_middle::ty::TyCtxt<'_>, output: &Path) -> Option<PathBuf> {
    let mut path = output.as_os_str().to_owned();
    path.push(".");
    path.push(EXTENSION);
    let path = PathBuf::from(path);
    // One left by an earlier build has nothing to do with this one.
    let _ = std::fs::remove_file(&path);
    // (rustc links these archives whole into a test harness.)
    if !tcx.sess.is_test_crate() {
        write_to(tcx, &path, true);
    }
    path.is_file().then_some(path)
}

fn write_to(tcx: rustc_middle::ty::TyCtxt<'_>, path: &Path, own: bool) {
    let start = std::time::Instant::now();
    let archives = linked_archives(tcx, own);
    if archives.is_empty() {
        return;
    }
    let note = |what: std::fmt::Arguments<'_>| {
        if ir::time::enabled() {
            ir::time::print(format_args!("{}: {what}", tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE)));
        }
    };
    let module = collect(&archives, tcx.sess.target.is_like_darwin, &rustc_codegen_ssa::back::versioned_llvm_target(tcx.sess));
    let written = module.and_then(|m| match m {
        Some((m, members)) => super::write(path, &m, &[], &[], 3, ir::OptSize::None).map(|()| members),
        None => Ok(0),
    });
    match written {
        Ok(0) => {}
        Ok(members) => note(format_args!("wrote C module {} ({members} objects) in {:?}", path.display(), start.elapsed())),
        Err(e) => note(format_args!("no C module: {e}")),
    }
}

/// The static libraries whose objects rustc copies into this rlib, or links
/// into this program (`own`), found as rustc finds them. Not the ones it links
/// whole (`+whole-archive`), or only under a condition the crate that links
/// decides (`#[link(cfg(..))]`).
fn linked_archives(tcx: rustc_middle::ty::TyCtxt<'_>, own: bool) -> Vec<PathBuf> {
    use crate::NativeLibKind;
    let sess = tcx.sess;
    let find = |name: &str, verbatim: bool| {
        let own = sess.staticlib_components(verbatim);
        let unix = ("lib", ".a");
        let forms = if verbatim || own == unix { vec![own] } else { vec![own, unix] };
        sess.target_filesearch()
            .cli_search_paths(rustc_session::search_paths::PathKind::Native)
            .flat_map(|dir| forms.iter().map(move |(prefix, suffix)| dir.dir.join(format!("{prefix}{name}{suffix}"))))
            .find(|p| p.exists())
    };
    let mut found = Vec::new();
    for lib in tcx.native_libraries(rustc_hir::def_id::LOCAL_CRATE) {
        let NativeLibKind::Static { bundle, whole_archive: None | Some(false), export_symbols: None | Some(false) } = lib.kind else {
            continue;
        };
        // (A program links what a library would leave to it.)
        if bundle == Some(false) && !own {
            continue;
        }
        if lib.cfg.is_some() {
            continue;
        }
        if let Some(path) = find(lib.name.as_str(), lib.verbatim.unwrap_or(false))
            && !found.contains(&path)
        {
            found.push(path);
        }
    }
    found
}

/// The C modules in `archives`, merged, and how many objects they are from.
/// `None` when there are none.
fn collect(archives: &[PathBuf], darwin: bool, triple: &str) -> Result<Option<(ir::Module, usize)>, String> {
    use rustc_data_structures::memmap::Mmap;
    let map = |path: &PathBuf| std::fs::File::open(path).and_then(|file| unsafe { Mmap::map(file) });
    let mut bytes = Vec::with_capacity(archives.len());
    for path in archives {
        bytes.push(map(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?);
    }
    // (First of all: few libraries with C have any that Forge compiled.)
    if !bytes.iter().any(|b| has_payload(b)) {
        return Ok(None);
    }
    let mut objects = Objects::default();
    for (path, bytes) in archives.iter().zip(&bytes) {
        read_archive(bytes, darwin, &mut objects).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    objects.modules = objects.modules.into_iter().map(|m| optimize_early(m, triple)).collect::<Result<_, _>>()?;
    for m in &mut objects.modules {
        forget_features(m, triple.starts_with("x86_64"));
    }
    merge_members(objects)
}

/// Whether an object in `archive` may have a payload, without reading any.
fn has_payload(archive: &[u8]) -> bool {
    memchr::memmem::find(archive, &ir::c_payload::MAGIC_PREFIX).is_some()
}

/// The first phase of the optimizer, which a Rust library runs on its own
/// module too, so that the programs that use it do not. On one member at a
/// time: what the linker takes from elsewhere for a function of another
/// object must not be inlined already.
#[cfg(feature = "backend")]
fn optimize_early(m: ir::Module, triple: &str) -> Result<ir::Module, String> {
    use forge::{CompileOptions, InlinePolicy, OptLevel};
    let bodies = || m.bodies.iter().flatten();
    let opts = CompileOptions {
        triple: triple.into(),
        opt_level: match bodies().map(|b| b.opt_cap).max() {
            None | Some(0) => return Ok(m),
            Some(1) => OptLevel::O1,
            Some(2) => OptLevel::O2,
            Some(_) => OptLevel::O3,
        },
        inline_policy: match bodies().map(|b| b.opt_size).min() {
            Some(ir::OptSize::Size) => InlinePolicy::Size,
            Some(ir::OptSize::MinSize) => InlinePolicy::MinSize,
            _ => InlinePolicy::Default,
        },
        ..Default::default()
    };
    let mut optimized = None;
    forge::compile_module_deferred(m, &opts, &mut |m| optimized = Some(m.clone()), MEMBER).map_err(|e| e.to_string())?;
    optimized.ok_or_else(|| "the optimizer stopped".into())
}

#[cfg(not(feature = "backend"))]
fn optimize_early(m: ir::Module, _: &str) -> Result<ir::Module, String> {
    Ok(m)
}

/// Takes from the functions of `m` the processor features their code gains
/// nothing from. Only a caller with the features of a function gets its body,
/// and zig compiles for the processor of the build machine unless it is told
/// otherwise: without this, nothing it compiled would ever be inlined into the
/// Rust of an ordinary build.
///
/// Done after the optimizer's first phase, for which the functions of one
/// object still have the same features.
fn forget_features(m: &mut ir::Module, x86: bool) {
    for (i, body) in m.bodies.iter().enumerate() {
        let Some(body) = body.as_ref().filter(|_| m.decls.funcs[i].target_features.is_some()) else { continue };
        if !gains_from_features(&m.decls, body, x86) {
            m.decls.funcs[i].target_features = None;
        }
    }
}

/// Whether the code for `f` depends on the processor features it enables.
/// Certain for what names instructions of one. Code generation for AArch64
/// uses no other, but on x86-64 vectors, bit counts and fused multiplications
/// have better code with some: so do loops, which may get vectors.
fn gains_from_features(decls: &ir::ModuleDecls, f: &ir::Function, x86: bool) -> bool {
    use ir::UnaryOp;
    let mut place = vec![usize::MAX; f.blocks.len()];
    for (at, block) in f.layout.iter().enumerate() {
        place[block.index()] = at;
    }
    f.layout_insts().any(|(block, inst)| {
        let data = f.inst(inst);
        let named = match *data {
            InstData::Call { callee, .. } => Some(decls.func(callee).name.as_str()),
            _ => None,
        };
        if let Some(name) = named.filter(|n| n.starts_with("__forge_")) {
            // (The inline assembly of these modules is for any processor: see
            // `forge_llvm_ir`'s `asm`.)
            use ir::a64_intrinsic::{A64_ASM_PREFIX, A64_SAVE_REGISTERS, A64_SYSCALL};
            use ir::x86_intrinsic::{X86_ASM_PREFIX, X86_COMPARE_MOVE_PREFIX};
            let assembly = [A64_ASM_PREFIX, A64_SAVE_REGISTERS, A64_SYSCALL, X86_ASM_PREFIX, X86_COMPARE_MOVE_PREFIX];
            return !assembly.iter().any(|p| name.starts_with(p));
        }
        if !x86 {
            return false;
        }
        let mut gains = matches!(named, Some("fma" | "fmaf"))
            || matches!(data, InstData::Unary { op: UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt, .. })
            || f.inst_results(inst).any(|v| f.value_type(v).is_vector());
        f.for_each_arg(inst, |v| gains |= f.value_type(v).is_vector());
        f.for_each_dest(inst, |dest| gains |= place[dest.block.index()] <= place[block.index()]);
        gains
    })
}

/// The objects of a crate's archives.
#[derive(Default)]
struct Objects {
    /// The modules of those that can be merged.
    modules: Vec<ir::Module>,
    /// What the others define for other objects. They (a file `forge cc` left
    /// to Clang, assembly) stay in the rlib only.
    native: FxHashSet<String>,
    /// The C++ symbols the others use and do not define.
    used: FxHashSet<String>,
}

/// Adds the objects of an archive to `objects`.
fn read_archive(archive: &[u8], darwin: bool, objects: &mut Objects) -> Result<(), String> {
    let file = object::read::archive::ArchiveFile::parse(archive).map_err(|e| e.to_string())?;
    if file.is_thin() {
        return Ok(());
    }
    for member in file.members() {
        let member = member.map_err(|e| e.to_string())?;
        // (A copy: objects are read through aligned types.)
        let object = member.data(archive).map_err(|e| e.to_string())?.to_vec();
        let module = match read_payload(&object) {
            Some(payload) => read_member(payload).map_err(|e| format!("{}: {e}", String::from_utf8_lossy(member.name())))?,
            None => None,
        };
        let defined = object_globals(&object, darwin, false);
        match module {
            Some(m) if defines_all(&m, &defined) => objects.modules.push(m),
            _ => {
                objects.native.extend(defined);
                objects.used.extend(object_globals(&object, darwin, true).into_iter().filter(|n| n.starts_with("_Z")));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "backend")]
fn read_payload(object: &[u8]) -> Option<&[u8]> {
    forge::read_ir_payload(object)
}

#[cfg(not(feature = "backend"))]
fn read_payload(_: &[u8]) -> Option<&[u8]> {
    None
}

/// One module of the members of a crate, each with its [`MEMBER`] object, and
/// how many there are (none: the module only has the [`NATIVE`] list). Left native, for the linker to say whether and which
/// one a program gets: members that define a symbol another object defines as
/// well, or one that another member uses weakly. So are those that use weakly
/// what another member uses strongly: one module has one linkage for the two,
/// and the program that reaches the first only would need the symbol.
///
/// Definitions that are copies of each other ([`Linkage::is_odr`]) are no
/// reason for any of this, unless an object has another kind of definition, or
/// the copies use variables of their objects.
fn merge_members(Objects { modules, mut native, used }: Objects) -> Result<Option<(ir::Module, usize)>, String> {
    let had_members = !modules.is_empty();
    let weakly_used = |m| used_names(m, Linkage::WeakImport).filter(|n| !n.starts_with(TLS_INIT));
    let mut definitions: FxHashMap<&str, u32> = native.iter().map(|n| (n.as_str(), 1)).collect();
    let mut exclusive: FxHashSet<&str> = FxHashSet::default();
    for m in &modules {
        exclusive.extend(exclusive_names(m));
        for name in exclusive_names(m).chain(weakly_used(m)) {
            *definitions.entry(name).or_default() += 1;
        }
    }
    let copies = |m| globals(m).filter(|(_, l)| l.is_odr()).map(|(name, _)| name);
    let mut mixed: FxHashSet<&str> = modules.iter().flat_map(copies).filter(|n| exclusive.contains(n)).collect();
    let mut with_state: FxHashMap<&str, u32> = modules.iter().flat_map(copies_with_state).map(|n| (n, 0)).collect();
    if !with_state.is_empty() {
        for name in modules.iter().flat_map(copies) {
            with_state.entry(name).and_modify(|n| *n += 1);
        }
        mixed.extend(with_state.iter().filter(|&(n, &count)| count > 1 || native.contains(*n)).map(|(n, _)| n));
    }
    let alone = |m| exclusive_names(m).all(|n| definitions[n] == 1) && !global_names(m).any(|n| mixed.contains(n));
    let mut keep: Vec<bool> = modules.iter().map(alone).collect();
    let merged = modules.iter().zip(&keep).filter(|(_, keep)| **keep);
    let strong: FxHashSet<&str> = merged.flat_map(|(m, _)| used_names(m, Linkage::Import)).collect();
    for (m, keep) in modules.iter().zip(&mut keep) {
        *keep &= !weakly_used(m).any(|n| strong.contains(n));
    }
    let mut own: Vec<String> = with_state.into_keys().filter(|n| !mixed.contains(n)).map(str::to_owned).collect();
    drop((definitions, exclusive, mixed, strong));
    let mut used = used;
    let mut kept = Vec::with_capacity(modules.len());
    for (m, keep) in modules.into_iter().zip(keep) {
        if keep {
            kept.push(m);
        } else {
            used.extend(used_names(&m, Linkage::Import).filter(|n| n.starts_with("_Z")).map(str::to_owned));
            native.extend(global_names(&m).map(str::to_owned));
        }
    }
    kept.retain_mut(add_member_list);
    let count = kept.len();
    // A crate whose members all stay native still says what its objects
    // define and use: the copies of another crate's members must not become
    // private while one of them names the symbol. (Without any member, the
    // crate's archives are not even read: see [`collect`].)
    if count == 0 && (!had_members || native.is_empty() && used.is_empty()) {
        return Ok(None);
    }
    let mut m = if count == 0 { ir::Module::new() } else { ir::try_merge_modules(kept)? };
    // (Not those of the members that stay native for another reason.)
    own.retain(|n| !native.contains(n));
    if !native.is_empty() || !used.is_empty() || !own.is_empty() {
        let used = used.into_iter().filter(|n| !native.contains(n)).map(|n| format!("{USED}{n}"));
        let mut names: Vec<String> = used.collect();
        names.extend(own.into_iter().map(|n| format!("{OWN}{n}")));
        names.extend(native);
        names.sort_unstable();
        let list = m.declare_data(NATIVE, Linkage::Local, ir::DataKind::ReadOnly);
        m.decls.define_data(list, 1, names.join("\0").into_bytes(), Vec::new());
    }
    Ok(Some((m, count)))
}

/// Adds the [`MEMBER`] object of a member. False for a member with nothing
/// global: no program can reach it. After the addresses, the object has the
/// names of the symbols the member wants the linker to find whatever uses them
/// (`ModuleDecls::undefined`), separated by zeros: only a program with the
/// member wants them.
fn add_member_list(m: &mut ir::Module) -> bool {
    if global_names(m).next().is_none() {
        return false;
    }
    // (Not the copies of what other objects define, `AvailableExternally`:
    // the object has no such symbol, and many members have the same copy.)
    let funcs = m.bodies.iter().enumerate().filter(|&(i, body)| body.is_some() && !m.decls.funcs[i].linkage.is_available_externally());
    let datas = m.decls.datas.iter().enumerate().filter(|(_, d)| d.linkage.is_definition() && (d.is_root() || d.linkage.is_odr()));
    let symbols = funcs.map(|(i, _)| Symbol::Func(FuncId::new(i))).chain(datas.map(|(i, _)| Symbol::Data(DataId::new(i))));
    let relocs: Vec<_> = symbols.enumerate().map(|(i, target)| ir::DataReloc { offset: 8 * i as u32, target, addend: 0, rel32: false }).collect();
    let mut bytes = vec![0; 8 * relocs.len()];
    bytes.extend(std::mem::take(&mut m.decls.undefined).join("\0").into_bytes());
    let list = m.declare_data(MEMBER, Linkage::Local, ir::DataKind::ReadOnly);
    m.decls.define_data(list, 8, bytes, relocs);
    true
}

// ---- the side of what links ----

/// Whether the file at `path` is a C module this plugin can read.
pub(crate) fn readable(path: &Path) -> bool {
    super::fetch(&[path.to_path_buf()], false, u64::MAX).is_ok()
}

/// The [`MEMBER`] objects of `m`.
fn member_lists(m: &ir::Module) -> Vec<DataId> {
    let datas = m.decls.datas.iter().enumerate();
    datas.filter(|(_, d)| d.linkage == Linkage::Local && d.name.starts_with(MEMBER)).map(|(i, _)| DataId::new(i)).collect()
}

/// Takes the member `list` out of `m`: the program gets its symbols from the
/// linker, like those of any native object. The copies it has of C++'s shared
/// symbols stay in `m`, and in the list, for the other members that had one
/// before they were merged.
fn leave_to_linker(m: &mut ir::Module, list: DataId) {
    let (copies, own): (Vec<_>, Vec<_>) =
        std::mem::take(&mut m.decls.datas[list.index()].relocs).into_iter().partition(|r| linkage(m, r.target).is_odr());
    let listed: FxHashSet<Symbol> = copies.iter().chain(&own).map(|r| r.target).collect();
    m.decls.func_aliases.retain(|a| {
        !listed.contains(&Symbol::Func(a.target)) || (a.linkage.is_odr() && m.decls.funcs[a.target.index()].linkage.is_odr())
    });
    for reloc in own {
        undefine(m, reloc.target);
    }
    let d = &mut m.decls.datas[list.index()];
    d.relocs = copies;
    // Says that the linker has the member ([`Reach::new`]).
    d.bytes.clear();
}

/// Before the merge, which takes the first definition of a symbol and drops
/// the others: leaves to the linker the members that define a symbol which
/// another module, or a native object of another crate's, defines too, or which
/// another module uses as something else (a function declared as data). `c`
/// says which of `parts` are C modules. Returns what [`link`] must know and the
/// merge forgets.
///
/// Many members may have a copy of a symbol of C++'s, and so may the native
/// objects. They only clash with a definition that is not such a copy, or with
/// each other when one uses variables of its object.
pub(crate) fn settle_definitions(parts: &mut [ir::Module], c: &[bool]) -> Settled {
    let mut weak = Weak::default();
    let Clashes { members, replaced, used, native } = clashes(parts, c, &mut weak);
    for (m, _) in parts.iter_mut().zip(c).filter(|(_, c)| **c) {
        for d in m.decls.datas.iter_mut().filter(|d| d.linkage == Linkage::Local && d.name == NATIVE) {
            d.bytes = Vec::new();
        }
    }
    // With `panic=abort` Rust only says that nothing unwinds in the whole of
    // its module. The merged one unwinds if the C does.
    if parts.iter().zip(c).any(|(m, &c)| c && m.decls.unwind) {
        for (m, _) in parts.iter_mut().zip(c).filter(|(m, c)| !**c && !m.decls.unwind) {
            for d in &mut m.decls.funcs {
                d.nounwind |= d.linkage.is_definition() || ir::is_rust_mangled(&d.name);
            }
        }
    }
    for (p, symbol) in used {
        match symbol {
            Symbol::Func(f) => {
                let d = &mut parts[p].decls.funcs[f.index()];
                d.linkage = d.linkage.kept();
            }
            Symbol::Data(d) => {
                let d = &mut parts[p].decls.datas[d.index()];
                d.linkage = d.linkage.kept();
            }
        }
    }
    for (p, name) in replaced {
        let m = &mut parts[p];
        m.decls.func_aliases.retain(|a| a.name != name);
        let symbol = m.decls.func_by_name(&name).map(Symbol::Func).or_else(|| m.decls.data_by_name(&name).map(Symbol::Data));
        if let Some(symbol) = symbol {
            undefine(m, symbol);
        }
    }
    for (p, list) in members {
        leave_to_linker(&mut parts[p], list);
    }
    Settled { weak, native }
}

/// What [`settle_definitions`] knows of the modules it was given.
#[derive(Default)]
pub(crate) struct Settled {
    weak: Weak,
    /// The copies that native objects have as well.
    native: FxHashSet<String>,
}

#[derive(Default)]
struct Clashes {
    /// Members for the linker: (part, list).
    members: FxHashSet<(usize, DataId)>,
    /// Copies of a symbol that has another definition as well.
    replaced: Vec<(usize, String)>,
    /// Copies that a native object may use.
    used: Vec<(usize, Symbol)>,
    /// Copies that a native object has as well.
    native: FxHashSet<String>,
}

/// What [`settle_definitions`] does something about.
fn clashes(parts: &[ir::Module], c: &[bool], weak: &mut Weak) -> Clashes {
    let mut found = Clashes::default();
    // The members by symbol: (part, list, a function).
    let mut owner: FxHashMap<&str, (usize, DataId, bool)> = FxHashMap::default();
    // Those that have a copy of a shared symbol, and whether it is a function.
    type Copies = (bool, Vec<(usize, DataId, Symbol)>);
    let mut copies: FxHashMap<&str, Copies> = FxHashMap::default();
    let c_parts = || parts.iter().enumerate().filter(|(p, _)| c[*p]);
    for (p, m) in c_parts() {
        let mut aliases: FxHashMap<FuncId, Vec<&ir::FuncAlias>> = FxHashMap::default();
        for a in &m.decls.func_aliases {
            aliases.entry(a.target).or_default().push(a);
        }
        for list in member_lists(m) {
            let mut defines = |name, linkage: Linkage, symbol: Symbol| {
                let func = matches!(symbol, Symbol::Func(_));
                if linkage == Linkage::Local {
                } else if linkage.is_odr() {
                    copies.entry(name).or_insert((func, Vec::new())).1.push((p, list, symbol));
                } else if let Some((p0, list0, _)) = owner.insert(name, (p, list, func)) {
                    found.members.extend([(p0, list0), (p, list)]);
                }
            };
            for reloc in &m.decls.datas[list.index()].relocs {
                match reloc.target {
                    Symbol::Func(f) => {
                        let d = &m.decls.funcs[f.index()];
                        defines(&d.name, d.linkage, reloc.target);
                        for a in aliases.get(&f).into_iter().flatten() {
                            defines(&a.name, a.linkage, reloc.target);
                        }
                    }
                    Symbol::Data(d) => defines(&m.decls.datas[d.index()].name, m.decls.datas[d.index()].linkage, reloc.target),
                }
            }
        }
    }
    if owner.is_empty() && copies.is_empty() {
        return found;
    }
    for (p, m) in parts.iter().enumerate() {
        let funcs = m.decls.funcs.iter().map(|f| (f.name.as_str(), f.linkage, true));
        let datas = m.decls.datas.iter().map(|d| (d.name.as_str(), d.linkage, false));
        let data_aliases = m.decls.data_aliases.iter().map(|a| (a.name.as_str(), a.linkage, false));
        let func_aliases = m.decls.func_aliases.iter().map(|a| (a.name.as_str(), a.linkage, true));
        for (name, linkage, func) in funcs.chain(datas).chain(data_aliases).chain(func_aliases) {
            if linkage == Linkage::Local || ir::is_rust_mangled(name) {
                continue;
            }
            if linkage == Linkage::WeakImport {
                weak.entry(name.to_owned()).or_default().push(p as u32);
            }
            if let Some(&(o, list, as_func)) = owner.get(name)
                && (func != as_func || (linkage.is_definition() && p != o))
            {
                found.members.insert((o, list));
            }
            if let Some((as_func, places)) = copies.get(name)
                && (func != *as_func || (linkage.is_definition() && !linkage.is_odr()))
            {
                found.members.extend(places.iter().map(|&(p, list, _)| (p, list)));
                found.replaced.extend(places.iter().map(|&(p, ..)| (p, name.to_owned())));
            }
        }
    }
    let mut own: FxHashMap<&str, usize> = FxHashMap::default();
    let mut native: FxHashSet<&str> = FxHashSet::default();
    for (_, m) in c_parts() {
        for d in m.decls.datas.iter().filter(|d| d.linkage == Linkage::Local && d.name == NATIVE) {
            for name in d.bytes.split(|&b| b == 0).filter_map(|n| std::str::from_utf8(n).ok()) {
                if let Some(name) = name.strip_prefix(USED) {
                    found.used.extend(copies.get(name).into_iter().flat_map(|c| &c.1).map(|&(p, _, symbol)| (p, symbol)));
                } else if let Some(name) = name.strip_prefix(OWN) {
                    own.insert(name, copies.get(name).map_or(0, |c| c.1.len()));
                } else {
                    native.insert(name);
                    if let Some(&(o, list, _)) = owner.get(name) {
                        found.members.insert((o, list));
                    }
                }
            }
        }
    }
    for (name, _) in own.into_iter().filter(|(name, count)| *count > 1 || native.contains(name)) {
        for &(p, list, _) in copies.get(name).into_iter().flat_map(|c| &c.1) {
            found.members.insert((p, list));
            found.replaced.push((p, name.to_owned()));
        }
    }
    found.native = native.into_iter().filter(|n| copies.contains_key(n)).map(str::to_owned).collect();
    found
}

/// The modules, by their place in the merge, that use each symbol weakly: for
/// the linker no reason to load an object, and null when nothing defines it.
/// One strong use anywhere makes the merged symbol strong.
pub(crate) type Weak = FxHashMap<String, Vec<u32>>;

/// What the C was to a whole program.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Stats {
    /// The C functions the program reaches.
    pub funcs: usize,
    /// The crates they come from.
    pub crates: usize,
    /// Calls from Rust that stay indirect, since the two sides do not agree
    /// on the function's type.
    pub indirect: usize,
}

/// After the merge: leaves out the members the program does not reach, and
/// makes the calls between the two languages direct. `c` says which of the
/// merged modules were C, `settled` is what [`settle_definitions`] returned, and
/// `named` says whether something outside the module (the linker's export
/// list, assembly) uses a symbol.
pub(crate) fn link(m: &mut ir::Module, c: &[bool], settled: Settled, named: impl Fn(&str) -> bool) -> Stats {
    let lists = member_lists(m);
    if lists.is_empty() {
        return Stats::default();
    }
    let Settled { weak, native } = settled;
    let mut reach = Reach::new(m, &lists, weak);
    reach.roots(m, &named);
    reach.walk(m, &lists);
    let home = std::mem::take(&mut m.decls.home);
    let from = |f: usize| home.get(f).map(|&h| h as usize).filter(|&h| c.get(h) == Some(&true));
    // (A shared symbol is of C++, and of no crate.)
    let is_c = |f: usize| from(f).is_some() || reach.copies.contains_key(&Symbol::Func(FuncId::new(f)));
    let mut stats = Stats::default();
    let mut crates = vec![false; c.len()];
    for f in (0..m.bodies.len()).filter(|&f| reach.funcs[f]) {
        let Some(body) = &mut m.bodies[f] else { continue };
        if is_c(f) {
            stats.funcs += 1;
            from(f).into_iter().for_each(|h| crates[h] = true);
        }
        if reach.indirect[f] {
            let kept = direct_calls(body, &m.decls, |callee| (is_c(f) || is_c(callee.index())) && reach.funcs[callee.index()]);
            if !is_c(f) {
                stats.indirect += kept.into_iter().filter(|callee| is_c(callee.index())).count();
            }
        }
    }
    stats.crates = crates.into_iter().filter(|&c| c).count();
    m.decls.home = home;
    for (k, &list) in lists.iter().enumerate() {
        // Each C file is a module of its own to the inliner: no call between
        // two of them was looked at before.
        for reloc in &m.decls.datas[list.index()].relocs {
            if let Symbol::Func(f) = reloc.target {
                let shared = reach.copies.get(&reloc.target).is_some_and(|members| members.len() > 1);
                m.decls.home[f.index()] = if shared { ir::HOME_SHARED } else { (c.len() + k) as u32 };
            }
        }
        if reach.members[k] {
            let d = &mut m.decls.datas[list.index()];
            let names = d.bytes.split_off((8 * d.relocs.len()).min(d.bytes.len()));
            d.relocs.clear();
            let names = names.split(|&b| b == 0).filter(|n| !n.is_empty());
            m.decls.undefined.extend(names.map(|n| String::from_utf8_lossy(n).into_owned()));
        } else {
            leave_to_linker(m, list);
            m.decls.datas[list.index()].relocs.clear();
        }
        // (Or a constant of zeros could be merged into it.)
        m.decls.datas[list.index()].bytes.clear();
    }
    m.decls.undefined.sort_unstable();
    m.decls.undefined.dedup();
    let private: Vec<FuncId> = reach.private_copies(m, &native).collect();
    for &symbol in reach.copies.keys() {
        let (reached, linkage) = match symbol {
            Symbol::Func(f) => (reach.funcs[f.index()], &mut m.decls.funcs[f.index()].linkage),
            Symbol::Data(d) => (reach.datas[d.index()], &mut m.decls.datas[d.index()].linkage),
        };
        if reached && reach.named.contains(&symbol) {
            *linkage = linkage.kept();
        } else if !reached {
            undefine(m, symbol);
        }
    }
    for f in private {
        let d = &mut m.decls.funcs[f.index()];
        (d.linkage, d.comdat) = (Linkage::Local, None);
    }
    let funcs = &m.decls.funcs;
    m.decls.func_aliases.retain(|a| funcs[a.target.index()].linkage.is_definition());
    // What only code that stays out uses strongly is weak again.
    for (symbol, _) in reach.weak.into_iter().filter(|(symbol, _)| !reach.strong.contains(symbol)) {
        let linkage = match symbol {
            Symbol::Func(f) => &mut m.decls.funcs[f.index()].linkage,
            Symbol::Data(d) => &mut m.decls.datas[d.index()].linkage,
        };
        if *linkage == Linkage::Import {
            *linkage = Linkage::WeakImport;
        }
    }
    stats
}

/// What a program reaches, with C members entering it whole.
struct Reach {
    funcs: Vec<bool>,
    datas: Vec<bool>,
    members: Vec<bool>,
    /// The functions with an indirect call of a known function.
    indirect: Vec<bool>,
    /// The member that lists each symbol, or `u32::MAX`. Of a shared symbol,
    /// the member its one copy is from.
    func_member: Vec<u32>,
    data_member: Vec<u32>,
    /// The shared symbols, and the members that had a copy of each.
    copies: FxHashMap<Symbol, Vec<u32>>,
    /// Those that something outside the module uses.
    named: FxHashSet<Symbol>,
    /// Members the linker has, whose copies of shared symbols are still here.
    native: Vec<bool>,
    /// The shared symbols of COMDAT groups that have others in them: all of
    /// them are in an object, or none is.
    groups: FxHashMap<Symbol, Vec<Symbol>>,
    /// The targets of the function aliases, by the declaration that has the
    /// alias's name.
    aliases: FxHashMap<FuncId, FuncId>,
    /// The modules that use a symbol weakly, and the symbols among these that
    /// the program also uses strongly.
    weak: FxHashMap<Symbol, Vec<u32>>,
    strong: FxHashSet<Symbol>,
    /// The symbols to follow, each with the member that uses it.
    work: Vec<(Symbol, u32)>,
    /// The members to enter.
    entered: Vec<u32>,
}

/// Code of Rust's, or of nobody in particular, instead of a member.
const NO_MEMBER: u32 = u32::MAX;

impl Reach {
    fn new(m: &ir::Module, lists: &[DataId], weak: Weak) -> Self {
        let aliased: FxHashMap<&str, FuncId> = m.decls.func_aliases.iter().map(|a| (a.name.as_str(), a.target)).collect();
        let symbol = |name: &str| {
            let func = aliased.get(name).copied().or_else(|| m.decls.func_by_name(name));
            func.map(Symbol::Func).or_else(|| m.decls.data_by_name(name).map(Symbol::Data))
        };
        let (funcs, datas) = (m.decls.funcs.len(), m.decls.datas.len());
        let mut reach = Reach {
            funcs: vec![false; funcs],
            datas: vec![false; datas],
            members: vec![false; lists.len()],
            indirect: vec![false; funcs],
            func_member: vec![NO_MEMBER; funcs],
            data_member: vec![NO_MEMBER; datas],
            copies: FxHashMap::default(),
            named: FxHashSet::default(),
            native: lists.iter().map(|l| m.decls.datas[l.index()].bytes.is_empty()).collect(),
            groups: FxHashMap::default(),
            aliases: aliased.iter().filter_map(|(name, &target)| Some((m.decls.func_by_name(name)?, target))).collect(),
            weak: weak.into_iter().filter_map(|(name, modules)| Some((symbol(&name)?, modules))).collect(),
            strong: FxHashSet::default(),
            work: Vec::new(),
            entered: Vec::new(),
        };
        for (k, list) in lists.iter().enumerate() {
            for reloc in &m.decls.datas[list.index()].relocs {
                let member = match reloc.target {
                    Symbol::Func(f) => &mut reach.func_member[f.index()],
                    Symbol::Data(d) => &mut reach.data_member[d.index()],
                };
                if !linkage(m, reloc.target).is_odr() {
                    *member = k as u32;
                    continue;
                }
                *member = (*member).min(k as u32);
                let copies = reach.copies.entry(reloc.target).or_default();
                if copies.last() != Some(&(k as u32)) {
                    copies.push(k as u32);
                }
            }
        }
        let mut keys: FxHashMap<&str, Vec<Symbol>> = FxHashMap::default();
        for &symbol in reach.copies.keys() {
            let key = match symbol {
                Symbol::Func(f) => m.decls.funcs[f.index()].group(),
                Symbol::Data(d) => m.decls.datas[d.index()].group(),
            };
            if let Some(key) = key {
                keys.entry(key).or_default().push(symbol);
            }
        }
        for group in keys.into_values().filter(|g| g.len() > 1) {
            reach.groups.extend(group.iter().map(|&s| (s, group.clone())));
        }
        reach
    }

    /// What another object can name, except that what a member defines only counts
    /// once something reaches the member.
    fn roots(&mut self, m: &ir::Module, named: &impl Fn(&str) -> bool) {
        let personality = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality"));
        let aliased: FxHashSet<FuncId> = m.decls.func_aliases.iter().filter(|a| named(&a.name)).map(|a| a.target).collect();
        for (i, f) in m.decls.funcs.iter().enumerate() {
            let member = self.func_member[i] != NO_MEMBER;
            let symbol = Symbol::Func(FuncId::new(i));
            let named = || named(&f.name) || aliased.contains(&FuncId::new(i));
            if self.weak.contains_key(&symbol) && named() {
                self.strong.insert(symbol);
            }
            // (A copy of another object's function is only reached through
            // a use: its body names what a call of it may bring once inlined.)
            let root = f.linkage != Linkage::Local && !f.linkage.is_available_externally() && (!member || named());
            if root || personality.is_some_and(|p| p.index() == i) {
                self.root(symbol, member);
            }
        }
        for (i, d) in m.decls.datas.iter().enumerate() {
            let member = self.data_member[i] != NO_MEMBER;
            let symbol = Symbol::Data(DataId::new(i));
            if self.weak.contains_key(&symbol) && named(&d.name) {
                self.strong.insert(symbol);
            }
            if if member { d.linkage != Linkage::Local && named(&d.name) } else { d.is_root() } {
                self.root(symbol, member);
            }
        }
    }

    fn root(&mut self, symbol: Symbol, named: bool) {
        if named {
            self.named.insert(symbol);
        }
        self.follow(symbol, NO_MEMBER);
    }

    /// Follows a use of `symbol` in the code of the merge's module `module`,
    /// and of `member` there. (In data, every use counts as strong: no one
    /// knows its module.)
    fn uses(&mut self, symbol: Symbol, module: Option<u32>, member: u32) {
        if let Some(weak) = self.weak.get(&symbol) {
            if module.is_some_and(|m| weak.contains(&m)) {
                return;
            }
            self.strong.insert(symbol);
        }
        self.follow(symbol, member);
    }

    fn follow(&mut self, symbol: Symbol, member: u32) {
        // The linker loads nothing for a symbol the object has itself.
        if let Some(copies) = self.copies.get(&symbol)
            && !copies.contains(&member)
        {
            self.entered.extend(copies.iter().find(|&&k| !self.native[k as usize]));
        }
        self.work.push((symbol, member));
    }

    /// The shared functions that can be the program's own, like a `static` one:
    /// the inliner moves the only use of such a function, and the optimizer
    /// changes its parameters. `native` has the names of those that native
    /// objects have copies of.
    ///
    /// A second copy in the program must make no difference, so this is for
    /// functions only, whose address the source does not compare
    /// (`addr_significant`). An inline variable, its guard and type information
    /// (compared by address where names are unique) stay shared, and so do
    /// constants: the optimizer reads them either way. What another object
    /// names, or could name because this object promised it
    /// ([`Linkage::WeakOdr`]), stays as well, and the functions of one COMDAT
    /// group together.
    fn private_copies<'a>(&'a self, m: &'a ir::Module, native: &'a FxHashSet<String>) -> impl Iterator<Item = FuncId> + 'a {
        let aliased: FxHashSet<FuncId> = m.decls.func_aliases.iter().map(|a| a.target).collect();
        self.copies.iter().filter_map(move |(&symbol, members)| {
            let Symbol::Func(f) = symbol else { return None };
            let d = &m.decls.funcs[f.index()];
            let private = self.funcs[f.index()]
                && d.linkage.is_discardable()
                && !d.addr_significant
                // Functions by their linkage, but of a variable.
                && ![TLS_INIT, TLS_WRAPPER].iter().any(|p| d.name.starts_with(p))
                && !self.named.contains(&symbol)
                && !native.contains(&d.name)
                && !members.iter().any(|&k| self.native[k as usize])
                && !self.groups.contains_key(&symbol)
                && !aliased.contains(&f);
            private.then_some(f)
        })
    }

    fn enter(&mut self, m: &ir::Module, lists: &[DataId], member: u32) {
        if let Some(live) = self.members.get_mut(member as usize)
            && !std::mem::replace(live, true)
        {
            // (What the object has a copy of for its own use only goes when
            // nothing uses it.)
            let symbols = m.decls.datas[lists[member as usize].index()].relocs.iter().map(|r| r.target);
            self.work.extend(symbols.filter(|&s| !linkage(m, s).is_discardable()).map(|s| (s, member)));
        }
    }

    /// The member whose code `symbol` is, for one that `user` reaches. A
    /// symbol that is only its own brings the member in.
    fn visit(&mut self, m: &ir::Module, symbol: Symbol, user: u32) -> u32 {
        let member = match symbol {
            Symbol::Func(f) => self.func_member[f.index()],
            Symbol::Data(d) => self.data_member[d.index()],
        };
        if let Some(group) = self.groups.get(&symbol) {
            self.work.extend(group.iter().map(|&s| (s, member)));
        }
        if member == NO_MEMBER {
            return user;
        }
        // (A local function is reached from its member, which is there
        // already, or from a shared symbol, which does not bring it.)
        if !self.copies.contains_key(&symbol) && linkage(m, symbol) != Linkage::Local {
            self.entered.push(member);
        }
        member
    }

    fn walk(&mut self, m: &ir::Module, lists: &[DataId]) {
        loop {
            while let Some(member) = self.entered.pop() {
                self.enter(m, lists, member);
            }
            let Some((symbol, user)) = self.work.pop() else { break };
            match symbol {
                Symbol::Func(f) => {
                    if std::mem::replace(&mut self.funcs[f.index()], true) {
                        continue;
                    }
                    let member = self.visit(m, symbol, user);
                    let home = m.decls.home.get(f.index()).copied();
                    let Some(body) = m.bodies.get(f.index()).and_then(Option::as_ref) else {
                        if let Some(&target) = self.aliases.get(&f) {
                            self.uses(Symbol::Func(target), None, user);
                        }
                        continue;
                    };
                    for (_, inst) in body.layout_insts() {
                        let inst = body.inst(inst);
                        if let Some(used) = symbol_of(inst) {
                            self.uses(used, home, member);
                        } else if let InstData::CallIndirect { callee, .. } = *inst
                            && known_callee(body, callee).is_some()
                        {
                            self.indirect[f.index()] = true;
                        }
                    }
                    // The type information objects its catch clauses name.
                    for &t in body.eh.iter().flat_map(|eh| &eh.types) {
                        self.uses(Symbol::Data(t), home, member);
                    }
                }
                Symbol::Data(d) => {
                    if !std::mem::replace(&mut self.datas[d.index()], true) {
                        let member = self.visit(m, symbol, user);
                        for r in &m.decls.datas[d.index()].relocs {
                            self.uses(r.target, None, member);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(test, unix, feature = "backend"))]
mod tests;
