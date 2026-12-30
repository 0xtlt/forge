//! LLVM IR to `forge_ir::Module` lowering.
//!
//! The lowerer accepts the subset of Clang's unoptimized (`-O<n> -Xclang
//! -disable-llvm-passes`) output that Forge can compile without changing
//! the program's meaning. Every construct outside that subset is reported as
//! [`LowerError::Unsupported`] with a [`Reason`], so the caller can compile
//! the translation unit with the real compiler instead: the lowerer never
//! guesses.
//!
//! Module-level work lives here (target checks, symbols, linkage, globals,
//! constructors, `llvm.used`, debug files); function bodies are in `func`,
//! exceptions in `eh`, arithmetic and casts in `scalar`, vectors in `vector`, `wide`, `mask` and `odd`,
//! atomics in `atomic`, `llvm.*` intrinsics in `intrinsics` (those of one
//! target in `target_intrinsics`), inline assembly in `asm`.

pub mod abi;
pub mod consts;
pub mod error;
pub mod target;
pub mod ty;

mod asm;
mod atomic;
mod big;
mod debug;
pub(crate) mod eh;
mod expect;
mod features;
mod func;
mod intrinsics;
mod mask;
mod narrow;
mod objc;
mod odd;
mod scalar;
mod split;
mod swift_defaults;
mod swift_hasher;
mod swift_lanes;
mod swift_masks;
mod swift_recursion;
mod swift_search;
mod swift_witness;
mod target_intrinsics;
mod vector;
mod wide;

use std::rc::Rc;

use forge_ir::a64_intrinsic::A64_INTRINSIC_PREFIX;
use forge_ir::x86_intrinsic::X86_INTRINSIC_PREFIX;
use forge_ir::{DataId, DataKind, DataReloc, FuncId, InlineHint, Linkage as FLinkage, Symbol};
use rustc_hash::FxHashMap;

use self::abi::{AbiSig, ParamIn};
use self::consts::{SV, decode_cstring, decode_name};
pub use self::error::{LowerError, Reason, ReasonKind};
use self::error::{LResult, malformed, unsupported};
use self::target::{Arch, Target};
use crate::ast::{self, Attr, Constant, GlobalRef, Linkage, Module, UnnamedAddr, Visibility};
use crate::layout::{DataLayout, Endianness, TypeLayouts};

/// Options of [`lower_module`].
#[derive(Debug, Clone, Default)]
pub struct LowerOptions {
    /// The target the caller compiles for. It must name the same
    /// architecture and operating system as the module's `target triple`.
    pub triple: Option<String>,
    /// Compile `indirectbr` and `blockaddress`, as a `switch` on numbers that
    /// stand for the blocks. Zig writes them for a labeled `switch`. C's
    /// computed `goto` is better left to Clang: an interpreter written with
    /// it wants one jump per instruction it runs, and unoptimized IR has a
    /// single `indirectbr` for all of them.
    pub indirect_branches: bool,
    /// Compile the math functions of `fp128` (`llvm.floor.f128`, `frem`), as
    /// calls of `floorl` and `fmodl` on AArch64 Linux, of `floorf128` and
    /// `fmodf128` elsewhere. The target's runtime or math library must supply
    /// each function the module uses.
    /// Arithmetic, comparisons and conversions only need the compiler's
    /// runtime, and are always compiled.
    pub quad_math: bool,
    /// The driver requested compact code even for functions without a size attribute.
    pub optimize_for_size: bool,
    /// The module stands for a compilation by `clang` at `-O1` or above, which
    /// also compiles it if it is refused: `forge cc`. A named argument with two
    /// places on the stack of arm64 macOS goes where that `clang` has it. A
    /// refusal would give it the same place, in an object without Forge's IR.
    /// Without this, such a module is refused: the other callers of Forge link
    /// with objects of `clang -O0`.
    pub optimized_clang: bool,
}

/// Which functions keep a frame record, as the module's `"frame-pointer"`
/// attributes ask (the strongest request over all functions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum FramePointerPolicy {
    /// `"frame-pointer"="none"`.
    #[default]
    MayOmit,
    /// `"frame-pointer"="non-leaf"`.
    NonLeaf,
    /// `"frame-pointer"="all"`.
    Always,
}

/// Counts of what the lowering produced.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LowerStats {
    /// Function bodies lowered.
    pub functions: usize,
    /// Functions only declared (imports).
    pub declarations: usize,
    /// Data objects defined.
    pub globals: usize,
    /// LLVM instructions lowered.
    pub insts: usize,
    /// `alloca`s turned into SSA variables.
    pub promoted_allocas: usize,
    /// `alloca`s kept in memory (stack slots).
    pub stack_slots: usize,
    /// `available_externally` bodies kept for the optimizer (C++'s `extern
    /// template`, C's `extern inline`): it may inline them, and drops them
    /// before code generation.
    pub available_externally: usize,
    /// `available_externally` bodies with something the lowering does not
    /// support: those functions are only declared, and the rest of the module
    /// is compiled as usual.
    pub available_externally_dropped: usize,
}

/// The result of [`lower_module`].
#[derive(Debug)]
pub struct Lowered {
    pub module: forge_ir::Module,
    /// The triple to compile the module for.
    pub triple: String,
    pub frame_pointers: FramePointerPolicy,
    /// Some function asks for unwind tables (`uwtable`), or something may
    /// unwind through one (it is not `nounwind`).
    pub unwind_tables: bool,
    /// Names of the symbols the LLVM module defines for others (functions,
    /// data and aliases that are neither local nor imports), sorted.
    pub defined_globals: Vec<String>,
    /// The ones the object may leave out when nothing in it uses them
    /// (`linkonce_odr`: C++ inline functions), sorted. Not in
    /// `defined_globals`.
    pub discardable_globals: Vec<String>,
    /// Candidates carrying Clang's ARC lifetime guarantees. Only meaningful
    /// on the freshly lowered bodies, before any rewriting or inlining.
    /// Each bit in the mask identifies a scalar message operand.
    pub objc_forwarders: Vec<(FuncId, u8)>,
    pub stats: LowerStats,
}

/// A module-level symbol as the lowerer resolves references to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GSym {
    /// A function; `ast` is its index in `Module::functions`.
    Func { id: FuncId, ast: usize },
    /// A data object (`tls`: thread-local, reached through `TlsAddr`), or the
    /// place `off` bytes inside it that an alias names.
    Data { id: DataId, tls: bool, off: u32 },
    /// An `llvm.*` intrinsic (only callable).
    Intrinsic { ast: usize },
}

/// Module-wide lowering state.
pub(crate) struct ModCx<'m, 'a> {
    pub m: &'m Module<'a>,
    /// An object built without further optimization, including at link time.
    swift_o0: bool,
    /// Objective-C ARC facts are valid only on fresh Clang IR.
    clang_arc: bool,
    /// Enabled target features by original function index.
    pub features: &'m [Rc<[&'a str]>],
    /// The functions with vectors wider than the registers of the target, with
    /// those in pieces (by `Module::functions` index; empty when no module but
    /// Swift's may have them).
    pub split: &'m [LResult<Option<ast::Function<'a>>>],
    pub optimize_for_size: bool,
    pub target: Target,
    pub layouts: TypeLayouts<'m, 'a>,
    pub out: forge_ir::Module,
    pub globals: FxHashMap<GlobalRef<'a>, GSym>,
    /// ABI of each function (by `Module::functions` index; `None` for intrinsics).
    pub abis: Vec<Option<AbiSig>>,
    /// Private copies of `alwaysinline available_externally` functions, by
    /// the import they stand for: direct calls run the body the module has
    /// (the exported symbol may be missing or behave differently), other uses
    /// take the import's address.
    pub inline_copies: FxHashMap<FuncId, FuncId>,
    /// Size of each defined data object of fixed, known size (for `llvm.objectsize`).
    pub data_sizes: FxHashMap<DataId, u64>,
    /// [`LowerOptions::quad_math`].
    pub quad_math: bool,
    pub debug: debug::DebugCx,
    pub stats: LowerStats,
}

impl<'m, 'a> ModCx<'m, 'a> {
    /// Attributes of a function or call: inline ones and those of its groups.
    pub fn attrs<'s>(&'s self, inline: &'s [Attr<'a>], groups: &'s [u32]) -> impl Iterator<Item = &'s Attr<'a>> + 's {
        inline.iter().chain(groups.iter().flat_map(move |g| self.m.attr_groups.get(g).map(Vec::as_slice).unwrap_or(&[]).iter()))
    }

    /// Declares (once) the C library function or backend pseudo-op `name`
    /// with `sig`.
    pub fn import(&mut self, name: &str, sig: forge_ir::Signature) -> FuncId {
        if let Some(id) = self.out.decls.func_by_name(name) {
            return id;
        }
        let id = self.out.declare_func(name, sig, FLinkage::Import);
        self.out.decls.funcs[id.index()].nounwind = true;
        id
    }
}

/// Parses the target and data layout and lowers every function and global of
/// `m` to a Forge module.
pub fn lower_module(m: &Module<'_>, opts: &LowerOptions) -> Result<Lowered, LowerError> {
    lower_impl(m, opts, None, false)
}

/// Retry a Swift object containing a `noinline optnone` function. The caller
/// must compile the entire result at O0 and keep it out of link-time IR.
pub fn lower_swift_at_o0(m: &Module<'_>, opts: &LowerOptions) -> Result<Lowered, LowerError> {
    if !is_swift(m) {
        return unsupported(ReasonKind::OptNone, "optnone");
    }
    lower_impl(m, opts, None, true)
}

/// One pass over headers and metadata, followed by one parse of each
/// definition as it is lowered. The syntax tree of the previous definition
/// is gone before we read the next one.
pub(crate) fn streamed(src: &str, opts: &LowerOptions) -> Option<Lowered> {
    // Numbering indirect branch targets needs all block labels up front.
    if opts.indirect_branches {
        return None;
    }
    let (m, bodies) = crate::parse::headers(src).ok()?;
    // Vector splitting, tail-call ABI inference and constructor guards
    // inspect bodies before the main lowering loop.
    if m.module_flag("Swift Version").is_some()
        || m.functions.iter().any(|f| f.cconv == ast::CallConv::SwiftTail)
        || m.globals.iter().any(|g| matches!(g.name, GlobalRef::Named("llvm.global_ctors" | "llvm.global_dtors")))
    {
        return None;
    }
    lower_impl(&m, opts, Some(&bodies), false).ok()
}

fn lower_impl<'a>(m: &Module<'a>, opts: &LowerOptions, bodies: Option<&crate::parse::Bodies<'a>>, swift_o0: bool) -> LResult<Lowered> {
    let Some(ir_triple) = m.target_triple else {
        return unsupported(ReasonKind::Target, "module without a target triple");
    };
    let mut target = Target::parse(ir_triple)?;
    if let Some(t) = &opts.triple {
        let want = Target::parse(t)?;
        if !want.same_platform(&target) {
            return unsupported(ReasonKind::Target, format!("module targets `{ir_triple}`, not `{t}`"));
        }
        target = want;
    }
    target.optimized_clang = opts.optimized_clang;
    let dl = match m.target_datalayout {
        Some(s) => DataLayout::parse(s).map_err(|e| LowerError::unsupported(ReasonKind::Target, format!("datalayout: {e}")))?,
        None => return unsupported(ReasonKind::Target, "module without a target datalayout"),
    };
    if dl.endianness != Endianness::Little || dl.pointer_size_bytes(0) != 8 {
        return unsupported(ReasonKind::Target, "datalayout is not little-endian with 64-bit pointers");
    }
    check_module_level(m)?;
    let undefined = asm_symbols(m, &target)?;

    let features = features::for_module(target.arch, m);
    let split = split_functions(m, &target, &features);
    let mut cx = ModCx {
        m,
        swift_o0,
        clang_arc: opts.optimized_clang && target.macho() && !is_swift(m) && m.module_flag("Objective-C Version").is_some(),
        features: &features,
        split: &split,
        optimize_for_size: opts.optimize_for_size,
        target: target.clone(),
        layouts: TypeLayouts::new(&dl, &m.named_types),
        out: forge_ir::Module::new(),
        globals: FxHashMap::default(),
        abis: vec![None; m.functions.len()],
        inline_copies: FxHashMap::default(),
        data_sizes: FxHashMap::default(),
        quad_math: opts.quad_math,
        debug: debug::DebugCx::new(m),
        stats: LowerStats::default(),
    };
    if opts.indirect_branches {
        number_blocks(&mut cx);
    }
    let d = &mut cx.out.decls;
    d.unwind = false;
    d.unreachable_traps = true;
    d.no_trap_after_noreturn = false;
    d.commute_float_nans = true;
    d.x86_64 = target.arch == Arch::X86_64;
    d.aarch64 = target.arch == Arch::AArch64;
    d.undefined = undefined;

    declare_functions(&mut cx)?;
    let pending = declare_globals(&mut cx)?;
    declare_aliases(&mut cx)?;
    define_globals(&mut cx, pending)?;
    lower_special_globals(&mut cx)?;
    if target.macho() {
        macho_metadata(&mut cx)?;
    }

    let mut frame_pointers = match m.module_flag("frame-pointer").and_then(|f| f.int_value()) {
        Some(2) => FramePointerPolicy::Always,
        Some(1) => FramePointerPolicy::NonLeaf,
        _ => FramePointerPolicy::MayOmit,
    };
    let mut unwind_tables = m.module_flag("uwtable").and_then(|f| f.int_value()).is_some_and(|v| v != 0);
    let mut objc_forwarders = Vec::new();
    let mut ssa = forge_ir::builder::SsaState::default();
    for (i, f) in m.functions.iter().enumerate() {
        if f.is_declaration {
            continue;
        }
        // Read even definitions that will become imports. A parse error
        // there must reach the caller just as it does in a complete tree.
        let definition;
        let f = if let Some(bodies) = bodies {
            definition = bodies.read(i, f).ok_or_else(|| LowerError::malformed("invalid function body"))?;
            &definition
        } else {
            f
        };
        let Some(GSym::Func { id, .. }) = cx.globals.get(&f.name).copied() else {
            return malformed("function without a declaration");
        };
        let id = match cx.inline_copies.get(&id) {
            Some(&copy) => copy,
            None if cx.out.decls.funcs[id.index()].linkage == FLinkage::AvailableExternally => {
                // Only there for the optimizer to read: a body the lowering
                // cannot make leaves a declaration, and the module compiles.
                if !lower_available_externally(&mut cx, i, id, &mut ssa, f) {
                    cx.out.decls.funcs[id.index()].linkage = FLinkage::Import;
                    cx.stats.available_externally_dropped += 1;
                }
                continue;
            }
            None if f.linkage == Linkage::AvailableExternally => continue,
            None => id,
        };
        for a in cx.attrs(&f.fn_attrs, &f.attr_groups) {
            match a {
                Attr::KeyValue("frame-pointer", "all") => frame_pointers = frame_pointers.max(FramePointerPolicy::Always),
                Attr::KeyValue("frame-pointer", v) if v.starts_with("non-leaf") => {
                    frame_pointers = frame_pointers.max(FramePointerPolicy::NonLeaf)
                }
                Attr::UwTable(_) => unwind_tables = true,
                _ => {}
            }
        }
        let body = func::lower_function(&mut cx, i, id, &mut ssa, f).map_err(|e| e.in_function(&display_name(&f.name)))?;
        if cx.clang_arc && let Some(scalars) = objc::forwarder(f) {
            objc_forwarders.push((id, scalars));
        }
        // A `noexcept` function has landing pads too: those that terminate.
        cx.out.decls.unwind |= body.has_invoke();
        // Inlined, it would give the return address of its caller, as LLVM's
        // inliner lets it.
        if body.reads_frame(cx.out.decls.frame_address()) {
            cx.out.decls.funcs[id.index()].inline = InlineHint::Never;
        }
        cx.out.define_func(id, body);
        cx.stats.functions += 1;
    }
    cx.debug.finish(&mut cx.out);
    // What a function that is not `nounwind` calls may throw through it, and
    // the unwinder needs its FDE then, whether Clang asked for unwind tables
    // or not (C++ with `-fno-asynchronous-unwind-tables`): LLVM writes them.
    unwind_tables |= cx.out.decls.unwind;
    own_aliases(&mut cx.out);
    if !swift_o0 && is_swift(m) {
        swift_hasher::fold_words(&mut cx);
        keep_shared_swift_bodies(&mut cx.out);
        if target.macho() && target.arch == Arch::AArch64 {
            keep_swift_dispatchers(&mut cx.out);
            swift_defaults::guard_defaults(&mut cx.out);
            swift_recursion::split_initializers(&mut cx.out);
            swift_witness::share_initializers(&mut cx.out);
        }
    }

    cx.stats.declarations = cx.out.decls.funcs.iter().filter(|f| !f.linkage.is_definition()).count();
    let triple = target.forge_triple();
    let (defined_globals, discardable_globals) = defined_globals(m);
    Ok(Lowered { module: cx.out, triple, frame_pointers, unwind_tables, defined_globals, discardable_globals, objc_forwarders, stats: cx.stats })
}

/// A Swift visitor can handle an enum case either through a leading
/// check or through the same arm in a large switch. Inlining the check
/// and leaving the dispatch out of line tests the tag twice on the way
/// to every other arm. Keep this entry together with the table.
fn keep_swift_dispatchers(m: &mut forge_ir::Module) {
    use forge_ir::{ArgPurpose, Block, InstData as I, OptSize};
    for (decl, body) in m.decls.funcs.iter_mut().zip(&m.bodies) {
        let Some(f) = body else { continue };
        if decl.inline != InlineHint::None
            || f.opt_size != OptSize::None
            || f.switches.is_empty()
            || !f.sig.params.iter().any(|a| a.purpose == ArgPurpose::SwiftSelf)
        {
            continue;
        }
        let Some(entry) = f.entry_block() else { continue };
        let term = |b: Block| f.terminator(b).map(|i| f.inst(i));
        let Some(I::Brif { then_dest, else_dest, .. }) = term(entry) else { continue };
        let shared = |arm: Block, dispatch: Block| {
            let Some(I::Switch { table, .. }) = term(dispatch) else { return false };
            let cases = &f.switches[table.index()].cases;
            let [call, end] = f.block_insts(arm) else { return false };
            let I::Call { args, .. } = *f.inst(*call) else { return false };
            cases.len() >= 64
                && cases.iter().any(|(_, target)| target.block == arm)
                && f.list(args) == f.block_params(entry)
                && matches!(f.inst(*end), I::Jump { .. } | I::Return { .. })
        };
        if shared(then_dest.block, else_dest.block) || shared(else_dest.block, then_dest.block) {
            decl.inline = InlineHint::Never;
        }
    }
}

/// A merged Swift accessor may pass a constant setter, or the addresses
/// of a static property's once token, storage and initializer. Keep these
/// arguments at the individual entry points and share the implementation.
fn shared_swift_callee(f: &forge_ir::Function, m: &forge_ir::Module) -> Option<FuncId> {
    use forge_ir::{BinaryOp, Inst, InstData as I, ValueDef};
    let [entry] = f.layout[..] else { return None };
    let [prep @ .., call, ret] = f.block_insts(entry) else { return None };
    let I::Call { callee, args } = *f.inst(*call) else { return None };
    let I::Return { args: result } = *f.inst(*ret) else { return None };
    if !f.inst_results(*call).eq(f.list(result).iter().copied()) {
        return None;
    }
    let inputs = f.block_params(entry);
    let params = f.list(args);
    let sig = &m.decls.func(callee).sig;
    // A Boolean parameter is masked to one bit on entry.
    let input_of = |one: Inst, mask: Inst| match *f.inst(mask) {
        I::Binary { op: BinaryOp::Band, args: [value, bit] }
            if matches!(f.inst(one), I::Iconst { imm: 1, .. }) && f.value_def(bit) == ValueDef::Result(one, 0) =>
        {
            inputs.contains(&value).then_some(value)
        }
        _ => None,
    };
    // The callee masks its own parameter: this one is passed on as it came.
    let prep = match prep {
        [one, mask, rest @ ..] if input_of(*one, *mask).is_some() && !params.contains(&f.first_result(*mask)) => rest,
        _ => prep,
    };
    if prep.is_empty() {
        return (&f.sig == sig && inputs == params).then_some(callee);
    }
    let (forwarded, constants) = params.split_at_checked(inputs.len())?;
    let (callback, storage) = constants.split_last()?;
    if sig.params.len() != params.len()
        || sig.params[..inputs.len()] != f.sig.params
        || sig.returns != f.sig.returns
        || sig.call_conv != f.sig.call_conv
        || sig.variadic_from.is_some()
        || f.sig.variadic_from.is_some()
    {
        return None;
    }
    let ValueDef::Result(addr, 0) = f.value_def(*callback) else { return None };
    if !matches!(f.inst(addr), I::SymbolAddr { sym: Symbol::Func(_), offset: 0 }) {
        return None;
    }
    let body = m.body(callee)?;
    if body.layout.len() < 2 && !(m.decls.func(callee).linkage == FLinkage::Local && prepares_swift_callback(body)) {
        return None;
    }
    let prep = prep.strip_suffix(&[addr])?;
    if inputs == forwarded {
        let addresses = prep.len() == storage.len()
            && prep
                .iter()
                .zip(storage)
                .all(|(&inst, &value)| matches!(f.inst(inst), I::SymbolAddr { sym: Symbol::Data(_), .. }) && f.value_def(value) == ValueDef::Result(inst, 0));
        return addresses.then_some(callee);
    }
    let [one, mask] = *prep else { return None };
    let value = input_of(one, mask)?;
    if !storage.is_empty() {
        return None;
    }
    inputs.iter().zip(forwarded).all(|(&x, &y)| x == y || x == value && f.value_def(y) == ValueDef::Result(mask, 0)).then_some(callee)
}

/// A writable key path may retain a value before calling its setter.
/// A getter may unpack the input and write the result into the caller's
/// buffer. Leave a bare callback eligible for conversion to a direct call.
fn prepares_swift_callback(f: &forge_ir::Function) -> bool {
    use forge_ir::{ArgPurpose, InstData as I};
    let [block] = f.layout[..] else { return false };
    let [body @ .., ret] = f.block_insts(block) else { return false };
    if !matches!(f.inst(*ret), I::Return { .. }) {
        return false;
    }
    let callback = f.block_params(block).last();
    let Some(at) = body.iter().position(|&i| matches!(f.inst(i), I::CallIndirect { callee, .. } if Some(callee) == callback)) else { return false };
    let before = &body[..at];
    let after = &body[at + 1..];
    if after.is_empty() {
        return before.iter().any(|&i| matches!(f.inst(i), I::Call { .. }));
    }
    f.sig.params.first().is_some_and(|p| p.purpose == ArgPurpose::StructReturn)
        && before.iter().any(|&i| matches!(f.inst(i), I::Load { .. }))
        && after.iter().any(|&i| matches!(f.inst(i), I::Store { .. }))
}

/// A key path or a modify accessor may load an aggregate, pass it to
/// the public getter, and store the result. It has no logic of its own.
fn swift_accessor_call(f: &forge_ir::Function) -> Option<FuncId> {
    use forge_ir::{BinaryOp, InstData as I, UnaryOp};
    let [block] = f.layout[..] else { return None };
    let mut target = None;
    for &inst in f.block_insts(block) {
        match *f.inst(inst) {
            I::Call { callee, .. } if target.is_none() => target = Some(callee),
            I::Load { .. } | I::Store { .. } | I::SymbolAddr { .. } | I::Iconst { .. } | I::Return { .. } => {}
            I::Binary { op: BinaryOp::Band, .. } | I::Unary { op: UnaryOp::Trunc | UnaryOp::Uext, .. } => {}
            _ => return None,
        }
    }
    target
}

/// Swift factors identical implementations into one function and a set
/// of methods with distinct addresses. Keep the helper shared if every
/// direct use just forwards arguments, possibly adding a callback.
/// When accessors use a public entry that itself forwards to a larger
/// helper, avoid copying that helper into each accessor through the entry.
/// A protocol witness can also store a direct result into the caller's
/// buffer. Leave the public implementation in place behind such adapters.
fn keep_shared_swift_bodies(m: &mut forge_ir::Module) {
    use forge_ir::{ArgPurpose, InstData};
    #[derive(Clone, Default)]
    struct Uses {
        forwarders: usize,
        accessor: bool,
        ordinary_accessor: bool,
        other: bool,
        delegates: bool,
    }

    let mut uses = vec![Uses::default(); m.decls.funcs.len()];
    for (index, body) in m.bodies.iter().enumerate() {
        let Some(f) = body else { continue };
        if let Some(callee) = shared_swift_callee(f, m) {
            uses[index].delegates = m.decls.func(callee).linkage == FLinkage::Local && m.body(callee).is_some_and(|body| body.layout.len() > 1);
            uses[callee.index()].forwarders += 1;
        } else if let Some(callee) = swift_accessor_call(f) {
            let result_adapter = m.decls.funcs[index].linkage.is_odr()
                && f.sig.returns.is_empty()
                && f.sig.params.iter().any(|p| p.purpose == ArgPurpose::StructReturn)
                && m.body(callee).is_some_and(|body| body.layout.len() > 1);
            let u = &mut uses[callee.index()];
            u.accessor = true;
            u.ordinary_accessor |= !result_adapter;
        } else {
            for inst in &f.insts {
                if let InstData::Call { callee, .. } = inst {
                    uses[callee.index()].other = true;
                }
            }
        }
    }
    for (d, u) in m.decls.funcs.iter_mut().zip(uses) {
        let helper = u.forwarders >= 2 && !u.accessor;
        let public = matches!(d.linkage, FLinkage::Export | FLinkage::Hidden);
        let entry = public && u.delegates && (u.forwarders > 0 || u.accessor);
        let witness = public && u.forwarders == 0 && u.accessor && !u.ordinary_accessor;
        if (helper || entry || witness) && !u.other && d.linkage.is_definition() && d.inline == InlineHint::None {
            d.inline = InlineHint::Never;
        }
    }
}

/// Split vectors that need smaller registers without changing the ABI.
fn split_functions<'a>(m: &Module<'a>, target: &Target, features: &[Rc<[&str]>]) -> Vec<LResult<Option<ast::Function<'a>>>> {
    if m.module_flag("Swift Version").is_none() {
        let mut split = Vec::new();
        if target.arch == Arch::AArch64 {
            // Zig 0.17 CPU feature sets occupy three NEON registers. A
            // 512-bit load would overread the last 16 bytes.
            for (i, f) in m.functions.iter().enumerate() {
                if f.blocks.iter().flat_map(|b| &b.insts).any(|inst| matches!(&inst.kind,
                    ast::InstKind::Load { ty: ast::Type::Vector { count: 6, scalable: false, elem }, volatile: false, atomic: None, .. }
                    if **elem == ast::Type::Int(64)))
                {
                    split.resize_with(i, || Ok(None));
                    split.push(split::split_wide(f, 128));
                }
            }
        }
        return split;
    }
    let widest = |features: &[&str]| match target.arch {
        Arch::X86_64 if features.contains(&"avx512f") => 512,
        Arch::X86_64 if features.contains(&"avx") => 256,
        _ => 128,
    };
    m.functions
        .iter()
        .zip(features)
        .map(|(f, set)| {
            let scopes = func::swift_stack::normalize(f);
            let masks = swift_masks::fold(scopes.as_ref().unwrap_or(f)).or(scopes);
            let split = split::split_wide(masks.as_ref().unwrap_or(f), widest(set))?.or(masks);
            let mut attrs = f.fn_attrs.iter().chain(f.attr_groups.iter().flat_map(|g| m.attr_groups.get(g).into_iter().flatten()));
            if attrs.any(|a| matches!(a, Attr::OptNone | Attr::OptSize | Attr::MinSize)) {
                return Ok(split);
            }
            let split = swift_search::simplify(m, split.as_ref().unwrap_or(f)).or(split);
            if target.arch == Arch::AArch64
                && let Some(lanes) = swift_lanes::scalarize(split.as_ref().unwrap_or(f))
            {
                return Ok(Some(lanes));
            }
            Ok(split)
        })
        .collect()
}

/// Numbers the blocks of the functions with an `indirectbr`. No block is 0,
/// as no address is null.
fn number_blocks(cx: &mut ModCx<'_, '_>) {
    // Before LLVM optimization, a jump table can survive a switch that
    // uses only direct branches. Its entries still name valid blocks.
    let mut addressed = rustc_hash::FxHashSet::default();
    for g in &cx.m.globals {
        if let Some(ast::Constant::Array(entries)) = &g.initializer {
            for (_, entry) in entries {
                if let ast::Constant::BlockAddress { func, .. } = entry {
                    addressed.insert(*func);
                }
            }
        }
    }
    for f in &cx.m.functions {
        let indirect = |b: &ast::BasicBlock<'_>| matches!(b.insts.last(), Some(i) if matches!(i.kind, ast::InstKind::IndirectBr { .. }));
        if addressed.contains(&f.name) || f.blocks.iter().any(indirect) {
            for (i, b) in f.blocks.iter().enumerate().skip(1) {
                if let Some(l) = b.label {
                    cx.layouts.block_numbers.insert((f.name, l), i as u64);
                }
            }
        }
    }
}

/// Lowers the body of the `available_externally` function `ast` (declared as
/// `id`), or undoes what it did and returns false. What a body takes from the
/// module is only read, but for its debug entry and the counts.
fn lower_available_externally<'a>(
    cx: &mut ModCx<'_, 'a>,
    ast: usize,
    id: FuncId,
    ssa: &mut forge_ir::builder::SsaState,
    f: &ast::Function<'a>,
) -> bool {
    let (stats, debug) = (cx.stats.clone(), cx.debug.mark());
    match func::lower_function(cx, ast, id, ssa, f) {
        // (One that is never inlined is only its declaration.)
        Ok(body) if !body.reads_frame(cx.out.decls.frame_address()) => {
            cx.out.decls.unwind |= body.has_invoke();
            cx.out.define_func(id, body);
            cx.stats.available_externally += 1;
            true
        }
        _ => {
            cx.stats = stats;
            cx.debug.reset(debug);
            false
        }
    }
}

/// Whether `f`, an `available_externally` definition, is worth a body of its
/// own in the module: one the inliner could take. `FORGE_NO_AVAILABLE_EXTERNALLY=1`
/// declares them all, as Forge did before.
fn keeps_available_externally(f: &ast::Function<'_>, inline: InlineHint) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var_os("FORGE_NO_AVAILABLE_EXTERNALLY").is_some_and(|v| !v.is_empty() && v != "0"));
    !off && !f.varargs && inline != InlineHint::Never
}

/// The symbols an object of `m` defines for other objects, and the ones it may
/// define, both sorted. From `m` and not from what it became: a definition the
/// lowering loses is missing from the object, and here it is not.
fn defined_globals(m: &Module<'_>) -> (Vec<String>, Vec<String>) {
    let shown = |linkage| {
        !matches!(
            linkage,
            Linkage::Private | Linkage::Internal | Linkage::AvailableExternally | Linkage::Appending | Linkage::ExternWeak
        )
    };
    let functions = m.functions.iter().filter(|f| !f.is_declaration && shown(f.linkage)).map(|f| (&f.name, f.linkage));
    // LLVM reads `llvm.metadata`, and leaves it out of the object.
    let data = m.globals.iter().filter(|g| g.initializer.is_some() && shown(g.linkage) && g.section != Some("llvm.metadata"));
    let aliases = m.aliases.iter().filter(|a| shown(a.linkage)).map(|a| (&a.name, a.linkage));
    let (mut required, mut discardable) = (Vec::new(), Vec::new());
    for (name, linkage) in functions.chain(data.map(|g| (&g.name, g.linkage))).chain(aliases) {
        let names = if linkage == Linkage::LinkOnceOdr { &mut discardable } else { &mut required };
        names.push(display_name(name));
    }
    for names in [&mut required, &mut discardable] {
        names.sort();
        names.dedup();
    }
    (required, discardable)
}

/// The name of a global, as its symbol has it.
fn display_name(g: &GlobalRef<'_>) -> String {
    match g {
        GlobalRef::Named(s) => decode_name(s),
        GlobalRef::Numbered(n) => n.to_string(),
    }
}

/// The symbols the module's assembly declares. Only `.globl <symbol>` for one
/// that the module does not define is accepted: the object then has an
/// undefined symbol, which makes the linker load what defines it (libstdc++'s
/// `<iostream>` asks for `std::ios_base::Init` this way).
fn asm_symbols(m: &Module<'_>, target: &Target) -> LResult<Vec<String>> {
    let mut names = Vec::new();
    for line in m.module_asm.iter().map(|s| decode_name(s)).collect::<Vec<_>>().iter().flat_map(|s| s.split(['\n', ';'])) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let name = line.strip_prefix(".globl").or_else(|| line.strip_prefix(".global")).filter(|rest| rest.starts_with([' ', '\t'])).map(str::trim);
        let Some(name) = name.filter(|n| n.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))) else {
            return unsupported(ReasonKind::InlineAsm, "module-level inline assembly");
        };
        // Assembly has the names of symbols, with their underscore on Mach-O.
        names.push(match name.strip_prefix('_') {
            _ if !target.macho() => name.to_string(),
            Some(name) => name.to_string(),
            None => format!("\u{1}{name}"),
        });
    }
    names.sort();
    names.dedup();
    let defined = m.functions.iter().filter(|f| !f.is_declaration).map(|f| &f.name);
    let defined = defined.chain(m.globals.iter().filter(|g| g.initializer.is_some()).map(|g| &g.name)).chain(m.aliases.iter().map(|a| &a.name));
    if !names.is_empty() && defined.into_iter().any(|d| names.binary_search(&display_name(d)).is_ok()) {
        return unsupported(ReasonKind::InlineAsm, "module-level inline assembly about a symbol of the module");
    }
    Ok(names)
}

/// Module-level constructs that make the whole module fall back.
fn check_module_level(m: &Module<'_>) -> LResult<()> {
    if !m.ifuncs.is_empty() {
        return unsupported(ReasonKind::Ifunc, "ifunc");
    }
    if let Some(c) = m.comdats.iter().find(|c| c.kind != "any") {
        return unsupported(ReasonKind::Comdat, format!("COMDAT ${} of kind `{}`", c.name, c.kind));
    }
    for f in &m.module_flags {
        let on = f.int_value().is_some_and(|v| v != 0);
        match f.key {
            "cf-protection-branch" | "cf-protection-return" if on => {
                return unsupported(ReasonKind::ControlFlowProtection, format!("module flag `{}`", f.key));
            }
            // Clang 23 emits the Linux platform ID even for the plain
            // AArch64 ABI. Only that ID with an explicit zero version is
            // inert. Check each signing option independently below.
            "aarch64-elf-pauthabi-platform"
                if f.int_value() == Some(0x1000_0002)
                    && m.target_triple.is_some_and(|t| t.starts_with("aarch64-") && t.contains("-linux"))
                    && m.module_flag("aarch64-elf-pauthabi-version").and_then(|v| v.int_value()) == Some(0) => {}
            "branch-target-enforcement" | "sign-return-address" | "sign-return-address-all" | "guarded-control-stack"
            | "ptrauth-elf-got" | "ptrauth-sign-personality" | "ptrauth-init-fini" | "ptrauth-init-fini-address-discrimination"
            | "aarch64-elf-pauthabi-platform" | "aarch64-elf-pauthabi-version"
                if on =>
            {
                return unsupported(ReasonKind::ControlFlowProtection, format!("module flag `{}`", f.key));
            }
            "kcfi" | "cfi-normalize-integers" if on => return unsupported(ReasonKind::Kcfi, format!("module flag `{}`", f.key)),
            // Exported functions may then be replaced at load time, so their
            // bodies say nothing about what a call does.
            "SemanticInterposition" if on => {
                return unsupported(ReasonKind::Linkage, format!("module flag `{}`", f.key));
            }
            "Code Model" if f.int_value() != Some(1) => {
                return unsupported(ReasonKind::Other, "code model other than small");
            }
            "stack-protector-guard" | "stack-protector-guard-reg" | "stack-protector-guard-offset"
            | "stack-protector-guard-symbol" => {
                return unsupported(ReasonKind::Other, format!("module flag `{}`", f.key));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Forge linkage of an LLVM linkage and visibility (`None`: an import).
fn map_linkage(linkage: Linkage, vis: Visibility, defined: bool, what: &str) -> LResult<FLinkage> {
    if vis == Visibility::Protected {
        return unsupported(ReasonKind::Linkage, format!("protected visibility of {what}"));
    }
    let hidden = vis == Visibility::Hidden;
    Ok(match linkage {
        Linkage::Private | Linkage::Internal => FLinkage::Local,
        Linkage::External if !defined => FLinkage::Import,
        Linkage::External if hidden => FLinkage::Hidden,
        Linkage::External => FLinkage::Export,
        Linkage::AvailableExternally => FLinkage::Import,
        Linkage::Weak | Linkage::WeakOdr | Linkage::LinkOnce | Linkage::LinkOnceOdr => {
            if !defined {
                return malformed(format!("{what} has a weak linkage but no definition"));
            }
            match (linkage, hidden) {
                (Linkage::LinkOnceOdr, false) => FLinkage::OnceOdr,
                (Linkage::LinkOnceOdr, true) => FLinkage::OnceOdrHidden,
                (Linkage::WeakOdr, false) => FLinkage::WeakOdr,
                (Linkage::WeakOdr, true) => FLinkage::WeakOdrHidden,
                (_, false) => FLinkage::Weak,
                (_, true) => FLinkage::WeakHidden,
            }
        }
        Linkage::ExternWeak => {
            // Without its visibility, the reference could bind to a shared library.
            if hidden {
                return unsupported(ReasonKind::ExternWeak, format!("hidden extern_weak {what}"));
            }
            FLinkage::WeakImport
        }
        Linkage::Common => return unsupported(ReasonKind::CommonLinkage, what.to_string()),
        Linkage::Appending => return unsupported(ReasonKind::Linkage, format!("appending linkage of {what}")),
    })
}

/// The key of the COMDAT group of the symbol `name`, unless its linkage says it
/// already ([`forge_ir::FuncDecl::comdat`]).
///
/// A private definition stays out of the group it has. That is where Clang puts
/// the initializer of an inline variable, with its entry in `.init_array`:
/// outside, every object has its own, and the first one to run finds the guard
/// variable unset ([`lower_special_globals`] makes sure that there is one).
fn group_key(comdat: Option<&str>, linkage: FLinkage, name: &str, what: &str) -> LResult<Option<Box<str>>> {
    let Some(key) = comdat else { return Ok(None) };
    if linkage == FLinkage::Local {
        return Ok(None);
    }
    if !linkage.is_weak() {
        return unsupported(ReasonKind::Comdat, format!("COMDAT on non-weak {what}"));
    }
    // (`comdat` alone: the group has the name of the symbol.)
    let key = if key.is_empty() { name.to_string() } else { decode_name(key) };
    Ok((!linkage.is_odr() || key != name).then(|| key.into()))
}

/// The sections where Clang puts code that runs before `main`. They only say
/// where the linker should place it.
fn is_startup_section(section: &str) -> bool {
    matches!(section, ".text.startup" | "__TEXT,__StaticInit,regular,pure_instructions")
}

/// Whether a function starts by testing a guard variable: it then does nothing
/// the second time it runs.
fn tests_guard(f: &ast::Function<'_>) -> bool {
    let Some(entry) = f.blocks.first() else { return false };
    let reads_guard = entry.insts.iter().any(|i| {
        matches!(&i.kind, ast::InstKind::Load { ptr: ast::Operand::Const(Constant::Global(GlobalRef::Named(n))), .. } if n.starts_with("_ZGV"))
    });
    reads_guard && entry.insts.iter().any(|i| matches!(i.kind, ast::InstKind::CondBr { .. }))
}

/// The Forge symbol name of a global (G16: C locals that look like Rust
/// mangled names are renamed so module merging never treats them as Rust).
fn symbol_name(g: &GlobalRef<'_>, local: bool, prefix: &str) -> String {
    let name = match g {
        GlobalRef::Named(s) => decode_name(s),
        GlobalRef::Numbered(n) => return format!("__forge_c.{prefix}{n}"),
    };
    if local && (name.starts_with("_R") || name.starts_with("_ZN")) {
        return format!("__forge_c.{name}");
    }
    name
}

/// ld keeps each atom but drops its name from the linked image for a
/// Darwin linker-private symbol. Swift emits these by the thousands for
/// key paths and reflection records. Respect explicit assembler names.
fn definition_name(cx: &ModCx<'_, '_>, g: &GlobalRef<'_>, source: Linkage, linkage: FLinkage, prefix: &str) -> String {
    let name = symbol_name(g, linkage == FLinkage::Local, prefix);
    if source == Linkage::Private && linkage == FLinkage::Local && cx.target.macho() && is_swift(cx.m) && !name.starts_with('\x01') {
        format!("\x01l_{name}")
    } else {
        name
    }
}

/// The arguments of the first direct call of each `swifttailcc` function
/// declared here. LLVM passes them by what the call says of them, and Swift
/// declares the functions of its runtime without it: the asynchronous context
/// of `swift_task_switch` is a plain pointer in the declaration.
fn tail_call_sites<'m, 'a>(m: &'m Module<'a>) -> FxHashMap<GlobalRef<'a>, &'m [ast::CallArg<'a>]> {
    let mut sites = FxHashMap::default();
    if !m.functions.iter().any(|f| f.is_declaration && f.cconv == ast::CallConv::SwiftTail) {
        return sites;
    }
    for inst in m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.insts) {
        if let ast::InstKind::Call { cconv: ast::CallConv::SwiftTail, callee: ast::Callee::Global(g), args, .. } = &inst.kind {
            sites.entry(*g).or_insert(&args[..]);
        }
    }
    sites
}

/// Hosted C library comparisons do not invoke callbacks or throw. C++
/// headers need not spell noexcept, so Clang can emit an invoke around a
/// builtin call. Only recognize the imported, unmangled 64-bit C ABI here.
/// The lowering rejects functions and call sites with disabled builtins.
fn builtin_comparison(f: &ast::Function<'_>) -> bool {
    use ast::Type::{Int, Ptr};
    f.is_declaration
        && f.linkage == Linkage::External
        && matches!(f.name, GlobalRef::Named("memcmp" | "bcmp"))
        && f.cconv == ast::CallConv::C
        && !f.varargs
        && f.ret_ty == Int(32)
        && f.params
            .iter()
            .map(|p| &p.ty)
            .eq([&Ptr(0), &Ptr(0), &Int(64)])
}

fn declare_functions(cx: &mut ModCx<'_, '_>) -> LResult<()> {
    let m = cx.m;
    let tail_calls = tail_call_sites(m);
    for (i, f) in m.functions.iter().enumerate() {
        if let GlobalRef::Named(n) = f.name
            && n.starts_with("llvm.")
        {
            if !f.is_declaration {
                return malformed(format!("definition of intrinsic @{n}"));
            }
            cx.globals.insert(f.name, GSym::Intrinsic { ast: i });
            continue;
        }
        let what = format!("@{}", display_name(&f.name));
        let defined = !f.is_declaration && f.linkage != Linkage::AvailableExternally;
        if defined && f.section.is_some_and(|s| !is_startup_section(s)) {
            return unsupported(ReasonKind::FunctionSection, format!("{what} in section {:?}", f.section.unwrap_or("")));
        }
        let linkage = map_linkage(f.linkage, f.visibility, defined, &what)?;
        if f.cconv == ast::CallConv::CxxFastTls && defined && linkage != FLinkage::Local {
            return unsupported(ReasonKind::CallingConvention, format!("{what} promises its callers to preserve their registers"));
        }
        let mut params: Vec<ParamIn<'_, '_>> = f.params.iter().map(|p| ParamIn { ty: &p.ty, attrs: &p.attrs }).collect();
        if f.is_declaration
            && let Some(args) = tail_calls.get(&f.name)
            && args.len() == params.len()
            && args.iter().zip(&params).all(|(a, p)| a.ty == *p.ty)
        {
            params = args.iter().map(|a| ParamIn { ty: &a.ty, attrs: &a.attrs }).collect();
        }
        let local = defined && linkage == FLinkage::Local;
        let abi = abi::lower_sig_of(&mut cx.layouts, &cx.target, &f.ret_ty, &f.ret_attrs, &params, params.len(), f.varargs, f.cconv, local)
            .map_err(|e| e.in_function(&display_name(&f.name)))?;
        let name = definition_name(cx, &f.name, f.linkage, linkage, "fn.");
        if name.starts_with(X86_INTRINSIC_PREFIX) || name.starts_with(A64_INTRINSIC_PREFIX) {
            return unsupported(ReasonKind::Other, format!("{what} has the name of a Forge pseudo-op"));
        }
        if cx.out.decls.func_by_name(&name).is_some() || cx.out.decls.data_by_name(&name).is_some() {
            return malformed(format!("symbol {name} defined twice"));
        }
        let id = cx.out.declare_func(&name, abi.sig.clone(), linkage);
        let comdat = group_key(f.comdat, linkage, &name, &what)?;
        let decl = &mut cx.out.decls.funcs[id.index()];
        decl.comdat = comdat;
        decl.target_features = features::beyond_baseline(&cx.target, &cx.features[i]);
        decl.align = f.align.map_or(0, |a| u32::try_from(a).unwrap_or(0));
        let mut inline = InlineHint::None;
        let attrs: Vec<&Attr<'_>> = f.fn_attrs.iter().chain(f.attr_groups.iter().flat_map(|g| m.attr_groups.get(g).into_iter().flatten())).collect();
        for a in attrs {
            match a {
                Attr::NoInline => inline = InlineHint::Never,
                Attr::AlwaysInline => inline = InlineHint::Always,
                Attr::InlineHint if inline == InlineHint::None => inline = InlineHint::Hint,
                Attr::Cold => decl.cold = true,
                Attr::NoReturn => decl.noreturn = true,
                Attr::NoUnwind => decl.nounwind = true,
                _ => {}
            }
        }
        decl.inline = inline;
        decl.nounwind |= builtin_comparison(f);
        // Clang says it of every function it compiles without `-fexceptions`.
        // Through the others goes what their callees throw: a C++ exception,
        // or the panic of a Rust callback.
        if !f.is_declaration && !decl.nounwind {
            cx.out.decls.unwind = true;
        }
        // Two C functions never share an address, even with the same code.
        // `local_unnamed_addr` only speaks for this module, which is all that
        // matters for a symbol no other module sees.
        decl.addr_significant = match f.unnamed_addr {
            UnnamedAddr::None => true,
            UnnamedAddr::LocalUnnamedAddr => linkage != FLinkage::Local,
            UnnamedAddr::UnnamedAddr => false,
        };
        if f.linkage == Linkage::AvailableExternally && !f.is_declaration && inline != InlineHint::Always && keeps_available_externally(f, inline) {
            // (An import again if its body cannot be lowered.)
            decl.linkage = FLinkage::AvailableExternally;
            decl.comdat = None;
        }
        if f.linkage == Linkage::AvailableExternally && inline == InlineHint::Always && !f.varargs {
            let copy = cx.out.declare_func(&format!("__forge_c.inline.{name}"), abi.sig.clone(), FLinkage::Local);
            let mut decl = cx.out.decls.funcs[id.index()].clone();
            decl.name.clone_from(&cx.out.decls.funcs[copy.index()].name);
            decl.linkage = FLinkage::Local;
            // Only ever called: its address is the import's.
            decl.addr_significant = false;
            cx.out.decls.funcs[copy.index()] = decl;
            cx.inline_copies.insert(id, copy);
        }
        cx.abis[i] = Some(abi);
        cx.globals.insert(f.name, GSym::Func { id, ast: i });
    }
    Ok(())
}

/// The linkage of what each Objective-C file that names a protocol, or catches
/// objects of a class, has a copy of. Clang says no more than `weak`, but they
/// all come from one declaration, and the runtime takes any of them.
fn objc_copy_linkage(name: &str, linkage: FLinkage) -> FLinkage {
    const COPIES: [&str; 4] = ["_OBJC_PROTOCOL_$_", "_OBJC_LABEL_PROTOCOL_$_", "_OBJC_PROTOCOL_REFERENCE_$_", "OBJC_EHTYPE_$_"];
    match linkage {
        FLinkage::Weak if COPIES.iter().any(|p| name.starts_with(p)) => FLinkage::WeakOdr,
        FLinkage::WeakHidden if COPIES.iter().any(|p| name.starts_with(p)) => FLinkage::WeakOdrHidden,
        _ => linkage,
    }
}

/// Globals whose contents are written once every symbol is declared.
struct PendingData {
    ast: usize,
    id: DataId,
}

fn is_special_global(name: &str) -> bool {
    matches!(name, "llvm.global_ctors" | "llvm.global_dtors" | "llvm.used" | "llvm.compiler.used")
}

fn declare_globals(cx: &mut ModCx<'_, '_>) -> LResult<Vec<PendingData>> {
    let m = cx.m;
    let mut pending = Vec::new();
    for (i, g) in m.globals.iter().enumerate() {
        if let GlobalRef::Named(n) = g.name
            && n.starts_with("llvm.")
        {
            if is_special_global(n) || g.section == Some("llvm.metadata") {
                continue;
            }
            return unsupported(ReasonKind::Other, format!("global @{n}"));
        }
        if g.section == Some("llvm.metadata") {
            continue;
        }
        let what = format!("@{}", display_name(&g.name));
        if g.addrspace != 0 {
            return unsupported(ReasonKind::Type, format!("{what} in address space {}", g.addrspace));
        }
        let defined = g.initializer.is_some() && g.linkage != Linkage::AvailableExternally;
        let common = g.linkage == Linkage::Common;
        let mut linkage = if common {
            if !defined || g.visibility != Visibility::Default || g.is_constant
                || g.thread_local.is_some() || g.section.is_some() || g.comdat.is_some()
            {
                return unsupported(ReasonKind::CommonLinkage, what);
            }
            FLinkage::Export
        } else if cx.target.elf() && !defined && g.linkage == Linkage::ExternWeak && g.visibility == Visibility::Hidden {
            // Keep the nullable GOT reference. Data declarations carry ELF
            // visibility separately, so a shared library cannot satisfy it.
            FLinkage::WeakImport
        } else {
            map_linkage(g.linkage, g.visibility, defined, &what)?
        };
        if cx.target.macho()
            && let GlobalRef::Named(name) = g.name
        {
            linkage = objc_copy_linkage(name, linkage);
        }
        let tls = g.thread_local.is_some();
        if tls && g.section.is_some() {
            return unsupported(ReasonKind::TlsSection, format!("thread-local {what} in a custom section"));
        }
        let kind = if common {
            DataKind::Common
        } else if tls {
            DataKind::ThreadLocal
        } else if g.is_constant {
            DataKind::ReadOnly
        } else {
            DataKind::Writable
        };
        let mergeable = defined && linkage == FLinkage::Local && g.is_constant && !tls && g.unnamed_addr != UnnamedAddr::None && g.section.is_none();
        let name = if mergeable { format!("__forge_alloc.c{i}") } else { definition_name(cx, &g.name, g.linkage, linkage, "g.") };
        if cx.out.decls.func_by_name(&name).is_some() || cx.out.decls.data_by_name(&name).is_some() {
            return malformed(format!("symbol {name} defined twice"));
        }
        let id = cx.out.declare_data(&name, linkage, kind);
        let d = &mut cx.out.decls.datas[id.index()];
        d.comdat = group_key(g.comdat, linkage, &name, &what)?;
        d.elf_hidden = cx.target.elf() && matches!(linkage, FLinkage::Import | FLinkage::WeakImport) && g.visibility == Visibility::Hidden;
        cx.globals.insert(g.name, GSym::Data { id, tls, off: 0 });
        if defined {
            pending.push(PendingData { ast: i, id });
        }
    }
    Ok(pending)
}

fn declare_aliases(cx: &mut ModCx<'_, '_>) -> LResult<()> {
    let m = cx.m;
    // An alias may come before the one it is an alias of.
    let mut left: Vec<&ast::GlobalAlias<'_>> = m.aliases.iter().collect();
    while !left.is_empty() {
        let waiting = left.len();
        let mut after = Vec::new();
        for a in left {
            if !declare_alias(cx, a)? {
                after.push(a);
            }
        }
        if after.len() == waiting {
            return unsupported(ReasonKind::FunctionAlias, format!("alias @{} of nothing the module has", display_name(&after[0].name)));
        }
        left = after;
    }
    Ok(())
}

/// Declares an alias, or returns `false` when it is one of another alias that
/// is not declared yet.
fn declare_alias<'a>(cx: &mut ModCx<'_, 'a>, a: &ast::GlobalAlias<'a>) -> LResult<bool> {
    let what = format!("@{}", display_name(&a.name));
    let target = match consts::fold(&mut cx.layouts, &a.aliasee_ty, &a.aliasee) {
        Ok(SV::Addr { g, off }) => (g, off),
        Ok(SV::Bits(_) | SV::Diff { .. }) => return unsupported(ReasonKind::FunctionAlias, format!("alias {what} of a constant")),
        Err(e) => return Err(e),
    };
    let (g, off) = target;
    let (id, inside) = match cx.globals.get(&g) {
        Some(&GSym::Data { id, tls: false, off: base }) => (id, off.wrapping_add(i64::from(base))),
        Some(GSym::Data { tls: true, .. }) => return unsupported(ReasonKind::TlsSection, format!("alias {what} of a thread-local")),
        Some(&GSym::Func { id, ast }) if off == 0 => {
            declare_func_alias(cx, a, &what, id, ast)?;
            return Ok(true);
        }
        Some(GSym::Func { .. } | GSym::Intrinsic { .. }) => {
            return unsupported(ReasonKind::FunctionAlias, format!("alias {what} inside a function"));
        }
        None => return Ok(false),
    };
    if !cx.out.decls.datas[id.index()].linkage.is_definition() {
        return unsupported(ReasonKind::FunctionAlias, format!("alias {what} of a declaration"));
    }
    let linkage = map_linkage(a.linkage, a.visibility, true, &what)?;
    // References to an alias use the symbol of its object. That is only the
    // same address while neither name can be replaced by another definition.
    if linkage.is_interposable() {
        return unsupported(ReasonKind::Linkage, format!("weak alias {what}"));
    }
    if cx.out.decls.datas[id.index()].linkage.is_interposable() {
        return unsupported(ReasonKind::Linkage, format!("alias {what} of a weak definition"));
    }
    // (The data itself is laid out later: `define_globals` checks the end.)
    let Ok(inside) = u32::try_from(inside) else {
        return unsupported(ReasonKind::FunctionAlias, format!("alias {what} outside its object"));
    };
    if linkage == FLinkage::Local {
        // Only a name in this module.
        cx.globals.insert(a.name, GSym::Data { id, tls: false, off: inside });
        return Ok(true);
    }
    let name = symbol_name(&a.name, false, "a.");
    let decls = &mut cx.out.decls;
    if decls.func_by_name(&name).is_some() || decls.data_by_name(&name).is_some() {
        return malformed(format!("symbol {name} defined twice"));
    }
    // Whether no one else knows the object, which can have the name of the
    // alias then.
    let local = inside == 0 && decls.datas[id.index()].linkage == FLinkage::Local;
    let (id, off) = if local && !linkage.is_odr() {
        decls.redeclare_data(id, &name, linkage);
        (id, 0)
    } else if local {
        // The linker may take another object's copy for the alias, never for
        // the object itself: see `own_aliases`.
        decls.add_data_alias(&name, id, linkage);
        let kind = decls.datas[id.index()].kind;
        (cx.out.declare_data(&name, FLinkage::Import, kind), 0)
    } else {
        decls.add_data_alias_at(&name, id, inside, linkage);
        (id, inside)
    };
    cx.globals.insert(a.name, GSym::Data { id, tls: false, off });
    Ok(true)
}

/// Makes one symbol of an object of this module and the alias that is its only
/// name: the definition goes from the object to the declaration of the alias.
/// zig defines what `@export` makes weak this way, such as the stand-in for
/// `_mh_execute_header` in every library for macOS.
fn own_aliases(m: &mut forge_ir::Module) {
    let local = |m: &forge_ir::Module, a: &forge_ir::DataAlias| a.offset == 0 && m.decls.datas[a.target.index()].linkage == FLinkage::Local;
    if !m.decls.data_aliases.iter().any(|a| a.linkage.is_odr() && local(m, a)) {
        return;
    }
    let mut named = vec![0u32; m.decls.datas.len()];
    let mut note = |s: Symbol| {
        if let Symbol::Data(d) = s {
            named[d.index()] += 1;
        }
    };
    m.bodies.iter().flatten().for_each(|body| body.for_each_symbol(&mut note));
    m.decls.datas.iter().flat_map(|d| &d.relocs).for_each(|r| note(r.target));
    m.decls.data_aliases.iter().for_each(|a| note(Symbol::Data(a.target)));
    for a in std::mem::take(&mut m.decls.data_aliases) {
        let declared = m.decls.data_by_name(&a.name).filter(|d| m.decls.datas[d.index()].linkage == FLinkage::Import);
        match declared.filter(|_| a.linkage.is_odr() && local(m, &a) && named[a.target.index()] == 1) {
            Some(id) => {
                let object = &mut m.decls.datas[a.target.index()];
                let empty = forge_ir::DataDecl { bytes: Vec::new(), relocs: Vec::new(), used: false, compiler_used: false, section: None, ..object.clone() };
                let object = std::mem::replace(object, empty);
                m.decls.datas[id.index()] = forge_ir::DataDecl { name: a.name, linkage: a.linkage, ..object };
            }
            None => m.decls.data_aliases.push(a),
        }
    }
}

/// Declares the alias `a` of the function `target`.
fn declare_func_alias<'a>(cx: &mut ModCx<'_, 'a>, a: &ast::GlobalAlias<'a>, what: &str, target: FuncId, ast: usize) -> LResult<()> {
    let linkage = map_linkage(a.linkage, a.visibility, true, what)?;
    let decls = &mut cx.out.decls;
    let t = &mut decls.funcs[target.index()];
    if !t.linkage.is_definition() {
        return unsupported(ReasonKind::FunctionAlias, format!("alias {what} of a declaration"));
    }
    if a.unnamed_addr == UnnamedAddr::None {
        t.addr_significant = true;
    }
    if linkage == FLinkage::Local {
        // Only a name in this module.
        cx.globals.insert(a.name, GSym::Func { id: target, ast });
        return Ok(());
    }
    if cx.m.functions[ast].cconv == ast::CallConv::CxxFastTls {
        return unsupported(ReasonKind::CallingConvention, format!("{what} promises its callers to preserve their registers"));
    }
    if t.linkage == FLinkage::Local && abi::passes_mask_bits(&cx.m.functions[ast]) {
        return unsupported(ReasonKind::VectorMask, format!("{what} names outside the module a function that passes <N x i1> as its bits"));
    }
    // Several Swift modules can give distinct vtable entries to a weak
    // stub of the same name. An implicit ELF COMDAT would discard every
    // alias except those in the first module. Match LLVM's ungrouped
    // weak definition in this case, retaining any explicit group.
    if cx.target.elf() && is_swift(cx.m) && t.linkage.is_odr() && cx.m.functions[ast].comdat.is_none() {
        t.linkage = if t.linkage.is_hidden() { FLinkage::WeakHidden } else { FLinkage::Weak };
    }
    let name = symbol_name(&a.name, false, "a.");
    let final_target = t.linkage.has_known_body();
    if decls.func_by_name(&name).is_some() || decls.data_by_name(&name).is_some() {
        return malformed(format!("symbol {name} defined twice"));
    }
    if decls.func(target).linkage == FLinkage::Local {
        // No one else knows its other name.
        decls.redeclare_func(target, &name, linkage);
    } else if cx.target.macho() && is_swift(cx.m) && !matches!(cx.m.functions[ast].cconv, ast::CallConv::SwiftTail) && !cx.m.functions[ast].varargs {
        // For the reason below, a function of its own that calls the other
        // one. Swift never compares the addresses of functions, and has these
        // for the methods nothing calls, which all are one that traps.
        let of = decls.func(target);
        let (sig, weak) = (of.sig.clone(), of.linkage.is_weak());
        let linkage = match linkage {
            // LLVM writes the alias of a weak symbol as a weak one.
            FLinkage::Export if weak => FLinkage::WeakOdr,
            FLinkage::Hidden if weak => FLinkage::WeakOdrHidden,
            other => other,
        };
        let id = cx.out.declare_func(&name, sig.clone(), linkage);
        cx.out.define_func(id, call_of(&name, target, sig));
        cx.globals.insert(a.name, GSym::Func { id: if final_target { target } else { id }, ast });
        return Ok(());
    } else if cx.target.macho() {
        // ld64 cuts the code at each symbol (`MH_SUBSECTIONS_VIA_SYMBOLS`):
        // the alias would be an empty atom of its own, which can end up before
        // another object's copy of the function when weak definitions are
        // coalesced. Clang only writes them there with `-mconstructor-aliases`.
        return unsupported(ReasonKind::FunctionAlias, format!("alias {what} of a function in a Mach-O object"));
    } else {
        decls.add_func_alias(&name, target, linkage);
    }
    // The module's own uses go to the function, unless the linker may give
    // either symbol another definition.
    let id = if final_target && linkage.has_known_body() {
        target
    } else {
        let sig = decls.func(target).sig.clone();
        cx.out.declare_func(&name, sig, FLinkage::Import)
    };
    cx.globals.insert(a.name, GSym::Func { id, ast });
    Ok(())
}

/// The module is swiftc's.
fn is_swift(m: &Module<'_>) -> bool {
    m.module_flags.iter().any(|f| f.key == "Swift Version")
}

/// A function that only calls `callee`, of the same signature.
fn call_of(name: &str, callee: FuncId, sig: forge_ir::Signature) -> forge_ir::Function {
    let mut f = forge_ir::Function::new(name, sig);
    let block = f.create_block();
    f.layout.push(block);
    let params: Vec<_> = f.sig.params.iter().map(|p| p.ty).collect();
    let results: Vec<_> = f.sig.returns.iter().map(|r| r.ty).collect();
    let args: Vec<_> = params.into_iter().map(|ty| f.append_block_param(block, ty)).collect();
    let args = f.make_list(&args);
    let call = f.make_inst(forge_ir::InstData::Call { callee, args }, &results);
    let results: Vec<_> = f.inst_results(call).collect();
    let args = f.make_list(&results);
    let ret = f.make_inst(forge_ir::InstData::Return { args }, &[]);
    f.blocks[block.index()].insts.extend([call, ret]);
    f
}

/// The symbol a relocation in static data points to, and how far inside it.
fn reloc_symbol(cx: &ModCx<'_, '_>, g: &GlobalRef<'_>) -> LResult<(Symbol, u32)> {
    match cx.globals.get(g) {
        Some(GSym::Func { id, .. }) => Ok((Symbol::Func(*id), 0)),
        Some(GSym::Data { id, tls: false, off }) => Ok((Symbol::Data(*id), *off)),
        Some(GSym::Data { tls: true, .. }) => unsupported(ReasonKind::TlsSection, "address of a thread-local in static data"),
        Some(GSym::Intrinsic { .. }) => malformed("address of an intrinsic"),
        None => malformed(format!("reference to undefined global @{}", display_name(g))),
    }
}

fn relocs_of(cx: &ModCx<'_, '_>, img: &consts::Image<'_>) -> LResult<Vec<DataReloc>> {
    img.relocs
        .iter()
        .map(|r| {
            let (target, inside) = reloc_symbol(cx, &r.target)?;
            Ok(DataReloc { offset: r.offset, target, addend: r.addend.wrapping_add(i64::from(inside)), rel32: r.rel32 })
        })
        .collect()
}

fn define_globals(cx: &mut ModCx<'_, '_>, pending: Vec<PendingData>) -> LResult<()> {
    let m = cx.m;
    let swift = m.module_flag("Swift Version").is_some();
    for p in pending {
        let g = &m.globals[p.ast];
        let img = consts::image(&mut cx.layouts, g.name, &g.ty, g.initializer.as_ref())
            .map_err(|e| e.in_function(&display_name(&g.name)))?;
        let relocs = relocs_of(cx, &img)?;
        let natural = cx.layouts.abi_align_of(&g.ty).map_err(ty::lerr)?;
        // Swift stores long string literals out of line. Code using their
        // UTF-8 bytes can mask off four low address bits, relying on the
        // preferred alignment LLVM gives these byte arrays. Keep explicit
        // alignments and section layouts intact.
        let literal = swift
            && g.is_constant
            && g.linkage == Linkage::Private
            && g.unnamed_addr == UnnamedAddr::UnnamedAddr
            && g.section.is_none()
            && matches!(g.initializer, Some(Constant::CString(_)))
            && img.bytes.len() >= 16;
        // Generic key paths tag the low bit of their relative environment
        // pointer. Packed records have ABI alignment one, but LLVM prefers
        // eight bytes for structs and sixteen above 128 bits. Without it
        // an odd-sized symbolic reference can set that tag accidentally.
        let type_record = swift
            && g.is_constant
            && matches!(g.initializer, Some(Constant::Struct { packed: true, .. }))
            && g.section
                .is_some_and(|s| (cx.target.elf() && s == "swift5_typeref") || (cx.target.macho() && s.split(',').take(2).eq(["__TEXT", "__swift5_typeref"])));
        let preferred = if literal || type_record && img.bytes.len() > 16 {
            natural.max(16)
        } else if type_record {
            natural.max(8)
        } else {
            natural
        };
        let align = g.align.unwrap_or(preferred).max(1);
        let Ok(align) = u32::try_from(align) else {
            return unsupported(ReasonKind::Type, "alignment above 4 GiB");
        };
        let size = img.bytes.len() as u64;
        let zero = relocs.is_empty() && img.bytes.iter().all(|&b| b == 0);
        let d = &mut cx.out.decls.datas[p.id.index()];
        if d.kind == DataKind::Common && (!zero || size == 0 || (cx.target.macho() && align > 1 << 15)) {
            return unsupported(ReasonKind::CommonLinkage, format!("@{}", d.name));
        }
        if d.kind == DataKind::Writable && zero && g.section.is_none() {
            d.kind = DataKind::Zeroed;
        }
        // The Darwin linker can share a single storage address for the
        // same literal in different Swift compilation units. String
        // equality then avoids a byte comparison. Interior NULs would
        // split the object into separate linker atoms.
        d.section = if literal && cx.target.macho() && g.align.is_none() && img.bytes.last() == Some(&0) && !img.bytes[..img.bytes.len() - 1].contains(&0) {
            Some("__TEXT,__cstring,cstring_literals".to_string())
        } else {
            g.section.map(str::to_string)
        };
        // Only a global unnamed_addr permits merging with another object's
        // string. A local_unnamed_addr may still have a distinct address there.
        d.mergeable_string = cx.target.elf() && d.section.is_some()
            && matches!(d.linkage, FLinkage::Local | FLinkage::Hidden)
            && d.kind == DataKind::ReadOnly && !g.externally_initialized
            && g.unnamed_addr == UnnamedAddr::UnnamedAddr
            && matches!(g.initializer, Some(Constant::CString(_)));
        cx.out.decls.define_data(p.id, align, img.bytes, relocs);
        if cx.out.decls.data(p.id).linkage.has_known_body() && !g.externally_initialized {
            cx.data_sizes.insert(p.id, size);
        }
        cx.stats.globals += 1;
    }
    let decls = &cx.out.decls;
    match decls.data_aliases.iter().find(|a| a.offset != 0 && a.offset as usize >= decls.data(a.target).bytes.len()) {
        Some(a) => unsupported(ReasonKind::FunctionAlias, format!("alias @{} outside its object", a.name)),
        None => Ok(()),
    }
}

/// `llvm.global_ctors`, `llvm.global_dtors`, `llvm.used`, `llvm.compiler.used`.
fn lower_special_globals(cx: &mut ModCx<'_, '_>) -> LResult<()> {
    let m = cx.m;
    for g in &m.globals {
        let GlobalRef::Named(name) = g.name else { continue };
        match name {
            "llvm.global_ctors" | "llvm.global_dtors" => {
                let ctors = name == "llvm.global_ctors";
                let mut entries: Vec<(u32, FuncId)> = Vec::new();
                for (prio, f, data) in structors(g.initializer.as_ref())? {
                    let Some(f) = f else { continue };
                    let Some(&GSym::Func { id, ast }) = cx.globals.get(&f) else {
                        return malformed("constructor is not a function");
                    };
                    // Meant to run only if the linker keeps this object's copy
                    // of that data: it runs in any case (see `group_key`).
                    if (data || m.functions[ast].comdat.is_some()) && !tests_guard(&m.functions[ast]) {
                        return unsupported(ReasonKind::Comdat, "constructor with associated data and no guard variable");
                    }
                    entries.push((prio, id));
                }
                if entries.is_empty() {
                    continue;
                }
                entries.sort_by_key(|e| e.0);
                if cx.target.macho() {
                    if !ctors {
                        return unsupported(ReasonKind::Other, "global destructors on Mach-O");
                    }
                    // (The linker keeps the order inside an object, and has none
                    // between objects: the priorities are all in the order.)
                    let id = cx.out.declare_data("__forge_c.mod_init_func", FLinkage::Local, DataKind::MachOInitFuncs);
                    let relocs: Vec<DataReloc> = entries
                        .iter()
                        .enumerate()
                        .map(|(k, e)| DataReloc { offset: 8 * k as u32, target: Symbol::Func(e.1), addend: 0, rel32: false })
                        .collect();
                    cx.out.decls.define_data(id, 8, vec![0; 8 * entries.len()], relocs);
                } else {
                    let base = if ctors { ".init_array" } else { ".fini_array" };
                    let mut start = 0;
                    while start < entries.len() {
                        let prio = entries[start].0;
                        let end = start + entries[start..].iter().take_while(|e| e.0 == prio).count();
                        let section = if prio == 65535 { base.to_string() } else { format!("{base}.{prio:05}") };
                        let name = format!("__forge_c{base}.{prio}");
                        let id = cx.out.declare_data(&name, FLinkage::Local, DataKind::Writable);
                        let relocs: Vec<DataReloc> = entries[start..end]
                            .iter()
                            .enumerate()
                            .map(|(k, e)| DataReloc { offset: 8 * k as u32, target: Symbol::Func(e.1), addend: 0, rel32: false })
                            .collect();
                        cx.out.decls.define_data(id, 8, vec![0; 8 * (end - start)], relocs);
                        let d = &mut cx.out.decls.datas[id.index()];
                        d.section = Some(section);
                        d.used = true;
                        start = end;
                    }
                }
            }
            "llvm.used" | "llvm.compiler.used" => {
                let linker = name == "llvm.used";
                let Some(Constant::Array(elems)) = &g.initializer else {
                    if matches!(g.initializer, Some(Constant::ZeroInitializer) | None) {
                        continue;
                    }
                    return malformed(format!("@{name} is not an array"));
                };
                for (ety, e) in elems {
                    let SV::Addr { g: target, .. } = consts::fold(&mut cx.layouts, ety, e)? else {
                        continue;
                    };
                    match cx.globals.get(&target) {
                        Some(GSym::Data { id, .. }) => {
                            let d = &mut cx.out.decls.datas[id.index()];
                            if linker {
                                d.used = true;
                            } else {
                                d.compiler_used = true;
                            }
                        }
                        // Nothing else keeps a C++ inline function in the object.
                        Some(&GSym::Func { id, .. }) if !linker => {
                            let d = &mut cx.out.decls.funcs[id.index()];
                            d.linkage = d.linkage.kept();
                        }
                        Some(&GSym::Func { id, .. }) if linker && cx.target.macho() => cx.out.decls.funcs[id.index()].used = true,
                        // Forge has no way to keep a function through the
                        // dead stripping of the ELF linkers.
                        Some(GSym::Func { .. }) if linker => return unsupported(ReasonKind::Other, "function in llvm.used"),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// What the module's metadata puts in a Mach-O object: the libraries to link
/// with (`!llvm.linker.options`) and the Objective-C image information, where
/// the runtime also reads which Swift made the object.
fn macho_metadata(cx: &mut ModCx<'_, '_>) -> LResult<()> {
    let m = cx.m;
    for (k, args) in m.linker_options.iter().enumerate() {
        let mut bytes = Vec::new();
        for a in args {
            let a = decode_cstring(a);
            if a.contains(&0) {
                return malformed("NUL in a linker option");
            }
            bytes.extend_from_slice(&a);
            bytes.push(0);
        }
        let id = cx.out.declare_data(&format!("__forge_c.linker_option.{k}"), FLinkage::Local, DataKind::ReadOnly);
        cx.out.decls.define_data(id, 1, bytes, Vec::new());
        let d = &mut cx.out.decls.datas[id.index()];
        d.section = Some(forge_ir::LINKER_OPTION_SECTION.to_string());
        d.used = true;
    }
    // As LLVM's `GetObjCImageInfo` puts them together. One it does not know
    // would be lost: refused.
    let (mut version, mut flags, mut section) = (0u32, 0u32, None);
    for f in &m.module_flags {
        let shift = match f.key {
            "Objective-C Image Info Section" => {
                match f.value {
                    ast::ModuleFlagValue::String(s) => section = Some(decode_name(s)),
                    _ => return malformed("Objective-C image information section"),
                }
                continue;
            }
            "Objective-C Image Info Version" | "Objective-C Garbage Collection" | "Objective-C GC Only" | "Objective-C Is Simulated"
            | "Objective-C Class Properties" | "Objective-C Image Swift Version" | "Objective-C Enforce ClassRO Pointer Signing" => 0,
            "Swift ABI Version" => 8,
            "Swift Minor Version" => 16,
            "Swift Major Version" => 24,
            // The version of the ABI: the metadata is in the module already.
            "Objective-C Version" => match f.int_value() {
                Some(2) => continue,
                _ => return unsupported(ReasonKind::Other, "Objective-C ABI other than version 2"),
            },
            k if k.starts_with("Objective-C ") => return unsupported(ReasonKind::Other, format!("module flag `{k}`")),
            _ => continue,
        };
        let Some(v) = f.int_value().and_then(|v| u32::try_from(v).ok()) else {
            return malformed(format!("module flag `{}`", f.key));
        };
        if f.key == "Objective-C Image Info Version" {
            version = v;
        } else {
            flags |= v << shift;
        }
    }
    if let Some(section) = section {
        let id = cx.out.declare_data("__forge_c.objc_imageinfo", FLinkage::Local, DataKind::ReadOnly);
        cx.out.decls.define_data(id, 4, [version.to_le_bytes(), flags.to_le_bytes()].concat(), Vec::new());
        let d = &mut cx.out.decls.datas[id.index()];
        d.section = Some(section);
        d.used = true;
    }
    Ok(())
}

/// Entries `(priority, function, has associated data)` of `llvm.global_ctors`.
fn structors<'a>(init: Option<&Constant<'a>>) -> LResult<Vec<(u32, Option<GlobalRef<'a>>, bool)>> {
    let Some(init) = init else { return Ok(Vec::new()) };
    let elems = match init {
        Constant::Array(e) => e,
        Constant::ZeroInitializer => return Ok(Vec::new()),
        _ => return malformed("llvm.global_ctors is not an array"),
    };
    let mut out = Vec::new();
    for (_, e) in elems {
        let Constant::Struct { fields, .. } = e else {
            return malformed("llvm.global_ctors entry is not a struct");
        };
        if fields.len() < 2 {
            return malformed("llvm.global_ctors entry has too few fields");
        }
        let prio = match fields[0].1.as_i64() {
            Some(p) if (0..=65535).contains(&p) => p as u32,
            _ => return malformed("llvm.global_ctors priority"),
        };
        let f = match &fields[1].1 {
            Constant::Global(g) => Some(*g),
            Constant::Null => None,
            Constant::Expr(e) => match e.as_ref() {
                ast::ConstExpr::Cast { val: Constant::Global(g), .. } => Some(*g),
                _ => return unsupported(ReasonKind::ConstantExpr, "constructor expression"),
            },
            _ => return malformed("llvm.global_ctors function"),
        };
        let data = fields.get(2).is_some_and(|(_, c)| !matches!(c, Constant::Null | Constant::ZeroInitializer | Constant::Undef));
        out.push((prio, f, data));
    }
    Ok(out)
}
