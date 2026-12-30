//! Function bodies: blocks and phis, locals, memory, calls and control flow.
//!
//! Blocks are lowered in reverse post-order, so every definition is seen
//! before its uses. A `phi` becomes one block parameter per scalar of its
//! type. An `alloca` whose address is only loaded from and stored to becomes
//! an SSA variable of the builder; every other one is a stack slot.

mod snapshot;
mod strcmp;
pub(super) mod swift_stack;

use std::rc::Rc;

use forge_ir::builder::{FunctionBuilder, SsaState, Variable};
use forge_ir::{
    ArgExt, ArgPurpose, Block, BlockCall, FuncId, InstData, IntCC, LifetimeKind, MemFlags, OptSize, Personality, StackProtector,
    StackSlot, SwitchData, Symbol, Type as FType, Value, VecShape,
};
use rustc_hash::FxHashMap;

use super::abi::{self, AbiSig, ParamIn};
use super::consts::{self, SV, decode_name, mask};
use super::eh::{self, Unwind};
use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::mask::Mask;
use super::target::{Arch, Target, VaListKind};
use super::ty::{Elem, Sc, aggregate_children, big_vec, child_offsets, leaf_count, leaves, lerr, sc_of, scalar_of};
use super::{GSym, ModCx, asm, intrinsics, narrow, odd};
use crate::ast::{self, Attr, CallArg, CallConv, Callee, Constant, Function, GlobalRef, Inst, InstKind, LocalRef, Module, Operand, TailCallKind, Type};

/// The smallest slot worth lifetime markers.
const SCOPED_SLOT_MIN_BYTES: u32 = forge_ir::SCOPED_SLOT_MIN_BYTES;

/// Largest constant offset put in a symbol reference (object formats limit
/// the addends of their relocations).
const MAX_SYMBOL_OFFSET: i64 = 1 << 20;

/// The room a variable-size `alloca` of Swift code has in the frame. More than
/// that comes from `malloc`: Forge's frames have a fixed size.
const DYNAMIC_INLINE_BYTES: u32 = 64;

/// An LLVM value as Forge values.
#[derive(Clone, Debug)]
pub(crate) enum LV {
    /// A scalar or a vector.
    S(Value),
    /// The address `base + offset`, added up only where a value is needed.
    Ptr(Value, i64),
    /// `<N x i1>`.
    Mask { m: Mask, lanes: u32 },
    /// The scalars of an aggregate in memory order.
    Agg(Rc<[Value]>),
    /// Immutable private address and index in `Fx::snapshots`.
    Snapshot(Value, usize),
}

/// Where the bytes of a snapshot are: `(from, at)` puts those from `from` up
/// to the next run at `at` from its address. All have the one run `(0, 0)`,
/// except constants with pointers that were moved.
type Runs = Rc<[(i64, i64)]>;

/// Where an `alloca` lives.
#[derive(Clone, Copy, Debug)]
enum Local {
    /// Only non-volatile stores and lifetime markers refer to this slot.
    Unread,
    Var(Variable),
    /// Not an `alloca` but `llvm.swift.async.context.addr`: the place of the
    /// asynchronous context in the frame, which is only ever written.
    AsyncContext,
    Slot { slot: StackSlot, scoped: bool },
}

/// One `phi`: its type and the operand of each predecessor (sorted by block).
struct Phi<'m, 'a> {
    ty: &'m Type<'a>,
    incoming: Vec<(usize, &'m Operand<'a>)>,
}

/// State of one function body.
pub(crate) struct Fx<'f, 'm, 'a> {
    pub cx: &'f mut ModCx<'m, 'a>,
    pub b: FunctionBuilder<'f>,
    pub m: &'m Module<'a>,
    pub(super) f: &'f Function<'a>,
    abi: AbiSig,
    pub(super) vals: FxHashMap<LocalRef<'a>, LV>,
    locals: FxHashMap<LocalRef<'a>, Local>,
    strcmp_tests: Option<rustc_hash::FxHashSet<LocalRef<'a>>>,
    /// What the function's `swifterror` parameter holds: the error it returns.
    swift_error: Option<Variable>,
    /// A `musttail` call was lowered: the `ret` that has to follow it.
    after_tail_call: bool,
    /// The type of each snapshot, and where its bytes are.
    snapshots: Vec<(Type<'a>, Runs)>,
    snapshot_bytes: u32,
    /// Size in bytes of the object behind each slot.
    pub slot_sizes: FxHashMap<StackSlot, u64>,
    labels: FxHashMap<LocalRef<'a>, usize>,
    blocks: Vec<Option<Block>>,
    phis: Vec<Vec<Phi<'f, 'a>>>,
    /// Edges into each block whose terminator is not lowered yet.
    pending: Vec<u32>,
    /// The LLVM block being lowered.
    cur: usize,
    /// Target features the function enables, sorted.
    features: &'m [&'a str],
    /// What each variable-size `alloca` has from `malloc`, for `ret` to free:
    /// null while it has nothing.
    heap: FxHashMap<LocalRef<'a>, Variable>,
    /// The low 64 bits of the integers of more than 128 that were loaded: all
    /// that Swift's code ever reads of them.
    low_bits: FxHashMap<LocalRef<'a>, Value>,
    /// Zero-extended values of integers of more than 128 bits (`zext iK to iN`),
    /// held as their low 64 or 128 bits for wide stores in Swift value witnesses.
    wide_zext: FxHashMap<LocalRef<'a>, (Sc, Value)>,
    /// Signed integers made from another one and a constant by arithmetic that
    /// does not overflow (`nsw`), see [`Fx::sign_extended`].
    pub(super) exact: FxHashMap<Value, (forge_ir::BinaryOp, Value, i64)>,
    /// The personality routine of the function's landing pads.
    pub(super) personality: Option<Personality>,
    /// The action number of the landing pad of each LLVM block seen so far.
    pub(super) pad_actions: FxHashMap<usize, u32>,
}

/// What `call` and `invoke` have in common.
struct CallSite<'m, 'a> {
    must_tail: bool,
    cconv: CallConv,
    ret_attrs: &'m [Attr<'a>],
    ret_ty: &'m Type<'a>,
    fn_ty: Option<&'m Type<'a>>,
    callee: &'m Callee<'a>,
    args: &'m [CallArg<'a>],
    fn_attrs: &'m [Attr<'a>],
    attr_groups: &'m [u32],
    operand_bundles: &'m [&'a str],
    attached_call: Option<GlobalRef<'a>>,
}

/// Where the call of an `invoke` goes.
struct Edges {
    /// The normal destination, if it takes no arguments: the block of the call
    /// can then end there.
    normal: Option<Block>,
    unwind: Unwind,
}

/// What the attributes of a definition ask for.
struct FnProps {
    probe_stack_4k: bool,
    stack_protector: StackProtector,
    opt_size: OptSize,
}

/// Target features that change code generation in a way Forge has no
/// equivalent for. Everything else in `target-features` only allows more
/// instructions, which Forge is free not to use.
fn check_target_features(list: &str, darwin: bool) -> LResult<()> {
    for feat in list.split(',') {
        let bad = (feat.starts_with('+') && feat.contains("retpoline"))
            || feat.starts_with("+lvi-")
            || feat.starts_with("+harden-sls")
            || feat.starts_with("+seses")
            || feat.starts_with("+reserve-x")
            || feat.starts_with("+call-saved-x")
            || matches!(
                feat,
                "+soft-float"
                    | "+strict-align"
                    | "+execute-only"
                    | "+tagged-globals"
                    | "-sse"
                    | "-sse2"
                    | "-x87"
                    | "-neon"
                    | "-fp-armv8"
            );
        // Apple's arm64 ABI reserves x18 for the system, and so does Forge
        // there. On Linux, Forge allocates it.
        if bad && !(darwin && feat == "+reserve-x18") {
            return unsupported(ReasonKind::Other, format!("target feature {feat}"));
        }
    }
    Ok(())
}

/// The attribute that changes which registers a function preserves, if any.
/// It matters to the function itself and to every call of it.
fn saved_registers_attr<'a>(a: &Attr<'a>) -> Option<&'a str> {
    match a {
        Attr::StringFlag(k) | Attr::KeyValue(k, _) if matches!(*k, "no_caller_saved_registers" | "no_callee_saved_registers") => Some(k),
        _ => None,
    }
}

/// The distance between stack probes a function asks for, if Forge's are
/// further apart.
///
/// `-fstack-clash-protection` (`"probe-stack"="inline-asm"`) asks for nothing
/// more than that: Forge's code generators touch each page of every frame
/// anyway, for Rust, and frames whose size is not constant are refused.
fn too_sparse_probes<'s, 'a: 's>(target: &Target, attrs: impl Iterator<Item = &'s Attr<'a>>) -> Option<&'a str> {
    let (mut inline, mut size) = (false, None);
    for a in attrs {
        match a {
            Attr::KeyValue("probe-stack", "inline-asm") => inline = true,
            Attr::KeyValue("stack-probe-size", v) => size = Some(*v),
            _ => {}
        }
    }
    size.filter(|v| inline && !v.parse().is_ok_and(|n: u64| n >= target.stack_probe_interval()))
}

/// Rejects the definitions Forge cannot compile faithfully.
fn check_function(cx: &ModCx<'_, '_>, f: &Function<'_>) -> LResult<FnProps> {
    if f.prefix.is_some() || f.prologue.is_some() {
        return unsupported(ReasonKind::PrefixPrologue, "prefix or prologue data");
    }
    if let Some(gc) = f.gc {
        return unsupported(ReasonKind::Other, format!("gc {gc}"));
    }
    for a in &f.metadata_attachments {
        match *a {
            "kcfi_type" => return unsupported(ReasonKind::Kcfi, "!kcfi_type"),
            "func_sanitize" => return unsupported(ReasonKind::Sanitizer, "!func_sanitize"),
            _ => {}
        }
    }
    let mut props = FnProps {
        probe_stack_4k: false,
        stack_protector: StackProtector::None,
        opt_size: OptSize::None,
    };
    if let Some(size) = too_sparse_probes(&cx.target, cx.attrs(&f.fn_attrs, &f.attr_groups)) {
        // Blood requests 4 KiB even on macOS arm64, whose default is
        // 16 KiB. Tighten every frame, including callers after inlining.
        if !size.parse::<u64>().is_ok_and(|n| n >= 4096) {
            return unsupported(
                ReasonKind::StackProbe,
                format!("\"stack-probe-size\"=\"{size}\""),
            );
        }
        props.probe_stack_4k = true;
    }
    for a in cx.attrs(&f.fn_attrs, &f.attr_groups) {
        if let Some(k) = saved_registers_attr(a) {
            return unsupported(ReasonKind::AbiAttribute, format!("\"{k}\""));
        }
        match a {
            Attr::OptNone => {
                if !cx.swift_o0
                    || !cx.attrs(&f.fn_attrs, &f.attr_groups).any(|a| matches!(a, Attr::NoInline))
                    || cx.attrs(&f.fn_attrs, &f.attr_groups).any(|a| matches!(a, Attr::AlwaysInline | Attr::OptSize | Attr::MinSize))
                {
                    return unsupported(ReasonKind::OptNone, "optnone");
                }
            }
            Attr::Naked => return unsupported(ReasonKind::Naked, "naked"),
            Attr::StrictFp => return unsupported(ReasonKind::StrictFp, "strictfp"),
            Attr::AlignStack(_) => return unsupported(ReasonKind::AbiAttribute, "alignstack on a function"),
            Attr::Ssp => props.stack_protector = props.stack_protector.max(StackProtector::Basic),
            Attr::SspStrong => props.stack_protector = props.stack_protector.max(StackProtector::Strong),
            Attr::SspReq => props.stack_protector = props.stack_protector.max(StackProtector::All),
            Attr::OptSize => props.opt_size = props.opt_size.max(OptSize::Size),
            Attr::MinSize => props.opt_size = props.opt_size.max(OptSize::MinSize),
            Attr::StringFlag(s) | Attr::KeyValue(s, _) if s.starts_with("no-builtin") => {
                return unsupported(ReasonKind::NoBuiltins, format!("\"{s}\""));
            }
            Attr::KeyValue("target-features", v) => check_target_features(v, cx.target.macho())?,
            Attr::KeyValue(k @ ("branch-target-enforcement" | "sign-return-address" | "guarded-control-stack"), v)
                if !matches!(*v, "false" | "none") =>
            {
                return unsupported(ReasonKind::ControlFlowProtection, format!("\"{k}\"=\"{v}\""));
            }
            Attr::StringFlag(k @ ("branch-target-enforcement" | "guarded-control-stack" | "branch-protection-pauth-lr")) => {
                return unsupported(ReasonKind::ControlFlowProtection, format!("\"{k}\""));
            }
            Attr::KeyValue("zero-call-used-regs", v) if *v != "skip" => {
                return unsupported(ReasonKind::Other, "\"zero-call-used-regs\"");
            }
            Attr::KeyValue("use-soft-float", "true") => return unsupported(ReasonKind::Other, "soft float"),
            Attr::KeyValue("disable-tail-calls", "true") => return unsupported(ReasonKind::MustTail, "\"disable-tail-calls\""),
            Attr::Other("null_pointer_is_valid") | Attr::KeyValue("null-pointer-is-valid", "true") => {
                return unsupported(ReasonKind::Other, "null_pointer_is_valid");
            }
            Attr::KeyValue(k, _) | Attr::StringFlag(k)
                if k.starts_with("patchable-function")
                    || k.starts_with("instrument-function")
                    || k.starts_with("function-instrument")
                    || k.starts_with("xray-")
                    || matches!(*k, "fentry-call" | "mfentry" | "split-stack" | "trap-func-name" | "stackrealign" | "ms-hotpatch") =>
            {
                return unsupported(ReasonKind::Other, format!("\"{k}\""));
            }
            Attr::Other(w) if w.starts_with("sanitize_") || *w == "safestack" || *w == "shadowcallstack" => {
                return unsupported(ReasonKind::Sanitizer, *w);
            }
            Attr::Other(w) if matches!(*w, "speculative_load_hardening" | "presplitcoroutine" | "hybrid_patchable") => {
                return unsupported(ReasonKind::Other, *w);
            }
            _ => {}
        }
    }
    Ok(props)
}

/// Functions that return twice, also when the declaration does not say so.
fn returns_twice_name(name: &str) -> bool {
    let n = name.strip_prefix('\u{1}').unwrap_or(name);
    let n = n.strip_prefix('_').unwrap_or(n);
    let n = n.strip_prefix('_').unwrap_or(n);
    matches!(n, "setjmp" | "sigsetjmp" | "vfork" | "getcontext" | "savectx")
}

/// Calls `f` with every operand of an instruction.
pub(super) fn each_operand<'i, 'a>(kind: &'i InstKind<'a>, f: &mut dyn FnMut(&'i Operand<'a>)) {
    match kind {
        InstKind::Alloca { num_elements, .. } => {
            if let Some((_, n)) = num_elements {
                f(n);
            }
        }
        InstKind::Load { ptr, .. } => f(ptr),
        InstKind::Store { val, ptr, .. } => {
            f(val);
            f(ptr);
        }
        InstKind::GetElementPtr { ptr, indices, .. } => {
            f(ptr);
            indices.iter().for_each(|(_, i)| f(i));
        }
        InstKind::CmpXchg { ptr, cmp, new, .. } => {
            f(ptr);
            f(cmp);
            f(new);
        }
        InstKind::AtomicRmw { ptr, val, .. } => {
            f(ptr);
            f(val);
        }
        InstKind::Binary { lhs, rhs, .. } | InstKind::ICmp { lhs, rhs, .. } | InstKind::FCmp { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        InstKind::FNeg { val, .. } | InstKind::Cast { val, .. } | InstKind::Freeze { val, .. } | InstKind::Resume { val, .. } => f(val),
        InstKind::Select { cond, true_val, false_val, .. } => {
            f(cond);
            f(true_val);
            f(false_val);
        }
        InstKind::Phi { incoming, .. } => incoming.iter().for_each(|(o, _)| f(o)),
        InstKind::CondBr { cond, .. } => f(cond),
        InstKind::Switch { val, .. } => f(val),
        InstKind::Ret { value } => {
            if let Some((_, v)) = value {
                f(v);
            }
        }
        InstKind::IndirectBr { addr, .. } => f(addr),
        InstKind::Call { args, .. } | InstKind::Invoke { args, .. } => args.iter().for_each(|a| f(&a.val)),
        InstKind::ExtractValue { agg, .. } => f(agg),
        InstKind::InsertValue { agg, elem, .. } => {
            f(agg);
            f(elem);
        }
        InstKind::ExtractElement { vec, idx, .. } => {
            f(vec);
            f(idx);
        }
        InstKind::InsertElement { vec, elem, idx, .. } => {
            f(vec);
            f(elem);
            f(idx);
        }
        InstKind::ShuffleVector { v1, v2, mask, .. } => {
            f(v1);
            f(v2);
            f(mask);
        }
        InstKind::VaArg { list, .. } => f(list),
        InstKind::Fence { .. }
        | InstKind::Br { .. }
        | InstKind::Unreachable
        | InstKind::CallBr { .. }
        | InstKind::LandingPad { .. } => {}
    }
}

/// Both kinds are held the same way, so a variable of one can be read as the other.
fn same_storage(a: Sc, b: Sc) -> bool {
    a == b
        || (matches!(a, Sc::Ptr | Sc::Int(64)) && matches!(b, Sc::Ptr | Sc::Int(64)))
        || (a.vec_bits().is_some() && a.vec_bits() == b.vec_bits())
}

/// How the analysis sees an `alloca`.
#[derive(Default)]
struct AllocaUse {
    /// Kind of the SSA variable, while the uses allow one.
    var: Option<Sc>,
    unread: bool,
    starts: u32,
    ends: u32,
}

/// Lowers the body of function `ast` (Forge function `id`).
pub(crate) fn lower_function<'m, 'a>(
    cx: &mut ModCx<'m, 'a>,
    ast: usize,
    id: FuncId,
    ssa: &mut SsaState,
    original: &Function<'a>,
) -> LResult<forge_ir::Function> {
    let m = cx.m;
    let f = match cx.split.get(ast) {
        Some(Ok(Some(split))) => split,
        Some(Err(e)) => return Err(e.clone()),
        _ => original,
    };
    let props = check_function(cx, f)?;
    cx.out.decls.probe_stack_4k |= props.probe_stack_4k;
    let personality = eh::personality(cx, f)?;
    let Some(abi) = cx.abis[ast].clone() else { return malformed("definition of an intrinsic") };
    let name = cx.out.decls.funcs[id.index()].name.clone();
    let mut func = forge_ir::Function::new(name.clone(), abi.sig.clone());
    func.stack_protector = props.stack_protector;
    func.opt_size = props.opt_size;
    for (p, pa) in f.params.iter().zip(&abi.params) {
        // `restrict`. (A `byval` or `sret` pointer is the calling convention's.)
        if pa.scalar
            && p.ty.is_ptr()
            && p.attrs.iter().any(|a| matches!(a, Attr::NoAlias))
            && !p.attrs.iter().any(|a| matches!(a, Attr::ByVal(_) | Attr::StructRet(_)))
        {
            func.noalias_args.push(pa.start as u32);
        }
        // This guarantee is local to entry. The callee can release the
        // object even when the incoming reference is nonnull and aligned.
        if pa.scalar
            && matches!(p.ty, Type::Ptr(0))
            && p.attrs.contains(&Attr::NoUndef)
            && p.attrs.contains(&Attr::Other("nonnull"))
            && !p.attrs.iter().any(|a| matches!(a, Attr::ByVal(_) | Attr::StructRet(_)))
            && let Some(size) = p.attrs.iter().find_map(|a| match a {
                Attr::Dereferenceable(n) if *n > 0 => u32::try_from(*n).ok(),
                _ => None,
            })
        {
            let bound = (pa.start as u32, size);
            if p.attrs.iter().any(|a| matches!(a, Attr::Align(n) if *n >= 8 && n.is_power_of_two())) {
                func.entry_deref_args.push(bound);
            } else {
                func.entry_read_args.push(bound);
            }
        }
        for a in &p.attrs {
            let ty = match a {
                Attr::StructRet(Some(t)) => {
                    // Forge relies on the return slot not aliasing anything
                    // the callee can reach, which is what `noalias` says.
                    if !p.attrs.iter().any(|a| matches!(a, Attr::NoAlias)) {
                        return unsupported(ReasonKind::AbiAttribute, "sret without noalias");
                    }
                    t
                }
                Attr::ByVal(Some(t)) => t,
                _ => continue,
            };
            // (Swift does not say what a generic function returns there.)
            if matches!(ty, Type::NamedStruct(n) if !matches!(m.named_types.get(n), Some(ast::StructDef::Body { .. }))) {
                continue;
            }
            let size = cx.layouts.size_of(ty).map_err(lerr)?;
            if let Ok(size) = u32::try_from(size)
                && size > 0
            {
                func.deref_args.push((pa.start as u32, size));
            }
        }
    }
    cx.debug.add_func(m, id, f, &name);
    let features = &cx.features[ast];

    let nblocks = f.blocks.len();
    let mut fx = Fx {
        b: FunctionBuilder::new(&mut func, ssa),
        cx,
        m,
        f,
        abi,
        vals: FxHashMap::default(),
        locals: FxHashMap::default(),
        strcmp_tests: None,
        swift_error: None,
        after_tail_call: false,
        heap: FxHashMap::default(),
        low_bits: FxHashMap::default(),
        wide_zext: FxHashMap::default(),
        exact: FxHashMap::default(),
        snapshots: Vec::new(),
        snapshot_bytes: 0,
        slot_sizes: FxHashMap::default(),
        labels: FxHashMap::default(),
        blocks: vec![None; nblocks],
        phis: Vec::new(),
        pending: vec![0; nblocks],
        cur: 0,
        features,
        personality,
        pad_actions: FxHashMap::default(),
    };
    fx.body()?;
    let (avx, avx512) = (fx.has("avx"), fx.has("avx512f"));
    let Fx { b, .. } = fx;
    b.finalize();
    if func.has_invoke() {
        // What only an exception reaches.
        for (b, cleanup) in forge_ir::unwind::cleanup_blocks(&func).into_iter().enumerate() {
            func.blocks[b].cold |= cleanup;
        }
        // (One landing pad per unwind edge, as in Rust's code.)
        forge_ir::unwind::split_unwind_edges(&mut func);
    }
    let reg = match func.vector_widths() {
        (_, true) if avx512 => return Ok(func),
        (true, false) if avx => return Ok(func),
        (false, false) => return Ok(func),
        _ if avx => FType::V256,
        _ => FType::V128,
    };
    // (A signature as wide is refused with its callers: `abi`.)
    narrow::narrow(&mut func, reg)?;
    Ok(func)
}

impl<'f, 'a> Fx<'f, '_, 'a> {
    /// True if the function enables the target feature (by Forge's name).
    pub fn has(&self, feature: &str) -> bool {
        self.features.binary_search(&feature).is_ok()
    }

    fn body(&mut self) -> LResult<()> {
        let f = self.f;
        if f.blocks.is_empty() {
            return malformed("definition without blocks");
        }
        for b in &f.blocks {
            let end = b.insts.iter().position(|i| i.kind.is_terminator());
            if end.is_none_or(|e| e + 1 != b.insts.len()) {
                return malformed("block without exactly one terminator at its end");
            }
        }
        // Unnamed parameters take the first local numbers, the entry block the next.
        let mut n = 0u32;
        let mut pnames = Vec::with_capacity(f.params.len());
        for p in &f.params {
            pnames.push(match p.name {
                Some(LocalRef::Named(s)) => LocalRef::Named(s),
                Some(LocalRef::Numbered(k)) => {
                    n = k + 1;
                    LocalRef::Numbered(k)
                }
                None => {
                    n += 1;
                    LocalRef::Numbered(n - 1)
                }
            });
        }
        for (i, b) in f.blocks.iter().enumerate() {
            let label = match b.label {
                Some(l) => l,
                None if i == 0 => LocalRef::Numbered(n),
                None => return malformed("block without a label"),
            };
            if self.labels.insert(label, i).is_some() {
                return malformed(format!("label {label:?} defined twice"));
            }
        }
        let order = self.reverse_post_order()?;
        for i in 0..f.blocks.len() {
            if order.contains_block(i) {
                self.blocks[i] = Some(self.b.create_block());
            }
        }
        // The predecessor counts still cover all reachable edges. A
        // shared successor may be hot through an unrelated branch.
        for &i in &order.order {
            if let Some(target) = super::expect::rare_target(&f.blocks[i].insts) {
                let j = self.label(target)?;
                if self.pending[j] == 1 {
                    let block = self.block(j)?;
                    self.b.func.blocks[block.index()].aside = true;
                }
            }
        }
        self.collect_phis()?;
        let uses = self.analyze_allocas(&order.order, &pnames)?;

        let entry = self.block(0)?;
        self.b.switch_to_block(entry);
        self.params(&pnames, entry)?;
        self.b.seal_block(entry);
        let scopes = self.dynamic_allocas(&order)?;
        let arc = self.cx.clang_arc && super::objc::allows_cleanup(f);
        for &bi in &order.order {
            self.cur = bi;
            let b = self.block(bi)?;
            self.b.switch_to_block(b);
            if bi != 0 && self.pending[bi] == 0 {
                self.b.seal_block(b);
            }
            let insts = &f.blocks[bi].insts;
            for (k, inst) in insts.iter().enumerate() {
                let from = self.b.func.insts.len();
                if !scopes.markers.is_empty()
                    && let Some(release) = scopes.markers.get(&(bi, k))
                {
                    self.free_slots(release, true);
                } else if !arc || !matches!(inst.kind, InstKind::Call { .. }) || !super::objc::cleanup(self, &insts[..=k])
                {
                    self.inst(inst, &uses, insts.get(k + 1))?;
                }
                self.stamp(inst.dbg, from);
                self.cx.stats.insts += 1;
            }
            let last = insts.last().map(|i| &i.kind);
            let Some(last) = last else { return malformed("empty block") };
            for s in self.successors(last)? {
                let s = self.label(s)?;
                self.pending[s] -= 1;
                if self.pending[s] == 0 {
                    let sb = self.block(s)?;
                    self.b.seal_block(sb);
                }
            }
        }
        Ok(())
    }

    /// Gives the source location `dbg` to the instructions made since `from`.
    fn stamp(&mut self, dbg: Option<u32>, from: usize) {
        if !self.cx.debug.enabled() {
            return;
        }
        let loc = self.cx.debug.loc(self.m, dbg);
        let func = &mut *self.b.func;
        let n = func.insts.len();
        if loc != 0 && n > from {
            func.locs.resize(n, 0);
            func.locs[from..n].fill(loc);
        }
    }

    /// The blocks a terminator branches to, one per edge.
    fn successors(&self, kind: &InstKind<'a>) -> LResult<Vec<LocalRef<'a>>> {
        Ok(match kind {
            InstKind::Br { target } => vec![*target],
            InstKind::CondBr { true_target, false_target, .. } => vec![*true_target, *false_target],
            InstKind::Switch { default_target, cases, .. } => {
                cases.iter().map(|(_, t)| *t).chain(std::iter::once(*default_target)).collect()
            }
            InstKind::Invoke { callee, fn_attrs, attr_groups, normal_dest, unwind_dest, .. } => {
                if self.invoke_unwinds(callee, fn_attrs, attr_groups) {
                    vec![*normal_dest, *unwind_dest]
                } else {
                    vec![*normal_dest]
                }
            }
            InstKind::Ret { .. } | InstKind::Unreachable | InstKind::Resume { .. } => Vec::new(),
            InstKind::IndirectBr { targets, .. } => {
                if self.cx.layouts.block_numbers.is_empty() {
                    return unsupported(ReasonKind::IndirectBranch, "indirectbr");
                }
                // (One edge per block, however often it is listed.)
                let mut out = Vec::with_capacity(targets.len());
                for t in targets {
                    if !out.contains(t) {
                        out.push(*t);
                    }
                }
                out
            }
            InstKind::CallBr { .. } => return unsupported(ReasonKind::CallBr, "callbr"),
            other => return malformed(format!("block ends in `{}`", other.opcode_name())),
        })
    }

    pub(super) fn label(&self, l: LocalRef<'a>) -> LResult<usize> {
        match self.labels.get(&l) {
            Some(&i) => Ok(i),
            None => malformed(format!("branch to unknown label {l:?}")),
        }
    }

    fn block(&self, i: usize) -> LResult<Block> {
        match self.blocks[i] {
            Some(b) => Ok(b),
            None => malformed("edge to an unreachable block"),
        }
    }

    /// Reachable blocks in reverse post-order; counts the edges into each.
    fn reverse_post_order(&mut self) -> LResult<Order> {
        let f = self.f;
        let n = f.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let succs = |fx: &Self, i: usize| -> LResult<Vec<usize>> {
            let Some(last) = f.blocks[i].insts.last() else { return malformed("empty block") };
            fx.successors(&last.kind)?.into_iter().map(|l| fx.label(l)).collect()
        };
        let mut stack: Vec<(usize, Vec<usize>)> = vec![(0, succs(self, 0)?)];
        seen[0] = true;
        for &s in &stack[0].1 {
            self.pending[s] += 1;
        }
        while let Some((b, rest)) = stack.last_mut() {
            if let Some(s) = rest.pop() {
                if !std::mem::replace(&mut seen[s], true) {
                    let next = succs(self, s)?;
                    for &t in &next {
                        self.pending[t] += 1;
                    }
                    stack.push((s, next));
                }
            } else {
                post.push(*b);
                stack.pop();
            }
        }
        if self.pending[0] != 0 {
            return malformed("branch to the entry block");
        }
        // Dead blocks still have to name real targets. Their edges must
        // not participate in sealing the reachable blocks.
        for (i, &reachable) in seen.iter().enumerate() {
            if !reachable {
                succs(self, i)?;
            }
        }
        post.reverse();
        Ok(Order { order: post, seen })
    }

    /// Creates the parameters of every `phi`.
    fn collect_phis(&mut self) -> LResult<()> {
        let f = self.f;
        for (i, b) in f.blocks.iter().enumerate() {
            let mut list = Vec::new();
            if let Some(block) = self.blocks[i] {
                for inst in &b.insts {
                    let InstKind::Phi { ty, incoming } = &inst.kind else { break };
                    let mut inc = Vec::with_capacity(incoming.len());
                    for (op, l) in incoming {
                        inc.push((self.label(*l)?, op));
                    }
                    inc.sort_by_key(|(p, _)| *p);
                    let lv = match sc_of(ty)? {
                        // (Its bits: the lanes of each edge may be of another width.)
                        Some(sc @ Sc::Mask { lanes }) => LV::Mask { m: Mask::Bits(self.b.append_block_param(block, sc.ty())), lanes },
                        Some(sc) => LV::S(self.b.append_block_param(block, sc.ty())),
                        None => {
                            let ls = leaves(&mut self.cx.layouts, ty)?;
                            if ls.iter().any(|(s, _)| matches!(s, Sc::Mask { .. })) {
                                return unsupported(ReasonKind::VectorMask, "phi of <N x i1>");
                            }
                            LV::Agg(ls.iter().map(|(s, _)| self.b.append_block_param(block, s.ty())).collect())
                        }
                    };
                    if let Some(d) = inst.dest {
                        self.vals.insert(d, lv);
                    }
                    list.push(Phi { ty, incoming: inc });
                }
            }
            self.phis.push(list);
        }
        Ok(())
    }

    /// Finds the `alloca`s that can be SSA variables and counts lifetime markers.
    fn analyze_allocas(&mut self, order: &[usize], names: &[LocalRef<'a>]) -> LResult<FxHashMap<LocalRef<'a>, AllocaUse>> {
        let f = self.f;
        let mut uses: FxHashMap<LocalRef<'a>, AllocaUse> = FxHashMap::default();
        // What LLVM calls the address of a Swift error is only a name for the
        // register: a variable, whatever calls take it.
        let mut errors: Vec<LocalRef<'a>> = Vec::new();
        for (p, name) in f.params.iter().zip(names) {
            if abi::is_swift_error(&p.attrs) {
                uses.insert(*name, AllocaUse { var: Some(Sc::Ptr), ..AllocaUse::default() });
                errors.push(*name);
            }
        }
        for inst in &f.blocks[0].insts {
            if let InstKind::Alloca { ty, num_elements, swifterror, .. } = &inst.kind
                && let Some(d) = inst.dest
            {
                if *swifterror {
                    errors.push(d);
                }
                let one = match num_elements {
                    None => true,
                    Some((_, Operand::Const(c))) => c.as_i64() == Some(1),
                    Some(_) => false,
                };
                let var = match sc_of(ty) {
                    Ok(Some(Sc::Mask { .. })) | Ok(None) | Err(_) => None,
                    Ok(Some(sc)) => one.then_some(sc),
                };
                uses.insert(d, AllocaUse { var, unread: one && !swifterror, ..AllocaUse::default() });
            }
        }
        if uses.is_empty() {
            return Ok(uses);
        }
        let mut stray_marker = false;
        for &bi in order {
            for inst in &f.blocks[bi].insts {
                let mut escape = |op: &Operand<'a>| {
                    if let Operand::Local(l) = op
                        && let Some(u) = uses.get_mut(l)
                    {
                        u.var = None;
                        u.unread = false;
                    }
                };
                if let InstKind::Call { callee: Callee::Local(l), .. } | InstKind::Invoke { callee: Callee::Local(l), .. } = &inst.kind {
                    escape(&Operand::Local(*l));
                }
                match &inst.kind {
                    InstKind::Load { ty, ptr: Operand::Local(p), volatile, atomic, .. } => {
                        if let Some(u) = uses.get_mut(p) {
                            u.unread = false;
                            if *volatile || atomic.is_some() || u.var.is_some_and(|sc| !matches!(sc_of(ty), Ok(Some(t)) if same_storage(sc, t))) {
                                u.var = None;
                            }
                        }
                    }
                    InstKind::Store { val_ty, val, ptr: ptr @ Operand::Local(p), volatile, atomic, .. } => {
                        escape(val);
                        if *volatile || atomic.is_some() {
                            escape(ptr);
                        } else if let Some(u) = uses.get_mut(p)
                            && let Some(sc) = u.var
                            && !matches!(sc_of(val_ty), Ok(Some(t)) if same_storage(sc, t))
                        {
                            u.var = None;
                        }
                    }
                    InstKind::Call { callee: Callee::Global(GlobalRef::Named(n)), args, .. } if n.starts_with("llvm.lifetime.") => {
                        match args.last().map(|a| &a.val) {
                            Some(Operand::Local(l)) if uses.contains_key(l) => {
                                let u = uses.get_mut(l).expect("checked above");
                                if n.starts_with("llvm.lifetime.start") {
                                    u.starts += 1;
                                } else {
                                    u.ends += 1;
                                }
                            }
                            _ => stray_marker = true,
                        }
                    }
                    InstKind::Call { args, .. } => args.iter().filter(|a| !abi::is_swift_error(&a.attrs)).for_each(|a| escape(&a.val)),
                    other => each_operand(other, &mut escape),
                }
            }
        }
        if errors.iter().any(|e| uses.get(e).is_none_or(|u| u.var != Some(Sc::Ptr))) {
            return unsupported(ReasonKind::AbiAttribute, "swifterror value used as an address");
        }
        if stray_marker {
            for u in uses.values_mut() {
                u.starts = 0;
            }
        }
        Ok(uses)
    }

    fn params(&mut self, names: &[LocalRef<'a>], entry: Block) -> LResult<()> {
        let vals: Vec<Value> = {
            let tys: Vec<FType> = self.abi.sig.params.iter().map(|p| p.ty).collect();
            tys.into_iter().map(|t| self.b.append_block_param(entry, t)).collect()
        };
        for (i, name) in names.iter().enumerate() {
            let pa = self.abi.params[i].clone();
            if self.abi.sig.params[pa.start].purpose == ArgPurpose::SwiftError {
                let var = self.b.declare_var(FType::I64);
                self.b.def_var(var, vals[pa.start]);
                self.locals.insert(*name, Local::Var(var));
                self.swift_error = Some(var);
                continue;
            }
            if let [Sc::Mask { lanes }] = pa.leaves[..] {
                let v = vals[pa.start];
                let m = if self.b.ty(v) == FType::V128 { Mask::Lanes { v, elem: Elem::I8 } } else { Mask::Bits(v) };
                self.vals.insert(*name, LV::Mask { m, lanes });
                continue;
            }
            let mut vs = Vec::with_capacity(pa.leaves.len());
            for (k, sc) in pa.leaves.iter().enumerate() {
                let v = self.b.int_cast(vals[pa.start + k], sc.ty(), false);
                let zext = pa.scalar && pa.ext == ArgExt::Zext;
                vs.push(self.incoming(v, *sc, zext));
            }
            let lv = if pa.scalar { LV::S(self.join_scalar(&vs)) } else { LV::Agg(vs.into()) };
            self.vals.insert(*name, lv);
        }
        Ok(())
    }

    // A wide vector in a local fastcc signature has one leaf per 128 bits.
    fn join_scalar(&mut self, parts: &[Value]) -> Value {
        match parts {
            [x] => *x,
            [lo, hi] => self.b.vconcat(*lo, *hi),
            [a, b, c, d] => {
                let lo = self.b.vconcat(*a, *b);
                let hi = self.b.vconcat(*c, *d);
                self.b.vconcat(lo, hi)
            }
            _ => unreachable!("scalar ABI leaves"),
        }
    }

    fn split_scalar(&mut self, x: Value, out: &mut Vec<Value>) {
        if self.b.ty(x).bits() <= 128 {
            out.push(x);
        } else {
            for high in [false, true] {
                let half = self.b.vhalf(high, x);
                self.split_scalar(half, out);
            }
        }
    }

    /// An odd-width integer from outside the function: its unused high bits
    /// are unspecified unless the ABI zero-extends it.
    fn incoming(&mut self, v: Value, sc: Sc, zext: bool) -> Value {
        match sc {
            Sc::Int(bits) if !zext => self.norm(v, bits),
            _ => v,
        }
    }

    // ------------------------------------------------------------- operands

    /// The value of an operand of type `ty`.
    pub fn operand(&mut self, ty: &Type<'a>, op: &Operand<'a>) -> LResult<LV> {
        match op {
            Operand::Local(l) => match self.vals.get(l) {
                Some(v) => {
                    let v = v.clone();
                    if !self.has_type(&v, ty)? {
                        return malformed(format!("{l:?} is not of the type it is used with"));
                    }
                    Ok(v)
                }
                None if self.low_bits.contains_key(l) || self.wide_zext.contains_key(l) => {
                    unsupported(ReasonKind::Type, "integer of more than 128 bits")
                }
                None if matches!(self.locals.get(l), Some(Local::AsyncContext)) => {
                    unsupported(ReasonKind::Intrinsic, "llvm.swift.async.context.addr other than as the place of a store")
                }
                None => malformed(format!("use of undefined value {l:?}")),
            },
            Operand::Const(c) => self.constant(ty, c),
            Operand::Metadata => unsupported(ReasonKind::Other, "metadata operand"),
        }
    }

    /// True if `v` has the Forge types of an LLVM value of type `ty`.
    fn has_type(&mut self, v: &LV, ty: &Type<'a>) -> LResult<bool> {
        Ok(match (v, sc_of(ty)?) {
            (LV::Mask { lanes, .. }, Some(Sc::Mask { lanes: want })) => *lanes == want,
            (LV::Mask { .. }, _) | (_, Some(Sc::Mask { .. })) => false,
            (LV::S(v), Some(sc)) => self.b.ty(*v) == sc.ty(),
            (LV::Ptr(..), Some(sc)) => sc.ty() == FType::I64,
            (LV::Snapshot(_, i), None) => self.snapshots[*i].0 == *ty,
            (LV::Agg(vs), None) => {
                let want = leaves(&mut self.cx.layouts, ty)?;
                vs.len() == want.len() && vs.iter().zip(&want).all(|(v, (sc, _))| self.b.ty(*v) == sc.ty())
            }
            _ => false,
        })
    }

    pub fn constant(&mut self, ty: &Type<'a>, c: &Constant<'a>) -> LResult<LV> {
        // Clang 18 guards TLS initialization with a constant expression.
        // An extern_weak function can resolve to null, so compare at runtime.
        if let (Type::Int(1), Constant::Expr(expr)) = (ty, c)
            && let ast::ConstExpr::ICmp { pred, ty: ptr @ Type::Ptr(0), lhs, rhs } = expr.as_ref()
        {
            let lhs = self.constant(ptr, lhs)?;
            let rhs = self.constant(ptr, rhs)?;
            let (x, y) = (self.single(lhs)?, self.single(rhs)?);
            return Ok(LV::S(self.b.icmp(super::scalar::int_cc(*pred), x, y)));
        }
        // A narrow relocation is not generally representable in data.
        // In executable code materialize the full address, then resize it.
        if let (Type::Int(bits @ 1..=128), Constant::Expr(expr)) = (ty, c)
            && *bits != 64
            && let ast::ConstExpr::Cast { op: ast::CastOp::PtrToInt, from_ty: from @ Type::Ptr(0), val, to_ty } = expr.as_ref()
            && to_ty == ty
        {
            let ptr = self.constant(from, val)?;
            let addr = self.single(ptr)?;
            return Ok(LV::S(self.int_resize(addr, 64, *bits, false)));
        }
        match sc_of(ty)? {
            Some(Sc::Mask { lanes }) => self.mask_constant(c, lanes),
            Some(sc) if sc.vec_bits().is_some_and(|bits| bits > 128) => {
                let mut bytes = Vec::with_capacity(sc.store_bytes() as usize);
                consts::vector_bytes(&mut self.cx.layouts, ty, c, &mut bytes)?;
                Ok(LV::S(self.bytes_const(&bytes)))
            }
            Some(sc) => match consts::fold(&mut self.cx.layouts, ty, c)? {
                SV::Bits(b) => Ok(LV::S(self.bits_const(sc, b))),
                SV::Addr { g, off } => {
                    if sc.ty() != FType::I64 {
                        return unsupported(ReasonKind::ConstantExpr, "address in a non-pointer constant");
                    }
                    self.global_addr(&g, off)
                }
                SV::Diff { .. } => consts::difference(),
            },
            None if big_vec(ty).is_some() => self.big_constant(ty, c),
            None if self.large(ty)? => self.snapshot_constant(ty, c),
            None => {
                let mut out = Vec::new();
                self.agg_constant(ty, c, &mut out)?;
                Ok(LV::Agg(out.into()))
            }
        }
    }

    fn agg_constant(&mut self, ty: &Type<'a>, c: &Constant<'a>, out: &mut Vec<Value>) -> LResult<()> {
        if sc_of(ty)?.is_some() {
            let lv = self.constant(ty, c)?;
            out.push(self.single(lv)?);
            return Ok(());
        }
        if let Some(lanes) = super::ty::i128_lanes(ty) {
            for i in 0..lanes as usize {
                let v = match c {
                    Constant::Vector(es) if es.len() == lanes as usize && es[i].0 == Type::Int(128) => &es[i].1,
                    Constant::Splat { elem_ty, elem } if *elem_ty == Type::Int(128) => elem,
                    Constant::ZeroInitializer | Constant::Undef | Constant::Poison => c,
                    _ => return malformed("invalid i128 vector constant"),
                };
                let lv = self.constant(&Type::Int(128), v)?;
                out.push(self.single(lv)?);
            }
            return Ok(());
        }
        if big_vec(ty).is_some() {
            let lv = self.big_constant(ty, c)?;
            out.extend(self.scalars(lv)?);
            return Ok(());
        }
        match c {
            Constant::ZeroInitializer | Constant::Undef | Constant::Poison | Constant::Null => {
                for (sc, _) in leaves(&mut self.cx.layouts, ty)? {
                    if matches!(sc, Sc::Mask { .. }) {
                        return unsupported(ReasonKind::VectorMask, "<N x i1> in an aggregate");
                    }
                    let v = if sc.ty().is_vector() { self.zero(sc.ty()) } else { self.bits_const(sc, 0) };
                    out.push(v);
                }
                Ok(())
            }
            Constant::Struct { fields: elems, .. } | Constant::Array(elems) => {
                let named = self.cx.layouts.named_types();
                if aggregate_children(ty, named)?.len() != elems.len() {
                    return malformed("aggregate constant does not match its type");
                }
                for (t, e) in elems {
                    self.agg_constant(t, e, out)?;
                }
                Ok(())
            }
            Constant::IntArray(ints) => {
                let named = self.cx.layouts.named_types();
                if aggregate_children(ty, named)?.len() != ints.len() {
                    return malformed("aggregate constant does not match its type");
                }
                for v in ints.values() {
                    let v = self.bits_const(Sc::Int(ints.bits), u128::from(v));
                    out.push(v);
                }
                Ok(())
            }
            Constant::CString(s) => {
                for b in consts::decode_cstring(s) {
                    let v = self.bits_const(Sc::Int(8), u128::from(b));
                    out.push(v);
                }
                Ok(())
            }
            _ => unsupported(ReasonKind::ConstantExpr, "aggregate constant expression"),
        }
    }

    /// The single Forge value of a scalar.
    pub fn single(&mut self, lv: LV) -> LResult<Value> {
        match lv {
            LV::S(v) => Ok(v),
            LV::Ptr(base, off) => Ok(self.b.iadd_imm(base, off)),
            LV::Mask { .. } => unsupported(ReasonKind::VectorMask, "<N x i1> outside a compare, select or extension"),
            LV::Agg(_) | LV::Snapshot(..) => malformed("aggregate where a scalar is expected"),
        }
    }

    /// [`Self::operand`] as one Forge value.
    pub fn val(&mut self, ty: &Type<'a>, op: &Operand<'a>) -> LResult<Value> {
        let lv = self.operand(ty, op)?;
        self.single(lv)
    }

    /// The scalars of a value, in memory order.
    pub(super) fn scalars(&mut self, lv: LV) -> LResult<Vec<Value>> {
        match lv {
            LV::Agg(vs) => Ok(vs.to_vec()),
            other => Ok(vec![self.single(other)?]),
        }
    }

    /// An integer constant of a Forge type.
    pub fn int_const(&mut self, ty: FType, v: u128) -> Value {
        if ty != FType::I128 {
            return self.b.iconst(ty, v as i64);
        }
        let lo = v as u64 as i64;
        if i128::from(lo) as u128 == v {
            return self.b.iconst(ty, lo);
        }
        let l = self.b.iconst(FType::I64, lo);
        let l = self.b.int_cast(l, FType::I128, false);
        let h = self.b.iconst(FType::I64, (v >> 64) as u64 as i64);
        let h = self.b.int_cast(h, FType::I128, false);
        let sh = self.b.iconst(FType::I128, 64);
        let h = self.b.ishl(h, sh);
        self.b.bor(h, l)
    }

    /// The constant with the given bits (128 at most).
    pub fn bits_const(&mut self, sc: Sc, bits: u128) -> Value {
        match sc {
            Sc::Int(_) | Sc::Ptr => self.int_const(sc.ty(), bits),
            Sc::Half | Sc::Float | Sc::Double => self.b.fconst_bits(sc.ty(), bits as u64),
            Sc::Quad => self.b.f128const_bits(bits),
            Sc::Vec { .. } | Sc::Mask { .. } => self.b.vconst(bits),
        }
    }

    /// The address of a global plus an offset.
    pub fn global_addr(&mut self, g: &GlobalRef<'a>, off: i64) -> LResult<LV> {
        let mut off = off;
        let sym = match self.cx.globals.get(g) {
            Some(GSym::Func { id, .. }) => Symbol::Func(*id),
            Some(GSym::Data { id, tls: true, .. }) => {
                let v = self.b.tls_addr(*id);
                return Ok(LV::Ptr(v, off));
            }
            Some(GSym::Data { id, tls: false, off: inside }) => {
                off = off.wrapping_add(i64::from(*inside));
                Symbol::Data(*id)
            }
            Some(GSym::Intrinsic { .. }) => return malformed("address of an intrinsic"),
            None => return malformed(format!("reference to undefined global {g:?}")),
        };
        if (0..MAX_SYMBOL_OFFSET).contains(&off) {
            return Ok(LV::S(self.b.symbol_addr(sym, off as i32)));
        }
        Ok(LV::Ptr(self.b.symbol_addr(sym, 0), off))
    }

    /// A pointer operand as base and constant offset.
    pub fn addr(&mut self, ty: &Type<'a>, op: &Operand<'a>) -> LResult<(Value, i64)> {
        match self.operand(ty, op)? {
            LV::Ptr(b, o) => Ok((b, o)),
            other => Ok((self.single(other)?, 0)),
        }
    }

    pub fn define(&mut self, dest: Option<LocalRef<'a>>, lv: LV) {
        if let Some(d) = dest {
            self.vals.insert(d, lv);
        }
    }

    // --------------------------------------------------------------- memory

    /// Splits `base + off` into an address and an encodable offset that stays
    /// encodable for the next `span` bytes.
    fn access(&mut self, base: Value, off: i64, span: u32) -> (Value, i32) {
        match i32::try_from(off) {
            Ok(o) if o.checked_add(span as i32).is_some() => (base, o),
            _ => (self.b.iadd_imm(base, off), 0),
        }
    }

    /// Loads a scalar from `base + off`.
    pub fn load_sc(&mut self, sc: Sc, base: Value, off: i64, align: u64, volatile: bool) -> LResult<Value> {
        let size = sc.store_bytes();
        let (addr, o) = self.access(base, off, size);
        match sc {
            Sc::Mask { .. } => unsupported(ReasonKind::VectorMask, "load of <N x i1>"),
            Sc::Vec { .. } if size <= 8 => {
                let v = self.b.load(piece_ty(size), access_flags(size, align, volatile), addr, o);
                Ok(self.vec_of_low(v))
            }
            // Three lanes: the last one on its own.
            Sc::Vec { .. } if size == 12 => {
                let v = self.b.load(FType::I64, access_flags(8, align, volatile), addr, o);
                let v = self.vec_of_low(v);
                let top = self.b.load(FType::I32, access_flags(4, piece_align(align, 8), volatile), addr, o + 8);
                Ok(self.b.insert_lane(VecShape::I32x4, v, 2, top))
            }
            Sc::Int(bits) if sc.is_odd_int() => {
                let cont = sc.ty();
                let mut acc: Option<Value> = None;
                for (po, pb) in pieces(size) {
                    let a = piece_align(align, po);
                    let v = self.b.load(piece_ty(pb), access_flags(pb, a, volatile), addr, o + po as i32);
                    let v = self.b.int_cast(v, cont, false);
                    acc = Some(match acc {
                        None => v,
                        Some(acc) => {
                            let sh = self.b.iconst(cont, i64::from(po * 8));
                            let v = self.b.ishl(v, sh);
                            self.b.bor(acc, v)
                        }
                    });
                }
                let v = acc.expect("at least one piece");
                Ok(if size * 8 == bits { v } else { self.norm(v, bits) })
            }
            _ => Ok(self.b.load(sc.ty(), access_flags(size, align, volatile), addr, o)),
        }
    }

    /// Stores a scalar to `base + off`.
    pub fn store_sc(&mut self, sc: Sc, v: Value, base: Value, off: i64, align: u64, volatile: bool) -> LResult<()> {
        let size = sc.store_bytes();
        let (addr, o) = self.access(base, off, size);
        match sc {
            Sc::Mask { .. } => return unsupported(ReasonKind::VectorMask, "store of <N x i1>"),
            Sc::Vec { .. } if size <= 8 => {
                let v = self.vec_low(v, 8 * size);
                self.b.store(access_flags(size, align, volatile), v, addr, o);
            }
            Sc::Vec { .. } if size == 12 => {
                let low = self.vec_low(v, 64);
                self.b.store(access_flags(8, align, volatile), low, addr, o);
                let top = self.b.extract_lane(VecShape::I32x4, v, 2);
                self.b.store(access_flags(4, piece_align(align, 8), volatile), top, addr, o + 8);
            }
            Sc::Int(_) if sc.is_odd_int() => {
                for (po, pb) in pieces(size) {
                    let part = if po == 0 {
                        v
                    } else {
                        let sh = self.b.iconst(sc.ty(), i64::from(po * 8));
                        self.b.ushr(v, sh)
                    };
                    let part = self.b.int_cast(part, piece_ty(pb), false);
                    let a = piece_align(align, po);
                    self.b.store(access_flags(pb, a, volatile), part, addr, o + po as i32);
                }
            }
            _ => self.b.store(access_flags(size, align, volatile), v, addr, o),
        }
        Ok(())
    }

    /// The vector of 64 bits or less that has the bits of the integer `v`.
    pub fn vec_of_low(&mut self, v: Value) -> Value {
        let z = self.b.vconst(0);
        let shape = Elem::int(self.b.ty(v).bits()).shape(FType::V128);
        self.b.insert_lane(shape, z, 0, v)
    }

    /// The low `bits` (64 or less) of a `v128` as an integer.
    pub fn vec_low(&mut self, v: Value, bits: u32) -> Value {
        self.b.extract_lane(Elem::int(bits).shape(FType::V128), v, 0)
    }

    fn align_or_natural(&mut self, align: Option<u64>, ty: &Type<'a>) -> LResult<u64> {
        match align {
            Some(a) => Ok(a),
            None => self.cx.layouts.abi_align_of(ty).map_err(lerr),
        }
    }

    fn load(&mut self, ty: &Type<'a>, ptr_ty: &Type<'a>, ptr: &Operand<'a>, align: Option<u64>, volatile: bool) -> LResult<LV> {
        if let Operand::Local(l) = ptr
            && let Some(Local::Var(var)) = self.locals.get(l)
        {
            return Ok(LV::S(self.b.use_var(*var)));
        }
        let (base, off) = self.addr(ptr_ty, ptr)?;
        let align = self.align_or_natural(align, ty)?;
        if let Some(sc) = sc_of(ty)? {
            if let Sc::Mask { lanes: lanes @ (8 | 16 | 32 | 64) } = sc {
                let v = self.load_sc(Sc::Int(lanes), base, off, align, volatile)?;
                return Ok(LV::Mask { m: Mask::Bits(v), lanes });
            }
            return Ok(LV::S(self.load_sc(sc, base, off, align, volatile)?));
        }
        if self.large(ty)? {
            let src = self.b.iadd_imm(base, off);
            return self.snapshot_load(ty, src, volatile);
        }
        let mut vs = Vec::new();
        for (sc, o) in leaves(&mut self.cx.layouts, ty)? {
            vs.push(self.load_sc(sc, base, off.wrapping_add(o as i64), piece_align(align, o as u32), volatile)?);
        }
        Ok(LV::Agg(vs.into()))
    }

    fn store(&mut self, ty: &Type<'a>, val: &Operand<'a>, ptr_ty: &Type<'a>, ptr: &Operand<'a>, align: Option<u64>, volatile: bool) -> LResult<()> {
        if let Operand::Local(l) = ptr
            && matches!(self.locals.get(l), Some(Local::Unread))
        {
            return Ok(());
        }
        let lv = self.operand(ty, val)?;
        if let Operand::Local(l) = ptr
            && let Some(Local::Var(var)) = self.locals.get(l).copied()
        {
            let v = self.single(lv)?;
            self.b.def_var(var, v);
            return Ok(());
        }
        if let Operand::Local(l) = ptr
            && let Some(Local::AsyncContext) = self.locals.get(l)
        {
            if !ty.is_ptr() || volatile {
                return unsupported(ReasonKind::AbiAttribute, "asynchronous context that is not a pointer");
            }
            let v = self.single(lv)?;
            self.pseudo_call(forge_ir::SWIFT_ASYNC_CONTEXT, &[v], &[]);
            return Ok(());
        }
        let (base, off) = self.addr(ptr_ty, ptr)?;
        let align = self.align_or_natural(align, ty)?;
        if let Some(sc) = sc_of(ty)? {
            if let LV::Mask { m, lanes: lanes @ (8 | 16 | 32 | 64) } = lv {
                let v = self.mask_bits(m, lanes);
                return self.store_sc(Sc::Int(lanes), v, base, off, align, volatile);
            }
            let v = self.single(lv)?;
            return self.store_sc(sc, v, base, off, align, volatile);
        }
        if let LV::Snapshot(src, index) = lv {
            let dst = self.b.iadd_imm(base, off);
            return self.snapshot_store(ty, dst, (src, index), volatile);
        }
        let vs = self.scalars(lv)?;
        let ls = leaves(&mut self.cx.layouts, ty)?;
        if vs.len() != ls.len() {
            return malformed("stored aggregate does not match its type");
        }
        for (v, (sc, o)) in vs.into_iter().zip(ls) {
            self.store_sc(sc, v, base, off.wrapping_add(o as i64), piece_align(align, o as u32), volatile)?;
        }
        Ok(())
    }

    fn alloca(
        &mut self,
        dest: LocalRef<'a>,
        ty: &Type<'a>,
        num: Option<&(Type<'a>, Operand<'a>)>,
        align: Option<u64>,
        uses: &FxHashMap<LocalRef<'a>, AllocaUse>,
    ) -> LResult<()> {
        if let Some((count_ty, count)) = num
            && let Some(&heap) = self.heap.get(&dest)
        {
            return self.dynamic_alloca(dest, ty, (count_ty, count), align, heap);
        }
        if self.cur != 0 {
            return unsupported(ReasonKind::DynamicAlloca, "alloca outside the entry block");
        }
        let usage = uses.get(&dest);
        if let Some(sc) = usage.and_then(|u| u.var) {
            let var = self.b.declare_var(sc.ty());
            self.locals.insert(dest, Local::Var(var));
            self.cx.stats.promoted_allocas += 1;
            return Ok(());
        }
        let count = match num {
            None => 1,
            Some((_, Operand::Const(c))) => match c.as_i64().and_then(|n| u64::try_from(n).ok()) {
                Some(n) => n,
                None => return malformed("alloca element count"),
            },
            Some(_) => return unsupported(ReasonKind::DynamicAlloca, "variable-size alloca"),
        };
        let size = self.cx.layouts.size_of(ty).map_err(lerr)?.checked_mul(count);
        let align = self.align_or_natural(align, ty)?;
        let (Some(size), Ok(align)) = (size.filter(|&s| s <= 1 << 30), u32::try_from(align)) else {
            return unsupported(ReasonKind::Type, "alloca larger than 1 GiB");
        };
        if usage.is_some_and(|u| u.unread) {
            self.locals.insert(dest, Local::Unread);
            return Ok(());
        }
        let slot = self.b.func.create_stack_slot((size as u32).max(1), align);
        self.slot_sizes.insert(slot, size);
        self.cx.stats.stack_slots += 1;
        let scoped = size >= u64::from(SCOPED_SLOT_MIN_BYTES) && usage.is_some_and(|u| u.starts > 0 && u.ends > 0);
        self.locals.insert(dest, Local::Slot { slot, scoped });
        let v = self.b.stack_addr(slot, 0);
        self.vals.insert(dest, LV::S(v));
        Ok(())
    }

    /// Finds the variable-size `alloca`s of a Swift function: its generic code
    /// has the values of the types it does not know there. (A C function that
    /// calls `alloca` or has a variable-length array is refused: `longjmp`
    /// would leave what `malloc` gave.)
    fn dynamic_allocas(&mut self, order: &Order) -> LResult<swift_stack::Scopes<'a>> {
        if self.m.module_flag("Swift Version").is_none() {
            return Ok(swift_stack::Scopes::default());
        }
        let mut saves = rustc_hash::FxHashSet::default();
        let mut sites = Vec::new();
        for &bi in &order.order {
            for inst in &self.f.blocks[bi].insts {
                if let Some(save) = swift_stack::save(inst) {
                    saves.insert(save);
                }
                let InstKind::Alloca { num_elements: Some((_, n)), .. } = &inst.kind else { continue };
                let Some(dest) = inst.dest.filter(|_| !matches!(n, Operand::Const(_))) else { continue };
                sites.push((bi, dest));
                let var = self.b.declare_var(FType::I64);
                let none = self.b.iconst(FType::I64, 0);
                self.b.def_var(var, none);
                self.heap.insert(dest, var);
            }
        }
        let scopes = self.swift_scopes(order, &saves)?;
        for (bi, dest) in sites {
            if !scopes.scoped.contains(&dest) && self.in_cycle(bi)? {
                return unsupported(ReasonKind::DynamicAlloca, "variable-size alloca in a loop");
            }
        }
        Ok(scopes)
    }

    /// Whether the LLVM block `start` can run again after itself.
    fn in_cycle(&self, start: usize) -> LResult<bool> {
        let mut seen = vec![false; self.f.blocks.len()];
        let mut todo = vec![start];
        while let Some(b) = todo.pop() {
            let Some(last) = self.f.blocks[b].insts.last() else { return malformed("empty block") };
            for s in self.successors(&last.kind)? {
                let s = self.label(s)?;
                if s == start {
                    return Ok(true);
                }
                if !std::mem::replace(&mut seen[s], true) {
                    todo.push(s);
                }
            }
        }
        Ok(false)
    }

    /// A variable-size `alloca` ([`Self::dynamic_allocas`]): its own place in
    /// the frame while that is enough, or memory that `ret` frees.
    fn dynamic_alloca(
        &mut self,
        dest: LocalRef<'a>,
        ty: &Type<'a>,
        (count_ty, count): (&Type<'a>, &Operand<'a>),
        align: Option<u64>,
        heap: Variable,
    ) -> LResult<()> {
        // (`malloc` aligns to 16 bytes.)
        if *ty != Type::Int(8) || *count_ty != Type::Int(64) || self.align_or_natural(align, ty)? > 16 {
            return unsupported(ReasonKind::DynamicAlloca, "variable-size alloca of something else than bytes");
        }
        let size = self.val(count_ty, count)?;
        let slot = self.b.func.create_stack_slot(DYNAMIC_INLINE_BYTES, 16);
        self.cx.stats.stack_slots += 1;
        let inline = self.b.stack_addr(slot, 0);
        let room = self.b.iconst(FType::I64, i64::from(DYNAMIC_INLINE_BYTES));
        let fits = self.b.icmp(IntCC::Ule, size, room);
        let (large, failed, join) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        let at = self.b.append_block_param(join, FType::I64);
        self.b.brif(fits, join, &[inline], large, &[]);
        self.b.seal_block(large);
        self.b.set_cold(large);
        self.b.switch_to_block(large);
        let p = self.libcall("malloc", &[size], FType::I64);
        self.b.def_var(heap, p);
        self.b.brif(p, join, &[p], failed, &[]);
        self.b.seal_block(failed);
        self.b.seal_block(join);
        self.b.set_cold(failed);
        self.b.switch_to_block(failed);
        self.b.trap(1);
        self.b.switch_to_block(join);
        self.vals.insert(dest, LV::S(at));
        Ok(())
    }

    /// Frees what the variable-size `alloca`s have from `malloc`.
    fn free_dynamic_allocas(&mut self) {
        let mut vars: Vec<Variable> = self.heap.values().copied().collect();
        vars.sort_unstable_by_key(|v| v.0);
        self.free_slots(&vars, false);
    }

    fn free_slots(&mut self, vars: &[Variable], reset: bool) {
        for &var in vars {
            let p = self.b.use_var(var);
            let (free, next) = (self.b.create_block(), self.b.create_block());
            self.b.brif(p, free, &[], next, &[]);
            self.b.seal_block(free);
            self.b.set_cold(free);
            self.b.switch_to_block(free);
            self.libcall_of("free", &[p], &[]);
            self.b.jump(next, &[]);
            self.b.seal_block(next);
            self.b.switch_to_block(next);
            if reset {
                let null = self.b.iconst(FType::I64, 0);
                self.b.def_var(var, null);
            }
        }
    }

    /// `llvm.lifetime.start` / `llvm.lifetime.end` on `ptr`.
    pub fn lifetime(&mut self, start: bool, ptr: &Operand<'a>) {
        if let Operand::Local(l) = ptr
            && let Some(Local::Slot { slot, scoped: true }) = self.locals.get(l)
        {
            self.b.lifetime(if start { LifetimeKind::Start } else { LifetimeKind::End }, *slot);
        }
    }

    /// On AArch64 a load can take a scaled register index or a constant
    /// displacement. Keep the preheader's array base in a register to use
    /// the former, instead of paying for both adds on every iteration.
    /// No address arithmetic moves across a block or a memory operation.
    fn swift_indexed_base(&self, dest: Option<LocalRef<'a>>, next: Option<&Inst<'a>>) -> bool {
        let (Some(base), Some(InstKind::Br { target })) = (dest, next.map(|i| &i.kind)) else { return false };
        if self.cx.target.arch != Arch::AArch64 || self.cx.swift_o0 || self.b.func.opt_size != OptSize::None || !super::is_swift(self.m) {
            return false;
        }
        let Some(&head) = self.labels.get(target) else { return false };
        let Some(InstKind::Phi { incoming, .. }) = self.f.blocks[head].insts.first().map(|i| &i.kind) else { return false };
        let [(_, a), (_, b)] = incoming.as_slice() else { return false };
        let (Some(&a), Some(&b)) = (self.labels.get(a), self.labels.get(b)) else { return false };
        // Only look through a short loop. A missed use merely leaves the
        // normal folded displacement in place.
        let back = if a == self.cur {
            b
        } else if b == self.cur {
            a
        } else {
            return false;
        };
        if head <= self.cur || back < head || back - head > 3 {
            return false;
        }
        self.f.blocks[head..=back].iter().flat_map(|b| &b.insts).take(64).any(|i| {
            matches!(&i.kind, InstKind::GetElementPtr { ptr: Operand::Local(x), indices, .. }
                if *x == base && matches!(indices.as_slice(), [(_, Operand::Local(_))]))
        })
    }

    fn gep(
        &mut self,
        base_ty: &Type<'a>,
        ptr_ty: &Type<'a>,
        ptr: &Operand<'a>,
        indices: &'f [(Type<'a>, Operand<'a>)],
    ) -> LResult<LV> {
        if !ptr_ty.is_ptr() || indices.iter().any(|(t, _)| !t.is_int()) {
            return unsupported(ReasonKind::Type, "getelementptr of a vector of pointers");
        }
        let (mut base, mut off) = self.addr(ptr_ty, ptr)?;
        let mut cur: Type<'a> = base_ty.clone();
        for (k, (ity, idx)) in indices.iter().enumerate() {
            let stride;
            if k == 0 {
                stride = self.cx.layouts.size_of(&cur).map_err(lerr)?;
            } else {
                let next = match &cur {
                    Type::Array(_, e) => Some(e.as_ref().clone()),
                    Type::Vector { elem, scalable: false, .. } => Some(elem.as_ref().clone()),
                    _ => None,
                };
                match next {
                    Some(e) => {
                        stride = self.cx.layouts.size_of(&e).map_err(lerr)?;
                        cur = e;
                    }
                    None => {
                        let named = self.cx.layouts.named_types();
                        let field = match idx {
                            Operand::Const(c) => c.as_i64().and_then(|i| usize::try_from(i).ok()),
                            _ => None,
                        };
                        let children = aggregate_children(&cur, named)?;
                        let Some(i) = field.filter(|&i| i < children.len()) else {
                            return malformed("struct index in getelementptr");
                        };
                        let offs = child_offsets(&mut self.cx.layouts, &cur, children.len())?;
                        off = off.wrapping_add(offs[i] as i64);
                        let next = children[i].clone();
                        cur = next;
                        continue;
                    }
                }
            }
            let Type::Int(bits) = ity else { unreachable!("checked above") };
            if let Operand::Const(c) = idx {
                match consts::fold(&mut self.cx.layouts, ity, c)? {
                    SV::Bits(b) => {
                        let i = consts::sext(b, *bits) as i64;
                        off = off.wrapping_add(i.wrapping_mul(stride as i64));
                        continue;
                    }
                    _ => return unsupported(ReasonKind::ConstantExpr, "address as a getelementptr index"),
                }
            }
            if stride == 0 {
                continue;
            }
            let i = self.val(ity, idx)?;
            let i = self.sx(i, *bits);
            let i = self.b.int_cast(i, FType::I64, true);
            let i = self.b.imul_imm(i, stride as i64);
            base = self.b.iadd(base, i);
        }
        Ok(if off == 0 { LV::S(base) } else { LV::Ptr(base, off) })
    }

    // ----------------------------------------------------------- aggregates

    /// First leaf, leaf count and type of the member `indices` of `ty`.
    fn member(&mut self, ty: &Type<'a>, indices: &[u32]) -> LResult<(usize, usize, Type<'a>)> {
        let mut cur = ty.clone();
        let mut start = 0;
        for &i in indices {
            let named = self.cx.layouts.named_types();
            let next = {
                let children = aggregate_children(&cur, named)?;
                let Some(next) = children.get(i as usize) else { return malformed("aggregate index out of range") };
                for c in &children[..i as usize] {
                    start += leaf_count(&mut self.cx.layouts, c)?;
                }
                (*next).clone()
            };
            cur = next;
        }
        let n = leaf_count(&mut self.cx.layouts, &cur)?;
        Ok((start, n, cur))
    }

    fn extract_value(&mut self, agg_ty: &Type<'a>, agg: &Operand<'a>, indices: &[u32]) -> LResult<LV> {
        let lv = self.operand(agg_ty, agg)?;
        if let LV::Snapshot(src, index) = lv {
            return self.snapshot_extract(agg_ty, (src, index), indices);
        }
        let vs = self.scalars(lv)?;
        let (start, n, ty) = self.member(agg_ty, indices)?;
        let Some(part) = vs.get(start..start + n) else { return malformed("extractvalue of a mismatched value") };
        Ok(if sc_of(&ty)?.is_some() { LV::S(part[0]) } else { LV::Agg(part.into()) })
    }

    fn insert_value(
        &mut self,
        agg_ty: &Type<'a>,
        agg: &Operand<'a>,
        elem_ty: &Type<'a>,
        elem: &Operand<'a>,
        indices: &[u32],
    ) -> LResult<LV> {
        let lv = self.operand(agg_ty, agg)?;
        if let LV::Snapshot(src, index) = lv {
            return self.snapshot_insert(agg_ty, (src, index), indices, elem_ty, elem);
        }
        let mut vs = self.scalars(lv)?;
        let (start, n, _) = self.member(agg_ty, indices)?;
        let e = self.operand(elem_ty, elem)?;
        let e = self.scalars(e)?;
        if e.len() != n || start + n > vs.len() {
            return malformed("insertvalue of a mismatched value");
        }
        vs[start..start + n].copy_from_slice(&e);
        Ok(LV::Agg(vs.into()))
    }

    // --------------------------------------------------------- control flow

    /// Arguments for the edge from the current block to `target`.
    pub(super) fn edge(&mut self, target: LocalRef<'a>) -> LResult<(Block, Vec<Value>)> {
        let t = self.label(target)?;
        let block = self.block(t)?;
        let mut args = Vec::new();
        for k in 0..self.phis[t].len() {
            let phi = &self.phis[t][k];
            let ty = phi.ty;
            let Ok(i) = phi.incoming.binary_search_by_key(&self.cur, |(p, _)| *p) else {
                return malformed("phi without a value for a predecessor");
            };
            let op = phi.incoming[i].1;
            match self.operand(ty, op)? {
                LV::Mask { m, lanes } => args.push(self.mask_bits(m, lanes)),
                lv => args.extend(self.scalars(lv)?),
            }
        }
        Ok((block, args))
    }

    fn switch(&mut self, ty: &Type<'a>, val: &Operand<'a>, default: LocalRef<'a>, cases: &[(Constant<'a>, LocalRef<'a>)]) -> LResult<()> {
        let Sc::Int(bits) = scalar_of(ty)? else { return malformed("switch on a non-integer") };
        let v = self.val(ty, val)?;
        let mut arms = Vec::with_capacity(cases.len());
        for (c, t) in cases {
            let SV::Bits(b) = consts::fold(&mut self.cx.layouts, ty, c)? else { return malformed("switch case is an address") };
            arms.push((b, *t));
        }
        if bits > 64 {
            // Forge switches on at most 64 bits: a chain of compares.
            for (c, t) in arms {
                let (block, args) = self.edge(t)?;
                let k = self.int_const(FType::I128, c);
                let eq = self.b.icmp(IntCC::Eq, v, k);
                let next = self.b.create_block();
                self.b.brif(eq, block, &args, next, &[]);
                self.b.seal_block(next);
                self.b.switch_to_block(next);
            }
            let (block, args) = self.edge(default)?;
            self.b.jump(block, &args);
            return Ok(());
        }
        let (db, dargs) = self.edge(default)?;
        if arms.is_empty() {
            self.b.jump(db, &dargs);
            return Ok(());
        }
        let default = self.b.func.block_call(db, &dargs);
        let mut out: Vec<(u64, BlockCall)> = Vec::with_capacity(arms.len());
        for (c, t) in arms {
            let (block, args) = self.edge(t)?;
            let call = self.b.func.block_call(block, &args);
            out.push((c as u64, call));
        }
        let table = self.b.func.create_switch(SwitchData { cases: out, default });
        self.b.ins(InstData::Switch { arg: v, table }, &[]);
        Ok(())
    }

    /// `indirectbr`: a `switch` on the number of the block
    /// ([`super::LowerOptions::indirect_branches`]), or on the index it was
    /// loaded with from a table of addresses.
    fn indirect_br(&mut self, kind: &InstKind<'a>, addr_ty: &Type<'a>, addr: &Operand<'a>) -> LResult<()> {
        let targets = self.successors(kind)?;
        let mut arms: Vec<(u64, LocalRef<'a>)> = Vec::with_capacity(targets.len());
        let arg = match self.address_table(addr)? {
            Some((idx_ty, idx, blocks)) => {
                // (An index past the table, or a block that is not listed, is
                // undefined behavior.)
                arms.extend((0u64..).zip(blocks).filter(|(_, l)| targets.contains(l)));
                self.val(idx_ty, idx)?
            }
            None => {
                for &l in &targets {
                    match self.cx.layouts.block_numbers.get(&(self.f.name, l)) {
                        Some(&n) => arms.push((n, l)),
                        None => return malformed("indirectbr to the entry block"),
                    }
                }
                self.val(addr_ty, addr)?
            }
        };
        let mut cases = Vec::with_capacity(arms.len());
        for (n, l) in arms {
            let (block, args) = self.edge(l)?;
            cases.push((n, self.b.func.block_call(block, &args)));
        }
        let nowhere = self.b.create_block();
        let default = self.b.func.block_call(nowhere, &[]);
        let table = self.b.func.create_switch(SwitchData { cases, default });
        self.b.ins(InstData::Switch { arg, table }, &[]);
        self.b.seal_block(nowhere);
        self.b.switch_to_block(nowhere);
        self.b.set_cold(nowhere);
        self.b.trap(1);
        Ok(())
    }

    /// The index and the blocks of the constant table of block addresses that
    /// `addr` is loaded from, if it is (`@__jmptab_N` in Zig's modules).
    #[allow(clippy::type_complexity)]
    fn address_table(&self, addr: &Operand<'a>) -> LResult<Option<(&'f Type<'a>, &'f Operand<'a>, Vec<LocalRef<'a>>)>> {
        let (m, f) = (self.m, self.f);
        let def = |op: &Operand<'a>| match op {
            Operand::Local(l) => f.blocks.iter().flat_map(|b| &b.insts).find(|i| i.dest == Some(*l)).map(|i| &i.kind),
            _ => None,
        };
        let Some(InstKind::Load { ptr, volatile: false, atomic: None, .. }) = def(addr) else { return Ok(None) };
        let Some(InstKind::GetElementPtr { base_ty, ptr: Operand::Const(Constant::Global(g)), indices, .. }) = def(ptr) else {
            return Ok(None);
        };
        let Some(table) = m.globals.iter().find(|t| t.name == *g && t.is_constant) else { return Ok(None) };
        let (Type::Array(_, elem), Some(Constant::Array(blocks))) = (&table.ty, &table.initializer) else { return Ok(None) };
        if **elem != Type::Ptr(0) {
            return Ok(None);
        }
        // `[8 x i8]` is how LLVM writes "a step of eight bytes".
        let step = |ty: &Type<'a>| *ty == Type::Ptr(0) || matches!(ty, Type::Array(8, e) if **e == Type::Int(8));
        let (ty, idx) = match &indices[..] {
            [(ty, idx)] if step(base_ty) => (ty, idx),
            [(Type::Int(_), Operand::Const(zero)), (ty, idx)] if *base_ty == table.ty && zero.as_i64() == Some(0) => (ty, idx),
            _ => return Ok(None),
        };
        if *ty != Type::Int(64) {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(blocks.len());
        for (_, b) in blocks {
            match b {
                Constant::BlockAddress { func, block } if *func == f.name => out.push(*block),
                _ => return Ok(None),
            }
        }
        Ok(Some((ty, idx, out)))
    }

    /// Ends the block with a trap; what follows it is unreachable.
    pub fn trap_here(&mut self, code: u16) {
        if let Some(b) = self.b.current_block() {
            self.b.set_cold(b);
        }
        self.b.trap(code);
        let dead = self.b.create_block();
        self.b.seal_block(dead);
        self.b.switch_to_block(dead);
    }

    // ---------------------------------------------------------------- calls

    fn call(&mut self, inst: &'f Inst<'a>, next: Option<&Inst<'a>>) -> LResult<()> {
        let InstKind::Call { tail, cconv, ret_attrs, ret_ty, fn_ty, callee, args, forwards_varargs, fn_attrs, attr_groups, operand_bundles, attached_call, .. } = &inst.kind
        else {
            unreachable!("caller matched a call")
        };
        match tail {
            TailCallKind::MustTail if *forwards_varargs => {
                return unsupported(ReasonKind::MustTail, "musttail call that forwards variadic arguments");
            }
            // Swift's `async` functions need these: their callee is not part
            // of the stack, so neither is a chain of any length.
            TailCallKind::MustTail if *cconv == CallConv::SwiftTail && self.f.cconv == CallConv::SwiftTail => {
                if !matches!(next.map(|n| &n.kind), Some(InstKind::Ret { value: None })) {
                    return malformed("musttail call without a ret after it");
                }
            }
            TailCallKind::MustTail => return unsupported(ReasonKind::MustTail, "musttail call"),
            TailCallKind::NoTail if *cconv == CallConv::Fast => {}
            // Variadic calls are never eligible for a tail call.
            TailCallKind::NoTail if !matches!(fn_ty, Some(Type::Func { varargs: true, .. })) => {
                return unsupported(ReasonKind::MustTail, "notail call");
            }
            TailCallKind::NoTail => {}
            TailCallKind::Tail | TailCallKind::None => {}
        }
        let must_tail = *tail == TailCallKind::MustTail;
        let fn_ty = fn_ty.as_ref();
        let site = CallSite { must_tail, cconv: *cconv, ret_attrs, ret_ty, fn_ty, callee, args, fn_attrs, attr_groups, operand_bundles, attached_call: *attached_call };
        self.call_site(&site, inst.dest, next, None)?;
        if *tail == TailCallKind::NoTail && *cconv == CallConv::Fast {
            // A side effect between the call and the return keeps the
            // return address of error-tracing calls. Both native backends
            // discard the relaxed fence after matching tail calls.
            self.b.fence(forge_ir::AtomicOrdering::Relaxed);
        }
        Ok(())
    }

    /// `invoke`: a call and the edges after it.
    fn invoke(&mut self, inst: &'f Inst<'a>) -> LResult<()> {
        let InstKind::Invoke { cconv, ret_attrs, ret_ty, fn_ty, callee, args, fn_attrs, attr_groups, normal_dest, unwind_dest, operand_bundles, attached_call } =
            &inst.kind
        else {
            unreachable!("caller matched an invoke")
        };
        let fn_ty = fn_ty.as_ref();
        let site = CallSite { must_tail: false, cconv: *cconv, ret_attrs, ret_ty, fn_ty, callee, args, fn_attrs, attr_groups, operand_bundles, attached_call: *attached_call };
        let edges = if self.invoke_unwinds(callee, fn_attrs, attr_groups) {
            let n = self.label(*normal_dest)?;
            let normal = if self.phis[n].is_empty() { Some(self.block(n)?) } else { None };
            Some(Edges { normal, unwind: self.unwind_edge(*unwind_dest)? })
        } else {
            None
        };
        self.call_site(&site, inst.dest, None, edges)?;
        if !self.b.is_filled() {
            let (block, args) = self.edge(*normal_dest)?;
            self.b.jump(block, &args);
        }
        Ok(())
    }

    /// Lowers a call. With `edges`, the instruction that ends its block comes
    /// right after it, and the current block is then the one it goes on in: a
    /// filled one if that is the normal destination.
    fn call_site(&mut self, site: &CallSite<'f, 'a>, dest: Option<LocalRef<'a>>, next: Option<&Inst<'a>>, edges: Option<Edges>) -> LResult<()> {
        let &CallSite { ret_ty, callee, args, fn_attrs, attr_groups, operand_bundles, .. } = site;
        for a in self.cx.attrs(fn_attrs, attr_groups) {
            if let Some(k) = saved_registers_attr(a) {
                return unsupported(ReasonKind::AbiAttribute, format!("\"{k}\" call"));
            }
            match a {
                Attr::ReturnsTwice => return unsupported(ReasonKind::ReturnsTwice, "returns_twice call"),
                Attr::StrictFp => return unsupported(ReasonKind::StrictFp, "strictfp call"),
                Attr::Other("nobuiltin") => return unsupported(ReasonKind::NoBuiltins, "nobuiltin call"),
                Attr::StringFlag(s) if s.starts_with("no-builtin") => return unsupported(ReasonKind::NoBuiltins, format!("\"{s}\" call")),
                Attr::KeyValue("trap-func-name", _) => return unsupported(ReasonKind::Other, "\"trap-func-name\""),
                _ => {}
            }
        }
        let global = match callee {
            Callee::InlineAsm(a) => {
                if !operand_bundles.is_empty() {
                    return unsupported(ReasonKind::OperandBundle, "operand bundle on inline assembly");
                }
                let lv = asm::lower(self, a, ret_ty, args)?;
                if let Some(lv) = lv {
                    self.define(dest, lv);
                }
                return Ok(());
            }
            Callee::Global(g) => Some(*g),
            Callee::Local(_) => None,
            Callee::Const(c) => match consts::fold(&mut self.cx.layouts, &Type::Ptr(0), c)? {
                SV::Addr { g, off: 0 } => Some(g),
                _ => None,
            },
        };
        let gsym = match &global {
            Some(g) => match self.cx.globals.get(g) {
                Some(s) => Some(*s),
                // Intrinsics need no declaration, as for LLVM: `split` calls
                // some the module does not have.
                None if matches!(g, GlobalRef::Named(n) if n.starts_with("llvm.")) => None,
                None => return malformed(format!("call to undefined function {g:?}")),
            },
            None => None,
        };
        if matches!(gsym, Some(GSym::Intrinsic { .. })) || (gsym.is_none() && global.is_some()) {
            let Some(GlobalRef::Named(name)) = global else { return malformed("numbered intrinsic") };
            if !operand_bundles.is_empty() && name != "llvm.assume" {
                return unsupported(ReasonKind::OperandBundle, format!("operand bundle on @{name}"));
            }
            if name == "llvm.swift.async.context.addr" {
                if !self.f.params.iter().any(|p| p.attrs.iter().any(|a| matches!(a, Attr::Other("swiftasync")))) {
                    return unsupported(ReasonKind::Intrinsic, "llvm.swift.async.context.addr in a function without a context");
                }
                if let Some(dest) = dest {
                    self.locals.insert(dest, Local::AsyncContext);
                }
                return Ok(());
            }
            let lv = intrinsics::lower(self, name, ret_ty, args, next)?;
            if let Some(lv) = lv {
                self.define(dest, lv);
            }
            return Ok(());
        }
        let runtime = match *operand_bundles {
            [ast::ATTACHED_CALL] => Some(self.attached_call(site)?),
            _ => None,
        };
        if let Some(b) = operand_bundles.first().filter(|_| runtime.is_none()) {
            let kind = if *b == "kcfi" { ReasonKind::Kcfi } else { ReasonKind::OperandBundle };
            return unsupported(kind, format!("operand bundle \"{b}\""));
        }
        if let Some(GSym::Func { ast, .. }) = gsym {
            let callee = &self.m.functions[ast];
            let twice = self.cx.attrs(&callee.fn_attrs, &callee.attr_groups).any(|a| matches!(a, Attr::ReturnsTwice));
            let name = callee.name.as_name().map(decode_name).unwrap_or_default();
            if twice || returns_twice_name(&name) {
                return unsupported(ReasonKind::ReturnsTwice, format!("call to {name}"));
            }
            if let Some(k) = self.cx.attrs(&callee.fn_attrs, &callee.attr_groups).find_map(saved_registers_attr) {
                return unsupported(ReasonKind::AbiAttribute, format!("call to \"{k}\" {name}"));
            }
        }
        if self.cx.target.optimized_clang
            && matches!(callee, Callee::Global(GlobalRef::Named("strcmp")))
            && let Some(GSym::Func { id, ast }) = gsym
            && self.cx.out.decls.func(id).linkage == forge_ir::Linkage::Import
            && edges.is_none() && next.is_some() && operand_bundles.is_empty()
            && let Some(dest) = dest
            && self.short_strcmp(&self.m.functions[ast], site, dest)?
        {
            return Ok(());
        }
        // (What follows the call is in a block of its own then.)
        let edges = edges.map(|e| Edges { normal: e.normal.filter(|_| runtime.is_none()), ..e });
        let mut lv = self.plain_call(site, global, gsym, edges)?;
        if let Some(runtime) = runtime {
            let Some(LV::S(object)) = lv else { return malformed("attached call without an object") };
            lv = Some(LV::S(self.libcall(runtime, &[object], FType::I64)));
        }
        if let Some(lv) = lv {
            self.define(dest, lv);
        }
        Ok(())
    }

    /// The function of the Objective-C runtime to call right after `site`, on
    /// the object it returns.
    ///
    /// The two go together: the callee looks at what its caller does with the
    /// object (`mov x29, x29` at its return address on arm64, which the code
    /// generator puts there), and then leaves it out of the autorelease pool.
    /// `objc_claimAutoreleasedReturnValue` needs no marker. Nothing may come
    /// between the two calls that could call the runtime; if anything else
    /// does, the object goes through the pool, which is only slower.
    fn attached_call(&self, site: &CallSite<'f, 'a>) -> LResult<&'static str> {
        let target = &self.cx.target;
        let name = match site.attached_call {
            Some(GlobalRef::Named(n)) => decode_name(n),
            _ => return malformed("attached call without a function"),
        };
        if !target.macho() || !matches!(site.ret_ty, Type::Ptr(0)) {
            return unsupported(ReasonKind::OperandBundle, format!("attached call of @{name}"));
        }
        match name.strip_prefix("llvm.").unwrap_or(&name) {
            "objc.retainAutoreleasedReturnValue" | "objc_retainAutoreleasedReturnValue" if target.has_claim_autoreleased() => {
                Ok("objc_claimAutoreleasedReturnValue")
            }
            "objc.retainAutoreleasedReturnValue" | "objc_retainAutoreleasedReturnValue" => Ok("objc_retainAutoreleasedReturnValue"),
            "objc.claimAutoreleasedReturnValue" | "objc_claimAutoreleasedReturnValue" => Ok("objc_claimAutoreleasedReturnValue"),
            "objc.unsafeClaimAutoreleasedReturnValue" | "objc_unsafeClaimAutoreleasedReturnValue" => {
                Ok("objc_unsafeClaimAutoreleasedReturnValue")
            }
            _ => unsupported(ReasonKind::OperandBundle, format!("attached call of @{name}")),
        }
    }

    /// Avoid the runtime call for nil optional fields and the standard
    /// library's immortal empty array. Test the actual value at a join:
    /// a nonempty array still needs its release in the original order.
    fn release_guard(&mut self, child: LocalRef<'a>, value: Value) -> Option<Value> {
        if self.cx.swift_o0
            || self.cx.target.arch != Arch::AArch64
            || !self.cx.target.macho()
            || self.b.func.opt_size != OptSize::None
            || self.f.cconv != CallConv::Swift
            || !super::is_swift(self.m)
        {
            return None;
        }
        let block = &self.f.blocks[self.cur];
        if self.f.blocks.len() == 1 {
            // Swift represents a stored optional class reference as an integer.
            let definition = |value| block.insts.iter().find(|i| i.dest == Some(value)).map(|i| &i.kind);
            let field = matches!(definition(child), Some(InstKind::Cast {
                op: ast::CastOp::IntToPtr, from_ty: Type::Int(64), val: Operand::Local(bits), ..
            }) if matches!(definition(*bits), Some(InstKind::Load { .. })));
            let dealloc = |i: &Inst<'_>| matches!(i.kind, InstKind::Call { callee: Callee::Global(GlobalRef::Named("swift_deallocClassInstance")), .. });
            return (field && block.insts.iter().any(dealloc)).then(|| self.b.icmp_imm(IntCC::Ne, value, 0));
        }

        // A collection built lazily inside a loop often has several
        // early exits carrying the singleton. Avoid adding a comparison
        // when there is little evidence that the array stays empty.
        let inst = block.insts.iter().take_while(|i| matches!(i.kind, InstKind::Phi { .. })).find(|i| i.dest == Some(child))?;
        let InstKind::Phi { ty: Type::Ptr(0), incoming } = &inst.kind else { return None };
        let empty = GlobalRef::Named("_swiftEmptyArrayStorage");
        let count = incoming.iter().filter(|(v, _)| matches!(v, Operand::Const(Constant::Global(g)) if *g == empty)).count();
        if count < 2 || count * 2 < incoming.len() {
            return None;
        }
        let GSym::Data { id, tls: false, off: 0 } = *self.cx.globals.get(&empty)? else { return None };
        if self.cx.out.decls.data(id).linkage != forge_ir::Linkage::Import {
            return None;
        }
        let storage = self.b.symbol_addr(Symbol::Data(id), 0);
        Some(self.b.icmp(IntCC::Ne, value, storage))
    }

    /// Swift's frozen Character contains a String. In a character loop we
    /// can build its one-byte representation locally for an interior ASCII
    /// scalar. Do not rely on the cached stride alone for segmentation.
    fn swift_character(&mut self, callee: FuncId, [index, bits, object]: [Value; 3]) -> LV {
        let b = &mut self.b;
        let inspect = b.create_block();
        let fallback = b.create_block();
        let join = b.create_block();
        let lo = b.append_block_param(join, FType::I64);
        let hi = b.append_block_param(join, FType::PTR);

        // StringIndex.swift: offset in the high 48 bits. Require the exact
        // aligned UTF-8 index with a stride of one, no transcoded offset.
        let shift = b.iconst(FType::I64, 16);
        let offset = b.ushr(index, shift);
        let low = b.band_imm(index, 0xffff);
        let aligned = b.icmp_imm(IntCC::Eq, low, 0x107);

        // StringObject.swift: large undiscriminated object, tail-allocated
        // UTF-8, count in the low 48 bits. Check the successor too. Neither
        // offset+1 nor count can overflow a 64-bit register.
        let tag = b.band_imm(object, 0xf000_0000_0000_0000u64 as i64);
        let native = b.icmp_imm(IntCC::Eq, tag, 0);
        let tail = b.band_imm(bits, 1 << 60);
        let contiguous = b.icmp_imm(IntCC::Ne, tail, 0);
        let count = b.band_imm(bits, 0xffff_ffff_ffff);
        let second = b.iadd_imm(offset, 1);
        let inside = b.icmp(IntCC::Ult, second, count);
        let readable = b.band(native, contiguous);
        let valid = b.band(aligned, inside);
        let check = b.band(readable, valid);
        b.brif(check, inspect, &[], fallback, &[]);

        // The native bias is 32 on 64-bit Apple targets. Two ASCII bytes
        // always have a grapheme break between them except for CR LF.
        // Leave CR and all non-ASCII cases to the standard library.
        b.seal_block(inspect);
        b.switch_to_block(inspect);
        let addr = b.iadd(object, offset);
        let bytes = b.load(FType::I16, MemFlags::default(), addr, 32);
        let top = b.band_imm(bytes, 0x8080);
        let ascii = b.icmp_imm(IntCC::Eq, top, 0);
        let head = b.band_imm(bytes, 0xff);
        let not_cr = b.icmp_imm(IntCC::Ne, head, 13);
        let single = b.band(ascii, not_cr);
        let byte = b.unary(forge_ir::UnaryOp::Uext, FType::I64, head);
        let small = b.iconst(FType::PTR, 0xe100_0000_0000_0000u64 as i64);
        b.brif(single, join, &[byte, small], fallback, &[]);

        b.seal_block(fallback);
        b.switch_to_block(fallback);
        let call = b.call(callee, &[index, bits, object], &[FType::I64, FType::PTR]);
        b.jump(join, &[b.func.result(call, 0), b.func.result(call, 1)]);
        b.seal_block(join);
        b.switch_to_block(join);
        LV::Agg(Rc::from([lo, hi]))
    }

    fn plain_call(&mut self, site: &CallSite<'f, 'a>, global: Option<GlobalRef<'a>>, gsym: Option<GSym>, edges: Option<Edges>) -> LResult<Option<LV>> {
        let &CallSite { must_tail, cconv, ret_attrs, ret_ty, fn_ty, callee, args, .. } = site;
        if !must_tail && cconv == CallConv::SwiftTail {
            return unsupported(ReasonKind::CallingConvention, "call of a swifttailcc function that is not musttail");
        }
        let (fixed, variadic) = match fn_ty {
            Some(Type::Func { params, varargs, .. }) => (params.len(), *varargs),
            _ => (args.len(), false),
        };
        if args.len() < fixed || (!variadic && args.len() != fixed) {
            return malformed("call with the wrong number of arguments");
        }
        let params: Vec<ParamIn<'_, '_>> = args.iter().map(|a| ParamIn { ty: &a.ty, attrs: &a.attrs }).collect();
        // A direct call to a function of this module that only it calls.
        let local = match gsym {
            Some(GSym::Func { id, ast }) if matches!(callee, Callee::Global(_)) => {
                self.cx.out.decls.func(id).linkage == forge_ir::Linkage::Local && !self.m.functions[ast].is_declaration
            }
            _ => false,
        };
        let site = abi::lower_sig_of(&mut self.cx.layouts, &self.cx.target, ret_ty, ret_attrs, &params, fixed, variadic, cconv, local)?;

        let target = match callee {
            Callee::Local(l) => Some(self.val(&Type::Ptr(0), &Operand::Local(*l))?),
            Callee::Const(c) if global.is_none() => Some(self.val(&Type::Ptr(0), &Operand::Const(c.clone()))?),
            _ => None,
        };
        let mut vs = Vec::with_capacity(site.sig.params.len());
        let mut error = None;
        for (a, pa) in args.iter().zip(&site.params) {
            if site.sig.params[pa.start].purpose == ArgPurpose::SwiftError {
                let Operand::Local(l) = &a.val else { return malformed("swifterror argument") };
                let Some(Local::Var(var)) = self.locals.get(l).copied() else { return malformed("swifterror argument") };
                vs.push(self.b.use_var(var));
                error = Some(var);
                continue;
            }
            let lv = self.operand(&a.ty, &a.val)?;
            if let (LV::Mask { m, lanes }, [Sc::Mask { .. }]) = (&lv, pa.leaves.as_slice()) {
                vs.push(if site.sig.params[pa.start].ty == FType::V128 { self.mask_lanes(*m, *lanes, Elem::I8) } else { self.mask_bits(*m, *lanes) });
                continue;
            }
            let leaves = self.scalars(lv)?;
            if pa.scalar
                && pa.leaves.len() > 1
                && let [v] = leaves[..]
            {
                self.split_scalar(v, &mut vs);
                continue;
            }
            if leaves.len() != pa.leaves.len() {
                return malformed("argument does not match its type");
            }
            let sext = pa.scalar && pa.ext == ArgExt::Sext;
            for (k, (v, sc)) in leaves.into_iter().zip(&pa.leaves).enumerate() {
                let v = match sc {
                    Sc::Int(bits) if sext => self.sx(v, *bits),
                    Sc::Int(bits) if !pa.scalar || pa.ext == ArgExt::None => self.unmasked(v, *bits),
                    _ => v,
                };
                vs.push(self.b.int_cast(v, site.sig.params[pa.start + k].ty, sext));
            }
        }
        if must_tail {
            // Nothing runs after the call. (What it passes is already here.)
            self.free_dynamic_allocas();
            self.after_tail_call = true;
        }
        // A direct call needs the callee's own signature; the anonymous
        // arguments of a variadic call then carry no ABI information beyond
        // their type.
        let nfixed = site.sig.variadic_from.map_or(site.sig.params.len(), usize::from);
        let mut direct = None;
        if let Some(GSym::Func { id, .. }) = gsym {
            let decl = &self.cx.out.decls.funcs[id.index()].sig;
            let same = decl.call_conv == site.sig.call_conv
                && decl.returns == site.sig.returns
                && decl.variadic_from == site.sig.variadic_from
                && decl.params.len() == nfixed
                && decl.params[..] == site.sig.params[..nfixed];
            let plain = site.sig.params[nfixed..].iter().all(|p| p.purpose == ArgPurpose::Normal && p.ty != FType::I128);
            if same && plain {
                direct = Some(self.cx.inline_copies.get(&id).copied().unwrap_or(id));
            }
        }
        if let Callee::Global(GlobalRef::Named("$sSSySJSS5IndexVcig")) = callee
            && let Some(id) = direct
            && let Some(GSym::Func { ast, .. }) = gsym
            && self.m.functions[ast].is_declaration
            && self.cx.out.decls.func(id).linkage == forge_ir::Linkage::Import
            && !self.cx.swift_o0
            && self.cx.target.arch == Arch::AArch64
            && self.cx.target.macho()
            && self.b.func.opt_size == OptSize::None
            && self.f.cconv == CallConv::Swift
            && self.m.module_flags.iter().any(|f| f.key == "Swift Version" && f.int_value() == Some(7))
            && !must_tail
            && !variadic
            && edges.is_none()
            && error.is_none()
            && cconv == CallConv::Swift
            && let Type::Struct { packed: false, fields } = ret_ty
            && matches!(fields[..], [Type::Int(64), Type::Ptr(0)])
            && let [
                CallArg { ty: Type::Int(64), val: Operand::Local(i), .. },
                CallArg { ty: Type::Int(64), .. },
                CallArg { ty: Type::Ptr(0), .. },
            ] = args
            && site.sig.params.iter().all(|p| p.purpose == ArgPurpose::Normal)
            && let [index, bits, object] = vs[..]
            // Only expand a lookup at a join, where a walk of the string
            // can amortize the extra checks. Keep one-off lookups small.
            && self.f.blocks[self.cur].insts.iter().take_while(|i| matches!(i.kind, InstKind::Phi { .. })).any(|inst| inst.dest == Some(*i))
        {
            return Ok(Some(self.swift_character(id, [index, bits, object])));
        }
        if let Callee::Global(GlobalRef::Named("swift_release")) = callee
            && let Some(id) = direct
            && let Some(GSym::Func { ast, .. }) = gsym
            && self.m.functions[ast].is_declaration
            && !must_tail
            && !variadic
            && edges.is_none()
            && error.is_none()
            && cconv == CallConv::C
            && ret_ty.is_void()
            && let [CallArg { ty: Type::Ptr(0), val: Operand::Local(child), .. }] = args
            && let [value] = vs[..]
            && self.cx.out.decls.func(id).linkage == forge_ir::Linkage::Import
            && let Some(present) = self.release_guard(*child, value)
        {
            let yes = self.b.create_block();
            let after = self.b.create_block();
            self.b.brif(present, yes, &[], after, &[]);
            self.b.seal_block(yes);
            self.b.switch_to_block(yes);
            self.b.call(id, &vs, &[]);
            self.b.jump(after, &[]);
            self.b.seal_block(after);
            self.b.switch_to_block(after);
            return Ok(None);
        }
        let call = match direct {
            Some(id) => {
                let rets: Vec<FType> = site.sig.returns.iter().map(|r| r.ty).collect();
                self.b.call(id, &vs, &rets)
            }
            None => {
                let target = match (target, &global) {
                    (Some(t), _) => t,
                    (None, Some(g)) => {
                        let lv = self.global_addr(g, 0)?;
                        self.single(lv)?
                    }
                    (None, None) => return malformed("call without a callee"),
                };
                let sig = self.b.func.import_signature(site.sig.clone());
                self.b.call_indirect(sig, target, &vs)
            }
        };
        if let Some(var) = error {
            if edges.is_some() {
                return unsupported(ReasonKind::AbiAttribute, "swifterror argument of an invoke");
            }
            let v = self.b.func.result(call, site.ret.len());
            self.b.def_var(var, v);
        }
        if let Some(Edges { normal, unwind }) = edges {
            // Nothing between the call and its `invoke`: what the results
            // still need comes in a block of its own.
            let zext = site.ret_scalar && site.ret_ext == ArgExt::Zext;
            let plain = !(site.ret_scalar && site.ret.len() > 1) && !site.ret.iter().any(|sc| sc.is_odd_int() && !zext);
            let own = match normal.filter(|_| plain) {
                Some(_) => None,
                None => Some(self.b.create_block()),
            };
            let normal = BlockCall { block: own.or(normal).expect("one of the two"), args: forge_ir::ValueList::EMPTY };
            self.b.ins(unwind.terminator(normal), &[]);
            if let Some(own) = own {
                self.b.seal_block(own);
                self.b.switch_to_block(own);
            }
        }
        if site.ret.is_empty() {
            return Ok(if ret_ty.is_void() { None } else { Some(LV::Agg(Rc::from([]))) });
        }
        if let [Sc::Mask { lanes }] = site.ret[..] {
            return Ok(Some(LV::Mask { m: Mask::Bits(self.b.func.result(call, 0)), lanes }));
        }
        let mut rs = Vec::with_capacity(site.ret.len());
        for (k, sc) in site.ret.iter().enumerate() {
            let v = self.b.func.result(call, k);
            let zext = site.ret_scalar && site.ret_ext == ArgExt::Zext;
            rs.push(self.incoming(v, *sc, zext));
        }
        Ok(Some(if site.ret_scalar { LV::S(self.join_scalar(&rs)) } else { LV::Agg(rs.into()) }))
    }

    /// Emits one of the backends' pseudo-ops, a call to an import.
    pub fn pseudo_call(&mut self, symbol: &str, args: &[Value], rets: &[FType]) -> forge_ir::Inst {
        let params: Vec<FType> = args.iter().map(|&v| self.b.ty(v)).collect();
        let id = self.cx.import(symbol, forge_ir::Signature::new(&params, rets));
        self.b.call(id, args, rets)
    }

    /// [`Self::pseudo_call`] with one result.
    pub fn pseudo(&mut self, symbol: &str, args: &[Value], ret: FType) -> Value {
        let call = self.pseudo_call(symbol, args, &[ret]);
        self.b.func.result(call, 0)
    }

    /// Calls a C library function with scalar arguments.
    pub fn libcall(&mut self, name: &str, args: &[Value], ret: FType) -> Value {
        let call = self.libcall_of(name, args, &[ret]);
        self.b.func.result(call, 0)
    }

    /// [`Self::libcall`] with any results.
    pub fn libcall_of(&mut self, name: &str, args: &[Value], rets: &[FType]) -> forge_ir::Inst {
        let params: Vec<FType> = args.iter().map(|&v| self.b.ty(v)).collect();
        let sig = forge_ir::Signature::new(&params, rets);
        let id = self.cx.import(name, sig.clone());
        if self.cx.out.decls.funcs[id.index()].sig == sig {
            self.b.call(id, args, rets)
        } else {
            // The module declares the name with another prototype.
            let target = self.b.symbol_addr(Symbol::Func(id), 0);
            let sig = self.b.func.import_signature(sig);
            self.b.call_indirect(sig, target, args)
        }
    }

    fn ret(&mut self, value: Option<&(Type<'a>, Operand<'a>)>) -> LResult<()> {
        let Some((ty, op)) = value else {
            if !self.abi.ret.is_empty() {
                return malformed("ret void in a function that returns a value");
            }
            return self.ret_values(Vec::new());
        };
        let lv = self.operand(ty, op)?;
        if let (LV::Mask { m, lanes }, [Sc::Mask { .. }]) = (&lv, self.abi.ret.as_slice()) {
            let bits = self.mask_bits(*m, *lanes);
            return self.ret_values(vec![bits]);
        }
        let mut vs = self.scalars(lv)?;
        if self.abi.ret_scalar
            && self.abi.ret.len() > 1
            && let [v] = vs[..]
        {
            vs.clear();
            self.split_scalar(v, &mut vs);
        }
        if *ty != self.f.ret_ty || vs.len() != self.abi.ret.len() {
            return malformed("returned value does not match the function type");
        }
        if self.abi.ret_scalar
            && self.abi.ret_ext == ArgExt::Sext
            && let Sc::Int(bits) = self.abi.ret[0]
        {
            vs[0] = self.sx(vs[0], bits);
        }
        self.ret_values(vs)
    }

    /// `ret` of `vs` and the function's Swift error, if it has one.
    fn ret_values(&mut self, mut vs: Vec<Value>) -> LResult<()> {
        if !std::mem::take(&mut self.after_tail_call) {
            self.free_dynamic_allocas();
        }
        if let Some(var) = self.swift_error {
            vs.push(self.b.use_var(var));
        }
        self.b.ret(&vs);
        Ok(())
    }

    fn va_arg(&mut self, list_ty: &Type<'a>, list: &Operand<'a>, ty: &Type<'a>) -> LResult<LV> {
        if self.cx.target.va_list() != VaListKind::Pointer || self.cx.target.arch != Arch::AArch64 {
            return unsupported(ReasonKind::VaArg, "va_arg instruction on this target");
        }
        let sc = match sc_of(ty)? {
            Some(sc @ (Sc::Int(_) | Sc::Ptr | Sc::Double)) => sc,
            Some(sc @ Sc::Vec { .. }) if sc.vec_bits() == Some(128) => sc,
            _ => return unsupported(ReasonKind::VaArg, format!("va_arg of {ty:?}")),
        };
        let (base, off) = self.addr(list_ty, list)?;
        let mut ap = self.load_sc(Sc::Ptr, base, off, 8, false)?;
        let align = self.cx.layouts.abi_align_of(ty).map_err(lerr)?;
        if align > 8 {
            ap = self.b.iadd_imm(ap, align as i64 - 1);
            ap = self.b.band_imm(ap, -(align as i64));
        }
        let v = self.load_sc(sc, ap, 0, 8.max(align), false)?;
        let size = u64::from(sc.store_bytes()).next_multiple_of(8);
        let next = self.b.iadd_imm(ap, size as i64);
        self.store_sc(Sc::Ptr, next, base, off, 8, false)?;
        Ok(LV::S(v))
    }

    // --------------------------------------------------------- instructions

    fn inst(&mut self, inst: &'f Inst<'a>, uses: &FxHashMap<LocalRef<'a>, AllocaUse>, next: Option<&Inst<'a>>) -> LResult<()> {
        let dest = inst.dest;
        let lv = match &inst.kind {
            InstKind::Phi { .. } => return Ok(()),
            InstKind::Alloca { ty, num_elements, align, addrspace, inalloca, .. } => {
                if *inalloca || addrspace.is_some_and(|a| a != 0) {
                    return unsupported(ReasonKind::AbiAttribute, "inalloca or address-space alloca");
                }
                let Some(d) = dest else { return Ok(()) };
                return self.alloca(d, ty, num_elements.as_ref(), *align, uses);
            }
            InstKind::Load { ty: Type::Int(bits), ptr_ty, ptr, align, volatile: false, atomic: None } if *bits > 128 => {
                let align = self.align_or_natural(*align, &Type::Int(64))?;
                let (base, off) = self.addr(ptr_ty, ptr)?;
                let low = self.load_sc(Sc::Int(64), base, off, align, false)?;
                if let Some(d) = dest {
                    self.low_bits.insert(d, low);
                }
                return Ok(());
            }
            InstKind::Cast { op: ast::CastOp::Trunc, from_ty: Type::Int(_), val: Operand::Local(l), to_ty: Type::Int(to), .. }
                if *to <= 64 && self.low_bits.contains_key(l) =>
            {
                let v = self.b.int_cast(self.low_bits[l], Sc::Int(*to).ty(), false);
                LV::S(self.norm(v, *to))
            }
            InstKind::Cast { op: ast::CastOp::ZExt, from_ty: Type::Int(from), val, to_ty: Type::Int(to), .. }
                if (1..=128).contains(from) && *to > 128 && *to % 8 == 0 =>
            {
                let v = self.val(&Type::Int(*from), val)?;
                let (low_sc, low_bits) = if *from <= 64 { (Sc::Int(64), 64) } else { (Sc::Int(128), 128) };
                let low = self.int_resize(v, *from, low_bits, false);
                if let Some(d) = dest {
                    self.wide_zext.insert(d, (low_sc, low));
                }
                return Ok(());
            }
            InstKind::Store { val_ty: Type::Int(bits), val, ptr_ty, ptr, align, volatile: false, atomic: None }
                if *bits > 128 && *bits % 8 == 0 =>
            {
                let wide = match val {
                    Operand::Local(l) => self.wide_zext.get(l).copied().map(Some),
                    Operand::Const(Constant::ZeroInitializer) => Some(None),
                    Operand::Const(Constant::Int(s)) if !s.starts_with('-') => s.parse::<u128>().ok().map(|n| {
                        if n == 0 {
                            None
                        } else if n <= u128::from(u64::MAX) {
                            Some((Sc::Int(64), self.int_const(FType::I64, n)))
                        } else {
                            Some((Sc::Int(128), self.int_const(FType::I128, n)))
                        }
                    }),
                    _ => None,
                };
                if let Some(low) = wide {
                    if let Operand::Local(l) = ptr
                        && matches!(self.locals.get(l), Some(Local::Unread))
                    {
                        return Ok(());
                    }
                    let (base, off) = self.addr(ptr_ty, ptr)?;
                    let total_bytes = i64::from(*bits / 8);
                    let zero = self.b.iconst(FType::I8, 0);
                    if let Some((low_sc, low_val)) = low {
                        self.store_sc(low_sc, low_val, base, off, align.unwrap_or(1), false)?;
                        let low_bytes = i64::from(low_sc.store_bytes());
                        let dst = self.b.iadd_imm(base, off.wrapping_add(low_bytes));
                        let len = self.b.iconst(FType::I64, total_bytes - low_bytes);
                        self.b.memop(forge_ir::MemOpKind::Set, dst, zero, len);
                    } else {
                        let dst = self.b.iadd_imm(base, off);
                        let len = self.b.iconst(FType::I64, total_bytes);
                        self.b.memop(forge_ir::MemOpKind::Set, dst, zero, len);
                    }
                    return Ok(());
                }
                return self.store(&Type::Int(*bits), val, ptr_ty, ptr, *align, false);
            }
            InstKind::Load { ty, ptr_ty, ptr, align, volatile, atomic: None } => self.load(ty, ptr_ty, ptr, *align, *volatile)?,
            InstKind::Load { ty, ptr_ty, ptr, align, atomic: Some(info), .. } => self.atomic_load(ty, ptr_ty, ptr, *align, info)?,
            InstKind::Store { val_ty, val, ptr_ty, ptr, align, volatile, atomic: None } => {
                return self.store(val_ty, val, ptr_ty, ptr, *align, *volatile);
            }
            InstKind::Store { val_ty, val, ptr_ty, ptr, align, atomic: Some(info), .. } => {
                return self.atomic_store(val_ty, val, ptr_ty, ptr, *align, info);
            }
            InstKind::GetElementPtr { base_ty, ptr_ty, ptr, indices, .. } => match self.gep(base_ty, ptr_ty, ptr, indices)? {
                LV::Ptr(base, off) if self.swift_indexed_base(dest, next) => LV::S(self.b.iadd_imm(base, off)),
                value => value,
            },
            InstKind::Fence { syncscope, ordering } => return self.fence(*syncscope, *ordering),
            InstKind::CmpXchg { .. } => self.cmpxchg(&inst.kind)?,
            InstKind::AtomicRmw { .. } => self.atomic_rmw(&inst.kind)?,
            InstKind::Binary { op, flags, ty, lhs, rhs } => self.binary(*op, *flags, ty, lhs, rhs)?,
            InstKind::FNeg { ty, val, .. } => self.fneg(ty, val)?,
            InstKind::Cast { op, from_ty, val, to_ty, .. } => self.cast(*op, from_ty, val, to_ty)?,
            InstKind::ICmp { pred, ty, lhs, rhs, .. } => self.icmp(*pred, ty, lhs, rhs)?,
            InstKind::FCmp { pred, ty, lhs, rhs, .. } => self.fcmp(*pred, ty, lhs, rhs)?,
            InstKind::Select { cond_ty, cond, true_ty, true_val, false_ty, false_val, .. } if true_ty == false_ty && odd::odd_lanes(true_ty).is_some() => {
                self.odd_select(cond_ty, cond, true_ty, true_val, false_val)?
            }
            InstKind::Select { cond_ty, cond, true_ty, true_val, false_ty, false_val, .. } => {
                self.select(cond_ty, cond, true_ty, true_val, false_ty, false_val)?
            }
            InstKind::Br { target } => {
                let (b, args) = self.edge(*target)?;
                self.b.jump(b, &args);
                return Ok(());
            }
            InstKind::CondBr { cond_ty, cond, true_target, false_target } => {
                let c = self.val(cond_ty, cond)?;
                let (t, targs) = self.edge(*true_target)?;
                let (e, eargs) = self.edge(*false_target)?;
                self.b.brif(c, t, &targs, e, &eargs);
                return Ok(());
            }
            InstKind::Switch { ty, val, default_target, cases } => return self.switch(ty, val, *default_target, cases),
            InstKind::Ret { value } => return self.ret(value.as_ref()),
            InstKind::Unreachable => {
                self.b.trap(1);
                return Ok(());
            }
            InstKind::Call { .. } => return self.call(inst, next),
            InstKind::ExtractValue { agg_ty, agg, indices } => self.extract_value(agg_ty, agg, indices)?,
            InstKind::InsertValue { agg_ty, agg, elem_ty, elem, indices } => self.insert_value(agg_ty, agg, elem_ty, elem, indices)?,
            InstKind::ExtractElement { vec_ty, vec, idx_ty, idx } => self.extract_element(vec_ty, vec, idx_ty, idx)?,
            InstKind::InsertElement { vec_ty, vec, elem_ty, elem, idx_ty, idx } => {
                self.insert_element(vec_ty, vec, elem_ty, elem, idx_ty, idx)?
            }
            InstKind::ShuffleVector { v1_ty, v1, v2, mask, mask_ty, .. } => self.shuffle_vector(v1_ty, v1, v2, mask_ty, mask)?,
            InstKind::VaArg { list_ty, list, result_ty } => self.va_arg(list_ty, list, result_ty)?,
            // `undef` is already a fixed value here, so every use of the
            // frozen value agrees.
            InstKind::Freeze { ty, val } => {
                let v = self.operand(ty, val)?;
                // A frozen sum that overflowed is one number for all its readers, the wrapped one.
                if let LV::S(x) = v {
                    self.exact.remove(&x);
                }
                v
            }
            InstKind::IndirectBr { addr_ty, addr, .. } => return self.indirect_br(&inst.kind, addr_ty, addr),
            InstKind::CallBr { .. } => return unsupported(ReasonKind::CallBr, "callbr"),
            InstKind::Invoke { .. } => return self.invoke(inst),
            InstKind::Resume { ty, val } => return self.resume(ty, val),
            InstKind::LandingPad { ty, .. } => self.landing_pad(ty)?,
        };
        self.define(dest, lv);
        Ok(())
    }

    /// Masks an odd-width integer held in its container to its width.
    pub fn norm(&mut self, v: Value, bits: u32) -> Value {
        if !Sc::Int(bits).is_odd_int() {
            return v;
        }
        let ty = Sc::Int(bits).ty();
        let m = self.int_const(ty, mask(bits));
        self.b.band(v, m)
    }

    /// `v` before [`Self::norm`] cleared its unused high bits, for a reader
    /// that must not count on them ([`Self::incoming`]).
    fn unmasked(&self, v: Value, bits: u32) -> Value {
        let f = &self.b.func;
        match f.value_inst_data(v) {
            Some(&InstData::Binary { op: forge_ir::BinaryOp::Band, args: [x, m] })
                if Sc::Int(bits).is_odd_int() && f.iconst_value(m).is_some_and(|m| m as u128 == mask(bits)) =>
            {
                x
            }
            _ => v,
        }
    }

    /// Sign-extends an odd-width integer within its container.
    pub fn sx(&mut self, v: Value, bits: u32) -> Value {
        if !Sc::Int(bits).is_odd_int() {
            return v;
        }
        let ty = Sc::Int(bits).ty();
        if bits == 1 {
            return self.b.unary(forge_ir::UnaryOp::Ineg, ty, v);
        }
        let sh = self.b.iconst(ty, i64::from(ty.bits() - bits));
        let v = self.b.ishl(v, sh);
        self.b.sshr(v, sh)
    }
}

/// Reachable blocks in reverse post-order.
struct Order {
    order: Vec<usize>,
    seen: Vec<bool>,
}

impl Order {
    fn contains_block(&self, i: usize) -> bool {
        self.seen[i]
    }
}

/// Flags of an access of `size` bytes at an address aligned to `align`.
pub(crate) fn access_flags(size: u32, align: u64, volatile: bool) -> MemFlags {
    let mut f = 0;
    if align >= u64::from(size) {
        f |= MemFlags::ALIGNED.0;
    }
    if align >= 16 {
        f |= MemFlags::ALIGN16.0;
    }
    if volatile {
        f |= MemFlags::VOLATILE.0;
    }
    MemFlags(f)
}

/// Splits an access of `size` bytes into `(offset, bytes)` power-of-two
/// pieces of at most 8 bytes, largest first.
pub(crate) fn pieces(size: u32) -> impl Iterator<Item = (u32, u32)> {
    let mut off = 0;
    std::iter::from_fn(move || {
        let left = size - off;
        if left == 0 {
            return None;
        }
        let n = (1u32 << left.ilog2()).min(8);
        let r = (off, n);
        off += n;
        Some(r)
    })
}

pub(crate) fn piece_ty(bytes: u32) -> FType {
    match bytes {
        1 => FType::I8,
        2 => FType::I16,
        4 => FType::I32,
        _ => FType::I64,
    }
}

/// Alignment known for `off` bytes past an address aligned to `align`.
pub(crate) fn piece_align(align: u64, off: u32) -> u64 {
    if off == 0 { align } else { align.min(1 << off.trailing_zeros()) }
}

/// True if `ast::Inst` is the given kind of terminator (used to look ahead).
pub(crate) fn is_unreachable(i: Option<&ast::Inst<'_>>) -> bool {
    matches!(i.map(|i| &i.kind), Some(InstKind::Unreachable))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_accesses_split() {
        assert_eq!(pieces(3).collect::<Vec<_>>(), [(0, 2), (2, 1)]);
        assert_eq!(pieces(7).collect::<Vec<_>>(), [(0, 4), (4, 2), (6, 1)]);
        assert_eq!(pieces(12).collect::<Vec<_>>(), [(0, 8), (8, 4)]);
        assert_eq!(piece_align(8, 2), 2);
        assert_eq!(piece_align(1, 4), 1);
        assert_eq!(piece_align(4, 0), 4);
    }

    #[test]
    fn returns_twice_names() {
        for n in ["setjmp", "_setjmp", "__sigsetjmp", "\u{1}_setjmp", "vfork"] {
            assert!(returns_twice_name(n), "{n}");
        }
        assert!(!returns_twice_name("longjmp"));
    }
}
