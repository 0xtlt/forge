//! Keep the frame-free fast path through a function free of a prologue/epilogue.
//!
//! Run once per module after inlining. Splits a function into:
//! * the original function, keeping blocks that reach a `return` without needing
//!   a frame (no calls, lowerings-to-calls, landing pads, or stack-slot uses);
//!   exits to the remaining blocks become tail calls `return call @f.slow(..)`,
//!   keeping this half a leaf;
//! * `f.slow`, a copy entered at those exit targets (dispatched via a selector
//!   when there are several) receiving live values as register parameters. Any
//!   value re-defined in `f.slow` spills through a stack slot that `sroa`
//!   promotes back to block parameters.
//!
//! Splits are bounded by [`MAX_COST`] and [`MAX_SHARED`].

use forge_ir::*;
use rustc_hash::FxHashMap;

use crate::util::*;
use crate::{OptLevel, PassCtx};

/// Max added cost: duplicated instructions plus 3 per entry target into `f.slow`.
const MAX_COST: usize = 8;
/// Max kept-half instructions re-entered from `rest` (duplicated in both halves).
const MAX_SHARED: usize = 0;
/// What a split may cost: [`MAX_COST`] and [`MAX_SHARED`].
#[derive(Clone, Copy)]
pub(crate) struct Budget {
    pub cost: usize,
    pub shared: usize,
}

/// Arguments passed in registers, per register file (AArch64; SysV x86-64
/// FP registers). SysV x86-64 has only six integer argument registers.
const MAX_REGS: usize = 8;
const MAX_X86_SYSV_INT_REGS: usize = 6;

/// `FORGE_NO_SHRINK_WRAP=1` disables machine-level shrink-wrapping (matching
/// `forge-aarch64` / `forge-x86_64`), so `fastpath` keeps splitting trivial
/// early-return guards when it is set.
pub(crate) fn shrink_wrap_env_enabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var_os("FORGE_NO_SHRINK_WRAP").is_some_and(|v| v != "0"))
}

/// Mirrors `forge_codegen::stack_protect::needs_canary` (canaries disable shrink-wrapping).
fn has_stack_canary(f: &Function) -> bool {
    if f.ptr_32 {
        return false;
    }
    match f.stack_protector {
        StackProtector::None => false,
        StackProtector::Basic => f.slots.iter().any(|s| s.align <= 1 && s.size >= 8),
        StackProtector::Strong => f.slots.iter().any(|s| s.size > 0),
        StackProtector::All => true,
    }
}

/// Whether machine shrink-wrapping applies to `f`; when disabled (Win64, variadic,
/// stack-protector, or `FORGE_NO_SHRINK_WRAP=1`), `fastpath` keeps `.slow` outlining.
fn shrink_wrap_applies(f: &Function, target_shrink_wrap: bool) -> bool {
    target_shrink_wrap && f.sig.call_conv != forge_ir::CallConv::Win64 && f.sig.variadic_from.is_none() && !has_stack_canary(f)
}

/// True if `i` requires a frame (calls, memops, TLS, landingpad, i128 ops);
/// stack-slot address uses are checked separately in [`plan`].
fn needs_frame(f: &Function, i: Inst) -> bool {
    match *f.inst(i) {
        InstData::Call { .. }
        | InstData::CallIndirect { .. }
        | InstData::Invoke { .. }
        | InstData::MemOp { .. }
        | InstData::TlsAddr { .. }
        | InstData::LandingPad => true,
        InstData::Binary { args: [a, _], .. } | InstData::Overflow { args: [a, _], .. } => f.value_type(a) == Type::I128,
        InstData::Unary { ty, arg, .. } => ty == Type::I128 || f.value_type(arg) == Type::I128,
        _ => false,
    }
}

struct Plan {
    /// Slow-path entry blocks, in layout order.
    targets: Vec<Block>,
    /// Everything reachable from `targets`.
    rest: BitSet,
    /// Parameters of `f.slow` (original params first, then shared target slots).
    params: Vec<AbiParam>,
    /// Per target: `(value, param_index)` pairs live on entry.
    live: Vec<Vec<(Value, usize)>>,
    /// Per target: `param_index` for each of its block params.
    xfer: Vec<Vec<usize>>,
    /// Kept-half constants/addresses rematerialized inside `f.slow`.
    remat: Vec<Value>,
    /// Defining block of each kept-half value.
    home: Vec<Block>,
}

/// A value any block can compute again: a constant or an address.
fn remat(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } | InstData::StackAddr { .. })
    )
}

/// Blocks of `set` from which a `return` is reached through blocks of `set`.
fn reaches_return(f: &Function, set: &BitSet) -> BitSet {
    let n = f.blocks.len();
    let mut seen = BitSet::new(n);
    let mut stack: Vec<u32> = Vec::new();
    for b in set.iter() {
        if matches!(f.terminator(Block::new(b)).map(|t| f.inst(t)), Some(InstData::Return { .. })) {
            seen.insert(b);
            stack.push(b as u32);
        }
    }
    if stack.is_empty() {
        return seen;
    }
    // Predecessors inside `set`, as one array indexed through `start`.
    let mut start = vec![0u32; n + 1];
    for b in set.iter() {
        for s in f.successors(Block::new(b)) {
            if set.contains(s.index()) {
                start[s.index() + 1] += 1;
            }
        }
    }
    for k in 0..n {
        start[k + 1] += start[k];
    }
    let mut fill = start.clone();
    let mut preds = vec![0u32; start[n] as usize];
    for b in set.iter() {
        for s in f.successors(Block::new(b)) {
            if set.contains(s.index()) {
                preds[fill[s.index()] as usize] = b as u32;
                fill[s.index()] += 1;
            }
        }
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[start[b as usize] as usize..start[b as usize + 1] as usize] {
            if seen.insert(p as usize) {
                stack.push(p);
            }
        }
    }
    seen
}

/// What [`plan`] says of a function it leaves alone because a kept block
/// would use the address of a stack slot ([`split_address_edges`] may help).
const ADDRESSES: &str = "stack addresses";

fn plan(f: &Function, decls: &ModuleDecls, budget: Budget, win64: bool, shrink_wrap: bool) -> Result<Plan, &'static str> {
    let entry = f.entry_block().ok_or("no body")?;
    if f.block_insts(entry).iter().any(|&i| needs_frame(f, i)) {
        return Err("the entry needs a frame");
    }
    let mut addresses = false;
    plan_in(f, decls, entry, budget, win64, shrink_wrap, &mut addresses).map_err(|why| if addresses { ADDRESSES } else { why })
}

/// Whether `t` is cold or immediately calls a cold/noreturn callee or traps.
fn target_is_cold(f: &Function, decls: &ModuleDecls, t: Block) -> bool {
    if f.blocks[t.index()].cold {
        return true;
    }
    for &i in f.block_insts(t) {
        match *f.inst(i) {
            InstData::Call { callee, .. } => {
                let d = decls.func(callee);
                if d.cold || d.noreturn {
                    return true;
                }
            }
            InstData::Trap { .. } => return true,
            _ => {}
        }
    }
    false
}

/// Whether `v` is a constant, an unmodified entry parameter, or a trivial
/// cast/select of those (no real fast-path computation).
fn is_trivial_value(f: &Function, entry: Block, v: Value, depth: u8) -> bool {
    let v = f.resolve(v);
    match f.values[v.index()].def {
        ValueDef::Param(b, _) => b == entry,
        ValueDef::Result(i, _) => match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } => true,
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::Bitcast, arg, .. }
                if depth > 0 =>
            {
                is_trivial_value(f, entry, arg, depth - 1)
            }
            InstData::Select { args: [a, b], .. } if depth > 0 => {
                is_trivial_value(f, entry, a, depth - 1) && is_trivial_value(f, entry, b, depth - 1)
            }
            // Constant offset of a boolean/flag result (e.g. `sign as usize + 3` in early-return formatters).
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if depth > 0 => {
                let is_flag = |v: Value| match f.value_inst_data(f.resolve(v)) {
                    Some(InstData::Icmp { .. }) => true,
                    Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => {
                        f.value_type(*arg) == Type::I8
                    }
                    _ => false,
                };
                (matches!(f.value_inst_data(f.resolve(b)), Some(InstData::Iconst { .. })) && is_flag(a))
                    || (matches!(f.value_inst_data(f.resolve(a)), Some(InstData::Iconst { .. })) && is_flag(b))
            }
            _ => false,
        },
        ValueDef::Alias(_) => false,
    }
}

/// Root pointer behind constant-offset pointer arithmetic.
fn addr_root(f: &Function, mut v: Value) -> Value {
    for _ in 0..8 {
        v = f.resolve(v);
        match f.value_inst_data(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b] }) => {
                if matches!(f.value_inst_data(f.resolve(*b)), Some(InstData::Iconst { .. })) {
                    v = *a;
                    continue;
                }
                if matches!(f.value_inst_data(f.resolve(*a)), Some(InstData::Iconst { .. })) {
                    v = *b;
                    continue;
                }
                break;
            }
            Some(InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) => v = *arg,
            _ => break,
        }
    }
    f.resolve(v)
}

/// Whether `v` is a trivial value or a direct field load from an entry parameter
/// (e.g. copying an input struct unchanged into `sret` on an empty guard).
fn is_sret_copy_value(f: &Function, entry: Block, v: Value) -> bool {
    let v = f.resolve(v);
    if is_trivial_value(f, entry, v, 4) {
        return true;
    }
    if let Some(InstData::Load { addr, .. }) = f.value_inst_data(v) {
        let root = addr_root(f, *addr);
        return matches!(f.values[root.index()].def, ValueDef::Param(b, _) if b == entry);
    }
    false
}

/// Whether `rest` contains a cycle (a loop in the outlined body).
fn rest_has_cycle(f: &Function, rest: &BitSet) -> bool {
    let n = f.blocks.len();
    // 0 = unvisited, 1 = on DFS stack, 2 = finished
    let mut state = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for start in rest.iter() {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        stack.push((start, 0));
        while let Some((b, si)) = stack.last_mut() {
            let b = *b;
            let mut next_succ = None;
            for (idx, s) in f.successors(Block::new(b)).into_iter().enumerate() {
                if idx == *si {
                    next_succ = Some(s.index());
                    *si += 1;
                    break;
                }
            }
            if let Some(s) = next_succ {
                if !rest.contains(s) {
                    continue;
                }
                match state[s] {
                    1 => return true,
                    0 => {
                        state[s] = 1;
                        stack.push((s, 0));
                    }
                    _ => {}
                }
            } else {
                state[b] = 2;
                stack.pop();
            }
        }
    }
    false
}

/// Rejects splitting when `rest` is non-cold and `keep` is only a trivial
/// early-return guard: outlining the common body adds a hot tail call and hurts
/// iTLB, whereas machine shrink-wrapping handles the early return in place.
fn is_trivial_early_exit(f: &Function, decls: &ModuleDecls, entry: Block, keep: &BitSet, rest: &BitSet, targets: &[Block]) -> bool {
    if targets.iter().all(|&t| target_is_cold(f, decls, t)) {
        return false;
    }
    // Check if any kept return produces a computed or loaded value.
    for b in keep.iter() {
        if let Some(t) = f.terminator(Block::new(b))
            && let InstData::Return { args } = *f.inst(t)
        {
            for &v in f.list(args) {
                if !is_trivial_value(f, entry, v, 4) {
                    return false;
                }
            }
        }
    }
    // Blocks in `keep` that cannot reach `targets` (early-return-only blocks).
    let n = f.blocks.len();
    let mut reaches_rest = BitSet::new(n);
    let mut stack: Vec<usize> = Vec::new();
    for b in keep.iter() {
        if f.successors(Block::new(b)).into_iter().any(|s| targets.contains(&s)) && reaches_rest.insert(b) {
            stack.push(b);
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in keep.iter() {
        for s in f.successors(Block::new(b)) {
            if keep.contains(s.index()) {
                preds[s.index()].push(b);
            }
        }
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[b] {
            if reaches_rest.insert(p) {
                stack.push(p);
            }
        }
    }
    let sret_param = f.sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn).and_then(|i| f.block_params(entry).get(i).copied());
    fn derives_from_entry_param(f: &Function, entry: Block, v: Value, depth: u8) -> bool {
        let v = f.resolve(v);
        if matches!(f.values[v.index()].def, ValueDef::Param(pb, _) if pb == entry) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        match f.value_inst_data(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b] }) => {
                derives_from_entry_param(f, entry, *a, depth - 1)
                    || derives_from_entry_param(f, entry, *b, depth - 1)
            }
            Some(InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::NonNull, arg, .. }) => {
                derives_from_entry_param(f, entry, *arg, depth - 1)
            }
            _ => false,
        }
    }
    let is_entry_param = |v: Value| derives_from_entry_param(f, entry, v, 6);
    let mut has_trivial_store = false;
    for b in keep.iter() {
        if reaches_rest.contains(b) || rest.contains(b) {
            continue;
        }
        for &i in f.block_insts(Block::new(b)) {
            match *f.inst(i) {
                InstData::AtomicStore { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } => return false,
                InstData::Store { value, addr, .. } => {
                    let to_sret = sret_param.is_some_and(|sr| addr_root(f, addr) == f.resolve(sr));
                    let const_to_param = is_entry_param(addr)
                        && matches!(f.value_inst_data(f.resolve(value)), Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. }));
                    if !(const_to_param || (to_sret && is_sret_copy_value(f, entry, value))) {
                        return false;
                    }
                    has_trivial_store = true;
                }
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Set, args: [dst, src, len] } => {
                    let small_const = matches!(f.value_inst_data(f.resolve(len)), Some(InstData::Iconst { imm, .. }) if (0..=16).contains(imm));
                    let const_src = matches!(f.value_inst_data(f.resolve(src)), Some(InstData::Iconst { .. } | InstData::SymbolAddr { .. }));
                    if !(small_const && const_src && is_entry_param(dst)) {
                        return false;
                    }
                    has_trivial_store = true;
                }
                _ => {}
            }
        }
    }
    if has_trivial_store {
        let rest_insts: usize = rest.iter().map(|b| f.blocks[b].insts.len()).sum();
        if rest_insts <= 16 && !rest_has_cycle(f, rest) {
            return false;
        }
    }
    true
}

fn plan_in(f: &Function, decls: &ModuleDecls, entry: Block, budget: Budget, win64: bool, shrink_wrap: bool, addresses: &mut bool) -> Result<Plan, &'static str> {
    let n = f.blocks.len();
    // Blocks reachable from `entry` through non-cold, frame-free blocks.
    let mut bad = BitSet::new(n);
    let mut clean = BitSet::new(n);
    let mut keep;
    let mut rounds = 0;
    loop {
        let mut cand = BitSet::new(n);
        let mut stack = vec![entry];
        let mut seen = BitSet::new(n);
        seen.insert(entry.index());
        while let Some(b) = stack.pop() {
            if f.blocks[b.index()].cold || bad.contains(b.index()) {
                continue;
            }
            if !clean.contains(b.index()) {
                if f.block_insts(b).iter().any(|&i| needs_frame(f, i)) {
                    bad.insert(b.index());
                    continue;
                }
                clean.insert(b.index());
            }
            cand.insert(b.index());
            for s in f.successors(b) {
                if seen.insert(s.index()) {
                    stack.push(s);
                }
            }
        }
        if !cand.contains(entry.index()) {
            return Err("the entry needs a frame");
        }
        keep = reaches_return(f, &cand);
        if !keep.contains(entry.index()) {
            return Err("no way out without a frame");
        }
        // A kept block computes the address of a stack slot only for the
        // rest: one that uses it needs the frame.
        let mut more = false;
        for b in keep.iter().filter(|_| !f.slots.is_empty()) {
            let mut uses = false;
            for &i in &f.blocks[b].insts {
                f.for_each_arg(i, |v| uses |= matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. })));
            }
            if uses {
                bad.insert(b);
                more = true;
            }
        }
        if !more {
            break;
        }
        *addresses = true;
        rounds += 1;
        if rounds == 4 {
            return Err(ADDRESSES);
        }
    }
    let mut rest = BitSet::new(n);
    let mut ways = 0;
    for b in keep.iter() {
        for s in f.successors(Block::new(b)) {
            if !keep.contains(s.index()) && rest.insert(s.index()) {
                ways += 1;
            }
        }
    }
    if ways == 0 || 3 * ways > budget.cost {
        return Err(if ways == 0 { "nothing needs a frame" } else { "costs too much" });
    }
    let targets: Vec<Block> = f.layout.iter().copied().filter(|b| rest.contains(b.index())).collect();
    let mut stack = targets.clone();
    while let Some(b) = stack.pop() {
        for s in f.successors(b) {
            if rest.insert(s.index()) {
                stack.push(s);
            }
        }
    }
    let shared = keep.iter().filter(|&b| rest.contains(b)).map(|b| f.blocks[b].insts.len()).sum::<usize>();
    if shared + 3 * targets.len() > budget.cost || shared > budget.shared {
        return Err("costs too much");
    }
    // The rest must be what needs the frame; a function whose calls are all
    // behind the kept part's `return`s has nothing to gain.
    if !rest.iter().any(|b| bad.contains(b) || f.blocks[b].insts.iter().any(|&i| needs_frame(f, i))) {
        return Err("nothing needs a frame");
    }
    if shrink_wrap_applies(f, shrink_wrap) && is_trivial_early_exit(f, decls, entry, &keep, &rest, &targets) {
        return Err("trivial early exit");
    }
    // Where the kept blocks define each of their values.
    let mut home = vec![Block::INVALID; f.values.len()];
    for b in keep.iter() {
        let b = Block::new(b);
        for &p in f.block_params(b) {
            home[p.index()] = b;
        }
        for &i in f.block_insts(b) {
            for v in f.inst_results(i) {
                home[v.index()] = b;
            }
        }
    }
    // What the rest uses of them, and where: a set of candidates per block
    // (the uses, but for a value the block itself defines).
    let mut again: Vec<Value> = Vec::new();
    let mut cands: Vec<Value> = Vec::new();
    let mut cand_ix: FxHashMap<Value, u32> = FxHashMap::default();
    let rest_blocks: Vec<Block> = f.layout.iter().copied().filter(|b| rest.contains(b.index())).collect();
    let mut gens = vec![0u64; n];
    let mut many = false;
    for &b in &rest_blocks {
        let mut g = 0u64;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                let h = home[v.index()];
                if h == Block::INVALID {
                    return;
                }
                let k = match cand_ix.get(&v) {
                    Some(&k) => k,
                    None => {
                        let k = if remat(f, v) {
                            again.push(v);
                            u32::MAX
                        } else {
                            cands.push(v);
                            cands.len() as u32 - 1
                        };
                        cand_ix.insert(v, k);
                        k
                    }
                };
                if k >= 64 {
                    many |= k != u32::MAX;
                } else if h != b {
                    g |= 1 << k;
                }
            });
        }
        gens[b.index()] = g;
    }
    if many {
        return Err("too many values");
    }
    // Backward liveness over `rest` (re-definitions inside `rest` kill upward liveness).
    let mut kills = vec![0u64; n];
    for (k, &v) in cands.iter().enumerate() {
        kills[home[v.index()].index()] |= 1 << k;
    }
    let mut live_in = vec![0u64; n];
    let mut changed = !cands.is_empty();
    while changed {
        changed = false;
        for &b in rest_blocks.iter().rev() {
            let mut out = 0u64;
            for s in f.successors(b) {
                out |= live_in[s.index()];
            }
            let new = gens[b.index()] | (out & !kills[b.index()]);
            changed |= new != live_in[b.index()];
            live_in[b.index()] = new;
        }
    }
    // Assign parameters: keep original param slots; pack remaining live/xfer values.
    let own = f.block_params(entry);
    if own.len() != f.sig.params.len() {
        return Err("parameters");
    }
    let mut params: Vec<AbiParam> = f.sig.params.clone();
    let mut bound = vec![false; params.len()];
    let mut live: Vec<Vec<(Value, usize)>> = Vec::new();
    let mut xfer: Vec<Vec<usize>> = Vec::new();
    for &t in &targets {
        let mut used = vec![false; params.len()];
        let mut l: Vec<(Value, usize)> = Vec::new();
        let mine: Vec<Value> = (0..cands.len()).filter(|&k| live_in[t.index()] >> k & 1 != 0).map(|k| cands[k]).collect();
        for &v in &mine {
            if let Some(j) = own.iter().position(|&p| p == v) {
                used[j] = true;
                l.push((v, j));
            }
        }
        let place = |ty: Type, used: &mut Vec<bool>, params: &mut Vec<AbiParam>| {
            if ty == Type::I128 {
                return None;
            }
            // First a parameter that is no one's own, then one of the
            // function's that is dead here.
            let free = |j: usize, used: &[bool], params: &[AbiParam]| !used[j] && params[j] == AbiParam::new(ty);
            let j = (own.len()..params.len()).chain(0..own.len()).find(|&j| free(j, used, params)).unwrap_or_else(|| {
                params.push(AbiParam::new(ty));
                used.push(false);
                params.len() - 1
            });
            used[j] = true;
            Some(j)
        };
        for &v in &mine {
            if !own.contains(&v) {
                let j = place(f.value_type(v), &mut used, &mut params).ok_or("a 128-bit value")?;
                l.push((v, j));
            }
        }
        let mut x = Vec::new();
        for &p in f.block_params(t) {
            x.push(place(f.value_type(p), &mut used, &mut params).ok_or("a 128-bit value")?);
        }
        bound.resize(params.len(), false);
        for &(_, j) in &l {
            bound[j] = true;
        }
        for &j in &x {
            bound[j] = true;
        }
        live.push(l);
        xfer.push(x);
    }
    // Everything travels in registers, or the call is no tail call. An own
    // parameter no target hands over goes first when there are too many.
    let fn_win64 = f.sig.call_conv == forge_ir::CallConv::Win64 || (win64 && f.sig.call_conv != forge_ir::CallConv::SysV64);
    let fits = |params: &[AbiParam]| {
        // `ByVal` travels on the caller's stack and cannot be tail-called directly;
        // forcing the trim path turns kept `ByVal` params into `Normal` pointers
        // whose callee-owned stack copy remains valid across the tail-call `jmp`.
        if params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
            return false;
        }
        if fn_win64 {
            // The optional selector shares one of the four positional slots.
            // Win64 passes vector arguments through temporaries in the caller.
            return params.len() + usize::from(targets.len() > 1) <= 4
                && params.iter().all(|p| p.ty != Type::I128 && !p.ty.is_vector());
        }
        let max_ints = if decls.x86_64 { MAX_X86_SYSV_INT_REGS } else { MAX_REGS };
        let fps = params.iter().filter(|p| p.ty.uses_fp_regs()).count();
        let ints = params.len() - fps + usize::from(targets.len() > 1);
        ints <= max_ints && fps <= MAX_REGS && params.iter().all(|p| p.ty != Type::I128)
    };
    if !fits(&params) {
        let mut renum = vec![usize::MAX; params.len()];
        let mut kept: Vec<AbiParam> = Vec::new();
        for (j, p) in params.iter().enumerate() {
            if bound[j] {
                renum[j] = kept.len();
                // What a parameter's purpose says of its neighbours (or of
                // the caller's memory) no longer holds in a signature some
                // of them left: but for a struct-return pointer, plain.
                let purpose = if p.purpose == ArgPurpose::StructReturn { p.purpose } else { ArgPurpose::Normal };
                kept.push(AbiParam { purpose, ..*p });
            }
        }
        if !fits(&kept) {
            return Err("too many values");
        }
        params = kept;
        for j in live.iter_mut().flat_map(|l| l.iter_mut().map(|e| &mut e.1)).chain(xfer.iter_mut().flatten()) {
            *j = renum[*j];
        }
    }
    Ok(Plan { targets, rest, params, live, xfer, remat: again, home })
}

fn zero(f: &mut Function, ty: Type, out: &mut Vec<Inst>) -> Value {
    match ty {
        Type::V256 => {
            let (zi, zv) = make_vconst(f, 0);
            out.push(zi);
            let (ci, cv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
            out.push(ci);
            cv
        }
        Type::V512 => {
            let (zi, zv) = make_vconst(f, 0);
            out.push(zi);
            let (hi, hv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
            out.push(hi);
            let (ci, cv) = make1(f, InstData::VConcat { args: [hv, hv] }, Type::V512);
            out.push(ci);
            cv
        }
        Type::V128 => {
            let (i, v) = make_vconst(f, 0);
            out.push(i);
            v
        }
        _ => {
            let (i, v) = make_const(f, ty, 0).expect("a scalar constant");
            out.push(i);
            v
        }
    }
}

/// The copy of `f` entered at the plan's targets.
fn slow_half(f: &Function, p: &Plan, name: &str) -> (Function, bool) {
    // The slots the first half may have started: live on the way in.
    let started = crate::util::slots_live_entering(f, &p.targets);
    let mut g = f.clone();
    g.resolve_all_aliases();
    g.name = name.to_string();
    g.emit_order.clear();
    // These describe the entry params of the original.
    g.ro_args.clear();
    g.noalias_args.clear();
    g.deref_args.clear();
    let e = g.create_block();
    let ep: Vec<Value> = p.params.iter().map(|a| g.append_block_param(e, a.ty)).collect();
    let sel = (p.targets.len() > 1).then(|| g.append_block_param(e, Type::I32));
    // Values never redefined in `rest` with a single param slot map directly;
    // others spill through temporary stack slots for `sroa` to reconstruct phis.
    let mut direct: FxHashMap<Value, Value> = FxHashMap::default();
    let mut slots: FxHashMap<Value, StackSlot> = FxHashMap::default();
    for &(v, j) in p.live.iter().flatten() {
        let one = !p.rest.contains(p.home[v.index()].index()) && p.live.iter().flatten().all(|&(w, k)| w != v || k == j);
        if one {
            direct.insert(v, ep[j]);
        } else {
            let ty = f.value_type(v);
            slots.entry(v).or_insert_with(|| g.create_stack_slot(ty.bytes(), ty.bytes()));
        }
    }
    let flags = MemFlags::trusted().with(MemFlags::STACK);
    let rest_blocks: Vec<Block> = g.layout.iter().copied().filter(|b| p.rest.contains(b.index())).collect();
    // A constant or an address with several users is computed once, on
    // the way in (the original had it in one place too).
    let mut users: FxHashMap<Value, u32> = FxHashMap::default();
    for &b in &rest_blocks {
        for &i in &g.blocks[b.index()].insts {
            g.for_each_arg(i, |a| {
                if p.remat.contains(&a) {
                    *users.entry(a).or_default() += 1;
                }
            });
        }
    }
    let mut once: FxHashMap<Value, Value> = FxHashMap::default();
    for &a in &p.remat {
        if users.get(&a).is_some_and(|&n| n > 1) {
            let d = *g.value_inst_data(a).unwrap();
            let (ni, nv) = make1(&mut g, d, f.value_type(a));
            g.blocks[e.index()].insts.push(ni);
            once.insert(a, nv);
        }
    }
    for &b in &rest_blocks {
        let old = std::mem::take(&mut g.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len());
        for i in old {
            let mut subst: smallvec::SmallVec<[(Value, Value); 2]> = smallvec::SmallVec::new();
            let mut prep: smallvec::SmallVec<[Inst; 4]> = smallvec::SmallVec::new();
            for a in g.inst_args(i) {
                if subst.iter().any(|l| l.0 == a) {
                    continue;
                }
                if let Some(&nv) = once.get(&a) {
                    subst.push((a, nv));
                } else if p.remat.contains(&a) {
                    let d = *g.value_inst_data(a).unwrap();
                    let (ni, nv) = make1(&mut g, d, f.value_type(a));
                    prep.push(ni);
                    subst.push((a, nv));
                } else if let Some(&nv) = direct.get(&a) {
                    subst.push((a, nv));
                } else if let Some(&slot) = slots.get(&a) {
                    let ptr_ty = g.ptr_ty();
                    let (ai, av) = make1(&mut g, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                    let (li, lv) = make1(&mut g, InstData::Load { ty: f.value_type(a), flags, addr: av, offset: 0 }, f.value_type(a));
                    prep.extend([ai, li]);
                    subst.push((a, lv));
                }
            }
            if !prep.is_empty() {
                let at = if matches!(g.inst(i), InstData::Invoke { .. }) {
                    new.iter().rposition(|&prev| g.inst(prev).is_call()).unwrap_or(new.len())
                } else {
                    new.len()
                };
                new.splice(at..at, prep);
            }
            if !subst.is_empty() {
                g.map_args(i, |a| subst.iter().find(|l| l.0 == a).map_or(a, |l| l.1));
            }
            new.push(i);
        }
        g.blocks[b.index()].insts = new;
    }
    let store = |g: &mut Function, v: Value, slot: StackSlot| {
        let ptr_ty = g.ptr_ty();
        let (ai, av) = make1(g, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
        let si = g.make_inst(InstData::Store { flags, value: v, addr: av, offset: 0 }, &[]);
        [ai, si]
    };
    for (&v, &slot) in &slots {
        let b = p.home[v.index()];
        if !p.rest.contains(b.index()) {
            continue;
        }
        let at = match g.values[v.index()].def {
            ValueDef::Result(d, _) => g.blocks[b.index()].insts.iter().position(|&x| x == d).expect("the definition is in its block") + 1,
            _ => 0,
        };
        let s = store(&mut g, v, slot);
        g.blocks[b.index()].insts.splice(at..at, s);
    }
    // The way in: per target, what it is entered with.
    let mut ways: Vec<BlockCall> = Vec::new();
    for (ti, &t) in p.targets.iter().enumerate() {
        let l = if sel.is_some() { g.append_block() } else { e };
        for &(v, j) in &p.live[ti] {
            if let Some(&slot) = slots.get(&v) {
                let s = store(&mut g, ep[j], slot);
                g.blocks[l.index()].insts.extend(s);
            }
        }
        let args: Vec<Value> = p.xfer[ti].iter().map(|&j| ep[j]).collect();
        let dest = g.block_call(t, &args);
        if sel.is_some() {
            let j = g.make_inst(InstData::Jump { dest }, &[]);
            g.blocks[l.index()].insts.push(j);
            g.blocks[l.index()].cold = g.blocks[t.index()].cold;
            let none = g.make_list(&[]);
            ways.push(BlockCall { block: l, args: none });
        } else {
            ways.push(dest);
        }
    }
    let term = match (sel, ways.len()) {
        (None, _) => InstData::Jump { dest: ways[0] },
        (Some(sel), 2) => InstData::Brif { cond: sel, then_dest: ways[1], else_dest: ways[0] },
        (Some(sel), k) => {
            let cases: Vec<(u64, BlockCall)> = (0..k - 1).map(|ti| (ti as u64, ways[ti])).collect();
            let table = g.create_switch(SwitchData { cases, default: ways[k - 1] });
            InstData::Switch { arg: sel, table }
        }
    };
    for slot in started {
        let li = g.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot }, &[]);
        g.blocks[e.index()].insts.push(li);
    }
    let ti = g.make_inst(term, &[]);
    g.blocks[e.index()].insts.push(ti);
    g.layout.insert(0, e);
    g.sig = Signature { params: p.params.clone(), returns: f.sig.returns.clone(), call_conv: f.sig.call_conv, variadic_from: None };
    if sel.is_some() {
        g.sig.params.push(AbiParam::new(Type::I32));
    }
    remove_unreachable_blocks(&mut g);
    (g, !slots.is_empty())
}

/// Turns the plan's targets into tail calls of `slow`.
fn fast_half(f: &mut Function, p: &Plan, slow: FuncId) {
    let rets: Vec<Type> = f.sig.returns.iter().map(|r| r.ty).collect();
    let own: Vec<Value> = f.block_params(f.entry_block().unwrap()).to_vec();
    for (ti, &t) in p.targets.iter().enumerate() {
        let mut insts = Vec::new();
        let mut args: Vec<Value> = Vec::new();
        for (j, a) in p.params.iter().enumerate() {
            let v = if let Some(&(v, _)) = p.live[ti].iter().find(|e| e.1 == j) {
                v
            } else if let Some(k) = p.xfer[ti].iter().position(|&x| x == j) {
                f.block_params(t)[k]
            } else if j < own.len() && f.sig.params.get(j) == Some(a) {
                // Dead here, and where it travels already.
                own[j]
            } else {
                zero(f, a.ty, &mut insts)
            };
            args.push(v);
        }
        if p.targets.len() > 1 {
            let (i, v) = make_const(f, Type::I32, ti as u128).unwrap();
            insts.push(i);
            args.push(v);
        }
        let args = f.make_list(&args);
        let call = f.make_inst(InstData::Call { callee: slow, args }, &rets);
        let results: Vec<Value> = f.inst_results(call).collect();
        let results = f.make_list(&results);
        let ret = f.make_inst(InstData::Return { args: results }, &[]);
        insts.extend([call, ret]);
        f.blocks[t.index()].insts = insts;
    }
    remove_unreachable_blocks(f);
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. })) {
        crate::util::drop_lifetimes_where(f, |_| true);
        f.slots.clear();
    }
    f.emit_order.clear();
}

/// Does some edge hand the address of a stack slot to its target?
fn passes_address(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        let mut passes = false;
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| passes |= f.list(bc.args).iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. }))));
        }
        passes
    })
}

/// Splits edges passing a `StackAddr` into trampoline blocks so predecessors stay frame-free.
fn split_address_edges(f: &mut Function) -> bool {
    let mut changed = false;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        let Some(t) = f.terminator(b) else { continue };
        if matches!(f.inst(t), InstData::Invoke { .. } | InstData::Return { .. }) {
            continue;
        }
        let mut edges: smallvec::SmallVec<[BlockCall; 2]> = smallvec::SmallVec::new();
        f.for_each_dest(t, |bc| edges.push(*bc));
        let mut new: smallvec::SmallVec<[Option<Block>; 2]> = smallvec::SmallVec::new();
        for bc in &edges {
            let passes = f.list(bc.args).iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. })));
            new.push(passes.then(|| {
                let x = f.append_block();
                f.blocks[x.index()].cold = f.blocks[bc.block.index()].cold;
                let j = f.make_inst(InstData::Jump { dest: *bc }, &[]);
                f.blocks[x.index()].insts.push(j);
                x
            }));
        }
        if new.iter().any(Option::is_some) {
            let empty = f.make_list(&[]);
            let mut k = 0;
            f.for_each_dest_mut(t, |bc| {
                if let Some(x) = new[k] {
                    *bc = BlockCall { block: x, args: empty };
                }
                k += 1;
            });
            changed = true;
        }
    }
    changed
}

pub fn run(m: &mut Module, level: OptLevel, win64: bool, target_shrink_wrap: bool) -> bool {
    run_with(m, level, Budget { cost: MAX_COST, shared: MAX_SHARED }, win64, target_shrink_wrap && shrink_wrap_env_enabled())
}

/// [`run`] with what a split may cost.
pub(crate) fn run_with(m: &mut Module, level: OptLevel, budget: Budget, win64: bool, shrink_wrap: bool) -> bool {
    let candidates: Vec<usize> = (0..m.bodies.len())
        .filter(|&k| {
            let d = m.decls.func(FuncId::new(k));
            !d.noreturn
                && !d.cold
                && !d.name.starts_with("__forge_")
                && m.bodies[k].as_ref().is_some_and(|f| f.opt_size == OptSize::None && f.layout.len() >= 3 && f.sig.variadic_from.is_none())
        })
        .collect();
    if candidates.is_empty() {
        return false;
    }
    let analyze_one = |k: usize| {
        let f = m.bodies[k].as_ref().unwrap();
        let mut p = plan(f, &m.decls, budget, win64, shrink_wrap);
        let mut replacement = None;
        // An edge that hands a stack address to the rest keeps its block
        // from being kept: try with such edges in blocks of their own.
        if p.as_ref().is_err_and(|&why| why == ADDRESSES) && passes_address(f) {
            let mut split = f.clone();
            split_address_edges(&mut split);
            if let Ok(q) = plan(&split, &m.decls, budget, win64, shrink_wrap) {
                replacement = Some(split);
                p = Ok(q);
            }
        }
        p.map(|p| (replacement, p))
    };
    let n = candidates.len();
    let threads = forge_ir::threads::limit().min(n / 16 + 1);
    let plans: Vec<_> = if threads <= 1 {
        candidates.iter().map(|&k| analyze_one(k)).collect()
    } else {
        let out: Vec<_> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let result = analyze_one(candidates[i]);
                *out[i].lock().unwrap() = Some(result);
            }
        });
        out.into_iter().map(|slot| slot.into_inner().unwrap().unwrap()).collect()
    };

    // Materialize split pairs in deterministic FuncId order.
    let mut work: Vec<(usize, FuncId, Function, Function, bool)> = Vec::new();
    // Debug info: where each function's entry is (built for the first split).
    let mut debug_at: Option<FxHashMap<FuncId, usize>> = None;
    for (k, planned) in candidates.into_iter().zip(plans) {
        let Ok((replacement, p)) = planned else { continue };
        let id = FuncId::new(k);
        let name = format!("{}.slow", m.decls.func(id).name);
        if m.decls.func_by_name(&name).is_some() {
            continue;
        }
        let nounwind = m.decls.func(id).nounwind;
        let target_features = m.decls.func(id).target_features.clone();
        let mut f = replacement.unwrap_or_else(|| m.bodies[k].take().unwrap());
        m.bodies[k] = None;
        let (mut g, slots) = slow_half(&f, &p, &name);
        if f.pgo_entry_count.is_some() {
            let slow_cnt: u64 = p
                .targets
                .iter()
                .map(|&t| f.pgo_block_counts.get(t.index()).copied().unwrap_or(0))
                .fold(0u64, u64::saturating_add);
            g.pgo_entry_count = Some(slow_cnt);
            if slow_cnt == 0 {
                g.pgo_block_counts = vec![0; g.blocks.len()];
            }
        }
        let slow = m.declare_func(&name, g.sig.clone(), Linkage::Local);
        m.decls.funcs[slow.index()].inline = InlineHint::Never;
        m.decls.funcs[slow.index()].nounwind = nounwind;
        m.decls.funcs[slow.index()].target_features = target_features;
        // Clone debug entry so `f.slow` gets its own line table under the new symbol.
        if let Some(dbg) = m.decls.debug.as_deref_mut() {
            let at = debug_at.get_or_insert_with(|| dbg.funcs.iter().enumerate().map(|(i, d)| (d.func, i)).collect());
            if let Some(&i) = at.get(&id) {
                let entry = DebugFunc { func: slow, linkage_name: name.clone(), ..dbg.funcs[i].clone() };
                dbg.funcs.push(entry);
            }
        }
        fast_half(&mut f, &p, slow);
        work.push((k, slow, f, g, slots));
    }
    if work.is_empty() {
        return false;
    }
    let decls = &m.decls;
    let cx = PassCtx { decls, level, attrs: None };
    let clean_pair = |(_, _, f, g, slots): &mut (usize, FuncId, Function, Function, bool)| {
        let passes: [&[&str]; 2] = [if *slots { &["sroa", "dce", "cfg_simplify", "layout", "compact"] } else { &["layout", "compact"] }, &["dce", "cfg_simplify", "layout", "compact"]];
        for (func, list) in [g, f].into_iter().zip(passes) {
            for name in list {
                (crate::pass_by_name(name).unwrap().run)(func, &cx);
            }
        }
    };
    let nw = work.len();
    let wthreads = forge_ir::threads::limit().min(nw / 2 + 1);
    if wthreads <= 1 {
        for item in &mut work {
            clean_pair(item);
        }
    } else {
        type CleanWorkItem = (usize, FuncId, Function, Function, bool);
        let slots: Vec<std::sync::Mutex<Option<CleanWorkItem>>> =
            work.into_iter().map(|w| std::sync::Mutex::new(Some(w))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(wthreads, || {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                let mut item = slot.lock().unwrap().take().unwrap();
                clean_pair(&mut item);
                *slot.lock().unwrap() = Some(item);
            }
        });
        work = slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect();
    }
    for (k, slow, f, g, _) in work {
        m.bodies[k] = Some(f);
        m.define_func(slow, g);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::parse;

    fn run_case(src: &str, x86_64: bool, win64: bool) -> (Module, bool) {
        let mut m = parse(src);
        m.decls.x86_64 = x86_64;
        let changed = run_with(&mut m, OptLevel::O3, Budget { cost: 8, shared: 8 }, win64, true);
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        (m, changed)
    }

    fn int_args_ir(n: usize, live_start: usize) -> String {
        let work_tys = vec!["i64"; n - live_start].join(", ");
        let fn_tys = vec!["i64"; n].join(", ");
        let params = (0..n).map(|i| format!("v{i}: i64")).collect::<Vec<_>>().join(", ");
        let args = (live_start..n).map(|i| format!("v{i}")).collect::<Vec<_>>().join(", ");
        let last = n - 1;
        format!(
            "decl @work({work_tys}) -> i64 import\nfunc @f({fn_tys}) -> i64 export {{\nblock0({params}):\n  brif v0, block1, block2\nblock1:\n  a = iadd v1, v{last}\n  return a\nblock2:\n  r = call @work({args})\n  return r\n}}\n"
        )
    }

    #[test]
    fn fastpath_enforces_x86_sysv_6_int_cap_win64_4_cap_and_byval_trim() {
        // (n_params, live_start, x86_64, win64, expected_slow_params)
        for (n, live_start, x86_64, win64, expect) in [
            (6, 0, true, false, Some(6)),
            (6, 0, true, true, None),
            (7, 0, true, false, None),
            (7, 0, false, false, Some(7)),
            (7, 1, true, false, Some(6)),
            (4, 0, true, true, Some(4)),
            (5, 0, true, true, None),
            (5, 0, true, false, Some(5)),
        ] {
            let (m, changed) = run_case(&int_args_ir(n, live_start), x86_64, win64);
            assert_eq!(changed, expect.is_some(), "n={n} live_start={live_start} x86={x86_64} win64={win64}");
            if let Some(k) = expect {
                assert_eq!(m.decls.func(m.decls.func_by_name("f.slow").unwrap()).sig.params.len(), k);
            }
        }

        // `ByVal` forces the trim path and kept `ByVal` params become `Normal` pointers.
        let byval_case = r#"
decl @work(i64, i64) -> i64 import
func @with_byval(i64, i64 byval 32 8, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  brif v0, block1, block2
block1:
  a = iadd v0, v2
  return a
block2:
  r = call @work(v1, v2)
  return r
}
"#;
        let (m, changed) = run_case(byval_case, true, false);
        assert!(changed);
        let slow_sig = &m.decls.func(m.decls.func_by_name("with_byval.slow").unwrap()).sig;
        assert_eq!(slow_sig.params.len(), 2);
        assert!(slow_sig.params.iter().all(|p| p.purpose == ArgPurpose::Normal), "{slow_sig:?}");
    }

    #[test]
    fn fastpath_skips_opt_size_functions_in_o3_module() {
        let body = "block0(v0: i64, v1: i64):\n  brif v0, block1, block2\nblock1:\n  a = iadd v0, v1\n  return a\nblock2:\n  r = call @work(v0, v1)\n  return r\n";
        let src = format!(
            "decl @work(i64, i64) -> i64 import\nfunc @o3_fn(i64, i64) -> i64 export {{\n{body}}}\nfunc @size_fn(i64, i64) -> i64 export {{\n  opt_cap 2\n  opt_size s\n{body}}}\n"
        );
        let mut m = parse(&src);
        assert!(run_with(&mut m, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, false));
        assert!(m.decls.func_by_name("o3_fn.slow").is_some());
        assert!(m.decls.func_by_name("size_fn.slow").is_none());
    }

    #[test]
    fn trivial_const_store_early_exit_does_not_split_main_body() {
        let mut m = parse(
            r#"
decl @work(i64, i64) -> i64 import
func @format_like(i64, i64) -> i64 export {
  opt_cap 2
block0(out: i64, flag: i64):
  brif flag, block1, block2
block1:
  k = iconst.i32 1234
  store k, out
  r0 = iconst.i64 3
  return r0
block2:
  a = call @work(out, flag)
  jump block3(a)
block3(x: i64):
  k1 = iconst.i64 1
  nx = isub x, k1
  done = icmp eq nx, k1
  brif done, block4, block3(nx)
block4:
  return x
}
"#,
        );
        let _ = run_with(&mut m, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true);
        assert!(m.decls.func_by_name("format_like.slow").is_none());
    }
}
