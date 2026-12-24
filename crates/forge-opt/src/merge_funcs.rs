//! Merge equivalent local monomorphizations on compact, numbered SSA.
//! Direct duplicates merge via bisimulation pre-late (matching `opt_cap`, `opt_size`,
//! `pre_opt`, and arg facts) and post-late (intersecting arg facts); PGO counts sum into
//! the representative. Parameterized and shared-callee passes factor differing constants,
//! symbol addresses, or bindable callees into trailing arguments (`FORGE_NO_ICF` disables
//! direct ICF; `MustTail` and `opt_cap == 1` functions keep their bodies).
use std::hash::{Hash, Hasher};
use std::sync::{OnceLock, atomic::{AtomicUsize, Ordering}};

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHasher};
use smallvec::SmallVec;

/// Marker for guaranteed Wasm tail calls (`become`). Functions holding one keep
/// their bodies so forwarding thunks cannot add frames or lose the literal callee.
#[derive(Clone, Copy)]
struct MustTail(Option<FuncId>);

impl MustTail {
    fn new(decls: &ModuleDecls) -> Self {
        Self(decls.func_by_name(forge_ir::wasm_intrinsic::MUSTTAIL).filter(|&id| decls.func(id).linkage == Linkage::Import))
    }

    /// Whether `f` holds a guaranteed tail call.
    fn in_body(self, f: &Function) -> bool {
        self.0.is_some_and(|marker| f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == marker)))
    }
}

/// Keep `opt-level=1` crate functions (`opt_cap == 1`) unmerged under LTO for backtraces.
fn keeps_identity(f: &Function) -> bool {
    f.opt_cap == 1
}

/// Deduplicate identical local anonymous read-only data (`__forge_alloc.*`)
/// to a fixed point so outlining and function merging see unified `DataId`s.
pub(crate) fn dedup_anon_data(m: &mut Module) {
    let nd = m.decls.datas.len();
    if nd < 2 {
        return;
    }
    let is_anon = |d: &DataDecl| {
        d.linkage == Linkage::Local
            && d.kind == DataKind::ReadOnly
            && !d.bytes.is_empty()
            && d.name.starts_with("__forge_alloc.")
    };
    let mut canon: Vec<u32> = (0..nd as u32).collect();
    let mut any = false;
    type DataKey<'a> = (&'a [u8], u32, SmallVec<[(u32, Symbol, i64); 4]>);
    // Iterate to a fixed point (usually 2 rounds: leaf strings, then Location/slices referencing them).
    for _ in 0..4 {
        let mut seen: FxHashMap<DataKey<'_>, u32> =
            FxHashMap::with_capacity_and_hasher(nd, Default::default());
        let mut round_changed = false;
        for i in 0..nd {
            if canon[i] as usize != i {
                continue;
            }
            let d = &m.decls.datas[i];
            if !is_anon(d) {
                continue;
            }
            let relocs: SmallVec<[(u32, Symbol, i64); 4]> = d
                .relocs
                .iter()
                .map(|r| {
                    let sym = match r.target {
                        Symbol::Data(t) => Symbol::Data(DataId::new(canon[t.index()] as usize)),
                        other => other,
                    };
                    (r.offset, sym, r.addend)
                })
                .collect();
            match seen.entry((&d.bytes[..], d.align, relocs)) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    canon[i] = *e.get();
                    round_changed = true;
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(i as u32);
                }
            }
        }
        if !round_changed {
            break;
        }
        any = true;
        for i in 0..nd {
            canon[i] = canon[canon[i] as usize];
        }
    }
    if !any {
        return;
    }
    for d in &mut m.decls.datas {
        for r in &mut d.relocs {
            if let Symbol::Data(t) = &mut r.target {
                *t = DataId::new(canon[t.index()] as usize);
            }
        }
    }
    for f in m.bodies.iter_mut().flatten() {
        for inst in &mut f.insts {
            if let InstData::SymbolAddr { sym: Symbol::Data(t), .. } = inst {
                *t = DataId::new(canon[t.index()] as usize);
            }
        }
    }
}

// Keep FP operand order intact to preserve NaN payloads.
fn canonical_inst(mut d: InstData) -> InstData {
    match &mut d {
        InstData::Binary { op, args } if op.is_commutative() && !op.is_float() && args[1] < args[0] => {
            args.swap(0, 1);
        }
        InstData::Icmp { cc, args } if args[1] < args[0] => {
            *cc = cc.swap();
            args.swap(0, 1);
        }
        _ => {}
    }
    d
}

fn same_tables(f: &Function, g: &Function) -> bool {
    f.sig == g.sig
        && f.aarch64_fp16 == g.aarch64_fp16
        && f.stack_protector == g.stack_protector
        && f.insts.len() == g.insts.len()
        && f.values == g.values
        && f.results == g.results
        && f.pool == g.pool
        && f.layout == g.layout
        && f.blocks.len() == g.blocks.len()
        && f.blocks
            .iter()
            .zip(&g.blocks)
            .all(|(a, b)| a.params == b.params && a.insts == b.insts)
        && f.sigs == g.sigs
        && f.slots == g.slots
        && f.switches == g.switches
}

fn same_pre_late_facts(f: &Function, g: &Function) -> bool {
    f.opt_cap == g.opt_cap
        && f.opt_size == g.opt_size
        && f.pre_opt == g.pre_opt
        && f.ro_args == g.ro_args
        && f.noalias_args == g.noalias_args
        && f.deref_args == g.deref_args
}

/// Intersect `f`'s argument facts with `g` so shared bodies only rely on common facts.
fn keep_shared_arg_facts(f: &mut Function, g: &Function) {
    let keep = |facts: &mut Vec<(u32, u32)>, other: &[(u32, u32)]| {
        facts.retain_mut(|(arg, bytes)| {
            let shared = other.iter().find(|o| o.0 == *arg);
            *bytes = shared.map_or(0, |o| o.1.min(*bytes));
            shared.is_some()
        });
    };
    keep(&mut f.ro_args, &g.ro_args);
    keep(&mut f.deref_args, &g.deref_args);
    f.noalias_args.retain(|arg| g.noalias_args.contains(arg));
}

/// Deterministic DFS preorder of `f`'s blocks invariant under PGO layout permutations.
fn canon_dfs_blocks(f: &Function) -> Vec<Block> {
    let mut order = Vec::with_capacity(f.layout.len());
    let Some(entry) = f.entry_block() else {
        return order;
    };
    let mut visited = BitSet::new(f.blocks.len());
    let mut stack: SmallVec<[Block; 16]> = SmallVec::new();
    stack.push(entry);
    while let Some(b) = stack.pop() {
        if !visited.insert(b.index()) {
            continue;
        }
        order.push(b);
        let succs = f.successors(b);
        for &s in succs.iter().rev() {
            if !visited.contains(s.index()) {
                stack.push(s);
            }
        }
    }
    if order.len() < f.layout.len() {
        for &b in &f.layout {
            if visited.insert(b.index()) {
                order.push(b);
            }
        }
    }
    order
}

type CanonView = Option<(Function, Vec<Block>)>;

/// Returns `(compacted_clone, canon_to_orig)` in canonical DFS order, or `None` if already identity.
fn canonicalize_for_merge(f: &Function) -> CanonView {
    if f.layout.is_empty() {
        return None;
    }
    let canon = canon_dfs_blocks(f);
    let is_identity = canon == f.layout
        && f.layout.len() == f.blocks.len()
        && f.layout.iter().enumerate().all(|(k, &b)| b.index() == k);
    if is_identity {
        return None;
    }
    let mut clone = f.clone();
    clone.layout = canon.clone();
    crate::compact::compact(&mut clone);
    Some((clone, canon))
}

/// Hash one instruction using only block-permutation-invariant fields.
fn coarse_inst_hash(f: &Function, i: Inst, is_cand: &[bool]) -> u64 {
    let mut h = FxHasher::default();
    let d = *f.inst(i);
    std::mem::discriminant(&d).hash(&mut h);
    for v in f.inst_results(i) {
        f.value_type(v).hash(&mut h);
    }
    match d {
        InstData::Iconst { ty, imm } => (ty, imm).hash(&mut h),
        InstData::Fconst { ty, bits } => (ty, bits).hash(&mut h),
        InstData::Unary { op, ty, .. } => (op, ty).hash(&mut h),
        InstData::Binary { op, .. } => op.hash(&mut h),
        InstData::Overflow { op, .. } => op.hash(&mut h),
        InstData::Icmp { cc, .. } => {
            // `canonical_inst` may swap operands and invert `cc` when
            // renumbered value IDs invert order across block permutations.
            let a = cc as u8;
            let b = cc.swap() as u8;
            (a.min(b), a.max(b)).hash(&mut h);
        }
        InstData::Fcmp { cc, .. } => cc.hash(&mut h),
        InstData::Load { ty, flags, offset, .. } => (ty, flags, offset).hash(&mut h),
        InstData::Store { flags, offset, .. } => (flags, offset).hash(&mut h),
        InstData::StackAddr { slot, offset } => (f.slots[slot.index()], offset).hash(&mut h),
        InstData::Lifetime { kind, slot } => (kind, f.slots[slot.index()]).hash(&mut h),
        InstData::SymbolAddr { sym, offset } => (sym, offset).hash(&mut h),
        InstData::TlsAddr { data } => data.hash(&mut h),
        InstData::Call { callee, args } => {
            let masked = if is_cand[callee.index()] {
                FuncId::new(CAND_PLACEHOLDER as usize)
            } else {
                callee
            };
            (masked, args.len).hash(&mut h);
        }
        InstData::CallIndirect { sig, args, .. } => {
            f.sigs[sig.index()].hash(&mut h);
            args.len.hash(&mut h);
        }
        InstData::MemOp { kind, .. } => kind.hash(&mut h),
        InstData::AtomicLoad { ty, order, .. } => (ty, order).hash(&mut h),
        InstData::AtomicStore { order, .. } => order.hash(&mut h),
        InstData::AtomicRmw { op, ty, order, .. } => (op, ty, order).hash(&mut h),
        InstData::AtomicCas { ty, order, .. } => (ty, order).hash(&mut h),
        InstData::Fence { order } => order.hash(&mut h),
        InstData::Vconst { bits } => bits.hash(&mut h),
        InstData::Splat { shape, .. } | InstData::VBitmask { shape, .. } => shape.hash(&mut h),
        InstData::ExtractLane { shape, lane, .. } | InstData::InsertLane { shape, lane, .. } => {
            (shape, lane).hash(&mut h);
        }
        InstData::VUnary { op, shape, .. } => (op, shape).hash(&mut h),
        InstData::VBinary { op, shape, .. } | InstData::VReduce { op, shape, .. } => (op, shape).hash(&mut h),
        InstData::VIcmp { cc, shape, .. } => (cc, shape).hash(&mut h),
        InstData::VFcmp { cc, shape, .. } => (cc, shape).hash(&mut h),
        InstData::Shuffle { idx, .. } => idx.hash(&mut h),
        InstData::VHalf { hi, .. } => hi.hash(&mut h),
        InstData::Jump { dest } => dest.args.len.hash(&mut h),
        InstData::Brif { then_dest, else_dest, .. } => (then_dest.args.len, else_dest.args.len).hash(&mut h),
        InstData::Switch { table, .. } => {
            let sw = &f.switches[table.index()];
            (sw.cases.len(), sw.default.args.len).hash(&mut h);
            for &(lbl, bc) in &sw.cases {
                (lbl, bc.args.len).hash(&mut h);
            }
        }
        InstData::Return { args } => args.len.hash(&mut h),
        InstData::Trap { code } => code.hash(&mut h),
        InstData::Invoke { normal, unwind, catch } => (normal.args.len, unwind.args.len, catch).hash(&mut h),
        InstData::Select { .. }
        | InstData::VariadicStart
        | InstData::VSelect { .. }
        | InstData::VConcat { .. }
        | InstData::LandingPad => {}
    }
    h.finish()
}

/// Block-order-invariant coarse fingerprint for pre-bucketing PGO candidates.
fn coarse_pgo_fingerprint(
    f: &Function,
    decl: &FuncDecl,
    is_cand: &[bool],
    pre_late: bool,
    dispatch_key: Option<(FuncId, Block)>,
) -> u64 {
    let mut h = FxHasher::default();
    f.sig.hash(&mut h);
    f.aarch64_fp16.hash(&mut h);
    f.stack_protector.hash(&mut h);
    (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align, decl.inline).hash(&mut h);
    decl.target_features.hash(&mut h);
    dispatch_key.hash(&mut h);
    if pre_late {
        f.opt_cap.hash(&mut h);
        f.opt_size.hash(&mut h);
        f.pre_opt.hash(&mut h);
        f.ro_args.hash(&mut h);
        f.noalias_args.hash(&mut h);
        f.deref_args.hash(&mut h);
    }
    f.layout.len().hash(&mut h);
    let mut total_params = 0usize;
    let mut total_insts = 0usize;
    let mut block_sum = 0u64;
    let mut block_xor = 0u64;
    for &b in &f.layout {
        let bd = &f.blocks[b.index()];
        total_params += bd.params.len();
        total_insts += bd.insts.len();
        let mut bh = FxHasher::default();
        bd.params.len().hash(&mut bh);
        for &p in &bd.params {
            f.value_type(p).hash(&mut bh);
        }
        bd.insts.len().hash(&mut bh);
        for &i in &bd.insts {
            coarse_inst_hash(f, i, is_cand).hash(&mut bh);
        }
        let bval = bh.finish();
        block_sum = block_sum.wrapping_add(bval);
        block_xor ^= bval.rotate_left(17);
    }
    (total_params, total_insts, block_sum, block_xor).hash(&mut h);
    h.finish()
}

fn add_pgo_block_count(a: u64, b: u64) -> u64 {
    use crate::pgo::{PGO_COUNT_MAX, PGO_COUNT_UNKNOWN};
    if a == PGO_COUNT_UNKNOWN || b == PGO_COUNT_UNKNOWN {
        PGO_COUNT_UNKNOWN
    } else {
        a.saturating_add(b).min(PGO_COUNT_MAX)
    }
}

/// Sum `dup`'s PGO entry and per-block counts into `rep` via canonical block indices.
fn merge_pgo_counts(
    rep: &mut Function,
    dup: &Function,
    rep_canon: Option<&[Block]>,
    dup_canon: Option<&[Block]>,
) {
    let rep_orig_entry = rep.pgo_entry_count;
    let dup_orig_entry = dup.pgo_entry_count;
    rep.pgo_entry_count = match (rep_orig_entry, dup_orig_entry) {
        (Some(a), Some(b)) => Some(a.saturating_add(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let nb = rep_canon.map_or(rep.blocks.len(), |c| c.len());
    debug_assert_eq!(nb, dup_canon.map_or(dup.blocks.len(), |c| c.len()));
    let rep_block = |k: usize| rep_canon.map_or(Block::new(k), |c| c[k]);
    let dup_block = |k: usize| dup_canon.map_or(Block::new(k), |c| c[k]);

    match (rep.pgo_block_counts.is_empty(), dup.pgo_block_counts.is_empty()) {
        (true, true) => {}
        (false, false) => {
            if rep.pgo_block_counts.len() < rep.blocks.len() {
                rep.pgo_block_counts.resize(rep.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
            }
            for k in 0..nb {
                let rb = rep_block(k).index();
                let db = dup_block(k).index();
                let a = rep.pgo_block_counts[rb];
                let b = dup
                    .pgo_block_counts
                    .get(db)
                    .copied()
                    .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                rep.pgo_block_counts[rb] = add_pgo_block_count(a, b);
            }
        }
        (true, false) => {
            // If `rep` had a positive entry count with no per-block counts,
            // do not poison it with `dup`'s block counts (which may be all zero).
            if !rep_orig_entry.is_some_and(|c| c > 0) {
                let mut mapped = vec![0u64; rep.blocks.len()];
                for k in 0..nb {
                    let rb = rep_block(k).index();
                    let db = dup_block(k).index();
                    mapped[rb] = dup
                        .pgo_block_counts
                        .get(db)
                        .copied()
                        .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                }
                rep.pgo_block_counts = mapped;
            }
        }
        (false, true) => {
            // If `dup` had a positive entry count with no per-block counts,
            // `rep`'s per-block counts no longer reflect all executions.
            if dup_orig_entry.is_some_and(|c| c > 0) {
                rep.pgo_block_counts.clear();
            }
        }
    }
}

/// Sentinel class id used to mask candidate callees during structural bucketing.
const CAND_PLACEHOLDER: u32 = u32::MAX - 1;
const NOT_CAND: u32 = u32::MAX;

/// Structural fingerprint masking candidate direct callees with `CAND_PLACEHOLDER`.
fn structural_fingerprint(f: &Function, decl: &FuncDecl, is_cand: &[bool], pre_late: bool) -> u64 {
    let mut h = FxHasher::default();
    f.sig.hash(&mut h);
    f.aarch64_fp16.hash(&mut h);
    f.stack_protector.hash(&mut h);
    (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align).hash(&mut h);
        decl.target_features.hash(&mut h);
    if pre_late {
        f.opt_cap.hash(&mut h);
        f.opt_size.hash(&mut h);
        f.ro_args.hash(&mut h);
        f.noalias_args.hash(&mut h);
        f.deref_args.hash(&mut h);
    }
    f.pool.hash(&mut h);
    f.insts.len().hash(&mut h);
    for &d in &f.insts {
        let mut d = canonical_inst(d);
        if let InstData::Call { callee, .. } = &mut d
            && is_cand[callee.index()]
        {
            *callee = FuncId::new(CAND_PLACEHOLDER as usize);
        }
        d.hash(&mut h);
    }
    h.finish()
}

fn same_insts_modulo(f: &Function, g: &Function, class: &[u32]) -> bool {
    f.insts.len() == g.insts.len()
        && f.insts.iter().zip(&g.insts).all(|(&a, &b)| {
            let mut a = canonical_inst(a);
            let mut b = canonical_inst(b);
            if let (InstData::Call { callee: ca, .. }, InstData::Call { callee: cb, .. }) = (&mut a, &mut b) {
                let ka = class[ca.index()];
                let kb = class[cb.index()];
                if ka != NOT_CAND || kb != NOT_CAND {
                    if ka != kb {
                        return false;
                    }
                    *ca = FuncId::new(CAND_PLACEHOLDER as usize);
                    *cb = FuncId::new(CAND_PLACEHOLDER as usize);
                }
            }
            a == b
        })
}

/// Candidate callees per merge-group member in instruction order.
#[derive(Default)]
struct CandidateCallees {
    list: Vec<FuncId>,
    /// The range in `list` of each member, in the order of the groups.
    of_member: Vec<(u32, u32)>,
}

impl CandidateCallees {
    /// Add the callees of the next member, whose body is `f`.
    fn push(&mut self, f: &Function, is_cand: &[bool]) {
        self.extend(f.insts.iter().filter_map(|d| match *d {
            InstData::Call { callee, .. } if is_cand[callee.index()] => Some(callee),
            _ => None,
        }));
    }

    fn extend(&mut self, callees: impl Iterator<Item = FuncId>) {
        let start = self.list.len() as u32;
        self.list.extend(callees);
        self.of_member.push((start, self.list.len() as u32));
    }
}

/// Function in a merge group with its callee range in [`CandidateCallees`].
#[derive(Clone, Copy)]
struct Member {
    id: FuncId,
    callees: (u32, u32),
}

/// Contiguous runs of merge-group members split in place.
struct GroupRuns<'a> {
    callees: &'a [FuncId],
    members: Vec<Member>,
    /// The length of the run that starts at each position.
    len: Vec<u32>,
    next_class: u32,
    /// The runs split off in this round, with the class each one gets.
    fresh: Vec<(u32, u32)>,
}

impl GroupRuns<'_> {
    fn run(&self, start: usize) -> &[Member] {
        &self.members[start..start + self.len[start] as usize]
    }

    fn callees(&self, m: Member) -> &[FuncId] {
        &self.callees[m.callees.0 as usize..m.callees.1 as usize]
    }

    /// The start of every run between two run boundaries.
    fn starts(&self, from: usize, to: usize) -> impl Iterator<Item = usize> {
        let mut next = from;
        std::iter::from_fn(move || {
            let start = next;
            (start < to).then(|| {
                next += self.len[start] as usize;
                start
            })
        })
    }

    /// Split the run at `start` by callee-class sequence; returns whether it split.
    fn split(&mut self, start: usize, class: &[u32]) -> bool {
        let callees = self.callees;
        let run = &mut self.members[start..start + self.len[start] as usize];
        let first = run[0];
        if first.callees.0 == first.callees.1 {
            return false;
        }
        let classes = |m: Member| callees[m.callees.0 as usize..m.callees.1 as usize].iter().map(|c| class[c.index()]);
        let Some(odd) = run[1..].iter().position(|&m| !classes(m).eq(classes(first))) else {
            return false;
        };
        let odd = odd + 1;
        let mut lens: SmallVec<[u32; 8]> = SmallVec::from_slice(&[odd as u32, 1]);
        if odd + 1 < run.len() {
            let mut index: FxHashMap<SmallVec<[u32; 4]>, usize> = FxHashMap::default();
            index.insert(classes(first).collect(), 0);
            let mut parts: Vec<SmallVec<[Member; 2]>> = vec![SmallVec::from_slice(&run[..odd])];
            let mut list: Vec<u32> = Vec::new();
            for &m in &run[odd..] {
                list.clear();
                list.extend(classes(m));
                if let Some(&k) = index.get(list.as_slice()) {
                    parts[k].push(m);
                } else {
                    index.insert(SmallVec::from_slice(&list), parts.len());
                    parts.push(SmallVec::from_slice(&[m]));
                }
            }
            lens = parts.iter().map(|p| p.len() as u32).collect();
            for (slot, m) in run.iter_mut().zip(parts.into_iter().flatten()) {
                *slot = m;
            }
        }
        let mut at = start;
        for (k, len) in lens.into_iter().enumerate() {
            self.len[at] = len;
            if k > 0 {
                self.fresh.push((at as u32, self.next_class));
                self.next_class += 1;
            }
            at += len as usize;
        }
        true
    }

    /// End a round: every split in it saw the classes from before the round.
    fn commit(&self, class: &mut [u32]) {
        for &(start, cid) in &self.fresh {
            for m in self.run(start as usize) {
                class[m.id.index()] = cid;
            }
        }
    }
}

/// Full-scan rounds before switching to caller-list incremental refinement.
const FULL_ROUNDS: usize = 4;

/// Refine `multi` to bisimulation fixpoint (same callee classes in order).
/// After `FULL_ROUNDS`, only visits groups calling a function whose class changed.
fn refine_groups(
    multi: Vec<SmallVec<[FuncId; 2]>>,
    callees: &CandidateCallees,
    class: &mut [u32],
    next_class: u32,
) -> Vec<SmallVec<[FuncId; 2]>> {
    if callees.list.is_empty() {
        return multi;
    }
    let total = multi.iter().map(|g| g.len()).sum();
    debug_assert_eq!(callees.of_member.len(), total);
    let mut groups = GroupRuns {
        callees: &callees.list,
        members: Vec::with_capacity(total),
        len: vec![0; total],
        next_class,
        fresh: Vec::new(),
    };
    let mut ranges = callees.of_member.iter();
    for g in &multi {
        groups.len[groups.members.len()] = g.len() as u32;
        groups.members.extend(g.iter().zip(&mut ranges).map(|(&id, &callees)| Member { id, callees }));
    }
    let collect = |groups: &GroupRuns| {
        let runs = groups.starts(0, total).map(|p| groups.run(p)).filter(|r| r.len() > 1);
        runs.map(|r| r.iter().map(|m| m.id).collect()).collect()
    };
    let mut first_fresh = next_class;
    for _ in 0..FULL_ROUNDS {
        first_fresh = groups.next_class;
        groups.fresh.clear();
        let mut p = 0;
        while p < total {
            let next = p + groups.len[p] as usize;
            groups.split(p, class);
            p = next;
        }
        groups.commit(class);
        if groups.fresh.is_empty() {
            return collect(&groups);
        }
    }

    // 1-based run start for functions still in multi-member groups (0 = singleton).
    let mut owner = vec![0u32; class.len()];
    for p in groups.starts(0, total).filter(|&p| groups.len[p] > 1) {
        for m in groups.run(p) {
            owner[m.id.index()] = p as u32 + 1;
        }
    }
    // Reverse-call linked lists (entry 0 terminates).
    let mut last_call = vec![0u32; class.len()];
    let mut calls = vec![(FuncId::INVALID, 0u32)];
    let mut dirty: Vec<u32> = Vec::new();
    for p in groups.starts(0, total).filter(|&p| groups.len[p] > 1) {
        let mut changed = false;
        for &m in groups.run(p) {
            for c in groups.callees(m) {
                changed |= class[c.index()] >= first_fresh;
                let last = &mut last_call[c.index()];
                if owner[c.index()] != 0 && calls[*last as usize].0 != m.id {
                    calls.push((m.id, *last));
                    *last = calls.len() as u32 - 1;
                }
            }
        }
        if changed {
            dirty.push(p as u32);
        }
    }
    let mut marked = vec![false; total];
    while !dirty.is_empty() {
        groups.fresh.clear();
        for p in dirty.drain(..) {
            let p = p as usize;
            marked[p] = false;
            let end = p + groups.len[p] as usize;
            if groups.split(p, class) {
                for q in groups.starts(p, end) {
                    let run = groups.run(q);
                    for m in run {
                        owner[m.id.index()] = if run.len() > 1 { q as u32 + 1 } else { 0 };
                    }
                }
            }
        }
        groups.commit(class);
        for &(start, _) in &groups.fresh {
            for m in groups.run(start as usize) {
                let mut call = last_call[m.id.index()];
                while call != 0 {
                    let (caller, before) = calls[call as usize];
                    if let Some(p) = owner[caller.index()].checked_sub(1)
                        && !std::mem::replace(&mut marked[p as usize], true)
                    {
                        dirty.push(p);
                    }
                    call = before;
                }
            }
        }
        dirty.sort_unstable();
    }
    collect(&groups)
}

/// Strip unused trailing normal ABI params so equivalent monomorphizations match.
fn trim_unused_trailing_params(m: &mut Module, candidates: &[FuncId]) {
    let mut retained = FxHashMap::default();
    for &id in candidates {
        let f = m.bodies[id.index()].as_mut().unwrap();
        if f.sig.variadic_from.is_some() || f.sig.params.is_empty() || f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal) {
            continue;
        }
        let Some(entry) = f.entry_block() else { continue };
        let mut keep = 0;
        for (_, i) in f.layout_insts() {
            f.for_each_arg(i, |v| {
                if let ValueDef::Param(b, k) = f.value_def(f.resolve(v))
                    && b == entry
                {
                    keep = keep.max(usize::from(k) + 1);
                }
            });
            if keep == f.sig.params.len() {
                break;
            }
        }
        if keep == f.sig.params.len() {
            continue;
        }
        f.sig.params.truncate(keep);
        f.blocks[entry.index()].params.truncate(keep);
        f.ro_args.retain(|&(k, _)| (k as usize) < keep);
        f.noalias_args.retain(|&k| (k as usize) < keep);
        f.deref_args.retain(|&(k, _)| (k as usize) < keep);
        m.decls.funcs[id.index()].sig.params.truncate(keep);
        retained.insert(id, keep as u32);
    }
    if retained.is_empty() {
        return;
    }
    for (k, body) in m.bodies.iter_mut().enumerate() {
        let Some(f) = body else { continue };
        let mut changed = retained.contains_key(&FuncId::new(k));
        for d in &mut f.insts {
            if let InstData::Call { callee, args } = d
                && let Some(&len) = retained.get(callee)
            {
                *args = ValueList { len, ..*args };
                changed = true;
            }
        }
        if changed {
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    }
}

struct DispatchHelpers {
    // Switch identity and explicit destination of the helper's call.
    arms: FxHashMap<FuncId, ((FuncId, Block), Block)>,
    few_sites: usize,
}

/// Merge identical direct callees across wide switch arms (`>= 16` cases).
pub(crate) fn merge_dispatch_helpers(m: &mut Module, few_sites: usize) {
    let mut arms = FxHashMap::default();
    for (caller, f) in m.defined_funcs() {
        if f.layout.len() < 16 || f.switches.is_empty() {
            continue;
        }
        let mut seen = BitSet::new(f.blocks.len());
        for &b in &f.layout {
            let Some(InstData::Switch { table, .. }) = f.terminator(b).map(|t| f.inst(t)) else { continue };
            let cases = &f.switches[table.index()].cases;
            if cases.len() < 16 {
                continue;
            }
            // Pre-bucket by body length to skip undersized groups cheaply.
            let mut sizes = FxHashMap::<usize, Vec<_>>::default();
            for (_, arm) in cases {
                if seen.insert(arm.block.index()) {
                    for &i in f.block_insts(arm.block) {
                        if let InstData::Call { callee, .. } = *f.inst(i)
                            && let Some(body) = m.body(callee)
                            && m.decls.func(callee).linkage == Linkage::Local
                            && !matches!(m.decls.func(callee).inline, InlineHint::Always | InlineHint::Never)
                        {
                            sizes.entry(body.insts.len()).or_default().push((callee, arm.block));
                        }
                    }
                }
            }
            for group in sizes.values().filter(|g| g.len() > few_sites) {
                for &(callee, arm) in group {
                    arms.insert(callee, ((caller, b), arm));
                }
            }
        }
    }
    if arms.len() > few_sites {
        merge_direct_duplicates_impl(m, true, Some(DispatchHelpers { arms, few_sites }), forge_ir::threads::limit());
    }
}

#[cfg(test)]
fn merge_direct_duplicates_pre_late(m: &mut Module) {
    merge_direct_duplicates_pre_late_with_threads(m, forge_ir::threads::limit());
}

pub(crate) fn merge_direct_duplicates_pre_late_with_threads(m: &mut Module, max_threads: usize) {
    merge_direct_duplicates_impl(m, true, None, max_threads);
}

pub(crate) fn merge_direct_duplicates(m: &mut Module) {
    merge_direct_duplicates_with_threads(m, forge_ir::threads::limit());
}

fn merge_direct_duplicates_with_threads(m: &mut Module, max_threads: usize) {
    merge_direct_duplicates_impl(m, false, None, max_threads);
}

fn merge_direct_duplicates_impl(m: &mut Module, pre_late: bool, mut dispatch: Option<DispatchHelpers>, max_threads: usize) {
    // Entry points referenced outside direct calls.
    let nf = m.decls.funcs.len();
    let mut address_taken = BitSet::new(nf);
    if let Some(id) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        address_taken.insert(id.index());
    }
    for data in &m.decls.datas {
        for reloc in &data.relocs {
            if let Symbol::Func(id) = reloc.target {
                address_taken.insert(id.index());
            }
        }
    }
    let live_funcs: Vec<&Function> = m.defined_funcs().map(|(_, f)| f).collect();
    let addr_threads = max_threads.min(live_funcs.len() / 64 + 1);
    if let Some(h) = &mut dispatch {
        // Exclude multi-call helpers so they keep their own inlining opportunities.
        let mut seen = BitSet::new(nf);
        for f in &live_funcs {
            for (_, i) in f.layout_insts() {
                match *f.inst(i) {
                    InstData::SymbolAddr { sym: Symbol::Func(id), .. } => { address_taken.insert(id.index()); }
                    InstData::Call { callee, .. } if !seen.insert(callee.index()) => { h.arms.remove(&callee); }
                    _ => {}
                }
            }
        }
        if h.arms.len() <= h.few_sites {
            return;
        }
    } else if addr_threads <= 1 {
        for f in &live_funcs {
            for (_, i) in f.layout_insts() {
                if let InstData::SymbolAddr { sym: Symbol::Func(id), .. } = *f.inst(i) {
                    address_taken.insert(id.index());
                }
            }
        }
    } else {
        let chunk = live_funcs.len().div_ceil(addr_threads);
        let partials: Vec<std::sync::Mutex<Vec<usize>>> = (0..addr_threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next_chunk = AtomicUsize::new(0);
        let funcs_ref = &live_funcs;
        forge_ir::threads::run(addr_threads, || {
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= addr_threads {
                    break;
                }
                let start = (cid * chunk).min(funcs_ref.len());
                let end = (start + chunk).min(funcs_ref.len());
                let mut hit = Vec::new();
                for &f in &funcs_ref[start..end] {
                    for &b in &f.layout {
                        for &i in &f.blocks[b.index()].insts {
                            if let InstData::SymbolAddr { sym: Symbol::Func(id), .. } = f.insts[i.index()] {
                                hit.push(id.index());
                            }
                        }
                    }
                }
                *partials[cid].lock().unwrap() = hit;
            }
        });
        for p in partials {
            for x in p.into_inner().unwrap() {
                address_taken.insert(x);
            }
        }
    }
    // In whole-program mode (non-dispatch), address-taken duplicates shrink to forwarding thunks.
    let helpers = dispatch.as_ref();
    let allow_thunks = m.decls.whole_program && helpers.is_none();
    let personality = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality"));
    let candidates: Vec<_> = m.defined_funcs().filter_map(|(id, f)| {
        let decl = m.decls.func(id);
        (decl.linkage == Linkage::Local
            && helpers.is_none_or(|h| h.arms.contains_key(&id))
            && Some(id) != personality
            && decl.name != "rust_eh_personality"
            && (allow_thunks || (!address_taken.contains(id.index()) && decl.inline != InlineHint::Never))
            && !decl.name.starts_with("__forge_")
            && !keeps_identity(f)
            && decl.sig == f.sig).then_some(id)
    }).collect();
    if candidates.len() < 2 {
        return;
    }
    if !pre_late {
        let direct_only: Vec<_> = candidates.iter().copied().filter(|id| !address_taken.contains(id.index())).collect();
        trim_unused_trailing_params(m, &direct_only);
    }
    let mut is_cand = vec![false; nf];
    for &id in &candidates {
        is_cand[id.index()] = true;
    }
    let module_has_pgo = candidates.iter().any(|&id| {
        m.body(id)
            .is_some_and(|f| f.pgo_entry_count.is_some() || !f.pgo_block_counts.is_empty())
    });
    // Step 1: coarse structural partition masking candidate callees (with
    // block-order-invariant pre-bucketing when PGO is present).
    let nc = candidates.len();
    let threads = max_threads.min(nc / 64 + 1);
    let all_same: Vec<u32> = is_cand.iter().map(|&c| if c { CAND_PLACEHOLDER } else { NOT_CAND }).collect();
    let mut class: Vec<u32> = vec![NOT_CAND; nf];
    let mut multi: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
    let mut callees = CandidateCallees::default();
    let mut canon_blocks: FxHashMap<FuncId, Vec<Block>> = FxHashMap::default();
    let next_class: u32;

    if !module_has_pgo {
        let hashes: Vec<u64> = if threads <= 1 {
            candidates
                .iter()
                .map(|&id| structural_fingerprint(m.body(id).unwrap(), m.decls.func(id), &is_cand, pre_late))
                .collect()
        } else {
            let out: Vec<std::sync::atomic::AtomicU64> = (0..nc).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let next = AtomicUsize::new(0);
            let m_ref = &*m;
            let is_cand_ref = &is_cand;
            forge_ir::threads::run(threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let id = candidates[k];
                    let h = structural_fingerprint(m_ref.body(id).unwrap(), m_ref.decls.func(id), is_cand_ref, pre_late);
                    out[k].store(h, Ordering::Relaxed);
                }
            });
            out.into_iter().map(|a| a.into_inner()).collect()
        };
        let mut groups: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
        let mut buckets = FxHashMap::<u64, SmallVec<[u32; 1]>>::with_capacity_and_hasher(nc, Default::default());
        for (&id, h) in candidates.iter().zip(hashes) {
            let f = m.body(id).unwrap();
            let decl = m.decls.func(id);
            let key = helpers.map_or(h, |d| {
                let mut hash = FxHasher::default();
                (h, d.arms[&id].0).hash(&mut hash);
                hash.finish()
            });
            let bucket = buckets.entry(key).or_default();
            if let Some(&gid) = bucket.iter().find(|&&gid| {
                let rep = groups[gid as usize][0];
                if helpers.is_some_and(|h| h.arms[&id].0 != h.arms[&rep].0) {
                    return false;
                }
                let d = m.decls.func(rep);
                let g = m.body(rep).unwrap();
                // Keep distinct inline hints apart so late/tiny passes respect `never`/`always`.
                (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align, decl.inline)
                    == (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align, d.inline)
                    && decl.target_features == d.target_features
                    && same_tables(f, g)
                    && (!pre_late || same_pre_late_facts(f, g))
                    && (m.decls.whole_program || f.emit_order == g.emit_order)
                    && same_insts_modulo(f, g, &all_same)
            }) {
                class[id.index()] = gid;
                groups[gid as usize].push(id);
            } else {
                let gid = groups.len() as u32;
                class[id.index()] = gid;
                groups.push(SmallVec::from_slice(&[id]));
                bucket.push(gid);
            }
        }
        multi = groups.into_iter().filter(|g| g.len() > 1).collect();
        if multi.is_empty() {
            return;
        }
        next_class = nc as u32;
        // Extract candidate callee sequences aligned 1:1 per structural group.
        for grp in &multi {
            for &id in grp {
                callees.push(m.body(id).unwrap(), &is_cand);
            }
        }
    } else {
        let coarse_keys: Vec<u64> = if threads <= 1 {
            candidates
                .iter()
                .map(|&id| {
                    let dk = helpers.map(|h| h.arms[&id].0);
                    coarse_pgo_fingerprint(m.body(id).unwrap(), m.decls.func(id), &is_cand, pre_late, dk)
                })
                .collect()
        } else {
            let out: Vec<std::sync::atomic::AtomicU64> = (0..nc).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let next = AtomicUsize::new(0);
            let m_ref = &*m;
            let is_cand_ref = &is_cand;
            forge_ir::threads::run(threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let id = candidates[k];
                    let dk = helpers.map(|h| h.arms[&id].0);
                    let h = coarse_pgo_fingerprint(m_ref.body(id).unwrap(), m_ref.decls.func(id), is_cand_ref, pre_late, dk);
                    out[k].store(h, Ordering::Relaxed);
                }
            });
            out.into_iter().map(|a| a.into_inner()).collect()
        };
        let mut coarse_groups: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
        let mut coarse_map = FxHashMap::<u64, usize>::with_capacity_and_hasher(nc, Default::default());
        for (&id, key) in candidates.iter().zip(coarse_keys) {
            match coarse_map.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    coarse_groups[*e.get()].push(id);
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    let idx = coarse_groups.len();
                    e.insert(idx);
                    coarse_groups.push(SmallVec::from_slice(&[id]));
                }
            }
        }
        let mut next_gid = 0u32;
        for cgrp in coarse_groups {
            if cgrp.len() == 1 {
                class[cgrp[0].index()] = next_gid;
                next_gid += 1;
                continue;
            }
            let c_len = cgrp.len();
            let c_threads = threads.min(c_len / 64 + 1);
            let (hashes, mut views): (Vec<u64>, Vec<CanonView>) = if c_threads <= 1 {
                let mut hashes = Vec::with_capacity(c_len);
                let mut views = Vec::with_capacity(c_len);
                for &id in &cgrp {
                    let orig = m.body(id).unwrap();
                    let canon = canonicalize_for_merge(orig);
                    let view = canon.as_ref().map_or(orig, |(f, _)| f);
                    hashes.push(structural_fingerprint(view, m.decls.func(id), &is_cand, pre_late));
                    views.push(canon);
                }
                (hashes, views)
            } else {
                let slots: Vec<OnceLock<(u64, CanonView)>> = (0..c_len).map(|_| OnceLock::new()).collect();
                let next = AtomicUsize::new(0);
                let m_ref = &*m;
                let is_cand_ref = &is_cand;
                let cgrp_ref = &cgrp;
                forge_ir::threads::run(c_threads, || {
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= c_len {
                            break;
                        }
                        let id = cgrp_ref[k];
                        let orig = m_ref.body(id).unwrap();
                        let canon = canonicalize_for_merge(orig);
                        let view = canon.as_ref().map_or(orig, |(f, _)| f);
                        let h = structural_fingerprint(view, m_ref.decls.func(id), is_cand_ref, pre_late);
                        let _ = slots[k].set((h, canon));
                    }
                });
                let mut hashes = Vec::with_capacity(c_len);
                let mut views = Vec::with_capacity(c_len);
                for slot in slots {
                    let (h, c) = slot.into_inner().unwrap();
                    hashes.push(h);
                    views.push(c);
                }
                (hashes, views)
            };
            let mut local_groups: Vec<SmallVec<[usize; 2]>> = Vec::new();
            let mut fine_buckets = FxHashMap::<u64, SmallVec<[usize; 1]>>::with_capacity_and_hasher(c_len, Default::default());
            for (idx, (&id, h)) in cgrp.iter().zip(hashes).enumerate() {
                let f = views[idx].as_ref().map_or_else(|| m.body(id).unwrap(), |(f, _)| f);
                let decl = m.decls.func(id);
                let key = helpers.map_or(h, |d| {
                    let mut hash = FxHasher::default();
                    (h, d.arms[&id].0).hash(&mut hash);
                    hash.finish()
                });
                let bucket = fine_buckets.entry(key).or_default();
                if let Some(&lgid) = bucket.iter().find(|&&lgid| {
                    let rep_idx = local_groups[lgid][0];
                    let rep = cgrp[rep_idx];
                    if helpers.is_some_and(|h| h.arms[&id].0 != h.arms[&rep].0) {
                        return false;
                    }
                    let d = m.decls.func(rep);
                    let g = views[rep_idx].as_ref().map_or_else(|| m.body(rep).unwrap(), |(f, _)| f);
                    (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align, decl.inline)
                        == (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align, d.inline)
                        && decl.target_features == d.target_features
                        && same_tables(f, g)
                        && (!pre_late || same_pre_late_facts(f, g))
                        && same_insts_modulo(f, g, &all_same)
                }) {
                    local_groups[lgid].push(idx);
                } else {
                    let lgid = local_groups.len();
                    local_groups.push(SmallVec::from_slice(&[idx]));
                    bucket.push(lgid);
                }
            }
            for lgrp in local_groups {
                let gid = next_gid;
                next_gid += 1;
                for &idx in &lgrp {
                    class[cgrp[idx].index()] = gid;
                }
                if lgrp.len() > 1 {
                    let mut grp = SmallVec::with_capacity(lgrp.len());
                    for &idx in &lgrp {
                        let id = cgrp[idx];
                        grp.push(id);
                        let f = views[idx].as_ref().map_or_else(|| m.body(id).unwrap(), |(f, _)| f);
                        callees.push(f, &is_cand);
                        if let Some((_, order)) = views[idx].take() {
                            canon_blocks.insert(id, order);
                        }
                    }
                    multi.push(grp);
                }
            }
        }
        if multi.is_empty() {
            return;
        }
        next_class = next_gid;
    }
    // Step 2: bisimulation refinement to fixpoint.
    multi = refine_groups(multi, &callees, &mut class, next_class);
    // Keep small dispatch groups for the inliner's few-site budget.
    if let Some(h) = helpers {
        multi.retain(|g| {
            g.len() > h.few_sites
                && g.iter().map(|id| h.arms[id].1).collect::<rustc_hash::FxHashSet<_>>().len() > h.few_sites
        });
    }
    if multi.is_empty() {
        return;
    }
    let mut canonical: Vec<_> = (0..nf).map(FuncId::new).collect();
    let mut thunks: Vec<(FuncId, FuncId)> = Vec::new();
    let musttail = MustTail::new(&m.decls);
    for grp in multi {
        // Pick representative: address-taken first (avoids thunks), then highest PGO count,
        // then least restrictive `opt_size` (first member breaks ties deterministically).
        let rep = {
            let rep_key = |id: FuncId| {
                let body = m.body(id);
                (
                    address_taken.contains(id.index()),
                    body.and_then(|f| f.pgo_entry_count).unwrap_or(0),
                    u8::MAX - body.map_or(0, |f| f.opt_size.level()),
                )
            };
            let mut best = grp[0];
            let mut best_key = rep_key(best);
            for &id in &grp[1..] {
                let key = rep_key(id);
                if key > best_key {
                    best = id;
                    best_key = key;
                }
            }
            best
        };
        let rep_canon = canon_blocks.get(&rep).map(Vec::as_slice);
        let mut rep_body = m.bodies[rep.index()].take().unwrap();
        let nb = rep_canon.map_or(rep_body.blocks.len(), |c| c.len());
        let rep_block = |k: usize| rep_canon.map_or(Block::new(k), |c| c[k]);
        let mut all_cold: SmallVec<[bool; 16]> = (0..nb).map(|k| rep_body.blocks[rep_block(k).index()].cold).collect();
        let mut any_cold: SmallVec<[bool; 16]> = all_cold.clone();
        let mut best_emit_count = rep_body.pgo_entry_count.unwrap_or(0);
        let mut best_emit_order: Option<Vec<Block>> = None;
        for &dup in &grp {
            if dup == rep {
                continue;
            }
            let dup_canon = canon_blocks.get(&dup).map(Vec::as_slice);
            let dup_block = |k: usize| dup_canon.map_or(Block::new(k), |c| c[k]);
            let dup_body = m.body(dup).unwrap();
            // Don't let a size-opt/capped duplicate downgrade a speed-opt peer before `pgo_split`.
            if !pre_late {
                (rep_body.opt_cap, rep_body.opt_size) = crate::util::combine_opt_meta([&rep_body, dup_body]);
                // (Before the late passes, members have the same facts.)
                keep_shared_arg_facts(&mut rep_body, dup_body);
            }
            for k in 0..nb {
                let c = dup_body.blocks[dup_block(k).index()].cold;
                all_cold[k] &= c;
                any_cold[k] |= c;
            }
            if !dup_body.emit_order.is_empty() && dup_body.pgo_entry_count.unwrap_or(0) > best_emit_count {
                let mut dup_to_rep = vec![Block::INVALID; dup_body.blocks.len()];
                for k in 0..nb {
                    dup_to_rep[dup_block(k).index()] = rep_block(k);
                }
                let mapped: Vec<Block> = dup_body
                    .emit_order
                    .iter()
                    .filter_map(|&b| {
                        let t = dup_to_rep.get(b.index()).copied().unwrap_or(Block::INVALID);
                        t.is_valid().then_some(t)
                    })
                    .collect();
                if mapped.len() == rep_body.layout.len() {
                    best_emit_count = dup_body.pgo_entry_count.unwrap_or(0);
                    best_emit_order = Some(mapped);
                }
            }
            merge_pgo_counts(&mut rep_body, dup_body, rep_canon, dup_canon);
            canonical[dup.index()] = rep;
            if !address_taken.contains(dup.index()) {
                m.bodies[dup.index()] = None;
            } else if dup_body.num_live_insts() > 10
                && dup_body.sig.variadic_from.is_none()
                && dup_body.sig.call_conv == CallConv::default()
                && !dup_body.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
                // Address-taken musttail duplicate must keep its body.
                && !musttail.in_body(dup_body)
            {
                thunks.push((dup, rep));
            }
        }
        let entry_idx = rep_body.entry_block().map(|b| b.index());
        let hot_pgo = crate::pgo::has_hot_pgo(&rep_body);
        for k in 0..nb {
            let rb = rep_block(k).index();
            let zero_in_hot = hot_pgo
                && Some(rb) != entry_idx
                && rep_body.pgo_block_counts.get(rb).copied() == Some(0);
            // Preserve cold flags shared by all members (e.g. traps, landing pads).
            rep_body.blocks[rb].cold = if zero_in_hot { any_cold[k] } else { all_cold[k] };
        }
        if let Some(order) = best_emit_order {
            rep_body.emit_order = order;
        }
        m.bodies[rep.index()] = Some(rep_body);
    }
    for f in m.bodies.iter_mut().flatten() {
        for d in &mut f.insts {
            if let InstData::Call { callee, .. } = d {
                *callee = canonical[callee.index()];
            }
        }
    }
    for (dup, rep) in thunks {
        let d = m.decls.func(dup);
        let old = m.body(dup).unwrap();
        let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
        thunk.aarch64_fp16 = old.aarch64_fp16;
        thunk.stack_protector = old.stack_protector;
        thunk.opt_cap = old.opt_cap;
        thunk.opt_size = old.opt_size;
        thunk.pgo_entry_count = old.pgo_entry_count;
        if !old.pgo_block_counts.is_empty() {
            let entry_cnt = old
                .entry_block()
                .and_then(|eb| old.pgo_block_counts.get(eb.index()).copied())
                .or(old.pgo_entry_count)
                .unwrap_or(0);
            thunk.pgo_block_counts = vec![entry_cnt];
        } else if let Some(entry_cnt) = old.pgo_entry_count {
            thunk.pgo_block_counts = vec![entry_cnt];
        }
        if pre_late {
            thunk.ro_args = old.ro_args.clone();
            thunk.noalias_args = old.noalias_args.clone();
            thunk.deref_args = old.deref_args.clone();
        }
        let b = thunk.append_block();
        let vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
        let returns: Vec<_> = d.sig.returns.iter().map(|p| p.ty).collect();
        let list = thunk.make_list(&vals);
        let call = thunk.make_inst(InstData::Call { callee: rep, args: list }, &returns);
        thunk.append_inst(b, call);
        let rets: Vec<_> = thunk.inst_results(call).collect();
        let rlist = thunk.make_list(&rets);
        let ret = thunk.make_inst(InstData::Return { args: rlist }, &[]);
        thunk.append_inst(b, ret);
        m.define_func(dup, thunk);
    }
}

/// Run direct (if `run_direct`), parameterized, and shared-callee merging.
pub(crate) fn run_sized_inner(m: &mut Module, size_level: u8, run_direct: bool) {
    run_sized_inner_with_threads(m, size_level, run_direct, forge_ir::threads::limit());
}

fn run_sized_inner_with_threads(m: &mut Module, size_level: u8, run_direct: bool, max_threads: usize) {
    let timing = crate::options().time;
    let t0 = timing.then(std::time::Instant::now);
    if run_direct && std::env::var_os("FORGE_NO_ICF").is_none() {
        merge_direct_duplicates_with_threads(m, max_threads);
    }
    let direct_ms = t0.map(|t| t.elapsed().as_secs_f64() * 1e3);
    let allow_warm_param = size_level >= 1;
    let allow_warm_shared = size_level >= 2;
    let mut cached_uses = None;
    let t1 = timing.then(std::time::Instant::now);
    // Run parameterized merging first so callers stay direct rather than indirect.
    for _ in 0..3 {
        let (changed, uses) = merge_parameterized_with_uses(m, allow_warm_param, max_threads);
        if !changed {
            cached_uses = Some(uses);
            break;
        }
    }
    let param_ms = t1.map(|t| t.elapsed().as_secs_f64() * 1e3);
    let t2 = timing.then(std::time::Instant::now);
    merge_shared_callees_with_uses(m, cached_uses, allow_warm_shared, max_threads);
    let shared_ms = t2.map(|t| t.elapsed().as_secs_f64() * 1e3);
    if timing && let (Some(d), Some(p), Some(s)) = (direct_ms, param_ms, shared_ms) {
        eprintln!("  merge_funcs breakdown: direct={d:.1}ms param={p:.1}ms shared={s:.1}ms");
    }
}

/// Share cold / drop-glue / non-warm local bodies differing in up to two bindable
/// direct callees (plus constants/symbols) behind tail-call thunks to `forge.shared.*`.
/// Outside `-Oz`, skips PGO-hot bodies, small/medium non-cold table entries, warm
/// atomic drop glues, and calls inside non-cold loops.
fn merge_shared_callees_with_uses(m: &mut Module, cached_uses: Option<Uses>, allow_warm: bool, max_threads: usize) {
    let uses = cached_uses.unwrap_or_else(|| Uses::new_with_threads(m, max_threads));
    let musttail = MustTail::new(&m.decls);
    let candidates: Vec<(FuncId, &Function, &FuncDecl, bool)> = m
        .defined_funcs()
        .filter_map(|(id, f)| {
            let decl = m.decls.func(id);
            let size_opt = allow_warm || f.opt_size.level() >= 2;
            let warm_ok = size_opt && f.insts.len() >= 40;
            let is_cold = uses.cold_func[id.index()];
            let in_data = uses.in_data.contains(id.index());
            // Data-referenced entries have no direct callers (`uses.warm == 0`); outside `-Oz`,
            // treat them as non-cold unless large (> MAX_HOT_SHARED_TABLE_INSTS).
            let cold_only = is_cold || (uses.warm[id.index()] == 0 && (size_opt || !in_data));
            let large_table_ok = uses.warm[id.index()] == 0 && in_data && f.insts.len() > MAX_HOT_SHARED_TABLE_INSTS;
            if (!size_opt && is_pgo_hot(f))
                || !(warm_ok || cold_only || large_table_ok || decl.drop_glue)
                || (!size_opt
                    && !cold_only
                    && decl.drop_glue
                    && ((f.insts.len() <= MAX_HOT_DROP_ATOMIC_INSTS && has_warm_atomic_rmw(f))
                        || (in_data && warm_live_insts(f) <= SMALL_SHARED_TABLE_BODY)))
                || Some(id) == m.decls.personality
                || decl.name == "rust_eh_personality"
                || (decl.name.starts_with("__forge_") && !decl.name.starts_with("__forge_cold_"))
                || decl.name.starts_with("forge.")
                || crate::is_forge_cold_helper(&decl.name)
                || uses.calls_self.contains(id.index())
                || f.insts.len() < 16
                || decl.sig != f.sig
                || f.sig.variadic_from.is_some()
                || f.sig.call_conv != CallConv::default()
                || f.sig.params.len() >= 7
                || f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
                || decl.linkage != Linkage::Local
                || keeps_identity(f)
                // Every member becomes a thunk.
                || musttail.in_body(f)
            {
                return None;
            }
            let entry = f.entry_block()?;
            if f.layout.iter().any(|&b| f.successors(b).contains(&entry)) {
                return None;
            }
            let pgo_cold = f.pgo_entry_count == Some(0);
            let allow_loop_indirect = size_opt || cold_only || pgo_cold;
            Some((id, f, decl, allow_loop_indirect))
        })
        .collect();
    if candidates.len() < 2 {
        return;
    }
    let decls = &m.decls;
    let build = |&(id, f, decl, allow_loop_indirect): &(FuncId, &Function, &FuncDecl, bool)| {
        let mode = if allow_loop_indirect { BlankCalls::All } else { BlankCalls::OutsideLoops };
        (id, Skeleton::build(f, decl, decls, mode, false))
    };
    let threads = max_threads.min(candidates.len() / 32).max(1);
    let skels: Vec<(FuncId, Skeleton)> = if threads > 1 {
        let slots: Vec<_> = (0..candidates.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else { break };
                slots[index].get_or_init(|| build(candidate));
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        candidates.iter().map(build).collect()
    };
    let mut buckets = Vec::<Vec<usize>>::new();
    let mut keys = FxHashMap::<u64, usize>::default();
    for (si, (_, sk)) in skels.iter().enumerate() {
        if sk.calls.is_empty() {
            continue;
        }
        let h = sk.hash;
        let k = *keys.entry(h).or_insert_with(|| {
            buckets.push(Vec::new());
            buckets.len() - 1
        });
        buckets[k].push(si);
    }
    const MAX_SHARED_CALLEES: usize = 2;
    type SharedPlan = (Vec<usize>, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module| -> Vec<SharedPlan> {
        let mut out = Vec::new();
        let mut done = vec![false; bucket.len()];
        const MAX_MISSES: usize = 128;
        for (k, &rep_si) in bucket.iter().enumerate() {
            if done[k] {
                continue;
            }
            let (rep, ref rep_sk) = skels[rep_si];
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let size = f.num_live_insts() as isize;
            let ncalls = rep_sk.calls.len();
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![rep_si];
            type ParamCandidate = (isize, usize, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>);
            let mut call_varies = vec![false; ncalls];
            let mut const_varies = vec![false; nconsts];
            let mut best: ParamCandidate = (0, 0, Vec::new(), Vec::new());
            let mut misses = 0usize;
            for j in k + 1..bucket.len() {
                if done[j] {
                    continue;
                }
                let cand_si = bucket[j];
                let (cid, ref cand_sk) = skels[cand_si];
                let (g, d) = (m.body(cid).unwrap(), m.decls.func(cid));
                if (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align) != (r.nounwind, r.noreturn, r.cold, r.drop_glue, r.align)
                    || d.target_features != r.target_features
                    || !rep_sk.same_structure(cand_sk, f, g)
                {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                let mut call_tuples: Vec<SmallVec<[FuncId; 8]>> = Vec::new();
                let mut call_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                let mut too_many = false;
                for ci in 0..ncalls {
                    let c0 = rep_sk.calls[ci].1;
                    let differs = call_varies[ci] || cand_sk.calls[ci].1 != c0;
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[FuncId; 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        tup.push(skels[msi].1.calls[ci].1);
                    }
                    tup.push(cand_sk.calls[ci].1);
                    if let Some(pidx) = call_tuples.iter().position(|t| *t == tup) {
                        call_slots[pidx].push(ci);
                    } else {
                        if call_tuples.len() == MAX_SHARED_CALLEES || f.sig.params.len() + call_tuples.len() + 1 > MAX_REG_ARGS {
                            too_many = true;
                            break;
                        }
                        call_tuples.push(tup);
                        call_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many || call_slots.is_empty() {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                let mut const_tuples: Vec<SmallVec<[(InstData, Type); 8]>> = Vec::new();
                let mut const_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                for ci in 0..nconsts {
                    let c0 = (rep_sk.consts[ci].2, rep_sk.consts[ci].3);
                    let differs = const_varies[ci] || (cand_sk.consts[ci].2, cand_sk.consts[ci].3) != c0;
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[(InstData, Type); 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        let cm = &skels[msi].1.consts[ci];
                        tup.push((cm.2, cm.3));
                    }
                    tup.push((cand_sk.consts[ci].2, cand_sk.consts[ci].3));
                    if let Some(pidx) = const_tuples.iter().position(|t| *t == tup) {
                        const_slots[pidx].push(ci);
                    } else {
                        let extra = call_slots.len() + const_tuples.len() + 1;
                        if extra > MAX_EXTRA || f.sig.params.len() + extra > MAX_REG_ARGS {
                            too_many = true;
                            break;
                        }
                        const_tuples.push(tup);
                        const_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                for slots in &call_slots {
                    for &ci in slots {
                        call_varies[ci] = true;
                    }
                }
                for slots in &const_slots {
                    for &ci in slots {
                        const_varies[ci] = true;
                    }
                }
                group_si.push(cand_si);
                let thunk_cost = (2 * call_slots.len() + const_slots.len() + 2) as isize;
                let saved = (group_si.len() as isize - 1) * size - group_si.len() as isize * thunk_cost - 2;
                if saved > best.0 {
                    best = (saved, group_si.len(), call_slots, const_slots);
                }
            }
            let (saved, len, call_slots, const_slots) = best;
            if saved < MIN_PARAM_SAVED || call_slots.is_empty() {
                continue;
            }
            group_si.truncate(len);
            for &si in &group_si[1..] {
                done[bucket.iter().position(|&x| x == si).unwrap()] = true;
            }
            out.push((group_si, call_slots, const_slots));
        }
        out
    };
    let multi: Vec<_> = buckets.iter().filter(|b| b.len() > 1).collect();
    let b_threads = max_threads.min(multi.len()).max(1);
    let plans: Vec<SharedPlan> = if b_threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        forge_ir::threads::run(b_threads, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(multi[index], module));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        multi.into_iter().flat_map(|bucket| match_bucket(bucket, m)).collect()
    };
    for (group_si, call_slots, const_slots) in plans {
        let rep = skels[group_si[0]].0;
        let rep_sk = &skels[group_si[0]].1;
        let mut body = m.body(rep).unwrap().clone();
        (body.opt_cap, body.opt_size) = crate::util::combine_opt_meta(group_si.iter().filter_map(|&si| m.body(skels[si].0)));
        body.ro_args.clear();
        body.noalias_args.clear();
        body.deref_args.clear();
        body.name = merged_name(m, "forge.shared.", rep);
        let entry = body.entry_block().unwrap();
        // Reserve callee parameters first to match the thunk argument order.
        let mut indirect = Vec::new();
        for slots in &call_slots {
            let ptr_ty = body.ptr_ty();
            let p = body.append_block_param(entry, ptr_ty);
            body.sig.params.push(AbiParam::new(ptr_ty));
            let target_sig = m.decls.func(rep_sk.calls[slots[0]].1).sig.clone();
            let sig = SigRef::new(body.sigs.len());
            body.sigs.push(target_sig);
            for &ci in slots {
                let inst = rep_sk.insts[rep_sk.calls[ci].0 as usize];
                indirect.push((inst, p, sig));
            }
        }
        // Rewrite differing constant operands via trailing typed params.
        if !const_slots.is_empty() {
            let mut rewrites: FxHashMap<(Inst, u32), Value> = FxHashMap::default();
            for slots in &const_slots {
                let ty = rep_sk.consts[slots[0]].3;
                let p = body.append_block_param(entry, ty);
                body.sig.params.push(AbiParam::new(ty));
                for &ci in slots {
                    let (skel_op_idx, arg_k, _, _) = rep_sk.consts[ci];
                    let inst = rep_sk.insts[skel_op_idx as usize];
                    rewrites.insert((inst, arg_k), p);
                }
            }
            for &inst in &rep_sk.insts {
                let mut arg_k = 0u32;
                body.map_args(inst, |v| {
                    let k = arg_k;
                    arg_k += 1;
                    rewrites.get(&(inst, k)).copied().unwrap_or(v)
                });
            }
        }
        // Constant positions were recorded on direct calls. Indirect calls
        // visit the callee pointer before their argument list.
        for (inst, callee, sig) in indirect {
            let InstData::Call { args, .. } = *body.inst(inst) else { unreachable!() };
            *body.inst_mut(inst) = InstData::CallIndirect { callee, sig, args };
        }
        if !const_slots.is_empty() {
            crate::dce::dce(&mut body);
            crate::compact::compact(&mut body);
        }
        let helper_name = body.name.clone();
        let helper = m.declare_func(&helper_name, body.sig.clone(), Linkage::Local);
        let r = m.decls.func(rep).clone();
        let all_cold = group_si.iter().all(|&si| m.decls.func(skels[si].0).cold);
        let hd = &mut m.decls.funcs[helper.index()];
        hd.cold = all_cold;
        hd.nounwind = r.nounwind;
        hd.noreturn = r.noreturn;
        hd.drop_glue = r.drop_glue;
        hd.target_features = r.target_features;
        hd.align = r.align;
        if let Some(dbg) = m.decls.debug.as_deref_mut()
            && let Some(rep_dbg) = dbg.funcs.iter().find(|d| d.func == rep).cloned()
        {
            dbg.funcs.push(forge_ir::DebugFunc { func: helper, linkage_name: helper_name, ..rep_dbg });
        }
        let fp16 = (body.aarch64_fp16, body.stack_protector);
        let returns: Vec<_> = body.sig.returns.iter().map(|p| p.ty).collect();
        m.define_func(helper, body);
        for &si in &group_si {
            let (id, ref sk) = skels[si];
            let d = m.decls.func(id);
            let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
            (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
            if let Some(old) = m.body(id) {
                thunk.opt_cap = old.opt_cap;
                thunk.opt_size = old.opt_size;
            }
            let b = thunk.append_block();
            let mut vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
            let ptr_ty = thunk.ptr_ty();
            for slots in &call_slots {
                let target = sk.calls[slots[0]].1;
                let p = thunk.make_inst(InstData::SymbolAddr { sym: Symbol::Func(target), offset: 0 }, &[ptr_ty]);
                thunk.append_inst(b, p);
                vals.push(thunk.first_result(p));
            }
            for slots in &const_slots {
                let (_, _, data, ty) = sk.consts[slots[0]];
                let c = thunk.make_inst(data, &[ty]);
                thunk.append_inst(b, c);
                vals.push(thunk.first_result(c));
            }
            let list = thunk.make_list(&vals);
            let call = thunk.make_inst(InstData::Call { callee: helper, args: list }, &returns);
            thunk.append_inst(b, call);
            let res: Vec<_> = thunk.inst_results(call).collect();
            let list = thunk.make_list(&res);
            let ret = thunk.make_inst(InstData::Return { args: list }, &[]);
            thunk.append_inst(b, ret);
            m.define_func(id, thunk);
        }
    }
}

/// Operands a parameterized body may take from its callers, at most.
const MAX_EXTRA: usize = 6;
/// Smallest body worth sharing (instructions, dead ones included).
const MIN_PARAM_INSTS: usize = 8;
/// Non-cold live instruction floor for un-thunked vtable entries (param / shared).
const SMALL_TABLE_BODY: usize = 16;
const SMALL_SHARED_TABLE_BODY: usize = 24;
/// Size caps below which hot table / atomic / loop entries avoid merging outside `-Os`/`-Oz`.
const MAX_HOT_SHARED_TABLE_INSTS: usize = 48;
const MAX_HOT_DROP_ATOMIC_INSTS: usize = 64;
const MAX_HOT_PARAM_ATOMIC_INSTS: usize = 32;
const MAX_HOT_PARAM_LOOP_INSTS: usize = 128;
/// Minimum net live instructions saved to justify a merge.
const MIN_PARAM_SAVED: isize = 6;
/// Approximate register argument count (AArch64 / x86-64).
const MAX_REG_ARGS: usize = 8;

fn is_pgo_hot(f: &Function) -> bool {
    f.pgo_entry_count.is_some_and(|c| c > 0)
}

/// Live instructions in non-cold blocks of `f`.
fn warm_live_insts(f: &Function) -> usize {
    f.layout
        .iter()
        .filter(|&&b| !f.blocks[b.index()].cold)
        .map(|&b| f.block_insts(b).len())
        .sum()
}

/// Whether any non-cold block performs an atomic RMW or CAS.
fn has_warm_atomic_rmw(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        !f.blocks[b.index()].cold
            && f.block_insts(b)
                .iter()
                .any(|&i| matches!(*f.inst(i), InstData::AtomicRmw { .. } | InstData::AtomicCas { .. }))
    })
}

/// Whether `f`'s CFG contains a cycle reachable from its entry block.
/// When `skip_cold` is true, edges into cold blocks are ignored.
fn has_loop(f: &Function, skip_cold: bool) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    if skip_cold && f.blocks[entry.index()].cold {
        return false;
    }
    let n = f.blocks.len();
    if f.layout.len() <= 1 {
        return f.successors(entry).contains(&entry);
    }
    // 0 = unvisited, 1 = on DFS stack, 2 = finished.
    type DfsFrame = (Block, SmallVec<[Block; 2]>, usize);
    let mut state: SmallVec<[u8; 32]> = smallvec::smallvec![0u8; n];
    let mut stack: SmallVec<[DfsFrame; 32]> = smallvec::smallvec![(entry, f.successors(entry), 0)];
    state[entry.index()] = 1;
    while let Some((b, succs, idx)) = stack.last_mut() {
        if *idx < succs.len() {
            let s = succs[*idx];
            *idx += 1;
            if skip_cold && f.blocks[s.index()].cold {
                continue;
            }
            match state[s.index()] {
                0 => {
                    state[s.index()] = 1;
                    stack.push((s, f.successors(s), 0));
                }
                1 => return true,
                _ => {}
            }
        } else {
            state[b.index()] = 2;
            stack.pop();
        }
    }
    false
}

/// Non-cold blocks inside any loop of `f`, or `None` when `f` has no warm cycle.
fn warm_loop_blocks(f: &Function) -> Option<BitSet> {
    if !has_loop(f, true) {
        return None;
    }
    let ana = crate::util::analyses_loops(f);
    let dt = ana.dt();
    let loops = ana.li();
    let mut in_loop = BitSet::new(f.blocks.len());
    if !loops.loops.is_empty() {
        for &b in &f.layout {
            if !f.blocks[b.index()].cold && loops.loop_depth(b) > 0 {
                in_loop.insert(b.index());
            }
        }
    } else {
        // Irreducible cycle: conservatively mark all non-cold reachable blocks.
        for &b in &dt.rpo {
            if !f.blocks[b.index()].cold {
                in_loop.insert(b.index());
            }
        }
    }
    Some(in_loop)
}

/// Position where parameterized group members may differ (`i<=64` const or symbol).
fn variant_slot(d: InstData) -> bool {
    match d {
        InstData::Iconst { ty, .. } => ty.is_int() && ty.bits() <= 64,
        InstData::SymbolAddr { .. } => true,
        _ => false,
    }
}

/// Whether a shared body may pass `callee` as a pointer arg and call it indirectly.
/// Excludes variadics, `__forge_*` intrinsics, and on wasm32 imported functions
/// (post-link tools like wasm-bindgen rewrite import signatures on direct calls only).
fn bindable_callee(decls: &ModuleDecls, callee: FuncId) -> bool {
    let cd = decls.func(callee);
    cd.sig.variadic_from.is_none() && !cd.name.starts_with("__forge_") && (cd.linkage.is_definition() || !decls.ptr_32)
}

#[derive(Clone, Copy)]
enum BlankCalls {
    /// Keep all direct calls literal (`merge_parameterized`).
    None,
    /// Blank every bindable direct call (cold bodies and `-Oz`).
    All,
    /// Blank bindable direct calls except those inside non-cold loop blocks.
    OutsideLoops,
}

/// Blank `d`'s value operands and remap block targets to layout indices so
/// two functions with identical non-constant skeletons compare equal even when
/// CSE merged equal constants in one of them.
fn skel_op(f: &Function, i: Inst, block_idx: &[u32], blank_call: bool) -> InstData {
    let mut d = *f.inst(i);
    let z = Value::new(0);
    let blank_list = |l: ValueList| ValueList { start: 0, len: l.len };
    let map_bc = |bc: &mut BlockCall| {
        bc.block = Block::new(block_idx[bc.block.index()] as usize);
        bc.args = blank_list(bc.args);
    };
    match &mut d {
        InstData::Call { callee, args } => {
            if blank_call {
                *callee = FuncId::INVALID;
            }
            *args = blank_list(*args);
        }
        InstData::CallIndirect { callee, sig, args } => {
            *callee = z;
            *sig = SigRef::new(0);
            *args = blank_list(*args);
        }
        InstData::Jump { dest } => map_bc(dest),
        InstData::Brif { cond, then_dest, else_dest } => {
            *cond = z;
            map_bc(then_dest);
            map_bc(else_dest);
        }
        InstData::Invoke { normal, unwind, .. } => {
            map_bc(normal);
            map_bc(unwind);
        }
        InstData::Return { args } => *args = blank_list(*args),
        InstData::Switch { arg, table } => {
            *arg = z;
            *table = SwitchRef::new(0);
        }
        InstData::Trap { .. } | InstData::LandingPad | InstData::VariadicStart | InstData::Fence { .. } => {}
        _ => crate::util::remap_fixed(&mut d, |_| z),
    }
    d
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SkelArg {
    Val(u32),
    Const(Type),
}

type SwitchSkel = ((u32, u32), Vec<(u64, u32, u32)>);

struct Skeleton {
    hash: u64,
    block_shapes: Vec<(SmallVec<[Type; 4]>, u32)>,
    ops: Vec<(InstData, SmallVec<[Type; 2]>, u32)>,
    args: Vec<SkelArg>,
    /// Extra structural data for `CallIndirect` sigs, blanked `Call` sigs, and `Switch` tables.
    sigs: Vec<Signature>,
    call_meta: Vec<(Signature, bool, bool)>,
    switches: Vec<SwitchSkel>,
    /// Original instruction for each skeleton op.
    insts: Vec<Inst>,
    /// Per `SkelArg::Const` in order: `(skel_op_idx, arg_idx_within_op, data, ty)`.
    consts: Vec<(u32, u32, InstData, Type)>,
    /// Per blanked `Call` in order: `(skel_op_idx, callee)`.
    calls: Vec<(u32, FuncId)>,
}

impl Skeleton {
    fn build(f: &Function, decl: &FuncDecl, decls: &ModuleDecls, blank_mode: BlankCalls, keep_loop_consts: bool) -> Self {
        let nb = f.blocks.len();
        let mut block_idx = vec![u32::MAX; nb];
        for (idx, &b) in f.layout.iter().enumerate() {
            block_idx[b.index()] = idx as u32;
        }
        // Keep memop lengths and inline-asm `sym` operands literal.
        let mut fixed = BitSet::new(f.insts.len());
        let check_loop_calls = matches!(blank_mode, BlankCalls::OutsideLoops);
        let mut has_warm_bindable_call = false;
        for (b, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::MemOp { args: [_, _, len], .. } => {
                    if let ValueDef::Result(def, _) = f.value_def(f.resolve(len))
                        && matches!(f.inst(def), InstData::Iconst { .. })
                    {
                        fixed.insert(def.index());
                    }
                }
                InstData::Call { callee, args } => {
                    if crate::util::is_inline_asm_call(decls, callee) {
                        for &a in f.list(args) {
                            if let ValueDef::Result(def, _) = f.value_def(f.resolve(a))
                                && matches!(f.inst(def), InstData::SymbolAddr { .. })
                            {
                                fixed.insert(def.index());
                            }
                        }
                    } else if check_loop_calls
                        && !has_warm_bindable_call
                        && !f.blocks[b.index()].cold
                        && bindable_callee(decls, callee)
                    {
                        has_warm_bindable_call = true;
                    }
                }
                _ => {}
            }
        }
        let loop_blks = if has_warm_bindable_call || keep_loop_consts { warm_loop_blocks(f) } else { None };
        // Keep warm-loop mul/div/shift/rotate integer constants literal.
        if keep_loop_consts
            && let Some(ref loops) = loop_blks
        {
            for &b in &f.layout {
                if !loops.contains(b.index()) {
                    continue;
                }
                for &i in f.block_insts(b) {
                    if !matches!(
                        *f.inst(i),
                        InstData::Binary {
                            op: forge_ir::BinaryOp::Imul
                                | forge_ir::BinaryOp::Umulhi
                                | forge_ir::BinaryOp::Smulhi
                                | forge_ir::BinaryOp::Udiv
                                | forge_ir::BinaryOp::Sdiv
                                | forge_ir::BinaryOp::Urem
                                | forge_ir::BinaryOp::Srem
                                | forge_ir::BinaryOp::Ishl
                                | forge_ir::BinaryOp::Ushr
                                | forge_ir::BinaryOp::Sshr
                                | forge_ir::BinaryOp::Rotl
                                | forge_ir::BinaryOp::Rotr,
                            ..
                        }
                    ) {
                        continue;
                    }
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        if let ValueDef::Result(def, 0) = f.value_def(v)
                            && matches!(*f.inst(def), InstData::Iconst { .. })
                        {
                            fixed.insert(def.index());
                        }
                    });
                }
            }
        }
        let is_const_inst = |i: Inst| !fixed.contains(i.index()) && variant_slot(*f.inst(i));
        let mut val_id = vec![u32::MAX; f.values.len()];
        let mut next_id = 0u32;
        let mut block_shapes = Vec::with_capacity(f.layout.len());
        let mut insts = Vec::with_capacity(f.insts.len());
        let mut inst_in_loop = Vec::new();
        if loop_blks.is_some() {
            inst_in_loop.reserve(f.insts.len());
        }
        for &b in &f.layout {
            let in_loop = loop_blks.as_ref().is_some_and(|l| l.contains(b.index()));
            let p_tys: SmallVec<[Type; 4]> = f.block_params(b).iter().map(|&p| {
                val_id[p.index()] = next_id;
                next_id += 1;
                f.value_type(p)
            }).collect();
            let mut count = 0u32;
            for &i in f.block_insts(b) {
                if is_const_inst(i) {
                    continue;
                }
                insts.push(i);
                if loop_blks.is_some() {
                    inst_in_loop.push(in_loop);
                }
                count += 1;
                for r in f.inst_results(i) {
                    val_id[r.index()] = next_id;
                    next_id += 1;
                }
            }
            block_shapes.push((p_tys, count));
        }
        let mut ops = Vec::with_capacity(insts.len());
        let mut args = Vec::with_capacity(insts.len() * 2);
        let mut sigs = Vec::new();
        let mut call_meta = Vec::new();
        let mut switches = Vec::new();
        let mut consts = Vec::new();
        let mut calls = Vec::new();
        for (si, &i) in insts.iter().enumerate() {
            let blank_call = match *f.inst(i) {
                InstData::Call { callee, .. } => match blank_mode {
                    BlankCalls::None => false,
                    BlankCalls::All => bindable_callee(decls, callee),
                    BlankCalls::OutsideLoops => {
                        !inst_in_loop.get(si).copied().unwrap_or(false) && bindable_callee(decls, callee)
                    }
                },
                _ => false,
            };
            let op = skel_op(f, i, &block_idx, blank_call);
            let rtys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if blank_call {
                        let cd = decls.func(callee);
                        call_meta.push((cd.sig.clone(), cd.nounwind, cd.noreturn));
                        calls.push((si as u32, callee));
                    }
                }
                InstData::CallIndirect { sig, .. } => sigs.push(f.sigs[sig.index()].clone()),
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    let def = (block_idx[sw.default.block.index()], sw.default.args.len);
                    let cases = sw.cases.iter().map(|&(lbl, bc)| (lbl, block_idx[bc.block.index()], bc.args.len)).collect();
                    switches.push((def, cases));
                }
                _ => {}
            }
            let start = args.len();
            let mut arg_k = 0u32;
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if let ValueDef::Result(def, 0) = f.value_def(v)
                    && is_const_inst(def)
                {
                    let ty = f.value_type(v);
                    args.push(SkelArg::Const(ty));
                    consts.push((si as u32, arg_k, *f.inst(def), ty));
                } else {
                    args.push(SkelArg::Val(val_id[v.index()]));
                }
                arg_k += 1;
            });
            ops.push((op, rtys, (args.len() - start) as u32));
        }
        let mut h = FxHasher::default();
        f.sig.hash(&mut h);
        f.aarch64_fp16.hash(&mut h);
        f.stack_protector.hash(&mut h);
        (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align).hash(&mut h);
        decl.target_features.hash(&mut h);
        f.slots.hash(&mut h);
        block_shapes.hash(&mut h);
        ops.hash(&mut h);
        args.hash(&mut h);
        sigs.hash(&mut h);
        call_meta.hash(&mut h);
        switches.hash(&mut h);
        Self { hash: h.finish(), block_shapes, ops, args, sigs, call_meta, switches, insts, consts, calls }
    }

    fn same_structure(&self, other: &Self, f: &Function, g: &Function) -> bool {
        f.sig == g.sig
            && f.aarch64_fp16 == g.aarch64_fp16
            && f.stack_protector == g.stack_protector
            && f.slots == g.slots
            && self.block_shapes == other.block_shapes
            && self.ops == other.ops
            && self.args == other.args
            && self.sigs == other.sigs
            && self.call_meta == other.call_meta
            && self.switches == other.switches
    }
}

struct Uses {
    /// Named by a data relocation, the personality, or a `symbol_addr`.
    referenced: BitSet,
    /// Data relocations include vtable entries with no visible direct caller.
    in_data: BitSet,
    /// Direct calls in the layout.
    sites: Vec<u32>,
    /// Direct calls and `symbol_addr`s in blocks that are not cold, of
    /// functions that are not cold.
    warm: Vec<u32>,
    calls_self: BitSet,
    tail_targets: BitSet,
    /// `cold`, `noreturn`, or `returns_through_cold` functions.
    cold_func: Vec<bool>,
}

impl Uses {
    fn new_with_threads(m: &Module, max_threads: usize) -> Self {
        let n = m.decls.funcs.len();
        let cold_func: Vec<bool> = (0..n)
            .map(|i| {
                let d = &m.decls.funcs[i];
                d.cold || d.noreturn || m.bodies[i].as_ref().is_some_and(|b| crate::inline::returns_through_cold(b, &m.decls))
            })
            .collect();
        let mut u = Uses { referenced: BitSet::new(n), in_data: BitSet::new(n), sites: vec![0; n], warm: vec![0; n], calls_self: BitSet::new(n), tail_targets: BitSet::new(n), cold_func };
        if let Some(id) = m.decls.personality {
            u.referenced.insert(id.index());
        }
        for data in &m.decls.datas {
            for reloc in &data.relocs {
                if let Symbol::Func(id) = reloc.target {
                    u.referenced.insert(id.index());
                    u.in_data.insert(id.index());
                }
            }
        }
        let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
        let nf = funcs.len();
        let threads = max_threads.min(nf / 64 + 1);
        if threads <= 1 {
            for &(id, f) in &funcs {
                let cold_caller = u.cold_func[id.index()];
                for &b in &f.layout {
                    let insts = f.block_insts(b);
                    // Backends recognize a call immediately followed by a return.
                    // Conservatively keep void returns, which can discard a call result.
                    if let [.., call, ret] = insts
                        && let InstData::Call { callee, .. } = *f.inst(*call)
                        && let InstData::Return { args } = *f.inst(*ret)
                        && (f.list(args).is_empty() || f.inst_results(*call).eq(f.list(args).iter().copied()))
                        && callee.index() < n
                    {
                        u.tail_targets.insert(callee.index());
                    }
                    let warm_block = !cold_caller && !f.blocks[b.index()].cold;
                    for &i in insts {
                        let t = match *f.inst(i) {
                            InstData::SymbolAddr { sym: Symbol::Func(t), .. } => {
                                u.referenced.insert(t.index());
                                t
                            }
                            InstData::Call { callee, .. } => {
                                u.sites[callee.index()] += 1;
                                if callee == id {
                                    u.calls_self.insert(id.index());
                                }
                                callee
                            }
                            _ => continue,
                        };
                        if warm_block && !u.cold_func[t.index()] {
                            u.warm[t.index()] += 1;
                        }
                    }
                }
            }
        } else {
            let chunk = nf.div_ceil(threads);
            type UsagePartial = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>);
            let partials: Vec<std::sync::Mutex<Option<UsagePartial>>> =
                (0..threads).map(|_| std::sync::Mutex::new(None)).collect();
            let next_chunk = AtomicUsize::new(0);
            let cold_ref = &u.cold_func;
            let funcs_ref = &funcs;
            forge_ir::threads::run(threads, || {
                loop {
                    let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if cid >= threads {
                        break;
                    }
                    let start = (cid * chunk).min(nf);
                    let end = (start + chunk).min(nf);
                    let mut referenced = Vec::new();
                    let mut calls = Vec::new();
                    let mut warm = Vec::new();
                    let mut calls_self = Vec::new();
                    let mut tail_targets = Vec::new();
                    for &(id, f) in &funcs_ref[start..end] {
                        let cold_caller = cold_ref[id.index()];
                        for &b in &f.layout {
                            let insts = f.block_insts(b);
                            if let [.., call, ret] = insts
                                && let InstData::Call { callee, .. } = *f.inst(*call)
                                && let InstData::Return { args } = *f.inst(*ret)
                                && (f.list(args).is_empty() || f.inst_results(*call).eq(f.list(args).iter().copied()))
                                && callee.index() < n
                            {
                                tail_targets.push(callee.index());
                            }
                            let warm_block = !cold_caller && !f.blocks[b.index()].cold;
                            for &i in insts {
                                let t = match *f.inst(i) {
                                    InstData::SymbolAddr { sym: Symbol::Func(t), .. } => {
                                        referenced.push(t.index());
                                        t
                                    }
                                    InstData::Call { callee, .. } => {
                                        calls.push(callee.index());
                                        if callee == id {
                                            calls_self.push(id.index());
                                        }
                                        callee
                                    }
                                    _ => continue,
                                };
                                if warm_block && !cold_ref[t.index()] {
                                    warm.push(t.index());
                                }
                            }
                        }
                    }
                    *partials[cid].lock().unwrap() = Some((referenced, calls, warm, calls_self, tail_targets));
                }
            });
            for p in partials {
                if let Some((referenced, calls, warm, calls_self, tail_targets)) = p.into_inner().unwrap() {
                    for x in referenced { u.referenced.insert(x); }
                    for x in calls { u.sites[x] += 1; }
                    for x in warm { u.warm[x] += 1; }
                    for x in calls_self { u.calls_self.insert(x); }
                    for x in tail_targets { u.tail_targets.insert(x); }
                }
            }
        }
        u
    }

    /// Live instructions saved by sharing one body of `size` between
    /// `group`, which passes `extra` operands: each direct call sets them
    /// up, and each member whose address escapes keeps a thunk.
    fn savings(&self, group: &[FuncId], size: usize, extra: usize) -> isize {
        let calls: isize = group.iter().map(|id| self.sites[id.index()] as isize).sum();
        let thunks = group.iter().filter(|id| self.referenced.contains(id.index())).count() as isize;
        let extra = extra as isize;
        (group.len() as isize - 1) * size as isize - (calls - 1) * extra - thunks * (extra + 2)
    }
}

/// Share monomorphizations differing only in a few integer constants or symbol
/// addresses by passing them as trailing arguments (`forge.param.*`); escaping
/// entries keep forwarding thunks. Returns `(changed, uses)`.
fn merge_parameterized_with_uses(m: &mut Module, allow_warm: bool, max_threads: usize) -> (bool, Uses) {
    let uses = Uses::new_with_threads(m, max_threads);
    let musttail = MustTail::new(&m.decls);
    let candidates: Vec<_> = m
        .defined_funcs()
        .filter_map(|(id, f)| {
            let decl = m.decls.func(id);
            let warm_ok = allow_warm || f.opt_size.level() >= 1;
            let hot_table = !warm_ok && !uses.cold_func[id.index()] && uses.in_data.contains(id.index());
            if decl.linkage != Linkage::Local
                || (decl.name.starts_with("__forge_") && !decl.name.starts_with("__forge_cold_"))
                || decl.name.starts_with("forge.")
                || crate::is_forge_cold_helper(&decl.name)
                || (!warm_ok && is_pgo_hot(f))
                || (!warm_ok && uses.warm[id.index()] != 0)
                || (hot_table
                    && (warm_live_insts(f) <= SMALL_TABLE_BODY
                        || (f.insts.len() <= MAX_HOT_PARAM_ATOMIC_INSTS && has_warm_atomic_rmw(f))))
                || uses.calls_self.contains(id.index())
                || Some(id) == m.decls.personality
                || decl.name == "rust_eh_personality"
                || f.insts.len() < MIN_PARAM_INSTS
                || decl.sig != f.sig
                || f.sig.variadic_from.is_some()
                || f.sig.call_conv != CallConv::default()
                || f.sig.params.len() >= MAX_REG_ARGS
                || f.entry_block().is_none()
                || keeps_identity(f)
                // A member whose address escapes becomes a thunk.
                || musttail.in_body(f)
            {
                return None;
            }
            let keep_loop_consts = hot_table && f.insts.len() <= MAX_HOT_PARAM_LOOP_INSTS;
            Some((id, f, decl, keep_loop_consts))
        })
        .collect();
    if candidates.len() < 2 {
        return (false, uses);
    }
    let decls = &m.decls;
    let build = |&(id, f, decl, keep_loop_consts): &(FuncId, &Function, &FuncDecl, bool)| {
        (id, Skeleton::build(f, decl, decls, BlankCalls::None, keep_loop_consts))
    };
    let threads = max_threads.min(candidates.len() / 32).max(1);
    let skels: Vec<_> = if threads > 1 {
        let slots: Vec<_> = (0..candidates.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else { break };
                slots[index].get_or_init(|| build(candidate));
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        candidates.iter().map(build).collect()
    };
    let mut buckets = Vec::<Vec<usize>>::new();
    let mut keys = FxHashMap::<u64, usize>::default();
    for (si, (_, sk)) in skels.iter().enumerate() {
        if sk.consts.is_empty() {
            continue;
        }
        let h = sk.hash;
        let k = *keys.entry(h).or_insert_with(|| {
            buckets.push(Vec::new());
            buckets.len() - 1
        });
        buckets[k].push(si);
    }
    // Each planned merge: `(members, param_slots_by_const_idx)` where each
    // entry in `param_groups` is the list of const-slot indices that share one
    // extra parameter (identical constant tuple across all members of the group).
    type ParamPlan = (Vec<usize>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module| {
        let mut groups = Vec::<ParamPlan>::new();
        let mut done = vec![false; bucket.len()];
        const MAX_MISSES: usize = 128;
        for (k, &rep_si) in bucket.iter().enumerate() {
            if done[k] {
                continue;
            }
            let (rep, ref rep_sk) = skels[rep_si];
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let mut size = None;
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![rep_si];
            let mut group_ids = vec![rep];
            let mut const_varies = vec![false; nconsts];
            let mut best: (isize, usize, Vec<SmallVec<[usize; 2]>>) = (0, 0, Vec::new());
            let mut misses = 0usize;
            for j in k + 1..bucket.len() {
                if done[j] {
                    continue;
                }
                let cand_si = bucket[j];
                let (cid, ref cand_sk) = skels[cand_si];
                let (g, d) = (m.body(cid).unwrap(), m.decls.func(cid));
                if (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align) != (r.nounwind, r.noreturn, r.cold, r.drop_glue, r.align)
                    || d.target_features != r.target_features
                    || !rep_sk.same_structure(cand_sk, f, g)
                {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                // Check which const slots differ across `group_si + [cand_si]`
                // and deduplicate identical value-tuples into shared parameters.
                let has_tail = uses.tail_targets.contains(cid.index())
                    || group_ids.iter().any(|x| uses.tail_targets.contains(x.index()));
                let max_params = if has_tail {
                    if f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal || p.ty.bits() > 64) { 0 } else { 4 }
                } else {
                    MAX_REG_ARGS
                };
                let mut param_tuples: Vec<SmallVec<[(InstData, Type); 8]>> = Vec::new();
                let mut param_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                let mut too_many = false;
                for ci in 0..nconsts {
                    let c0 = (rep_sk.consts[ci].2, rep_sk.consts[ci].3);
                    let differs = const_varies[ci] || (cand_sk.consts[ci].2, cand_sk.consts[ci].3) != c0;
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[(InstData, Type); 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        let cm = &skels[msi].1.consts[ci];
                        tup.push((cm.2, cm.3));
                    }
                    tup.push((cand_sk.consts[ci].2, cand_sk.consts[ci].3));
                    if let Some(pidx) = param_tuples.iter().position(|t| *t == tup) {
                        param_slots[pidx].push(ci);
                    } else {
                        if param_tuples.len() == MAX_EXTRA || f.sig.params.len() + param_tuples.len() + 1 > max_params {
                            too_many = true;
                            break;
                        }
                        param_tuples.push(tup);
                        param_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                for slots in &param_slots {
                    for &ci in slots {
                        const_varies[ci] = true;
                    }
                }
                group_si.push(cand_si);
                group_ids.push(cid);
                let saved = uses.savings(&group_ids, *size.get_or_insert_with(|| f.num_live_insts()), param_slots.len());
                if saved > best.0 {
                    best = (saved, group_si.len(), param_slots);
                }
            }
            let (saved, len, param_slots) = best;
            if saved < MIN_PARAM_SAVED || param_slots.is_empty() {
                continue;
            }
            group_si.truncate(len);
            for &si in &group_si[1..] {
                done[bucket.iter().position(|&x| x == si).unwrap()] = true;
            }
            groups.push((group_si, param_slots));
        }
        groups
    };
    let multi: Vec<_> = buckets.iter().filter(|bucket| bucket.len() > 1).collect();
    let threads = max_threads.min(multi.len()).max(1);
    let groups: Vec<_> = if threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(multi[index], module));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        multi.into_iter().flat_map(|bucket| match_bucket(bucket, m)).collect()
    };
    // A group that calls or passes the address of a claimed member waits for
    // the next round, so the planned rewrites remain independent.
    let mut claimed = BitSet::new(m.decls.funcs.len());
    for si in groups.iter().flat_map(|(g, _)| g) {
        claimed.insert(skels[*si].0.index());
    }
    let mut changed = false;
    let mut call_rewrites = FxHashMap::default();
    let mut deferred_thunks = Vec::new();
    for (group_si, param_slots) in groups {
        let group: Vec<FuncId> = group_si.iter().map(|&si| skels[si].0).collect();
        let conflict = group_si.iter().any(|&si| {
            let (a, ref sk) = skels[si];
            let f = m.body(a).unwrap();
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if claimed.contains(callee.index())))
                || param_slots.iter().any(|slots| {
                    matches!(sk.consts[slots[0]].2, InstData::SymbolAddr { sym: Symbol::Func(t), .. } if claimed.contains(t.index()))
                })
        });
        if !conflict {
            prepare_parameterized(m, &group, &group_si, &skels, &param_slots, &uses.referenced, &mut call_rewrites, &mut deferred_thunks);
            changed = true;
        }
    }
    if !call_rewrites.is_empty() {
        for f in m.bodies.iter_mut().flatten() {
            for bi in 0..f.layout.len() {
                let b = f.layout[bi];
                if !f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if call_rewrites.contains_key(&callee))) {
                    continue;
                }
                let old = std::mem::take(&mut f.blocks[b.index()].insts);
                let mut new = Vec::with_capacity(old.len() + MAX_EXTRA);
                for i in old {
                    if let InstData::Call { callee, args: list } = *f.inst(i)
                        && let Some((helper, extra_args)) = call_rewrites.get(&callee)
                    {
                        let mut vals: SmallVec<[Value; 8]> = f.list(list).into();
                        for &(d, ty) in extra_args {
                            let ni = f.make_inst(d, &[ty]);
                            new.push(ni);
                            vals.push(f.first_result(ni));
                        }
                        let list = f.make_list(&vals);
                        *f.inst_mut(i) = InstData::Call { callee: *helper, args: list };
                    }
                    new.push(i);
                }
                f.blocks[b.index()].insts = new;
            }
        }
    }
    for (id, helper, extra_args, returns, fp16, opt_meta) in deferred_thunks {
        let d = m.decls.func(id);
        let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
        (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
        (thunk.opt_cap, thunk.opt_size) = opt_meta;
        let b = thunk.append_block();
        let mut vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
        for &(a, ty) in &extra_args {
            let i = thunk.make_inst(a, &[ty]);
            thunk.append_inst(b, i);
            vals.push(thunk.first_result(i));
        }
        let list = thunk.make_list(&vals);
        let call = thunk.make_inst(InstData::Call { callee: helper, args: list }, &returns);
        thunk.append_inst(b, call);
        let vals: Vec<_> = thunk.inst_results(call).collect();
        let list = thunk.make_list(&vals);
        let ret = thunk.make_inst(InstData::Return { args: list }, &[]);
        thunk.append_inst(b, ret);
        m.define_func(id, thunk);
    }
    (changed, uses)
}

/// Deterministic helper name derived from `rep`'s name (independent of `FuncId`).
fn merged_name(m: &Module, prefix: &str, rep: FuncId) -> String {
    // FNV-1a: the same on every host.
    let hash = m.decls.func(rep).name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    let mut name = format!("{prefix}{hash:016x}");
    while m.decls.func_by_name(&name).is_some() || m.decls.data_by_name(&name).is_some() {
        name.push('_');
    }
    name
}

type ParamArgs = SmallVec<[(InstData, Type); MAX_EXTRA]>;
type DeferredThunk = (FuncId, FuncId, ParamArgs, Vec<Type>, (Option<bool>, forge_ir::StackProtector), (u8, OptSize));

#[allow(clippy::too_many_arguments)]
fn prepare_parameterized(
    m: &mut Module,
    group: &[FuncId],
    group_si: &[usize],
    skels: &[(FuncId, Skeleton)],
    param_slots: &[SmallVec<[usize; 2]>],
    referenced: &BitSet,
    call_rewrites: &mut FxHashMap<FuncId, (FuncId, ParamArgs)>,
    deferred_thunks: &mut Vec<DeferredThunk>,
) {
    let rep = group[0];
    let rep_sk = &skels[group_si[0]].1;
    // What each member passes, in `param_slots` order.
    let args: Vec<SmallVec<[(InstData, Type); MAX_EXTRA]>> = group_si
        .iter()
        .map(|&si| {
            let sk = &skels[si].1;
            param_slots.iter().map(|slots| (sk.consts[slots[0]].2, sk.consts[slots[0]].3)).collect()
        })
        .collect();
    let mut body = m.body(rep).unwrap().clone();
    (body.opt_cap, body.opt_size) = crate::util::combine_opt_meta(group.iter().filter_map(|&id| m.body(id)));
    // Facts about one member's arguments need not hold for the others'.
    body.ro_args.clear();
    body.noalias_args.clear();
    body.deref_args.clear();
    body.name = merged_name(m, "forge.param.", rep);
    let entry = body.entry_block().unwrap();
    // Map `(inst, arg_idx_within_inst) -> new block param`.
    let mut rewrites: FxHashMap<(Inst, u32), Value> = FxHashMap::default();
    for slots in param_slots {
        let ty = rep_sk.consts[slots[0]].3;
        let p = body.append_block_param(entry, ty);
        body.sig.params.push(AbiParam::new(ty));
        for &ci in slots {
            let (skel_op_idx, arg_k, _, _) = rep_sk.consts[ci];
            let inst = rep_sk.insts[skel_op_idx as usize];
            rewrites.insert((inst, arg_k), p);
        }
    }
    for &inst in &rep_sk.insts {
        let mut arg_k = 0u32;
        body.map_args(inst, |v| {
            let k = arg_k;
            arg_k += 1;
            rewrites.get(&(inst, k)).copied().unwrap_or(v)
        });
    }
    crate::dce::dce(&mut body);
    crate::compact::compact(&mut body);
    let r = m.decls.func(rep).clone();
    let helper_name = body.name.clone();
    let helper = m.declare_func(&helper_name, body.sig.clone(), Linkage::Local);
    let d = &mut m.decls.funcs[helper.index()];
    (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.inline, d.align) = (r.nounwind, r.noreturn, r.cold, r.drop_glue, r.inline, r.align);
    d.target_features = r.target_features;
    if let Some(dbg) = m.decls.debug.as_deref_mut()
        && let Some(rep_dbg) = dbg.funcs.iter().find(|d| d.func == rep).cloned()
    {
        dbg.funcs.push(forge_ir::DebugFunc { func: helper, linkage_name: helper_name, ..rep_dbg });
    }
    let returns: Vec<_> = body.sig.returns.iter().map(|p| p.ty).collect();
    let fp16 = (body.aarch64_fp16, body.stack_protector);
    m.define_func(helper, body);
    for (&id, extra_args) in group.iter().zip(args) {
        if referenced.contains(id.index()) {
            let opt_meta = m.body(id).map_or((0, OptSize::None), |old| (old.opt_cap, old.opt_size));
            deferred_thunks.push((id, helper, extra_args.clone(), returns.clone(), fp16, opt_meta));
        } else {
            m.bodies[id.index()] = None;
        }
        call_rewrites.insert(id, (helper, extra_args));
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;

    use forge_interp::{Interpreter, Trap, Val};
    use forge_ir::verify::verify_module;

    use super::*;
    use crate::test_util::parse;

    fn run(m: &mut Module) { run_sized_inner_with_threads(m, 0, true, 1); }
    fn run_sized(m: &mut Module, size_level: u8) { run_sized_inner_with_threads(m, size_level, true, 1); }
    fn merge_shared_callees(m: &mut Module) { merge_shared_callees_with_uses(m, None, false, 1); }
    fn merge_parameterized(m: &mut Module) -> bool { merge_parameterized_with_uses(m, false, 1).0 }

    fn fid(m: &Module, name: &str) -> FuncId { m.decls.func_by_name(name).unwrap_or_else(|| panic!("missing @{name}")) }
    fn has_body(m: &Module, name: &str) -> bool { m.body(fid(m, name)).is_some() }
    fn live_size(m: &Module) -> usize { m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum() }
    fn param_helpers(m: &Module) -> Vec<&Function> {
        m.defined_funcs().filter(|(id, _)| m.decls.func(*id).name.starts_with("forge.param.")).map(|(_, f)| f).collect()
    }
    fn shared_helpers(m: &Module) -> usize {
        m.defined_funcs().filter(|(id, _)| m.decls.func(*id).name.starts_with("forge.shared.")).count()
    }
    fn any_merged_helper(m: &Module) -> bool { !param_helpers(m).is_empty() || shared_helpers(m) > 0 }

    fn add_chain(n: usize, op: &str, rhs: &str) -> String {
        let mut s = String::new();
        for j in 1..=n {
            let _ = writeln!(s, "  v{j} = {op} v{}, {rhs}", j - 1);
        }
        s
    }

    fn specialized_module() -> Module {
        let mut src = String::new();
        for (name, c) in [("one", 1), ("two", 2)] {
            writeln!(src, "func @{name}(i64) -> i64 local {{\nblock0(v0: i64):\n  v1 = iconst.i64 {c}\n  v2 = iadd v0, v1\n  return v2\n}}").unwrap();
        }
        for (name, callee) in [("a", "one"), ("b", "two")] {
            writeln!(src, "func @{name}(i64) -> i64 local cold {{\nblock0(v0: i64):\n{}  v32 = call @{callee}(v31)\n  return v32\n}}", add_chain(31, "iadd", "v0")).unwrap();
        }
        src += "func @caller(i64) -> i64 export {\n  sig0 = (i64) -> i64\nblock0(v0: i64):\n  v1 = call @a(v0)\n  v2 = symbol_addr @b\n  v3 = call_indirect sig0, v2(v1)\n  return v3\n}\n";
        let mut m = parse(&src);
        m.decls.whole_program = true;
        m
    }

    fn variant_source(n: usize, ty: &str, attrs: &str, driver: &str, through_table: bool) -> String {
        let mut src = String::from("decl @effect(i64) -> i64 import\n");
        let words = ["alpha", "bravo", "c", "delta", "echo"];
        let widen = if ty == "i64" { "iadd k, k" } else { "trunc.i64 k" };
        for (k, text) in words.iter().take(n).enumerate() {
            writeln!(
                src,
                "data @s{k} local rodata align 1 = \"{text}\"\nfunc @fmt{k}(i64) -> i64 local {attrs} {{\nblock0(x: i64):\n  p = symbol_addr @s{k}\n  c = load.i8 p\n  w = uext.i64 c\n  k = iconst.{ty} {}\n  kk = {widen}\n  a = iadd x, kk\n  b = imul a, w\n  d = bxor b, kk\n  e = iadd d, x\n  f = imul e, kk\n  g = bxor f, w\n  h = call @effect(g)\n  i = iadd h, a\n  return i\n}}",
                3 + 7 * k,
            ).unwrap();
        }
        if through_table {
            write!(src, "data @table local rodata align 8 zero {}", 8 * n).unwrap();
            for k in 0..n { write!(src, " reloc {} @fmt{k}", 8 * k).unwrap(); }
            src.push('\n');
        }
        let (drv_attr, entry) = if driver == "coldblock" { ("", "  jump block1\nblock1: cold\n") } else { (driver, "") };
        writeln!(src, "func @driver(i64) -> i64 export {drv_attr} {{\n  sig0 = (i64) -> i64\nblock0(x: i64):\n{entry}  acc0 = iconst.i64 0").unwrap();
        if through_table { src += "  t = symbol_addr @table\n"; }
        for k in 0..n {
            if through_table {
                writeln!(src, "  fp{k} = load.i64 t+{}\n  r{k} = call_indirect sig0, fp{k}(x)", 8 * k).unwrap();
            } else {
                writeln!(src, "  r{k} = call @fmt{k}(x)").unwrap();
            }
            writeln!(src, "  acc{} = iadd acc{k}, r{k}", k + 1).unwrap();
        }
        writeln!(src, "  return acc{n}\n}}").unwrap();
        src
    }

    fn variant_module(n: usize, ty: &str, attrs: &str, driver: &str, through_table: bool) -> Module {
        let mut m = parse(&variant_source(n, ty, attrs, driver, through_table));
        m.decls.whole_program = true;
        m
    }

    fn effect_trace(m: &Module, x: i64) -> (Vec<Val>, Vec<u64>) {
        let seen = std::cell::RefCell::new(Vec::new());
        let mut interp = Interpreter::new(m);
        interp.register_host("effect", |_, args| {
            seen.borrow_mut().push(args[0].bits as u64);
            Ok(vec![Val::i64(args[0].bits as i64 ^ 5)])
        });
        let r = interp.call("driver", &[Val::i64(x)]).unwrap();
        (r, seen.take())
    }

    fn eval_with_sink(m: &Module, func: &str, x: i64) -> Vec<Val> {
        let mut interp = Interpreter::new(m);
        interp.register_host("sink", |_, args| Ok(vec![Val::i64(args[0].bits.wrapping_mul(3).wrapping_add(1) as i64)]));
        interp.call(func, &[Val::i64(x)]).unwrap()
    }

    #[test]
    fn direct_icf_commuted_and_unused_trailing_params() {
        let mut m = parse(r#"
decl @effect(i64) -> i64 import
func @add_a(i64, i64) -> i64 local {
block0(x: i64, y: i64):
  z = iadd x, y
  return z
}
func @add_b(i64, i64) -> i64 local {
block0(x: i64, y: i64):
  z = iadd y, x
  return z
}
func @wrap_a(i64, i64) -> i64 local {
block0(x: i64, y: i64):
  z = call @add_a(x, y)
  return z
}
func @wrap_b(i64, i64, i64) -> i64 local {
block0(x: i64, y: i64, unused: i64):
  z = call @add_b(x, y)
  return z
}
func @kept_abi(i64, i64 byref, i64) -> i64 local {
block0(x: i64, slot: i64, unused: i64):
  z = imul x, x
  return z
}
func @caller(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  side = call @effect(x)
  a = call @wrap_a(x, y)
  b = call @wrap_b(a, x, side)
  return b
}
"#);
        let call = |m: &Module| {
            let hit = std::cell::Cell::new(false);
            let mut interp = Interpreter::new(m);
            interp.register_host("effect", |_, args| { hit.set(true); Ok(vec![args[0]]) });
            let r = interp.call("caller", &[Val::i64(7), Val::i64(11)]).unwrap();
            assert!(hit.get());
            r
        };
        let before = call(&m);
        merge_direct_duplicates(&mut m);
        verify_module(&m).unwrap();
        assert!(!has_body(&m, "add_b") && !has_body(&m, "wrap_b"), "{m}");
        assert_eq!(m.decls.func(fid(&m, "kept_abi")).sig.params.len(), 3);
        assert_eq!(call(&m), before);
    }

    #[test]
    fn direct_icf_respects_observability_attributes_and_pre_late_facts() {
        let mut src = String::new();
        for (name, attrs) in [
            ("direct", "local"), ("address", "local"), ("relocated", "local"), ("personality", "local"),
            ("public", "export"), ("hidden", "hidden"), ("weak", "weak"),
            ("nounwind", "local nounwind"), ("noinline", "local noinline"), ("fp16", "local"),
        ] {
            writeln!(src, "func @{name}(i64) -> i64 {attrs} {{\nblock0(x: i64):\n  return x\n}}").unwrap();
        }
        src += "func @address_of() -> ptr export {\nblock0:\n  a = symbol_addr @address\n  return a\n}\n";
        let mut m = parse(&src);
        let cell = m.declare_data("cell", Linkage::Export, DataKind::ReadOnly);
        let target = Symbol::Func(fid(&m, "relocated"));
        m.decls.define_data(cell, 8, vec![0; 8], vec![DataReloc { offset: 0, target, addend: 0 }]);
        m.decls.personality = Some(fid(&m, "personality"));
        let fp16_id = fid(&m, "fp16");
        m.bodies[fp16_id.index()].as_mut().unwrap().aarch64_fp16 = Some(true);
        let n = m.defined_funcs().count();
        merge_direct_duplicates(&mut m);
        verify_module(&m).unwrap();
        assert_eq!(m.defined_funcs().count(), n, "{m}");

        // Fallback `rust_eh_personality` (even when `m.decls.personality` is None) stays intact.
        let mut pm = parse("func @other() local {\nblock0:\n  return\n}\nfunc @rust_eh_personality() local {\nblock0:\n  return\n}\n");
        merge_direct_duplicates(&mut pm);
        crate::inline::remove_dead_functions(&mut pm);
        assert!(has_body(&pm, "rust_eh_personality"));

        // Pre-late keeps distinct `opt_cap`, `opt_size`, `pre_opt`, and arg facts apart;
        // post-late folds across those while still respecting non-PGO attrs (`cold`, features, ABI, align).
        let mut src = String::new();
        for (name, attr, body_hdr, c) in [
            ("base", "local", "  opt_cap 2\n  noalias_args 0\n", 9),
            ("same", "local", "  opt_cap 2\n  noalias_args 0\n", 9),
            ("diff_cap", "local", "  opt_cap 3\n  noalias_args 0\n", 9),
            ("diff_fact", "local", "  opt_cap 2\n", 9),
            ("diff_size", "local", "  opt_cap 2\n  opt_size s\n  noalias_args 0\n", 9),
            ("diff_pre", "local", "  opt_cap 2\n  noalias_args 0\n", 9),
            ("diff_cold", "local cold", "  opt_cap 2\n  noalias_args 0\n", 9),
            ("diff_feat", "local", "  opt_cap 2\n  noalias_args 0\n", 9),
            ("diff_abi", "local", "  opt_cap 2\n  noalias_args 0\n", 9),
            ("diff_align", "local", "  opt_cap 2\n  noalias_args 0\n", 9),
            ("diff_body", "local", "  opt_cap 2\n  noalias_args 0\n", 11),
        ] {
            writeln!(src, "func @{name}(i64) -> i64 {attr} {{\n{body_hdr}block0(x: i64):\n  c = iconst.i64 {c}\n  y = iadd x, c\n  return y\n}}").unwrap();
        }
        let mut m = parse(&src);
        m.decls.whole_program = true;
        for (i, name) in ["base", "same", "diff_cap", "diff_fact", "diff_size", "diff_pre", "diff_cold", "diff_feat", "diff_abi", "diff_align", "diff_body"].iter().enumerate() {
            let id = fid(&m, name);
            let cnt = if i == 0 { 10_000 } else { (i as u64 + 1) * 100 };
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(cnt);
            f.pgo_block_counts = vec![cnt];
        }
        let pre_id = fid(&m, "diff_pre");
        m.bodies[pre_id.index()].as_mut().unwrap().pre_opt = true;
        let feat_id = fid(&m, "diff_feat");
        m.decls.funcs[feat_id.index()].target_features = TargetFeatures::new(vec!["avx2".into()]);
        let abi_id = fid(&m, "diff_abi");
        m.decls.funcs[abi_id.index()].sig.call_conv = CallConv::Win64;
        m.bodies[abi_id.index()].as_mut().unwrap().sig.call_conv = CallConv::Win64;
        let align_id = fid(&m, "diff_align");
        m.decls.funcs[align_id.index()].align = 64;

        merge_direct_duplicates_pre_late(&mut m);
        verify_module(&m).unwrap();
        assert!(!has_body(&m, "same"), "matching pre-late facts should merge");
        for kept in ["diff_cap", "diff_fact", "diff_size", "diff_pre", "diff_cold", "diff_feat", "diff_abi", "diff_align", "diff_body"] {
            assert!(has_body(&m, kept), "pre-late must keep {kept} apart");
        }
        merge_direct_duplicates(&mut m);
        verify_module(&m).unwrap();
        for merged in ["diff_cap", "diff_fact", "diff_size", "diff_pre"] {
            assert!(!has_body(&m, merged), "post-late should merge {merged}");
        }
        for kept in ["diff_cold", "diff_feat", "diff_abi", "diff_align", "diff_body"] {
            assert!(has_body(&m, kept), "post-late must keep {kept} apart");
        }
    }

    #[test]
    fn direct_icf_unwind_byval_and_shared_arg_facts_soundness() {
        // 1) Unwind bodies: `catch` matches `catch`, stays apart from `unwind`.
        let mut src = String::from("unwind\ndecl @raise(i64) import\n");
        for (name, edge) in [("a", "catch"), ("b", "catch"), ("c", "unwind")] {
            writeln!(src, "func @{name}(i64) -> i64 local {{\nblock0(x: i64):\n  call @raise(x)\n  invoke block1, {edge} block2\nblock1:\n  return x\nblock2:\n  exc = landingpad\n  return exc\n}}").unwrap();
        }
        src += "func @caller(i64) -> i64 export {\nblock0(x: i64):\n  y = call @b(x)\n  invoke block1(y), catch block2\nblock1(y1: i64):\n  return y1\nblock2:\n  exc = landingpad\n  return exc\n}\n";
        let mut m = parse(&src);
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            interp.register_host("raise", |_, args| if args[0].bits == 0 { Ok(vec![]) } else { Err(Trap::Unwind(42)) });
            [0, 1].map(|x| interp.call("caller", &[Val::i64(x)]).unwrap())
        };
        let before = outcomes(&m);
        merge_direct_duplicates(&mut m);
        verify_module(&m).unwrap();
        assert!(!has_body(&m, "b") && has_body(&m, "c"));
        assert_eq!(outcomes(&m), before);

        // 2) Address-taken `byval` duplicates do not shrink to forwarding thunks.
        let mut byval_src = String::new();
        for name in ["bv0", "bv1"] {
            writeln!(byval_src, "func @{name}(i64 byval 16 8) -> i64 local {{\nblock0(p: i64):\n  v0 = load.i64 p\n{}  return v12\n}}", add_chain(12, "iadd", "v0")).unwrap();
        }
        byval_src += "data @vt local rodata align 8 zero 16 reloc 0 @bv0 reloc 8 @bv1\n";
        let mut bm = parse(&byval_src);
        bm.decls.whole_program = true;
        merge_direct_duplicates(&mut bm);
        verify_module(&bm).unwrap();
        assert!(bm.body(fid(&bm, "bv1")).unwrap().num_live_insts() > 10, "byval duplicate must not become a thunk");

        // 3) Post-late merge intersects `ro_args`/`deref_args`/`noalias_args` regardless of member order.
        let fact_fn = |name: &str, facts: &str| format!(
            "func @{name}(i64, i64, i64) -> i64 local {{\n{facts}\nblock0(x: i64, y: i64, z: i64):\n  a = imul x, y\n  b = iadd a, z\n  return b\n}}\n"
        );
        let facts = [
            "  ro_args 0 16 1 8\n  deref_args 0 16 1 8 2 0\n  noalias_args 0 1 2",
            "  ro_args 1 8 0 4\n  deref_args 2 24 1 8 0 4\n  noalias_args 2 0",
            "  ro_args 0 8\n  deref_args 0 8 2 8\n  noalias_args 1 2",
        ];
        for order in [[0, 1, 2], [2, 1, 0]] {
            let mut s: String = order.iter().map(|&k| fact_fn(&format!("f{k}"), facts[k])).collect();
            s += "func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = call @f0(x, x, x)\n  b = call @f1(a, x, x)\n  c = call @f2(b, x, x)\n  return c\n}\n";
            let mut fm = parse(&s);
            merge_direct_duplicates_pre_late(&mut fm);
            assert_eq!(fm.defined_funcs().count(), 4);
            merge_direct_duplicates(&mut fm);
            verify_module(&fm).unwrap();
            let kept: Vec<_> = fm.defined_funcs().filter(|(_, f)| f.name != "driver").map(|(_, f)| f).collect();
            assert_eq!(kept.len(), 1);
            let mut ro = kept[0].ro_args.clone();
            let mut deref = kept[0].deref_args.clone();
            ro.sort_unstable();
            deref.sort_unstable();
            assert_eq!((ro, deref, &kept[0].noalias_args), (vec![(0, 4)], vec![(0, 4), (2, 0)], &vec![2]));
        }

        // 4) Intersected arg facts preserve zero-test soundness under wasm32 `sret_promote`.
        let body = |name: &str, facts: &str| format!(
            "func @{name}(i32 sret, i32, i32) local noinline {{\n{facts}\nblock0(out: i32, x: i32, p: i32):\n  brif x, block1, block2\nblock1:\n  one = iconst.i32 1\n  store notrap aligned one, out\n  c = icmp eq x, p\n  brif c, block3, block2\nblock2:\n  two = iconst.i32 2\n  store notrap aligned two, out\n  three = iconst.i32 3\n  store notrap aligned three, out+4\n  five = iconst.i32 5\n  store notrap aligned five, out+8\n  return\nblock3:\n  zero = iconst.i32 0\n  store notrap aligned zero, out+4\n  store notrap aligned zero, out+8\n  return\n}}\n"
        );
        let entry = |name: &str| format!(
            "func @call_{name}(i32, i32) -> i32 export {{\n  ss0 = slot 12 align 4\nblock0(x: i32, p: i32):\n  out = stack_addr ss0\n  call @{name}(out, x, p)\n  tag = load.i32 notrap stack out\n  a = load.i32 notrap stack out+4\n  b = load.i32 notrap stack out+8\n  ten = iconst.i32 10\n  t = imul tag, ten\n  u = iadd t, a\n  v = imul u, ten\n  w = iadd v, b\n  return w\n}}\n"
        );
        let by_ref = body("by_ref", "  ro_args 2 4\n  deref_args 0 12 2 4\n  noalias_args 0 2");
        let by_ptr = body("by_ptr", "  deref_args 0 12\n  noalias_args 0");
        for order in [[&by_ref, &by_ptr], [&by_ptr, &by_ref]] {
            let mut m = parse(&format!("ptr32\n{}{}{}{}", order[0], order[1], entry("by_ref"), entry("by_ptr")));
            m.decls.whole_program = true;
            crate::optimize_module(&mut m, crate::OptLevel::O2);
            verify_module(&m).unwrap();
            let kept: Vec<_> = m.defined_funcs().filter(|(_, f)| f.name.starts_with("by_")).map(|(_, f)| f).collect();
            assert_eq!(kept.len(), 1);
            assert_eq!(kept[0].sig.returns.len(), 3, "sret result must still promote");
            for (name, x, p, want) in [("call_by_ptr", 0, 0, 235), ("call_by_ptr", 64, 0, 235), ("call_by_ptr", 64, 64, 100), ("call_by_ref", 64, 64, 100)] {
                assert_eq!(Interpreter::new(&m).call(name, &[Val::i32(x), Val::i32(p)]).unwrap(), [Val::i32(want)]);
            }
        }
    }

    #[test]
    fn direct_icf_vtable_thunks_canonical_pgo_summing_and_pgo_split() {
        // 1) Address-taken duplicates shrink to forwarding thunks preserving distinct addresses & PGO counts.
        let mut vt_src = String::new();
        for name in ["v0", "v1", "v2"] {
            writeln!(vt_src, "func @{name}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 3\n  z = icmp ne x, c\n  brif z, block1, block2\nblock1:\n  v0 = iadd x, c\n{}  return v10\nblock2:\n  r = iconst.i64 99\n  return r\n}}", add_chain(10, "iadd", "c")).unwrap();
        }
        vt_src += "data @vtable local rodata align 8 zero 16 reloc 0 @v0 reloc 8 @v1\nfunc @driver(i64) -> i64, i64 export {\n  sig0 = (i64) -> i64\nblock0(x: i64):\n  t = symbol_addr @vtable\n  p0 = load.i64 t\n  p1 = load.i64 t+8\n  r0 = call_indirect sig0, p0(x)\n  r1 = call_indirect sig0, p1(x)\n  r2 = call @v1(x)\n  r3 = call @v2(x)\n  s0 = iadd r0, r1\n  s1 = iadd s0, r2\n  s2 = iadd s1, r3\n  same = icmp ne p0, p1\n  distinct = uext.i64 same\n  return s2, distinct\n}\n";
        let mut m = parse(&vt_src);
        m.decls.whole_program = true;
        for name in ["v0", "v1", "v2"] {
            let id = fid(&m, name);
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(5000);
            f.pgo_block_counts = vec![5000, 4000, 1000];
        }
        let before = [0, 3, 7].map(|x| Interpreter::new(&m).call("driver", &[Val::i64(x)]).unwrap());
        merge_direct_duplicates(&mut m);
        verify_module(&m).unwrap();
        assert!(!has_body(&m, "v2"), "non-address-taken duplicate deleted");
        let thunk = m.body(fid(&m, "v1")).unwrap();
        assert_eq!((thunk.num_live_insts(), thunk.pgo_entry_count, &thunk.pgo_block_counts), (2, Some(5000), &vec![5000]));
        let after = [0, 3, 7].map(|x| Interpreter::new(&m).call("driver", &[Val::i64(x)]).unwrap());
        assert_eq!(after, before);
        assert_eq!(after[0][1].bits, 1, "distinct vtable addresses");

        // 2) Swapped-block canonical DFS PGO count summing, coarse singleton bucketing, saturation & trap-cold flags.
        let mut pgo_src = String::new();
        for (name, c) in [("a", 5), ("b", 5), ("u0", 101), ("u1", 102)] {
            writeln!(pgo_src, "func @{name}(i64) -> i64 local {{\nblock0(x: i64):\n  c0 = iconst.i64 {c}\n  cond = icmp sgt x, c0\n  brif cond, block1, block2\nblock1:\n  r1 = imul x, c0\n  return r1\nblock2:\n  r2 = iadd x, c0\n  return r2\n}}").unwrap();
        }
        pgo_src += "func @driver(i64) -> i64 export {\nblock0(x: i64):\n  p = call @a(x)\n  q = call @b(x)\n  s = iadd p, q\n  return s\n}\n";
        for a_hotter in [true, false] {
            let mut m = parse(&pgo_src);
            m.decls.whole_program = true;
            let (a, b) = (fid(&m, "a"), fid(&m, "b"));
            for name in ["b", "u0", "u1"] {
                let id = fid(&m, name);
                let f = m.bodies[id.index()].as_mut().unwrap();
                f.layout.swap(1, 2);
                crate::compact::compact(f);
            }
            let (fa_c, fb_c) = if a_hotter { ([700, 600, 100], [300, 250, 50]) } else { ([300, 50, 250], [700, 100, 600]) };
            let fa = m.bodies[a.index()].as_mut().unwrap();
            fa.pgo_entry_count = Some(fa_c[0]);
            fa.pgo_block_counts = fa_c.to_vec();
            fa.blocks[1].cold = true;
            fa.blocks[2].cold = true;
            let fb = m.bodies[b.index()].as_mut().unwrap();
            fb.pgo_entry_count = Some(fb_c[0]);
            fb.pgo_block_counts = fb_c.to_vec();
            // In b, Block(1) is else (block2 in a) and Block(2) is then (block1 in a).
            fb.blocks[1].cold = false;
            fb.blocks[2].cold = true;
            for name in ["u0", "u1"] {
                let id = fid(&m, name);
                let f = m.bodies[id.index()].as_mut().unwrap();
                f.pgo_entry_count = Some(10);
                f.pgo_block_counts = vec![10, 5, 5];
            }
            let before = [0, 9].map(|x| Interpreter::new(&m).call("driver", &[Val::i64(x)]).unwrap());
            merge_direct_duplicates_pre_late(&mut m);
            verify_module(&m).unwrap();
            let rep_id = [a, b].into_iter().find(|&id| m.body(id).is_some()).unwrap();
            assert!([a, b].into_iter().filter(|&id| m.body(id).is_some()).count() == 1);
            assert!(has_body(&m, "u0") && has_body(&m, "u1"), "distinct singletons stay unmerged");
            let rep = m.body(rep_id).unwrap();
            assert_eq!(rep.pgo_entry_count, Some(1000));
            if rep_id == a {
                assert_eq!(rep.pgo_block_counts, vec![1000, 650, 350]);
                assert!(rep.blocks[1].cold && !rep.blocks[2].cold, "all_cold preserved on then, cleared on else");
            } else {
                assert_eq!(rep.pgo_block_counts, vec![1000, 350, 650]);
                assert!(!rep.blocks[1].cold && rep.blocks[2].cold, "all_cold preserved on then, cleared on else");
            }
            assert_eq!([0, 9].map(|x| Interpreter::new(&m).call("driver", &[Val::i64(x)]).unwrap()), before);
        }

        // Saturating clamp at `PGO_COUNT_MAX` (never colliding with `PGO_COUNT_UNKNOWN`).
        let mut sat = parse(&pgo_src);
        sat.decls.whole_program = true;
        let (a, b) = (fid(&sat, "a"), fid(&sat, "b"));
        sat.bodies[a.index()].as_mut().unwrap().pgo_entry_count = Some(u64::MAX - 5);
        sat.bodies[a.index()].as_mut().unwrap().pgo_block_counts = vec![crate::pgo::PGO_COUNT_MAX - 5, 10, 0];
        sat.bodies[b.index()].as_mut().unwrap().pgo_entry_count = Some(100);
        sat.bodies[b.index()].as_mut().unwrap().pgo_block_counts = vec![100, 20, 0];
        merge_direct_duplicates_pre_late(&mut sat);
        let rep = sat.body(a).unwrap();
        assert_eq!(rep.pgo_entry_count, Some(u64::MAX));
        assert_eq!(rep.pgo_block_counts[0], crate::pgo::PGO_COUNT_MAX);
        assert_ne!(rep.pgo_block_counts[0], crate::pgo::PGO_COUNT_UNKNOWN);

        // 3) Cold address-taken `-Oz` duplicate merging with hot O2 peer before `pgo_split`
        //    upgrades `opt_size` to `None`, stays hot in C3 layout, and outlines once.
        let mut sp_src = String::from("decl @sink(i64) -> i64 import nounwind\n");
        for name in ["f_cold", "f_hot"] {
            writeln!(sp_src, "func @{name}(i64) -> i64 local {{\nblock0(x: i64):\n  z = iconst.i64 0\n  cond = icmp eq x, z\n  brif cond, block1, block2\nblock1:\n  c1 = iconst.i64 17\n  t0 = call @sink(x)\n  t1 = iadd t0, c1\n  t2 = imul t1, c1\n  t3 = call @sink(t2)\n  t4 = bxor t3, t1\n  t5 = iadd t4, c1\n  t6 = imul t5, t2\n  t7 = call @sink(t6)\n  t8 = iadd t7, t4\n  t9 = imul t8, c1\n  t10 = bxor t9, t6\n  t11 = iadd t10, t8\n  return t11\nblock2:\n  c2 = iconst.i64 31\n  h0 = call @sink(x)\n  h1 = iadd h0, c2\n  h2 = imul h1, c2\n  h3 = call @sink(h2)\n  h4 = iadd h3, h1\n  h5 = bxor h4, h2\n  h6 = iadd h5, c2\n  h7 = imul h6, h1\n  h8 = call @sink(h7)\n  h9 = iadd h8, h5\n  return h9\n}}").unwrap();
        }
        sp_src += "data @vtable export rodata align 8 zero 8 reloc 0 @f_cold\nfunc @driver(i64) -> i64 export {\n  sig0 = (i64) -> i64\nblock0(x: i64):\n  vt = symbol_addr @vtable\n  fp = load.i64 vt\n  a = call_indirect sig0, fp(x)\n  b0 = call @f_hot(x)\n  b1 = call @f_hot(b0)\n  b2 = call @f_hot(b1)\n  b3 = call @f_hot(b2)\n  c0 = call @f_cold(x)\n  c1 = call @f_cold(c0)\n  c2 = call @f_cold(c1)\n  c3 = call @f_cold(c2)\n  s0 = iadd a, b3\n  s1 = iadd s0, c3\n  return s1\n}\n";
        let mut sm = parse(&sp_src);
        sm.decls.whole_program = true;
        let (fc_id, fh_id) = (fid(&sm, "f_cold"), fid(&sm, "f_hot"));
        {
            let fc = sm.bodies[fc_id.index()].as_mut().unwrap();
            fc.opt_size = OptSize::MinSize;
            fc.pgo_entry_count = Some(0);
            fc.pgo_block_counts = vec![0, 0, 0];
            let fh = sm.bodies[fh_id.index()].as_mut().unwrap();
            fh.pgo_entry_count = Some(1000);
            fh.pgo_block_counts = vec![1000, 0, 1000];
        }
        let before = [0, 7].map(|x| eval_with_sink(&sm, "driver", x));
        crate::optimize_module(&mut sm, crate::OptLevel::O2);
        verify_module(&sm).unwrap();
        assert!(sm.body(fc_id).is_some() && sm.body(fh_id).is_none());
        let rep = sm.body(fc_id).unwrap();
        assert_eq!((rep.opt_size, rep.pgo_entry_count), (OptSize::None, Some(1000)));
        assert_eq!(sm.defined_funcs().filter(|(id, _)| sm.decls.func(*id).name.contains(".cold.")).count(), 1);
        assert!(!crate::pgo::compute_c3_layout(&sm).is_cold[fc_id.index()]);
        assert_eq!([0, 7].map(|x| eval_with_sink(&sm, "driver", x)), before);
    }

    fn refine_by_full_scans(
        mut multi: Vec<SmallVec<[FuncId; 2]>>,
        calls: &[Vec<usize>],
        class: &mut [u32],
        mut next_class: u32,
    ) -> (Vec<SmallVec<[FuncId; 2]>>, usize) {
        let mut rounds = 0;
        loop {
            let (mut next_multi, mut reclass) = (Vec::new(), Vec::new());
            for grp in multi {
                let mut sub: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
                let mut idx = FxHashMap::<Vec<u32>, usize>::default();
                for &id in &grp {
                    let key: Vec<u32> = calls[id.index()].iter().map(|&c| class[c]).collect();
                    let k = *idx.entry(key).or_insert(sub.len());
                    if k == sub.len() { sub.push(SmallVec::new()); }
                    sub[k].push(id);
                }
                for (k, members) in sub.into_iter().enumerate() {
                    if k > 0 {
                        reclass.extend(members.iter().map(|&id| (id, next_class)));
                        next_class += 1;
                    }
                    if members.len() > 1 { next_multi.push(members); }
                }
            }
            multi = next_multi;
            if reclass.is_empty() { return (multi, rounds); }
            rounds += 1;
            for (id, cid) in reclass { class[id.index()] = cid; }
        }
    }

    fn check_refinement(groups: &[Vec<usize>], calls: &[Vec<usize>]) -> (Vec<Vec<usize>>, usize) {
        let mut class = vec![NOT_CAND; calls.len()];
        let mut callees = CandidateCallees::default();
        for (k, g) in groups.iter().enumerate() {
            for &i in g {
                class[i] = k as u32;
                if g.len() > 1 { callees.extend(calls[i].iter().copied().map(FuncId::new)); }
            }
        }
        let multi: Vec<SmallVec<[FuncId; 2]>> = groups.iter().filter(|g| g.len() > 1).map(|g| g.iter().copied().map(FuncId::new).collect()).collect();
        let mut full_class = class.clone();
        let (full, rounds) = refine_by_full_scans(multi.clone(), calls, &mut full_class, groups.len() as u32);
        let refined = refine_groups(multi, &callees, &mut class, groups.len() as u32);
        assert_eq!((&refined, &class), (&full, &full_class));
        (refined.iter().map(|g| g.iter().map(|id| id.index()).collect()).collect(), rounds)
    }

    #[test]
    fn bisimulation_cyclic_families_chains_and_refinement_oracle() {
        // 1) Mutually recursive even/odd families: `_b` merges into `_a`, `_c` (distinct leaf) stays apart.
        let mut src = String::from(
            "func @leaf1(i64) -> i64 local {\nblock0(x: i64):\n  c = iconst.i64 11\n  r = iadd x, c\n  return r\n}\n\
             func @leaf2(i64) -> i64 local {\nblock0(x: i64):\n  c = iconst.i64 29\n  r = iadd x, c\n  return r\n}\n",
        );
        for (sfx, leaf) in [("a", "leaf1"), ("b", "leaf1"), ("c", "leaf2")] {
            writeln!(src, "func @even_{sfx}(i64) -> i64 local {{\nblock0(n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  done = icmp eq n, z\n  brif done, block1, block2\nblock1:\n  r = call @{leaf}(n)\n  return r\nblock2:\n  m = isub n, one\n  r2 = call @odd_{sfx}(m)\n  return r2\n}}").unwrap();
            writeln!(src, "func @odd_{sfx}(i64) -> i64 local {{\nblock0(n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  done = icmp eq n, z\n  brif done, block1, block2\nblock1:\n  r = iconst.i64 100\n  return r\nblock2:\n  m = isub n, one\n  r2 = call @even_{sfx}(m)\n  return r2\n}}").unwrap();
        }
        src += "func @driver(i64) -> i64 export {\nblock0(n: i64):\n  a = call @even_a(n)\n  b = call @even_b(n)\n  c = call @even_c(n)\n  s = iadd a, b\n  out = iadd s, c\n  return out\n}\n";
        let mut m = parse(&src);
        m.decls.whole_program = true;
        let eval = |m: &Module| (0..6).map(|n| Interpreter::new(m).call("driver", &[Val::i64(n)]).unwrap()).collect::<Vec<_>>();
        let before = eval(&m);
        merge_direct_duplicates(&mut m);
        verify_module(&m).unwrap();
        assert!(has_body(&m, "even_a") && has_body(&m, "odd_a") && !has_body(&m, "even_b") && !has_body(&m, "odd_b"));
        assert!(has_body(&m, "even_c") && has_body(&m, "odd_c"));
        assert_eq!(eval(&m), before);

        // 2) Deep call chains (past FULL_ROUNDS) merge only duplicates.
        let depth = 64usize;
        let mut chain_src = String::new();
        for (ch, c) in [("a", 11), ("b", 29), ("c", 11)] {
            writeln!(chain_src, "func @{ch}_0(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {c}\n  y = imul x, c\n  return y\n}}").unwrap();
            for i in 1..=depth {
                writeln!(chain_src, "func @{ch}_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  r = call @{ch}_{}(y)\n  return r\n}}", i - 1).unwrap();
            }
        }
        writeln!(chain_src, "func @driver(i64) -> i64 export {{\nblock0(x: i64):\n  a = call @a_{depth}(x)\n  b = call @b_{depth}(x)\n  c = call @c_{depth}(x)\n  s = isub a, b\n  r = iadd s, c\n  return r\n}}").unwrap();
        let mut cm = parse(&chain_src);
        cm.decls.whole_program = true;
        merge_direct_duplicates(&mut cm);
        verify_module(&cm).unwrap();
        for i in 0..=depth {
            assert!(has_body(&cm, &format!("a_{i}")) && has_body(&cm, &format!("b_{i}")) && !has_body(&cm, &format!("c_{i}")));
        }
        let sum = (depth * (depth + 1) / 2) as i64;
        assert_eq!(Interpreter::new(&cm).call("driver", &[Val::i64(5)]).unwrap(), [Val::i64((5 + sum) * (11 - 29 + 11))]);

        // 3) `refine_groups` matches full-scan oracle on chains, rings, swapped callees, and random graphs.
        let pairs = |n: usize| (0..n).map(|k| vec![2 * k, 2 * k + 1]).collect::<Vec<_>>();
        assert_eq!(check_refinement(&[vec![0], vec![1], vec![2, 3]], &[vec![], vec![], vec![0, 1], vec![1, 0]]), (vec![], 1));
        let ring = |n: usize| (0..2 * n).map(|i| vec![(i + 2) % (2 * n)]).collect::<Vec<_>>();
        assert_eq!(check_refinement(&pairs(20), &ring(20)), (pairs(20), 0));
        let (mut groups, mut calls) = (pairs(20), ring(20));
        groups.extend([vec![40], vec![41]]);
        calls.extend([vec![], vec![]]);
        calls[0].push(40);
        calls[1].push(41);
        assert_eq!(check_refinement(&groups, &calls), (vec![], 20));
        let mut past_full = 0;
        for seed in 0..200u64 {
            let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let mut below = |n: usize| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 32) as usize) % n };
            let (copies, n) = (2 + below(4), 1 + below(30));
            let g: Vec<Vec<usize>> = (0..n).map(|k| (k * copies..(k + 1) * copies).collect()).collect();
            let mut c = Vec::new();
            for k in 0..n {
                let cs: Vec<usize> = (0..1 + below(3)).map(|_| (k + n - 1 - below(n.min(3))) % n).collect();
                for copy in 0..copies {
                    c.push(cs.iter().map(|t| if below(50) == 0 { below(n * copies) } else { t * copies + copy }).collect());
                }
            }
            let (_, rounds) = check_refinement(&g, &c);
            past_full += usize::from(rounds > FULL_ROUNDS);
        }
        assert!(past_full > 30);
    }

    #[test]
    fn dedup_anon_data_reloc_chains_and_cse_folded_constants() {
        let mut m = parse(r#"
data @__forge_alloc.s1 local rodata align 1 = "panic msg"
data @__forge_alloc.s2 local rodata align 1 = "panic msg"
data @__forge_alloc.loc1 local rodata align 8 zero 8 reloc 0 @__forge_alloc.s1
data @__forge_alloc.loc2 local rodata align 8 zero 8 reloc 0 @__forge_alloc.s2
decl @sink(ptr, i64, i64) -> i64 import nounwind
func @a(i64) -> i64 local cold {
block0(x: i64):
  p = symbol_addr @__forge_alloc.loc1
  c = iconst.i64 8
  y = iadd x, c
  z = imul y, c
  w = iadd z, c
  u = imul w, c
  v = iadd u, c
  t = imul v, c
  q = iadd t, c
  r = call @sink(p, q, c)
  return r
}
func @b(i64) -> i64 local cold {
block0(x: i64):
  p = symbol_addr @__forge_alloc.loc2
  c1 = iconst.i64 16
  c2 = iconst.i64 8
  y = iadd x, c1
  z = imul y, c2
  w = iadd z, c1
  u = imul w, c2
  v = iadd u, c1
  t = imul v, c2
  q = iadd t, c1
  r = call @sink(p, q, c2)
  return r
}
func @driver(i64) -> i64 export cold {
block0(x: i64):
  r1 = call @a(x)
  r2 = call @b(r1)
  return r2
}
"#);
        m.decls.whole_program = true;
        dedup_anon_data(&mut m);
        assert!(merge_parameterized(&mut m), "{m}");
        verify_module(&m).unwrap();
        let helpers = param_helpers(&m);
        assert_eq!(helpers.len(), 1);
        assert_eq!(helpers[0].sig.params.len(), 2, "unified loc + 1 differing const");
    }

    #[test]
    fn dispatch_helper_merging_respects_site_budget_and_scope() {
        let fixture = |count: usize, sfx: &str| {
            let mut src = String::new();
            let body = add_chain(18, "iadd", "y");
            let (mut cases, mut arms) = (Vec::new(), String::new());
            for k in 0..count {
                writeln!(src, "func @h{sfx}{k}(i64, i64) -> i64 local {{\nblock0(v0: i64, y: i64):\n{body}  return v18\n}}").unwrap();
                cases.push(format!("{}: block{}", k * 3, k + 1));
                writeln!(arms, "block{}:\n  r{k} = call @h{sfx}{k}(x, y)\n  return r{k}", k + 1).unwrap();
            }
            for k in count..16 {
                cases.push(format!("{}: block{}", k * 3, k + 1));
                writeln!(arms, "block{}:\n  return x", k + 1).unwrap();
            }
            writeln!(src, "func @route{sfx}(i64, i64, i64) -> i64 export noinline {{\nblock0(tag: i64, x: i64, y: i64):\n  switch tag, block17 [{}]\n{arms}block17:\n  return x\n}}", cases.join(", ")).unwrap();
            src
        };
        let five = fixture(5, "");
        for (src, limit, expected) in [
            (fixture(4, ""), 4, 4),
            (five.clone(), 4, 1),
            (five.replace("  r0 = call", "  ptr = symbol_addr @h0\n  r0 = call"), 4, 5),
            (five.replace("local {", "local alwaysinline {"), 4, 5),
            (five.replace("local {", "local noinline {"), 4, 5),
            (fixture(4, "") + &fixture(4, "b"), 4, 8),
            (five + "func @other(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  r = call @h0(x, y)\n  return r\n}\n", 4, 5),
        ] {
            let mut m = parse(&src);
            merge_dispatch_helpers(&mut m, limit);
            verify_module(&m).unwrap();
            assert_eq!(m.defined_funcs().filter(|(id, _)| m.decls.func(*id).name.starts_with('h')).count(), expected);
        }
    }

    #[test]
    fn parameterized_merge_policies_thunks_rounds_and_guards() {
        // 1) Direct cold callers merge into 1 helper (2 extra params), idempotent, interpreter-checked.
        let mut m = variant_module(4, "i64", "", "cold", false);
        let before = [0, 9, -4].map(|x| effect_trace(&m, x));
        let old = live_size(&m);
        assert!(merge_parameterized(&mut m));
        verify_module(&m).unwrap();
        assert_eq!((param_helpers(&m).len(), param_helpers(&m)[0].sig.params.len()), (1, 3));
        assert!((0..4).all(|k| !has_body(&m, &format!("fmt{k}"))));
        assert!(live_size(&m) < old && !merge_parameterized(&mut m));
        assert_eq!([0, 9, -4].map(|x| effect_trace(&m, x)), before);

        // 2) Small table entries skip thunks unless size-opt (`allow_warm`); cold/large table entries merge.
        let mut m = variant_module(5, "i64", "", "", true);
        let b17 = effect_trace(&m, 17);
        assert!(!merge_parameterized(&mut m));
        assert!(merge_parameterized_with_uses(&mut m, true, 1).0);
        verify_module(&m).unwrap();
        assert_eq!(effect_trace(&m, 17), b17);

        let mut cold_t = variant_module(5, "i64", "cold", "", true);
        assert!(merge_parameterized(&mut cold_t));
        assert!((0..5).all(|k| cold_t.body(fid(&cold_t, &format!("fmt{k}"))).unwrap().num_live_insts() <= 5));
        assert_eq!(effect_trace(&cold_t, 17), b17);

        let mut large_t = parse(&variant_source(5, "i64", "", "", true).replace("  return i", "  j = imul i, x\n  l = bxor j, x\n  r = imul l, i\n  return r"));
        let bl = effect_trace(&large_t, 17);
        assert!(merge_parameterized(&mut large_t));
        assert_eq!(effect_trace(&large_t, 17), bl);

        // 3) Warm direct callers stay unmerged; cold blocks & PGO-cold merge; PGO-hot stays unmerged.
        assert!(!merge_parameterized(&mut variant_module(4, "i64", "", "", false)));
        let mut cb = variant_module(4, "i64", "", "coldblock", false);
        let b2 = effect_trace(&cb, 2);
        assert!(merge_parameterized(&mut cb));
        assert_eq!(effect_trace(&cb, 2), b2);

        let mut pgo_m = variant_module(4, "i64", "cold", "cold", false);
        for k in 0..4 {
            let id = fid(&pgo_m, &format!("fmt{k}"));
            pgo_m.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(5_000);
        }
        assert!(!merge_parameterized(&mut pgo_m), "PGO-hot must not merge");
        for k in 0..4 {
            let id = fid(&pgo_m, &format!("fmt{k}"));
            pgo_m.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(0);
        }
        assert!(merge_parameterized(&mut pgo_m), "PGO-cold should merge");

        // 4) Multi-round: callers of a merged group merge in a subsequent round.
        let mut m2_src = variant_source(3, "i64", "cold", "cold", false);
        for k in 0..3 {
            writeln!(m2_src, "func @w{k}(i64) -> i64 local cold {{\nblock0(x: i64):\n  v0 = iadd x, x\n{}  y = call @fmt{k}(v12)\n  z = iadd y, v1\n  return z\n}}", add_chain(12, "imul", "x")).unwrap();
            m2_src = m2_src.replace(&format!("r{k} = call @fmt{k}(x)"), &format!("r{k} = call @w{k}(x)"));
        }
        let mut m2 = parse(&m2_src);
        m2.decls.whole_program = true;
        let b6 = effect_trace(&m2, 6);
        run(&mut m2);
        verify_module(&m2).unwrap();
        assert_eq!(param_helpers(&m2).len(), 2);
        assert_eq!(effect_trace(&m2, 6), b6);

        // 5) Exclusions: memop lengths, i128 wide consts, self-recursion, tail-call arg limit, `__forge_cold_*`.
        let base2 = variant_source(2, "i64", "", "cold", false);
        assert!(!merge_parameterized(&mut parse(&base2.replace("  kk = ", "  memcpy x, p, k\n  kk = "))));
        assert!(!merge_parameterized(&mut variant_module(3, "i128", "", "cold", false)));
        let mut cold_h = parse(&variant_source(4, "i64", "cold", "cold", false).replace("@fmt", "@forge_cold_return_"));
        cold_h.decls.whole_program = true;
        assert!(!merge_parameterized(&mut cold_h));

        let text = variant_source(3, "i64", "", "cold", false);
        let st = text.find("func @fmt0").unwrap();
        let en = st + text[st..].find("\n}\n").unwrap();
        let mut rec_m = parse(&format!("{}{}{}", &text[..st], text[st..en].replace("call @effect", "call @fmt0"), &text[en..]));
        rec_m.decls.whole_program = true;
        assert!(merge_parameterized(&mut rec_m));
        assert!(has_body(&rec_m, "fmt0") && param_helpers(&rec_m).len() == 1);

        let mut tc_src = base2;
        for name in ["fmt0", "fmt1"] {
            tc_src = tc_src.replace(&format!("func @{name}(i64)"), &format!("func @{name}(i64, i64, i64, i64, i64)"))
                .replace(&format!("call @{name}(x)"), &format!("call @{name}(x, x, x, x, x)"));
        }
        tc_src = tc_src.replacen("block0(x: i64):", "block0(x: i64, a0: i64, a1: i64, a2: i64, a3: i64):", 2);
        tc_src += "func @tail(i64) -> i64 export cold {\nblock0(x: i64):\n  r = call @fmt1(x, x, x, x, x)\n  return r\n}\n";
        assert!(!merge_parameterized(&mut parse(&tc_src)), "tail-call target must keep register args");

        // 6) Warm atomic RMW & loop-constant vtable caps (stay un-thunked below cap, merge above cap or at -Os).
        let atomic_vt = |ops: usize| {
            let mut s = String::new();
            for k in 0..3 {
                writeln!(s, "func @cl{k}(ptr, i64) -> i64 local {{\nblock0(p: ptr, x: i64):\n  off = iconst.i64 {}\n  one = iconst.i64 1\n  old = atomic_rmw.i64 add relaxed p, one\n  v0 = iadd old, off\n{}  return v{ops}\n}}", 8 * (k + 1), add_chain(ops, "iadd", "x")).unwrap();
            }
            s += "data @table local rodata align 8 zero 24 reloc 0 @cl0 reloc 8 @cl1 reloc 16 @cl2\n";
            let mut m = parse(&s);
            m.decls.whole_program = true;
            m
        };
        let mut small_a = atomic_vt(16);
        assert!(!merge_parameterized(&mut small_a) && merge_parameterized_with_uses(&mut small_a, true, 1).0);
        assert!(merge_parameterized(&mut atomic_vt(40)));

        let loop_vt = |ops: usize, in_loop_const: bool| {
            let mut s = String::new();
            for k in 0..3 {
                let (lconst, oconst) = if in_loop_const { (3 + 7 * k, 5) } else { (5, 11 + 13 * k) };
                writeln!(s, "func @sc{k}(i64) -> i64 local {{\nblock0(n: i64):\n  c = iconst.i64 {lconst}\n  tag = iconst.i64 {oconst}\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero, tag)\nblock1(i: i64, acc: i64):\n  cond = icmp ult i, n\n  brif cond, block2, block3\nblock2:\n  v0 = imul acc, c\n{}  ni = iadd i, one\n  jump block1(ni, v{ops})\nblock3:\n  res = iadd acc, tag\n  return res\n}}", add_chain(ops, "iadd", "i")).unwrap();
            }
            s += "data @table local rodata align 8 zero 24 reloc 0 @sc0 reloc 8 @sc1 reloc 16 @sc2\n";
            let mut m = parse(&s);
            m.decls.whole_program = true;
            m
        };
        let mut med_lp = loop_vt(12, true);
        assert!(!merge_parameterized(&mut med_lp) && merge_parameterized_with_uses(&mut med_lp, true, 1).0);
        assert!(merge_parameterized(&mut loop_vt(12, false)), "outside-loop const still merges");
        assert!(merge_parameterized(&mut loop_vt(130, true)), "large loop body merges above cap");
    }

    #[test]
    fn shared_callee_merge_features_debug_and_hot_vtable_loop_guards() {
        // 1) Combined callee + constant differences + target_features + aarch64_fp16 + debug line tables.
        let mut m = specialized_module();
        let (a, b) = (fid(&m, "a"), fid(&m, "b"));
        m.decls.funcs[a.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        run(&mut m);
        assert_eq!(shared_helpers(&m), 0, "distinct target_features must not share");
        m.decls.funcs[b.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        m.bodies[a.index()].as_mut().unwrap().aarch64_fp16 = Some(true);
        m.bodies[b.index()].as_mut().unwrap().aarch64_fp16 = Some(false);
        run(&mut m);
        assert_eq!(shared_helpers(&m), 0, "distinct aarch64_fp16 must not share");

        m.bodies[b.index()].as_mut().unwrap().aarch64_fp16 = Some(true);
        m.decls.whole_program = false;
        m.decls.debug = Some(Box::new(DebugInfo {
            files: vec!["t.rs".into()],
            funcs: vec![DebugFunc { func: a, name: "a".into(), linkage_name: "a".into(), file: 0, line: 10 }],
            ..DebugInfo::default()
        }));
        for f in m.bodies.iter_mut().flatten() { f.locs = vec![forge_ir::pack_loc(0, 10, 1); f.insts.len()]; }
        let before = Interpreter::new(&m).call("caller", &[Val::i64(5)]).unwrap();
        let n = m.decls.funcs.len();
        run(&mut m);
        verify_module(&m).unwrap();
        assert_eq!(m.decls.funcs.len(), n + 1);
        let h_id = FuncId::new(n);
        assert_eq!(m.decls.func(h_id).target_features(), &["aes"]);
        assert_eq!(m.body(h_id).unwrap().aarch64_fp16, Some(true));
        assert!(!m.body(h_id).unwrap().locs.is_empty());
        assert!(m.decls.debug.as_deref().unwrap().funcs.iter().any(|d| d.func == h_id));
        assert_eq!(Interpreter::new(&m).call("caller", &[Val::i64(5)]).unwrap(), before);

        // PGO-hot blocks shared-callee merge; PGO-cold merges.
        let mut pm = specialized_module();
        for name in ["a", "b"] {
            let id = fid(&pm, name);
            pm.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(5_000);
        }
        run(&mut pm);
        assert_eq!(shared_helpers(&pm), 0);
        for name in ["a", "b"] {
            let id = fid(&pm, name);
            pm.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(0);
        }
        run(&mut pm);
        assert_eq!(shared_helpers(&pm), 1);

        // 2) Non-cold vtable entries & warm loop calls stay direct at O2/O3, merge under -Oz / cold / above cap.
        let make_vt = |attrs: &str, ops: usize| {
            let mut s = String::from("decl @sink(i64) -> i64 import nounwind\n");
            for k in 0..2 {
                writeln!(s, "func @in{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}", k + 3).unwrap();
                writeln!(s, "func @vt{k}(i64) -> i64 local {attrs} {{\nblock0(v0: i64):\n{}  r = call @in{k}(v{ops})\n  return r\n}}", add_chain(ops, "iadd", "v0")).unwrap();
            }
            s += "data @vtable local rodata align 8 zero 16 reloc 0 @vt0 reloc 8 @vt1\nfunc @driver(i64) -> i64 export {\n  sig0 = (i64) -> i64\nblock0(x: i64):\n  t = symbol_addr @vtable\n  p0 = load.i64 t\n  p1 = load.i64 t+8\n  r0 = call_indirect sig0, p0(x)\n  r1 = call_indirect sig0, p1(r0)\n  return r1\n}\n";
            let mut m = parse(&s);
            m.decls.whole_program = true;
            m
        };
        let mut med_vt = make_vt("", 24);
        let b5 = eval_with_sink(&med_vt, "driver", 5);
        run_sized(&mut med_vt, 0);
        assert_eq!(shared_helpers(&med_vt), 0, "medium non-cold vtable stays direct");
        run_sized(&mut med_vt, 2);
        assert_eq!(shared_helpers(&med_vt), 1, "-Oz merges medium vtable");
        assert_eq!(eval_with_sink(&med_vt, "driver", 5), b5);

        let mut big_vt = make_vt("", 55);
        run_sized(&mut big_vt, 0);
        assert_eq!(shared_helpers(&big_vt), 1, "large loop-free vtable merges above cap");

        // Warm loop call stays direct in non-cold drop_glue while outside-loop call merges; cold / -Oz merges loop call.
        let make_loop = |attrs: &str, loop_diff: bool, fin_diff: bool| {
            let mut s = String::from("decl @sink(i64) -> i64 import nounwind\n");
            for (name, c) in [("common", 1), ("e0", 2), ("e1", 3), ("f0", 5), ("f1", 7)] {
                writeln!(s, "func @{name}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {c}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}").unwrap();
            }
            for k in 0..2 {
                let lc = if loop_diff { format!("e{k}") } else { "common".into() };
                let fc = if fin_diff { format!("f{k}") } else { "f0".into() };
                writeln!(s, "func @drop{k}(i64) -> i64 local {attrs} {{\nblock0(n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero, n)\nblock1(i: i64, acc: i64):\n  cond = icmp ult i, n\n  brif cond, block2, block3\nblock2:\n  v0 = iadd acc, i\n{}  step = call @{lc}(v10)\n  ni = iadd i, one\n  jump block1(ni, step)\nblock3:\n  done = call @{fc}(acc)\n  return done\n}}", add_chain(10, "iadd", "i")).unwrap();
            }
            s += "func @driver(i64) -> i64 export {\nblock0(n: i64):\n  a = call @drop0(n)\n  b = call @drop1(n)\n  s = iadd a, b\n  return s\n}\n";
            let mut m = parse(&s);
            m.decls.whole_program = true;
            m
        };
        let mut lp1 = make_loop("dropglue", true, false);
        let bl4 = eval_with_sink(&lp1, "driver", 4);
        run_sized(&mut lp1, 0);
        assert_eq!(shared_helpers(&lp1), 0, "warm loop call stays direct");
        run_sized(&mut lp1, 2);
        assert_eq!(shared_helpers(&lp1), 1, "-Oz merges loop call");
        assert_eq!(eval_with_sink(&lp1, "driver", 4), bl4);

        let mut lp2 = make_loop("dropglue", false, true);
        let bl2 = eval_with_sink(&lp2, "driver", 4);
        run_sized(&mut lp2, 0);
        assert_eq!(shared_helpers(&lp2), 1, "outside-loop callee merges while loop call stays direct");
        assert_eq!(eval_with_sink(&lp2, "driver", 4), bl2);

        let mut lp_cold = make_loop("cold", true, false);
        run_sized(&mut lp_cold, 0);
        assert_eq!(shared_helpers(&lp_cold), 1);

        // 3) Combined callee + constant merging and `__forge_cold_*` exclusion.
        let mut comb_src = String::from("decl @sink(i64) -> i64 import nounwind\n");
        for k in 0..3 {
            writeln!(comb_src, "func @leaf{k}(i64, i64) -> i64 local noinline {{\nblock0(x: i64, y: i64):\n  c = iconst.i64 {}\n  s = imul x, c\n  d = isub s, y\n  z = call @sink(d)\n  return z\n}}", k + 1).unwrap();
            writeln!(comb_src, "func @drop{k}(i64) -> i64 local dropglue {{\nblock0(x: i64):\n  k = iconst.i64 {}\n  v0 = iadd x, k\n{}  a = call @leaf{k}(k, v14)\n  r = call @leaf{k}(a, k)\n  return r\n}}", (k + 1) * 11, add_chain(14, "iadd", "k")).unwrap();
        }
        comb_src += "func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = call @drop0(x)\n  b = call @drop1(a)\n  c = call @drop2(b)\n  return c\n}\n";
        let mut cm = parse(&comb_src);
        cm.decls.whole_program = true;
        let orig_res = eval_with_sink(&cm, "driver", 5);
        merge_shared_callees(&mut cm);
        verify_module(&cm).unwrap();
        assert_eq!(shared_helpers(&cm), 1);
        assert_eq!(eval_with_sink(&cm, "driver", 5), orig_res);

        let mut cold_h = parse(&comb_src.replace("@drop", "@forge_cold_args_"));
        cold_h.decls.whole_program = true;
        merge_shared_callees(&mut cold_h);
        assert_eq!(shared_helpers(&cold_h), 0);
    }

    #[test]
    fn wasm_shared_bodies_never_bind_an_imported_callee() {
        let make = |ptr32: bool, clears: &str| {
            let (mut src, ptr) = if ptr32 { (String::from("ptr32\n"), "i32") } else { (String::new(), "i64") };
            src += "decl @release(i32) import nounwind\n";
            for k in 0..2 { src += &clears.replace("{k}", &k.to_string()); }
            for k in 0..2 {
                writeln!(src, "func @drop{k}({ptr}) local dropglue noinline {{\nblock0(p: {ptr}):\n  v0 = load.i32 p\n{}  call @clear{k}(v16)\n  return\n}}", add_chain(16, "iadd", "v0")).unwrap();
            }
            writeln!(src, "func @driver({ptr}) export {{\nblock0(p: {ptr}):\n  call @drop0(p)\n  call @drop1(p)\n  return\n}}").unwrap();
            src
        };
        let bindgen = "decl @clear{k}(i32) import nounwind wasmimport \"__wbindgen_placeholder__\" \"__wbg_clear_{k}\"\n";
        let imported = "decl @clear{k}(i32) import nounwind\n";
        let local = "func @clear{k}(i32) local noinline {\nblock0(h: i32):\n  c = iconst.i32 {k}\n  x = iadd h, c\n  call @release(x)\n  return\n}\n";

        for clears in [bindgen, imported] {
            for sz in 0..=2 {
                let mut m = parse(&make(true, clears));
                let before = m.to_string();
                run_sized(&mut m, sz);
                verify_module(&m).unwrap();
                assert_eq!(m.to_string(), before, "wasm32 must never bind imported callee (size={sz})");
            }
        }
        // Local callee on wasm32 and imported callee on 64-bit still bind.
        for (ptr32, clears) in [(true, local), (false, imported)] {
            let mut m = parse(&make(ptr32, clears));
            run_sized(&mut m, 0);
            verify_module(&m).unwrap();
            assert_eq!(shared_helpers(&m), 1);
        }
    }

    #[test]
    fn inline_asm_symbol_operands_and_musttail_safety() {
        // 1) Inline asm `sym` operands are never parameterized.
        let mut asm_src = String::from("decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(ptr) -> i64 import nounwind\n");
        for k in 0..3 {
            writeln!(asm_src, "data @sym{k} local rodata align 8 = \"\\0{k}\\00\\00\\00\\00\\00\\00\\00\"").unwrap();
            writeln!(asm_src, "func @f{k}(i64) -> i64 local cold {{\nblock0(x: i64):\n  v0 = iadd x, x\n{}  s = symbol_addr @sym{k}\n  r = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(s)\n  out = iadd v10, r\n  return out\n}}", add_chain(10, "iadd", "x")).unwrap();
        }
        asm_src += "func @caller(i64) -> i64 export {\nblock0(x: i64):\n  a = call @f0(x)\n  b = call @f1(a)\n  c = call @f2(b)\n  return c\n}\n";
        for sz in [0, 2] {
            let mut m = parse(&asm_src);
            m.decls.whole_program = true;
            run_sized(&mut m, sz);
            verify_module(&m).unwrap();
            assert!(!any_merged_helper(&m));
            for (_, f) in m.defined_funcs() {
                for (_, i) in f.layout_insts() {
                    if let InstData::Call { callee, args } = *f.inst(i) && crate::util::is_inline_asm_call(&m.decls, callee) {
                        assert!(matches!(f.value_inst_data(f.resolve(f.list(args)[0])), Some(InstData::SymbolAddr { .. })));
                    }
                }
            }
        }

        // 2) Guaranteed tail-call (`MustTail`) functions keep their bodies across parameterized, shared, and address-taken direct ICF.
        let become_src = |marker: &str, differ: &str, escaping: bool| {
            let mut s = format!("ptr32\ndecl @{marker}(i32) -> i32 import nounwind\ndecl @effect(i32) -> i32 import\n");
            let pick = |w: &str, k: usize| if differ == w { k } else { 0 };
            for k in 0..3 {
                writeln!(s, "decl @g{k}(i32) -> i32 import\nfunc @leaf{k}(i32) -> i32 local noinline {{\nblock0(x: i32):\n  c = iconst.i32 {}\n  y = imul x, c\n  z = call @effect(y)\n  return z\n}}", k + 2).unwrap();
                writeln!(s, "func @f{k}(i32) -> i32 local cold {{\n  sig0 = (i32) -> i32\nblock0(x: i32):\n  c = iconst.i32 {}\n  v0 = iadd x, c\n{}  w = call @leaf{}(v10)\n  a = symbol_addr @g{}\n  p = call @{marker}(a)\n  u = call_indirect sig0, p(w)\n  return u\n}}", 3 + 7 * pick("const", k), add_chain(10, "imul", "x"), pick("call", k), pick("callee", k)).unwrap();
            }
            if escaping { s += "data @vt local rodata align 4 zero 12 reloc 0 @f0 reloc 4 @f1 reloc 8 @f2\n"; }
            s += "func @caller(i32) -> i32 export {\nblock0(x: i32):\n  a = call @f0(x)\n  b = call @f1(a)\n  c = call @f2(b)\n  return c\n}\n";
            s
        };
        let has_mt = |m: &Module, name: &str| {
            let f = m.body(fid(m, name)).unwrap();
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { .. }) && crate::util::is_musttail_call(f, &m.decls, i))
        };
        for differ in ["callee", "const", "call"] {
            let mut m = parse(&become_src(forge_ir::wasm_intrinsic::MUSTTAIL, differ, true));
            m.decls.whole_program = true;
            let before = m.to_string();
            run_sized(&mut m, 2);
            assert_eq!(m.to_string(), before, "musttail must not merge ({differ})");
            assert!((0..3).all(|k| has_mt(&m, &format!("f{k}"))));

            // Control: non-marker opaque call merges cleanly.
            let mut ctrl = parse(&become_src("opaque", differ, true));
            ctrl.decls.whole_program = true;
            run_sized(&mut ctrl, 2);
            assert!(any_merged_helper(&ctrl));
        }
        // Address-taken direct ICF duplicates with musttail keep their bodies (non-address-taken duplicate still folds).
        let mut mt_icf = parse(&(become_src(forge_ir::wasm_intrinsic::MUSTTAIL, "none", false)
            + "data @vt local rodata align 4 zero 8 reloc 0 @f0 reloc 4 @f1\n"));
        mt_icf.decls.whole_program = true;
        merge_direct_duplicates(&mut mt_icf);
        verify_module(&mt_icf).unwrap();
        assert!(has_mt(&mt_icf, "f0") && has_mt(&mt_icf, "f1") && !has_body(&mt_icf, "f2"));
    }

    #[test]
    fn merged_helper_names_opt_meta_and_o1_cap_preserved() {
        // 1) `opt_cap 1` functions never merge across direct, parameterized, or shared-callee passes.
        let cap_src = |cap: &str| {
            let mut s = String::from("decl @e0(i64) -> i64 import\ndecl @e1(i64) -> i64 import\n");
            for (name, k, c) in [("t0", 7, "e0"), ("t1", 7, "e0"), ("p0", 11, "e0"), ("p1", 19, "e0"), ("c0", 5, "e0"), ("c1", 5, "e1")] {
                writeln!(s, "func @{name}(i64) -> i64 local noinline cold {{\n{cap}block0(x: i64):\n  v0 = iadd x, x\n{}  k = iconst.i64 {k}\n  r = iadd v20, k\n  z = call @{c}(r)\n  return z\n}}", add_chain(20, "imul", "x")).unwrap();
            }
            s += "func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = call @t0(x)\n  b = call @t1(a)\n  c = call @p0(b)\n  d = call @p1(c)\n  e = call @c0(d)\n  f = call @c1(e)\n  return f\n}\n";
            s
        };
        let mut m1 = parse(&cap_src("  opt_cap 1\n"));
        m1.decls.whole_program = true;
        let before1 = m1.to_string();
        merge_direct_duplicates_pre_late(&mut m1);
        run_sized(&mut m1, 0);
        assert_eq!(m1.to_string(), before1, "opt_cap 1 must never merge");

        // 2) Helper names are independent of FuncIds; helpers and thunks preserve `opt_cap` and `opt_size`.
        let ops = add_chain(42, "iadd", "k");
        let build = |pad: bool| {
            let mut ir = if pad { String::from("func @pad() export {\nblock0:\n  return\n}\n") } else { String::new() };
            writeln!(ir, "data @vt local rodata align 8 zero 16 reloc 0 @p_a reloc 8 @p_b\ndecl @la(i64) -> i64 import\ndecl @lb(i64) -> i64 import").unwrap();
            for (name, k) in [("p_a", 11), ("p_b", 13)] {
                writeln!(ir, "func @{name}(i64) -> i64 local {{\n  opt_cap 2\n  opt_size z\nblock0(v0: i64):\n  k = iconst.i64 {k}\n{ops}  return v42\n}}").unwrap();
            }
            for (name, c) in [("s_a", "la"), ("s_b", "lb")] {
                writeln!(ir, "func @{name}(i64) -> i64 local {{\n  opt_cap 2\n  opt_size z\nblock0(v0: i64):\n  k = iconst.i64 3\n{ops}  r = call @{c}(v42)\n  return r\n}}").unwrap();
            }
            ir += "func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = call @s_a(x)\n  b = call @s_b(a)\n  return b\n}\nfunc @use_vt() -> ptr export {\nblock0:\n  p = symbol_addr @vt\n  return p\n}\n";
            let mut m = parse(&ir);
            m.decls.whole_program = true;
            run_sized(&mut m, 0);
            verify_module(&m).unwrap();
            for name in ["p_a", "p_b", "s_a", "s_b"] {
                let f = m.body(fid(&m, name)).unwrap();
                assert_eq!((f.opt_cap, f.opt_size), (2, OptSize::MinSize), "thunk {name} lost opt meta");
            }
            let mut helpers: Vec<(String, u32)> = m.defined_funcs()
                .filter(|(id, _)| m.decls.func(*id).name.starts_with("forge."))
                .map(|(id, f)| {
                    assert_eq!((f.opt_cap, f.opt_size), (2, OptSize::MinSize));
                    (m.decls.func(id).name.clone(), id.0)
                })
                .collect();
            helpers.sort();
            helpers
        };
        let (a, b) = (build(false), build(true));
        assert!(a.iter().any(|(n, _)| n.starts_with("forge.param.")));
        assert!(a.iter().any(|(n, _)| n.starts_with("forge.shared.")));
        assert_eq!(a.iter().map(|x| &x.0).collect::<Vec<_>>(), b.iter().map(|x| &x.0).collect::<Vec<_>>());
        assert_ne!(a, b, "FuncIds moved while names stayed identical");
    }

    #[test]
    fn parallel_merge_direct_duplicates_matches_single_threaded() {
        // >= 160 local bodies so address scan, fingerprinting, PGO bucketing, and
        // skeleton matching all exercise multi-threaded paths at max_threads=4.
        let mut src = String::new();
        for i in 0..40 {
            for dup in 0..2 {
                writeln!(src, "func @dup_{i}_{dup}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  return y\n}}").unwrap();
            }
        }
        for i in 0..20 {
            for dup in 0..2 {
                writeln!(src, "func @addr_{i}_{dup}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  v0 = iadd x, c\n{}  return v11\n}}", 1000 + i, add_chain(11, "iadd", "c")).unwrap();
            }
        }
        for i in 0..40 {
            writeln!(src, "func @wrap_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  a = call @dup_{i}_0(x)\n  b = call @dup_{i}_1(a)\n  return b\n}}").unwrap();
        }
        writeln!(src, "func @driver(i64) -> i64 export {{\nblock0(x: i64):\n  acc0 = iadd x, x").unwrap();
        let mut acc = 0usize;
        for i in 0..20 {
            writeln!(src, "  p0_{i} = symbol_addr @addr_{i}_0\n  p1_{i} = symbol_addr @addr_{i}_1\n  s0_{i} = iadd p0_{i}, p1_{i}\n  acc{} = iadd acc{acc}, s0_{i}", acc + 1).unwrap();
            acc += 1;
        }
        for i in 0..40 {
            writeln!(src, "  w_{i} = call @wrap_{i}(x)\n  acc{} = iadd acc{acc}, w_{i}", acc + 1).unwrap();
            acc += 1;
        }
        writeln!(src, "  return acc{acc}\n}}").unwrap();

        let mut base = parse(&src);
        base.decls.whole_program = true;
        assert!(base.defined_funcs().count() >= 160);

        let run_with = |mut m: Module, threads: usize| -> String {
            merge_direct_duplicates_pre_late_with_threads(&mut m, threads);
            merge_direct_duplicates_with_threads(&mut m, threads);
            run_sized_inner_with_threads(&mut m, 0, true, threads);
            verify_module(&m).unwrap();
            m.to_string()
        };
        assert_eq!(run_with(base.clone(), 1), run_with(base.clone(), 4));

        // Also exercise the PGO coarse-bucketing parallel path.
        let mut pgo_base = base;
        for (idx, body) in pgo_base.bodies.iter_mut().enumerate() {
            if let Some(f) = body {
                f.pgo_entry_count = Some((idx as u64 + 1) * 10);
                f.pgo_block_counts = vec![(idx as u64 + 1) * 10; f.blocks.len()];
            }
        }
        assert_eq!(run_with(pgo_base.clone(), 1), run_with(pgo_base, 4));
    }
}
