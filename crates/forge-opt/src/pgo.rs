//! Native Forge PGO: Ball-Larus MST instrumentation, Kirchhoff flow
//! reconstruction, self-contained zero-LLVM runtime dump, and C³/HFSort
//! hot/cold function ordering.

use std::cmp::Reverse;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use forge_ir::analysis::{Cfg, DomTree, LoopInfo, reverse_postorder};
use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::pgo::{
    FNV1A_OFFSET_BASIS, FNV1A_PRIME, FPROF_TRAILER_MAGIC, FuncMetaRecord, PgoProfile, build_meta_blob,
    cfg_hash, fnv1a_bytes,
};
use forge_ir::{
    AtomicOrdering, AtomicRmwOp, BinaryOp, Block, BlockCall, DataId, DataKind, DataReloc, FuncId,
    Function, InlineHint, Inst, InstData, IntCC, Linkage, MemFlags, MemOpKind, Module, OptSize,
    Signature, SwitchData, Symbol, Type, Value,
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Target binary format for emitting the self-contained PGO exit hook.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PgoTarget {
    MachO,
    Elf,
    Coff,
}

/// Statistics returned by [`instrument_module`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PgoInstrumentStats {
    pub instrumented_funcs: usize,
    pub total_counters: u32,
    pub mod_hash: u64,
}

/// Statistics returned by [`apply_profile`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PgoApplyStats {
    pub total: usize,
    pub matched: usize,
    pub mismatched: usize,
    pub missing: usize,
    pub hot: usize,
    pub cold: usize,
}

/// Hot/cold function ordering and cold-section classification produced by C³/HFSort.
#[derive(Clone, Debug, Default)]
pub struct PgoLayout {
    /// Defined functions in emission order: `[ordered Hot ..., Cold ...]`.
    pub order: Vec<FuncId>,
    /// Indexed by `FuncId::index()`; `true` places the function in the cold text section.
    pub is_cold: Vec<bool>,
}

// ------------------------------------------------------------------ MST & Kirchhoff

/// One directed edge in the augmented CFG (`RPO blocks 0..n` plus virtual root `n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MstEdge {
    pub src: usize,
    pub dst: usize,
    pub weight: u64,
    pub in_mst: bool,
    pub counter_idx: Option<u32>,
    /// True for the synthetic `(0 -> v_root)` edge used only when a function has no exit blocks.
    pub is_synthetic_infinite_exit: bool,
}

/// Minimum-instrumentation (Maximum Spanning Tree) edge selection for one function.
#[derive(Clone, Debug)]
pub struct CfgMst {
    /// Reachable blocks in reverse post-order (`rpo[0]` is function entry).
    pub rpo: Vec<Block>,
    /// Maps `Block::index()` to `0..rpo.len()`, or `u32::MAX` if unreachable.
    pub rpo_idx: Vec<u32>,
    /// Directed edges in the augmented graph (`edge 0` is always `v_root -> 0`).
    pub edges: Vec<MstEdge>,
    /// Number of non-tree edges (= number of runtime counters allocated for this function).
    pub num_counters: u32,
    /// Virtual root vertex index (`== rpo.len()`).
    pub v_root: usize,
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect(), rank: vec![0; n] }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
        true
    }
}

impl CfgMst {
    /// Fast `(num_blocks, num_counters)` count without building `DomTree`/`LoopInfo`/MST:
    /// on `n + 1` connected vertices any spanning tree has `n` edges, so counters = `total_edges - n`.
    fn count_blocks_and_counters(f: &Function) -> (u32, u32) {
        if f.layout.is_empty() {
            return (0, 0);
        }
        let cfg = Cfg::compute(f);
        let rpo = reverse_postorder(f, &cfg);
        let n = rpo.len();
        if n == 0 {
            return (0, 0);
        }
        let mut total_edges = 1usize; // virtual entry edge `v_root -> 0`
        let mut exit_edges = 0usize;
        for &b in &rpo {
            let succ_len = cfg.succs(b).len();
            if succ_len == 0 {
                total_edges += 1;
                exit_edges += 1;
            } else {
                total_edges += succ_len;
            }
        }
        if exit_edges == 0 {
            total_edges += 1; // synthetic infinite-loop exit `0 -> v_root`
        }
        (n as u32, (total_edges - n) as u32)
    }

    /// Builds the Ball-Larus Maximum Spanning Tree for `f`, keeping hot/inner-loop
    /// edges inside the spanning tree so only non-tree edges are instrumented.
    pub fn build(f: &Function) -> Self {
        if f.layout.is_empty() {
            return CfgMst {
                rpo: Vec::new(),
                rpo_idx: vec![u32::MAX; f.blocks.len()],
                edges: Vec::new(),
                num_counters: 0,
                v_root: 0,
            };
        }
        let cfg = Cfg::compute(f);
        Self::build_with_cfg(f, &cfg)
    }

    fn build_with_cfg(f: &Function, cfg: &Cfg) -> Self {
        let rpo = reverse_postorder(f, cfg);
        let dom = DomTree::compute(f, cfg);
        let loops = LoopInfo::compute(f, cfg, &dom);
        let n = rpo.len();
        let v_root = n;
        let mut rpo_idx = vec![u32::MAX; f.blocks.len()];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_idx[b.index()] = i as u32;
        }

        let mut edges = Vec::with_capacity(n * 2 + 2);
        // Edge 0: virtual entry `v_root -> 0` (weight 0) stays non-tree so entry is always counted.
        edges.push(MstEdge {
            src: v_root,
            dst: 0,
            weight: 0,
            in_mst: false,
            counter_idx: None,
            is_synthetic_infinite_exit: false,
        });

        let mut exit_edges = 0usize;
        for (u, &b) in rpo.iter().enumerate() {
            let term = f.terminator(b).map(|t| *f.inst(t));
            let succs = cfg.succs(b);
            if succs.is_empty() {
                let is_trap = matches!(term, Some(InstData::Trap { .. }));
                let weight = if is_trap { 10 } else { u64::MAX - 2 };
                edges.push(MstEdge {
                    src: u,
                    dst: v_root,
                    weight,
                    in_mst: false,
                    counter_idx: None,
                    is_synthetic_infinite_exit: false,
                });
                exit_edges += 1;
                continue;
            }
            let unwind_block = match term {
                Some(InstData::Invoke { unwind, .. }) => Some(unwind.block),
                _ => None,
            };
            for &s in succs {
                let v = rpo_idx[s.index()] as usize;
                let is_unwind = unwind_block == Some(s);
                let is_cold = is_unwind || f.blocks[s.index()].cold;
                let is_critical = succs.len() > 1 && (cfg.preds(s).len() > 1 || v == 0);
                let is_back_edge = dom.dominates(s, b);
                let depth = if is_back_edge {
                    loops.loop_depth(b).max(1)
                } else {
                    loops.loop_depth(b).min(loops.loop_depth(s))
                };
                let weight = if is_cold {
                    2 + u64::from(is_critical)
                } else {
                    let shift = depth.min(10) * 4;
                    let mut w = 1000u64.saturating_mul(1u64 << shift);
                    if is_back_edge {
                        w = w.saturating_mul(2);
                    }
                    w.saturating_add(u64::from(is_critical))
                };
                edges.push(MstEdge {
                    src: u,
                    dst: v,
                    weight,
                    in_mst: false,
                    counter_idx: None,
                    is_synthetic_infinite_exit: false,
                });
            }
        }

        // Infinite loops (no exits) get a synthetic max-weight `0 -> v_root` MST edge.
        if exit_edges == 0 {
            edges.push(MstEdge {
                src: 0,
                dst: v_root,
                weight: u64::MAX,
                in_mst: false,
                counter_idx: None,
                is_synthetic_infinite_exit: true,
            });
        }

        // Kruskal's Maximum Spanning Tree (deterministic tie-break by edge index).
        let mut order: Vec<usize> = (0..edges.len()).collect();
        order.sort_by_key(|&e| (Reverse(edges[e].weight), e));
        let mut uf = UnionFind::new(n + 1);
        for e in order {
            if uf.union(edges[e].src, edges[e].dst) {
                edges[e].in_mst = true;
            }
        }

        let mut next_counter = 0u32;
        for edge in &mut edges {
            if !edge.in_mst {
                debug_assert!(!edge.is_synthetic_infinite_exit);
                edge.counter_idx = Some(next_counter);
                next_counter += 1;
            }
        }

        CfgMst { rpo, rpo_idx, edges, num_counters: next_counter, v_root }
    }

    /// Reconstructs exact `(entry_count, block_counts, edge_counts)` from
    /// non-tree edge counters via Kirchhoff's flow conservation law on the MST.
    pub fn reconstruct_counts(&self, num_blocks_in_func: usize, counters: &[u64]) -> (u64, Vec<u64>, Vec<u64>) {
        let mut block_counts = vec![0u64; num_blocks_in_func];
        if self.rpo.is_empty() || self.edges.is_empty() {
            return (0, block_counts, Vec::new());
        }
        let nv = self.v_root + 1;
        let mut mst_adj: Vec<SmallVec<[(usize, usize); 4]>> = vec![SmallVec::new(); nv];
        let mut in_edges: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); nv];
        let mut out_edges: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); nv];
        let mut flow: Vec<i128> = vec![0; self.edges.len()];

        for (ei, e) in self.edges.iter().enumerate() {
            out_edges[e.src].push(ei);
            in_edges[e.dst].push(ei);
            if e.in_mst {
                mst_adj[e.src].push((e.dst, ei));
                mst_adj[e.dst].push((e.src, ei));
            } else if let Some(ci) = e.counter_idx {
                flow[ei] = i128::from(counters.get(ci as usize).copied().unwrap_or(0));
            }
        }

        // Iterative post-order traversal of the MST rooted at `v_root`.
        let mut visited = vec![false; nv];
        let mut parent_edge = vec![usize::MAX; nv];
        let mut post_order = Vec::with_capacity(nv);
        let mut stack: Vec<(usize, bool)> = Vec::with_capacity(nv * 2);
        stack.push((self.v_root, false));
        visited[self.v_root] = true;
        while let Some((v, expanded)) = stack.pop() {
            if expanded {
                post_order.push(v);
                continue;
            }
            stack.push((v, true));
            for &(nbr, ei) in &mst_adj[v] {
                if !visited[nbr] {
                    visited[nbr] = true;
                    parent_edge[nbr] = ei;
                    stack.push((nbr, false));
                }
            }
        }

        // Solve each MST edge bottom-up using flow conservation:
        // sum(in_edges[v]) == sum(out_edges[v]).
        for v in post_order {
            if v == self.v_root {
                continue;
            }
            let pe = parent_edge[v];
            debug_assert_ne!(pe, usize::MAX);
            let mut in_sum = 0i128;
            for &ei in &in_edges[v] {
                if ei != pe {
                    in_sum += flow[ei];
                }
            }
            let mut out_sum = 0i128;
            for &ei in &out_edges[v] {
                if ei != pe {
                    out_sum += flow[ei];
                }
            }
            let solved = if self.edges[pe].src == v {
                in_sum - out_sum
            } else {
                out_sum - in_sum
            };
            // Non-atomic multi-threaded counters or mid-function `exit()` can
            // produce slightly inconsistent totals; clamp to non-negative flow.
            flow[pe] = solved.max(0);
        }

        let edge_counts: Vec<u64> = flow.iter().map(|&v| v.clamp(0, i128::from(u64::MAX)) as u64).collect();
        let entry_count = edge_counts[0];
        for (u, &b) in self.rpo.iter().enumerate() {
            let mut in_sum = 0u64;
            for &ei in &in_edges[u] {
                in_sum = in_sum.saturating_add(edge_counts[ei]);
            }
            let mut out_sum = 0u64;
            for &ei in &out_edges[u] {
                out_sum = out_sum.saturating_add(edge_counts[ei]);
            }
            block_counts[b.index()] = in_sum.max(out_sum);
        }
        (entry_count, block_counts, edge_counts)
    }
}

// ------------------------------------------------------------------ Instrumentation

fn insert_counter_inc(
    f: &mut Function,
    block: Block,
    insert_at: usize,
    counters_data: DataId,
    counter_index: u32,
    atomic: bool,
) {
    let ptr_ty = f.ptr_ty();
    let byte_off = i64::from(counter_index) * 8;
    let mut seq: SmallVec<[Inst; 7]> = SmallVec::new();

    let base_inst = f.make_inst(InstData::SymbolAddr { sym: Symbol::Data(counters_data), offset: 0 }, &[ptr_ty]);
    let base = f.first_result(base_inst);
    seq.push(base_inst);

    let addr = if byte_off == 0 {
        base
    } else {
        let off_inst = f.make_inst(InstData::Iconst { ty: ptr_ty, imm: byte_off }, &[ptr_ty]);
        let off = f.first_result(off_inst);
        let add_inst = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [base, off] }, &[ptr_ty]);
        seq.push(off_inst);
        seq.push(add_inst);
        f.first_result(add_inst)
    };

    let one_inst = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 1 }, &[Type::I64]);
    let one = f.first_result(one_inst);
    seq.push(one_inst);

    if atomic {
        let rmw = f.make_inst(
            InstData::AtomicRmw {
                op: AtomicRmwOp::Add,
                ty: Type::I64,
                order: AtomicOrdering::Relaxed,
                addr,
                value: one,
            },
            &[Type::I64],
        );
        seq.push(rmw);
    } else {
        let flags = MemFlags::trusted();
        let ld_inst = f.make_inst(InstData::Load { ty: Type::I64, flags, addr, offset: 0 }, &[Type::I64]);
        let ld = f.first_result(ld_inst);
        let inc_inst = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [ld, one] }, &[Type::I64]);
        let inc = f.first_result(inc_inst);
        let st_inst = f.make_inst(InstData::Store { flags, value: inc, addr, offset: 0 }, &[]);
        seq.push(ld_inst);
        seq.push(inc_inst);
        seq.push(st_inst);
    }

    let insts = &mut f.blocks[block.index()].insts;
    insts.splice(insert_at..insert_at, seq);
}

/// First safe insertion index at the top of `block` (after any `LandingPad`).
fn top_insert_pos(f: &Function, block: Block) -> usize {
    let insts = &f.blocks[block.index()].insts;
    match insts.iter().rposition(|&i| matches!(f.insts[i.index()], InstData::LandingPad)) {
        Some(pos) => pos + 1,
        None => 0,
    }
}

/// Instruments a single function using its precomputed [`CfgMst`], writing into
/// `counters_data[counter_base .. counter_base + mst.num_counters]`.
pub fn instrument_function(
    f: &mut Function,
    mst: &CfgMst,
    counters_data: DataId,
    counter_base: u32,
    atomic: bool,
) {
    if mst.num_counters == 0 || mst.rpo.is_empty() {
        return;
    }
    let cfg = Cfg::compute(f);
    instrument_function_with_cfg(f, mst, &cfg, counters_data, counter_base, atomic);
}

fn instrument_function_with_cfg(
    f: &mut Function,
    mst: &CfgMst,
    cfg: &Cfg,
    counters_data: DataId,
    counter_base: u32,
    atomic: bool,
) {
    if mst.num_counters == 0 || mst.rpo.is_empty() {
        return;
    }
    let orig_succs: Vec<usize> = mst.rpo.iter().map(|&b| cfg.succs(b).len()).collect();
    let orig_preds: Vec<usize> = mst
        .rpo
        .iter()
        .enumerate()
        .map(|(i, &b)| cfg.preds(b).len() + usize::from(i == 0))
        .collect();

    #[cfg(debug_assertions)]
    for &b in &mst.rpo {
        if let Some(t) = f.terminator(b)
            && let InstData::Invoke { unwind, .. } = *f.inst(t)
        {
            let uw_rpo = mst.rpo_idx[unwind.block.index()] as usize;
            debug_assert_eq!(
                orig_preds[uw_rpo], 1,
                "invoke unwind destination {:?} must have a single predecessor (split_unwind_edges invariant)",
                unwind.block
            );
        }
    }

    for edge in &mst.edges {
        let Some(local_idx) = edge.counter_idx else { continue };
        let counter_idx = counter_base + local_idx;

        if edge.src == mst.v_root {
            // Function entry edge `v_root -> rpo[0]`.
            let entry = mst.rpo[0];
            insert_counter_inc(f, entry, 0, counters_data, counter_idx, atomic);
            continue;
        }
        if edge.dst == mst.v_root {
            // Exit edge `rpo[u] -> v_root` (Return or Trap block).
            let b = mst.rpo[edge.src];
            let pos = f.end_insert_pos(b).max(top_insert_pos(f, b));
            insert_counter_inc(f, b, pos, counters_data, counter_idx, atomic);
            continue;
        }

        let b = mst.rpo[edge.src];
        let s = mst.rpo[edge.dst];
        let b_is_invoke = f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Invoke { .. }));

        if orig_preds[edge.dst] == 1 {
            // Single-predecessor target (not entry): place at top of `s` (after any LandingPad).
            let pos = top_insert_pos(f, s);
            insert_counter_inc(f, s, pos, counters_data, counter_idx, atomic);
        } else if orig_succs[edge.src] == 1 && !b_is_invoke {
            // Single-successor source (not Invoke): place before terminator of `b`.
            let pos = f.end_insert_pos(b).max(top_insert_pos(f, b));
            insert_counter_inc(f, b, pos, counters_data, counter_idx, atomic);
        } else {
            // Critical edge (or Invoke normal edge into multi-pred block): split `b -> split -> s`.
            let split = f.append_block();
            f.blocks[split.index()].cold = f.blocks[s.index()].cold;
            if !f.emit_order.is_empty() {
                if f.blocks[split.index()].cold {
                    f.emit_order.push(split);
                } else {
                    let at = f.emit_order.iter().position(|&x| x == b).map_or(f.emit_order.len(), |k| k + 1);
                    f.emit_order.insert(at, split);
                }
            }
            let param_tys: SmallVec<[Type; 4]> =
                f.blocks[s.index()].params.iter().map(|&p| f.value_type(p)).collect();
            let mut forward_args: SmallVec<[Value; 4]> = SmallVec::with_capacity(param_tys.len());
            for ty in param_tys {
                forward_args.push(f.append_block_param(split, ty));
            }
            let dest = f.block_call(s, &forward_args);
            let jump = f.make_inst(InstData::Jump { dest }, &[]);
            f.append_inst(split, jump);
            insert_counter_inc(f, split, 0, counters_data, counter_idx, atomic);

            let term = f.terminator(b).expect("source block has terminator");
            match f.inst_mut(term) {
                InstData::Invoke { normal, unwind, .. } => {
                    // `unwind` always has `orig_preds == 1` after `split_unwind_edges`.
                    debug_assert_ne!(
                        unwind.block, s,
                        "invoke unwind destination must have a single predecessor (split_unwind_edges invariant)"
                    );
                    debug_assert_eq!(normal.block, s, "critical invoke edge must target normal destination");
                    if normal.block == s {
                        normal.block = split;
                    }
                }
                _ => {
                    f.for_each_dest_mut(term, |bc| {
                        if bc.block == s {
                            bc.block = split;
                        }
                    });
                }
            }
        }
    }
}

/// Computes a deterministic 64-bit hash identifying this module's instrumented functions.
fn compute_module_hash(records: &[FuncMetaRecord]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for r in records {
        h ^= fnv1a_bytes(r.name.as_bytes());
        h = h.wrapping_mul(FNV1A_PRIME);
        h ^= r.cfg_hash;
        h = h.wrapping_mul(FNV1A_PRIME);
        h ^= (u64::from(r.num_blocks) << 32) | u64::from(r.num_counters);
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// Declares or reuses an imported libc function, checking parameter compatibility.
fn declare_libc_func(module: &mut Module, name: &str, params: &[Type], ret: Option<Type>) -> Option<(FuncId, Vec<Type>)> {
    if let Some(id) = module.decls.func_by_name(name) {
        let existing = module.decls.func(id);
        let existing_params: Vec<Type> = existing.sig.params.iter().map(|p| p.ty).collect();
        if existing_params != params {
            return None;
        }
        let existing_rets: Vec<Type> = existing.sig.returns.iter().map(|r| r.ty).collect();
        return Some((id, existing_rets));
    }
    let rets_slice: SmallVec<[Type; 1]> = ret.into_iter().collect();
    let sig = Signature::new(params, &rets_slice);
    let id = module.declare_func(name, sig, Linkage::Import);
    module.decls.funcs[id.index()].nounwind = true;
    Some((id, rets_slice.into_vec()))
}

fn declare_local_rodata(module: &mut Module, name: &str, bytes: Vec<u8>, align: u32) -> DataId {
    let id = module.declare_data(name, Linkage::Local, DataKind::ReadOnly);
    module.decls.define_data(id, align, bytes, Vec::new());
    id
}

/// Emits a hex-formatting loop writing `8` lowercase hex characters of `val` (low 32 bits)
/// into `dst_base + dst_off .. dst_base + dst_off + 8`.
fn emit_hex8(
    b: &mut FunctionBuilder<'_>,
    hex_table: Value,
    dst_base: Value,
    dst_off: i64,
    val: Value,
    ptr_ty: Type,
) {
    let loop_blk = b.create_block();
    let done_blk = b.create_block();
    let idx_p = b.func.append_block_param(loop_blk, ptr_ty);
    let zero = b.iconst(ptr_ty, 0);
    b.jump(loop_blk, &[zero]);

    b.switch_to_block(loop_blk);
    let seven = b.iconst(ptr_ty, 7);
    let shift_nib = b.isub(seven, idx_p);
    let two = b.iconst(ptr_ty, 2);
    let shift_bits = b.ishl(shift_nib, two);
    let shifted = b.ushr(val, shift_bits);
    let nib = b.band_imm(shifted, 0xf);
    let tbl_ptr = b.iadd(hex_table, nib);
    let ch = b.load(Type::I8, MemFlags::trusted(), tbl_ptr, 0);
    let off = b.iadd_imm(idx_p, dst_off);
    let out_ptr = b.iadd(dst_base, off);
    b.store(MemFlags::trusted(), ch, out_ptr, 0);
    let next = b.iadd_imm(idx_p, 1);
    let cont = b.icmp_imm(IntCC::Ult, next, 8);
    b.brif(cont, loop_blk, &[next], done_blk, &[]);

    b.switch_to_block(done_blk);
}

/// Stack snapshot chunk size during flush (`512 * 8 = 4096` bytes) so live concurrent
/// counter updates cannot desync written bytes from the FNV-1a trailer checksum.
const PGO_FLUSH_CHUNK_COUNTERS: u32 = 512;

/// Emits the self-contained zero-LLVM `.fprof` flush function and process-exit
/// registration hook directly into `module`.
#[allow(clippy::too_many_arguments)]
fn emit_pgo_runtime(
    module: &mut Module,
    target: PgoTarget,
    mod_hash: u64,
    output_path: &str,
    meta_data: DataId,
    meta_len: usize,
    counters_data: DataId,
    total_counters: u32,
) {
    let ptr_ty = module.decls.ptr_ty();
    let tag = format!("{mod_hash:016x}");

    let Some((fn_getenv, getenv_rets)) = declare_libc_func(module, "getenv", &[ptr_ty], Some(ptr_ty)) else {
        return;
    };
    let Some((fn_fopen, fopen_rets)) = declare_libc_func(module, "fopen", &[ptr_ty, ptr_ty], Some(ptr_ty)) else {
        return;
    };
    let Some((fn_fwrite, fwrite_rets)) =
        declare_libc_func(module, "fwrite", &[ptr_ty, ptr_ty, ptr_ty, ptr_ty], Some(ptr_ty))
    else {
        return;
    };
    let Some((fn_fclose, fclose_rets)) = declare_libc_func(module, "fclose", &[ptr_ty], Some(Type::I32)) else {
        return;
    };
    let Some((fn_rename, rename_rets)) = declare_libc_func(module, "rename", &[ptr_ty, ptr_ty], Some(Type::I32)) else {
        return;
    };
    if getenv_rets != [ptr_ty] || fopen_rets != [ptr_ty] || fwrite_rets != [ptr_ty] || fclose_rets != [Type::I32] {
        return;
    }
    let remove_decl = declare_libc_func(module, "remove", &[ptr_ty], Some(Type::I32));

    let pid_name = match target {
        PgoTarget::Coff => "_getpid",
        PgoTarget::MachO | PgoTarget::Elf => "getpid",
    };
    let getpid_decl = declare_libc_func(module, pid_name, &[], Some(Type::I32));
    let mkdir_decl = match target {
        PgoTarget::MachO | PgoTarget::Elf => declare_libc_func(module, "mkdir", &[ptr_ty, Type::I32], Some(Type::I32)),
        PgoTarget::Coff => declare_libc_func(module, "_mkdir", &[ptr_ty], Some(Type::I32)),
    };

    let d_env_name = declare_local_rodata(
        module,
        &format!("__forge_pgo_env_{tag}"),
        b"FORGE_PGO_GEN_OUT\0".to_vec(),
        1,
    );
    let mut def_bytes = output_path.as_bytes().to_vec();
    def_bytes.push(0);
    let d_default_out = declare_local_rodata(module, &format!("__forge_pgo_def_{tag}"), def_bytes, 1);
    let d_wb = declare_local_rodata(module, &format!("__forge_pgo_wb_{tag}"), b"wb\0".to_vec(), 1);
    let d_hex = declare_local_rodata(module, &format!("__forge_pgo_hex_{tag}"), b"0123456789abcdef".to_vec(), 1);
    let d_mod_hash = declare_local_rodata(
        module,
        &format!("__forge_pgo_mh_{tag}"),
        format!("-{tag}-").into_bytes(),
        1,
    );
    let d_suffix = declare_local_rodata(module, &format!("__forge_pgo_suf_{tag}"), b".fprof\0".to_vec(), 1);
    let d_tmp_prefix = declare_local_rodata(module, &format!("__forge_pgo_tmpp_{tag}"), b".tmp-".to_vec(), 1);

    let d_seq = module.declare_data(&format!("__forge_pgo_seq_{tag}"), Linkage::Local, DataKind::Zeroed);
    module.decls.define_data(d_seq, 8, vec![0u8; 8], Vec::new());

    // Build `__forge_pgo_flush_<tag>`.
    let flush_name = format!("__forge_pgo_flush_{tag}");
    let flush_sig = match target {
        PgoTarget::MachO => Signature::new(&[ptr_ty], &[]),
        PgoTarget::Elf | PgoTarget::Coff => Signature::new(&[], &[]),
    };
    let flush_id = module.declare_func(&flush_name, flush_sig.clone(), Linkage::Local);
    {
        let fd = &mut module.decls.funcs[flush_id.index()];
        fd.nounwind = true;
        fd.inline = InlineHint::Never;
        fd.cold = true;
    }

    let mut func = Function::new_with_ptr(flush_name, flush_sig, module.decls.ptr_32);
    let slot_final = func.create_stack_slot(1024, 8);
    let slot_tmp = func.create_stack_slot(1024, 8);
    let slot_fname = func.create_stack_slot(64, 8);
    let slot_trailer = func.create_stack_slot(16, 8);
    let slot_chunk = (total_counters > 0).then(|| func.create_stack_slot(PGO_FLUSH_CHUNK_COUNTERS * 8, 8));

    let mut ssa = SsaState::default();
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let entry = b.create_block();
        if target == PgoTarget::MachO {
            b.func.append_block_param(entry, ptr_ty);
        }
        let check_env = b.create_block();
        let use_default = b.create_block();
        let have_out = b.create_block();
        let out_ptr_p = b.func.append_block_param(have_out, ptr_ty);
        let len_loop = b.create_block();
        let len_i_p = b.func.append_block_param(len_loop, ptr_ty);
        let len_check_cap = b.create_block();
        let len_done = b.create_block();
        let out_len_p = b.func.append_block_param(len_done, ptr_ty);
        let build_dir = b.create_block();
        let add_slash = b.create_block();
        let no_slash = b.create_block();
        let dir_finish = b.create_block();
        let pos_p = b.func.append_block_param(dir_finish, ptr_ty);
        let write_profile = b.create_block();
        let do_write = b.create_block();
        let fp_p = b.func.append_block_param(do_write, ptr_ty);
        let write_trailer = b.create_block();
        let final_h_p = b.func.append_block_param(write_trailer, Type::I64);
        let close_and_fail = b.create_block();
        let do_rename = b.create_block();
        let write_fail = b.create_block();
        let done = b.create_block();

        // entry: check FORGE_PGO_GEN_OUT
        b.switch_to_block(entry);
        let env_name_ptr = b.symbol_addr(Symbol::Data(d_env_name), 0);
        let env_call = b.call(fn_getenv, &[env_name_ptr], &getenv_rets);
        let env_ptr = b.func.first_result(env_call);
        let env_ok = b.icmp_imm(IntCC::Ne, env_ptr, 0);
        b.brif(env_ok, check_env, &[], use_default, &[]);

        b.switch_to_block(check_env);
        let first_ch = b.load(Type::I8, MemFlags::NOTRAP, env_ptr, 0);
        let non_empty = b.icmp_imm(IntCC::Ne, first_ch, 0);
        b.brif(non_empty, have_out, &[env_ptr], use_default, &[]);

        b.switch_to_block(use_default);
        let def_ptr = b.symbol_addr(Symbol::Data(d_default_out), 0);
        b.jump(have_out, &[def_ptr]);

        // have_out: strlen loop (bounded at 900 bytes to stay safely inside 1024-byte stack buffers)
        b.switch_to_block(have_out);
        let z0 = b.iconst(ptr_ty, 0);
        b.jump(len_loop, &[z0]);

        b.switch_to_block(len_loop);
        let ch_ptr = b.iadd(out_ptr_p, len_i_p);
        let ch = b.load(Type::I8, MemFlags::NOTRAP, ch_ptr, 0);
        let is_nul = b.icmp_imm(IntCC::Eq, ch, 0);
        b.brif(is_nul, len_done, &[len_i_p], len_check_cap, &[]);

        b.switch_to_block(len_check_cap);
        let next_i = b.iadd_imm(len_i_p, 1);
        let under_cap = b.icmp_imm(IntCC::Ult, next_i, 900);
        b.brif(under_cap, len_loop, &[next_i], done, &[]);

        // len_done: if len == 0 -> done; else always emit a unique file in the output directory.
        b.switch_to_block(len_done);
        let zero_len = b.icmp_imm(IntCC::Eq, out_len_p, 0);
        b.brif(zero_len, done, &[], build_dir, &[]);

        // build_dir: mkdir(out_ptr, 0755), build `<dir>/<pid>-<mod_hash>-<seq>.fprof`
        b.switch_to_block(build_dir);
        if let Some((fn_mkdir, mkdir_rets)) = &mkdir_decl {
            match target {
                PgoTarget::MachO | PgoTarget::Elf => {
                    let mode = b.iconst(Type::I32, 0o755);
                    b.call(*fn_mkdir, &[out_ptr_p, mode], mkdir_rets);
                }
                PgoTarget::Coff => {
                    b.call(*fn_mkdir, &[out_ptr_p], mkdir_rets);
                }
            }
        }
        let fp_base_d = b.stack_addr(slot_final, 0);
        let tp_base_d = b.stack_addr(slot_tmp, 0);
        b.memop(MemOpKind::Copy, fp_base_d, out_ptr_p, out_len_p);
        b.memop(MemOpKind::Copy, tp_base_d, out_ptr_p, out_len_p);
        let last_off = b.iadd_imm(out_len_p, -1);
        let last_ptr = b.iadd(out_ptr_p, last_off);
        let last_ch = b.load(Type::I8, MemFlags::NOTRAP, last_ptr, 0);
        let is_fwd = b.icmp_imm(IntCC::Eq, last_ch, i64::from(b'/'));
        let has_slash = if target == PgoTarget::Coff {
            let is_back = b.icmp_imm(IntCC::Eq, last_ch, i64::from(b'\\'));
            b.bor(is_fwd, is_back)
        } else {
            is_fwd
        };
        b.brif(has_slash, no_slash, &[], add_slash, &[]);

        b.switch_to_block(add_slash);
        let slash = b.iconst(Type::I8, i64::from(b'/'));
        let fp_sl = b.iadd(fp_base_d, out_len_p);
        let tp_sl = b.iadd(tp_base_d, out_len_p);
        b.store(MemFlags::trusted(), slash, fp_sl, 0);
        b.store(MemFlags::trusted(), slash, tp_sl, 0);
        let pos_plus1 = b.iadd_imm(out_len_p, 1);
        b.jump(dir_finish, &[pos_plus1]);

        b.switch_to_block(no_slash);
        b.jump(dir_finish, &[out_len_p]);

        b.switch_to_block(dir_finish);
        let pid_val = if let Some((fn_pid, pid_rets)) = &getpid_decl {
            let c = b.call(*fn_pid, &[], pid_rets);
            if pid_rets.is_empty() {
                b.iconst(ptr_ty, 0)
            } else {
                let raw = b.func.first_result(c);
                b.int_cast(raw, ptr_ty, false)
            }
        } else {
            b.iconst(ptr_ty, 0)
        };
        let seq_ptr = b.symbol_addr(Symbol::Data(d_seq), 0);
        let one64 = b.iconst(Type::I64, 1);
        let seq_raw = b.ins(
            InstData::AtomicRmw {
                op: AtomicRmwOp::Add,
                ty: Type::I64,
                order: AtomicOrdering::Relaxed,
                addr: seq_ptr,
                value: one64,
            },
            &[Type::I64],
        );
        let seq_val = b.int_cast(b.func.first_result(seq_raw), ptr_ty, false);

        // Format 41-byte filename `<pid8>-<mod_hash16>-<seq8>.fprof\0` into `slot_fname`.
        let fname_base = b.stack_addr(slot_fname, 0);
        let hex_ptr = b.symbol_addr(Symbol::Data(d_hex), 0);
        emit_hex8(&mut b, hex_ptr, fname_base, 0, pid_val, ptr_ty);
        let mh_ptr = b.symbol_addr(Symbol::Data(d_mod_hash), 0);
        let fname_mh = b.iadd_imm(fname_base, 8);
        let len18 = b.iconst(ptr_ty, 18);
        b.memop(MemOpKind::Copy, fname_mh, mh_ptr, len18);
        emit_hex8(&mut b, hex_ptr, fname_base, 26, seq_val, ptr_ty);
        let suf_ptr = b.symbol_addr(Symbol::Data(d_suffix), 0);
        let fname_suf = b.iadd_imm(fname_base, 34);
        let len7 = b.iconst(ptr_ty, 7);
        b.memop(MemOpKind::Copy, fname_suf, suf_ptr, len7);

        let fp_dst = b.iadd(fp_base_d, pos_p);
        let len41 = b.iconst(ptr_ty, 41);
        b.memop(MemOpKind::Copy, fp_dst, fname_base, len41);

        let tp_pref_dst = b.iadd(tp_base_d, pos_p);
        let tmpp_ptr = b.symbol_addr(Symbol::Data(d_tmp_prefix), 0);
        let len5 = b.iconst(ptr_ty, 5);
        b.memop(MemOpKind::Copy, tp_pref_dst, tmpp_ptr, len5);
        let tp_name_dst = b.iadd_imm(tp_pref_dst, 5);
        b.memop(MemOpKind::Copy, tp_name_dst, fname_base, len41);
        b.jump(write_profile, &[]);

        // write_profile: open temp file before snapshotting counters.
        b.switch_to_block(write_profile);
        let tp_open = b.stack_addr(slot_tmp, 0);
        let wb_ptr = b.symbol_addr(Symbol::Data(d_wb), 0);
        let open_call = b.call(fn_fopen, &[tp_open, wb_ptr], &fopen_rets);
        let fp = b.func.first_result(open_call);
        let fp_ok = b.icmp_imm(IntCC::Ne, fp, 0);
        b.brif(fp_ok, do_write, &[fp], done, &[]);

        // do_write: write header+metadata, then stream counters in stack-snapshotted
        // chunks so the exact bytes written to disk are the bytes folded into FNV-1a.
        b.switch_to_block(do_write);
        let meta_ptr = b.symbol_addr(Symbol::Data(meta_data), 0);
        let one_sz = b.iconst(ptr_ty, 1);
        let meta_sz = b.iconst(ptr_ty, meta_len as i64);
        let meta_call = b.call(fn_fwrite, &[meta_ptr, one_sz, meta_sz, fp_p], &fwrite_rets);
        let n_meta = b.func.first_result(meta_call);
        let ok_meta = b.icmp(IntCC::Eq, n_meta, meta_sz);
        let init_h = b.iconst(Type::I64, FNV1A_OFFSET_BASIS as i64);

        if let Some(slot_chunk) = slot_chunk {
            let chunk_loop = b.create_block();
            let off_p = b.func.append_block_param(chunk_loop, ptr_ty);
            let h_p = b.func.append_block_param(chunk_loop, Type::I64);
            let chunk_body = b.create_block();
            let snap_loop = b.create_block();
            let j_p = b.func.append_block_param(snap_loop, ptr_ty);
            let sh_p = b.func.append_block_param(snap_loop, Type::I64);
            let snap_body = b.create_block();
            let chunk_write = b.create_block();
            let chunk_h_p = b.func.append_block_param(chunk_write, Type::I64);

            let cnt_base = b.symbol_addr(Symbol::Data(counters_data), 0);
            let chunk_base = b.stack_addr(slot_chunk, 0);
            let total_c = b.iconst(ptr_ty, i64::from(total_counters));
            let chunk_cap = b.iconst(ptr_ty, i64::from(PGO_FLUSH_CHUNK_COUNTERS));
            let eight_sz = b.iconst(ptr_ty, 8);
            let three = b.iconst(ptr_ty, 3);
            let prime = b.iconst(Type::I64, FNV1A_PRIME as i64);
            let init_off = b.iconst(ptr_ty, 0);
            b.brif(ok_meta, chunk_loop, &[init_off, init_h], close_and_fail, &[]);

            b.switch_to_block(chunk_loop);
            let more_chunks = b.icmp(IntCC::Ult, off_p, total_c);
            b.brif(more_chunks, chunk_body, &[], write_trailer, &[h_p]);

            b.switch_to_block(chunk_body);
            let rem = b.isub(total_c, off_p);
            let is_full = b.icmp(IntCC::Uge, rem, chunk_cap);
            let chunk_len = b.select(is_full, chunk_cap, rem);
            let zero_j = b.iconst(ptr_ty, 0);
            b.jump(snap_loop, &[zero_j, h_p]);

            // Snapshot each live counter once into the stack chunk and fold that
            // exact value into the running FNV-1a checksum.
            b.switch_to_block(snap_loop);
            let more_j = b.icmp(IntCC::Ult, j_p, chunk_len);
            b.brif(more_j, snap_body, &[], chunk_write, &[sh_p]);

            b.switch_to_block(snap_body);
            let idx = b.iadd(off_p, j_p);
            let byte_off = b.ishl(idx, three);
            let c_ptr = b.iadd(cnt_base, byte_off);
            let c_val = b.atomic_load(Type::I64, AtomicOrdering::Relaxed, c_ptr);
            let buf_off = b.ishl(j_p, three);
            let buf_ptr = b.iadd(chunk_base, buf_off);
            b.store(MemFlags::trusted(), c_val, buf_ptr, 0);
            let xored = b.bxor(sh_p, c_val);
            let next_h = b.imul(xored, prime);
            let next_j = b.iadd_imm(j_p, 1);
            b.jump(snap_loop, &[next_j, next_h]);

            b.switch_to_block(chunk_write);
            let cnt_call = b.call(fn_fwrite, &[chunk_base, eight_sz, chunk_len, fp_p], &fwrite_rets);
            let n_cnt = b.func.first_result(cnt_call);
            let ok_cnt = b.icmp(IntCC::Eq, n_cnt, chunk_len);
            let next_off = b.iadd(off_p, chunk_len);
            b.brif(ok_cnt, chunk_loop, &[next_off, chunk_h_p], close_and_fail, &[]);
        } else {
            b.brif(ok_meta, write_trailer, &[init_h], close_and_fail, &[]);
        }

        // write_trailer: emit FNV-1a trailer + magic and close; only rename into place
        // if every fwrite succeeded AND fclose == 0.
        b.switch_to_block(write_trailer);
        let tr_base = b.stack_addr(slot_trailer, 0);
        b.store(MemFlags::trusted(), final_h_p, tr_base, 0);
        let tr_magic = b.iconst(Type::I64, FPROF_TRAILER_MAGIC as i64);
        b.store(MemFlags::trusted(), tr_magic, tr_base, 8);
        let sixteen_sz = b.iconst(ptr_ty, 16);
        let tr_call = b.call(fn_fwrite, &[tr_base, one_sz, sixteen_sz, fp_p], &fwrite_rets);
        let n_tr = b.func.first_result(tr_call);
        let ok_tr = b.icmp(IntCC::Eq, n_tr, sixteen_sz);

        let close_call = b.call(fn_fclose, &[fp_p], &fclose_rets);
        let close_res = b.func.first_result(close_call);
        let ok_close = b.icmp_imm(IntCC::Eq, close_res, 0);
        let ok_all = b.band(ok_tr, ok_close);
        b.brif(ok_all, do_rename, &[], write_fail, &[]);

        b.switch_to_block(close_and_fail);
        b.call(fn_fclose, &[fp_p], &fclose_rets);
        b.jump(write_fail, &[]);

        b.switch_to_block(do_rename);
        let tp_ren = b.stack_addr(slot_tmp, 0);
        let fp_ren = b.stack_addr(slot_final, 0);
        b.call(fn_rename, &[tp_ren, fp_ren], &rename_rets);
        b.jump(done, &[]);

        b.switch_to_block(write_fail);
        if let Some((fn_remove, remove_rets)) = &remove_decl {
            let tp_rem = b.stack_addr(slot_tmp, 0);
            b.call(*fn_remove, &[tp_rem], remove_rets);
        }
        b.jump(done, &[]);

        b.switch_to_block(done);
        b.ret(&[]);
    }
    module.define_func(flush_id, func);

    // Emit process-exit registration hook.
    match target {
        PgoTarget::MachO => {
            let Some((fn_cxa_atexit, cxa_rets)) =
                declare_libc_func(module, "__cxa_atexit", &[ptr_ty, ptr_ty, ptr_ty], Some(Type::I32))
            else {
                return;
            };
            let dso_handle = module
                .decls
                .data_by_name("__dso_handle")
                .unwrap_or_else(|| module.declare_data("__dso_handle", Linkage::Import, DataKind::ReadOnly));

            let init_name = format!("__forge_pgo_init_{tag}");
            let init_sig = Signature::new(&[], &[]);
            let init_id = module.declare_func(&init_name, init_sig.clone(), Linkage::Local);
            {
                let fd = &mut module.decls.funcs[init_id.index()];
                fd.nounwind = true;
                fd.inline = InlineHint::Never;
                fd.cold = true;
            }
            let mut init_fn = Function::new_with_ptr(init_name, init_sig, module.decls.ptr_32);
            let mut init_ssa = SsaState::default();
            {
                let mut b = FunctionBuilder::new(&mut init_fn, &mut init_ssa);
                let entry = b.create_block();
                b.switch_to_block(entry);
                let flush_addr = b.symbol_addr(Symbol::Func(flush_id), 0);
                let null_arg = b.iconst(ptr_ty, 0);
                let dso_addr = b.symbol_addr(Symbol::Data(dso_handle), 0);
                b.call(fn_cxa_atexit, &[flush_addr, null_arg, dso_addr], &cxa_rets);
                b.ret(&[]);
            }
            module.define_func(init_id, init_fn);

            let ctor_id = module.declare_data(
                &format!("__forge_pgo_ctor_{tag}"),
                Linkage::Local,
                DataKind::MachOInitFuncs,
            );
            module.decls.define_data(
                ctor_id,
                8,
                vec![0u8; 8],
                vec![DataReloc { offset: 0, target: Symbol::Func(init_id), addend: 0 }],
            );
            module.decls.datas[ctor_id.index()].used = true;
        }
        PgoTarget::Elf => {
            let dtor_id =
                module.declare_data(&format!("__forge_pgo_dtor_{tag}"), Linkage::Local, DataKind::ReadOnly);
            module.decls.define_data(
                dtor_id,
                8,
                vec![0u8; 8],
                vec![DataReloc { offset: 0, target: Symbol::Func(flush_id), addend: 0 }],
            );
            let dd = &mut module.decls.datas[dtor_id.index()];
            dd.used = true;
            dd.section = Some(".fini_array".to_string());
        }
        PgoTarget::Coff => {
            let Some((fn_atexit, atexit_rets)) =
                declare_libc_func(module, "atexit", &[ptr_ty], Some(Type::I32))
            else {
                return;
            };
            let init_name = format!("__forge_pgo_init_{tag}");
            let init_sig = Signature::new(&[], &[]);
            let init_id = module.declare_func(&init_name, init_sig.clone(), Linkage::Local);
            {
                let fd = &mut module.decls.funcs[init_id.index()];
                fd.nounwind = true;
                fd.inline = InlineHint::Never;
                fd.cold = true;
            }
            let mut init_fn = Function::new_with_ptr(init_name, init_sig, module.decls.ptr_32);
            let mut init_ssa = SsaState::default();
            {
                let mut b = FunctionBuilder::new(&mut init_fn, &mut init_ssa);
                let entry = b.create_block();
                b.switch_to_block(entry);
                let flush_addr = b.symbol_addr(Symbol::Func(flush_id), 0);
                b.call(fn_atexit, &[flush_addr], &atexit_rets);
                b.ret(&[]);
            }
            module.define_func(init_id, init_fn);

            let ctor_id =
                module.declare_data(&format!("__forge_pgo_ctor_{tag}"), Linkage::Local, DataKind::ReadOnly);
            module.decls.define_data(
                ctor_id,
                8,
                vec![0u8; 8],
                vec![DataReloc { offset: 0, target: Symbol::Func(init_id), addend: 0 }],
            );
            let dd = &mut module.decls.datas[ctor_id.index()];
            dd.used = true;
            dd.section = Some(".CRT$XCU".to_string());
        }
    }
}

/// Lightweight per-function summary retained between Pass 1 and Pass 2 of
/// [`instrument_module`] (24 bytes per function instead of a full [`CfgMst`]).
#[derive(Copy, Clone)]
struct FuncInstrumentSummary {
    func_id: FuncId,
    num_blocks: u32,
    num_counters: u32,
    cfg_hash: u64,
}

fn summarize_for_instrument(id: FuncId, f: &Function) -> Option<FuncInstrumentSummary> {
    let (num_blocks, num_counters) = CfgMst::count_blocks_and_counters(f);
    if num_counters == 0 {
        return None;
    }
    Some(FuncInstrumentSummary {
        func_id: id,
        num_blocks,
        num_counters,
        cfg_hash: cfg_hash(f),
    })
}

fn instrument_one(
    f: &mut Function,
    counters_data: DataId,
    counter_base: u32,
    expected_counters: u32,
    atomic: bool,
) {
    if f.layout.is_empty() {
        return;
    }
    let cfg = Cfg::compute(f);
    let mst = CfgMst::build_with_cfg(f, &cfg);
    let _ = expected_counters;
    debug_assert_eq!(
        mst.num_counters, expected_counters,
        "Pass 1 counter summary must match CfgMst::build"
    );
    instrument_function_with_cfg(f, &mst, &cfg, counters_data, counter_base, atomic);
}

/// Instruments every defined function in `module` with MST edge counters and
/// emits a self-contained zero-LLVM `.fprof` exit flush routine.
pub fn instrument_module(
    module: &mut Module,
    target: PgoTarget,
    output_path: &str,
    atomic: bool,
) -> PgoInstrumentStats {
    instrument_module_with_threads(module, target, output_path, atomic, forge_ir::threads::limit())
}

fn instrument_module_with_threads(
    module: &mut Module,
    target: PgoTarget,
    output_path: &str,
    atomic: bool,
    max_threads: usize,
) -> PgoInstrumentStats {
    if module.decls.ptr_32 {
        return PgoInstrumentStats::default();
    }

    // Pass 1: collect lightweight per-function summaries in parallel.
    let mut candidates: Vec<usize> = module
        .bodies
        .iter()
        .enumerate()
        .filter_map(|(i, body)| {
            let f = body.as_ref()?;
            (!f.layout.is_empty()).then_some(i)
        })
        .collect();
    if candidates.is_empty() {
        return PgoInstrumentStats::default();
    }

    let nc = candidates.len();
    let threads = max_threads.min(nc / 16 + 1);
    let summaries: Vec<FuncInstrumentSummary> = if threads <= 1 {
        candidates
            .iter()
            .filter_map(|&idx| {
                let f = module.bodies[idx].as_ref().unwrap();
                summarize_for_instrument(FuncId::new(idx), f)
            })
            .collect()
    } else {
        // Largest first for load balance; re-sort by FuncId afterwards for exact determinism.
        let bodies = &module.bodies;
        candidates.sort_by_key(|&idx| Reverse(bodies[idx].as_ref().unwrap().insts.len()));
        let next = AtomicUsize::new(0);
        let collected: Mutex<Vec<FuncInstrumentSummary>> = Mutex::new(Vec::with_capacity(nc));
        forge_ir::threads::run(threads, || {
            let mut local: Vec<FuncInstrumentSummary> = Vec::new();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= nc {
                    break;
                }
                let idx = candidates[k];
                let f = bodies[idx].as_ref().unwrap();
                if let Some(summary) = summarize_for_instrument(FuncId::new(idx), f) {
                    local.push(summary);
                }
            }
            if !local.is_empty() {
                collected.lock().unwrap().extend(local);
            }
        });
        let mut out = collected.into_inner().unwrap();
        out.sort_unstable_by_key(|s| s.func_id.0);
        out
    };
    drop(candidates);

    // Deterministic prefix sum for counter offsets and metadata records in exact FuncId order.
    let mut records: Vec<FuncMetaRecord> = Vec::with_capacity(summaries.len());
    let mut plan: Vec<(FuncId, u32, u32)> = Vec::with_capacity(summaries.len());
    let mut total_counters: u32 = 0;

    for summary in summaries {
        let Some(next_total) = total_counters.checked_add(summary.num_counters) else {
            break;
        };
        records.push(FuncMetaRecord {
            name: module.decls.func(summary.func_id).name.clone(),
            cfg_hash: summary.cfg_hash,
            num_blocks: summary.num_blocks,
            num_counters: summary.num_counters,
            counter_offset: total_counters,
        });
        plan.push((summary.func_id, total_counters, summary.num_counters));
        total_counters = next_total;
    }

    let instrumented_funcs = plan.len();
    if instrumented_funcs == 0 {
        return PgoInstrumentStats::default();
    }

    let mod_hash = compute_module_hash(&records);
    let tag = format!("{mod_hash:016x}");

    let counters_data =
        module.declare_data(&format!("__forge_pgo_counters_{tag}"), Linkage::Local, DataKind::Zeroed);
    module.decls.define_data(counters_data, 8, vec![0u8; (total_counters as usize) * 8], Vec::new());

    let meta_blob = build_meta_blob(&records, total_counters);
    drop(records);
    let meta_len = meta_blob.len();
    let meta_data = declare_local_rodata(module, &format!("__forge_pgo_meta_{tag}"), meta_blob, 8);

    // Pass 2: rebuild each function's CfgMst on the fly, instrument in place using
    // its precomputed counter_offset, and immediately drop the CfgMst.
    let mut work: Vec<(&mut Function, u32, u32)> = Vec::with_capacity(instrumented_funcs);
    {
        let mut plan_iter = plan.into_iter().peekable();
        for (i, body) in module.bodies.iter_mut().enumerate() {
            let Some(&(id, base, expected_counters)) = plan_iter.peek() else {
                break;
            };
            if id.index() == i {
                plan_iter.next();
                if let Some(f) = body.as_mut() {
                    work.push((f, base, expected_counters));
                }
            }
        }
    }

    let inst_threads = max_threads.min(work.len() / 16 + 1);
    if inst_threads <= 1 {
        for (f, base, expected_counters) in work {
            instrument_one(f, counters_data, base, expected_counters, atomic);
        }
    } else {
        // Largest first for load balance across worker threads. Each function is
        // instrumented independently using its precomputed counter_offset.
        work.sort_by_key(|(f, _, _)| Reverse(f.insts.len()));
        let queue = Mutex::new(work.into_iter());
        forge_ir::threads::run(inst_threads, || {
            let mut batch: SmallVec<[(&mut Function, u32, u32); 16]> = SmallVec::new();
            loop {
                batch.clear();
                {
                    let mut q = queue.lock().unwrap();
                    if let Some(first) = q.next() {
                        let is_large = first.0.insts.len() >= 256;
                        batch.push(first);
                        if !is_large {
                            for _ in 1..16 {
                                match q.next() {
                                    Some(item) => batch.push(item),
                                    None => break,
                                }
                            }
                        }
                    }
                }
                if batch.is_empty() {
                    break;
                }
                for (f, base, expected_counters) in batch.drain(..) {
                    instrument_one(f, counters_data, base, expected_counters, atomic);
                }
            }
        });
    }

    emit_pgo_runtime(module, target, mod_hash, output_path, meta_data, meta_len, counters_data, total_counters);

    PgoInstrumentStats {
        instrumented_funcs,
        total_counters,
        mod_hash,
    }
}

// ------------------------------------------------------------------ Profile Application

/// Matches `profile` against every defined function in `module`, reconstructing
/// and storing `pgo_entry_count` and `pgo_block_counts` on each matched `Function`.
pub fn apply_profile(module: &mut Module, profile: &PgoProfile) -> PgoApplyStats {
    let mut stats = PgoApplyStats::default();
    for (i, body) in module.bodies.iter_mut().enumerate() {
        let Some(f) = body.as_mut() else { continue };
        stats.total += 1;
        f.pgo_entry_count = None;
        f.pgo_block_counts.clear();
        if f.layout.is_empty() {
            stats.missing += 1;
            continue;
        }
        let name = &module.decls.funcs[i].name;
        let hash = cfg_hash(f);
        let Some(entry) = profile.get(name, hash) else {
            if profile.has_name(name) {
                stats.mismatched += 1;
            } else {
                stats.missing += 1;
            }
            continue;
        };
        let mst = CfgMst::build(f);
        if entry.num_counters != mst.num_counters || entry.counters.len() != mst.num_counters as usize {
            stats.mismatched += 1;
            continue;
        }
        let (entry_count, mut block_counts, _) = mst.reconstruct_counts(f.blocks.len(), &entry.counters);
        for c in &mut block_counts {
            if *c == PGO_COUNT_UNKNOWN {
                *c = PGO_COUNT_MAX;
            }
        }
        f.pgo_entry_count = Some(entry_count);
        f.pgo_block_counts = block_counts;
        stats.matched += 1;
        if entry_count > 0 {
            stats.hot += 1;
        } else {
            stats.cold += 1;
        }
    }
    stats
}

// ------------------------------------------------------------------ C³/HFSort Function Layout

/// Maximum size (in estimated bytes) of a merged C³ hot cluster (256 KB).
const MAX_CLUSTER_SIZE: u64 = 256 * 1024;
/// Maximum allowed caller-cluster density degradation factor when merging a callee cluster.
const MAX_DENSITY_DEGRADATION: u128 = 8;

/// Computes C³ (Call-Chain Clustering / Ottoni & Maher HFSort) hot function ordering
/// and hot/cold section partitioning from `pgo_entry_count` and `pgo_block_counts`.
pub fn compute_c3_layout(module: &Module) -> PgoLayout {
    let n_decls = module.decls.funcs.len();
    let mut is_cold = vec![false; n_decls];

    // Functions referenced by constructors/destructors or explicit-section data
    // stay out of the cold section.
    let mut pinned_hot = vec![false; n_decls];
    for d in &module.decls.datas {
        if d.kind.is_macho_initializer() || d.section.is_some() {
            for r in &d.relocs {
                if let Symbol::Func(fid) = r.target {
                    pinned_hot[fid.index()] = true;
                }
            }
        }
    }

    let mut any_matched = false;
    let mut defined: Vec<FuncId> = Vec::new();
    for (i, body) in module.bodies.iter().enumerate() {
        if let Some(f) = body.as_ref() {
            defined.push(FuncId::new(i));
            if f.pgo_entry_count.is_some() {
                any_matched = true;
            }
        }
    }

    if !any_matched {
        return PgoLayout { order: defined, is_cold };
    }

    // Partition defined functions into Hot vs Cold.
    // Under an active matched profile, functions with `entry_count == Some(0)`
    // (and not pinned by init/fini/explicit sections) go to the Cold text section.
    let mut hot_ids: Vec<FuncId> = Vec::new();
    let mut cold_ids: Vec<FuncId> = Vec::new();
    let mut hot_slot = vec![u32::MAX; n_decls];

    for &id in &defined {
        let f = module.bodies[id.index()].as_ref().unwrap();
        let cold_by_pgo = f.pgo_entry_count == Some(0)
            || (f.pgo_entry_count.is_none() && module.decls.func(id).cold);
        if cold_by_pgo && !pinned_hot[id.index()] {
            is_cold[id.index()] = true;
            cold_ids.push(id);
        } else {
            hot_slot[id.index()] = hot_ids.len() as u32;
            hot_ids.push(id);
        }
    }

    let nh = hot_ids.len();
    if nh <= 1 {
        let mut order = hot_ids;
        order.extend(cold_ids);
        return PgoLayout { order, is_cold };
    }

    // Build weighted directed call graph over hot functions:
    // for each direct Call/Invoke to defined hot callee `g` in block `b` of caller `f`,
    // add `block_counts[b]` to edge `(f -> g)`.
    let mut incoming: Vec<FxHashMap<usize, u64>> = vec![FxHashMap::default(); nh];
    let mut total_in: Vec<u64> = vec![0; nh];

    for (caller_hi, &caller_id) in hot_ids.iter().enumerate() {
        let f = module.bodies[caller_id.index()].as_ref().unwrap();
        let fallback = f.pgo_entry_count.unwrap_or(0);
        for &b in &f.layout {
            let w = f.pgo_block_counts.get(b.index()).copied().unwrap_or(fallback);
            if w == 0 {
                continue;
            }
            for &inst in f.block_insts(b) {
                if let InstData::Call { callee, .. } = *f.inst(inst) {
                    let callee_slot = hot_slot[callee.index()];
                    if callee_slot != u32::MAX && callee_slot as usize != caller_hi {
                        let ci = callee_slot as usize;
                        let entry = incoming[ci].entry(caller_hi).or_insert(0);
                        *entry = entry.saturating_add(w);
                        total_in[ci] = total_in[ci].saturating_add(w);
                    }
                }
            }
        }
    }

    struct Cluster {
        funcs: Vec<usize>, // indices into `hot_ids`
        size: u64,
        samples: u64,
    }

    let mut clusters: Vec<Option<Cluster>> = Vec::with_capacity(nh);
    let mut cluster_of: Vec<usize> = (0..nh).collect();
    let mut samples_of: Vec<u64> = Vec::with_capacity(nh);

    for (hi, &id) in hot_ids.iter().enumerate() {
        let f = module.bodies[id.index()].as_ref().unwrap();
        let samples = f.pgo_entry_count.unwrap_or(0);
        let est_size = ((f.num_live_insts() as u64).saturating_mul(4)).max(16);
        samples_of.push(samples);
        clusters.push(Some(Cluster { funcs: vec![hi], size: est_size, samples }));
    }

    // Process hot functions in descending `entry_count` order (deterministic tie-break).
    let mut visit_order: Vec<usize> = (0..nh).collect();
    visit_order.sort_by_key(|&hi| (Reverse(samples_of[hi]), hot_ids[hi].0));

    for hi in visit_order {
        if samples_of[hi] == 0 {
            break;
        }
        let tot = total_in[hi];
        if tot == 0 {
            continue;
        }
        // Find the heaviest incoming caller with >= 10% share of incoming call weight.
        let mut best_caller: Option<(usize, u64)> = None;
        for (&caller_hi, &w) in &incoming[hi] {
            if u128::from(w) * 10 < u128::from(tot) {
                continue;
            }
            let better = match best_caller {
                None => true,
                Some((bc, bw)) => w > bw || (w == bw && hot_ids[caller_hi].0 < hot_ids[bc].0),
            };
            if better {
                best_caller = Some((caller_hi, w));
            }
        }
        let Some((caller_hi, _)) = best_caller else { continue };
        let c_pred = cluster_of[caller_hi];
        let c_cur = cluster_of[hi];
        if c_pred == c_cur {
            continue;
        }
        let (pred_size, pred_samples) = {
            let c = clusters[c_pred].as_ref().unwrap();
            (c.size, c.samples)
        };
        let (cur_size, cur_samples) = {
            let c = clusters[c_cur].as_ref().unwrap();
            (c.size, c.samples)
        };
        let new_size = pred_size.saturating_add(cur_size);
        if new_size > MAX_CLUSTER_SIZE {
            continue;
        }
        let new_samples = pred_samples.saturating_add(cur_samples);
        // Density guard: avoid merging a huge low-sample cluster into a dense caller cluster.
        // pred_density / new_density <= MAX_DENSITY_DEGRADATION
        // <=> pred_samples * new_size <= MAX_DENSITY_DEGRADATION * new_samples * pred_size
        if pred_samples > 0
            && u128::from(pred_samples) * u128::from(new_size)
                > MAX_DENSITY_DEGRADATION * u128::from(new_samples) * u128::from(pred_size)
        {
            continue;
        }

        // Merge `c_cur` immediately after `c_pred`.
        let cur_cluster = clusters[c_cur].take().unwrap();
        let pred_cluster = clusters[c_pred].as_mut().unwrap();
        for &member in &cur_cluster.funcs {
            cluster_of[member] = c_pred;
        }
        pred_cluster.funcs.extend(cur_cluster.funcs);
        pred_cluster.size = new_size;
        pred_cluster.samples = new_samples;
    }

    // Sort final hot clusters by descending density (`samples / size`),
    // with unprofiled/zero-sample hot clusters placed last in `__text`.
    let mut live_clusters: Vec<Cluster> = clusters.into_iter().flatten().collect();
    live_clusters.sort_by(|a, b| {
        let lhs = u128::from(b.samples) * u128::from(a.size);
        let rhs = u128::from(a.samples) * u128::from(b.size);
        lhs.cmp(&rhs)
            .then_with(|| b.samples.cmp(&a.samples))
            .then_with(|| hot_ids[a.funcs[0]].0.cmp(&hot_ids[b.funcs[0]].0))
    });

    let mut order = Vec::with_capacity(defined.len());
    for c in live_clusters {
        for hi in c.funcs {
            order.push(hot_ids[hi]);
        }
    }
    order.extend(cold_ids);

    PgoLayout { order, is_cold }
}

/// Applies `profile` to `module` and computes the C³/HFSort hot/cold layout.
pub fn apply_and_order(module: &mut Module, profile: &PgoProfile) -> (PgoApplyStats, PgoLayout) {
    let stats = apply_profile(module, profile);
    let layout = compute_c3_layout(module);
    (stats, layout)
}

// ------------------------------------------------------------------ Block Count Propagation

/// Sentinel value in `Function::pgo_block_counts` for a newly synthesized block
/// whose execution count has not been interpolated from its CFG neighbors yet.
pub const PGO_COUNT_UNKNOWN: u64 = u64::MAX;
/// Maximum valid reconstructed block count (reserves [`PGO_COUNT_UNKNOWN`]).
pub const PGO_COUNT_MAX: u64 = u64::MAX - 1;

/// Returns true if `f` has valid PGO block counts for a hot (executed) function.
#[inline]
pub fn has_hot_pgo(f: &Function) -> bool {
    f.pgo_entry_count.is_some_and(|c| c > 0) && !f.pgo_block_counts.is_empty()
}

/// Interpolates counts for synthesized blocks (`>= len` or [`PGO_COUNT_UNKNOWN`]) from
/// CFG neighbors via `min(sum_preds, sum_succs)` without overwriting known counts; cold
/// unknown blocks get `0` and remaining disconnected unknowns fall back to entry count.
pub fn repair_block_counts(f: &mut Function) {
    if f.pgo_entry_count.is_none() || f.pgo_block_counts.is_empty() || f.layout.is_empty() {
        return;
    }
    let nb = f.blocks.len();
    let needs_grow = f.pgo_block_counts.len() < nb;
    let has_unknown = needs_grow || f.pgo_block_counts.contains(&PGO_COUNT_UNKNOWN);
    if !has_unknown {
        return;
    }
    if needs_grow {
        f.pgo_block_counts.resize(nb, PGO_COUNT_UNKNOWN);
    }
    let cfg = Cfg::compute(f);
    let entry = f.entry_block().unwrap();
    if f.pgo_block_counts[entry.index()] == PGO_COUNT_UNKNOWN {
        f.pgo_block_counts[entry.index()] = f.pgo_entry_count.unwrap_or(0).min(PGO_COUNT_MAX);
    }

    // Statically cold newly-created blocks get count 0 immediately.
    for &b in &f.layout {
        let bi = b.index();
        if f.pgo_block_counts[bi] == PGO_COUNT_UNKNOWN && f.blocks[bi].cold {
            f.pgo_block_counts[bi] = 0;
        }
    }

    // Propagate in RPO (with unreachable blocks appended) so chains resolve in one sweep:
    // (1) all-preds-known, (2) partial nonzero preds (hot cycles), (3) partial fallback.
    let mut order = reverse_postorder(f, &cfg);
    {
        let mut listed = vec![false; nb];
        for &b in &order {
            listed[b.index()] = true;
        }
        for &b in &f.layout {
            if !listed[b.index()] {
                listed[b.index()] = true;
                order.push(b);
            }
        }
    }
    let max_iters = f.layout.len().clamp(8, 64);
    let propagate = |f: &mut Function, allow_partial_nonzero: bool, allow_partial_any: bool| {
        for _ in 0..max_iters {
            let mut progress = false;
            let mut remaining = false;
            for &b in &order {
                let bi = b.index();
                if f.pgo_block_counts[bi] != PGO_COUNT_UNKNOWN {
                    continue;
                }
                let preds = cfg.preds(b);
                let succs = cfg.succs(b);
                let mut pred_sum = 0u64;
                let mut pred_any = false;
                let mut pred_all = !preds.is_empty();
                for &p in preds {
                    let c = f.pgo_block_counts[p.index()];
                    if c != PGO_COUNT_UNKNOWN {
                        pred_sum = pred_sum.saturating_add(c).min(PGO_COUNT_MAX);
                        pred_any = true;
                    } else {
                        pred_all = false;
                    }
                }
                let pred_bound = if pred_all
                    || (pred_any && ((allow_partial_nonzero && pred_sum > 0) || allow_partial_any))
                {
                    Some(pred_sum)
                } else {
                    None
                };
                let succ_bound = if succs.is_empty() {
                    None
                } else {
                    let mut sum = 0u64;
                    let mut all = true;
                    for &s in succs {
                        let c = f.pgo_block_counts[s.index()];
                        if c != PGO_COUNT_UNKNOWN {
                            sum = sum.saturating_add(c).min(PGO_COUNT_MAX);
                        } else {
                            all = false;
                        }
                    }
                    if all { Some(sum) } else { None }
                };
                let est = match (pred_bound, succ_bound) {
                    (Some(p), Some(s)) => Some(p.min(s)),
                    (Some(p), None) => Some(p),
                    (None, Some(s)) if allow_partial_any => Some(s),
                    _ => None,
                };
                if let Some(v) = est {
                    f.pgo_block_counts[bi] = v.min(PGO_COUNT_MAX);
                    progress = true;
                } else {
                    remaining = true;
                }
            }
            if !remaining || !progress {
                break;
            }
        }
    };
    propagate(f, false, false);
    propagate(f, true, false);
    propagate(f, true, true);
    // Any still-unknown block (e.g., unreachable or disconnected newly-created loop) falls back cleanly.
    let fallback = f.pgo_entry_count.unwrap_or(0).min(PGO_COUNT_MAX);
    for c in &mut f.pgo_block_counts {
        if *c == PGO_COUNT_UNKNOWN {
            *c = fallback;
        }
    }
}

// ------------------------------------------------------------------ B3.3: PGO Hot-Case Switch Peeling

/// Minimum switch executions required before peeling dominant cases.
const MIN_SWITCH_PEEL_COUNT: u64 = 64;

/// Peels 1-2 dominant contiguous case ranges of a hot multi-way `Switch` into direct
/// `Brif` checks ahead of the switch (skipped under `OptSize::Size` / `MinSize`).
pub fn peel_hot_switches(f: &mut Function, _cx: &crate::PassCtx) -> bool {
    peel_hot_switches_func(f)
}

pub fn peel_hot_switches_func(f: &mut Function) -> bool {
    if !has_hot_pgo(f) || f.opt_size != OptSize::None || f.layout.len() < 2 {
        return false;
    }
    repair_block_counts(f);
    let cfg = Cfg::compute(f);
    let mut changed = false;

    for b in f.layout.clone() {
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Switch { arg, table } = *f.inst(t) else { continue };
        let sw_count = f.pgo_block_counts.get(b.index()).copied().unwrap_or(0);
        if sw_count < MIN_SWITCH_PEEL_COUNT {
            continue;
        }
        let arg = f.resolve(arg);
        let ty = f.value_type(arg);
        if !ty.is_int() || ty.bits() > 64 {
            continue;
        }
        let ty_mask = ty.mask();
        let sw = f.switches[table.index()].clone();
        // Small switches (< 4 cases) already lower to direct compare chains.
        if sw.cases.len() < 4 {
            continue;
        }

        // Deduplicate keys preserving Forge IR semantics (first key wins), and
        // skip keys outside `ty`'s bit-width or redirecting to `default`.
        let same_call = |f: &Function, a: &BlockCall, c: &BlockCall| {
            a.block == c.block && f.list(a.args) == f.list(c.args)
        };
        let mut seen_keys: rustc_hash::FxHashSet<u64> = rustc_hash::FxHashSet::default();
        let mut unique_cases: SmallVec<[(u64, BlockCall); 16]> = SmallVec::new();
        for &(k, bc) in &sw.cases {
            if k > ty_mask {
                continue;
            }
            if seen_keys.insert(k) {
                unique_cases.push((k, bc));
            }
        }
        if unique_cases.len() < 4 {
            continue;
        }

        // Group non-default keys by destination block.
        let mut by_block: FxHashMap<Block, (SmallVec<[u64; 4]>, BlockCall, bool)> = FxHashMap::default();
        for &(k, bc) in &unique_cases {
            if bc.block == sw.default.block {
                continue;
            }
            let entry = by_block.entry(bc.block).or_insert_with(|| (SmallVec::new(), bc, true));
            if !same_call(f, &entry.1, &bc) {
                entry.2 = false;
            }
            entry.0.push(k);
        }

        #[derive(Clone)]
        struct PeelCand {
            lo: u64,
            hi: u64,
            dest: BlockCall,
            count: u64,
        }

        let mut cands: SmallVec<[PeelCand; 8]> = SmallVec::new();
        for (target_blk, (mut keys, dest, uniform_args)) in by_block {
            if !uniform_args || keys.is_empty() {
                continue;
            }
            keys.sort_unstable();
            let lo = keys[0];
            let hi = *keys.last().unwrap();
            // Only peel a single key or a contiguous key range `[lo..=hi]`.
            // Use `hi - lo != keys.len() - 1` to avoid `u64` overflow when `lo == 0 && hi == u64::MAX`.
            if hi - lo != (keys.len() as u64) - 1 {
                continue;
            }
            let target_cnt = f.pgo_block_counts.get(target_blk.index()).copied().unwrap_or(0);
            if target_cnt == 0 {
                continue;
            }
            // Compute a sound lower bound on flow from `b -> target_blk` by
            // subtracting execution counts of all other predecessors of `target_blk`.
            let mut other_pred_flow = 0u64;
            for &p in cfg.preds(target_blk) {
                if p != b {
                    let pc = f.pgo_block_counts.get(p.index()).copied().unwrap_or(0);
                    other_pred_flow = other_pred_flow.saturating_add(pc);
                }
            }
            let edge_lb = target_cnt.saturating_sub(other_pred_flow).min(sw_count);
            if edge_lb > 0 {
                cands.push(PeelCand { lo, hi, dest, count: edge_lb });
            }
        }
        if cands.is_empty() {
            continue;
        }
        cands.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.lo.cmp(&b.lo)));

        // Decide whether to peel top 1 or top 2 cases:
        // - Top 1 alone >= 60% of executions: peel top 1, plus top 2 if top 2 >= 50% of remainder & >= 32.
        // - Otherwise, top 1 + top 2 >= 60% with top 1 >= 25% and top 2 >= 20%: peel both.
        let mut to_peel: SmallVec<[PeelCand; 2]> = SmallVec::new();
        let c1 = cands[0].count;
        if u128::from(c1) * 100 >= u128::from(sw_count) * 60 {
            to_peel.push(cands[0].clone());
            if cands.len() >= 2 {
                let rem = sw_count.saturating_sub(c1);
                let c2 = cands[1].count;
                if rem > 0 && c2 >= 32 && u128::from(c2) * 100 >= u128::from(rem) * 50 {
                    to_peel.push(cands[1].clone());
                }
            }
        } else if cands.len() >= 2 {
            let c2 = cands[1].count;
            let sum = c1.saturating_add(c2);
            if u128::from(sum) * 100 >= u128::from(sw_count) * 60
                && u128::from(c1) * 100 >= u128::from(sw_count) * 25
                && u128::from(c2) * 100 >= u128::from(sw_count) * 20
            {
                to_peel.push(cands[0].clone());
                to_peel.push(cands[1].clone());
            }
        }
        if to_peel.is_empty() {
            continue;
        }

        // Build remaining switch cases after removing peeled keys.
        let mut rem_cases: Vec<(u64, BlockCall)> = unique_cases
            .into_iter()
            .filter(|&(k, _)| !to_peel.iter().any(|p| k >= p.lo && k <= p.hi))
            .collect();
        // Ensure we don't leave a trivial duplicate of peeled work if all cases were peeled.
        rem_cases.retain(|&(_, bc)| !same_call(f, &bc, &sw.default));

        // Emit direct compare-and-branch checks in `b` (and a second check block if peeling 2 cases),
        // falling through to `rem_blk` containing the remaining `Switch` (or `Jump` to default).
        let mut cur_blk = b;
        let mut cur_count = sw_count;
        let mut rem_blk = b;
        for (idx, cand) in to_peel.iter().enumerate() {
            let next_blk = f.create_block();
            f.blocks[next_blk.index()].cold = f.blocks[b.index()].cold;
            let next_count = cur_count.saturating_sub(cand.count);
            if f.pgo_block_counts.len() <= next_blk.index() {
                f.pgo_block_counts.resize(next_blk.index() + 1, 0);
            }
            f.pgo_block_counts[next_blk.index()] = next_count;
            let insert_at = f.layout.iter().position(|&x| x == cur_blk).unwrap() + 1;
            f.layout.insert(insert_at, next_blk);

            let mut seq: SmallVec<[Inst; 5]> = SmallVec::new();
            let cond = if cand.lo == cand.hi {
                let (k_inst, k_val) = crate::util::make_const(f, ty, cand.lo as u128).unwrap();
                let cmp_inst = f.make_inst(InstData::Icmp { cc: IntCC::Eq, args: [arg, k_val] }, &[Type::I8]);
                seq.push(k_inst);
                seq.push(cmp_inst);
                f.first_result(cmp_inst)
            } else {
                let shifted = if cand.lo == 0 {
                    arg
                } else {
                    let (lo_inst, lo_val) = crate::util::make_const(f, ty, cand.lo as u128).unwrap();
                    let sub_inst = f.make_inst(InstData::Binary { op: BinaryOp::Isub, args: [arg, lo_val] }, &[ty]);
                    seq.push(lo_inst);
                    seq.push(sub_inst);
                    f.first_result(sub_inst)
                };
                let (span_inst, span_val) = crate::util::make_const(f, ty, (cand.hi - cand.lo) as u128).unwrap();
                let cmp_inst = f.make_inst(InstData::Icmp { cc: IntCC::Ule, args: [shifted, span_val] }, &[Type::I8]);
                seq.push(span_inst);
                seq.push(cmp_inst);
                f.first_result(cmp_inst)
            };

            let hit_args: SmallVec<[Value; 4]> = f.list(cand.dest.args).iter().copied().collect();
            let hit = f.block_call(cand.dest.block, &hit_args);
            let miss = f.block_call(next_blk, &[]);
            let br = f.make_inst(InstData::Brif { cond, then_dest: hit, else_dest: miss }, &[]);
            seq.push(br);

            if idx == 0 {
                let pos = f.blocks[cur_blk.index()].insts.len() - 1;
                f.blocks[cur_blk.index()].insts.splice(pos..pos + 1, seq);
            } else {
                for inst in seq {
                    f.append_inst(cur_blk, inst);
                }
            }
            cur_blk = next_blk;
            cur_count = next_count;
            rem_blk = next_blk;
        }

        // Populate `rem_blk` with the remaining switch (or jump to default if empty).
        let rem_term = if rem_cases.is_empty() {
            let dargs: SmallVec<[Value; 4]> = f.list(sw.default.args).iter().copied().collect();
            let dest = f.block_call(sw.default.block, &dargs);
            f.make_inst(InstData::Jump { dest }, &[])
        } else {
            let new_table = f.create_switch(SwitchData { cases: rem_cases, default: sw.default });
            f.make_inst(InstData::Switch { arg, table: new_table }, &[])
        };
        f.append_inst(rem_blk, rem_term);
        changed = true;
    }

    changed
}

// ------------------------------------------------------------------ Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{interp_check, parse};
    use crate::{InlinePolicy, OptLevel};
    use forge_interp::{Val, run_outcome};
    use forge_ir::verify::verify_module;
    use std::fmt::Write;

    fn verify_kirchhoff(ir: &str, traces: &[&[usize]]) -> CfgMst {
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mst = CfgMst::build(f);
        let mut exp_b = vec![0u64; f.blocks.len()];
        let mut exp_e = vec![0u64; mst.edges.len()];
        let mut cnts = vec![0u64; mst.num_counters as usize];
        let find = |s: usize, d: usize| mst.edges.iter().position(|e| e.src == s && e.dst == d).unwrap();
        for tr in traces {
            let e0 = find(mst.v_root, 0);
            exp_e[e0] += 1;
            if let Some(ci) = mst.edges[e0].counter_idx { cnts[ci as usize] += 1; }
            for (k, &li) in tr.iter().enumerate() {
                let b = f.layout[li];
                exp_b[b.index()] += 1;
                let u = mst.rpo_idx[b.index()] as usize;
                let v = if k + 1 < tr.len() { mst.rpo_idx[f.layout[tr[k + 1]].index()] as usize } else { mst.v_root };
                let ei = find(u, v);
                exp_e[ei] += 1;
                if let Some(ci) = mst.edges[ei].counter_idx { cnts[ci as usize] += 1; }
            }
        }
        let (ec, bc, edc) = mst.reconstruct_counts(f.blocks.len(), &cnts);
        assert_eq!((ec, bc, edc), (traces.len() as u64, exp_b, exp_e));
        mst
    }

    #[test]
    fn kirchhoff_exact_reconstruction_across_cfg_shapes() {
        assert_eq!(verify_kirchhoff("func @single(i32) -> i32 export {\nblock0(v0: i32): return v0\n}\n", &[&[0], &[0], &[0]]).num_counters, 1);
        assert_eq!(
            verify_kirchhoff(
                "func @diamond(i32) -> i32 export {\nblock0(v0: i32): brif v0, block1, block2\nblock1:\n  v1 = iconst.i32 10\n  jump block3(v1)\nblock2:\n  v2 = iconst.i32 20\n  jump block3(v2)\nblock3(v3: i32): return v3\n}\n",
                &[&[0, 1, 3], &[0, 1, 3], &[0, 2, 3]],
            ).num_counters,
            2,
        );
        verify_kirchhoff(
            "func @nested(i32, i32) -> i32 export {\n\
             block0(v0: i32, v1: i32): jump block1(v0)\n\
             block1(i: i32):\n  c1 = icmp sgt i, v1\n  brif c1, block2, block5\n\
             block2: jump block3(v1)\n\
             block3(j: i32):\n  c2 = icmp sgt j, v0\n  brif c2, block4, block6\n\
             block4:\n  j1 = iadd j, v1\n  jump block3(j1)\n\
             block5: return v0\n\
             block6:\n  i1 = iadd i, v0\n  jump block1(i1)\n}\n",
            &[&[0, 1, 2, 3, 4, 3, 4, 3, 6, 1, 2, 3, 6, 1, 5], &[0, 1, 5]],
        );
        verify_kirchhoff(
            "func @sw(i32) -> i32 export {\n\
             block0(v0: i32): switch v0, block4 [0: block1, 1: block2, 2: block3]\n\
             block1:\n  v1 = iconst.i32 1\n  return v1\n\
             block2:\n  v2 = iconst.i32 2\n  jump block4\n\
             block3: trap 0\n\
             block4:\n  v4 = iconst.i32 4\n  return v4\n}\n",
            &[&[0, 1], &[0, 2, 4], &[0, 2, 4], &[0, 4], &[0, 3]],
        );
        verify_kirchhoff(
            "unwind\ndecl @may_throw() import\nfunc @inv() -> i32 export {\n\
             block0:\n  call @may_throw()\n  invoke block1, unwind block2\n\
             block1:\n  v1 = iconst.i32 1\n  return v1\n\
             block2:\n  lp = landingpad\n  v2 = iconst.i32 2\n  return v2\n}\n",
            &[&[0, 1], &[0, 1], &[0, 1], &[0, 2]],
        );
        verify_kirchhoff(
            "func @entry_loop(i32) -> i32 export {\nblock0(v0: i32): brif v0, block0(v0), block1\nblock1: return v0\n}\n",
            &[&[0, 0, 0, 1], &[0, 1]],
        );
    }

    #[test]
    fn instrument_critical_edges_invoke_and_chunked_runtime() {
        let ir = "\
unwind\ndecl @may_throw() import\n\
func @critical(i32, i32) -> i32 export {\n\
block0(v0: i32, v1: i32): brif v0, block1(v0), block2(v1)\n\
block1(x: i32): brif v1, block2(x), block3(x)\n\
block2(y: i32):\n  call @may_throw()\n  invoke block3(y), unwind block4\n\
block3(z: i32): return z\n\
block4:\n  lp = landingpad\n  z0 = iconst.i32 0\n  return z0\n}\n";
        for target in [PgoTarget::MachO, PgoTarget::Elf, PgoTarget::Coff] {
            for atomic in [false, true] {
                let mut m = parse(ir);
                for b in m.bodies.iter_mut().flatten() { forge_ir::unwind::split_unwind_edges(b); }
                let stats = instrument_module(&mut m, target, "/tmp/pgo-test", atomic);
                assert!(stats.instrumented_funcs == 1 && stats.total_counters >= 2);
                verify_module(&m).unwrap();
            }
        }

        // Chunked snapshot flush verifies pre-opt and post-O3 across all boundary counts and never passes live counters to fwrite.
        let counts = [0, 1, PGO_FLUSH_CHUNK_COUNTERS - 1, PGO_FLUSH_CHUNK_COUNTERS, PGO_FLUSH_CHUNK_COUNTERS + 1, PGO_FLUSH_CHUNK_COUNTERS * 2, PGO_FLUSH_CHUNK_COUNTERS * 2 + 17];
        for (target, triple) in [(PgoTarget::MachO, "aarch64-apple-darwin"), (PgoTarget::Elf, "x86_64-unknown-linux-gnu"), (PgoTarget::Coff, "x86_64-pc-windows-msvc")] {
            for &tc in &counts {
                let mut m = Module::new();
                let mh = 0x1234_5678_9abc_def0 ^ u64::from(tc);
                let tag = format!("{mh:016x}");
                let cdata = m.declare_data(&format!("__forge_pgo_counters_{tag}"), Linkage::Local, DataKind::Zeroed);
                m.decls.define_data(cdata, 8, vec![0u8; (tc as usize) * 8], Vec::new());
                let mb = build_meta_blob(&[], tc);
                let mlen = mb.len();
                let mdata = declare_local_rodata(&mut m, &format!("__forge_pgo_meta_{tag}"), mb, 8);
                emit_pgo_runtime(&mut m, target, mh, "/tmp/pgo-chunk", mdata, mlen, cdata, tc);
                verify_module(&m).unwrap();
                let f = m.body(m.decls.func_by_name(&format!("__forge_pgo_flush_{tag}")).unwrap()).unwrap();
                assert_eq!(f.insts.iter().any(|i| matches!(i, InstData::AtomicLoad { order: AtomicOrdering::Relaxed, .. })), tc > 0);
                let live_vals: Vec<Value> = f.insts.iter().enumerate().filter_map(|(idx, i)| match i {
                    InstData::SymbolAddr { sym: Symbol::Data(d), .. } if *d == cdata => Some(f.first_result(Inst::new(idx))),
                    _ => None,
                }).collect();
                let fwrite = m.decls.func_by_name("fwrite").unwrap();
                for i in &f.insts {
                    if let InstData::Call { callee, args } = i && *callee == fwrite {
                        assert!(!live_vals.contains(&f.list(*args)[0]));
                    }
                }
                crate::optimize_module_hooked_for_target(&mut m, OptLevel::O3, None, triple, InlinePolicy::Default);
                verify_module(&m).unwrap();
            }
        }
    }

    #[test]
    fn streamed_instrument_apply_profile_and_hash_mismatch() {
        // Empty & import-only modules emit nothing.
        let mut empty = Module::new();
        assert_eq!(instrument_module(&mut empty, PgoTarget::Elf, "/tmp/pgo-e", false), PgoInstrumentStats::default());
        assert!(empty.decls.datas.is_empty() && empty.decls.funcs.is_empty());
        let mut imp = parse("decl @ext_only(i64) -> i64 import\n");
        assert_eq!(instrument_module(&mut imp, PgoTarget::Elf, "/tmp/pgo-i", false), PgoInstrumentStats::default());
        assert!(imp.decls.datas.is_empty());

        // CFG hash mismatch skips profile application cleanly.
        let mut mm = parse("func @f(i32) -> i32 export {\nblock0(v0: i32): return v0\n}\n");
        let wrong = PgoProfile::from_entries(vec![forge_ir::pgo::FuncProfile {
            name: "f".into(), cfg_hash: 0x1234_5678, num_blocks: 1, num_counters: 1, counters: vec![99],
        }]);
        let st = apply_profile(&mut mm, &wrong);
        assert_eq!((st.total, st.matched, st.mismatched), (1, 0, 1));
        assert_eq!(mm.defined_funcs().next().unwrap().1.pgo_entry_count, None);

        // Full .fprof round-trip across diamond, loop, unreachable block, infinite loop, and switch-trap.
        let orig = parse(
            "decl @unused_ext(i32) import\n\
             func @diamond(i32) -> i32 export {\nblock0(c: i32): brif c, block1, block2\nblock1:\n  v1 = iconst.i32 10\n  jump block3(v1)\nblock2:\n  v2 = iconst.i32 20\n  jump block3(v2)\nblock3(r: i32): return r\n}\n\
             func @loop_sum(i32) -> i32 export {\nblock0(n: i32):\n  z = iconst.i32 0\n  jump block1(z, z)\nblock1(i: i32, acc: i32):\n  cond = icmp slt i, n\n  brif cond, block2, block3\nblock2:\n  one = iconst.i32 1\n  i1 = iadd i, one\n  acc1 = iadd acc, i\n  jump block1(i1, acc1)\nblock3: return acc\n}\n\
             func @with_unreach(i32) -> i32 export {\nblock0(c: i32): brif c, block1, block2\nblock1:\n  v1 = iconst.i32 1\n  return v1\nblock2:\n  v2 = iconst.i32 2\n  return v2\nblock3:\n  dead = iconst.i32 99\n  return dead\n}\n\
             func @inf_loop(i32) -> i32 export {\nblock0(x: i32): jump block1(x)\nblock1(y: i32):\n  one = iconst.i32 1\n  y1 = iadd y, one\n  jump block1(y1)\n}\n\
             func @sw_trap(i32) -> i32 export {\nblock0(t: i32): switch t, block3 [0: block1, 1: block2]\nblock1:\n  v1 = iconst.i32 7\n  return v1\nblock2: trap 0\nblock3:\n  v3 = iconst.i32 9\n  return v3\n}\n",
        );
        for (_, f) in orig.defined_funcs() {
            let mst = CfgMst::build(f);
            assert_eq!(CfgMst::count_blocks_and_counters(f), (mst.rpo.len() as u32, mst.num_counters));
        }
        let mut inst = orig.clone();
        let stats = instrument_module(&mut inst, PgoTarget::Elf, "/tmp/pgo-rt", false);
        verify_module(&inst).unwrap();
        assert_eq!(stats.instrumented_funcs, 5);
        let eval = |m: &Module, name: &str, v: i32| run_outcome(m, m.decls.func_by_name(name).unwrap(), &[Val::i32(v)], 10_000).result;
        for name in ["diamond", "loop_sum", "with_unreach"] {
            for v in [0, 1, 5] {
                assert_eq!(eval(&orig, name, v), eval(&inst, name, v));
            }
        }
        for v in [0, 2, 99] {
            assert_eq!(eval(&orig, "sw_trap", v), eval(&inst, "sw_trap", v));
        }

        let tag = format!("{:016x}", stats.mod_hash);
        let meta_blob = &inst.decls.datas[inst.decls.data_by_name(&format!("__forge_pgo_meta_{tag}")).unwrap().index()].bytes;
        assert_eq!(inst.decls.datas[inst.decls.data_by_name(&format!("__forge_pgo_counters_{tag}")).unwrap().index()].bytes.len(), (stats.total_counters as usize) * 8);

        let trace = |name: &str, traces: &[&[usize]]| -> Vec<u64> {
            let f = orig.body(orig.decls.func_by_name(name).unwrap()).unwrap();
            let mst = CfgMst::build(f);
            let mut c = vec![0u64; mst.num_counters as usize];
            let mut inc = |s: usize, d: usize| {
                let ei = mst.edges.iter().position(|e| e.src == s && e.dst == d).unwrap();
                if let Some(ci) = mst.edges[ei].counter_idx { c[ci as usize] += 1; }
            };
            for tr in traces {
                inc(mst.v_root, mst.rpo_idx[tr[0]] as usize);
                for w in tr.windows(2) { inc(mst.rpo_idx[w[0]] as usize, mst.rpo_idx[w[1]] as usize); }
                inc(mst.rpo_idx[*tr.last().unwrap()] as usize, mst.v_root);
            }
            c
        };
        let mut all = Vec::new();
        all.extend(trace("diamond", &[&[0, 1, 3], &[0, 1, 3], &[0, 1, 3], &[0, 2, 3]]));
        all.extend(trace("loop_sum", &[&[0, 1, 2, 1, 2, 1, 2, 1, 3], &[0, 1, 3]]));
        all.extend(trace("with_unreach", &[&[0, 1], &[0, 1], &[0, 2]]));
        let inf_mst = CfgMst::build(orig.body(orig.decls.func_by_name("inf_loop").unwrap()).unwrap());
        assert!(inf_mst.edges.iter().any(|e| e.is_synthetic_infinite_exit));
        let mut inf_c = vec![0u64; inf_mst.num_counters as usize];
        for e in &inf_mst.edges {
            if let Some(ci) = e.counter_idx { inf_c[ci as usize] = if e.src == inf_mst.v_root && e.dst == 0 { 2 } else { 50 }; }
        }
        all.extend(inf_c);
        all.extend(trace("sw_trap", &[&[0, 1], &[0, 1], &[0, 2], &[0, 3], &[0, 3], &[0, 3]]));
        assert_eq!(all.len(), stats.total_counters as usize);

        let mut fprof = meta_blob.clone();
        for &c in &all { fprof.extend_from_slice(&c.to_le_bytes()); }
        fprof.extend_from_slice(&forge_ir::pgo::fnv1a_u64_slice(&all).to_le_bytes());
        fprof.extend_from_slice(&FPROF_TRAILER_MAGIC.to_le_bytes());
        let profile = PgoProfile::read_bytes(&fprof).unwrap();
        let mut applied = orig.clone();
        let ast = apply_profile(&mut applied, &profile);
        assert_eq!((ast.total, ast.matched, ast.mismatched, ast.missing, ast.hot, ast.cold), (5, 5, 0, 0, 5, 0));
        for (name, e, bs) in [
            ("diamond", 4, &[4, 3, 1, 4][..]), ("loop_sum", 2, &[2, 5, 3, 2]),
            ("with_unreach", 3, &[3, 2, 1, 0]), ("inf_loop", 2, &[2, 50]), ("sw_trap", 6, &[6, 2, 1, 3]),
        ] {
            let f = applied.body(applied.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!((f.pgo_entry_count, f.pgo_block_counts.as_slice()), (Some(e), bs), "{name}");
        }
    }

    #[test]
    fn c3_layout_and_pgo_xcrate_inlining() {
        let mut m = parse(
            "func @cold_a() -> i32 export {\nblock0:\n  v0 = iconst.i32 0\n  return v0\n}\n\
             func @hot_callee() -> i32 local {\nblock0:\n  v0 = iconst.i32 1\n  return v0\n}\n\
             func @warm() -> i32 export {\nblock0:\n  v0 = iconst.i32 2\n  return v0\n}\n\
             func @hot_caller() -> i32 export {\nblock0:\n  v0 = call @hot_callee()\n  return v0\n}\n\
             func @cold_b() -> i32 export {\nblock0:\n  v0 = iconst.i32 3\n  return v0\n}\n",
        );
        let id = |n: &str| m.decls.func_by_name(n).unwrap();
        let (ca, hc, w, hca, cb) = (id("cold_a"), id("hot_callee"), id("warm"), id("hot_caller"), id("cold_b"));
        for (fid, c) in [(ca, 0), (hc, 10_000), (w, 50), (hca, 10_000), (cb, 0)] {
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(c);
            f.pgo_block_counts = vec![c; f.blocks.len()];
        }
        let layout = compute_c3_layout(&m);
        assert!(layout.is_cold[ca.index()] && layout.is_cold[cb.index()] && !layout.is_cold[hca.index()] && !layout.is_cold[hc.index()] && !layout.is_cold[w.index()]);
        let pos = |fid: FuncId| layout.order.iter().position(|&x| x == fid).unwrap();
        assert_eq!((pos(hca), pos(hc), pos(w)), (0, 1, 2));
        assert!(pos(ca) >= 3 && pos(cb) >= 3);

        // Cross-crate PGO inlining boosts hot call site and leaves cold call site out-of-line.
        let mut mi = parse(
            "func @helper(i64) -> i64 local {\n\
             block0(x: i64):\n  k1 = iconst.i64 3\n  a = imul x, k1\n  b = iadd a, k1\n  c = bxor b, x\n  d = imul c, k1\n  e = iadd d, b\n  f = bxor e, a\n  g = imul f, k1\n  h = iadd g, e\n  i = bxor h, d\n  j = imul i, k1\n  k = iadd j, h\n  brif k, block1, block2\n\
             block1:\n  r1 = iadd k, x\n  return r1\n\
             block2:\n  r2 = isub k, x\n  return r2\n}\n\
             func @caller(i64, i8) -> i64 export {\nblock0(x: i64, hot: i8): brif hot, block1, block2\n\
             block1:\n  v1 = call @helper(x)\n  return v1\n\
             block2:\n  v2 = call @helper(x)\n  return v2\n}\n",
        );
        let (hid, cid) = (mi.decls.func_by_name("helper").unwrap(), mi.decls.func_by_name("caller").unwrap());
        mi.decls.home = vec![0; mi.decls.funcs.len()];
        (mi.decls.home[hid.index()], mi.decls.home[cid.index()]) = (1, 2);
        for fid in [hid, cid] {
            let f = mi.bodies[fid.index()].as_mut().unwrap();
            f.pre_opt = true;
            f.pgo_entry_count = Some(10_000);
            f.pgo_block_counts = vec![10_000, 10_000, 0];
        }
        let orig_i = mi.clone();
        crate::inline::optimize_module_with_inlining(&mut mi, OptLevel::O3);
        verify_module(&mi).unwrap();
        let cf = mi.body(cid).unwrap();
        let rem_calls: Vec<Block> = cf.layout.iter().copied().filter(|&b| cf.block_insts(b).iter().any(|&i| matches!(*cf.inst(i), InstData::Call { callee, .. } if callee == hid))).collect();
        assert_eq!(rem_calls.len(), 1);
        assert_eq!(cf.pgo_block_counts.get(rem_calls[0].index()).copied(), Some(0));
        assert_eq!((cf.pgo_entry_count, cf.pgo_block_counts.len()), (Some(10_000), cf.blocks.len()));
        assert!(cf.pgo_block_counts.contains(&10_000));
        interp_check(&orig_i, &mi, "caller", &[vec![Val::i64(7), Val::i8(1)], vec![Val::i64(7), Val::i8(0)], vec![Val::i64(0), Val::i8(1)], vec![Val::i64(42), Val::i8(0)]]);
    }

    #[test]
    fn repair_block_counts_pred_order_and_reversed_chain() {
        // Merge block before hot synth pred waits for all preds rather than poisoning with 0.
        let mut m = parse(
            "func @order(i8) -> i64 export {\nblock0(c: i8): brif c, block3, block1\n\
             block1:\n  v1 = iconst.i64 1\n  jump block2(v1)\n\
             block2(r: i64): return r\n\
             block3:\n  v3 = iconst.i64 3\n  jump block2(v3)\n}\n",
        );
        let f = m.bodies[0].as_mut().unwrap();
        let (b0, b1, b2, b3) = (f.layout[0], f.layout[1], f.layout[2], f.layout[3]);
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![PGO_COUNT_UNKNOWN; f.blocks.len()];
        (f.pgo_block_counts[b0.index()], f.pgo_block_counts[b1.index()]) = (1000, 0);
        repair_block_counts(f);
        assert_eq!((f.pgo_block_counts[b3.index()], f.pgo_block_counts[b2.index()]), (1000, 1000));

        // 250-block reversed chain resolves in RPO to full Kirchhoff sum 1500 and refines under O2.
        let n = 250usize;
        let mut ir = String::from("func @chain(i8) -> i64 export {\nblock0(c: i8): brif c, block1, blockC\nblockM(r: i64): return r\n");
        for k in (1..=n).rev() {
            if k == n { writeln!(ir, "block{k}:\n  v{k} = iconst.i64 {k}\n  jump blockM(v{k})").unwrap(); }
            else { writeln!(ir, "block{k}:\n  v{k} = iconst.i64 {k}\n  jump block{}", k + 1).unwrap(); }
        }
        ir += "blockC:\n  vc = iconst.i64 7\n  jump blockM(vc)\n}\n";
        let orig = parse(&ir);
        let mut mc = orig.clone();
        let fc = mc.bodies[0].as_mut().unwrap();
        let (c0, cm, cc) = (fc.layout[0], fc.layout[1], *fc.layout.last().unwrap());
        fc.pgo_entry_count = Some(1000);
        fc.pgo_block_counts = vec![PGO_COUNT_UNKNOWN; fc.blocks.len()];
        (fc.pgo_block_counts[c0.index()], fc.pgo_block_counts[cc.index()]) = (1000, 500);
        repair_block_counts(fc);
        assert_eq!(fc.pgo_block_counts[cm.index()], 1500);
        crate::optimize_module(&mut mc, OptLevel::O2);
        interp_check(&orig, &mc, "chain", &[vec![Val::i8(0)], vec![Val::i8(1)]]);
    }

    #[test]
    fn pgo_switch_peel_dominant_edge_cases_and_opt_size() {
        let set_counts = |f: &mut Function, entry: u64, pairs: &[(usize, u64)]| {
            let blks = f.layout.clone();
            f.pgo_entry_count = Some(entry);
            let mut c = vec![0u64; f.blocks.len()];
            for &(li, cnt) in pairs { c[blks[li].index()] = cnt; }
            f.pgo_block_counts = c;
        };
        let entry_is_brif = |f: &Function| matches!(f.inst(f.terminator(f.entry_block().unwrap()).unwrap()), InstData::Brif { .. });

        // 1. Dominant top-2 peeling updates counts (300, 100) and shrinks remaining switch to 3 cases.
        let orig = parse(
            "func @dispatch(i32) -> i32 export {\n\
             block0(t: i32): switch t, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]\n\
             block1:\n  v1 = iconst.i32 10\n  return v1\nblock2:\n  v2 = iconst.i32 20\n  return v2\n\
             block3:\n  v3 = iconst.i32 30\n  return v3\nblock4:\n  v4 = iconst.i32 40\n  return v4\n\
             block5:\n  v5 = iconst.i32 50\n  return v5\nblock6:\n  v6 = iconst.i32 99\n  return v6\n}\n",
        );
        let mut m = orig.clone();
        let f = m.bodies[0].as_mut().unwrap();
        set_counts(f, 1000, &[(0, 1000), (1, 20), (2, 200), (3, 30), (4, 700), (5, 25), (6, 25)]);
        assert!(peel_hot_switches_func(f) && entry_is_brif(f));
        let sw = f.layout.iter().filter_map(|&b| match *f.inst(f.terminator(b)?) { InstData::Switch { table, .. } => Some(&f.switches[table.index()]), _ => None }).next().unwrap();
        assert!(sw.cases.len() == 3 && sw.cases.iter().all(|&(k, _)| k != 3 && k != 1));
        assert!(f.pgo_block_counts.contains(&300) && f.pgo_block_counts.contains(&100));
        verify_module(&m).unwrap();
        let cases: Vec<Vec<Val>> = (-1..=6i32).map(|k| vec![Val::i32(k)]).collect();
        interp_check(&orig, &m, "dispatch", &cases);

        // 2. Duplicate key (first wins) + high-bit i8 key (200) + shared default; and i64 {0, -1} non-overflow.
        let orig_e = parse(
            "func @edge_sw(i8) -> i32 export {\n\
             block0(t: i8): switch t, block5 [200: block1, 200: block2, 1: block2, 2: block3, 3: block4, 4: block5]\n\
             block1:\n  v1 = iconst.i32 111\n  return v1\nblock2:\n  v2 = iconst.i32 222\n  return v2\n\
             block3:\n  v3 = iconst.i32 333\n  return v3\nblock4:\n  v4 = iconst.i32 444\n  return v4\n\
             block5:\n  v5 = iconst.i32 555\n  return v5\n}\n",
        );
        let mut me = orig_e.clone();
        set_counts(me.bodies[0].as_mut().unwrap(), 500, &[(0, 500), (1, 400), (2, 25), (3, 25), (4, 25), (5, 25)]);
        assert!(peel_hot_switches_func(me.bodies[0].as_mut().unwrap()));
        verify_module(&me).unwrap();
        let ecases: Vec<Vec<Val>> = [0u8, 1, 2, 3, 4, 199, 200, 255].into_iter().map(|k| vec![Val::i8(k as i8)]).collect();
        interp_check(&orig_e, &me, "edge_sw", &ecases);

        let orig_mm = parse(
            "func @sw64(i64) -> i32 export {\n\
             block0(t: i64): switch t, block5 [0: block1, -1: block1, 1: block2, 2: block3, 3: block4]\n\
             block1:\n  v1 = iconst.i32 1\n  return v1\nblock2:\n  v2 = iconst.i32 2\n  return v2\n\
             block3:\n  v3 = iconst.i32 3\n  return v3\nblock4:\n  v4 = iconst.i32 4\n  return v4\n\
             block5:\n  v5 = iconst.i32 5\n  return v5\n}\n",
        );
        let mut m64 = orig_mm.clone();
        set_counts(m64.bodies[0].as_mut().unwrap(), 1000, &[(0, 1000), (1, 900), (2, 25), (3, 25), (4, 25), (5, 25)]);
        let _ = peel_hot_switches_func(m64.bodies[0].as_mut().unwrap());
        verify_module(&m64).unwrap();
        let c64: Vec<Vec<Val>> = [0i64, -1, 1, 2, 3, 42, i64::MIN, i64::MAX].into_iter().map(|k| vec![Val::i64(k)]).collect();
        interp_check(&orig_mm, &m64, "sw64", &c64);

        // 3. OptSize::Size (-Os) and MinSize (-Oz) skip peeling both directly and under O2 pipeline policies.
        let mk_fn = |name: &str, attr: &str| format!(
            "func @{name}(i32) -> i32 export {{\n{attr}block0(t: i32): switch t, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]\n\
             block1:\n  r1 = call @arm0(t)\n  return r1\nblock2:\n  r2 = call @arm1(t)\n  return r2\n\
             block3:\n  r3 = call @arm2(t)\n  return r3\nblock4:\n  r4 = call @arm3(t)\n  return r4\n\
             block5:\n  r5 = call @arm4(t)\n  return r5\nblock6:\n  r6 = call @arm5(t)\n  return r6\n}}\n"
        );
        let mut mixed = String::new();
        for k in 0..6 { writeln!(mixed, "decl @arm{k}(i32) -> i32 import").unwrap(); }
        mixed += &mk_fn("d_speed", "");
        mixed += &mk_fn("d_size", "  opt_size s\n");
        mixed += &mk_fn("d_minsize", "  opt_size z\n");
        for (opt_size, exp) in [(OptSize::None, true), (OptSize::Size, false), (OptSize::MinSize, false)] {
            let mut md = parse(&mixed);
            let f = md.bodies[md.decls.func_by_name("d_speed").unwrap().index()].as_mut().unwrap();
            f.opt_size = opt_size;
            set_counts(f, 1000, &[(0, 1000), (1, 20), (2, 200), (3, 30), (4, 700), (5, 25), (6, 25)]);
            assert_eq!((peel_hot_switches_func(f), entry_is_brif(f)), (exp, exp));
            verify_module(&md).unwrap();
        }
        for (policy, exp) in [
            (InlinePolicy::Default, (true, false, false)),
            (InlinePolicy::Size, (false, false, false)),
            (InlinePolicy::MinSize, (false, false, false)),
        ] {
            let mut mp = parse(&mixed);
            for name in ["d_speed", "d_size", "d_minsize"] {
                let fid = mp.decls.func_by_name(name).unwrap();
                set_counts(mp.bodies[fid.index()].as_mut().unwrap(), 1000, &[(0, 1000), (1, 20), (2, 200), (3, 30), (4, 700), (5, 25), (6, 25)]);
            }
            crate::optimize_module_hooked_for_target(&mut mp, OptLevel::O2, None, "x86_64-unknown-linux-gnu", policy);
            verify_module(&mp).unwrap();
            let p = |n: &str| entry_is_brif(mp.body(mp.decls.func_by_name(n).unwrap()).unwrap());
            assert_eq!((p("d_speed"), p("d_size"), p("d_minsize")), exp);
        }
    }

    #[test]
    fn parallel_instrument_module_matches_single_threaded() {
        let mut src = String::from("unwind\ndecl @may_throw() import\n");
        for i in 0..160usize {
            if i % 20 == 0 { writeln!(src, "decl @imp_{i}(i64) -> i64 import").unwrap(); }
            match i % 7 {
                0 => writeln!(src, "func @single_{i}(i64) -> i64 export {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  return y\n}}").unwrap(),
                1 => writeln!(src, "func @dia_{i}(i32, i32) -> i32 export {{\nblock0(a: i32, b: i32): brif a, block1(a), block2(b)\nblock1(x: i32): brif b, block2(x), block3(x)\nblock2(y: i32): jump block3(y)\nblock3(z: i32): return z\n}}").unwrap(),
                2 => writeln!(src, "func @lp_{i}(i64) -> i64 export {{\nblock0(n: i64):\n  z = iconst.i64 0\n  jump block1(z, z)\nblock1(k: i64, acc: i64):\n  c = icmp slt k, n\n  brif c, block2, block3\nblock2:\n  o = iconst.i64 1\n  k1 = iadd k, o\n  a1 = iadd acc, k\n  jump block1(k1, a1)\nblock3: return acc\n}}").unwrap(),
                3 => writeln!(src, "func @sw_{i}(i32) -> i32 export {{\nblock0(v: i32): switch v, block4 [0: block1, 1: block2, 2: block3]\nblock1:\n  r1 = iconst.i32 10\n  return r1\nblock2:\n  r2 = iconst.i32 20\n  jump block4\nblock3: trap 0\nblock4:\n  r4 = iconst.i32 40\n  return r4\n}}").unwrap(),
                4 => writeln!(src, "func @unr_{i}(i32) -> i32 export {{\nblock0(v: i32): brif v, block1, block2\nblock1:\n  a = iconst.i32 1\n  return a\nblock2:\n  b = iconst.i32 2\n  return b\nblock3:\n  d = iconst.i32 99\n  return d\n}}").unwrap(),
                5 => writeln!(src, "func @inf_{i}(i32) -> i32 export {{\nblock0(v: i32): jump block1(v)\nblock1(x: i32):\n  o = iconst.i32 1\n  nx = iadd x, o\n  jump block1(nx)\n}}").unwrap(),
                _ => writeln!(src, "func @inv_{i}(i32) -> i32 export {{\nblock0(v: i32):\n  call @may_throw()\n  invoke block1(v), unwind block2\nblock1(x: i32): return x\nblock2:\n  lp = landingpad\n  z = iconst.i32 0\n  return z\n}}").unwrap(),
            }
        }
        let mut base = parse(&src);
        for b in base.bodies.iter_mut().flatten() { forge_ir::unwind::split_unwind_edges(b); }
        for atomic in [false, true] {
            let (mut m1, mut m8) = (base.clone(), base.clone());
            let s1 = instrument_module_with_threads(&mut m1, PgoTarget::Elf, "/tmp/pgo-det", atomic, 1);
            let s8 = instrument_module_with_threads(&mut m8, PgoTarget::Elf, "/tmp/pgo-det", atomic, 8);
            assert_eq!(s1, s8);
            assert!(s1.instrumented_funcs == 160 && s1.total_counters > 160);
            verify_module(&m1).unwrap();
            verify_module(&m8).unwrap();
            let tag = format!("{:016x}", s1.mod_hash);
            let meta_name = format!("__forge_pgo_meta_{tag}");
            let meta1 = &m1.decls.datas[m1.decls.data_by_name(&meta_name).unwrap().index()].bytes;
            let meta8 = &m8.decls.datas[m8.decls.data_by_name(&meta_name).unwrap().index()].bytes;
            assert_eq!(meta1, meta8);
            assert_eq!(format!("{m1}"), format!("{m8}"));
        }
    }
}
