//! Superword-level parallelism (`slp`): packs isomorphic scalar operations into 128-bit vectors.
//!
//! Seeds (`L = 128 / W`, W in {32, 64}; plus AArch64 16x`i8` / 8x`i16` contiguous stores):
//! * consecutive same-base stores (`off + k*W/8`), packed returns, and full `InsertLane` chains;
//! * two-block loop-carried header params whose back-edge updates pack;
//! * horizontal reductions (2x64, 4x32, and x86 AVX2 8x`u16` min; `f32` strictly left-linear).
//!
//! Operand bundles grow bottom-up without operand swapping (preserving FP NaN order), with
//! `VSelect` masks requiring strict 0/1 provenance for bitwise combinators. Scheduling places
//! loads at the earliest lane and stores at the latest, checking per-lane byte ranges and
//! cross-group ordering; packing commits all-or-nothing when the cost model wins.

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose};
use crate::util::*;
use crate::vectorize::wasm_simd_ok;

/// Node budget per block graph.
const MAX_NODES: usize = 1024;
/// Bundle recursion depth.
const MAX_DEPTH: u32 = 32;
/// Horizontal-operation seeds tried per block.
const MAX_HSEEDS: usize = 128;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    // Narrow 8/16-bit store packing relies on native NEON lane operations.
    // Keep it AArch64-only, including when a module has no target flags set.
    let aarch64 = cx.decls.aarch64 && !cx.decls.x86_64 && !f.ptr_32;
    let mut touched = SmallVec::<[Block; 4]>::new();
    let has_avx2 = avx2(cx, f);
    let reduce_at_root = cx.level == crate::OptLevel::O3 && f.opt_size == OptSize::None;
    let mut changed = has_avx2 && pack_strict_dots(f, reduce_at_root);
    let packed = slp_inner(f, cx.decls.x86_64, aarch64, has_avx2, Some(&mut touched));
    changed |= packed;
    if packed {
        changed |= crate::vecload::run(f);
        if !touched.is_empty() {
            changed |= hoist_invariant_vec_builds(f, &touched);
        }
    }
    changed |= has_avx2 && wide_pairs(f);
    changed
}

/// Hoists loop-invariant pure vector builds (`vconst`, `splat`, `insertlane`, `bitcast.v128`) to preheaders.
fn hoist_invariant_vec_builds(f: &mut Function, touched: &[Block]) -> bool {
    if f.layout.len() < 2 || !may_have_loops(f) {
        return false;
    }
    let is_vec_build = |d: &InstData| {
        matches!(
            *d,
            InstData::Vconst { .. }
                | InstData::Splat { .. }
                | InstData::InsertLane { .. }
                | InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, .. }
        )
    };
    let mut active = BitSet::new(f.blocks.len());
    let mut any_cand = false;
    for &b in touched {
        if b.index() < f.blocks.len() && !f.blocks[b.index()].cold {
            active.insert(b.index());
            any_cand |= f.block_insts(b).iter().any(|&i| is_vec_build(f.inst(i)));
        }
    }
    if !any_cand {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    let li = ana.li();
    if li.loops.is_empty() {
        return false;
    }
    let uses = use_counts(f);
    let mut iblock = inst_blocks(f);
    let mut changed = false;
    // Process innermost loops first so chains invariant across nested loops can
    // climb outward to the outermost invariant preheader.
    for lp in li.loops.iter().rev() {
        if !lp.blocks.iter().any(|b| active.contains(b.index())) {
            continue;
        }
        let mut in_lp = BitSet::new(f.blocks.len());
        for &b in &lp.blocks {
            in_lp.insert(b.index());
        }
        let mut preheader = None;
        let mut outside_count = 0usize;
        for &p in ana.cfg.preds(lp.header) {
            if !in_lp.contains(p.index()) {
                outside_count += 1;
                preheader = Some(p);
            }
        }
        let Some(ph) = preheader.filter(|&p| outside_count == 1 && ana.dt().is_reachable(p)) else {
            continue;
        };
        if !f.terminator(ph).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. }))
            || f.invoking_call(ph).is_some()
        {
            continue;
        }
        let mut blocks = lp.blocks.clone();
        blocks.sort_unstable_by_key(|&b| ana.dt().rpo_index[b.index()]);
        let mut hoisted: Vec<Inst> = Vec::new();
        for b in blocks {
            if !active.contains(b.index()) {
                continue;
            }
            let mut moved_any = false;
            let mut keep = Vec::new();
            for (idx, &i) in f.block_insts(b).iter().enumerate() {
                if is_vec_build(f.inst(i)) && uses[f.first_result(i).index()] > 0 {
                    let mut inv = true;
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        let def_blk = match f.value_def(v) {
                            ValueDef::Param(pb, _) => pb,
                            ValueDef::Result(di, _) => iblock[di.index()],
                            ValueDef::Alias(_) => unreachable!(),
                        };
                        if !def_blk.is_valid()
                            || !ana.dt().is_reachable(def_blk)
                            || in_lp.contains(def_blk.index())
                        {
                            inv = false;
                        }
                    });
                    if inv {
                        if !moved_any {
                            keep.extend_from_slice(&f.block_insts(b)[..idx]);
                            moved_any = true;
                        }
                        hoisted.push(i);
                        iblock[i.index()] = ph;
                        continue;
                    }
                }
                if moved_any {
                    keep.push(i);
                }
            }
            if moved_any {
                f.blocks[b.index()].insts = keep;
            }
        }
        if !hoisted.is_empty() {
            let ph_insts = &mut f.blocks[ph.index()].insts;
            let term = ph_insts.pop().unwrap();
            ph_insts.extend(hoisted);
            ph_insts.push(term);
            if !f.blocks[ph.index()].cold {
                active.insert(ph.index());
            }
            changed = true;
        }
    }
    changed
}

/// Whether `f` may use 256-bit integer operations: an x86-64 function
/// whose target features include AVX2 (or imply it).
fn avx2(cx: &PassCtx, f: &Function) -> bool {
    cx.decls.x86_64
        && cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| {
                matches!(t.as_str(), "avx2" | "vaes" | "avx512f" | "avx512vl" | "avx512bw" | "avx512dq" | "avx512ifma")
            })
        })
}

// Four independent strict sums of products are already parallel: carry
// them in one YMM, without changing the order within or between lanes.
fn pack_strict_dots(f: &mut Function, reduce_at_root: bool) -> bool {
    if !f.layout.iter().any(|&b| f.block_params(b).windows(4).any(|p| p.iter().all(|&v| f.value_type(v) == Type::F64))) {
        return false;
    }
    let mut changed = false;
    for (h, b) in crate::vectorize::two_block_loops(f) {
        // Keep packed accumulators live through the tail only under high FP param pressure (>= 12 f64s).
        let many_accumulators = f.block_params(h).iter().filter(|&&p| f.value_type(p) == Type::F64).count() >= 12;
        changed |= pack_strict_dot_loop(f, h, b, reduce_at_root && many_accumulators);
    }
    changed
}

/// Canonicalize the affine address shape made by indexed slice accesses,
/// e.g. `base + (index * 32 + 8)`. Other producers remain opaque.
fn strict_dot_addr(f: &Function, body: &FxHashSet<Inst>, addr: Value, off: i32) -> Option<(SmallVec<[Value; 2]>, i64)> {
    fn walk(f: &Function, body: &FxHashSet<Inst>, v: Value, depth: u32, terms: &mut SmallVec<[Value; 2]>, off: &mut i64) -> Option<()> {
        if depth == 8 || terms.len() > 2 { return None; }
        let v = f.resolve(v);
        if let Some((_, c)) = iconst_of(f, v) {
            *off = off.checked_add(c as u64 as i64)?;
        } else if let Some(i) = f.value_inst(v)
            && body.contains(&i)
            && let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(i)
        {
            walk(f, body, a, depth + 1, terms, off)?;
            walk(f, body, b, depth + 1, terms, off)?;
        } else {
            terms.push(v);
        }
        Some(())
    }
    let mut terms = SmallVec::new();
    let mut off = i64::from(off);
    walk(f, body, addr, 0, &mut terms, &mut off)?;
    if terms.is_empty() || terms.len() > 2 { return None; }
    terms.sort_unstable_by_key(|v| v.index());
    Some((terms, off))
}

fn pack_strict_dot_loop(f: &mut Function, h: Block, b: Block, reduce_at_root: bool) -> bool {
    if !f.block_params(b).is_empty() || f.block_params(h).len() < 4 {
        return false;
    }
    let (Some(ht), Some(bt)) = (f.terminator(h), f.terminator(b)) else { return false };
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { return false };
    let exit = if then_dest.block == b { else_dest } else { then_dest };
    let InstData::Jump { dest: latch } = *f.inst(bt) else { return false };
    if !exit.args.is_empty() {
        return false;
    }
    let body: FxHashSet<Inst> = f.block_insts(b).iter().copied().collect();
    if body.iter().any(|&i| !match f.inst(i) {
        InstData::Load { flags, .. } => flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE),
        InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Imul
            | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor
            | BinaryOp::Fadd | BinaryOp::Fmul, .. }
        | InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. }
        | InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } => true,
        _ => false,
    }) {
        return false;
    }
    let params = f.block_params(h).to_vec();
    let next = f.list(latch.args).to_vec();
    let lane = |k: usize| {
        let (p, n) = (params[k], f.resolve(next[k]));
        if f.value_type(p) != Type::F64 { return None; }
        let add = f.value_inst(n)?;
        if !body.contains(&add) { return None; }
        let InstData::Binary { op: BinaryOp::Fadd, args: [x, y] } = *f.inst(add) else { return None };
        let (mul, lhs) = if f.resolve(x) == p { (f.resolve(y), true) } else if f.resolve(y) == p { (f.resolve(x), false) } else { return None };
        let m = f.value_inst(mul)?;
        if !body.contains(&m) { return None; }
        let InstData::Binary { op: BinaryOp::Fmul, args } = *f.inst(m) else { return None };
        let load = |v| {
            let i = f.value_inst(f.resolve(v))?;
            if !body.contains(&i) { return None; }
            let InstData::Load { ty: Type::F64, flags, addr, offset } = *f.inst(i) else { return None };
            Some((addr, offset, flags))
        };
        Some((add, lhs, [load(args[0])?, load(args[1])?]))
    };
    let mut groups = Vec::new();
    let mut k = 0;
    while k + 4 <= params.len() {
        let m = (|| {
            let lanes = [lane(k)?, lane(k + 1)?, lane(k + 2)?, lane(k + 3)?];
            for (j, &(_, lhs, loads)) in lanes.iter().enumerate() {
                if lhs != lanes[0].1 { return None; }
                for (t, &(addr, offset, flags)) in loads.iter().enumerate() {
                    let (a, o, fl) = lanes[0].2[t];
                    let (base, start) = strict_dot_addr(f, &body, a, o)?;
                    let (other, off) = strict_dot_addr(f, &body, addr, offset)?;
                    if base != other || start.checked_add(8 * j as i64) != Some(off) || flags != fl {
                        return None;
                    }
                }
            }
            Some((k, lanes[0].1, lanes[0].2, lanes.map(|l| l.0)))
        })();
        if let Some(group) = m { groups.push(group); k += 4; } else { k += 1; }
    }
    if groups.is_empty() { return false; }
    let ana = analyses_dom(f);
    let cfg = &ana.cfg;
    if cfg.preds(exit.block) != [h] { return false; }
    let dom = ana.dt();
    let block_of = inst_blocks(f);
    let mut users: FxHashMap<Value, SmallVec<[Inst; 2]>> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        f.for_each_arg(i, |v| users.entry(f.resolve(v)).or_default().push(i));
    }
    groups.retain(|&(k, _, _, adds)| {
        adds.iter().enumerate().all(|(j, &add)| {
            users.get(&f.resolve(next[k + j])).is_some_and(|us| us.as_slice() == [bt])
                && users.get(&params[k + j]).is_some_and(|is| {
                    is.iter().all(|&i| i == add || dom.dominates(exit.block, block_of[i.index()]))
                })
        })
    });
    if groups.is_empty() { return false; }
    let mut edges = Vec::new();
    for &p in cfg.preds(h) {
        let Some(term) = f.terminator(p) else { return false };
        // Do not insert ahead of a terminator that itself computes operands.
        if p != b && !matches!(f.inst(term), InstData::Jump { .. } | InstData::Brif { .. }) { return false; }
        for e in 0..num_edges(f, term) {
            if edge(f, term, e).block == h {
                edges.push((p, term, e));
            }
        }
    }
    let mut packed_loads = FxHashMap::default();
    for (k, lhs, loads, adds) in groups {
        // Match exclusive `(p0+p1)+(p2+p3)` uses to carry the packed accumulator through the tail.
        let pair_sum = |a: usize, b: usize| {
            let outside = |j: usize| {
                let mut it = users.get(&params[k + j])?.iter().copied().filter(|&i| i != adds[j]);
                let i = it.next()?;
                it.next().is_none().then_some(i)
            };
            let i = outside(a)?;
            if outside(b)? != i { return None; }
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Fadd, args } if args.map(|v| f.resolve(v)) == [params[k + a], params[k + b]] => Some(f.first_result(i)),
                _ => None,
            }
        };
        let horizontal = (|| {
            if !reduce_at_root { return None; }
            let a = pair_sum(0, 1)?;
            let b = pair_sum(2, 3)?;
            let [i] = users.get(&a)?.as_slice() else { return None };
            if users.get(&b)?.as_slice() != [*i] { return None; }
            if !dom.dominates(exit.block, block_of[i.index()]) { return None; }
            match *f.inst(*i) {
                InstData::Binary { op: BinaryOp::Fadd, args } if args.map(|v| f.resolve(v)) == [a, b] => Some(*i),
                _ => None,
            }
        })();
        let acc = f.append_block_param(h, Type::V256);
        let mut code = Vec::new();
        let mut push = |f: &mut Function, d, ty| { let (i, v) = make1(f, d, ty); code.push(i); v };
        let [x, y] = loads.map(|(addr, offset, flags)| {
            *packed_loads.entry((addr, offset)).or_insert_with(|| push(f, InstData::Load {
                ty: Type::V256, flags: flags.widened(), addr, offset,
            }, Type::V256))
        });
        let shape = VecShape::F64x4;
        let mul = push(f, InstData::VBinary { op: BinaryOp::Fmul, shape, args: [x, y] }, Type::V256);
        let sum = push(f, InstData::VBinary { op: BinaryOp::Fadd, shape, args: if lhs { [acc, mul] } else { [mul, acc] } }, Type::V256);
        let end = f.end_insert_pos(b);
        f.blocks[b.index()].insts.splice(end..end, code);
        for &(p, t, e) in &edges {
            if p == b { append_edge_args(f, t, e, &[sum]); continue; }
            let args: [Value; 4] = f.list(edge(f, t, e).args)[k..k + 4].try_into().unwrap();
            let mut is = Vec::new();
            let [lo, hi] = [0, 2].map(|off| {
                let shape = VecShape::F64x2;
                let a = f.resolve(args[off]);
                let b = f.resolve(args[off + 1]);
                // Emit constant halves directly (runs post-instcombine), preserving exact -0.0/NaN bits.
                if let (Some((Type::F64, lo)), Some((Type::F64, hi))) = (const_of(f, a), const_of(f, b)) {
                    let (i, v) = make1(f, InstData::Vconst { bits: [lo as u64, hi as u64] }, Type::V128);
                    is.push(i);
                    return v;
                }
                let (i, v) = make1(f, InstData::Splat { shape, arg: a }, Type::V128);
                is.push(i);
                if a == b {
                    return v;
                }
                let (j, r) = make1(f, InstData::InsertLane { shape, lane: 1, args: [v, b] }, Type::V128);
                is.push(j);
                r
            });
            let (i, v) = make1(f, InstData::VConcat { args: [lo, hi] }, Type::V256);
            is.push(i);
            let end = f.end_insert_pos(p);
            f.blocks[p.index()].insts.splice(end..end, is);
            append_edge_args(f, t, e, &[v]);
        }
        if let Some(root_inst) = horizontal {
            let root = f.first_result(root_inst);
            let root_block = block_of[root_inst.index()];
            let root_pos = f.block_insts(root_block).iter().position(|&i| i == root_inst).expect("matched root is in layout");
            let mut reduce = Vec::new();
            let sums = [false, true].map(|hi| {
                let (i, half) = make1(f, InstData::VHalf { hi, arg: acc }, Type::V128);
                reduce.push(i);
                let (i, sum) = make1(f, InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg: half }, Type::F64);
                reduce.push(i);
                sum
            });
            let (i, sum) = make1(f, InstData::Binary { op: BinaryOp::Fadd, args: sums }, Type::F64);
            reduce.push(i);
            for &i in users.get(&root).into_iter().flatten() {
                let mut old = SmallVec::<[Value; 2]>::new();
                f.for_each_arg(i, |v| {
                    if f.resolve(v) == root {
                        old.push(v);
                    }
                });
                f.map_args(i, |v| if old.contains(&v) { sum } else { v });
            }
            f.blocks[root_block.index()].insts.splice(root_pos..root_pos, reduce);
            continue;
        }
        let mut extract = Vec::new();
        let mut replacement = FxHashMap::default();
        for (j, &p) in params[k..k + 4].iter().enumerate() {
            let (i, v) = make1(f, InstData::ExtractLane { shape, lane: j as u8, arg: acc }, Type::F64);
            extract.push(i);
            replacement.insert(p, v);
        }
        for i in f.layout_insts().map(|(_, i)| i).collect::<Vec<_>>() {
            if !body.contains(&i) {
                let mut args = FxHashMap::default();
                f.for_each_arg(i, |v| {
                    if let Some(&new) = replacement.get(&f.resolve(v)) {
                        args.insert(v, new);
                    }
                });
                if !args.is_empty() {
                    f.map_args(i, |v| args.get(&v).copied().unwrap_or(v));
                }
            }
        }
        f.blocks[exit.block.index()].insts.splice(0..0, extract);
    }
    crate::dce::dce(f);
    true
}

/// A node of two 128-bit trees paired into one 256-bit tree.
#[derive(Copy, Clone)]
enum Wide {
    /// Loads of `lo`'s address and 16 bytes after it.
    Load { lo: Inst, hi: Inst },
    /// The same lane-wise operation on both sides, on the pairs `args`.
    Op { lo: Inst, hi: Inst, args: [usize; 2] },
    /// Any other two values side by side.
    Concat { lo: Value, hi: Value },
}

/// Paired nodes below a pair of stores.
const WIDE_DEPTH: u32 = 4;

/// Lane-wise operations whose 256-bit form AVX2 has.
fn wide_op(op: BinaryOp) -> bool {
    matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor)
}

/// Pairs adjacent 16-byte AVX2 store trees (`q`, `q+16`) into 32-byte `v256` ops/loads/stores
/// when single-use trees match node-for-node without intervening memory hazards and save >= 2 insts.
fn wide_pairs(f: &mut Function) -> bool {
    let uses = f.use_counts();
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b).to_vec();
        let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        // 16-byte stores by base and offset.
        let mut stores: Vec<(Base, i64, usize)> = Vec::new();
        for (k, &i) in insts.iter().enumerate() {
            if let InstData::Store { flags, value, addr, offset } = *f.inst(i)
                && !flags.contains(MemFlags::VOLATILE)
                && f.value_type(value) == Type::V128
            {
                let (base, off) = decompose(f, addr, i64::from(offset));
                if base != Base::Unknown {
                    stores.push((base, off, k));
                }
            }
        }
        if stores.len() < 2 {
            continue;
        }
        // By base (in order of first store), then offset.
        let mut group: FxHashMap<Base, usize> = FxHashMap::default();
        for &(base, _, _) in &stores {
            let n = group.len();
            group.entry(base).or_insert(n);
        }
        stores.sort_by_key(|&(base, off, k)| (group[&base], off, k));
        // What each pair replaces: instructions dropped, and those put
        // before the instruction at a position.
        let mut drop: FxHashSet<Inst> = FxHashSet::default();
        let mut before: FxHashMap<usize, Vec<Inst>> = FxHashMap::default();
        let mut taken = vec![false; insts.len()];
        for w in 0..stores.len() - 1 {
            let ((base, off, k0), (base1, off1, k1)) = (stores[w], stores[w + 1]);
            if base != base1 || off1 != off + 16 || taken[k0] || taken[k1] {
                continue;
            }
            let (first, last) = (k0.min(k1), k0.max(k1));
            // Nothing between the stores touches memory, but stores beside them.
            let clear = insts[first + 1..last].iter().all(|&i| match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    let (b2, o2) = decompose(f, addr, i64::from(offset));
                    !flags.contains(MemFlags::VOLATILE)
                        && b2 == base
                        && (o2 + i64::from(f.value_type(value).bytes()) <= off || o2 >= off + 32)
                }
                ref d => !d.reads_memory() && !d.writes_memory() && !d.is_sync_barrier(),
            });
            if !clear {
                continue;
            }
            let (InstData::Store { flags: fl, value: vl, addr, offset }, InstData::Store { flags: fh, value: vh, .. }) =
                (*f.inst(insts[k0]), *f.inst(insts[k1]))
            else {
                unreachable!()
            };
            let mut nodes: Vec<Wide> = Vec::new();
            let in_block = |i: Inst| pos.get(&i).copied();
            let Some(root) = pair_wide(f, &uses, &insts, &in_block, vl, vh, 0, &mut nodes) else { continue };
            let merged = nodes.iter().filter(|n| !matches!(n, Wide::Concat { .. })).count() + 1;
            let joins = nodes.iter().filter(|n| matches!(n, Wide::Concat { .. })).count();
            if merged < joins + 2 {
                continue;
            }
            if nodes.iter().any(|n| match *n {
                Wide::Load { lo, hi } | Wide::Op { lo, hi, .. } => taken[pos[&lo]] || taken[pos[&hi]],
                Wide::Concat { .. } => false,
            }) {
                continue;
            }
            // Place 256-bit loads at earlier load, ops at later op, and store at later store.
            let ops_at = nodes
                .iter()
                .filter_map(|n| match *n {
                    Wide::Op { lo, hi, .. } => Some(pos[&lo].max(pos[&hi]) + 1),
                    _ => None,
                })
                .max()
                .unwrap_or(last);
            let mut vals: Vec<Value> = Vec::with_capacity(nodes.len());
            let mut tail: Vec<Inst> = Vec::new();
            for n in &nodes {
                let v = match *n {
                    Wide::Load { lo, hi } => {
                        let (InstData::Load { flags: f0, addr, offset, .. }, InstData::Load { flags: f1, .. }) =
                            (*f.inst(lo), *f.inst(hi))
                        else {
                            unreachable!()
                        };
                        let flags = f0.common(f1).widened();
                        let (i, v) = make1(f, InstData::Load { ty: Type::V256, flags, addr, offset }, Type::V256);
                        before.entry(pos[&lo].min(pos[&hi])).or_default().push(i);
                        for x in [lo, hi] {
                            drop.insert(x);
                            taken[pos[&x]] = true;
                        }
                        v
                    }
                    Wide::Op { lo, hi, args: [a0, a1] } => {
                        let InstData::VBinary { op, shape, .. } = *f.inst(lo) else { unreachable!() };
                        let shape = shape.wider().unwrap();
                        let (i, v) = make1(f, InstData::VBinary { op, shape, args: [vals[a0], vals[a1]] }, Type::V256);
                        tail.push(i);
                        for x in [lo, hi] {
                            drop.insert(x);
                            taken[pos[&x]] = true;
                        }
                        v
                    }
                    Wide::Concat { lo, hi } => {
                        let (i, v) = make1(f, InstData::VConcat { args: [lo, hi] }, Type::V256);
                        tail.push(i);
                        v
                    }
                };
                vals.push(v);
            }
            let st = f.make_inst(
                InstData::Store { flags: fl.common(fh).widened(), value: vals[root], addr, offset },
                &[],
            );
            before.entry(ops_at).or_default().extend(tail);
            before.entry(last).or_default().push(st);
            for k in [k0, k1] {
                drop.insert(insts[k]);
                taken[k] = true;
            }
            changed = true;
        }
        if drop.is_empty() {
            continue;
        }
        let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
        for (k, &i) in insts.iter().enumerate() {
            if let Some(new) = before.remove(&k) {
                out.extend(new);
            }
            if !drop.contains(&i) {
                out.push(i);
            }
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

/// Pairs the 128-bit values `a` (low) and `b` (high) into `nodes` (children
/// first); returns the index of their node.
#[allow(clippy::too_many_arguments)]
fn pair_wide(
    f: &Function,
    uses: &[u32],
    insts: &[Inst],
    in_block: &dyn Fn(Inst) -> Option<usize>,
    a: Value,
    b: Value,
    depth: u32,
    nodes: &mut Vec<Wide>,
) -> Option<usize> {
    let (a, b) = (f.resolve(a), f.resolve(b));
    let push = |n: Wide, nodes: &mut Vec<Wide>| {
        nodes.push(n);
        Some(nodes.len() - 1)
    };
    let concat = Wide::Concat { lo: a, hi: b };
    if depth == WIDE_DEPTH || a == b || uses[a.index()] != 1 || uses[b.index()] != 1 {
        return push(concat, nodes);
    }
    let (Some(ia), Some(ib)) = (f.value_inst(a), f.value_inst(b)) else { return push(concat, nodes) };
    let (Some(ka), Some(kb)) = (in_block(ia), in_block(ib)) else { return push(concat, nodes) };
    match (*f.inst(ia), *f.inst(ib)) {
        (InstData::VBinary { op, shape, args: [a0, a1] }, InstData::VBinary { op: op1, shape: shape1, args: [b0, b1] })
            if op == op1 && shape == shape1 && shape.bits() == 128 && wide_op(op) =>
        {
            let l = pair_wide(f, uses, insts, in_block, a0, b0, depth + 1, nodes)?;
            let r = pair_wide(f, uses, insts, in_block, a1, b1, depth + 1, nodes)?;
            push(Wide::Op { lo: ia, hi: ib, args: [l, r] }, nodes)
        }
        (
            InstData::Load { ty: Type::V128, flags: fa, addr: pa, offset: oa },
            InstData::Load { ty: Type::V128, flags: fb, addr: pb, offset: ob },
        ) if !fa.contains(MemFlags::VOLATILE) && !fb.contains(MemFlags::VOLATILE) => {
            let (ba, xa) = decompose(f, pa, i64::from(oa));
            let (bb, xb) = decompose(f, pb, i64::from(ob));
            // Read both where the earlier load is: nothing in between writes.
            let (first, last) = (ka.min(kb), ka.max(kb));
            let still = insts[first + 1..last].iter().all(|&i| !f.inst(i).writes_memory() && !f.inst(i).is_sync_barrier());
            if ba == bb && ba != Base::Unknown && xb == xa + 16 && still {
                push(Wide::Load { lo: ia, hi: ib }, nodes)
            } else {
                push(concat, nodes)
            }
        }
        _ => push(concat, nodes),
    }
}

pub fn run_pairs(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    slp_pairs_inner(f, cx.decls.x86_64)
}

pub fn slp(f: &mut Function) -> bool {
    slp_inner(f, false, false, false, None)
}

fn slp_inner(f: &mut Function, x86_64: bool, aarch64: bool, minpos: bool, touched: Option<&mut SmallVec<[Block; 4]>>) -> bool {
    if f.layout.is_empty() {
        return false;
    }
    let mut changed = false;
    if may_have_loops(f) {
        changed |= slp_loops(f, x86_64);
    }
    changed |= slp_stores(f, x86_64, aarch64, minpos, touched);
    if changed {
        fold_vbin_shuffles(f);
    }
    changed
}

/// Pulls identical bijective 128-bit single-operand shuffles out of lane-wise
/// `VBinary` instructions produced by SLP:
/// `vbin(shuffle(a, a, idx), shuffle(b, b, idx)) -> shuffle(vbin(a, b), ..., idx)`.
fn fold_vbin_shuffles(f: &mut Function) {
    let uses = f.use_counts();
    let mut changed = false;
    let blks: SmallVec<[Block; 8]> = f.layout.iter().copied().collect();
    for b in blks {
        let insts: SmallVec<[Inst; 32]> = f.block_insts(b).iter().copied().collect();
        let mut replacements: Vec<(Inst, Inst, Inst)> = Vec::new();
        for i in insts {
            let InstData::VBinary { op, shape, args: [x, y] } = *f.inst(i) else { continue };
            if f.value_type(f.first_result(i)) != Type::V128 {
                continue;
            }
            if !matches!(
                op,
                BinaryOp::Fadd
                    | BinaryOp::Fsub
                    | BinaryOp::Fmul
                    | BinaryOp::Iadd
                    | BinaryOp::Isub
                    | BinaryOp::Band
                    | BinaryOp::Bor
                    | BinaryOp::Bxor
            ) {
                continue;
            }
            let (rx, ry) = (f.resolve(x), f.resolve(y));
            if rx == ry || uses.get(rx.index()).copied() != Some(1) || uses.get(ry.index()).copied() != Some(1) {
                continue;
            }
            let (Some(ix), Some(iy)) = (f.value_inst(rx), f.value_inst(ry)) else { continue };
            let (
                InstData::Shuffle { args: [ax0, ax1], idx: idxx },
                InstData::Shuffle { args: [ay0, ay1], idx: idxy },
            ) = (*f.inst(ix), *f.inst(iy)) else { continue };
            if f.resolve(ax0) != f.resolve(ax1) || f.resolve(ay0) != f.resolve(ay1) {
                continue;
            }
            if idxx != idxy {
                continue;
            }
            let w = (shape.lane_bits() / 8) as usize;
            let nl = 16 / w;
            let mut seen = 0u32;
            let mut bijective = true;
            for l in 0..nl {
                let base = usize::from(idxx[l * w]);
                if base >= 16 || !base.is_multiple_of(w) || !(0..w).all(|k| usize::from(idxx[l * w + k]) == base + k) {
                    bijective = false;
                    break;
                }
                let bit = 1u32 << (base / w);
                if seen & bit != 0 {
                    bijective = false;
                    break;
                }
                seen |= bit;
            }
            if !bijective {
                continue;
            }
            let orig_res = f.first_result(i);
            let a = f.resolve(ax0);
            let b_val = f.resolve(ay0);
            let (vb_i, vb_v) = make1(f, InstData::VBinary { op, shape, args: [a, b_val] }, Type::V128);
            let (sh_i, sh_v) = make1(f, InstData::Shuffle { args: [vb_v, vb_v], idx: idxx }, Type::V128);
            f.replace_uses(orig_res, sh_v);
            replacements.push((i, vb_i, sh_i));
            changed = true;
        }
        if !replacements.is_empty() {
            let old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut out = Vec::with_capacity(old.len() + replacements.len());
            for inst in old {
                if let Some(&(_, vb_i, sh_i)) = replacements.iter().find(|&&(orig, _, _)| orig == inst) {
                    out.push(vb_i);
                    out.push(sh_i);
                } else {
                    out.push(inst);
                }
            }
            f.blocks[b.index()].insts = out;
        }
    }
    if changed {
        resolve_aliases(f);
        crate::dce::dce(f);
    }
}

type Lanes = SmallVec<[Value; 4]>;
type MaskKey = (Lanes, u32);

#[derive(Clone, Debug)]
enum NK {
    /// Lane-wise op with the opcode of lane 0.
    Op(InstData),
    /// Consecutive loads: lane 0's address and offset, and the scalar load insts.
    Load { flags: MemFlags, addr: Value, offset: i32, loads: SmallVec<[Inst; 4]> },
    /// Reinterpret a scalar `i128` as a `v128` (little-endian).
    BitcastI128(Value),
    /// An existing `v128` value whose lanes were extracted in order `0..L`.
    Existing(Value),
    /// A vector loop param (bundle index).
    Param(usize),
    Splat(Value),
    /// Broadcast a scalar `i8` condition (`!= 0`) into an all-0s / all-1s lane mask.
    SplatMask(Value),
    Const(u128),
    Gather,
    /// `[a0 + a1, b0 + b1]` of two f64x2 vectors: the lanes are the
    /// `vreduce_fadd` of `a` and of `b` (one pairwise add).
    PairAdd(Value, Value),
    /// Lane permutation (or broadcast) of an already-packed node in the graph.
    Shuffle { src: u32, mask: [u8; 4] },
}

#[derive(Clone, Debug)]
struct Node {
    nk: NK,
    lanes: Lanes,
    /// Scalar lane type.
    ty: Type,
    ops: SmallVec<[u32; 3]>,
    /// Insertion point in the block: before original instruction `at`.
    at: u32,
    /// Computed before the loop (preheader).
    hoist: bool,
}

/// Loop context of a graph built in a loop body.
struct LoopCx {
    h: Block,
    exit: Block,
    /// Single outside predecessor ending in a jump (hoisting target).
    preheader: Option<Block>,
    /// Bundles of header params: param indices.
    bundles: Vec<SmallVec<[usize; 4]>>,
    /// Header param -> (bundle, lane).
    param_lane: FxHashMap<Value, (usize, u8)>,
    in_loop: FxHashSet<Inst>,
}

#[derive(Copy, Clone, Debug)]
enum RetKind {
    /// Direct return of the node's 2 or 4 scalar lanes.
    Direct,
    /// Two 64-bit return values (each `i64` or `f64`) packed from 4x32-bit lanes.
    Packed64 { tys: [Type; 2] },
    /// One `i128` return value packed from the node's lanes.
    Packed128,
}

enum Root {
    /// Scalar stores (lane order) of a value bundle.
    Store { stores: SmallVec<[Inst; 4]>, node: u32, at: u32, stlf_match: bool },
    /// Scalar reduction tree replaced by `vreduce op.<shape> node` (`shape` from scalar lane type).
    Horizontal { inst: Inst, chain: SmallVec<[Inst; 3]>, op: BinaryOp, shape: VecShape, node: u32 },
    /// Back-edge value of a param bundle.
    Latch { bundle: usize, node: u32 },
    /// Block `return` whose values come from a packed vector node.
    Return { term: Inst, node: u32, kind: RetKind },
    /// Full-vector `InsertLane` chain replaced directly by a packed vector node.
    InsertChain { inst: Inst, node: u32 },
}

struct Graph<'a> {
    f: &'a Function,
    blk: Block,
    pos: FxHashMap<Inst, u32>,
    lp: Option<&'a LoopCx>,
    x86_64: bool,
    /// AArch64-only narrow (8/16-bit lane) computed-store graph.
    narrow: bool,
    nodes: Vec<Node>,
    memo: FxHashMap<Lanes, u32>,
    /// Memo table for `V128` lane-mask nodes: `(cond_lanes, lane_bits) -> (node_id, bool_01)`,
    /// where `bool_01` is true iff every scalar lane is provably strictly `0` or `1`.
    mask_memo: FxHashMap<MaskKey, (u32, bool)>,
    /// Scalar instructions replaced by a node lane (ops and bitcasts).
    owner: FxHashMap<Inst, u32>,
    /// Scalar compare / boolean instructions owned by a `V128` mask node
    /// (their `i8` results are never registered in `lane_of`).
    mask_owner: FxHashSet<Inst>,
    /// Scalar values available as a node lane.
    lane_of: FxHashMap<Value, (u32, u8)>,
    /// Undo log: memo keys, owned insts, lane_of values.
    log: Vec<(Option<Lanes>, Option<Inst>, Option<Value>)>,
    /// Undo log for `mask_memo` and `mask_owner`.
    mask_log: Vec<(Option<MaskKey>, Option<Inst>)>,
    /// Auxiliary pack/unpack insts freed when all their users are covered by the graph.
    aux: Vec<Inst>,
    roots: Vec<Root>,
    /// Instructions replaced by horizontal roots (never packed as lanes).
    hroots: FxHashSet<Inst>,
    /// Scalars kept scalar (gathered when a bundle needs them).
    no_pack: FxHashSet<Value>,
}

/// What emission needs from an analyzed graph (no borrow of the function).
struct Parts {
    pos: FxHashMap<Inst, u32>,
    narrow: bool,
    nodes: Vec<Node>,
    lane_of: FxHashMap<Value, (u32, u8)>,
    owner: FxHashMap<Inst, u32>,
    mask_owner: FxHashSet<Inst>,
    memo: FxHashMap<Lanes, u32>,
    mask_memo: FxHashMap<MaskKey, (u32, bool)>,
    aux: Vec<Inst>,
    roots: Vec<Root>,
    hroots: FxHashSet<Inst>,
}

impl<'a> Graph<'a> {
    fn new(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>, x86_64: bool, narrow: bool) -> Self {
        let pos = f.block_insts(blk).iter().enumerate().map(|(k, &i)| (i, k as u32)).collect();
        Graph {
            f,
            blk,
            pos,
            lp,
            x86_64,
            narrow,
            nodes: Vec::new(),
            memo: FxHashMap::default(),
            mask_memo: FxHashMap::default(),
            owner: FxHashMap::default(),
            mask_owner: FxHashSet::default(),
            lane_of: FxHashMap::default(),
            log: Vec::new(),
            mask_log: Vec::new(),
            aux: Vec::new(),
            roots: Vec::new(),
            hroots: FxHashSet::default(),
            no_pack: FxHashSet::default(),
        }
    }

    fn into_parts(self) -> Parts {
        Parts {
            pos: self.pos,
            narrow: self.narrow,
            nodes: self.nodes,
            lane_of: self.lane_of,
            owner: self.owner,
            mask_owner: self.mask_owner,
            memo: self.memo,
            mask_memo: self.mask_memo,
            aux: self.aux,
            roots: self.roots,
            hroots: self.hroots,
        }
    }

    fn from_parts(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>, x86_64: bool, p: Parts) -> Self {
        Graph {
            f,
            blk,
            pos: p.pos,
            lp,
            x86_64,
            narrow: p.narrow,
            nodes: p.nodes,
            memo: p.memo,
            mask_memo: p.mask_memo,
            owner: p.owner,
            mask_owner: p.mask_owner,
            lane_of: p.lane_of,
            log: Vec::new(),
            mask_log: Vec::new(),
            aux: p.aux,
            roots: p.roots,
            hroots: p.hroots,
            no_pack: FxHashSet::default(),
        }
    }

    fn checkpoint(&self) -> (usize, usize, usize, usize) {
        (self.nodes.len(), self.log.len(), self.mask_log.len(), self.aux.len())
    }

    fn rollback(&mut self, cp: (usize, usize, usize, usize)) {
        while self.log.len() > cp.1 {
            let (k, i, v) = self.log.pop().unwrap();
            if let Some(k) = k {
                self.memo.remove(&k);
            }
            if let Some(i) = i {
                self.owner.remove(&i);
            }
            if let Some(v) = v {
                self.lane_of.remove(&v);
            }
        }
        while self.mask_log.len() > cp.2 {
            let (k, i) = self.mask_log.pop().unwrap();
            if let Some(k) = k {
                self.mask_memo.remove(&k);
            }
            if let Some(i) = i {
                self.mask_owner.remove(&i);
            }
        }
        self.aux.truncate(cp.3);
        self.nodes.truncate(cp.0);
    }

    fn add_aux(&mut self, i: Inst) {
        self.aux.push(i);
    }

    fn add(&mut self, key: Lanes, n: Node) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(n);
        self.memo.insert(key.clone(), id);
        self.log.push((Some(key), None, None));
        id
    }

    fn add_mask(&mut self, key: MaskKey, n: Node, bool_01: bool) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(n);
        self.mask_memo.insert(key.clone(), (id, bool_01));
        self.mask_log.push((Some(key), None));
        id
    }

    fn own(&mut self, i: Inst, v: Value, id: u32, lane: u8) {
        self.owner.insert(i, id);
        self.lane_of.insert(v, (id, lane));
        self.log.push((None, Some(i), Some(v)));
    }

    fn own_mask(&mut self, i: Inst) {
        if self.mask_owner.insert(i) {
            self.mask_log.push((None, Some(i)));
        }
    }

    /// Defining instruction of `v` if it is in the graph's block.
    fn local(&self, v: Value) -> Option<Inst> {
        let i = self.f.value_inst(v)?;
        self.pos.contains_key(&i).then_some(i)
    }

    /// An unrolled inclusive scan: all but the first result take the
    /// preceding lane's result as an operand.
    fn is_i32_add_chain(&self, lanes: &[Value]) -> bool {
        lanes.len() == 4 && self.f.value_type(lanes[0]) == Type::I32
            && lanes.iter().enumerate().all(|(lane, &v)| {
                let Some(i) = self.local(v) else { return false };
                let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(i) else { return false };
                lane == 0 || args.iter().any(|&arg| self.f.resolve(arg) == lanes[lane - 1])
            })
    }

    fn outside_loop(&self, v: Value) -> bool {
        let Some(lp) = self.lp else { return false };
        match self.f.value_def(v) {
            ValueDef::Param(b, _) => b != lp.h && b != self.blk,
            ValueDef::Result(i, _) => !lp.in_loop.contains(&i),
            ValueDef::Alias(_) => unreachable!(),
        }
    }

    fn leaf(&mut self, key: Lanes, nk: NK, ty: Type) -> u32 {
        let lanes = key.clone();
        self.add(key, Node { nk, lanes, ty, ops: SmallVec::new(), at: 0, hoist: false })
    }

    /// Builds (or finds) the node producing `lanes`; `None` if impossible.
    fn build(&mut self, lanes: Lanes, depth: u32) -> Option<u32> {
        let f = self.f;
        if let Some(&id) = self.memo.get(&lanes) {
            return Some(id);
        }
        if depth > MAX_DEPTH || self.nodes.len() >= MAX_NODES {
            return None;
        }
        // Param bundle (in order; lanes may mix ints and floats of one width).
        if let Some(lp) = self.lp
            && let Some(&(b, 0)) = lp.param_lane.get(&lanes[0]) {
                let ok = lanes.iter().enumerate().all(|(k, v)| lp.param_lane.get(v) == Some(&(b, k as u8)));
                if ok && lp.bundles[b].len() == lanes.len() {
                    return self.memo.get(&lanes).copied();
                }
            }
        let ty = f.value_type(lanes[0]);
        if !(ty.is_int() || ty.is_float()) || ty.bits() * lanes.len() as u32 != 128 || lanes.iter().any(|&v| f.value_type(v) != ty) {
            return None;
        }
        // Narrow lanes only exist in the AArch64 computed-store graph.
        if ty.bits() < 32 && !self.narrow {
            return None;
        }
        let shape = VecShape::from_lane(ty)?;
        // Reuse an existing same-width packed node directly or via 4-lane shuffle (never narrow).
        if let Some(&(src, lane0)) = self.lane_of.get(&lanes[0]) {
            let src_nd = &self.nodes[src as usize];
            if lanes.len() <= 4 && src_nd.lanes.len() == lanes.len() && src_nd.ty.bits() == ty.bits() {
                let mut mask = [0u8; 4];
                mask[0] = lane0;
                let mut ok = true;
                for (k, &v) in lanes.iter().enumerate().skip(1) {
                    if let Some(&(s, ln)) = self.lane_of.get(&v)
                        && s == src
                    {
                        mask[k] = ln;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    if (0..lanes.len()).all(|k| mask[k] == k as u8) {
                        return Some(src);
                    }
                    return Some(self.add(
                        lanes.clone(),
                        Node {
                            nk: NK::Shuffle { src, mask },
                            lanes,
                            ty,
                            ops: SmallVec::from_slice(&[src]),
                            at: 0,
                            hoist: false,
                        },
                    ));
                }
            }
        }
        // One scalar: splat (or a constant).
        if lanes.iter().all(|&v| v == lanes[0]) {
            let v = lanes[0];
            if self.lane_of.contains_key(&v) {
                return None;
            }
            if let Some((_, bits)) = const_of(f, v) {
                return Some(self.leaf(lanes, NK::Const(crate::fold::vsplat(shape, bits)), ty));
            }
            if let Some(id) = self.try_splat_load_group(v, ty, lanes.clone()) {
                return Some(id);
            }
            return Some(self.leaf(lanes, NK::Splat(v), ty));
        }
        if lanes.iter().all(|&v| const_of(f, v).is_some()) {
            let bits = lanes.iter().enumerate().fold(0u128, |acc, (k, &v)| crate::fold::set_lane(shape, acc, k as u32, const_of(f, v).unwrap().1));
            return Some(self.leaf(lanes, NK::Const(bits), ty));
        }
        // Identity lane extraction `[extractlane v, 0, ..., extractlane v, L-1]` is `v` itself.
        if !lanes.iter().any(|v| self.lane_of.contains_key(v))
            && let Some(&InstData::ExtractLane { shape: es, lane: 0, arg }) = f.value_inst_data(lanes[0])
            && es.lane_bits() == ty.bits()
            && es.lanes() as usize == lanes.len()
        {
            let vec = f.resolve(arg);
            if lanes.iter().enumerate().skip(1).all(|(k, &v)| {
                matches!(
                    f.value_inst_data(v),
                    Some(&InstData::ExtractLane { shape: s, lane, arg: a })
                        if s.lane_bits() == ty.bits() && lane == k as u8 && f.resolve(a) == vec
                )
            }) {
                return Some(self.leaf(lanes, NK::Existing(vec), ty));
            }
        }
        if let Some(id) = self.build_op(&lanes, ty, shape, depth) {
            return Some(id);
        }
        // Gather of available scalars. Narrow computed stores only pack
        // contiguous lanes/leaves, never an arbitrary 16/8-scalar gather.
        if lanes.iter().any(|v| self.lane_of.contains_key(v)) {
            return None;
        }
        if ty.bits() < 32 {
            return None;
        }
        Some(self.leaf(lanes, NK::Gather, ty))
    }

    /// Packs 4 consecutive reused 32-bit loads into one `load.v128` + broadcast `Shuffle`.
    fn try_splat_load_group(&mut self, v: Value, ty: Type, lanes: Lanes) -> Option<u32> {
        if !matches!(ty, Type::F32 | Type::I32) || !self.no_pack.is_empty() && self.no_pack.contains(&v) {
            return None;
        }
        let f = self.f;
        let li = self.local(v)?;
        if self.owner.contains_key(&li) || self.hroots.contains(&li) {
            return None;
        }
        let InstData::Load { ty: lt, flags, addr, offset } = *f.inst(li) else { return None };
        if lt != ty || flags.contains(MemFlags::VOLATILE) {
            return None;
        }
        let (b0, o0) = decompose(f, addr, offset as i64);
        if b0 == Base::Unknown {
            return None;
        }
        let binsts = f.block_insts(self.blk);
        if binsts.len() > 256 {
            return None;
        }
        type SplatLoadCand = (i64, Inst, Value, MemFlags, Value, i32);
        type SplatLoadLane = (Inst, Value, MemFlags, Value, i32);
        // Collect candidate unowned loads of `ty` from `b0` in this block.
        let mut cands: SmallVec<[SplatLoadCand; 8]> = SmallVec::new();
        for &bi in binsts {
            if self.owner.contains_key(&bi) || self.hroots.contains(&bi) {
                continue;
            }
            let InstData::Load { ty: t, flags: fl, addr: a, offset: o } = *f.inst(bi) else { continue };
            if t != ty || fl.contains(MemFlags::VOLATILE) {
                continue;
            }
            let bv = f.first_result(bi);
            if self.lane_of.contains_key(&bv) || (!self.no_pack.is_empty() && self.no_pack.contains(&bv)) {
                continue;
            }
            let (bk, ok) = decompose(f, a, o as i64);
            if bk == b0 && (ok - o0).abs() <= 12 && (ok - o0) % 4 == 0 {
                cands.push((ok, bi, bv, fl, a, o));
            }
        }
        // Prefer lane placement where lane 0 has ALIGN16.
        let mut best: Option<(usize, [SplatLoadLane; 4])> = None;
        for lane in 0..4usize {
            let base_off = o0 - lane as i64 * 4;
            let mut found = [(Inst::INVALID, Value::INVALID, MemFlags::default(), Value::INVALID, 0i32); 4];
            let mut ok = true;
            for (k, slot) in found.iter_mut().enumerate() {
                let want = base_off + k as i64 * 4;
                if let Some(&(_, bi, bv, fl, a, o)) = cands.iter().find(|&&(off, _, _, _, _, _)| off == want) {
                    *slot = (bi, bv, fl, a, o);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || found[lane].0 != li {
                continue;
            }
            let aligned0 = found[0].2.contains(MemFlags::ALIGN16);
            if aligned0 || best.is_none() {
                best = Some((lane, found));
                if aligned0 {
                    break;
                }
            }
        }
        let (lane, found) = best?;
        if self.lane_of.contains_key(&f.resolve(found[0].3)) {
            return None;
        }
        // Require every one of the 4 loaded values to be used >= 2 times in this
        // block so we only pack vectors whose lanes are broadcast/vectorized.
        let mut ucnt = [0u32; 4];
        for &bi in binsts {
            f.for_each_arg(bi, |arg| {
                let r = f.resolve(arg);
                for k in 0..4 {
                    if r == found[k].1 {
                        ucnt[k] += 1;
                    }
                }
            });
        }
        if ucnt.iter().any(|&c| c < 2) {
            return None;
        }
        let align16 = found[0].2.contains(MemFlags::ALIGN16);
        let mut common = found[0].2;
        for item in found.iter().skip(1) {
            common = common.common(item.2);
        }
        let mut vflags = common.widened();
        if align16 {
            vflags = vflags.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16);
        }
        let load_lanes: Lanes = found.iter().map(|x| x.1).collect();
        let loads: SmallVec<[Inst; 4]> = found.iter().map(|x| x.0).collect();
        let load_id = self.leaf(
            load_lanes.clone(),
            NK::Load { flags: vflags, addr: f.resolve(found[0].3), offset: found[0].4, loads: loads.clone() },
            ty,
        );
        for (k, item) in found.iter().enumerate() {
            self.own(item.0, item.1, load_id, k as u8);
        }
        Some(self.add(
            lanes.clone(),
            Node {
                nk: NK::Shuffle { src: load_id, mask: [lane as u8; 4] },
                lanes,
                ty,
                ops: SmallVec::from_slice(&[load_id]),
                at: 0,
                hoist: false,
            },
        ))
    }

    fn build_op(&mut self, lanes: &Lanes, ty: Type, shape: VecShape, depth: u32) -> Option<u32> {
        let f = self.f;
        let insts: SmallVec<[Inst; 4]> = lanes.iter().map(|&v| self.local(v)).collect::<Option<_>>()?;
        if insts.iter().any(|i| self.owner.contains_key(i) || self.hroots.contains(i) || f.num_results(*i) != 1) {
            return None;
        }
        if !self.no_pack.is_empty() && lanes.iter().any(|v| self.no_pack.contains(v)) {
            return None;
        }
        // Distinct instructions.
        for (k, i) in insts.iter().enumerate() {
            if insts[..k].contains(i) {
                return None;
            }
        }
        let d0 = *f.inst(insts[0]);
        if ty.bits() < 32 && !matches!(d0, InstData::Load { .. }) && !is_narrow_slp_op(&d0) {
            return None;
        }
        let cp = self.checkpoint();
        let res = (|| -> Option<u32> {
            match d0 {
                InstData::Unary { op: op @ (UnaryOp::Bitcast | UnaryOp::NonNull), arg, .. } => {
                    let from = f.value_type(arg);
                    if from.bits() != ty.bits() {
                        return None;
                    }
                    let mut args = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => args.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    // Reject raw gather/splat of `args` itself (narrower 64-bit pair unpack is ok).
                    let inner = self.build(args.clone(), depth + 1)?;
                    if matches!(self.nodes[inner as usize].nk, NK::Gather | NK::Splat(_))
                        && self.nodes[inner as usize].lanes == args
                    {
                        return None;
                    }
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, inner, k as u8);
                    }
                    self.memo.insert(lanes.clone(), inner);
                    self.log.push((Some(lanes.clone()), None, None));
                    Some(inner)
                }
                // Little-endian lane unpacking from two 64-bit values (`i64` or
                // `f64` via `bitcast.i64`) or one `i128` value via `trunc` and
                // `ushr`/`sshr`.
                InstData::Unary { op: UnaryOp::Trunc, ty: rt, arg: arg0 }
                    if matches!(rt, Type::I32 | Type::I64) && rt == ty =>
                {
                    let src_ty = f.value_type(arg0);
                    if rt == Type::I32 && src_ty == Type::I64 && insts.len() == 4 {
                        // Lanes: [trunc(w0), trunc(w0 >> 32), trunc(w1), trunc(w1 >> 32)].
                        let match_hi = |i: Inst, expected: Value| -> Option<Inst> {
                            let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg } = *f.inst(i) else { return None };
                            let shi = self.local(f.resolve(arg))?;
                            let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, k] } = *f.inst(shi) else {
                                return None;
                            };
                            (f.resolve(x) == expected && iconst_of(f, k) == Some((Type::I64, 32))).then_some(shi)
                        };
                        let w0 = f.resolve(arg0);
                        let sh0 = match_hi(insts[1], w0)?;
                        let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: arg2 } = *f.inst(insts[2]) else {
                            return None;
                        };
                        if f.value_type(arg2) != Type::I64 {
                            return None;
                        }
                        let w1 = f.resolve(arg2);
                        let sh1 = match_hi(insts[3], w1)?;
                        // If both `i64`s are `bitcast.i64` of `f64` (e.g. SysV ABI
                        // passing a 4xf32 struct in two xmm/f64 registers), build the
                        // `f64x2` bundle directly to avoid int<->FP domain crossings.
                        let mut extra_aux: SmallVec<[Inst; 2]> = SmallVec::new();
                        let words: Lanes = if let (Some(i0), Some(i1)) = (self.local(w0), self.local(w1))
                            && !self.owner.contains_key(&i0)
                            && !self.owner.contains_key(&i1)
                            && let (
                                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f0 },
                                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f1 },
                            ) = (*f.inst(i0), *f.inst(i1))
                            && f.value_type(f0) == Type::F64
                            && f.value_type(f1) == Type::F64
                        {
                            extra_aux.push(i0);
                            if i1 != i0 {
                                extra_aux.push(i1);
                            }
                            SmallVec::from_slice(&[f.resolve(f0), f.resolve(f1)])
                        } else {
                            SmallVec::from_slice(&[w0, w1])
                        };
                        let inner = self.build(words, depth + 1)?;
                        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                            self.own(i, v, inner, k as u8);
                        }
                        self.add_aux(sh0);
                        if sh1 != sh0 {
                            self.add_aux(sh1);
                        }
                        for ai in extra_aux {
                            self.add_aux(ai);
                        }
                        self.memo.insert(lanes.clone(), inner);
                        self.log.push((Some(lanes.clone()), None, None));
                        return Some(inner);
                    }
                    if src_ty == Type::I128 {
                        let w = f.resolve(arg0);
                        let width = u128::from(rt.bits());
                        let mut shifts: SmallVec<[Inst; 3]> = SmallVec::new();
                        for (k, &i) in insts.iter().enumerate().skip(1) {
                            let InstData::Unary { op: UnaryOp::Trunc, ty: t, arg } = *f.inst(i) else { return None };
                            if t != rt {
                                return None;
                            }
                            let shi = self.local(f.resolve(arg))?;
                            let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, sh] } = *f.inst(shi) else {
                                return None;
                            };
                            if f.resolve(x) != w || iconst_of(f, sh) != Some((Type::I128, k as u128 * width)) {
                                return None;
                            }
                            shifts.push(shi);
                        }
                        let id = if let Some(ld) = self.local(w)
                            && !self.owner.contains_key(&ld)
                            && let InstData::Load { ty: Type::I128, flags, addr, offset } = *f.inst(ld)
                            && !flags.contains(MemFlags::VOLATILE)
                            && decompose(f, addr, offset as i64).0 != Base::Unknown
                            && !self.lane_of.contains_key(&f.resolve(addr))
                        {
                            self.add_aux(ld);
                            self.leaf(
                                lanes.clone(),
                                NK::Load {
                                    flags: flags.widened(),
                                    addr: f.resolve(addr),
                                    offset,
                                    loads: SmallVec::from_slice(&[ld]),
                                },
                                ty,
                            )
                        } else if !self.lane_of.contains_key(&w) {
                            self.leaf(lanes.clone(), NK::BitcastI128(w), ty)
                        } else {
                            return None;
                        };
                        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                            self.own(i, v, id, k as u8);
                        }
                        for shi in shifts {
                            self.add_aux(shi);
                        }
                        return Some(id);
                    }
                    None
                }
                InstData::Binary { op, .. } => {
                    vbinary_ok(op, shape, self.x86_64)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VBinary { op, shape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Binary { op: o, args: [x, y] } if o == op => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na, nb]))
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let from = f.value_type(arg);
                    let vshape = crate::vectorize::vunary_shape(op, from, rt)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VUnary { op, shape: vshape, arg: Value::INVALID }) {
                        return None;
                    }
                    let mut a = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => a.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na]))
                }
                // Two horizontal sums: one pairwise add of their vectors.
                InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg } if insts.len() == 2 => {
                    let &InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg: arg1 } = f.inst(insts[1]) else {
                        return None;
                    };
                    let (va, vb) = (f.resolve(arg), f.resolve(arg1));
                    let id = self.leaf(lanes.clone(), NK::PairAdd(va, vb), ty);
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, id, k as u8);
                    }
                    Some(id)
                }
                InstData::Load { ty: lt, flags, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) || lt != ty {
                        return None;
                    }
                    let (b0, o0) = decompose(f, addr, offset as i64);
                    if b0 == Base::Unknown || self.lane_of.contains_key(&f.resolve(addr)) {
                        return None;
                    }
                    let mut common = flags;
                    for (k, &i) in insts.iter().enumerate() {
                        let &InstData::Load { ty: t, flags: fl, addr: a, offset: o } = f.inst(i) else { return None };
                        if t != lt || fl.contains(MemFlags::VOLATILE) {
                            return None;
                        }
                        let (bk, ok) = decompose(f, a, o as i64);
                        if bk != b0 || Some(ok) != o0.checked_add(k as i64 * lt.bytes() as i64) {
                            return None;
                        }
                        common = common.common(fl);
                    }
                    let align16 = flags.contains(MemFlags::ALIGN16);
                    let mut flags = common.widened();
                    if align16 {
                        flags = flags.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16);
                    }
                    let id = self.leaf(
                        lanes.clone(),
                        NK::Load { flags, addr: f.resolve(addr), offset, loads: insts.clone() },
                        ty,
                    );
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, id, k as u8);
                    }
                    Some(id)
                }
                InstData::Select { .. } => {
                    let (mut c, mut a, mut b) = (Lanes::new(), Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Select { cond, args: [x, y] } => {
                                c.push(f.resolve(cond));
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let nc = self.build_mask(c, ty.bits(), depth + 1, false)?;
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[nc, na, nb]))
                }
                _ => None,
            }
        })();
        if res.is_none() {
            self.rollback(cp);
        }
        res
    }

    /// Builds a `V128` all-0s/all-1s lane mask (`lane_bits` in {32, 64}).
    /// `require_bool01` enforces strict `0`/`1` `i8` provenance for bitwise mask combinators (`Band`/`Bor`/`Bxor`/`vbnot`).
    fn build_mask(&mut self, lanes: Lanes, lane_bits: u32, depth: u32, require_bool01: bool) -> Option<u32> {
        let f = self.f;
        let key = (lanes.clone(), lane_bits);
        if let Some(&(id, bool_01)) = self.mask_memo.get(&key) {
            return (!require_bool01 || bool_01).then_some(id);
        }
        if depth > MAX_DEPTH || self.nodes.len() >= MAX_NODES {
            return None;
        }
        let int_ty = match lane_bits {
            32 => Type::I32,
            64 => Type::I64,
            _ => return None,
        };
        let int_shape = VecShape::from_lane(int_ty)?;
        // Uniform scalar condition across all lanes (e.g. `if flag { vec_a } else { vec_b }`).
        if lanes.iter().all(|&v| v == lanes[0]) {
            let v = lanes[0];
            if f.value_type(v) != Type::I8 || self.lane_of.contains_key(&v) {
                return None;
            }
            if let Some((_, k)) = iconst_of(f, v) {
                let bool_01 = k <= 1;
                if require_bool01 && !bool_01 {
                    return None;
                }
                let bits = if k != 0 { u128::MAX } else { 0 };
                return Some(self.add_mask(
                    key,
                    Node { nk: NK::Const(bits), lanes, ty: int_ty, ops: SmallVec::new(), at: 0, hoist: false },
                    bool_01,
                ));
            }
            let bool_01 = crate::instcombine::possible_bits(f, v, 0) <= 1;
            if require_bool01 && !bool_01 {
                return None;
            }
            return Some(self.add_mask(
                key,
                Node { nk: NK::SplatMask(v), lanes, ty: int_ty, ops: SmallVec::new(), at: 0, hoist: false },
                bool_01,
            ));
        }
        // Per-lane constant masks.
        if lanes.iter().all(|&v| iconst_of(f, v).is_some()) {
            let bool_01 = lanes.iter().all(|&v| iconst_of(f, v).is_some_and(|(t, k)| t == Type::I8 && k <= 1));
            if require_bool01 && !bool_01 {
                return None;
            }
            let mask_lane = if lane_bits == 32 { u32::MAX as u128 } else { u64::MAX as u128 };
            let bits = lanes.iter().enumerate().fold(0u128, |acc, (k, &v)| {
                let b = if iconst_of(f, v).unwrap().1 != 0 { mask_lane } else { 0 };
                crate::fold::set_lane(int_shape, acc, k as u32, b)
            });
            return Some(self.add_mask(
                key,
                Node { nk: NK::Const(bits), lanes, ty: int_ty, ops: SmallVec::new(), at: 0, hoist: false },
                bool_01,
            ));
        }
        let insts: SmallVec<[Inst; 4]> = lanes.iter().map(|&v| self.local(v)).collect::<Option<_>>()?;
        if insts
            .iter()
            .any(|i| self.owner.contains_key(i) || self.mask_owner.contains(i) || self.hroots.contains(i) || f.num_results(*i) != 1)
        {
            return None;
        }
        for (k, i) in insts.iter().enumerate() {
            if insts[..k].contains(i) {
                return None;
            }
        }
        let d0 = *f.inst(insts[0]);
        let cp = self.checkpoint();
        let res = (|| -> Option<u32> {
            match d0 {
                InstData::Icmp { cc, args: [x0, _] } => {
                    let cty = f.value_type(x0);
                    if !cty.is_int() || cty.bits() != lane_bits {
                        return None;
                    }
                    let cshape = VecShape::from_lane(cty)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VIcmp { cc, shape: cshape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Icmp { cc: c, args: [x, y] } if c == cc && f.value_type(x) == cty => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    let id = self.add_mask(
                        key.clone(),
                        Node { nk: NK::Op(d0), lanes: lanes.clone(), ty: cty, ops: SmallVec::from_slice(&[na, nb]), at: 0, hoist: false },
                        true,
                    );
                    for &i in &insts {
                        self.own_mask(i);
                    }
                    Some(id)
                }
                InstData::Fcmp { cc, args: [x0, _] } => {
                    let cty = f.value_type(x0);
                    if !cty.is_float() || cty.bits() != lane_bits {
                        return None;
                    }
                    let cshape = VecShape::from_lane(cty)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VFcmp { cc, shape: cshape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Fcmp { cc: c, args: [x, y] } if c == cc && f.value_type(x) == cty => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    let id = self.add_mask(
                        key.clone(),
                        Node { nk: NK::Op(d0), lanes: lanes.clone(), ty: cty, ops: SmallVec::from_slice(&[na, nb]), at: 0, hoist: false },
                        true,
                    );
                    for &i in &insts {
                        self.own_mask(i);
                    }
                    Some(id)
                }
                InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), args: [x0, _] }
                    if f.value_type(x0) == Type::I8 =>
                {
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Binary { op: o, args: [x, y] } if o == op && f.value_type(x) == Type::I8 => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    // `bxor mask, 1` (or `bxor 1, mask`) is bitwise mask inversion
                    // only when `mask` is strictly 0/1 in every lane.
                    if op == BinaryOp::Bxor {
                        let a_one = a.iter().all(|&v| iconst_of(f, v).is_some_and(|(_, k)| k == 1));
                        let b_one = b.iter().all(|&v| iconst_of(f, v).is_some_and(|(_, k)| k == 1));
                        if a_one || b_one {
                            let inner = if a_one { b } else { a };
                            let nm = self.build_mask(inner, lane_bits, depth + 1, true)?;
                            let id = self.add_mask(
                                key.clone(),
                                Node {
                                    nk: NK::Op(InstData::Unary { op: UnaryOp::Bnot, ty: int_ty, arg: Value::INVALID }),
                                    lanes: lanes.clone(),
                                    ty: int_ty,
                                    ops: SmallVec::from_slice(&[nm]),
                                    at: 0,
                                    hoist: false,
                                },
                                true,
                            );
                            for &i in &insts {
                                self.own_mask(i);
                            }
                            return Some(id);
                        }
                    }
                    let na = self.build_mask(a, lane_bits, depth + 1, true)?;
                    let nb = self.build_mask(b, lane_bits, depth + 1, true)?;
                    let id = self.add_mask(
                        key.clone(),
                        Node { nk: NK::Op(d0), lanes: lanes.clone(), ty: int_ty, ops: SmallVec::from_slice(&[na, nb]), at: 0, hoist: false },
                        true,
                    );
                    for &i in &insts {
                        self.own_mask(i);
                    }
                    Some(id)
                }
                _ => None,
            }
        })();
        if res.is_none() {
            self.rollback(cp);
        }
        res
    }

    fn op_node(&mut self, lanes: &Lanes, insts: &[Inst], d0: InstData, ty: Type, ops: &[u32]) -> u32 {
        let id = self.add(
            lanes.clone(),
            Node { nk: NK::Op(d0), lanes: lanes.clone(), ty, ops: ops.iter().copied().collect(), at: 0, hoist: false },
        );
        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
            self.own(i, v, id, k as u8);
        }
        id
    }

    /// Whether `id` represents genuine vector work for a `seed_len`-lane root
    /// (an op/load/param/i128 bitcast, or a narrower 64-bit node unpacked from
    /// 4x32-bit lanes).
    fn is_packed_root(&self, id: u32, seed_len: usize) -> bool {
        match self.nodes[id as usize].nk {
            NK::Op(_) | NK::Load { .. } | NK::Param(_) | NK::BitcastI128(_) | NK::Existing(_) | NK::Shuffle { .. } => true,
            NK::Gather | NK::Splat(_) | NK::Const(_) => self.nodes[id as usize].lanes.len() < seed_len,
            _ => false,
        }
    }

    /// Tries a seed transactionally: `None` (and no trace) unless the root
    /// bundle packs into a real vector computation.
    fn try_root(&mut self, lanes: Lanes) -> Option<u32> {
        let cp = self.checkpoint();
        let seed_len = lanes.len();
        match self.build(lanes, 0) {
            Some(id) if self.is_packed_root(id, seed_len) => Some(id),
            Some(id) if self.lp.is_some() && id as usize >= cp.0 => Some(id),
            Some(id) if (id as usize) < cp.0 => Some(id),
            _ => {
                self.rollback(cp);
                None
            }
        }
    }

    /// Like [`try_root`], but also accepts gather/splat/const roots (used when
    /// combining partial stores that feed a 16-byte `load.v128` to prevent STLF
    /// stalls).
    fn try_root_any(&mut self, lanes: Lanes) -> Option<u32> {
        let cp = self.checkpoint();
        match self.build(lanes, 0) {
            Some(id) => Some(id),
            None => {
                self.rollback(cp);
                None
            }
        }
    }
}

fn vbinary_ok(op: BinaryOp, shape: VecShape, x86_64: bool) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            Imul => shape != VecShape::I64x2,
            // x86-64 lowers 64-bit lane min/max scalarized through the stack;
            // AArch64 NEON lowers them in registers with cmgt/cmhi + bsl.
            Smin | Smax | Umin | Umax => !(x86_64 && shape == VecShape::I64x2),
            Iadd | Isub | Band | Bor | Bxor => true,
            _ => false,
        }
    };
    ok.then_some(())
}

// ------------------------------------------------------------ scheduling

/// A memory effect of the block, for reordering checks.
struct MemOp {
    pos: u32,
    inst: Inst,
    loc: Option<Loc>,
    writes: bool,
    reads: bool,
    /// A synchronizing access (a fence, or an atomic other than a relaxed
    /// load) or a non-call opaque memory op (such as a relaxed atomic load or
    /// `memcpy`): plain accesses must not move across it.
    barrier: bool,
}

fn mem_ops(f: &Function, blk: Block) -> Vec<MemOp> {
    let mut v = Vec::new();
    for (k, &i) in f.block_insts(blk).iter().enumerate() {
        let d = f.inst(i);
        let (loc, reads, writes) = match *d {
            InstData::Load { ty, addr, offset, .. } => (Some(crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64)), true, false),
            InstData::Store { value, addr, offset, .. } => {
                (Some(crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)), false, true)
            }
            _ if d.reads_memory() || d.writes_memory() => (None, d.reads_memory(), d.writes_memory()),
            _ => continue,
        };
        let barrier = d.is_sync_barrier() || (loc.is_none() && !d.is_call());
        v.push(MemOp { pos: k as u32, inst: i, loc, writes, reads, barrier });
    }
    v
}

/// No memory operation strictly between `lo` and `hi` (other than `own`)
/// conflicts with moving an access of `loc` (`write`: a store) across it.
fn no_conflict(mops: &[MemOp], alias: &AliasInfo, lo: u32, hi: u32, loc: &Loc, write: bool, own: &[Inst]) -> bool {
    mops.iter().filter(|m| m.pos > lo && m.pos < hi && !own.contains(&m.inst)).all(|m| {
        // Synchronizing accesses and non-call opaque memory ops cannot be
        // checked with `call_may_touch`: a relaxed atomic or `memcpy` can
        // touch a private stack slot, and a sync barrier orders everything.
        if m.barrier {
            return false;
        }
        if !(m.writes || (write && m.reads)) {
            return true;
        }
        match &m.loc {
            Some(l) => !alias.may_alias(l, loc),
            None => !alias.call_may_touch(loc),
        }
    })
}

/// Cross-checks packed load/store groups pairwise so overlapping groups preserve relative ordering.
fn packed_memory_groups_ordered(g: &Graph, alias: &AliasInfo) -> bool {
    struct Group {
        at: u32,
        write: bool,
        wide: Loc,
        lanes: Vec<(u32, Loc)>,
    }
    let f = g.f;
    let mut groups: Vec<Group> = Vec::new();
    for n in &g.nodes {
        let NK::Load { addr, offset, loads, .. } = &n.nk else { continue };
        if loads.len() < 2 {
            continue;
        }
        let mut lanes = Vec::with_capacity(loads.len());
        for &i in loads {
            let &InstData::Load { ty, addr: a, offset: o, .. } = f.inst(i) else { unreachable!() };
            lanes.push((g.pos[&i], crate::alias::loc(f, a, o as i64, ty.bytes() as u64)));
        }
        groups.push(Group {
            at: n.at,
            write: false,
            wide: crate::alias::loc(f, *addr, i64::from(*offset), 16),
            lanes,
        });
    }
    for r in &g.roots {
        let Root::Store { stores, at, .. } = r else { continue };
        if stores.len() < 2 {
            continue;
        }
        let mut lanes = Vec::with_capacity(stores.len());
        for &i in stores {
            let &InstData::Store { value, addr: a, offset: o, .. } = f.inst(i) else { unreachable!() };
            let sz = f.value_type(value).bytes() as u64;
            lanes.push((g.pos[&i], crate::alias::loc(f, a, o as i64, sz)));
        }
        let &InstData::Store { addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
        groups.push(Group {
            at: *at,
            write: true,
            wide: crate::alias::loc(f, addr, i64::from(offset), 16),
            lanes,
        });
    }
    for (k, a) in groups.iter().enumerate() {
        for b in &groups[k + 1..] {
            if !(a.write || b.write) || !alias.may_alias(&a.wide, &b.wide) {
                continue;
            }
            // At equal positions emission places nodes (loads) before roots
            // (stores).
            let a_before_b = a.at < b.at || (a.at == b.at && !a.write && b.write);
            for &(pa, ref la) in &a.lanes {
                for &(pb, ref lb) in &b.lanes {
                    if alias.may_alias(la, lb) && ((pa < pb) != a_before_b) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Placement and cost check; returns false if the graph cannot be emitted.
fn schedule(g: &mut Graph, alias: &AliasInfo, ext: &[(Value, ExtractAt, SmallVec<[Inst; 2]>)]) -> bool {
    let f = g.f;
    let mops = mem_ops(f, g.blk);
    let lp = g.lp;
    for id in 0..g.nodes.len() {
        let n = g.nodes[id].clone();
        let (at, hoist) = match &n.nk {
            NK::Param(_) => (0, false),
            NK::Const(_) => (0, lp.is_some_and(|l| l.preheader.is_some())),
            NK::Splat(_) | NK::SplatMask(_) | NK::Gather => {
                let mut at = 0;
                let mut all_out = true;
                for &v in &n.lanes {
                    if let Some(i) = g.local(v) {
                        at = at.max(g.pos[&i] + 1);
                    }
                    all_out &= g.outside_loop(v);
                }
                let hoist = all_out && lp.is_some_and(|l| l.preheader.is_some());
                (if hoist { 0 } else { at }, hoist)
            }
            NK::BitcastI128(v) => {
                let at = g.local(*v).map(|i| g.pos[&i] + 1).unwrap_or(0);
                let hoist = g.outside_loop(*v) && lp.is_some_and(|l| l.preheader.is_some());
                (if hoist { 0 } else { at }, hoist)
            }
            NK::Existing(v) => (g.local(*v).map(|i| g.pos[&i] + 1).unwrap_or(0), false),
            NK::PairAdd(a, b) => {
                let at = [*a, *b].iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i] + 1).max().unwrap_or(0);
                (at, false)
            }
            NK::Op(_) => (n.ops.iter().map(|&o| g.nodes[o as usize].at).max().unwrap_or(0), false),
            NK::Shuffle { src, .. } => {
                let s = &g.nodes[*src as usize];
                (s.at, s.hoist)
            }
            NK::Load { addr, offset, loads, .. } => {
                let ps: SmallVec<[u32; 4]> = loads.iter().map(|i| g.pos[i]).collect();
                let lo = *ps.iter().min().unwrap();
                if let Some(ai) = g.local(*addr)
                    && g.pos[&ai] >= lo
                {
                    return false;
                }
                let esz = 16 / loads.len() as i64;
                // Check only crossed writes against each lane's scalar byte range (allows interleaved RMW).
                for (k, &pk) in ps.iter().enumerate() {
                    if pk > lo {
                        let lk = crate::alias::loc(f, *addr, *offset as i64 + k as i64 * esz, esz as u64);
                        if !no_conflict(&mops, alias, lo, pk, &lk, false, loads) {
                            return false;
                        }
                    }
                }
                (lo, false)
            }
        };
        g.nodes[id].at = at;
        g.nodes[id].hoist = hoist;
    }
    // Place at `hi` (not `hi + 1`) because nodes emit before roots at shared positions.
    for r in &mut g.roots {
        if let Root::Store { stores, node, at, .. } = r {
            let ps: SmallVec<[u32; 4]> = stores.iter().map(|i| g.pos[i]).collect();
            let hi = *ps.iter().max().unwrap();
            let &InstData::Store { value, addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
            let esz = f.value_type(value).bytes() as i64;
            // Each scalar store moves down from `ps[k]` to `hi`; check
            // only accesses strictly in `(ps[k], hi]` against that lane.
            for (k, &pk) in ps.iter().enumerate() {
                if pk < hi {
                    let lk = crate::alias::loc(f, addr, offset as i64 + k as i64 * esz, esz as u64);
                    if !no_conflict(&mops, alias, pk, hi, &lk, true, stores) {
                        return false;
                    }
                }
            }
            if g.nodes[*node as usize].at > hi {
                return false;
            }
            *at = hi;
        }
    }
    if !packed_memory_groups_ordered(g, alias) {
        return false;
    }
    // Horizontal and return roots: node must be ready before the root inst.
    for r in &g.roots {
        if let Root::Horizontal { inst, node, .. } | Root::Return { term: inst, node, .. } | Root::InsertChain { inst, node } = r
            && g.nodes[*node as usize].at > g.pos[inst]
        {
            return false;
        }
    }
    // Late placement (keeps vector live ranges short, like the scalar code):
    // an operation goes where the last scalar of its bundle was, but not
    // after a consumer, a root, or a scalar use served by an extract.
    let n = g.nodes.len();
    let mut limit = vec![u32::MAX; n];
    let term = g.pos.len() as u32 - 1;
    for r in &g.roots {
        let (node, lim) = match *r {
            Root::Store { node, at, .. } => (node, at),
            Root::Horizontal { inst, node, .. } => (node, g.pos[&inst]),
            Root::Return { term, node, .. } => (node, g.pos[&term]),
            Root::InsertChain { inst, node } => (node, g.pos[&inst]),
            Root::Latch { node, .. } => (node, term),
        };
        limit[node as usize] = limit[node as usize].min(lim);
    }
    for (v, place, users) in ext {
        if *place != ExtractAt::Node {
            continue;
        }
        let id = g.lane_of[v].0 as usize;
        for u in users {
            if let Some(&p) = g.pos.get(u) {
                limit[id] = limit[id].min(p);
            }
        }
    }
    for id in (0..n).rev() {
        let nd = &g.nodes[id];
        let movable = match nd.nk {
            NK::Op(_) | NK::PairAdd(..) => true,
            NK::Splat(_) | NK::SplatMask(_) | NK::Gather | NK::BitcastI128(_) | NK::Shuffle { .. } => !nd.hoist,
            _ => false,
        };
        if movable {
            let desired = match nd.nk {
                NK::Op(_) => nd.lanes.iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i]).max().unwrap_or(0),
                _ => u32::MAX,
            };
            let late = desired.min(limit[id]).min(term);
            if late > nd.at {
                g.nodes[id].at = late;
            }
        }
        let at = g.nodes[id].at;
        for k in 0..g.nodes[id].ops.len() {
            let o = g.nodes[id].ops[k] as usize;
            limit[o] = limit[o].min(at);
        }
    }
    true
}

/// Users of the given values (all values if `None`).
fn users_of(f: &Function, of: Option<&FxHashMap<Value, (u32, u8)>>) -> FxHashMap<Value, SmallVec<[Inst; 2]>> {
    let mut m: FxHashMap<Value, SmallVec<[Inst; 2]>> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        f.for_each_arg(i, |v| {
            if of.is_none_or(|o| o.contains_key(&v)) {
                let e = m.entry(v).or_default();
                if e.last() != Some(&i) {
                    e.push(i);
                }
            }
        });
    }
    m
}

/// Where scalar uses of a packed value need an extract.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum ExtractAt {
    /// In the graph's block, right after the node.
    Node,
    Header,
    Exit,
}

struct Plan {
    /// (value, block of placement, users to rewrite)
    extracts: Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>,
}

type Ext = Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>;

/// Finds the scalar uses of packed values that survive and where their
/// extract goes, along with the count of auxiliary pack/unpack instructions
/// that become dead.
fn external_uses(g: &Graph, users: &FxHashMap<Value, SmallVec<[Inst; 2]>>, inst_block: &dyn Fn(Inst) -> Block) -> Option<(Ext, usize)> {
    let f = g.f;
    let mut covered: FxHashSet<Inst> = g.owner.keys().copied().collect();
    covered.extend(g.mask_owner.iter().copied());
    let mut latch_term = None;
    for r in &g.roots {
        match r {
            Root::Store { stores, .. } => covered.extend(stores.iter().copied()),
            Root::Horizontal { chain, .. } => {
                covered.extend(chain.iter().copied());
            }
            Root::Latch { .. } => latch_term = f.terminator(g.blk),
            Root::Return { term, .. } => {
                covered.insert(*term);
            }
            Root::InsertChain { inst, .. } => {
                covered.insert(*inst);
            }
        }
    }
    // An auxiliary pack/unpack instruction is covered (and will be DCE'd)
    // iff every user of its result is already covered.
    let mut aux_dead = 0usize;
    if !g.aux.is_empty() {
        loop {
            let mut progress = false;
            for &ai in &g.aux {
                if covered.contains(&ai) {
                    continue;
                }
                let av = f.first_result(ai);
                if users.get(&av).is_none_or(|us| us.iter().all(|u| covered.contains(u))) {
                    covered.insert(ai);
                    aux_dead += 1;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
    }
    // Mask instructions produce scalar `i8` flags that cannot be extracted from
    // `V128` lane masks: require every user of a packed mask to be covered.
    for &mi in &g.mask_owner {
        let mv = f.first_result(mi);
        if users.get(&mv).is_some_and(|us| us.iter().any(|u| !covered.contains(u))) {
            return None;
        }
    }
    let mut extracts = Vec::new();
    let mut vals: Vec<(&Value, &(u32, u8))> = g.lane_of.iter().collect();
    vals.sort_by_key(|(v, _)| v.index());
    for (&v, &(id, _)) in vals {
        let n = &g.nodes[id as usize];
        let mut ext: SmallVec<[Inst; 2]> = SmallVec::new();
        let mut place: Option<ExtractAt> = None;
        for &u in users.get(&v).map(|x| x.as_slice()).unwrap_or(&[]) {
            if covered.contains(&u) {
                continue;
            }
            if Some(u) == latch_term {
                // Covered if `v` only appears at packed latch positions.
                let lp = g.lp.unwrap();
                let InstData::Jump { dest } = *f.inst(u) else { return None };
                let packed: FxHashSet<usize> = lp.bundles.iter().flatten().copied().collect();
                if f.list(dest.args).iter().enumerate().all(|(k, &a)| f.resolve(a) != v || packed.contains(&k)) {
                    continue;
                }
            }
            let ub = inst_block(u);
            let at = if ub == g.blk {
                ExtractAt::Node
            } else if let Some(lp) = g.lp {
                if !matches!(n.nk, NK::Param(_)) {
                    return None;
                }
                if ub == lp.h { ExtractAt::Header } else { ExtractAt::Exit }
            } else {
                ExtractAt::Node
            };
            // One placement per value: the header dominates the body and the exit.
            place = Some(match (place, at) {
                (None, a) => a,
                (Some(a), b) if a == b => a,
                _ => ExtractAt::Header,
            });
            if place == Some(ExtractAt::Header) && !matches!(n.nk, NK::Param(_)) {
                return None;
            }
            ext.push(u);
        }
        if let Some(p) = place {
            extracts.push((v, p, ext));
        }
    }
    Some((extracts, aux_dead))
}

fn vreduce_cost(op: BinaryOp, ty: Type) -> usize {
    match (op, ty) {
        // Strict in-order `((l0 + l1) + l2) + l3` lowers to three scalar adds.
        (BinaryOp::Fadd, Type::F32) => 3,
        (_, Type::F32 | Type::I32) => 2,
        _ => 1,
    }
}

/// Checks that every extract precedes its users and evaluates the cost
/// model.
fn plan_extracts(g: &Graph, extracts: Ext, aux_dead: usize) -> Option<Plan> {
    let mut cost_extract = 0usize;
    for (v, p, users) in &extracts {
        let n = &g.nodes[g.lane_of[v].0 as usize];
        if *p == ExtractAt::Node {
            for u in users {
                if g.pos.get(u).is_some_and(|&q| q < n.at) {
                    return None;
                }
            }
        }
        if *p != ExtractAt::Exit {
            cost_extract += 1;
        }
    }
    // Cost model: instructions in the block (or loop) before and after.
    let saved = g.owner.len()
        + g.mask_owner.len()
        + aux_dead
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, stlf_match, .. } => stores.len() + if *stlf_match { 4 } else { 0 },
                Root::Horizontal { chain, .. } => chain.len(),
                Root::InsertChain { .. } => 1,
                Root::Latch { .. } | Root::Return { .. } => 0,
            })
            .sum::<usize>();
    let mut added = cost_extract;
    for n in &g.nodes {
        if n.hoist {
            continue;
        }
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::Splat(_) | NK::PairAdd(..) | NK::BitcastI128(_) | NK::Shuffle { .. } => 1,
            NK::SplatMask(_) => 3,
            NK::Param(_) | NK::Existing(_) => 0,
            NK::Const(_) => usize::from(g.lp.is_some()),
            NK::Gather => n.lanes.len(),
        };
    }
    added += g
        .roots
        .iter()
        .map(|r| match *r {
            Root::Store { .. } => 1,
            Root::Horizontal { op, shape, .. } => vreduce_cost(op, shape.lane_ty()),
            Root::Return { node, kind, .. } => match kind {
                RetKind::Direct => g.nodes[node as usize].lanes.len(),
                RetKind::Packed64 { .. } => 2,
                RetKind::Packed128 => 1,
            },
            Root::Latch { .. } | Root::InsertChain { .. } => 0,
        })
        .sum::<usize>();
    (saved > added).then_some(Plan { extracts })
}

/// Optimistic cost check before the expensive analyses (use lists, alias
/// info): extracts cost nothing and hoistable leaves are free here.
fn rough_profit(g: &Graph) -> bool {
    let mut aux_est = 0usize;
    if !g.aux.is_empty() {
        let mut seen: FxHashSet<Inst> = FxHashSet::default();
        for &ai in &g.aux {
            if !g.owner.contains_key(&ai) && !g.mask_owner.contains(&ai) && seen.insert(ai) {
                aux_est += 1;
            }
        }
    }
    let saved = g.owner.len()
        + g.mask_owner.len()
        + aux_est
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, stlf_match, .. } => stores.len() + if *stlf_match { 4 } else { 0 },
                Root::Horizontal { chain, .. } => chain.len(),
                Root::InsertChain { .. } => 1,
                Root::Latch { .. } | Root::Return { .. } => 0,
            })
            .sum::<usize>();
    let mut added = g
        .roots
        .iter()
        .map(|r| match *r {
            Root::Store { .. } => 1,
            Root::Horizontal { op, shape, .. } => vreduce_cost(op, shape.lane_ty()),
            Root::Return { node, kind, .. } => match kind {
                RetKind::Direct => g.nodes[node as usize].lanes.len(),
                RetKind::Packed64 { .. } => 2,
                RetKind::Packed128 => 1,
            },
            Root::Latch { .. } | Root::InsertChain { .. } => 0,
        })
        .sum::<usize>();
    for n in &g.nodes {
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::PairAdd(..) | NK::Shuffle { .. } => 1,
            NK::Splat(_) | NK::SplatMask(_) | NK::Gather if n.lanes.iter().all(|&v| g.outside_loop(v)) => 0,
            NK::BitcastI128(v) if g.outside_loop(v) => 0,
            NK::Splat(_) | NK::BitcastI128(_) => 1,
            NK::SplatMask(_) => 3,
            NK::Gather => n.lanes.len(),
            NK::Param(_) | NK::Const(_) | NK::Existing(_) => 0,
        };
    }
    saved > added
}

// ---------------------------------------------------------------- emission

/// Emits the vector code of a scheduled graph.
fn emit(f: &mut Function, blk: Block, lp: Option<&LoopCx>, g: Parts, plan: &Plan, vparams: &[Value]) {
    // (at, seq, inst) insertions into the block; hoisted ones.
    let mut ins: Vec<(u32, u32, Inst)> = Vec::new();
    let mut hoisted: Vec<Inst> = Vec::new();
    let mut seq = 0u32;
    let mut put = |ins: &mut Vec<(u32, u32, Inst)>, hoisted: &mut Vec<Inst>, at: u32, hoist: bool, i: Inst| {
        if hoist {
            hoisted.push(i);
        } else {
            ins.push((at, seq, i));
            seq += 1;
        }
    };
    let nodes = g.nodes;
    let mut vecs: Vec<Value> = Vec::with_capacity(nodes.len());
    for n in &nodes {
        let shape = VecShape::from_lane(n.ty).unwrap();
        let v = match &n.nk {
            NK::Param(b) => vparams[*b],
            NK::Const(bits) => {
                let (i, v) = make_vconst(f, *bits);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Splat(x) => {
                let (i, v) = make1(f, InstData::Splat { shape, arg: *x }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::SplatMask(x) => {
                let (iz, vz) = make1(f, InstData::Iconst { ty: Type::I8, imm: 0 }, Type::I8);
                let (ic, vc) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [*x, vz] }, Type::I8);
                let (ie, ve) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: n.ty, arg: vc }, n.ty);
                let (in_, vn) = make1(f, InstData::Unary { op: UnaryOp::Ineg, ty: n.ty, arg: ve }, n.ty);
                let (is, vs) = make1(f, InstData::Splat { shape, arg: vn }, Type::V128);
                for i in [iz, ic, ie, in_, is] {
                    put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                }
                vs
            }
            NK::Gather => {
                let (i, mut v) = make1(f, InstData::Splat { shape, arg: n.lanes[0] }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                for (k, &x) in n.lanes.iter().enumerate().skip(1) {
                    if x == n.lanes[0] {
                        continue;
                    }
                    let (i, nv) = make1(f, InstData::InsertLane { shape, lane: k as u8, args: [v, x] }, Type::V128);
                    put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                    v = nv;
                }
                v
            }
            NK::Load { flags, addr, offset, .. } => {
                let (i, v) = make1(f, InstData::Load { ty: Type::V128, flags: *flags, addr: *addr, offset: *offset }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
            NK::BitcastI128(x) => {
                let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg: *x }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Existing(v) => *v,
            NK::Shuffle { src, mask } => {
                let v = vecs[*src as usize];
                let lb = (n.ty.bits() / 8) as usize;
                let mut idx = [0u8; 16];
                for k in 0..n.lanes.len() {
                    let base = mask[k] as usize * lb;
                    for b in 0..lb {
                        idx[k * lb + b] = (base + b) as u8;
                    }
                }
                let (i, r) = make1(f, InstData::Shuffle { args: [v, v], idx }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                r
            }
            NK::PairAdd(a, b) => {
                // zip1 = [a0, b0], zip2 = [a1, b1]; the backends fold the
                // three into one pairwise add where they have one.
                let lo: [u8; 16] = std::array::from_fn(|k| if k < 8 { k as u8 } else { 8 + k as u8 });
                let hi: [u8; 16] = std::array::from_fn(|k| if k < 8 { 8 + k as u8 } else { 16 + k as u8 });
                let (i0, z1) = make1(f, InstData::Shuffle { args: [*a, *b], idx: lo }, Type::V128);
                let (i1, z2) = make1(f, InstData::Shuffle { args: [*a, *b], idx: hi }, Type::V128);
                let (i2, v) = make1(f, InstData::VBinary { op: BinaryOp::Fadd, shape, args: [z1, z2] }, Type::V128);
                for i in [i0, i1, i2] {
                    put(&mut ins, &mut hoisted, n.at, false, i);
                }
                v
            }
            NK::Op(d) => {
                let a = |k: usize| vecs[n.ops[k] as usize];
                let d = match *d {
                    InstData::Binary { op, .. } => InstData::VBinary { op, shape, args: [a(0), a(1)] },
                    InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: VecShape::from_lane(rt).unwrap(), arg: a(0) },
                    InstData::Icmp { cc, .. } => InstData::VIcmp { cc, shape, args: [a(0), a(1)] },
                    InstData::Fcmp { cc, .. } => InstData::VFcmp { cc, shape, args: [a(0), a(1)] },
                    InstData::Select { .. } => InstData::VSelect { args: [a(0), a(1), a(2)] },
                    _ => unreachable!(),
                };
                let (i, v) = make1(f, d, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
        };
        vecs.push(v);
    }
    // Roots.
    let mut dead: FxHashSet<Inst> = FxHashSet::default();
    let mut latch_vals: Vec<(usize, Value)> = Vec::new();
    for r in &g.roots {
        match *r {
            Root::Store { ref stores, node, at, .. } => {
                let &InstData::Store { flags, addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
                let flags = if stores.len() > 1 {
                    let align16 = flags.contains(MemFlags::ALIGN16);
                    let mut wf = stores[1..]
                        .iter()
                        .fold(flags, |common, &i| {
                            let &InstData::Store { flags, .. } = f.inst(i) else { unreachable!() };
                            common.common(flags)
                        })
                        .widened();
                    if align16 {
                        wf = wf.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16);
                    }
                    wf
                } else {
                    flags
                };
                let si = f.make_inst(InstData::Store { flags, value: vecs[node as usize], addr, offset }, &[]);
                put(&mut ins, &mut hoisted, at, false, si);
                dead.extend(stores.iter().copied());
            }
            Root::Horizontal { inst, op, shape, node, .. } => {
                let (ri, rv) = make1(f, InstData::VReduce { op, shape, arg: vecs[node as usize] }, shape.lane_ty());
                let at = g.pos[&inst];
                put(&mut ins, &mut hoisted, at, false, ri);
                let r = f.first_result(inst);
                f.replace_uses(r, rv);
            }
            Root::Latch { bundle, node } => latch_vals.push((bundle, vecs[node as usize])),
            Root::Return { term, node, kind } => {
                let v = vecs[node as usize];
                let at = g.pos[&term];
                let mut new_args: SmallVec<[Value; 4]> = SmallVec::new();
                match kind {
                    RetKind::Direct => {
                        let old_args: SmallVec<[Value; 4]> = match *f.inst(term) {
                            InstData::Return { args } => SmallVec::from_slice(f.list(args)),
                            _ => unreachable!(),
                        };
                        for (k, &r) in old_args.iter().enumerate() {
                            let ty = f.value_type(r);
                            let shape = VecShape::from_lane(ty).unwrap();
                            let (ei, ev) = make1(f, InstData::ExtractLane { shape, lane: k as u8, arg: v }, ty);
                            put(&mut ins, &mut hoisted, at, false, ei);
                            new_args.push(ev);
                        }
                    }
                    RetKind::Packed64 { tys } => {
                        for (k, ty) in tys.into_iter().enumerate() {
                            let shape = VecShape::from_lane(ty).unwrap();
                            let (ei, ev) = make1(f, InstData::ExtractLane { shape, lane: k as u8, arg: v }, ty);
                            put(&mut ins, &mut hoisted, at, false, ei);
                            new_args.push(ev);
                        }
                    }
                    RetKind::Packed128 => {
                        let (bi, bv) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I128, arg: v }, Type::I128);
                        put(&mut ins, &mut hoisted, at, false, bi);
                        new_args.push(bv);
                    }
                }
                let l = f.make_list(&new_args);
                if let InstData::Return { args } = f.inst_mut(term) {
                    *args = l;
                }
            }
            Root::InsertChain { inst, node } => {
                let r = f.first_result(inst);
                f.replace_uses(r, vecs[node as usize]);
            }
        }
    }
    // Extracts.
    let mut head_ins: Vec<Inst> = Vec::new();
    let mut exit_ins: Vec<Inst> = Vec::new();
    for (v, place, users) in &plan.extracts {
        let (id, lane) = g.lane_of[v];
        let ty = f.value_type(*v);
        let shape = VecShape::from_lane(ty).unwrap();
        let (ei, ev) = make1(f, InstData::ExtractLane { shape, lane, arg: vecs[id as usize] }, ty);
        match place {
            ExtractAt::Node => put(&mut ins, &mut hoisted, nodes[id as usize].at, false, ei),
            ExtractAt::Header => head_ins.push(ei),
            ExtractAt::Exit => exit_ins.push(ei),
        }
        for &u in users {
            let v = *v;
            f.map_args(u, |x| if x == v { ev } else { x });
        }
    }
    // Rebuild the block.
    ins.sort_by_key(|&(at, s, _)| (at, s));
    let old = std::mem::take(&mut f.blocks[blk.index()].insts);
    let mut out = Vec::with_capacity(old.len() + ins.len());
    let mut k = 0;
    for (p, &i) in old.iter().enumerate() {
        while k < ins.len() && ins[k].0 as usize <= p {
            out.push(ins[k].2);
            k += 1;
        }
        if !dead.contains(&i) {
            out.push(i);
        }
    }
    // Insertions at the very end must precede the terminator; there are none
    // past the last instruction (`at` <= terminator position).
    while k < ins.len() {
        let t = out.pop().unwrap();
        out.push(ins[k].2);
        out.push(t);
        k += 1;
    }
    f.blocks[blk.index()].insts = out;
    let any_h = g.roots.iter().any(|r| matches!(r, Root::Horizontal { .. } | Root::InsertChain { .. }));
    if let Some(lp) = lp {
        if !head_ins.is_empty() {
            let b = &mut f.blocks[lp.h.index()].insts;
            b.splice(0..0, head_ins);
        }
        if !exit_ins.is_empty() {
            let b = &mut f.blocks[lp.exit.index()].insts;
            b.splice(0..0, exit_ins);
        }
        if !hoisted.is_empty() {
            let ph = lp.preheader.unwrap();
            let b = &mut f.blocks[ph.index()].insts;
            let t = b.pop().unwrap();
            b.extend(hoisted);
            b.push(t);
        }
        // Back edge: append the packed values.
        let t = f.terminator(blk).unwrap();
        latch_vals.sort_by_key(|x| x.0);
        let vals: SmallVec<[Value; 8]> = latch_vals.iter().map(|x| x.1).collect();
        let idx = (0..num_edges(f, t)).find(|&e| edge(f, t, e).block == lp.h).unwrap();
        append_edge_args(f, t, idx, &vals);
    } else {
        debug_assert!(hoisted.is_empty());
    }
    if any_h {
        // `replace_uses` left aliases behind.
        resolve_aliases(f);
    }
}

// ------------------------------------------------------------- store & horizontal seeds

/// Packs runs of consecutive stores, packed-struct returns, and straight-line
/// horizontal reductions, block by block.
#[inline]
fn slp_val_op(f: &Function, value: Value) -> Option<(u8, u8)> {
    match f.value_inst_data(f.resolve(value)) {
        Some(InstData::Binary { op, .. }) => Some((0, *op as u8)),
        Some(InstData::Unary { op, .. }) if !matches!(op, UnaryOp::Bitcast | UnaryOp::NonNull) => Some((1, *op as u8)),
        Some(InstData::Select { .. }) => Some((2, 0)),
        _ => None,
    }
}

#[inline]
fn is_slp_store_val(f: &Function, value: Value) -> bool {
    let v = f.resolve(value);
    if slp_val_op(f, v).is_some() {
        return true;
    }
    // Also allow `bitcast.f64(bor/bxor/iadd ...)` for packed 64-bit stores.
    matches!(
        f.value_inst_data(v),
        Some(InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F64, arg })
            if matches!(f.value_inst_data(f.resolve(*arg)), Some(InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, .. }))
    )
}

#[inline]
fn is_narrow_slp_op(d: &InstData) -> bool {
    matches!(
        *d,
        InstData::Binary {
            op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Imul
                | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor
                | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax,
            ..
        } | InstData::Unary { op: UnaryOp::Ineg | UnaryOp::Bnot, .. }
    )
}

#[inline]
fn is_narrow_slp_store_val(f: &Function, value: Value) -> bool {
    f.value_inst_data(f.resolve(value)).is_some_and(is_narrow_slp_op)
}

/// Fast syntactic prefilter for AArch64 contiguous 16-byte narrow (`16xi8`/`8xi16`) store runs.
fn has_narrow_store_group(f: &Function, b: Block) -> bool {
    let mut groups: FxHashMap<(Base, Type), Vec<(i64, Value)>> = FxHashMap::default();
    for &i in f.block_insts(b) {
        let InstData::Store { flags, value, addr, offset } = *f.inst(i) else { continue };
        if flags.contains(MemFlags::VOLATILE) {
            continue;
        }
        let ty = f.value_type(value);
        if !matches!(ty, Type::I8 | Type::I16) || !is_narrow_slp_store_val(f, value) {
            continue;
        }
        let (base, off) = decompose(f, addr, i64::from(offset));
        if base == Base::Unknown {
            continue;
        }
        groups.entry((base, ty)).or_default().push((off, f.resolve(value)));
    }
    for ((_, ty), mut v) in groups {
        let esz = i64::from(ty.bytes());
        let l = (16 / esz) as usize;
        if v.len() < l {
            continue;
        }
        v.sort_by_key(|&(o, _)| o);
        v.dedup_by_key(|x| x.0);
        for group in v.windows(l) {
            if group.windows(2).all(|w| w[0].0.checked_add(esz) == Some(w[1].0)) {
                let lanes: Lanes = group.iter().map(|x| x.1).collect();
                if lanes_same_slp_op(f, &lanes) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn lanes_same_slp_op(f: &Function, lanes: &[Value]) -> bool {
    let Some(&v0) = lanes.first() else { return false };
    let ty0 = f.value_type(v0);
    let Some(o0) = slp_val_op(f, v0) else { return false };
    lanes[1..].iter().all(|&v| f.value_type(v) == ty0 && slp_val_op(f, v) == Some(o0))
}

/// Unpacks LE `lo | (hi << 32)` (or `bitcast.f64`) into two `i32` lanes plus auxiliary insts.
fn unpack_i64_pair(f: &Function, pos: &FxHashMap<Inst, u32>, val: Value) -> Option<([Value; 2], SmallVec<[Inst; 8]>)> {
    let mut aux: SmallVec<[Inst; 8]> = SmallVec::new();
    let mut v64 = f.resolve(val);
    let ty = f.value_type(v64);
    if ty == Type::F64 {
        let bci = f.value_inst(v64).filter(|i| pos.contains_key(i))?;
        let InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F64, arg } = *f.inst(bci) else { return None };
        if f.value_type(arg) != Type::I64 {
            return None;
        }
        aux.push(bci);
        v64 = f.resolve(arg);
    } else if ty != Type::I64 {
        return None;
    }
    let bi = f.value_inst(v64).filter(|i| pos.contains_key(i))?;
    let InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } = *f.inst(bi) else {
        return None;
    };
    aux.push(bi);

    let match_lo32 = |v: Value| -> Option<(Value, SmallVec<[Inst; 2]>)> {
        let vr = f.resolve(v);
        let i = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg } if f.value_type(arg) == Type::I32 => {
                Some((f.resolve(arg), SmallVec::from_slice(&[i])))
            }
            InstData::Binary { op: BinaryOp::Band, args: [x, y] } => {
                let inner = if iconst_of(f, y) == Some((Type::I64, 0xffff_ffff)) {
                    f.resolve(x)
                } else if iconst_of(f, x) == Some((Type::I64, 0xffff_ffff)) {
                    f.resolve(y)
                } else {
                    return None;
                };
                let ei = f.value_inst(inner).filter(|ei| pos.contains_key(ei))?;
                match *f.inst(ei) {
                    InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I64, arg } if f.value_type(arg) == Type::I32 => {
                        Some((f.resolve(arg), SmallVec::from_slice(&[i, ei])))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };
    let match_hi32 = |v: Value| -> Option<(Value, SmallVec<[Inst; 2]>)> {
        let vr = f.resolve(v);
        let shi = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, k] } = *f.inst(shi) else { return None };
        if iconst_of(f, k) != Some((Type::I64, 32)) {
            return None;
        }
        let ei = f.value_inst(f.resolve(x)).filter(|i| pos.contains_key(i))?;
        match *f.inst(ei) {
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I64, arg } if f.value_type(arg) == Type::I32 => {
                Some((f.resolve(arg), SmallVec::from_slice(&[shi, ei])))
            }
            _ => None,
        }
    };

    for (lo_cand, hi_cand) in [(a, b), (b, a)] {
        if let Some((lo, lo_aux)) = match_lo32(lo_cand)
            && let Some((hi, hi_aux)) = match_hi32(hi_cand)
        {
            aux.extend(lo_aux);
            aux.extend(hi_aux);
            return Some(([lo, hi], aux));
        }
    }
    None
}

/// If every `i32` lane in `lanes` is a local `bitcast.i32` of an `f32`, or
/// every `i64` lane is a local `bitcast.i64` of an `f64`, unwraps all of them
/// to the float type and appends the `bitcast` insts to `aux`.
fn unwrap_bitcast_float_lanes(f: &Function, pos: &FxHashMap<Inst, u32>, lanes: &mut Lanes, aux: &mut SmallVec<[Inst; 16]>) {
    let Some(&first) = lanes.first() else { return };
    let (int_ty, float_ty) = match f.value_type(first) {
        Type::I32 => (Type::I32, Type::F32),
        Type::I64 => (Type::I64, Type::F64),
        _ => return,
    };
    let mut unwrapped: SmallVec<[(Value, Inst); 4]> = SmallVec::new();
    for &v in lanes.iter() {
        let Some(i) = f.value_inst(v).filter(|i| pos.contains_key(i)) else { return };
        let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *f.inst(i) else { return };
        if ty != int_ty || f.value_type(arg) != float_ty {
            return;
        }
        unwrapped.push((f.resolve(arg), i));
    }
    for (k, (fv, bci)) in unwrapped.into_iter().enumerate() {
        lanes[k] = fv;
        aux.push(bci);
    }
}

/// Unpacks LE `i128` (`lo64 | (hi64 << 64)`) into 4x32-bit or 2x64-bit lanes.
fn unpack_i128_seed(f: &Function, pos: &FxHashMap<Inst, u32>, val: Value) -> Option<(Lanes, SmallVec<[Inst; 16]>)> {
    let v128 = f.resolve(val);
    if f.value_type(v128) != Type::I128 {
        return None;
    }
    let bi = f.value_inst(v128).filter(|i| pos.contains_key(i))?;
    let InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } = *f.inst(bi) else {
        return None;
    };
    let match_lo64 = |v: Value| -> Option<(Value, Inst)> {
        let vr = f.resolve(v);
        let i = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg } if f.value_type(arg) == Type::I64 => {
                Some((f.resolve(arg), i))
            }
            _ => None,
        }
    };
    let match_hi64 = |v: Value| -> Option<(Value, SmallVec<[Inst; 2]>)> {
        let vr = f.resolve(v);
        let shi = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, k] } = *f.inst(shi) else { return None };
        if iconst_of(f, k) != Some((Type::I128, 64)) {
            return None;
        }
        let ei = f.value_inst(f.resolve(x)).filter(|i| pos.contains_key(i))?;
        match *f.inst(ei) {
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I128, arg } if f.value_type(arg) == Type::I64 => {
                Some((f.resolve(arg), SmallVec::from_slice(&[shi, ei])))
            }
            _ => None,
        }
    };
    for (lo_cand, hi_cand) in [(a, b), (b, a)] {
        if let Some((lo64, lo_aux)) = match_lo64(lo_cand)
            && let Some((hi64, hi_aux)) = match_hi64(hi_cand)
        {
            let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
            aux.push(bi);
            aux.push(lo_aux);
            aux.extend(hi_aux);
            if let Some(([l0, l1], a0)) = unpack_i64_pair(f, pos, lo64)
                && let Some(([l2, l3], a1)) = unpack_i64_pair(f, pos, hi64)
            {
                let mut lanes = SmallVec::from_slice(&[l0, l1, l2, l3]);
                aux.extend(a0);
                aux.extend(a1);
                unwrap_bitcast_float_lanes(f, pos, &mut lanes, &mut aux);
                return Some((lanes, aux));
            }
            if let (Some(i0), Some(i1)) = (
                f.value_inst(lo64).filter(|i| pos.contains_key(i)),
                f.value_inst(hi64).filter(|i| pos.contains_key(i)),
            ) && let (
                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f0 },
                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f1 },
            ) = (*f.inst(i0), *f.inst(i1))
                && f.value_type(f0) == Type::F64
                && f.value_type(f1) == Type::F64
            {
                aux.push(i0);
                aux.push(i1);
                return Some((SmallVec::from_slice(&[f.resolve(f0), f.resolve(f1)]), aux));
            }
            return Some((SmallVec::from_slice(&[lo64, hi64]), aux));
        }
    }
    None
}

/// Unpacks a full `InsertLane` chain (optionally from `Splat`) into ordered 32/64-bit lanes.
fn unpack_v128_seed(
    f: &Function,
    pos: &FxHashMap<Inst, u32>,
    root_inst: Inst,
) -> Option<(Lanes, SmallVec<[Inst; 16]>)> {
    let InstData::InsertLane { shape, lane, args: [base, elem] } = *f.inst(root_inst) else {
        return None;
    };
    if !matches!(shape, VecShape::F32x4 | VecShape::I32x4 | VecShape::F64x2 | VecShape::I64x2) {
        return None;
    }
    let n = shape.lanes() as usize;
    if lane as usize >= n {
        return None;
    }
    let mut lanes: [Option<Value>; 4] = [None; 4];
    lanes[lane as usize] = Some(f.resolve(elem));
    let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
    let mut cur = f.resolve(base);
    let mut steps = 0usize;
    while let Some(i) = f.value_inst(cur).filter(|i| pos.contains_key(i)) {
        steps += 1;
        if steps > 8 {
            return None;
        }
        match *f.inst(i) {
            InstData::InsertLane { shape: sh, lane, args: [b, e] } if sh == shape => {
                let l = lane as usize;
                if l >= n {
                    return None;
                }
                if lanes[l].is_none() {
                    lanes[l] = Some(f.resolve(e));
                }
                aux.push(i);
                cur = f.resolve(b);
                if (0..n).all(|k| lanes[k].is_some()) {
                    let out: Lanes = (0..n).map(|k| lanes[k].unwrap()).collect();
                    return Some((out, aux));
                }
            }
            InstData::Splat { shape: sh, arg } if sh == shape => {
                let a = f.resolve(arg);
                for slot in lanes.iter_mut().take(n) {
                    if slot.is_none() {
                        *slot = Some(a);
                    }
                }
                aux.push(i);
                let out: Lanes = (0..n).map(|k| lanes[k].unwrap()).collect();
                return Some((out, aux));
            }
            _ => return None,
        }
    }
    None
}

struct StoreSeed {
    stores: SmallVec<[Inst; 4]>,
    lanes: Lanes,
    aux: SmallVec<[Inst; 16]>,
    /// True when these stores cover a 16-byte range read by a later `load.v128`
    /// in the same block (combining them avoids a store-to-load forwarding miss).
    stlf_match: bool,
}

#[inline]
fn is_hreduce_op(f: &Function, op: BinaryOp, ty: Type, x86_64: bool, minpos: bool) -> bool {
    let ok = match ty {
        Type::I16 => minpos && op == BinaryOp::Umin,
        Type::F32 | Type::F64 => matches!(op, BinaryOp::Fadd | BinaryOp::Fmin | BinaryOp::Fmax),
        Type::I32 => matches!(op, BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax),
        Type::I64 => {
            op == BinaryOp::Iadd
                || (!x86_64 && matches!(op, BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax))
        }
        _ => false,
    };
    ok && (!f.ptr_32 || VecShape::from_lane(ty).is_some_and(|shape| wasm_simd_ok(&InstData::VReduce { op, shape, arg: Value::INVALID })))
}

/// Matches a 2-lane, 4-lane, or 8x`u16` horizontal reduction (`f32` strictly left-linear).
fn match_hreduce(
    f: &Function,
    pos: &FxHashMap<Inst, u32>,
    uses: &[u32],
    root: Inst,
    x86_64: bool,
    minpos: bool,
) -> Option<(BinaryOp, Lanes, SmallVec<[Inst; 3]>)> {
    let InstData::Binary { op, args: [x, y] } = *f.inst(root) else { return None };
    let ty = f.value_type(x);
    if !is_hreduce_op(f, op, ty, x86_64, minpos) {
        return None;
    }
    let (x, y) = (f.resolve(x), f.resolve(y));
    let local_op = |v: Value| -> Option<(Inst, Value, Value)> {
        let i = f.value_inst(v)?;
        if !pos.contains_key(&i) || uses[v.index()] != 1 {
            return None;
        }
        match *f.inst(i) {
            InstData::Binary { op: o, args: [a, b] } if o == op => Some((i, f.resolve(a), f.resolve(b))),
            _ => None,
        }
    };
    let good_leaves = |lanes: &[Value]| -> bool {
        let t0 = top_op(f, lanes[0]);
        t0.is_some()
            && lanes.iter().enumerate().all(|(k, &v)| {
                f.value_inst(v).is_some_and(|i| pos.contains_key(&i))
                    && top_op(f, v) == t0
                    && !lanes[..k].contains(&v)
            })
    };
    match ty {
        Type::I16 => {
            // PHMINPOSUW admits a bounded eight-leaf unsigned minimum.
            // The SLP graph still proves the loads form a legal full tile.
            let mut lanes = Lanes::new();
            let mut chain = SmallVec::<[Inst; 3]>::from_slice(&[root]);
            let mut todo = SmallVec::<[Value; 8]>::from_slice(&[y, x]);
            while let Some(v) = todo.pop() {
                if let Some((i, a, b)) = local_op(v) {
                    if chain.len() == 7 {
                        return None;
                    }
                    chain.push(i);
                    todo.extend([b, a]);
                } else {
                    if lanes.len() == 8 || !matches!(f.value_inst_data(v), Some(InstData::Load { ty: Type::I16, .. })) {
                        return None;
                    }
                    lanes.push(v);
                }
            }
            (lanes.len() == 8 && good_leaves(&lanes)).then_some((op, lanes, chain))
        }
        Type::F64 | Type::I64 => {
            let lanes = [x, y];
            good_leaves(&lanes).then(|| (op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root])))
        }
        Type::F32 | Type::I32 => {
            // 1. Strict left-linear chain `(((l0 op l1) op l2) op l3)`: valid for both f32 and i32.
            if let Some((i2, x2, l2)) = local_op(x)
                && let Some((i1, l0, l1)) = local_op(x2)
            {
                let lanes = [l0, l1, l2, y];
                if good_leaves(&lanes) {
                    return Some((op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root, i2, i1])));
                }
            }
            if ty == Type::I32 {
                // 2. Balanced tree `(l0 op l1) op (l2 op l3)` (associative integer ops only).
                if let Some((i1, l0, l1)) = local_op(x)
                    && let Some((i2, l2, l3)) = local_op(y)
                {
                    let lanes = [l0, l1, l2, l3];
                    if good_leaves(&lanes) {
                        return Some((op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root, i1, i2])));
                    }
                }
                // 3. Right-linear chain `l0 op (l1 op (l2 op l3))` (associative integer ops only).
                if let Some((i1, l1, y2)) = local_op(y)
                    && let Some((i2, l2, l3)) = local_op(y2)
                {
                    let lanes = [x, l1, l2, l3];
                    if good_leaves(&lanes) {
                        return Some((op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root, i1, i2])));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn slp_stores(f: &mut Function, x86_64: bool, aarch64: bool, minpos: bool, mut touched: Option<&mut SmallVec<[Block; 4]>>) -> bool {
    let is_pack_bin = |v: Value| {
        let v = f.resolve(v);
        let v = match f.value_inst_data(v) {
            Some(InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F64, arg }) => f.resolve(*arg),
            _ => v,
        };
        matches!(f.value_inst_data(v), Some(InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, .. }))
    };
    type CandBlock = (Block, bool /* has_stores */, bool /* has_insert */, bool /* has_hreduce */, bool /* has_ret */);
    let mut cand_blocks: SmallVec<[CandBlock; 8]> = SmallVec::new();
    for &b in &f.layout {
        let mut nstores = 0usize;
        let mut nstores_any = 0usize;
        let mut narrow_i8 = 0usize;
        let mut narrow_i16 = 0usize;
        let mut has_v128_load = false;
        let mut has_store128 = false;
        let mut has_insert = false;
        let mut has_h = false;
        let (ret_direct_fp, ret_packed_cand) = f.terminator(b).map_or((false, false), |t| match *f.inst(t) {
            InstData::Return { args } => {
                let r = f.list(args);
                match r.len() {
                    1 => (false, f.value_type(r[0]) == Type::I128 && is_pack_bin(r[0])),
                    2 => {
                        let direct = f.value_type(r[0]) == Type::F64 && lanes_same_slp_op(f, r);
                        let packed = !direct
                            && matches!(f.value_type(r[0]), Type::I64 | Type::F64)
                            && matches!(f.value_type(r[1]), Type::I64 | Type::F64)
                            && is_pack_bin(r[0])
                            && is_pack_bin(r[1]);
                        (direct, packed)
                    }
                    4 => (f.value_type(r[0]) == Type::F32 && lanes_same_slp_op(f, r), false),
                    _ => (false, false),
                }
            }
            _ => (false, false),
        });
        let mut has_fp_pack_bitcast = false;
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Store { flags, value, .. } if !flags.contains(MemFlags::VOLATILE) => {
                    let ty = f.value_type(value);
                    let bits = ty.bits();
                    if matches!(bits, 32 | 64) {
                        nstores_any += 1;
                        if is_slp_store_val(f, value) {
                            nstores += 1;
                        }
                    } else if bits == 128 && ty == Type::I128 && is_slp_store_val(f, value) {
                        has_store128 = true;
                    } else if aarch64 && matches!(ty, Type::I8 | Type::I16) && is_narrow_slp_store_val(f, value) {
                        if ty == Type::I8 {
                            narrow_i8 += 1;
                        } else if ty == Type::I16 {
                            narrow_i16 += 1;
                        }
                    }
                }
                InstData::Load { ty: Type::V128, .. } => {
                    has_v128_load = true;
                }
                InstData::InsertLane { shape: VecShape::F32x4 | VecShape::I32x4 | VecShape::F64x2 | VecShape::I64x2, .. } =>
                {
                    has_insert = true;
                }
                InstData::Binary { op, args: [x, _] } if !has_h && is_hreduce_op(f, op, f.value_type(x), x86_64, minpos) => {
                    has_h = true;
                }
                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I32 | Type::I64, arg }
                    if ret_packed_cand && !has_fp_pack_bitcast && f.value_type(arg).is_float() =>
                {
                    has_fp_pack_bitcast = true;
                }
                _ => {}
            }
            if (nstores >= 2 || has_store128 || (has_v128_load && nstores_any >= 2))
                && has_insert
                && has_h
                && (!ret_packed_cand || has_fp_pack_bitcast)
            {
                break;
            }
        }
        // Only pay for address decomposition when a block could hold a full
        // 16-byte narrow run.
        let has_narrow = aarch64
            && (narrow_i8 >= 16 || narrow_i16 >= 8)
            && has_narrow_store_group(f, b);
        let has_stores = nstores >= 2 || has_store128 || (has_v128_load && nstores_any >= 2) || has_narrow;
        let has_ret = ret_direct_fp || (ret_packed_cand && has_fp_pack_bitcast);
        if has_stores || has_insert || has_h || has_ret {
            cand_blocks.push((b, has_stores, has_insert, has_h, has_ret));
        }
    }
    if cand_blocks.is_empty() {
        return false;
    }
    let mut alias: Option<AliasInfo> = None;
    let mut changed = false;
    let mut users: Option<FxHashMap<Value, SmallVec<[Inst; 2]>>> = None;
    let mut ucounts: Option<Vec<u32>> = None;
    let mut iblocks: Option<Vec<Block>> = None;
    for (b, has_stores, has_insert, has_h, has_ret) in cand_blocks {
        let mut run_stlf_only = false;
        loop {
            let fr: &Function = f;
            let mut g = Graph::new(fr, b, None, x86_64, aarch64);
            let mut seeds: Vec<StoreSeed> = Vec::new();
            let mut deferred_stlf = false;
            if has_stores {
                // Track 16-byte `load.v128` sites so matching narrower stores can merge on the STLF pass.
                let mut v128_loads: FxHashMap<(Base, i64), SmallVec<[u32; 2]>> = FxHashMap::default();
                for &i in fr.block_insts(b) {
                    if let InstData::Load { ty: Type::V128, addr, offset, .. } = *fr.inst(i) {
                        let (base, off) = decompose(fr, addr, offset as i64);
                        if base != Base::Unknown {
                            v128_loads.entry((base, off)).or_default().push(g.pos[&i]);
                        }
                    }
                }
                let binsts = fr.block_insts(b);
                let feeds_v128_load = |base: Base, base_off: i64, st: &[Inst]| -> bool {
                    let Some(lps) = v128_loads.get(&(base, base_off)) else { return false };
                    let hi = st.iter().map(|s| g.pos[s]).max().unwrap();
                    let Some(&lp) = lps.iter().find(|&&lp| lp > hi) else { return false };
                    for &mid in &binsts[(hi as usize + 1)..(lp as usize)] {
                        match *fr.inst(mid) {
                            InstData::Store { value, addr, offset, .. } => {
                                let (mb, mo) = decompose(fr, addr, offset as i64);
                                let mlen = i64::from(fr.value_type(value).bytes());
                                let disjoint = match (base, mb) {
                                    (Base::Slot(a), Base::Slot(c)) if a != c => true,
                                    (a, c) if a == c && a != Base::Unknown => mo + mlen <= base_off || base_off + 16 <= mo,
                                    _ => false,
                                };
                                if !disjoint {
                                    return false;
                                }
                            }
                            InstData::Call { .. }
                            | InstData::CallIndirect { .. }
                            | InstData::MemOp { .. }
                            | InstData::AtomicStore { .. }
                            | InstData::AtomicRmw { .. }
                            | InstData::AtomicCas { .. }
                            | InstData::Fence { .. } => return false,
                            _ => {}
                        }
                    }
                    true
                };
                // Group 32/64-bit stores by (base, int lane type) and collect `i128` stores.
                let mut gidx: FxHashMap<(Base, Type), usize> = FxHashMap::default();
                let mut groups = Vec::new();
                let mut stores128: Vec<Inst> = Vec::new();
                for &i in fr.block_insts(b) {
                    if let InstData::Store { flags, value, addr, offset } = *fr.inst(i) {
                        let ty = fr.value_type(value);
                        if flags.contains(MemFlags::VOLATILE) {
                            continue;
                        }
                        let (base, off) = decompose(fr, addr, offset as i64);
                        if base == Base::Unknown {
                            continue;
                        }
                        if ty == Type::I128 {
                            if !run_stlf_only && is_slp_store_val(fr, value) {
                                stores128.push(i);
                            }
                            continue;
                        }
                        let narrow_ty = matches!(ty, Type::I8 | Type::I16);
                        if narrow_ty {
                            if !aarch64 || run_stlf_only || !is_narrow_slp_store_val(fr, value) {
                                continue;
                            }
                        } else if !(ty.is_int() || ty.is_float()) || !matches!(ty.bits(), 32 | 64) {
                            continue;
                        }
                        let in_v128_load = !narrow_ty
                            && !v128_loads.is_empty()
                            && v128_loads.iter().any(|(&(lb, lo), lps)| {
                                lb == base && off >= lo && off < lo + 16 && lps.iter().any(|&lp| g.pos[&i] < lp)
                            });
                        if run_stlf_only {
                            if !in_v128_load {
                                continue;
                            }
                        } else if !narrow_ty && !in_v128_load && !is_slp_store_val(fr, value) {
                            continue;
                        }
                        let key = (base, VecShape::from_lane(ty).unwrap().as_int().lane_ty());
                        let k = *gidx.entry(key).or_insert_with(|| {
                            groups.push((key, Vec::new()));
                            groups.len() - 1
                        });
                        groups[k].1.push((off, i));
                    }
                }
                for (key, mut v) in groups {
                    if v.len() < 2 {
                        continue;
                    }
                    let esz = key.1.bytes() as i64;
                    let l = (16 / esz) as usize;
                    let narrow_ty = matches!(key.1, Type::I8 | Type::I16);
                    v.sort_by_key(|&(o, _)| o);
                    v.dedup_by_key(|x| x.0);
                    let mut k = 0;
                    while k + l <= v.len() {
                        if !(0..l).all(|j| Some(v[k + j].0) == v[k].0.checked_add(j as i64 * esz)) {
                            k += 1;
                            continue;
                        }
                        let st: SmallVec<[Inst; 4]> = v[k..k + l].iter().map(|x| x.1).collect();
                        let raw: Lanes = st
                            .iter()
                            .map(|&i| match *fr.inst(i) {
                                InstData::Store { value, .. } => fr.resolve(value),
                                _ => unreachable!(),
                            })
                            .collect();
                        let stlf_match = !narrow_ty && feeds_v128_load(key.0, v[k].0, &st);
                        if run_stlf_only && !stlf_match {
                            k += 1;
                            continue;
                        }
                        // Skip serial prefix-sum scans on AArch64 unless retrying for wide-reload STLF.
                        if aarch64 && !run_stlf_only && g.is_i32_add_chain(&raw) {
                            deferred_stlf |= stlf_match;
                            k += l;
                            continue;
                        }
                        // Unpack two 64-bit stores holding 32-bit pairs into a 4x32 seed.
                        if l == 2
                            && let Some(([l0, l1], a0)) = unpack_i64_pair(fr, &g.pos, raw[0])
                            && let Some(([l2, l3], a1)) = unpack_i64_pair(fr, &g.pos, raw[1])
                        {
                            let mut lanes = SmallVec::from_slice(&[l0, l1, l2, l3]);
                            let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
                            aux.extend(a0);
                            aux.extend(a1);
                            unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                            if lanes_same_slp_op(fr, &lanes) {
                                if !run_stlf_only && stlf_match {
                                    deferred_stlf = true;
                                }
                                seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: run_stlf_only });
                                k += l;
                                continue;
                            }
                            if stlf_match {
                                if run_stlf_only {
                                    seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: true });
                                    k += l;
                                    continue;
                                }
                                deferred_stlf = true;
                            }
                        }
                        // Pass 1: computed-value stores (no STLF cross-subsidy); pass 2: STLF groups.
                        let mut lanes = raw;
                        let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
                        unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                        if lanes_same_slp_op(fr, &lanes) {
                            if !run_stlf_only && stlf_match {
                                deferred_stlf = true;
                            }
                            seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: run_stlf_only });
                            k += l;
                        } else if stlf_match && lanes.iter().all(|&x| fr.value_type(x) == fr.value_type(lanes[0])) {
                            if run_stlf_only {
                                seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: true });
                                k += l;
                            } else {
                                deferred_stlf = true;
                                k += 1;
                            }
                        } else {
                            k += 1;
                        }
                    }
                }
                for si in stores128 {
                    let InstData::Store { value, .. } = *fr.inst(si) else { unreachable!() };
                    if let Some((lanes, aux)) = unpack_i128_seed(fr, &g.pos, value)
                        && lanes_same_slp_op(fr, &lanes)
                    {
                        seeds.push(StoreSeed { stores: SmallVec::from_slice(&[si]), lanes, aux, stlf_match: false });
                    }
                }
                if !seeds.is_empty() {
                    let handed = handed_to_calls(fr, b);
                    if !handed.is_empty() {
                        let pos: FxHashMap<Inst, usize> = fr.block_insts(b).iter().enumerate().map(|(k, &i)| (i, k)).collect();
                        seeds.retain(|s| !passed_to_call(fr, &handed, &pos, &s.stores));
                    }
                }
            }
            let try_insert = has_insert && !run_stlf_only;
            let try_h = has_h && !run_stlf_only;
            let try_ret = has_ret && !run_stlf_only;
            if seeds.is_empty() && !try_insert && !try_h && !try_ret {
                if deferred_stlf {
                    run_stlf_only = true;
                    continue;
                }
                break;
            }
            for s in seeds {
                let seed_len = s.lanes.len();
                let cp = g.checkpoint();
                let built = if s.stlf_match { g.try_root_any(s.lanes) } else { g.try_root(s.lanes) };
                match built {
                    Some(node) if s.stlf_match || g.is_packed_root(node, seed_len) => {
                        for ai in s.aux {
                            g.add_aux(ai);
                        }
                        g.roots.push(Root::Store { stores: s.stores, node, at: 0, stlf_match: s.stlf_match });
                    }
                    _ => g.rollback(cp),
                }
            }
            if try_insert {
                let mut seen_aux: FxHashSet<Inst> = FxHashSet::default();
                for &i in fr.block_insts(b).iter().rev() {
                    if seen_aux.contains(&i) || g.owner.contains_key(&i) {
                        continue;
                    }
                    let Some((mut lanes, mut aux)) = unpack_v128_seed(fr, &g.pos, i) else { continue };
                    unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                    if !lanes_same_slp_op(fr, &lanes) {
                        continue;
                    }
                    let seed_len = lanes.len();
                    let cp = g.checkpoint();
                    match g.try_root(lanes) {
                        Some(node) if g.is_packed_root(node, seed_len) && !g.owner.contains_key(&i) => {
                            for &ai in &aux {
                                seen_aux.insert(ai);
                                g.add_aux(ai);
                            }
                            g.roots.push(Root::InsertChain { inst: i, node });
                        }
                        _ => g.rollback(cp),
                    }
                }
            }
            if try_h {
            let uc = ucounts.get_or_insert_with(|| fr.use_counts());
            let mut tried = 0usize;
            for &i in fr.block_insts(b).iter().rev() {
                if tried >= MAX_HSEEDS {
                    break;
                }
                if g.owner.contains_key(&i) || g.mask_owner.contains(&i) || g.hroots.contains(&i) {
                    continue;
                }
                let Some((op, lanes, chain)) = match_hreduce(fr, &g.pos, uc, i, x86_64, minpos) else { continue };
                if chain.iter().any(|c| g.owner.contains_key(c) || g.hroots.contains(c)) {
                    continue;
                }
                let seed_len = lanes.len();
                let Some(shape) = VecShape::from_lane(fr.value_type(lanes[0])) else { continue };
                tried += 1;
                let cp = g.checkpoint();
                // Only this bounded root was proven to have eight i16 load
                // leaves. Do not enable x86 narrow computed stores/gathers.
                let prior_narrow = g.narrow;
                g.narrow |= shape == VecShape::I16x8;
                let node = g.try_root(lanes);
                g.narrow = prior_narrow;
                match node {
                    Some(node)
                        if g.is_packed_root(node, seed_len)
                            && chain.iter().all(|c| !g.owner.contains_key(c)) =>
                    {
                        g.hroots.extend(chain.iter().copied());
                        g.roots.push(Root::Horizontal { inst: i, chain, op, shape, node });
                    }
                    _ => g.rollback(cp),
                }
            }
        }
            if try_ret
                && let Some(term) = fr.terminator(b)
                && let InstData::Return { args } = *fr.inst(term)
            {
                let rargs: SmallVec<[Value; 4]> = fr.list(args).iter().map(|&v| fr.resolve(v)).collect();
                let mut ret_seed: Option<(Lanes, RetKind, SmallVec<[Inst; 16]>)> = None;
                if rargs.len() == 2
                    && let Some(([l0, l1], a0)) = unpack_i64_pair(fr, &g.pos, rargs[0])
                    && let Some(([l2, l3], a1)) = unpack_i64_pair(fr, &g.pos, rargs[1])
                {
                    let mut lanes = SmallVec::from_slice(&[l0, l1, l2, l3]);
                    let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
                    aux.extend(a0);
                    aux.extend(a1);
                    unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                if lanes_same_slp_op(fr, &lanes) {
                    let tys = [fr.value_type(rargs[0]), fr.value_type(rargs[1])];
                    ret_seed = Some((lanes, RetKind::Packed64 { tys }, aux));
                }
            } else if rargs.len() == 1
                && fr.value_type(rargs[0]) == Type::I128
                && let Some((lanes, aux)) = unpack_i128_seed(fr, &g.pos, rargs[0])
                && lanes_same_slp_op(fr, &lanes)
            {
                ret_seed = Some((lanes, RetKind::Packed128, aux));
            }
            if ret_seed.is_none()
                && ((rargs.len() == 2 && matches!(fr.value_type(rargs[0]), Type::I64 | Type::F64))
                    || (rargs.len() == 4 && matches!(fr.value_type(rargs[0]), Type::I32 | Type::F32)))
                && lanes_same_slp_op(fr, &rargs)
            {
                ret_seed = Some((rargs, RetKind::Direct, SmallVec::new()));
            }
            if let Some((lanes, kind, aux)) = ret_seed
                // Pure integer GPR-to-GPR returns pay cross-domain transfer
                // latency both entering and leaving SIMD; only seed return
                // roots whose lanes are floating-point (already in FP/SIMD).
                && fr.value_type(lanes[0]).is_float()
            {
                let cp = g.checkpoint();
                match g.try_root(lanes) {
                    Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) => {
                        for ai in aux {
                            g.add_aux(ai);
                        }
                        g.roots.push(Root::Return { term, node, kind });
                    }
                    _ => g.rollback(cp),
                }
            }
        }
            if !g.roots.is_empty() && rough_profit(&g) {
                // Use lists and instruction blocks are computed once per function:
                // emission elsewhere only adds users (affecting the cost estimate,
                // never correctness: packed scalars are left in place for DCE).
                let us = users.get_or_insert_with(|| users_of(fr, None));
                let ib_map = iblocks.get_or_insert_with(|| inst_blocks(fr));
                let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
                if let Some((ext, aux_dead)) = external_uses(&g, us, &ib) {
                    let alias_info = alias.get_or_insert_with(|| AliasInfo::compute(fr));
                    if schedule(&mut g, alias_info, &ext)
                        && let Some(plan) = plan_extracts(&g, ext, aux_dead)
                    {
                        let has_hroot = g.roots.iter().any(|r| matches!(r, Root::Horizontal { .. } | Root::InsertChain { .. }));
                        let parts = g.into_parts();
                        emit(f, b, None, parts, &plan, &[]);
                        if has_hroot || deferred_stlf {
                            // Recompute use/block/alias maps when a second pass
                            // runs on this block or when horizontal roots updated
                            // value aliases.
                            users = None;
                            ucounts = None;
                            iblocks = None;
                            alias = None;
                        }
                        if let Some(t) = touched.as_deref_mut()
                            && !t.contains(&b)
                        {
                            t.push(b);
                        }
                        changed = true;
                    }
                }
            }
            if deferred_stlf {
                run_stlf_only = true;
                continue;
            }
            break;
        }
    }
    changed
}

/// True if `seed`'s target object is passed to a later call in the block (avoids x86-64 wide-store -> narrow-load STLF stall).
fn passed_to_call(f: &Function, handed: &FxHashMap<Base, usize>, pos: &FxHashMap<Inst, usize>, seed: &[Inst]) -> bool {
    let InstData::Store { addr, offset, .. } = *f.inst(seed[0]) else { unreachable!() };
    let base = decompose(f, addr, i64::from(offset)).0;
    let Some(&call) = handed.get(&base) else { return false };
    seed.iter().all(|&i| pos[&i] < call)
}

/// For each object handed to a call in `b`, the position of the last such call.
fn handed_to_calls(f: &Function, b: Block) -> FxHashMap<Base, usize> {
    let mut out = FxHashMap::default();
    for (k, &i) in f.block_insts(b).iter().enumerate() {
        if f.inst(i).is_call() {
            for a in f.inst_args(i) {
                if f.value_type(a).is_int() {
                    out.insert(decompose(f, a, 0).0, k);
                }
            }
        }
    }
    out
}

// -------------------------------------------------- division / root seeds

/// Seeds of [`slp_pairs`]: f64 divisions (`sqrt` when `roots`).
fn pair_seed(f: &Function, i: Inst, roots: bool) -> bool {
    match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Fdiv, args: [x, _] } => !roots && f.value_type(x) == Type::F64,
        InstData::Unary { op: UnaryOp::Sqrt, arg, .. } => roots && f.value_type(arg) == Type::F64,
        _ => false,
    }
}

/// Packs pairs of independent `f64` `fdiv`/`fsqrt` trees into `v128` (`fdiv.2d`/`fsqrt.2d`),
/// hoisting lane 2's pure/hazard-free slice before lane 1's users.
pub fn slp_pairs(f: &mut Function) -> bool {
    slp_pairs_inner(f, false)
}

fn slp_pairs_inner(f: &mut Function, x86_64: bool) -> bool {
    let mut changed = false;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        // One scan per block: most have neither.
        let (mut divs, mut roots) = (0u32, 0u32);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Fdiv, .. } => divs += 1,
                InstData::Unary { op: UnaryOp::Sqrt, .. } => roots += 1,
                _ => {}
            }
        }
        if (divs < 2 && roots < 2) || f.block_insts(b).len() > 4096 {
            continue;
        }
        if divs >= 2 {
            changed |= pack_block(f, b, false, x86_64);
        }
        if roots >= 2 {
            changed |= pack_block(f, b, true, x86_64);
        }
    }
    changed
}

/// Transactional wrapper over `slp_pairs_block` (restores block unchanged if nothing packs).
fn pack_block(f: &mut Function, b: Block, roots: bool, x86_64: bool) -> bool {
    let before: Vec<Inst> = f.block_insts(b).to_vec();
    if slp_pairs_block(f, b, roots, x86_64) {
        return true;
    }
    f.blocks[b.index()].insts = before;
    false
}

/// Hoists `c`'s pure/hazard-free slice after `a` to right after `a`; false if dependent or blocked.
fn hoist_slice(f: &mut Function, b: Block, a: Inst, c: Inst) -> bool {
    let insts = f.block_insts(b);
    let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let pa = pos[&a];
    let plain_load = |i: Inst| matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE));
    let barrier = (pa + 1..insts.len()).find(|&p| !f.inst(insts[p]).is_pure() && !plain_load(insts[p])).unwrap_or(insts.len());
    let mut seen: FxHashSet<Inst> = FxHashSet::default();
    let mut work = vec![c];
    let mut moved: Vec<usize> = Vec::new();
    while let Some(i) = work.pop() {
        if !seen.insert(i) {
            continue;
        }
        if i == a || seen.len() > 256 {
            return false;
        }
        let p = pos[&i];
        if p > pa {
            if !(f.inst(i).is_pure() || (plain_load(i) && p < barrier)) || f.inst(i).is_terminator() {
                return false;
            }
            moved.push(p);
        }
        f.for_each_arg(i, |v| {
            if let Some(d) = f.value_inst(f.resolve(v))
                && pos.contains_key(&d)
            {
                work.push(d);
            }
        });
    }
    moved.sort_unstable();
    if moved.iter().enumerate().all(|(k, &p)| p == pa + 1 + k) {
        return true;
    }
    let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
    out.extend_from_slice(&insts[..=pa]);
    out.extend(moved.iter().map(|&p| insts[p]));
    let is_moved: FxHashSet<usize> = moved.iter().copied().collect();
    out.extend(insts.iter().enumerate().skip(pa + 1).filter(|(p, _)| !is_moved.contains(p)).map(|(_, &i)| i));
    f.blocks[b.index()].insts = out;
    true
}

fn slp_pairs_block(f: &mut Function, b: Block, roots: bool, x86_64: bool) -> bool {
    // Pair the seeds in block order: neighbours of the same shape.
    let seeds: Vec<Inst> = f.block_insts(b).iter().copied().filter(|&i| pair_seed(f, i, roots)).collect();
    let similar = |f: &Function, a: Inst, c: Inst| {
        let (mut x, mut y): (SmallVec<[Value; 2]>, SmallVec<[Value; 2]>) = (SmallVec::new(), SmallVec::new());
        f.for_each_arg(a, |v| x.push(f.resolve(v)));
        f.for_each_arg(c, |v| y.push(f.resolve(v)));
        x.len() == y.len()
            && x.iter().zip(&y).all(|(&p, &q)| {
                p == q || (const_of(f, p).is_some() && const_of(f, q).is_some()) || (f.value_inst(p).is_some() && top_op(f, p) == top_op(f, q))
            })
    };
    let mut pairs: Vec<(Inst, Inst)> = Vec::new();
    let mut k = 0;
    while k + 1 < seeds.len() && pairs.len() < 64 {
        let (a, c) = (seeds[k], seeds[k + 1]);
        if similar(f, a, c) && hoist_slice(f, b, a, c) {
            pairs.push((a, c));
            k += 2;
        } else {
            k += 1;
        }
    }
    if pairs.is_empty() {
        return false;
    }
    let fr: &Function = f;
    // Operations whose scalars are needed elsewhere stay scalar (their
    // bundle is gathered): rebuild until none is left.
    let mut no_pack: FxHashSet<Value> = FxHashSet::default();
    let mut round = 0;
    let (mut g, users) = loop {
        let mut g = Graph::new(fr, b, None, x86_64, false);
        g.no_pack = no_pack.clone();
        let mut tops: FxHashSet<u32> = FxHashSet::default();
        for &(a, c) in &pairs {
            if g.owner.contains_key(&a) || g.owner.contains_key(&c) {
                continue;
            }
            let lanes: Lanes = SmallVec::from_slice(&[fr.first_result(a), fr.first_result(c)]);
            let cp = g.checkpoint();
            match g.try_root(lanes) {
                Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_)) => {
                    tops.insert(node);
                }
                _ => g.rollback(cp),
            }
        }
        if tops.is_empty() || !rough_profit(&g) {
            return false;
        }
        let users = users_of(fr, Some(&g.lane_of));
        let mut grew = false;
        for (v, &(id, _)) in &g.lane_of {
            if tops.contains(&id) || !matches!(g.nodes[id as usize].nk, NK::Op(_)) {
                continue;
            }
            if users.get(v).is_some_and(|us| us.iter().any(|u| !g.owner.contains_key(u))) {
                for &l in &g.nodes[id as usize].lanes {
                    grew |= no_pack.insert(l);
                }
            }
        }
        round += 1;
        if !grew {
            break (g, users);
        }
        if round > 4 {
            return false;
        }
    };
    let ib_map = inst_blocks(fr);
    let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
    let Some((ext, aux_dead)) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext, aux_dead) else {
        return false;
    };
    let parts = g.into_parts();
    emit(f, b, None, parts, &plan, &[]);
    true
}

// -------------------------------------------------------------- loop seeds

fn slp_loops(f: &mut Function, x86_64: bool) -> bool {
    let loops = crate::vectorize::two_block_loops(f);
    if loops.is_empty() {
        return false;
    }
    let has_fp_bitcast = f.layout_insts().any(|(_, i)| {
        matches!(f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty, .. } if matches!(ty, Type::F32 | Type::F64))
    });
    let mut changed = has_fp_bitcast && retype_float_params(f, &loops);
    let has_vector_bitcast = f.layout_insts().any(|(_, i)| {
        matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } if f.value_type(arg) == Type::I128)
    });
    changed |= has_vector_bitcast && retype_vector_params(f, &loops);
    for (h, b) in loops {
        if f.block_params(h).len() >= 2 && slp_loop(f, h, b, x86_64) {
            changed = true;
            crate::dce::dce(f);
        }
    }
    changed
}

/// Runs [`carry_lanes`] over two-block loops (post-`dce` so dead scalar SLP uses are gone).
pub fn run_carry_lanes(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    let mut changed = false;
    for (h, b) in crate::vectorize::two_block_loops(f) {
        changed |= carry_lanes(f, h, b);
    }
    changed
}

/// Promotes scalar loop-carried lane splats (`extractlane` -> header param -> `splat`)
/// into carried vector params or broadcasts, avoiding per-trip GPR<->SIMD moves.
/// Runs post-`dce` ([`run_carry_lanes`]); params with any other live use stay scalar.
fn carry_lanes(f: &mut Function, h: Block, b: Block) -> bool {
    if f.block_params(h).len() < 2 || f.entry_block() == Some(h) {
        return false;
    }
    let Some(latch) = f.terminator(b) else { return false };
    if !matches!(f.inst(latch), InstData::Jump { dest } if dest.block == h) {
        return false;
    }
    let back: Vec<Value> = f.list(edge(f, latch, 0).args).to_vec();
    // The integer bits of a float (`bitcast`), or `v` itself.
    let bits = |f: &Function, v: Value| match f.value_inst_data(v) {
        Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) => f.resolve(arg),
        _ => v,
    };
    let in_loop = |f: &Function, v: Value| {
        matches!(f.value_inst(v), Some(i) if [h, b].iter().any(|&x| f.block_insts(x).contains(&i)))
    };
    // A splat in `b` of header parameter `k`, which the back edge feeds with
    // lane `lane` of `src`: (splat, parameter, k, src, lane, shape). Cheap
    // structural filter before counting uses over the whole function.
    let mut raw: Vec<(Inst, Value, usize, Value, u8, VecShape)> = Vec::new();
    for &i in f.block_insts(b) {
        let InstData::Splat { shape, arg } = *f.inst(i) else { continue };
        let v = f.resolve(arg);
        // A bitcast shares the parameter's bits; it may also have other uses.
        let p = match f.value_inst_data(v) {
            Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) => f.resolve(arg),
            _ => v,
        };
        let ValueDef::Param(block, k) = f.value_def(p) else { continue };
        if block != h || k as usize >= back.len() {
            continue;
        }
        let Some(&InstData::ExtractLane { shape: es, lane, arg: src }) = f.value_inst_data(bits(f, f.resolve(back[k as usize])))
        else {
            continue;
        };
        let src = f.resolve(src);
        if es == shape && shape.bits() == 128 && in_loop(f, src) {
            raw.push((i, p, k as usize, src, lane, shape));
        }
    }
    if raw.len() < 2 {
        return false;
    }
    // The parameter feeds this splat and nothing else.
    let uses = use_counts(f);
    let mut cands: Vec<(Inst, usize, Value, u8, VecShape)> = Vec::new();
    for (i, p, k, src, lane, shape) in raw {
        if uses[p.index()] == 1 {
            cands.push((i, k, src, lane, shape));
        }
    }
    if cands.len() < 2 {
        return false;
    }
    // Each candidate adds a vector parameter; a loop with many carried
    // scalars should not spill them all into vector registers.
    const MAX_CARRIED_LANES: usize = 8;
    cands.truncate(MAX_CARRIED_LANES);
    let preds: Vec<Block> = analyses(f).cfg.preds(h).to_vec();
    let mut entry: SmallVec<[(Block, Inst, usize); 2]> = SmallVec::new();
    for p in preds {
        if p == b {
            continue;
        }
        let Some(t) = f.terminator(p) else { return false };
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                if !matches!(f.inst(t), InstData::Jump { .. }) || f.invoking_call(p).is_some() {
                    return false;
                }
                entry.push((p, t, e));
            }
        }
    }
    if entry.is_empty() {
        return false;
    }
    // Byte indices of a broadcast of `lane`.
    let broadcast = |lane: u8, shape: VecShape| -> [u8; 16] {
        let n = (shape.lane_bits() / 8) as u8;
        std::array::from_fn(|j| lane * n + (j as u8 % n))
    };
    /// A new vector parameter.
    struct Feed {
        /// What the back edge feeds it: a broadcast the trip computes, or
        /// the vector whose lanes are broadcast from the parameter.
        back: Value,
        /// The shape its entry value is packed with, and the (lane,
        /// parameter) of each entry value it packs.
        shape: VecShape,
        parts: Vec<(u8, usize)>,
        /// Whether a carried lane of `back` may join this parameter. A
        /// parameter that replaces a splat with an existing broadcast is the
        /// broadcast itself, so it cannot carry another lane.
        joinable: bool,
    }
    let mut feeds: Vec<Feed> = Vec::new();
    // (splat, parameter, `None` for the parameter itself or the indices of
    // its broadcast of the lane).
    let mut puts: Vec<(Inst, usize, Option<[u8; 16]>)> = Vec::new();
    for &(i, k, src, lane, shape) in &cands {
        let idx = broadcast(lane, shape);
        let existing = [h, b].iter().flat_map(|&x| f.block_insts(x)).find_map(|&s| match *f.inst(s) {
            InstData::Shuffle { args: [x, _], idx: m } if m == idx && f.resolve(x) == src => Some(f.first_result(s)),
            _ => None,
        });
        let (g, bc) = match existing {
            Some(v) => {
                feeds.push(Feed { back: v, shape, parts: vec![(lane, k)], joinable: false });
                (feeds.len() - 1, None)
            }
            None => {
                // Lanes of one width pack side by side, be they float or
                // integer; each lane at most once.
                let g = match feeds.iter().position(|e| {
                    e.joinable
                        && e.back == src
                        && e.shape.lane_bits() == shape.lane_bits()
                        && !e.parts.iter().any(|&(l, _)| l == lane)
                }) {
                    Some(g) => {
                        feeds[g].parts.push((lane, k));
                        g
                    }
                    None => {
                        feeds.push(Feed { back: src, shape, parts: vec![(lane, k)], joinable: true });
                        feeds.len() - 1
                    }
                };
                (g, Some(idx))
            }
        };
        puts.push((i, g, bc));
    }
    let qs: Vec<Value> = feeds.iter().map(|_| f.append_block_param(h, Type::V128)).collect();
    for (p, t, e) in entry {
        let init: Vec<Value> = f.list(edge(f, t, e).args).to_vec();
        let mut ins: Vec<Inst> = Vec::new();
        let vals: Vec<Value> = feeds
            .iter()
            .map(|e| {
                let (shape, parts) = (e.shape, &e.parts);
                let ty = shape.lane_ty();
                let x = as_type(f, &mut ins, f.resolve(init[parts[0].1]), ty);
                let (i0, mut v) = make1(f, InstData::Splat { shape, arg: x }, Type::V128);
                ins.push(i0);
                for &(lane, k) in &parts[1..] {
                    let x = as_type(f, &mut ins, f.resolve(init[k]), ty);
                    let (i1, v1) = make1(f, InstData::InsertLane { shape, lane, args: [v, x] }, Type::V128);
                    ins.push(i1);
                    v = v1;
                }
                v
            })
            .collect();
        let at = f.end_insert_pos(p);
        f.blocks[p.index()].insts.splice(at..at, ins);
        append_edge_args(f, t, e, &vals);
    }
    let backs: Vec<Value> = feeds.iter().map(|e| e.back).collect();
    append_edge_args(f, latch, 0, &backs);
    let mut removed: Vec<Inst> = Vec::new();
    for (i, g, bc) in puts {
        match bc {
            None => {
                f.replace_uses(f.first_result(i), qs[g]);
                removed.push(i);
            }
            Some(idx) => *f.inst_mut(i) = InstData::Shuffle { args: [qs[g], qs[g]], idx },
        }
    }
    f.blocks[b.index()].insts.retain(|i| !removed.contains(i));
    resolve_aliases(f);
    true
}

/// Retypes loop-carried int header params only used via `bitcast` to one float type into float params.
fn retype_float_params(f: &mut Function, loops: &[(Block, Block)]) -> bool {
    // Candidate params -> float type they are bitcast to (None: no use yet).
    let mut cand: FxHashMap<Value, Option<Type>> = FxHashMap::default();
    for &(h, _) in loops {
        for &p in f.block_params(h) {
            if matches!(f.value_type(p), Type::I32 | Type::I64) {
                cand.insert(p, None);
            }
        }
    }
    if cand.is_empty() {
        return false;
    }
    let float_of = |t: Type| if t == Type::I32 { Type::F32 } else { Type::F64 };
    let mut bad: FxHashSet<Value> = FxHashSet::default();
    let mut casts: Vec<(Value, Value)> = Vec::new();
    for (_, i) in f.layout_insts() {
        let d = f.inst(i);
        if let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *d
            && let Some(e) = cand.get_mut(&arg)
            && ty == float_of(f.value_type(arg))
        {
            *e = Some(ty);
            casts.push((arg, f.first_result(i)));
            continue;
        }
        if d.is_terminator() {
            // Branch args are checked per edge below; other operands
            // (conditions, switch selectors, returned values) disqualify.
            let mut other: SmallVec<[Value; 4]> = SmallVec::new();
            match *d {
                InstData::Brif { cond, .. } => other.push(cond),
                InstData::Switch { arg, .. } => other.push(arg),
                InstData::Return { args } => other.extend(f.list(args).iter().copied()),
                _ => {}
            }
            for v in other {
                if cand.contains_key(&v) {
                    bad.insert(v);
                }
            }
            continue;
        }
        f.for_each_arg(i, |v| {
            if cand.contains_key(&v) {
                bad.insert(v);
            }
        });
    }
    // Incoming values, edge by edge.
    let mut edges: FxHashMap<Block, Vec<(Inst, usize)>> = FxHashMap::default();
    let headers: FxHashSet<Block> = loops.iter().map(|x| x.0).collect();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if headers.contains(&bc.block) {
                    edges.entry(bc.block).or_default().push((t, e));
                }
                for (pos, &a) in f.list(bc.args).iter().enumerate() {
                    // A candidate passed to anything but its own position.
                    if cand.contains_key(&a) && f.block_params(bc.block).get(pos) != Some(&a) {
                        bad.insert(a);
                    }
                }
            }
        }
    }
    let mut changed = false;
    let mut dead_casts: FxHashSet<Inst> = FxHashSet::default();
    for &(h, _) in loops {
        let params: Vec<Value> = f.block_params(h).to_vec();
        for (k, &p) in params.iter().enumerate() {
            let Some(&Some(fty)) = cand.get(&p) else { continue };
            if bad.contains(&p) {
                continue;
            }
            let Some(es) = edges.get(&h) else { continue };
            let ok = es.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                a == p
                    || iconst_of(f, a).is_some()
                    || matches!(f.value_inst_data(a), Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) if f.value_type(arg) == fty)
            });
            if !ok {
                continue;
            }
            // New float param at `k`; keep `p`'s int type so stale aliases stay well-typed.
            let np = f.make_value(fty, ValueDef::Param(h, k as u16));
            f.blocks[h.index()].params[k] = np;
            let es = es.clone();
            for (t, e) in es {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                let na = if a == p {
                    np
                } else if let Some((_, bits)) = iconst_of(f, a) {
                    let pb = f.layout.iter().copied().find(|&b| f.terminator(b) == Some(t)).unwrap();
                    let (ci, cv) = make_const(f, fty, bits).unwrap();
                    let at = f.end_insert_pos(pb);
                    f.blocks[pb.index()].insts.insert(at, ci);
                    cv
                } else {
                    let &InstData::Unary { arg, .. } = f.value_inst_data(a).unwrap() else { unreachable!() };
                    f.resolve(arg)
                };
                let bc = edge(f, t, e);
                let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
                args[k] = na;
                let l = f.make_list(&args);
                edge_mut(f, t, e).args = l;
            }
            for &(src, r) in &casts {
                if src == p {
                    dead_casts.insert(f.value_inst(r).unwrap());
                    f.replace_uses(r, np);
                }
            }
            changed = true;
        }
    }
    if !dead_casts.is_empty() {
        // The casts read the old integer param: drop them (their results
        // are aliased to the float one).
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            f.blocks[b.index()].insts.retain(|i| !dead_casts.contains(i));
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Retypes loop-carried `i128` header params updated as vectors into `v128` params.
fn retype_vector_params(f: &mut Function, loops: &[(Block, Block)]) -> bool {
    let vector_of = |f: &Function, v: Value| match f.value_inst_data(v) {
        Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) if f.value_type(arg) == Type::V128 => Some(f.resolve(arg)),
        _ => None,
    };
    let mut changed = false;
    for &(h, b) in loops {
        for k in 0..f.block_params(h).len() {
            let p = f.block_params(h)[k];
            if f.value_type(p) != Type::I128 {
                continue;
            }
            let cast_of_p = |f: &Function, i: Inst| matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } if f.resolve(arg) == p);
            if ![h, b].iter().any(|&x| f.block_insts(x).iter().any(|&i| cast_of_p(f, i))) {
                continue;
            }
            // Every edge into the header: (source block, terminator, edge).
            let mut edges: Vec<(Block, Inst, usize)> = Vec::new();
            for &src in &f.layout {
                if let Some(t) = f.terminator(src) {
                    for e in 0..num_edges(f, t) {
                        if edge(f, t, e).block == h {
                            edges.push((src, t, e));
                        }
                    }
                }
            }
            let incoming = |f: &Function, t: Inst, e: usize| f.resolve(f.list(edge(f, t, e).args)[k]);
            if !edges.iter().all(|&(src, t, e)| {
                let a = incoming(f, t, e);
                (src != b && src != h) || a == p || vector_of(f, a).is_some()
            }) {
                continue;
            }
            resolve_aliases(f);
            let np = f.make_value(Type::V128, ValueDef::Param(h, k as u16));
            f.blocks[h.index()].params[k] = np;
            for (src, t, e) in edges {
                let a = incoming(f, t, e);
                let na = if a == p {
                    np
                } else if let Some(x) = vector_of(f, a) {
                    x
                } else {
                    let (ci, cv) = match iconst_of(f, a) {
                        Some((_, bits)) => make_vconst(f, bits),
                        None => make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg: a }, Type::V128),
                    };
                    let at = f.end_insert_pos(src);
                    f.blocks[src.index()].insts.insert(at, ci);
                    cv
                };
                let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(edge(f, t, e).args));
                args[k] = na;
                let l = f.make_list(&args);
                edge_mut(f, t, e).args = l;
            }
            for bi in 0..f.layout.len() {
                let x = f.layout[bi];
                let mut insts = std::mem::take(&mut f.blocks[x.index()].insts);
                // The vector uses read the param itself.
                insts.retain(|&i| {
                    let cast = cast_of_p(f, i);
                    if cast {
                        f.replace_uses(f.first_result(i), np);
                    }
                    !cast
                });
                // The others read it as an integer again, from the first one on.
                let reads = |f: &Function, i: Inst| {
                    let mut found = false;
                    f.for_each_arg(i, |v| found |= v == p);
                    found
                };
                if let Some(first) = insts.iter().position(|&i| reads(f, i)) {
                    let (ci, cv) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I128, arg: np }, Type::I128);
                    for &i in &insts[first..] {
                        f.map_args(i, |v| if v == p { cv } else { v });
                    }
                    insts.insert(first, ci);
                }
                f.blocks[x.index()].insts = insts;
            }
            changed = true;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Lane width and kind of a param for bundling.
fn lane_bits(ty: Type) -> Option<u32> {
    ((ty.is_int() || ty.is_float()) && matches!(ty.bits(), 32 | 64)).then(|| ty.bits())
}

/// Opcode of `v` with `bitcast`/`nonnull` looked through.
fn top_op(f: &Function, mut v: Value) -> Option<(std::mem::Discriminant<InstData>, Option<BinaryOp>, Option<UnaryOp>)> {
    for _ in 0..4 {
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::NonNull, arg, .. } => v = arg,
            ref d => {
                let (b, u) = match *d {
                    InstData::Binary { op, .. } => (Some(op), None),
                    InstData::Unary { op, .. } => (None, Some(op)),
                    _ => (None, None),
                };
                return Some((std::mem::discriminant(d), b, u));
            }
        }
    }
    None
}

fn slp_loop(f: &mut Function, h: Block, b: Block, x86_64: bool) -> bool {
    if !f.block_params(b).is_empty() {
        return false;
    }
    let Some(bt) = f.terminator(b) else { return false };
    let InstData::Jump { dest: latch } = *f.inst(bt) else { return false };
    if latch.block != h {
        return false;
    }
    let Some(ht) = f.terminator(h) else { return false };
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { return false };
    let exit = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => else_dest,
        (false, true) => then_dest,
        _ => return false,
    };
    if exit.block == h || !exit.args.is_empty() {
        return false;
    }
    // Candidate bundles: consecutive params of one lane width whose back-edge
    // values have the same top opcode.
    let params: Vec<Value> = f.block_params(h).to_vec();
    let largs: Vec<Value> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut cands: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let mut k = 0;
    while k < params.len() {
        let Some(w) = lane_bits(f.value_type(params[k])) else {
            k += 1;
            continue;
        };
        let l = (128 / w) as usize;
        if k + l > params.len() {
            break;
        }
        // `p + c` in every lane (counters, pointer inductions): their
        // scalar uses (compares, addresses) would all need extracts.
        let induction = |j: usize| match f.value_inst_data(largs[k + j]) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                let p = params[k + j];
                (f.resolve(x) == p && const_of(f, y).is_some()) || (f.resolve(y) == p && const_of(f, x).is_some())
            }
            _ => false,
        };
        let ok = (0..l).all(|j| {
            let p = params[k + j];
            lane_bits(f.value_type(p)) == Some(w) && largs[k + j] != p
        }) && !(0..l).all(induction) && {
            let t0 = top_op(f, largs[k]);
            t0.is_some() && (1..l).all(|j| top_op(f, largs[k + j]) == t0)
        };
        if ok {
            cands.push((k..k + l).collect());
            k += l;
        } else {
            k += 1;
        }
    }
    if cands.is_empty() {
        return false;
    }
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    if cfg.preds(exit.block) != [h] {
        return false;
    }
    let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|&p| p != b).collect();
    let preheader = (outside.len() == 1)
        .then(|| outside[0])
        .filter(|&p| f.terminator(p).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. })));
    let mut in_loop: FxHashSet<Inst> = FxHashSet::default();
    for blk in [h, b] {
        in_loop.extend(f.block_insts(blk).iter().copied());
    }
    let fr: &Function = f;
    // Shrink the set of bundles until every back-edge value packs.
    let mut bundles = cands;
    let mut tried: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let (parts, lp) = loop {
        if bundles.is_empty() {
            return false;
        }
        let mut param_lane = FxHashMap::default();
        for (bi, bd) in bundles.iter().enumerate() {
            for (j, &pi) in bd.iter().enumerate() {
                param_lane.insert(params[pi], (bi, j as u8));
            }
        }
        let lp = LoopCx { h, exit: exit.block, preheader, bundles: bundles.clone(), param_lane, in_loop: in_loop.clone() };
        let mut g = Graph::new(fr, b, Some(&lp), x86_64, false);
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| params[pi]).collect();
            let ty = fr.value_type(lanes[0]);
            // Lanes may mix ints and floats of one width: use lane 0's type.
            let id = g.leaf(lanes.clone(), NK::Param(bi), ty);
            for (j, &v) in lanes.iter().enumerate() {
                g.lane_of.insert(v, (id, j as u8));
            }
        }
        let mut failed = None;
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| largs[pi]).collect();
            if lanes.iter().any(|&v| fr.value_type(v) != fr.value_type(lanes[0])) {
                failed = Some(bi);
                break;
            }
            match g.try_root(lanes) {
                Some(node) => g.roots.push(Root::Latch { bundle: bi, node }),
                None => {
                    failed = Some(bi);
                    break;
                }
            }
        }
        match failed {
            Some(bi) => {
                let bd = bundles.remove(bi);
                tried.push(bd);
            }
            None => {
                // Params left out (a greedy scan can pair `[z, vx]` and
                // `[vy, vz]`, both failing, and never try `[vx, vy]`): try
                // new consecutive bundles among them.
                let mut fresh: Vec<SmallVec<[usize; 4]>> = Vec::new();
                let mut k = 0;
                while k < params.len() {
                    let free = |p: usize| !bundles.iter().any(|b| b.contains(&p)) && !fresh.iter().any(|b| b.contains(&p));
                    let Some(w) = lane_bits(fr.value_type(params[k])) else {
                        k += 1;
                        continue;
                    };
                    let l = (128 / w) as usize;
                    let cand: SmallVec<[usize; 4]> = (k..k + l).collect();
                    let ok = k + l <= params.len()
                        && cand.iter().all(|&p| free(p) && lane_bits(fr.value_type(params[p])) == Some(w) && largs[p] != params[p])
                        && !tried.contains(&cand)
                        && {
                            let t0 = top_op(fr, largs[k]);
                            t0.is_some() && cand.iter().all(|&p| top_op(fr, largs[p]) == t0)
                        };
                    if ok {
                        fresh.push(cand);
                        k += l;
                    } else {
                        k += 1;
                    }
                }
                if !fresh.is_empty() {
                    tried.extend(fresh.iter().cloned());
                    bundles.extend(fresh);
                    continue;
                }
                let parts = g.into_parts();
                break (parts, lp);
            }
        }
    };
    let mut g = Graph::from_parts(fr, b, Some(&lp), x86_64, parts);
    // Param bundles whose lanes have mixed types: the node type is lane 0's;
    // extracts use each value's own type (same width).
    // Horizontal seeds: op(a, b) with [a, b] packing.
    let mut tried = 0;
    let binsts: Vec<Inst> = fr.block_insts(b).to_vec();
    for &i in &binsts {
        if tried >= MAX_HSEEDS {
            break;
        }
        let InstData::Binary { op, args: [x, y] } = *fr.inst(i) else { continue };
        let ty = fr.value_type(x);
        let ok = match ty {
            Type::F64 => matches!(op, BinaryOp::Fadd | BinaryOp::Fmin | BinaryOp::Fmax),
            Type::I64 => {
                op == BinaryOp::Iadd
                    || (!x86_64 && matches!(op, BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax))
            }
            _ => false,
        };
        let ok = ok
            && (!fr.ptr_32
                || VecShape::from_lane(ty).is_some_and(|shape| {
                    wasm_simd_ok(&InstData::VReduce { op, shape, arg: Value::INVALID })
                }));
        if !ok || g.owner.contains_key(&i) {
            continue;
        }
        let (x, y) = (fr.resolve(x), fr.resolve(y));
        if x == y || top_op(fr, x).is_none() || top_op(fr, x) != top_op(fr, y) {
            continue;
        }
        let Some(shape) = VecShape::from_lane(ty) else { continue };
        tried += 1;
        let cp = g.checkpoint();
        match g.try_root(SmallVec::from_slice(&[x, y])) {
            Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) && !g.owner.contains_key(&i) => {
                g.hroots.insert(i);
                g.roots.push(Root::Horizontal { inst: i, chain: SmallVec::from_slice(&[i]), op, shape, node })
            }
            _ => g.rollback(cp),
        }
    }
    if !rough_profit(&g) {
        return false;
    }
    let users = users_of(fr, Some(&g.lane_of));
    let ib = |i: Inst| {
        if in_loop.contains(&i) {
            if fr.block_insts(b).contains(&i) { b } else { h }
        } else {
            exit.block
        }
    };
    let Some((ext, aux_dead)) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext, aux_dead) else { return false };
    // Exit extracts need the exit block to dominate the outside uses: the
    // exit's only predecessor is the header, and outside uses of header
    // params are dominated by the header, hence by the exit.
    let nb = lp.bundles.len();
    let parts = g.into_parts();
    // New vector params, fed on every entry edge with the packed init values.
    let vparams: Vec<Value> = (0..nb).map(|_| f.append_block_param(h, Type::V128)).collect();
    let mut entry_edges: Vec<(Block, Inst, usize)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p).unwrap();
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entry_edges.push((p, t, e));
            }
        }
    }
    for (pb, t, e) in entry_edges {
        let init: Vec<Value> = f.list(edge(f, t, e).args).to_vec();
        let mut new_insts: Vec<Inst> = Vec::new();
        let mut vals: Vec<Value> = Vec::new();
        for bd in &lp.bundles {
            let ty = f.value_type(params[bd[0]]);
            let shape = VecShape::from_lane(ty).unwrap();
            let x0 = f.resolve(init[bd[0]]);
            let x0 = as_type(f, &mut new_insts, x0, ty);
            let (i0, mut v) = make1(f, InstData::Splat { shape, arg: x0 }, Type::V128);
            new_insts.push(i0);
            for (j, &pi) in bd.iter().enumerate().skip(1) {
                let x = f.resolve(init[pi]);
                let x = as_type(f, &mut new_insts, x, ty);
                let (ii, nv) = make1(f, InstData::InsertLane { shape, lane: j as u8, args: [v, x] }, Type::V128);
                new_insts.push(ii);
                v = nv;
            }
            vals.push(v);
        }
        let end = f.end_insert_pos(pb);
        let tail = &f.blocks[pb.index()].insts[end..];
        let after_call = f.invoking_call(pb).is_some()
            && lp.bundles.iter().flatten().any(|&pi| {
                matches!(f.values[f.resolve(init[pi]).index()].def, ValueDef::Result(x, _) if tail.contains(&x))
            });
        let at = if after_call { f.blocks[pb.index()].insts.len() - 1 } else { end };
        f.blocks[pb.index()].insts.splice(at..at, new_insts);
        append_edge_args(f, t, e, &vals);
    }
    emit(f, b, Some(&lp), parts, &plan, &vparams);
    true
}

/// `v` reinterpreted as `ty` (same width).
fn as_type(f: &mut Function, out: &mut Vec<Inst>, v: Value, ty: Type) -> Value {
    if f.value_type(v) == ty {
        return v;
    }
    let (i, r) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: v }, ty);
    out.push(i);
    r
}

#[cfg(test)]
mod tests {
    use crate::OptLevel::{O2, O3};
    use crate::test_util::{body, check_buf_kernel, interp_check, opt_target, parse, run_pass_fn, text};
    use forge_interp::{Interpreter, Val};
    use forge_ir::{BinaryOp, Block, Function, InstData, MemFlags, Module, Type, UnaryOp, VecShape, verify::verify_module};

    const NOTRAP: (&str, &str) = ("notrap ", "notrap ");

    fn count_insts(f: &Function, pred: impl Fn(&InstData) -> bool) -> usize {
        f.layout_insts().filter(|&(_, i)| pred(f.inst(i))).count()
    }

    fn v128_loads(f: &Function) -> usize {
        count_insts(f, |d| matches!(*d, InstData::Load { ty: Type::V128, .. }))
    }

    fn v128_stores(f: &Function) -> usize {
        count_insts(f, |d| matches!(*d, InstData::Store { value, .. } if f.value_type(value) == Type::V128))
    }

    fn run_slp_target(src: &str, x86_64: bool, aarch64: bool) -> (Module, Module, bool) {
        let orig = parse(src);
        let mut m = orig.clone();
        m.decls.x86_64 = x86_64;
        m.decls.aarch64 = aarch64;
        let decls = m.decls.clone();
        let cx = crate::PassCtx { decls: &decls, level: O2, attrs: None };
        let mut changed = false;
        for f in m.bodies.iter_mut().flatten() {
            changed |= crate::run_pass("slp", f, &cx);
            crate::run_pass("dce", f, &cx);
        }
        verify_module(&m).unwrap_or_else(|e| panic!("after slp: {e}\n{m}"));
        (orig, m, changed)
    }

    fn run_slp_o3(src: &str, name: &str) -> (Module, Module, bool) {
        let orig = parse(src);
        let mut m = orig.clone();
        let id = m.decls.func_by_name(name).unwrap();
        let decls = m.decls.clone();
        let cx = crate::PassCtx { decls: &decls, level: O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        let changed = crate::run_pass("slp", f, &cx);
        crate::run_pass("dce", f, &cx);
        verify_module(&m).unwrap_or_else(|e| panic!("after slp: {e}\n{m}"));
        (orig, m, changed)
    }

    fn strict_dot_loop() -> String {
        let mut src = String::from(
            "block1(i: i64, p0: f64, p1: f64, p2: f64, p3: f64):\n  keep = icmp ult i, n\n  brif keep, block2, block3\nblock2:\n  a0 = iadd aa, i\n  b0 = iadd bb, i\n",
        );
        for lane in 0..4 {
            let off = if lane == 0 { String::new() } else { format!("+{}", lane * 8) };
            src.push_str(&format!(
                "  x{lane} = load.f64 notrap a0{off}\n  y{lane} = load.f64 notrap b0{off}\n  m{lane} = fmul x{lane}, y{lane}\n  r{lane} = fadd p{lane}, m{lane}\n"
            ));
        }
        src.push_str(
            "  step = iconst.i64 32\n  j = iadd i, step\n  jump block1(j, r0, r1, r2, r3)\nblock3:\n  s01 = fadd p0, p1\n  s23 = fadd p2, p3\n  sum = fadd s01, s23\n",
        );
        src
    }

    fn narrow_offsets(lanes: usize, esz: i64) -> Vec<i64> {
        (0..lanes).map(|k| k as i64 * esz).collect()
    }

    fn narrow_stores_fn(
        name: &str,
        ty: &str,
        op: &str,
        load_step: i64,
        store_offsets: &[i64],
        flags: (&str, &str),
        noalias: bool,
    ) -> String {
        let suffix = |off: i64| match off {
            0 => String::new(),
            o if o > 0 => format!("+{o}"),
            o => format!("{o}"),
        };
        let mut s = format!("func @{name}(i64, i64, i64) export {{\n");
        if noalias {
            s.push_str("  noalias_args 0 1 2\n");
        }
        s.push_str("block0(a: i64, b: i64, d: i64):\n");
        for (k, &so) in store_offsets.iter().enumerate() {
            let lo = k as i64 * load_step;
            let fl = if k == 0 { flags.0 } else { flags.1 };
            s.push_str(&format!("  l{k} = load.{ty} {fl}a{}\n", suffix(lo)));
            s.push_str(&format!("  r{k} = load.{ty} {fl}b{}\n", suffix(lo)));
            s.push_str(&format!("  s{k} = {op} l{k}, r{k}\n"));
            s.push_str(&format!("  store {fl}s{k}, d{}\n", suffix(so)));
        }
        s.push_str("  return\n}\n");
        s
    }

    fn bytes_u64(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn bytes_f32(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn bytes_f64(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    // ---- 1. Strict AVX2 float dot products ----

    #[test]
    fn strict_float_dots_avx2_tail_constants_and_nested_nan() {
        // 1. 4-accumulator strict f64 dot packs only with AVX2 and uses zero vconst without splats.
        let base = format!(
            "func @dot(i64, i64, i64) -> f64 export target_features \"avx2\" {{\nblock0(a: i64, b: i64, n: i64):\n  z = fconst.f64 0x0000000000000000\n  off = iconst.i64 0\n  aa = iadd a, n\n  bb = iadd b, n\n  jump block1(off, z, z, z, z)\n{}  return sum\n}}\n",
            strict_dot_loop()
        );
        for enabled in [false, true] {
            let s = if enabled { base.clone() } else { base.replace(" target_features \"avx2\"", "") };
            let (_, m, _) = run_slp_target(&s, true, false);
            let f = body(&m, "dot");
            for op in [BinaryOp::Fadd, BinaryOp::Fmul] {
                assert_eq!(count_insts(f, |d| matches!(*d, InstData::VBinary { op: o, shape: VecShape::F64x4, .. } if o == op)) > 0, enabled, "{f}");
            }
            if enabled {
                assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { .. } | InstData::InsertLane { .. })), 0, "{f}");
                assert!(count_insts(f, |d| matches!(d, InstData::Vconst { bits: [0, 0] })) > 0, "{f}");
            }
        }

        // 2. Horizontal reduction stays after scalar tail under pressure gate; reordered/escaped trees extract instead.
        let tail_src = format!(
            "func @dot(i64, i64, i64) -> f64 export target_features \"avx2\" {{\nblock0(aa: i64, bb: i64, n: i64):\n  z = fconst.f64 0x0000000000000000\n  off = iconst.i64 0\n  jump block1(off, z, z, z, z)\n{}  return sum\n}}\n",
            strict_dot_loop().replace(
                "block3:\n  s01",
                "block3:\n  jump block4(off)\nblock4(t: i64):\n  tail_more = icmp ult t, n\n  brif tail_more, block5, block6\nblock5:\n  one = iconst.i64 1\n  next = iadd t, one\n  jump block4(next)\nblock6:\n  s01",
            )
        );
        let pack = |src: &str, reduce_at_root: bool| {
            let mut m = parse(src);
            assert!(super::pack_strict_dot_loop(m.bodies[0].as_mut().unwrap(), Block::new(1), Block::new(2), reduce_at_root));
            verify_module(&m).unwrap();
            m
        };
        let packed = pack(&tail_src, true);
        let f = body(&packed, "dot");
        let reds: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, .. })).map(|(b, _)| b).collect();
        assert_eq!(reds, [Block::new(6), Block::new(6)], "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::ExtractLane { shape: VecShape::F64x4, .. })), 0, "{f}");
        assert!(count_insts(body(&pack(&tail_src, false), "dot"), |d| matches!(d, InstData::ExtractLane { shape: VecShape::F64x4, .. })) > 0);

        // Single 4-lane group stays below pressure gate; 3 groups meet pressure gate.
        let mut low = parse(&tail_src);
        assert!(super::pack_strict_dots(low.bodies[0].as_mut().unwrap(), true));
        assert!(count_insts(body(&low, "dot"), |d| matches!(d, InstData::ExtractLane { shape: VecShape::F64x4, .. })) > 0);
        let extra_params: String = (4..12).map(|j| format!(", p{j}: f64")).collect();
        let updates: String = (4..12).map(|j| format!("  r{j} = fadd p{j}, m{}\n", j % 4)).collect();
        let extra_args: String = (4..12).map(|j| format!(", r{j}")).collect();
        let high_src = tail_src
            .replace("off, z, z, z, z)", &format!("off, z, z, z, z{})", ", z".repeat(8)))
            .replace("p3: f64)", &format!("p3: f64{extra_params})"))
            .replace("  step =", &format!("{updates}  step ="))
            .replace("j, r0, r1, r2, r3)", &format!("j, r0, r1, r2, r3{extra_args})"))
            .replace(
                "  return sum",
                "  s45 = fadd p4, p5\n  s67 = fadd p6, p7\n  sum2 = fadd s45, s67\n  s89 = fadd p8, p9\n  s1011 = fadd p10, p11\n  sum3 = fadd s89, s1011\n  t01 = fadd sum, sum2\n  t012 = fadd t01, sum3\n  return t012",
            );
        let mut high = parse(&high_src);
        assert!(super::pack_strict_dots(high.bodies[0].as_mut().unwrap(), true));
        verify_module(&high).unwrap();
        let hf = body(&high, "dot");
        let hreds: Vec<_> = hf.layout_insts().filter(|&(_, i)| matches!(hf.inst(i), InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, .. })).map(|(b, _)| b).collect();
        assert_eq!(hreds, [Block::new(6); 6], "{hf}");
        assert_eq!(count_insts(hf, |d| matches!(d, InstData::ExtractLane { shape: VecShape::F64x4, .. })), 0);
        for changed in [
            tail_src.replace("fadd p0, p1", "fadd p1, p0"),
            tail_src.replace("fadd p0, p1", "fadd p0, p2").replace("fadd p2, p3", "fadd p1, p3"),
            tail_src.replace("return sum", "extra = fadd sum, p1\n  return extra"),
            tail_src.replace("return sum", "extra = fadd sum, s01\n  return extra"),
        ] {
            assert!(count_insts(body(&pack(&changed, true), "dot"), |d| matches!(d, InstData::ExtractLane { shape: VecShape::F64x4, .. })) > 0);
        }

        // 3. Constant initializers preserve -0.0 and NaN payload bits on zero-trip path.
        let csrc = format!(
            "func @dot(i64, i64, i64) -> f64 export target_features \"avx2\" {{\nblock0(a: i64, b: i64, n: i64):\n  off = iconst.i64 0\n  z = fconst.f64 0x0000000000000000\n  nz = fconst.f64 0x8000000000000000\n  q = fconst.f64 0x7ff8000000001234\n  one = fconst.f64 0x3ff0000000000000\n  aa = iadd a, n\n  bb = iadd b, n\n  jump block1(off, z, nz, q, one)\n{}  return sum\n}}\n",
            strict_dot_loop()
        );
        let (oc, mc, _) = run_slp_target(&csrc, true, false);
        let cf = body(&mc, "dot");
        let consts: Vec<_> = cf.layout_insts().filter_map(|(_, i)| match *cf.inst(i) { InstData::Vconst { bits } => Some(bits), _ => None }).collect();
        assert!(consts.contains(&[0, 0x8000_0000_0000_0000]) && consts.contains(&[0x7ff8_0000_0000_1234, 0x3ff0_0000_0000_0000]));
        assert_eq!(count_insts(cf, |d| matches!(d, InstData::Splat { .. } | InstData::InsertLane { .. })), 0);
        interp_check(&oc, &mc, "dot", &[vec![Val::i64(0), Val::i64(0), Val::i64(0)]]);

        // 4. Nested strict dots preserve NaN and signed zero.
        let mut nsrc = String::from(
            "func @dot(f64, f64, f64, f64) -> f64 export target_features \"avx2\" {\n  ss0 = slot 128 align 8\nblock0(a: f64, b: f64, c: f64, d: f64):\n  aa = stack_addr ss0\n  bb = stack_addr ss0+64\n  unit = fconst.f64 0x3ff0000000000000\n  z = fconst.f64 0x8000000000000000\n  off = iconst.i64 0\n  n = iconst.i64 64\n  one = iconst.i64 1\n  two = iconst.i64 2\n",
        );
        for k in 0..8 {
            let v = ["a", "b", "c", "d"][k % 4];
            let off = if k == 0 { String::new() } else { format!("+{}", k * 8) };
            nsrc.push_str(&format!("  store {v}, aa{off}\n  store unit, bb{off}\n"));
        }
        nsrc.push_str("  jump block4(off, z)\nblock4(row: i64, total: f64):\n  jump block1(off, z, z, z, z)\n");
        nsrc += &strict_dot_loop();
        nsrc.push_str("  result = fadd total, sum\n  next = iadd row, one\n  more = icmp ult next, two\n  brif more, block4(next, result), block5\nblock5:\n  return result\n}\n");
        let (on, mn, _) = run_slp_target(&nsrc, true, false);
        assert!(count_insts(body(&mn, "dot"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x4, .. })) > 0);
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let cases: Vec<Vec<Val>> = [[-0.0; 4], [1.0, nan, 2.0, -0.0], [1e30, -1e30, 2.0, 3.0]]
            .into_iter()
            .map(|arr| arr.into_iter().map(Val::f64).collect())
            .collect();
        interp_check(&on, &mn, "dot", &cases);
    }

    #[test]
    fn strict_dots_across_the_scalar_tail_keep_every_value() {
        let source = |direct: bool| {
            let join = |n: usize, item: &dyn Fn(usize) -> String| (0..n).map(item).collect::<Vec<_>>().join(", ");
            let mut s = String::from(
                "func @dot3(i64, i64, i64, i64) -> f64, f64, f64 export target_features \"avx2\" {\nblock0(a: i64, b: i64, c: i64, n: i64):\n  off = iconst.i64 0\n  z = fconst.f64 0x8000000000000000\n  mask = iconst.i64 -32\n  m = band n, mask\n  jump block1(off, z, z, z)\nblock1(first: i64, u0: f64, u1: f64, u2: f64):\n  jump block2(off, first, u0, z, z, z, u1, z, z, z, u2, z, z, z)\n",
            );
            s += &format!("block2(i: i64, row: i64, {}):\n", join(12, &|k| format!("p{k}: f64")));
            s += "  keep = icmp ult i, m\n  brif keep, block3, block4\nblock3:\n  a0 = iadd a, i\n  b0 = iadd b, i\n  c0 = iadd c, i\n";
            for l in 0..4 {
                for (x, base) in [("x", "a0"), ("y", "b0"), ("w", "c0")] {
                    s += &format!("  {x}{l} = load.f64 notrap {base}+{}\n", 8 * l);
                }
            }
            for k in 0..12 {
                let (x, y) = [("x", "y"), ("x", "w"), ("y", "w")][k / 4];
                s += &format!("  m{k} = fmul {x}{l}, {y}{l}\n  s{k} = fadd p{k}, m{k}\n", l = k % 4);
            }
            s += &format!("  step = iconst.i64 32\n  j = iadd i, step\n  jump block2(j, row, {})\n", join(12, &|k| format!("s{k}")));
            s += "block4:\n  jump block5(m, z, z, z)\nblock5(t: i64, q0: f64, q1: f64, q2: f64):\n  more = icmp ult t, n\n  brif more, block6, block7\nblock6:\n  at = iadd a, t\n  bt = iadd b, t\n  ct = iadd c, t\n  xt = load.f64 notrap at\n  yt = load.f64 notrap bt\n  wt = load.f64 notrap ct\n  h0 = fmul xt, yt\n  h1 = fmul xt, wt\n  h2 = fmul yt, wt\n  o0 = fadd q0, h0\n  o1 = fadd q1, h1\n  o2 = fadd q2, h2\n  eight = iconst.i64 8\n  tn = iadd t, eight\n  jump block5(tn, o0, o1, o2)\nblock7:\n";
            for g in 0..3 {
                let k = 4 * g;
                s += &format!("  lo{g} = fadd p{k}, p{}\n  hi{g} = fadd p{}, p{}\n  d{g} = fadd lo{g}, hi{g}\n  r{g} = fadd d{g}, q{g}\n", k + 1, k + 2, k + 3);
            }
            let latch = if direct { "block2(off, next, r0, z, z, z, r1, z, z, z, r2, z, z, z)" } else { "block1(next, r0, r1, r2)" };
            s + &format!("  one = iconst.i64 1\n  next = iadd row, one\n  two = iconst.i64 2\n  again = icmp ult next, two\n  brif again, {latch}, block8\nblock8:\n  return r0, r1, r2\n}}\n")
        };
        const INPUT: [f64; 7] = [0.1, -0.7, 1.3, 1e3 / 7.0, -1.9, 0.3, 11.7];
        let mut cases: Vec<[Vec<f64>; 3]> = Vec::new();
        for len in 0..=13 {
            let finite = [0, 3, 5].map(|s| (0..len).map(|k| INPUT[(k + s) % 7]).collect::<Vec<_>>());
            for pos in 0..len {
                for (arg, x) in [(0, f64::NAN), (1, f64::INFINITY)] {
                    let mut case = finite.clone();
                    case[arg][pos] = x;
                    cases.push(case);
                }
            }
            cases.push(finite);
            cases.push([-0.0, 1.0, 1.0].map(|x| vec![x; len]));
        }
        let run = |m: &Module, case: &[Vec<f64>; 3]| {
            let mut it = Interpreter::new(m);
            let mut args = Vec::new();
            for xs in case {
                let p = it.mem.malloc(8 * xs.len() as u64).unwrap();
                for (k, x) in xs.iter().enumerate() {
                    it.mem.write_uint(p + 8 * k as u64, 8, x.to_bits().into()).unwrap();
                }
                args.push(Val::ptr(p));
            }
            args.push(Val::u64(8 * case[0].len() as u64));
            it.call("dot3", &args)
                .unwrap()
                .iter()
                .map(|v| Some(v.as_u64()).filter(|&x| !f64::from_bits(x).is_nan()))
                .collect::<Vec<_>>()
        };
        for direct in [false, true] {
            let orig = parse(&source(direct));
            for level in [O2, O3] {
                let mut m = orig.clone();
                m.decls.x86_64 = true;
                let decls = m.decls.clone();
                let cx = crate::PassCtx { decls: &decls, level, attrs: None };
                let f = m.bodies[0].as_mut().unwrap();
                assert!(crate::run_pass("slp", f, &cx), "{f}");
                crate::run_pass("dce", f, &cx);
                let head: Vec<_> = f.block_params(Block::new(2)).iter().map(|&p| f.value_type(p)).collect();
                assert_eq!(head, [Type::I64, Type::I64, Type::V256, Type::V256, Type::V256], "{f}");
                let halves: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::VHalf { .. })).map(|(b, _)| b).collect();
                assert_eq!(!halves.is_empty(), level == O3, "{f}");
                assert!(halves.iter().all(|&b| b == Block::new(7)), "{f}");
                verify_module(&m).unwrap();
                for case in &cases {
                    assert_eq!(run(&orig, case), run(&m, case), "{level:?} direct={direct}");
                }
            }
        }
    }

    // ---- 2. Serial prefix-sum stores & AVX2 u16x8 horizontal umin ----

    #[test]
    fn prefix_sum_stores_and_avx2_u16x8_umin() {
        const PREFIX_SCAN: &str = r#"
func @scan(i64, i32) -> i32 export {
block0(p: i64, sum: i32):
  a = load.i32 notrap p
  s0 = iadd sum, a
  store notrap s0, p
  b = load.i32 notrap p+4
  s1 = iadd s0, b
  store notrap s1, p+4
  c = load.i32 notrap p+8
  s2 = iadd s1, c
  store notrap s2, p+8
  d = load.i32 notrap p+12
  s3 = iadd s2, d
  store notrap s3, p+12
  e = load.i32 notrap p+16
  f = load.i32 notrap p+20
  g = load.i32 notrap p+24
  h = load.i32 notrap p+28
  t0 = iadd sum, e
  t1 = iadd sum, f
  t2 = iadd sum, g
  t3 = iadd sum, h
  store notrap t0, p+16
  store notrap t1, p+20
  store notrap t2, p+24
  store notrap t3, p+28
  return s3
}
"#;
        let check_scan = |src: &str, x86: bool, arm: bool, packed_offsets: &[i32]| {
            let (orig, opt_m, _) = run_slp_target(src, x86, arm);
            let scan = body(&opt_m, "scan");
            let base = scan.block_params(scan.entry_block().unwrap())[0];
            let mut offsets: Vec<i32> = scan
                .layout_insts()
                .filter_map(|(_, i)| match *scan.inst(i) {
                    InstData::Store { value, addr, offset, .. } if scan.value_type(value) == Type::V128 => {
                        assert_eq!(scan.resolve(addr), base);
                        Some(offset)
                    }
                    _ => None,
                })
                .collect();
            offsets.sort_unstable();
            assert_eq!(offsets, packed_offsets, "{scan}");
            if packed_offsets == [16] {
                let t = scan.to_string();
                assert!(!t.contains("extractlane") && t.matches("store notrap").count() == 5, "{t}");
            }
            for [sum, a, b, c, d] in [[0u32, 1, 2, 3, 4], [u32::MAX, 1, u32::MAX, 9, 17], [0x8000_0000; 5]] {
                let buf: Vec<u8> = [a, b, c, d, d, c, b, a].into_iter().flat_map(u32::to_le_bytes).collect();
                check_buf_kernel(&orig, &opt_m, "scan", &[&buf], |pt| vec![Val::ptr(pt[0]), Val::i32(sum as i32)]);
            }
        };
        let commuted = PREFIX_SCAN
            .replace("iadd sum, a", "iadd a, sum")
            .replace("iadd s0, b", "iadd b, s0")
            .replace("iadd s1, c", "iadd c, s1")
            .replace("iadd s2, d", "iadd d, s2");
        check_scan(PREFIX_SCAN, false, true, &[16]);
        check_scan(&commuted, false, true, &[16]);
        check_scan(&PREFIX_SCAN.replace("iadd s1, c", "iadd sum, c"), false, true, &[0, 16]);
        check_scan(&PREFIX_SCAN.replace("return s3", "v = load.v128 volatile p\n  r = extractlane.i32x4 v, 3\n  return r"), false, true, &[0, 16]);
        check_scan(PREFIX_SCAN, true, false, &[0, 16]);
        check_scan(PREFIX_SCAN, false, false, &[0, 16]);

        // x86 AVX2 8-lane contiguous u16 umin reduction + 4 negative controls.
        let umin_src = r#"
func @words(i64) -> i16 export target_features "avx2" {
block0(p: i64):
  a = load.i16 p
  b = load.i16 p+2
  c = load.i16 p+4
  d = load.i16 p+6
  e = load.i16 p+8
  f = load.i16 p+10
  g = load.i16 p+12
  h = load.i16 p+14
  ab = umin a, b
  cd = umin c, d
  ef = umin e, f
  gh = umin g, h
  lo = umin ab, cd
  hi = umin ef, gh
  m = umin lo, hi
  return m
}
"#;
        let (ow, mw, _) = run_slp_target(umin_src, true, false);
        let ir = text(&mw, "words");
        assert!(ir.contains("load.v128") && ir.contains("vreduce_umin.i16x8"), "{ir}");
        for arr in [[10u16, 20, 3, 40, 0xffff, 0x8000, 7, 9], [0xffff; 8], [0x8001, 0x7fff, 0, 1, 2, 3, 4, 5]] {
            let buf: Vec<u8> = arr.into_iter().flat_map(u16::to_le_bytes).collect();
            check_buf_kernel(&ow, &mw, "words", &[&buf], |pt| vec![Val::ptr(pt[0])]);
        }
        for reject in [
            umin_src.replace(" target_features \"avx2\"", ""),
            umin_src.replace("p+14", "p+16"),
            umin_src.replace("load.i16 p+6", "load.i16 volatile p+6"),
            umin_src.replace("m = umin lo, hi", "m = smin lo, hi"),
        ] {
            let (_, m, _) = run_slp_target(&reject, true, false);
            assert!(!text(&m, "words").contains("vreduce_umin.i16x8"));
        }
    }

    // ---- 3. Aliasing, reordering, interleaved RMW, call escape, and AVX2 wide_pairs ----

    #[test]
    fn slp_aliasing_reordering_rmw_and_wide_pairs() {
        // 1. Interleaved aliasing memory groups rejected across i32/i64 (standard) and i8/i16 (AArch64 narrow).
        for (ty, step, arm) in [("i32", 4i64, false), ("i64", 8, false), ("i8", 1, true), ("i16", 2, true)] {
            let lanes = (16 / step) as usize;
            let mut src = String::from("func @f(i64, i64) export {\n  noalias_args 0 1\nblock0(p: i64, out: i64):\n");
            for k in 0..lanes {
                src.push_str(&format!("  sa{k} = iconst.{ty} {}\n  sb{k} = iconst.{ty} {}\n  sv{k} = iadd sa{k}, sb{k}\n  rc{k} = iconst.{ty} {}\n", k + 1, k + 7, k + 11));
            }
            src.push_str("  store notrap sv0, p\n");
            src.push_str(&format!("  ll1 = load.{ty} notrap p+{step}\n  store notrap sv1, p+{step}\n"));
            for k in 2..lanes {
                let off = k as i64 * step;
                src.push_str(&format!("  ll{k} = load.{ty} notrap p+{off}\n  store notrap sv{k}, p+{off}\n"));
            }
            src.push_str(&format!("  ll0 = load.{ty} notrap p\n"));
            for k in 0..lanes {
                let off = k as i64 * step;
                src.push_str(&format!("  lv{k} = iadd ll{k}, rc{k}\n  store notrap lv{k}, out+{off}\n"));
            }
            src.push_str("  return\n}\n");
            if arm {
                assert!(!run_slp_target(&src, false, true).2, "{ty}");
            } else {
                let mut m = parse(&src);
                assert!(!super::slp(m.bodies[0].as_mut().unwrap()), "{ty}");
            }
        }

        // 2. Stores of group 1 precede packed load of group 2 across i32/i64/i8/i16.
        for (ty, step) in [("i32", 4), ("i64", 8), ("i8", 1), ("i16", 2)] {
            let mut src = String::from("func @f(i64, i64, i64, i64) export {\n  noalias_args 0 1 2 3\nblock0(a: i64, b: i64, d: i64, out: i64):\n");
            for (prefix, input, dest) in [("x", "a", "d"), ("y", "d", "out")] {
                for i in (0..16).step_by(step) {
                    src.push_str(&format!("  {prefix}l{i} = load.{ty} notrap {input}+{i}\n  {prefix}r{i} = load.{ty} notrap b+{i}\n  {prefix}s{i} = iadd {prefix}l{i}, {prefix}r{i}\n  store notrap {prefix}s{i}, {dest}+{i}\n"));
                }
            }
            src.push_str("  return\n}\n");
            let (orig, m, ch) = run_slp_target(&src, false, true);
            assert!(ch && v128_stores(body(&m, "f")) == 2);
            let (ba, bb, bd) = (bytes_u64(&[0x1234_5678, (-3i64) as u64]), bytes_u64(&[(-3i64) as u64, 0x1234_5678]), [0u8; 16]);
            check_buf_kernel(&orig, &m, "f", &[&ba, &bb, &bd, &[0u8; 16]], |pt| pt.iter().copied().map(Val::ptr).collect());
        }

        // 3. Interleaved f32x4 RMW vectorizes on disjoint stack slots, rejected on unknown aliasing pointers.
        let mut rmw_disjoint = String::from(
            "func @f(f32, f32, f32, f32, f32, f32, f32, f32) -> f32 export {\n  ss0 = slot 16 align 16\n  ss1 = slot 16 align 16\nblock0(a0: f32, a1: f32, a2: f32, a3: f32, s0: f32, s1: f32, s2: f32, s3: f32):\n  p = stack_addr ss0\n  q = stack_addr ss1\n",
        );
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            rmw_disjoint.push_str(&format!("  store a{k}, p{o}\n  store s{k}, q{o}\n"));
        }
        rmw_disjoint.push_str("  jump block1\nblock1:\n");
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            rmw_disjoint.push_str(&format!("  x{k} = load.f32 notrap p{o}\n  y{k} = load.f32 notrap q{o}\n  z{k} = fadd x{k}, y{k}\n  store notrap z{k}, p{o}\n"));
        }
        rmw_disjoint.push_str("  r0 = load.f32 notrap p\n  r1 = load.f32 notrap p+4\n  r2 = load.f32 notrap p+8\n  r3 = load.f32 notrap p+12\n  t0 = fadd r0, r1\n  t1 = fadd r2, r3\n  res = fadd t0, t1\n  return res\n}\n");
        let (od, md, chd) = run_pass_fn(&rmw_disjoint, "f", "slp", O2);
        assert!(chd && v128_loads(body(&md, "f")) > 0);
        interp_check(&od, &md, "f", &[vec![1.0f32, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5].into_iter().map(Val::f32).collect()]);

        let mut rmw_alias = String::from("func @kernel(i64, i64) export {\nblock0(p: i64, q: i64):\n");
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            rmw_alias.push_str(&format!("  x{k} = load.f32 p{o}\n  y{k} = load.f32 q{o}\n  z{k} = fadd x{k}, y{k}\n  store z{k}, p{o}\n"));
        }
        rmw_alias.push_str("  return\n}\n");
        assert!(!run_pass_fn(&rmw_alias, "kernel", "slp", O2).2);

        // 4. Stores handed to a call stay scalar (SipHash state).
        const SIP_STATE: &str = r#"
decl @write(i64) import nounwind
func @f(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 8 align 8
block0(k0: i64, k1: i64):
  s = stack_addr ss0
  c0 = iconst.i64 0x736f6d6570736575
  c1 = iconst.i64 0x646f72616e646f6d
  c2 = iconst.i64 0x6c7967656e657261
  c3 = iconst.i64 0x7465646279746573
  v0 = bxor k0, c0
  v2 = bxor k0, c2
  v1 = bxor k1, c1
  v3 = bxor k1, c3
  store v0, s
  store v2, s+8
  store v1, s+16
  store v3, s+24
TAIL
}
"#;
        for (tail, packed) in [
            ("  call @write(s)\n  r = load.i64 s\n  return r", 0),
            ("  t = stack_addr ss1\n  call @write(t)\n  r = load.v128 s+16\n  x = extractlane.i64x2 r, 1\n  return x", 2),
            ("  r = load.v128 s+16\n  x = extractlane.i64x2 r, 1\n  return x", 2),
        ] {
            let (orig, m, _) = run_pass_fn(&SIP_STATE.replace("TAIL", tail), "f", "slp", O2);
            assert_eq!(v128_stores(body(&m, "f")), packed);
            if !tail.contains("call") {
                interp_check(&orig, &m, "f", &[vec![Val::i64(0), Val::i64(0)], vec![Val::i64(1), Val::i64(-1)], vec![Val::i64(0x0123_4567_89ab_cdef), Val::i64(42)]]);
            }
        }

        // 5. AVX2 wide_pairs: side-by-side 128-bit halves pair into one 256-bit op (gated by x86_64 + avx2 + no call).
        const HALVES: &str = r#"
decl @g() import nounwind
func @f(i64, i64, i64) export target_features "avx2" {
  noalias_args 0 1 2
block0(dst: i64, src: i64, key: i64):
  a = load.v256 notrap key
  alo = vhalf.lo a
  ahi = vhalf.hi a
  x0 = load.v128 notrap src
  x1 = load.v128 notrap src+16
  y0 = vbxor.i8x16 alo, x0
  y1 = vbxor.i8x16 ahi, x1
  store notrap y0, dst
  store notrap y1, dst+16
  return
}
"#;
        let run_halves = |src: &str, x86: bool| {
            let orig = parse(src);
            let mut m = orig.clone();
            m.decls.x86_64 = x86;
            let decls = m.decls.clone();
            let cx = crate::PassCtx { decls: &decls, level: O3, attrs: None };
            let fid = m.decls.func_by_name("f").unwrap();
            crate::run_pass("slp", m.bodies[fid.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            for seed in [0u64, 1, 7, (-3i64) as u64] {
                let s0 = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let s1 = s0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let s2 = s1.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let s3 = s2 ^ seed;
                let sb = bytes_u64(&[s0, s1, s2, s3]);
                let kb = bytes_u64(&[s3, s1, s0, s2]);
                check_buf_kernel(&orig, &m, "f", &[&[0u8; 32], &sb, &kb], |pt| pt.iter().copied().map(Val::ptr).collect());
            }
            let f = body(&m, "f");
            let v256_l = count_insts(f, |d| matches!(*d, InstData::Load { ty: Type::V256, .. }));
            let v256_s = count_insts(f, |d| matches!(*d, InstData::Store { value, .. } if f.value_type(value) == Type::V256));
            (v256_l, v256_s, v128_stores(f), text(&m, "f"))
        };
        let (l, s, h, t) = run_halves(HALVES, true);
        assert_eq!((l, s, h), (2, 1, 0), "{t}");
        assert!(t.contains("vbxor.i8x32") && t.contains("vconcat"), "{t}");
        let no_avx2 = HALVES.replace(" target_features \"avx2\"", "");
        let with_call = HALVES.replace("  store notrap y0, dst\n", "  store notrap y0, dst\n  call @g()\n");
        for (src, x86) in [(HALVES, false), (no_avx2.as_str(), true), (with_call.as_str(), true)] {
            let (l, s, h, _) = run_halves(src, x86);
            assert_eq!((l, s, h), (1, 0, 2));
        }
    }

    // ---- 4. Loop-carried int-as-float param retyping & carry_lanes sliding-window splats ----

    #[test]
    fn float_param_retype_and_carry_lanes_sliding_window() {
        // 1. Loop-carried integer read only as float retypes cleanly with stale aliases.
        for (int, float, init, step) in [("i32", "f32", "1", "-1082130432"), ("i64", "f64", "-1", "4607182418800017408")] {
            let src = format!(
                "func @f(i64) -> {float} export {{\nblock0(n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  a = iconst.{int} {init}\n  jump block1(zero, a)\nblock2:\n  r = bitcast.{float} x\n  return r\nblock1(i: i64, x: {int}):\n  more = icmp ult i, n\n  brif more, block3, block2\nblock3:\n  b = iconst.{int} {step}\n  i2 = iadd i, one\n  jump block1(i2, b)\n}}\n"
            );
            let orig = parse(&src);
            assert!(body(&orig, "f").has_aliases(), "{int}");
            let (_, m, ch) = run_pass_fn(&src, "f", "slp", O3);
            assert!(ch);
            let f = body(&m, "f");
            assert_eq!(f.value_type(f.block_params(f.layout[2])[1]).to_string(), float);
            interp_check(&orig, &m, "f", &[vec![Val::i64(0)], vec![Val::i64(1)], vec![Val::i64(2)]]);
        }

        // 2. carry_lanes sliding-window splats across all 8 positive/negative cases.
        let window = |defs: &str, taps: [&str; 2], exit: &str| {
            format!(
                "func @f(i64) -> i32 export {{\nblock0(n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  a = iconst.i32 0x80000000\n  b = iconst.i32 0x7fc01234\n  k = vconst 0x1122334455667788, 0x99aabbccddeeff00\n  init = vconst 0, 0\n  jump block1(zero, a, b, init)\nblock1(i: i64, x: i32, y: i32, acc: v128):\n  more = icmp ult i, n\n  brif more, block2, block3\nblock2:\n  v = vbxor.i32x4 acc, k\n{defs}\n  xf = bitcast.f32 x\n  sx = splat.f32x4 xf\n  sy = splat.i32x4 y\n  u = vbxor.i32x4 acc, sx\n  w = viadd.i32x4 u, sy\n  t = vbxor.i32x4 w, {}\n  s = viadd.i32x4 t, {}\n  v2 = extractlane.f32x4 v, 2\n  x2 = bitcast.i32 v2\n  y2 = extractlane.i32x4 v, 1\n  next = iadd i, one\n  jump block1(next, x2, y2, s)\nblock3:\n{exit}\n}}\n",
                taps[0], taps[1]
            )
        };
        const BROADCASTS: &str = "  c1 = shuffle v, v, [4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7]\n  c2 = shuffle v, v, [8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11]";
        const EXIT: &str = "  r = extractlane.i32x4 acc, 0\n  return r";
        let carried = |src: &str, passes: &[&str], trips: &[i64]| -> Function {
            let (orig, mut m) = (parse(src), parse(src));
            let decls = m.decls.clone();
            let cx = crate::PassCtx { decls: &decls, level: O3, attrs: None };
            for &pass in passes {
                crate::run_pass(pass, m.bodies[0].as_mut().unwrap(), &cx);
                verify_module(&m).unwrap();
            }
            let cases: Vec<Vec<Val>> = trips.iter().map(|&n| vec![Val::i64(n)]).collect();
            interp_check(&orig, &m, "f", &cases);
            m.bodies[0].take().unwrap()
        };
        let kinds = |f: &Function, b: Block| -> (usize, usize, usize) {
            f.block_insts(b).iter().fold((0, 0, 0), |mut n, &i| {
                match f.inst(i) {
                    InstData::Splat { .. } => n.0 += 1,
                    InstData::ExtractLane { .. } => n.1 += 1,
                    InstData::Shuffle { .. } => n.2 += 1,
                    _ => {}
                }
                n
            })
        };
        let ptys = |f: &Function| f.block_params(f.layout[1]).iter().map(|&p| f.value_type(p)).collect::<Vec<_>>();
        let full = &["slp", "dce", "carry_lanes", "dce"];

        let f1 = carried(&window(BROADCASTS, ["c1", "c2"], EXIT), full, &[0, 1, 2, 7, 40]);
        assert_eq!((kinds(&f1, f1.layout[2]), ptys(&f1)), ((0, 0, 2), vec![Type::I64, Type::V128, Type::V128, Type::V128]));

        let f2 = carried(&window("", ["v", "v"], EXIT), full, &[0, 1, 2, 7, 40]);
        assert_eq!((kinds(&f2, f2.layout[2]), ptys(&f2)), ((0, 0, 2), vec![Type::I64, Type::V128, Type::V128]));

        let w64 = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.i64 0x3ff0000000000000
  b = iconst.i64 0x8000000000000000
  k = vconst 0x3ff8000000000000, 0xbff8000000000000
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: i64, y: i64, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i64x2 acc, k
  xf = bitcast.f64 x
  sx = splat.f64x2 xf
  yf = bitcast.f64 y
  sy = splat.f64x2 yf
  u = vbxor.i64x2 acc, sx
  w = viadd.i64x2 u, sy
  s = vfadd.f64x2 w, v
  v2 = extractlane.f64x2 s, 1
  x2 = bitcast.i64 v2
  v3 = extractlane.f64x2 s, 0
  y2 = bitcast.i64 v3
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i64x2 acc, 1
  return r
}
"#;
        let f64 = carried(w64, full, &[0, 1, 2, 7, 40]);
        assert_eq!((kinds(&f64, f64.layout[2]), ptys(&f64)), ((0, 0, 2), vec![Type::I64, Type::V128, Type::V128]));

        let f_esc = carried(&window(BROADCASTS, ["c1", "c2"], "  r = extractlane.i32x4 acc, 0\n  r2 = iadd r, x\n  r3 = iadd r2, y\n  return r3"), full, &[0, 1, 2, 7, 40]);
        assert_eq!(kinds(&f_esc, f_esc.layout[2]).0, 2);

        let dup_lane = r#"
func @f(i64) -> i32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.i32 5
  b = iconst.i32 1000
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: i32, y: i32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  sx = splat.i32x4 x
  sy = splat.i32x4 y
  u = viadd.i32x4 sx, sy
  s = vbxor.i32x4 v, u
  x2 = extractlane.i32x4 v, 1
  y2 = extractlane.i32x4 v, 1
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 0
  return r
}
"#;
        assert_eq!(ptys(&carried(dup_lane, full, &[1, 2, 7, 40])), vec![Type::I64, Type::V128, Type::V128, Type::V128]);

        let reused_bcast = r#"
func @f(i64) -> i32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.i32 0x11223344
  b = iconst.i32 0x55667788
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: i32, y: i32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  c1 = shuffle v, v, [4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7]
  sx = splat.i32x4 x
  sy = splat.i32x4 y
  u = vbxor.i32x4 acc, c1
  w = viadd.i32x4 u, sx
  s = viadd.i32x4 w, sy
  x2 = extractlane.i32x4 v, 1
  y2 = extractlane.i32x4 c1, 2
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 2
  return r
}
"#;
        let frb = carried(reused_bcast, full, &[1, 2, 7, 40]);
        assert_eq!((kinds(&frb, frb.layout[2]), ptys(&frb)), ((0, 0, 2), vec![Type::I64, Type::V128, Type::V128, Type::V128]));

        let dead_uses = r#"
func @f(i64) -> f32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = fconst.f32 0x40a00000
  b = fconst.f32 0x447a0000
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: f32, y: f32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  sx = splat.f32x4 x
  sy = splat.f32x4 y
  d0 = fmul x, y
  d1 = fadd d0, x
  u = vbxor.i32x4 acc, sx
  w = viadd.i32x4 u, sy
  s = viadd.i32x4 v, w
  x2 = extractlane.f32x4 v, 2
  y2 = extractlane.f32x4 v, 1
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 0
  r2 = bitcast.f32 r
  return r2
}
"#;
        let early = carried(dead_uses, &["slp", "carry_lanes", "dce"], &[1, 2, 7, 40]);
        assert_eq!(kinds(&early, early.layout[2]), (2, 2, 0));
        let late = carried(dead_uses, full, &[1, 2, 7, 40]);
        assert_eq!((kinds(&late, late.layout[2]), ptys(&late)), ((0, 0, 2), vec![Type::I64, Type::V128, Type::V128]));

        let shared_bc = r#"
func @f(i64) -> i32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = fconst.f32 0x40a00000
  b = fconst.f32 0x447a0000
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: f32, y: f32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  xi = bitcast.i32 x
  yi = bitcast.i32 y
  sx = splat.i32x4 xi
  sy = splat.i32x4 yi
  isum = iadd xi, yi
  sumf = bitcast.f32 isum
  fv = splat.f32x4 sumf
  u = vbxor.i32x4 acc, sx
  w = viadd.i32x4 u, sy
  t = viadd.i32x4 w, fv
  s = viadd.i32x4 v, t
  v2 = extractlane.i32x4 v, 2
  x2 = bitcast.f32 v2
  v3 = extractlane.i32x4 v, 1
  y2 = bitcast.f32 v3
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 0
  return r
}
"#;
        let fbc = carried(shared_bc, full, &[1, 2, 7, 40]);
        assert_eq!(kinds(&fbc, fbc.layout[2]), (1, 2, 2));
    }

    // ---- 5. Clamps, straight-line dots, float associativity, and mask bool01 provenance ----

    #[test]
    fn slp_clamps_dots_float_associativity_and_mask_provenance() {
        // 1. f32x4 clamp with NaN / -0.0 / Inf.
        let mut clamp = String::from("func @clamp4(i64, i64, f32, f32) export {\n  noalias_args 0 1\nblock0(dst: i64, src: i64, lo: f32, hi: f32):\n");
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            clamp.push_str(&format!("  x{k} = load.f32 notrap src{o}\n  lt{k} = fcmp lt x{k}, lo\n  gt{k} = fcmp gt x{k}, hi\n  s{k} = select gt{k}, hi, x{k}\n  r{k} = select lt{k}, lo, s{k}\n  store notrap r{k}, dst{o}\n"));
        }
        clamp.push_str("  return\n}\n");
        let (oc, mc, chc) = run_pass_fn(&clamp, "clamp4", "slp", O2);
        assert!(chc && text(&mc, "clamp4").contains("vfcmp.f32x4") && text(&mc, "clamp4").contains("vselect"));
        for [a0, a1, a2, a3, lo, hi] in [
            [-5.0f32, 0.0, 0.5, 10.0, 0.0, 1.0],
            [-0.0, 0.0, f32::NAN, f32::INFINITY, -0.0, 1.0],
            [f32::NEG_INFINITY, f32::NAN, 1.0, -1.0, 0.0, 0.0],
        ] {
            check_buf_kernel(&oc, &mc, "clamp4", &[&[0u8; 16], &bytes_f32(&[a0, a1, a2, a3])], |pt| {
                vec![Val::ptr(pt[0]), Val::ptr(pt[1]), Val::f32(lo), Val::f32(hi)]
            });
        }

        // 2. Straight-line left-linear f32 dot packs bit-exact; balanced tree is NOT reassociated.
        let left_dot = r#"
func @dot4(i64, i64) -> f32 export {
  noalias_args 0 1
block0(a: i64, b: i64):
  a0 = load.f32 notrap a
  b0 = load.f32 notrap b
  p0 = fmul a0, b0
  a1 = load.f32 notrap a+4
  b1 = load.f32 notrap b+4
  p1 = fmul a1, b1
  s1 = fadd p0, p1
  a2 = load.f32 notrap a+8
  b2 = load.f32 notrap b+8
  p2 = fmul a2, b2
  s2 = fadd s1, p2
  a3 = load.f32 notrap a+12
  b3 = load.f32 notrap b+12
  p3 = fmul a3, b3
  s3 = fadd s2, p3
  return s3
}
"#;
        let orig_ld = parse(left_dot);
        let mut m_ld = orig_ld.clone();
        let decls = m_ld.decls.clone();
        crate::run_passes(crate::pipeline_late(O2), m_ld.bodies[0].as_mut().unwrap(), &crate::PassCtx { decls: &decls, level: O2, attrs: None });
        verify_module(&m_ld).unwrap();
        let t_ld = text(&m_ld, "dot4");
        assert!(t_ld.contains("vfmul.f32x4") && t_ld.contains("vreduce_fadd.f32x4"), "{t_ld}");
        for [a0, a1, a2, a3] in [[1e20f32, -1e20, 1.0, 2.0], [1.0, 1e20, -1e20, 2.0], [-0.0; 4], [1.0, f32::NAN, 2.0, 3.0]] {
            check_buf_kernel(&orig_ld, &m_ld, "dot4", &[&bytes_f32(&[a0, a1, a2, a3]), &bytes_f32(&[1.0; 4])], |pt| vec![Val::ptr(pt[0]), Val::ptr(pt[1])]);
        }
        let balanced = left_dot.replace("  s2 = fadd s1, p2\n", "").replace("  s3 = fadd s2, p3\n", "  s2 = fadd p2, p3\n  s3 = fadd s1, s2\n");
        assert!(!run_pass_fn(&balanced, "dot4", "slp", O2).2);

        // 3. Balanced i32x4 dot + uniform-flag vselect.
        let mut dot_i = String::from("func @dot_i32(i64, i64) -> i32 export {\n  noalias_args 0 1\nblock0(a: i64, b: i64):\n");
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            dot_i.push_str(&format!("  a{k} = load.i32 notrap a{o}\n  b{k} = load.i32 notrap b{o}\n  p{k} = imul a{k}, b{k}\n"));
        }
        dot_i.push_str("  s01 = iadd p0, p1\n  s23 = iadd p2, p3\n  sum = iadd s01, s23\n  return sum\n}\n");
        let (odi, mdi, chdi) = run_pass_fn(&dot_i, "dot_i32", "slp", O2);
        assert!(chdi && text(&mdi, "dot_i32").contains("vimul.i32x4") && text(&mdi, "dot_i32").contains("vreduce_iadd.i32x4"));
        let ba: Vec<u8> = [3i32, -5, 7, 11].into_iter().flat_map(i32::to_le_bytes).collect();
        let bb: Vec<u8> = [2i32, 4, -6, 8].into_iter().flat_map(i32::to_le_bytes).collect();
        check_buf_kernel(&odi, &mdi, "dot_i32", &[&ba, &bb], |pt| vec![Val::ptr(pt[0]), Val::ptr(pt[1])]);

        let mut sel_u = String::from("func @sel_uniform(i64, i64, i64, i8) export {\n  noalias_args 0 1 2\nblock0(dst: i64, a: i64, b: i64, flag: i8):\n");
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            sel_u.push_str(&format!("  a{k} = load.i32 notrap a{o}\n  b{k} = load.i32 notrap b{o}\n  r{k} = select flag, a{k}, b{k}\n  store notrap r{k}, dst{o}\n"));
        }
        sel_u.push_str("  return\n}\n");
        let (osu, msu, chsu) = run_pass_fn(&sel_u, "sel_uniform", "slp", O2);
        assert!(chsu && text(&msu, "sel_uniform").contains("vselect"));
        for flag in [0i8, 1, 2, -1] {
            check_buf_kernel(&osu, &msu, "sel_uniform", &[&[0u8; 16], &ba, &bb], |pt| vec![Val::ptr(pt[0]), Val::ptr(pt[1]), Val::ptr(pt[2]), Val::i8(flag)]);
        }

        // 4. Strict 0/1 mask provenance (6 negative regressions + 4 positive 0/1 controls) & mask_memo isolation.
        let mk_mask_k = |masks: [&str; 4]| {
            let mut s = String::from("func @k(i64, i64, i64, i64, i8) export {\n  noalias_args 0 1 2 3\nblock0(dst: i64, a: i64, b: i64, c: i64, flags: i8):\n  z = iconst.i32 0\n");
            for (k, m) in masks.iter().enumerate() {
                let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
                s.push_str(&format!("  c{k} = load.i32 notrap c{o}\n  k{k} = icmp ne c{k}, z\n{m}\n  a{k} = load.i32 notrap a{o}\n  b{k} = load.i32 notrap b{o}\n  r{k} = select m{k}, a{k}, b{k}\n  store notrap r{k}, dst{o}\n"));
            }
            s + "  return\n}\n"
        };
        let (ten, twenty, cvec): (Vec<u8>, Vec<u8>, Vec<u8>) = (
            [10i32; 4].into_iter().flat_map(i32::to_le_bytes).collect(),
            [20i32; 4].into_iter().flat_map(i32::to_le_bytes).collect(),
            [1i32, 0, 1, 1].into_iter().flat_map(i32::to_le_bytes).collect(),
        );
        for (label, masks, pipeline, want_vsel) in [
            ("band_const_2", ["  two = iconst.i8 2\n  m0 = band k0, two", "  m1 = band k1, two", "  m2 = band k2, two", "  m3 = band k3, two"], false, false),
            ("band_param_slp", ["  m0 = band k0, flags", "  m1 = band k1, flags", "  m2 = band k2, flags", "  m3 = band k3, flags"], false, false),
            ("band_param_late", ["  m0 = band k0, flags", "  m1 = band k1, flags", "  m2 = band k2, flags", "  m3 = band k3, flags"], true, false),
            ("icmp_ne_band_late", ["  zb = iconst.i8 0\n  t0 = band k0, flags\n  m0 = icmp ne t0, zb", "  t1 = band k1, flags\n  m1 = icmp ne t1, zb", "  t2 = band k2, flags\n  m2 = icmp ne t2, zb", "  t3 = band k3, flags\n  m3 = icmp ne t3, zb"], true, false),
            ("bxor_one_nonbool", ["  one8 = iconst.i8 1\n  m0 = bxor flags, one8", "  m1 = bxor flags, one8", "  m2 = bxor flags, one8", "  m3 = bxor flags, one8"], false, false),
            ("bnot_bool01", ["  m0 = bnot.i8 k0", "  m1 = bnot.i8 k1", "  m2 = bnot.i8 k2", "  m3 = bnot.i8 k3"], false, false),
            ("pos_band_cmp", ["  m0 = band k0, k0", "  m1 = band k1, k1", "  m2 = band k2, k2", "  m3 = band k3, k3"], false, true),
            ("pos_bxor_rhs", ["  one8 = iconst.i8 1\n  m0 = bxor k0, one8", "  m1 = bxor k1, one8", "  m2 = bxor k2, one8", "  m3 = bxor k3, one8"], false, true),
            ("pos_bxor_lhs", ["  one8 = iconst.i8 1\n  m0 = bxor one8, k0", "  m1 = bxor one8, k1", "  m2 = bxor one8, k2", "  m3 = bxor one8, k3"], false, true),
            ("pos_band_f1", ["  one8 = iconst.i8 1\n  f1 = band flags, one8\n  m0 = band k0, f1", "  m1 = band k1, f1", "  m2 = band k2, f1", "  m3 = band k3, f1"], false, true),
        ] {
            let src = mk_mask_k(masks);
            let orig = parse(&src);
            let mut m = orig.clone();
            let decls = m.decls.clone();
            let cx = crate::PassCtx { decls: &decls, level: O2, attrs: None };
            if pipeline {
                crate::run_passes(crate::pipeline_late(O2), m.bodies[0].as_mut().unwrap(), &cx);
            } else {
                crate::run_pass("slp", m.bodies[0].as_mut().unwrap(), &cx);
            }
            verify_module(&m).unwrap();
            assert_eq!(text(&m, "k").contains("vselect"), want_vsel, "{label}");
            for flags in [0i8, 1, 2, 3, -1] {
                check_buf_kernel(&orig, &m, "k", &[&[0u8; 16], &ten, &twenty, &cvec], |pt| {
                    vec![Val::ptr(pt[0]), Val::ptr(pt[1]), Val::ptr(pt[2]), Val::ptr(pt[3]), Val::i8(flags)]
                });
            }
        }

        // Non-0/1 uniform SplatMask cached in mask_memo must never be reused inside a bitwise band mask.
        let mut memo_src = String::from("func @k(i64, i64, i64, i64, i64, i8) export {\n  noalias_args 0 1 2 3 4\nblock0(dst1: i64, dst2: i64, a: i64, b: i64, c: i64, flags: i8):\n  z = iconst.i32 0\n");
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            memo_src.push_str(&format!("  a{k} = load.i32 notrap a{o}\n  b{k} = load.i32 notrap b{o}\n  s{k} = select flags, a{k}, b{k}\n  store notrap s{k}, dst1{o}\n"));
        }
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            memo_src.push_str(&format!("  c{k} = load.i32 notrap c{o}\n  k{k} = icmp ne c{k}, z\n  m{k} = band k{k}, flags\n  r{k} = select m{k}, a{k}, b{k}\n  store notrap r{k}, dst2{o}\n"));
        }
        memo_src.push_str("  return\n}\n");
        let (om, mm, _) = run_pass_fn(&memo_src, "k", "slp", O2);
        assert_eq!(text(&mm, "k").matches("vselect").count(), 1);
        for flags in [0i8, 1, 2, 3, -1] {
            check_buf_kernel(&om, &mm, "k", &[&[0u8; 16], &[0u8; 16], &ten, &twenty, &cvec], |pt| {
                vec![Val::ptr(pt[0]), Val::ptr(pt[1]), Val::ptr(pt[2]), Val::ptr(pt[3]), Val::ptr(pt[4]), Val::i8(flags)]
            });
        }
    }

    // ---- 6. Packed i64 / i128 loads, stores, returns, and negative soundness cases ----

    #[test]
    fn slp_packed_i64_i128_loads_stores_returns_and_negatives() {
        // 1. Vec4 f32 clamp through packed i64 stores.
        let mut clamp_p = String::from("func @clamp_vec4(i64, i64, f32, f32) export {\n  ro_args 1 16\n  noalias_args 0 1\nblock0(dst: i64, src: i64, lo: f32, hi: f32):\n");
        for k in 0..4 {
            let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
            clamp_p.push_str(&format!("  x{k} = load.f32 notrap src{o}\n  lt{k} = fcmp lt x{k}, lo\n  gt{k} = fcmp gt x{k}, hi\n  h{k} = select gt{k}, hi, x{k}\n  r{k} = select lt{k}, lo, h{k}\n"));
        }
        clamp_p.push_str(
            "  s32 = iconst.i64 32\n  b0 = bitcast.i32 r0\n  e0 = uext.i64 b0\n  b1 = bitcast.i32 r1\n  e1 = uext.i64 b1\n  sh1 = ishl e1, s32\n  p0 = bor e0, sh1\n  b2 = bitcast.i32 r2\n  e2 = uext.i64 b2\n  b3 = bitcast.i32 r3\n  e3 = uext.i64 b3\n  sh3 = ishl e3, s32\n  p1 = bor sh3, e2\n  store notrap p0, dst\n  store notrap p1, dst+8\n  return\n}\n",
        );
        let (oc, mc, chc) = run_slp_o3(&clamp_p, "clamp_vec4");
        let fc = body(&mc, "clamp_vec4");
        assert!(chc && v128_loads(fc) == 1 && v128_stores(fc) == 1);
        assert_eq!(count_insts(fc, |d| matches!(d, InstData::Fcmp { .. } | InstData::Select { .. })), 0);
        for [a0, a1, a2, a3, lo, hi] in [
            [-1.0f32, 0.5, 2.0, 0.25, 0.0, 1.0],
            [-0.0, 0.0, f32::NAN, f32::INFINITY, -0.0, 1.0],
            [f32::NEG_INFINITY, f32::NAN, -0.0, 0.0, 0.0, 1.0],
        ] {
            check_buf_kernel(&oc, &mc, "clamp_vec4", &[&[0u8; 16], &bytes_f32(&[a0, a1, a2, a3])], |pt| {
                vec![Val::ptr(pt[0]), Val::ptr(pt[1]), Val::f32(lo), Val::f32(hi)]
            });
        }

        // 2. Vec4 i32 from packed i64 loads+stores, and i128 load+store unpack.
        let i64_rw = r#"
func @add_vec4i(i64, i64, i64) export {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  s32 = iconst.i64 32
  a01 = load.i64 notrap a
  a23 = load.i64 notrap a+8
  b01 = load.i64 notrap b
  b23 = load.i64 notrap b+8
  a0 = trunc.i32 a01
  a1s = ushr a01, s32
  a1 = trunc.i32 a1s
  a2 = trunc.i32 a23
  a3s = sshr a23, s32
  a3 = trunc.i32 a3s
  b0 = trunc.i32 b01
  b1s = ushr b01, s32
  b1 = trunc.i32 b1s
  b2 = trunc.i32 b23
  b3s = ushr b23, s32
  b3 = trunc.i32 b3s
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = sext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  mask32 = iconst.i64 4294967295
  s2 = sext.i64 r2
  e2 = band s2, mask32
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = iadd sh3, e2
  store notrap p0, dst
  store notrap p1, dst+8
  return
}
"#;
        let (oi, mi, chi) = run_slp_o3(i64_rw, "add_vec4i");
        assert!(chi && v128_loads(body(&mi, "add_vec4i")) == 2 && v128_stores(body(&mi, "add_vec4i")) == 1 && text(&mi, "add_vec4i").contains("viadd.i32x4"));
        for [a01, a23, b01, b23] in [
            [0x0000_0002_0000_0001u64, 0x0000_0004_0000_0003, 0x0000_0006_0000_0005, 0x0000_0008_0000_0007],
            [0xffff_ffff_8000_0000, 0x7fff_ffff_ffff_fffe, 0x0000_0001_ffff_ffff, 0x8000_0000_0000_0002],
        ] {
            check_buf_kernel(&oi, &mi, "add_vec4i", &[&[0u8; 16], &bytes_u64(&[a01, a23]), &bytes_u64(&[b01, b23])], |pt| pt.iter().copied().map(Val::ptr).collect());
        }

        let i128_rw = r#"
func @add_i128(i64, i64, i64) export {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  c32 = iconst.i128 32
  c64 = iconst.i128 64
  c96 = iconst.i128 96
  s32 = iconst.i64 32
  wa = load.i128 notrap a
  wb = load.i128 notrap b
  a0 = trunc.i32 wa
  a1s = ushr wa, c32
  a1 = trunc.i32 a1s
  a2s = ushr wa, c64
  a2 = trunc.i32 a2s
  a3s = ushr wa, c96
  a3 = trunc.i32 a3s
  b0 = trunc.i32 wb
  b1s = ushr wb, c32
  b1 = trunc.i32 b1s
  b2s = ushr wb, c64
  b2 = trunc.i32 b2s
  b3s = ushr wb, c96
  b3 = trunc.i32 b3s
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  lo = bor e0, sh1
  e2 = uext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  hi = bor e2, sh3
  lo128 = uext.i128 lo
  hi128 = uext.i128 hi
  hish = ishl hi128, c64
  out = bor lo128, hish
  store notrap out, dst
  return
}
"#;
        let (o128, m128, ch128) = run_slp_o3(i128_rw, "add_i128");
        assert!(ch128 && v128_loads(body(&m128, "add_i128")) == 2 && v128_stores(body(&m128, "add_i128")) == 1);
        check_buf_kernel(
            &o128, &m128, "add_i128",
            &[&[0u8; 16], &bytes_u64(&[0x0000_0002_ffff_ffff, 0x8000_0000_0000_0003]), &bytes_u64(&[0x0000_0006_0000_0005, 0x7fff_ffff_0000_0007])],
            |pt| pt.iter().copied().map(Val::ptr).collect(),
        );

        // 3. Packed i64/f64 returns: pure integer GPR-to-GPR stays scalar; float-in-i64 and SysV f64 pack & refine.
        let ret_i = r#"
func @add_vec4i_val(i64, i64, i64, i64) -> i64, i64 export {
block0(a01: i64, a23: i64, b01: i64, b23: i64):
  s32 = iconst.i64 32
  a0 = trunc.i32 a01
  b0 = trunc.i32 b01
  r0 = iadd a0, b0
  a1s = ushr a01, s32
  a1 = trunc.i32 a1s
  b1s = ushr b01, s32
  b1 = trunc.i32 b1s
  r1 = iadd a1, b1
  a2 = trunc.i32 a23
  b2 = trunc.i32 b23
  r2 = iadd a2, b2
  a3s = ushr a23, s32
  a3 = trunc.i32 a3s
  b3s = ushr b23, s32
  b3 = trunc.i32 b3s
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  e2 = uext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  return p0, p1
}
"#;
        assert!(!run_slp_o3(ret_i, "add_vec4i_val").2);

        let ret_fi = r#"
func @add_vec4f_ret_i64(i64, i64, i64, i64) -> i64, i64 export {
block0(a01: i64, a23: i64, b01: i64, b23: i64):
  s32 = iconst.i64 32
  at0 = trunc.i32 a01
  a0 = bitcast.f32 at0
  bt0 = trunc.i32 b01
  b0 = bitcast.f32 bt0
  r0 = fadd a0, b0
  a1s = ushr a01, s32
  at1 = trunc.i32 a1s
  a1 = bitcast.f32 at1
  b1s = ushr b01, s32
  bt1 = trunc.i32 b1s
  b1 = bitcast.f32 bt1
  r1 = fadd a1, b1
  at2 = trunc.i32 a23
  a2 = bitcast.f32 at2
  bt2 = trunc.i32 b23
  b2 = bitcast.f32 bt2
  r2 = fadd a2, b2
  a3s = ushr a23, s32
  at3 = trunc.i32 a3s
  a3 = bitcast.f32 at3
  b3s = ushr b23, s32
  bt3 = trunc.i32 b3s
  b3 = bitcast.f32 bt3
  r3 = fadd a3, b3
  rb0 = bitcast.i32 r0
  e0 = uext.i64 rb0
  rb1 = bitcast.i32 r1
  e1 = uext.i64 rb1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  rb2 = bitcast.i32 r2
  e2 = uext.i64 rb2
  rb3 = bitcast.i32 r3
  e3 = uext.i64 rb3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  return p0, p1
}
"#;
        let (ofi, mfi, chfi) = run_slp_o3(ret_fi, "add_vec4f_ret_i64");
        let tfi = text(&mfi, "add_vec4f_ret_i64");
        assert!(chfi && tfi.contains("extractlane") && !tfi.contains("trunc.i32") && !tfi.contains("bor "));
        let pack_i64 = |a: f32, b: f32| Val::i64(((a.to_bits() as u64) | ((b.to_bits() as u64) << 32)) as i64);
        interp_check(&ofi, &mfi, "add_vec4f_ret_i64", &[vec![pack_i64(1.5, -2.25), pack_i64(3.0, 0.5), pack_i64(-0.5, 4.25), pack_i64(1.0, -0.5)]]);

        let mut ret_sysv = String::from("func @clamp_vec4_sysv(f64, f64, f32, f32) -> f64, f64 export {\nblock0(v0: f64, v1: f64, lo: f32, hi: f32):\n  s32 = iconst.i64 32\n  w0 = bitcast.i64 v0\n  w1 = bitcast.i64 v1\n");
        for k in 0..4 {
            let w = if k < 2 { "w0" } else { "w1" };
            let extract = if k % 2 == 0 {
                format!("  t{k} = trunc.i32 {w}\n")
            } else {
                format!("  s{k} = ushr {w}, s32\n  t{k} = trunc.i32 s{k}\n")
            };
            ret_sysv.push_str(&format!("{extract}  x{k} = bitcast.f32 t{k}\n  lt{k} = fcmp lt x{k}, lo\n  gt{k} = fcmp gt x{k}, hi\n  h{k} = select gt{k}, hi, x{k}\n  r{k} = select lt{k}, lo, h{k}\n  b{k} = bitcast.i32 r{k}\n  e{k} = uext.i64 b{k}\n"));
        }
        ret_sysv.push_str("  sh1 = ishl e1, s32\n  p0 = bor e0, sh1\n  sh3 = ishl e3, s32\n  p1 = bor e2, sh3\n  out0 = bitcast.f64 p0\n  out1 = bitcast.f64 p1\n  return out0, out1\n}\n");
        let (osv, msv, chsv) = run_slp_o3(&ret_sysv, "clamp_vec4_sysv");
        let tsv = text(&msv, "clamp_vec4_sysv");
        assert!(chsv && tsv.contains("extractlane") && !tsv.contains("trunc.i32") && !tsv.contains("bor "));
        let pack_f64 = |a: f32, b: f32| Val::new(Type::F64, (a.to_bits() as u128) | ((b.to_bits() as u128) << 32));
        interp_check(
            &osv, &msv, "clamp_vec4_sysv",
            &[
                vec![pack_f64(-1.0, 0.5), pack_f64(2.0, 0.25), Val::f32(0.0), Val::f32(1.0)],
                vec![pack_f64(-0.0, f32::NAN), pack_f64(f32::INFINITY, 0.0), Val::f32(-0.0), Val::f32(1.0)],
            ],
        );

        // 4. Negative packed i64 soundness cases: bare sext low half, wrong shift, overlapping/volatile stores, aliasing store/load between halves, external use of packed word.
        let bad_base = r#"
func @bad(i64, i64, i64) export {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  s32 = iconst.i64 32
  a0 = load.i32 notrap a
  a1 = load.i32 notrap a+4
  a2 = load.i32 notrap a+8
  a3 = load.i32 notrap a+12
  b0 = load.i32 notrap b
  b1 = load.i32 notrap b+4
  b2 = load.i32 notrap b+8
  b3 = load.i32 notrap b+12
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = sext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  e2 = sext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  store notrap p0, dst
  store notrap p1, dst+8
  return
}
"#;
        let alias_mid = bad_base
            .replace("sext.i64", "uext.i64")
            .replace("  e2 = uext.i64 r2\n", "  store notrap p0, dst\n  mid = load.i32 notrap dst+4\n  r2m = iadd r2, mid\n  e2 = uext.i64 r2m\n")
            .replace("  store notrap p0, dst\n  store notrap p1, dst+8", "  store notrap p1, dst+8");
        for (label, src) in [
            ("sext_lo", bad_base.to_string()),
            ("wrong_shift", bad_base.replace("iconst.i64 32", "iconst.i64 16").replace("sext.i64", "uext.i64")),
            ("overlap_store", bad_base.replace("sext.i64", "uext.i64").replace("dst+8", "dst+4")),
            ("volatile_store", bad_base.replace("sext.i64", "uext.i64").replace("store notrap p0, dst", "store volatile p0, dst")),
            ("alias_between_stores", alias_mid),
        ] {
            let (orig, m, _) = run_slp_o3(&src, "bad");
            assert_eq!(v128_stores(body(&m, "bad")), 0, "{label}");
            for (x, y) in [(-5i32, 3i32), (1, -2), (i32::MIN, 7)] {
                let ba: Vec<u8> = [x, y, x, y].into_iter().flat_map(i32::to_le_bytes).collect();
                let bb: Vec<u8> = [y, x, y, x].into_iter().flat_map(i32::to_le_bytes).collect();
                check_buf_kernel(&orig, &m, "bad", &[&[0u8; 16], &ba, &bb], |pt| pt.iter().copied().map(Val::ptr).collect());
            }
        }
        let alias_ld = r#"
func @alias_ld(i64, i64, i32) export {
  noalias_args 0 1
block0(dst: i64, src: i64, k: i32):
  s32 = iconst.i64 32
  w0 = load.i64 notrap src
  store notrap k, src+12
  w1 = load.i64 notrap src+8
  a0 = trunc.i32 w0
  a1s = ushr w0, s32
  a1 = trunc.i32 a1s
  a2 = trunc.i32 w1
  a3s = ushr w1, s32
  a3 = trunc.i32 a3s
  r0 = iadd a0, k
  r1 = iadd a1, k
  r2 = iadd a2, k
  r3 = iadd a3, k
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  e2 = uext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  store notrap p0, dst
  store notrap p1, dst+8
  return
}
"#;
        let (oal, mal, _) = run_slp_o3(alias_ld, "alias_ld");
        assert_eq!(v128_loads(body(&mal, "alias_ld")), 0);
        let init_s = bytes_u64(&[0x0000_0002_0000_0001, 0x0000_0004_0000_0003]);
        for k in [0i32, 9, -7] {
            check_buf_kernel(&oal, &mal, "alias_ld", &[&[0u8; 16], &init_s], |pt| vec![Val::ptr(pt[0]), Val::ptr(pt[1]), Val::i32(k)]);
        }
        let shared_pack = bad_base
            .replace("func @bad(i64, i64, i64) export {", "func @bad(i64, i64, i64) -> i64 export {")
            .replace("sext.i64", "uext.i64")
            .replace("  return\n}", "  return p0\n}");
        let (osp, msp, _) = run_slp_o3(&shared_pack, "bad");
        for (x, y) in [(1i32, 2i32), (-10, 42)] {
            let ba: Vec<u8> = [x, y, x, y].into_iter().flat_map(i32::to_le_bytes).collect();
            let bb: Vec<u8> = [y, x, y, x].into_iter().flat_map(i32::to_le_bytes).collect();
            check_buf_kernel(&osp, &msp, "bad", &[&[0u8; 16], &ba, &bb], |pt| pt.iter().copied().map(Val::ptr).collect());
        }
    }

    // ---- 7. Horizontal reduce lane-shape preservation across unpack & bitcast ----

    #[test]
    fn slp_horizontal_reduce_preserves_lane_shape_across_unpack_and_bitcast() {
        let mk_i64_halves = |name: &str, op: &str, is_f32: bool, linear: bool| {
            let (rt, cast) = if is_f32 { ("f32", true) } else { ("i32", false) };
            let unpack = |w: &str, l0: usize, l1: usize| {
                if cast {
                    format!("  t{l0} = trunc.i32 {w}\n  a{l0} = bitcast.f32 t{l0}\n  h{l0} = ushr {w}, s32\n  t{l1} = trunc.i32 h{l0}\n  a{l1} = bitcast.f32 t{l1}\n")
                } else {
                    format!("  a{l0} = trunc.i32 {w}\n  h{l0} = ushr {w}, s32\n  a{l1} = trunc.i32 h{l0}\n")
                }
            };
            let tree = if linear {
                format!("  r0 = {op} a0, a1\n  r1 = {op} r0, a2\n  res = {op} r1, a3\n")
            } else {
                format!("  r0 = {op} a0, a1\n  r1 = {op} a2, a3\n  res = {op} r0, r1\n")
            };
            format!("func @{name}(i64) -> {rt} export {{\nblock0(p: i64):\n  s32 = iconst.i64 32\n  w0 = load.i64 notrap p\n  w1 = load.i64 notrap p+8\n{}{}{tree}  return res\n}}\n", unpack("w0", 0, 1), unpack("w1", 2, 3))
        };
        let mk_bc_loads = |name: &str, load_ty: &str, dst_ty: &str, op: &str| {
            let mut s = format!("func @{name}(i64) -> {dst_ty} export {{\nblock0(p: i64):\n");
            for k in 0..4 {
                let o = if k == 0 { String::new() } else { format!("+{}", k * 4) };
                s.push_str(&format!("  x{k} = load.{load_ty} notrap p{o}\n  a{k} = bitcast.{dst_ty} x{k}\n"));
            }
            s + &format!("  r0 = {op} a0, a1\n  r1 = {op} r0, a2\n  res = {op} r1, a3\n  return res\n}}\n")
        };
        let pack_u32 = |a: u32, b: u32| (a as u64) | ((b as u64) << 32);
        let pack_f32 = |a: f32, b: f32| pack_u32(a.to_bits(), b.to_bits());
        let i_bufs = [
            bytes_u64(&[pack_u32(1, 2), pack_u32(3, 4)]),
            bytes_u64(&[pack_u32(0xffff_ffff, 0x8000_0000), pack_u32(0x7fff_ffff, 0x1234_5678)]),
            bytes_u64(&[pack_f32(-1.5, 2.25), pack_f32(3.5, -0.125)]),
        ];
        let f_bufs = [
            bytes_u64(&[pack_f32(1.0, 2.5), pack_f32(-0.75, 4.125)]),
            bytes_u64(&[pack_f32(1e20, 1.0), pack_f32(-1e20, 3.0)]),
            bytes_u64(&[pack_f32(-0.0, f32::NAN), pack_f32(2.0, -3.5)]),
        ];

        for (name, src, pat, is_f) in [
            ("p1_iadd", mk_i64_halves("p1_iadd", "iadd", false, true), "vreduce_iadd.i32x4", false),
            ("p1_smax", mk_i64_halves("p1_smax", "smax", false, false), "vreduce_smax.i32x4", false),
            ("p1_smin", mk_i64_halves("p1_smin", "smin", false, false), "vreduce_smin.i32x4", false),
            ("p1_umin", mk_i64_halves("p1_umin", "umin", false, false), "vreduce_umin.i32x4", false),
            ("p1_umax", mk_i64_halves("p1_umax", "umax", false, false), "vreduce_umax.i32x4", false),
            ("p2_fadd", mk_i64_halves("p2_fadd", "fadd", true, true), "vreduce_fadd.f32x4", true),
            ("p2_fmin", mk_i64_halves("p2_fmin", "fmin", true, true), "vreduce_fmin.f32x4", true),
            ("p2_fmax", mk_i64_halves("p2_fmax", "fmax", true, true), "vreduce_fmax.f32x4", true),
            ("p16_iadd", mk_bc_loads("p16_iadd", "f32", "i32", "iadd"), "vreduce_iadd.i32x4", false),
            ("bc_fadd", mk_bc_loads("bc_fadd", "i32", "f32", "fadd"), "vreduce_fadd.f32x4", true),
            (
                "i128_fadd",
                "func @i128_fadd(i64) -> f32 export {\nblock0(p: i64):\n  c32 = iconst.i128 32\n  c64 = iconst.i128 64\n  c96 = iconst.i128 96\n  w = load.i128 notrap p\n  t0 = trunc.i32 w\n  a0 = bitcast.f32 t0\n  s1 = ushr w, c32\n  t1 = trunc.i32 s1\n  a1 = bitcast.f32 t1\n  s2 = ushr w, c64\n  t2 = trunc.i32 s2\n  a2 = bitcast.f32 t2\n  s3 = ushr w, c96\n  t3 = trunc.i32 s3\n  a3 = bitcast.f32 t3\n  r0 = fadd a0, a1\n  r1 = fadd r0, a2\n  res = fadd r1, a3\n  return res\n}\n".into(),
                "vreduce_fadd.f32x4",
                true,
            ),
        ] {
            let (orig, m, ch) = run_slp_o3(&src, name);
            assert!(ch && text(&m, name).contains(pat), "{name}: {pat}");
            for buf in if is_f { &f_bufs } else { &i_bufs } {
                check_buf_kernel(&orig, &m, name, &[buf], |pt| vec![Val::ptr(pt[0])]);
            }
        }

        // f64 arg unpack -> i32x4/f32x4 & i128 arg -> i32x4.
        let p18_i = mk_i64_halves("p18_i", "iadd", false, true)
            .replace("(i64) -> i32", "(f64, f64) -> i32")
            .replace("block0(p: i64):\n  s32 = iconst.i64 32\n  w0 = load.i64 notrap p\n  w1 = load.i64 notrap p+8", "block0(v0: f64, v1: f64):\n  s32 = iconst.i64 32\n  w0 = bitcast.i64 v0\n  w1 = bitcast.i64 v1");
        let p18_f = mk_i64_halves("p18_f", "fadd", true, true)
            .replace("(i64) -> f32", "(f64, f64) -> f32")
            .replace("block0(p: i64):\n  s32 = iconst.i64 32\n  w0 = load.i64 notrap p\n  w1 = load.i64 notrap p+8", "block0(v0: f64, v1: f64):\n  s32 = iconst.i64 32\n  w0 = bitcast.i64 v0\n  w1 = bitcast.i64 v1");
        let i128_arg = "func @i128_arg(i128) -> i32 export {\nblock0(w: i128):\n  c32 = iconst.i128 32\n  c64 = iconst.i128 64\n  c96 = iconst.i128 96\n  a0 = trunc.i32 w\n  s1 = ushr w, c32\n  a1 = trunc.i32 s1\n  s2 = ushr w, c64\n  a2 = trunc.i32 s2\n  s3 = ushr w, c96\n  a3 = trunc.i32 s3\n  t0 = iadd a0, a1\n  t1 = iadd t0, a2\n  res = iadd t1, a3\n  return res\n}\n";
        let pairs = [
            (pack_u32(10, 20), pack_u32(30, 40)),
            (pack_u32(0xdead_beef, 0x8000_0001), pack_u32(0x7fff_ffff, 0xcafe_babe)),
            (pack_f32(1e20, 1.0), pack_f32(-1e20, 2.5)),
            (pack_f32(-0.25, 3.5), pack_f32(1.75, -4.0)),
        ];
        let fargs: Vec<Vec<Val>> = pairs.iter().map(|&(w0, w1)| vec![Val::new(Type::F64, w0 as u128), Val::new(Type::F64, w1 as u128)]).collect();
        let i128args: Vec<Vec<Val>> = pairs.iter().map(|&(w0, w1)| vec![Val::new(Type::I128, (w0 as u128) | ((w1 as u128) << 64))]).collect();
        for (name, src, pat, args) in [("p18_i", p18_i.as_str(), "vreduce_iadd.i32x4", &fargs), ("p18_f", p18_f.as_str(), "vreduce_fadd.f32x4", &fargs), ("i128_arg", i128_arg, "vreduce_iadd.i32x4", &i128args)] {
            let (orig, m, ch) = run_slp_o3(src, name);
            assert!(ch && text(&m, name).contains(pat));
            interp_check(&orig, &m, name, args);
        }
    }

    // ---- 8. STLF volatile v128 loads, vertical matmul, and preheader hoisting ----

    #[test]
    fn stlf_volatile_v128_loads_matmul_and_preheader_hoist() {
        // 1. Scalar stores feeding volatile v128 load pack; unrelated slot / clobbered / cross-subsidy stay safe; bitcast.i64(f64) unwraps.
        let stlf_ok = "func @f(f32, f32, f32) -> f32 export {\n  ss0 = slot 16 align 16\nblock0(x: f32, y: f32, z: f32):\n  p = stack_addr ss0\n  one = fconst.f32 0x3f800000\n  store notrap stack x, p\n  store notrap stack y, p+4\n  store notrap stack z, p+8\n  store notrap stack one, p+12\n  v = load.v128 volatile p\n  r = extractlane.f32x4 v, 0\n  return r\n}\n";
        let (o1, m1, ch1) = run_slp_o3(stlf_ok, "f");
        let f1 = body(&m1, "f");
        assert!(ch1 && v128_stores(f1) == 1 && count_insts(f1, |d| matches!(*d, InstData::Store { value, .. } if f1.value_type(value) == Type::F32)) == 0);
        interp_check(&o1, &m1, "f", &[vec![Val::f32(1.25), Val::f32(-2.5), Val::f32(3.75)]]);

        let stlf_other = "func @f(f32, f32, f32, f32, i64) -> f32 export {\n  ss0 = slot 16 align 16\n  ss1 = slot 16 align 16\nblock0(x: f32, y: f32, z: f32, w: f32, out: i64):\n  p0 = stack_addr ss0\n  p1 = stack_addr ss1\n  a = fadd x, y\n  b = fmul x, y\n  c = fsub z, w\n  store notrap stack a, p0\n  store notrap stack b, p0+4\n  store notrap stack c, p0+8\n  store notrap stack w, p0+12\n  v = load.v128 volatile p1\n  r0 = extractlane.f32x4 v, 0\n  r1 = load.f32 notrap stack p0\n  store notrap a, out\n  r = fadd r0, r1\n  return r\n}\n";
        assert!(!run_slp_o3(stlf_other, "f").2);

        let stlf_clobber = "decl @clobber(i64) import nounwind\nfunc @f(f32, f32, f32, f32) -> f32 export {\n  ss0 = slot 16 align 16\nblock0(x: f32, y: f32, z: f32, w: f32):\n  p = stack_addr ss0\n  a = fadd x, y\n  b = fmul x, y\n  c = fsub z, w\n  store notrap stack a, p\n  store notrap stack b, p+4\n  store notrap stack c, p+8\n  store notrap stack w, p+12\n  call @clobber(p)\n  v = load.v128 volatile p\n  r = extractlane.f32x4 v, 0\n  return r\n}\n";
        assert!(!run_slp_o3(stlf_clobber, "f").2);

        let stlf_nosub = "func @f(f32, f32, f32, f32, f32, f32, f32, f32) -> f32 export {\n  ss0 = slot 16 align 16\n  ss1 = slot 16 align 16\nblock0(a0: f32, a1: f32, a2: f32, a3: f32, b0: f32, b1: f32, b2: f32, b3: f32):\n  p0 = stack_addr ss0\n  p1 = stack_addr ss1\n  s0 = fadd a0, b0\n  s1 = fadd a1, b1\n  s2 = fadd a2, b2\n  s3 = fadd a3, b3\n  store notrap stack s0, p1\n  store notrap stack s1, p1+4\n  store notrap stack s2, p1+8\n  store notrap stack s3, p1+12\n  store notrap stack a0, p0\n  store notrap stack b1, p0+4\n  store notrap stack a2, p0+8\n  store notrap stack b3, p0+12\n  v = load.v128 volatile p0\n  r0 = extractlane.f32x4 v, 0\n  r1 = load.f32 notrap stack p1\n  r = fadd r0, r1\n  return r\n}\n";
        let (_, mns, chns) = run_slp_o3(stlf_nosub, "f");
        assert!(chns && v128_stores(body(&mns, "f")) == 1);

        let stlf_bc = "func @f(f64, f64, f64, f64) -> f64 export {\n  ss0 = slot 16 align 16\nblock0(a0: f64, a1: f64, b0: f64, b1: f64):\n  p = stack_addr ss0\n  lo = fsub a0, b0\n  hi = fadd a1, b1\n  i0 = bitcast.i64 lo\n  i1 = bitcast.i64 hi\n  store notrap stack i0, p\n  store notrap stack i1, p+8\n  v = load.v128 volatile p\n  r = extractlane.f64x2 v, 0\n  return r\n}\n";
        let (obc, mbc, chbc) = run_slp_o3(stlf_bc, "f");
        let fbc = body(&mbc, "f");
        assert!(chbc && v128_stores(fbc) == 1 && count_insts(fbc, |d| matches!(*d, InstData::Unary { op: UnaryOp::Bitcast, .. })) == 0);
        interp_check(&obc, &mbc, "f", &[vec![Val::f64(1.5), Val::f64(-2.25), Val::f64(0.75), Val::f64(4.0)]]);

        // 2. Vertical store tree (2x4 matmul slice) feeding volatile v128 loads beats horizontal vreduce.
        let mut mm = String::from("func @f(v128, v128, v128, v128, v128, v128) -> f32 export {\n  ss0 = slot 32 align 16\nblock0(a0: v128, a1: v128, b0: v128, b1: v128, b2: v128, b3: v128):\n  p = stack_addr ss0\n");
        for r in 0..2 { for c in 0..4 { mm.push_str(&format!("  a{r}{c} = extractlane.f32x4 a{r}, {c}\n")); } }
        for r in 0..4 { for c in 0..4 { mm.push_str(&format!("  b{r}{c} = extractlane.f32x4 b{r}, {c}\n")); } }
        for r in 0..2 {
            for c in 0..4 {
                mm.push_str(&format!(
                    "  m{r}{c}0 = fmul a{r}0, b0{c}\n  m{r}{c}1 = fmul a{r}1, b1{c}\n  s{r}{c}1 = fadd m{r}{c}0, m{r}{c}1\n  m{r}{c}2 = fmul a{r}2, b2{c}\n  s{r}{c}2 = fadd s{r}{c}1, m{r}{c}2\n  m{r}{c}3 = fmul a{r}3, b3{c}\n  o{r}{c} = fadd s{r}{c}2, m{r}{c}3\n"
                ));
            }
        }
        for r in 0..2 {
            for c in 0..4 {
                let off = r * 16 + c * 4;
                let suf = if off == 0 { String::new() } else { format!("+{off}") };
                mm.push_str(&format!("  store notrap stack o{r}{c}, p{suf}\n"));
            }
        }
        mm.push_str("  v0 = load.v128 volatile p\n  v1 = load.v128 volatile p+16\n  r0 = extractlane.f32x4 v0, 0\n  r1 = extractlane.f32x4 v1, 3\n  r = fadd r0, r1\n  return r\n}\n");
        let (omm, mmm, chmm) = run_slp_o3(&mm, "f");
        let fmm = body(&mmm, "f");
        assert!(
            chmm && count_insts(fmm, |d| matches!(*d, InstData::VBinary { op: BinaryOp::Fadd, shape: VecShape::F32x4, .. })) == 6
                && count_insts(fmm, |d| matches!(d, InstData::VReduce { .. })) == 0
                && count_insts(fmm, |d| matches!(d, InstData::InsertLane { .. })) == 0
        );
        let mk_v4 = |vs: [f32; 4]| Val::new(Type::V128, vs.iter().enumerate().fold(0u128, |a, (k, &x)| a | ((x.to_bits() as u128) << (32 * k))));
        interp_check(&omm, &mmm, "f", &[vec![
            mk_v4([1.0, 2.0, -0.5, 0.25]), mk_v4([-1.5, 0.5, 3.0, -2.0]), mk_v4([0.5, -1.0, 2.0, 0.25]),
            mk_v4([1.25, 0.75, -0.5, 2.0]), mk_v4([-2.0, 1.5, 0.5, -1.25]), mk_v4([0.25, -0.75, 1.0, 3.0]),
        ]]);

        // 3. Preheader i64 loads fold into preheader load.v128, and loop-invariant scalar gather hoists out of loop body.
        let byref = "func @byref_loop(i64, i64) -> f32 export {\n  ss0 = slot 16 align 16\nblock0(p: i64, n: i64):\n  zero = fconst.f32 0x0\n  i0 = iconst.i64 0\n  w0 = load.i64 notrap readonly p\n  w1 = load.i64 notrap readonly p+8\n  s = stack_addr ss0\n  jump block1(i0, zero)\nblock1(i: i64, acc: f32):\n  cond = icmp ult i, n\n  brif cond, block2, block3\nblock2:\n  k1 = iconst.i64 1\n  i2 = iadd i, k1\n  store notrap stack w0, s\n  store notrap stack w1, s+8\n  v = load.v128 volatile s\n  e0 = extractlane.f32x4 v, 0\n  e1 = extractlane.f32x4 v, 1\n  e2 = extractlane.f32x4 v, 2\n  e3 = extractlane.f32x4 v, 3\n  s01 = fadd e0, e1\n  s23 = fadd e2, e3\n  sum = fadd s01, s23\n  acc2 = fadd acc, sum\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n";
        let (_, mbr, chbr) = run_slp_o3(byref, "byref_loop");
        let fbr = body(&mbr, "byref_loop");
        assert!(chbr && fbr.block_insts(fbr.entry_block().unwrap()).iter().any(|&i| matches!(*fbr.inst(i), InstData::Load { ty: Type::V128, .. })));
        assert!(!fbr.block_insts(Block::new(2)).iter().any(|&i| matches!(*fbr.inst(i), InstData::Splat { .. } | InstData::InsertLane { .. })));

        let sargs = "func @scalar_args_loop(f32, f32, f32, f32, i64) -> f32 export {\n  ss0 = slot 16 align 16\nblock0(x: f32, y: f32, z: f32, w: f32, n: i64):\n  zero = fconst.f32 0x0\n  i0 = iconst.i64 0\n  s = stack_addr ss0\n  jump block1(i0, zero)\nblock1(i: i64, acc: f32):\n  cond = icmp ult i, n\n  brif cond, block2, block3\nblock2:\n  k1 = iconst.i64 1\n  i2 = iadd i, k1\n  store notrap stack x, s\n  store notrap stack y, s+4\n  store notrap stack z, s+8\n  store notrap stack w, s+12\n  v = load.v128 volatile s\n  e0 = extractlane.f32x4 v, 0\n  acc2 = fadd acc, e0\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n";
        let (osa, msa, chsa) = run_slp_o3(sargs, "scalar_args_loop");
        let fsa = body(&msa, "scalar_args_loop");
        assert!(chsa && fsa.block_insts(fsa.entry_block().unwrap()).iter().any(|&i| matches!(*fsa.inst(i), InstData::InsertLane { .. })));
        assert!(!fsa.block_insts(Block::new(2)).iter().any(|&i| matches!(*fsa.inst(i), InstData::Splat { .. } | InstData::InsertLane { .. })));
        interp_check(&osa, &msa, "scalar_args_loop", &[vec![Val::f32(1.25), Val::f32(-0.5), Val::f32(2.0), Val::f32(1.0), Val::i64(5)]]);
    }

    // ---- 9. Target gating, owned-lane reuse, overlapping loads, serial FP chain, matvec, insertlane & shuffle fold ----

    #[test]
    fn slp_owned_lanes_overlapping_loads_serial_fp_matvec_and_shuffles() {
        // 1. i64 minmax SLP declined on x86-64, vectorized on AArch64.
        let clamp64 = "func @clamp_i64(ptr, ptr, i64, i64) export {\n  noalias_args 0 1\nblock0(src: ptr, dst: ptr, lo: i64, hi: i64):\n  x0 = load.i64 notrap src\n  x1 = load.i64 notrap src+8\n  a0 = smax x0, lo\n  a1 = smax x1, lo\n  b0 = smin a0, hi\n  b1 = smin a1, hi\n  store notrap b0, dst\n  store notrap b1, dst+8\n  return\n}\n";
        let has_i64_mm = |f: &Function| count_insts(f, |d| matches!(*d, InstData::VBinary { op: BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax, shape: VecShape::I64x2, .. })) > 0;
        let (_, mx, _) = run_slp_target(clamp64, true, false);
        let (_, ma, cha) = run_slp_target(clamp64, false, true);
        assert!(!has_i64_mm(body(&mx, "clamp_i64")) && cha && has_i64_mm(body(&ma, "clamp_i64")));

        // 2. Owned lanes reused via single intra-vector shuffle (reordered operands + splat f64 load lane), and overlapping loads stay scalar.
        let reord = "func @kernel(i64, f32) export {\nblock0(dst: i64, x: f32):\n  c0 = fconst.f32 0x3f800000\n  c1 = fconst.f32 0x40000000\n  c2 = fconst.f32 0x40400000\n  c3 = fconst.f32 0x40800000\n  d0 = fconst.f32 0x3f000000\n  d1 = fconst.f32 0x3e800000\n  d2 = fconst.f32 0xbf000000\n  d3 = fconst.f32 0xbe800000\n  p0 = fadd x, c0\n  p1 = fadd x, c1\n  p2 = fadd x, c2\n  p3 = fadd x, c3\n  store notrap p0, dst\n  store notrap p1, dst+4\n  store notrap p2, dst+8\n  store notrap p3, dst+12\n  q0 = fmul p3, d0\n  q1 = fmul p2, d1\n  q2 = fmul p1, d2\n  q3 = fmul p0, d3\n  store notrap q0, dst+16\n  store notrap q1, dst+20\n  store notrap q2, dst+24\n  store notrap q3, dst+28\n  return\n}\n";
        let (or, mr, chr) = run_pass_fn(reord, "kernel", "slp", O2);
        let tr = text(&mr, "kernel");
        assert!(chr && tr.matches("vfadd.f32x4").count() == 1 && tr.matches("shuffle").count() == 1 && tr.matches("vfmul.f32x4").count() == 1);
        for x in [0.0f32, 1.5, -2.25, f32::INFINITY, f32::NAN] {
            check_buf_kernel(&or, &mr, "kernel", &[&[0u8; 32]], |pt| vec![Val::ptr(pt[0]), Val::f32(x)]);
        }

        let f64_splat = "func @kernel(i64, i64) export {\n  noalias_args 0 1\nblock0(dst: i64, src: i64):\n  x = load.f64 notrap src\n  y = load.f64 notrap src+8\n  c1 = fconst.f64 0x3ff8000000000000\n  c2 = fconst.f64 0xc002000000000000\n  c3 = fconst.f64 0x400c000000000000\n  c4 = fconst.f64 0xc013000000000000\n  a = fadd x, c1\n  b = fadd y, c2\n  store notrap a, dst\n  store notrap b, dst+8\n  c = fmul x, c3\n  d = fmul x, c4\n  store notrap c, dst+16\n  store notrap d, dst+24\n  return\n}\n";
        let (ofs, mfs, chfs) = run_pass_fn(f64_splat, "kernel", "slp", O2);
        let tfs = text(&mfs, "kernel");
        assert!(chfs && tfs.matches("load.v128").count() == 1 && tfs.matches("vfadd.f64x2").count() == 1 && tfs.matches("shuffle").count() == 1 && tfs.matches("vfmul.f64x2").count() == 1);
        for (x, y) in [(1.5f64, -2.0f64), (-0.0, f64::NAN), (f64::INFINITY, 4.25)] {
            check_buf_kernel(&ofs, &mfs, "kernel", &[&[0u8; 32], &bytes_f64(&[x, y])], |pt| vec![Val::ptr(pt[0]), Val::ptr(pt[1])]);
        }

        let overlap = "func @kernel(i64, i64) export {\n  noalias_args 0 1\nblock0(dst: i64, src: i64):\n  k0 = fconst.f32 0x3f800000\n  k1 = fconst.f32 0x40000000\n  k2 = fconst.f32 0x40400000\n  k3 = fconst.f32 0x40800000\n  k4 = fconst.f32 0x3f000000\n  k5 = fconst.f32 0x3e800000\n  k6 = fconst.f32 0xbf000000\n  k7 = fconst.f32 0xbe800000\n  l0 = load.f32 notrap src\n  l1 = load.f32 notrap src+4\n  l2 = load.f32 notrap src+8\n  l3 = load.f32 notrap src+12\n  l4 = load.f32 notrap src+16\n  a0 = fmul l0, k0\n  a1 = fmul l1, k1\n  a2 = fmul l2, k2\n  a3 = fmul l3, k3\n  store notrap a0, dst\n  store notrap a1, dst+4\n  store notrap a2, dst+8\n  store notrap a3, dst+12\n  b0 = fmul l1, k4\n  b1 = fmul l2, k5\n  b2 = fmul l3, k6\n  b3 = fmul l4, k7\n  store notrap b0, dst+16\n  store notrap b1, dst+20\n  store notrap b2, dst+24\n  store notrap b3, dst+28\n  return\n}\n";
        let (ool, mol, chol) = run_pass_fn(overlap, "kernel", "slp", O2);
        let tol = text(&mol, "kernel");
        assert!(chol && tol.matches("load.v128").count() == 1 && !tol.contains("load.v128 notrap src+4") && tol.matches("vfmul.f32x4").count() == 1);
        for vals in [[1.0f32, 2.0, 3.0, 4.0, 5.0], [-0.0, -1.5, f32::INFINITY, f32::NAN, 2.25]] {
            check_buf_kernel(&ool, &mol, "kernel", &[&[0u8; 32], &bytes_f32(&vals)], |pt| vec![Val::ptr(pt[0]), Val::ptr(pt[1])]);
        }

        // 3. Serial float dependency chain stays scalar under both slp and pipeline_late(O3).
        let serial_fp = "func @kernel(i64, i64) -> f32 export {\n  noalias_args 0\nblock0(p: i64, n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  two = iconst.i64 2\n  k = fconst.f32 0x3f800001\n  init = fconst.f32 0x00000000\n  jump block1(zero, init)\nblock1(i: i64, acc: f32):\n  more = icmp ult i, n\n  brif more, block2, block3\nblock2:\n  off = ishl i, two\n  addr = iadd p, off\n  x = load.f32 notrap addr\n  m = fmul acc, k\n  a = fadd m, x\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}\n";
        let (osfp, msfp, chsfp) = run_pass_fn(serial_fp, "kernel", "slp", O3);
        assert!(!chsfp);
        let mut piped = osfp.clone();
        let decls = piped.decls.clone();
        crate::run_passes(crate::pipeline_late(O3), piped.bodies[0].as_mut().unwrap(), &crate::PassCtx { decls: &decls, level: O3, attrs: None });
        verify_module(&piped).unwrap();
        for m in [&msfp, &piped] {
            let t = text(m, "kernel");
            for bad in ["vfmul", "vfadd", "vreduce", "insertlane", "shuffle"] { assert!(!t.contains(bad), "{bad}\n{t}"); }
        }
        for vals in [[1e20f32, -1e20, 1.0, 2.0], [-0.0, 1.5, f32::NAN, -f32::INFINITY], [0.0, 2.25, -3.5, 4.75]] {
            let buf = bytes_f32(&vals);
            for n in 0..=4i64 {
                check_buf_kernel(&osfp, &msfp, "kernel", &[&buf], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]);
                check_buf_kernel(&osfp, &piped, "kernel", &[&buf], |pt| vec![Val::ptr(pt[0]), Val::i64(n)]);
            }
        }

        // 4. Splat-load group propagates align16 and reuses 4 broadcast shuffles (4x4 matvec).
        let mut mv = String::from("func @matvec(i64, i64, i64) export {\nblock0(dst: i64, v: i64, m: i64):\n");
        let vn = ["vx", "vy", "vz", "vw"];
        for c in 0..4 {
            let (al, o) = (if c == 0 { "align16 " } else { "" }, if c == 0 { String::new() } else { format!("+{}", c * 4) });
            mv.push_str(&format!("  {} = load.f32 notrap aligned {al}v{o}\n", vn[c]));
        }
        for r in 0..4 {
            for c in 0..4 {
                let off = r * 16 + c * 4;
                let (al, o) = (if c == 0 { "align16 " } else { "" }, if off == 0 { String::new() } else { format!("+{off}") });
                mv.push_str(&format!("  m{r}{c} = load.f32 notrap aligned {al}m{o}\n"));
            }
        }
        let rn = ["a", "b", "c", "d"];
        for r in 0..4 { for c in 0..4 { mv.push_str(&format!("  {}{c} = fmul m{r}{c}, {}\n", rn[r], vn[r])); } }
        for c in 0..4 {
            let (al, o) = (if c == 0 { "align16 " } else { "" }, if c == 0 { String::new() } else { format!("+{}", c * 4) });
            mv.push_str(&format!("  s{c} = fadd a{c}, b{c}\n  t{c} = fadd s{c}, c{c}\n  r{c} = fadd t{c}, d{c}\n  store notrap aligned {al}r{c}, dst{o}\n"));
        }
        mv.push_str("  return\n}\n");
        let mut mmv = parse(&mv);
        mmv.decls.x86_64 = true;
        let decls = mmv.decls.clone();
        assert!(crate::run_pass("slp", mmv.bodies[0].as_mut().unwrap(), &crate::PassCtx { decls: &decls, level: O3, attrs: None }));
        verify_module(&mmv).unwrap();
        let fmv = body(&mmv, "matvec");
        let al_loads = count_insts(fmv, |d| matches!(*d, InstData::Load { ty: Type::V128, flags, .. } if flags.contains(MemFlags::ALIGNED) && flags.contains(MemFlags::ALIGN16)));
        let al_stores = count_insts(fmv, |d| matches!(*d, InstData::Store { flags, value, .. } if fmv.value_type(value) == Type::V128 && flags.contains(MemFlags::ALIGNED) && flags.contains(MemFlags::ALIGN16)));
        assert_eq!((al_loads, count_insts(fmv, |d| matches!(d, InstData::Shuffle { .. })), al_stores), (5, 4, 1));

        // 5. InsertLane chain seeds SLP & identical bijective vbin shuffles fold to one.
        let ins = "func @insert_chain(i64, i64) -> v128 export {\nblock0(a: i64, b: i64):\n  a0 = load.f32 notrap a\n  a1 = load.f32 notrap a+4\n  a2 = load.f32 notrap a+8\n  a3 = load.f32 notrap a+12\n  b0 = load.f32 notrap b\n  b1 = load.f32 notrap b+4\n  b2 = load.f32 notrap b+8\n  b3 = load.f32 notrap b+12\n  s0 = fadd a0, b0\n  s1 = fadd a1, b1\n  s2 = fadd a2, b2\n  s3 = fadd a3, b3\n  z = vconst 0, 0\n  v0 = insertlane.f32x4 z, s0, 0\n  v1 = insertlane.f32x4 v0, s1, 1\n  v2 = insertlane.f32x4 v1, s2, 2\n  v3 = insertlane.f32x4 v2, s3, 3\n  return v3\n}\n";
        let mut mins = parse(ins);
        mins.decls.x86_64 = true;
        let decls = mins.decls.clone();
        assert!(crate::run_pass("slp", mins.bodies[0].as_mut().unwrap(), &crate::PassCtx { decls: &decls, level: O3, attrs: None }));
        verify_module(&mins).unwrap();
        assert!(count_insts(body(&mins, "insert_chain"), |d| matches!(*d, InstData::VBinary { op: BinaryOp::Fadd, shape: VecShape::F32x4, .. })) > 0);

        let rev = "func @rev_add(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  sa = shuffle a, a, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]\n  sb = shuffle b, b, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]\n  r = vfadd.f32x4 sa, sb\n  return r\n}\n";
        let mut mrev = parse(rev);
        super::fold_vbin_shuffles(mrev.bodies[0].as_mut().unwrap());
        verify_module(&mrev).unwrap();
        assert_eq!(count_insts(body(&mrev, "rev_add"), |d| matches!(d, InstData::Shuffle { .. })), 1);
    }

    // ---- 10. AArch64 narrow SLP (i8x16 / i16x8 bundles, filters, alignment, negatives, rollback, ext uses, pipeline) ----

    #[test]
    fn aarch64_narrow_slp_bundles_filters_alignment_negatives_and_pipeline() {
        // 1. Contiguous binary ops pack on AArch64 only; declined on x86-64 / generic.
        for (shape, ty, lanes, esz) in [(VecShape::I8x16, "i8", 16usize, 1i64), (VecShape::I16x8, "i16", 8, 2)] {
            for (op_name, op) in [("iadd", BinaryOp::Iadd), ("isub", BinaryOp::Isub), ("band", BinaryOp::Band), ("bor", BinaryOp::Bor), ("bxor", BinaryOp::Bxor)] {
                let src = narrow_stores_fn("f", ty, op_name, esz, &narrow_offsets(lanes, esz), NOTRAP, true);
                let (_, m, ch) = run_slp_target(&src, false, true);
                let f = body(&m, "f");
                assert!(ch && count_insts(f, |d| matches!(*d, InstData::VBinary { op: o, shape: s, .. } if o == op && s == shape)) == 1);
                assert_eq!((v128_loads(f), v128_stores(f)), (2, 1));
            }
            let src = narrow_stores_fn("f", ty, "iadd", esz, &narrow_offsets(lanes, esz), NOTRAP, true);
            for (x86, arm) in [(true, false), (false, false)] {
                let (_, m, ch) = run_slp_target(&src, x86, arm);
                assert!(!ch && v128_loads(body(&m, "f")) == 0 && v128_stores(body(&m, "f")) == 0);
            }
        }

        // 2. Integer filters (imul/smin/smax/umin/umax/ineg/bnot) refine with 17th canary byte.
        let test_pairs = [
            (0x0080_8000_ff7f_ffffu64, 0x7fff_00ff_ffff_8080u64),
            (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64),
            (0, u64::MAX),
            (0x7f80_7f80_7f80_7f80u64, 0x0101_0101_0101_0101u64),
        ];
        for (ty, shape, w) in [("i8", "i8x16", 1i64), ("i16", "i16x8", 2)] {
            let lanes = (16 / w) as usize;
            for (op, unary) in [("imul", false), ("smin", false), ("smax", false), ("umin", false), ("umax", false), ("ineg", true), ("bnot", true)] {
                let mut src = narrow_stores_fn("f", ty, op, w, &narrow_offsets(lanes, w), NOTRAP, true);
                if unary {
                    for k in 0..lanes {
                        src = src
                            .replace(&format!("  r{k} = load.{ty} notrap b{}\n", if k == 0 { String::new() } else { format!("+{}", k as i64 * w) }), "")
                            .replace(&format!("{op} l{k}, r{k}"), &format!("{op}.{ty} l{k}"));
                    }
                }
                let (orig, m, ch) = run_slp_target(&src, false, true);
                let ir = text(&m, "f");
                assert!(ch && ir.contains(&format!("v{op}.{shape}")) && ir.matches("load.v128").count() == if unary { 1 } else { 2 });
                assert!(!run_slp_target(&src, true, false).2);
                let mut dst = [0u8; 32];
                dst[16] = 195;
                for &(x, y) in &test_pairs {
                    check_buf_kernel(&orig, &m, "f", &[&bytes_u64(&[x, y]), &bytes_u64(&[y, x]), &dst], |pt| pt.iter().copied().map(Val::ptr).collect());
                }
            }
        }

        // 3. Canary refinement for i8/i16 iadd & alignment flag preservation (aligned vs aligned align16).
        let offsets16 = narrow_offsets(16, 1);
        for (ty, w, pat) in [("i8", 1i64, "viadd.i8x16"), ("i16", 2, "viadd.i16x8")] {
            let src = narrow_stores_fn("f", ty, "iadd", w, &narrow_offsets((16 / w) as usize, w), NOTRAP, true);
            let (orig, m, ch) = run_slp_target(&src, false, true);
            let f = body(&m, "f");
            assert!(ch && v128_stores(f) == 1 && count_insts(f, |d| matches!(*d, InstData::Store { value, .. } if matches!(f.value_type(value), Type::I8 | Type::I16))) == 0 && text(&m, "f").contains(pat));
            let mut dst = [0u8; 32];
            dst[16] = 90;
            for &(x, y) in &test_pairs {
                check_buf_kernel(&orig, &m, "f", &[&bytes_u64(&[x, y]), &bytes_u64(&[y, y]), &dst], |pt| pt.iter().copied().map(Val::ptr).collect());
            }
        }
        for (flags, want_al16) in [(("notrap aligned ", "notrap aligned "), false), (("notrap aligned align16 ", "notrap aligned "), true)] {
            let (_, m, ch) = run_slp_target(&narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, flags, true), false, true);
            let f = body(&m, "f");
            assert!(ch && v128_loads(f) == 2 && v128_stores(f) == 1);
            for (_, i) in f.layout_insts() {
                match *f.inst(i) {
                    InstData::Load { ty: Type::V128, flags: fl, .. } => {
                        assert!(fl.contains(MemFlags::NOTRAP) && fl.contains(MemFlags::ALIGNED) == want_al16 && fl.contains(MemFlags::ALIGN16) == want_al16);
                    }
                    InstData::Store { flags: fl, value, .. } if f.value_type(value) == Type::V128 => {
                        assert!(fl.contains(MemFlags::NOTRAP) && fl.contains(MemFlags::ALIGNED) == want_al16 && fl.contains(MemFlags::ALIGN16) == want_al16);
                    }
                    _ => {}
                }
            }
        }

        // 4. Negative controls: duplicate offset, volatile, partial run (15/7), hole, mixed ops, udiv, strided loads, may-alias, intervening store.
        let mut mixed = narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, NOTRAP, true);
        for k in (1..16).step_by(2) { mixed = mixed.replace(&format!("  s{k} = iadd"), &format!("  s{k} = isub")); }
        let hole = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let clobber_src = narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, NOTRAP, true)
            .replace("  store notrap s0, d\n", "  store notrap s0, d\n  store notrap s0, a+1\n");
        for neg in [
            narrow_stores_fn("f", "i16", "iadd", 2, &[0, 2, 4, 6, 8, 10, 12, 12], NOTRAP, true),
            narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, ("volatile ", "notrap "), true),
            narrow_stores_fn("f", "i8", "iadd", 1, &narrow_offsets(15, 1), NOTRAP, true),
            narrow_stores_fn("f", "i16", "iadd", 2, &narrow_offsets(7, 2), NOTRAP, true),
            narrow_stores_fn("f", "i8", "iadd", 1, &hole, NOTRAP, true),
            mixed,
            narrow_stores_fn("f", "i8", "udiv", 1, &offsets16, NOTRAP, true),
            narrow_stores_fn("f", "i8", "iadd", 2, &offsets16, NOTRAP, true),
            narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, NOTRAP, false),
            clobber_src,
        ] {
            let (_, m, ch) = run_slp_target(&neg, false, true);
            assert!(!ch && v128_loads(body(&m, "f")) == 0 && v128_stores(body(&m, "f")) == 0);
        }

        // 5. Rollback of failed first group leaves second valid group packed and refines.
        let mut rb = String::from("func @rollback(i64, i64, i64, i64) export {\n  noalias_args 0 1 2 3\nblock0(a: i64, b: i64, c: i64, d: i64):\n");
        for k in 0..16 { rb.push_str(&format!("  la{k} = load.i8 notrap a+{}\n  ra{k} = load.i8 notrap b+{}\n  sa{k} = iadd la{k}, ra{k}\n  store notrap sa{k}, d+{k}\n", k * 2, k * 2)); }
        for k in 0..16 { rb.push_str(&format!("  lb{k} = load.i8 notrap b+{k}\n  rb{k} = load.i8 notrap c+{k}\n  sb{k} = iadd lb{k}, rb{k}\n  store notrap sb{k}, d+{}\n", 32 + k)); }
        rb.push_str("  return\n}\n");
        let (orb, mrb, chrb) = run_slp_target(&rb, false, true);
        let frb = body(&mrb, "rollback");
        assert!(chrb && v128_stores(frb) == 1 && count_insts(frb, |d| matches!(*d, InstData::Store { value, .. } if frb.value_type(value) == Type::I8)) == 16);
        for (x, y) in [(0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64), (0x8080_8080_8080_8080, 0x7f7f_7f7f_7f7f_7f7f)] {
            check_buf_kernel(&orb, &mrb, "rollback", &[&bytes_u64(&[x, y, x, y]), &bytes_u64(&[y, x, y, x]), &bytes_u64(&[x, y, x, y]), &[0u8; 64]], |pt| pt.iter().copied().map(Val::ptr).collect());
        }

        // 6. External lane use inserts one extractlane.i8x16 and refines; pipeline gate enables AArch64 only.
        let ext_src = narrow_stores_fn("ext", "i8", "iadd", 1, &offsets16, NOTRAP, true)
            .replace("func @ext(i64, i64, i64) export {", "func @ext(i64, i64, i64) -> i8 export {")
            .replace("  return\n}\n", "  return s7\n}\n");
        let (oext, mext, chext) = run_slp_target(&ext_src, false, true);
        assert!(chext && count_insts(body(&mext, "ext"), |d| matches!(d, InstData::ExtractLane { shape: VecShape::I8x16, .. })) == 1);
        for (x, y) in [(0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64), (0xffff_0000_ffff_0000, 0x1111_2222_3333_4444)] {
            check_buf_kernel(&oext, &mext, "ext", &[&bytes_u64(&[x, y]), &bytes_u64(&[y, x]), &[0u8; 16]], |pt| pt.iter().copied().map(Val::ptr).collect());
        }
        let pipe_src = narrow_stores_fn("bytes", "i8", "iadd", 1, &offsets16, NOTRAP, true);
        assert!(text(&opt_target(&pipe_src, O2, "aarch64-apple-darwin"), "bytes").contains("viadd.i8x16"));
        assert!(!text(&opt_target(&pipe_src, O2, "x86_64-unknown-linux-gnu"), "bytes").contains("viadd.i8x16"));
    }
}
