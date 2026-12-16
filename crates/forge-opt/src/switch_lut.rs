//! Lower dense constant-producing `switch`es and `brif` equality chains to
//! linear range checks or compact read-only lookup tables.
//!
//! Large enum-to-int and enum-to-`&'static str` `match` expressions (error
//! codes, AST/CSS property names, feature flags) otherwise compile to jump
//! tables with hundreds of code arms or long compare chains in `.text`.
//! Replacing them with a range check (when outputs are linear in the input)
//! or minimal-width `DataKind::ReadOnly` lookup tables shrinks `.text` by
//! 50-100x, reduces total binary size, speeds up downstream codegen, and
//! replaces indirect branches with O(1) loads or `select`s.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::{make1, make_const, remove_unreachable_blocks};

/// Maximum lookup-table span (`max - min + 1`).
const MAX_SPAN: u64 = 1024;
/// Minimum case count for integer lookup tables or linear range folds.
const MIN_INT_CASES: usize = 4;
/// Minimum case count for 64-bit pointer (`SymbolAddr`) lookup tables, so
/// `.text` + `.data.rel.ro` total binary size shrinks too.
const MIN_SYM_CASES: usize = 6;
/// Maximum output columns per switch (covers scalars and `(ptr, len)` slices).
const MAX_COLS: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ConstVal {
    Int(Type, u64),
    Sym(Symbol, i32),
}

impl ConstVal {
    fn ty(self, ptr_ty: Type) -> Type {
        match self {
            Self::Int(ty, _) => ty,
            Self::Sym(_, _) => ptr_ty,
        }
    }
}

type ArmVals = SmallVec<[ConstVal; MAX_COLS]>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmDest {
    Return,
    Jump(Block),
}

/// Inspect a case target `bc` (following empty forwarding jumps) and check if
/// it unconditionally either returns constants or jumps to a single join block
/// with constant arguments. Also appends every traversed arm block to `visited`.
fn inspect_arm(
    f: &Function,
    bc: BlockCall,
    decls: &ModuleDecls,
    visited: &mut SmallVec<[Block; 4]>,
) -> Option<(ArmDest, ArmVals)> {
    let mut cur_block = bc.block;
    let mut cur_args: SmallVec<[Value; 4]> = f.list(bc.args).iter().copied().collect();
    let mut bindings: FxHashMap<Value, Value> = FxHashMap::default();

    for _ in 0..4 {
        visited.push(cur_block);
        let params = f.block_params(cur_block);
        if params.len() != cur_args.len() {
            return None;
        }
        for (&p, &a) in params.iter().zip(&cur_args) {
            let resolved = bindings.get(&a).copied().unwrap_or(a);
            bindings.insert(p, resolved);
        }
        let insts = f.block_insts(cur_block);
        let (&term, body) = insts.split_last()?;
        for &i in body {
            match *f.inst(i) {
                InstData::Iconst { .. } | InstData::SymbolAddr { .. } => {}
                InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. } => {}
                _ => return None,
            }
        }
        let eval = |v: Value| -> Option<ConstVal> {
            let v = bindings.get(&v).copied().unwrap_or(v);
            eval_const(f, v, decls, 0)
        };
        match *f.inst(term) {
            InstData::Return { args } => {
                let list = f.list(args);
                if list.is_empty() || list.len() > MAX_COLS {
                    return None;
                }
                let mut vals = ArmVals::new();
                for &v in list {
                    vals.push(eval(v)?);
                }
                return Some((ArmDest::Return, vals));
            }
            InstData::Jump { dest } => {
                let dargs = f.list(dest.args);
                if !dargs.is_empty() && dargs.len() <= MAX_COLS {
                    let mut vals = ArmVals::new();
                    let mut all_const = true;
                    for &v in dargs {
                        if let Some(c) = eval(v) {
                            vals.push(c);
                        } else {
                            all_const = false;
                            break;
                        }
                    }
                    if all_const {
                        // Also check if `dest.block` itself is just a `return params`
                        // trampoline so mixed direct-return and jump-to-return arms unify.
                        if let Some(ret_vals) = trivial_return_block(f, dest.block, &vals) {
                            visited.push(dest.block);
                            return Some((ArmDest::Return, ret_vals));
                        }
                        return Some((ArmDest::Jump(dest.block), vals));
                    }
                }
                cur_block = dest.block;
                cur_args = dargs.iter().map(|&v| bindings.get(&v).copied().unwrap_or(v)).collect();
            }
            _ => return None,
        }
    }
    None
}

fn trivial_return_block(f: &Function, b: Block, incoming: &ArmVals) -> Option<ArmVals> {
    let insts = f.block_insts(b);
    if insts.len() != 1 {
        return None;
    }
    let InstData::Return { args } = *f.inst(insts[0]) else {
        return None;
    };
    let params = f.block_params(b);
    let rargs = f.list(args);
    if rargs.len() != params.len() || rargs.len() != incoming.len() {
        return None;
    }
    let mut out = ArmVals::new();
    for &ra in rargs {
        let pos = params.iter().position(|&p| f.resolve(ra) == p)?;
        out.push(incoming[pos]);
    }
    Some(out)
}

fn eval_const(f: &Function, v: Value, decls: &ModuleDecls, depth: u8) -> Option<ConstVal> {
    if depth > 4 {
        return None;
    }
    let v = f.resolve(v);
    let d = f.value_inst_data(v)?;
    match *d {
        InstData::Iconst { ty, imm } if ty.is_int() && ty.bits() <= 64 => {
            Some(ConstVal::Int(ty, (imm as u64) & ty.mask()))
        }
        InstData::SymbolAddr { sym: Symbol::Data(did), offset } => {
            if decls.ptr_32 || decls.datas.get(did.index()).is_none() {
                return None;
            }
            Some(ConstVal::Sym(Symbol::Data(did), offset))
        }
        InstData::Unary { op: UnaryOp::NonNull, arg, .. } => eval_const(f, arg, decls, depth + 1),
        InstData::Unary { op: UnaryOp::Uext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let ConstVal::Int(src_ty, imm) = eval_const(f, arg, decls, depth + 1)? else {
                return None;
            };
            Some(ConstVal::Int(ty, (imm & src_ty.mask()) & ty.mask()))
        }
        InstData::Unary { op: UnaryOp::Trunc, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let ConstVal::Int(_, imm) = eval_const(f, arg, decls, depth + 1)? else {
                return None;
            };
            Some(ConstVal::Int(ty, imm & ty.mask()))
        }
        InstData::Unary { op: UnaryOp::Sext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let ConstVal::Int(src_ty, imm) = eval_const(f, arg, decls, depth + 1)? else {
                return None;
            };
            let bits = src_ty.bits();
            let shift = 64 - bits;
            let signed = (((imm << shift) as i64) >> shift) as u64;
            Some(ConstVal::Int(ty, signed & ty.mask()))
        }
        _ => None,
    }
}

fn is_unreachable_trap(f: &Function, bc: BlockCall) -> bool {
    if !f.list(bc.args).is_empty() {
        return false;
    }
    let insts = f.block_insts(bc.block);
    insts.len() == 1 && matches!(*f.inst(insts[0]), InstData::Trap { code } if code.0 == 1)
}

/// Recognized branch equality test on an integer value `x`: `x == k` jumps to
/// `hit`, otherwise `miss`.
fn match_eq_brif(f: &Function, b: Block, expected_arg: Option<Value>) -> Option<(Value, u64, BlockCall, BlockCall)> {
    let insts = f.block_insts(b);
    let &term = insts.last()?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else {
        return None;
    };
    let cond = f.resolve(cond);
    // Pattern 1: `brif x, nonzero_dest, zero_dest` (tests `x == 0`).
    let ty = f.value_type(cond);
    if ty.is_int()
        && ty.bits() <= 64
        && expected_arg.is_none_or(|a| a == cond)
        && !matches!(f.value_inst_data(cond), Some(InstData::Icmp { .. }))
    {
        return Some((cond, 0, else_dest, then_dest));
    }
    // Pattern 2: `c = icmp eq/ne x, k; brif c, ...`.
    let InstData::Icmp { cc, args: [lhs, rhs] } = *f.value_inst_data(cond)? else {
        return None;
    };
    if !matches!(cc, IntCC::Eq | IntCC::Ne) {
        return None;
    }
    let (lhs, rhs) = (f.resolve(lhs), f.resolve(rhs));
    let (x, k) = if let Some(k) = f.iconst_value(rhs) {
        (lhs, k as u64)
    } else {
        let k = f.iconst_value(lhs)?;
        (rhs, k as u64)
    };
    let xty = f.value_type(x);
    if !xty.is_int() || xty.bits() > 64 || expected_arg.is_some_and(|a| a != x) {
        return None;
    }
    let k = k & xty.mask();
    let (hit, miss) = if cc == IntCC::Eq {
        (then_dest, else_dest)
    } else {
        (else_dest, then_dest)
    };
    Some((x, k, hit, miss))
}

type BrifChain = (Value, Vec<(u64, BlockCall)>, BlockCall, Vec<Block>);

/// Walk a linear `brif(icmp eq x, k)` chain starting at `start` and extract
/// `(arg, cases, default, intermediate_blocks)` if it has >= `MIN_INT_CASES`
/// cases and every intermediate block is side-effect-free with a single pred.
fn match_brif_chain(f: &Function, start: Block, preds: &[u32]) -> Option<BrifChain> {
    let (arg, k0, hit0, mut cur_miss) = match_eq_brif(f, start, None)?;
    let mut cases = vec![(k0, hit0)];
    let mut seen_keys = rustc_hash::FxHashSet::default();
    seen_keys.insert(k0);
    let mut visited = rustc_hash::FxHashSet::default();
    visited.insert(start);
    let mut intermediates = Vec::new();

    while cur_miss.args.is_empty() && f.block_params(cur_miss.block).is_empty() {
        let nb = cur_miss.block;
        if preds[nb.index()] != 1 || !visited.insert(nb) {
            break;
        }
        let insts = f.block_insts(nb);
        let Some((&_term, body)) = insts.split_last() else {
            break;
        };
        if !body.iter().all(|&i| matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. })) {
            break;
        }
        let Some((_, k, hit, next_miss)) = match_eq_brif(f, nb, Some(arg)) else {
            break;
        };
        intermediates.push(nb);
        if seen_keys.insert(k) {
            cases.push((k, hit));
        }
        cur_miss = next_miss;
        if cases.len() >= MAX_SPAN as usize {
            break;
        }
    }
    if cases.len() < MIN_INT_CASES {
        return None;
    }
    Some((arg, cases, cur_miss, intermediates))
}

#[derive(Clone, Copy)]
enum ColPlan {
    /// Every entry has the same constant.
    Const(ConstVal),
    /// Linear integer function of `idx = arg - min`: `base + step * idx`
    /// (in `res_ty`, wrapping).
    Linear { res_ty: Type, base: u64, step: i64 },
    /// Compact read-only integer table (`store_ty` widened via `signed` to `res_ty`).
    IntTable { res_ty: Type, store_ty: Type, signed: bool },
    /// 64-bit read-only pointer table (`SymbolAddr`).
    SymTable,
}

fn plan_column(vals: &[ConstVal], ptr_ty: Type, cases_len: usize) -> Option<ColPlan> {
    let first = vals[0];
    if vals.iter().all(|&v| v == first) {
        return Some(ColPlan::Const(first));
    }
    match first {
        ConstVal::Int(res_ty, b0) => {
            if !vals.iter().all(|v| matches!(v, ConstVal::Int(t, _) if *t == res_ty)) {
                return None;
            }
            let mask = res_ty.mask();
            // Check linear formula: `v[i] == (b0 + step * i) & mask` for small steps.
            if vals.len() >= 2 {
                let ConstVal::Int(_, b1) = vals[1] else { unreachable!() };
                for step in [1i64, -1, 2, -2, 4, 8] {
                    if b0.wrapping_add(step as u64) & mask == b1 {
                        let ok = vals.iter().enumerate().all(|(i, &v)| {
                            let ConstVal::Int(_, x) = v else { return false };
                            b0.wrapping_add((step as u64).wrapping_mul(i as u64)) & mask == x
                        });
                        if ok {
                            return Some(ColPlan::Linear { res_ty, base: b0, step });
                        }
                    }
                }
            }
            // Pick narrowest integer storage type (unsigned first, then signed).
            let mut max_u = 0u64;
            let mut min_s = i64::MAX;
            let mut max_s = i64::MIN;
            let shift = 64 - res_ty.bits();
            for &v in vals {
                let ConstVal::Int(_, x) = v else { unreachable!() };
                max_u = max_u.max(x);
                let sx = ((x << shift) as i64) >> shift;
                min_s = min_s.min(sx);
                max_s = max_s.max(sx);
            }
            let (store_ty, signed) = if res_ty == Type::I8 || max_u <= u8::MAX as u64 {
                (Type::I8, false)
            } else if min_s >= i8::MIN as i64 && max_s <= i8::MAX as i64 {
                (Type::I8, true)
            } else if res_ty == Type::I16 || max_u <= u16::MAX as u64 {
                (Type::I16, false)
            } else if min_s >= i16::MIN as i64 && max_s <= i16::MAX as i64 {
                (Type::I16, true)
            } else if res_ty == Type::I32 || max_u <= u32::MAX as u64 {
                (Type::I32, false)
            } else if min_s >= i32::MIN as i64 && max_s <= i32::MAX as i64 {
                (Type::I32, true)
            } else {
                (Type::I64, false)
            };
            Some(ColPlan::IntTable { res_ty, store_ty, signed })
        }
        ConstVal::Sym(_, _) => {
            if ptr_ty != Type::I64
                || cases_len < MIN_SYM_CASES
                || cases_len * 4 < vals.len() * 3
                || !vals.iter().all(|v| matches!(v, ConstVal::Sym(Symbol::Data(_), _) | ConstVal::Int(Type::I64, 0)))
            {
                return None;
            }
            Some(ColPlan::SymTable)
        }
    }
}

fn plan_column_nullable_sym(vals: &[ConstVal], ptr_ty: Type, cases_len: usize) -> Option<ColPlan> {
    if ptr_ty != Type::I64 || cases_len < MIN_SYM_CASES || cases_len * 4 < vals.len() * 3 {
        return None;
    }
    let mut has_sym = false;
    for &v in vals {
        match v {
            ConstVal::Sym(Symbol::Data(_), _) => has_sym = true,
            ConstVal::Int(Type::I64, 0) => {}
            _ => return None,
        }
    }
    has_sym.then_some(ColPlan::SymTable)
}

fn emit_const(f: &mut Function, seq: &mut Vec<Inst>, c: ConstVal, ptr_ty: Type) -> Value {
    match c {
        ConstVal::Int(ty, imm) => {
            let (i, v) = make_const(f, ty, imm as u128).unwrap();
            seq.push(i);
            v
        }
        ConstVal::Sym(sym, offset) => {
            let (i, v) = make1(f, InstData::SymbolAddr { sym, offset }, ptr_ty);
            seq.push(i);
            v
        }
    }
}

pub(crate) fn define_lut_data(decls: &mut ModuleDecls, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) -> DataId {
    // Use `__forge_alloc.` prefix so `dedup_anon_data` and object folding
    // deduplicate identical lookup tables and omit local symbols.
    let mut name = format!("__forge_alloc.lut.{}", decls.datas.len());
    while decls.data_by_name(&name).is_some() || decls.func_by_name(&name).is_some() {
        name.push('_');
    }
    let id = decls.declare_data(&name, Linkage::Local, DataKind::ReadOnly);
    decls.define_data(id, align, bytes, relocs);
    id
}

fn build_lut_data(decls: &mut ModuleDecls, plan: ColPlan, col_vals: &[ConstVal]) -> Option<DataId> {
    match plan {
        ColPlan::Const(_) | ColPlan::Linear { .. } => None,
        ColPlan::IntTable { store_ty, .. } => {
            let stride = store_ty.bytes() as usize;
            let mut bytes = Vec::with_capacity(col_vals.len() * stride);
            for &v in col_vals {
                let ConstVal::Int(_, x) = v else { unreachable!() };
                match store_ty {
                    Type::I8 => bytes.push(x as u8),
                    Type::I16 => bytes.extend_from_slice(&(x as u16).to_le_bytes()),
                    Type::I32 => bytes.extend_from_slice(&(x as u32).to_le_bytes()),
                    Type::I64 => bytes.extend_from_slice(&x.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            Some(define_lut_data(decls, stride as u32, bytes, Vec::new()))
        }
        ColPlan::SymTable => {
            let bytes = vec![0u8; col_vals.len() * 8];
            let mut relocs = Vec::with_capacity(col_vals.len());
            for (i, &v) in col_vals.iter().enumerate() {
                match v {
                    ConstVal::Sym(target, addend) => {
                        relocs.push(DataReloc {
                            offset: (i * 8) as u32,
                            target,
                            addend: i64::from(addend),
                        });
                    }
                    ConstVal::Int(Type::I64, 0) => {
                        // Null pointer entry: bytes remain zero with no relocation.
                    }
                    _ => unreachable!(),
                }
            }
            Some(define_lut_data(decls, 8, bytes, relocs))
        }
    }
}

fn try_lower_switch_like(
    f: &mut Function,
    b: Block,
    arg: Value,
    mut cases: Vec<(u64, BlockCall)>,
    default: BlockCall,
    intermediates: &[Block],
    decls: &mut ModuleDecls,
) -> bool {
    let ty = f.value_type(arg);
    if !ty.is_int() || ty.bits() > 64 || cases.len() < MIN_INT_CASES {
        return false;
    }
    cases.sort_by_key(|c| c.0);
    cases.dedup_by_key(|c| c.0);
    if cases.len() < MIN_INT_CASES {
        return false;
    }
    let min = cases[0].0;
    let max = cases[cases.len() - 1].0;
    if max > ty.mask() {
        return false;
    }
    let Some(span) = (max - min).checked_add(1) else {
        return false;
    };
    if span < MIN_INT_CASES as u64 || span > MAX_SPAN {
        return false;
    }
    if cases.len() * 2 < span as usize {
        return false;
    }

    let ptr_ty = f.ptr_ty();
    let default_trap = decls.unreachable_traps && is_unreachable_trap(f, default);

    let mut dest: Option<ArmDest> = None;
    let mut arity = 0usize;
    let mut case_vals: Vec<(u64, ArmVals)> = Vec::with_capacity(cases.len());
    let mut arm_blocks: Vec<Block> = Vec::new();
    for &(k, bc) in &cases {
        let mut vis = SmallVec::new();
        let Some((d, vals)) = inspect_arm(f, bc, decls, &mut vis) else {
            return false;
        };
        if let Some(prev) = dest {
            if prev != d || vals.len() != arity {
                return false;
            }
        } else {
            dest = Some(d);
            arity = vals.len();
        }
        arm_blocks.extend(vis);
        case_vals.push((k, vals));
    }
    let dest = dest.unwrap();

    let contiguous = cases.len() as u64 == span;
    let mut def_vis = SmallVec::new();
    let default_arm = if default_trap {
        None
    } else {
        inspect_arm(f, default, decls, &mut def_vis).filter(|(d, vals)| *d == dest && vals.len() == arity)
    };
    // If there are holes in `min..=max`, we need a constant fill value for
    // them (either from `default_arm` or from case 0 when default is trap).
    if !contiguous && !default_trap && default_arm.is_none() {
        return false;
    }

    let fill_vals: &ArmVals = if let Some((_, ref dv)) = default_arm {
        dv
    } else {
        &case_vals[0].1
    };

    // Build per-column value arrays over `0..span`.
    let mut cols: SmallVec<[Vec<ConstVal>; MAX_COLS]> = (0..arity)
        .map(|c| vec![fill_vals[c]; span as usize])
        .collect();
    for (k, vals) in &case_vals {
        let idx = (k - min) as usize;
        for c in 0..arity {
            cols[c][idx] = vals[c];
        }
    }

    let mut plans: SmallVec<[ColPlan; MAX_COLS]> = SmallVec::new();
    for c in 0..arity {
        let Some(p) = plan_column(&cols[c], ptr_ty, cases.len())
            .or_else(|| plan_column_nullable_sym(&cols[c], ptr_ty, cases.len()))
        else {
            return false;
        };
        plans.push(p);
    }

    // Check if the entire switch can be lowered branchlessly with `select`s
    // (when every column is Const or Linear and `default_arm` is known, and
    // either contiguous or `default_arm` already matches the holes).
    let all_cheap = plans
        .iter()
        .all(|p| matches!(p, ColPlan::Const(_) | ColPlan::Linear { .. }));
    let branchless_default = default_trap || (all_cheap && default_arm.is_some());

    // Verify SSA dominance on the exact post-rewrite CFG: compute every block
    // that stays reachable from `entry` once `b`'s terminator is replaced, and
    // reject if any surviving block (including arm blocks still reachable from
    // `default` or outside the chain) uses an SSA value defined in a block
    // that becomes unreachable.
    let Some(entry) = f.entry_block() else {
        return false;
    };
    let mut surviving = BitSet::new(f.blocks.len());
    let mut worklist: Vec<Block> = Vec::with_capacity(f.layout.len());
    surviving.insert(entry.index());
    worklist.push(entry);
    while let Some(cur) = worklist.pop() {
        if cur == b {
            if !branchless_default && surviving.insert(default.block.index()) {
                worklist.push(default.block);
            }
            if let ArmDest::Jump(jb) = dest
                && surviving.insert(jb.index())
            {
                worklist.push(jb);
            }
        } else {
            for s in f.successors(cur) {
                if surviving.insert(s.index()) {
                    worklist.push(s);
                }
            }
        }
    }
    if !surviving.contains(b.index()) {
        return false;
    }
    // A surviving block `U` can lose a dominating definition from block `D`
    // in two ways:
    // 1. `D` becomes unreachable (`!surviving`): no surviving block may use a
    //    value defined in `D`.
    // 2. `D` is a surviving bypassed intermediate or arm block (`D != b`): the
    //    new direct edges `b -> jb` / `b -> default.block` bypass `D`, so `D`
    //    may no longer dominate other surviving blocks `U != D` (intra-block
    //    uses inside `D` itself remain valid).
    let mut risky = BitSet::new(f.blocks.len());
    for &blk in intermediates
        .iter()
        .chain(&arm_blocks)
        .chain(if branchless_default { def_vis.as_slice() } else { &[] })
    {
        if blk != b && surviving.contains(blk.index()) {
            risky.insert(blk.index());
        }
    }
    let mut restricted_def_block: Vec<u32> = Vec::new();
    for &blk in &f.layout {
        let dead = !surviving.contains(blk.index());
        if !dead && !risky.contains(blk.index()) {
            continue;
        }
        let tag = blk.index() as u32;
        for &p in f.block_params(blk) {
            if restricted_def_block.is_empty() {
                restricted_def_block.resize(f.values.len(), u32::MAX);
            }
            restricted_def_block[p.index()] = tag;
        }
        for &inst in f.block_insts(blk) {
            for r in f.inst_results(inst) {
                if restricted_def_block.is_empty() {
                    restricted_def_block.resize(f.values.len(), u32::MAX);
                }
                restricted_def_block[r.index()] = tag;
            }
        }
    }
    if !restricted_def_block.is_empty() {
        let is_leaked = |v: Value, use_blk: Block| -> bool {
            let def_blk = restricted_def_block[f.resolve(v).index()];
            def_blk != u32::MAX && def_blk != use_blk.index() as u32
        };
        if is_leaked(arg, b)
            || (!branchless_default
                && f.list(default.args).iter().any(|&v| is_leaked(v, b)))
        {
            return false;
        }
        for &blk in &f.layout {
            if !surviving.contains(blk.index()) {
                continue;
            }
            let insts = f.block_insts(blk);
            // `b`'s old terminator is about to be replaced; `arg` and
            // `default.args` were checked above.
            let check_insts = if blk == b { &insts[..insts.len().saturating_sub(1)] } else { insts };
            for &inst in check_insts {
                let mut leaked = false;
                f.for_each_arg(inst, |v| {
                    if is_leaked(v, blk) {
                        leaked = true;
                    }
                });
                if leaked {
                    return false;
                }
            }
        }
    }

    // Emit any needed ReadOnly lookup tables into `decls`.
    let mut tables: SmallVec<[Option<DataId>; MAX_COLS]> = SmallVec::new();
    for c in 0..arity {
        tables.push(build_lut_data(decls, plans[c], &cols[c]));
    }

    let emit_col_load = |f: &mut Function,
                         seq: &mut Vec<Inst>,
                         idx_val: Value,
                         idx_ptr: &mut Option<Value>,
                         plan: ColPlan,
                         table: Option<DataId>|
     -> Value {
        match plan {
            ColPlan::Const(cv) => emit_const(f, seq, cv, ptr_ty),
            ColPlan::Linear { res_ty, base, step } => {
                if step == 1 && base == min && ty == res_ty {
                    return arg;
                }
                let idx_res = if ty == res_ty {
                    idx_val
                } else if ty.bits() < res_ty.bits() {
                    let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: res_ty, arg: idx_val }, res_ty);
                    seq.push(i);
                    v
                } else {
                    let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: res_ty, arg: idx_val }, res_ty);
                    seq.push(i);
                    v
                };
                let scaled = match step {
                    1 => idx_res,
                    -1 => {
                        let (zi, zv) = make_const(f, res_ty, 0).unwrap();
                        seq.push(zi);
                        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [zv, idx_res] }, res_ty);
                        seq.push(si);
                        sv
                    }
                    s => {
                        let (ki, kv) = make_const(f, res_ty, (s as u64 & res_ty.mask()) as u128).unwrap();
                        seq.push(ki);
                        let (mi, mv) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [idx_res, kv] }, res_ty);
                        seq.push(mi);
                        mv
                    }
                };
                if base == 0 {
                    scaled
                } else {
                    let (bi, bv) = make_const(f, res_ty, base as u128).unwrap();
                    seq.push(bi);
                    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [bv, scaled] }, res_ty);
                    seq.push(ai);
                    av
                }
            }
            ColPlan::IntTable { res_ty, store_ty, signed } => {
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, table.unwrap(), ip, store_ty.bytes(), ptr_ty);
                let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
                let (li, lv) = make1(f, InstData::Load { ty: store_ty, addr, offset: 0, flags }, store_ty);
                seq.push(li);
                if store_ty == res_ty {
                    lv
                } else {
                    let op = if signed { UnaryOp::Sext } else { UnaryOp::Uext };
                    let (wi, wv) = make1(f, InstData::Unary { op, ty: res_ty, arg: lv }, res_ty);
                    seq.push(wi);
                    wv
                }
            }
            ColPlan::SymTable => {
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, table.unwrap(), ip, 8, ptr_ty);
                let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
                let (li, lv) = make1(f, InstData::Load { ty: ptr_ty, addr, offset: 0, flags }, ptr_ty);
                seq.push(li);
                lv
            }
        }
    };

    let finish_dest = |f: &mut Function, seq: &mut Vec<Inst>, results: &[Value]| {
        let term = match dest {
            ArmDest::Return => {
                let args = f.make_list(results);
                f.make_inst(InstData::Return { args }, &[])
            }
            ArmDest::Jump(jb) => {
                let dest_call = f.block_call(jb, results);
                f.make_inst(InstData::Jump { dest: dest_call }, &[])
            }
        };
        seq.push(term);
    };

    let old_term = *f.block_insts(b).last().unwrap();
    let mut head_seq: Vec<Inst> = Vec::new();
    let idx_val = if min == 0 {
        arg
    } else {
        let (mi, mv) = make_const(f, ty, min as u128).unwrap();
        head_seq.push(mi);
        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [arg, mv] }, ty);
        head_seq.push(si);
        sv
    };

    if branchless_default {
        let mut idx_ptr = None;
        let mut results: SmallVec<[Value; MAX_COLS]> = SmallVec::new();
        for c in 0..arity {
            results.push(emit_col_load(f, &mut head_seq, idx_val, &mut idx_ptr, plans[c], tables[c]));
        }
        if let Some((_, ref dv)) = default_arm {
            // Range check `idx <= max - min` and select between computed value and default.
            let (li, lv) = make_const(f, ty, (max - min) as u128).unwrap();
            head_seq.push(li);
            let (ci, in_range) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [idx_val, lv] }, Type::I8);
            head_seq.push(ci);
            for c in 0..arity {
                let def_v = emit_const(f, &mut head_seq, dv[c], ptr_ty);
                let rty = dv[c].ty(ptr_ty);
                let (si, sv) = make1(f, InstData::Select { cond: in_range, args: [results[c], def_v] }, rty);
                head_seq.push(si);
                results[c] = sv;
            }
        }
        finish_dest(f, &mut head_seq, &results);
        for &inst in &head_seq {
            f.copy_loc(old_term, inst);
        }
        let pos = f.block_insts(b).len() - 1;
        f.blocks[b.index()].insts.splice(pos..pos + 1, head_seq);
    } else {
        // Bounds-check `idx <= max - min`, branch to `lut_blk` or `default`.
        let lut_blk = f.create_block();
        f.blocks[lut_blk.index()].cold = f.blocks[b.index()].cold;
        let (li, lv) = make_const(f, ty, (max - min) as u128).unwrap();
        head_seq.push(li);
        let (ci, in_range) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [idx_val, lv] }, Type::I8);
        head_seq.push(ci);
        let dargs: SmallVec<[Value; 4]> = f.list(default.args).iter().copied().collect();
        let def_call = f.block_call(default.block, &dargs);
        let lut_call = f.block_call(lut_blk, &[]);
        let br = f.make_inst(
            InstData::Brif { cond: in_range, then_dest: lut_call, else_dest: def_call },
            &[],
        );
        head_seq.push(br);
        for &inst in &head_seq {
            f.copy_loc(old_term, inst);
        }
        let pos = f.block_insts(b).len() - 1;
        f.blocks[b.index()].insts.splice(pos..pos + 1, head_seq);

        let mut lut_seq: Vec<Inst> = Vec::new();
        let mut idx_ptr = None;
        let mut results: SmallVec<[Value; MAX_COLS]> = SmallVec::new();
        for c in 0..arity {
            results.push(emit_col_load(f, &mut lut_seq, idx_val, &mut idx_ptr, plans[c], tables[c]));
        }
        finish_dest(f, &mut lut_seq, &results);
        for inst in lut_seq {
            f.copy_loc(old_term, inst);
            f.append_inst(lut_blk, inst);
        }
        let at = f.layout.iter().position(|&x| x == b).unwrap();
        f.layout.insert(at + 1, lut_blk);
    }

    true
}

fn widen_to_ptr(f: &mut Function, seq: &mut Vec<Inst>, idx: Value, ty: Type, ptr_ty: Type) -> Value {
    if ty == ptr_ty {
        idx
    } else if ty.bits() < ptr_ty.bits() {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: ptr_ty, arg: idx }, ptr_ty);
        seq.push(i);
        v
    } else {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: ptr_ty, arg: idx }, ptr_ty);
        seq.push(i);
        v
    }
}

fn emit_table_addr(f: &mut Function, seq: &mut Vec<Inst>, table: DataId, idx_ptr: Value, stride: u32, ptr_ty: Type) -> Value {
    let (bi, base) = make1(f, InstData::SymbolAddr { sym: Symbol::Data(table), offset: 0 }, ptr_ty);
    seq.push(bi);
    let offset = if stride == 1 {
        idx_ptr
    } else {
        let shift = stride.trailing_zeros() as u128;
        let (si, sv) = make_const(f, ptr_ty, shift).unwrap();
        seq.push(si);
        let (li, lv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [idx_ptr, sv] }, ptr_ty);
        seq.push(li);
        lv
    };
    let (ai, addr) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, offset] }, ptr_ty);
    seq.push(ai);
    addr
}

fn layout_set(f: &Function) -> BitSet {
    let mut set = BitSet::new(f.blocks.len());
    for &blk in &f.layout {
        set.insert(blk.index());
    }
    set
}

fn run_on_func(f: &mut Function, decls: &mut ModuleDecls) -> bool {
    if f.layout.len() < 4 {
        return false;
    }
    // Fast skip: only inspect functions containing a >=4-case switch or >=4 brifs.
    let mut has_switch = false;
    let mut brifs = 0usize;
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Switch { table, .. } if f.switches[table.index()].cases.len() >= MIN_INT_CASES => {
                has_switch = true;
                break;
            }
            InstData::Brif { .. } => {
                brifs += 1;
            }
            _ => {}
        }
    }
    if !has_switch && brifs < MIN_INT_CASES {
        return false;
    }

    let mut changed = false;
    let mut preds: Option<Vec<u32>> = None;
    let mut in_layout = layout_set(f);
    let blocks = f.layout.clone();
    for b in blocks {
        if !in_layout.contains(b.index()) {
            continue;
        }
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Switch { arg, table } => {
                let sw = f.switches[table.index()].clone();
                if sw.cases.len() >= MIN_INT_CASES
                    && try_lower_switch_like(f, b, f.resolve(arg), sw.cases, sw.default, &[], decls)
                {
                    remove_unreachable_blocks(f);
                    in_layout = layout_set(f);
                    changed = true;
                    preds = None;
                }
            }
            InstData::Brif { .. } if brifs >= MIN_INT_CASES => {
                let p = preds.get_or_insert_with(|| {
                    let mut counts = vec![0u32; f.blocks.len()];
                    for &blk in &f.layout {
                        for s in f.successors(blk) {
                            counts[s.index()] += 1;
                        }
                    }
                    counts
                });
                if let Some((arg, cases, default, intermediates)) = match_brif_chain(f, b, p)
                    && try_lower_switch_like(f, b, arg, cases, default, &intermediates, decls)
                {
                    remove_unreachable_blocks(f);
                    in_layout = layout_set(f);
                    changed = true;
                    preds = None;
                }
            }
            _ => {}
        }
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Cheap read-only check for whether `f` contains any switch or brif equality
/// chain that `run_on_func` might lower.
fn may_lower_func(f: &Function) -> bool {
    let mut has_switch = false;
    let mut brifs = 0usize;
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Switch { table, .. } if f.switches[table.index()].cases.len() >= MIN_INT_CASES => {
                has_switch = true;
                break;
            }
            InstData::Brif { .. } => {
                brifs += 1;
            }
            _ => {}
        }
    }
    if has_switch {
        return true;
    }
    if brifs < MIN_INT_CASES {
        return false;
    }
    let mut preds = vec![0u32; f.blocks.len()];
    for &blk in &f.layout {
        for s in f.successors(blk) {
            preds[s.index()] += 1;
        }
    }
    for &b in &f.layout {
        if matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Brif { .. }))
            && match_brif_chain(f, b, &preds).is_some()
        {
            return true;
        }
    }
    false
}

/// Run switch-to-lookup-table lowering across all defined functions in `m`.
pub fn run(m: &mut Module) -> bool {
    let nf = m.bodies.len();
    let threads = forge_ir::threads::limit().min(nf / 64 + 1);
    let candidates: Vec<usize> = if threads <= 1 {
        (0..nf)
            .filter(|&idx| m.bodies[idx].as_ref().is_some_and(may_lower_func))
            .collect()
    } else {
        let chunk = nf.div_ceil(threads);
        let slots: Vec<std::sync::Mutex<Vec<usize>>> =
            (0..threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let bodies = &m.bodies;
        forge_ir::threads::run(threads, || {
            loop {
                let cid = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cid >= threads {
                    break;
                }
                let start = (cid * chunk).min(nf);
                let end = (start + chunk).min(nf);
                let mut hit = Vec::new();
                for (off, body) in bodies[start..end].iter().enumerate() {
                    if body.as_ref().is_some_and(may_lower_func) {
                        hit.push(start + off);
                    }
                }
                *slots[cid].lock().unwrap() = hit;
            }
        });
        let mut out = Vec::new();
        for slot in slots {
            out.extend(slot.into_inner().unwrap());
        }
        out
    };
    let mut any = false;
    for idx in candidates {
        if let Some(mut f) = m.bodies[idx].take() {
            let changed = run_on_func(&mut f, &mut m.decls);
            m.bodies[idx] = Some(f);
            any |= changed;
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    #[test]
    fn folds_brif_equality_chain_to_linear_range_check() {
        // Mirrors `SystemErrno::from_repr`: `0 -> 0, 1 -> 1, ..., 8 -> 8, _ -> 0`.
        let mut src = String::from("func @from_repr(i16) -> i16 export {\nblock0(v0: i16):\n  brif v0, block2, block1\nblock1:\n  z = iconst.i16 0\n  return z\n");
        for k in 1..=8 {
            let cur = 2 * k;
            let hit = cur + 1;
            let nxt = cur + 2;
            src += &format!(
                "block{cur}:\n  k{k} = iconst.i16 {k}\n  c{k} = icmp eq v0, k{k}\n  brif c{k}, block{hit}, block{nxt}\nblock{hit}:\n  return k{k}\n"
            );
        }
        src += "block18:\n  z2 = iconst.i16 0\n  return z2\n}\n";
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let f = opt.body(opt.decls.func_by_name("from_repr").unwrap()).unwrap();
        assert_eq!(f.layout.len(), 1, "expected single branchless block:\n{opt}");
        assert!(opt.decls.datas.is_empty(), "linear fold should not emit a table:\n{opt}");
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [0u64, 1, 2, 5, 8, 9, 100, 0xffff] {
            let r0 = orig_interp.call("from_repr", &[Val::i16(x as i16)]).unwrap();
            let r1 = opt_interp.call("from_repr", &[Val::i16(x as i16)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn lowers_dense_int_switch_to_compact_u8_table() {
        let src = r#"
func @score(i32) -> i64 export {
block0(x: i32):
  switch x, block_def [10: block1, 11: block2, 12: block3, 13: block4, 14: block5]
block1:
  v1 = iconst.i64 42
  return v1
block2:
  v2 = iconst.i64 7
  return v2
block3:
  v3 = iconst.i64 199
  return v3
block4:
  v4 = iconst.i64 3
  return v4
block5:
  v5 = iconst.i64 88
  return v5
block_def:
  vd = iconst.i64 999
  return vd
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        // Table must use compact u8 storage (5 bytes) since all in-range outputs <= 255.
        assert_eq!(opt.decls.datas.len(), 1);
        assert_eq!(opt.decls.datas[0].bytes, vec![42, 7, 199, 3, 88]);
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [0u32, 9, 10, 11, 12, 13, 14, 15, u32::MAX] {
            let r0 = orig_interp.call("score", &[Val::i32(x as i32)]).unwrap();
            let r1 = opt_interp.call("score", &[Val::i32(x as i32)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn lowers_str_pair_switch_to_ptr_and_u8_len_tables() {
        let mut src = String::new();
        for k in 0..6 {
            src += &format!("data @s{k} local rodata align 1 = \"name_{k}\"\n");
        }
        src += "func @name(i8) -> i64, i64 export {\nblock0(x: i8):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 {
            let len = 6 + (k % 3);
            src += &format!("block{}:\n  p{k} = symbol_addr @s{k}\n  l{k} = iconst.i64 {len}\n  return p{k}, l{k}\n", k + 1);
        }
        src += "block_def:\n  trap 1\n}\n";
        let mut opt = forge_ir::parse::parse_module(&src).unwrap();
        opt.decls.unreachable_traps = true;
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let f = opt.body(opt.decls.func_by_name("name").unwrap()).unwrap();
        assert_eq!(f.layout.len(), 1, "unreachable default switch should be a single block:\n{opt}");
        // Should create 1 pointer table (48 bytes, 6 relocs) + 1 u8 len table (6 bytes).
        let lut_datas: Vec<_> = opt.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_datas.len(), 2);
        assert_eq!(lut_datas[0].bytes.len(), 48);
        assert_eq!(lut_datas[0].relocs.len(), 6);
        assert_eq!(lut_datas[1].bytes, vec![6, 7, 8, 6, 7, 8]);
    }

    #[test]
    fn lowers_nullable_symbol_switch_with_null_holes() {
        let mut src = String::new();
        for k in [0, 1, 2, 4, 5, 6] {
            src += &format!("data @f{k} local rodata align 1 = \"feat_{k}\"\n");
        }
        src += "func @feat(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block7 [0: block1, 1: block2, 2: block3, 4: block4, 5: block5, 6: block6]\n";
        for (idx, k) in [0, 1, 2, 4, 5, 6].into_iter().enumerate() {
            src += &format!("block{}:\n  p{k} = symbol_addr @f{k}\n  return p{k}\n", idx + 1);
        }
        src += "block7:\n  z = iconst.i64 0\n  return z\n}\n";
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let lut_datas: Vec<_> = opt.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_datas.len(), 1);
        // Span 0..=6 -> 7 entries * 8 bytes = 56 bytes, 6 relocs (entry 3 is null).
        assert_eq!(lut_datas[0].bytes.len(), 56);
        assert_eq!(lut_datas[0].relocs.len(), 6);
        assert_eq!(&lut_datas[0].bytes[24..32], &[0u8; 8]);
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 99] {
            let r0 = orig_interp.call("feat", &[Val::i32(x)]).unwrap();
            let r1 = opt_interp.call("feat", &[Val::i32(x)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn lowers_switch_jumping_to_shared_join_block() {
        let src = r#"
func @join_score(i32) -> i32 export {
block0(x: i32):
  switch x, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  v0 = iconst.i32 10
  jump block7(v0)
block2:
  v1 = iconst.i32 25
  jump block7(v1)
block3:
  v2 = iconst.i32 5
  jump block7(v2)
block4:
  v3 = iconst.i32 99
  jump block7(v3)
block5:
  v4 = iconst.i32 1
  jump block7(v4)
block6:
  vd = iconst.i32 0
  jump block7(vd)
block7(res: i32):
  one = iconst.i32 1
  out = iadd res, one
  return out
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 42] {
            let r0 = orig_interp.call("join_score", &[Val::i32(x)]).unwrap();
            let r1 = opt_interp.call("join_score", &[Val::i32(x)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn bails_out_when_default_block_uses_value_from_bypassed_intermediate() {
        // Case 2 and the final default both jump to `block7`, while `block7`
        // directly uses `k2` defined inside intermediate block `block4`.
        // Bypassing `block4` would violate SSA dominance, so `switch_lut` must bail.
        let src = r#"
func @dom_leak(i32) -> i32 export {
block0(x: i32):
  k0 = iconst.i32 0
  c0 = icmp eq x, k0
  brif c0, block1, block2
block1:
  r0 = iconst.i32 10
  return r0
block2:
  k1 = iconst.i32 1
  c1 = icmp eq x, k1
  brif c1, block3, block4
block3:
  r1 = iconst.i32 20
  return r1
block4:
  k2 = iconst.i32 2
  c2 = icmp eq x, k2
  brif c2, block7, block5
block5:
  k3 = iconst.i32 3
  c3 = icmp eq x, k3
  brif c3, block6, block7
block6:
  r3 = iconst.i32 30
  return r3
block7:
  return k2
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must not break SSA dominance by bypassing block4");
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn trap_2_abort_default_is_not_treated_as_unreachable() {
        let src = r#"
func @abort_default(i32) -> i32 export {
block0(x: i32):
  switch x, block7 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]
block1:
  r0 = iconst.i32 10
  return r0
block2:
  r1 = iconst.i32 23
  return r1
block3:
  r2 = iconst.i32 7
  return r2
block4:
  r3 = iconst.i32 99
  return r3
block5:
  r4 = iconst.i32 42
  return r4
block6:
  r5 = iconst.i32 5
  return r5
block7:
  trap 2
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in 0..6i32 {
            assert_eq!(orig_interp.call("abort_default", &[Val::i32(x)]).unwrap(), opt_interp.call("abort_default", &[Val::i32(x)]).unwrap());
        }
        assert!(opt_interp.call("abort_default", &[Val::i32(6)]).is_err(), "out-of-range input must still abort with trap 2");
        assert!(opt_interp.call("abort_default", &[Val::i32(4096)]).is_err(), "large out-of-range input must still abort with trap 2");
    }

    #[test]
    fn bails_out_when_arm_reachable_from_default_uses_intermediate_value() {
        let src = r#"
decl @side() import nounwind
func @arm_via_default(i32) -> i32 export {
block0(x: i32):
  k0 = iconst.i32 0
  c0 = icmp eq x, k0
  brif c0, block1, block2
block1:
  r0 = iconst.i32 10
  return r0
block2:
  k1 = iconst.i32 1
  c1 = icmp eq x, k1
  brif c1, block3, block4
block3:
  r1 = iconst.i32 20
  return r1
block4:
  k2 = iconst.i32 2
  c2 = icmp eq x, k2
  brif c2, block5, block6
block5:
  r2 = iconst.i32 30
  return r2
block6:
  k3 = iconst.i32 3
  c3 = icmp eq x, k3
  brif c3, block7, block8
block7:
  return k3
block8:
  call @side()
  jump block7
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must bail when surviving arm block7 reached from default block8 uses k3 from bypassed block6");
        forge_ir::verify::verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn bails_out_when_surviving_arm_loses_dominance_over_join() {
        // Arms 0..3 all forward through `block6` to `block7(5)` (join), and
        // `block6` is also reachable from `block9` so it stays surviving after
        // the rewrite. `block7` uses `w` defined in `block6`; adding
        // `block1 -> lut_blk -> block7` would break dominance of `block6` over
        // `block7`, so `switch_lut` must bail out.
        let src = r#"
func @arm_dom_join(i32, i8) -> i64 export {
block0(x: i32, y: i8):
  brif y, block9, block1
block9:
  jump block6
block1:
  switch x, block8 [0: block2, 1: block3, 2: block4, 3: block5]
block2:
  jump block6
block3:
  jump block6
block4:
  jump block6
block5:
  jump block6
block6:
  w = uext.i64 x
  c = iconst.i64 5
  jump block7(c)
block7(res: i64):
  out = iadd res, w
  return out
block8:
  z = iconst.i64 0
  return z
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must bail when surviving arm block6 loses dominance over join block7");
        forge_ir::verify::verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn bails_out_when_join_loops_back_into_arm_tail_using_surviving_arm_def() {
        // `block2` defines `w` and forwards to `block3`, which uses `w` and
        // jumps to join `block4(5)`. `block4` loops back to `block3`, and the
        // default path keeps `block2` surviving. Bypassing `block2` via
        // `block0 -> lut_blk -> block4 -> block3` breaks dominance of `block2`
        // over `block3`, so `switch_lut` must bail out.
        let src = r#"
decl @side() import nounwind
func @join_loop_to_arm_tail(i32, i8) -> i64 export {
block0(x: i32, y: i8):
  switch x, block6 [0: block7, 1: block8, 2: block9, 3: block10]
block7:
  jump block2
block8:
  jump block2
block9:
  jump block2
block10:
  jump block2
block6:
  call @side()
  jump block2
block2:
  w = uext.i64 x
  jump block3
block3:
  _t = trunc.i32 w
  c = iconst.i64 5
  jump block4(c)
block4(res: i64):
  brif y, block3, block5
block5:
  return res
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must bail when join block4 loops back into arm tail block3 using w from surviving block2");
        forge_ir::verify::verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn lowers_when_case_and_default_share_self_contained_arm_block() {
        // Case 0 and the default arm share `block5`, which stays surviving and
        // jumps to `block6`, but its constant `v0` is only used inside `block5`
        // itself — so lowering to a LUT is safe and must still trigger.
        let src = r#"
func @shared_default_arm(i32) -> i32 export {
block0(x: i32):
  switch x, block5 [0: block5, 1: block1, 2: block2, 3: block3, 4: block4]
block1:
  v1 = iconst.i32 10
  jump block6(v1)
block2:
  v2 = iconst.i32 25
  jump block6(v2)
block3:
  v3 = iconst.i32 7
  jump block6(v3)
block4:
  v4 = iconst.i32 42
  jump block6(v4)
block5:
  v0 = iconst.i32 0
  jump block6(v0)
block6(res: i32):
  one = iconst.i32 1
  out = iadd res, one
  return out
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 99] {
            assert_eq!(
                orig_interp.call("shared_default_arm", &[Val::i32(x)]).unwrap(),
                opt_interp.call("shared_default_arm", &[Val::i32(x)]).unwrap(),
                "x={x}"
            );
        }
    }

    #[test]
    fn parallel_switch_lut_matches_single_threaded() {
        use std::fmt::Write;
        const CHILD: &str = "FORGE_TEST_PARALLEL_SWITCH_LUT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let run_child = |threads: &str| {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "switch_lut::tests::parallel_switch_lut_matches_single_threaded", "--nocapture"])
                    .env_remove("CARGO_MAKEFLAGS")
                    .env_remove("MAKEFLAGS")
                    .env_remove("MFLAGS")
                    .env("FORGE_CODEGEN_THREADS", threads)
                    .env(CHILD, threads)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "threads={threads}: {out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            let single = run_child("1");
            let multi = run_child("4");
            fn extract(s: &str) -> &str {
                let start = s.find("===BEGIN===").expect("missing BEGIN marker");
                let end = s.find("===END===").expect("missing END marker");
                &s[start..end]
            }
            assert_eq!(extract(&single), extract(&multi));
            return;
        }

        let expected_threads: usize = std::env::var(CHILD).unwrap().parse().unwrap();
        assert_eq!(forge_ir::threads::limit(), expected_threads);

        let mut src = String::new();
        // 130 functions (>= 128) mixing switch LUT candidates and non-candidates.
        for i in 0..130 {
            if i % 3 == 0 {
                let b = i * 3;
                writeln!(
                    src,
                    "func @sw_{i}(i32) -> i32 export {{\nblock0(x: i32):\n  switch x, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  v1 = iconst.i32 {}\n  return v1\nblock2:\n  v2 = iconst.i32 {}\n  return v2\nblock3:\n  v3 = iconst.i32 {}\n  return v3\nblock4:\n  v4 = iconst.i32 {}\n  return v4\nblock5:\n  v5 = iconst.i32 0\n  return v5\n}}",
                    b + 7, b + 19, b + 3, b + 41
                ).unwrap();
            } else {
                writeln!(
                    src,
                    "func @plain_{i}(i32) -> i32 export {{\nblock0(x: i32):\n  c = iconst.i32 {i}\n  y = iadd x, c\n  return y\n}}"
                ).unwrap();
            }
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        assert!(run(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        println!("===BEGIN===\n{m}\n===END===");
    }
}
