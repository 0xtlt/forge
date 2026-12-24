//! Lower dense constant-producing `switch`es and `brif` equality chains to
//! linear range checks or compact read-only lookup tables (or relocation-free
//! offset tables + deduplicated byte pools for single-use anonymous data).

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::util::{make1, make_const, remove_unreachable_blocks};

const MAX_SPAN: u64 = 1024;
const MIN_INT_CASES: usize = 4;
const MIN_SYM_CASES: usize = 6;
const MAX_COLS: usize = 2;
const MAX_POOL_ALIGN: u32 = 64;
const MAX_POOL_BYTES: usize = 16 * 1024 * 1024;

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

/// Follows empty forwarding jumps from `bc` to see if the arm unconditionally
/// returns constants or jumps to a single join block with constant args.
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

/// Walks a linear `brif(icmp eq x, k)` chain of >= `MIN_INT_CASES` single-pred pure blocks.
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
    /// Relocation-free `u16`/`u32` offset table indexing into a single
    /// deduplicated read-only byte pool (`SymbolAddr(pool) + uext(offset)`).
    PoolTable { offset_ty: Type },
}

#[derive(Clone, Copy)]
enum ColData {
    None,
    Table(DataId),
    Pool { offset_table: DataId, pool: DataId },
}

struct PoolLayout {
    offset_ty: Type,
    pool_align: u32,
    pool_bytes: Vec<u8>,
    entry_offsets: Vec<u32>,
    pooled_ids: Vec<DataId>,
}

/// True for local anonymous read-only byte blobs (`__forge_alloc.*`, `unnamed_addr` invariant).
fn is_poolable_anon_data(d: &DataDecl) -> bool {
    d.linkage == Linkage::Local
        && d.kind == DataKind::ReadOnly
        && !d.used
        && !d.compiler_used
        && d.section.is_none()
        && d.relocs.is_empty()
        && !d.bytes.is_empty()
        && d.name.starts_with("__forge_alloc.")
}

fn inst_data_ref(d: &InstData) -> Option<DataId> {
    match *d {
        InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => Some(id),
        _ => None,
    }
}

/// Lazily built module-wide `DataId` reference counts and alias set for moves-only pooling.
struct DataRefInfo {
    ref_counts: Vec<u32>,
    aliased: BitSet,
    pooled_candidates: Vec<DataId>,
}

impl DataRefInfo {
    fn build(decls: &ModuleDecls, other_bodies: &[Option<Function>], cur_func: &Function) -> Self {
        let nd = decls.datas.len();
        let mut ref_counts = vec![0u32; nd];
        let mut aliased = BitSet::new(nd);
        for a in &decls.data_aliases {
            if a.target.index() < nd {
                aliased.insert(a.target.index());
            }
        }
        for d in &decls.datas {
            for r in &d.relocs {
                if let Symbol::Data(id) = r.target
                    && id.index() < nd
                {
                    ref_counts[id.index()] = ref_counts[id.index()].saturating_add(1);
                }
            }
        }
        let mut scan_func = |f: &Function| {
            for &blk in &f.layout {
                for &inst in f.block_insts(blk) {
                    if let Some(id) = inst_data_ref(f.inst(inst))
                        && id.index() < nd
                    {
                        ref_counts[id.index()] = ref_counts[id.index()].saturating_add(1);
                    }
                }
            }
        };
        for f in other_bodies.iter().flatten() {
            scan_func(f);
        }
        scan_func(cur_func);
        Self { ref_counts, aliased, pooled_candidates: Vec::new() }
    }

    fn ref_count(&self, id: DataId) -> u32 {
        self.ref_counts.get(id.index()).copied().unwrap_or(0)
    }

    fn is_aliased(&self, id: DataId) -> bool {
        self.aliased.contains(id.index())
    }

    fn ensure_len(&mut self, nd: usize) {
        if self.ref_counts.len() < nd {
            self.ref_counts.resize(nd, 0);
        }
    }

    fn inc(&mut self, id: DataId) {
        self.ensure_len(id.index() + 1);
        self.ref_counts[id.index()] = self.ref_counts[id.index()].saturating_add(1);
    }

    fn dec_by(&mut self, id: DataId, n: u32) {
        if let Some(c) = self.ref_counts.get_mut(id.index())
            && *c != u32::MAX
        {
            *c = c.saturating_sub(n);
        }
    }
}

/// Cheap local pre-check for whether every entry in `col_vals` is a valid
/// poolable anonymous read-only byte constant, before building `DataRefInfo`.
fn col_may_pool(col_vals: &[ConstVal], decls: &ModuleDecls) -> bool {
    col_vals.iter().all(|&v| {
        let ConstVal::Sym(Symbol::Data(did), addend) = v else {
            return false;
        };
        if addend < 0 {
            return false;
        }
        let Some(d) = decls.datas.get(did.index()) else {
            return false;
        };
        if !is_poolable_anon_data(d) {
            return false;
        }
        let align = d.align.max(1);
        align.is_power_of_two() && align <= MAX_POOL_ALIGN && (addend as usize) <= d.bytes.len()
    })
}

/// Plans a relocation-free `u16`/`u32` offset table + deduplicated byte pool for a `SymTable`
/// column (moves only: every moved `DataId` must have zero surviving references outside this column).
fn plan_pool_layout(
    col_vals: &[ConstVal],
    decls: &ModuleDecls,
    data_refs: &DataRefInfo,
    dead_data_refs: &FxHashMap<DataId, u32>,
    claimed_ids: &FxHashSet<DataId>,
) -> Option<PoolLayout> {
    let mut unique_ids: Vec<DataId> = Vec::new();
    let mut seen_ids: FxHashMap<DataId, usize> = FxHashMap::default();
    let mut entries: Vec<(DataId, usize)> = Vec::with_capacity(col_vals.len());

    for &v in col_vals {
        let ConstVal::Sym(Symbol::Data(did), addend) = v else {
            return None;
        };
        if addend < 0 {
            return None;
        }
        let addend_u = addend as usize;
        let d = decls.datas.get(did.index())?;
        if !is_poolable_anon_data(d) || data_refs.is_aliased(did) {
            return None;
        }
        let align = d.align.max(1);
        if !align.is_power_of_two() || align > MAX_POOL_ALIGN || addend_u > d.bytes.len() {
            return None;
        }
        if let std::collections::hash_map::Entry::Vacant(e) = seen_ids.entry(did) {
            // Moves only: never copy a DataId that still has a surviving
            // reference elsewhere (e.g. from instcombine folding a static load
            // to `symbol_addr`, a surviving default arm, or another column).
            if claimed_ids.contains(&did) {
                return None;
            }
            let total_refs = data_refs.ref_count(did);
            let dead_refs = dead_data_refs.get(&did).copied().unwrap_or(0);
            if total_refs > dead_refs {
                return None;
            }
            e.insert(unique_ids.len());
            unique_ids.push(did);
        }
        entries.push((did, addend_u));
    }

    // Deduplicate identical byte blobs (taking the max required alignment).
    let mut slice_map: FxHashMap<&[u8], (usize, u32)> = FxHashMap::default();
    let mut unique_slices: Vec<(&[u8], u32)> = Vec::new();
    let mut id_to_slice: Vec<usize> = Vec::with_capacity(unique_ids.len());

    for &did in &unique_ids {
        let d = &decls.datas[did.index()];
        let align = d.align.max(1);
        let sidx = match slice_map.entry(d.bytes.as_slice()) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let (idx, cur_align) = e.get_mut();
                if align > *cur_align {
                    *cur_align = align;
                    unique_slices[*idx].1 = align;
                }
                *idx
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let idx = unique_slices.len();
                e.insert((idx, align));
                unique_slices.push((d.bytes.as_slice(), align));
                idx
            }
        };
        id_to_slice.push(sidx);
    }

    // Place higher-alignment entries first to minimize padding, and sort each
    // alignment group in descending lexicographic order so prefix slices reuse
    // the start of a longer slice in O(n log n) with deterministic layout.
    let mut order: Vec<usize> = (0..unique_slices.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let (ba, aa) = unique_slices[a];
        let (bb, ab) = unique_slices[b];
        ab.cmp(&aa).then_with(|| bb.cmp(ba))
    });

    let pool_align = unique_slices.iter().map(|s| s.1).max().unwrap_or(1);
    let mut pool_bytes: Vec<u8> = Vec::new();
    let mut slice_offsets = vec![0usize; unique_slices.len()];
    let mut prev_placed: Option<(&[u8], usize)> = None;

    for sidx in order {
        let (bytes, align) = unique_slices[sidx];
        let align_u = align as usize;
        if let Some((prev_b, prev_off)) = prev_placed
            && prev_off.is_multiple_of(align_u)
            && prev_b.starts_with(bytes)
        {
            slice_offsets[sidx] = prev_off;
            continue;
        }
        let rem = pool_bytes.len() % align_u;
        if rem != 0 {
            pool_bytes.resize(pool_bytes.len() + (align_u - rem), 0);
        }
        let off = pool_bytes.len();
        if off.saturating_add(bytes.len()) > MAX_POOL_BYTES {
            return None;
        }
        pool_bytes.extend_from_slice(bytes);
        slice_offsets[sidx] = off;
        prev_placed = Some((bytes, off));
    }

    let mut entry_offsets = Vec::with_capacity(entries.len());
    let mut max_offset: usize = 0;
    for &(did, addend_u) in &entries {
        let sidx = id_to_slice[seen_ids[&did]];
        let off = slice_offsets[sidx].checked_add(addend_u)?;
        max_offset = max_offset.max(off);
        entry_offsets.push(u32::try_from(off).ok()?);
    }

    let offset_ty = if max_offset <= u16::MAX as usize {
        Type::I16
    } else if max_offset <= u32::MAX as usize {
        Type::I32
    } else {
        return None;
    };

    Some(PoolLayout {
        offset_ty,
        pool_align,
        pool_bytes,
        entry_offsets,
        pooled_ids: unique_ids,
    })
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

fn build_lut_data(
    decls: &mut ModuleDecls,
    plan: ColPlan,
    col_vals: &[ConstVal],
    pool_layout: Option<PoolLayout>,
    data_refs: Option<&mut DataRefInfo>,
) -> ColData {
    match plan {
        ColPlan::Const(_) | ColPlan::Linear { .. } => ColData::None,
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
            let id = define_lut_data(decls, stride as u32, bytes, Vec::new());
            if let Some(dr) = data_refs {
                dr.ensure_len(decls.datas.len());
            }
            ColData::Table(id)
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
            if let Some(dr) = data_refs {
                for r in &relocs {
                    if let Symbol::Data(did) = r.target {
                        dr.inc(did);
                    }
                }
                let id = define_lut_data(decls, 8, bytes, relocs);
                dr.ensure_len(decls.datas.len());
                ColData::Table(id)
            } else {
                ColData::Table(define_lut_data(decls, 8, bytes, relocs))
            }
        }
        ColPlan::PoolTable { offset_ty } => {
            let layout = pool_layout.expect("PoolTable plan requires PoolLayout");
            let stride = offset_ty.bytes() as usize;
            let mut off_bytes = Vec::with_capacity(layout.entry_offsets.len() * stride);
            for off in layout.entry_offsets {
                match offset_ty {
                    Type::I16 => off_bytes.extend_from_slice(&(off as u16).to_le_bytes()),
                    Type::I32 => off_bytes.extend_from_slice(&off.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let offset_table = define_lut_data(decls, stride as u32, off_bytes, Vec::new());
            let pool = define_lut_data(decls, layout.pool_align, layout.pool_bytes, Vec::new());
            if let Some(dr) = data_refs {
                dr.ensure_len(decls.datas.len());
                dr.pooled_candidates.extend(layout.pooled_ids);
            }
            ColData::Pool { offset_table, pool }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_lower_switch_like(
    f: &mut Function,
    b: Block,
    arg: Value,
    mut cases: Vec<(u64, BlockCall)>,
    default: BlockCall,
    intermediates: &[Block],
    decls: &mut ModuleDecls,
    other_bodies: &[Option<Function>],
    data_refs: &mut Option<DataRefInfo>,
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

    // Verify SSA dominance on the post-rewrite CFG: no surviving block may use a value
    // defined in a block that becomes unreachable or in a bypassed surviving block.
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
    // Surviving bypassed blocks (`D != b`) can lose dominance over other surviving blocks `U != D`.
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

    // Lazily build module-wide `DataRefInfo` only when this switch actually has
    // a poolable `SymTable` candidate, avoiding full-module scans otherwise.
    let has_pool_candidate = !decls.ptr_32
        && (0..arity).any(|c| matches!(plans[c], ColPlan::SymTable) && col_may_pool(&cols[c], decls));
    if has_pool_candidate && data_refs.is_none() {
        *data_refs = Some(DataRefInfo::build(decls, other_bodies, f));
    }

    // Count data references inside blocks that will become unreachable so we
    // can both check whether pooled objects have zero surviving refs and keep
    // `data_refs` exact after rewriting.
    let mut dead_data_refs: FxHashMap<DataId, u32> = FxHashMap::default();
    if data_refs.is_some() {
        for &blk in &f.layout {
            if surviving.contains(blk.index()) {
                continue;
            }
            for &inst in f.block_insts(blk) {
                if let Some(did) = inst_data_ref(f.inst(inst)) {
                    *dead_data_refs.entry(did).or_insert(0) += 1;
                }
            }
        }
    }

    // Try upgrading eligible `SymTable` columns to relocation-free `PoolTable`s
    // (moves only: every moved DataId must have zero surviving references).
    let mut pool_layouts: SmallVec<[Option<PoolLayout>; MAX_COLS]> =
        (0..arity).map(|_| None).collect();
    if has_pool_candidate
        && let Some(dr) = data_refs.as_ref()
    {
        let mut kept_ids: FxHashSet<DataId> = FxHashSet::default();
        for p in &plans {
            if let ColPlan::Const(ConstVal::Sym(Symbol::Data(did), _)) = *p {
                kept_ids.insert(did);
            }
        }
        let mut claimed_ids = kept_ids.clone();
        let mut any_fallback = false;
        for c in 0..arity {
            if matches!(plans[c], ColPlan::SymTable) {
                if let Some(layout) = plan_pool_layout(&cols[c], decls, dr, &dead_data_refs, &claimed_ids) {
                    claimed_ids.extend(layout.pooled_ids.iter().copied());
                    plans[c] = ColPlan::PoolTable { offset_ty: layout.offset_ty };
                    pool_layouts[c] = Some(layout);
                } else {
                    any_fallback = true;
                    for &v in &cols[c] {
                        if let ConstVal::Sym(Symbol::Data(did), _) = v {
                            kept_ids.insert(did);
                            claimed_ids.insert(did);
                        }
                    }
                }
            }
        }
        // If another `SymTable` column fell back and kept a `DataId` alive,
        // cancel pooling on any earlier column that tried to move that `DataId`.
        if any_fallback {
            for c in 0..arity {
                if let Some(ref layout) = pool_layouts[c]
                    && layout.pooled_ids.iter().any(|id| kept_ids.contains(id))
                {
                    plans[c] = ColPlan::SymTable;
                    pool_layouts[c] = None;
                }
            }
        }
    }

    // Emit any needed ReadOnly lookup tables into `decls`.
    let mut tables: SmallVec<[ColData; MAX_COLS]> = SmallVec::new();
    for c in 0..arity {
        tables.push(build_lut_data(decls, plans[c], &cols[c], pool_layouts[c].take(), data_refs.as_mut()));
    }

    let emit_col_load = |f: &mut Function,
                         seq: &mut Vec<Inst>,
                         idx_val: Value,
                         idx_ptr: &mut Option<Value>,
                         plan: ColPlan,
                         col_data: ColData|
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
                let ColData::Table(table) = col_data else { unreachable!() };
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, table, ip, store_ty.bytes(), ptr_ty);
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
                let ColData::Table(table) = col_data else { unreachable!() };
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, table, ip, 8, ptr_ty);
                let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
                let (li, lv) = make1(f, InstData::Load { ty: ptr_ty, addr, offset: 0, flags }, ptr_ty);
                seq.push(li);
                lv
            }
            ColPlan::PoolTable { offset_ty } => {
                // `plan_column` restricts symbol tables to 64-bit pointers, so `offset_ty`
                // (`I16` or `I32`) is always strictly narrower than `ptr_ty` for `Uext`.
                debug_assert!(ptr_ty == Type::I64);
                let ColData::Pool { offset_table, pool } = col_data else { unreachable!() };
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, offset_table, ip, offset_ty.bytes(), ptr_ty);
                let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
                let (li, off_raw) = make1(f, InstData::Load { ty: offset_ty, addr, offset: 0, flags }, offset_ty);
                seq.push(li);
                let (wi, off_ptr) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: ptr_ty, arg: off_raw }, ptr_ty);
                seq.push(wi);
                let (pi, pool_base) = make1(f, InstData::SymbolAddr { sym: Symbol::Data(pool), offset: 0 }, ptr_ty);
                seq.push(pi);
                let (ai, res) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [pool_base, off_ptr] }, ptr_ty);
                seq.push(ai);
                res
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
        if let Some(dr) = data_refs.as_mut() {
            for (did, count) in dead_data_refs {
                dr.dec_by(did, count);
            }
            for &inst in &head_seq {
                if let Some(did) = inst_data_ref(f.inst(inst)) {
                    dr.inc(did);
                }
            }
        }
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

        let mut lut_seq: Vec<Inst> = Vec::new();
        let mut idx_ptr = None;
        let mut results: SmallVec<[Value; MAX_COLS]> = SmallVec::new();
        for c in 0..arity {
            results.push(emit_col_load(f, &mut lut_seq, idx_val, &mut idx_ptr, plans[c], tables[c]));
        }
        finish_dest(f, &mut lut_seq, &results);
        if let Some(dr) = data_refs.as_mut() {
            for (did, count) in dead_data_refs {
                dr.dec_by(did, count);
            }
            for &inst in head_seq.iter().chain(&lut_seq) {
                if let Some(did) = inst_data_ref(f.inst(inst)) {
                    dr.inc(did);
                }
            }
        }
        for &inst in &head_seq {
            f.copy_loc(old_term, inst);
        }
        let pos = f.block_insts(b).len() - 1;
        f.blocks[b.index()].insts.splice(pos..pos + 1, head_seq);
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

/// A single field read and direct return (or return-only join). No address
/// arithmetic, effects, or speculative memory access is allowed in an arm.
#[derive(Clone, Copy)]
struct FieldArm {
    base: Value,
    offset: u16,
    ty: Type,
    flags: MemFlags,
    nonnull: bool,
}

fn inspect_field_arm(f: &Function, bc: BlockCall) -> Option<FieldArm> {
    if !f.list(bc.args).is_empty() || !f.block_params(bc.block).is_empty() {
        return None;
    }
    let insts = f.block_insts(bc.block);
    let (&term, body) = insts.split_last()?;
    let (&load, rest) = body.split_first()?;
    let InstData::Load { ty, addr, offset, flags } = *f.inst(load) else { return None };
    if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::STACK)
        || !ty.is_int() || ty.bits() > 64 || f.value_type(addr) != f.ptr_ty()
    {
        return None;
    }
    let result = f.inst_results(load).next()?;
    let (result, nonnull) = match rest {
        [] => (result, false),
        &[i] if matches!(*f.inst(i), InstData::Unary { op: UnaryOp::NonNull, arg, .. } if f.resolve(arg) == result) => {
            (f.inst_results(i).next()?, true)
        }
        _ => return None,
    };
    let returns_one = |args: ValueList| f.list(args).len() == 1 && f.resolve(f.list(args)[0]) == result;
    match *f.inst(term) {
        InstData::Return { args } if returns_one(args) => {}
        InstData::Jump { dest } if returns_one(dest.args) => {
            let params = f.block_params(dest.block);
            let body = f.block_insts(dest.block);
            if params.len() != 1 || body.len() != 1 {
                return None;
            }
            let InstData::Return { args } = *f.inst(body[0]) else { return None };
            if f.list(args).len() != 1 || f.resolve(f.list(args)[0]) != params[0] {
                return None;
            }
        }
        _ => return None,
    }
    Some(FieldArm { base: f.resolve(addr), offset: u16::try_from(offset).ok()?, ty, flags, nonnull })
}

/// Lowers uniform sum-type field-accessor switches (x86-64) to an offset table + guarded load;
/// the sentinel branches to the original fallback before any field load executes.
fn try_lower_field_switch(
    f: &mut Function, b: Block, arg: Value, sw: &SwitchData,
    decls: &mut ModuleDecls, data_refs: &mut Option<DataRefInfo>,
) -> bool {
    const MIN_FIELDS: usize = 8;
    if !decls.x86_64 || decls.ptr_32 || f.has_invoke() || sw.cases.len() < MIN_FIELDS {
        return false;
    }
    let tag_ty = f.value_type(arg);
    if !tag_ty.is_int() || tag_ty.bits() > 64 {
        return false;
    }
    let mut arms = Vec::new();
    let mut fallback = Vec::new();
    let mut common: Option<FieldArm> = None;
    let mut groups = FxHashSet::default();
    let mut offsets = FxHashSet::default();
    for &(key, bc) in &sw.cases {
        if key > tag_ty.mask() { return false; }
        let Some(a) = inspect_field_arm(f, bc) else {
            fallback.push((key, bc));
            continue;
        };
        if let Some(c) = common
            && (a.base, a.ty, a.flags) != (c.base, c.ty, c.flags)
        {
            // Select exactly one uniform load family. A different
            // family stays on the original dispatch.
            fallback.push((key, bc));
            continue;
        }
        common = Some(FieldArm { nonnull: common.is_none_or(|c| c.nonnull) && a.nonnull, ..a });
        arms.push((key, a.offset));
        groups.insert(bc.block);
        offsets.insert(a.offset);
    }
    let Some(c) = common else { return false; };
    if arms.len() < MIN_FIELDS || groups.len() < 3 || offsets.len() < 2 || arms.len() * 4 < sw.cases.len() * 3 || fallback.len() > 4 {
        return false;
    }
    // Restrict the common address to a definition available before the
    // switch. This also excludes arm-local values without building a CFG
    // analysis for each rejected switch. The arms contain no effects other
    // than the load; their only successor is a return-only block, so removing
    // the old dispatch edges cannot destroy a definition used by fallback.
    let Some(entry) = f.entry_block() else { return false; };
    let base_available = match f.value_def(c.base) {
        ValueDef::Param(bb, _) => bb == b || bb == entry,
        ValueDef::Result(i, _) => f.block_insts(b).contains(&i) || f.block_insts(entry).contains(&i),
        ValueDef::Alias(_) => false,
    };
    if !base_available { return false; }
    let min = arms.iter().map(|&(k, _)| k).min().unwrap();
    let max = arms.iter().map(|&(k, _)| k).max().unwrap();
    let Some(span) = (max - min).checked_add(1) else { return false; };
    if span > MAX_SPAN || span > arms.len() as u64 * 8 { return false; }
    // An 8-bit tag can use a complete table without a range branch, when
    // its density justifies the extra bytes.
    let (first, count, full) = if tag_ty == Type::I8 && arms.len() * 8 >= 256 {
        (0, 256usize, true)
    } else { (min, span as usize, false) };
    let max_off = *offsets.iter().max().unwrap();
    let (store_ty, sentinel) = if max_off < 256 && !offsets.contains(&0) {
        (Type::I8, 0u16)
    } else if max_off < 255 {
        (Type::I8, 255u16)
    } else if !offsets.contains(&0) {
        (Type::I16, 0u16)
    } else if !offsets.contains(&u16::MAX) {
        (Type::I16, u16::MAX)
    } else { return false; };
    let mut values = vec![sentinel; count];
    for &(k, off) in &arms {
        values[(k-first) as usize] = off;
    }
    let bytes = if store_ty == Type::I8 {
        values.into_iter().map(|x| x as u8).collect()
    } else {
        values.into_iter().flat_map(u16::to_le_bytes).collect()
    };
    let data = define_lut_data(decls, store_ty.bytes(), bytes, Vec::new());
    if let Some(dr) = data_refs.as_mut() { dr.inc(data); }
    let ptr_ty = f.ptr_ty();
    let old_term = f.terminator(b).unwrap();
    let mut head_seq = Vec::new();
    let mut table_seq = Vec::new();
    let cold = f.blocks[b.index()].cold;
    let table_blk = if full { b } else { f.create_block() };
    let field_blk = f.create_block();
    let fallback_blk = f.create_block();
    for nb in [table_blk, field_blk, fallback_blk] { f.blocks[nb.index()].cold = cold; }
    let idx = if first == 0 { arg } else {
        let k = emit_const(f, &mut head_seq, ConstVal::Int(tag_ty, first), ptr_ty);
        let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [arg, k] }, tag_ty);
        head_seq.push(i);
        v
    };
    let slow = f.block_call(fallback_blk, &[]);
    if !full {
        let lim = emit_const(f, &mut head_seq, ConstVal::Int(tag_ty, count as u64 - 1), ptr_ty);
        let (i, cond) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [idx, lim] }, Type::I8);
        head_seq.push(i);
        let hit = f.block_call(table_blk, &[]);
        head_seq.push(f.make_inst(InstData::Brif { cond, then_dest: hit, else_dest: slow }, &[]));
    }
    let ip = widen_to_ptr(f, &mut table_seq, idx, tag_ty, ptr_ty);
    let addr = emit_table_addr(f, &mut table_seq, data, ip, store_ty.bytes(), ptr_ty);
    let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
    let (i, off) = make1(f, InstData::Load { ty: store_ty, addr, offset: 0, flags }, store_ty);
    table_seq.push(i);
    let invalid = emit_const(f, &mut table_seq, ConstVal::Int(store_ty, u64::from(sentinel)), ptr_ty);
    let (i, valid) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [off, invalid] }, Type::I8);
    table_seq.push(i);
    let hit = f.block_call(field_blk, &[]);
    table_seq.push(f.make_inst(InstData::Brif { cond: valid, then_dest: hit, else_dest: slow }, &[]));
    if full { head_seq.append(&mut table_seq); }
    let mut field_seq = Vec::new();
    let optr = widen_to_ptr(f, &mut field_seq, off, store_ty, ptr_ty);
    let (i, addr) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [c.base, optr] }, ptr_ty);
    field_seq.push(i);
    let (i, val) = make1(f, InstData::Load { ty: c.ty, addr, offset: 0, flags: c.flags }, c.ty);
    field_seq.push(i);
    // NonNull is a value assertion, not a transformation. Preserve it
    // when all matched cases have it; otherwise omit the extra assumption.
    let val = if c.nonnull {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::NonNull, ty: c.ty, arg: val }, c.ty);
        field_seq.push(i);
        v
    } else { val };
    let args = f.make_list(&[val]);
    field_seq.push(f.make_inst(InstData::Return { args }, &[]));
    let fallback_term = if fallback.is_empty() {
        f.make_inst(InstData::Jump { dest: sw.default }, &[])
    } else {
        let table = f.create_switch(SwitchData { cases: fallback, default: sw.default });
        f.make_inst(InstData::Switch { arg, table }, &[])
    };
    for &i in &head_seq { f.copy_loc(old_term, i); }
    let pos = f.block_insts(b).len()-1;
    f.blocks[b.index()].insts.splice(pos..pos+1, head_seq);
    let mut layout = Vec::new();
    if !full { layout.push(table_blk); }
    layout.extend([field_blk, fallback_blk]);
    for (blk, seq) in [(table_blk, table_seq), (field_blk, field_seq), (fallback_blk, vec![fallback_term])] {
        for i in seq {
            f.copy_loc(old_term, i);
            f.append_inst(blk, i);
        }
    }
    let at = f.layout.iter().position(|&x| x==b).unwrap();
    f.layout.splice(at+1..at+1, layout);
    true
}

fn layout_set(f: &Function) -> BitSet {
    let mut set = BitSet::new(f.blocks.len());
    for &blk in &f.layout {
        set.insert(blk.index());
    }
    set
}

fn run_on_func(
    f: &mut Function,
    decls: &mut ModuleDecls,
    other_bodies: &[Option<Function>],
    data_refs: &mut Option<DataRefInfo>,
) -> bool {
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
                    && (try_lower_field_switch(f, b, f.resolve(arg), &sw, decls, data_refs)
                    || try_lower_switch_like(
                        f,
                        b,
                        f.resolve(arg),
                        sw.cases,
                        sw.default,
                        &[],
                        decls,
                        other_bodies,
                        data_refs,
                    ))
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
                    && try_lower_switch_like(
                        f,
                        b,
                        arg,
                        cases,
                        default,
                        &intermediates,
                        decls,
                        other_bodies,
                        data_refs,
                    )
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
    run_with_threads(m, forge_ir::threads::limit())
}

fn run_with_threads(m: &mut Module, max_threads: usize) -> bool {
    let nf = m.bodies.len();
    let threads = max_threads.min(nf / 64 + 1);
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
    let mut data_refs: Option<DataRefInfo> = None;
    let mut any = false;
    for idx in candidates {
        if let Some(mut f) = m.bodies[idx].take() {
            let changed = run_on_func(&mut f, &mut m.decls, &m.bodies, &mut data_refs);
            m.bodies[idx] = Some(f);
            any |= changed;
        }
    }
    if let Some(dr) = data_refs
        && !dr.pooled_candidates.is_empty()
    {
        let nd = m.decls.datas.len();
        let mut dead = BitSet::new(nd);
        let mut any_dead = false;
        for &did in &dr.pooled_candidates {
            if did.index() < nd
                && dr.ref_count(did) == 0
                && !dr.is_aliased(did)
                && !m.decls.datas[did.index()].is_root()
                && dead.insert(did.index())
            {
                any_dead = true;
            }
        }
        if any_dead {
            forge_ir::remove_datas(m, &dead);
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{interp_check, parse};
    use crate::OptLevel;
    use forge_interp::{Interpreter, Val};
    use forge_ir::verify::verify_module;
    use std::fmt::Write;

    fn luts(m: &Module) -> Vec<&DataDecl> {
        m.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect()
    }

    #[test]
    fn field_switch_full_byte_wide_and_rejections() {
        // 1. Full 256-byte offset table with guarded fallback + nonnull + trap 2; idempotent and non-speculative.
        let cases: String = (0..34).map(|k| format!("{k}: block{}", if k == 11 { 4 } else { k % 3 + 1 })).collect::<Vec<_>>().join(", ");
        let src = format!(
            "decl @note(i8) import\nfunc @get(i64, i8, i8) -> i32 export {{\n\
             block0(p: i64, tag: i8, guard: i8): switch tag, block6 [{cases}]\n\
             block1:\n  a = load.i32 aligned p+4\n  na = nonnull.i32 a\n  jump block7(na)\n\
             block2:\n  b = load.i32 aligned p+8\n  jump block7(b)\n\
             block3:\n  c = load.i32 aligned p+12\n  return c\n\
             block4: brif guard, block5, block6\n\
             block5:\n  call @note(guard)\n  d = load.i32 aligned p+16\n  return d\n\
             block6: trap 2\n\
             block7(r: i32): return r\n}}\n"
        );
        let mut orig = parse(&src);
        orig.decls.x86_64 = true;
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        verify_module(&opt).unwrap();
        assert_eq!((opt.decls.datas.len(), opt.decls.datas[0].bytes.len(), opt.decls.datas[0].bytes[11], opt.decls.datas[0].bytes[255]), (1, 256, 0, 0));
        assert!(!run(&mut opt));
        let (mut a, mut b) = (Interpreter::new(&orig), Interpreter::new(&opt));
        let (pa, pb) = (a.mem.malloc(20).unwrap(), b.mem.malloc(20).unwrap());
        for (i, val) in [123u128, 0, 999, 77].into_iter().enumerate() {
            let off = (i as u64 + 1) * 4;
            a.mem.write_uint(pa + off, 4, val).unwrap();
            b.mem.write_uint(pb + off, 4, val).unwrap();
        }
        for tag in 0..=255u128 {
            for guard in 0..=1u128 {
                let valid = tag < 34 && (tag != 11 || guard != 0);
                for live in [true, false] {
                    if valid && !live { continue; }
                    let args = |p| [Val::u64(if live { p } else { 0 }), Val::new(Type::I8, tag), Val::new(Type::I8, guard)];
                    assert_eq!(a.call("get", &args(pa)), b.call("get", &args(pb)));
                    assert_eq!(a.log.len(), b.log.len());
                }
            }
        }

        // 2. Wide i16 tags (100..116) & u16 offsets (0, 300, 400) keep out-of-range fallback without speculative load.
        let wcases: String = (100..116).map(|k| format!("{k}: block{}", k % 3 + 1)).collect::<Vec<_>>().join(", ");
        let wsrc = format!(
            "func @get(i64, i16) -> i32 export {{\n\
             block0(p: i64, tag: i16): switch tag, block4 [{wcases}]\n\
             block1:\n  a = load.i32 aligned p\n  return a\n\
             block2:\n  b = load.i32 aligned p+300\n  return b\n\
             block3:\n  c = load.i32 aligned p+400\n  return c\n\
             block4:\n  z = iconst.i32 876\n  return z\n}}\n"
        );
        let mut worig = parse(&wsrc);
        worig.decls.x86_64 = true;
        let mut wopt = worig.clone();
        assert!(run(&mut wopt) && wopt.decls.datas[0].bytes.len() == 32);
        verify_module(&wopt).unwrap();
        let (mut wa, mut wb) = (Interpreter::new(&worig), Interpreter::new(&wopt));
        let (wpa, wpb) = (wa.mem.malloc(404).unwrap(), wb.mem.malloc(404).unwrap());
        for (off, val) in [(0u64, 123u128), (300, 999), (400, 77)] {
            wa.mem.write_uint(wpa + off, 4, val).unwrap();
            wb.mem.write_uint(wpb + off, 4, val).unwrap();
        }
        for tag in (98..=117u128).chain([0, 255, 256, 65535]) {
            let args = |p| [Val::u64(if (100..116).contains(&tag) { p } else { 0 }), Val::new(Type::I16, tag)];
            assert_eq!(wa.call("get", &args(wpa)), wb.call("get", &args(wpb)));
        }

        // 3. Rejections: volatile, unrelated base, mismatched flags, excessive fallback keys.
        let rcases: String = (0..12).map(|k| format!("{k}: block{}", k % 3 + 1)).collect::<Vec<_>>().join(", ");
        let rbase = format!(
            "func @get(i64, i64, i8) -> i32 export {{\n\
             block0(p: i64, q: i64, tag: i8): switch tag, block4 [{rcases}]\n\
             block1:\n  a = load.i32 volatile p+4\n  return a\n\
             block2:\n  b = load.i32 aligned p+8\n  return b\n\
             block3:\n  c = load.i32 aligned q+12\n  return c\n\
             block4: trap 2\n}}\n"
        );
        let rflags = rbase.replace("volatile p+4", "readonly p+4").replace("aligned q+12", "notrap aligned p+12");
        let ecases: String = (0..20).map(|k| format!("{k}: block{}", if k < 15 { k % 3 + 1 } else { 4 })).collect::<Vec<_>>().join(", ");
        let rexc = format!(
            "func @get(i64, i8) -> i32 export {{\n\
             block0(p: i64, tag: i8): switch tag, block5 [{ecases}]\n\
             block1:\n  a = load.i32 aligned p+4\n  return a\n\
             block2:\n  b = load.i32 aligned p+8\n  return b\n\
             block3:\n  c = load.i32 aligned p+12\n  return c\n\
             block4:\n  d = load.i32 volatile p+16\n  return d\n\
             block5: trap 2\n}}\n"
        );
        for bad in [&rbase, &rflags, &rexc] {
            let mut m = parse(bad);
            m.decls.x86_64 = true;
            assert!(!run(&mut m) && m.decls.datas.is_empty());
        }
    }

    #[test]
    fn linear_brif_dense_int_join_shared_default_and_trap2() {
        // 1. brif equality chain 0..=8 folds to single branchless block without emitting a table.
        let mut bsrc = String::from("func @from_repr(i16) -> i16 export {\nblock0(v0: i16): brif v0, block2, block1\nblock1:\n  z = iconst.i16 0\n  return z\n");
        for k in 1..=8 {
            let (cur, hit, nxt) = (2 * k, 2 * k + 1, 2 * k + 2);
            writeln!(bsrc, "block{cur}:\n  k{k} = iconst.i16 {k}\n  c{k} = icmp eq v0, k{k}\n  brif c{k}, block{hit}, block{nxt}\nblock{hit}: return k{k}").unwrap();
        }
        bsrc += "block18:\n  z2 = iconst.i16 0\n  return z2\n}\n";
        let orig = parse(&bsrc);
        let mut opt = orig.clone();
        assert!(run(&mut opt) && opt.body(opt.decls.func_by_name("from_repr").unwrap()).unwrap().layout.len() == 1 && opt.decls.datas.is_empty());
        verify_module(&opt).unwrap();
        let cases: Vec<Vec<Val>> = [0i16, 1, 2, 5, 8, 9, 100, -1].into_iter().map(|x| vec![Val::i16(x)]).collect();
        interp_check(&orig, &opt, "from_repr", &cases);

        // 2. Dense int switch 10..=14 -> compact 5-byte u8 table.
        let dsrc = "\
func @score(i32) -> i64 export {\n\
block0(x: i32): switch x, block_def [10: block1, 11: block2, 12: block3, 13: block4, 14: block5]\n\
block1:\n  v1 = iconst.i64 42\n  return v1\n\
block2:\n  v2 = iconst.i64 7\n  return v2\n\
block3:\n  v3 = iconst.i64 199\n  return v3\n\
block4:\n  v4 = iconst.i64 3\n  return v4\n\
block5:\n  v5 = iconst.i64 88\n  return v5\n\
block_def:\n  vd = iconst.i64 999\n  return vd\n}\n";
        let orig_d = parse(dsrc);
        let mut opt_d = orig_d.clone();
        assert!(run(&mut opt_d) && opt_d.decls.datas.len() == 1 && opt_d.decls.datas[0].bytes == vec![42, 7, 199, 3, 88]);
        verify_module(&opt_d).unwrap();
        let dcases: Vec<Vec<Val>> = [0i32, 9, 10, 11, 12, 13, 14, 15, -1].into_iter().map(|x| vec![Val::i32(x)]).collect();
        interp_check(&orig_d, &opt_d, "score", &dcases);

        // 3. Shared join block + self-contained arm shared by case 0 and default.
        let jsrc = "\
func @join_score(i32) -> i32 export {\n\
block0(x: i32): switch x, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]\n\
block1:\n  v0 = iconst.i32 10\n  jump block7(v0)\n\
block2:\n  v1 = iconst.i32 25\n  jump block7(v1)\n\
block3:\n  v2 = iconst.i32 5\n  jump block7(v2)\n\
block4:\n  v3 = iconst.i32 99\n  jump block7(v3)\n\
block5:\n  v4 = iconst.i32 1\n  jump block7(v4)\n\
block6:\n  vd = iconst.i32 0\n  jump block7(vd)\n\
block7(res: i32):\n  one = iconst.i32 1\n  out = iadd res, one\n  return out\n}\n";
        let shared = jsrc.replace("0: block1", "0: block6");
        let jcases: Vec<Vec<Val>> = [-1i32, 0, 1, 2, 3, 4, 5, 42].into_iter().map(|x| vec![Val::i32(x)]).collect();
        for s in [jsrc, shared.as_str()] {
            let o = parse(s);
            let mut m = o.clone();
            assert!(run(&mut m));
            verify_module(&m).unwrap();
            interp_check(&o, &m, "join_score", &jcases);
        }

        // 4. `trap 2` abort default is NOT treated as unreachable.
        let tsrc = "\
func @abort_def(i32) -> i32 export {\n\
block0(x: i32): switch x, block7 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n\
block1:\n  r0 = iconst.i32 10\n  return r0\n\
block2:\n  r1 = iconst.i32 23\n  return r1\n\
block3:\n  r2 = iconst.i32 7\n  return r2\n\
block4:\n  r3 = iconst.i32 99\n  return r3\n\
block5:\n  r4 = iconst.i32 42\n  return r4\n\
block6:\n  r5 = iconst.i32 5\n  return r5\n\
block7: trap 2\n}\n";
        let orig_t = parse(tsrc);
        let mut opt_t = orig_t.clone();
        assert!(run(&mut opt_t));
        verify_module(&opt_t).unwrap();
        let tcases: Vec<Vec<Val>> = [0i32, 1, 2, 3, 4, 5, 6, 4096].into_iter().map(|x| vec![Val::i32(x)]).collect();
        interp_check(&orig_t, &opt_t, "abort_def", &tcases);
        let mut ti = Interpreter::new(&opt_t);
        assert!(ti.call("abort_def", &[Val::i32(6)]).is_err() && ti.call("abort_def", &[Val::i32(4096)]).is_err());
    }

    #[test]
    fn dominance_and_safety_refusals() {
        let cases = [
            // Default block uses k2 from bypassed intermediate block4.
            "func @f(i32) -> i32 export {\n\
             block0(x: i32):\n  k0 = iconst.i32 0\n  c0 = icmp eq x, k0\n  brif c0, block1, block2\n\
             block1:\n  r0 = iconst.i32 10\n  return r0\n\
             block2:\n  k1 = iconst.i32 1\n  c1 = icmp eq x, k1\n  brif c1, block3, block4\n\
             block3:\n  r1 = iconst.i32 20\n  return r1\n\
             block4:\n  k2 = iconst.i32 2\n  c2 = icmp eq x, k2\n  brif c2, block7, block5\n\
             block5:\n  k3 = iconst.i32 3\n  c3 = icmp eq x, k3\n  brif c3, block6, block7\n\
             block6:\n  r3 = iconst.i32 30\n  return r3\n\
             block7: return k2\n}\n",
            // Arm reachable from default uses k3 from bypassed intermediate block6.
            "decl @side() import nounwind\nfunc @f(i32) -> i32 export {\n\
             block0(x: i32):\n  k0 = iconst.i32 0\n  c0 = icmp eq x, k0\n  brif c0, block1, block2\n\
             block1:\n  r0 = iconst.i32 10\n  return r0\n\
             block2:\n  k1 = iconst.i32 1\n  c1 = icmp eq x, k1\n  brif c1, block3, block4\n\
             block3:\n  r1 = iconst.i32 20\n  return r1\n\
             block4:\n  k2 = iconst.i32 2\n  c2 = icmp eq x, k2\n  brif c2, block5, block6\n\
             block5:\n  r2 = iconst.i32 30\n  return r2\n\
             block6:\n  k3 = iconst.i32 3\n  c3 = icmp eq x, k3\n  brif c3, block7, block8\n\
             block7: return k3\n\
             block8:\n  call @side()\n  jump block7\n}\n",
            // Surviving arm block6 (reachable via block9) loses dominance over join block7.
            "func @f(i32, i8) -> i64 export {\n\
             block0(x: i32, y: i8): brif y, block9, block1\n\
             block9: jump block6\n\
             block1: switch x, block8 [0: block2, 1: block3, 2: block4, 3: block5]\n\
             block2: jump block6\nblock3: jump block6\nblock4: jump block6\nblock5: jump block6\n\
             block6:\n  w = uext.i64 x\n  c = iconst.i64 5\n  jump block7(c)\n\
             block7(res: i64):\n  out = iadd res, w\n  return out\n\
             block8:\n  z = iconst.i64 0\n  return z\n}\n",
            // Join block4 loops back into arm tail block3 using w from surviving block2.
            "decl @side() import nounwind\nfunc @f(i32, i8) -> i64 export {\n\
             block0(x: i32, y: i8): switch x, block6 [0: block7, 1: block8, 2: block9, 3: block10]\n\
             block7: jump block2\nblock8: jump block2\nblock9: jump block2\nblock10: jump block2\n\
             block6:\n  call @side()\n  jump block2\n\
             block2:\n  w = uext.i64 x\n  jump block3\n\
             block3:\n  _t = trunc.i32 w\n  c = iconst.i64 5\n  jump block4(c)\n\
             block4(res: i64): brif y, block3, block5\n\
             block5: return res\n}\n",
        ];
        for src in cases {
            let mut m = parse(src);
            assert!(!run(&mut m), "must bail to preserve dominance:\n{src}");
            verify_module(&m).unwrap();
            crate::optimize_module(&mut m, OptLevel::O2);
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn str_pair_pooling_u32_alignment_and_disjoint_columns() {
        // 1. Named non-anon str pair -> SymTable (48B, 6 relocs) + u8 len table in 1 block.
        let mut s_named = String::new();
        for k in 0..6 { writeln!(s_named, "data @s{k} local rodata align 1 = \"name_{k}\"").unwrap(); }
        s_named += "func @name(i8) -> i64, i64 export {\nblock0(x: i8): switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 { writeln!(s_named, "block{}:\n  p{k} = symbol_addr @s{k}\n  l{k} = iconst.i64 {}\n  return p{k}, l{k}", k + 1, 6 + (k % 3)).unwrap(); }
        s_named += "block_def: trap 1\n}\n";
        let mut mn = parse(&s_named);
        mn.decls.unreachable_traps = true;
        assert!(run(&mut mn) && mn.body(mn.decls.func_by_name("name").unwrap()).unwrap().layout.len() == 1);
        verify_module(&mn).unwrap();
        let ln = luts(&mn);
        assert_eq!((ln.len(), ln[0].bytes.len(), ln[0].relocs.len(), &ln[1].bytes), (2, 48, 6, &vec![6, 7, 8, 6, 7, 8]));

        // 2. Anon 9-arm str pair with duplicates, prefix overlap, shared DataId, +7 addend -> u16 offset table + 28B pool + u8 lens, 0 relocs.
        let psrc = "\
data @__forge_alloc.0 local rodata align 1 = \"http\"\n\
data @__forge_alloc.1 local rodata align 1 = \"https\"\n\
data @__forge_alloc.2 local rodata align 1 = \"http2\"\n\
data @__forge_alloc.3 local rodata align 1 = \"http\"\n\
data @__forge_alloc.4 local rodata align 1 = \"grpc\"\n\
data @__forge_alloc.5 local rodata align 1 = \"prefix_tail\"\n\
data @__forge_alloc.6 local rodata align 1 = \"ws\"\n\
data @__forge_alloc.7 local rodata align 1 = \"wss\"\n\
data @__forge_alloc.8 local rodata align 1 = \"unknown\"\n\
func @proto(i32) -> i64, i64 export {\n\
block0(x: i32): switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7, 7: block8, 8: block9]\n\
block1:\n  p0 = symbol_addr @__forge_alloc.0\n  l0 = iconst.i64 4\n  return p0, l0\n\
block2:\n  p1 = symbol_addr @__forge_alloc.1\n  l1 = iconst.i64 5\n  return p1, l1\n\
block3:\n  p2 = symbol_addr @__forge_alloc.2\n  l2 = iconst.i64 5\n  return p2, l2\n\
block4:\n  p3 = symbol_addr @__forge_alloc.3\n  l3 = iconst.i64 4\n  return p3, l3\n\
block5:\n  p4 = symbol_addr @__forge_alloc.4\n  l4 = iconst.i64 4\n  return p4, l4\n\
block6:\n  p5 = symbol_addr @__forge_alloc.5+7\n  l5 = iconst.i64 4\n  return p5, l5\n\
block7:\n  p6 = symbol_addr @__forge_alloc.6\n  l6 = iconst.i64 2\n  return p6, l6\n\
block8:\n  p7 = symbol_addr @__forge_alloc.7\n  l7 = iconst.i64 3\n  return p7, l7\n\
block9:\n  p8 = symbol_addr @__forge_alloc.4\n  l8 = iconst.i64 4\n  return p8, l8\n\
block_def:\n  pd = symbol_addr @__forge_alloc.8\n  ld = iconst.i64 7\n  return pd, ld\n}\n";
        let orig_p = parse(psrc);
        let mut opt_p = orig_p.clone();
        assert!(run(&mut opt_p));
        verify_module(&opt_p).unwrap();
        assert!(opt_p.decls.datas.iter().all(|d| d.relocs.is_empty() && d.kind == DataKind::ReadOnly));
        assert!(opt_p.decls.data_by_name("__forge_alloc.8").is_some() && (0..8).all(|i| opt_p.decls.data_by_name(&format!("__forge_alloc.{i}")).is_none()));
        let lp = luts(&opt_p);
        assert_eq!((lp.len(), lp[0].bytes.len(), lp[0].align, lp[1].bytes.len(), lp[1].align), (3, 18, 2, 28, 1));
        assert_eq!(lp[2].bytes, vec![4, 5, 5, 4, 4, 4, 2, 3, 4]);
        let (mut ip0, mut ip1) = (Interpreter::new(&orig_p), Interpreter::new(&opt_p));
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99] {
            let (r0, r1) = (ip0.call("proto", &[Val::i32(x)]).unwrap(), ip1.call("proto", &[Val::i32(x)]).unwrap());
            assert_eq!(r0[1], r1[1]);
            assert_eq!(ip0.mem.slice(r0[0].as_u64(), r0[1].as_u64()).unwrap(), ip1.mem.slice(r1[0].as_u64(), r1[1].as_u64()).unwrap());
            if x == 5 {
                assert_eq!(ip1.mem.slice(r1[0].as_u64() - 7, 11).unwrap(), b"prefix_tail");
            }
        }
        assert_eq!(ip1.call("proto", &[Val::i32(4)]).unwrap()[0], ip1.call("proto", &[Val::i32(8)]).unwrap()[0]);
        let mut full = orig_p.clone();
        crate::optimize_module(&mut full, OptLevel::O2);
        verify_module(&full).unwrap();
        assert!(full.decls.datas.iter().all(|d| d.relocs.is_empty()));

        // 3. Large 6x16 KiB blobs -> u32 offset table (24B, align 4) + 96 KiB pool.
        let mut lsrc = String::new();
        for k in 0..6 { writeln!(lsrc, "data @__forge_alloc.{k} local rodata align 1 = \"x\"").unwrap(); }
        lsrc += "func @get_buf(i32) -> i64 export {\nblock0(x: i32): switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 { writeln!(lsrc, "block{}:\n  p{k} = symbol_addr @__forge_alloc.{k}\n  return p{k}", k + 1).unwrap(); }
        lsrc += "block_def: trap 1\n}\n";
        let mut ml = parse(&lsrc);
        for k in 0u8..6 {
            let mut b = vec![0x10 + k; 16384];
            (b[0], b[16383]) = (k, 0xa0 + k);
            ml.decls.datas[k as usize].bytes = b;
        }
        ml.decls.unreachable_traps = true;
        let orig_l = ml.clone();
        assert!(run(&mut ml));
        verify_module(&ml).unwrap();
        assert_eq!((ml.decls.datas.len(), ml.decls.datas[0].bytes.len(), ml.decls.datas[0].align, ml.decls.datas[1].bytes.len()), (2, 24, 4, 6 * 16384));
        let (mut il0, mut il1) = (Interpreter::new(&orig_l), Interpreter::new(&ml));
        for k in 0..6i32 {
            let (p0, p1) = (il0.call("get_buf", &[Val::i32(k)]).unwrap()[0].as_u64(), il1.call("get_buf", &[Val::i32(k)]).unwrap()[0].as_u64());
            assert_eq!(il0.mem.slice(p0, 16384).unwrap(), il1.mem.slice(p1, 16384).unwrap());
        }

        // 4. Aligned anon data (1, 4, 8, 16) preserves every entry's alignment.
        let asrc = "\
data @__forge_alloc.0 local rodata align 1 = \"a\"\n\
data @__forge_alloc.1 local rodata align 4 = \"bbbb\"\n\
data @__forge_alloc.2 local rodata align 8 = \"cccccccc\"\n\
data @__forge_alloc.3 local rodata align 16 = \"dddddddddddddddd\"\n\
data @__forge_alloc.4 local rodata align 4 = \"eeee\"\n\
data @__forge_alloc.5 local rodata align 1 = \"fff\"\n\
func @aligned_pick(i32) -> i64 export {\n\
block0(x: i32): switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n\
block1:\n  p0 = symbol_addr @__forge_alloc.0\n  return p0\n\
block2:\n  p1 = symbol_addr @__forge_alloc.1\n  return p1\n\
block3:\n  p2 = symbol_addr @__forge_alloc.2\n  return p2\n\
block4:\n  p3 = symbol_addr @__forge_alloc.3\n  return p3\n\
block5:\n  p4 = symbol_addr @__forge_alloc.4\n  return p4\n\
block6:\n  p5 = symbol_addr @__forge_alloc.5\n  return p5\n\
block_def: trap 1\n}\n";
        let mut ma = parse(asrc);
        ma.decls.unreachable_traps = true;
        assert!(run(&mut ma) && ma.decls.datas.len() == 2 && ma.decls.datas[1].align == 16 && ma.decls.datas.iter().all(|d| d.relocs.is_empty()));
        verify_module(&ma).unwrap();
        let mut ia = Interpreter::new(&ma);
        for (k, &(bytes, align)) in [(b"a".as_slice(), 1u64), (b"bbbb", 4), (b"cccccccc", 8), (b"dddddddddddddddd", 16), (b"eeee", 4), (b"fff", 1)].iter().enumerate() {
            let ptr = ia.call("aligned_pick", &[Val::i32(k as i32)]).unwrap()[0].as_u64();
            assert_eq!(ptr % align, 0);
            assert_eq!(ia.mem.slice(ptr, bytes.len() as u64).unwrap(), bytes);
        }

        // 5. Two disjoint sym columns pool independently -> 4 datas, 0 relocs.
        let mut dsrc = String::new();
        for k in 0..12 { writeln!(dsrc, "data @__forge_alloc.{k} local rodata align 1 = \"val_{k:02}\"").unwrap(); }
        dsrc += "func @pick2(i32) -> i64, i64 export {\nblock0(x: i32): switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 { writeln!(dsrc, "block{}:\n  a{k} = symbol_addr @__forge_alloc.{k}\n  b{k} = symbol_addr @__forge_alloc.{}\n  return a{k}, b{k}", k + 1, k + 6).unwrap(); }
        dsrc += "block_def: trap 1\n}\n";
        let mut orig_2 = parse(&dsrc);
        orig_2.decls.unreachable_traps = true;
        let mut opt_2 = orig_2.clone();
        assert!(run(&mut opt_2) && opt_2.decls.datas.len() == 4 && opt_2.decls.datas.iter().all(|d| d.relocs.is_empty()));
        verify_module(&opt_2).unwrap();
        let (mut i20, mut i21) = (Interpreter::new(&orig_2), Interpreter::new(&opt_2));
        for x in 0..6i32 {
            let (r0, r1) = (i20.call("pick2", &[Val::i32(x)]).unwrap(), i21.call("pick2", &[Val::i32(x)]).unwrap());
            for c in 0..2 {
                assert_eq!(i20.mem.slice(r0[c].as_u64(), 6).unwrap(), i21.mem.slice(r1[c].as_u64(), 6).unwrap());
            }
        }
    }

    #[test]
    fn pooling_fallbacks_non_poolable_and_moves_only() {
        let pick6 = |prefix: &str| {
            let mut s = format!("{prefix}func @pick(i32) -> i64 export {{\nblock0(x: i32): switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n");
            for k in 0..6 { writeln!(s, "block{}:\n  p{k} = symbol_addr @__forge_alloc.{k}\n  return p{k}", k + 1).unwrap(); }
            s + "block_def:\n  z = iconst.i64 0\n  return z\n}\n"
        };
        let mk_decls = |f: &dyn Fn(usize) -> String| (0..6).map(f).collect::<String>();
        let exported = mk_decls(&|k| format!("data @__forge_alloc.{k} {} rodata align 1 = \"exp_{k}\"\n", if k == 2 { "export" } else { "local" }));
        let writable = mk_decls(&|k| format!("data @__forge_alloc.{k} local {} align 1 = \"mut_{k}\"\n", if k == 3 { "data" } else { "rodata" }));
        let reloc = format!("data @target local rodata align 1 = \"tgt\"\n{}", mk_decls(&|k| if k == 4 {
            "data @__forge_alloc.4 local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @target\n".into()
        } else {
            format!("data @__forge_alloc.{k} local rodata align 1 = \"rel_{k}\"\n")
        }));
        let shared_ext = format!(
            "{}func @get0() -> i64 export {{\nblock0:\n  p = symbol_addr @__forge_alloc.0\n  return p\n}}\n",
            mk_decls(&|k| format!("data @__forge_alloc.{k} local rodata align 1 = \"str_{k}!\"\n"))
        );
        let cases7: Vec<Vec<Val>> = (-1i32..=6).map(|x| vec![Val::i32(x)]).collect();
        for (name, src) in [("exported", pick6(&exported)), ("writable", pick6(&writable)), ("reloc", pick6(&reloc)), ("shared_ext", pick6(&shared_ext))] {
            let orig = parse(&src);
            let mut opt = orig.clone();
            assert!(run(&mut opt), "{name}");
            verify_module(&opt).unwrap();
            let lt = luts(&opt);
            assert_eq!((lt.len(), lt[0].bytes.len(), lt[0].relocs.len()), (1, 48, 6), "{name}");
            interp_check(&orig, &opt, "pick", &cases7);
            if name == "shared_ext" {
                let mut vm = Interpreter::new(&opt);
                assert_eq!(vm.call("pick", &[Val::i32(0)]).unwrap(), vm.call("get0", &[]).unwrap());
            }
        }

        // Nullable symbol switch with null hole at 3 (both named & anon) + gap filled by surviving default arm.
        let mk_gap = |anon: bool, def_sym: bool| {
            let pfx = if anon { "__forge_alloc." } else { "f" };
            let mut s = String::new();
            for k in [0, 1, 2, 4, 5, 6] { writeln!(s, "data @{pfx}{k} local rodata align 1 = \"gap_{k}\"").unwrap(); }
            if def_sym { s += "data @__forge_alloc.99 local rodata align 1 = \"unknown\"\n"; }
            s += "func @pick_gap(i32) -> i64 export {\nblock0(x: i32): switch x, block_def [0: block1, 1: block2, 2: block3, 4: block4, 5: block5, 6: block6]\n";
            for (i, k) in [0, 1, 2, 4, 5, 6].into_iter().enumerate() { writeln!(s, "block{}:\n  p{k} = symbol_addr @{pfx}{k}\n  return p{k}", i + 1).unwrap(); }
            if def_sym { s += "block_def:\n  pd = symbol_addr @__forge_alloc.99\n  return pd\n}\n"; }
            else { s += "block_def:\n  z = iconst.i64 0\n  return z\n}\n"; }
            s
        };
        let gcases: Vec<Vec<Val>> = [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 99].into_iter().map(|x| vec![Val::i32(x)]).collect();
        for (anon, def_sym, exp_relocs) in [(false, false, 6), (true, false, 6), (true, true, 7)] {
            let orig = parse(&mk_gap(anon, def_sym));
            let mut opt = orig.clone();
            assert!(run(&mut opt));
            verify_module(&opt).unwrap();
            let lt = luts(&opt);
            assert_eq!((lt.len(), lt[0].bytes.len(), lt[0].relocs.len()), (1, 56, exp_relocs));
            if !def_sym { assert_eq!(&lt[0].bytes[24..32], &[0u8; 8]); }
            interp_check(&orig, &opt, "pick_gap", &gcases);
            if def_sym {
                let mut vm = Interpreter::new(&opt);
                assert_eq!(vm.call("pick_gap", &[Val::i32(3)]).unwrap(), vm.call("pick_gap", &[Val::i32(99)]).unwrap());
            }
        }

        // Two SymTable columns sharing @__forge_alloc.0 both fall back to SymTable preserving ptr::eq.
        let mut two = String::new();
        for k in 0..11 { writeln!(two, "data @__forge_alloc.{k} local rodata align 1 = \"c_{k:02}\"").unwrap(); }
        two += "func @pair(i32) -> i64, i64 export {\nblock0(x: i32): switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 { writeln!(two, "block{}:\n  a{k} = symbol_addr @__forge_alloc.{k}\n  b{k} = symbol_addr @__forge_alloc.{}\n  return a{k}, b{k}", k + 1, if k == 0 { 0 } else { 5 + k }).unwrap(); }
        two += "block_def: trap 1\n}\n";
        let mut mp = parse(&two);
        mp.decls.unreachable_traps = true;
        assert!(run(&mut mp));
        verify_module(&mp).unwrap();
        let lp = luts(&mp);
        assert_eq!((lp.len(), lp[0].relocs.len(), lp[1].relocs.len()), (2, 6, 6));
        let r0 = Interpreter::new(&mp).call("pair", &[Val::i32(0)]).unwrap();
        assert_eq!(r0[0], r0[1]);
    }

    #[test]
    fn parallel_switch_lut_matches_single_threaded() {
        let mut src = String::new();
        for i in 0..195 {
            if i % 3 == 0 {
                let b = i * 3;
                writeln!(
                    src,
                    "func @sw_{i}(i32) -> i32 export {{\nblock0(x: i32): switch x, block5 [0: block1, 1: block2, 2: block3, 3: block4]\n\
                     block1:\n  v1 = iconst.i32 {}\n  return v1\nblock2:\n  v2 = iconst.i32 {}\n  return v2\n\
                     block3:\n  v3 = iconst.i32 {}\n  return v3\nblock4:\n  v4 = iconst.i32 {}\n  return v4\n\
                     block5:\n  v5 = iconst.i32 0\n  return v5\n}}",
                    b + 7, b + 19, b + 3, b + 41
                ).unwrap();
            } else {
                writeln!(src, "func @plain_{i}(i32) -> i32 export {{\nblock0(x: i32):\n  c = iconst.i32 {i}\n  y = iadd x, c\n  return y\n}}").unwrap();
            }
        }
        let mut m1 = parse(&src);
        let mut m4 = m1.clone();
        assert!(run_with_threads(&mut m1, 1) && run_with_threads(&mut m4, 4));
        verify_module(&m1).unwrap();
        verify_module(&m4).unwrap();
        assert_eq!(format!("{m1}"), format!("{m4}"));
    }
}
