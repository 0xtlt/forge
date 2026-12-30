//! Compare the first byte inline for lexicographic slice comparisons.
//! Tree searches over strings often decide the ordering on this byte.

use crate::{PassCtx, util::make1};
use forge_ir::*;

fn min_length(f: &Function, len: Value) -> bool {
    match f.value_inst_data(len) {
        Some(InstData::Binary { op: BinaryOp::Umin, .. }) => true,
        Some(&InstData::Select { cond, args }) => match f.value_inst_data(cond) {
            Some(InstData::Icmp {
                cc: IntCC::Ult | IntCC::Ule,
                args: cmp,
            }) => args == *cmp,
            Some(InstData::Icmp {
                cc: IntCC::Ugt | IntCC::Uge,
                args: [a, b],
            }) => args == [*b, *a],
            _ => false,
        },
        _ => false,
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut sites = Vec::new();
    for (b, i) in f.layout_insts() {
        let InstData::Call { callee, args } = *f.inst(i) else { continue };
        let d = &cx.decls.funcs[callee.index()];
        if d.linkage != Linkage::Import || d.name != "memcmp" || f.blocks[b.index()].cold {
            continue;
        }
        let &[a, rhs, len] = f.list(args) else { continue };
        if f.num_results(i) == 1
            && f.value_type(f.first_result(i)) == Type::I32
            && [a, rhs, len].iter().all(|&v| f.value_type(v) == f.ptr_ty())
            && min_length(f, len)
            && !matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Invoke { .. }))
        {
            sites.push((b, i, [a, rhs, len]));
        }
    }
    if sites.is_empty() {
        return false;
    }
    let uses = crate::util::use_counts(f);
    // Prove both shortcuts on the original CFG, before any site is split.
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    let paths: Vec<_> = sites.iter().map(|&(b, i, [_, _, len])| {
        let nonempty = matches!(cfg.preds(b), &[p]
            if p != b && Some(b) != f.entry_block() && f.terminator(p).is_some_and(|t|
                matches!(*f.inst(t), InstData::Brif { cond, then_dest, else_dest }
                    if f.resolve(cond) == f.resolve(len) && then_dest.block == b && else_dest.block != b)));
        let branch = result_branch(f, b, i, &uses, cfg);
        Paths { nonempty, branch }
    }).collect();
    // Split from the end so earlier sites stay in the original block.
    // The inline short compare costs ~35 instructions per site: O3 only,
    // and not on wasm32, where it grows a module by kilobytes (every sort
    // of strings) and runs more instructions than the `memcmp` call.
    let short = cx.level == crate::OptLevel::O3 && f.ptr_ty() == Type::I64;
    for (&(b, i, args), path) in sites.iter().zip(paths).rev() {
        expand(f, b, i, args, &uses, short, path);
    }
    crate::util::resolve_aliases(f);
    true
}

struct Paths {
    nonempty: bool,
    branch: Option<BlockCall>,
}

/// A nonzero byte difference decides a branch on the result. All uses
/// must travel through the terminator, including any edge arguments.
fn result_branch(f: &mut Function, b: Block, call: Inst, uses: &[u32], cfg: &analysis::Cfg) -> Option<BlockCall> {
    let &[.., prev, term] = f.block_insts(b) else { return None };
    if prev != call { return None; }
    let old = f.first_result(call);
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return None };
    if cond != old { return None; }
    let mut n = 0;
    f.for_each_arg(term, |v| n += u32::from(f.resolve(v) == old));
    if n == uses[old.index()] {
        return Some(then_dest);
    }

    // A private successor often checks the sign directly. Pass its sole
    // remaining use on the edge so both paths can enter with their own
    // result. The CFG and the old result's use count stay unchanged.
    let target = then_dest.block;
    if uses[old.index()] != 2 || target == b || target == else_dest.block || Some(target) == f.entry_block()
        || cfg.preds(target) != [b] || !f.block_params(target).is_empty()
    {
        return None;
    }
    let test = f.block_insts(target).iter().copied().take(4).find(|&i| {
        matches!(*f.inst(i), InstData::Icmp { args, .. } if args.contains(&old))
    })?;
    let param = f.append_block_param(target, Type::I32);
    let InstData::Icmp { args, .. } = f.inst_mut(test) else { unreachable!() };
    args[usize::from(args[1] == old)] = param;
    let then_dest = f.block_call(target, &[old]);
    *f.inst_mut(term) = InstData::Brif { cond, then_dest, else_dest };
    Some(then_dest)
}

fn emit(f: &mut Function, b: Block, data: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, data, ty);
    f.append_inst(b, i);
    v
}

fn finish(f: &mut Function, b: Block, data: InstData) {
    let i = f.make_inst(data, &[]);
    f.append_inst(b, i);
}

#[derive(Clone, Copy)]
struct TieBreak {
    extend: Inst,
    select: Inst,
    equal: Value,
}

/// Rust slice ordering uses the length difference when the prefix matches.
/// On the unequal edge the byte difference already decides the result.
fn tie_break(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<TieBreak> {
    let &[extend, select, ..] = after else { return None };
    if !matches!(*f.inst(extend), InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg } if arg == cmp) {
        return None;
    }
    let wide = f.first_result(extend);
    let InstData::Select { cond, args: [nonzero, equal] } = *f.inst(select) else { return None };
    (cond == wide && nonzero == wide && uses[cmp.index()] == 1 && uses[wide.index()] == 2)
        .then_some(TieBreak { extend, select, equal })
}

/// A match on the sign of the comparison can branch directly on the
/// unsigned bytes. The join still handles empty slices and equal bytes.
fn ordering_targets(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<[BlockCall; 2]> {
    let &[left, right, order, term] = after else { return None };
    if ![left, right].iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. })) {
        return None;
    }
    let [l, r] = [left, right].map(|i| f.first_result(i));
    let InstData::Binary { op: BinaryOp::Isub, args } = *f.inst(order) else { return None };
    let InstData::Switch { arg, table } = *f.inst(term) else { return None };
    // A direct edge skips all four instructions. None of their results,
    // or the comparison itself, may be used in a successor.
    if (args != [l, r] && args != [r, l])
        || arg != f.first_result(order)
        || uses[cmp.index()] != 2
        || [l, r, arg].iter().any(|v| uses[v.index()] != 1)
    {
        return None;
    }
    let (x, y, true, vals) = crate::instcombine::ord3(f, arg, 0)? else { return None };
    let outcomes = if x == cmp && f.iconst_value(y) == Some(0) {
        [vals[0], vals[2]]
    } else if y == cmp && f.iconst_value(x) == Some(0) {
        [vals[2], vals[0]]
    } else {
        return None;
    };
    let table = &f.switches[table.index()];
    Some(outcomes.map(|v| table.cases.iter().find(|(k, _)| *k as u128 == v).map_or(table.default, |c| c.1)))
}

/// Whether every use of `v` reads at most its sign: an `icmp` of it against
/// zero. (A branch on it tests zero as well, but is left out: a use in a
/// terminator is not worth the extra matching.)
fn sign_compared(f: &Function, v: Value) -> bool {
    let v = f.resolve(v);
    for (_, i) in f.layout_insts() {
        let InstData::Icmp { args: [x, y], .. } = *f.inst(i) else {
            let mut uses = false;
            f.for_each_arg(i, |a| uses |= f.resolve(a) == v);
            if uses {
                return false;
            }
            continue;
        };
        for (a, b) in [(x, y), (y, x)] {
            if f.resolve(a) == v && !matches!(f.iconst_value(f.resolve(b)), Some(0)) {
                return false;
            }
        }
    }
    true
}

fn expand(f: &mut Function, b: Block, call: Inst, [a, rhs, len]: [Value; 3], uses: &[u32], can_short: bool, Paths { nonempty, branch }: Paths) {
    let pos = f.block_insts(b).iter().position(|&i| i == call).unwrap();
    let tie = tie_break(f, &f.block_insts(b)[pos + 1..], f.first_result(call), uses);
    let last = tie.map_or(call, |t| t.select);
    let old = f.first_result(last);
    let after = pos + if tie.is_some() { 3 } else { 1 };
    let targets = ordering_targets(f, &f.block_insts(b)[after..], old, uses);
    // The short expansion computes memcmp's sign, not its value: it may stand
    // in for the result only where every use reads it as a sign. The ordering
    // pattern above proved that for its two compares; otherwise every use of
    // the replaced value must be an `icmp` against zero.
    let short = can_short && (targets.is_some() || sign_compared(f, old));
    let ty = f.value_type(old);
    let tail = f.blocks[b.index()].insts.split_off(after);
    f.blocks[b.index()].insts.truncate(pos);
    let first = if nonempty { b } else { f.create_block() };
    let [fallback, cont] = [(); 2].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == b).unwrap() + 1;
    f.layout.splice(at..at, (!nonempty).then_some(first).into_iter().chain([fallback, cont]));
    f.emit_order.clear();
    f.blocks[cont.index()].insts = tail;
    let result = f.append_block_param(cont, ty);
    if !nonempty {
        let empty = tie.map_or_else(|| emit(f, b, InstData::Iconst { ty: Type::I32, imm: 0 }, Type::I32), |t| t.equal);
        let then_dest = f.block_call(first, &[]);
        let else_dest = f.block_call(cont, &[empty]);
        finish(f, b, InstData::Brif { cond: len, then_dest, else_dest });
    }

    let [x, y] = [a, rhs].map(|addr| {
        let byte = emit(
            f,
            first,
            InstData::Load {
                ty: Type::I8,
                addr,
                offset: 0,
                flags: MemFlags::default(),
            },
            Type::I8,
        );
        emit(
            f,
            first,
            InstData::Unary {
                op: UnaryOp::Uext,
                ty,
                arg: byte,
            },
            ty,
        )
    });
    let (cond, then_dest) = if let Some(targets) = targets {
        let unequal = f.create_block();
        f.layout.insert(at + usize::from(!nonempty), unequal);
        let less = emit(f, unequal, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
        let [then_dest, else_dest] = targets.map(|edge| {
            let args: smallvec::SmallVec<[Value; 4]> = f.list(edge.args).iter().copied().collect();
            f.block_call(edge.block, &args)
        });
        finish(f, unequal, InstData::Brif { cond: less, then_dest, else_dest });
        let ne = emit(f, first, InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
        (ne, f.block_call(unequal, &[]))
    } else {
        let diff = emit(f, first, InstData::Binary { op: BinaryOp::Isub, args: [x, y] }, ty);
        let dest = if let Some(edge) = branch {
            let args: smallvec::SmallVec<[Value; 4]> = f.list(edge.args).iter()
                .map(|&v| if f.resolve(v) == old { diff } else { v }).collect();
            f.block_call(edge.block, &args)
        } else {
            f.block_call(cont, &[diff])
        };
        (diff, dest)
    };
    let else_dest = f.block_call(fallback, &[]);
    finish(
        f,
        first,
        InstData::Brif {
            cond,
            then_dest,
            else_dest,
        },
    );

    let (tail_block, raw) = if short {
        let (join, raw) = short_compare(f, fallback, call, [a, rhs, len], targets.is_some());
        (join, Some(raw))
    } else {
        (fallback, None)
    };
    let dest_arg = match (tie, raw) {
        (None, Some(raw)) => raw,
        _ => {
            if let Some(t) = tie {
                match raw {
                    Some(raw) => {
                        let InstData::Unary { arg, .. } = f.inst_mut(t.extend) else { unreachable!() };
                        *arg = raw;
                    }
                    None => f.append_inst(tail_block, call),
                }
                f.append_inst(tail_block, t.extend);
            }
            let (slow_inst, slow_result) = make1(f, *f.inst(last), ty);
            f.append_inst(tail_block, slow_inst);
            copy_loc(f, last, slow_inst);
            slow_result
        }
    };
    let dest = f.block_call(cont, &[dest_arg]);
    finish(f, tail_block, InstData::Jump { dest });
    f.replace_uses(old, result);
}

fn copy_loc(f: &mut Function, from: Inst, to: Inst) {
    if let Some(&loc) = f.locs.get(from.index()) && loc != 0 {
        f.locs.resize(f.insts.len(), 0);
        f.locs[to.index()] = loc;
    }
}

/// Longest prefix [`short_compare`] orders without calling `memcmp`.
const SHORT_MAX: i64 = 16;

/// Orders nonempty prefixes up to `SHORT_MAX` that share their first
/// byte. For direct ordering branches one byte is already a tie, and
/// the last halfword covers every byte that can differ at lengths two
/// and three. For prefixes of at least four bytes, read a word
/// at each end, possibly overlapping, and pack two 32-bit words or pick
/// the first differing 64-bit word. Only the resulting pair needs byte
/// swaps. Longer prefixes still call `memcmp`. Returns the block that
/// joins both paths and its parameter, which stands for `memcmp`'s result
/// (only its sign is meaningful).
fn short_compare(f: &mut Function, entry: Block, call: Inst, [a, rhs, len]: [Value; 3], direct: bool) -> (Block, Value) {
    let pty = f.ptr_ty();
    let rty = f.value_type(f.first_result(call));
    let [slow, small, le8, w8, w4, order, join] = [(); 7].map(|_| f.create_block());
    // Tree lookups use all three outcomes at once. A two-way predicate
    // can be duplicated many times by inlining a sort comparator. Keep
    // those sites small and leave sub-word prefixes to the existing call.
    let tiny = direct.then(|| [f.create_block(), f.create_block()]);
    let at = f.layout.iter().position(|&blk| blk == entry).unwrap() + 1;
    let blocks = [small, le8, w8, w4].into_iter().chain(tiny.into_iter().flatten()).chain([order, slow, join]);
    f.layout.splice(at..at, blocks);
    let raw = f.append_block_param(join, rty);
    let iconst = |f: &mut Function, b: Block, imm: i64| emit(f, b, InstData::Iconst { ty: pty, imm }, pty);
    let above = |f: &mut Function, b: Block, imm: i64| {
        let k = iconst(f, b, imm);
        emit(f, b, InstData::Icmp { cc: IntCC::Ugt, args: [len, k] }, Type::I8)
    };
    let branch = |f: &mut Function, b: Block, cond: Value, then: Block, other: Block| {
        let then_dest = f.block_call(then, &[]);
        let else_dest = f.block_call(other, &[]);
        finish(f, b, InstData::Brif { cond, then_dest, else_dest });
    };
    let c = above(f, entry, SHORT_MAX);
    branch(f, entry, c, slow, small);
    let c = above(f, small, 8);
    branch(f, small, c, w8, le8);
    let c = above(f, le8, 3);
    branch(f, le8, c, w4, tiny.map_or(slow, |[le3, _]| le3));
    if let Some([le3, w2]) = tiny {
        let cond = above(f, le3, 1);
        let zero = emit(f, le3, InstData::Iconst { ty: rty, imm: 0 }, rty);
        let then_dest = f.block_call(w2, &[]);
        let else_dest = f.block_call(join, &[zero]);
        finish(f, le3, InstData::Brif { cond, then_dest, else_dest });
    }

    let [x, y] = [(); 2].map(|_| f.append_block_param(order, Type::I64));
    for (b, size) in [(w8, 8u32), (w4, 4)].into_iter().chain(tiny.map(|[_, w2]| (w2, 2))) {
        let ty = Type::int(size * 8).unwrap();
        let k = iconst(f, b, size as i64);
        let off = emit(f, b, InstData::Binary { op: BinaryOp::Isub, args: [len, k] }, pty);
        let word = |f: &mut Function, base: Value, at_end: bool| {
            let addr = if at_end { emit(f, b, InstData::Binary { op: BinaryOp::Iadd, args: [base, off] }, pty) } else { base };
            emit(f, b, InstData::Load { ty, addr, offset: 0, flags: MemFlags::default() }, ty)
        };
        if ty == Type::I16 {
            let tail = [a, rhs].map(|base| {
                let arg = word(f, base, true);
                emit(f, b, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64)
            });
            let dest = f.block_call(order, &tail);
            finish(f, b, InstData::Jump { dest });
            continue;
        }
        let [x0, y0, x1, y1] = [(a, false), (rhs, false), (a, true), (rhs, true)].map(|(base, end)| word(f, base, end));
        let words = [[x0, x1], [y0, y1]];
        let [xs, ys] = if ty == Type::I64 {
            // Equality does not depend on byte order.
            let ne = emit(f, b, InstData::Icmp { cc: IntCC::Ne, args: [x0, y0] }, Type::I8);
            words.map(|args| emit(f, b, InstData::Select { cond: ne, args }, ty))
        } else {
            // The first word takes priority after the swap. Overlap is
            // harmless: duplicated bytes can only repeat an earlier tie.
            let shift = iconst(f, b, 32);
            words.map(|pair| {
                let [lo, hi] = pair.map(|arg| emit(f, b, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64));
                let hi = emit(f, b, InstData::Binary { op: BinaryOp::Ishl, args: [hi, shift] }, Type::I64);
                emit(f, b, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, Type::I64)
            })
        };
        let dest = f.block_call(order, &[xs, ys]);
        finish(f, b, InstData::Jump { dest });
    }
    let [x, y] = [x, y].map(|arg| emit(f, order, InstData::Unary { op: UnaryOp::Bswap, ty: Type::I64, arg }, Type::I64));
    let gt = emit(f, order, InstData::Icmp { cc: IntCC::Ugt, args: [x, y] }, Type::I8);
    let lt = emit(f, order, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
    let [gt, lt] = [gt, lt].map(|arg| emit(f, order, InstData::Unary { op: UnaryOp::Uext, ty: rty, arg }, rty));
    let sign = emit(f, order, InstData::Binary { op: BinaryOp::Isub, args: [gt, lt] }, rty);
    let dest = f.block_call(join, &[sign]);
    finish(f, order, InstData::Jump { dest });

    let (slow_call, slow_raw) = make1(f, *f.inst(call), rty);
    f.append_inst(slow, slow_call);
    copy_loc(f, call, slow_call);
    let dest = f.block_call(join, &[slow_raw]);
    finish(f, slow, InstData::Jump { dest });
    (join, raw)
}
