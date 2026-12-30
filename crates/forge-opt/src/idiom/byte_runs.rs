//! Accelerate the start of a bounded scan for equal adjacent bytes.
//!
//! The scalar loop starts with k = 1 and compares a[i] with a[i+k] while
//! both i+k < length and k < cap. A bound alone is insufficient to make a
//! speculative load safe. Require a local array large enough for that bound,
//! then keep the scalar loop for the tail of the array or the run.

use crate::PassCtx;
use crate::util::append_edge_args;
use forge_ir::analysis::Cfg;
use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::*;

struct Scan {
    entry: Block,
    blocks: [Block; 4],
    exit: Block,
    first: Value,
    address: Value,
    count: Value,
    end: Value,
    length: i64,
    cap: i64,
    one: Value,
    live: Vec<Inst>,
}

fn branch(f: &Function, inst: Inst, cmp: Value) -> Option<(Block, Block)> {
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(inst)
    else {
        return None;
    };
    (cond == cmp && f.list(then_dest.args).is_empty() && f.list(else_dest.args).is_empty())
        .then_some((then_dest.block, else_dest.block))
}

fn plus(f: &Function, inst: Inst, v: Value) -> Option<Value> {
    let InstData::Binary {
        op: BinaryOp::Iadd,
        args: [a, b],
    } = *f.inst(inst)
    else {
        return None;
    };
    if a == v {
        Some(b)
    } else {
        (b == v).then_some(a)
    }
}

fn widen(f: &Function, inst: Inst) -> Option<Value> {
    match *f.inst(inst) {
        InstData::Unary {
            op: UnaryOp::Uext,
            ty: Type::I64,
            arg,
        } => Some(arg),
        _ => None,
    }
}

fn read(f: &Function, inst: Inst) -> Option<Value> {
    match *f.inst(inst) {
        InstData::Load {
            ty: Type::I8,
            addr,
            offset: 0,
            flags,
        } if !flags.contains(MemFlags::VOLATILE) => Some(addr),
        _ => None,
    }
}

fn bound(f: &Function, cmp: Inst, tested: Value) -> Option<i64> {
    match *f.inst(cmp) {
        InstData::Icmp {
            cc: IntCC::Ult,
            args: [x, limit],
        }
        | InstData::Icmp {
            cc: IntCC::Ugt,
            args: [limit, x],
        } if x == tested => f.iconst_value(limit),
        _ => None,
    }
}

fn plan(f: &Function, cx: &PassCtx, cfg: &Cfg, h: Block) -> Option<Scan> {
    let &[count] = f.block_params(h) else {
        return None;
    };
    let &[sum, ext, cmp, term] = f.block_insts(h) else {
        return None;
    };
    let first = plus(f, sum, count)?;
    let end = f.first_result(sum);
    if widen(f, ext)? != end || f.value_type(count) != Type::I32 {
        return None;
    }
    let wide = f.first_result(ext);
    let length = bound(f, cmp, wide)?;
    if !(8..=i64::from(u32::MAX)).contains(&length) {
        return None;
    }
    let (cap, exit) = branch(f, term, f.first_result(cmp))?;
    let (cmp, term) = match *f.block_insts(cap) {
        [cmp, term] => (cmp, term),
        [imm, cmp, term] if matches!(f.inst(imm), InstData::Iconst { .. }) => (cmp, term),
        _ => return None,
    };
    let maximum = bound(f, cmp, count)?;
    let (body, stop) = branch(f, term, f.first_result(cmp))?;
    if maximum < 8 || stop != exit {
        return None;
    }
    let &[load, add, other, eq, term] = f.block_insts(body) else {
        return None;
    };
    let address = read(f, load)?;
    let base = plus(f, add, wide)?;
    if read(f, other)? != f.first_result(add) {
        return None;
    }
    let InstData::Icmp {
        cc: IntCC::Eq,
        args,
    } = *f.inst(eq)
    else {
        return None;
    };
    let (a, b) = (f.first_result(load), f.first_result(other));
    if args != [a, b] && args != [b, a] {
        return None;
    }
    let (latch, stop) = branch(f, term, f.first_result(eq))?;
    let &[step, jump] = f.block_insts(latch) else {
        return None;
    };
    let InstData::Jump { dest } = *f.inst(jump) else {
        return None;
    };
    if stop != exit
        || f.iconst_value(plus(f, step, count)?)? != 1
        || dest.block != h
        || f.list(dest.args) != [f.first_result(step)]
    {
        return None;
    }
    let [a, b] = *cfg.preds(h) else { return None };
    let entry = if a == latch {
        b
    } else if b == latch {
        a
    } else {
        return None;
    };
    let InstData::Jump { dest } = *f.inst(f.terminator(entry)?) else {
        return None;
    };
    let &[one] = f.list(dest.args) else {
        return None;
    };
    if entry == exit
        || [h, cap, body, latch, exit].contains(&f.entry_block()?)
        || dest.block != h
        || f.iconst_value(one)? != 1
        || cfg.preds(cap) != [h]
        || cfg.preds(body) != [cap]
        || cfg.preds(latch) != [body]
        || cfg.preds(exit).len() != 3
        || !f.block_params(exit).is_empty()
    {
        return None;
    }

    let index = plus(f, f.value_inst(address)?, base)?;
    if widen(f, f.value_inst(index)?)? != first {
        return None;
    }
    let InstData::SymbolAddr {
        sym: Symbol::Data(id),
        offset: 0,
    } = *f.value_inst_data(base)?
    else {
        return None;
    };
    let data = cx.decls.data(id);
    if data.linkage != Linkage::Local
        || !matches!(
            data.kind,
            DataKind::Writable | DataKind::ReadOnly | DataKind::Zeroed
        )
        || data.section.is_some()
        || !data.relocs.is_empty()
        || data.bytes.len() < length as usize
    {
        return None;
    }

    // A fast exit bypasses every definition in these blocks. Only the two
    // values reconstructed below may escape, and every exit goes through
    // the same join, which dominates their uses in the rest of the CFG.
    let blocks = [h, cap, body, latch];
    let mut live = Vec::new();
    for (block, inst) in f.layout_insts() {
        if blocks.contains(&block) {
            continue;
        }
        let mut used = false;
        let mut reject = false;
        f.for_each_arg(inst, |v| {
            let value = f.resolve(v);
            if value == count || value == end {
                used = true;
                reject |= value != v;
            } else if let Some(def) = f.value_inst(value) {
                reject |= blocks.iter().any(|&b| f.block_insts(b).contains(&def));
            }
        });
        if reject {
            return None;
        }
        if used {
            live.push(inst);
        }
    }
    Some(Scan {
        entry,
        blocks,
        exit,
        first,
        address,
        count,
        end,
        length,
        cap: maximum,
        one,
        live,
    })
}

fn emit(f: &mut Function, p: Scan) {
    let [header, cap, body, _] = p.blocks;
    let k = f.append_block_param(p.exit, Type::I32);
    let end = f.append_block_param(p.exit, Type::I32);
    for inst in p.live {
        f.map_args(inst, |v| {
            if v == p.count {
                k
            } else if v == p.end {
                end
            } else {
                v
            }
        });
    }
    for block in [header, cap, body] {
        append_edge_args(f, f.terminator(block).unwrap(), 1, &[p.count, p.end]);
    }
    f.blocks[p.entry.index()].insts.pop();
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(f, &mut ssa);
    let wide = b.create_block();
    b.switch_to_block(p.entry);
    let safe = b.icmp_imm(IntCC::Ule, p.first, p.length - 8);
    b.brif(safe, wide, &[], header, &[p.one]);
    b.switch_to_block(wide);
    let bytes = b.load(Type::I64, MemFlags(0), p.address, 0);
    // Compare each byte with its predecessor. Keep the early exits of short
    // runs, so that the next iteration can start at a predicted offset.
    let shift = b.iconst(Type::I64, 8);
    let previous = b.ishl(bytes, shift);
    let changes = b.bxor(bytes, previous);
    for i in 1..8 {
        let mask = b.band_imm(changes, 0xff_i64 << (i * 8));
        let different = b.icmp_imm(IntCC::Ne, mask, 0);
        let len = b.iconst(Type::I32, i);
        let end = b.iadd(p.first, len);
        let more = b.create_block();
        b.brif(different, p.exit, &[len, end], more, &[]);
        b.switch_to_block(more);
    }
    let eight = b.iconst(Type::I32, 8);
    if p.cap < 16 || p.length < 16 {
        b.jump(header, &[eight]);
        return;
    }
    // The entire first word is now a splat of a[i]. Probe further words
    // while all eight bytes fit under both bounds. The entry guard proves
    // the subtraction is nonnegative. Every increment stays within length.
    let last = b.iconst(Type::I32, p.length - 8);
    let room = b.isub(last, p.first);
    let max = b.iconst(Type::I32, p.cap - 8);
    let shorter = b.icmp(IntCC::Ult, room, max);
    let stop = b.select(shorter, room, max);
    let check = b.create_block();
    let probe = b.create_block();
    let found = b.create_block();
    b.jump(check, &[eight]);
    b.switch_to_block(check);
    let k = b.append_block_param(check, Type::I32);
    let within = b.icmp(IntCC::Ule, k, stop);
    b.brif(within, probe, &[], header, &[k]);
    b.switch_to_block(probe);
    let step = b.int_cast(k, Type::I64, false);
    let addr = b.iadd(p.address, step);
    let chunk = b.load(Type::I64, MemFlags(0), addr, 0);
    let delta = b.bxor(bytes, chunk);
    let next = b.iadd(k, eight);
    let all = b.icmp_imm(IntCC::Eq, delta, 0);
    b.brif(all, check, &[next], found, &[]);
    b.switch_to_block(found);
    // On little endian machines the first differing byte holds the least
    // significant set bit. Its offset is between zero and seven.
    let inside = b.create_block();
    let stop = b.iadd(p.first, k);
    let lo = b.band_imm(delta, 255);
    let boundary = b.icmp_imm(IntCC::Ne, lo, 0);
    b.brif(boundary, p.exit, &[k, stop], inside, &[]);
    b.switch_to_block(inside);
    let bits = b.unary(UnaryOp::Ctz, Type::I64, delta);
    let scale = b.iconst(Type::I64, 3);
    let width = b.ushr(bits, scale);
    let tail = b.int_cast(width, Type::I32, false);
    let len = b.iadd(k, tail);
    let end = b.iadd(p.first, len);
    b.jump(p.exit, &[len, end]);
}

pub(super) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32
        || f.opt_size != OptSize::None
        || cx.level < crate::OptLevel::O2
        || !(cx.decls.aarch64 || cx.decls.x86_64)
        || f.layout.len() < 6
    {
        return false;
    }
    let mut cfg = None;
    for &h in &f.layout {
        let [sum, ext, _, _] = f.block_insts(h) else {
            continue;
        };
        if f.block_params(h).len() != 1
            || !matches!(
                f.inst(*sum),
                InstData::Binary {
                    op: BinaryOp::Iadd,
                    ..
                }
            )
            || widen(f, *ext).is_none()
        {
            continue;
        }
        let ana = cfg.get_or_insert_with(|| crate::util::analyses(f));
        if let Some(p) = plan(f, cx, &ana.cfg, h) {
            emit(f, p);
            crate::util::pipe_fast_mark_cfg_dirty();
            return true;
        }
    }
    false
}
