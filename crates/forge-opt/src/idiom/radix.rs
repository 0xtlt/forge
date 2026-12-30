//! Group two steps of a byte-based radix conversion. The second byte is
//! read only after the first passed its original range check. A failed
//! second test takes the scalar update and exits, preserving the stopping
//! byte and address. The full pair needs just one loop-carried multiply.

use crate::PassCtx;
use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::*;

struct Scan {
    header: Block,
    body: Block,
    exit: Block,
    ptr_first: bool,
    state: [Value; 6],
    next: [Value; 2],
    offset: Value,
    limit: Value,
    factor: i64,
    flags: MemFlags,
    cc: IntCC,
    on_true: bool,
}

fn rhs(f: &Function, v: Value, op: BinaryOp, input: Value) -> Option<Value> {
    let InstData::Binary {
        op: got,
        args: [a, b],
    } = *f.value_inst_data(v)?
    else {
        return None;
    };
    if got != op {
        return None;
    }
    if a == input {
        Some(b)
    } else {
        (b == input).then_some(a)
    }
}

fn extend(f: &Function, v: Value) -> Option<Value> {
    match *f.value_inst_data(v)? {
        InstData::Unary {
            op: UnaryOp::Uext,
            arg,
            ..
        } => Some(arg),
        _ => None,
    }
}

// Every nonconstant instruction before the terminator must be part of the
// recognized computation. No observable effect may disappear on a pair.
fn exact(f: &Function, b: Block, values: &[Value]) -> bool {
    let Some((_, rest)) = f.block_insts(b).split_last() else {
        return false;
    };
    let mut remaining = values.len();
    for &i in rest {
        if matches!(f.inst(i), InstData::Iconst { .. }) {
            continue;
        }
        if f.num_results(i) != 1 || !values.contains(&f.first_result(i)) {
            return false;
        }
        remaining -= 1;
    }
    remaining == 0
}

fn plan(f: &Function, h: Block) -> Option<Scan> {
    let &[a, b] = f.block_params(h) else {
        return None;
    };
    if f.value_type(a) != Type::I64 || f.value_type(b) != Type::I64 || f.block_insts(h).len() > 9 {
        return None;
    }
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(f.terminator(h)?)
    else {
        return None;
    };
    if !f.list(then_dest.args).is_empty() || !f.list(else_dest.args).is_empty() {
        return None;
    }
    let InstData::Icmp {
        cc,
        args: [digit, limit],
    } = *f.value_inst_data(cond)?
    else {
        return None;
    };
    let on_true = match cc {
        IntCC::Ult | IntCC::Ule => true,
        IntCC::Ugt | IntCC::Uge => false,
        _ => return None,
    };
    let (body, exit) = if on_true {
        (then_dest.block, else_dest.block)
    } else {
        (else_dest.block, then_dest.block)
    };
    if h == body
        || exit == body
        || h == exit
        || f.entry_block()
            .is_some_and(|e| [h, body, exit].contains(&e))
        || f.block_insts(body).len() > 9
        || f.value_type(digit) != Type::I32
        || !(1..=255).contains(&f.iconst_value(limit)?)
    {
        return None;
    }
    let InstData::Binary {
        op: BinaryOp::Iadd,
        args: [x, y],
    } = *f.value_inst_data(digit)?
    else {
        return None;
    };
    let (wide, offset) = if f.iconst_value(x).is_some() {
        (y, x)
    } else {
        (x, y)
    };
    f.iconst_value(offset)?;
    let byte = extend(f, wide)?;
    let InstData::Load {
        ty: Type::I8,
        addr: ptr,
        offset: 0,
        flags,
    } = *f.value_inst_data(byte)?
    else {
        return None;
    };
    if flags.contains(MemFlags::VOLATILE) || !exact(f, h, &[byte, wide, digit, cond]) {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(f.terminator(body)?) else {
        return None;
    };
    if dest.block != h {
        return None;
    }
    let &[u, v] = f.list(dest.args) else {
        return None;
    };
    let (acc, next, sum) = if a == ptr {
        (b, u, v)
    } else if b == ptr {
        (a, v, u)
    } else {
        return None;
    };
    if f.iconst_value(rhs(f, next, BinaryOp::Iadd, ptr)?)? != 1 {
        return None;
    }
    let InstData::Binary {
        op: BinaryOp::Iadd,
        args: [x, y],
    } = *f.value_inst_data(sum)?
    else {
        return None;
    };
    let (part, prod) = if extend(f, x) == Some(digit) {
        (x, y)
    } else if extend(f, y) == Some(digit) {
        (y, x)
    } else {
        return None;
    };
    let factor = f.iconst_value(rhs(f, prod, BinaryOp::Imul, acc)?)?;
    if !(2..=256).contains(&factor) || !exact(f, body, &[next, prod, part, sum]) {
        return None;
    }
    Some(Scan {
        header: h,
        body,
        exit,
        ptr_first: a == ptr,
        state: [ptr, acc, byte, wide, digit, cond],
        next: [next, sum],
        offset,
        limit,
        factor,
        flags,
        cc,
        on_true,
    })
}

fn group(f: &mut Function, p: Scan) {
    // All uses outside the loop are dominated by its sole exit. Constants
    // defined in the header still dominate both exits.
    let params = p
        .state
        .map(|v| f.append_block_param(p.exit, f.value_type(v)));
    for bi in 0..f.layout.len() {
        let block = f.layout[bi];
        if block == p.header || block == p.body {
            continue;
        }
        for j in 0..f.block_insts(block).len() {
            let inst = f.block_insts(block)[j];
            f.map_args(inst, |v| {
                p.state
                    .iter()
                    .position(|&old| v == old)
                    .map_or(v, |k| params[k])
            });
        }
    }
    f.blocks[p.header.index()].insts.pop();
    f.blocks[p.body.index()].insts.pop();
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(f, &mut ssa);
    let probe = b.create_block();
    let pair = b.create_block();
    let [ptr, acc, _, _, first, cond] = p.state;
    b.switch_to_block(p.header);
    if p.on_true {
        b.brif(cond, probe, &[], p.exit, &p.state)
    } else {
        b.brif(cond, p.exit, &p.state, probe, &[])
    }
    b.switch_to_block(probe);
    let byte = b.load(Type::I8, p.flags, ptr, 1);
    let wide = b.int_cast(byte, Type::I32, false);
    let second = b.iadd(wide, p.offset);
    let valid = b.icmp(p.cc, second, p.limit);
    if p.on_true {
        b.brif(valid, pair, &[], p.body, &[])
    } else {
        b.brif(valid, p.body, &[], pair, &[])
    }
    b.switch_to_block(p.body);
    b.jump(p.exit, &[p.next[0], p.next[1], byte, wide, second, valid]);
    b.switch_to_block(pair);
    let a = b.imul_imm(acc, p.factor * p.factor);
    let hi = b.int_cast(first, Type::I64, false);
    let lo = b.int_cast(second, Type::I64, false);
    let high = b.imul_imm(hi, p.factor);
    let digits = b.iadd(high, lo);
    let sum = b.iadd(a, digits);
    let next = b.iadd_imm(ptr, 2);
    let args = if p.ptr_first {
        [next, sum]
    } else {
        [sum, next]
    };
    b.jump(p.header, &args);
}

pub(super) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32
        || f.opt_size != OptSize::None
        || cx.level < crate::OptLevel::O2
        || !(cx.decls.aarch64 || cx.decls.x86_64)
    {
        return false;
    }
    let mut changed = 0;
    for i in 0..f.layout.len() {
        let Some(p) = plan(f, f.layout[i]) else {
            continue;
        };
        let ana = crate::util::analyses(f);
        if ana.cfg.preds(p.exit) != [p.header]
            || ana.cfg.preds(p.body) != [p.header]
            || ana.cfg.preds(p.header).len() != 2
        {
            continue;
        }
        drop(ana);
        f.resolve_all_aliases();
        group(f, p);
        crate::util::pipe_fast_mark_cfg_dirty();
        changed += 1;
        if changed == 8 {
            break;
        }
    }
    changed != 0
}
