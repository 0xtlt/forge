//! An ordered pair of unsigned integers can be compared as one integer.
//! The first field belongs in the high half, so on little-endian targets
//! rotate the two halves after loading. Require readable bytes on entry
//! since the source only reads the second field on ties.

use crate::util::{make_const, make1, remove_unreachable_blocks};
use forge_ir::*;

struct Fields {
    ty: Type,
    loads: [Inst; 2],
    bases: [Value; 2],
    cmp: Inst,
    cc: IntCC,
    term: Inst,
}

/// Match the entire block. In particular there can be no call, fence,
/// store, or intervening change of lifetime between the two field reads.
fn fields(f: &Function, b: Block, offset: i32) -> Option<Fields> {
    let &[x, y, cmp, term] = f.block_insts(b) else {
        return None;
    };
    let InstData::Icmp { cc, args } = *f.inst(cmp) else {
        return None;
    };
    let loads = [f.value_inst(args[0])?, f.value_inst(args[1])?];
    if loads != [x, y] && loads != [y, x] {
        return None;
    }
    let read = |i| match *f.inst(i) {
        InstData::Load {
            ty,
            flags,
            addr,
            offset: off,
        } if off == offset && flags.0 & !MemFlags::ALIGNED.0 == 0 => Some((ty, addr)),
        _ => None,
    };
    let (ty, a) = read(loads[0])?;
    let (other, b) = read(loads[1])?;
    (ty == other && matches!(ty, Type::I8 | Type::I16 | Type::I32)).then_some(Fields {
        ty,
        loads,
        bases: [a, b],
        cmp,
        cc,
        term,
    })
}

fn branch(f: &Function, term: Inst, cmp: Inst) -> Option<(Block, Block)> {
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(term)
    else {
        return None;
    };
    (cond == f.first_result(cmp) && then_dest.args.is_empty() && else_dest.args.is_empty())
        .then_some((then_dest.block, else_dest.block))
}

fn returns(f: &Function, term: Inst, cmp: Inst) -> bool {
    matches!(*f.inst(term), InstData::Return {args} if f.list(args)==[f.first_result(cmp)])
}

fn plan(f: &Function, entry: Block) -> Option<(Fields, IntCC)> {
    let first = fields(f, entry, 0)?;
    if !matches!(first.cc, IntCC::Ult | IntCC::Ugt) {
        return None;
    }
    for addr in first.bases {
        let ValueDef::Param(block, n) = f.value_def(addr) else {
            return None;
        };
        if block != entry
            || !f
                .entry_read_args
                .iter()
                .chain(&f.entry_deref_args)
                .any(|&(p, bytes)| p == u32::from(n) && bytes >= 2 * first.ty.bytes())
        {
            return None;
        }
    }
    let (done, tie) = branch(f, first.term, first.cmp)?;
    let &[ret] = f.block_insts(done) else {
        return None;
    };
    if !returns(f, ret, first.cmp) {
        return None;
    }
    let &[eq, br] = f.block_insts(tie) else {
        return None;
    };
    let InstData::Icmp { cc, args } = *f.inst(eq) else {
        return None;
    };
    let [a, b] = first.loads.map(|i| f.first_result(i));
    if args != [a, b] && args != [b, a] {
        return None;
    }
    let (yes, no) = branch(f, br, eq)?;
    let tail = match cc {
        IntCC::Eq if no == done => yes,
        IntCC::Ne if yes == done => no,
        _ => return None,
    };
    let second = fields(f, tail, first.ty.bytes() as i32)?;
    if second.ty != first.ty || !returns(f, second.term, second.cmp) {
        return None;
    }
    let [p, q] = first.bases;
    let order = if second.bases == [p, q] {
        second.cc
    } else if second.bases == [q, p] {
        second.cc.swap()
    } else {
        return None;
    };
    matches!(
        (first.cc, order),
        (IntCC::Ult, IntCC::Ult | IntCC::Ule) | (IntCC::Ugt, IntCC::Ugt | IntCC::Uge)
    )
    .then_some((first, order))
}

pub(super) fn fold(f: &mut Function) -> bool {
    if f.layout.len() != 4
        || (f.entry_deref_args.is_empty() && f.entry_read_args.is_empty())
        || !f.emit_order.is_empty()
    {
        return false;
    }
    let entry = f.layout[0];
    let Some((first, cc)) = plan(f, entry) else {
        return false;
    };
    let ty = Type::int(2 * first.ty.bits()).unwrap();
    let (shift, half) = make_const(f, ty, first.ty.bits().into()).unwrap();
    f.blocks[entry.index()].insts.clear();
    f.append_inst(entry, shift);
    let args = [0, 1].map(|idx| {
        let (load, x) = make1(
            f,
            InstData::Load {
                ty,
                flags: MemFlags(0),
                addr: first.bases[idx],
                offset: 0,
            },
            ty,
        );
        f.copy_loc(first.loads[idx], load);
        f.append_inst(entry, load);
        let (rotate, v) = make1(
            f,
            InstData::Binary {
                op: BinaryOp::Rotl,
                args: [x, half],
            },
            ty,
        );
        f.append_inst(entry, rotate);
        v
    });
    *f.inst_mut(first.cmp) = InstData::Icmp { cc, args };
    f.append_inst(entry, first.cmp);
    let args = f.make_list(&[f.first_result(first.cmp)]);
    *f.inst_mut(first.term) = InstData::Return { args };
    f.append_inst(entry, first.term);
    remove_unreachable_blocks(f);
    true
}
