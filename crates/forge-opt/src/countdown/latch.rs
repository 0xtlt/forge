//! A countdown can compare the current value to its step while already
//! passing the difference to the next iteration. Test the difference itself.
//! In particular, keep the old counter out of the way of an in-place update.
use crate::util::iconst_sext;
use forge_ir::*;

pub(super) fn fold(f: &mut Function, term: Inst, header: Block, uses: &[u32]) -> bool {
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(term)
    else {
        return false;
    };
    let cond = f.resolve(cond);
    let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) else {
        return false;
    };
    let (again, exit) = match cc {
        IntCC::Eq => (else_dest, then_dest),
        IntCC::Ne => (then_dest, else_dest),
        _ => return false,
    };
    if again.block != header || exit.block == header || uses[cond.index()] != 1 {
        return false;
    }
    let (counter, step) = match (iconst_sext(f, a), iconst_sext(f, b)) {
        (None, Some(k)) => (f.resolve(a), k),
        (Some(k), None) => (f.resolve(b), k),
        _ => return false,
    };
    let ValueDef::Param(h, index) = f.value_def(counter) else {
        return false;
    };
    if h != header || step == 0 || !matches!(f.value_type(counter), Type::I32 | Type::I64) {
        return false;
    }
    let next = f.resolve(f.list(again.args)[index as usize]);
    let Some(&InstData::Binary { op, args: [x, y] }) = f.value_inst_data(next) else {
        return false;
    };
    // Modulo the counter width, n == k iff n - k == 0. Compute the
    // negation at that width as well, including the minimum signed step.
    let neg = if f.value_type(counter) == Type::I32 {
        i64::from((step as i32).wrapping_neg())
    } else {
        step.wrapping_neg()
    };
    let matched = match op {
        BinaryOp::Iadd => {
            (f.resolve(x) == counter && iconst_sext(f, y) == Some(neg))
                || (f.resolve(y) == counter && iconst_sext(f, x) == Some(neg))
        }
        BinaryOp::Isub => f.resolve(x) == counter && iconst_sext(f, y) == Some(step),
        _ => false,
    };
    if matched {
        *f.inst_mut(term) = InstData::Brif {
            cond: next,
            then_dest: again,
            else_dest: exit,
        };
        if cc == IntCC::Eq {
            crate::util::pipe_fast_mark_cfg_dirty();
        }
    }
    matched
}
