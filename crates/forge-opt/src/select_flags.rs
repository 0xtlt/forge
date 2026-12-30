//! A comparison feeding two conditional moves in different blocks
//! often becomes SETcc, a live byte register and another TEST. Repeating
//! a cheap compare lets both moves read the condition codes directly.

use crate::util::{analyses, make1, use_counts};
use crate::{OptLevel, PassCtx};
use forge_ir::analysis::Cfg;
use forge_ir::*;

// Require the earlier select in the defining block. Follow only short,
// single-entry paths and never extend a live range across a call.
fn nearby(f: &Function, cfg: &Cfg, mut b: Block, mut pos: usize, cond: Value, def: Inst) -> bool {
    let mut budget = 48;
    for distance in 0..=4 {
        let mut selected = false;
        for &i in f.block_insts(b)[..pos].iter().rev() {
            if i == def {
                return distance > 0 && selected;
            }
            if budget == 0 || f.inst(i).is_call() {
                return false;
            }
            budget -= 1;
            if let InstData::Select { cond: other, .. } = *f.inst(i)
                && f.resolve(other) == cond
            {
                selected = true
            }
        }
        let &[pred] = cfg.preds(b) else { return false };
        b = pred;
        pos = f.block_insts(b).len();
    }
    false
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != OptLevel::O3 || !cx.decls.x86_64 || f.opt_size != OptSize::None || f.pgo_entry_count.is_some() {
        return false;
    }
    let mut info = None;
    let mut edits = Vec::new();
    for &b in &f.layout {
        if f.blocks[b.index()].cold {
            continue;
        }
        for (pos, &i) in f.block_insts(b).iter().enumerate().rev() {
            let InstData::Select { cond, .. } = *f.inst(i) else { continue };
            let c = f.resolve(cond);
            let Some(def) = f.value_inst(c) else { continue };
            let data @ InstData::Icmp { args: [x, y], .. } = *f.inst(def) else { continue };
            if !matches!(f.value_type(x), Type::I8 | Type::I16 | Type::I32 | Type::I64)
                || f.value_type(c) != Type::I8
                || (f.iconst_value(x).is_none() && f.iconst_value(y).is_none())
            {
                continue;
            }
            let (ana, uses) = info.get_or_insert_with(|| (analyses(f), use_counts(f)));
            if uses[c.index()] == 2 && nearby(f, &ana.cfg, b, pos, c, def) {
                edits.push((b, pos, i, data));
            }
        }
    }
    // Positions within each block are already in reverse order.
    for &(b, pos, i, data) in &edits {
        let (cmp, value) = make1(f, data, Type::I8);
        f.copy_loc(i, cmp);
        f.blocks[b.index()].insts.insert(pos, cmp);
        let InstData::Select { cond, .. } = f.inst_mut(i) else { unreachable!() };
        *cond = value;
    }
    !edits.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const SOURCE: &str = r#"
func @pick(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  limit = iconst.i64 -99
  is_small = icmp slt a, limit
  first = select is_small, a, b
  brif first, block1, block2
block1:
  second = select is_small, b, a
  total = iadd first, second
  return total
block2:
  return first
}
"#;
    fn optimize(m: &mut Module, level: OptLevel) -> bool {
        verify_module(m).unwrap();
        let cx = PassCtx { decls: &m.decls, level, attrs: None };
        let changed = run(m.bodies[0].as_mut().unwrap(), &cx);
        verify_module(m).unwrap();
        changed
    }

    #[test]
    fn use_local_flags_for_two_selects() {
        let mut m = parse_module(SOURCE).unwrap();
        assert!(!optimize(&mut m, OptLevel::O3));
        m.decls.x86_64 = true;
        assert!(!optimize(&mut m, OptLevel::O2));
        let id = m.decls.func_by_name("pick").unwrap();
        let before = m.clone();
        assert!(optimize(&mut m, OptLevel::O3));
        assert!(!optimize(&mut m, OptLevel::O3));
        let f = m.bodies[0].as_ref().unwrap();
        let uses = use_counts(f);
        for (b, i) in f.layout_insts() {
            if let InstData::Select { cond, .. } = *f.inst(i) {
                assert!(f.block_insts(b).contains(&f.value_inst(cond).unwrap()));
                assert_eq!(uses[cond.index()], 1);
            }
        }
        for a in [i64::MIN, -100, -99, 17, i64::MAX] {
            for b in [0, 42] {
                let args = [Val::i64(a), Val::i64(b)];
                let orig = run_outcome(&before, id, &args, 50);
                assert!(orig.result.is_ok());
                assert_eq!(orig, run_outcome(&m, id, &args, 50));
            }
        }
    }

    #[test]
    fn skip_joins_extra_users_and_calls() {
        for src in [
            SOURCE.replace("slt a, limit", "slt a, b"),
            SOURCE.replace("brif first", "brif is_small"),
            SOURCE.replace("block2:\n  return first", "block2:\n  jump block1"),
            SOURCE.replace("second =", "call @work()\n  second =") + "\nfunc @work() local {\nblock0:\n  return\n}\n",
        ] {
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            assert!(!optimize(&mut m, OptLevel::O3));
        }
    }
}
