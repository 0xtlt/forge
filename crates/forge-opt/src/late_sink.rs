//! Late return-constant sinking for x86-64 O3 PGO functions.

use forge_ir::{Block, Function, Inst, InstData, Type};

use crate::PassCtx;

/// Late CFG and bit-test folds can leave a literal defined before a branch
/// whose sole remaining use is a return in another block. On x86 the
/// constant would otherwise occupy a GPR across the branch, or introduce a
/// copy to the ABI return register. Place that exact definition immediately
/// before its return: it is pure, executes at most once per invocation, and
/// is not duplicated or made live along additional paths. Require known PGO
/// counts showing the return runs at most three quarters as often as the
/// definition, so placement does not perturb an always-hot return path.
pub(crate) fn return_constants(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64 || f.opt_size.level() != 0 || f.layout.len() < 2
        || !crate::pgo::has_hot_pgo(f)
    {
        return false;
    }
    let mut candidates = smallvec::SmallVec::<[(Block, Inst, forge_ir::Value); 4]>::new();
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Return { args } = *f.inst(t) else { continue };
        for &v in f.list(args) {
            let v = f.resolve(v);
            let Some(i) = f.value_inst(v) else { continue };
            if matches!(f.inst(i), InstData::Iconst { ty: Type::I8 | Type::I16 | Type::I32 | Type::I64, .. })
                && !f.block_insts(b).contains(&i)
            {
                candidates.push((b, i, v));
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }
    let uses = crate::util::use_counts(f);
    let homes = crate::util::inst_blocks(f);
    let mut changed = false;
    for (b, i, v) in candidates {
        let home = homes[i.index()];
        if uses[v.index()] != 1 || !home.is_valid() || home == b {
            continue;
        }
        let count = |block: Block| f.pgo_block_counts.get(block.index()).copied()
            .filter(|&c| c != crate::pgo::PGO_COUNT_UNKNOWN);
        let (Some(source), Some(target)) = (count(home), count(b)) else { continue };
        if source == 0 || u128::from(target) * 4 > u128::from(source) * 3 {
            continue;
        }
        let insts = &mut f.blocks[home.index()].insts;
        let Some(pos) = insts.iter().position(|&d| d == i) else { continue };
        insts.remove(pos);
        let at = f.end_insert_pos(b);
        f.blocks[b.index()].insts.insert(at, i);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn sole_integer_return_constant_moves_to_its_return_without_cloning() {
        for (ty, literal) in [("i8", "64"), ("i16", "-17"), ("i32", "-7"), ("i64", "-4294967297")] {
            let source = format!(r#"
func @f(i8) -> {ty} export {{
block0(c: i8):
  k = iconst.{ty} {literal}
  brif c, block1, block2
block1:
  return k
block2:
  zero = iconst.{ty} 0
  return zero
}}
"#);
            let orig = parse_module(&source).unwrap();
            let mut m = orig.clone();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            let [entry, hit, _] = f.layout[..] else { unreachable!() };
            f.pgo_entry_count = Some(100);
            f.pgo_block_counts = vec![0; f.blocks.len()];
            f.pgo_block_counts[entry.index()] = 100;
            f.pgo_block_counts[hit.index()] = 50;
            let k = f.block_insts(entry)[0];
            let before = f.num_live_insts();
            assert!(return_constants(f, &cx), "{f}");
            assert!(!f.block_insts(entry).contains(&k));
            assert_eq!(f.block_insts(hit)[0], k);
            assert_eq!(f.num_live_insts(), before);
            assert!(!return_constants(f, &cx));
            verify_module(&m).unwrap();
            for c in [0, 1, -1] {
                let args = [Val::i8(c)];
                assert_eq!(
                    Interpreter::new(&orig).call(id, &args).unwrap(),
                    Interpreter::new(&m).call(id, &args).unwrap()
                );
            }
        }
    }

    #[test]
    fn shared_return_constant_keeps_its_definition() {
        for (body, rest) in [
            ("brif c, block1, block2", "return k"),
            ("brif k, block1, block2", "z = iconst.i8 0\n  return z"),
            ("brif c, block1, block2(k)", "return v"),
        ] {
            let b2 = if rest == "return v" { "block2(v: i8)" } else { "block2" };
            let src = format!(r#"
func @f(i8) -> i8 export {{
block0(c: i8):
  k = iconst.i8 42
  {body}
block1:
  return k
{b2}:
  {rest}
}}
"#);
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(100);
            f.pgo_block_counts = vec![50; f.blocks.len()];
            f.pgo_block_counts[f.layout[0].index()] = 100;
            assert!(!return_constants(f, &cx));
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn return_constant_sinking_requires_profiled_execution_savings() {
        let src = r#"
func @f(i8) -> i32 export {
block0(c: i8):
  k = iconst.i32 -7
  brif c, block1, block2
block1:
  return k
block2:
  zero = iconst.i32 0
  return zero
}
"#;
        use crate::pgo::PGO_COUNT_UNKNOWN;
        for (counts, expected) in [
            (None, false),
            (Some([100, 75, 25]), true),
            (Some([100, 76, 24]), false),
            (Some([100, 100, 0]), false),
            (Some([100, 0, 100]), true),
            (Some([PGO_COUNT_UNKNOWN, 50, 50]), false),
            (Some([100, PGO_COUNT_UNKNOWN, 50]), false),
            (Some([0, 0, 0]), false),
        ] {
            let mut m = parse_module(src).unwrap();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            if let Some(counts) = counts {
                f.pgo_entry_count = Some(100);
                f.pgo_block_counts = vec![0; f.blocks.len()];
                for (&b, c) in f.layout.iter().zip(counts) {
                    f.pgo_block_counts[b.index()] = c;
                }
            }
            assert_eq!(return_constants(f, &cx), expected);
            verify_module(&m).unwrap();
        }
    }
}
