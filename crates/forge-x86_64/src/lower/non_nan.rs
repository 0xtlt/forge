//! Floats that a dominating branch found not to be NaN.
//!
//! ```text
//!   c = fcmp ne x, x
//!   brif c, block1, block2
//! block2:                      x is not a NaN here,
//!   m = fmin x, y              so this is one `minss y, x`
//! ```
//! `minss a, b` gives `b` when either operand is a NaN. It is `fmin` as soon
//! as `b` is known to be a number, whatever `a` is.
//!
//! A fact holds in the blocks dominated by the edge that shows it. A value
//! computed there is only read there, so its own properties need no block.

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

/// Conditions read for one branch: a chain of `band`s and `bor`s can be long.
const MAX_CONDS: usize = 16;

/// Bound the work per lookup even for long chains or cyclic definitions.
const MAX_UNARY_DEPTH: usize = 16;

#[derive(Default)]
pub(super) struct NonNan {
    /// A value and a block it is a number in, by value and then in preorder
    /// of the dominator tree. No block of a value dominates another one.
    facts: Vec<(Value, Block)>,
    dom: DomTree,
}

/// Each step preserves NaN status, so stopping early only misses facts.
fn root(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    for _ in 0..MAX_UNARY_DEPTH {
        let Some(&InstData::Unary { op: UnaryOp::Fneg | UnaryOp::Fabs | UnaryOp::FPromote | UnaryOp::FDemote, arg, .. }) =
            f.value_inst_data(v)
        else {
            break;
        };
        v = f.resolve(arg);
    }
    v
}

fn is_zero(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(f.resolve(v)), Some(InstData::Iconst { imm: 0, .. }))
}

/// Calls `number` with each float that is not a NaN if `cond` is not zero
/// (`holds`), or if it is zero.
fn numbers_if(f: &Function, cond: Value, holds: bool, mut number: impl FnMut(Value)) {
    let mut work: SmallVec<[(Value, bool); 8]> = smallvec::smallvec![(cond, holds)];
    let mut n = 0;
    while let Some((c, holds)) = work.pop() {
        n += 1;
        if n > MAX_CONDS {
            return;
        }
        match f.value_inst_data(f.resolve(c)) {
            // `ne` and `uno` hold for a NaN, the others do not.
            Some(&InstData::Fcmp { cc, args: [a, b], .. }) if matches!(cc, FloatCC::Ne | FloatCC::Uno) != holds => {
                number(root(f, a));
                number(root(f, b));
            }
            // A bit in both is a bit in each, and no bit in either is none
            // in each.
            Some(&InstData::Binary { op, args: [a, b] }) if op == if holds { BinaryOp::Band } else { BinaryOp::Bor } => {
                work.extend([(a, holds), (b, holds)]);
            }
            Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b], .. }) if is_zero(f, b) => {
                work.push((a, holds == (cc == IntCC::Ne)));
            }
            _ => {}
        }
    }
}

impl NonNan {
    pub(super) fn clear(&mut self) {
        self.facts.clear();
    }

    /// Only inspect reachable branches. Definitions in dead blocks can be cyclic.
    pub(super) fn compute(&mut self, f: &Function, reachable: &[Block]) {
        self.clear();
        // Only the edge out of `from` may lead to `to` from outside.
        let mut edges: Vec<(Block, Block)> = Vec::new();
        for &from in reachable {
            let Some(t) = f.terminator(from) else { continue };
            let InstData::Brif { cond, then_dest, else_dest } = f.inst(t) else { continue };
            if then_dest.block == else_dest.block {
                continue;
            }
            for (to, holds) in [(then_dest.block, true), (else_dest.block, false)] {
                numbers_if(f, *cond, holds, |v| {
                    self.facts.push((v, to));
                    edges.push((from, to));
                });
            }
        }
        if self.facts.is_empty() {
            return;
        }
        let cfg = Cfg::compute(f);
        self.dom = DomTree::compute(f, &cfg);
        let dom = &self.dom;
        let mut edge = edges.iter();
        self.facts.retain(|_| {
            let &(from, to) = edge.next().unwrap();
            // The branch is the only way in, except back from blocks that
            // `to` dominates.
            dom.is_reachable(from)
                && dom.idom(to) == Some(from)
                && cfg.preds(to).iter().all(|&p| p == from || dom.dominates(to, p))
        });
        self.facts.sort_unstable_by_key(|&(v, b)| (v, dom.preorder(b)));
        self.facts.dedup_by(|next, kept| next.0 == kept.0 && dom.dominates(kept.1, next.1));
    }

    /// `v` is not a NaN in `b`.
    pub(super) fn holds(&self, f: &Function, v: Value, b: Block) -> bool {
        if self.facts.is_empty() || !self.dom.is_reachable(b) {
            return false;
        }
        let v = root(f, v);
        // The subtrees of a value's blocks are apart, so only the last one
        // that starts at or before `b` can hold it.
        let at = self.dom.preorder(b);
        let n = self.facts.partition_point(|&(w, c)| (w, self.dom.preorder(c)) <= (v, at));
        n.checked_sub(1).is_some_and(|k| {
            let (w, c) = self.facts[k];
            w == v && self.dom.dominates(c, b)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the operand of each `fneg` is a number where it is negated.
    fn numbers(ir: &str) -> Vec<bool> {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut facts = NonNan::default();
        facts.compute(f, &forge_ir::analysis::reverse_postorder(f, &Cfg::compute(f)));
        let negs = f.layout_insts().filter_map(|(b, i)| match *f.inst(i) {
            InstData::Unary { op: UnaryOp::Fneg, arg, .. } => Some((b, arg)),
            _ => None,
        });
        negs.map(|(b, v)| facts.holds(f, v, b)).collect()
    }

    /// `x` and `y` in the block where `cond` holds, then where it does not.
    fn branch(cond: &str) -> Vec<bool> {
        numbers(&format!(
            "func @f(f32, f32, f32) -> f32 export {{
block0(x: f32, y: f32, z: f32):
  zero = iconst.i8 0
{cond}
  brif c, block1, block2
block1:
  a1 = fneg.f32 x
  b1 = fneg.f32 y
  return a1
block2:
  a2 = fneg.f32 x
  b2 = fneg.f32 y
  return a2
}}"
        ))
    }

    #[test]
    fn each_comparison_rules_out_a_nan_on_one_side() {
        for cc in FloatCC::ALL {
            let if_true = !matches!(cc, FloatCC::Ne | FloatCC::Uno);
            let want = [if_true, if_true, !if_true, !if_true];
            assert_eq!(branch(&format!("  c = fcmp {} x, y", cc.name())), want, "{}", cc.name());
        }
        assert_eq!(branch("  c = fcmp ne x, x"), [false, false, true, false]);
        assert_eq!(branch("  c = fcmp lt x, z"), [true, false, false, false]);
    }

    #[test]
    fn conditions_are_read_through_bit_operations() {
        let two = "  p = fcmp lt x, z\n  q = fcmp lt y, z\n";
        assert_eq!(branch(&format!("{two}  c = band p, q")), [true, true, false, false]);
        assert_eq!(branch(&format!("{two}  c = bor p, q")), [false; 4]);
        let two = "  p = fcmp uno x, z\n  q = fcmp ne y, y\n";
        assert_eq!(branch(&format!("{two}  c = bor p, q")), [false, false, true, true]);
        assert_eq!(branch(&format!("{two}  c = band p, q")), [false; 4]);
        assert_eq!(branch(&format!("{two}  c = bxor p, q")), [false; 4]);
        assert_eq!(branch("  p = fcmp lt x, y\n  c = icmp eq p, zero"), [false, false, true, true]);
        assert_eq!(branch("  p = fcmp lt x, y\n  c = icmp ne p, zero"), [true, true, false, false]);
    }

    #[test]
    fn signs_and_widths_do_not_matter() {
        assert_eq!(branch("  a = fabs.f32 x\n  n = fneg.f32 y\n  c = fcmp lt a, n"), [false, true, true, false, false]);
        assert_eq!(branch("  a = fpromote.f64 x\n  b = fpromote.f64 y\n  c = fcmp lt a, b"), [true, true, false, false]);
        // The square root of a number can be a NaN, and a sum of two.
        assert_eq!(branch("  a = sqrt.f32 x\n  c = fcmp lt z, z"), [false; 4]);
        assert_eq!(branch("  a = fadd x, y\n  c = fcmp lt a, a"), [false; 4]);
    }

    #[test]
    fn unary_lookups_stop_at_the_depth_limit() {
        let mut chain = String::from("  v1 = fabs.f32 x\n");
        for i in 1..=MAX_UNARY_DEPTH {
            chain.push_str(&format!("  v{} = fabs.f32 v{i}\n", i + 1));
        }
        let check = |i| branch(&format!("{chain}  c = fcmp eq v{i}, v{i}"));
        assert_eq!(check(MAX_UNARY_DEPTH), [true, false, false, false]);
        assert_eq!(check(MAX_UNARY_DEPTH + 1), [false; 4]);
    }

    /// A block with a second way in knows nothing, one with a back edge
    /// does, and so does the code after the loop.
    #[test]
    fn a_fact_needs_every_way_in() {
        let ir = |join: &str| {
            format!(
                "func @f(f32, i32) -> f32 export {{
block0(x: f32, n: i32):
  one = iconst.i32 1
  brif n, block1, {join}
block1:
  c = fcmp eq x, x
  brif c, block2(n), block4
block2(i: i32):
  a = fneg.f32 x
  j = isub i, one
  brif j, block2(j), block3
block3:
  b = fneg.f32 x
  return b
block4:
  d = fneg.f32 x
  return d
}}"
            )
        };
        assert_eq!(numbers(&ir("block4")), [true, true, false]);
        assert_eq!(numbers(&ir("block3")), [true, false, false]);
        assert_eq!(numbers(&ir("block2(n)")), [false, false, false]);
    }

    #[test]
    fn a_loop_carried_value_can_become_nan() {
        let ir = "func @f(f32) -> f32 export {
block0(x: f32):
  nan = fconst.f32 0x7fc00000
  c = fcmp eq x, x
  brif c, block1(x), block2
block1(v: f32):
  a = fneg.f32 x
  b = fneg.f32 v
  again = fcmp eq v, v
  brif again, block1(nan), block2
block2:
  return x
}";
        assert_eq!(numbers(ir), [true, false]);
    }

    /// Facts on one value in several subtrees, and one inside another.
    #[test]
    fn finds_the_block_among_many() {
        let ir = "func @f(f32, i32) -> f32 export {
block0(x: f32, n: i32):
  k = fconst.f32 0x3f800000
  brif n, block1, block4
block1:
  c = fcmp lt x, k
  brif c, block2, block3
block2:
  a = fneg.f32 x
  c2 = fcmp gt x, k
  brif c2, block7, block8
block3:
  b = fneg.f32 x
  return b
block4:
  d = fcmp ne x, x
  brif d, block5, block6
block5:
  e = fneg.f32 x
  return e
block6:
  g = fneg.f32 x
  return g
block7:
  h = fneg.f32 x
  return h
block8:
  i = fneg.f32 x
  return i
}";
        assert_eq!(numbers(ir), [true, false, false, true, true, true]);
    }
}
