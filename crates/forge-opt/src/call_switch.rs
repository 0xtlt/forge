//! Select the target of an invariant tree of switches once per loop.
//!
//! Every leaf must call a local function with the same ABI and operands,
//! then pass its result to the same join. Only comparisons, selects and
//! local addresses may execute on an additional (even zero-trip) path.
//! The call itself stays at the original point in the loop.

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;

use crate::util::{analyses_loops, inst_blocks, make_const, make1, remove_unreachable_blocks, use_counts};
use crate::{OptLevel, PassCtx};

const MAX_BLOCKS: usize = 24;
const MAX_CASES: usize = 4;
const MAX_DEPTH: usize = 4;

enum Step {
    Address(FuncId),
    Select { arg: Value, key: u64, yes: usize, no: usize },
}

struct Leaf {
    block: Block,
    callee: FuncId,
    args: ValueList,
    join: Block,
}

#[derive(Default)]
struct Plan {
    blocks: Vec<Block>,
    first: Option<Leaf>,
    steps: Vec<Step>,
    leaves: usize,
}

struct Search<'a> {
    f: &'a Function,
    decls: &'a ModuleDecls,
    cfg: &'a Cfg,
    dt: &'a DomTree,
    placed: &'a [Block],
    uses: &'a [u32],
    pre: Block,
}

impl Search<'_> {
    fn available(&self, v: Value) -> bool {
        let b = match self.f.value_def(self.f.resolve(v)) {
            ValueDef::Result(i, _) => self.placed[i.index()],
            ValueDef::Param(b, _) => b,
            ValueDef::Alias(_) => return false,
        };
        b.is_valid() && self.dt.dominates(b, self.pre)
    }

    fn child(&self, plan: &mut Plan, parent: Block, dest: BlockCall, depth: usize) -> Option<usize> {
        let b = dest.block;
        let f = self.f;
        if plan.blocks.len() >= MAX_BLOCKS
            || plan.blocks.contains(&b)
            || self.cfg.preds(b) != [parent]
            || !f.block_params(b).is_empty()
            || !f.list(dest.args).is_empty()
            || f.blocks[b.index()].cold
        {
            return None;
        }
        plan.blocks.push(b);
        let &[call, jump] = f.block_insts(b) else {
            return self.switch(plan, b, depth);
        };
        let InstData::Call { callee, args } = *f.inst(call) else { return None };
        let InstData::Jump { dest } = *f.inst(jump) else { return None };
        let decl = &self.decls.funcs[callee.index()];
        let sig = &decl.sig;
        if decl.linkage != Linkage::Local
            || decl.cold
            || decl.noreturn
            || !matches!(sig.call_conv, CallConv::Default | CallConv::SysV64)
            || sig.variadic_from.is_some()
            || sig.params.len() > 8
            || sig.returns.len() != 1
            || sig
                .params
                .iter()
                .chain(&sig.returns)
                .any(|p| p.purpose != ArgPurpose::Normal || !p.ty.is_int() || p.ty.bits() > 64)
            || f.list(args).len() != sig.params.len()
            || f.num_results(call) != 1
            || f.list(dest.args) != [f.first_result(call)]
            || self.uses[f.first_result(call).index()] != 1
        {
            return None;
        }
        if let Some(first) = &plan.first {
            if first.join != dest.block
                || f.list(first.args) != f.list(args)
                || self.decls.funcs[first.callee.index()].sig != *sig
            {
                return None;
            }
        } else {
            plan.first = Some(Leaf { block: b, callee, args, join: dest.block });
        }
        plan.leaves += 1;
        plan.steps.push(Step::Address(callee));
        Some(plan.steps.len() - 1)
    }

    fn switch(&self, plan: &mut Plan, b: Block, depth: usize) -> Option<usize> {
        let f = self.f;
        if depth >= MAX_DEPTH || (depth != 0 && f.block_insts(b).len() != 1) {
            return None;
        }
        let InstData::Switch { arg, table } = *f.inst(f.terminator(b)?) else { return None };
        let data = &f.switches[table.index()];
        let ty = f.value_type(arg);
        if !(1..=MAX_CASES).contains(&data.cases.len()) || !ty.is_int() || ty.bits() > 64 || !self.available(arg) {
            return None;
        }
        let mut no = self.child(plan, b, data.default, depth + 1)?;
        // A switch compares zero-extended bits. Never truncate a case key.
        // Reverse construction gives the first duplicate priority.
        for &(key, dest) in data.cases.iter().rev() {
            if key > ty.mask() {
                return None;
            }
            let yes = self.child(plan, b, dest, depth + 1)?;
            plan.steps.push(Step::Select { arg, key, yes, no });
            no = plan.steps.len() - 1;
        }
        Some(no)
    }
}

fn apply(f: &mut Function, root: Block, pre: Block, plan: Plan, sig: Signature) {
    let ptr = f.ptr_ty();
    let mut new = Vec::new();
    let mut values = Vec::new();
    for step in plan.steps {
        let (i, v) = match step {
            Step::Address(id) => make1(f, InstData::SymbolAddr { sym: Symbol::Func(id), offset: 0 }, ptr),
            Step::Select { arg, key, yes, no } => {
                let (k, constant) = make_const(f, f.value_type(arg), u128::from(key)).unwrap();
                let (cmp, cond) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [arg, constant] }, Type::I8);
                new.extend([k, cmp]);
                make1(f, InstData::Select { cond, args: [values[yes], values[no]] }, ptr)
            }
        };
        new.push(i);
        values.push(v);
    }
    let at = f.block_insts(pre).len() - 1;
    f.blocks[pre.index()].insts.splice(at..at, new);

    // All arguments dominate the dispatch since they are used verbatim in
    // disjoint leaves with no intervening definitions or block parameters.
    let first = plan.first.unwrap();
    let tail = std::mem::take(&mut f.blocks[first.block.index()].insts);
    let sig = f.import_signature(sig);
    *f.inst_mut(tail[0]) = InstData::CallIndirect { sig, callee: *values.last().unwrap(), args: first.args };
    f.blocks[root.index()].insts.pop();
    f.blocks[root.index()].insts.extend(tail);
    remove_unreachable_blocks(f);
    f.emit_order.clear();
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.x86_64
        || cx.level < OptLevel::O2
        || f.opt_size.level() != 0
        || f.switches.len() < 2
        || f.pgo_entry_count.is_some()
        || !f.pgo_block_counts.is_empty()
    {
        return false;
    }
    // A single comparison or jump table is cheaper to keep in the loop.
    let roots = f.layout.iter().copied().filter(|&b| {
        let Some(t) = f.terminator(b) else { return false };
        let InstData::Switch { table, .. } = *f.inst(t) else { return false };
        let data = &f.switches[table.index()];
        !f.blocks[b.index()].cold
            && (1..=MAX_CASES).contains(&data.cases.len())
            && std::iter::once(data.default)
                .chain(data.cases.iter().map(|&(_, d)| d))
                .any(|d| matches!(f.block_insts(d.block), &[i] if matches!(f.inst(i), InstData::Switch { .. })))
    });
    let mut info = None;
    for root in roots {
        let (a, placed, uses) = info.get_or_insert_with(|| (analyses_loops(f), inst_blocks(f), use_counts(f)));
        let Some(id) = a.li().block_loop[root.index()] else { continue };
        let header = a.li().loops[id as usize].header;
        let Some(pre) = a.dt().idom(header) else { continue };
        // Keep the address materialization next to loop entry. The guard
        // may also have an edge that skips the loop altogether.
        if pre == header
            || !a.dt().is_reachable(root)
            || !a.dt().dominates(pre, root)
            || !f.terminator(pre).is_some_and(|i| match *f.inst(i) {
                InstData::Jump { dest } => dest.block == header,
                InstData::Brif { then_dest, else_dest, .. } => then_dest.block == header || else_dest.block == header,
                _ => false,
            })
        {
            continue;
        }
        let search = Search { f, decls: cx.decls, cfg: &a.cfg, dt: a.dt(), placed, uses, pre };
        let mut plan = Plan { blocks: vec![root], ..Plan::default() };
        if search.switch(&mut plan, root, 0).is_some()
            && plan.leaves >= 4
            && let Some(first) = &plan.first
            && !plan.blocks.contains(&first.join)
        {
            let sig = cx.decls.funcs[first.callee.index()].sig.clone();
            apply(f, root, pre, plan, sig);
            // Bound code growth and never reuse loop data after removing edges.
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    fn program() -> String {
        let mut src = String::new();
        for i in 1..=4 {
            src += &format!(
                r#"
func @step{i}(i64, i32) -> i32 local noinline {{
block0(p: i64, v: i32):
  k = iconst.i32 {i}
  old = load.i32 p
  val = iadd old, k
  store val, p
  ret = bxor v, k
  return ret
}}"#
            );
        }
        src += r#"
func @run(i8, i8, i32, i32) -> i32 export {
  ss0 = slot 4 align 4
block0(x: i8, y: i8, n: i32, seed: i32):
  p = stack_addr ss0
  store seed, p
  one = iconst.i32 1
  brif n, block1(n), block9
block1(i: i32):
  switch x, block2 [255: block3]
block2:
  switch y, block4 [0: block5]
block3:
  switch y, block6 [128: block7]
block4:
  a = call @step1(p, i)
  jump block8(a)
block5:
  b = call @step2(p, i)
  jump block8(b)
block6:
  c = call @step3(p, i)
  jump block8(c)
block7:
  d = call @step4(p, i)
  jump block8(d)
block8(delta: i32):
  value = load.i32 p
  sum = iadd value, delta
  store sum, p
  next = isub i, one
  brif next, block1(next), block9
block9:
  result = load.i32 p
  return result
}"#;
        src
    }

    fn transform(src: &str, change: bool) -> (Module, Module, FuncId) {
        let mut orig = parse_module(src).unwrap();
        orig.decls.x86_64 = true;
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("run").unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &orig.decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert_eq!(crate::run_pass("call_switch", f, &cx), change, "{src}");
        verify_module(&m).unwrap();
        (orig, m, id)
    }

    #[test]
    fn invariant_calls_select_by_unsigned_bits_and_keep_loop_effects() {
        let (orig, m, id) = transform(&program(), true);
        let f = m.body(id).unwrap();
        let mut calls = 0;
        for (block, i) in f.layout_insts() {
            match f.inst(i) {
                InstData::CallIndirect { .. } => {
                    calls += 1;
                    assert_ne!(Some(block), f.entry_block());
                }
                InstData::Select { .. } | InstData::SymbolAddr { .. } => assert_eq!(Some(block), f.entry_block()),
                InstData::Call { .. } | InstData::Switch { .. } => panic!("{f}"),
                _ => {}
            }
        }
        assert_eq!(calls, 1);
        for x in [-1, 0, 1, 127] {
            for y in [0, -128, -1, 127] {
                for n in [0, 1, 5] {
                    for seed in [-1, i32::MAX, i32::MIN] {
                        let args = [Val::i8(x), Val::i8(y), Val::i32(n), Val::i32(seed)];
                        let before = run_outcome(&orig, id, &args, 10_000);
                        let after = run_outcome(&m, id, &args, 10_000);
                        check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                    }
                }
            }
        }
    }

    #[test]
    fn invariant_calls_require_private_equivalent_paths_and_available_selectors() {
        let src = program();
        for (from, to) in [
            ("switch x,", "switch i,"),
            ("255: block3", "256: block3"),
            ("@step4(p, i)", "@step4(p, seed)"),
            ("d = call", "store one, p\n  d = call"),
            ("jump block8(d)", "jump block9"),
            ("0: block5", "0: block6"),
            ("local noinline", "export noinline"),
        ] {
            transform(&src.replace(from, to), false);
        }
    }
}
