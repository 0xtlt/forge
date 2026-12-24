//! Path splitting on constant merge-block parameters (enum tags and fresh allocations).
//!
//! When a merge block's parameter is constant on some incoming edges and the
//! dominated region tests that parameter at least twice — or constant edges carry
//! a fresh `__rust_alloc` into a region that calls `__rust_dealloc` — the region
//! is cloned per constant. Constant folding then drops dead variant paths, and
//! values from different variants stop merging in phis (enabling passes like
//! `heap2stack`).

use forge_ir::analysis::DomTree;
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::unroll::remap_inst;
use crate::util::*;

const MAX_REGION: usize = 400;
/// Tighter cap when the region has no `__rust_dealloc` to unlock `heap2stack`.
const MAX_PLAIN_REGION: usize = 160;
const MAX_PLAIN_CALL_REGION: usize = 100;
const MAX_COPIES: usize = 2;

/// The edge passes a `__rust_alloc` result, possibly wrapped in `nonnull`.
fn edge_carries_alloc(f: &Function, decls: &ModuleDecls, args: ValueList) -> bool {
    f.list(args).iter().any(|&a| {
        let mut a = f.resolve(a);
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(a) {
            a = f.resolve(arg);
        }
        matches!(f.value_inst_data(a), Some(&InstData::Call { callee, .. }) if crate::heapfwd::callee_is(decls, callee, "__rust_alloc"))
    })
}

fn frees(f: &Function, decls: &ModuleDecls, blocks: &[Block]) -> bool {
    blocks.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc")))
    })
}

/// Non-cold blocks in `hot` inside a loop dominated by `root`, returned only
/// when some loop dominated by `root` contains a call.
fn calling_loop_blocks(f: &Function, root: Block, hot: &[Block]) -> Option<Vec<Block>> {
    let mut calls = hot.iter().copied().filter(|&b| f.block_insts(b).iter().any(|&i| f.inst(i).is_call()));
    let first = calls.next()?;
    let ana = analyses_loops(f);
    let (dt, li) = (ana.dt(), ana.li());
    let in_subloop = |b: Block| {
        li.block_loop[b.index()].is_some_and(|i| dt.dominates(root, li.loops[i as usize].header))
    };
    if !std::iter::once(first).chain(calls).any(in_subloop) {
        return None;
    }
    Some(hot.iter().copied().filter(|&b| !f.blocks[b.index()].cold && in_subloop(b)).collect())
}

fn tested_in_loops(f: &Function, loop_blocks: &[Block], views: &[Value]) -> bool {
    let mut local = rustc_hash::FxHashSet::default();
    for &b in loop_blocks {
        local.extend(f.block_params(b).iter().copied());
        for &i in f.block_insts(b) {
            local.extend(f.inst_results(i));
        }
    }
    let pays = |o: Value| f.iconst_value(o).is_some() || local.contains(&f.resolve(o));
    loop_blocks.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| match *f.inst(i) {
            InstData::Icmp { args: [x, y], .. } => {
                (views.contains(&f.resolve(x)) && pays(y))
                    || (views.contains(&f.resolve(y)) && pays(x))
            }
            InstData::Switch { arg, .. } | InstData::Brif { cond: arg, .. } => {
                views.contains(&f.resolve(arg))
            }
            _ => false,
        })
    })
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !f.layout.iter().skip(1).any(|&b| !f.block_params(b).is_empty()) {
        return false;
    }
    let limit = f.num_live_insts() * 3 / 2 + 200;
    let mut changed = false;
    for _ in 0..4 {
        if (changed && f.num_live_insts() > limit) || !split_one(f, cx.decls) {
            break;
        }
        changed = true;
        crate::run_passes(&["cfg_simplify", "instcombine", "dce", "cfg_simplify"], f, cx);
    }
    changed
}

/// Collect the subtree in clone order and its non-panic blocks in the same
/// order. Only non-panic instructions other than invoke count toward the limit.
fn collect_region(f: &Function, dt: &DomTree, root: Block, cleanup: &[bool], blocks: &mut Vec<Block>, hot: &mut Vec<Block>) -> Option<usize> {
    blocks.clear();
    hot.clear();
    blocks.push(root);
    let mut size = 0;
    let mut k = 0;
    while k < blocks.len() {
        let b = blocks[k];
        if cleanup.is_empty() || !cleanup[b.index()] {
            size += f.block_insts(b).len() - usize::from(matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Invoke { .. })));
            if size > MAX_REGION {
                return None;
            }
            hot.push(b);
        }
        blocks.extend_from_slice(&dt.children[b.index()]);
        k += 1;
    }
    Some(size)
}

/// Shares cold terminal exits across copies when their only region inputs arrive
/// as block args (in dom-tree order, any other copied input precedes the exit).
fn share_cold_exits(f: &Function, region: &mut Vec<Block>, cleanup: &[bool]) {
    let cold_exit = |b: Block| match f.terminator(b).map(|t| f.inst(t)) {
        Some(InstData::Trap { .. }) => true,
        Some(InstData::Return { .. }) => f.blocks[b.index()].cold || cleanup.get(b.index()) == Some(&true),
        _ => false,
    };
    if !region[1..].iter().copied().any(cold_exit) {
        return;
    }
    let root = region[0];
    let mut copied = BitSet::new(f.values.len());
    region.retain(|&b| {
        if b != root && cold_exit(b) {
            let needs_copy = f.block_insts(b).iter().any(|&i| {
                let mut uses_copy = false;
                f.for_each_arg(i, |v| uses_copy |= copied.contains(f.resolve(v).index()));
                uses_copy
            });
            if !needs_copy {
                return false;
            }
        }
        for &v in f.block_params(b) {
            copied.insert(v.index());
        }
        for &i in f.block_insts(b) {
            for v in f.inst_results(i) {
                copied.insert(v.index());
            }
        }
        true
    });
}

/// Test operands and cast edges, in the same block/instruction order as the
/// hot region. Reuse them when several parameters have constant inputs.
#[derive(Default)]
struct TagUses {
    casts: Vec<(Value, Value)>,
    tests: Vec<Value>,
}

impl TagUses {
    fn collect(&mut self, f: &Function, hot: &[Block]) {
        self.casts.clear();
        self.tests.clear();
        for &b in hot {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::Trunc | UnaryOp::Uext | UnaryOp::Sext, arg, .. } => {
                        self.casts.push((f.resolve(arg), f.first_result(i)));
                    }
                    InstData::Icmp { args: [x, y], .. } => {
                        // A tag parameter or the result of a cast is never an iconst.
                        if f.iconst_value(y).is_some() {
                            self.tests.push(f.resolve(x));
                        } else if f.iconst_value(x).is_some() {
                            self.tests.push(f.resolve(y));
                        }
                    }
                    InstData::Switch { arg, .. } | InstData::Brif { cond: arg, .. } => self.tests.push(f.resolve(arg)),
                    _ => {}
                }
            }
        }
    }

    fn views(&self, tag: Value) -> SmallVec<[Value; 4]> {
        let mut views = SmallVec::<[Value; 4]>::from_slice(&[tag]);
        for _ in 0..2 {
            let before = views.len();
            for &(arg, result) in &self.casts {
                if views.contains(&arg) && !views.contains(&result) {
                    views.push(result);
                }
            }
            if views.len() == before {
                break;
            }
        }
        views
    }

    fn tested_twice(&self, tag: Value) -> bool {
        if self.tests.len() < 2 {
            return false;
        }
        let views = self.views(tag);
        self.tests.iter().filter(|v| views.contains(v)).nth(1).is_some()
    }
}

fn split_one(f: &mut Function, decls: &ModuleDecls) -> bool {
    let entry = match f.entry_block() {
        Some(e) => e,
        None => return false,
    };
    // Fast pre-check: some non-entry edge must pass a constant argument to a
    // block parameter before computing CFG + DomTree.
    let mut any_const_arg = false;
    'pre: for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest(t, |bc| {
            if !any_const_arg && bc.block != entry && !bc.args.is_empty() && f.list(bc.args).iter().any(|&a| iconst_of(f, a).is_some()) {
                any_const_arg = true;
            }
        });
        if any_const_arg {
            break 'pre;
        }
    }
    if !any_const_arg {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut cleanup = None;
    let mut region = Vec::new();
    let mut hot = Vec::new();
    let mut uses = TagUses::default();
    let mut incoming = SmallVec::<[_; 4]>::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if b == entry || !dt.is_reachable(b) || cfg.preds(b).len() < 2 || f.block_params(b).is_empty() {
            continue;
        }
        // Not a loop header.
        if cfg.preds(b).iter().any(|&p| dt.dominates(b, p)) {
            continue;
        }
        // Keep predecessor and edge order: the last all-constant group stays
        // in the original region. Parallel edges can pass different arguments.
        incoming.clear();
        for &p in cfg.preds(b) {
            let Some(term) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, term) {
                let bc = edge(f, term, e);
                if bc.block == b {
                    incoming.push((term, e, bc.args));
                }
            }
        }
        let mut region_size = None;
        let mut has_free = None;
        let mut has_hot_call = None;
        let mut calling_loop = None;
        'param: for (ti, &t) in f.block_params(b).iter().enumerate() {
            let mut groups = SmallVec::<[u128; MAX_COPIES + 1]>::new();
            let mut nonconst = false;
            for &(_, _, args) in &incoming {
                if let Some((_, c)) = iconst_of(f, f.list(args)[ti]) {
                    if !groups.contains(&c) {
                        groups.push(c);
                    }
                } else {
                    nonconst = true;
                }
                if groups.len() > MAX_COPIES + usize::from(!nonconst) {
                    continue 'param;
                }
            }
            // Without non-constant edges, the original keeps the last group.
            if !nonconst {
                groups.pop();
            }
            if groups.is_empty() {
                continue;
            }
            let hot_size = match region_size {
                Some(sz) => sz,
                None => {
                    let pads = cleanup.get_or_insert_with(|| if decls.unwind { forge_ir::unwind::cleanup_blocks(f) } else { Vec::new() });
                    let Some(sz) = collect_region(f, dt, b, pads, &mut region, &mut hot) else {
                        break;
                    };
                    uses.collect(f, &hot);
                    region_size = Some(sz);
                    sz
                }
            };
            // Split when tested twice, or when constant edges carry a fresh
            // allocation into a region that frees (letting `heap2stack` isolate
            // its allocation/deallocation pair from unknown pointers).
            let tested2 = uses.tested_twice(t);
            let is_fresh = if nonconst {
                *has_free.get_or_insert_with(|| frees(f, decls, &hot))
                    && incoming.iter().all(|&(_, _, args)| iconst_of(f, f.list(args)[ti]).is_none() || edge_carries_alloc(f, decls, args))
            } else {
                false
            };
            if !tested2 && !is_fresh {
                continue;
            }
            // Without `__rust_dealloc`, cap region size tightly (stricter with hot calls).
            if hot_size > MAX_PLAIN_CALL_REGION && !*has_free.get_or_insert_with(|| frees(f, decls, &hot)) {
                let calls = *has_hot_call.get_or_insert_with(|| {
                    hot.iter().any(|&hb| {
                        !f.blocks[hb.index()].cold
                            && f.block_insts(hb).iter().any(|&i| match *f.inst(i) {
                                InstData::Call { callee, .. } => {
                                    let d = decls.func(callee);
                                    !d.cold && !d.noreturn
                                }
                                InstData::CallIndirect { .. } | InstData::Invoke { .. } => true,
                                _ => false,
                            })
                    })
                });
                let cap = if calls { MAX_PLAIN_CALL_REGION } else { MAX_PLAIN_REGION };
                if hot_size > cap {
                    continue;
                }
            }
            // On x86-64, avoid copying a calling loop just to fold tag tests
            // around it. A separate allocation lifetime or a test of the tag
            // inside a loop (such as a loop bound or branch) can still pay for a copy.
            if decls.x86_64
                && let Some(loop_blocks) = calling_loop.get_or_insert_with(|| calling_loop_blocks(f, b, &hot)).as_deref()
                && !tested_in_loops(f, loop_blocks, &uses.views(t))
                && !is_fresh
            {
                continue;
            }

            share_cold_exits(f, &mut region, cleanup.as_deref().unwrap_or_default());
            for c in groups {
                let nb = clone_region(f, &region);
                for &(term, e, args) in &incoming {
                    if iconst_of(f, f.list(args)[ti]).is_some_and(|(_, v)| v == c) {
                        edge_mut(f, term, e).block = nb;
                    }
                }
            }
            return true;
        }
    }
    false
}

/// Clones the selected region and returns the copy of its root. Edges
/// leaving the region (including those to shared exits) keep their targets.
fn clone_region(f: &mut Function, r: &[Block]) -> Block {
    clone_blocks(f, r)[&r[0]]
}

/// Clones `r` (edges between its blocks go to the copies, other edges keep
/// their targets); returns the block map.
pub(crate) fn clone_blocks(f: &mut Function, r: &[Block]) -> FxHashMap<Block, Block> {
    clone_blocks_mapped(f, r).0
}

/// Like [`clone_blocks`], also returning the original-to-copy value map.
pub(crate) fn clone_blocks_mapped(
    f: &mut Function,
    r: &[Block],
) -> (FxHashMap<Block, Block>, FxHashMap<Value, Value>) {
    let mut bmap: FxHashMap<Block, Block> = FxHashMap::default();
    let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
    bmap.reserve(r.len());
    vmap.reserve(r.iter().map(|&b| f.block_params(b).len() + f.block_insts(b).len()).sum());
    for &b in r {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
        for j in 0..f.block_params(b).len() {
            let p = f.block_params(b)[j];
            let np = f.append_block_param(nb, f.value_type(p));
            vmap.insert(p, np);
        }
        bmap.insert(b, nb);
    }
    let first_copy = f.insts.len();
    for &b in r {
        let nb = bmap[&b];
        let len = f.block_insts(b).len();
        f.blocks[nb.index()].insts.reserve(len);
        for k in 0..len {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            let ni = match f.num_results(i) {
                0 => f.make_inst(d, &[]),
                1 => {
                    let old = f.first_result(i);
                    let ni = f.make_inst(d, &[f.value_type(old)]);
                    vmap.insert(old, f.first_result(ni));
                    ni
                }
                _ => {
                    let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
                    let ni = f.make_inst(d, &tys);
                    vmap.extend(f.inst_results(i).zip(f.inst_results(ni)));
                    ni
                }
            };
            f.copy_loc(i, ni);
            f.append_inst(nb, ni);
        }
    }
    for ni in (first_copy..f.insts.len()).map(Inst::new) {
        remap_inst(f, ni, &vmap);
        if f.inst(ni).is_terminator() {
            f.for_each_dest_mut(ni, |bc| {
                if let Some(&dest) = bmap.get(&bc.block) {
                    bc.block = dest;
                }
            });
        }
    }
    f.layout.extend(r.iter().map(|b| bmap[b]));
    (bmap, vmap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{interp_check, parse};
    use forge_interp::Val;

    fn split_fn(src: &str, name: &str, x86: bool) -> (Module, bool) {
        let mut m = parse(src);
        m.decls.x86_64 = x86;
        let id = m.decls.func_by_name(name).unwrap();
        let changed = split_one(m.bodies[id.index()].as_mut().unwrap(), &m.decls);
        forge_ir::verify::verify_module(&m).unwrap();
        (m, changed)
    }

    const AFTER_SWITCH: &str = "  switch tag, block6 [0: block7]\nblock6:\n  return tag\nblock7:\n  r = uext.i64 is_zero\n  return r";

    fn calling_loop_dispatch(const_tag: i64, setup: &str, b4_attr: &str, b4_body: &str, after_loop: &str) -> String {
        format!(
            r#"
func @keep(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = iadd x, y
  return r
}}
func @dispatch(i8, i64, i64) -> i64 export {{
block0(which: i8, dynamic: i64, end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  ctag = iconst.i64 {const_tag}
  brif which, block1, block2(ctag)
block1:
  jump block2(dynamic)
block2(tag: i64):
{setup}  jump block3(zero)
block3(i: i64):
  more = icmp ult i, end
  brif more, block4, block5
block4: {b4_attr}
  {b4_body}
block5:
{after_loop}
}}
"#
        )
    }

    #[test]
    fn x86_calling_loop_gating() {
        let eq0 = "  is_zero = icmp eq tag, zero\n";
        let eq0_cast = "  tag32 = trunc.i32 tag\n  is_zero = icmp eq tag, zero\n";
        let plain = calling_loop_dispatch(0, eq0, "", "cur = call @keep(i, zero)\n  next = iadd cur, one\n  jump block3(next)", AFTER_SWITCH);
        let call_arg = calling_loop_dispatch(0, eq0, "", "cur = call @keep(i, tag)\n  next = iadd cur, one\n  jump block3(next)", AFTER_SWITCH);
        let inv_cmp = calling_loop_dispatch(0, eq0, "", "eq_end = icmp eq end, tag\n  cur = call @keep(i, zero)\n  next = iadd cur, one\n  brif eq_end, block3(next), block3(cur)", AFTER_SWITCH);
        let cast_body = "z32 = iconst.i32 0\n  t = icmp eq tag32, z32\n  cur = call @keep(i, zero)\n  next = iadd cur, one\n  brif t, block3(next), block3(cur)";
        let cold_cast = calling_loop_dispatch(0, eq0_cast, "cold", cast_body, AFTER_SWITCH);
        let hot_cast = calling_loop_dispatch(0, eq0_cast, "", cast_body, AFTER_SWITCH);
        // Enclosing outer loop whose header is not dominated by the merge block.
        let outer_loop = r#"
func @keep(i64) -> i64 local {
block0(x: i64):
  return x
}
func @dispatch(i8, i64, i64) -> i64 export {
block0(which: i8, dynamic: i64, end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero)
block1(outer: i64):
  brif which, block2, block3(zero)
block2:
  jump block3(dynamic)
block3(tag: i64):
  is_zero = icmp eq tag, zero
  jump block4(zero)
block4(i: i64):
  more = icmp ult i, end
  brif more, block5, block6
block5:
  cur = call @keep(i)
  next = iadd cur, one
  jump block4(next)
block6:
  nouter = iadd outer, one
  again = icmp ult nouter, tag
  brif again, block1(nouter), block7
block7:
  switch tag, block8 [0: block9]
block8:
  return tag
block9:
  r = uext.i64 is_zero
  return r
}
"#;
        for (label, src, expect_x86) in [
            ("plain calling loop", plain.as_str(), false),
            ("tag passed as call arg", call_arg.as_str(), false),
            ("loop-invariant compare", inv_cmp.as_str(), false),
            ("cold block cast test", cold_cast.as_str(), false),
            ("hot block cast test", hot_cast.as_str(), true),
            ("outer non-dominated loop", outer_loop, false),
        ] {
            assert_eq!(split_fn(src, "dispatch", true).1, expect_x86, "x86: {label}");
            if !expect_x86 {
                assert!(split_fn(src, "dispatch", false).1, "non-x86: {label}");
            }
        }
    }

    #[test]
    fn x86_splits_when_tag_is_tested_in_a_dominated_loop() {
        let src = calling_loop_dispatch(
            10,
            "",
            "",
            "cur = call @keep(i, zero)\n  next = iadd cur, one\n  jump block3(next)",
            "  brif tag, block6, block9\nblock6:\n  brif tag, block7(zero, zero), block9\n\
             block7(j: i64, acc: i64):\n  cont = icmp ult j, tag\n  brif cont, block8, block10(acc)\n\
             block8:\n  nj = iadd j, one\n  nacc = iadd acc, nj\n  jump block7(nj, nacc)\n\
             block9:\n  return zero\nblock10(res: i64):\n  return res",
        );
        let orig = parse(&src);
        let (m, changed) = split_fn(&src, "dispatch", true);
        assert!(changed);
        let cases: Vec<Vec<Val>> = [0i8, 1]
            .into_iter()
            .flat_map(|w| [0i64, 1, 5].into_iter().flat_map(move |d| [0i64, 2].into_iter().map(move |e| vec![Val::i8(w), Val::i64(d), Val::i64(e)])))
            .collect();
        interp_check(&orig, &m, "dispatch", &cases);
    }

    #[test]
    fn split_shares_traps_and_only_cleanup_with_available_operands() {
        let src = r#"
unwind
decl @__forge_test_throw(i64) import
func @dispatch(i8, i64, i64) -> i64 export {
block0(which: i8, dynamic: i64, payload: i64):
  zero = iconst.i64 0
  brif which, block1, block2(zero)
block1:
  jump block2(dynamic)
block2(tag: i64):
  first = icmp eq tag, zero
  brif first, block3, block4
block3:
  jump block5
block4:
  jump block5
block5:
  switch tag, block6 [7: block7, 8: block8]
block6:
  call @__forge_test_throw(payload)
  invoke block7, unwind block9(tag)
block7:
  trap 41
block8:
  return tag
block9(passed: i64): cold
  exc = landingpad
  observed = iadd exc, passed
  result = iadd observed, dynamic
  return result
}"#;
        let cases: Vec<Vec<Val>> = [0i8, 1]
            .into_iter()
            .flat_map(|w| [0, 1, 7, 8, i64::MIN, -1].into_iter().map(move |t| vec![Val::i8(w), Val::i64(t), Val::i64(19)]))
            .collect();
        for captured in [false, true] {
            let source = if captured { src.replace("iadd exc, passed", "iadd exc, tag") } else { src.to_owned() };
            let orig = parse(&source);
            let (mut m, changed) = split_fn(&source, "dispatch", true);
            assert!(changed);
            let id = m.decls.func_by_name("dispatch").unwrap();
            let f = m.bodies[id.index()].as_ref().unwrap();
            let count = |p: fn(&InstData) -> bool| f.layout_insts().filter(|&(_, i)| p(f.inst(i))).count();
            assert_eq!(count(|d| matches!(d, InstData::Trap { .. })), 1);
            assert_eq!(count(|d| matches!(d, InstData::LandingPad)), if captured { 2 } else { 1 });
            assert_eq!(count(|d| matches!(d, InstData::Switch { .. })), 2);
            forge_ir::unwind::split_unwind_edges(m.bodies[id.index()].as_mut().unwrap());
            forge_ir::verify::verify_module(&m).unwrap();
            interp_check(&orig, &m, "dispatch", &cases);
        }
    }

    #[test]
    fn switch_edges_keep_their_arguments_and_constant_group_order() {
        let mut m = parse(
            "func @parallel(i64, i64) -> i64 export {\n\
             block0(v0: i64, v1: i64):\n  v2 = iconst.i64 2\n  v3 = iconst.i64 3\n  v4 = iconst.i64 4\n\
               switch v0, block1 [0: block2(v1, v2), 1: block2(v0, v3), 2: block2(v0, v2)]\n\
             block1:\n  jump block2(v1, v4)\nblock2(v5: i64, v6: i64):\n  v7 = trunc.i32 v6\n  v8 = uext.i64 v7\n  v9 = icmp eq v2, v8\n  switch v8, block3 [0: block4]\n\
             block3:\n  return v5\nblock4:\n  return v6\n}\n",
        );
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let (term, last) = (f.terminator(f.layout[0]).unwrap(), f.terminator(f.layout[1]).unwrap());
        let root = edge(f, last, 0).block;
        let old_args: Vec<_> = (0..3).map(|e| edge(f, term, e).args).collect();
        let n = f.blocks.len();
        assert!(split_one(f, &m.decls));
        let (first, second) = (edge(f, term, 0).block, edge(f, term, 1).block);
        assert_eq!(first, Block::new(n));
        assert!(second != root && second.index() > first.index());
        assert_eq!(edge(f, term, 2).block, first);
        assert_eq!(edge(f, last, 0).block, root);
        for (e, args) in old_args.into_iter().enumerate() {
            assert_eq!(edge(f, term, e).args, args);
        }
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn large_calling_region_without_dealloc_is_not_duplicated() {
        let build = |with_dealloc: bool| {
            let mut src = String::from(
                "decl @helper(i64) -> i64 import\ndecl @__rust_dealloc(ptr, i64, i64) import\nfunc @f(i8, ptr, i64) -> i64 export {\n\
                 block0(c: i8, p: ptr, x: i64):\n  t0 = iconst.i8 0\n  t1 = iconst.i8 1\n  brif c, block1, block2\n\
                 block1:\n  jump block3(x, t0)\nblock2:\n  jump block3(x, t1)\nblock3(v0: i64, tag: i8):\n  z = iconst.i8 0\n  eq1 = icmp eq tag, z\n  brif eq1, block5, block4\nblock4:\n  return v0\nblock5:\n",
            );
            for k in 1..=105 {
                src += &format!("  v{k} = iadd v{}, v0\n", k - 1);
            }
            src += "  r = call @helper(v105)\n";
            if with_dealloc {
                src += "  sz = iconst.i64 16\n  al = iconst.i64 8\n  call @__rust_dealloc(p, sz, al)\n";
            }
            src += "  eq2 = icmp eq tag, z\n  brif eq2, block6, block7\nblock6:\n  return r\nblock7:\n  return v105\n}\n";
            src
        };
        assert!(!split_fn(&build(false), "f", false).1, "large calling region without __rust_dealloc should not split");
        assert!(split_fn(&build(true), "f", false).1, "region with __rust_dealloc keeps full MAX_REGION cap");
    }
}
