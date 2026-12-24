//! Shares repeated cold-path setup and terminal cold calls across functions.
//!
//! Outlined helpers take addresses for caller-owned slots and forward call
//! results; callers keep the original call instruction and terminator edges.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

#[derive(PartialEq, Eq, Hash)]
struct Key {
    fp16: Option<bool>,
    stack_protector: StackProtector,
    target_features: Option<Box<TargetFeatures>>,
    slots: Vec<StackSlotData>,
    insts: Vec<InstData>,
    values: Vec<ValueData>,
    pool: Vec<Value>,
}

impl Key {
    fn new(f: &Function, target_features: &Option<Box<TargetFeatures>>, ignore_literals: bool) -> Self {
        let insts = if ignore_literals {
            f.insts.iter().map(|&d| match d {
                InstData::Iconst { ty, .. } => InstData::Iconst { ty, imm: 0 },
                InstData::SymbolAddr { .. } => InstData::SymbolAddr { sym: Symbol::Data(DataId::INVALID), offset: 0 },
                _ => d,
            }).collect()
        } else {
            f.insts.clone()
        };
        Self { fp16: f.aarch64_fp16, stack_protector: f.stack_protector, target_features: target_features.clone(), slots: f.slots.clone(), insts, values: f.values.clone(), pool: f.pool.clone() }
    }
}

struct Site {
    func: FuncId,
    block: Block,
    start: usize,
    call: Inst,
    args: SmallVec<[Value; 6]>,
    literals: SmallVec<[Inst; MAX_ARGS]>,
    private_slots: SmallVec<[StackSlot; 2]>,
}

struct Group {
    callee: FuncId,
    target_features: Option<Box<TargetFeatures>>,
    body: Function,
    cost: usize,
    sites: Vec<Site>,
}

const MIN_INSTS: usize = 4;
const MAX_INSTS: usize = 48;
const MAX_POST_CALL_INSTS: usize = 16;
const MAX_ARGS: usize = 6;
const _: () = assert!(MAX_INSTS <= u64::BITS as usize);

fn cold_callee(fid: FuncId, f: &Function, b: Block, decls: &ModuleDecls, error_funcs: &BitSet, cleanup: &mut Option<Vec<bool>>) -> Option<(usize, FuncId)> {
    let insts = f.block_insts(b);
    let is_cold = f.blocks[b.index()].cold
        || decls.func(fid).cold
        || matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Trap { .. }));
    if !is_cold || Some(b) == f.entry_block() || insts.len() < MIN_INSTS {
        return None;
    }
    let body = &insts[..insts.len() - 1];
    let last = body.len() - 1;
    let floor = last.saturating_sub(MAX_POST_CALL_INSTS);
    for pos in (floor..=last).rev() {
        let inst = body[pos];
        match *f.inst(inst) {
            InstData::Call { callee, .. } => {
                let d = decls.func(callee);
                if d.name == "_Unwind_Resume"
                    || d.name.starts_with("__forge_cold_")
                    || d.name.starts_with("forge_cold_return_")
                    || crate::util::is_inline_asm_call(decls, callee)
                {
                    return None;
                }
                let cold = d.cold
                    || d.noreturn
                    || error_funcs.contains(callee.index())
                    || (decls.unwind && d.nounwind
                        && cleanup.get_or_insert_with(|| forge_ir::unwind::cleanup_blocks(f)).get(b.index()) == Some(&true));
                if !cold {
                    return None;
                }
                if pos == last
                    || ((!decls.unwind || d.nounwind)
                        && f.inst_results(inst).next().is_none())
                {
                    return Some((pos, callee));
                }
                return None;
            }
            InstData::CallIndirect { .. }
            | InstData::LandingPad
            | InstData::VariadicStart
            | InstData::Trap { .. } => return None,
            _ => {}
        }
    }
    None
}

fn inst_cost(d: InstData) -> usize {
    match d {
        InstData::Call { .. } => 3,
        InstData::SymbolAddr { .. } | InstData::TlsAddr { .. } => 2,
        _ => 1,
    }
}

fn is_caller_stack_addr(d: &InstData, private_slots: &[StackSlot]) -> bool {
    matches!(d, InstData::StackAddr { slot, .. } if !private_slots.contains(slot))
}

#[allow(clippy::too_many_arguments)]
fn candidate(fid: FuncId, f: &Function, b: Block, call_pos: usize, callee: FuncId, decls: &ModuleDecls, outside: &[bool], slot_uses: &[u32], summaries: &crate::fnattr::Summaries) -> Option<Group> {
    let insts = f.block_insts(b);
    let (_, body) = insts.split_last()?;
    let call = body[call_pos];
    let (prefix, suffix) = body.split_at(call_pos);
    // Lifetime markers stay in the caller's frame among slot accesses, so the
    // outlined region starts after any marker and none may follow the call.
    if suffix[1..].iter().any(|&i| f.inst_results(i).any(|v| outside[v.index()]) || matches!(f.inst(i), InstData::Lifetime { .. })) {
        return None;
    }
    // Earlier unwinding calls keep their unwind behavior and landing pads stay
    // in their original frame. Values needed by a cleanup also stay here.
    let first = insts.len().saturating_sub(MAX_INSTS);
    if first > prefix.len() {
        return None;
    }
    let start = prefix[first..].iter().rposition(|&i| {
        let bad_call = match *f.inst(i) {
            InstData::Call { callee: c, .. } => {
                let d = decls.func(c);
                (decls.unwind && !d.nounwind)
                    || d.sig.variadic_from.is_some()
                    || crate::util::is_inline_asm_call(decls, c)
            }
            InstData::CallIndirect { .. } => true,
            _ => false,
        };
        bad_call
            || matches!(f.inst(i), InstData::LandingPad | InstData::VariadicStart | InstData::Lifetime { .. })
            || (!matches!(f.inst(i), InstData::StackAddr { .. }) && f.inst_results(i).any(|v| outside[v.index()]))
    }).map_or(first, |i| first + i + 1);
    if insts.len() - start < MIN_INSTS {
        return None;
    }
    // Move non-escaping stack slots used solely inside `body[start..]` into the helper.
    let mut private_slots: SmallVec<[StackSlot; 2]> = SmallVec::new();
    if !f.slots.is_empty() {
        let mut local_counts: SmallVec<[(StackSlot, u32); 4]> = SmallVec::new();
        for &i in &body[start..] {
            if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                if let Some(e) = local_counts.iter_mut().find(|e| e.0 == slot) {
                    e.1 += 1;
                } else {
                    local_counts.push((slot, 1));
                }
            }
        }
        for (slot, count) in local_counts {
            if count == slot_uses[slot.index()] && crate::util::stack_addr_stays_local(
                f, b, &body[start..], slot, outside, decls,
                |callee| summaries.get(callee),
            ) {
                private_slots.push(slot);
            }
        }
        if !private_slots.is_empty() && block_can_repeat(f, b) {
            // A new helper invocation would lose bytes written on an earlier visit.
            private_slots.clear();
        }
    }
    let mut helper = Function::new_with_ptr("", Signature::default(), f.ptr_32);
    helper.aarch64_fp16 = f.aarch64_fp16;
    helper.stack_protector = f.stack_protector;
    helper.opt_cap = f.opt_cap;
    helper.opt_size = f.opt_size;
    let mut slot_map: SmallVec<[(StackSlot, StackSlot); 2]> = SmallVec::new();
    for &slot in &private_slots {
        let sd = f.slots[slot.index()];
        let ns = helper.create_stack_slot(sd.size, sd.align);
        slot_map.push((slot, ns));
    }
    let entry = helper.append_block();
    helper.blocks[entry.index()].cold = true;
    let mut map: FxHashMap<Value, Value> = FxHashMap::default();
    let mut args = SmallVec::<[Value; 6]>::new();
    let mut cost = 0;
    for &i in &body[start..] {
        if is_caller_stack_addr(f.inst(i), &private_slots) {
            continue;
        }
        for a in f.inst_args(i) {
            let a = f.resolve(a);
            if let std::collections::hash_map::Entry::Vacant(e) = map.entry(a) {
                if args.len() == MAX_ARGS {
                    return None;
                }
                let p = helper.append_block_param(entry, f.value_type(a));
                e.insert(p);
                args.push(a);
            }
        }
        let data = match *f.inst(i) {
            InstData::Call { callee, args } => InstData::Call { callee, args: helper.make_list(f.list(args)) },
            InstData::StackAddr { slot, offset } => {
                let ns = slot_map.iter().find(|&&(s, _)| s == slot).unwrap().1;
                InstData::StackAddr { slot: ns, offset }
            }
            d => d,
        };
        cost += inst_cost(data);
        let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
        let ni = helper.make_inst(data, &tys);
        helper.map_args(ni, |v| map[&f.resolve(v)]);
        helper.append_inst(entry, ni);
        for (v, nv) in f.inst_results(i).zip(helper.inst_results(ni)) {
            map.insert(v, nv);
        }
    }
    helper.sig.params = args.iter().map(|&a| AbiParam::new(f.value_type(a))).collect();
    let sig = &decls.func(callee).sig;
    helper.sig.call_conv = sig.call_conv;
    let results: SmallVec<[_; 2]> = if call_pos == body.len() - 1 {
        helper.sig.returns = sig.returns.clone();
        f.inst_results(call).map(|v| map[&v]).collect()
    } else {
        SmallVec::new()
    };
    let returns = helper.make_list(&results);
    let ret = helper.make_inst(InstData::Return { args: returns }, &[]);
    helper.append_inst(entry, ret);
    Some(Group { callee, target_features: decls.func(fid).target_features.clone(), body: helper, cost, sites: vec![Site { func: fid, block: b, start, call, args, literals: SmallVec::new(), private_slots }] })
}

fn block_can_repeat(f: &Function, b: Block) -> bool {
    let mut seen = BitSet::new(f.blocks.len());
    let mut work = f.successors(b).to_vec();
    while let Some(next) = work.pop() {
        if next == b {
            return true;
        }
        if !seen.contains(next.index()) {
            seen.insert(next.index());
            work.extend(f.successors(next));
        }
    }
    false
}

impl Group {
    fn savings(&self, nsites: usize, mut literals: u64) -> usize {
        if nsites < 2 {
            return 0;
        }
        let call_cost = 1 + self.body.sig.params.len() + literals.count_ones() as usize + self.body.sig.returns.len();
        let mut cost = self.cost;
        while literals != 0 {
            cost -= inst_cost(self.body.insts[literals.trailing_zeros() as usize]);
            literals &= literals - 1;
        }
        (cost.saturating_sub(call_cost) * nsites).saturating_sub(cost + 8)
    }

    // Differing literals stay in callers as helper params; positions index the
    // cloned suffix (excluding caller-owned stack addresses).
    fn bind_literals(&mut self, m: &Module, mask: u64) {
        let bound = |k| mask & (1u64 << k) != 0;
        for s in &mut self.sites {
            let caller = m.body(s.func).unwrap();
            let insts = caller.block_insts(s.block);
            for (k, &i) in insts[s.start..insts.len() - 1].iter()
                .filter(|&&i| !is_caller_stack_addr(caller.inst(i), &s.private_slots))
                .enumerate()
            {
                if bound(k) {
                    s.literals.push(i);
                    s.args.push(caller.first_result(i));
                }
            }
        }
        let f = &mut self.body;
        let entry = f.entry_block().unwrap();
        for k in 0..f.insts.len() {
            if bound(k) {
                let v = f.first_result(Inst::new(k));
                let ty = f.value_type(v);
                f.sig.params.push(AbiParam::new(ty));
                let arg = f.append_block_param(entry, ty);
                f.replace_uses(v, arg);
            }
        }
        f.blocks[entry.index()].insts.retain(|i| !bound(i.index()));
        crate::compact::compact(f);
    }
}

fn share_literals(m: &Module, bucket: Vec<Group>, out: &mut Vec<Group>) {
    // A shape can contain independent clusters of literals. Try later
    // leaders if the first cluster would need too many parameters.
    let mut pending: Vec<_> = bucket.into_iter().map(Some).collect();
    for i in 0..pending.len() {
        let Some(mut leader) = pending[i].take() else { continue };
        let room = MAX_ARGS - leader.body.sig.params.len();
        let mut mask = 0u64;
        let mut selected = SmallVec::<[usize; 8]>::new();
        let mut nsites = leader.sites.len();
        let mut skipped = 0;
        let mut best = (0, 0, 0);
        for (j, group) in pending.iter().enumerate().skip(i + 1).filter_map(|(j, g)| Some((j, g.as_ref()?))) {
            let differing = leader.body.insts.iter().zip(&group.body.insts).enumerate()
                .fold(0u64, |bits, (k, (a, b))| bits | (u64::from(a != b) << k));
            if (mask | differing).count_ones() as usize > room {
                skipped += 1;
                if skipped == 32 {
                    break;
                }
                continue;
            }
            mask |= differing;
            selected.push(j);
            nsites += group.sites.len();
            let savings = leader.savings(nsites, mask);
            if savings > best.0 {
                best = (savings, mask, selected.len());
            }
        }
        let (_, mask, count) = best;
        if count != 0 {
            for j in selected.into_iter().take(count) {
                leader.sites.extend(pending[j].take().unwrap().sites);
            }
            leader.bind_literals(m, mask);
            out.push(leader);
        }
    }
}

pub fn run(m: &mut Module) -> bool {
    let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
    let decls = &m.decls;
    let mut error_funcs = BitSet::new(decls.funcs.len());
    for &(fid, f) in &funcs {
        let d = decls.func(fid);
        if !d.cold && !d.noreturn && crate::inline::returns_through_cold(f, decls) {
            error_funcs.insert(fid.index());
        }
    }
    let summaries = crate::fnattr::Summaries::new(decls);
    let scan_one = |fid: FuncId, f: &Function| -> Vec<Group> {
        let mut cleanup = None;
        let blocks: SmallVec<[_; 4]> = f.layout.iter().filter_map(|&b| {
            let (call_pos, callee) = cold_callee(fid, f, b, decls, &error_funcs, &mut cleanup)?;
            Some((b, call_pos, callee))
        }).collect();
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut slot_uses = vec![0u32; f.slots.len()];
        let mut home = vec![Block::INVALID; f.values.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                    slot_uses[slot.index()] += 1;
                }
                for v in f.inst_results(i) {
                    home[v.index()] = b;
                }
            }
        }
        let mut outside = vec![false; f.values.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                let kept = f.inst(i).is_terminator();
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    outside[v.index()] |= kept || home[v.index()] != b;
                });
            }
        }
        let mut out = Vec::new();
        for (b, call_pos, callee) in blocks {
            if let Some(group) = candidate(fid, f, b, call_pos, callee, decls, &outside, &slot_uses, &summaries) {
                out.push(group);
            }
        }
        out
    };
    let n = funcs.len();
    let threads = forge_ir::threads::limit().min(n / 32 + 1);
    let per_func: Vec<Vec<Group>> = if threads <= 1 {
        funcs.iter().map(|&(fid, f)| scan_one(fid, f)).collect()
    } else {
        let slots: Vec<std::sync::Mutex<Vec<Group>>> =
            (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let (fid, f) = funcs[k];
                let res = scan_one(fid, f);
                if !res.is_empty() {
                    *slots[k].lock().unwrap() = res;
                }
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    let mut groups = Vec::<Group>::new();
    let mut seen = FxHashMap::<Key, usize>::default();
    for found in per_func {
        for group in found {
            let key = Key::new(&group.body, &group.target_features, false);
            match seen.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => groups[*e.get()].sites.extend(group.sites),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(groups.len());
                    groups.push(group);
                }
            }
        }
    }
    seen.clear();
    let mut shapes = Vec::<Vec<Group>>::new();
    let mut selected = Vec::new();
    for g in groups {
        if g.savings(g.sites.len(), 0) != 0 {
            selected.push(g);
        } else if g.body.sig.params.len() < MAX_ARGS {
            let key = Key::new(&g.body, &g.target_features, true);
            let index = *seen.entry(key).or_insert_with(|| {
                shapes.push(Vec::new());
                shapes.len() - 1
            });
            shapes[index].push(g);
        }
    }
    for bucket in shapes.into_iter().filter(|bucket| bucket.len() > 1) {
        share_literals(m, bucket, &mut selected);
    }
    let mut changed = false;
    for mut g in selected {
        // The AArch64 backend reserves __forge_ names for calls that it
        // cannot tail-call. Keep ordinary call/return sites tail-callable.
        let has_return = g.sites.iter().any(|s| {
            let f = m.bodies[s.func.index()].as_ref().unwrap();
            matches!(f.inst(f.terminator(s.block).unwrap()), InstData::Return { .. })
        });
        let prefix = if has_return { "forge_cold_return_" } else { "__forge_cold_" };
        let mut n = m.decls.funcs.len();
        let name = loop {
            let name = format!("{prefix}{n}");
            if m.decls.func_by_name(&name).is_none() && m.decls.data_by_name(&name).is_none() {
                break name;
            }
            n += 1;
        };
        let target = m.decls.func(g.callee);
        let (nounwind, noreturn) = (target.nounwind, target.noreturn);
        let id = m.declare_func(&name, g.body.sig.clone(), Linkage::Local);
        let decl = &mut m.decls.funcs[id.index()];
        decl.cold = true;
        decl.inline = InlineHint::Never;
        decl.nounwind = nounwind;
        decl.noreturn = noreturn;
        decl.target_features = g.target_features;
        let (opt_cap, opt_size) = crate::util::combine_opt_meta(g.sites.iter().filter_map(|s| m.body(s.func)));
        g.body.opt_cap = opt_cap;
        g.body.opt_size = opt_size;
        g.body.name = name;
        m.define_func(id, g.body);
        for site in g.sites {
            let f = m.bodies[site.func.index()].as_mut().unwrap();
            let term = f.terminator(site.block).unwrap();
            let args = f.make_list(&site.args);
            *f.inst_mut(site.call) = InstData::Call { callee: id, args };
            let (prefix, suffix) = f.block_insts(site.block).split_at(site.start);
            let mut kept = prefix.to_vec();
            kept.extend(suffix.iter().copied().filter(|&i| site.literals.contains(&i) || is_caller_stack_addr(f.inst(i), &site.private_slots)));
            kept.extend([site.call, term]);
            f.blocks[site.block.index()].insts = kept;
        }
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, parse};
    use forge_interp::{Interpreter, Trap, Val};

    fn outline(m: &mut Module) -> bool {
        let changed = run(m);
        forge_ir::verify::verify_module(m).unwrap();
        changed
    }

    fn total_insts(m: &Module) -> usize {
        m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum()
    }

    fn build_sites(header: &str, count: usize, site: impl Fn(usize) -> String) -> Module {
        let mut src = String::from(header);
        for n in 0..count {
            src += &site(n);
        }
        parse(&src)
    }

    #[test]
    fn different_panic_locations_share_a_suffix_and_keep_each_catch() {
        let mut m = build_sites(
            "unwind\ndecl @panic_at(i64, ptr) import cold\nfunc @prepare(i64) -> i64 local nounwind {\nblock0(v0: i64):\n  v1 = iadd v0, v0\n  return v1\n}\n",
            4,
            |n| format!(
                "data @loc{n} local rodata align 1 = \"{n}\"\nfunc @site{n}(i64, i8) -> i64 export {{\nblock0(v0: i64, v1: i8):\n  brif v1, block1, block2\nblock1:\n  return v0\nblock2: cold\n  v2 = call @prepare(v0)\n  v3 = iconst.i64 7\n  v4 = iadd v2, v3\n  v5 = imul v4, v3\n  v6 = bxor v5, v3\n  v7 = iadd v6, v3\n  v8 = symbol_addr @loc{n}\n  call @panic_at(v7, v8)\n  invoke block3, catch block4\nblock3:\n  trap 1\nblock4:\n  v9 = landingpad\n  return v9\n}}\n"
            ),
        );
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            interp.register_host("panic_at", |_, args| Err(Trap::Unwind(args[0].bits as u64 + args[1].bits as u64)));
            (0..4).flat_map(|n| [0, 1].map(|path| interp.call(format!("site{n}").as_str(), &[Val::i64(11), Val::i8(path)]).unwrap())).collect::<Vec<_>>()
        };
        let before = outcomes(&m);
        assert_ne!(before[0], before[2]);
        let (old_size, old_funcs) = (total_insts(&m), m.defined_funcs().count());
        assert!(outline(&mut m));
        assert_eq!(outcomes(&m), before);
        assert_eq!(m.defined_funcs().count(), old_funcs + 1);
        assert_eq!(total_insts(&m), old_size - 16);
        assert!(!outline(&mut m));
    }

    #[test]
    fn varying_literals_and_outlier_patterns_form_profitable_helpers() {
        let mut m = build_sites("decl @report(i64, i64, ptr) -> i64 import cold nounwind\n", 6, |n| format!(
            "data @loc{n} local rodata align 1 = \"{n}\"\nfunc @site{n}(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\nblock0(x: i64, tag: i64):\n  switch tag, block1 [0: block2, 1: block3]\nblock1:\n  return x\nblock2: cold\n  ptr = stack_addr ss0\n  store x, ptr\n  a = load.i64 ptr\n  k = iconst.i64 7\n  b = iadd a, k\n  c = imul b, k\n  d = bxor c, k\n  e = imul d, b\n  line = iconst.i64 {n}\n  loc = symbol_addr @loc{n}\n  r = call @report(e, line, loc)\n  return r\nblock3:\n  jump block2\n}}\n"
        ));
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            interp.register_host("report", |_, args| Ok(vec![Val::i64((args[0].bits + args[1].bits + args[2].bits) as i64)]));
            (0..6).flat_map(|n| [0, 1, 2].map(|tag| interp.call(format!("site{n}").as_str(), &[Val::i64(11), Val::i64(tag)]).unwrap())).collect::<Vec<_>>()
        };
        let before = outcomes(&m);
        assert_ne!(before[0], before[3]);
        let old_size = total_insts(&m);
        assert!(outline(&mut m));
        assert_eq!(m.defined_funcs().count(), 7);
        let helper = m.defined_funcs().last().unwrap().1;
        assert_eq!((helper.sig.params.len(), helper.slots.len()), (3, 1));
        assert_eq!(helper.insts.iter().filter(|d| matches!(d, InstData::Iconst { imm: 7, .. })).count(), 1);
        assert!(!helper.insts.iter().any(|d| matches!(d, InstData::SymbolAddr { .. })));
        assert!(total_insts(&m) < old_size);
        assert_eq!(outcomes(&m), before);

        // Site 6's differing literals must not discard the profitable group (sites 0..6).
        let mut m = build_sites("decl @stop(i64, i64, i64) import noreturn\n", 7, |n| {
            let (b, c) = if n < 6 { (20, 30) } else { (21, 31) };
            format!(
                "func @site{n}(i64, i64) -> i64 export {{\nblock0(x: i64, hot: i64):\n  brif hot, block1, block2\nblock1:\n  return x\nblock2: cold\n  a = iconst.i64 {n}\n  b = iconst.i64 {b}\n  c = iconst.i64 {c}\n  r = iadd x, a\n  call @stop(r, b, c)\n  trap 1\n}}\n"
            )
        });
        assert!(outline(&mut m));
        let stop = m.decls.func_by_name("stop").unwrap();
        for n in 0..7 {
            let f = body(&m, &format!("site{n}"));
            assert_eq!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == stop)), n == 6);
        }
        assert_eq!(m.defined_funcs().count(), 8);
    }

    #[test]
    fn slots_captured_as_derived_pointers_stay_in_the_caller_frame() {
        for (setup, capture) in [("", "call @capture(q)"), ("cell = symbol_addr @saved", "store q, cell")] {
            let mut m = build_sites(
                "data @saved local data align 8 zero 8\ndecl @report(i64) import cold nounwind\nfunc @capture(ptr) local nounwind {\nblock0(p: ptr):\n  cell = symbol_addr @saved\n  store p, cell\n  return\n}\n",
                4,
                |n| format!(
                    "func @site{n}(i64) -> i64 export {{\n  ss0 = slot 16 align 8\nblock0(x: i64):\n  brif x, block1, block2\nblock1:\n  return x\nblock2: cold\n  p = stack_addr ss0\n  k = iconst.i64 8\n  q = iadd p, k\n  value = iconst.i64 41\n  store value, q\n  {setup}\n  {capture}\n  y = iadd x, k\n  z = imul y, y\n  call @report(z)\n  jump block3\nblock3:\n  loc = symbol_addr @saved\n  saved = load.ptr loc\n  result = load.i64 saved\n  return result\n}}\n"
                ),
            );
            let check = |m: &Module| {
                let mut interp = Interpreter::new(m);
                interp.register_host("report", |_, _| Ok(vec![]));
                for n in 0..4 {
                    assert_eq!(interp.call(format!("site{n}").as_str(), &[Val::i64(0)]).unwrap(), [Val::i64(41)]);
                }
            };
            check(&m);
            assert!(outline(&mut m));
            let (id, helper) = m.defined_funcs().find(|(id, _)| m.decls.func(*id).name.starts_with("__forge_cold_")).unwrap();
            assert!(helper.slots.is_empty(), "{m}");
            for n in 0..4 {
                let site = body(&m, &format!("site{n}"));
                assert!(site.layout_insts().any(|(_, i)| matches!(site.inst(i), InstData::StackAddr { .. })));
                assert!(site.layout_insts().any(|(_, i)| matches!(*site.inst(i), InstData::Call { callee, .. } if callee == id)));
            }
            check(&m);
        }
    }

    #[test]
    fn cleanup_drops_and_returning_cold_calls_preserve_edges_and_names() {
        // Nounwind drops outline only from unwind cleanup paths.
        for cleanup in [false, true] {
            let (entry, pad) = if cleanup {
                ("call @throw(x)\n  invoke block1, catch block2", "exc = landingpad\n  ")
            } else {
                ("brif x, block1, block2", "")
            };
            let mut m = build_sites("unwind\ndecl @throw(i64) import\ndecl @drop(i64) import nounwind\n", 4, |n| format!(
                "func @site{n}(i64) -> i64 export {{\nblock0(x: i64):\n  {entry}\nblock1:\n  return x\nblock2: cold\n  {pad}k = iconst.i64 7\n  a = iadd x, k\n  b = imul a, k\n  c = isub b, x\n  d = imul c, a\n  call @drop(d)\n  return x\n}}\n"
            ));
            assert_eq!(outline(&mut m), cleanup);
            assert_eq!(m.defined_funcs().count(), if cleanup { 5 } else { 4 });
            if cleanup {
                let mut interp = Interpreter::new(&m);
                interp.register_host("throw", |_, a| if a[0].bits == 0 { Ok(vec![]) } else { Err(Trap::Unwind(17)) });
                interp.register_host("drop", |_, a| { assert_eq!(a, [Val::i64(670)]); Ok(vec![]) });
                for x in [0, 3] {
                    assert_eq!(interp.call("site0", &[Val::i64(x)]).unwrap(), [Val::i64(x)]);
                }
            }
        }

        // Returning cold calls keep results, normal/unwind edges, and tail-callable prefix on return.
        let invoke = "invoke block3(v3, v10), catch block4\nblock3(v11: i64, v12: i64):\n  v13 = iadd v11, v12\n  return v13\nblock4:\n  v14 = landingpad\n  return v14";
        for (end, prefix) in [(invoke, "__forge_cold_"), ("return v10", "forge_cold_return_")] {
            let mut m = build_sites("unwind\ndecl @check(i64, i8) -> i64 import cold\n", 4, |n| format!(
                "func @test{n}(i64, i8, i8) -> i64 export {{\nblock0(v0: i64, v1: i8, v2: i8):\n  brif v1, block1, block2\nblock1:\n  return v0\nblock2: cold\n  v3 = iadd v0, v0\n  v4 = iconst.i64 7\n  v5 = imul v3, v4\n  v6 = iadd v5, v4\n  v7 = bxor v6, v4\n  v8 = imul v7, v4\n  v9 = isub v8, v4\n  v10 = call @check(v9, v2)\n  {end}\n}}\n"
            ));
            let run_paths = |m: &Module| {
                let mut interp = Interpreter::new(m);
                interp.register_host("check", |_, a| if a[1].bits == 0 { Ok(vec![a[0]]) } else { Err(Trap::Unwind(91)) });
                [(0, 0), (0, 1), (1, 0)].map(|(fast, throw)| interp.call("test0", &[Val::i64(5), Val::i8(fast), Val::i8(throw)]))
            };
            let before = run_paths(&m);
            assert!(before[0].is_ok());
            assert_eq!(before[1], if end == invoke { Ok(vec![Val::i64(91)]) } else { Err(Trap::Unwind(91)) });
            let old_size = total_insts(&m);
            assert!(outline(&mut m));
            let helper = m.defined_funcs().find(|(id, _)| m.decls.func(*id).name.starts_with(prefix)).expect("outlined helper");
            assert!(!m.decls.func(helper.0).name.contains(".cold"));
            assert!(total_insts(&m) < old_size);
            assert_eq!(run_paths(&m), before);
            assert!(!outline(&mut m));
        }
    }

    #[test]
    fn feature_flags_and_opt_meta_constrain_and_propagate_to_helpers() {
        let short_sites = |attrs: [&str; 4]| build_sites("decl @stop(i64) import noreturn\n", 4, |n| format!(
            "func @f{n}(i64, i8) -> i64 export {{\n{}block0(v0: i64, v1: i8):\n  brif v1, block1, block2\nblock1:\n  return v0\nblock2: cold\n  v2 = iconst.i64 3\n  v3 = iadd v0, v2\n  v4 = imul v3, v2\n  v5 = bxor v4, v2\n  call @stop(v5)\n  trap 1\n}}\n",
            attrs[n]
        ));

        // aarch64_fp16 mismatch prevents outlining; matching all 4 outlines.
        let mut m = short_sites([""; 4]);
        for (n, f) in m.bodies.iter_mut().flatten().enumerate() {
            f.aarch64_fp16 = Some(n < 2);
        }
        assert!(!outline(&mut m));
        for f in m.bodies.iter_mut().flatten() {
            f.aarch64_fp16 = Some(false);
        }
        assert!(outline(&mut m));
        let helper = m.defined_funcs().last().unwrap().1;
        assert_eq!((helper.aarch64_fp16, helper.num_live_insts()), (Some(false), 6));

        // Distinct target_features do not share a helper.
        let mut m = short_sites([""; 4]);
        for n in 0..2 {
            let id = m.decls.func_by_name(&format!("f{n}")).unwrap();
            m.decls.funcs[id.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        }
        assert!(!outline(&mut m));
        for n in 2..4 {
            let id = m.decls.func_by_name(&format!("f{n}")).unwrap();
            m.decls.funcs[id.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        }
        assert!(outline(&mut m));
        assert_eq!(m.decls.func(m.defined_funcs().last().unwrap().0).target_features(), &["aes"]);

        // opt_cap / opt_size propagation: all -Oz keeps MinSize+cap; mixed falls back to None/0.
        let oz = "  opt_cap 2\n  opt_size z\n";
        for (second, expected) in [(oz, (2, OptSize::MinSize)), ("", (0, OptSize::None))] {
            let mut m = short_sites([oz, second, oz, oz]);
            assert!(outline(&mut m));
            let (_, helper) = m.defined_funcs().find(|(id, _)| m.decls.func(*id).name.starts_with("__forge_cold_")).unwrap();
            assert_eq!((helper.opt_cap, helper.opt_size), expected);
        }
    }

    #[test]
    fn sret_post_call_copies_outline_while_inline_asm_escaping_and_unwinding_suffixes_do_not() {
        let mut m = build_sites(
            "func @make_err(ptr, i64) local cold nounwind {\nblock0(out: ptr, code: i64):\n  k1 = iconst.i64 1\n  k8 = iconst.i64 8\n  store k1, out\n  p1 = iadd out, k8\n  store code, p1\n  return\n}\n",
            4,
            |n| format!(
                "func @site{n}(i64, i8) -> i64 export {{\n  ss0 = slot 16 align 8\n  ss1 = slot 16 align 8\nblock0(x: i64, err: i8):\n  brif err, block2, block1\nblock1:\n  dst0 = stack_addr ss1\n  z = iconst.i64 0\n  store z, dst0\n  k8 = iconst.i64 8\n  dst1 = iadd dst0, k8\n  store x, dst1\n  jump block3\nblock2: cold\n  k7 = iconst.i64 7\n  a = iadd x, k7\n  b = imul a, k7\n  c = bxor b, k7\n  sret = stack_addr ss0\n  call @make_err(sret, c)\n  w0 = load.i64 sret\n  off8 = iconst.i64 8\n  sret1 = iadd sret, off8\n  w1 = load.i64 sret1\n  dst = stack_addr ss1\n  store w0, dst\n  dst_hi = iadd dst, off8\n  store w1, dst_hi\n  jump block3\nblock3:\n  p = stack_addr ss1\n  r0 = load.i64 p\n  s8 = iconst.i64 8\n  p1 = iadd p, s8\n  r1 = load.i64 p1\n  sum = iadd r0, r1\n  return sum\n}}\n"
            ),
        );
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            (0..4).flat_map(|n| [0, 1].map(|err| interp.call(format!("site{n}").as_str(), &[Val::i64(11), Val::i8(err)]).unwrap())).collect::<Vec<_>>()
        };
        let (before, old_size, old_funcs) = (outcomes(&m), total_insts(&m), m.defined_funcs().count());
        assert!(outline(&mut m));
        assert_eq!(m.defined_funcs().count(), old_funcs + 1);
        assert!(total_insts(&m) < old_size);
        assert_eq!(outcomes(&m), before);
        assert!(!outline(&mut m));

        // Negatives: inline asm calls, escaping post-call value, and unwinding post-call suffix.
        let mut asm = build_sites(
            "decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(ptr) -> i64 import nounwind\ndecl @__forge_x86_asm_488d0500000000_oq0() -> i64 import nounwind\ndecl @stop(i64) import noreturn\n",
            6,
            |n| format!(
                "data @loc{n} local rodata align 8 = \"\\0{n}\\00\\00\\00\\00\\00\\00\\00\"\nfunc @site_sym{n}(i64, i8) -> i64 export {{\nblock0(v0: i64, v1: i8):\n  brif v1, block1, block2\nblock1:\n  return v0\nblock2: cold\n  k = iconst.i64 7\n  a = iadd v0, k\n  sym = symbol_addr @loc{n}\n  r = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(sym)\n  b = iadd a, r\n  call @stop(b)\n  trap 1\n}}\nfunc @site_rip{n}(i64, i8) -> i64 export {{\nblock0(v0: i64, v1: i8):\n  brif v1, block1, block2\nblock1:\n  return v0\nblock2: cold\n  k = iconst.i64 7\n  a = iadd v0, k\n  r = call @__forge_x86_asm_488d0500000000_oq0()\n  b = iadd a, r\n  call @stop(b)\n  trap 1\n}}\n"
            ),
        );
        let mut escaping = build_sites("decl @fill(ptr, i64) import cold nounwind\n", 4, |n| format!(
            "func @escape{n}(i64, i8) -> i64 export {{\n  ss0 = slot 8 align 8\nblock0(x: i64, err: i8):\n  brif err, block2, block1\nblock1:\n  return x\nblock2: cold\n  k7 = iconst.i64 7\n  a = iadd x, k7\n  b = imul a, k7\n  c = bxor b, k7\n  p = stack_addr ss0\n  call @fill(p, c)\n  v = load.i64 p\n  r = iadd v, k7\n  return r\n}}\n"
        ));
        let mut unwinding = build_sites("unwind\ndecl @fill_or_throw(ptr, i64) import cold\n", 4, |n| format!(
            "func @unwind{n}(i64, i8) -> i64 export {{\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(x: i64, err: i8):\n  brif err, block2, block1\nblock1:\n  dst0 = stack_addr ss1\n  store x, dst0\n  jump block3\nblock2: cold\n  k7 = iconst.i64 7\n  a = iadd x, k7\n  b = imul a, k7\n  c = bxor b, k7\n  p = stack_addr ss0\n  call @fill_or_throw(p, c)\n  v = load.i64 p\n  dst = stack_addr ss1\n  store v, dst\n  jump block3\nblock3:\n  q = stack_addr ss1\n  res = load.i64 q\n  return res\n}}\n"
        ));
        for (name, m) in [("asm", &mut asm), ("escaping", &mut escaping), ("unwinding", &mut unwinding)] {
            let before = m.defined_funcs().count();
            assert!(!outline(m), "{name}");
            assert_eq!(m.defined_funcs().count(), before, "{name}");
        }
    }
}
