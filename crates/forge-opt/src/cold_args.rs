//! Share the setup of repeated cold calls. A no-return diagnostic often
//! receives the same trailing constants at many sites (a message, its
//! length, a source location). One forwarding function materializes them.
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

type Constants = SmallVec<[InstData; 4]>;

fn suffix(f: &Function, args: ValueList) -> Constants {
    let mut fixed = Constants::new();
    for &v in f.list(args).iter().rev() {
        match f.value_inst_data(f.resolve(v)) {
            Some(&d @ (InstData::Iconst { .. } | InstData::SymbolAddr { .. })) => fixed.push(d),
            _ => break,
        }
    }
    fixed.reverse();
    fixed
}

fn thunk(m: &mut Module, callee: FuncId, fixed: &[InstData]) -> FuncId {
    let target = m.decls.func(callee);
    let mut sig = target.sig.clone();
    let types = sig.params.split_off(sig.params.len() - fixed.len());
    let mut name = format!("forge.cold.args.{}", m.decls.funcs.len());
    while m.decls.func_by_name(&name).is_some() || m.decls.data_by_name(&name).is_some() {
        name.push('_');
    }
    let mut f = Function::new(&name, sig.clone());
    let entry = f.append_block();
    let mut args: Vec<_> = sig.params.iter().map(|p| f.append_block_param(entry, p.ty)).collect();
    for (&d, p) in fixed.iter().zip(types) {
        let i = f.make_inst(d, &[p.ty]);
        f.append_inst(entry, i);
        args.push(f.first_result(i));
    }
    let args = f.make_list(&args);
    let returns: Vec<_> = sig.returns.iter().map(|p| p.ty).collect();
    let call = f.make_inst(InstData::Call { callee, args }, &returns);
    f.append_inst(entry, call);
    let results: Vec<_> = f.inst_results(call).collect();
    let args = f.make_list(&results);
    let ret = f.make_inst(InstData::Return { args }, &[]);
    f.append_inst(entry, ret);
    let (noreturn, nounwind) = (target.noreturn, target.nounwind);
    let id = m.declare_func(&name, sig, Linkage::Local);
    let decl = &mut m.decls.funcs[id.index()];
    decl.cold = true;
    decl.noreturn = noreturn;
    decl.nounwind = nounwind;
    m.define_func(id, f);
    id
}

pub fn run(m: &mut Module) {
    if !m.decls.whole_program || m.decls.debug.is_some() {
        return;
    }
    let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
    if funcs.is_empty() {
        return;
    }
    let decls = &m.decls;
    let scan_one = |id: FuncId, f: &Function| -> Vec<(FuncId, Constants, FuncId, Inst)> {
        let mut found = Vec::new();
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                let InstData::Call { callee, args } = *f.inst(i) else { continue };
                let d = decls.func(callee);
                if !(d.cold || (d.noreturn && f.blocks[b.index()].cold))
                    || d.sig.variadic_from.is_some()
                    || d.sig.params.len() > 8
                    || d.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal)
                    || d.name.starts_with("__forge_")
                {
                    continue;
                }
                let fixed = suffix(f, args);
                if !fixed.is_empty() {
                    found.push((callee, fixed, id, i));
                }
            }
        }
        found
    };
    let n = funcs.len();
    let threads = forge_ir::threads::limit().min(n / 32 + 1);
    let per_func: Vec<Vec<(FuncId, Constants, FuncId, Inst)>> = if threads <= 1 {
        funcs.iter().map(|&(id, f)| scan_one(id, f)).collect()
    } else {
        let slots: Vec<std::sync::Mutex<Vec<(FuncId, Constants, FuncId, Inst)>>> =
            (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let (id, f) = funcs[k];
                let res = scan_one(id, f);
                if !res.is_empty() {
                    *slots[k].lock().unwrap() = res;
                }
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    let mut index = FxHashMap::default();
    let mut groups = Vec::<(FuncId, Constants, Vec<(FuncId, Inst)>)>::new();
    for hits in per_func {
        for (callee, fixed, id, i) in hits {
            let g = *index.entry((callee, fixed.clone())).or_insert_with(|| {
                groups.push((callee, fixed, Vec::new()));
                groups.len() - 1
            });
            groups[g].2.push((id, i));
        }
    }
    let mut changed = vec![false; m.bodies.len()];
    for (callee, fixed, sites) in groups {
        let cost: usize = fixed.iter().map(|v| if matches!(v, InstData::SymbolAddr { .. }) { 2 } else { 1 }).sum();
        if (sites.len() - 1) * cost < 4 {
            continue;
        }
        let helper = thunk(m, callee, &fixed);
        for (id, i) in sites {
            let f = m.bodies[id.index()].as_mut().unwrap();
            let InstData::Call { callee, args } = &mut f.insts[i.index()] else { unreachable!() };
            *callee = helper;
            args.len -= fixed.len() as u32;
            changed[id.index()] = true;
        }
    }
    let dirty: Vec<&mut Function> = m
        .bodies
        .iter_mut()
        .zip(changed)
        .filter_map(|(b, yes)| yes.then(|| b.as_mut().unwrap()))
        .collect();
    let nd = dirty.len();
    let cthreads = forge_ir::threads::limit().min(nd / 8 + 1);
    if cthreads <= 1 {
        for f in dirty {
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    } else {
        let slots: Vec<std::sync::Mutex<Option<&mut Function>>> =
            dirty.into_iter().map(|f| std::sync::Mutex::new(Some(f))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(cthreads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slot) = slots.get(k) else { break };
                let f = slot.lock().unwrap().take().unwrap();
                crate::dce::dce(f);
                crate::compact::compact(f);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    #[test]
    fn repeated_calls_keep_the_dynamic_prefix_and_constant_order() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @cold(i64, i64, i64) -> i64 local cold {
block0(v0: i64, v1: i64, v2: i64):
  v3 = isub v0, v1
  v4 = imul v3, v2
  return v4
}
func @caller(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = iconst.i64 3
  v3 = call @cold(v0, v1, v2)
  v4 = call @cold(v3, v1, v2)
  v5 = call @cold(v4, v1, v2)
  v6 = iadd v5, v2
  return v6
}"#,
        )
        .unwrap();
        m.decls.whole_program = true;
        let call = |m: &Module| Interpreter::new(m).call("caller", &[Val::i64(5)]).unwrap();
        let expected = call(&m);
        run(&mut m);
        assert_eq!(m.decls.funcs.len(), 3);
        assert_eq!(m.decls.funcs[2].sig.params.len(), 1);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(call(&m), expected);
    }
}
