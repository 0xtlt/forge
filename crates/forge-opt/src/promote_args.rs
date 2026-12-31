//! Pass the two words of a private stack copy directly to a local callee.
//! Keep the call itself, including its unwind edges and noinline policy.
use forge_ir::*;

// An unrolled loop can reuse one temporary at several call sites. Every
// site must write both fields immediately before the call. Account for
// all uses of the same address before changing any of them.
fn private_copy(f: &Function, call: Inst, count: usize) -> Option<Value> {
    let InstData::Call { args, .. } = *f.inst(call) else { return None };
    let ptr = f.resolve(f.list(args)[0]);
    let InstData::StackAddr { slot, offset: 0 } = *f.value_inst_data(ptr)? else {
        return None;
    };
    if f.slots[slot.index()].size != 16 || f.opt_cap == 1 {
        return None;
    }
    let mut uses = 0;
    for (_, i) in f.layout_insts() {
        if matches!(*f.inst(i), InstData::StackAddr { slot: other, .. } if slot == other) && f.first_result(i) != ptr {
            return None;
        }
        f.for_each_arg(i, |v| uses += usize::from(f.resolve(v) == ptr));
    }
    (uses == count * 3).then_some(ptr)
}

fn copy(f: &Function, block: Block, call: Inst, ptr: Value) -> Option<([Inst; 2], Vec<Value>)> {
    let InstData::Call { args, .. } = *f.inst(call) else { return None };
    let mut args = f.list(args).to_vec();
    if f.resolve(args[0]) != ptr {
        return None;
    }
    let body = f.block_insts(block);
    let pos = body.iter().position(|&i| i == call)?;
    let stores: [Inst; 2] = body.get(pos.checked_sub(2)?..pos)?.try_into().ok()?;
    for (n, &store) in stores.iter().enumerate() {
        let InstData::Store {
            flags,
            addr,
            value,
            offset,
        } = *f.inst(store)
        else {
            return None;
        };
        if flags.contains(MemFlags::VOLATILE) || f.resolve(addr) != ptr || f.value_type(value) != Type::I64 || offset != n as i32 * 8 {
            return None;
        }
        if n == 0 {
            args[0] = value;
        } else {
            args.push(value);
        }
    }
    Some((stores, args))
}

fn fields(f: &Function) -> Option<Vec<(Inst, usize)>> {
    let entry = f.entry_block()?;
    if f.layout.iter().any(|&b| f.successors(b).contains(&entry)) {
        return None;
    }
    let p = f.block_params(entry)[0];
    if f.resolve(p) != p {
        return None;
    }
    let mut loads = Vec::new();
    for (_, i) in f.layout_insts() {
        let mut uses = false;
        f.for_each_arg(i, |v| uses |= f.resolve(v) == p);
        if !uses {
            continue;
        }
        let InstData::Load {
            ty: Type::I64,
            flags,
            offset,
            ..
        } = *f.inst(i)
        else {
            return None;
        };
        if flags.contains(MemFlags::VOLATILE) || !matches!(offset, 0 | 8) {
            return None;
        }
        // Bound the removal scan for large functions.
        if loads.len() == 8 {
            return None;
        }
        loads.push((i, offset as usize / 8));
    }
    (loads.iter().any(|x| x.1 == 0) && loads.iter().any(|x| x.1 == 1)).then_some(loads)
}

pub(crate) fn run(m: &mut Module) {
    if m.decls.debug.is_some() {
        return;
    }
    let mut sites = rustc_hash::FxHashMap::default();
    for (id, f) in m.defined_funcs() {
        let d = m.decls.func(id);
        if d.linkage == Linkage::Local
            && !d.drop_glue
            && !d.used
            && d.comdat.is_none()
            && d.wasm_import.is_none()
            && f.opt_cap != 1
            && f.sig == d.sig
            && f.sig.call_conv == CallConv::Fast
            && f.sig.variadic_from.is_none()
            && (1..6).contains(&f.sig.params.len())
            && f.sig.params.iter().all(|p| *p == AbiParam::new(Type::I64))
            && f.deref_args.iter().any(|&(n, size)| n == 0 && size >= 16)
            && f.noalias_args.contains(&0)
            && m.decls.personality != Some(id)
            && d.name != "rust_eh_personality"
        {
            sites.insert(id, Vec::new());
        }
    }
    if sites.is_empty() {
        return;
    }
    for a in &m.decls.func_aliases {
        sites.remove(&a.target);
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(id) = r.target {
                sites.remove(&id);
            }
        }
    }
    for (caller, f) in m.defined_funcs() {
        for (b, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::SymbolAddr { sym: Symbol::Func(id), .. } => {
                    sites.remove(&id);
                }
                InstData::Call { callee, .. } => {
                    if let Some(calls) = sites.get_mut(&callee) {
                        // Bound the number of store scans. Keep one caller
                        // so all sites can be checked against the same slot.
                        if caller == callee || calls.len() == 8 || calls.first().is_some_and(|&(id, _, _)| id != caller) {
                            sites.remove(&callee);
                        } else {
                            calls.push((caller, b, i));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // Visit in declaration order. Compact only after rewriting every site
    // because compaction renumbers the saved instructions and blocks.
    if sites.is_empty() {
        return;
    }
    let mut touched = vec![false; m.bodies.len()];
    let mut sites = sites.into_iter().collect::<Vec<_>>();
    sites.sort_unstable_by_key(|(id, _)| id.index());
    for (callee, calls) in sites {
        let Some(&(caller, _, first)) = calls.first() else { continue };
        let f = m.body(caller).unwrap();
        let Some(ptr) = private_copy(f, first, calls.len()) else { continue };
        let Some(copies) = calls.iter().map(|&(_, b, call)| copy(f, b, call, ptr)).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let Some(loads) = fields(m.body(callee).unwrap()) else { continue };
        let f = m.bodies[callee.index()].as_mut().unwrap();
        let entry = f.entry_block().unwrap();
        let words = [f.block_params(entry)[0], f.append_block_param(entry, Type::I64)];
        f.sig.params.push(AbiParam::new(Type::I64));
        f.deref_args.retain(|p| p.0 != 0);
        f.ro_args.retain(|p| p.0 != 0);
        f.noalias_args.retain(|&p| p != 0);
        f.entry_deref_args.retain(|p| p.0 != 0);
        f.entry_read_args.retain(|p| p.0 != 0);
        f.ro_slices.retain(|&(p, l, _)| p != 0 && l != 0);
        let d = &mut m.decls.funcs[callee.index()];
        d.sig = f.sig.clone();
        d.nocapture &= !1;
        for &(load, word) in &loads {
            f.replace_uses(f.first_result(load), words[word]);
        }
        crate::util::resolve_aliases(f);
        for block in &mut f.blocks {
            block.insts.retain(|i| !loads.iter().any(|(l, _)| l == i));
        }
        let f = m.bodies[caller.index()].as_mut().unwrap();
        for ((_, b, call), (stores, args)) in calls.into_iter().zip(copies) {
            let args = f.make_list(&args);
            *f.inst_mut(call) = InstData::Call { callee, args };
            f.blocks[b.index()].insts.retain(|i| !stores.contains(i));
        }
        touched[callee.index()] = true;
        touched[caller.index()] = true;
    }
    for (f, changed) in m.bodies.iter_mut().zip(touched) {
        if changed {
            let f = f.as_mut().unwrap();
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse::parse_module, verify::verify_module};

    const SOURCE: &str = r#"
func @read(i64, i64) -> i64 fastcc local noinline {
  deref_args 0 16
  noalias_args 0
block0(p: i64, k: i64):
  a = load.i64 aligned p
  b = load.i64 aligned p+8
  c = isub a, b
  d = iadd c, k
  return d
}
func @use(i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(x: i64, y: i64, z: i64):
  p = stack_addr ss0
  store aligned x, p
  store aligned y, p+8
  r = call @read(p, z)
  return r
}
"#;

    /// Param 0 is the first word of the copy afterwards, not its address.
    #[test]
    fn a_promoted_pointer_keeps_no_memory_facts() {
        let facts = "  noalias_args 0\n  ro_args 0 16\n  entry_deref_args 0 16\n  entry_read_args 0 16\n  ro_slices 0 1 8\n";
        let mut m = parse_module(&SOURCE.replace("  noalias_args 0\n", facts)).unwrap();
        verify_module(&m).unwrap();
        run(&mut m);
        verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        assert_eq!(f.sig.params.len(), 3);
        assert!(f.ro_args.is_empty() && f.deref_args.is_empty() && f.noalias_args.is_empty(), "{f}");
        assert!(f.entry_deref_args.is_empty() && f.entry_read_args.is_empty() && f.ro_slices.is_empty(), "{f}");
    }

    #[test]
    fn repeated_copies_require_a_full_overwrite_at_every_site() {
        let repeated = SOURCE.replace("  return r", "  store aligned y, p\n  store aligned r, p+8\n  s = call @read(p, x)\n  return s");
        for (src, changed) in [
            (repeated.clone(), true),
            (repeated.replace("  store aligned r, p+8\n", ""), false),
            (repeated.replace("store aligned r", "store volatile r"), false),
            (repeated.replace("@read(p, x)", "@read(p, p)"), false),
            (repeated.replace("  return s", "  a = load.i64 p\n  return a"), false),
            (repeated.replace("  store aligned y, p\n", "  t = stack_addr ss0\n  store aligned y, p\n"), false),
        ] {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let original = m.clone();
            run(&mut m);
            verify_module(&m).unwrap();
            assert_eq!(m.decls.funcs[0].sig.params.len() == 3, changed, "{src}");
            if changed {
                let func = m.decls.func_by_name("use").unwrap();
                let args = [31, 28, 17].map(forge_interp::Val::i64);
                let before = forge_interp::run_outcome(&original, func, &args, 100);
                assert!(before.result.is_ok());
                forge_interp::check_refines(&before, &forge_interp::run_outcome(&m, func, &args, 100)).unwrap();
                let text = print::module_to_string(&m);
                assert!(!text.contains("load.") && !text.contains("store "), "{text}");
            }
        }
    }

    #[test]
    fn only_a_private_copy_can_be_passed_in_registers() {
        for (src, changed) in [
            (SOURCE.to_owned(), true),
            (SOURCE.replace("load.i64 aligned p+8", "load.i64 volatile p+8"), false),
            (SOURCE.replace("store aligned x", "store volatile x"), false),
            (SOURCE.replace("p+8\n  r", "p\n  r"), false),
            (SOURCE.replace("return r", "return p"), false),
            (
                SOURCE.replace("p = stack_addr", "alias = symbol_addr @read\n  p = stack_addr"),
                false,
            ),
            (SOURCE.replace("p = stack_addr", "alias = stack_addr ss0\n  p = stack_addr"), false),
            (SOURCE.replace("fastcc local", "fastcc export"), false),
            (SOURCE.replace("iadd c, k", "iadd c, p"), false),
        ] {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            run(&mut m);
            verify_module(&m).unwrap();
            let text = print::module_to_string(&m);
            assert_eq!(m.decls.funcs[0].sig.params.len() == 3, changed, "{text}");
            if changed {
                assert!(!text.contains("load.") && !text.contains("store "), "{text}");
                assert!(text.contains("call @read(v0, v2, v1)"), "{text}");
                assert!(text.contains("isub v0, v2"), "{text}");
            }
        }
    }
}
