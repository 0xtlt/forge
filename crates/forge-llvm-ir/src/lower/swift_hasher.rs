//! Use the standard library's single-word overload when the compiler
//! constructs a temporary Hasher solely to combine and finish one word.
//! The runtime still chooses the seed and performs the entire operation.

use forge_ir::{ArgPurpose, FuncId, Function, Inst, InstData as I, Linkage, Signature, StackSlot, Type, Value};
use rustc_hash::FxHashSet;

use super::{GSym, ModCx, target::Arch};
use crate::ast::{CallConv, GlobalRef, Type as LlvmType};

fn imported(cx: &ModCx<'_, '_>, name: &'static str, sig: &Signature) -> Option<FuncId> {
    let &GSym::Func { id, ast } = cx.globals.get(&GlobalRef::Named(name))? else { return None };
    let f = &cx.m.functions[ast];
    let decl = cx.out.decls.func(id);
    let ret = if sig.returns.is_empty() { LlvmType::Void } else { LlvmType::Int(64) };
    let params = sig.params.iter().map(|p| if p.purpose == ArgPurpose::Normal { &LlvmType::Int(64) } else { &LlvmType::Ptr(0) });
    (f.is_declaration
        && f.cconv == CallConv::Swift
        && decl.name == name
        && decl.linkage == Linkage::Import
        && &decl.sig == sig
        && f.ret_ty == ret
        && f.params.iter().map(|p| &p.ty).eq(params))
    .then_some(id)
}

pub(super) fn fold_words(cx: &mut ModCx<'_, '_>) {
    if cx.m.module_flag("Swift Version").and_then(|flag| flag.int_value()) != Some(7) {
        return;
    }
    let mut init = Signature::new(&[Type::PTR, Type::I64], &[]);
    init.params[0].purpose = ArgPurpose::StructReturn;
    if cx.target.arch == Arch::X86_64 {
        init.call_conv = forge_ir::CallConv::Swift;
    }
    let Some(init) = imported(cx, "$ss6HasherV5_seedABSi_tcfC", &init) else { return };
    let mut finish = Signature::new(&[Type::PTR], &[Type::I64]);
    finish.params[0].purpose = ArgPurpose::SwiftSelf;
    let Some(finish) = imported(cx, "$ss6HasherV9_finalizeSiyF", &finish) else { return };
    let mut combine = Signature::new(&[Type::I64, Type::PTR], &[]);
    combine.params[1].purpose = ArgPurpose::SwiftSelf;
    let word = Signature::new(&[Type::I64, Type::I64], &[Type::I64]);
    for (name, overload) in
        [("$ss6HasherV8_combineyySuF", "$ss6HasherV5_hash4seed_S2i_SutFZ"), ("$ss6HasherV8_combineyys6UInt64VF", "$ss6HasherV5_hash4seed_S2i_s6UInt64VtFZ")]
    {
        let Some(combine) = imported(cx, name, &combine) else { continue };
        if imported(cx, overload, &word).is_none()
            && (cx.globals.contains_key(&GlobalRef::Named(overload))
                || cx.out.decls.func_by_name(overload).is_some()
                || cx.out.decls.data_by_name(overload).is_some())
        {
            continue;
        }
        let mut callee = None;
        for index in 0..cx.out.bodies.len() {
            let Some(f) = &cx.out.bodies[index] else { continue };
            let sites = private_sites(f, init, combine, finish);
            if sites.is_empty() {
                continue;
            }
            let callee = *callee.get_or_insert_with(|| cx.import(overload, word.clone()));
            let f = cx.out.bodies[index].as_mut().unwrap();
            let mut remove = FxHashSet::default();
            let mut dead = FxHashSet::default();
            for Site { calls: [start, add, end], slot, seed, value } in sites {
                let args = f.make_list(&[seed, value]);
                *f.inst_mut(end) = I::Call { callee, args };
                remove.extend([start, add]);
                dead.insert(slot);
            }
            for &b in &f.layout {
                f.blocks[b.index()].insts.retain(|i| !remove.contains(i) && !matches!(f.insts[i.index()], I::Lifetime { slot, .. } if dead.contains(&slot)));
            }
        }
    }
}

struct Site {
    calls: [Inst; 3],
    slot: StackSlot,
    seed: Value,
    value: Value,
}

fn private_sites(f: &Function, init: FuncId, combine: FuncId, finish: FuncId) -> Vec<Site> {
    let mut sites = Vec::new();
    if !f.slots.iter().any(|slot| slot.size == 72) {
        return sites;
    }
    for &b in &f.layout {
        for calls in f.block_insts(b).windows(3) {
            let &[a, h, e] = calls else { continue };
            let I::Call { callee: one, args: x } = *f.inst(a) else { continue };
            if one != init {
                continue;
            }
            let I::Call { callee: two, args: y } = *f.inst(h) else { continue };
            let I::Call { callee: three, args: z } = *f.inst(e) else { continue };
            if two != combine || three != finish {
                continue;
            }
            let (&[p, seed], &[value, q], &[r]) = (f.list(x), f.list(y), f.list(z)) else { continue };
            let Some(&I::StackAddr { slot, offset: 0 }) = f.value_inst_data(p) else { continue };
            if p == q && p == r && f.slots[slot.index()].size == 72 {
                sites.push(Site { calls: [a, h, e], slot, seed, value });
            }
        }
    }
    if !sites.is_empty() {
        // Count every use of every address of a slot, including aliases
        // with a nonzero offset. Only three uses per matched site are
        // private. The slot may be reused by several independent sites.
        let mut counts = vec![(0usize, 0usize); f.slots.len()];
        for site in &sites {
            counts[site.slot.index()].0 += 3;
        }
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    if let Some(I::StackAddr { slot, .. }) = f.value_inst_data(v) {
                        counts[slot.index()].1 += 1;
                    }
                });
            }
        }
        sites.retain(|s| {
            let (expected, actual) = counts[s.slot.index()];
            expected == actual
        });
    }
    sites
}
