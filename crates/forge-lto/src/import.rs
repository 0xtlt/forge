//! Copy only closed, stateless scalar computations. The owning object stays
//! in the link. In particular, never merge its data or its module flags.
use forge_ir as ir;
use ir::{FuncId, InstData, Linkage, Module, Symbol};
use std::collections::{BTreeMap, BTreeSet};

/// One direct edge in the original caller, before optimization.
pub struct Edge {
    pub caller: String,
    pub callee: String,
    pub refusal: Option<String>,
}

fn escapes(m: &Module, id: FuncId) -> bool {
    let target = Symbol::Func(id);
    m.decls.datas.iter().any(|d| d.relocs.iter().any(|r| r.target == target))
        || m.decls.func_aliases.iter().any(|a| a.target == id)
        || m.defined_funcs()
            .any(|(_, b)| b.insts.iter().any(|i| matches!(i, InstData::SymbolAddr { sym, .. } if *sym == target)))
}

fn scalar(inst: &InstData) -> bool {
    use InstData::*;
    use ir::{BinaryOp::*, UnaryOp::*};
    matches!(
        *inst,
        Iconst { ty: ir::Type::I32 | ir::Type::I64, .. }
            | Unary { op: Ineg | Bnot | Clz | Ctz | Popcnt | Bswap | Bitrev | Sext | Uext | Trunc, .. }
            | Binary {
                op: Iadd | Isub | Imul | Band | Bor | Bxor | Ishl | Ushr | Sshr | Rotl | Rotr | Smin | Smax | Umin | Umax,
                ..
            }
            | Icmp { .. }
            | Select { .. }
            | Jump { .. }
            | Brif { .. }
            | Switch { .. }
            | Return { .. }
    )
}

/// Check the unoptimized body behind a Hub export. The generated bridge
/// calls through a checked pointer. Accept that pattern only when the
/// pointer denotes a definition in the same translation unit.
pub fn scalar_implementation(m: &Module, f: &ir::Function) -> bool {
    use ir::InstData::*;
    if f.insts.len() == 3
        && let &[block] = f.layout.as_slice()
        && let &[addr, call, ret] = f.block_insts(block)
        && let SymbolAddr { sym: Symbol::Func(id), .. } = *f.inst(addr)
        && let CallIndirect { callee, .. } = *f.inst(call)
    {
        return m.body(id).is_some() && callee == f.first_result(addr) && matches!(f.inst(ret), Return { .. });
    }
    f.insts.iter().all(|i| scalar(i) || matches!(i, Call { callee, .. } if m.body(*callee).is_some()))
}

// The only non-scalar closure we can copy is the generated Objective-C
// export after local inlining. Preserve the entire pool and its terminating
// catch, including the personality of the pop. No data IDs, arbitrary
// actions, calls, attached returns or cleanup paths can enter the copy.
fn pool_fence(m: &Module, f: &ir::Function) -> Option<[FuncId; 4]> {
    use ir::{InstData::*, Type::I64};
    let eh = f.eh.as_deref()?;
    if !matches!(eh.personality, ir::Personality::ObjC | ir::Personality::Cxx)
        || !eh.types.is_empty()
        || !eh.actions.is_empty()
        || !m.decls.unwind
        || f.layout_insts().count() != f.insts.len()
    {
        return None;
    }
    let &[entry, done, failed] = f.layout.as_slice() else { return None };
    let &[push, pop, invoke] = f.block_insts(entry) else { return None };
    let &[pad, catch, abort, trap] = f.block_insts(failed) else { return None };
    let Invoke { normal, unwind, action: ir::ACTION_CATCH_ALL } = f.inst(invoke) else { return None };
    if normal.block != done
        || unwind.block != failed
        || !matches!(f.inst(pad), LandingPad)
        || !matches!(f.inst(f.terminator(done)?), Return { .. })
        || !matches!(f.inst(trap), Trap { .. })
        || !f.block_insts(done).iter().all(|&i| scalar(f.inst(i)))
    {
        return None;
    }
    let runtime = |inst, name, params: &[ir::Type], returns: &[ir::Type]| {
        let Call { callee, .. } = *f.inst(inst) else { return None };
        let decl = m.decls.func(callee);
        (decl.linkage == Linkage::Import && decl.name == name && decl.sig == ir::Signature::new(params, returns))
            .then_some(callee)
    };
    let ids = [
        runtime(push, "objc_autoreleasePoolPush", &[], &[I64])?,
        runtime(pop, "objc_autoreleasePoolPop", &[I64], &[])?,
        runtime(catch, "objc_begin_catch", &[I64], &[I64])?,
        runtime(abort, "abort", &[], &[])?,
    ];
    (f.inst_args(pop).as_slice() == [f.first_result(push)] && f.inst_args(catch).as_slice() == [f.first_result(pad)])
        .then_some(ids)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    Scalar,
    Objc,
    HiddenFast,
}

struct Selection<'a> {
    caller: &'a Module,
    provider: &'a Module,
    is_final: &'a dyn Fn(&str) -> bool,
    policy: Policy,
}

impl Selection<'_> {
    // Limit both recursion and code growth. Reject a cycle even when every
    // individual body is small. A partial closure is never committed.
    fn visit(&self, id: FuncId, parent: &ir::FuncDecl, seen: &mut BTreeMap<FuncId, bool>) -> Result<(), &'static str> {
        let d = self.provider.decls.func(id);
        let fast = self.policy == Policy::HiddenFast;
        let arch = (!fast).then_some(ir::TargetArch::AArch64);
        if !d.target_features_compatible_with_arch(parent, arch) {
            return Err("incompatible CPU features");
        }
        if let Some(done) = seen.get(&id) {
            return if *done { Ok(()) } else { Err("recursive call") };
        }
        if seen.len() >= 32 {
            return Err("large call closure");
        }
        seen.insert(id, false);
        if !matches!(d.linkage, Linkage::Export | Linkage::Hidden) || d.comdat.is_some() || !(self.is_final)(&d.name) {
            return Err("no unique final definition");
        }
        let body = self.provider.body(id).ok_or("missing body")?;
        if d.inline == ir::InlineHint::Never
            || d.used
            || d.drop_glue
            || d.noreturn
            || self.provider.decls.may_unwind(id)
            || self.provider.decls.personality.is_some()
        {
            return Err("retained, noinline or unwinding function");
        }
        if fast && (d.linkage != Linkage::Hidden || !d.nounwind || d.cold || body.has_returns_twice || body.eh.is_some()) {
            return Err("not a hidden non-unwinding leaf");
        }
        let convention = if fast { ir::CallConv::Fast } else { ir::CallConv::Default };
        if d.sig.variadic_from.is_some()
            || d.sig.call_conv != convention
            || d.sig
                .params
                .iter()
                .chain(&d.sig.returns)
                .any(|p| p.purpose != ir::ArgPurpose::Normal || !matches!(p.ty, ir::Type::I32 | ir::Type::I64))
        {
            return Err("unsupported scalar ABI");
        }
        if self.caller.decls.data_by_name(&d.name).is_some()
            || self.caller.decls.data_aliases.iter().any(|a| a.name == d.name)
            || self.caller.decls.func_aliases.iter().any(|a| a.name == d.name)
            || escapes(self.provider, id)
        {
            return Err("alias or address escape");
        }
        if let Some(existing) = self.caller.decls.func_by_name(&d.name) {
            let decl = self.caller.decls.func(existing);
            if fast
                && (!decl.nounwind || decl.noreturn || decl.inline == ir::InlineHint::Never || decl.target_features != d.target_features)
            {
                return Err("incompatible fast declaration");
            }
            if decl.linkage != Linkage::Import || decl.sig != d.sig || escapes(self.caller, existing) {
                return Err("incompatible or address-taken declaration");
            }
        }
        if body.insts.len() > 128 {
            return Err("large provider body");
        }
        if self.policy == Policy::Objc {
            if !d.nounwind || pool_fence(self.provider, body).is_none() {
                return Err("unverified exception fence");
            }
            seen.insert(id, true);
            return Ok(());
        }
        if body.has_eh_pads_in_any_block() {
            return Err("unverified exception fence");
        }
        // Positive list: no memory, TLS, EH, traps, indirect calls, runtime
        // operations or implicit dependencies on the provider's data.
        for inst in &body.insts {
            match *inst {
                InstData::Call { callee, .. } if !fast => self.visit(callee, d, seen)?,
                _ if scalar(inst) => {}
                _ => return Err("non-scalar operation or runtime effect"),
            }
        }
        seen.insert(id, true);
        Ok(())
    }
}

/// `is_final` proves native resolution, including uses outside the two IR
/// units. If any call of a declaration is unsafe, leave that declaration alone.
pub fn leaves(caller: &mut Module, provider: &Module, is_final: impl Fn(&str) -> bool) -> Result<Vec<Edge>, String> {
    select(caller, provider, is_final, Policy::Scalar)
}

/// Hub has verified the Objective-C dialect and retained the provider.
pub fn objc_leaves(caller: &mut Module, provider: &Module, is_final: impl Fn(&str) -> bool) -> Result<Vec<Edge>, String> {
    select(caller, provider, is_final, Policy::Objc)
}

/// Import direct calls to hidden, stateless fastcc leaves. The provider
/// remains the sole definition. The driver proves final resolution for
/// each selected name and checks that both units target the same machine.
pub fn hidden_fast_leaves(caller: &mut Module, provider: &Module, is_final: impl Fn(&str) -> bool) -> Result<Vec<Edge>, String> {
    select(caller, provider, is_final, Policy::HiddenFast)
}

fn select(caller: &mut Module, provider: &Module, is_final: impl Fn(&str) -> bool, policy: Policy) -> Result<Vec<Edge>, String> {
    let mut calls = BTreeMap::<FuncId, Vec<(FuncId, bool)>>::new();
    for (from, body) in caller.defined_funcs() {
        for &block in &body.layout {
            let insts = &body.blocks[block.index()].insts;
            for (at, &inst) in insts.iter().enumerate() {
                let InstData::Call { callee, .. } = *body.inst(inst) else { continue };
                let decl = caller.decls.func(callee);
                if decl.linkage == Linkage::Import
                    && let Some(id) = provider.decls.func_by_name(&decl.name)
                    && provider.decls.func(id).linkage.is_definition()
                {
                    let invoke = insts.get(at + 1).is_some_and(|&i| matches!(body.inst(i), InstData::Invoke { .. }));
                    calls.entry(id).or_default().push((from, invoke));
                }
            }
        }
    }
    let mut edges = vec![];
    let mut selected = BTreeSet::new();
    let check = Selection { caller, provider, is_final: &is_final, policy };
    for (&id, sites) in &calls {
        let mut closure = BTreeMap::new();
        let decision = sites.iter().try_for_each(|&(from, invoke)| {
            if invoke {
                return Err("unwinding call");
            }
            if let Some(body) = provider.body(id)
                && !caller.body(from).unwrap().eh_compatible(body)
            {
                return Err("incompatible exception personalities");
            }
            check.visit(id, caller.decls.func(from), &mut closure)
        });
        if decision.is_ok() {
            selected.extend(closure.into_keys());
        }
        for &(from, _) in sites {
            edges.push(Edge {
                caller: caller.decls.func(from).name.clone(),
                callee: provider.decls.func(id).name.clone(),
                refusal: decision.err().map(String::from),
            });
        }
    }
    // A helper reached through another root can itself be a refused root.
    if edges
        .iter()
        .any(|e| e.refusal.is_some() && provider.decls.func_by_name(&e.callee).is_some_and(|id| selected.contains(&id)))
    {
        return Err("unsafe use of a shared leaf".into());
    }
    let mut remap = BTreeMap::new();
    for &id in &selected {
        let mut d = provider.decls.func(id).clone();
        d.linkage = Linkage::AvailableExternally;
        let new = caller.declare_func(&d.name, d.sig.clone(), d.linkage);
        caller.decls.funcs[new.index()] = d;
        remap.insert(id, new);
    }
    for id in selected {
        let new = remap[&id];
        let mut body = provider.body(id).unwrap().clone();
        if body.has_eh_pads_in_any_block() {
            for dep in pool_fence(provider, &body).ok_or("unverified pool dependency")? {
                let d = provider.decls.func(dep);
                if caller.decls.data_by_name(&d.name).is_some()
                    || caller.decls.func_aliases.iter().any(|a| a.name == d.name)
                    || caller.decls.data_aliases.iter().any(|a| a.name == d.name)
                {
                    return Err("ambiguous pool dependency".into());
                }
                let target = if let Some(target) = caller.decls.func_by_name(&d.name) {
                    let existing = caller.decls.func(target);
                    if existing.linkage != Linkage::Import
                        || existing.sig != d.sig
                        || existing.nounwind != d.nounwind
                        || existing.noreturn != d.noreturn
                    {
                        return Err("incompatible pool dependency".into());
                    }
                    target
                } else {
                    let target = caller.declare_func(&d.name, d.sig.clone(), Linkage::Import);
                    caller.decls.funcs[target.index()] = d.clone();
                    target
                };
                remap.insert(dep, target);
            }
            caller.decls.unwind = true;
        } else {
            // Simplifying a non-throwing C++ adapter can leave an unused
            // personality. Never copy a provider's type indices.
            body.eh = None;
        }
        // Debug file numbers are local to the provider.
        body.locs.clear();
        for inst in &mut body.insts {
            if let InstData::Call { callee, .. } = inst {
                *callee = *remap.get(callee).ok_or("unknown leaf dependency")?;
            }
        }
        caller.define_func(new, body);
    }
    ir::verify::verify_module(caller).map_err(|e| e.to_string())?;
    Ok(edges)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn modules() -> (Module, Module) {
        let caller = ir::parse::parse_module(
            "decl @gain(i32) -> i32 import
func @probe(i32) -> i32 export {
block0(v0: i32):
  v1 = call @gain(v0)
  return v1
}
",
        )
        .unwrap();
        let provider = ir::parse::parse_module(
            "func @gain(i32) -> i32 export {
block0(v0: i32):
  v1 = call @helper(v0)
  return v1
}
func @helper(i32) -> i32 export {
block0(v0: i32):
  v1 = iconst.i32 7
  v2 = imul v0, v1
  return v2
}
",
        )
        .unwrap();
        (caller, provider)
    }

    #[test]
    fn fast_imports_preserve_the_owner_and_refuse_effects_and_abi_changes() {
        let caller = ir::parse::parse_module(
            "decl @gain(i64) -> i64 fastcc import nounwind
func @apply(i64) -> i64 fastcc hidden nounwind {
block0(v0: i64):
  v1 = call @gain(v0)
  return v1
}
",
        )
        .unwrap();
        let source = "func @gain(i64) -> i64 fastcc hidden inlinehint nounwind {
block0(v0: i64):
  v1 = iconst.i64 7
  v2 = imul v0, v1
  return v2
}
";
        let provider = ir::parse::parse_module(source).unwrap();
        let mut accepted = caller.clone();
        let edges = hidden_fast_leaves(&mut accepted, &provider, |name| name == "gain").unwrap();
        assert_eq!(edges.len(), 1);
        assert!(edges[0].refusal.is_none());
        let id = accepted.decls.func_by_name("gain").unwrap();
        assert_eq!(accepted.decls.func(id).linkage, Linkage::AvailableExternally);
        assert_eq!(provider.decls.func(provider.decls.func_by_name("gain").unwrap()).linkage, Linkage::Hidden);
        assert_eq!(ir::drop_available_externally(&mut accepted), 1);
        assert_eq!(accepted.decls.func(id).linkage, Linkage::Import);
        assert!(hidden_fast_leaves(&mut caller.clone(), &provider, |_| false).unwrap()[0].refusal.is_some());
        // The default ABI and Objective-C paths cannot pick up a fastcc body.
        assert!(leaves(&mut caller.clone(), &provider, |_| true).unwrap()[0].refusal.is_some());
        assert!(objc_leaves(&mut caller.clone(), &provider, |_| true).unwrap()[0].refusal.is_some());
        for text in [
            source.replace("hidden", "export"),
            source.replace("hidden", "weak_hidden"),
            source.replace("fastcc ", ""),
            source.replace("inlinehint", "noinline"),
            source.replace("nounwind", ""),
            source.replace("i64", "i32"),
            source.replace("imul v0, v1", "udiv v0, v1"),
            format!("{source}func @address() -> ptr export {{\nblock0:\n  p = symbol_addr @gain\n  return p\n}}\n"),
            source.replace("  return v2", "  trap 1"),
            format!("decl @effect(i64) import nounwind\n{}", source.replace("  return v2", "  call @effect(v0)\n  return v2")),
            format!("{}\n{}", source.replace("gain", "helper"), source.replace("imul v0, v1", "call @helper(v0)")),
        ] {
            let other = ir::parse::parse_module(&text).unwrap();
            let mut denied = caller.clone();
            let edges = hidden_fast_leaves(&mut denied, &other, |_| true).unwrap();
            assert!(edges[0].refusal.is_some(), "{text}");
            assert!(denied.body(id).is_none());
        }
        let mut incompatible = provider.clone();
        incompatible.decls.funcs[0].target_features = ir::TargetFeatures::new(vec!["avx2".into()]);
        assert!(hidden_fast_leaves(&mut caller.clone(), &incompatible, |_| true).unwrap()[0].refusal.is_some());
    }

    #[test]
    fn only_a_complete_pool_fence_can_cross_an_objective_c_edge() {
        let source = "unwind
decl @objc_autoreleasePoolPush() -> i64 import nounwind
decl @objc_autoreleasePoolPop(i64) import
decl @objc_begin_catch(i64) -> i64 import
decl @abort() import noreturn nounwind
func @gain(i32) -> i32 export nounwind {
  personality objc
block0(v0: i32):
  v1 = call @objc_autoreleasePoolPush()
  call @objc_autoreleasePoolPop(v1)
  invoke block1, catch block2
block1:
  v2 = iconst.i32 7
  v3 = imul v0, v2
  return v3
block2: cold
  v4, v5 = landingpad
  v6 = call @objc_begin_catch(v4)
  call @abort()
  trap 1
}
";
        for personality in ["objc", "cxx"] {
            let provider =
                ir::parse::parse_module(&source.replace("personality objc", &format!("personality {personality}"))).unwrap();
            let (mut caller, _) = modules();
            assert!(leaves(&mut caller, &provider, |_| true).unwrap()[0].refusal.is_some());
            assert!(objc_leaves(&mut caller, &provider, |_| true).unwrap()[0].refusal.is_none());
            let body = caller.body(caller.decls.func_by_name("gain").unwrap()).unwrap();
            assert!(pool_fence(&caller, body).is_some());
        }
        for provider in [
            modules().1,
            ir::parse::parse_module(&source.replace("objc_autoreleasePoolPop", "objc_msgSend")).unwrap(),
            ir::parse::parse_module(&source.replace("abort", "unexpected")).unwrap(),
        ] {
            let (mut caller, _) = modules();
            assert!(objc_leaves(&mut caller, &provider, |_| true).unwrap()[0].refusal.is_some());
            assert_eq!(caller.defined_funcs().count(), 1);
            assert!(caller.decls.func_by_name("objc_autoreleasePoolPush").is_none());
        }
    }

    #[test]
    fn helper_requires_final_resolution_and_compatible_features() {
        let (mut caller, mut provider) = modules();
        let helper = provider.decls.func_by_name("helper").unwrap();
        let refused = leaves(&mut caller, &provider, |name| name != "helper").unwrap();
        assert!(refused[0].refusal.is_some());
        provider.decls.funcs[helper.index()].target_features = ir::TargetFeatures::new(vec!["dotprod".into()]);
        let refused = leaves(&mut caller, &provider, |_| true).unwrap();
        assert_eq!(refused[0].refusal.as_deref(), Some("incompatible CPU features"));
        assert_eq!(caller.defined_funcs().count(), 1);
        assert!(caller.decls.func_by_name("helper").is_none());
        provider.decls.funcs[helper.index()].target_features = None;
        provider.bodies[helper.index()].as_mut().unwrap().opt_cap = 1;
        let edges = leaves(&mut caller, &provider, |_| true).unwrap();
        assert!(edges[0].refusal.is_none());
        assert_eq!(caller.body(caller.decls.func_by_name("helper").unwrap()).unwrap().opt_cap, 1);
        assert_eq!(ir::drop_available_externally(&mut caller), 2);
        ir::verify::verify_module(&caller).unwrap();
    }
}
