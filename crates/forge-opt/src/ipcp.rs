//! Interprocedural constant propagation: when every call of a local
//! function whose address is never taken passes the same integer constant
//! for a parameter, the body uses that constant instead (the callers still
//! pass it). Calls that forward entry parameters carry their facts through
//! the call graph, including recursive calls. Run between inlining and the
//! late pipeline, which folds what the constant decides. Only for whole programs
//! ([`ModuleDecls::whole_program`](forge_ir::ModuleDecls)), where most
//! functions are local: on synbench's crates alone it changed nothing but
//! code placement (and measured slower).

use forge_ir::{ArgPurpose, InstData, Linkage, Module, Symbol, Type, ValueDef};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::iconst_of;

#[derive(Clone, Copy, PartialEq)]
enum Arg {
    Unseen,
    Const(Type, i64),
    Varies,
}

impl Arg {
    fn merge(&mut self, incoming: Arg) -> bool {
        let next = match (*self, incoming) {
            (Self::Unseen, a) | (a, Self::Unseen) => a,
            (a, b) if a == b => a,
            _ => Self::Varies,
        };
        next != std::mem::replace(self, next)
    }
}

/// Returns the number of parameters replaced.
pub fn propagate_constant_args(m: &mut Module) -> usize {
    let mut touched = forge_ir::BitSet::new(m.decls.funcs.len());
    propagate_constant_args_marked(m, &mut touched)
}

pub(crate) fn propagate_constant_args_marked(m: &mut Module, touched: &mut forge_ir::BitSet) -> usize {
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    let mut cand: Vec<Option<Vec<Arg>>> = (0..nf)
        .map(|i| {
            let d = &m.decls.funcs[i];
            let b = m.bodies[i].as_ref()?;
            let entry = b.entry_block()?;
            (d.linkage == Linkage::Local && b.sig == d.sig && d.sig.variadic_from.is_none() && b.block_params(entry).len() == d.sig.params.len())
                .then(|| d.sig.params.iter().map(|p| {
                    // In particular, `byval` receives the address of a copy.
                    if p.ty.is_int() && !matches!(p.purpose, ArgPurpose::ByVal { .. }) { Arg::Unseen } else { Arg::Varies }
                }).collect())
        })
        .collect();
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                cand[g.index()] = None;
            }
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        cand[p.index()] = None;
    }
    type Param = (usize, usize);
    let mut forwarded: FxHashMap<Param, SmallVec<[Param; 2]>> = FxHashMap::default();
    for (caller, body) in m.bodies.iter().enumerate() {
        let Some(b) = body else { continue };
        let entry = b.entry_block();
        let track_entry = cand[caller].as_ref().is_some_and(|st| !st.is_empty());
        for (_, i) in b.layout_insts() {
            match *b.inst(i) {
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                    if let Some(st) = &mut cand[g.index()] {
                        st.fill(Arg::Varies);
                    }
                }
                InstData::Call { callee, args } => {
                    let Some(st) = cand[callee.index()].as_mut() else { continue };
                    let a = b.list(args);
                    if a.len() != st.len() {
                        st.fill(Arg::Varies);
                        continue;
                    }
                    for (k, (&v, state)) in a.iter().zip(st).enumerate() {
                        if *state == Arg::Varies {
                            continue;
                        }
                        let fact = if let Some((ty, bits)) = iconst_of(b, v) {
                            Arg::Const(ty, bits as i64)
                        } else if track_entry && let ValueDef::Param(block, j) = b.value_def(v) && Some(block) == entry {
                            forwarded.entry((caller, j as usize)).or_default().push((callee.index(), k));
                            continue;
                        } else {
                            Arg::Varies
                        };
                        state.merge(fact);
                    }
                }
                ref term if track_entry && term.is_terminator() => {
                    let mut reentered = false;
                    b.for_each_dest(i, |dest| reentered |= Some(dest.block) == entry);
                    if reentered {
                        cand[caller].as_mut().unwrap().fill(Arg::Varies);
                    }
                }
                _ => {}
            }
        }
    }
    // Each fact changes at most twice, from unseen to constant to varying.
    // A recursive family without any originating fact stays unseen.
    let mut work: Vec<Param> = forwarded.keys().copied().filter(|&(f, k)| cand[f].as_ref().unwrap()[k] != Arg::Unseen).collect();
    while let Some(p @ (f, k)) = work.pop() {
        let incoming = cand[f].as_ref().unwrap()[k];
        for &(g, j) in &forwarded[&p] {
            if cand[g].as_mut().unwrap()[j].merge(incoming) && forwarded.contains_key(&(g, j)) {
                work.push((g, j));
            }
        }
    }
    let mut replaced = 0;
    for (i, st) in cand.into_iter().enumerate() {
        let Some(st) = st else { continue };
        if !st.iter().any(|a| matches!(a, Arg::Const(..))) {
            continue;
        }
        let Some(body) = m.bodies[i].as_mut() else { continue };
        let Some(entry) = body.entry_block() else { continue };
        let params = body.block_params(entry).to_vec();
        body.resolve_all_aliases();
        let insts: Vec<_> = body.layout_insts().map(|(_, i)| i).collect();
        let mut new_insts = Vec::new();
        for (k, a) in st.iter().enumerate() {
            let Arg::Const(ty, imm) = *a else { continue };
            let p = params[k];
            if body.value_type(p) != ty {
                continue;
            }
            // Only where the constant decides something (a compare, a
            // branch, a select): elsewhere the argument's register is as
            // good as a constant, and cheaper than materializing it.
            let deciding = insts.iter().any(|&i| match *body.inst(i) {
                InstData::Icmp { args, .. } => args.contains(&p),
                InstData::Select { cond, .. } | InstData::Brif { cond, .. } => cond == p,
                InstData::Switch { arg, .. } => arg == p,
                _ => false,
            });
            if !deciding {
                continue;
            }
            let ci = body.make_inst(InstData::Iconst { ty, imm }, &[ty]);
            let c = body.first_result(ci);
            new_insts.push(ci);
            for &inst in &insts {
                match body.inst_mut(inst) {
                    InstData::Icmp { args, .. } => {
                        for a in args.iter_mut().filter(|a| **a == p) {
                            *a = c;
                        }
                    }
                    InstData::Select { cond, .. } | InstData::Brif { cond, .. } if *cond == p => *cond = c,
                    InstData::Switch { arg, .. } if *arg == p => *arg = c,
                    _ => {}
                }
            }
            replaced += 1;
        }
        if !new_insts.is_empty() {
            touched.insert(i);
            let ib = &mut body.blocks[entry.index()].insts;
            ib.splice(0..0, new_insts);
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const CHAIN: &str = r#"
func @leaf(i8) -> i8 local noinline {
block0(v0: i8):
  brif v0, block1, block2
block1:
  return v0
block2:
  v1 = iconst.i8 7
  return v1
}
func @recur(i8, i64) -> i8 local noinline {
block0(v0: i8, v1: i64):
  brif v1, block1, block2
block1:
  v2 = iconst.i64 1
  v3 = isub v1, v2
  v4 = call @recur(v0, v3)
  return v4
block2:
  v5 = call @leaf(v0)
  return v5
}
func @relay(i8, i64) -> i8 local noinline {
block0(v0: i8, v1: i64):
  v2 = call @recur(v0, v1)
  return v2
}
func @f(i64) -> i8 export {
block0(v0: i64):
  v1 = iconst.i8 -1
  v2 = call @relay(v1, v0)
  v3 = iconst.i8 255
  v4 = call @relay(v3, v0)
  v5 = band v2, v4
  v6 = call @leaf(v1)
  v7 = iadd v5, v6
  return v7
}
"#;

    #[test]
    fn constant_flows_through_wrappers_and_recursion_to_a_decision() {
        let orig = parse_module(CHAIN).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        assert_eq!(propagate_constant_args(&mut m), 1);
        let leaf = m.decls.func_by_name("leaf").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let f = m.bodies[leaf.index()].as_mut().unwrap();
        assert!(crate::run_pass("cfg_simplify", f, &cx));
        let entry = f.entry_block().unwrap();
        let InstData::Return { args } = *f.inst(f.terminator(entry).unwrap()) else { panic!("{f}") };
        assert_eq!(f.list(args), f.block_params(entry));
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        for n in [0, 1, 5] {
            let args = [Val::u64(n)];
            let before = run_outcome(&orig, id, &args, 500);
            assert_eq!(before.result, Ok(vec![Val::i8(-2)]));
            check_refines(&before, &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }

    #[test]
    fn conflicts_and_address_taking_invalidate_transitive_constants() {
        let symbol = r#"
func @address() -> i64 export {
block0:
  v0 = symbol_addr @relay
  return v0
}
"#;
        let reloc = r#"data @ptr local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @relay"#;
        for src in [
            CHAIN.replace("iconst.i8 255", "iconst.i8 0"),
            CHAIN.replace("func @relay(i8, i64) -> i8 local", "func @relay(i8, i64) -> i8 export"),
            format!("{CHAIN}{symbol}"),
            format!("{CHAIN}{reloc}\n"),
        ] {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            assert_eq!(propagate_constant_args(&mut m), 0, "{src}");
        }
    }

    #[test]
    fn byval_receives_a_copy_address_instead_of_the_literal_pointer() {
        let data = r#"data @word local rodata align 8 = "\2a\00\00\00\00\00\00\00""#;
        let module = parse_module(data).unwrap();
        let word = module.decls.data_by_name("word").unwrap();
        let addr = Interpreter::new(&module).symbol_addr(Symbol::Data(word));
        let src = format!(r#"
{data}
func @byval(i64 byval 8 8) -> i8 local noinline {{
block0(v0: i64):
  v1 = iconst.i64 {addr}
  v2 = icmp eq v0, v1
  return v2
}}
func @f() -> i8 export {{
block0:
  v0 = iconst.i64 {addr}
  v1 = call @byval(v0)
  return v1
}}
"#);
        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        assert_eq!(propagate_constant_args(&mut m), 0);
        let id = m.decls.func_by_name("f").unwrap();
        assert_eq!(run_outcome(&m, id, &[], 100).result, Ok(vec![Val::i8(0)]));
    }
}
