//! Functions a module-wide pipeline must leave alone.
//!
//! The frame of a caller of `setjmp` can be entered a second time, a body
//! with a section of its own must stay whole, and one with too many blocks
//! would cost too much. No pass may inline into such a body, take a part of
//! it or merge it. That is no reason to give up on the rest of the module (an
//! interpreter in one file has a `setjmp` somewhere).
//!
//! [`hold`] makes the module look as if these functions were in another
//! object: they are imports without a body, and the local symbols their
//! bodies name are hidden ones, which something unseen may call, read and
//! write. Whatever a pass proves then holds with the bodies back in place.

use forge_ir::{DataId, FuncId, Function, Linkage, Module, Symbol};
use rustc_hash::FxHashMap;

/// What [`hold`] took out of a module.
pub struct Held {
    bodies: Vec<(FuncId, Linkage, Box<Function>)>,
    /// The local symbols the bodies name, hidden meanwhile.
    funcs: Vec<FuncId>,
    datas: Vec<String>,
    /// Every data object the bodies name: passes renumber them.
    names: FxHashMap<DataId, String>,
}

/// Takes the bodies `which` picks out of `m` until [`Held::restore`]. `None`,
/// and nothing done, when a definition of `m` depends on one of them (an
/// alias, a group of definitions).
pub fn hold(m: &mut Module, which: impl Fn(FuncId, &Function) -> bool) -> Option<Held> {
    let picked: Vec<FuncId> = m.defined_funcs().filter(|&(id, f)| which(id, f)).map(|(id, _)| id).collect();
    if picked.iter().any(|&id| {
        let d = m.decls.func(id);
        d.comdat.is_some() || d.linkage.is_available_externally() || m.decls.func_aliases.iter().any(|a| a.target == id)
    }) {
        return None;
    }
    let mut held = Held { bodies: Vec::with_capacity(picked.len()), funcs: Vec::new(), datas: Vec::new(), names: FxHashMap::default() };
    for id in picked {
        let body = m.bodies[id.index()].take().unwrap();
        // (Weak: nothing is known of a function by its name.)
        let linkage = std::mem::replace(&mut m.decls.funcs[id.index()].linkage, Linkage::WeakImport);
        held.bodies.push((id, linkage, body));
    }
    for (_, _, body) in &held.bodies {
        body.for_each_symbol(|s| match s {
            Symbol::Func(f) => {
                let d = &mut m.decls.funcs[f.index()];
                if d.linkage == Linkage::Local {
                    d.linkage = Linkage::Hidden;
                    held.funcs.push(f);
                }
            }
            Symbol::Data(t) => {
                let d = &mut m.decls.datas[t.index()];
                if d.linkage == Linkage::Local {
                    d.linkage = Linkage::Hidden;
                    held.datas.push(d.name.clone());
                }
                held.names.entry(t).or_insert_with(|| d.name.clone());
            }
        });
    }
    Some(held)
}

impl Held {
    /// Puts the bodies back in `m` and returns whose they are.
    pub fn restore(self, m: &mut Module) -> Vec<FuncId> {
        // (An instruction outside the layout may name an object that is gone:
        // it gets a number that exists.)
        let ids: FxHashMap<DataId, DataId> =
            self.names.iter().map(|(&old, name)| (old, m.decls.data_by_name(name).expect("a hidden object stays"))).collect();
        let last = m.decls.datas.len().saturating_sub(1);
        for f in self.funcs {
            m.decls.funcs[f.index()].linkage = Linkage::Local;
        }
        for name in self.datas {
            let id = m.decls.data_by_name(&name).unwrap();
            m.decls.datas[id.index()].linkage = Linkage::Local;
        }
        let mut back = Vec::with_capacity(self.bodies.len());
        for (id, linkage, mut body) in self.bodies {
            body.for_each_symbol_mut(|s| {
                if let Symbol::Data(d) = s {
                    *d = ids.get(d).copied().unwrap_or(DataId::new(d.index().min(last)));
                }
            });
            m.decls.funcs[id.index()].linkage = linkage;
            m.bodies[id.index()] = Some(body);
            back.push(id);
        }
        back
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{InlinePolicy, OptLevel};

    const SRC: &str = r#"
data @unused local rodata align 1 = "gone"
data @state local data align 8 = "\01\00\00\00\00\00\00\00"
data @table local data align 8 = "\05\00\00\00\00\00\00\00"
decl @setjmp(i64) -> i32 import
func @leaf(i64) -> i64 local {
block0(x: i64):
  p = symbol_addr @state
  s = load.i64 p
  r = iadd x, s
  return r
}
func @shared(i64) -> i64 local {
block0(x: i64):
  k = iconst.i64 11
  r = imul x, k
  return r
}
func @dead(i64) -> i64 local {
block0(x: i64):
  return x
}
func @saves(i64) -> i64 local {
  has_returns_twice
block0(x: i64):
  t = symbol_addr @table
  again = call @setjmp(t)
  p = symbol_addr @state
  store x, p
  r = call @shared(x)
  return r
}
func @f(i64) -> i64 export {
block0(x: i64):
  a = call @leaf(x)
  b = call @saves(a)
  c = call @leaf(b)
  return c
}
"#;

    #[test]
    fn a_resumable_frame_keeps_its_calls_and_the_rest_is_inlined() {
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut m = forge_ir::parse::parse_module(SRC).unwrap();
            crate::optimize_module_hooked_for_target(&mut m, level, None, "x86_64-unknown-linux-gnu", InlinePolicy::Default);
            forge_ir::verify::verify_module(&m).unwrap();
            let text = forge_ir::print::module_to_string(&m);
            let body = |n: &str| m.decls.func_by_name(n).and_then(|id| m.body(id)).map(|f| f.to_string());
            let saves = m.body(m.decls.func_by_name("saves").unwrap()).unwrap();
            let mut calls = Vec::new();
            saves.for_each_symbol(|s| calls.push(m.decls.symbol_name(s).to_string()));
            assert_eq!(calls, ["table", "setjmp", "state", "shared"], "{level:?}\n{text}");
            assert!(saves.has_returns_twice);
            // `f` holds both copies of `leaf`, and reads `state` again after
            // the call: what `saves` stored there is seen.
            assert!(body("leaf").is_none() && body("dead").is_none(), "{level:?}\n{text}");
            assert_eq!(body("f").unwrap().matches("load.i64").count(), 2, "{level:?}\n{text}");
            for (name, linkage) in [("saves", Linkage::Local), ("shared", Linkage::Local), ("f", Linkage::Export)] {
                assert_eq!(m.decls.func(m.decls.func_by_name(name).unwrap()).linkage, linkage, "{name}");
            }
            assert!(m.decls.data_by_name("unused").is_none() && m.decls.datas.iter().all(|d| d.linkage == Linkage::Local));
        }
    }

    #[test]
    fn held_bodies_come_back_as_they_were() {
        let mut m = forge_ir::parse::parse_module(SRC).unwrap();
        let before = forge_ir::print::module_to_string(&m);
        let held = hold(&mut m, |_, f| f.has_returns_twice).unwrap();
        assert!(m.body(m.decls.func_by_name("saves").unwrap()).is_none());
        assert_eq!(held.restore(&mut m).len(), 1);
        assert_eq!(forge_ir::print::module_to_string(&m), before);
    }
}
