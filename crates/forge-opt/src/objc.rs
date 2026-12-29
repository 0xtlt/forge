//! Elide the temporary strong parameters of an ARC message forwarder.
//! https://clang.llvm.org/docs/AutomaticReferenceCounting.html#object-liveness
//!
//! A borrowed parameter is live on entry. The send is its first and last
//! dependent use, and returns a scalar, so there is no use of the object or
//! an interior pointer after dispatch. No instruction between entry and
//! dispatch can drop an owner. Check the entire function before editing it.
use forge_ir::{
    Function, Inst, InstData as I, Linkage, ModuleDecls, Symbol, Type, Value, ValueDef,
};
use smallvec::SmallVec;

struct Forward {
    retained: SmallVec<[(Value, Value); 4]>,
    remove: SmallVec<[Inst; 8]>,
}

fn prove(f: &Function, decls: &ModuleDecls) -> Option<Forward> {
    let &[entry] = f.layout.as_slice() else {
        return None;
    };
    if f.has_returns_twice || !f.slots.is_empty() {
        return None;
    }
    let (&ret, insts) = f.block_insts(entry).split_last()?;
    let I::Return { args } = *f.inst(ret) else {
        return None;
    };
    let &[result] = f.list(args) else { return None };
    let send = f.value_inst(result)?;
    let (target, args) = match *f.inst(send) {
        I::Call { callee, args } => (callee, args),
        I::CallIndirect { callee, args, .. } => {
            let I::SymbolAddr {
                sym: Symbol::Func(id),
                offset: 0,
            } = *f.value_inst_data(callee)?
            else {
                return None;
            };
            (id, args)
        }
        _ => return None,
    };
    let target = decls.func(target);
    if target.linkage != Linkage::Import
        || !target.name.starts_with("objc_msgSend$")
        || f.num_results(send) != 1
    {
        return None;
    }
    let args = f.list(args);
    let at = insts.iter().position(|&i| i == send)?;
    let mut proof = Forward {
        retained: SmallVec::new(),
        remove: SmallVec::new(),
    };
    for &i in &insts[..at] {
        let (callee, args) = match *f.inst(i) {
            I::Call { callee, args } => (decls.func(callee), f.list(args)),
            I::Iconst { imm: 0, .. }
            | I::SymbolAddr {
                sym: Symbol::Func(_),
                offset: 0,
            } => continue,
            _ => return None,
        };
        let &[arg] = args else { return None };
        let arg = f.resolve(arg);
        if callee.linkage != Linkage::Import
            || callee.name != "objc_retain"
            || f.num_results(i) != 1
            || !matches!(f.value_def(arg), ValueDef::Param(b, _) if b == entry)
            || f.value_type(arg) != Type::I64
            || f.value_type(f.first_result(i)) != Type::I64
            || proof.retained.iter().any(|&(_, v)| v == arg)
        {
            return None;
        }
        proof.retained.push((f.first_result(i), arg));
        proof.remove.push(i);
    }
    // A consumed argument needs an extra +1. Accept only the bijection
    // between retained inputs, borrowed message arguments and cleanups.
    let releases = &insts[at + 1..];
    if proof.retained.is_empty()
        || args.len() != proof.retained.len() + 1
        || releases.len() != proof.retained.len()
        || f.iconst_value(args[1]) != Some(0)
    {
        return None;
    }
    for (&(value, _), &i) in proof.retained.iter().zip(releases.iter().rev()) {
        let I::Call {
            callee,
            args: cleanup,
        } = *f.inst(i)
        else {
            return None;
        };
        let callee = decls.func(callee);
        let &[object] = f.list(cleanup) else {
            return None;
        };
        if callee.linkage != Linkage::Import
            || callee.name != "objc_release"
            || f.num_results(i) != 0
            || f.resolve(object) != value
            || args.iter().filter(|&&arg| f.resolve(arg) == value).count() != 1
        {
            return None;
        }
        proof.remove.push(i);
    }
    Some(proof)
}

/// Call only on fresh bodies marked by the LLVM reader: all releases must
/// be imprecise, all ownership operations genuine ARC intrinsics and the
/// send free of ARC exception cleanups. Runtime names alone cannot prove it.
pub fn elide_forwarded_parameters(f: &mut Function, decls: &ModuleDecls) -> bool {
    let Some(proof) = prove(f, decls) else {
        return false;
    };
    for (old, arg) in proof.retained {
        f.replace_uses(old, arg);
    }
    f.blocks[f.layout[0].index()]
        .insts
        .retain(|i| !proof.remove.contains(i));
    f.resolve_all_aliases();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};

    const SOURCE: &str = r#"
decl @objc_retain(i64) -> i64 import
decl @objc_release(i64) import
decl @objc_msgSend$order:(i64, i64, i64) -> i64 import
decl @drop_owner() import
func @forward(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = call @objc_retain(v1)
  v4 = call @objc_retain(v2)
  v5 = iconst.i64 0
  v6 = call @objc_msgSend$order:(v3, v5, v4)
  call @objc_release(v4)
  call @objc_release(v3)
  return v6
}
"#;

    fn check(source: &str, change: bool) {
        let mut m = parse_module(source).unwrap();
        verify_module(&m).unwrap();
        let before = module_to_string(&m);
        let id = m.decls.func_by_name("forward").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert_eq!(elide_forwarded_parameters(f, &m.decls), change, "{source}");
        assert!(!elide_forwarded_parameters(f, &m.decls));
        verify_module(&m).unwrap();
        let after = module_to_string(&m);
        if change {
            assert!(after.contains("@objc_msgSend$order:(v1, v5, v2)"), "{after}");
            assert!(!after.contains("call @objc_retain") && !after.contains("call @objc_release"));
        } else {
            assert_eq!(before, after);
        }
    }

    #[test]
    fn forwards_borrowed_parameters() {
        check(SOURCE, true);
    }

    #[test]
    fn requires_balanced_unique_pairs_and_only_the_returned_send() {
        for input in [
            SOURCE.replace("retain(v2)", "retain(v1)"),
            SOURCE.replace("release(v4)", "release(v3)"),
            SOURCE.replace("  call @objc_release(v4)\n", ""),
            SOURCE.replace("v3, v5, v4", "v3, v5, v3"),
            SOURCE.replace("v3, v5, v4", "v3, v5, v2"),
            SOURCE.replace("iconst.i64 0", "iconst.i64 1"),
            SOURCE.replace("return v6", "return v4"),
            SOURCE.replace("  v6 =", "  call @drop_owner()\n  v6 ="),
            SOURCE.replace("  v6 =", "  store v4, v0\n  v6 ="),
            SOURCE.replace("  v6 =", "  v7 = load.i64 v0\n  v6 ="),
            SOURCE.replace("  return v6", "  call @drop_owner()\n  return v6"),
            SOURCE.replace("objc_msgSend$order:", "ordinary"),
        ] {
            check(&input, false);
        }
    }
}
