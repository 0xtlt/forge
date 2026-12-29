//! Builtin memory calls with an explicit destination size.
use forge_interp::Interpreter;
use forge_ir::{Linkage, Module, parse::parse_module, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn prepare(name: &str, len: &str, cap: &str) -> Module {
    let (ty, src) = match name {
        "__memset_chk" => ("i32", "fill"),
        "__memmove_chk" => ("i64", "base"),
        _ => ("i64", "other"),
    };
    let src = format!(
        r#"
decl @{name}(i64, {ty}, i64, i64) -> i64 import
func @f(i64, i64) -> i64 export {{
  ss0 = slot 24 align 8
block0(n: i64, capacity: i64):
  base = stack_addr ss0
  one = iconst.i64 1
  dst = iadd base, one
  pos = iconst.i64 16
  other = iadd base, pos
  bytes = iconst.i64 578437695752307201
  fill = iconst.i32 511
  store bytes, base
  store bytes, other
  len = iconst.i64 {len}
  cap = iconst.i64 {cap}
  copy = call @{name}(dst, {src}, len, cap)
  actual = load.i64 base
  wrong = isub copy, dst
  result = bxor actual, wrong
  return result
}}
"#
    );
    let src = src
        .replace("len = iconst.i64 n", "len = iadd n, n")
        .replace("cap = iconst.i64 capacity", "cap = iadd capacity, capacity");
    let m = parse_module(&src).unwrap();
    verify_module(&m).unwrap();
    m
}

fn simplify(m: &mut Module, arm: bool) -> String {
    m.decls.aarch64 = arm;
    m.decls.x86_64 = !arm;
    let id = m.decls.func_by_name("f").unwrap();
    let cx = PassCtx {
        decls: &m.decls,
        level: OptLevel::O2,
        attrs: None,
    };
    run_passes(
        &["instcombine", "instcombine", "dce"],
        m.bodies[id.index()].as_mut().unwrap(),
        &cx,
    );
    verify_module(m).unwrap();
    forge_ir::print::module_to_string(m)
}

#[test]
fn expand_proven_bounds_and_preserve_the_destination() {
    for name in ["__memcpy_chk", "__memmove_chk", "__memset_chk"] {
        for arm in [true, false] {
            for cap in ["-1", "7", "8"] {
                let mut m = prepare(name, "7", cap);
                let text = simplify(&mut m, arm);
                assert!(!text.contains("call @"), "{text}");
                let result = Interpreter::new(&m)
                    .call("f", &[forge_interp::Val::i64(0); 2])
                    .unwrap();
                let expected = if name == "__memset_chk" {
                    0xffffffffffffff01u64
                } else {
                    0x0706050403020101
                };
                assert_eq!(result[0].bits as u64, expected, "{text}");
            }
        }
    }
}

#[test]
fn keep_real_checks_and_unknown_calls() {
    for name in ["__memcpy_chk", "__memmove_chk", "__memset_chk"] {
        for (len, cap) in [("n", "capacity"), ("n", "12"), ("7", "capacity")] {
            let mut m = prepare(name, len, cap);
            assert!(simplify(&mut m, true).contains("call @"));
        }
        let mut m = prepare(name, "7", "6");
        assert!(simplify(&mut m, true).contains("call @"));
        let mut m = prepare(name, "-1", "-2");
        assert!(simplify(&mut m, true).contains("call @"));
        let mut m = prepare(name, "7", "-1");
        m.decls.unwind = true;
        let id = m.decls.func_by_name(name).unwrap();
        m.decls.funcs[id.index()].nounwind = false;
        assert!(simplify(&mut m, false).contains("call @"));
        let mut m = prepare(name, "7", "8");
        m.decls.funcs[id.index()].linkage = Linkage::WeakImport;
        assert!(simplify(&mut m, false).contains("call @"));
    }
}
