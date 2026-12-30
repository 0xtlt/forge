//! A hardware prefetch is a useful hint even though it has no observable
//! memory access. It cannot change the value of an earlier load.

use forge_interp::{Interpreter, Val};
use forge_opt::{OptLevel, optimize_module};

#[test]
fn prefetch_preserves_load_facts_without_removing_the_hint() {
    for name in [
        "__forge_a64_prefetch",
        "__forge_x86_prefetch",
        "foreign_hint",
    ] {
        let src = format!(
            r#"
data @x export data align 8 = "\07\00\00\00\00\00\00\00"
decl @{name}(i64, i32, i32, i32) import
func @f(i64) -> i64 export {{
block0(p: i64):
  z = iconst.i32 0
  one = iconst.i32 1
  ptr = symbol_addr @x
  a = load.i64 ptr
  call @{name}(p, z, one, one)
  b = load.i64 ptr
  r = iadd a, b
  return r
}}
"#
        );
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        optimize_module(&mut m, OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
        let ir = forge_ir::print::module_to_string(&m);
        assert_eq!(ir.matches(&format!("call @{name}(")).count(), 1, "{ir}");
        if name == "foreign_hint" {
            assert_eq!(ir.matches("load.i64").count(), 2, "{ir}");
        } else {
            assert_eq!(ir.matches("load.i64").count(), 1, "{ir}");
            let answer = Interpreter::new(&m)
                .call("f", &[Val::u64(u64::MAX)])
                .unwrap();
            assert_eq!(answer[0], Val::i64(14));
        }
    }
}

#[test]
fn hints_do_not_block_loop_promotion_or_move_out_of_the_loop() {
    for name in [
        "__forge_a64_prefetch",
        "__forge_x86_prefetch",
        "foreign_hint",
    ] {
        let src = format!(
            r#"
decl @{name}(i64,i32,i32,i32) import nounwind
func @sum(i64,i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(n:i64, p:i64):
  ptr = stack_addr ss0
  z = iconst.i32 0
  hint = iconst.i32 1
  zero = iconst.i64 0
  one = iconst.i64 1
  store aligned zero, ptr
  jump block1(zero)
block1(i:i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  a = load.i64 aligned ptr
  call @{name}(p, z, hint, hint)
  b = iadd i, a
  store aligned b, ptr
  next = iadd i, one
  jump block1(next)
block3:
  out = load.i64 aligned ptr
  return out
}}
"#
        );
        let mut orig = forge_ir::parse::parse_module(&src).unwrap();
        orig.decls.aarch64 = name.contains("a64");
        orig.decls.x86_64 = !orig.decls.aarch64;
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = forge_opt::PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let changed = forge_opt::promote::run(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let ir = forge_ir::print::module_to_string(&m);
        assert_eq!(changed, name != "foreign_hint", "{ir}");
        assert_eq!(ir.matches(&format!("call @{name}(")).count(), 1, "{ir}");
        let body = ir
            .split("block2:")
            .nth(1)
            .unwrap()
            .split("jump")
            .next()
            .unwrap();
        assert!(body.contains("call @"), "{ir}");
        if name != "foreign_hint" {
            assert!(!body.contains("load.i64"), "{ir}");
            for n in [0, 1, 2, 17, 77] {
                let args = [Val::u64(n), Val::u64(u64::MAX)];
                let reference = Interpreter::new(&orig).call("sum", &args).unwrap();
                assert_eq!(Interpreter::new(&m).call("sum", &args).unwrap(), reference);
            }
        }
    }
}
