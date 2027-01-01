use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const PROGRAM: &str = r#"
func @guard(i32,i32,i32) -> i32 export {
block0(a:i32, b:i32, c:i32):
  three = iconst.i32 3
  p = icmp uge a, three
  px = uext.i32 p
  q = icmp ule b, c
  qx = uext.i32 q
  test = band px, qx
  brif test, block1, block2
block1:
  return a
block2:
  return b
}
"#;

#[test]
fn keep_promoted_conditions_narrow_until_they_are_consumed() {
    for arm in [true, false] {
        for op in ["band", "bor", "bxor"] {
            for escape in [false, true] {
                let mut src = PROGRAM.replace("band", op);
                if escape {
                    src = src.replace("return a", "return px");
                }
                let mut original = parse_module(&src).unwrap();
                original.decls.aarch64 = arm;
                original.decls.x86_64 = !arm;
                verify_module(&original).unwrap();
                let mut m = original.clone();
                let cx = PassCtx {
                    decls: &m.decls,
                    level: OptLevel::O2,
                    attrs: None,
                };
                run_passes(&["instcombine", "dce"], m.bodies[0].as_mut().unwrap(), &cx);
                verify_module(&m).unwrap();
                let ir = module_to_string(&m);
                assert_eq!(ir.contains("uext.i32"), escape, "{ir}");
                let mut r = Interpreter::new(&original);
                let mut s = Interpreter::new(&m);
                for a in [0, 1, 2, 3, 4, -1, i32::MIN] {
                    for b in [0, 1, 2, 3, 4, -1, i32::MIN] {
                        for c in [0, 3, -1, i32::MIN] {
                            let args = [Val::i32(a), Val::i32(b), Val::i32(c)];
                            assert_eq!(
                                r.call("guard", &args).unwrap(),
                                s.call("guard", &args).unwrap()
                            );
                        }
                    }
                }
            }
        }
    }
}
