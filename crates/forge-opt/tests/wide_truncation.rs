//! Truncation makes a wide constant expression representable in one instruction.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn reduce(text: &str, arm: bool) -> (Module, Module) {
    let mut orig = parse_module(text).unwrap();
    orig.decls.aarch64 = arm;
    orig.decls.x86_64 = !arm;
    verify_module(&orig).unwrap();
    let mut m = orig.clone();
    let id = m.decls.func_by_name("parts").unwrap();
    let cx = PassCtx {
        decls: &m.decls,
        level: OptLevel::O2,
        attrs: None,
    };
    run_passes(
        &["instcombine", "dce"],
        m.bodies[id.index()].as_mut().unwrap(),
        &cx,
    );
    verify_module(&m).unwrap();
    (orig, m)
}

const SOURCE: &str = r#"
func @parts(i64) -> i64 export {
block0(x: i64):
  a = iconst.i64 -9223372036854775807
  b = iconst.i64 -83
  left = uext.i128 a
  right = uext.i128 b
  value = imul left, right
  shift = iconst.i128 64
  top = ushr value, shift
  hi = trunc.i64 top
  lo = trunc.i64 value
  mixed = bxor hi, x
  result = bxor mixed, lo
  return result
}
"#;

#[test]
fn fold_high_and_low_parts_of_wide_constant_arithmetic() {
    for arm in [true, false] {
        for operation in ["imul", "iadd", "isub", "bor", "band", "bxor"] {
            for shift in [4, 32, 63, 64, 65, 123, 127] {
                let src = SOURCE
                    .replace("imul", operation)
                    .replace("i128 64", &format!("i128 {shift}"));
                let (orig, m) = reduce(&src, arm);
                let f = m.body(m.decls.func_by_name("parts").unwrap()).unwrap();
                assert!(
                    !f.layout_insts()
                        .any(|(_, i)| f.inst_results(i).any(|v| f.value_type(v) == Type::I128)),
                    "{f}"
                );
                let mut original = Interpreter::new(&orig);
                let mut simplified = Interpreter::new(&m);
                for x in [i64::MAX, i64::MIN, 0, -1, 42] {
                    let args = [Val::i64(x)];
                    assert_eq!(
                        original.call("parts", &args).unwrap(),
                        simplified.call("parts", &args).unwrap(),
                        "{f}"
                    );
                }
            }
        }
    }
}

#[test]
fn keep_dynamic_values_and_trapping_arithmetic() {
    for arm in [true, false] {
        let (orig, m) = reduce(&SOURCE.replace("uext.i128 b", "uext.i128 x"), arm);
        for x in [-1, 0, 1, 7, i64::MAX, i64::MIN] {
            let args = [Val::i64(x)];
            assert_eq!(
                Interpreter::new(&orig).call("parts", &args).unwrap(),
                Interpreter::new(&m).call("parts", &args).unwrap()
            );
        }
        let (_, m) = reduce(&SOURCE.replace("imul", "udiv").replace("-83", "0"), arm);
        let f = m.body(m.decls.func_by_name("parts").unwrap()).unwrap();
        assert!(
            f.layout_insts().any(|(_, i)| matches!(
                f.inst(i),
                InstData::Binary {
                    op: BinaryOp::Udiv,
                    ..
                }
            )),
            "{f}"
        );
    }
}
