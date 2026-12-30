//! A value can supply its own nonzero case only when the condition proves
//! that the value is zero on the replacement path.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn check(width: u32, op: &str, swapped: bool, pred: &str, arms: &str, fold: bool) {
    let cast = if width == 64 {
        "x = band a, a\ny = band b, b".to_owned()
    } else {
        format!("x = trunc.i{width} a\ny = trunc.i{width} b")
    };
    let extend = if width == 64 {
        "return result".to_owned()
    } else {
        "wide = uext.i64 result\nreturn wide".to_owned()
    };
    let condition = if pred.is_empty() { "x" } else { "cond" };
    let operands = if swapped {
        "fallback, x"
    } else {
        "x, fallback"
    };
    let text = format!(
        r#"
func @test(i64, i64) -> i64 export {{
block0(a:i64,b:i64):
  {cast}
  zero = iconst.i{width} 0
  {pred}
  fallback = select {condition}, {arms}
  result = {op} {operands}
  {extend}
}}
"#
    );
    for arm in [true, false] {
        let mut orig = parse_module(&text).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("test").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        run_passes(&["instcombine", "dce"], f, &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        if fold {
            assert!(
                !f.layout_insts().any(|(_, i)| matches!(
                    *f.inst(i),
                    InstData::Binary {
                        op: BinaryOp::Iadd | BinaryOp::Bor | BinaryOp::Bxor,
                        ..
                    }
                )),
                "{text}\n{f}"
            );
        }
        let (mut before, mut after) = (Interpreter::new(&orig), Interpreter::new(&m));
        for x in (0..256).chain([i64::MAX, i64::MIN, 256, 1 << 32, -1, -64]) {
            for y in [0, 15, -1, 1234567] {
                let args = [Val::i64(x), Val::i64(y)];
                assert_eq!(
                    before.call("test", &args).unwrap(),
                    after.call("test", &args).unwrap(),
                    "{f} {x} {y}"
                );
            }
        }
    }
}

#[test]
fn keep_the_input_or_replace_zero() {
    for width in [8, 16, 32, 64] {
        for op in ["iadd", "bor", "bxor"] {
            for swapped in [true, false] {
                check(width, op, swapped, "", "zero, y", true);
                check(
                    width,
                    op,
                    swapped,
                    "cond = icmp eq x, zero",
                    "y, zero",
                    true,
                );
                check(
                    width,
                    op,
                    swapped,
                    "cond = icmp ne zero, x",
                    "zero, y",
                    true,
                );
            }
        }
    }
}

#[test]
fn a_different_value_test_polarity_or_operator_does_not_prove_the_identity() {
    check(
        32,
        "iadd",
        false,
        "cond = icmp eq y, zero",
        "y, zero",
        false,
    );
    check(
        32,
        "iadd",
        true,
        "cond = icmp slt x, zero",
        "zero, y",
        false,
    );
    check(32, "bor", false, "", "y, zero", false);
    check(32, "isub", false, "", "zero, y", false);
    check(32, "imul", false, "", "zero, y", false);
    check(64, "bxor", true, "cond = icmp eq x, zero", "zero, y", false);
}
