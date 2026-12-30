//! Unsigned ranges tested after narrowing an offset from a small alphabet.
use forge_interp::{Interpreter, Val};
use forge_ir::{IntCC, parse::parse_module, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn check(src: &str, wide: bool, narrows: bool) {
    let before = parse_module(src).unwrap();
    verify_module(&before).unwrap();
    let mut after = before.clone();
    let id = after.decls.func_by_name("range").unwrap();
    let cx = PassCtx {
        decls: &after.decls,
        level: OptLevel::O2,
        attrs: None,
    };
    run_passes(
        &["instcombine", "dce"],
        after.bodies[id.index()].as_mut().unwrap(),
        &cx,
    );
    verify_module(&after).unwrap();
    let code = forge_ir::print::module_to_string(&after);
    assert_eq!(code.contains("trunc.i8"), narrows, "{code}");
    let mut a = Interpreter::new(&before);
    let mut b = Interpreter::new(&after);
    let limit = if wide { 1024 } else { 256 };
    for x in 0..limit {
        let v = if wide { Val::i16(x) } else { Val::i8(x as i8) };
        let expected = a.call(id, &[v]).unwrap();
        let actual = b.call(id, &[v]).unwrap();
        assert_eq!(expected, actual, "x={x}\n{src}\n{code}");
    }
}

const DIGIT: &str = r#"
func @range(i8) -> i8 export {
block0(x: i8):
  wide = uext.i32 x
  base = iconst.i32 -48
  sub = iadd wide, base
  byte = trunc.i8 sub
  digit = uext.i32 byte
  limit = iconst.i32 9
  yes = icmp sgt digit, limit
  return yes
}
"#;

#[test]
fn narrow_subtraction_can_be_compared_at_original_width() {
    for cc in IntCC::ALL {
        let src = DIGIT.replace("sgt", cc.name());
        check(&src, false, false);
        check(&src.replace("digit, limit", "limit, digit"), false, false);
    }
    check(
        &DIGIT.replace("-48", "48").replace("iadd", "isub"),
        false,
        false,
    );
}

#[test]
fn keep_wrapping_ranges_and_wider_inputs() {
    check(&DIGIT.replace("i32 9", "i32 208"), false, true);
    check(&DIGIT.replace("i32 -48", "i32 48"), false, true);
    let wide = DIGIT
        .replace("@range(i8)", "@range(i16)")
        .replace("x: i8", "x: i16");
    check(&wide, true, true);
}
