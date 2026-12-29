//! Route the result of a short-circuit comparison without materializing its inverse.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const SAMPLE: &str = r#"
func @test(i8, i8, i8) -> i8 export {
block0(a: i8, b: i8, c: i8):
  one = iconst.i8 1
  before = icmp ult a, b
  brif before, block3(before), block1
block1:
  equal = icmp eq a, b
  brif equal, block2, block3(before)
block2:
  other = icmp ult c, a
  jump block3(other)
block3(value: i8):
  inv = bxor value, one
  brif inv, block4(a), block5(b)
block4(high: i8):
  return high
block5(low: i8):
  v = iadd low, c
  return v
}
"#;

fn check(text: &str, folded: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(text).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            let id = m.decls.func_by_name("test").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(
                &["jump_thread", "cfg_simplify", "dce"],
                m.bodies[id.index()].as_mut().unwrap(),
                &cx,
            );
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let has_flip = f.layout_insts().any(|(_, i)| {
                matches!(
                    f.inst(i),
                    InstData::Binary {
                        op: BinaryOp::Bxor,
                        ..
                    }
                )
            });
            let ir = forge_ir::print::module_to_string(&m);
            assert_eq!(has_flip, !folded, "{ir}");
            if folded {
                let tests = f
                    .layout_insts()
                    .filter(|&(_, i)| matches!(f.inst(i), InstData::Brif { .. }))
                    .count();
                assert!(tests <= 3, "{ir}");
            }
            let mut before = Interpreter::new(&orig);
            let mut after = Interpreter::new(&m);
            for a in -128..=127 {
                for b in [-128, -1, 0, 1, 2, 127] {
                    for c in [-1, 0, 1, 2, 127] {
                        let args = [a, b, c].map(Val::i8);
                        assert_eq!(
                            before.call("test", &args).unwrap(),
                            after.call("test", &args).unwrap(),
                            "{a} {b} {c}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn branch_on_the_incoming_comparisons() {
    check(SAMPLE, true);
    check(&SAMPLE.replace("bxor value, one", "bxor one, value"), true);
    check(
        &SAMPLE.replace("block3(before), block1", "block1, block3(before)"),
        true,
    );
}

#[test]
fn arbitrary_bytes_and_other_consumers_keep_the_xor() {
    for s in [
        SAMPLE.replace("jump block3(other)", "jump block3(c)"),
        SAMPLE.replace("iconst.i8 1", "iconst.i8 2"),
        SAMPLE.replace("block4(a)", "block4(inv)"),
        SAMPLE.replace("other = icmp ult c, a", "other = iadd c, a"),
    ] {
        check(&s, false);
    }
}

#[test]
fn adjacent_joins_use_the_original_incoming_edges() {
    let chained = SAMPLE.replace(
        "brif inv, block4(a), block5(b)",
        "brif inv, block6(c), block4(before)\nblock6(raw: i8):\n  flipped = bxor raw, one\n  brif flipped, block4(a), block5(b)",
    );
    check(&chained, false);
}
