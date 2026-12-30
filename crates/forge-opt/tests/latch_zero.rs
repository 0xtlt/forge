//! Test a decremented induction variable directly on the continuing edge.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const LOOP: &str = r#"
func @step(i32) -> i32 export {
block0(start: i32):
  zero = iconst.i32 0
  jump block1(start, zero)
block1(n: i32, sum: i32):
  one = iconst.i32 1
  minus = iconst.i32 -1
  total = iadd sum, n
  next = iadd n, minus
  again = icmp ne n, one
  brif again, block1(next, total), block2(total)
block2(out: i32):
  return out
}
"#;

fn test(src: &str, folded: bool, k: i64) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            let id = m.decls.func_by_name("step").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(
                &["countdown", "dce"],
                m.bodies[id.index()].as_mut().unwrap(),
                &cx,
            );
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            assert_eq!(
                f.layout_insts()
                    .all(|(_, i)| !matches!(f.inst(i), InstData::Icmp { .. })),
                folded,
                "{f}"
            );
            if folded {
                let mut a = Interpreter::new(&orig);
                let mut b = Interpreter::new(&m);
                for n in 1..=31 {
                    let start = k.wrapping_mul(n);
                    let args = [if src.contains("step(i64)") {
                        Val::i64(start)
                    } else {
                        Val::i32(start as i32)
                    }];
                    assert_eq!(
                        a.call("step", &args).unwrap(),
                        b.call("step", &args).unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn branches_on_the_updated_value() {
    test(LOOP, true, 1);
    test(
        &LOOP.replace("ne n, one", "eq one, n").replace(
            "again, block1(next, total), block2(total)",
            "again, block2(total), block1(next, total)",
        ),
        true,
        1,
    );
    test(&LOOP.replace("iadd n, minus", "isub n, one"), true, 1);
    test(
        &LOOP
            .replace("iadd n, minus", "iadd minus, n")
            .replace("i32 1", "i32 7")
            .replace("i32 -1", "i32 -7"),
        true,
        7,
    );
}

#[test]
fn preserves_other_comparisons_and_steps() {
    for text in [
        LOOP.replace("ne n, one", "ugt n, one"),
        LOOP.replace("i32 -1", "i32 -2"),
        LOOP.replace("iadd n, minus", "isub one, n"),
        LOOP.replace("ne n, one", "ne n, sum"),
        LOOP.replace("block1(next, total)", "block1(total, next)"),
        LOOP.replace("  brif again", "  taken = uext.i32 again\n  brif again")
            .replace("block2(total)", "block2(taken)"),
    ] {
        test(&text, false, 1);
    }
}

#[test]
fn signed_steps_including_the_most_negative_wrap_at_the_original_width() {
    for step in [i64::MIN, i32::MIN as i64, -7, 7, i32::MAX as i64, i64::MAX] {
        let ir = LOOP
            .replace("i32", "i64")
            .replace("i64 1", &format!("i64 {step}"))
            .replace("i64 -1", &format!("i64 {}", step.wrapping_neg()));
        test(&ir, true, step);
        if let Ok(k) = i32::try_from(step) {
            let ir = LOOP
                .replace("i32 1", &format!("i32 {k}"))
                .replace("i32 -1", &format!("i32 {}", k.wrapping_neg()));
            test(&ir, true, step);
        }
    }
}
