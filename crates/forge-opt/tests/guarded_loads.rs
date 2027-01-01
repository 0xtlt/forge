//! After a guard is threaded, the join may reload its tested value.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const SAMPLE: &str = r#"
func @read(i64, i64, i64) -> i64 local {
block0(p: i64, x: i64, y: i64):
  old = load.i64 aligned p+8
  cond = icmp ne x, old
  brif cond, block3, block1
block1:
  w = load.i64 aligned p
  jump block2
block2:
  cmp = icmp eq y, w
  brif cmp, block3, block4
block3:
  k = iconst.i64 10
  again = load.i64 aligned p+8
  sum = iadd again, k
  return sum
block4:
  return y
}
func @test(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(a: i64, b: i64, x: i64, y: i64):
  p = stack_addr ss0
  store a, p
  store b, p+8
  z = call @read(p, x, y)
  return z
}
"#;

fn check(text: &str, merged: bool, execute: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(text).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            let id = m.decls.func_by_name("read").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(
                &["jump_thread"],
                m.bodies[id.index()].as_mut().unwrap(),
                &cx,
            );
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let count = f
                .layout_insts()
                .filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. }))
                .count();
            let loads = orig
                .body(id)
                .unwrap()
                .layout_insts()
                .filter(|&(_, i)| matches!(orig.body(id).unwrap().inst(i), InstData::Load { .. }))
                .count();
            assert_eq!(
                count + usize::from(merged),
                loads,
                "{}",
                forge_ir::print::module_to_string(&m)
            );
            if execute {
                let mut a = Interpreter::new(&orig);
                let mut b = Interpreter::new(&m);
                let values = [i64::MIN, -9, 0, 7, 42, i64::MAX];
                for u in values {
                    for v in values {
                        for x in values {
                            for y in values {
                                let args = [u, v, x, y].map(Val::i64);
                                assert_eq!(
                                    a.call("test", &args).unwrap(),
                                    b.call("test", &args).unwrap()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_join_observes_the_same_word_on_every_path() {
    check(SAMPLE, true, true);
    check(
        &SAMPLE.replace("block3, block1", "block1, block3"),
        true,
        true,
    );
    check(
        &SAMPLE.replace("icmp ne x, old", "icmp ne old, x"),
        true,
        true,
    );
}

#[test]
fn writes_and_barriers_break_the_fact() {
    for loc in ["cond = ", "w = ", "cmp = ", "again = "] {
        let insert = |s: &str| SAMPLE.replace(loc, &format!("{s}\n  {loc}"));
        check(&insert("store y, p+8"), false, true);
        check(&insert("tmp = atomic_load.i64 acquire p"), false, false);
        check(&insert("tmp = load.i64 volatile p"), false, false);
        check(
            &format!("decl @touch(i64) import\n{}", insert("call @touch(p)")),
            false,
            false,
        );
    }
    for text in [
        SAMPLE.replace("load.i64 aligned p+8", "load.i64 volatile p+8"),
        SAMPLE.replace("again = load.i64 aligned p+8", "again = load.i64 aligned p"),
        SAMPLE.replace("again = load.i64 aligned p+8", "again = load.i64 p+8"),
        SAMPLE.replace(
            "again = load.i64 aligned p+8",
            "narrow = load.i32 aligned p+8\n  again = uext.i64 narrow",
        ),
        SAMPLE.replace("  old =", "  brif x, block3, block5\nblock5:\n  old ="),
        SAMPLE.replace("  old =", "  brif x, block1, block5\nblock5:\n  old ="),
    ] {
        check(&text, false, false);
    }
}
