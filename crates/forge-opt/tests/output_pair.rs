use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const PROGRAM: &str = r#"
data @out local data align 8 = "ABCDEFGHIJKLMNOP"
func @write(i64,i64) -> i64 export {
block0(x:i64, sign:i64):
  p = symbol_addr @out
  max = iconst.i64 9223372036854775807
  large = icmp ugt x, max
  brif large, block1, block2
block1:
  u = iconst.i64 74
  store aligned u, p
  store aligned x, p+8
  jump block3
block2:
  inv = bnot.i64 x
  one = iconst.i64 1
  neg = iadd inv, one
  chosen = select sign, neg, x
  s = iconst.i64 31
  store aligned s, p
  store notrap chosen, p+8
  jump block3
block3:
  ty = load.i64 p
  val = load.i64 p+8
  result = bxor ty, val
  return result
}
"#;

fn run(src: &str, passes: &[&str]) -> String {
    let mut output = String::new();
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        run_passes(passes, m.bodies.iter_mut().flatten().next().unwrap(), &cx);
        verify_module(&m).unwrap();
        let text = module_to_string(&m);
        if arm {
            output = text;
        } else {
            assert_eq!(text, output);
        }
        let mut orig = Interpreter::new(&orig);
        let mut new = Interpreter::new(&m);
        for x in [0, 1, -1, 203, i64::MIN, i64::MAX] {
            for sign in [0, 1, -1] {
                let args = [Val::i64(x), Val::i64(sign)];
                let expected = orig.call("write", &args).unwrap();
                assert_eq!(new.call("write", &args).unwrap(), expected);
            }
        }
    }
    output
}

#[test]
fn complement_plus_one_is_negation() {
    let out = run(PROGRAM, &["instcombine", "dce"]);
    assert!(
        out.contains("ineg.i64") && !out.contains("bnot.i64"),
        "{out}"
    );
}

#[test]
fn preserve_only_common_facts_on_the_second_write() {
    let out = run(PROGRAM, &["merge_tails", "dce"]);
    assert_eq!(out.matches("store ").count(), 2, "{out}");
    assert_eq!(out.matches("store aligned").count(), 1, "{out}");
    assert!(
        !out.contains("store notrap") && !out.contains("brif"),
        "{out}"
    );
}

#[test]
fn avoid_moving_volatile_stores_or_crossing_observations() {
    for case in [
        "store volatile chosen, p+8",
        "old = load.i64 volatile p\n  store notrap chosen, p+8",
    ] {
        let out = run(
            &PROGRAM.replace("store notrap chosen, p+8", case),
            &["merge_tails", "dce"],
        );
        assert!(out.contains("brif") && out.contains("volatile"), "{out}");
    }
}
