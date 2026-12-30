//! Cycles of block parameters fed by one SSA value.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module};
use forge_opt::cfg_simplify::remove_trivial_params;

fn check(src: &str, expected: &[usize]) {
    let before = parse_module(src).unwrap();
    verify_module(&before).unwrap();
    let mut after = before.clone();
    let id = after.decls.func_by_name("f").unwrap();
    let f = after.bodies[id.index()].as_mut().unwrap();
    remove_trivial_params(f);
    f.resolve_all_aliases();
    let counts = f
        .layout
        .iter()
        .map(|&b| f.block_params(b).len())
        .collect::<Vec<_>>();
    assert_eq!(counts, expected, "{f}");
    verify_module(&after).unwrap();
    for x in [0, 7, -1, i64::MIN] {
        for y in [0, 12, -1, i64::MAX] {
            for n in 0..15 {
                let args = [Val::i64(x), Val::i64(y), Val::i64(n)];
                let a = Interpreter::new(&before).call(id, &args).unwrap();
                let b = Interpreter::new(&after).call(id, &args).unwrap();
                assert_eq!(a, b, "x={x} y={y} n={n}");
            }
        }
    }
}

#[test]
fn mutual_parameters_with_distinct_loop_counters() {
    // The address/value is invariant even in this multiple-entry cycle.
    let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(x: i64, y: i64, n: i64):
  one = iconst.i64 1
  brif y, block1(x, n), block2(x, n)
block1(p: i64, a: i64):
  less = isub a, one
  brif a, block2(p, less), block3(p)
block2(q: i64, b: i64):
  dec = isub b, one
  brif b, block1(q, dec), block3(q)
block3(ret: i64):
  return ret
}
"#;
    check(src, &[3, 1, 1, 0]);
    check(&src.replace("block2(x, n)", "block2(y, n)"), &[3, 2, 2, 1]);
}

#[test]
fn swaps_require_identical_seeds() {
    let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(x: i64, y: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, x, n)
block1(p: i64, q: i64, k: i64):
  next = isub k, one
  brif k, block1(q, p, next), block2
block2:
  return p
}
"#;
    check(src, &[3, 1, 0]);
    check(
        &src.replace("block1(x, x, n)", "block1(x, y, n)"),
        &[3, 3, 0],
    );
}
