//! A shared tail can choose its input without speculating either memory access.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const LOOKUP: &str = r#"
data @items local data align 8 = "ABCDEFGHIJKLMNOP"
func @lookup(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, k: i64):
  base = symbol_addr @items
  first = icmp ult a, b
  brif first, block1, block2
block1:
  addr1 = iadd base, a
  x = load.i64 addr1
  u = bxor x, k
  jump block3(u)
block2:
  addr2 = iadd base, b
  y = load.i64 addr2
  v = bxor y, k
  jump block3(v)
block3(result: i64):
  return result
}
"#;

#[test]
fn single_input_difference_after_edge_forwarding() {
    for arm in [true, false] {
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut orig = parse_module(LOOKUP).unwrap();
            orig.decls.aarch64 = arm;
            orig.decls.x86_64 = !arm;
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("lookup").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(
                &["merge_tails"],
                m.bodies[id.index()].as_mut().unwrap(),
                &cx,
            );
            verify_module(&m).unwrap();
            let body = module_to_string(&m);
            assert_eq!(body.matches("load.i64").count(), 1, "{body}");
            assert_eq!(body.matches("select ").count(), 1, "{body}");
            assert!(!body.contains("brif"), "{body}");
            let mut reference = Interpreter::new(&orig);
            let mut candidate = Interpreter::new(&m);
            for a in [0, 8, 1024, -1] {
                for b in [0, 8, 1024, -1] {
                    if !(0..=8).contains(&a) && !(0..=8).contains(&b) {
                        continue;
                    }
                    for k in [0, -1, 123] {
                        let args = [Val::i64(a), Val::i64(b), Val::i64(k)];
                        let expected = reference.call("lookup", &args).unwrap();
                        let result = candidate.call("lookup", &args).unwrap();
                        assert_eq!(result, expected, "a = {a}, b = {b}, key = {k}");
                    }
                }
            }
        }
    }
}
