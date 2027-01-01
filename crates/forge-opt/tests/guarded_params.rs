//! A block argument inherits a nonzero test only when every incoming edge proves it.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const SEARCH: &str = r#"
func @find(i64, i64) -> i64 export {
block0(start: i64, key: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  fail = iconst.i64 -1
  brif start, block1(start), block4
block1(node: i64):
  same = icmp eq node, key
  brif same, block3, block2
block2:
  next = ushr node, one
  brif next, block1(next), block4
block3:
  brif node, block5, block4
block4:
  return fail
block5:
  return node
}
"#;

fn check(src: &str, folded: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("find").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        run_passes(&["eqprop"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let done = f.layout[f.layout.len() - 3];
        let last = *f.inst(f.terminator(done).unwrap());
        assert_eq!(matches!(last, InstData::Jump { .. }), folded, "{f}");
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&m);
        for start in [0, 1, 2, 3, 7, 32, 63, -7, -1, i64::MIN] {
            for k in [0, 1, 2, 3, 7, 8, 15, 32, 63, -1, i64::MIN] {
                let args = [Val::i64(start), Val::i64(k)];
                assert_eq!(
                    a.call("find", &args).unwrap(),
                    b.call("find", &args).unwrap(),
                    "{f} {start} {k}"
                );
            }
        }
    }
}

#[test]
fn remove_tests_already_proven_at_entry_and_on_the_backedge() {
    check(SEARCH, true);
    check(
        &SEARCH.replace(
            "brif start, block1(start), block4",
            "nil = icmp eq zero, start\n  brif nil, block4, block1(start)",
        ),
        true,
    );
    check(
        &SEARCH.replace("brif next,", "has = icmp ne next, zero\n  brif has,"),
        true,
    );
    check(
        &SEARCH.replace(
            "brif start, block1(start), block4",
            "brif start, block1(start), block1(one)",
        ),
        true,
    );
    check(
        &SEARCH.replace(
            "brif start, block1(start), block4",
            "brif start, block6, block4\nblock6:\n  jump block1(start)",
        ),
        true,
    );
}
#[test]
fn reject_unguarded_edges_and_mismatched_values() {
    for src in [
        SEARCH.replace("brif start, block1(start), block4", "jump block1(start)"),
        SEARCH.replace(
            "brif start, block1(start), block4",
            "brif start, block1(start), block1(start)",
        ),
        SEARCH.replace(
            "brif start, block1(start), block4",
            "brif start, block1(start), block1(zero)",
        ),
        SEARCH.replace(
            "brif start, block1(start), block4",
            "brif start, block4, block1(start)",
        ),
        SEARCH.replace("brif start,", "brif key,"),
        SEARCH.replace("brif start,", "notone = icmp ne start, one\n  brif notone,"),
        SEARCH.replace(
            "brif start, block1(start), block4",
            "brif start, block6, block6\nblock6:\n  jump block1(start)",
        ),
        SEARCH.replace("brif next,", "brif node,"),
        SEARCH.replace("block1(next)", "block1(zero)"),
        SEARCH.replace("brif node, block5", "brif key, block5"),
    ] {
        check(&src, false);
    }
}
