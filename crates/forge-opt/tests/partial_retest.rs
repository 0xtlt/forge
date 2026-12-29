use forge_interp::{Interpreter, Val};
use forge_ir::{InstData, parse::parse_module, verify::verify_module};
use forge_opt::thread::dup_correlated_join;

const SAMPLE: &str = r#"
func @test(i64,i64,i64,i64) -> i64 export {
block0(tag:i64, x:i64, y:i64, z:i64):
  brif tag, block1, block2
block1:
  brif x, block4, block3
block2:
  brif y, block4, block3
block3:
  brif z, block4, block7
block4:
  k = iconst.i64 3
  brif tag, block5, block6
block5:
  a = iadd x, k
  return a
block6:
  b = isub y, k
  return b
block7:
  return z
}
"#;

fn expect(src: &str, bypass: bool) {
    for arm in [true, false] {
        let mut before = parse_module(src).unwrap();
        before.decls.aarch64 = arm;
        before.decls.x86_64 = !arm;
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = after.decls.func_by_name("test").unwrap();
        let f = after.bodies[id.index()].as_mut().unwrap();
        assert_eq!(dup_correlated_join(f), bypass);
        verify_module(&after).unwrap();
        let f = after.body(id).unwrap();
        if bypass {
            let original = &before.body(id).unwrap().layout;
            for (src, dest) in [(1, 5), (2, 6)] {
                let InstData::Brif { then_dest, .. } = f.inst(f.terminator(original[src]).unwrap())
                else {
                    panic!()
                };
                assert_eq!(then_dest.block, original[dest]);
            }
        }
        let mut a = Interpreter::new(&before);
        let mut b = Interpreter::new(&after);
        for tag in [0, 1, -1, 2] {
            for x in [0, 1, 7, i64::MAX] {
                for y in [0, 1, -3, i64::MIN] {
                    for z in [0, 11] {
                        let args = [tag, x, y, z].map(Val::i64);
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

#[test]
fn bypass_only_predecessors_with_a_known_outcome() {
    expect(SAMPLE, true);
    expect(&SAMPLE.replace("iconst.i64 3", "iadd x, y"), false);
    expect(&SAMPLE.replace("brif tag, block5", "brif x, block5"), false);
    expect(
        &SAMPLE.replace("block4:\n", "block4:\n  fence acquire\n"),
        false,
    );
    expect(
        &SAMPLE
            .replace("block4, block", "block4(x), block")
            .replace("block4:\n", "block4(inp:i64):\n")
            .replace("iadd x", "iadd inp"),
        false,
    );
}
