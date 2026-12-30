//! A tag bit already tested by a guard need not be masked on its clear arm.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const TAG: &str = r#"
func @tag(i8, i8) -> i8 export {
block0(x: i8, y: i8):
  seven = iconst.i8 7
  top = ushr x, seven
  brif top, block3, block1
block1:
  brif y, block2, block4
block2:
  mask = iconst.i8 127
  z = band x, mask
  return z
block3:
  return y
block4:
  return x
}
"#;

fn check(src: &str, folded: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            let id = m.decls.func_by_name("tag").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(
                &["eqprop", "dce"],
                m.bodies[id.index()].as_mut().unwrap(),
                &cx,
            );
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let bands = f
                .layout_insts()
                .filter(|&(b, i)| {
                    Some(b) != f.entry_block()
                        && matches!(
                            f.inst(i),
                            InstData::Binary {
                                op: BinaryOp::Band,
                                ..
                            }
                        )
                })
                .count();
            assert_eq!(bands == 0, folded, "{f}");
            let mut a = Interpreter::new(&orig);
            let mut b = Interpreter::new(&m);
            for x in 0..=255 {
                for y in [0, 1, 128, 255] {
                    let args = [Val::i8(x as i8), Val::i8(y as i8)];
                    assert_eq!(a.call("tag", &args).unwrap(), b.call("tag", &args).unwrap());
                }
            }
        }
    }
}

#[test]
fn remove_the_low_mask_only_below_a_sufficient_unsigned_bound() {
    check(TAG, true);
    check(
        &TAG.replace("7\n  top = ushr x, seven", "128\n  top = band x, seven"),
        true,
    );
    check(
        &TAG.replace("7\n  top = ushr x, seven", "130\n  top = band seven, x")
            .replace("127", "125"),
        true,
    );
    check(&TAG.replace("band x, mask", "band mask, x"), true);
    check(
        &TAG.replace("7\n  top = ushr x, seven", "128\n  top = icmp uge x, seven"),
        true,
    );
    check(
        &TAG.replace("7\n  top = ushr x, seven", "127\n  top = icmp ult seven, x"),
        true,
    );
}

#[test]
fn keep_other_paths_values_and_sparse_masks() {
    for s in [
        TAG.replace("band x, mask", "band y, mask"),
        TAG.replace("127", "63"),
        TAG.replace("7\n  top = ushr x, seven", "64\n  top = band x, seven"),
        TAG.replace("7\n  top = ushr x, seven", "128\n  top = band x, seven")
            .replace("127", "125"),
        TAG.replace("127", "125"),
        TAG.replace("block3, block1", "block1, block3"),
        TAG.replace("block3, block1", "block1, block1"),
        TAG.replace("block3, block1", "block2, block1"),
        TAG.replace("7\n  top = ushr x, seven", "129\n  top = icmp uge x, seven"),
        TAG.replace("7\n  top = ushr x, seven", "127\n  top = icmp sgt x, seven"),
    ] {
        check(&s, false);
    }
}
