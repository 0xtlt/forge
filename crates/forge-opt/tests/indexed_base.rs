//! Large fields in a table whose index changes every iteration.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const WALK: &str = r#"
func @walk(i64, i64, i32) -> i32 local {
block0(base: i64, end: i64, init: i32):
  zero = iconst.i64 0
  brif end, block1(zero, init), block2(init)
block1(index: i64, sum: i32):
  two = iconst.i64 2
  scaled = ishl index, two
  p = iadd base, scaled
  store aligned sum, p+65536
  val = load.i32 aligned p+65536
  one = iconst.i64 1
  next = iadd index, one
  add = iadd sum, val
  more = icmp ult next, end
  brif more, block1(next, add), block2(add)
block2(answer: i32):
  return answer
}
func @run(i64, i32) -> i32 export {
  ss0 = slot 131072 align 8
block0(end: i64, init: i32):
  start = stack_addr ss0
  result = call @walk(start, end, init)
  return result
}
"#;

fn test(src: &str, level: OptLevel, arm: bool, moved: bool) {
    let mut orig = parse_module(src).unwrap();
    orig.decls.aarch64 = arm;
    orig.decls.x86_64 = !arm;
    verify_module(&orig).unwrap();
    let mut m = orig.clone();
    let id = m.decls.func_by_name("walk").unwrap();
    let cx = PassCtx {
        decls: &m.decls,
        level,
        attrs: None,
    };
    run_passes(&["addr_sink"], m.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&m).unwrap();
    let f = m.body(id).unwrap();
    for (_, i) in f.layout_insts() {
        if let InstData::Load { offset, .. } | InstData::Store { offset, .. } = *f.inst(i) {
            assert_eq!(offset == 0, moved, "{f}");
        }
    }
    if moved {
        let block = f.entry_block().unwrap();
        assert_eq!(
            f.block_insts(block)
                .iter()
                .filter(|&&i| matches!(
                    f.inst(i),
                    InstData::Binary {
                        op: BinaryOp::Iadd,
                        ..
                    }
                ))
                .count(),
            1,
            "{f}"
        );
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&m);
        for n in [0, 1, 3, 7, 17, 128] {
            for x in [0, 1, 0x7fff_ffff, -3] {
                let args = [Val::i64(n), Val::i32(x)];
                assert_eq!(a.call("run", &args).unwrap(), b.call("run", &args).unwrap());
            }
        }
    }
}

#[test]
fn fold_the_fixed_part_into_one_loop_invariant_base() {
    for level in [OptLevel::O2, OptLevel::O3] {
        test(WALK, level, true, true);
        test(
            &WALK.replace("iadd base, scaled", "iadd scaled, base"),
            level,
            true,
            true,
        );
        test(
            &WALK
                .replace("store aligned", "store volatile")
                .replace("load.i32 aligned", "load.i32 volatile"),
            level,
            true,
            true,
        );
    }
}

#[test]
fn leave_shared_addresses_and_cheap_displacements_alone() {
    test(WALK, OptLevel::O2, false, false);
    test(WALK, OptLevel::O1, true, false);
    for text in [
        WALK.replace("65536", "4096"),
        WALK.replacen("65536", "32768", 1),
        WALK.replace("iconst.i64 2", "iconst.i64 1"),
        WALK.replace("one =", "other = iadd p, index\n  one ="),
        WALK.replace(
            "p = iadd base, scaled",
            "changed = iadd base, index\n  p = iadd changed, scaled",
        ),
    ] {
        test(&text, OptLevel::O3, true, false);
    }
}
