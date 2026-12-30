//! Reuse a previous conditional load only along paths with unchanged memory.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const SAMPLE: &str = r#"
func @read(i64, i8, i64) -> i64 local {
block0(p: i64, data: i8, replacement: i64):
  n = iconst.i8 7
  tag = ushr data, n
  brif tag, block1, block2
block1:
  long = load.i64 aligned p
  jump block3(long)
block2:
  mask = iconst.i8 127
  lo = band data, mask
  short = uext.i64 lo
  jump block3(short)
block3(first: i64):
  prod = imul first, replacement
  brif replacement, block4, block5
block4:
  jump block5
block5:
  brif tag, block6, block7
block6:
  again = load.i64 aligned p
  jump block8(again)
block7:
  mask2 = iconst.i8 127
  lo2 = band data, mask2
  short2 = uext.i64 lo2
  jump block8(short2)
block8(second: i64):
  value = iadd prod, second
  return value
}
func @test(i64, i8, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(x: i64, flag: i8, y: i64):
  base = stack_addr ss0
  store x, base
  store y, base+8
  z = call @read(base, flag, y)
  return z
}
"#;

fn check(src: &str, merged: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("read").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        run_passes(&["ifconv"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let text = module_to_string(&m);
        assert_eq!(
            text.matches("load.i64 ").count(),
            if merged { 1 } else { 2 },
            "{text}"
        );
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&m);
        for tag in [0, 1, 7, 30, 127, -128, -99, -1] {
            for x in [0, i64::MAX, 42, -7] {
                for y in [0, -1, 23] {
                    let args = [Val::i64(x), Val::i8(tag), Val::i64(y)];
                    let first = a.call("test", &args).unwrap();
                    let second = b.call("test", &args).unwrap();
                    assert_eq!(first, second, "{x} {tag} {y}");
                }
            }
        }
    }
}

#[test]
fn keep_a_dominating_choice_across_a_read_only_join() {
    check(SAMPLE, true);
}

#[test]
fn reject_writes_volatile_loads_or_different_short_and_long_values() {
    for src in [
        SAMPLE.replace(
            "block3(first: i64):",
            "block3(first: i64):\n  store replacement, p",
        ),
        SAMPLE.replace("block4:", "block4:\n  store replacement, p"),
        SAMPLE.replace("block5:", "block5:\n  store replacement, p"),
        SAMPLE.replace("again = load.i64 aligned p", "again = load.i64 aligned p+8"),
        SAMPLE.replace("mask2 = iconst.i8 127", "mask2 = iconst.i8 121"),
        SAMPLE.replace("load.i64 aligned", "load.i64 volatile"),
        SAMPLE.replace("brif tag, block6", "brif data, block6"),
        SAMPLE.replace("block6:\n", "block6:\n  store replacement, p\n"),
    ] {
        check(&src, false);
    }
}
