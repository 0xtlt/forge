//! Bounded scans of equal adjacent bytes in a local array.

use forge_interp::{Interpreter, Val};
use forge_ir::{Module, parse::parse_module, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn scan() -> String {
    let bytes = (0..96)
        .map(|i| match i {
            0..50 => 0xff,
            50..55 => 1,
            55..57 => 2,
            57..67 => 0,
            67..78 => 128,
            _ => (i * 3) & 255,
        })
        .map(|i| format!("\\{i:02x}"))
        .collect::<String>();
    format!(
        r#"
data @bytes local data align 1 = "{bytes}"
func @scan(i32) -> i32 export {{
block0(i: i32):
  a = symbol_addr @bytes
  first = uext.i64 i
  from = iadd a, first
  length = iconst.i64 96
  one = iconst.i32 1
  jump block1(one)
block1(k: i32):
  end = iadd i, k
  u = uext.i64 end
  within = icmp ult u, length
  brif within, block2, block5
block2:
  max = iconst.i32 19
  room = icmp ult k, max
  brif room, block3, block5
block3:
  byte = load.i8 from
  addr = iadd a, u
  next = load.i8 addr
  same = icmp eq byte, next
  brif same, block4, block5
block4:
  more = iadd k, one
  jump block1(more)
block5:
  result = iadd end, k
  return result
}}
"#
    )
}

fn transform(src: &str, arm: bool) -> (Module, Module, bool) {
    let orig = parse_module(src).unwrap();
    verify_module(&orig).unwrap();
    let mut m = orig.clone();
    m.decls.aarch64 = arm;
    m.decls.x86_64 = !arm;
    let id = m.decls.func_by_name("scan").unwrap();
    let cx = PassCtx {
        decls: &m.decls,
        level: OptLevel::O2,
        attrs: None,
    };
    run_passes(&["loop_idiom"], m.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&m).unwrap();
    let packed = forge_ir::print::module_to_string(&m).contains("load.i64");
    (orig, m, packed)
}

#[test]
fn compare_every_start_including_tails_and_capped_runs() {
    for arm in [true, false] {
        for max in [8, 9, 19, 80, 255] {
            let code = scan().replace("iconst.i32 19", &format!("iconst.i32 {max}"));
            let (orig, m, packed) = transform(&code, arm);
            assert!(packed);
            let mut reference = Interpreter::new(&orig);
            let mut optimized = Interpreter::new(&m);
            for start in 0..96 {
                let args = [Val::i32(start)];
                let a = reference.call("scan", &args).unwrap();
                let b = optimized.call("scan", &args).unwrap();
                assert_eq!(a, b, "start {start}, cap {max}");
            }
        }
    }
}

#[test]
fn no_speculative_word_outside_the_array_or_across_observable_accesses() {
    let code = scan();
    for invalid in [
        code.replace("local data", "export data"),
        code.replace("load.i8 addr", "load.i8 volatile addr"),
        code.replace("load.i8 from", "load.i8 volatile from"),
        code.replace("iadd i, k", "isub i, k"),
        code.replace("iconst.i64 96", "iconst.i64 97"),
        code.replace("iconst.i32 19", "iconst.i32 7"),
        code.replace("icmp ult k", "icmp ule k"),
        code.replace("iconst.i32 1\n", "iconst.i32 2\n"),
        code.replace("icmp eq byte", "icmp ne byte"),
        code.replace("load.i8 addr", "load.i8 addr+1"),
        code.replace("iadd a, u", "iadd from, u"),
        code.replace("  next =", "  store byte, addr\n  next ="),
        code.replace("  result =", "  escaped = trunc.i32 u\n  result ="),
    ] {
        assert!(!transform(&invalid, true).2, "{invalid}");
    }
}

#[test]
fn operand_canonicalization_does_not_hide_the_two_bounds() {
    let code = scan()
        .replace("icmp ult u, length", "icmp ugt length, u")
        .replace("icmp ult k, max", "icmp ugt max, k")
        .replace("icmp eq byte, next", "icmp eq next, byte")
        .replace("iadd k, one", "iadd one, k");
    let (orig, m, packed) = transform(&code, true);
    assert!(packed);
    let mut reference = Interpreter::new(&orig);
    let mut optimized = Interpreter::new(&m);
    for start in 0..96 {
        let args = [Val::i32(start)];
        assert_eq!(
            reference.call("scan", &args).unwrap(),
            optimized.call("scan", &args).unwrap()
        );
    }
}
