//! Promote a value loaded through a choice of two stack addresses.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const MIN: &str = r#"
func @min(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64):
  x = stack_addr ss0
  y = stack_addr ss1
  store aligned a, x
  store aligned b, y
  c = icmp ult a, b
  brif c, block1(x), block1(y)
block1(chosen: i64):
  result = load.i64 aligned chosen
  return result
}
"#;

fn check(src: &str, promoted: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("min").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        run_passes(&["sroa", "cfg_simplify", "ifconv", "dce"], f, &cx);
        verify_module(&m).unwrap();
        let text = module_to_string(&m);
        assert_eq!(!text.contains("load."), promoted, "{text}");
        if promoted {
            assert!(!text.contains("store "), "{text}");
        }
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&m);
        for x in [0, -1, 8, i64::MIN, 1321, i64::MAX] {
            for y in [0, -1, 9, i64::MIN, 1728, i64::MAX] {
                let args = [Val::i64(x), Val::i64(y)];
                let r = a.call("min", &args).unwrap();
                let s = b.call("min", &args).unwrap();
                assert_eq!(r, s, "{x} {y}");
            }
        }
    }
}

#[test]
fn choose_the_stored_value_instead_of_its_address() {
    check(MIN, true);
    check(
        &MIN.replace(
            "store aligned a, x",
            "lo = trunc.i32 a\n  store aligned lo, x+4",
        )
        .replace(
            "store aligned b, y",
            "hi = trunc.i32 b\n  store aligned hi, y+4",
        )
        .replace(
            "result = load.i64 aligned chosen",
            "word = load.i32 aligned chosen+4\n  result = uext.i64 word",
        ),
        true,
    );
}

#[test]
fn preserve_address_users_and_later_memory_effects() {
    for src in [
        MIN.replace("load.i64 aligned chosen", "load.i64 volatile chosen"),
        MIN.replace("result = load", "store b, chosen\n  result = load"),
        MIN.replace(
            "return result",
            "same = icmp eq chosen, x\n  z = select same, result, a\n  return z",
        ),
        MIN.replace("result = load", "store a, y\n  result = load"),
    ] {
        check(&src, false);
    }
}
