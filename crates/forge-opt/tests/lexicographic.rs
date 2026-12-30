//! Compact comparisons of adjacent integer fields must respect both field
//! order and the actual number of readable bytes at entry.
use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const PAIR: &str = r#"
func @less(i64, i64) -> i8 export {
  entry_read_args 0 8 1 8
block0(p: i64, q: i64):
  a = load.i32 aligned p
  b = load.i32 aligned q
  first = icmp ult a, b
  brif first, block3, block1
block1:
  equal = icmp eq a, b
  brif equal, block2, block3
block2:
  c = load.i32 aligned p+4
  d = load.i32 aligned q+4
  second = icmp ult c, d
  return second
block3:
  return first
}
"#;

fn check(src: &str, wide: Option<&str>) {
    for arm in [true, false] {
        let mut m = parse_module(src).unwrap();
        m.decls.aarch64 = arm;
        m.decls.x86_64 = !arm;
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("less").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        run_passes(&["jump_thread", "compact"], f, &cx);
        verify_module(&m).unwrap();
        let text = module_to_string(&m);
        if let Some(ty) = wide {
            assert_eq!(text.matches(&format!("load.{ty} ")).count(), 2, "{text}");
            assert_eq!(text.matches("icmp ").count(), 1, "{text}");
            assert!(
                !text.contains("brif ") && !text.contains(" aligned ") && !text.contains("notrap"),
                "{text}"
            );
        } else {
            assert!(text.contains("brif "), "{text}");
        }
    }
}

#[test]
fn joins_ordered_pairs_at_entry() {
    check(PAIR, Some("i64"));
    check(
        &PAIR
            .replace("entry_read_args", "entry_deref_args")
            .replace("ult", "ugt"),
        Some("i64"),
    );
    check(
        &PAIR
            .replace("eq a, b", "ne b, a")
            .replace("brif equal, block2, block3", "brif equal, block3, block2"),
        Some("i64"),
    );
    check(&PAIR.replace("ult c, d", "uge d, c"), Some("i64"));
    check(
        &PAIR
            .replace("i32", "i16")
            .replace("+4", "+2")
            .replace("0 8 1 8", "0 4 1 4"),
        Some("i32"),
    );
    check(
        &PAIR
            .replace("i32", "i8")
            .replace("+4", "+1")
            .replace("0 8 1 8", "0 2 1 2"),
        Some("i16"),
    );
}

#[test]
fn requires_matching_pure_returns_and_full_bounds() {
    for src in [
        PAIR.replace("0 8 1 8", "0 7 1 8"),
        PAIR.replace("0 8 1 8", "0 8"),
        PAIR.replace("entry_read_args 0 8 1 8", ""),
        PAIR.replace("p+4", "p+8"),
        PAIR.replace("q+4", "p+4"),
        PAIR.replace("aligned p+4", "volatile p+4"),
        PAIR.replace("aligned q\n", "volatile q\n"),
        PAIR.replace("ult a, b", "ule a, b"),
        PAIR.replace("ult c, d", "ugt c, d"),
        PAIR.replace("ult c, d", "slt c, d"),
        PAIR.replace("eq a, b", "ne a, b"),
        PAIR.replace("return second", "return first"),
        PAIR.replace("  c = load.i32 aligned p+4", "  fence acquire")
            .replace("ult c, d", "ult a, d"),
        PAIR.replace("  c =", "  fence acquire\n  c ="),
        PAIR.replace("  first =", "  store a, q\n  first ="),
    ] {
        check(&src, None);
    }
}
