//! Grouping consecutive digits without reading beyond the first invalid byte.
use forge_interp::{Interpreter, Val};
use forge_ir::{Module, parse::parse_module, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn scan() -> String {
    let bytes = (0..256)
        .map(|i| match i {
            0 | 4 | 45 | 89 | 201 | 255 => 0,
            1 | 3 | 50 | 91 | 123 => 255,
            8 | 12 | 31 => 47,
            17 | 115 | 141 => 58,
            _ => 48 + (i * 3) % 10,
        })
        .map(|i| format!("\\{i:02x}"))
        .collect::<String>();
    format!(
        r#"
data @text local data align 1 = "{bytes}"
func @scan(i64, i64) -> i64 export {{
block0(start: i64, seed: i64):
  base = symbol_addr @text
  init = iadd base, start
  jump block1(init, seed)
block1(ptr: i64, acc: i64):
  byte = load.i8 ptr
  wide = uext.i32 byte
  off = iconst.i32 -48
  digit = iadd wide, off
  limit = iconst.i32 9
  stop = icmp ugt digit, limit
  brif stop, block3, block2
block2:
  factor = iconst.i64 10
  prod = imul acc, factor
  part = uext.i64 digit
  sum = iadd prod, part
  one = iconst.i64 1
  next = iadd ptr, one
  jump block1(next, sum)
block3:
  count = isub ptr, init
  last = uext.i64 byte
  offset = uext.i64 digit
  ok = uext.i64 stop
  s = iadd count, acc
  t = iadd s, last
  u = iadd t, offset
  result = iadd u, ok
  return result
}}
"#
    )
}

fn transform(src: &str, arm: bool) -> (Module, Module, bool) {
    let before = parse_module(src).unwrap();
    verify_module(&before).unwrap();
    let mut m = before.clone();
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
    let grouped = forge_ir::print::module_to_string(&m)
        .matches("load.i8")
        .count()
        == 2;
    (before, m, grouped)
}

#[test]
fn guarded_reads_match_all_suffixes_and_wrapping_accumulators() {
    for arm in [true, false] {
        for factor in [10, 16, 33] {
            for backwards in [true, false] {
                let mut src = scan().replace("iconst.i64 10", &format!("iconst.i64 {factor}"));
                if backwards {
                    src = src
                        .replace("icmp ugt", "icmp ule")
                        .replace("stop, block3, block2", "stop, block2, block3");
                }
                let (orig, m, grouped) = transform(&src, arm);
                assert!(grouped);
                let mut a = Interpreter::new(&orig);
                let mut b = Interpreter::new(&m);
                for i in 0..256 {
                    for seed in [0, 123, i64::MIN, -1] {
                        let args = [Val::i64(i), Val::i64(seed)];
                        let x = a.call("scan", &args).unwrap();
                        let y = b.call("scan", &args).unwrap();
                        assert_eq!(x, y, "offset {i}, initial {seed}, factor {factor}");
                    }
                }
            }
        }
    }
}

#[test]
fn skip_observable_reads_and_noncanonical_updates() {
    let code = scan();
    for src in [
        code.replace("load.i8 ptr", "load.i8 volatile ptr"),
        code.replace("iconst.i64 1\n", "iconst.i64 2\n"),
        code.replace("imul acc, factor", "imul ptr, factor"),
        code.replace("iadd prod, part", "isub prod, part"),
        code.replace("iadd wide, off", "isub wide, off"),
        code.replace("icmp ugt digit", "icmp sgt digit"),
        code.replace("  prod = ", "  store byte, ptr\n  prod = "),
        code.replace("  stop = ", "  store byte, ptr\n  stop = "),
        code.replace("uext.i64 digit", "sext.i64 digit"),
    ] {
        assert!(!transform(&src, true).2, "{src}");
    }
}
