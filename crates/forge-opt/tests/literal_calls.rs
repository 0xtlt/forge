use forge_ir::{parse::parse_module, print::function_to_string, verify::verify_module};
use forge_opt::{OptLevel, inline::optimize_module_with_inlining};

const SOURCE: &str = r#"
data @keys local rodata align 1 = "by\00from\00where\00end\00"
decl @strlen(i64) -> i64 import nounwind
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @is_key(i64, i64) -> i8 local inlinehint {
block0(s: i64, lit: i64):
  n = call @strlen(lit)
  t = load.i8 s+23
  bit = iconst.i8 7
  long = ushr t, bit
  brif long, block1, block2
block1:
  m = load.i64 s+8
  nonempty = icmp eq m, n
  brif nonempty, block3, block6
block2:
  k = uext.i64 t
  equal = icmp eq k, n
  brif equal, block4(s), block6
block3:
  p = load.i64 s
  jump block4(p)
block4(q: i64):
  limit = iconst.i64 16
  large = icmp ugt n, limit
  brif large, block5, block7
block5:
  end = iadd q, n
  last = iadd lit, n
  u = load.i8 end-1
  v = load.i8 last-1
  x = icmp eq u, v
  brif x, block8, block6
block8:
  f = load.i32 q
  g = load.i32 lit
  h = icmp eq f, g
  brif h, block9, block6
block9:
  j = load.i32 q+4
  l = load.i32 lit+4
  i = icmp eq j,l
  brif i, block7, block6
block7:
  r = call @memcmp(q, lit, n)
  z = iconst.i32 0
  match = icmp eq r, z
  return match
block6:
  no = iconst.i8 0
  return no
}
func @classify(i64) -> i8 export {
block0(s: i64):
  a = symbol_addr @keys
  v = call @is_key(s,a)
  brif v, block4, block1
block1:
  b = symbol_addr @keys+3
  w = call @is_key(s,b)
  brif w, block4, block2
block2:
  c = symbol_addr @keys+8
  x = call @is_key(s,c)
  brif x, block4, block3
block3:
  d = symbol_addr @keys+14
  y = call @is_key(s,d)
  return y
block4:
  yes = iconst.i8 1
  return yes
}
"#;

fn classify(src: &str, arm: bool) -> String {
    let mut m = parse_module(src).unwrap();
    m.decls.aarch64 = arm;
    m.decls.x86_64 = !arm;
    verify_module(&m).unwrap();
    optimize_module_with_inlining(&mut m, OptLevel::O2);
    verify_module(&m).unwrap();
    let f = m.body(m.decls.func_by_name("classify").unwrap()).unwrap();
    function_to_string(f, Some(&m.decls))
}

#[test]
fn repeat_calls_can_fold_short_literal_lengths() {
    for arm in [true, false] {
        let text = classify(SOURCE, arm);
        assert!(
            !text.contains("call @is_key") && !text.contains("call @strlen"),
            "{text}"
        );
        for src in [
            SOURCE.replace("local rodata", "local data"),
            SOURCE.replace("local rodata", "weak rodata"),
            SOURCE.replace(
                r"where\00end\00",
                r"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz\00",
            ),
            SOURCE.replace(r"where\00end\00", "unterminated"),
        ] {
            let text = classify(&src, arm);
            assert!(text.contains("call @is_key"), "{text}");
        }
    }
}
