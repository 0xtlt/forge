//! Independent aligned vector updates can share a pair of ARM64 loads.
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const TEST: &str = r#"
func @update(i64, i32, v128) export {
block0(start: i64, n: i32, x: v128):
  brif n, block1(start, n), block2
block1(p: i64, k: i32):
  a = load.v128 align16 p
  s = viadd.i16x8 a, x
  store align16 s, p
  b = load.v128 align16 p+16
  t = viadd.i16x8 b, x
  store align16 t, p+16
  c = load.v128 align16 p+32
  u = viadd.i16x8 c, x
  store align16 u, p+32
  d = load.v128 align16 p+48
  v = viadd.i16x8 d, x
  store align16 v, p+48
  stride = iconst.i64 64
  next = iadd p, stride
  one = iconst.i32 1
  rem = isub k, one
  brif rem, block1(next, rem), block2
block2:
  return
}
"#;

fn check(text: &str, count: usize) {
    for arm in [true, false] {
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut m = parse_module(text).unwrap();
            m.decls.aarch64 = arm;
            m.decls.x86_64 = !arm;
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("update").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(&["fsched"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let actual = f
                .layout_insts()
                .take_while(|&(_, i)| !matches!(f.inst(i), InstData::Store { .. }))
                .filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. }))
                .count();
            assert_eq!(
                actual,
                if arm && level >= OptLevel::O2 {
                    count
                } else {
                    1
                },
                "{}",
                forge_ir::print::module_to_string(&m)
            );
        }
    }
}

fn calls(symbol: &str) -> String {
    let mut body = TEST.to_owned();
    for a in ["a", "b", "c", "d"] {
        body = body.replace(
            &format!("viadd.i16x8 {a}, x"),
            &format!("call @{symbol}({a}, x)"),
        );
    }
    format!("decl @{symbol}(v128, v128) -> v128 import\n{body}")
}

#[test]
fn vector_loads_before_the_arithmetic_and_stores() {
    check(TEST, 4);
    check(&TEST.replace("viadd.i16x8", "vbxor.i32x4"), 4);
    check(&calls("__forge_a64_raw_4e600c00_Dnm_v128v128v128"), 4);
    check(
        &TEST.replace(
            &TEST[TEST.find("  c =").unwrap()..TEST.find("  stride =").unwrap()],
            "",
        ),
        2,
    );
}

#[test]
fn irregular_or_ordered_updates_stay_in_place() {
    for s in [
        TEST.replace("p+16", "p"),
        TEST.replace("p+16", "p+8"),
        TEST.replace("t, p+16", "t, p+32"),
        TEST.replace("load.v128 align16", "load.v128"),
        TEST.replace("load.v128 align16", "load.v128 align16 volatile"),
        TEST.replace("store align16", "store align16 volatile"),
        TEST.replace("  b = ", "  marker = atomic_load.i64 acquire p\n  b = "),
        TEST.replace("  brif rem, block1(next, rem), block2", "  jump block2"),
        calls("update_memory"),
        calls("__forge_a64_asm_4e600c00_Dnm_v128v128v128"),
    ] {
        check(&s, 1);
    }
}
