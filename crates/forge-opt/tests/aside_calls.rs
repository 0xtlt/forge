use forge_interp::{Interpreter, Val};
use forge_ir::{InstData, parse::parse_module, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, inline::inline_always, promote};

#[test]
fn keep_the_unlikely_arm_of_an_inlined_helper() {
    let source = r#"
decl @slow(i64) -> i64 import nounwind
func @check(i64,i64) -> i64 local alwaysinline {
block0(x:i64, limit:i64):
  ok = icmp ult x, limit
  brif ok, block1, block2
block1:
  return x
block2: aside
  r = call @slow(x)
  return r
}
func @outer(i64,i64) -> i64 export {
block0(a:i64,b:i64):
  k = call @check(a,b)
  return k
}
"#;
    let mut m = parse_module(source).unwrap();
    verify_module(&m).unwrap();
    assert!(inline_always(&mut m));
    verify_module(&m).unwrap();
    let f = m.body(m.decls.func_by_name("outer").unwrap()).unwrap();
    let mut found = 0;
    for (b, i) in f.layout_insts() {
        if let InstData::Call { callee, .. } = *f.inst(i) {
            assert_eq!(m.decls.func(callee).name, "slow");
            assert!(f.blocks[b.index()].aside, "{f}");
            assert!(!f.blocks[b.index()].cold, "{f}");
            found += 1;
        }
    }
    assert_eq!(found, 1);
}

const LOOP: &str = r#"
func @slow(i64) -> i64 local noinline {
block0(v:i64):
  z = iadd v, v
  return z
}
func @sum(i64,i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n:i64, limit:i64):
  ptr = stack_addr ss0
  z = iconst.i64 0
  one = iconst.i64 1
  store aligned z, ptr
  jump block1(z)
block1(i:i64):
  more = icmp ult i,n
  brif more, block2, block6
block2:
  x = load.i64 aligned ptr
  y = iadd x, i
  store aligned y, ptr
  small = icmp ult i, limit
  brif small, block5, block3
block3:
  val = load.i64 aligned ptr
  large = icmp ugt val,n
  brif large, block5, block4(one)
block5: aside
  cur = load.i64 aligned ptr
  bit = band cur, one
  inc = iadd bit, one
  step = call @slow(inc)
  jump block4(step)
block4(step1:i64):
  next = iadd i, step1
  jump block1(next)
block6:
  out = load.i64 aligned ptr
  return out
}
"#;

#[test]
fn an_unlikely_side_call_allows_promotion_when_the_slot_stays_private() {
    check_loop(LOOP, false, true);
}

#[test]
fn a_hint_does_not_override_a_profile_or_pay_for_short_lived_fields() {
    check_loop(LOOP, true, false);
    check_loop(
        &LOOP
            .replace("  val = load.i64 aligned ptr\n", "")
            .replace("ugt val,n", "ugt y,n"),
        false,
        false,
    );
    check_loop(&LOOP.replace("block5: aside", "block5:"), false, false);
}

fn check_loop(source: &str, profile: bool, promoted: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(source).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("sum").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        if profile {
            f.pgo_entry_count = Some(100);
            f.pgo_block_counts = vec![100; f.blocks.len()];
        }
        let body = f
            .layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. }))
            .nth(1)
            .unwrap()
            .0;
        promote::run(f, &cx);
        assert_eq!(
            f.block_insts(body)
                .iter()
                .all(|&i| !matches!(f.inst(i), InstData::Store { .. })),
            promoted,
            "arm={arm} profile={profile} {f}"
        );
        verify_module(&m).unwrap();
        for n in 0..35 {
            for limit in [0, 2, 20, 50] {
                let args = [Val::u64(n), Val::u64(limit)];
                let want = Interpreter::new(&orig).call("sum", &args).unwrap();
                assert_eq!(Interpreter::new(&m).call("sum", &args).unwrap(), want);
            }
        }
    }
}
