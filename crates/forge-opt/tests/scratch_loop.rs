//! A loop filling a private work array cannot change an unrelated input byte.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const F: &str = r#"
decl @__forge_a64_prefetch(i64, i32, i32, i32) import
func @scan(i64, i64) -> i64 local {
  ss0 = slot 8 align 8
block0(p: i64, n: i64):
  zero = iconst.i64 0
  z = iconst.i32 0
  l = iconst.i32 3
  flag = iconst.i32 1
  one = iconst.i64 1
  mask = iconst.i64 7
  work = stack_addr ss0
  pos = band n, mask
  input = iadd p, pos
  before = load.i8 input
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  j = band i, mask
  slot = iadd work, j
  byte = trunc.i8 i
  call @__forge_a64_prefetch(input, z, l, flag)
  store byte, slot
  next = iadd i, one
  jump block1(next)
block3:
  after = load.i8 input
  a = uext.i64 before
  b = uext.i64 after
  sum = iadd a, b
  return sum
}
func @outer(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(seed: i64, n: i64):
  src = stack_addr ss0
  store seed, src
  answer = call @scan(src, n)
  return answer
}
"#;

fn check(text: &str, folded: bool, run: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(text).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            let id = m.decls.func_by_name("scan").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(&["cse"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let reads = f
                .layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I8, .. }))
                .count();
            assert_eq!(reads, if folded { 1 } else { 2 }, "{f}");
            if run {
                let mut a = Interpreter::new(&orig);
                let mut b = Interpreter::new(&m);
                for n in 0..35 {
                    for seed in [0, 1, -1, 0x45771234aabbccdd] {
                        let args = [Val::i64(seed), Val::i64(n)];
                        assert_eq!(
                            a.call("outer", &args).unwrap(),
                            b.call("outer", &args).unwrap(),
                            "{f} {n} {seed}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn keep_external_values_across_private_scratch_writes() {
    check(F, true, true);
    check(
        &F.replace("store byte, slot", "store byte, work"),
        true,
        true,
    );
    check(
        &F.replace("__forge_a64_prefetch", "__forge_x86_prefetch"),
        true,
        true,
    );
}
#[test]
fn reject_visible_writes_mixed_addresses_calls_and_barriers() {
    for src in [
        F.replace("store byte, slot", "store byte, input"),
        F.replace(
            "store byte, slot",
            "dst = select i, slot, input\n  store byte, dst",
        ),
        F.replace("store byte, slot", "store volatile byte, slot"),
        F.replace("store byte, slot", "fence acquire\n  store byte, slot"),
        F.replace(
            "store byte, slot",
            "seen = atomic_load.i8 relaxed input\n  store byte, slot",
        ),
        F.replace(
            "input = iadd p, pos",
            "store p, work\n  input = iadd work, pos",
        ),
        F.replace(
            "input = iadd p, pos",
            "store p, work\n  alias = select n, p, work\n  input = iadd alias, pos",
        ),
    ] {
        check(&src, false, true);
    }
    check(&F.replace("__forge_a64_prefetch", "observe"), false, false);
}
