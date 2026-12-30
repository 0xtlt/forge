//! The incoming branch establishes the truth of an invariant selector,
//! without restricting its numeric value to zero and one.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const F: &str = r#"
func @test(i64, i64, i64) -> i64 export {
block0(n: i64, flag: i64, other: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero,zero)
block1(i: i64, total: i64):
  go = icmp ult i, n
  brif go, block2, block7
block2:
  brif flag, block3, block4
block3:
  yes = iadd total, flag
  jump block5(yes)
block4:
  no = isub total, one
  jump block5(no)
block5(current: i64):
  picked = select flag, i, one
  varied = select other, picked, n
  brif flag, block6(picked), block6(varied)
block6(data: i64):
  added = iadd current, data
  step = iadd i, one
  jump block1(step, added)
block7:
  return total
}
"#;

fn check(src: &str, specialize: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            let id = m.decls.func_by_name("test").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(
                &["loop_unswitch"],
                m.bodies[id.index()].as_mut().unwrap(),
                &cx,
            );
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            if specialize {
                let flag = f.block_params(f.entry_block().unwrap())[1];
                let tests = f
                    .layout_insts()
                    .filter(|&(_, i)| {
                        matches!(*f.inst(i),
                    InstData::Brif {cond,..} | InstData::Select{cond,..} if f.resolve(cond)==flag)
                    })
                    .count();
                assert_eq!(tests, 1, "{f}");
            }
            let mut a = Interpreter::new(&orig);
            let mut b = Interpreter::new(&m);
            for count in [0, 1, 2, 3, 7, 32] {
                for flag in [0, 1, 2, 3, 7, 8, 15, 32, 63, -1, i64::MIN] {
                    for other in [0, 1, 3, -7] {
                        let args = [Val::i64(count), Val::i64(flag), Val::i64(other)];
                        assert_eq!(
                            a.call("test", &args).unwrap(),
                            b.call("test", &args).unwrap(),
                            "{f} {count} {flag} {other}"
                        );
                    }
                }
            }
        }
    }
}
#[test]
fn specialize_every_use_as_a_condition() {
    check(F, true);
    check(&F.replace("block3, block4", "block4, block3"), true);
}
#[test]
fn preserve_values_and_do_not_treat_a_switch_case_as_a_truth_test() {
    check(
        &F.replace(
            "brif flag, block3, block4",
            "switch flag, block3 [7: block4]",
        ),
        false,
    );
    check(
        &F.replace("brif flag, block3, block4", "brif flag, block3, block3")
            .replace("brif flag, block6", "brif other, block6"),
        false,
    );
}
