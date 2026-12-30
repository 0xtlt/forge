//! Only a single possible bit makes XOR with that bit a truth inversion.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn check(width: u32, mask: u64, toggle: u64, swapped: bool, folded: bool, keep: bool) {
    let source = if width == 64 { "input" } else { "x" };
    let start = if width == 64 {
        String::new()
    } else {
        format!("x = trunc.i{width} input")
    };
    let xor = if swapped { "flag, bit" } else { "bit, flag" };
    let text = format!(
        r#"
func @test(i64, i64, i64) -> i64 export {{
block0(input: i64, a: i64, b: i64):
  {start}
  m = iconst.i{width} {mask}
  bit = band {source}, m
  flag = iconst.i{width} {toggle}
  flipped = bxor {xor}
  picked = select flipped, a, b
  brif flipped, block1, block2
block1:
  plus = iadd picked, input
  return plus
block2:
  minus = isub picked, input
  return minus
}}
"#
    );
    let text = if keep {
        text.replace("picked = select flipped, a, b","numeric = uext.i64 flipped\n  mixed = iadd numeric, a\n  picked = select flipped, mixed, b")
    } else {
        text
    };
    for arm in [true, false] {
        let mut orig = parse_module(&text).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("test").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        run_passes(
            &["instcombine", "dce"],
            m.bodies[id.index()].as_mut().unwrap(),
            &cx,
        );
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let uses_xor = f.layout_insts().any(|(_, i)| {
            matches!(
                *f.inst(i),
                InstData::Binary {
                    op: BinaryOp::Bxor,
                    ..
                }
            )
        });
        assert_eq!(uses_xor, !folded || keep, "{f}");
        if folded {
            for (_, i) in f.layout_insts() {
                if let InstData::Brif { cond, .. } | InstData::Select { cond, .. } = *f.inst(i) {
                    assert!(
                        !matches!(
                            f.value_inst_data(f.resolve(cond)),
                            Some(InstData::Binary {
                                op: BinaryOp::Bxor,
                                ..
                            })
                        ),
                        "{f}"
                    );
                }
            }
        }
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&m);
        for x in (0..256).chain([i64::MAX, i64::MIN, mask as i64, toggle as i64, -1]) {
            let args = [Val::i64(x), Val::i64(7), Val::i64(63)];
            assert_eq!(
                a.call("test", &args).unwrap(),
                b.call("test", &args).unwrap(),
                "{f} {x}"
            );
        }
    }
}

#[test]
fn branch_and_select_on_a_flipped_bit() {
    for width in [8, 16, 32, 64] {
        for k in [1, 8, 1u64 << (width - 1)] {
            for swapped in [true, false] {
                check(width, k, k, swapped, true, false);
                if width < 64 {
                    check(width, k, k, swapped, true, true);
                }
            }
        }
    }
}
#[test]
fn keep_other_bits_and_multibit_toggles() {
    for width in [8, 16, 32, 64] {
        check(width, 7, 1, false, false, false);
        check(width, 7, 7, true, false, false);
    }
}
