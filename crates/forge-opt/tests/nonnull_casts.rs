//! A cast of a NonZero ID can reuse an earlier cast of the plain ID.

use forge_interp::{Interpreter, Val};
use forge_ir::{
    Function, InstData, Module, Type, UnaryOp, parse::parse_module, verify::verify_module,
};
use forge_opt::{OptLevel, PassCtx, run_passes};

fn transform(src: &str, passes: &[&str]) -> (Module, Module) {
    let before = parse_module(src).unwrap();
    verify_module(&before).unwrap();
    let mut after = before.clone();
    let id = after.decls.func_by_name("f").unwrap();
    let cx = PassCtx {
        decls: &after.decls,
        level: OptLevel::O3,
        attrs: None,
    };
    run_passes(passes, after.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&after).unwrap_or_else(|e| panic!("{e}\n{after}"));
    (before, after)
}

fn body(m: &Module) -> &Function {
    m.body(m.decls.func_by_name("f").unwrap()).unwrap()
}

#[test]
fn nonzero_index_reuses_the_dominating_address_and_load() {
    let src = r#"
func @f(i64, i32) -> i64 export {
block0(base: i64, id: i32):
  k3 = iconst.i64 3
  w = uext.i64 id
  s = ishl w, k3
  a = iadd base, s
  x = load.i64 notrap aligned a
  brif id, block1, block2
block1:
  n = nonnull.i32 id
  w2 = uext.i64 n
  s2 = ishl w2, k3
  a2 = iadd base, s2
  y = load.i64 notrap aligned a2
  r = iadd x, y
  return r
block2:
  return x
}
func @run(i32) -> i64 export {
  ss0 = slot 16 align 8
block0(id: i32):
  base = stack_addr ss0
  first = iconst.i64 7
  second = iconst.i64 11
  store first, base
  store second, base+8
  result = call @f(base, id)
  return result
}
"#;
    let (before, after) = transform(src, &["cse"]);
    let text = body(&after).to_string();
    for op in ["uext.i64", "ishl", "load.i64"] {
        assert_eq!(text.matches(op).count(), 1, "{text}");
    }
    // One address and the final sum.
    assert_eq!(text.matches("iadd").count(), 2, "{text}");
    for (id, expected) in [(0, 7), (1, 22)] {
        for m in [&before, &after] {
            assert_eq!(
                Interpreter::new(m).call("run", &[Val::i32(id)]).unwrap(),
                [Val::i64(expected)]
            );
        }
    }
    // Sharing the address must still respect a write between the two loads.
    let overwritten = src.replace("  n = nonnull", "  store k3, a\n  n = nonnull");
    let (_, after) = transform(&overwritten, &["cse"]);
    assert_eq!(
        Interpreter::new(&after)
            .call("run", &[Val::i32(1)])
            .unwrap(),
        [Val::i64(14)]
    );
}

#[test]
fn casts_match_only_the_same_operation_and_width() {
    let src = r#"
func @f(i16) -> i64, i64, i8, i32, i8 export {
block0(x: i16):
  u = uext.i64 x
  s = sext.i64 x
  t = trunc.i8 x
  n = nonnull.i16 x
  u2 = uext.i64 n
  s2 = sext.i64 n
  t2 = trunc.i8 n
  other = uext.i32 n
  z = iconst.i8 0
  low_zero = icmp eq t2, z
  return u2, s2, t2, other, low_zero
}
"#;
    let (before, after) = transform(src, &["cse"]);
    let f = body(&after);
    let x = f.block_params(f.layout[0])[0];
    let casts: Vec<_> = f
        .layout_insts()
        .filter_map(|(_, inst)| match *f.inst(inst) {
            InstData::Unary {
                op: op @ (UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc),
                ty,
                arg,
            } => Some((op, ty, f.resolve(arg) == x)),
            _ => None,
        })
        .collect();
    // The unmatched i32 extension keeps its nonnull operand.
    assert_eq!(
        casts,
        [
            (UnaryOp::Uext, Type::I64, true),
            (UnaryOp::Sext, Type::I64, true),
            (UnaryOp::Trunc, Type::I8, true),
            (UnaryOp::Uext, Type::I32, false),
        ],
        "{f}"
    );
    // A nonzero input may truncate to zero, and its sign bit matters.
    for x in [i16::MIN, -1, 1, 255, 256, i16::MAX] {
        let args = [Val::i16(x)];
        assert_eq!(
            Interpreter::new(&before).call("f", &args).unwrap(),
            Interpreter::new(&after).call("f", &args).unwrap(),
            "{x}\n{f}"
        );
    }
}

#[test]
fn a_plain_cast_in_a_sibling_block_is_unavailable() {
    // Whichever sibling CSE visits first has a plain cast the other needs.
    let src = r#"
func @f(i8, i8, i8) -> i64 export {
block0(c: i8, x: i8, y: i8):
  brif c, block1, block2
block1:
  a = uext.i64 x
  ny = nonnull.i8 y
  b = uext.i64 ny
  left = isub a, b
  return left
block2:
  d = uext.i64 y
  nx = nonnull.i8 x
  e = uext.i64 nx
  right = isub d, e
  return right
}
"#;
    let (before, after) = transform(src, &["cse"]);
    let text = body(&after).to_string();
    assert_eq!(text.matches("uext.i64").count(), 4, "{text}");
    for args in [[0, 7, 0], [1, 0, 5]] {
        let args = args.map(Val::i8);
        assert_eq!(
            Interpreter::new(&before).call("f", &args).unwrap(),
            Interpreter::new(&after).call("f", &args).unwrap()
        );
    }
}

#[test]
fn a_hoisted_nonnull_cast_cannot_replace_the_plain_cast() {
    // LICM can move the annotated extension before the guard. If CSE
    // reuses it at the exit, instcombine can fold away the zero case.
    let src = r#"
func @f(i32, i64) -> i64 export {
block0(x: i32, trips: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  done = icmp uge i, trips
  brif done, block5, block2
block2:
  brif x, block3, block4(one)
block3:
  n = nonnull.i32 x
  a = uext.i64 n
  jump block4(a)
block4(v: i64):
  next = iadd i, one
  sum = iadd acc, v
  jump block1(next, sum)
block5:
  plain = uext.i64 x
  is_zero = icmp eq plain, zero
  result = select is_zero, one, acc
  return result
}
"#;
    // With the plain cast first, sharing it must not mark it nonzero.
    let plain = "  plain = uext.i64 x\n";
    let early = src
        .replace(plain, "")
        .replace("  zero =", &format!("{plain}  zero ="));
    for src in [src, &early] {
        for cast in ["uext", "sext"] {
            let (before, after) =
                transform(&src.replace("uext", cast), &["licm", "cse", "instcombine"]);
            for x in [0, 1, -1, i32::MIN] {
                let args = [Val::i32(x), Val::i64(3)];
                let expected = Interpreter::new(&before).call("f", &args).unwrap();
                if x == 0 {
                    assert_eq!(expected, [Val::i64(1)]);
                }
                assert_eq!(
                    Interpreter::new(&after).call("f", &args).unwrap(),
                    expected,
                    "{cast} {x}\n{after}"
                );
            }
        }
    }
}
