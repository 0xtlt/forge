//! Two ordered comparisons in a binary tree, with and without the insertion link.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const SEARCH: &str = r#"
func @walk(i64, i64) -> i64 local {
block0(start: i64, key: i64):
  step = iconst.i64 8
  jump block1(start, start)
block1(node: i64, slot: i64):
  value = load.i64 aligned node+16
  lt = icmp ult key, value
  brif lt, block2, block3
block2:
  left = load.i64 aligned node
  brif left, block1(left, node), block8(node)
block3:
  gt = icmp ugt key, value
  brif gt, block4, block7
block4:
  right = load.i64 aligned node+8
  brif right, block5, block6
block5:
  addr = iadd node, step
  jump block1(right, addr)
block6:
  loc = iadd step, node
  jump block8(loc)
block7:
  return slot
block8(link: i64):
  return link
}
func @find(i64) -> i64 export {
  ss0 = slot 72 align 8
block0(k: i64):
  root = stack_addr ss0
  l = stack_addr ss0+24
  r = stack_addr ss0+48
  zero = iconst.i64 0
  a = iconst.i64 10
  b = iconst.i64 20
  c = iconst.i64 30
  store l, root
  store r, root+8
  store b, root+16
  store zero, l
  store zero, l+8
  store a, l+16
  store zero, r
  store zero, r+8
  store c, r+16
  addr = call @walk(root, k)
  offset = isub addr, root
  return offset
}
"#;

fn basic() -> String {
    let a = SEARCH.find("  brif right,").unwrap();
    let b = SEARCH.find("block7:").unwrap();
    format!(
        "{}  brif right, block1(right, node), block8(node)\n{}",
        &SEARCH[..a],
        &SEARCH[b..]
    )
}

fn check(src: &str, folded: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("walk").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        run_passes(&["loop_idiom"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let text = module_to_string(&m);
        assert_eq!(
            text.matches("load.i64 ").count(),
            if folded { 2 } else { 3 },
            "{text}"
        );
        if folded {
            assert!(text.contains("icmp eq"), "{text}");
            assert!(text.contains("select "), "{text}");
        }
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&m);
        for k in (-50..=60).chain([i64::MAX, i64::MIN]) {
            let args = [Val::i64(k)];
            let x = a.call("find", &args).unwrap();
            let y = b.call("find", &args).unwrap();
            assert_eq!(x, y, "key {k}");
        }
    }
}

#[test]
fn check_null_at_the_top_of_the_loop() {
    let src = basic()
        .replace(
            "  value = load",
            "  brif node, block9, block8(slot)\nblock9:\n  value = load",
        )
        .replace(
            "brif left, block1(left, node), block8(node)",
            "jump block1(left, node)",
        )
        .replace(
            "brif right, block1(right, node), block8(node)",
            "jump block1(right, node)",
        );
    check(&src, true);
}

#[test]
fn choose_a_link_after_testing_equality() {
    for src in [basic(), SEARCH.to_owned()] {
        check(&src, true);
        check(
            &src.replace("icmp ult", "icmp slt")
                .replace("icmp ugt", "icmp sgt"),
            true,
        );
        check(&src.replace("ugt key, value", "ult value, key"), true);
    }
}

#[test]
fn preserve_distinct_comparisons_loads_and_updates() {
    for src in [
        SEARCH.replace("icmp ugt", "icmp sgt"),
        SEARCH.replace("icmp ugt", "icmp uge"),
        SEARCH.replace("ugt key, value", "ugt key, step"),
        SEARCH.replace("load.i64 aligned node+8", "load.i64 volatile node+8"),
        SEARCH.replace("load.i64 aligned node\n", "load.i64 volatile node\n"),
        SEARCH
            .replace("return slot", "return node")
            .replace("jump block8(loc)", "jump block8(slot)"),
        SEARCH.replace("block3:\n", "block3:\n  store value, node+16\n"),
        SEARCH.replace("jump block1(right, addr)", "jump block1(right, slot)"),
        SEARCH.replace("block6:\n", "block6:\n  store key, node+16\n"),
    ] {
        check(&src, false);
    }
}

#[test]
fn nested_comparison_and_equality_value() {
    // The string comparator joins before examining the sign of its
    // result. The equal edge carries the insertion slot to the common exit.
    let split = SEARCH
        .replace(
            "  lt = icmp ult key, value",
            "  jump block9(value)\nblock9(result: i64):\n  lt = icmp ult key, result",
        )
        .replace("ugt key, value", "ugt key, result");
    for walk in [SEARCH, &split] {
        let join = walk
            .replace("block4, block7", "block4, block8(slot)")
            .replace("block7:\n  return slot\n", "");
        check(&join, true);
        let invalid = walk
            .replace("block4, block7", "block4, block7(gt)")
            .replace(
                "block7:\n  return slot",
                "block7(x: i8):\n  z = uext.i64 x\n  value2 = iadd slot, z\n  return value2",
            );
        check(&invalid, false);
    }
    check(&split, true);
}

#[test]
fn separate_exits_for_parent_and_insertion_link() {
    let source = SEARCH
        .replace("-> i64 local", "-> i64, i64 local")
        .replace("  lt = icmp", "  jump block9\nblock9:\n  lt = icmp")
        .replace("block8(node)", "block8(node, node)")
        .replace("block5, block6", "block5, block6(node)")
        .replace("block6:\n  loc = iadd step, node\n  jump block8(loc)",
            "block6(p: i64):\n  loc = iadd step, p\n  return p, loc")
        .replace("block4, block7", "block4, block8(node, slot)")
        .replace("block7:\n  return slot\nblock8(link: i64):\n  return link",
            "block8(parent: i64, link: i64):\n  return parent, link")
        .replace("  addr = call", "  parent, addr = call")
        .replace("  return offset", "  position = isub parent, root\n  weight = imul position, a\n  answer = iadd weight, offset\n  return answer");
    check(&source, true);
    for other in [
        source.replace("return p, loc", "return loc, p"),
        source.replace("return parent, link", "return link, parent"),
        source.replace("block6(node)", "block6(slot)"),
        source.replace("block8(node, node)", "block8(slot, node)"),
        source.replace("loc = iadd step, p", "loc = isub p, step"),
    ] {
        check(&other, false);
    }
}
