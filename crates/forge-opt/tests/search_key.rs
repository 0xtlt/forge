//! A search reads the same key on every nonempty iteration.
use forge_interp::{Interpreter, Val};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use forge_opt::{OptLevel, PassCtx, run_passes};

const LOOKUP: &str = r#"
func @lookup(i64, i64) -> i64 local {
block0(start: i64, keyptr: i64):
  brif start, block1(start), block4
block1(node: i64):
  key = load.i64 aligned keyptr
  item = load.i64 aligned node+8
  same = icmp eq key, item
  brif same, block3, block2
block2:
  next = load.i64 aligned node
  brif next, block1(next), block4
block3:
  return item
block4:
  zero = iconst.i64 0
  return zero
}
func @find(i64) -> i64 export {
  ss0 = slot 40 align 8
block0(k: i64):
  first = stack_addr ss0
  second = stack_addr ss0+16
  kp = stack_addr ss0+32
  z = iconst.i64 0
  x = iconst.i64 17
  y = iconst.i64 23
  store second, first
  store x, first+8
  store z, second
  store y, second+8
  store k, kp
  found = call @lookup(first, kp)
  return found
}
"#;

fn check(src: &str, moved: bool) {
    for arm in [true, false] {
        let mut orig = parse_module(src).unwrap();
        orig.decls.aarch64 = arm;
        orig.decls.x86_64 = !arm;
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            let id = m.decls.func_by_name("lookup").unwrap();
            let cx = PassCtx {
                decls: &m.decls,
                level,
                attrs: None,
            };
            run_passes(&["licm"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let entry = f.entry_block().unwrap();
            let param = f.block_params(entry)[1];
            let InstData::Brif { then_dest, .. } = *f.inst(f.terminator(entry).unwrap()) else {
                panic!("{f}")
            };
            let loads = f
                .layout_insts()
                .filter_map(|(b, i)| {
                    matches!(*f.inst(i), InstData::Load { addr, .. } if addr == param).then_some(b)
                })
                .collect::<Vec<_>>();
            assert_eq!(loads.len(), 1, "{f}");
            assert_ne!(loads[0], entry, "{f}");
            assert_eq!(loads[0] == then_dest.block, moved, "{f}");
            if moved {
                let mut a = Interpreter::new(&orig);
                let mut b = Interpreter::new(&m);
                let absent = [Val::i64(0), Val::i64(0)];
                assert_eq!(
                    a.call("lookup", &absent).unwrap(),
                    b.call("lookup", &absent).unwrap()
                );
                for k in -20..60 {
                    let args = [Val::i64(k)];
                    assert_eq!(
                        a.call("find", &args).unwrap(),
                        b.call("find", &args).unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn keep_the_empty_search_guard() {
    check(LOOKUP, true);
    check(&LOOKUP.replace("eq key, item", "ult item, key"), true);
}
#[test]
fn leave_observable_reads_and_potential_clobbers_in_place() {
    for src in [
        LOOKUP.replace("aligned keyptr", "volatile keyptr"),
        LOOKUP.replace("aligned node+8", "volatile node+8"),
        LOOKUP.replace("  next =", "  fence acquire\n  next ="),
        LOOKUP.replace("  next =", "  store item, keyptr\n  next ="),
        LOOKUP.replace("  next =", "  a = atomic_load.i64 relaxed node\n  next ="),
        LOOKUP.replace("  next =", "  call @observe(node)\n  next =")
            + "decl @observe(i64) import\n",
        LOOKUP.replace("  key =", "  x = load.i64 node\n  key ="),
    ] {
        check(&src, false);
    }
}

#[test]
fn keep_the_empty_guard_when_the_boundary_is_compared_to_the_iterator_itself() {
    let by_address = LOOKUP.replace("eq key, item", "eq key, node").replace(
        "  store k, kp",
        "  bound = select k, second, first\n  store bound, kp",
    );
    check(&by_address, true);
    check(&by_address.replace("eq key, node", "uge node, key"), true);
    check(
        &by_address.replace("aligned keyptr", "volatile keyptr"),
        false,
    );
    check(
        &by_address.replace("  next =", "  fence acquire\n  next ="),
        false,
    );
    check(
        &by_address.replace("  key =", "  x = load.i64 node\n  key ="),
        false,
    );
    check(
        &by_address.replace("  next =", "  store node, keyptr\n  next ="),
        false,
    );
}
