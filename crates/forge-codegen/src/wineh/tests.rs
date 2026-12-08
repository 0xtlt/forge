use super::*;
use forge_interp::{Interpreter, Trap, Val};
use forge_ir::Module;

const DECLS: &str = "unwind
decl @side(i64) import
decl @drop(i64) import
decl @catch_fn(i64, i64) import
decl @cannot_unwind() import nounwind
decl @_Unwind_Resume(i64) import
";

fn module(body: &str) -> Module {
    let m = forge_ir::parse::parse_module(&format!("{DECLS}{body}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    m
}

fn func<'m>(m: &'m Module, name: &str) -> &'m Function {
    m.bodies[m.decls.func_by_name(name).unwrap().index()].as_ref().unwrap()
}

/// The block written `block{n}` (blocks are numbered as they are written).
fn block(f: &Function, n: usize) -> Block {
    f.layout[n]
}

/// The colors of the blocks as written.
fn colors_of(f: &Function, eh: &WinEh) -> Vec<Option<Color>> {
    f.layout.iter().map(|b| eh.color[b.index()].map(|c| written(f, c))).collect()
}

/// `color` with the catch pad's block number as written.
fn written(f: &Function, color: Color) -> Color {
    match color {
        Color::Catch(p) => Color::Catch(Block::new(f.layout.iter().position(|&b| b == p).unwrap())),
        c => c,
    }
}

/// States as `(to_state, cleanup pad)` and try blocks as
/// `(try_low, try_high, catch_high, pad)`, by block number as written.
type Tables = (Vec<(i32, Option<usize>)>, Vec<(i32, i32, i32, usize)>);

fn tables(f: &Function, eh: &WinEh) -> Tables {
    let n = |b: Block| f.layout.iter().position(|&x| x == b).unwrap();
    (
        eh.states.iter().map(|s| (s.to_state, s.cleanup.map(n))).collect(),
        eh.tries.iter().map(|t| (t.try_low, t.try_high, t.catch_high, n(t.pad))).collect(),
    )
}

#[test]
fn cleanups_that_resume_to_the_caller_are_top_level_states() {
    // Two `Drop` locals: the second cleanup drops both (shared code).
    let m = module(
        "func @two_drops(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block3
block1:
  call @drop(a)
  invoke block2, unwind block5
block2:
  call @drop(a)
  return
block3: cold
  e = landingpad
  call @drop(a)
  jump block4(e)
block4(e1: i64): cold
  call @drop(a)
  call @_Unwind_Resume(e1)
  trap 1
block5: cold
  e2 = landingpad
  jump block4(e2)
}",
    );
    let f = func(&m, "two_drops");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    let colors = colors_of(f, &eh);
    use Color::*;
    assert_eq!(colors, [Some(Parent), Some(Parent), Some(Parent), Some(Cleanup), Some(Cleanup), Some(Cleanup)]);
    assert_eq!(tables(f, &eh), (vec![(-1, Some(3)), (-1, Some(5))], vec![]));
    let pad = eh.pad(block(f, 5)).unwrap();
    assert_eq!((pad.invoker, pad.region, pad.dest, pad.state), (block(f, 1), Parent, Some(Dest::Caller), 1));
    assert_eq!(eh.base_state(Parent), -1);
    assert!(eh.dropped.is_empty());
}

#[test]
fn catch_unwind_with_a_terminate_pad_in_its_handler() {
    // As rustc's `catch_unwind` on MSVC: the handler takes the exception
    // and calls a nounwind function whose own unwind edge goes to a
    // terminate pad (`catch (...)` only). LLVM's tables for the same
    // shape: try map {0, 0, 3}, {2, 2, 3}; states all to -1 / 1.
    let m = module(
        "func @catch(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  ok = iconst.i8 1
  return ok
block2: cold
  e = landingpad
  call @catch_fn(a, e)
  invoke block3, catch block4
block3: cold
  caught = iconst.i8 0
  return caught
block4: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let f = func(&m, "catch");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    use Color::*;
    assert_eq!(eh.color[block(f, 2).index()], Some(Catch(block(f, 2))));
    assert_eq!(eh.color[block(f, 3).index()], Some(Catch(block(f, 2))));
    assert_eq!(eh.color[block(f, 4).index()], Some(Catch(block(f, 4))));
    assert_eq!(tables(f, &eh), (vec![(-1, None), (-1, None), (1, None), (1, None)], vec![(0, 0, 3, 2), (2, 2, 3, 4)]));
    let outer = eh.pad(block(f, 2)).unwrap();
    assert_eq!((outer.kind, outer.region, outer.dest, outer.state, outer.catch_low), (PadKind::Catch { rust: true }, Parent, None, 0, 1));
    let inner = eh.pad(block(f, 4)).unwrap();
    assert_eq!((inner.kind, inner.region, inner.dest, inner.state, inner.catch_low), (PadKind::Catch { rust: false }, Catch(block(f, 2)), None, 2, 3));
    assert_eq!(eh.base_state(Catch(block(f, 2))), 1);
}

#[test]
fn a_cleanup_inside_a_try_resumes_into_its_catch() {
    // `catch_unwind(|| { let _d = D; side() })` inlined: the cleanup of
    // the inner call resumes to a pad of the same handler. Its state lies
    // in the try range and unwinds to `tryLow`.
    let m = module(
        "func @f(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block1:
  one = iconst.i64 1
  b = iadd a, one
  call @side(b)
  invoke block2, unwind block5
block2:
  ok = iconst.i8 1
  return ok
block3: cold
  e = landingpad
  jump block4(e)
block4(x: i64): cold
  call @catch_fn(a, x)
  caught = iconst.i8 0
  return caught
block5: cold
  e2 = landingpad
  call @drop(a)
  call @_Unwind_Resume(e2)
  invoke block6, catch block7
block6: cold
  trap 1
block7: cold
  e3 = landingpad
  jump block4(e3)
}",
    );
    let mut f = func(&m, "f").clone();
    // The two catch pads share their handler's code.
    let c = colors(&f, &m.decls).unwrap();
    assert_eq!(c.of[block(&f, 4).index()].as_slice(), [Color::Catch(block(&f, 3)), Color::Catch(block(&f, 7))]);
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 7))[0];
    assert_ne!(copy, block(&f, 4));
    assert_eq!(eh.color[copy.index()], Some(Color::Catch(block(&f, 7))));
    // block3: try 0..0 (catch 1); block7: try 2..3 with the cleanup in
    // state 3 (catch 4).
    assert_eq!(
        tables(&f, &eh),
        (vec![(-1, None), (-1, None), (-1, None), (2, Some(5)), (-1, None)], vec![(0, 0, 1, 3), (2, 3, 4, 7)])
    );
    let cleanup = eh.pad(block(&f, 5)).unwrap();
    assert_eq!((cleanup.dest, cleanup.state), (Some(Dest::Pad(block(&f, 7))), 3));
    // 0: the inner call unwinds through the cleanup into the handler; 1:
    // the first call unwinds into it; 2: no unwinding.
    let caught = format!("{:?}", Ok::<_, Trap>(vec![Val::i8(0)]));
    let returned = format!("{:?}", Ok::<_, Trap>(vec![Val::i8(1)]));
    assert_eq!(same_behavior(&m, "f", &f, &[0, 1, 2]), [caught.clone(), caught, returned]);
}

#[test]
fn invokes_in_cleanup_code_are_plain_calls() {
    // A drop in a cleanup with its own cleanup (an inlined drop glue) and
    // a terminate pad: an exception leaving a cleanup funclet terminates,
    // so neither pad gets a state.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @drop(a)
  invoke block3, unwind block5
block3: cold
  call @drop(a)
  invoke block4, catch block6
block4: cold
  call @_Unwind_Resume(e)
  trap 1
block5: cold
  e2 = landingpad
  call @drop(a)
  call @_Unwind_Resume(e2)
  trap 1
block6: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    assert_eq!(eh.dropped, [block(f, 2), block(f, 3)]);
    assert_eq!(eh.pads.len(), 1);
    assert_eq!(tables(f, &eh), (vec![(-1, Some(2))], vec![]));
    assert_eq!(eh.color[block(f, 5).index()], None);
    assert_eq!(eh.color[block(f, 6).index()], None);
}

#[test]
fn a_try_inside_a_catch_handler_returns_to_it() {
    // The handler of the outer try calls a function that may unwind under
    // an inner `catch_unwind`: the inner catch funclet continues in the
    // outer one, and the inner try's states lie in the outer catch range.
    let m = module(
        "func @f(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  ok = iconst.i8 1
  return ok
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @catch_fn(a, e)
  invoke block5, catch block6
block4: cold
  e2 = landingpad
  call @drop(a)
  jump block3
block5: cold
  caught = iconst.i8 0
  return caught
block6: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    use Color::*;
    assert_eq!(eh.color[block(f, 3).index()], Some(Catch(block(f, 2))));
    assert_eq!(eh.color[block(f, 4).index()], Some(Catch(block(f, 4))));
    assert_eq!(
        tables(f, &eh),
        (vec![(-1, None), (-1, None), (1, None), (1, None), (1, None), (1, None)], vec![(0, 0, 5, 2), (2, 2, 3, 4), (4, 4, 5, 6)])
    );
    // `drop` in the inner handler may unwind: out of the outer handler.
    assert_eq!(eh.pad(block(f, 4)).unwrap().dest, Some(Dest::Caller));
    assert_eq!(eh.pad(block(f, 2)).unwrap().dest, Some(Dest::Caller));
}

#[test]
fn a_catch_inside_shared_handler_code_returns_to_its_own_copy() {
    // Two catch pads share the code they continue with (block6), and the
    // second handler's call has a catch of its own that continues there
    // too (as the inliner leaves an inlined `catch_unwind` whose cleanups
    // drop values that print). The inner handler returns to the second
    // handler's copy of block6, not to the first handler's.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block1:
  call @side(a)
  invoke block2, catch block4
block2:
  return a
block3: cold
  e = landingpad
  jump block6
block4: cold
  e2 = landingpad
  call @drop(a)
  invoke block6, catch block5
block5: cold
  e3 = landingpad
  jump block6
block6: cold
  call @drop(a)
  jump block2
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    use Color::*;
    let (outer, inner) = (block(&f, 4), block(&f, 5));
    let InstData::Invoke { normal, .. } = *f.inst(f.terminator(outer).unwrap()) else { panic!() };
    assert_ne!(normal.block, block(&f, 6));
    assert_eq!(f.successors(inner).as_slice(), [normal.block]);
    assert_eq!(eh.color[normal.block.index()], Some(Catch(outer)));
    assert_eq!(eh.color[block(&f, 6).index()], Some(Catch(block(&f, 3))));
    assert_eq!(eh.pad(inner).unwrap().region, Catch(outer));
    assert_eq!(tables(&f, &eh).1, [(0, 0, 1, 3), (2, 2, 5, 4), (4, 4, 5, 5)]);

    // The same with the inner call in code that two more handlers share:
    // its catch handler is copied with it and returns to each copy.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block4
block1:
  call @side(a)
  invoke block2, catch block5
block2:
  call @side(a)
  invoke block3, catch block6
block3:
  return a
block4: cold
  e = landingpad
  jump block8
block5: cold
  e2 = landingpad
  jump block7
block6: cold
  e3 = landingpad
  jump block7
block7: cold
  call @drop(a)
  invoke block8, catch block9
block8: cold
  call @drop(a)
  jump block3
block9: cold
  e4 = landingpad
  jump block8
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    for outer in [block(&f, 5), block(&f, 6)] {
        let invoker = f.successors(outer)[0];
        let InstData::Invoke { normal, unwind, .. } = *f.inst(f.terminator(invoker).unwrap()) else { panic!() };
        assert_eq!(f.successors(unwind.block).as_slice(), [normal.block]);
        assert_eq!(eh.color[normal.block.index()], Some(Catch(outer)));
        assert_eq!(eh.pad(unwind.block).unwrap().region, Catch(outer));
    }
    assert_eq!(eh.tries.len(), 5);
}

#[test]
fn a_lone_trap_is_copied_into_each_funclet() {
    // `panic` does not return: both its normal edge and the cleanup's next
    // call end in the same `trap`.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  trap 1
block2: cold
  e = landingpad
  call @side(a)
  invoke block1, unwind block3
block3: cold
  e2 = landingpad
  call @_Unwind_Resume(e)
  trap 1
}",
    );
    let mut f = func(&m, "f").clone();
    let c = colors(&f, &m.decls).unwrap();
    assert_eq!(c.of[block(&f, 1).index()].as_slice(), [Color::Parent, Color::Cleanup]);
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 2))[0];
    assert_ne!(copy, block(&f, 1));
    assert_eq!(eh.color[copy.index()], Some(Color::Cleanup));
    assert_eq!(eh.color[block(&f, 1).index()], Some(Color::Parent));
    assert_eq!(eh.dropped, [block(&f, 2)]);
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(2))], vec![]));
}

#[test]
fn a_shared_lone_trap_with_a_nested_catch_converges_in_any_block_order() {
    // An outer catch handler invokes a lone `trap` with a nested catch that
    // jumps to the same `trap`. When the inner catch pad is numbered before
    // the outer one, `c.of[trap]` starts with `Catch(inner)` and only
    // `Catch(outer)` is cloned: redirecting the inner pad's edge into the
    // outer handler's copy would leave the trap shared forever.
    let cases = [
        // Inner catch (`block4`, Block id 3) numbered before outer handler
        // (`block5`, Block id 6): `block4` appears in the IR before `block5`
        // is first referenced, so `Color::Catch(inner) < Color::Catch(outer)`.
        (
            "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block3: cold
  e0 = landingpad
  return
block4: cold
  e2 = landingpad
  jump block6
block1:
  call @side(a)
  invoke block2, catch block5
block2:
  return
block5: cold
  e1 = landingpad
  call @drop(a)
  invoke block6, catch block4
block6: cold
  trap 1
}",
            5,
            2,
            true,
        ),
        // Outer handler (`block4`) numbered before inner catch (`block5`).
        (
            "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block1:
  call @side(a)
  invoke block2, catch block4
block2:
  return
block3: cold
  e0 = landingpad
  return
block4: cold
  e1 = landingpad
  call @drop(a)
  invoke block6, catch block5
block5: cold
  e2 = landingpad
  jump block6
block6: cold
  trap 1
}",
            4,
            5,
            false,
        ),
    ];
    for (body, outer_idx, inner_idx, inner_first) in cases {
        let m = module(body);
        let mut f = func(&m, "f").clone();
        assert_eq!(f.layout.len(), 7);
        let (outer, inner) = (block(&f, outer_idx), block(&f, inner_idx));
        assert_eq!(inner < outer, inner_first);
        assert!(split_colors(&mut f, &m.decls).unwrap());
        assert!(f.layout.len() <= 8, "expected <= 8 blocks, got {}", f.layout.len());
        forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
        let eh = analyze(&f, &m.decls).unwrap().unwrap();
        let InstData::Invoke { normal, unwind, .. } = *f.inst(f.terminator(outer).unwrap()) else { panic!() };
        assert_eq!(unwind.block, inner);
        let inner_trap = f.successors(inner)[0];
        assert_ne!(normal.block, inner_trap);
        assert_eq!(eh.color[normal.block.index()], Some(Color::Catch(outer)));
        assert_eq!(eh.color[inner_trap.index()], Some(Color::Catch(inner)));
        assert_eq!(eh.pad(inner).unwrap().region, Color::Catch(outer));
        assert_eq!(eh.tries.len(), 3);
    }
}

#[test]
fn shapes_without_a_funclet_form_are_refused() {
    let cases = [
        // A cleanup that returns.
        ("block2: cold\n  e = landingpad\n  return", "cleanup code returns"),
        // A cleanup that continues in normal code.
        ("block2: cold\n  e = landingpad\n  jump block1", "continues in the function's normal code"),
        // A catch handler that resumes.
        ("block2: cold\n  e = landingpad\n  call @_Unwind_Resume(e)\n  trap 1", "a catch handler resumes"),
    ];
    for (k, (pad, message)) in cases.iter().enumerate() {
        let kind = if k == 2 { "catch" } else { "unwind" };
        let m = module(&format!(
            "func @f(i64) export {{
block0(a: i64):
  call @side(a)
  invoke block1, {kind} block2
block1:
  return
{pad}
}}"
        ));
        let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
        assert!(e.contains(message), "{e}");
    }
    // A cleanup that unwinds to two places.
    let m = module(
        "func @f(i64, i8) export {
block0(a: i64, c: i8):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  brif c, block3, block5
block3: cold
  call @_Unwind_Resume(e)
  invoke block4, unwind block6
block4: cold
  trap 1
block5: cold
  call @_Unwind_Resume(e)
  trap 1
block6: cold
  e2 = landingpad
  call @_Unwind_Resume(e2)
  trap 1
}",
    );
    let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("cleanup unwinds to several places"), "{e}");
    // `catch_unwind` in cleanup code.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @_Unwind_Resume(e)
  trap 1
block4: cold
  x = landingpad
  call @catch_fn(a, x)
  jump block3
}",
    );
    let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("a catch handler is reached from cleanup code"), "{e}");
    // A `catch (...)` in cleanup code that ignores the exception and
    // continues, there or by returning.
    for handler in ["jump block3", "return"] {
        let m = module(&format!(
            "func @f(i64) export {{
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @_Unwind_Resume(e)
  trap 1
block4: cold
  x = landingpad
  call @drop(a)
  {handler}
}}"
        ));
        let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
        assert!(e.contains("a catch handler is reached from cleanup code"), "{handler}: {e}");
    }
}

/// `f` and the function `name` of `m` return and unwind alike for each
/// argument (`side` and `drop` unwind for 1, `catch_fn` records the call).
fn same_behavior(m: &Module, name: &str, f: &Function, args: &[i64]) -> Vec<String> {
    let mut changed = m.clone();
    *changed.bodies[m.decls.func_by_name(name).unwrap().index()].as_mut().unwrap() = f.clone();
    let run = |m: &Module| {
        let mut interp = Interpreter::new(m);
        for host in ["side", "drop"] {
            interp.register_host(host, |_, args| if args[0].bits == 1 { Err(Trap::Unwind(7)) } else { Ok(vec![]) });
        }
        interp.register_host("catch_fn", |_, args| if args[1].bits == 7 { Ok(vec![]) } else { Err(Trap::Unwind(9)) });
        args.iter().map(|&a| format!("{:?}", interp.call(name, &[Val::i64(a)]))).collect::<Vec<_>>()
    };
    let before = run(m);
    assert_eq!(run(&changed), before);
    before
}

#[test]
fn an_exception_passed_to_a_block_that_ignores_it_is_unused() {
    // Splitting unwind edges passes each pad's exception to the block the
    // pads share: the handler takes the exception only if that block reads it.
    let body = |read: &str| {
        format!(
            "func @f(i64) -> i64 export {{
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  return a
block2: cold
  e = landingpad
  jump block3(e)
block3(e1: i64): cold
  {read}
  return a
}}"
        )
    };
    for (read, rust) in [("call @drop(a)", false), ("call @catch_fn(a, e1)", true)] {
        let m = module(&body(read));
        let f = func(&m, "f");
        let eh = analyze(f, &m.decls).unwrap().unwrap();
        assert_eq!(eh.pad(block(f, 2)).unwrap().kind, PadKind::Catch { rust }, "{read}");
    }
}

#[test]
fn is_resume_ignores_libcall_func_ids() {
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  return
}",
    );
    let mut f = func(&m, "f").clone();
    let args = f.make_list(&[]);
    let libcall = crate::legalize::libcall_func_id(crate::LibCall::StackChkFail);
    let call = f.make_inst(InstData::Call { callee: libcall, args }, &[]);
    assert!(!is_resume(&f, &m.decls, call));
}
