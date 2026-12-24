use super::*;
use forge_interp::{Interpreter, Trap, Val};
use forge_ir::{MemFlags, Module, SwitchData, TrapCode, Type};

const DECLS: &str = "unwind
decl @side(i64) import
decl @drop(i64) import
decl @catch_fn(i64, i64) import
decl @cannot_unwind() import nounwind
decl @_Unwind_Resume(i64) import
";

/// Parses a single-function module with `DECLS`: ` | ` separates blocks and `;` separates insts.
fn fn_mod(header: &str, body: &str) -> Module {
    let s = format!("{DECLS}func {header} {{\n{}\n}}", body.replace(" | ", "\n").replace(';', "\n  "));
    let m = forge_ir::parse::parse_module(&s).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    m
}
fn f_mod(body: &str) -> Module { fn_mod("@f(i64) export", body) }
fn f64_mod(body: &str) -> Module { fn_mod("@f(i64) -> i64 export", body) }
fn f8_mod(body: &str) -> Module { fn_mod("@f(i64) -> i8 export", body) }
fn func<'m>(m: &'m Module, name: &str) -> &'m Function { m.bodies[m.decls.func_by_name(name).unwrap().index()].as_ref().unwrap() }
fn block(f: &Function, n: usize) -> Block { f.layout[n] }
fn written(f: &Function, c: Color) -> Color {
    match c { Color::Catch(p) => Color::Catch(Block::new(f.layout.iter().position(|&b| b == p).unwrap())), c => c }
}
fn colors_of(f: &Function, eh: &WinEh) -> Vec<Option<Color>> { f.layout.iter().map(|b| eh.color[b.index()].map(|c| written(f, c))).collect() }
type Tables = (Vec<(i32, Option<usize>)>, Vec<(i32, i32, i32, usize)>);
fn tables(f: &Function, eh: &WinEh) -> Tables {
    let n = |b: Block| f.layout.iter().position(|&x| x == b).unwrap();
    (eh.states.iter().map(|s| (s.to_state, s.cleanup.map(n))).collect(), eh.tries.iter().map(|t| (t.try_low, t.try_high, t.catch_high, n(t.pad))).collect())
}
fn split_and_analyze(m: &Module, name: &str) -> (Function, WinEh) {
    let mut f = func(m, name).clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    (f, eh)
}
fn catch_idx(o: &Outlined, pad: Block) -> usize {
    o.funclets.iter().position(|fl| matches!(fl.kind, FuncletKind::Catch { pad: p, .. } if p == pad)).unwrap()
}
fn check_both(m: &Module, name: &str, f: &Function, args: &[i64]) -> (Outlined, Vec<String>) {
    same_behavior(m, name, f, args);
    outline_alike(m, name, args)
}

const CATCH_TERM_IR: &str = "block0(a: i64):; call @side(a); invoke block1, catch block2 | block1:; ok = iconst.i8 1; return ok | \
    block2: cold; e = landingpad; call @catch_fn(a, e); invoke block3, catch block4 | block3: cold; caught = iconst.i8 0; return caught | \
    block4: cold; t = landingpad; call @cannot_unwind(); trap 1";
const CLEANUP_INVOKES_IR: &str = "block0(a: i64):; call @side(a); invoke block1, unwind block2 | block1:; return | \
    block2: cold; e = landingpad; call @drop(a); invoke block3, unwind block5 | block3: cold; call @drop(a); invoke block4, catch block6 | \
    block4: cold; call @_Unwind_Resume(e); trap 1 | block5: cold; e2 = landingpad; call @drop(a); call @_Unwind_Resume(e2); trap 1 | \
    block6: cold; t = landingpad; call @cannot_unwind(); trap 1";
const TRY_IN_CATCH_IR: &str = "block0(a: i64):; call @side(a); invoke block1, catch block2 | block1:; ok = iconst.i8 1; return ok | \
    block2: cold; e = landingpad; call @side(a); invoke block3, catch block4 | block3: cold; call @catch_fn(a, e); invoke block5, catch block6 | \
    block4: cold; e2 = landingpad; call @drop(a); jump block3 | block5: cold; caught = iconst.i8 0; return caught | \
    block6: cold; t = landingpad; call @cannot_unwind(); trap 1";

#[test]
fn cleanups_that_resume_to_the_caller_are_top_level_states() {
    let m = fn_mod("@two_drops(i64) export", "block0(a: i64):; call @side(a); invoke block1, unwind block3 | block1:; call @drop(a); invoke block2, unwind block5 | block2:; call @drop(a); return | block3: cold; e = landingpad; call @drop(a); jump block4(e) | block4(e1: i64): cold; call @drop(a); call @_Unwind_Resume(e1); trap 1 | block5: cold; e2 = landingpad; jump block4(e2)");
    let f = func(&m, "two_drops");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    use Color::*;
    assert_eq!(colors_of(f, &eh), [Some(Parent), Some(Parent), Some(Parent), Some(Cleanup), Some(Cleanup), Some(Cleanup)]);
    assert_eq!(tables(f, &eh), (vec![(-1, Some(3)), (-1, Some(5))], vec![]));
    let pad = eh.pad(block(f, 5)).unwrap();
    assert_eq!((pad.invoker, pad.region, pad.dest, pad.state, eh.base_state(Parent), eh.dropped.is_empty()), (block(f, 1), Parent, Some(Dest::Caller), 1, -1, true));
}

#[test]
fn catch_unwind_with_a_terminate_pad_in_its_handler() {
    let m = fn_mod("@catch(i64) -> i8 export", CATCH_TERM_IR);
    let f = func(&m, "catch");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    use Color::*;
    assert_eq!((eh.color[block(f, 2).index()], eh.color[block(f, 3).index()], eh.color[block(f, 4).index()]), (Some(Catch(block(f, 2))), Some(Catch(block(f, 2))), Some(Catch(block(f, 4)))));
    assert_eq!(tables(f, &eh), (vec![(-1, None), (-1, None), (1, None), (1, None)], vec![(0, 0, 3, 2), (2, 2, 3, 4)]));
    let (o, i) = (eh.pad(block(f, 2)).unwrap(), eh.pad(block(f, 4)).unwrap());
    assert_eq!((o.kind, o.region, o.dest, o.state, o.catch_low), (PadKind::Catch { rust: true }, Parent, None, 0, 1));
    assert_eq!((i.kind, i.region, i.dest, i.state, i.catch_low, eh.base_state(Catch(block(f, 2)))), (PadKind::Catch { rust: false }, Catch(block(f, 2)), None, 2, 3, 1));
}

#[test]
fn a_cleanup_inside_a_try_resumes_into_its_catch() {
    let m = f8_mod("block0(a: i64):; call @side(a); invoke block1, catch block3 | block1:; one = iconst.i64 1; b = iadd a, one; call @side(b); invoke block2, unwind block5 | block2:; ok = iconst.i8 1; return ok | block3: cold; e = landingpad; jump block4(e) | block4(x: i64): cold; call @catch_fn(a, x); caught = iconst.i8 0; return caught | block5: cold; e2 = landingpad; call @drop(a); call @_Unwind_Resume(e2); invoke block6, catch block7 | block6: cold; trap 1 | block7: cold; e3 = landingpad; jump block4(e3)");
    let orig = func(&m, "f");
    assert_eq!(colors(orig, &m.decls).unwrap().of[block(orig, 4).index()].as_slice(), [Color::Catch(block(orig, 3)), Color::Catch(block(orig, 7))]);
    let (f, eh) = split_and_analyze(&m, "f");
    let copy = f.successors(block(&f, 7))[0];
    assert!(copy != block(&f, 4) && eh.color[copy.index()] == Some(Color::Catch(block(&f, 7))));
    assert_eq!(tables(&f, &eh), (vec![(-1, None), (-1, None), (-1, None), (2, Some(5)), (-1, None)], vec![(0, 0, 1, 3), (2, 3, 4, 7)]));
    let cl = eh.pad(block(&f, 5)).unwrap();
    assert_eq!((cl.dest, cl.state), (Some(Dest::Pad(block(&f, 7))), 3));
    let (caught, ret) = (format!("{:?}", Ok::<_, Trap>(vec![Val::i8(0)])), format!("{:?}", Ok::<_, Trap>(vec![Val::i8(1)])));
    assert_eq!(same_behavior(&m, "f", &f, &[0, 1, 2]), [caught.clone(), caught, ret]);
}

#[test]
fn invokes_in_cleanup_code_are_plain_calls() {
    let m = f_mod(CLEANUP_INVOKES_IR);
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    assert_eq!((eh.dropped.as_slice(), eh.pads.len(), tables(f, &eh)), (&[block(f, 2), block(f, 3)][..], 1, (vec![(-1, Some(2))], vec![])));
    assert_eq!((eh.color[block(f, 5).index()], eh.color[block(f, 6).index()]), (None, None));
}

#[test]
fn a_try_inside_a_catch_handler_returns_to_it() {
    let m = f8_mod(TRY_IN_CATCH_IR);
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    use Color::*;
    assert_eq!((eh.color[block(f, 3).index()], eh.color[block(f, 4).index()]), (Some(Catch(block(f, 2))), Some(Catch(block(f, 4)))));
    assert_eq!(tables(f, &eh), (vec![(-1, None), (-1, None), (1, None), (1, None), (1, None), (1, None)], vec![(0, 0, 5, 2), (2, 2, 3, 4), (4, 4, 5, 6)]));
    assert_eq!((eh.pad(block(f, 4)).unwrap().dest, eh.pad(block(f, 2)).unwrap().dest), (Some(Dest::Caller), Some(Dest::Caller)));
}

#[test]
fn a_catch_inside_shared_handler_code_returns_to_its_own_copy() {
    let m = f64_mod("block0(a: i64):; call @side(a); invoke block1, catch block3 | block1:; call @side(a); invoke block2, catch block4 | block2:; return a | block3: cold; e = landingpad; jump block6 | block4: cold; e2 = landingpad; call @drop(a); invoke block6, catch block5 | block5: cold; e3 = landingpad; jump block6 | block6: cold; call @drop(a); jump block2");
    let (f, eh) = split_and_analyze(&m, "f");
    let (outer, inner) = (block(&f, 4), block(&f, 5));
    let InstData::Invoke { normal, .. } = *f.inst(f.terminator(outer).unwrap()) else { panic!() };
    assert!(normal.block != block(&f, 6) && f.successors(inner).as_slice() == [normal.block]);
    assert_eq!((eh.color[normal.block.index()], eh.color[block(&f, 6).index()], eh.pad(inner).unwrap().region, tables(&f, &eh).1),
        (Some(Color::Catch(outer)), Some(Color::Catch(block(&f, 3))), Color::Catch(outer), vec![(0, 0, 1, 3), (2, 2, 5, 4), (4, 4, 5, 5)]));

    let m = f64_mod("block0(a: i64):; call @side(a); invoke block1, catch block4 | block1:; call @side(a); invoke block2, catch block5 | block2:; call @side(a); invoke block3, catch block6 | block3:; return a | block4: cold; e = landingpad; jump block8 | block5: cold; e2 = landingpad; jump block7 | block6: cold; e3 = landingpad; jump block7 | block7: cold; call @drop(a); invoke block8, catch block9 | block8: cold; call @drop(a); jump block3 | block9: cold; e4 = landingpad; jump block8");
    let (f, eh) = split_and_analyze(&m, "f");
    for outer in [block(&f, 5), block(&f, 6)] {
        let InstData::Invoke { normal, unwind, .. } = *f.inst(f.terminator(f.successors(outer)[0]).unwrap()) else { panic!() };
        assert_eq!((f.successors(unwind.block).as_slice(), eh.color[normal.block.index()], eh.pad(unwind.block).unwrap().region), (&[normal.block][..], Some(Color::Catch(outer)), Color::Catch(outer)));
    }
    assert_eq!(eh.tries.len(), 5);
}

#[test]
fn a_lone_trap_is_copied_into_each_funclet() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block2 | block1:; trap 1 | block2: cold; e = landingpad; call @side(a); invoke block1, unwind block3 | block3: cold; e2 = landingpad; call @_Unwind_Resume(e); trap 1");
    let orig = func(&m, "f");
    assert_eq!(colors(orig, &m.decls).unwrap().of[block(orig, 1).index()].as_slice(), [Color::Parent, Color::Cleanup]);
    let (f, eh) = split_and_analyze(&m, "f");
    let copy = f.successors(block(&f, 2))[0];
    assert!(copy != block(&f, 1) && eh.color[copy.index()] == Some(Color::Cleanup) && eh.color[block(&f, 1).index()] == Some(Color::Parent));
    assert_eq!((eh.dropped.as_slice(), tables(&f, &eh)), (&[block(&f, 2)][..], (vec![(-1, Some(2))], vec![])));
}

#[test]
fn a_shared_lone_trap_with_a_nested_catch_converges_in_any_block_order() {
    for &(body, outer_i, inner_i, inner_first) in &[
        ("block0(a: i64):; call @side(a); invoke block1, catch block3 | block3: cold; e0 = landingpad; return | block4: cold; e2 = landingpad; jump block6 | block1:; call @side(a); invoke block2, catch block5 | block2:; return | block5: cold; e1 = landingpad; call @drop(a); invoke block6, catch block4 | block6: cold; trap 1", 5, 2, true),
        ("block0(a: i64):; call @side(a); invoke block1, catch block3 | block1:; call @side(a); invoke block2, catch block4 | block2:; return | block3: cold; e0 = landingpad; return | block4: cold; e1 = landingpad; call @drop(a); invoke block6, catch block5 | block5: cold; e2 = landingpad; jump block6 | block6: cold; trap 1", 4, 5, false),
    ] {
        let m = f_mod(body);
        let orig = func(&m, "f");
        assert_eq!((orig.layout.len(), block(orig, inner_i) < block(orig, outer_i)), (7, inner_first));
        let (f, eh) = split_and_analyze(&m, "f");
        assert!(f.layout.len() <= 8);
        let (outer, inner) = (block(&f, outer_i), block(&f, inner_i));
        let InstData::Invoke { normal, unwind, .. } = *f.inst(f.terminator(outer).unwrap()) else { panic!() };
        let inner_trap = f.successors(inner)[0];
        assert!(unwind.block == inner && normal.block != inner_trap);
        assert_eq!((eh.color[normal.block.index()], eh.color[inner_trap.index()], eh.pad(inner).unwrap().region, eh.tries.len()),
            (Some(Color::Catch(outer)), Some(Color::Catch(inner)), Color::Catch(outer), 3));
    }
}

#[test]
fn code_that_ends_in_a_trap_is_copied_into_each_funclet() {
    let m = f_mod("block0(a: i64):; call @drop(a); invoke block1, unwind block3 | block1:; brif a, block5, block2 | block2:; return | block3: cold; e = landingpad; brif a, block5, block4 | block4: cold; call @_Unwind_Resume(e); trap 1 | block5: cold; call @side(a); jump block6 | block6: cold; trap 1");
    let orig = func(&m, "f");
    let c = colors(orig, &m.decls).unwrap();
    for n in [5, 6] { assert_eq!(c.of[block(orig, n).index()].as_slice(), [Color::Parent, Color::Cleanup]); }
    let (f, eh) = split_and_analyze(&m, "f");
    let copy = f.successors(block(&f, 3))[0];
    assert!(copy != block(&f, 5) && eh.color[copy.index()] == Some(Color::Cleanup) && eh.color[f.successors(copy)[0].index()] == Some(Color::Cleanup));
    use Color::*;
    assert_eq!(colors_of(&f, &eh)[..7], [Some(Parent), Some(Parent), Some(Parent), Some(Cleanup), Some(Cleanup), Some(Parent), Some(Parent)]);
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(3))], vec![]));
    check_both(&m, "f", &f, &[0, 1, 2]);

    let m = fn_mod("@g(i64) export", "block0(a: i64):; k = iconst.i64 98; b = isub a, k; call @drop(a); invoke block1, catch block3 | block1:; brif a, block4, block2 | block2:; return | block3: cold; e = landingpad; jump block4 | block4: cold; call @side(b); trap 1");
    let (f, eh) = split_and_analyze(&m, "g");
    let (pad, copy) = (block(&f, 3), f.successors(block(&f, 3))[0]);
    assert!(copy != block(&f, 4) && eh.color[copy.index()] == Some(Catch(pad)) && eh.pad(pad).unwrap().dest == Some(Dest::Caller));
    assert_eq!(check_both(&m, "g", &f, &[0, 1, 99]).1, ["0: drop 0 -> Ok([])", "1: drop 1, side -97 -> Err(User(1))", "99: drop 99, side 1 -> Err(Unwind(7))"]);
}

#[test]
fn code_that_can_return_is_not_copied() {
    let m = f_mod("block0(a: i64):; call @drop(a); invoke block1, unwind block3 | block1:; jump block5 | block2:; return | block3: cold; e = landingpad; jump block5 | block4: cold; call @_Unwind_Resume(e); trap 1 | block5: cold; call @side(a); brif a, block6, block2 | block6: cold; trap 1");
    assert!(colors(func(&m, "f"), &m.decls).unwrap_err().contains("cleanup code continues in the function's normal code"));
}

#[test]
fn shapes_without_a_funclet_form_are_refused() {
    for (kind, pad, msg) in [
        ("unwind", "return", "cleanup code returns"),
        ("unwind", "jump block1", "continues in the function's normal code"),
        ("catch", "call @_Unwind_Resume(e); trap 1", "a catch handler resumes"),
    ] {
        let m = f_mod(&format!("block0(a: i64):; call @side(a); invoke block1, {kind} block2 | block1:; return | block2: cold; e = landingpad; {pad}"));
        assert!(analyze(func(&m, "f"), &m.decls).unwrap_err().contains(msg));
    }
    let m = fn_mod("@f(i64, i8) export", "block0(a: i64, c: i8):; call @side(a); invoke block1, unwind block2 | block1:; return | block2: cold; e = landingpad; brif c, block3, block5 | block3: cold; call @_Unwind_Resume(e); invoke block4, unwind block6 | block4: cold; trap 1 | block5: cold; call @_Unwind_Resume(e); trap 1 | block6: cold; e2 = landingpad; call @_Unwind_Resume(e2); trap 1");
    assert!(analyze(func(&m, "f"), &m.decls).unwrap_err().contains("cleanup unwinds to several places"));
    for handler in ["call @catch_fn(a, x); jump block3", "call @drop(a); jump block3", "call @drop(a); return"] {
        let m = f_mod(&format!("block0(a: i64):; call @side(a); invoke block1, unwind block2 | block1:; return | block2: cold; e = landingpad; call @side(a); invoke block3, catch block4 | block3: cold; call @_Unwind_Resume(e); trap 1 | block4: cold; x = landingpad; {handler}"));
        assert!(analyze(func(&m, "f"), &m.decls).unwrap_err().contains("a catch handler is reached from cleanup code"));
    }
}

fn same_behavior(m: &Module, name: &str, f: &Function, args: &[i64]) -> Vec<String> {
    let mut changed = m.clone();
    *changed.bodies[m.decls.func_by_name(name).unwrap().index()].as_mut().unwrap() = f.clone();
    let run = |m: &Module| {
        let mut interp = Interpreter::new(m);
        for host in ["side", "drop"] { interp.register_host(host, |_, a| if a[0].bits == 1 { Err(Trap::Unwind(7)) } else { Ok(vec![]) }); }
        interp.register_host("catch_fn", |_, a| if a[1].bits == 7 { Ok(vec![]) } else { Err(Trap::Unwind(9)) });
        args.iter().map(|&a| format!("{:?}", interp.call(name, &[Val::i64(a)]))).collect::<Vec<_>>()
    };
    let before = run(m);
    assert_eq!(run(&changed), before);
    before
}

// ---- outline ----

fn behavior(m: &Module, name: &str, args: &[i64]) -> Vec<String> {
    args.iter().map(|&a| {
        let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut interp = Interpreter::new(m);
        for (host, throws) in [("side", 1), ("drop", 99)] {
            let log = log.clone();
            interp.register_host(host, move |_, args| {
                log.borrow_mut().push(format!("{host} {}", args[0].bits as i64));
                if args[0].bits == throws { Err(Trap::Unwind(7)) } else { Ok(vec![]) }
            });
        }
        let l = log.clone();
        interp.register_host("catch_fn", move |_, args| {
            l.borrow_mut().push(format!("catch_fn {} {}", args[0].bits, args[1].bits));
            if args[1].bits == 7 { Ok(vec![]) } else { Err(Trap::Unwind(9)) }
        });
        let r = interp.call(name, &[Val::i64(a)]);
        format!("{a}: {} -> {r:?}", log.borrow().join(", "))
    }).collect()
}

fn reassemble(o: &Outlined, decls: &ModuleDecls) -> Function {
    let mut g = o.funclets[0].func.clone();
    g.emit_order.clear();
    let ptr = g.ptr_ty();
    let (exc, cur) = (g.create_stack_slot(8, 8), g.create_stack_slot(4, 4));
    let mut owner: FxHashMap<Block, usize> = FxHashMap::default();
    for (k, fl) in o.funclets.iter().enumerate().skip(1) {
        for &b in &fl.func.layout[1..] { g.layout.push(b); owner.insert(b, k); }
    }
    let add = |g: &mut Function, b: Block, d: InstData, tys: &[Type]| { let i = g.make_inst(d, tys); g.append_inst(b, i); g.inst_results(i).next() };
    let sa = |g: &mut Function, b: Block, s| add(g, b, InstData::StackAddr { slot: s, offset: 0 }, &[ptr]).unwrap();
    let ld = |g: &mut Function, b: Block, ty, s| { let a = sa(g, b, s); add(g, b, InstData::Load { ty, flags: MemFlags::NOTRAP, addr: a, offset: 0 }, &[ty]).unwrap() };
    let st = |g: &mut Function, b: Block, s, value| { let addr = sa(g, b, s); add(g, b, InstData::Store { flags: MemFlags::NOTRAP, value, addr, offset: 0 }, &[]); };
    let jmp = |g: &mut Function, b: Block, to: Block| { let dest = g.block_call(to, &[]); add(g, b, InstData::Jump { dest }, &[]); };
    let new = |g: &mut Function| { let b = g.create_block(); g.layout.push(b); b };

    let mut extra: Vec<(Block, i32)> = Vec::new();
    let owned: Vec<_> = g.layout.iter().filter_map(|b| owner.get(b).map(|&k| (*b, k))).collect();
    for (b, k) in owned {
        let terminate = o.funclets[k].kind == FuncletKind::Cleanup;
        if !terminate && !matches!(o.funclets[k].kind, FuncletKind::Catch { .. }) { continue; }
        let (base, mut cur_b) = (o.funclets[k].base_state, b);
        while let Some(p) = {
            let inv = g.invoking_call(cur_b);
            g.block_insts(cur_b).iter().position(|&i| Some(i) != inv && may_unwind(&g, decls, i))
        } {
            let insts = g.block_insts(cur_b).to_vec();
            let nb = new(&mut g);
            owner.insert(nb, k);
            g.blocks[cur_b.index()].insts.truncate(p + 1);
            for i in &insts[p + 1..] { g.append_inst(nb, *i); }
            let pad = g.create_block();
            add(&mut g, pad, InstData::LandingPad, &[ptr]);
            add(&mut g, pad, InstData::Trap { code: TrapCode(1) }, &[]);
            let (normal, unwind) = (g.block_call(nb, &[]), g.block_call(pad, &[]));
            add(&mut g, cur_b, InstData::Invoke { normal, unwind, catch: false }, &[]);
            if terminate { g.layout.push(pad); } else { extra.push((pad, base)); }
            cur_b = nb;
        }
    }
    let cleanup_pads: Vec<Block> = o.funclets.iter().find(|fl| fl.kind == FuncletKind::Cleanup).map_or(Vec::new(), |fl| {
        let h = &fl.func;
        match *h.inst(h.terminator(h.layout[0]).unwrap()) {
            InstData::Jump { dest } => vec![dest.block],
            InstData::Switch { table, .. } => h.switches[table.index()].cases.iter().map(|c| c.1.block).collect(),
            _ => unreachable!(),
        }
    });
    let (resume, after) = (decls.func_by_name(RESUME).unwrap(), new(&mut g));
    let (mut after_cases, mut chains) = (Vec::new(), FxHashMap::default());
    for (pad, s) in o.funclets.iter().flat_map(|fl| fl.pad_states.iter().copied()).chain(extra) {
        let entry = *chains.entry(s).or_insert_with(|| {
            let t = o.tries.iter().find(|t| t.try_low <= s && s <= t.try_high);
            let (stop, mut sels, mut k) = (t.map_or(-1, |t| t.try_low), Vec::new(), s);
            while k != stop { assert!(k > stop); let st = o.states[k as usize]; sels.extend(st.cleanup); k = st.to_state; }
            let last = new(&mut g);
            let e = ld(&mut g, last, ptr, exc);
            match t {
                Some(t) => {
                    let FuncletKind::Catch { pad, .. } = o.funclets[t.funclet].kind else { unreachable!() };
                    if let Some(obj) = o.catch_obj.filter(|_| t.rust) { st(&mut g, last, obj, e); }
                    jmp(&mut g, last, pad);
                }
                None => {
                    let args = g.make_list(&[e]);
                    add(&mut g, last, InstData::Call { callee: resume, args }, &[]);
                    add(&mut g, last, InstData::Trap { code: TrapCode(1) }, &[]);
                }
            }
            let mut next = last;
            for sel in sels.into_iter().rev() {
                let (b, id) = (new(&mut g), after_cases.len() as i64);
                let v = add(&mut g, b, InstData::Iconst { ty: Type::I32, imm: id }, &[Type::I32]).unwrap();
                st(&mut g, b, cur, v);
                jmp(&mut g, b, cleanup_pads[sel as usize]);
                after_cases.push((id as u64, next));
                next = b;
            }
            next
        });
        let m = new(&mut g);
        let e = add(&mut g, m, InstData::LandingPad, &[ptr]).unwrap();
        st(&mut g, m, exc, e);
        jmp(&mut g, m, entry);
        for &b in &g.layout.clone() {
            if let Some(t) = g.terminator(b) && let InstData::Invoke { unwind, .. } = g.inst_mut(t) && unwind.block == pad { unwind.block = m; }
        }
    }
    for (&b, &k) in &owner {
        let t = g.terminator(b).unwrap();
        if matches!(*g.inst(t), InstData::Return { .. }) {
            let to = match o.funclets[k].kind { FuncletKind::Catch { .. } => o.funclets[k].returns_to.unwrap().1, _ => after };
            let dest = g.block_call(to, &[]);
            *g.inst_mut(t) = InstData::Jump { dest };
        }
    }
    let (v, bad) = (ld(&mut g, after, Type::I32, cur), new(&mut g));
    add(&mut g, bad, InstData::Trap { code: TrapCode(1) }, &[]);
    let cases = after_cases.iter().map(|&(id, b)| (id, g.block_call(b, &[]))).collect();
    let default = g.block_call(bad, &[]);
    let table = g.create_switch(SwitchData { cases, default });
    add(&mut g, after, InstData::Switch { arg: v, table }, &[]);
    g
}

fn outline_alike(m: &Module, name: &str, args: &[i64]) -> (Outlined, Vec<String>) {
    let o = outline(func(m, name), &m.decls).unwrap().unwrap();
    let mut changed = m.clone();
    *changed.bodies[m.decls.func_by_name(name).unwrap().index()].as_mut().unwrap() = reassemble(&o, &m.decls);
    let before = behavior(m, name, args);
    assert_eq!(behavior(&changed, name, args), before);
    for fl in &o.funclets {
        let Some((to, l)) = fl.returns_to else { continue };
        let h = &o.funclets[to];
        if h.pad_states.iter().any(|p| p.0 == l) { continue; }
        let g = &h.func;
        let (mut reach, mut stack) = (rustc_hash::FxHashSet::default(), vec![l]);
        while let Some(b) = stack.pop() { if g.layout.contains(&b) && reach.insert(b) { stack.extend(normal_successors(g, b)); } }
        for &b in &reach {
            for &i in g.block_insts(b) {
                g.for_each_arg(i, |v| {
                    let def = match g.value_def(v) {
                        forge_ir::ValueDef::Param(d, _) => d,
                        forge_ir::ValueDef::Result(d, _) => *g.layout.iter().find(|&&x| g.block_insts(x).contains(&d)).unwrap(),
                        forge_ir::ValueDef::Alias(_) => unreachable!(),
                    };
                    assert!(reach.contains(&def), "{v} is live into the landing {l}");
                });
            }
        }
    }
    (o, before)
}

#[test]
fn the_reassembled_function_follows_the_tables() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block2 | block1:; return | block2: cold; e = landingpad; call @drop(a); call @_Unwind_Resume(e); trap 1");
    let mut o = outline(func(&m, "f"), &m.decls).unwrap().unwrap();
    o.states[0].cleanup = None;
    let mut changed = m.clone();
    *changed.bodies[m.decls.func_by_name("f").unwrap().index()].as_mut().unwrap() = reassemble(&o, &m.decls);
    assert_eq!((behavior(&m, "f", &[1]), behavior(&changed, "f", &[1])), (vec!["1: side 1, drop 1 -> Err(Unwind(7))".into()], vec!["1: side 1 -> Err(Unwind(7))".into()]));
}

#[test]
fn outlined_cleanups_read_parent_values_from_slots() {
    let m = f_mod("block0(a: i64):; ten = iconst.i64 10; b = iadd a, ten; call @side(a); invoke block1, unwind block3 | block1:; two = iconst.i64 2; a2 = isub a, two; call @side(a2); invoke block2, unwind block5 | block2:; call @drop(b); return | block3: cold; e = landingpad; call @drop(b); jump block4(e) | block4(e1: i64): cold; call @drop(ten); call @_Unwind_Resume(e1); trap 1 | block5: cold; e2 = landingpad; call @drop(a2); jump block4(e2)");
    let (o, runs) = outline_alike(&m, "f", &[0, 1, 3]);
    assert_eq!((&runs[1][..], &runs[2][..]), ("1: side 1, drop 11, drop 10 -> Err(Unwind(7))", "3: side 3, side 1, drop 1, drop 10 -> Err(Unwind(7))"));
    assert_eq!(o.funclets.iter().map(|fl| fl.kind).collect::<Vec<_>>(), [FuncletKind::Parent, FuncletKind::Cleanup]);
    assert_eq!(o.states, [OutState { to_state: -1, cleanup: Some(0) }, OutState { to_state: -1, cleanup: Some(1) }]);
    assert!(o.tries.is_empty() && o.catch_obj.is_none());
    let (p, c) = (&o.funclets[0], &o.funclets[1].func);
    assert_eq!(p.pad_states.iter().map(|x| x.1).collect::<Vec<_>>(), [0, 1]);
    assert!(p.pad_states.iter().all(|&(pad, _)| matches!(*p.func.inst(p.func.block_insts(pad)[1]), InstData::Trap { .. })));
    let text = forge_ir::print::function_to_string(c, Some(&m.decls));
    assert!((c.sig.params.len(), c.sig.returns.len()) == (1, 0) && !text.contains("landingpad") && !text.contains("_Unwind_Resume") && text.matches("volatile").count() == 3);
}

#[test]
fn an_outlined_catch_returns_to_its_landing() {
    let m = fn_mod("@catch(i64) -> i8 export", CATCH_TERM_IR);
    let (o, runs) = outline_alike(&m, "catch", &[0, 1]);
    assert_eq!(runs, ["0: side 0 -> Ok([i8:1])", "1: side 1, catch_fn 1 7 -> Ok([i8:0])"]);
    let (outer, inner) = (block(func(&m, "catch"), 2), block(func(&m, "catch"), 4));
    assert_eq!(o.funclets.iter().map(|fl| fl.kind).collect::<Vec<_>>(), [FuncletKind::Parent, FuncletKind::Catch { pad: outer, rust: true }, FuncletKind::Catch { pad: inner, rust: false }]);
    assert!(o.catch_obj.is_some());
    assert_eq!(o.tries.iter().map(|t| (t.try_low, t.try_high, t.catch_high, t.funclet, t.rust)).collect::<Vec<_>>(), [(0, 0, 3, 1, true), (2, 2, 3, 2, false)]);
    let (l0, l1) = (o.funclets[1].returns_to.unwrap(), o.funclets[2].returns_to.unwrap());
    assert_eq!((l0.0, l1.0, o.funclets[1].base_state, o.funclets[2].base_state), (0, 1, 1, 3));
    assert_eq!((o.funclets[0].pad_states.as_slice(), o.funclets[1].pad_states.as_slice()), (&[(l0.1, 0)][..], &[(l1.1, 2)][..]));
    let p = &o.funclets[0].func;
    assert!(matches!(*p.inst(p.block_insts(l0.1)[0]), InstData::LandingPad) && matches!(*p.inst(p.terminator(l0.1).unwrap()), InstData::Return { .. }));
}

#[test]
fn a_catch_reached_through_a_cleanup_has_a_shared_landing() {
    let m = f64_mod("block0(a: i64):; k = iconst.i64 100; s = iadd a, k; call @side(a); invoke block1, catch block3 | block1:; two = iconst.i64 2; a2 = isub a, two; call @side(a2); invoke block2, unwind block6 | block2:; jump block5(s) | block3: cold; e = landingpad; jump block4(e) | block4(x: i64): cold; call @catch_fn(a, x); one = iconst.i64 1; c = icmp eq a, one; brif c, block5(a), block8 | block5(r: i64):; t = iadd r, k; return t | block6: cold; e2 = landingpad; call @drop(s); call @_Unwind_Resume(e2); invoke block7, catch block9 | block7: cold; trap 1 | block8: cold; m = imul s, s; return m | block9: cold; e3 = landingpad; jump block4(e3)");
    let (o, runs) = outline_alike(&m, "f", &[0, 1, 3]);
    assert_eq!(runs, ["0: side 0, side -2 -> Ok([i64:200])", "1: side 1, catch_fn 1 7 -> Ok([i64:101])", "3: side 3, side 1, drop 103, catch_fn 3 7 -> Ok([i64:10609])"]);
    let shared = o.funclets.iter().find(|fl| matches!(fl.kind, FuncletKind::Catch { .. }) && fl.returns_to.is_some_and(|(_, l)| !o.funclets[0].pad_states.iter().any(|p| p.0 == l))).unwrap();
    let (l, p) = (shared.returns_to.unwrap().1, &o.funclets[0].func);
    assert!(!matches!(*p.inst(p.block_insts(l)[0]), InstData::LandingPad) && o.funclets[0].pad_states.iter().any(|&(d, _)| p.successors(d).as_slice() == [l]));
}

#[test]
fn a_catch_inside_a_handler_is_outlined_from_it() {
    let m = f8_mod(TRY_IN_CATCH_IR);
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    let f = func(&m, "f");
    assert_eq!((&runs[1][..], o.funclets[catch_idx(&o, block(f, 4))].returns_to.unwrap().0), ("1: side 1, side 1, drop 1, catch_fn 1 7 -> Ok([i8:0])", catch_idx(&o, block(f, 2))));
}

#[test]
fn a_catch_inside_a_handler_may_continue_where_the_handler_does() {
    let m = f64_mod("block0(a: i64):; call @drop(a); invoke block1(a), catch block2 | block1(r: i64):; return r | block2: cold; e = landingpad; k = iconst.i64 98; b = isub a, k; call @side(b); invoke block1(b), catch block3 | block3: cold; e2 = landingpad; ten = iconst.i64 10; call @catch_fn(a, e2); invoke block1(ten), catch block4 | block4: cold; t = landingpad; call @cannot_unwind(); trap 1");
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    let (outer, inner) = (block(f, 2), block(f, 3));
    assert_eq!(colors_of(f, &eh), [Some(Color::Parent), Some(Color::Parent), Some(Color::Catch(Block::new(2))), Some(Color::Catch(Block::new(3))), Some(Color::Catch(Block::new(4)))]);
    assert_eq!(eh.pad(inner).unwrap().region, Color::Catch(outer));
    let (o, runs) = outline_alike(&m, "f", &[0, 98, 99]);
    assert_eq!(runs, ["0: drop 0 -> Ok([i64:0])", "98: drop 98 -> Ok([i64:98])", "99: drop 99, side 1, catch_fn 99 7 -> Ok([i64:10])"]);
    assert_eq!((o.funclets[catch_idx(&o, inner)].returns_to.unwrap().0, o.funclets[catch_idx(&o, outer)].returns_to.unwrap().0), (catch_idx(&o, outer), 0));

    let m = fn_mod("@h(i64) -> i64 export", "block0(a: i64):; call @drop(a); invoke block1(a), catch block2 | block1(r: i64):; return r | block2: cold; e = landingpad; k = iconst.i64 98; b = isub a, k; call @side(b); invoke block5(b), catch block3 | block3: cold; e2 = landingpad; call @side(b); invoke block5(b), catch block4 | block4: cold; e3 = landingpad; ten = iconst.i64 10; call @catch_fn(a, e3); invoke block5(ten), catch block6 | block5(x: i64): cold; y = iadd x, x; jump block1(y) | block6: cold; t = landingpad; call @cannot_unwind(); trap 1");
    let mut f = func(&m, "h").clone();
    assert!(!split_colors(&mut f, &m.decls).unwrap());
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    assert_eq!(colors_of(&f, &eh)[5], Some(Color::Catch(Block::new(2))));
    assert_eq!(outline_alike(&m, "h", &[0, 99]).1, ["0: drop 0 -> Ok([i64:0])", "99: drop 99, side 1, side 1, catch_fn 99 7 -> Ok([i64:20])"]);
}

#[test]
fn outlined_cleanups_drop_their_invokes() {
    let m = f_mod(CLEANUP_INVOKES_IR);
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    let text = forge_ir::print::function_to_string(&o.funclets[1].func, Some(&m.decls));
    assert!(runs[1] == "1: side 1, drop 1, drop 1 -> Err(Unwind(7))" && !text.contains("invoke") && !text.contains("landingpad"));
}

#[test]
fn a_cleanup_exception_used_otherwise_is_refused() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block2 | block1:; return | block2: cold; e = landingpad; call @drop(e); call @_Unwind_Resume(e); trap 1");
    assert!(outline(func(&m, "f"), &m.decls).unwrap_err().contains("the exception of a cleanup pad is used other than to resume"));
}

#[test]
fn an_exception_passed_to_a_block_that_ignores_it_is_unused() {
    for (read, rust) in [("call @drop(a)", false), ("call @catch_fn(a, e1)", true)] {
        let m = f64_mod(&format!("block0(a: i64):; call @side(a); invoke block1, catch block2 | block1:; return a | block2: cold; e = landingpad; jump block3(e) | block3(e1: i64): cold; {read}; return a"));
        let f = func(&m, "f");
        assert_eq!(analyze(f, &m.decls).unwrap().unwrap().pad(block(f, 2)).unwrap().kind, PadKind::Catch { rust });
    }
}

#[test]
fn is_resume_ignores_libcall_func_ids() {
    let m = f_mod("block0(a: i64):; call @side(a); return");
    let mut f = func(&m, "f").clone();
    let args = f.make_list(&[]);
    let call = f.make_inst(InstData::Call { callee: crate::legalize::libcall_func_id(crate::LibCall::StackChkFail), args }, &[]);
    assert!(!is_resume(&f, &m.decls, call));
}

#[test]
fn a_catch_all_may_pass_its_exception_to_a_block_that_ignores_it() {
    let m = f64_mod("block0(a: i64):; call @side(a); invoke block1, catch block3 | block1:; b = iadd a, a; call @side(b); invoke block2, catch block4 | block2:; return a | block3: cold; e = landingpad; jump block5(e) | block4: cold; e1 = landingpad; jump block5(e1) | block5(e2: i64): cold; call @drop(a); r = iconst.i64 -1; return r");
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    assert!(runs == ["0: side 0, side 0 -> Ok([i64:0])", "1: side 1, drop 1 -> Ok([i64:-1])"] && o.tries.iter().all(|t| !t.rust) && o.catch_obj.is_none());
}

#[test]
fn copies_of_nested_funclets_keep_their_own_values() {
    let m = f64_mod("block0(a: i64):; call @side(a); invoke block3, catch block4 | block1(v1: i64): cold; call @catch_fn(a, v1); call @side(a); invoke block11, catch block12 | block2(v2: i64):; return v2 | block3:; v4 = iconst.i64 512; v5 = band a, v4; brif v5, block5, block6 | block4: cold; v3 = landingpad; jump block1(v3) | block5: cold; call @cannot_unwind(); trap 1 | block6:; call @drop(a); invoke block7, catch block8 | block7:; jump block2(a) | block8: cold; v6 = landingpad; jump block1(v6) | block9(v7: i64): cold; v13 = bxor a, a; call @side(v13); invoke block19, catch block20 | block10(v8: i64): cold; return v8 | block11: cold; v10 = iconst.i64 1024; v11 = band a, v10; brif v11, block13, block14 | block12: cold; v9 = landingpad; jump block9(v9) | block13: cold; call @cannot_unwind(); trap 1 | block14: cold; call @drop(a); invoke block15, catch block16 | block15: cold; jump block10(a) | block16: cold; v12 = landingpad; jump block9(v12) | block17(v14: i64): cold; call @catch_fn(a, v14); jump block2(v13) | block18(v15: i64): cold; jump block10(a) | block19: cold; call @side(v13); invoke block21, catch block22 | block20: cold; v16 = landingpad; jump block17(v16) | block21: cold; call @side(a); invoke block23, catch block24 | block22: cold; v17 = landingpad; jump block17(v17) | block23: cold; jump block18(a) | block24: cold; v18 = landingpad; jump block17(v18)");
    let (f, _) = split_and_analyze(&m, "f");
    same_behavior(&m, "f", &f, &[0, 1, 2, 3, 99]);
}

#[test]
fn parent_and_handler_cleanups_share_a_resume_in_either_order() {
    let ir = "block0(a: i64):; one = iconst.i64 1; three = iconst.i64 3; try = icmp ult a, three; brif try, block1, block4 | block1:; call @side(a); invoke block3, catch block2 | block2: cold; e = landingpad; call @side(one); invoke block3, unwind block5 | block3:; return | block4: cold; call @side(one); invoke block8, unwind block6 | block5: cold; x = landingpad; jump block7(x) | block6: cold; y = landingpad; jump block7(y) | block7(z: i64): cold; call @drop(a); invoke block10, catch block11 | block8: cold; trap 1 | block9: cold; t = landingpad; call @drop(one); trap 1 | block10: cold; call @_Unwind_Resume(z); invoke block8, catch block9 | block11: cold; u = landingpad; trap 1";
    let mut m = fn_mod("@f(i64) export nounwind", ir);
    let (id, f) = (m.decls.func_by_name("f").unwrap(), func(&m, "f"));
    let (handler, inner, outer, term) = (block(f, 2), block(f, 5), block(f, 6), block(f, 9));
    for (ii, oi) in [(5, 6), (6, 5)] {
        if ii == 6 { m.bodies[id.index()].as_mut().unwrap().layout.swap(5, 6); }
        let mut f = func(&m, "f").clone();
        split_colors(&mut f, &m.decls).unwrap();
        let eh = analyze(&f, &m.decls).unwrap().unwrap();
        assert_eq!((eh.pad(term).unwrap().region, eh.pad(handler).unwrap().dest, eh.pad(inner).unwrap().region, eh.pad(outer).unwrap().region, eh.dropped.as_slice()),
            (Color::Parent, Some(Dest::Pad(term)), Color::Catch(handler), Color::Parent, &[block(&f, 7)][..]));
        assert_eq!(tables(&f, &eh), (vec![(-1, None), (0, None), (0, None), (2, Some(ii)), (0, Some(oi)), (-1, None)], vec![(1, 1, 3, 2), (0, 4, 5, 9)]));
        assert_eq!(outline_alike(&m, "f", &[1, 2, 3, 99]).1, [
            "1: side 1, side 1, drop 1, drop 1 -> Err(User(1))", "2: side 2 -> Ok([])",
            "3: side 1, drop 3, drop 1 -> Err(User(1))", "99: side 1, drop 99 -> Err(User(1))",
        ]);
    }
    let bad = fn_mod("@f(i64) export nounwind", &ir.replace("e = landingpad;", "e = landingpad; call @drop(a);"));
    assert!(outline(func(&bad, "f"), &bad.decls).unwrap_err().contains("catch handler unwinds to several places"));
}

#[test]
fn sibling_handlers_resume_through_a_cleanup_in_their_enclosing_handler() {
    let m = f_mod("block0(a: i64):; one = iconst.i64 1; call @side(one); invoke block11, catch block1 | block1: cold; e = landingpad; brif a, block2, block3 | block2: cold; call @side(one); invoke block11, catch block4 | block3: cold; call @side(one); invoke block11, catch block5 | block4: cold; s = landingpad; call @side(one); invoke block11, unwind block6 | block5: cold; t = landingpad; call @side(one); invoke block11, unwind block7 | block6: cold; x = landingpad; jump block8(x) | block7: cold; y = landingpad; jump block8(y) | block8(z: i64): cold; call @_Unwind_Resume(z); invoke block11, unwind block9 | block9: cold; u = landingpad; call @drop(a); call @_Unwind_Resume(u); invoke block11, catch block10 | block10: cold; v = landingpad; call @catch_fn(a, v); return | block11: cold; trap 1");
    let mut f = func(&m, "f").clone();
    split_colors(&mut f, &m.decls).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let (outer, target) = (block(&f, 1), block(&f, 10));
    assert_eq!((eh.pad(block(&f, 9)).unwrap().region, eh.pad(target).unwrap().region), (Color::Catch(outer), Color::Catch(outer)));
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    assert_eq!(o.funclets[catch_idx(&o, target)].returns_to.unwrap().0, catch_idx(&o, outer));
    assert_eq!(runs, ["0: side 1, side 1, side 1, drop 0, catch_fn 0 7 -> Ok([])", "1: side 1, side 1, side 1, drop 1, catch_fn 1 7 -> Ok([])"]);
}

#[test]
fn a_cleanup_in_a_handler_may_unwind_into_an_enclosing_try() {
    let m = f64_mod("block0(a: i64):; call @side(a); invoke block3, catch block4 | block1(v1: i64): cold; v16 = iadd a, a; call @side(v16); jump block2(a) | block2(v2: i64):; return a | block3:; call @side(a); invoke block8, unwind block9 | block4: cold; v3 = landingpad; jump block1(v3) | block5(v4: i64): cold; v5 = iadd a, a; call @drop(a); call @_Unwind_Resume(v4); invoke block6, catch block7 | block6: cold; trap 1 | block7: cold; v6 = landingpad; jump block1(v6) | block8:; call @side(a); invoke block12, catch block13 | block9: cold; v7 = landingpad; jump block5(v7) | block10(v8: i64): cold; call @catch_fn(a, v8); invoke block14, unwind block15 | block11(v9: i64):; call @drop(a); invoke block16, catch block17 | block12:; v11 = imul a, a; v12 = iadd v11, v11; jump block11(v11) | block13: cold; v10 = landingpad; jump block10(v10) | block14: cold; v14 = iadd a, a; jump block11(v14) | block15: cold; v13 = landingpad; jump block5(v13) | block16:; jump block2(v9) | block17: cold; v15 = landingpad; jump block1(v15)");
    outline_alike(&m, "f", &[0, 1, 3, 99]);
}

#[test]
fn normal_code_that_cannot_return_is_copied_into_a_cleanup() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block4 | block1:; brif a, block2, block3 | block2: cold; call @drop(a); invoke block6, unwind block7 | block3:; return | block4: cold; e = landingpad; brif a, block2, block5(e) | block5(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block6: cold; trap 1 | block7: cold; e2 = landingpad; jump block5(e2)");
    let orig = func(&m, "f");
    let c = colors(orig, &m.decls).unwrap();
    for n in [2, 6] { assert_eq!(c.of[block(orig, n).index()].as_slice(), [Color::Parent, Color::Cleanup]); }
    let (f, eh) = split_and_analyze(&m, "f");
    let copy = f.successors(block(&f, 4))[0];
    assert!(f.layout.len() == 10 && copy != block(&f, 2) && matches!(*f.inst(f.terminator(copy).unwrap()), InstData::Jump { .. }));
    use Color::*;
    assert_eq!((eh.color[copy.index()], eh.color[f.successors(copy)[0].index()]), (Some(Cleanup), Some(Cleanup)));
    assert_eq!(colors_of(&f, &eh)[..8], [Some(Parent), Some(Parent), Some(Parent), Some(Parent), Some(Cleanup), Some(Cleanup), Some(Parent), Some(Cleanup)]);
    assert_eq!((eh.pad(block(&f, 7)).unwrap().invoker, tables(&f, &eh), eh.dropped.is_empty()), (block(&f, 2), (vec![(-1, Some(4)), (-1, Some(7))], vec![]), true));
    let (o, runs) = check_both(&m, "f", &f, &[0, 1, 99]);
    assert_eq!(runs, ["0: side 0 -> Ok([])", "1: side 1, drop 1 -> Err(User(1))", "99: side 99, drop 99 -> Err(Unwind(7))"]);
    let cl = o.funclets.last().unwrap();
    let text = forge_ir::print::function_to_string(&cl.func, Some(&m.decls));
    assert!(cl.kind == FuncletKind::Cleanup && text.contains("call @drop") && !text.contains("invoke") && !text.contains("landingpad"));
}

#[test]
fn a_loop_with_parameters_is_copied_into_a_cleanup_once() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block4 | block1:; brif a, block2(a), block3 | block2(n: i64): cold; call @drop(n); invoke block6, unwind block8 | block3:; return | block4: cold; e = landingpad; k = iconst.i64 3; m = iadd a, k; brif a, block2(m), block5(e) | block5(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block6: cold; one = iconst.i64 1; n1 = isub n, one; brif n1, block2(n1), block7 | block7: cold; trap 1 | block8: cold; e2 = landingpad; jump block5(e2)");
    let orig = func(&m, "f");
    let c = colors(orig, &m.decls).unwrap();
    for n in [2, 6, 7] { assert_eq!(c.of[block(orig, n).index()].as_slice(), [Color::Parent, Color::Cleanup]); }
    let (f, eh) = split_and_analyze(&m, "f");
    let (head, latch) = (f.successors(block(&f, 4))[0], f.successors(f.successors(block(&f, 4))[0])[0]);
    assert!(f.layout.len() == 12 && head != block(&f, 2));
    assert_eq!((f.successors(latch)[0], eh.color[head.index()], eh.color[latch.index()], tables(&f, &eh)), (head, Some(Color::Cleanup), Some(Color::Cleanup), (vec![(-1, Some(4)), (-1, Some(8))], vec![])));
    same_behavior(&m, "f", &f, &[0, 1, 5, 99]);
    assert_eq!(outline_alike(&m, "f", &[0, 1, 2, 99]).1, ["0: side 0 -> Ok([])", "1: side 1, drop 4, drop 3, drop 2, drop 1 -> Err(User(1))", "2: side 2, drop 2, drop 1 -> Err(User(1))", "99: side 99, drop 99 -> Err(Unwind(7))"]);
}

#[test]
fn two_cleanups_share_one_copy_of_normal_code() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block5 | block1:; call @drop(a); invoke block2, unwind block6 | block2:; brif a, block3, block4 | block3: cold; k = iconst.i64 2; b = iadd a, k; call @side(b); invoke block8, unwind block9 | block4:; return | block5: cold; e = landingpad; brif a, block3, block7(e) | block6: cold; e1 = landingpad; brif a, block3, block7(e1) | block7(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block8: cold; trap 1 | block9: cold; e2 = landingpad; jump block7(e2)");
    let (f, eh) = split_and_analyze(&m, "f");
    let copy = f.successors(block(&f, 5))[0];
    assert!(f.layout.len() == 12 && copy != block(&f, 3));
    assert_eq!((f.successors(block(&f, 6))[0], eh.color[copy.index()], eh.color[block(&f, 3).index()], tables(&f, &eh)), (copy, Some(Color::Cleanup), Some(Color::Parent), (vec![(-1, Some(5)), (-1, Some(6)), (-1, Some(9))], vec![])));
    same_behavior(&m, "f", &f, &[0, 1, 2, -1, 99]);
    assert_eq!(outline_alike(&m, "f", &[0, 1, -1, 99]).1, ["0: side 0, drop 0 -> Ok([])", "1: side 1, side 3 -> Err(User(1))", "-1: side -1, drop -1, side 1 -> Err(Unwind(7))", "99: side 99, drop 99, side 101 -> Err(User(1))"]);
}

#[test]
fn a_catch_handler_in_normal_code_a_cleanup_reaches_is_refused() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block3 | block1:; jump block2 | block2:; call @drop(a); invoke block4, catch block5 | block3: cold; e = landingpad; jump block2 | block4:; trap 1 | block5: cold; t = landingpad; call @catch_fn(a, t); trap 1");
    assert!(colors(func(&m, "f"), &m.decls).unwrap_err().contains("a catch handler is reached from cleanup code"));
}

#[test]
fn handler_code_that_cannot_return_is_copied_into_a_cleanup_inside_it() {
    let m = f64_mod("block0(a: i64):; call @side(a); invoke block1, catch block2 | block1:; return a | block2: cold; e = landingpad; k = iconst.i64 98; d = iadd a, k; call @drop(d); invoke block3, unwind block5 | block3: cold; brif a, block4, block7 | block4: cold; one = iconst.i64 1; z = iadd a, one; call @side(z); invoke block8, unwind block9 | block5: cold; e1 = landingpad; brif a, block4, block6(e1) | block6(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block7: cold; r = iconst.i64 -1; return r | block8: cold; trap 1 | block9: cold; e2 = landingpad; jump block6(e2)");
    let (f, eh) = split_and_analyze(&m, "f");
    let (in_cl, in_h) = (f.successors(block(&f, 5))[0], f.successors(block(&f, 3))[0]);
    assert!(in_h != in_cl && (in_cl, eh.color[in_cl.index()], eh.color[in_h.index()]) == (block(&f, 4), Some(Color::Cleanup), Some(Color::Catch(block(&f, 2)))));
    assert_eq!(check_both(&m, "f", &f, &[0, 1, 2]).1, ["0: side 0 -> Ok([i64:0])", "1: side 1, drop 99, side 2 -> Err(User(1))", "2: side 2 -> Ok([i64:2])"]);
}

#[test]
fn handler_code_that_can_return_is_not_copied_into_a_cleanup() {
    let m = f64_mod("block0(a: i64):; call @side(a); invoke block1, catch block2 | block1:; return a | block2: cold; e = landingpad; call @drop(a); invoke block3, unwind block4 | block3: cold; call @side(a); r = iconst.i64 -1; return r | block4: cold; e1 = landingpad; brif a, block3, block5(e1) | block5(x: i64): cold; call @_Unwind_Resume(x); trap 1");
    assert!(colors(func(&m, "f"), &m.decls).unwrap_err().contains("cleanup code continues in the code of catch handler"));
}

#[test]
fn a_pad_left_with_the_original_reads_its_values() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block4 | block1:; brif a, block2, block3 | block2: cold; k = iconst.i64 5; v = iadd a, k; call @drop(v); invoke block6, unwind block7 | block3:; return | block4: cold; e = landingpad; brif a, block2, block5(e) | block5(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block6: cold; trap 1 | block7: cold; e2 = landingpad; call @side(v); jump block5(e2)");
    let (f, eh) = split_and_analyze(&m, "f");
    assert!(f.successors(block(&f, 4))[0] != block(&f, 2));
    assert_eq!((f.layout.len(), eh.pad(block(&f, 7)).unwrap().invoker, tables(&f, &eh)), (10, block(&f, 2), (vec![(-1, Some(4)), (-1, Some(7))], vec![])));
    same_behavior(&m, "f", &f, &[0, 1, -4, 94]);
    assert_eq!(outline_alike(&m, "f", &[0, 1, 94]).1, ["0: side 0 -> Ok([])", "1: side 1, drop 6 -> Err(User(1))", "94: side 94, drop 99, side 99 -> Err(Unwind(7))"]);
}

#[test]
fn a_pad_left_with_the_original_continues_in_a_copy_of_its_own() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block4 | block1:; brif a, block2, block3 | block2: cold; k = iconst.i64 5; v = iadd a, k; call @drop(v); invoke block6, unwind block7 | block3:; return | block4: cold; e = landingpad; brif a, block2, block5(e) | block5(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block6: cold; call @cannot_unwind(); call @side(v); trap 1 | block7: cold; e2 = landingpad; jump block6");
    let (f, eh) = split_and_analyze(&m, "f");
    let (copy, after_pad) = (f.successors(block(&f, 4))[0], f.successors(block(&f, 7))[0]);
    assert!(f.layout.len() == 11 && after_pad != block(&f, 6) && after_pad != f.successors(copy)[0] && eh.color[after_pad.index()] == Some(Color::Cleanup));
    same_behavior(&m, "f", &f, &[0, 1, -4, 94]);
    assert_eq!(outline_alike(&m, "f", &[0, 1, 94]).1, ["0: side 0 -> Ok([])", "1: side 1, drop 6, side 6 -> Err(User(1))", "94: side 94, drop 99, side 99 -> Err(User(1))"]);
}

#[test]
fn a_pad_left_with_the_original_may_continue_in_the_copy() {
    let m = f_mod("block0(a: i64):; call @side(a); invoke block1, unwind block4 | block1:; brif a, block2(a), block3 | block2(n: i64): cold; k = iconst.i64 5; v = iadd n, k; call @drop(v); invoke block6, unwind block7 | block3:; return | block4: cold; e = landingpad; brif a, block2(a), block5(e) | block5(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block6: cold; trap 1 | block7: cold; e2 = landingpad; call @side(v); one = iconst.i64 1; n2 = iadd n, one; jump block2(n2)");
    let (f, _) = split_and_analyze(&m, "f");
    let copy = f.successors(block(&f, 4))[0];
    assert!(f.layout.len() == 10 && copy != block(&f, 2) && f.successors(block(&f, 7))[0] == copy);
    same_behavior(&m, "f", &f, &[0, 1, -4, 2]);
    assert_eq!(outline_alike(&m, "f", &[0, 1, 94]).1, ["0: side 0 -> Ok([])", "1: side 1, drop 6 -> Err(User(1))", "94: side 94, drop 99, side 99, drop 100 -> Err(User(1))"]);
}

#[test]
fn catch_code_shared_with_a_cleanup_gets_its_copy_first() {
    let m = f64_mod("block0(a: i64):; call @side(a); invoke block1, catch block2 | block1:; brif a, block4, block5 | block2: cold; e = landingpad; jump block3 | block3: cold; call @cannot_unwind(); jump block4 | block4: cold; k = iconst.i64 99; call @drop(k); invoke block6, unwind block7 | block5:; k2 = iconst.i64 2; call @side(k2); invoke block8, unwind block9 | block6: cold; trap 1 | block7: cold; e7 = landingpad; k7 = iconst.i64 77; call @side(k7); jump block10(e7) | block8:; return a | block9: cold; e9 = landingpad; brif a, block3, block10(e9) | block10(x: i64): cold; call @_Unwind_Resume(x); trap 1");
    let orig = func(&m, "f");
    let c = colors(orig, &m.decls).unwrap();
    assert_eq!(c.of[block(orig, 3).index()].as_slice(), [Color::Cleanup, Color::Catch(block(orig, 2))]);
    assert_eq!(c.of[block(orig, 4).index()].as_slice(), [Color::Parent, Color::Cleanup]);
    let (f, eh) = split_and_analyze(&m, "f");
    let handler = f.successors(block(&f, 2))[0];
    assert!(handler != block(&f, 3) && eh.color[handler.index()] == Some(Color::Catch(block(&f, 2))) && f.successors(handler)[0] == block(&f, 4) && f.successors(block(&f, 3))[0] != block(&f, 4));
    assert_eq!(check_both(&m, "f", &f, &[0, 1, 5]).1, ["0: side 0, side 2 -> Ok([i64:0])", "1: side 1, drop 99, side 77 -> Err(Unwind(7))", "5: side 5, drop 99, side 77 -> Err(Unwind(7))"]);
}

#[test]
fn catch_code_inside_a_handler_shared_with_a_cleanup_gets_its_copy_first() {
    let m = f64_mod("block0(a: i64):; call @catch_fn(a, a); invoke block1, catch block2 | block1:; brif a, block5, block8 | block2: cold; e = landingpad; call @side(a); invoke block3, catch block4 | block3: cold; call @drop(a); invoke block12, unwind block6 | block4: cold; e2 = landingpad; jump block11 | block5: cold; k = iconst.i64 98; b = iadd a, k; call @drop(b); invoke block9, unwind block10 | block6: cold; e3 = landingpad; brif a, block11, block7(e3) | block7(x: i64): cold; call @_Unwind_Resume(x); trap 1 | block8:; return a | block9: cold; trap 1 | block10: cold; e4 = landingpad; k3 = iconst.i64 77; call @side(k3); jump block7(e4) | block11: cold; call @cannot_unwind(); jump block5 | block12: cold; jump block8");
    let (f, eh) = split_and_analyze(&m, "f");
    let inner = f.successors(block(&f, 4))[0];
    assert!(inner != block(&f, 11) && eh.color[inner.index()] == Some(Color::Catch(block(&f, 4))) && f.successors(inner)[0] == block(&f, 5));
    assert_eq!(check_both(&m, "f", &f, &[0, 1, 2, 7, 99]).1, [
        "0: catch_fn 0 0, side 0, drop 0 -> Ok([i64:0])", "1: catch_fn 1 1, side 1, drop 99, side 77 -> Err(Unwind(7))",
        "2: catch_fn 2 2, side 2, drop 2 -> Ok([i64:2])", "7: catch_fn 7 7, drop 105 -> Err(User(1))",
        "99: catch_fn 99 99, side 99, drop 99, drop 197 -> Err(User(1))",
    ]);
}

#[test]
fn nested_diamonds_are_copied_into_a_cleanup_once() {
    let depth = 12;
    let mut body = String::from("block0(a: i64):; call @side(a); invoke block1, unwind block2 | block1:; brif a, block4, block3 | block2: cold; e = landingpad; brif a, block4, block5(e) | block3:; return | block5(x: i64): cold; call @_Unwind_Resume(x); trap 1");
    let mut head = 4;
    for d in 0..depth {
        let (l, r, j, pad) = (6 + 3 * d, 7 + 3 * d, 8 + 3 * d, 1000 + d);
        body += &format!(" | block{head}: cold; brif a, block{l}, block{r} | block{l}: cold; call @drop(a); invoke block{j}, unwind block{pad} | block{pad}: cold; e{pad} = landingpad; jump block5(e{pad}) | block{r}: cold; jump block{j}");
        head = j;
    }
    body += &format!(" | block{head}: cold; trap 1");
    let m = f_mod(&body);
    let before = func(&m, "f").layout.len();
    let (f, _) = split_and_analyze(&m, "f");
    assert_eq!(f.layout.len(), before + 3 * depth + 1);
    same_behavior(&m, "f", &f, &[0, 1, 2]);
}
