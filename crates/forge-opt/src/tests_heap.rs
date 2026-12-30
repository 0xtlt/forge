//! Tests of the passes that decide where a heap buffer lives, or that it
//! does not have to: `heap2stack::run_bounded_module`, `dead_buffer` and
//! `sret_partial`. The programs run on an allocator that counts its blocks
//! and refuses to free what it did not make.

use std::cell::RefCell;

use forge_interp::{Interpreter, Trap, Val};
use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;
use forge_ir::{FuncId, InstData, Module};
use rustc_hash::FxHashMap;

use crate::OptLevel;

const DECLS: &str = r#"
unwind
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_realloc(i64, i64, i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @_RNvNtCs0_5alloc7raw_vec12handle_error(i64, i64) import cold
decl @_Unwind_Resume(i64) import cold noreturn
decl @step(i64) import
decl @show(i64) import
"#;

fn module(body: &str) -> Module {
    let m = parse_module(&format!("{DECLS}{body}")).unwrap();
    verify_module(&m).unwrap();
    m
}

/// The values returned, or why there are none.
type Outcome = Result<Vec<u64>, String>;

/// What a run did: the result, and what the allocator and `show` saw.
#[derive(Debug, Default, PartialEq, Clone)]
struct Ran {
    result: Option<Outcome>,
    allocated: u32,
    freed: u32,
    shown: Vec<u64>,
    steps: u32,
}

impl Ran {
    /// All but how often memory was asked for.
    fn seen(&self) -> (&Option<Outcome>, &[u64], u32) {
        (&self.result, &self.shown, self.steps)
    }
}

/// Runs `name`. `step(stop)` unwinds; allocations of more than `most` bytes
/// fail.
fn run(m: &Module, name: &str, args: &[u64], stop: u64, most: u64) -> Ran {
    let ran = RefCell::new(Ran::default());
    let live: RefCell<FxHashMap<u64, (u64, u64)>> = RefCell::default();
    let make = |mem: &mut forge_interp::Memory, size: u64, align: u64, zero: bool| {
        if size > most {
            return Ok(0);
        }
        // Away from the 16 bytes every block is aligned to.
        let p = mem.malloc(size + align)?;
        let p = p.next_multiple_of(align);
        let byte = if zero { 0 } else { 0xa5 };
        for k in 0..size {
            mem.write_uint(p + k, 1, byte)?;
        }
        ran.borrow_mut().allocated += 1;
        assert!(live.borrow_mut().insert(p, (size, align)).is_none());
        Ok::<u64, Trap>(p)
    };
    let gone = |p: u64, size: u64, align: u64| {
        assert_eq!(live.borrow_mut().remove(&p), Some((size, align)), "free of {p:#x}, which was not made like that");
        ran.borrow_mut().freed += 1;
    };
    let result = {
        let mut it = Interpreter::new(m);
        it.step_limit = 10_000_000;
        it.register_host("__rust_alloc", |mem, a| Ok(vec![Val::u64(make(mem, a[0].bits as u64, a[1].bits as u64, false)?)]));
        it.register_host("__rust_alloc_zeroed", |mem, a| Ok(vec![Val::u64(make(mem, a[0].bits as u64, a[1].bits as u64, true)?)]));
        it.register_host("__rust_dealloc", |_, a| {
            gone(a[0].bits as u64, a[1].bits as u64, a[2].bits as u64);
            Ok(vec![])
        });
        it.register_host("__rust_realloc", |mem, a| {
            let [p, old, align, new] = [0, 1, 2, 3].map(|k| a[k].bits as u64);
            let q = make(mem, new, align, false)?;
            if q != 0 {
                mem.copy(q, p, old.min(new))?;
                gone(p, old, align);
            }
            Ok(vec![Val::u64(q)])
        });
        it.register_host("_RNvNtCs0_5alloc7raw_vec12handle_error", |_, a| {
            Err(Trap::User(if a[0].bits == 0 { 100 } else { 200 }))
        });
        it.register_host("step", |_, a| {
            ran.borrow_mut().steps += 1;
            if a[0].bits as u64 == stop { Err(Trap::Unwind(77)) } else { Ok(vec![]) }
        });
        it.register_host("show", |_, a| {
            ran.borrow_mut().shown.push(a[0].bits as u64);
            Ok(vec![])
        });
        let id = m.decls.func_by_name(name).unwrap();
        let args: Vec<Val> = args.iter().map(|&a| Val::u64(a)).collect();
        it.call(id, &args)
    };
    let ok = result.is_ok();
    let mut ran = ran.into_inner();
    ran.result = Some(result.map(|r| r.iter().map(|v| v.bits as u64).collect()).map_err(|t| format!("{t:?}")));
    if ok || ran.result == Some(Err("Unwind(77)".into())) {
        assert_eq!(live.borrow().len(), 0, "{name}({args:?}) leaks\n{m}");
    }
    ran
}

const NONE: u64 = u64::MAX;

/// Runs `name` in both: they must do the same but for the allocations.
/// Returns how many each made.
fn same(a: &Module, b: &Module, name: &str, args: &[u64], stop: u64, most: u64) -> (u32, u32) {
    let (x, y) = (run(a, name, args, stop, most), run(b, name, args, stop, most));
    assert_eq!(x.seen(), y.seen(), "{name}({args:?}), stop {stop}, most {most}\n{b}");
    (x.allocated, y.allocated)
}

fn text(m: &Module, name: &str) -> String {
    let all = m.to_string();
    let at = all.find(&format!("func @{name}(")).unwrap_or_else(|| panic!("no {name} in\n{m}"));
    let end = all[at..].find("\n}\n").unwrap();
    all[at..at + end].to_string()
}

fn optimized(m: &Module, level: OptLevel) -> Module {
    let mut o = m.clone();
    crate::optimize_module(&mut o, level);
    verify_module(&o).unwrap_or_else(|e| panic!("{e}\n{o}"));
    o
}

mod bounded {
    use super::*;

    /// `vec![!0; n]`, some writes, a sum of all.
    const MARKS: &str = r#"
func @marks(i64) -> i64 export {
block0(n: i64):
  align = iconst.i64 8
  k3 = iconst.i64 3
  zero = iconst.i64 0
  one = iconst.i64 1
  bytes = ishl n, k3
  brif bytes, block1, block3(align)
block1:
  v4 = call @__rust_alloc(bytes, align)
  brif v4, block3(v4), block2
block2: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, bytes)
  trap 1
block3(p: i64):
  ff = iconst.i8 255
  memset p, ff, bytes
  jump block4(zero)
block4(i: i64):
  v10 = icmp ult i, n
  brif v10, block5, block6(zero, zero)
block5:
  v11 = imul i, i
  v12 = urem v11, n
  v13 = ishl v12, k3
  v14 = iadd p, v13
  store i, v14
  v15 = iadd i, one
  jump block4(v15)
block6(j: i64, sum: i64):
  v20 = icmp ult j, n
  brif v20, block7, block8
block7:
  v21 = ishl j, k3
  v22 = iadd p, v21
  v23 = load.i64 v22
  v24 = iadd sum, v23
  v25 = iadd j, one
  jump block6(v25, v24)
block8:
  brif bytes, block9, block10
block9:
  call @__rust_dealloc(p, bytes, align)
  jump block10
block10:
  return sum
}
"#;

    const SMALL: [u64; 5] = [0, 1, 16, 99, 128];
    const LARGE: [u64; 3] = [129, 256, 2000];

    #[test]
    fn small_requests_stay_off_the_heap() {
        let m = module(MARKS);
        for level in [OptLevel::O2, OptLevel::O3] {
            let o = optimized(&m, level);
            assert!(text(&o, "marks").contains("slot 1024 align 16"), "{o}");
            for n in SMALL {
                assert_eq!(same(&m, &o, "marks", &[n], NONE, NONE), ((n != 0) as u32, 0), "{n}");
            }
            for n in LARGE {
                assert_eq!(same(&m, &o, "marks", &[n], NONE, NONE), (1, 1), "{n}");
            }
            // The heap's failure is still reported; the slot has none.
            assert_eq!(run(&o, "marks", &[129], NONE, 1024).result, Some(Err("User(200)".into())));
            assert_eq!(run(&o, "marks", &[128], NONE, 0).result, run(&m, "marks", &[128], NONE, NONE).result);
        }
    }

    /// A profile of the program before the slot does not say how often a
    /// buffer is in it: no side of the new tests may end up as never run.
    #[test]
    fn profiled_programs_keep_both_sides_warm() {
        let mut m = module(MARKS);
        let id = m.decls.func_by_name("marks").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        // 1,000 calls with `n = 16`, so always in the slot.
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![0; f.blocks.len()];
        for (b, count) in f.layout.iter().zip([
            1000, 1000, 0, 1000, 17000, 16000, 17000, 16000, 1000, 1000, 1000,
        ]) {
            f.pgo_block_counts[b.index()] = count;
        }
        crate::heap2stack::run_bounded_module(&mut m, OptLevel::O2, None);
        let t = text(&m, "marks");
        assert!(t.contains("slot 1024"), "{t}");
        let f = m.body(id).unwrap();
        let mut returned = 0;
        for &b in &f.layout {
            let (block, count) = (&f.blocks[b.index()], f.pgo_block_counts[b.index()]);
            let end = f.terminator(b).map(|i| f.inst(i));
            // Only the failed allocation never ran.
            let never = matches!(end, Some(InstData::Trap { .. }));
            assert_eq!(
                (block.cold, count == 0),
                (never, never),
                "{b:?} {count}\n{t}"
            );
            if matches!(end, Some(InstData::Return { .. })) {
                returned += count;
            }
        }
        assert_eq!(returned, 1000, "{t}");
    }

    /// It runs after the passes that choose the form of a loop for its
    /// registers (`i` from `i + 1`), and leaves that form alone.
    #[test]
    fn the_loops_stay_as_they_are() {
        let from = "  store i, v14\n  v15 = iadd i, one\n";
        assert!(MARKS.contains(from));
        let m = module(&MARKS.replace(from, "  v15 = iadd i, one\n  v16 = isub v15, one\n  store v16, v14\n"));
        let mut o = m.clone();
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        let t = text(&o, "marks");
        assert!(t.contains("slot 1024") && t.contains("isub"), "{t}");
        assert_eq!(same(&m, &o, "marks", &[99], NONE, NONE), (1, 0));
    }

    #[test]
    fn slower_levels_only() {
        let o = optimized(&module(MARKS), OptLevel::O1);
        assert!(!text(&o, "marks").contains("slot 1024"), "{o}");
        for size in ["opt_size s", "opt_size z"] {
            let src = MARKS.replace("export {\n", &format!("export {{\n  {size}\n"));
            let o = optimized(&module(&src), OptLevel::O2);
            assert!(!text(&o, "marks").contains("slot 1024"), "{o}");
        }
    }

    #[test]
    fn zeroed_memory_is_zero() {
        let m = module(&MARKS.replace("@__rust_alloc(", "@__rust_alloc_zeroed(").replace("  memset p, ff, bytes\n", ""));
        let o = optimized(&m, OptLevel::O2);
        for n in SMALL {
            assert_eq!(same(&m, &o, "marks", &[n], NONE, NONE).1, 0, "{n}");
        }
        for n in LARGE {
            assert_eq!(same(&m, &o, "marks", &[n], NONE, NONE).1, 1, "{n}");
        }
    }

    /// The same buffer with a call that may unwind while it is there.
    const UNWINDS: &str = r#"
func @careful(i64) -> i64 export {
block0(n: i64):
  align = iconst.i64 8
  k3 = iconst.i64 3
  zero = iconst.i64 0
  one = iconst.i64 1
  bytes = ishl n, k3
  brif bytes, block1, block3(align)
block1:
  v4 = call @__rust_alloc(bytes, align)
  brif v4, block3(v4), block2
block2: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, bytes)
  trap 1
block3(p: i64):
  jump block4(zero, zero)
block4(i: i64, sum: i64):
  v10 = icmp ult i, n
  brif v10, block5, block8
block5:
  v13 = ishl i, k3
  v14 = iadd p, v13
  store i, v14
  call @step(i)
  invoke block6, unwind block11
block6:
  v15 = load.i64 v14
  v16 = iadd sum, v15
  v17 = iadd i, one
  jump block4(v17, v16)
block8:
  brif bytes, block9, block10
block9:
  call @__rust_dealloc(p, bytes, align)
  jump block10
block10:
  return sum
block11: cold
  v30 = landingpad
  brif bytes, block12, block13
block12: cold
  call @__rust_dealloc(p, bytes, align)
  jump block13
block13: cold
  call @_Unwind_Resume(v30)
  trap 1
}
"#;

    #[test]
    fn unwinding_frees_the_heap_only() {
        let m = module(UNWINDS);
        let o = optimized(&m, OptLevel::O2);
        assert!(text(&o, "careful").contains("slot 1024 align 16"), "{o}");
        for (n, made) in [(0, 0), (1, 0), (64, 0), (128, 0), (129, 1), (500, 1)] {
            for stop in [0, n / 2, NONE] {
                let (_, b) = same(&m, &o, "careful", &[n], stop, NONE);
                assert_eq!(b, made, "{n} {stop}");
                // (`run` has seen that nothing leaks and nothing else is freed.)
                assert_eq!(run(&o, "careful", &[n], stop, NONE).freed, made);
            }
        }
    }

    /// `alloc(Layout)` with a size and an alignment from anywhere.
    const LAYOUT: &str = r#"
func @layout(i64, i64) -> i64 export {
block0(size: i64, align: i64):
  v4 = call @__rust_alloc(size, align)
  brif v4, block3, block2
block2: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block3:
  v5 = iconst.i8 3
  memset v4, v5, size
  v6 = iconst.i64 1
  v7 = isub align, v6
  v8 = load.i8 v4
  v9 = uext.i64 v8
  call @__rust_dealloc(v4, size, align)
  v10 = iadd v7, v9
  return v10
}
"#;

    #[test]
    fn large_alignments_go_to_the_heap() {
        let m = module(LAYOUT);
        let o = optimized(&m, OptLevel::O2);
        for size in [1, 8, 1000, 1024, 1025, 4096] {
            for align in [1, 8, 16, 32, 64, 4096] {
                let heap = size > 1024 || align > 16;
                assert_eq!(same(&m, &o, "layout", &[size, align], NONE, NONE), (1, heap as u32), "{size} {align}");
            }
        }
        // Known to be too large: nothing to choose.
        let wide = MARKS.replace("align = iconst.i64 8", "align = iconst.i64 32");
        assert!(!text(&optimized(&module(&wide), OptLevel::O2), "marks").contains("slot"), "align 32");
    }

    /// Each changes one thing in `MARKS` that lets the buffer out.
    #[test]
    fn escaping_buffers_stay_on_the_heap() {
        let cases = [
            ("returned", "block9:\n  call @__rust_dealloc(p, bytes, align)\n  jump block10\nblock10:\n  return sum", "block9:\n  jump block10\nblock10:\n  return p"),
            ("stored", "  memset p, ff, bytes\n", "  memset p, ff, bytes\n  g = symbol_addr @cell\n  store p, g\n"),
            ("stored in itself", "  store i, v14\n", "  store p, v14\n"),
            ("handed out", "  memset p, ff, bytes\n", "  memset p, ff, bytes\n  call @show(p)\n"),
            ("its address", "  return sum", "  v40 = bxor p, sum\n  return v40"),
            ("volatile", "  store i, v14\n", "  store volatile i, v14\n"),
            ("atomic", "  store i, v14\n", "  atomic_store seqcst i, v14\n"),
            ("grown", "block9:\n", "block9:\n  q = call @__rust_realloc(p, bytes, align, bytes)\n  call @show(q)\n"),
        ];
        for (what, from, to) in cases {
            assert!(MARKS.contains(from), "{what}");
            let src = format!("data @cell local data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\n{}", MARKS.replace(from, to));
            let mut o = module(&src);
            crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
            assert!(!text(&o, "marks").contains("slot"), "{what}\n{o}");
        }
        let mut o = module(MARKS);
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        assert!(text(&o, "marks").contains("slot 1024"), "{o}");
    }

    /// A function that may be entered again would pay for a slot per level.
    #[test]
    fn recursive_functions_get_no_slot() {
        let call = |how: &str| MARKS.replace("  memset p, ff, bytes\n", &format!("  memset p, ff, bytes\n{how}"));
        let slots = |src: &str| {
            let mut o = module(src);
            crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
            text(&o, "marks").contains("slot 1024")
        };
        let below = "  less = isub n, one\n";
        assert!(!slots(&call(&format!("{below}  r = call @marks(less)\n"))), "calls itself");
        let other = "func @other(i64) -> i64 local {\nblock0(v0: i64):\n  v1 = call @marks(v0)\n  return v1\n}\n";
        assert!(!slots(&format!("{}{other}", call(&format!("{below}  r = call @other(less)\n")))), "through another");
        assert!(slots(&format!("{}{other}", call(""))), "only called by it");
        // An unknown function may call back one whose address is known.
        assert!(slots(&call("  call @show(n)\n")), "nobody has its address");
        let table = "data @table local rodata align 8 zero 8 reloc 0 @marks\n";
        assert!(!slots(&format!("{}{table}", call("  call @show(n)\n"))), "called back");
    }

    /// `vec![x; n]` in a loop: zeroed memory when `x` is zero.
    #[test]
    fn one_of_two_allocations_per_turn() {
        let src = r#"
func @turns(i64) -> i64 export {
block0(n: i64):
  align = iconst.i64 8
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  last = iadd n, one
  bytes = ishl last, three
  jump block1(zero, zero)
block1(x: i64, sum: i64):
  c = icmp ult x, three
  brif c, block2, block9
block2:
  brif x, block3, block5
block3:
  p = call @__rust_alloc(bytes, align)
  brif p, block4, block8
block4:
  memset p, zero8, bytes
  store x, p
  jump block7(p)
block5:
  q = call @__rust_alloc_zeroed(bytes, align)
  brif q, block7(q), block8
block7(r: i64):
  o = ishl n, three
  a = iadd r, o
  y = load.i64 a
  y1 = iadd y, n
  store y1, a
  z = load.i64 r
  s = iadd sum, z
  s2 = iadd s, y
  call @__rust_dealloc(r, bytes, align)
  x1 = iadd x, one
  jump block1(x1, s2)
block8: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, bytes)
  trap 1
block9:
  return sum
}
"#
        .replace("  last = iadd", "  zero8 = iconst.i8 0\n  last = iadd");
        let m = module(&src);
        let o = optimized(&m, OptLevel::O2);
        assert_eq!(text(&o, "turns").matches("slot 1024").count(), 1, "{o}");
        for n in [0, 5, 127] {
            assert_eq!(same(&m, &o, "turns", &[n], NONE, NONE), (3, 0), "{n}");
        }
        assert_eq!(same(&m, &o, "turns", &[128], NONE, NONE), (3, 3));
    }

    /// The last buffer is still in use when the next one is made.
    #[test]
    fn buffers_that_overlap_do_not_share_a_slot() {
        let src = r#"
func @swap(i64, i64) -> i64 export {
block0(n: i64, rounds: i64):
  align = iconst.i64 8
  zero = iconst.i64 0
  one = iconst.i64 1
  k8 = iconst.i64 8
  bytes = iadd n, k8
  p0 = call @__rust_alloc(bytes, align)
  store n, p0
  jump block1(p0, zero)
block1(p: i64, r: i64):
  c = icmp ult r, rounds
  brif c, block2, block3
block2:
  q = call @__rust_alloc(bytes, align)
  store r, q
  x = load.i64 p
  y = load.i64 q
  s = iadd x, y
  store s, q
  call @__rust_dealloc(p, bytes, align)
  r1 = iadd r, one
  jump block1(q, r1)
block3:
  z = load.i64 p
  call @__rust_dealloc(p, bytes, align)
  return z
}
"#;
        let m = module(src);
        let o = optimized(&m, OptLevel::O2);
        for args in [[8, 0], [8, 1], [8, 5], [5000, 3]] {
            same(&m, &o, "swap", &args, NONE, NONE);
        }
    }

    /// Two slots at most, and no more than the function's share.
    #[test]
    fn the_stack_has_a_budget() {
        let one = |k: usize| {
            format!(
                "  a{k} = call @__rust_alloc(size, align)\n  store size, a{k}\n  x{k} = load.i64 a{k}\n  call @show(x{k})\n  call @__rust_dealloc(a{k}, size, align)\n"
            )
        };
        let body: String = (0..5).map(one).collect();
        let src = |head: &str| format!("func @many(i64) export {{\n{head}block0(size: i64):\n  align = iconst.i64 8\n{body}  return\n}}\n");
        let slots = |src: &str| {
            let mut o = module(src);
            crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
            verify_module(&o).unwrap();
            text(&o, "many").matches("slot 1024").count()
        };
        assert_eq!(slots(&src("")), 2);
        assert_eq!(slots(&src("  heap_promoted 3000\n")), 1);
        assert_eq!(slots(&src("  heap_promoted 4000\n")), 0);
    }

    /// `r = (p + n) - ((p + i) - (p + j))` is still a pointer into the buffer,
    /// not an integer distance. Returning `r` must keep the buffer on the heap.
    #[test]
    fn pointer_minus_distance_return() {
        let ret_src = r#"
func @h2s_return(i64, i64, i64, i64) -> i64 export {
block0(size: i64, n: i64, i: i64, j: i64):
  align = iconst.i64 8
  val = iconst.i64 42
  p = call @__rust_alloc(size, align)
  brif p, block2, block1
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block2:
  store val, p
  pn = iadd p, n
  pi = iadd p, i
  pj = iadd p, j
  d = isub pi, pj
  r = isub pn, d
  brif n, block4, block3
block3:
  call @__rust_dealloc(p, size, align)
  return val
block4:
  return r
}
func @h2s_return_caller(i64, i64, i64, i64) -> i64 export {
block0(size: i64, n: i64, i: i64, j: i64):
  align = iconst.i64 8
  q = call @h2s_return(size, n, i, j)
  x = load.i64 q
  call @__rust_dealloc(q, size, align)
  return x
}
"#;
        let m = module(ret_src);
        let mut o = m.clone();
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        verify_module(&o).unwrap();
        assert!(!text(&o, "h2s_return").contains("slot"), "return via r leaked stack slot\n{o}");
        assert_eq!(same(&m, &o, "h2s_return_caller", &[64, 8, 8, 0], NONE, NONE), (1, 1));
    }

    /// Loads through `r = (p + n) - ((p + i) - (p + j))` must stay tracked in
    /// the web (overlapping lifetime and volatile load).
    #[test]
    fn pointer_minus_distance_load() {
        let load_src = r#"
func @h2s_load(i64, i64, i64, i64) -> i64 export {
block0(size: i64, n: i64, i: i64, j: i64):
  align = iconst.i64 8
  zero = iconst.i64 0
  one = iconst.i64 1
  v42 = iconst.i64 42
  v99 = iconst.i64 99
  jump block1(zero, zero)
block1(k: i64, prev: i64):
  p = call @__rust_alloc(size, align)
  brif p, block3, block2
block2: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block3:
  brif k, block5, block4
block4:
  store v42, p
  pn = iadd p, n
  pi = iadd p, i
  pj = iadd p, j
  d = isub pi, pj
  r = isub pn, d
  jump block1(one, r)
block5:
  store v99, p
  x = load.i64 prev
  call @__rust_dealloc(p, size, align)
  call @__rust_dealloc(prev, size, align)
  return x
}
"#;
        let m = module(load_src);
        let mut o = m.clone();
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        verify_module(&o).unwrap();
        assert!(!text(&o, "h2s_load").contains("slot"), "load via r overlapped stack slot\n{o}");
        assert_eq!(same(&m, &o, "h2s_load", &[64, 8, 8, 0], NONE, NONE), (2, 2));

        let mut o = module(&MARKS.replace(
            "  store i, v14\n",
            "  pn = iadd p, n\n  pi = iadd p, n\n  pj = iadd p, zero\n  d = isub pi, pj\n  r = isub pn, d\n  vl = load.i64 volatile r\n  store vl, v14\n",
        ));
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        assert!(!text(&o, "marks").contains("slot"), "volatile load via r\n{o}");
    }

    /// Stores through `r = (p + n) - ((p + i) - (p + j))` must stay tracked in
    /// the web (overlapping lifetime and volatile store).
    #[test]
    fn pointer_minus_distance_store() {
        let store_src = r#"
func @h2s_store(i64, i64, i64, i64) -> i64 export {
block0(size: i64, n: i64, i: i64, j: i64):
  align = iconst.i64 8
  zero = iconst.i64 0
  one = iconst.i64 1
  v42 = iconst.i64 42
  v99 = iconst.i64 99
  jump block1(zero, zero)
block1(k: i64, prev: i64):
  p = call @__rust_alloc(size, align)
  brif p, block3, block2
block2: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block3:
  brif k, block5, block4
block4:
  pn = iadd p, n
  pi = iadd p, i
  pj = iadd p, j
  d = isub pi, pj
  r = isub pn, d
  jump block1(one, r)
block5:
  store v99, p
  store v42, prev
  x = load.i64 p
  call @__rust_dealloc(p, size, align)
  call @__rust_dealloc(prev, size, align)
  return x
}
"#;
        let m = module(store_src);
        let mut o = m.clone();
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        verify_module(&o).unwrap();
        assert!(!text(&o, "h2s_store").contains("slot"), "store via r overlapped stack slot\n{o}");
        assert_eq!(same(&m, &o, "h2s_store", &[64, 8, 8, 0], NONE, NONE), (2, 2));

        let mut o = module(&MARKS.replace(
            "  store i, v14\n",
            "  pn = iadd p, n\n  pi = iadd p, n\n  pj = iadd p, zero\n  d = isub pi, pj\n  r = isub pn, d\n  store volatile i, r\n  store i, v14\n",
        ));
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        assert!(!text(&o, "marks").contains("slot"), "volatile store via r\n{o}");
    }

    /// `p - phi(p, 0)` evaluates to `p` on the null edge and is not a base-cancelling
    /// distance; returning it must keep the buffer on the heap.
    #[test]
    fn pointer_minus_phi_null_stays_on_heap() {
        let null_src = r#"
func @h2s_null(i64, i64, i64) -> i64 export {
block0(size: i64, c: i64, k: i64):
  align = iconst.i64 8
  zero = iconst.i64 0
  val = iconst.i64 42
  p = call @__rust_alloc(size, align)
  brif p, block2, block1
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block2:
  store val, p
  brif c, block3(p), block3(zero)
block3(q: i64):
  d = isub p, q
  brif k, block4, block5
block4:
  call @__rust_dealloc(p, size, align)
  return val
block5:
  return d
}
func @h2s_null_caller(i64, i64, i64) -> i64 export {
block0(size: i64, c: i64, k: i64):
  align = iconst.i64 8
  q = call @h2s_null(size, c, k)
  x = load.i64 q
  call @__rust_dealloc(q, size, align)
  return x
}
"#;
        let m = module(null_src);
        let mut o = m.clone();
        crate::heap2stack::run_bounded_module(&mut o, OptLevel::O2, None);
        verify_module(&o).unwrap();
        assert!(!text(&o, "h2s_null").contains("slot"), "p - phi(p, 0) leaked stack slot\n{o}");
        assert_eq!(same(&m, &o, "h2s_null_caller", &[64, 0, 0], NONE, NONE), (1, 1));
        assert_eq!(same(&m, &o, "h2s_null", &[64, 1, 1], NONE, NONE), (1, 1));
    }

    /// `Vec::from_elem` with a post-allocation `reserve(n)` check on a stack
    /// `Vec` header (`{cap, ptr, len}`): `cap = phi(0 if bytes == 0, n)`
    /// collapses to `n`, folding `n > cap` to false, deleting the unreachable
    /// `do_reserve_and_handle(&mut vec)` call, scalarizing the header slot, and
    /// allowing bounded stack promotion at both O2 and O3.
    #[test]
    fn redundant_post_alloc_reserve_folds_and_promotes_to_stack() {
        let src = r#"
decl @do_reserve_and_handle(i64, i64, i64) import cold
func @from_elem_reserve(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(n: i64):
  k8 = iconst.i64 8
  zero = iconst.i64 0
  one = iconst.i64 1
  neg1 = iconst.i64 -1
  bytes, ovf = umul_overflow n, k8
  brif ovf, block_oom(zero, zero), block_chk
block_chk:
  maxb = iconst.i64 9223372036854775800
  fits = icmp ule bytes, maxb
  brif fits, block_zchk, block_oom(zero, zero)
block_zchk:
  brif bytes, block_alloc, block_empty
block_empty:
  jump block_join(k8, zero)
block_alloc:
  raw = call @__rust_alloc(bytes, k8)
  brif raw, block_join(raw, n), block_oom(k8, bytes)
block_oom(ea: i64, es: i64): cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(ea, es)
  trap 1
block_join(p0: i64, cap0: i64):
  p1 = nonnull.i64 p0
  hdr = stack_addr ss0
  store cap0, hdr
  store p1, hdr+8
  store zero, hdr+16
  cur_len = load.i64 hdr+16
  cur_cap = load.i64 hdr
  avail = isub cur_cap, cur_len
  need = icmp ugt n, avail
  brif need, block_res, block_fill_start(cur_len)
block_res: cold
  call @do_reserve_and_handle(hdr, cur_len, n)
  invoke block_res_ok, unwind block_res_pad
block_res_ok: cold
  len_after = load.i64 hdr+16
  jump block_fill_start(len_after)
block_res_pad: cold
  lp = landingpad
  rcap = load.i64 hdr
  brif rcap, block_res_free, block_res_resume
block_res_free: cold
  rbytes = imul rcap, k8
  rptr = load.i64 hdr+8
  call @__rust_dealloc(rptr, rbytes, k8)
  jump block_res_resume
block_res_resume: cold
  call @_Unwind_Resume(lp)
  trap 1
block_fill_start(len0: i64):
  buf = load.i64 hdr+8
  jump block_fill(len0)
block_fill(i: i64):
  more = icmp ult i, n
  brif more, block_fill_body, block_fill_done(i)
block_fill_body:
  off = imul i, k8
  ep = iadd buf, off
  store neg1, ep
  i1 = iadd i, one
  jump block_fill(i1)
block_fill_done(len1: i64):
  store len1, hdr+16
  jump block_use(zero, zero)
block_use(j: i64, acc: i64):
  umore = icmp ult j, len1
  brif umore, block_use_body, block_exit(acc)
block_use_body:
  call @step(j)
  invoke block_use_ok, unwind block_use_pad
block_use_ok:
  uoff = imul j, k8
  uep = iadd buf, uoff
  v = load.i64 uep
  v2 = iadd v, j
  store v2, uep
  v3 = load.i64 uep
  acc1 = iadd acc, v3
  j1 = iadd j, one
  jump block_use(j1, acc1)
block_exit(res: i64):
  fcap = load.i64 hdr
  brif fcap, block_free, block_ret
block_free:
  fbytes = imul fcap, k8
  fptr = load.i64 hdr+8
  call @__rust_dealloc(fptr, fbytes, k8)
  jump block_ret
block_ret:
  return res
block_use_pad: cold
  ulp = landingpad
  ucap = load.i64 hdr
  brif ucap, block_ufree, block_uresume
block_ufree: cold
  ubytes = imul ucap, k8
  uptr = load.i64 hdr+8
  call @__rust_dealloc(uptr, ubytes, k8)
  jump block_uresume
block_uresume: cold
  call @_Unwind_Resume(ulp)
  trap 1
}
"#;
        let m = module(src);
        for level in [OptLevel::O2, OptLevel::O3] {
            let o = optimized(&m, level);
            let t = text(&o, "from_elem_reserve");
            assert!(!t.contains("@do_reserve_and_handle"), "dead reserve survived at {level:?}:\n{t}");
            assert!(!t.contains("slot 24"), "Vec header slot was not scalarized at {level:?}:\n{t}");
            assert!(t.contains("slot 1024 align 16"), "buffer was not promoted to bounded stack slot at {level:?}:\n{t}");
            for n in SMALL {
                assert_eq!(same(&m, &o, "from_elem_reserve", &[n], NONE, NONE), ((n != 0) as u32, 0), "{level:?} n={n}");
            }
            for n in LARGE {
                assert_eq!(same(&m, &o, "from_elem_reserve", &[n], NONE, NONE), (1, 1), "{level:?} n={n}");
            }
            // Unwind on small and large buffers frees only heap allocations.
            assert_eq!(same(&m, &o, "from_elem_reserve", &[32], 5, NONE), (1, 0), "{level:?} unwind small");
            assert_eq!(same(&m, &o, "from_elem_reserve", &[256], 5, NONE), (1, 1), "{level:?} unwind large");
            assert_eq!(run(&o, "from_elem_reserve", &[129], NONE, 1024).result, Some(Err("User(200)".into())));
        }
    }

    /// When the post-allocation reserve guard is genuinely reachable (`n + 1 > cap`),
    /// the call to `do_reserve_and_handle(&mut vec)` must stay and the buffer
    /// must remain on the heap (never promoted to a bounded stack slot).
    #[test]
    fn live_post_alloc_reserve_keeps_buffer_on_heap() {
        let src = r#"
decl @do_reserve_and_handle(i64, i64, i64) import cold
func @real_reserve(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(n: i64):
  k8 = iconst.i64 8
  zero = iconst.i64 0
  one = iconst.i64 1
  bytes, ovf = umul_overflow n, k8
  brif ovf, block_oom(zero, zero), block_chk
block_chk:
  maxb = iconst.i64 9223372036854775800
  fits = icmp ule bytes, maxb
  brif fits, block_zchk, block_oom(zero, zero)
block_zchk:
  brif bytes, block_alloc, block_empty
block_empty:
  jump block_join(k8, zero)
block_alloc:
  raw = call @__rust_alloc(bytes, k8)
  brif raw, block_join(raw, n), block_oom(k8, bytes)
block_oom(ea: i64, es: i64): cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(ea, es)
  trap 1
block_join(p0: i64, cap0: i64):
  p1 = nonnull.i64 p0
  hdr = stack_addr ss0
  store cap0, hdr
  store p1, hdr+8
  store zero, hdr+16
  want = iadd n, one
  cur_cap = load.i64 hdr
  need = icmp ugt want, cur_cap
  brif need, block_res, block_done
block_res: cold
  call @do_reserve_and_handle(hdr, zero, want)
  jump block_done
block_done:
  fcap = load.i64 hdr
  brif fcap, block_free, block_ret
block_free:
  fbytes = imul fcap, k8
  fptr = load.i64 hdr+8
  call @__rust_dealloc(fptr, fbytes, k8)
  jump block_ret
block_ret:
  return fcap
}
"#;
        let m = module(src);
        for level in [OptLevel::O2, OptLevel::O3] {
            let o = optimized(&m, level);
            let t = text(&o, "real_reserve");
            assert!(t.contains("@do_reserve_and_handle"), "live reserve was wrongly removed at {level:?}:\n{t}");
            assert!(!t.contains("slot 1024"), "escaping header buffer was wrongly promoted at {level:?}:\n{t}");
        }
    }
}

mod products {
    use super::*;

    fn after(src: &str) -> String {
        let mut m = module(src);
        let decls = m.decls.clone();
        let cx = crate::PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        crate::eqprop::run(f, &cx);
        forge_ir::verify::verify_function(f, Some(&decls)).unwrap();
        f.to_string()
    }

    fn check(head: &str, product: &str, test: &str, hits: bool) {
        let src = format!(
            "func @f(i64) -> i64 export {{\nblock0(n: i64):\n  zero = iconst.i64 0\n{head}block1: cold\n  trap 1\nblock2:\n{product}{test}block3:\n  return n\nblock4:\n  return zero\n}}\n"
        );
        let m = module(&src);
        let t = after(&src);
        // The test is of the parameter itself.
        let direct = t.contains("brif v0, block3, block4") || t.contains("icmp ne v0, ") || t.contains("icmp eq v0, ");
        assert_eq!(direct, hits, "{src}\n{t}");
        let o = optimized(&m, OptLevel::O2);
        for n in [0, 1, 2, 5, 1 << 29, 1 << 60, 1 << 61, (1 << 61) - 1, 1 << 62, 1 << 63, u64::MAX, u64::MAX / 24, u64::MAX / 24 + 1] {
            same(&m, &o, "f", &[n], NONE, NONE);
        }
    }

    #[test]
    fn products_that_cannot_wrap_are_zero_with_their_operand() {
        let shifted = "  s = iconst.i64 61\n  hi = ushr n, s\n  brif hi, block1, block2\n";
        let shl = |k: u32| format!("  k = iconst.i64 {k}\n  p = ishl n, k\n");
        let brif = "  brif p, block3, block4\n";
        check(shifted, &shl(3), brif, true);
        check(shifted, &shl(2), brif, true);
        check(shifted, &shl(3), "  c = icmp eq p, zero\n  brif c, block4, block3\n", true);
        check(shifted, &shl(3), "  c = icmp ne p, zero\n  brif c, block3, block4\n", true);
        // One bit more is lost.
        check(shifted, &shl(4), brif, false);
        // The other edge proves the opposite.
        check("  s = iconst.i64 61\n  hi = ushr n, s\n  brif hi, block2, block1\n", &shl(3), brif, false);
        let most = |k: u64| format!("  most = iconst.i64 {k}\n  c0 = icmp ugt n, most\n  brif c0, block1, block2\n");
        let times = "  k = iconst.i64 24\n  p = imul n, k\n";
        check(&most(u64::MAX / 24), times, brif, true);
        check(&most(u64::MAX / 24 + 1), times, brif, false);
        check(&most(u64::MAX / 24), "  k = iconst.i64 0\n  p = imul n, k\n", brif, false);
        // No bound at all.
        check("  brif n, block2, block1\n", "  k = iconst.i64 1\n  p = ishl n, k\n", "  c = icmp eq p, zero\n  brif c, block4, block3\n", false);
    }
}

mod dead {
    use super::*;

    /// `Vec<u64>` by hand: the header is `{ capacity, pointer, length }`.
    /// `route` pushes `at`, `parent[at]`, ... until `stop` and reverses the
    /// result; `grow` doubles the buffer.
    const ROUTE: &str = r#"
decl @_RNvNtCs0_4core9panicking18panic_bounds_check(i64, i64) import cold
func @_RNvNtCs0_5alloc7raw_vec8grow_one(i64) local noinline {
block0(h: i64):
  cap = load.i64 h
  one = iconst.i64 1
  k3 = iconst.i64 3
  align = iconst.i64 8
  zero = iconst.i64 0
  twice = ishl cap, one
  four = iconst.i64 4
  more = umax twice, four
  k60 = iconst.i64 60
  hi = ushr more, k60
  brif hi, block6, block1
block1:
  bytes = ishl more, k3
  brif cap, block2, block3
block2:
  p = load.i64 h+8
  old = ishl cap, k3
  q = call @__rust_realloc(p, old, align, bytes)
  jump block4(q)
block3:
  q2 = call @__rust_alloc(bytes, align)
  jump block4(q2)
block4(q3: i64):
  brif q3, block5, block7
block5:
  store more, h
  store q3, h+8
  return
block6: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(zero, zero)
  trap 1
block7: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, bytes)
  trap 1
}
func @route(i64 sret, i64, i64, i64, i64) local noinline {
  deref_args 0 24
  ss0 = slot 24 align 8
block0(out: i64, parent: i64, n: i64, at0: i64, stop: i64):
  h = stack_addr ss0
  zero = iconst.i64 0
  one = iconst.i64 1
  k3 = iconst.i64 3
  align = iconst.i64 8
  store zero, h
  store align, h+8
  store zero, h+16
  jump block1(at0)
block1(at: i64):
  len = load.i64 h+16
  cap = load.i64 h
  full = icmp eq len, cap
  brif full, block2, block3
block2:
  call @_RNvNtCs0_5alloc7raw_vec8grow_one(h)
  invoke block3, unwind block12
block3:
  p = load.i64 h+8
  o = ishl len, k3
  a = iadd p, o
  store at, a
  len1 = iadd len, one
  store len1, h+16
  done = icmp eq at, stop
  brif done, block6, block4
block4:
  ok = icmp ult at, n
  brif ok, block5, block11
block5:
  o2 = ishl at, k3
  a2 = iadd parent, o2
  next = load.i64 a2
  call @step(next)
  invoke block1(next), unwind block12
block6:
  base = load.i64 h+8
  half = ushr len1, one
  jump block7(zero)
block7(i: i64):
  go = icmp ult i, half
  brif go, block8, block9
block8:
  hi = isub len, i
  o3 = ishl i, k3
  o4 = ishl hi, k3
  a3 = iadd base, o3
  a4 = iadd base, o4
  x = load.i64 a3
  y = load.i64 a4
  store y, a3
  store x, a4
  i1 = iadd i, one
  jump block7(i1)
block9:
  c = load.i64 h
  l = load.i64 h+16
  store c, out
  store base, out+8
  store l, out+16
  return
block11: cold
  call @_RNvNtCs0_4core9panicking18panic_bounds_check(at, n)
  invoke block15, unwind block12
block15: cold
  trap 1
block12: cold
  e = landingpad
  c2 = load.i64 h
  brif c2, block13, block14
block13: cold
  p2 = load.i64 h+8
  b2 = ishl c2, k3
  call @__rust_dealloc(p2, b2, align)
  jump block14
block14: cold
  call @_Unwind_Resume(e)
  trap 1
}
func @count(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
block0(parent: i64, n: i64, at: i64, stop: i64):
  r = stack_addr ss0
  call @route(r, parent, n, at, stop)
  len = load.i64 r+16
  cap = load.i64 r
  brif cap, block1, block2
block1:
  p = load.i64 r+8
  k3 = iconst.i64 3
  align = iconst.i64 8
  b = ishl cap, k3
  call @__rust_dealloc(p, b, align)
  jump block2
block2:
  return len
}
func @print(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
block0(parent: i64, n: i64, at: i64, stop: i64):
  r = stack_addr ss0
  call @route(r, parent, n, at, stop)
  len = load.i64 r+16
  zero = iconst.i64 0
  one = iconst.i64 1
  k3 = iconst.i64 3
  align = iconst.i64 8
  p = load.i64 r+8
  jump block1(zero)
block1(i: i64):
  c = icmp ult i, len
  brif c, block2, block3
block2:
  o = ishl i, k3
  a = iadd p, o
  x = load.i64 a
  call @show(x)
  i1 = iadd i, one
  jump block1(i1)
block3:
  cap = load.i64 r
  brif cap, block4, block5
block4:
  b = ishl cap, k3
  call @__rust_dealloc(p, b, align)
  jump block5
block5:
  return len
}
"#;

    /// `RawVec::<usize>::grow_one` and `finish_grow` as they come out of the
    /// early pipeline: the new capacity is computed by one, the other says
    /// through a tagged result whether the memory was there.
    const GROW_ONE: &str = r#"
func @_RNvNtCs0_5alloc7raw_vec8grow_one(i64) local noinline {
  deref_args 0 16
  noalias_args 0
  ss0 = slot 24 align 8
block0(v0: i64):
  v1 = load.i64 notrap aligned v0
  v2 = iconst.i64 1
  v3, v4 = uadd_overflow v1, v2
  brif v4, block2, block3
block1: cold
  trap 1
block2:
  v5 = iconst.i64 0
  jump block6(v5, v5)
block3:
  v6 = ishl v1, v2
  v7 = umax v3, v6
  v8 = iconst.i64 4
  v9 = iconst.i64 8
  v10 = umax v7, v8
  v11 = stack_addr ss0
  call @_RNvNtCs0_5alloc7raw_vec11finish_grow(v11, v0, v10, v9, v9)
  v12 = load.i64 notrap aligned stack v11
  switch v12, block1 [0: block5, 1: block4]
block4:
  v13 = load.i64 notrap aligned stack v11+8
  v14 = load.i64 notrap aligned stack v11+16
  v15 = iconst.i64 -1
  v16 = icmp ne v15, v13
  brif v16, block6(v13, v14), block7
block5:
  v17 = load.i64 notrap aligned stack v11+8
  v18 = nonnull.i64 v17
  store notrap aligned v18, v0+8
  store notrap aligned v10, v0
  return
block6(v19: i64, v20: i64): cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(v19, v20)
  trap 1
block7:
  return
}
func @_RNvNtCs0_5alloc7raw_vec11finish_grow(i64 sret, i64, i64, i64, i64) local noinline {
  ro_args 1 16
  deref_args 0 24 1 16
  noalias_args 0 1
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64):
  v5 = iconst.i64 0
  v6 = nonnull.i64 v3
  v7, v8 = umul_overflow v2, v4
  brif v8, block8, block4
block1:
  brif v7, block2, block3
block2:
  v9 = call @__rust_alloc(v7, v6)
  brif v9, block10(v9, v7), block9
block3:
  brif v6, block10(v6, v5), block9
block4:
  v10 = iconst.i64 -9223372036854775808
  v11 = isub v10, v6
  v12 = icmp ule v7, v11
  brif v12, block5, block8
block5:
  brif v4, block6, block1
block6:
  v13 = load.i64 notrap aligned v1
  brif v13, block7, block1
block7:
  v14 = imul v4, v13
  v15 = nonnull.i64 v14
  v16 = load.i64 notrap aligned v1+8
  v17 = nonnull.i64 v16
  v18 = call @__rust_realloc(v17, v15, v6, v7)
  brif v18, block10(v18, v7), block9
block8:
  store notrap aligned v5, v0+8
  store notrap aligned v5, v0+16
  v19 = iconst.i64 1
  store notrap aligned v19, v0
  return
block9:
  store notrap aligned v6, v0+8
  store notrap aligned v7, v0+16
  v20 = iconst.i64 1
  store notrap aligned v20, v0
  return
block10(v21: i64, v22: i64):
  store notrap aligned v21, v0+8
  store notrap aligned v22, v0+16
  store notrap aligned v5, v0
  return
}
"#;

    /// `main(at, stop, print)`: the list 0 <- 1 <- 2 ... of 40.
    const MAIN: &str = r#"
func @main(i64, i64, i64) -> i64 export {
  ss0 = slot 320 align 8
block0(at: i64, stop: i64, print: i64):
  t = stack_addr ss0
  zero = iconst.i64 0
  one = iconst.i64 1
  k3 = iconst.i64 3
  n = iconst.i64 40
  jump block1(zero)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  o = ishl i, k3
  a = iadd t, o
  prev = isub i, one
  store prev, a
  i1 = iadd i, one
  jump block1(i1)
block3:
  brif print, block4, block5
block4:
  r = call @print(t, n, at, stop)
  return r
block5:
  r2 = call @count(t, n, at, stop)
  return r2
}
"#;

    fn program() -> String {
        format!("{ROUTE}{MAIN}")
    }

    /// [`program`] with the growth functions of the library.
    fn real_program() -> String {
        let (decl, rest) = ROUTE.split_once("func @_RNvNtCs0_5alloc7raw_vec8grow_one").unwrap();
        let rest = &rest[rest.find("func @route").unwrap()..];
        format!("{decl}{GROW_ONE}{rest}{MAIN}")
    }

    fn clones(m: &Module) -> Vec<String> {
        let name = |g: usize| m.decls.funcs[g].name.clone();
        (0..m.bodies.len()).filter(|&g| m.bodies[g].is_some()).map(name).filter(|n| n.contains(".ret")).collect()
    }

    fn loops(m: &Module, name: &str) -> usize {
        let f = m.bodies.iter().flatten().find(|f| f.name == name).unwrap();
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        LoopInfo::compute(f, &cfg, &dt).loops.len()
    }

    fn runs() -> impl Iterator<Item = [u64; 2]> {
        [[0, 0], [3, 0], [4, 0], [39, 0], [39, 17], [30, 99]].into_iter()
    }

    #[test]
    fn a_length_needs_no_buffer() {
        for (src, level) in [(program(), OptLevel::O2), (program(), OptLevel::O3), (real_program(), OptLevel::O2), (real_program(), OptLevel::O3)] {
            let m = module(&src);
            let o = optimized(&m, level);
            assert_eq!(clones(&o), ["route.ret0"], "{o}");
            let t = text(&o, &clones(&o)[0]);
            for gone in ["grow_one", "finish_grow", "@__rust_", "store", "nonnull"] {
                assert!(!t.contains(gone), "{gone}\n{t}");
            }
            // The walk and its checks are there, and `reverse` is not: one
            // loop is left.
            assert!(t.contains("call @step") && t.contains("panic_bounds_check"), "{t}");
            assert_eq!(loops(&o, &clones(&o)[0]), 1, "{t}");
            for [at, stop] in runs().filter(|r| r[1] != 99) {
                let (a, b) = same(&m, &o, "main", &[at, stop, 0], NONE, NONE);
                assert!(a >= 1 && b == 0, "{at} {stop}: {a} {b}");
                // The elements are there for who reads them.
                let (a, b) = same(&m, &o, "main", &[at, stop, 1], NONE, NONE);
                assert_eq!(a, b);
                assert_eq!(run(&o, "main", &[at, stop, 1], NONE, NONE).shown, (stop..=at).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn panics_come_at_the_same_time() {
        let m = module(&program());
        let o = optimized(&m, OptLevel::O2);
        assert_eq!(clones(&o).len(), 1, "{o}");
        for stop in [0, 5, 29, 38] {
            for print in [0, 1] {
                // `step` unwinds in the middle: the same steps before it.
                same(&m, &o, "main", &[39, 0, print], stop, NONE);
            }
        }
    }

    /// Each gives the caller one more use of the result, or takes the
    /// reason to leave the allocation out.
    #[test]
    fn a_result_that_is_looked_at_is_made() {
        let cases = [
            ("an element", "  len = load.i64 r+16\n  cap = load.i64 r\n", "  len0 = load.i64 r+16\n  cap = load.i64 r\n  q = load.i64 r+8\n  x = load.i64 q\n  len = iadd len0, x\n"),
            ("the capacity", "  return len\n}\nfunc @print", "  sum = iadd len, cap\n  return sum\n}\nfunc @print"),
            ("the pointer", "  b = ishl cap, k3\n  call @__rust_dealloc(p, b, align)\n  jump block2\nblock2:\n  return len\n", "  b = ishl cap, k3\n  call @show(p)\n  call @__rust_dealloc(p, b, align)\n  jump block2\nblock2:\n  return len\n"),
            ("the result handed on", "  len = load.i64 r+16\n  cap = load.i64 r\n", "  call @show(r)\n  len = load.i64 r+16\n  cap = load.i64 r\n"),
            ("another function to free it", "  call @__rust_dealloc(p, b, align)\n  jump block2\n", "  call @show(p)\n  jump block2\n"),
            ("a capacity that decides more", "  brif cap, block1, block2\nblock1:\n  p = ", "  brif cap, block1, block2\nblock1:\n  call @show(len)\n  p = "),
        ];
        for (what, from, to) in cases {
            let src = program();
            assert!(src.contains(from), "{what}");
            let m = module(&src.replacen(from, to, 1));
            let o = optimized(&m, OptLevel::O2);
            assert_eq!(clones(&o), Vec::<String>::new(), "{what}\n{o}");
            if !to.contains("@show(p)") && !to.contains("@show(r)") {
                for [at, stop] in runs().filter(|r| r[1] != 99) {
                    let (a, b) = same(&m, &o, "main", &[at, stop, 0], NONE, NONE);
                    assert_eq!(a, b, "{what}");
                }
            }
        }
    }

    /// What the callee does with the buffer, or with a failed allocation,
    /// can be reason enough.
    #[test]
    fn a_buffer_with_other_uses_stays() {
        let cases = [
            // An error that the program gets to see (`try_reserve`).
            ("a failure that is handled", "  brif q3, block5, block7\n", "  brif q3, block5, block8\nblock8:\n  call @show(zero)\n  return\n"),
            ("an element that steers", "  store at, a\n", "  store at, a\n  back = load.i64 p\n  call @step(back)\n"),
            ("volatile", "  store at, a\n", "  store volatile at, a\n"),
            ("published", "  base = load.i64 h+8\n", "  base = load.i64 h+8\n  g = symbol_addr @cell\n  store base, g\n"),
            ("an unknown allocator", "  q2 = call @__rust_alloc(bytes, align)\n", "  q2 = call @arena(bytes, align)\n"),
        ];
        for (what, from, to) in cases {
            let src = format!("decl @arena(i64, i64) -> i64 import\ndata @cell local data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\n{}", program());
            assert!(src.contains(from), "{what}");
            let m = module(&src.replacen(from, to, 1));
            let o = optimized(&m, OptLevel::O2);
            assert_eq!(clones(&o), Vec::<String>::new(), "{what}\n{o}");
        }
    }

    /// `capacity overflow` does not depend on the memory: it stays.
    #[test]
    fn overflow_checks_stay() {
        let src = r#"
func @room(i64) -> i64 export {
block0(n: i64):
  k3 = iconst.i64 3
  align = iconst.i64 8
  zero = iconst.i64 0
  k60 = iconst.i64 60
  hi = ushr n, k60
  brif hi, block1, block2
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(zero, zero)
  trap 1
block2:
  bytes = ishl n, k3
  brif bytes, block3, block6(align)
block3:
  p = call @__rust_alloc(bytes, align)
  brif p, block6(p), block5
block5: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, bytes)
  trap 1
block6(q: i64):
  last = iadd q, bytes
  store n, last-8
  brif bytes, block7, block8
block7:
  call @__rust_dealloc(q, bytes, align)
  jump block8
block8:
  return n
}
"#;
        let m = module(src);
        let o = optimized(&m, OptLevel::O2);
        assert!(!text(&o, "room").contains("@__rust_"), "{o}");
        for n in [1, 7, 1000] {
            assert_eq!(same(&m, &o, "room", &[n], NONE, NONE), (1, 0));
        }
        for n in [1 << 60, u64::MAX] {
            same(&m, &o, "room", &[n], NONE, NONE);
            assert_eq!(run(&o, "room", &[n], NONE, NONE).result, Some(Err("User(100)".into())));
        }
    }

    /// Calls of `route` in any number of callers share the clone, and the
    /// callee goes when nobody calls it any more.
    #[test]
    fn clones_are_shared() {
        let src = ROUTE[..ROUTE.find("func @print").unwrap()].to_string();
        let again = &src[src.find("func @count").unwrap()..].replace("@count", "@count2");
        let o = optimized(&module(&format!("{src}{again}")), OptLevel::O2);
        assert_eq!(clones(&o), ["route.ret0"], "{o}");
        let id: FuncId = o.decls.func_by_name("route").unwrap();
        assert!(o.bodies[id.index()].is_none(), "{o}");
    }

    fn run_dead_elide(src: &str, name: &str) -> (Module, Module, usize) {
        let m = module(src);
        let mut o = m.clone();
        let id = o.decls.func_by_name(name).unwrap();
        let decls = o.decls.clone();
        let f = o.bodies[id.index()].as_mut().unwrap();
        let removed = crate::dead_buffer::elide(f, &decls);
        verify_module(&o).unwrap();
        (m, o, removed)
    }

    /// `r = (p + n) - ((p + i) - (p + j))` is a live buffer pointer, not an
    /// integer distance. A load through `r` must prevent buffer elision.
    #[test]
    fn pointer_minus_distance_dead_buffer_load() {
        let load_src = r#"
func @db_load(i64, i64, i64) -> i64 export {
block0(n: i64, i: i64, j: i64):
  size = iconst.i64 64
  align = iconst.i64 8
  val = iconst.i64 42
  p = call @__rust_alloc(size, align)
  brif p, block2, block1
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block2:
  store val, p
  pn = iadd p, n
  pi = iadd p, i
  pj = iadd p, j
  d = isub pi, pj
  r = isub pn, d
  x = load.i64 r
  call @__rust_dealloc(p, size, align)
  return x
}
"#;
        let (m, o, removed) = run_dead_elide(load_src, "db_load");
        assert_eq!(removed, 0, "load via r must prevent elision\n{o}");
        assert_eq!(same(&m, &o, "db_load", &[8, 8, 0], NONE, NONE), (1, 1));
    }

    /// A store through `r = (p + n) - ((p + i) - (p + j))` must never be left
    /// writing to a dummy pointer, and a volatile store through `r` must keep
    /// the allocation.
    #[test]
    fn pointer_minus_distance_dead_buffer_store() {
        let store_src = r#"
func @db_store(i64, i64, i64) -> i64 export {
block0(n: i64, i: i64, j: i64):
  size = iconst.i64 64
  align = iconst.i64 8
  val = iconst.i64 42
  p = call @__rust_alloc(size, align)
  brif p, block2, block1
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block2:
  pn = iadd p, n
  pi = iadd p, i
  pj = iadd p, j
  d = isub pi, pj
  r = isub pn, d
  store val, r
  call @__rust_dealloc(p, size, align)
  return val
}
"#;
        let (m, o, _) = run_dead_elide(store_src, "db_store");
        same(&m, &o, "db_store", &[8, 8, 0], NONE, NONE);

        let vstore_src = store_src.replace("  store val, r\n", "  store volatile val, r\n");
        let (m, o, removed) = run_dead_elide(&vstore_src, "db_store");
        assert_eq!(removed, 0, "volatile store via r must prevent elision\n{o}");
        assert_eq!(same(&m, &o, "db_store", &[8, 8, 0], NONE, NONE), (1, 1));
    }

    /// Returning `r = (p + n) - ((p + i) - (p + j))` must prevent buffer
    /// elision.
    #[test]
    fn pointer_minus_distance_dead_buffer_return() {
        let ret_src = r#"
func @db_return(i64, i64, i64) -> i64 export {
block0(n: i64, i: i64, j: i64):
  size = iconst.i64 64
  align = iconst.i64 8
  val = iconst.i64 42
  p = call @__rust_alloc(size, align)
  brif p, block2, block1
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block2:
  store val, p
  pn = iadd p, n
  pi = iadd p, i
  pj = iadd p, j
  d = isub pi, pj
  r = isub pn, d
  return r
}
func @db_return_caller(i64, i64, i64) -> i64 export {
block0(n: i64, i: i64, j: i64):
  size = iconst.i64 64
  align = iconst.i64 8
  q = call @db_return(n, i, j)
  x = load.i64 q
  call @__rust_dealloc(q, size, align)
  return x
}
"#;
        let (m, o, removed) = run_dead_elide(ret_src, "db_return");
        assert_eq!(removed, 0, "return via r must prevent elision\n{o}");
        assert_eq!(same(&m, &o, "db_return_caller", &[8, 8, 0], NONE, NONE), (1, 1));
    }

    /// Caller store overwriting the sret result's `cap` field (`if flag { b.cap = n; }`)
    /// must prevent `sret_partial` from cloning and writing an empty header.
    #[test]
    fn caller_store_to_cap_prevents_cloning() {
        let cap_src = program().replacen(
            "  len = load.i64 r+16\n  cap = load.i64 r\n",
            "  len = load.i64 r+16\n  brif at, block_cap, block_drop\nblock_cap:\n  k4 = iconst.i64 4\n  store k4, r\n  jump block_drop\nblock_drop:\n  cap = load.i64 r\n",
            1,
        );
        let m = module(&cap_src);
        let o = optimized(&m, OptLevel::O2);
        assert_eq!(clones(&o), Vec::<String>::new(), "store to cap must refuse clone\n{o}");
        for [at, stop] in [[0, 0], [3, 0]] {
            let (a, b) = same(&m, &o, "main", &[at, stop, 0], NONE, NONE);
            assert_eq!(a, b, "cap store at={at} stop={stop}");
        }
    }

    /// Another `sret` call overwriting the sret result's `cap` field (`call @set_cap(r)`)
    /// must prevent `sret_partial` from cloning and writing an empty header.
    #[test]
    fn caller_sret_call_to_cap_prevents_cloning() {
        let set_cap = r#"
func @set_cap(i64 sret) local noinline {
  deref_args 0 8
block0(out: i64):
  k4 = iconst.i64 4
  store k4, out
  return
}
"#;
        let cap_src = format!(
            "{set_cap}{}",
            program().replacen(
                "  len = load.i64 r+16\n  cap = load.i64 r\n",
                "  len = load.i64 r+16\n  brif at, block_cap, block_drop\nblock_cap:\n  call @set_cap(r)\n  jump block_drop\nblock_drop:\n  cap = load.i64 r\n",
                1,
            )
        );
        let m = module(&cap_src);
        let o = optimized(&m, OptLevel::O2);
        assert_eq!(clones(&o), Vec::<String>::new(), "sret call to cap must refuse clone\n{o}");
        for [at, stop] in [[0, 0], [3, 0]] {
            let (a, b) = same(&m, &o, "main", &[at, stop, 0], NONE, NONE);
            assert_eq!(a, b, "sret call cap at={at} stop={stop}");
        }
    }

    /// Caller store overwriting the sret result's `ptr` field (`if flag { b.ptr = other; }`)
    /// must prevent `sret_partial` from cloning and leaking `other`.
    #[test]
    fn caller_store_to_ptr_prevents_cloning() {
        let ptr_src = program().replacen(
            "  len = load.i64 r+16\n  cap = load.i64 r\n",
            "  len = load.i64 r+16\n  brif at, block_ptr, block_drop\nblock_ptr:\n  c0 = load.i64 r\n  brif c0, block_free_old, block_set_ptr\nblock_free_old:\n  p0 = load.i64 r+8\n  k3_0 = iconst.i64 3\n  al0 = iconst.i64 8\n  b0 = ishl c0, k3_0\n  call @__rust_dealloc(p0, b0, al0)\n  jump block_set_ptr\nblock_set_ptr:\n  sz32 = iconst.i64 32\n  al1 = iconst.i64 8\n  other = call @__rust_alloc(sz32, al1)\n  store other, r+8\n  jump block_drop\nblock_drop:\n  cap = load.i64 r\n",
            1,
        );
        let m = module(&ptr_src);
        let o = optimized(&m, OptLevel::O2);
        assert_eq!(clones(&o), Vec::<String>::new(), "store to ptr must refuse clone\n{o}");
        let (a, b) = same(&m, &o, "main", &[3, 0, 0], NONE, NONE);
        assert_eq!(a, b, "ptr store");
    }

    /// A caller sret slot with alignment greater than 16 must not be cloned
    /// onto a 16-byte aligned internal slot.
    #[test]
    fn overaligned_sret_slot_is_not_cloned() {
        let from = "func @count(i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 24 align 8\n";
        let to = "func @count(i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 24 align 32\n";
        let src = program();
        assert!(src.contains(from));
        let m = module(&src.replacen(from, to, 1));
        let o = optimized(&m, OptLevel::O2);
        assert_eq!(clones(&o), Vec::<String>::new(), "align 32 sret slot must not be cloned\n{o}");
    }

    /// On 64-bit targets, the dummy pointer replacing an elided buffer must be
    /// large enough that reverse pointer checks (`end.wrapping_sub(32) >= p`)
    /// do not wrap past zero and flip the comparison.
    #[test]
    fn reverse_loop_dummy_pointer_does_not_wrap() {
        let src = r#"
func @rev_wrap(i64) -> i64 export {
block0(len: i64):
  size = iconst.i64 64
  align = iconst.i64 8
  k32 = iconst.i64 32
  zero = iconst.i64 0
  one = iconst.i64 1
  p = call @__rust_alloc(size, align)
  brif p, block2, block1
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block2:
  end = iadd p, len
  prev = isub end, k32
  go = icmp uge prev, p
  brif go, block3, block4(zero)
block3:
  store one, prev
  jump block4(one)
block4(res: i64):
  call @__rust_dealloc(p, size, align)
  return res
}
"#;
        let (m, o, removed) = run_dead_elide(src, "rev_wrap");
        assert_eq!(removed, 1, "buffer should be elided\n{o}");
        for len in [0, 16, 31, 32, 64] {
            assert_eq!(same(&m, &o, "rev_wrap", &[len], NONE, NONE), (1, 0), "len={len}");
        }

        // On 32-bit targets (e.g. wasm32), the dummy pointer must also be large
        // enough (at least `1 << 24`) that `end.wrapping_sub(32) >= p` cannot wrap.
        let src32 = r#"
ptr32
decl @__rust_alloc(i32, i32) -> i32 import
decl @__rust_dealloc(i32, i32, i32) import
decl @_RNvNtCs0_5alloc7raw_vec12handle_error(i32, i32) import cold
func @rev_wrap32(i32) -> i32 export {
block0(len: i32):
  size = iconst.i32 64
  align = iconst.i32 8
  k32 = iconst.i32 32
  zero = iconst.i32 0
  one = iconst.i32 1
  p = call @__rust_alloc(size, align)
  brif p, block2, block1
block1: cold
  call @_RNvNtCs0_5alloc7raw_vec12handle_error(align, size)
  trap 1
block2:
  end = iadd p, len
  prev = isub end, k32
  go = icmp uge prev, p
  brif go, block3, block4(zero)
block3:
  store one, prev
  jump block4(one)
block4(res: i32):
  call @__rust_dealloc(p, size, align)
  return res
}
"#;
        let mut o32 = parse_module(src32).unwrap();
        verify_module(&o32).unwrap();
        let id = o32.decls.func_by_name("rev_wrap32").unwrap();
        let decls = o32.decls.clone();
        let removed32 = crate::dead_buffer::elide(o32.bodies[id.index()].as_mut().unwrap(), &decls);
        verify_module(&o32).unwrap();
        assert_eq!(removed32, 1, "32-bit buffer should be elided\n{o32}");
        assert!(text(&o32, "rev_wrap32").contains("iconst.i32 16777216"), "32-bit dummy pointer must be 1 << 24\n{o32}");
    }

    /// `dead_buffer` must not bypass `noinline` on an arbitrary user function.
    #[test]
    fn user_noinline_helper_is_not_inlined() {
        let src = program().replace("@_RNvNtCs0_5alloc7raw_vec8grow_one", "@user_grow");
        let m = module(&src);
        let o = optimized(&m, OptLevel::O2);
        assert_eq!(clones(&o), Vec::<String>::new(), "arbitrary noinline helper must not be inlined\n{o}");
    }
}
