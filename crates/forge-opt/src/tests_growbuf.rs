//! `growbuf` against an allocator that knows what is alive: a program of
//! two buffers does what its seed says (push, swap, drop, leak, reserve,
//! shrink, compare, start zeroed) and logs what it reads. The allocator
//! traps on a pointer, size or alignment it did not hand out, so a buffer
//! on the stack that reaches it, or a block freed twice, fails the run.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use forge_interp::{Interpreter, Trap, Val, check_refines};
use forge_ir::Type;
use forge_ir::parse::parse_module;
use forge_ir::print::function_to_string;
use forge_ir::verify::{verify_function, verify_module};

use crate::*;

const DECLS: &str = r#"
decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__rust_alloc_zeroed(i64, i64) -> i64 import nounwind
decl @__rust_realloc(i64, i64, i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
decl @memcmp(i64, i64, i64) -> i32 import nounwind
decl @sink(i64) import nounwind
decl @keep(i64) import nounwind
"#;

/// `ca`, `pa`, `la`: capacity, pointer and length of the first buffer (8-byte
/// elements), `cb`, `pb`, `lb` of the second one.
const TWO_BUFFERS: &str = r#"
func @run(i64, i64) -> i64 export {
block0(seed: i64, steps: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  eight = iconst.i64 8
  mul = iconst.i64 6364136223846793005
  inc = iconst.i64 1442695040888963407
  jump block1(seed, steps, zero, eight, zero, zero, eight, zero, zero)
block1(s: i64, n: i64, ca: i64, pa: i64, la: i64, cb: i64, pb: i64, lb: i64, acc: i64):
  brif n, block2, block50
block2:
  n1 = isub n, one
  s0 = imul s, mul
  s1 = iadd s0, inc
  k60 = iconst.i64 60
  op = ushr s1, k60
  oa = ishl ca, three
  na = ishl la, three
  nb = ishl lb, three
  k33 = iconst.i64 33
  r0 = ushr s1, k33
  switch op, block3 [0: block10, 1: block11, 2: block12, 3: block13, 4: block16, 5: block19, 6: block20, 7: block23, 8: block27]
; push
block3:
  full = icmp eq la, ca
  brif full, block4, block9(ca, pa)
block4:
  dbl = ishl ca, one
  four = iconst.i64 4
  nc = umax dbl, four
  jump block5(nc)
block5(c: i64):
  bytes = ishl c, three
  brif ca, block6, block7
block6:
  q0 = call @__rust_realloc(pa, oa, eight, bytes)
  jump block8(q0)
block7:
  q1 = call @__rust_alloc(bytes, eight)
  jump block8(q1)
block8(q: i64):
  brif q, block9(c, q), block28
block9(c1: i64, p1: i64):
  p = nonnull.i64 p1
  at = iadd p, na
  room = icmp ult la, c1
  brif room, block29, block30
block29:
  store s1, at
  la1 = iadd la, one
  jump block1(s1, n1, c1, p, la1, cb, pb, lb, acc)
block30:
  jump block1(s1, n1, c1, p, la, cb, pb, lb, acc)
; no memory: the buffer is as it was
block28:
  call @sink(la)
  jump block1(s1, n1, ca, pa, la, cb, pb, lb, acc)
; swap
block10:
  jump block1(s1, n1, cb, pb, lb, ca, pa, la, acc)
; drop
block11:
  brif ca, block15, block12
block15:
  call @__rust_dealloc(pa, oa, eight)
  jump block12
; leak
block12:
  jump block1(s1, n1, zero, eight, zero, cb, pb, lb, acc)
; read all
block13:
  end = iadd pa, na
  jump block14(pa, acc)
block14(i: i64, h: i64):
  stop = icmp eq i, end
  brif stop, block17, block18
block18:
  x = load.i64 i
  k31 = iconst.i64 31
  h0 = imul h, k31
  h1 = iadd h0, x
  i1 = iadd i, eight
  jump block14(i1, h1)
block17:
  span = isub end, pa
  call @sink(span)
  call @sink(h)
  jump block1(s1, n1, ca, pa, la, cb, pb, lb, h)
; shrink
block16:
  less = icmp ult la, ca
  some = icmp ne la, zero
  shrink = band less, some
  brif shrink, block21, block28
block21:
  q2 = call @__rust_realloc(pa, oa, eight, na)
  brif q2, block22, block28
block22:
  jump block1(s1, n1, la, q2, la, cb, pb, lb, acc)
; compare
block19:
  both = umin na, nb
  d = call @memcmp(pa, pb, both)
  e = uext.i64 d
  call @sink(e)
  jump block1(s1, n1, ca, pa, la, cb, pb, lb, acc)
; start again with zeros
block20:
  brif ca, block24, block25
block24:
  call @__rust_dealloc(pa, oa, eight)
  jump block25
block25:
  k127 = iconst.i64 127
  z0 = band r0, k127
  z = iadd z0, one
  zb = ishl z, three
  q3 = call @__rust_alloc_zeroed(zb, eight)
  brif q3, block26, block12
block26:
  jump block1(s1, n1, z, q3, z, cb, pb, lb, acc)
; reserve
block23:
  k255 = iconst.i64 255
  m0 = band r0, k255
  m1 = iadd ca, m0
  m = iadd m1, one
  jump block5(m)
; copy to the second buffer
block27:
  both1 = umin na, nb
  memmove pb, pa, both1
  jump block1(s1, n1, ca, pa, la, cb, pb, lb, acc)
block50:
  brif ca, block51, block52
block51:
  fa = ishl ca, three
  call @__rust_dealloc(pa, fa, eight)
  jump block52
block52:
  brif cb, block53, block54
block53:
  fb = ishl cb, three
  call @__rust_dealloc(pb, fb, eight)
  jump block54
block54:
  return acc
}
"#;

#[derive(Default)]
struct Heap {
    live: BTreeMap<u64, (u64, u64)>,
    calls: usize,
}

/// Larger blocks are refused, as when the memory is exhausted.
const MOST: u64 = 2000;

fn bits(a: &[Val], k: usize) -> u64 {
    a[k].bits as u64
}

/// `v` as wide as a pointer of `m`.
fn word(m: &Module, v: u64) -> Val {
    Val::new(if m.decls.ptr_32 { Type::I32 } else { Type::I64 }, v.into())
}

fn take(heap: &RefCell<Heap>, a: &[Val]) -> Result<(), Trap> {
    match heap.borrow_mut().live.remove(&bits(a, 0)) {
        Some(b) if b == (bits(a, 1), bits(a, 2)) => Ok(()),
        b => Err(Trap::Host(format!("free of {a:?}, which is {b:?}"))),
    }
}

/// Runs `@name(args)` with the allocator above; also returns how often it
/// was called.
fn run(m: &Module, name: &str, args: &[Val]) -> (forge_interp::Outcome, usize) {
    let heap = Rc::new(RefCell::new(Heap::default()));
    let mut it = Interpreter::new(m);
    it.step_limit = 2_000_000;
    for zeroed in [false, true] {
        let heap = heap.clone();
        it.register_host(if zeroed { "__rust_alloc_zeroed" } else { "__rust_alloc" }, move |mem, a| {
            heap.borrow_mut().calls += 1;
            if bits(a, 0) > MOST {
                return Ok(vec![word(m, 0)]);
            }
            let p = mem.malloc(bits(a, 0))?;
            if !zeroed {
                mem.fill(p, 0xa5, bits(a, 0))?;
            }
            heap.borrow_mut().live.insert(p, (bits(a, 0), bits(a, 1)));
            Ok(vec![word(m, p)])
        });
    }
    let h = heap.clone();
    it.register_host("__rust_realloc", move |mem, a| {
        h.borrow_mut().calls += 1;
        let (old, new) = (bits(a, 1), bits(a, 3));
        if new > MOST {
            return Ok(vec![word(m, 0)]);
        }
        take(&h, a)?;
        let p = mem.malloc(new)?;
        mem.fill(p, 0xa5, new)?;
        mem.copy(p, bits(a, 0), old.min(new))?;
        mem.fill(bits(a, 0), 0xdd, old)?;
        h.borrow_mut().live.insert(p, (new, bits(a, 2)));
        Ok(vec![word(m, p)])
    });
    let h = heap.clone();
    it.register_host("__rust_dealloc", move |mem, a| {
        h.borrow_mut().calls += 1;
        take(&h, a)?;
        mem.fill(bits(a, 0), 0xdd, bits(a, 1))?;
        Ok(vec![])
    });
    let result = it.call(name, args);
    let calls = heap.borrow().calls;
    (forge_interp::Outcome { result, log: std::mem::take(&mut it.log), data: Vec::new(), heap: Vec::new() }, calls)
}

fn parse(src: &str) -> Module {
    let text = match src.strip_prefix("ptr32\n") {
        Some(src) => format!("ptr32\n{}{src}", DECLS.replace("i64", "i32")),
        None => format!("{DECLS}{src}"),
    };
    let m = parse_module(&text).unwrap_or_else(|e| panic!("{e}"));
    verify_module(&m).unwrap_or_else(|e| panic!("{e}"));
    m
}

/// The pass alone, on every function: what it promoted and what it left.
fn promoted(src: &str) -> (Module, usize, usize) {
    let mut m = parse(src);
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
    let (mut done, mut left) = (0, 0);
    for f in m.bodies.iter_mut().flatten() {
        let (d, l) = crate::growbuf::promote(f, &cx);
        verify_function(f, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{f}"));
        done += d;
        left += l;
    }
    (m, done, left)
}

fn text(m: &Module, name: &str) -> String {
    let id = m.decls.func_by_name(name).unwrap();
    function_to_string(m.bodies[id.index()].as_ref().unwrap(), Some(&m.decls))
}

/// Same results for every seed, and fewer calls of the allocator overall.
fn compare(before: &Module, after: &Module, seeds: std::ops::Range<u64>, steps: &[u64]) -> (usize, usize) {
    let (mut a, mut b) = (0, 0);
    for seed in seeds {
        for &n in steps {
            let args = [word(before, seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)), word(before, n)];
            let (x, cx) = run(before, "run", &args);
            let (y, cy) = run(after, "run", &args);
            assert!(x.result.is_ok(), "seed {seed}, {n} steps: {:?}", x.result);
            check_refines(&x, &y).unwrap_or_else(|e| panic!("seed {seed}, {n} steps: {e}\n{after}"));
            a += cx;
            b += cy;
        }
    }
    (a, b)
}

#[test]
fn two_buffers_that_share_every_pointer() {
    let before = parse(TWO_BUFFERS);
    let (after, done, left) = promoted(TWO_BUFFERS);
    // The buffers are swapped: one web, with one room.
    assert_eq!((done, left), (2, 0));
    let t = text(&after, "run");
    assert_eq!(t.matches("slot 528 align 16").count(), 1, "{t}");
    // The room is free when the function starts.
    let lines: Vec<&str> = t.lines().skip_while(|l| !l.starts_with("block0")).skip(1).take(3).collect();
    let [zero, flag, store] = lines[..] else { panic!("{t}") };
    assert!(zero.ends_with(" = iconst.i8 0") && flag.ends_with(" = stack_addr ss0+512"), "{t}");
    assert!(store.starts_with("  store v"), "{t}");
    let (a, b) = compare(&before, &after, 0..400, &[9, 60, 400]);
    assert!(b * 20 < a * 19, "{b} calls of the allocator, {a} before");
    // And with the passes that follow.
    let mut m = after.clone();
    optimize_module(&mut m, OptLevel::O3);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}"));
    compare(&before, &m, 400..700, &[60, 400]);
}

/// The two buffers of `@run` as `Vec`s: headers in memory, whose address
/// `@grow_one` (never inlined, cold) and `@drop_vec` take.
const HEADERS: &str = r#"
func @finish_grow(i64 sret, i64, i64) local cold {
block0(out: i64, h: i64, cap: i64):
  three = iconst.i64 3
  eight = iconst.i64 8
  one = iconst.i64 1
  zero = iconst.i64 0
  old = load.i64 notrap aligned h
  bytes = ishl cap, three
  most = iconst.i64 100000
  over = icmp ugt bytes, most
  brif over, block5, block1
block1:
  brif old, block2, block3
block2:
  p = load.i64 notrap aligned h+8
  ob = ishl old, three
  q0 = call @__rust_realloc(p, ob, eight, bytes)
  jump block4(q0)
block3:
  q1 = call @__rust_alloc(bytes, eight)
  jump block4(q1)
block4(q: i64):
  store notrap aligned q, out+8
  store notrap aligned bytes, out+16
  bad = icmp eq q, zero
  tag = uext.i64 bad
  store notrap aligned tag, out
  return
block5:
  store notrap aligned zero, out+8
  store notrap aligned one, out
  return
}
func @grow_one(i64) -> i64 local noinline cold {
  ss0 = slot 24 align 8
block0(h: i64):
  cap = load.i64 notrap aligned h
  one = iconst.i64 1
  four = iconst.i64 4
  dbl = ishl cap, one
  c = umax dbl, four
  out = stack_addr ss0
  call @finish_grow(out, h, c)
  tag = load.i64 notrap aligned stack out
  brif tag, block2, block1
block1:
  q = load.i64 notrap aligned stack out+8
  store notrap aligned q, h+8
  store notrap aligned c, h
  return one
block2:
  zero = iconst.i64 0
  return zero
}
func @drop_vec(i64) local noinline {
block0(h: i64):
  cap = load.i64 notrap aligned h
  brif cap, block1, block2
block1:
  three = iconst.i64 3
  eight = iconst.i64 8
  p = load.i64 notrap aligned h+8
  n = ishl cap, three
  call @__rust_dealloc(p, n, eight)
  jump block2
block2:
  return
}
func @run(i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
  ss2 = slot 24 align 8
block0(seed: i64, steps: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  eight = iconst.i64 8
  mul = iconst.i64 6364136223846793005
  inc = iconst.i64 1442695040888963407
  size = iconst.i64 24
  a = stack_addr ss0
  b = stack_addr ss1
  t = stack_addr ss2
  store notrap aligned zero, a
  store notrap aligned eight, a+8
  store notrap aligned zero, a+16
  store notrap aligned zero, b
  store notrap aligned eight, b+8
  store notrap aligned zero, b+16
  jump block1(seed, steps, zero)
block1(s: i64, n: i64, acc: i64):
  brif n, block2, block20
block2:
  n1 = isub n, one
  s0 = imul s, mul
  s1 = iadd s0, inc
  k61 = iconst.i64 61
  op = ushr s1, k61
  la = load.i64 notrap aligned a+16
  switch op, block3 [0: block10, 1: block11, 2: block13, 3: block30]
block3:
  ca = load.i64 notrap aligned a
  full = icmp eq la, ca
  brif full, block4, block5
block4:
  ok = call @grow_one(a)
  brif ok, block5, block6
block5:
  pa = load.i64 notrap aligned a+8
  na = ishl la, three
  at = iadd pa, na
  store s1, at
  la1 = iadd la, one
  store notrap aligned la1, a+16
  jump block1(s1, n1, acc)
block6:
  call @sink(la)
  jump block1(s1, n1, acc)
block30:
  lb = load.i64 notrap aligned b+16
  cb = load.i64 notrap aligned b
  fullb = icmp eq lb, cb
  brif fullb, block31, block32
block31:
  okb = call @grow_one(b)
  brif okb, block32, block6
block32:
  pb = load.i64 notrap aligned b+8
  nb = ishl lb, three
  atb = iadd pb, nb
  store s1, atb
  lb1 = iadd lb, one
  store notrap aligned lb1, b+16
  jump block1(s1, n1, acc)
; SWAP
block10:
  memcpy t, a, size
  memcpy a, b, size
  memcpy b, t, size
  jump block1(s1, n1, acc)
; DROP
block11:
  call @drop_vec(a)
  store notrap aligned zero, a
  store notrap aligned eight, a+8
  store notrap aligned zero, a+16
  call @drop_vec(b)
  store notrap aligned zero, b
  store notrap aligned eight, b+8
  store notrap aligned zero, b+16
  jump block1(s1, n1, acc)
block13:
  p2 = load.i64 notrap aligned a+8
  n2 = ishl la, three
  end = iadd p2, n2
  jump block14(p2, acc)
block14(i: i64, h: i64):
  stop = icmp eq i, end
  brif stop, block15, block16
block16:
  x = load.i64 i
  k31 = iconst.i64 31
  h0 = imul h, k31
  h1 = iadd h0, x
  i1 = iadd i, eight
  jump block14(i1, h1)
block15:
  call @sink(h)
  jump block1(s1, n1, h)
block20:
  call @drop_vec(a)
  call @drop_vec(b)
  return acc
}
"#;

/// [`TWO_BUFFERS`] or [`HEADERS`] for 32-bit pointers: elements, header
/// fields and the state of the generator are 4 bytes instead of 8.
fn narrow(src: &str) -> String {
    let mut s = src.replace("i64", "i32");
    for (wide, thin) in [
        ("iconst.i32 8\n", "iconst.i32 4\n"),
        ("iconst.i32 3\n", "iconst.i32 2\n"),
        ("iconst.i32 24\n", "iconst.i32 12\n"),
        ("iconst.i32 60\n", "iconst.i32 28\n"),
        ("iconst.i32 61\n", "iconst.i32 29\n"),
        ("iconst.i32 33\n", "iconst.i32 17\n"),
        ("6364136223846793005", "1103515245"),
        ("1442695040888963407", "12345"),
        ("slot 24 align 8", "slot 12 align 4"),
        ("+8", "+4"),
        ("+16", "+8"),
        ("  e = uext.i32 d\n  call @sink(e)\n", "  call @sink(d)\n"),
    ] {
        s = s.replace(wide, thin);
    }
    format!("ptr32\n{s}")
}

fn o3(src: &str) -> (Module, Module) {
    let before = parse(src);
    let mut after = before.clone();
    optimize_module(&mut after, OptLevel::O3);
    verify_module(&after).unwrap_or_else(|e| panic!("{e}"));
    (before, after)
}

#[test]
fn headers_leave_the_memory_with_the_growth_functions() {
    let (before, after) = o3(HEADERS);
    let t = text(&after, "run");
    assert!(t.contains("slot 528 align 16") && !t.contains("@grow_one") && !t.contains("@drop_vec"), "{t}");
    let (a, b) = compare(&before, &after, 0..300, &[9, 60, 500]);
    assert!(b * 4 < a * 3, "{b} calls of the allocator, {a} before");
    // Two buffers that are never swapped have a room each.
    let apart = HEADERS.replace("  memcpy t, a, size\n  memcpy a, b, size\n  memcpy b, t, size\n", "");
    let (before, after) = o3(&apart);
    let t = text(&after, "run");
    assert_eq!(t.matches("slot 528 align 16").count(), 2, "{t}");
    compare(&before, &after, 0..300, &[60, 500]);
}

#[test]
fn buffers_of_32_bit_targets_have_a_room_too() {
    let src = narrow(TWO_BUFFERS);
    let before = parse(&src);
    let (after, done, left) = promoted(&src);
    assert_eq!((done, left), (2, 0));
    let t = text(&after, "run");
    assert_eq!(t.matches("slot 528 align 16").count(), 1, "{t}");
    let (a, b) = compare(&before, &after, 0..200, &[9, 60, 400]);
    assert!(b < a, "{b} calls of the allocator, {a} before");
    let (before, after) = o3(&narrow(HEADERS));
    let t = text(&after, "run");
    assert!(t.contains("slot 528 align 16") && !t.contains("@grow_one") && !t.contains("@drop_vec"), "{t}");
    let (a, b) = compare(&before, &after, 0..200, &[9, 60, 500]);
    assert!(b * 4 < a * 3, "{b} calls of the allocator, {a} before");
}

/// wasm32: the call after the marker must be followed by the `return` of its
/// results, which a copy of the function replaces by a jump to what follows.
#[test]
fn a_guaranteed_tail_call_keeps_its_function_out_of_line() {
    let then = r#"
decl @__forge_wasm_musttail(i64) -> i64 import nounwind
decl @next(i64) -> i64 import
func @grow_then(i64) -> i64 local noinline {
  sig0 = (i64) -> i64
block0(h: i64):
  ok = call @grow_one(h)
  a = symbol_addr @next
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(ok)
  return r
}
"#;
    let swapped = HEADERS.replace("  ok = call @grow_one(a)\n", "  ok = call @grow_then(a)\n");
    let apart = swapped.replace("  memcpy t, a, size\n  memcpy a, b, size\n  memcpy b, t, size\n", "");
    // Apart, the other buffer still leaves the heap.
    for (src, rooms) in [(swapped, 0), (apart, 1)] {
        let (_, after) = o3(&narrow(&format!("{src}{then}")));
        let t = text(&after, "run");
        assert!(!t.contains("@__forge_wasm_musttail") && t.contains("call @grow_then"), "{t}");
        assert_eq!(t.matches("slot 528 align 16").count(), rooms, "{t}");
        let t = text(&after, "grow_then");
        let mut lines = t.lines().skip_while(|l| !l.contains("call_indirect"));
        assert!(lines.next().is_some() && lines.next().is_some_and(|l| l.starts_with("  return ")), "{t}");
    }
}

#[test]
fn growth_functions_stay_out_of_line_without_a_gain() {
    let plain = |src: &str, why: &str| {
        let (before, after) = o3(src);
        let t = text(&after, "run");
        assert!(!t.contains("slot 528") && t.contains("@grow_one"), "{why}:\n{t}");
        compare(&before, &after, 0..20, &[60]);
    };
    // Something else takes the address of a header, or keeps the buffer:
    // the headers are swapped, so neither can go.
    let end = "block20:\n  call @drop_vec(a)\n";
    plain(&HEADERS.replace(end, "block20:\n  call @keep(a)\n  call @drop_vec(a)\n"), "header kept");
    // A frame that recursion multiplies stays as it is.
    let call = "block20:\n  brif acc, block40, block41\nblock40:\n  r = call @run(seed, zero)\n  jump block41\nblock41:\n  call @drop_vec(a)\n";
    plain(&HEADERS.replace(end, call), "recursive");
    // The same through another function.
    let through = "block20:\n  brif acc, block40, block41\nblock40:\n  r = call @again(seed)\n  jump block41\nblock41:\n  call @drop_vec(a)\n";
    let again = "func @again(i64) -> i64 export noinline {\nblock0(x: i64):\n  zero = iconst.i64 0\n  r = call @run(x, zero)\n  return r\n}\n";
    plain(&format!("{}{again}", HEADERS.replace(end, through)), "recursive through another function");
    // The loop only clears the buffers it fills: they were made before it.
    let (head, tail) = HEADERS.split_once("; DROP\n").unwrap();
    let (_, tail) = tail.split_once("block13:\n").unwrap();
    let clear =
        "block11:\n  store notrap aligned zero, a+16\n  store notrap aligned zero, b+16\n  jump block1(s1, n1, acc)\n";
    plain(&format!("{head}{clear}block13:\n{tail}"), "not made in a loop");
}

#[test]
fn one_buffer_is_promoted_when_the_other_cannot_be() {
    // `b` is only reached through its own header now, and its buffer is
    // handed to an unknown function.
    let src = HEADERS
        .replace("  memcpy t, a, size\n  memcpy a, b, size\n  memcpy b, t, size\n", "")
        .replace("  store s1, atb\n", "  store s1, atb\n  call @keep(pb)\n");
    let (_, after) = o3(&src);
    let t = text(&after, "run");
    assert_eq!(t.matches("slot 528 align 16").count(), 1, "{t}");
    assert_eq!(t.matches("call @grow_one").count(), 1, "{t}");
}

#[test]
fn callees_that_keep_the_pointer_keep_it_on_the_heap() {
    let callee = |body: &str| {
        format!(
            "{}func @look(i64) -> i64 local noinline {{\nblock0(p: i64):\n{body}  return v\n}}\ndata @cell export bss align 8 zero 8\n",
            HEADERS.replace("  store s1, at\n", "  store s1, at\n  w = call @look(at)\n  call @sink(w)\n")
        )
    };
    let read = callee("  v = load.i64 p\n");
    let (before, after) = o3(&read);
    let t = text(&after, "run");
    assert!(t.contains("slot 528") && t.contains("call @look"), "{t}");
    compare(&before, &after, 0..100, &[60]);
    let stored = callee("  v = load.i64 p\n  c = symbol_addr @cell\n  store p, c\n");
    let (before, after) = o3(&stored);
    let t = text(&after, "run");
    assert!(!t.contains("slot 528") && t.contains("call @look"), "{t}");
    compare(&before, &after, 0..20, &[60]);
}

/// The last element of a buffer of exactly the room, and of one more.
#[test]
fn the_room_holds_512_bytes() {
    let src = |first: &str, small: u64, large: u64| {
        format!(
            r#"
func @run(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  align = iconst.i64 16
  small = iconst.i64 {small}
  large = iconst.i64 {large}
  p = call @{first}(small, align)
  store x, p+{}
  q = call @__rust_realloc(p, small, align, large)
  v = load.i64 q+{}
  store y, q+{}
  w = load.i64 q+{}
  s = iadd v, w
  call @__rust_dealloc(q, large, align)
  return s
}}
"#,
            small - 8,
            small - 8,
            large - 8,
            large - 8
        )
    };
    for first in ["__rust_alloc", "__rust_alloc_zeroed"] {
        // The calls that are left: none; a new block and its release; a
        // block, moved and released.
        for (small, large, calls) in
            [(8, 512, 0), (504, 512, 0), (504, 520, 2), (512, 520, 2), (512, 1024, 2), (520, 528, 3)]
        {
            let src = src(first, small, large);
            let (m, done, left) = promoted(&src);
            assert_eq!((done, left), (1, 0));
            let args = [Val::u64(5), Val::u64(6)];
            let (x, y) = (run(&parse(&src), "run", &args), run(&m, "run", &args));
            check_refines(&x.0, &y.0).unwrap();
            assert_eq!((x.1, y.1), (3, calls), "{first} {small} {large}");
        }
    }
}

/// One buffer, reallocated once. `%` lines are replaced by the cases below.
const ONE: &str = r#"
data @cell export bss align 8 zero 8
func @run(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  zero = iconst.i64 0
  two = iconst.i64 2
  eight = iconst.i64 8
  align = iconst.i64 8
  small = iconst.i64 64
  large = iconst.i64 128
  other = symbol_addr @cell
  p = call @__rust_alloc(small, align)
  brif p, block1, block9
block1:
  store x, p+8
  q = call @__rust_realloc(p, small, align, large)
  brif q, block2, block9
block2:
  v = load.i64 q+8
  ;USE
  call @__rust_dealloc(q, large, align)
  return v
block9:
  trap 1
}
"#;

#[test]
fn pointers_that_go_elsewhere_stay_on_the_heap() {
    let used = |line: &str| ONE.replace(";USE", line);
    let (m, done, left) = promoted(ONE);
    assert_eq!((done, left), (1, 0));
    let args = [Val::u64(5), Val::u64(6)];
    let (x, y) = (run(&parse(ONE), "run", &args), run(&m, "run", &args));
    check_refines(&x.0, &y.0).unwrap();
    assert_eq!((x.1, y.1), (3, 0));
    // Uses that do not keep the pointer.
    for line in [
        "store y, q+24",
        "e = iadd q, small\n  d = isub e, q\n  call @sink(d)",
        "e = isub q, eight\n  w = load.i64 e+16\n  call @sink(w)",
        "c = icmp ult q, zero\n  s = select c, y, x\n  call @sink(s)",
        "s = select y, q, zero\n  w = load.i64 s+8\n  call @sink(w)",
        "memcpy other, q, eight",
        "memcpy q, other, eight",
        "memset q, y, small",
        "r = call @memcmp(q, other, eight)",
    ] {
        let line = line.replace("memset q, y, small", "b = iconst.i8 3\n  memset q, b, small");
        let src = used(&line);
        let (m, done, left) = promoted(&src);
        assert_eq!((done, left), (1, 0), "{line}");
        let (x, y) = (run(&parse(&src), "run", &args), run(&m, "run", &args));
        check_refines(&x.0, &y.0).unwrap_or_else(|e| panic!("{line}: {e}"));
        assert_eq!(y.1, 0, "{line}");
    }
    // Uses that may.
    for line in [
        "store q, other",
        "e = iadd q, eight\n  store e, other",
        "store q, q+16",
        "call @keep(q)",
        "call @sink(q)",
        "e = iadd q, q",
        "e = isub other, q",
        "e = isub q, y",
        "e = bxor q, y",
        "e = ishl q, two",
        "c = icmp eq q, other",
        "c = icmp eq q, eight",
        "s = select y, q, other\n  w = load.i64 s",
        "s = select q, y, zero",
        "memcpy other, q, q",
        "r = call @memcmp(q, other, q)",
        "w = load.i64 volatile q+8",
        "store volatile y, q+8",
        "w = atomic_load.i64 seqcst q",
        "atomic_store seqcst y, q",
        "r = call @__rust_alloc(q, align)",
        "r = call @__rust_realloc(q, large, align, q)",
        "call @__rust_dealloc(q, q, align)",
    ] {
        let (_, done, left) = promoted(&used(line));
        assert_eq!((done, left), (0, 1 + usize::from(line.contains("realloc"))), "{line}");
    }
    // A block parameter that may hold a pointer from elsewhere.
    for from in ["other", "x", "e"] {
        let src = ONE
            .replace(
                "  brif p, block1, block9\nblock1:\n",
                &format!("  e = iadd other, eight\n  brif x, block1(p), block1({from})\nblock1(r: i64):\n"),
            )
            .replace("store x, p+8", "store x, r+8")
            .replace("realloc(p,", "realloc(r,");
        let (_, done, left) = promoted(&src);
        assert_eq!((done, left), (0, 1), "{from}");
    }
    // An allocation that ends its block with an unwind edge.
    let src = format!("unwind\n{DECLS}{ONE}").replace("nounwind", "").replace(
        "  brif p, block1, block9\nblock1:\n",
        "  invoke block1, unwind block8\nblock8:\n  l = landingpad\n  trap 1\nblock1:\n",
    );
    let mut m = parse_module(&src).unwrap_or_else(|e| panic!("{e}"));
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
    assert_eq!(crate::growbuf::promote(m.bodies.iter_mut().flatten().next().unwrap(), &cx), (0, 1));
    // Returned, joined with an unknown pointer, or allocated otherwise.
    for (from, to) in [
        ("return v", "return q"),
        ("p = call @__rust_alloc(small, align)", "p = load.i64 other"),
        ("p = call @__rust_alloc(small, align)", "p = iadd x, zero"),
        ("p = call @__rust_alloc(small, align)", "p = nonnull.i64 x"),
        ("p = call @__rust_alloc(small, align)", "p = select y, other, zero"),
        ("align = iconst.i64 8", "align = iconst.i64 32"),
        ("align = iconst.i64 8", "align = iadd y, two"),
    ] {
        let (_, done, left) = promoted(&ONE.replace(from, to));
        assert_eq!((done, left), (0, 1), "{to}");
    }
}

#[test]
fn at_most_eight_rooms_per_function() {
    // Nine buffers, one after the other.
    let mut body = String::new();
    for k in 0..9 {
        body += &format!(
            "  p{k} = call @__rust_alloc(small, align)\n  q{k} = call @__rust_realloc(p{k}, small, align, large)\n  store x, q{k}\n  v{k} = load.i64 q{k}\n  call @sink(v{k})\n  call @__rust_dealloc(q{k}, large, align)\n"
        );
    }
    let src = format!(
        "func @run(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  align = iconst.i64 8\n  small = iconst.i64 64\n  large = iconst.i64 128\n{body}  return x\n}}\n"
    );
    let (m, done, left) = promoted(&src);
    assert_eq!((done, left), (8, 1));
    compare(&parse(&src), &m, 0..3, &[1]);
}
