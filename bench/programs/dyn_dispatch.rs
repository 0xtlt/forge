// Trait objects and function pointers whose target is known at compile
// time, but only through a join, a helper's parameter or result, or a
// field: what a devirtualizer has to see through. `dynamic` is the
// control: its targets are not known, and its calls stay indirect.

use std::hint::black_box;

trait Shape {
    fn area(&self) -> u64;
    fn grow(&mut self, by: u64);
}

struct Square(u64);
struct Rect(u64, u64);

impl Shape for Square {
    fn area(&self) -> u64 {
        self.0.wrapping_mul(self.0)
    }
    fn grow(&mut self, by: u64) {
        self.0 = self.0.wrapping_add(by);
    }
}

impl Shape for Rect {
    fn area(&self) -> u64 {
        self.0.wrapping_mul(self.1)
    }
    fn grow(&mut self, by: u64) {
        self.0 = self.0.wrapping_add(by);
        self.1 ^= by;
    }
}

/// Both arms of the join make a `&dyn Shape` of the same type.
#[inline(never)]
fn join_same(a: &Square, b: &Square, n: u64) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        let s: &dyn Shape = if i & 3 == 0 { a } else { b };
        acc = acc.rotate_left(5) ^ s.area().wrapping_add(i);
    }
    acc
}

/// The arms make two types: a guarded call of each.
#[inline(never)]
fn join_two(a: &Square, b: &Rect, n: u64) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        let s: &dyn Shape = if i & 3 == 0 { a } else { b };
        acc = acc.rotate_left(5) ^ s.area().wrapping_add(i);
    }
    acc
}

/// A helper every caller gives the same type.
#[inline(never)]
fn total_area(s: &dyn Shape, n: u64) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        acc = acc.rotate_left(7).wrapping_add(s.area() ^ i);
    }
    acc
}

/// The helper's parameter goes on to another helper.
#[inline(never)]
fn relay(s: &dyn Shape, n: u64) -> u64 {
    total_area(s, n / 2).wrapping_add(total_area(s, n - n / 2))
}

/// A boxed object of one type from two arms, mutated, read and dropped.
#[inline(never)]
fn boxed(flag: bool, n: u64) -> u64 {
    let mut b: Box<dyn Shape> = if flag { Box::new(Square(n)) } else { Box::new(Square(n ^ 0x55)) };
    let mut acc = 0u64;
    for i in 0..n {
        b.grow(i & 7);
        acc = acc.wrapping_add(b.area());
    }
    acc
}

/// A boxed object of one type from three arms, given to a helper.
#[inline(never)]
fn consume(b: Box<dyn Shape>, n: u64) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        acc = acc.rotate_left(3) ^ b.area().wrapping_add(i);
    }
    acc
}

#[inline(never)]
fn boxed_arg(k: u64, n: u64) -> u64 {
    let b: Box<dyn Shape> = match k {
        0 => Box::new(Square(1)),
        1 => Box::new(Square(2)),
        _ => Box::new(Square(k)),
    };
    consume(b, n)
}

/// A boxed object of one type that a function returns.
#[inline(never)]
fn make(k: u64) -> Box<dyn Shape> {
    if k == 0 { Box::new(Square(3)) } else { Box::new(Square(k)) }
}

#[inline(never)]
fn returned(k: u64, n: u64) -> u64 {
    let b = make(k);
    let mut acc = 0u64;
    for i in 0..n {
        acc = acc.rotate_left(3) ^ b.area().wrapping_add(i);
    }
    acc
}

/// A closure behind `&mut dyn FnMut`, given to a helper that is not inlined.
#[inline(never)]
fn each(n: u64, f: &mut dyn FnMut(u64)) {
    for i in 0..n {
        f(i);
    }
}

#[inline(never)]
fn callback(n: u64) -> u64 {
    let mut acc = 0u64;
    each(n, &mut |i| acc = acc.rotate_left(3) ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    acc
}

/// A table of function pointers in a static.
struct Ops {
    map: fn(u64) -> u64,
    fold: fn(u64, u64) -> u64,
}

fn triple(x: u64) -> u64 {
    x.wrapping_mul(3)
}

fn mix(a: u64, b: u64) -> u64 {
    a.rotate_left(9) ^ b
}

static OPS: Ops = Ops { map: triple, fold: mix };

#[inline(never)]
fn run_ops(ops: &Ops, n: u64) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        acc = (ops.fold)(acc, (ops.map)(i));
    }
    acc
}

/// A function pointer that is the same on every path to its call.
#[inline(never)]
fn pick(n: u64) -> u64 {
    let f: fn(u64) -> u64 = if n & 1 == 0 { triple } else { black_box(triple) };
    let g: fn(u64) -> u64 = if n & 2 == 0 { triple } else { triple };
    let mut acc = 0u64;
    for i in 0..n {
        acc = acc.rotate_left(1) ^ g(i) ^ f(1);
    }
    acc
}

/// A `&dyn` in a struct on the caller's stack, read through a reference.
struct Scene<'a> {
    shape: &'a dyn Shape,
    scale: u64,
}

#[inline(never)]
fn render(scene: &Scene, n: u64) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        acc = acc.rotate_left(11).wrapping_add(scene.shape.area().wrapping_mul(scene.scale) ^ i);
    }
    acc
}

#[inline(never)]
fn scene(side: u64, n: u64) -> u64 {
    let sq = Square(side);
    let scene = Scene { shape: &sq, scale: 3 };
    render(&scene, n)
}

/// Not known: the calls stay indirect.
#[inline(never)]
fn dynamic(shapes: &mut [Box<dyn Shape>], n: u64) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        let k = (i % shapes.len() as u64) as usize;
        shapes[k].grow(i & 1);
        acc = acc.rotate_left(5) ^ shapes[k].area();
    }
    acc
}

fn main() {
    let n = black_box(40_000_000u64);
    let (a, b, r) = (Square(black_box(3)), Square(black_box(5)), Rect(black_box(4), black_box(9)));
    let mut out = [0u64; 11];
    out[0] = join_same(&a, &b, n);
    out[1] = join_two(&a, &r, n);
    out[2] = relay(&a, n);
    out[3] = boxed(black_box(true), n);
    out[4] = callback(n);
    out[5] = run_ops(&OPS, n);
    out[6] = pick(n);
    out[7] = scene(black_box(7), n);
    let mut shapes: Vec<Box<dyn Shape>> = Vec::new();
    for i in 0..black_box(16u64) {
        if i % 3 == 0 {
            shapes.push(Box::new(Rect(i, i + 1)));
        } else {
            shapes.push(Box::new(Square(i)));
        }
    }
    out[8] = dynamic(&mut shapes, n);
    out[9] = boxed_arg(black_box(2), n);
    out[10] = returned(black_box(1), n);
    for (i, v) in out.iter().enumerate() {
        println!("{i} {v:016x}");
    }
}
