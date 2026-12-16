// Dynamic dispatch and unwinding torture: closures as `Fn`/`FnMut`/
// `FnOnce` (by reference, boxed, generic), trait objects through `&dyn`
// and `Box<dyn>` (devirtualizable and not), default methods and
// supertraits, `catch_unwind` with destructors running in order on the way
// out, panics in drops of nested scopes, and `Rc`/`RefCell` drop order.

use std::cell::RefCell;
use std::hint::black_box as bb;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
include!("common.rs");

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}
fn log(v: u32) {
    LOG.with(|l| l.borrow_mut().push(v));
}
fn take_log() -> Vec<u32> {
    LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

struct Noisy(u32);
impl Drop for Noisy {
    fn drop(&mut self) {
        log(self.0);
    }
}

trait Shape {
    fn area(&self) -> u64;
    fn name(&self) -> u32 {
        7
    }
    fn scaled(&self, k: u64) -> u64 {
        self.area() * k + self.name() as u64
    }
}
trait Named: Shape {
    fn id(&self) -> u64;
}
struct Sq(u64);
struct Rect(u64, u64);
struct Tri {
    b: u64,
    h: u64,
    _guard: Noisy,
}
impl Shape for Sq {
    fn area(&self) -> u64 {
        self.0 * self.0
    }
}
impl Shape for Rect {
    fn area(&self) -> u64 {
        self.0 * self.1
    }
    fn name(&self) -> u32 {
        11
    }
}
impl Shape for Tri {
    fn area(&self) -> u64 {
        self.b * self.h / 2
    }
    fn scaled(&self, k: u64) -> u64 {
        self.area() + k
    }
}
impl Named for Rect {
    fn id(&self) -> u64 {
        self.0 ^ 0xabc
    }
}

#[inline(never)]
fn total(shapes: &[Box<dyn Shape>], k: u64) -> u64 {
    shapes.iter().map(|s| s.scaled(k)).fold(0, u64::wrapping_add)
}
#[inline(never)]
fn by_ref(s: &dyn Shape) -> u64 {
    s.area() ^ s.name() as u64
}
#[inline(never)]
fn upcast(n: &dyn Named) -> u64 {
    let s: &dyn Shape = n;
    n.id() + s.area()
}
// Devirtualizable: the concrete type is known after inlining.
fn known() -> u64 {
    let b: Box<dyn Shape> = Box::new(Rect(bb(3), 4));
    b.scaled(5)
}

#[inline(never)]
fn call_fn(f: &dyn Fn(u64) -> u64, x: u64) -> u64 {
    f(f(x))
}
#[inline(never)]
fn call_mut(f: &mut dyn FnMut(u64) -> u64, n: u64) -> u64 {
    (0..n).map(&mut *f).fold(0, u64::wrapping_add)
}
#[inline(never)]
fn call_once(f: Box<dyn FnOnce(u64) -> Vec<u64>>, x: u64) -> Vec<u64> {
    f(x)
}
fn generic_mut<F: FnMut(u32) -> u32>(mut f: F, n: u32) -> u32 {
    let mut s = 0u32;
    for i in 0..n {
        s = s.wrapping_add(f(i));
    }
    s
}
#[inline(never)]
fn compose(fs: Vec<Box<dyn Fn(i64) -> i64>>) -> impl Fn(i64) -> i64 {
    move |x| fs.iter().fold(x, |a, f| f(a))
}

#[inline(never)]
fn may_panic(k: u32) -> u32 {
    let _a = Noisy(100 + k);
    let v = {
        let _b = Noisy(200 + k);
        if k % 3 == 0 {
            panic!("k={k}");
        }
        k * 2
    };
    let _c = Noisy(300 + k);
    if k % 5 == 1 {
        let v: Vec<u32> = vec![1, 2, 3];
        return v[bb(k as usize)];
    }
    v
}

#[inline(never)]
fn nested_catch(k: u32) -> Result<u32, u32> {
    let _outer = Noisy(1000 + k);
    let inner = catch_unwind(AssertUnwindSafe(|| {
        let _x = Noisy(2000 + k);
        may_panic(k)
    }));
    match inner {
        Ok(v) => Ok(v),
        Err(_) => {
            let _y = Noisy(3000 + k);
            if k % 2 == 0 {
                Err(k)
            } else {
                // Re-panic from the handler: caught by the caller.
                std::panic::resume_unwind(Box::new(k))
            }
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut h = Hash::new("dyn");
    let shapes: Vec<Box<dyn Shape>> = (0..20u64)
        .map(|i| -> Box<dyn Shape> {
            match i % 3 {
                0 => Box::new(Sq(i)),
                1 => Box::new(Rect(i, i + 1)),
                _ => Box::new(Tri { b: i, h: i * 3, _guard: Noisy(i as u32) }),
            }
        })
        .collect();
    for k in 0..5 {
        h.add(total(bb(&shapes), bb(k)) as u128);
    }
    for s in &shapes {
        h.add(by_ref(bb(s.as_ref())) as u128);
    }
    h.add(upcast(bb(&Rect(5, 6))) as u128);
    h.add(known() as u128);
    drop(shapes);
    for v in take_log() {
        h.add(v as u128);
    }
    drop(h);
    let mut h = Hash::new("closures");
    let k = bb(17u64);
    h.add(call_fn(&|x| x * k + 1, bb(3)) as u128);
    let mut count = 0u64;
    h.add(call_mut(&mut |x| {
        count += x;
        count ^ k
    }, bb(30)) as u128);
    h.add(count as u128);
    let owned = vec![1u64, 2, 3];
    let r = call_once(Box::new(move |x| owned.into_iter().map(|v| v * x).collect()), bb(9));
    h.add(r.iter().fold(0u128, |a, &b| a * 1000 + b as u128));
    let mut state = 1u32;
    h.add(generic_mut(|i| {
        state = state.wrapping_mul(3) ^ i;
        state
    }, bb(100)) as u128);
    let c = compose(vec![Box::new(|x| x + 1), Box::new(move |x| x * k as i64), Box::new(|x| -x), Box::new(|x| x >> 1)]);
    for x in -5..5 {
        h.add(c(bb(x)) as u128);
    }
    let rc = Rc::new(RefCell::new(Vec::new()));
    let pushers: Vec<Box<dyn Fn(u32)>> = (0..4).map(|i| {
        let rc = rc.clone();
        Box::new(move |x: u32| rc.borrow_mut().push(x * 10 + i)) as Box<dyn Fn(u32)>
    }).collect();
    for (j, p) in pushers.iter().enumerate().rev() {
        p(j as u32);
    }
    drop(pushers);
    h.add(Rc::strong_count(&rc) as u128);
    for &v in rc.borrow().iter() {
        h.add(v as u128);
    }
    drop(h);
    if cfg!(panic = "abort") {
        // wasm32-wasip1: a panic aborts, nothing to catch.
        println!("unwind skip");
        return;
    }
    let mut h = Hash::new("unwind");
    for k in 0..16 {
        let r = catch_unwind(|| nested_catch(bb(k)));
        h.add(match r {
            Ok(Ok(v)) => v as u128,
            Ok(Err(e)) => 1 << 40 | e as u128,
            Err(p) => 1 << 50 | p.downcast_ref::<u32>().copied().unwrap_or(999) as u128,
        });
        for v in take_log() {
            h.add(v as u128);
        }
    }
}
