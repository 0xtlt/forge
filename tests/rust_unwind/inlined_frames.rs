// Panics crossing many inlined frames, generic code, closures, iterators,
// trait objects and deep recursion.
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);
static ORDER: AtomicU32 = AtomicU32::new(0);

struct G(u32);
impl Drop for G {
    #[inline(always)]
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
        // Order-sensitive hash of the drop sequence.
        let o = ORDER.load(Ordering::Relaxed);
        ORDER.store(o.wrapping_mul(1_000_003).wrapping_add(self.0), Ordering::Relaxed);
    }
}

#[inline(always)]
fn l5(x: u32) -> u32 {
    let _g = G(5);
    if x % 7 == 3 {
        panic!("l5 {x}");
    }
    x + 5
}
#[inline(always)]
fn l4(x: u32) -> u32 {
    let _g = G(4);
    l5(x * 2) + l5(x + 1)
}
#[inline(always)]
fn l3(x: u32) -> u32 {
    let _g = G(3);
    let a = l4(x);
    let _h = G(33);
    a ^ l4(x + 2)
}
#[inline(always)]
fn l2(x: u32) -> u32 {
    let _g = G(2);
    l3(x) + 1
}
#[inline(always)]
fn l1(x: u32) -> u32 {
    let _g = G(1);
    l2(x).wrapping_mul(3)
}

trait Shape {
    fn area(&self, scale: u32) -> u32;
}
struct Sq(u32);
struct Bad;
impl Shape for Sq {
    fn area(&self, scale: u32) -> u32 {
        self.0 * self.0 * scale
    }
}
impl Shape for Bad {
    fn area(&self, scale: u32) -> u32 {
        let _g = G(77);
        if scale > 2 {
            panic!("bad shape");
        }
        scale
    }
}

fn generic_sum<I: Iterator<Item = u32>>(it: I, f: impl Fn(u32) -> u32) -> u32 {
    let _g = G(9);
    it.map(|x| {
        let _inner = G(10);
        f(x)
    })
    .fold(0, |a, b| a.wrapping_add(b))
}

fn recurse(n: u32, limit: u32) -> u32 {
    let _g = G(n);
    if n == limit {
        panic!("bottom {n}");
    }
    1 + recurse(n + 1, limit)
}

fn report(title: &str, r: std::thread::Result<u32>) {
    let d = DROPS.swap(0, Ordering::Relaxed);
    let o = ORDER.swap(0, Ordering::Relaxed);
    match r {
        Ok(v) => println!("{title}: ok {v} drops {d} order {o}"),
        Err(e) => println!(
            "{title}: panic {:?} drops {d} order {o}",
            e.downcast_ref::<String>().map(|s| s.as_str()).or(e.downcast_ref::<&str>().copied())
        ),
    }
}

fn pseudo() -> Vec<u32> {
    (0..200).map(|i| (i * 7919) % 211).collect()
}

fn main() {
    panic::set_hook(Box::new(|_| {}));
    for x in 0..12 {
        report(&format!("l1({x})"), panic::catch_unwind(|| l1(x)));
    }
    let shapes: Vec<Box<dyn Shape>> = vec![Box::new(Sq(3)), Box::new(Bad), Box::new(Sq(5))];
    for scale in 1..5 {
        let r = panic::catch_unwind(AssertUnwindSafe(|| shapes.iter().map(|s| s.area(scale)).sum::<u32>()));
        report(&format!("shapes({scale})"), r);
    }
    for n in [3u32, 8, 20] {
        let r = panic::catch_unwind(|| generic_sum(0..n, |x| l5(x + 10)));
        report(&format!("generic({n})"), r);
    }
    for limit in [10u32, 2000] {
        report(&format!("recurse({limit})"), panic::catch_unwind(|| recurse(0, limit)));
    }
    // Sorting with a comparator that panics midway: the slice stays a
    // permutation.
    let mut v = pseudo();
    let mut calls = 0u32;
    let r = panic::catch_unwind(AssertUnwindSafe(|| {
        v.sort_by(|a, b| {
            calls += 1;
            if calls == 500 {
                panic!("cmp");
            }
            a.cmp(b)
        });
        0
    }));
    report("sort", r);
    let mut w = v.clone();
    w.sort();
    let mut x = pseudo();
    x.sort();
    println!("permutation kept: {}", w == x);
    // String growth with a drop guard.
    let r = panic::catch_unwind(|| {
        let mut s = String::new();
        let _g = G(50);
        for i in 0..100u32 {
            s.push_str(&i.to_string());
            if s.len() > 150 {
                panic!("long {}", s.len());
            }
        }
        s.len() as u32
    });
    report("string", r);
}
