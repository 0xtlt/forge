// Drop order while a panic unwinds: locals, temporaries, fields, partially
// built collections, loop bodies, values kept in registers across calls.
use std::cell::RefCell;
use std::panic::{self, AssertUnwindSafe};

thread_local! {
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}
fn log(s: String) {
    LOG.with(|l| l.borrow_mut().push(s));
}
fn flush(title: &str) {
    let v = LOG.with(|l| std::mem::take(&mut *l.borrow_mut()));
    println!("{title}: {}", v.join(" "));
}

struct D(u32);
impl Drop for D {
    fn drop(&mut self) {
        log(format!("d{}", self.0));
    }
}

struct Pair {
    a: D,
    b: D,
}

#[inline(never)]
fn may_panic(n: u32, at: u32) -> u32 {
    if n == at {
        panic!("at {n}");
    }
    n * 3 + 1
}

#[inline(never)]
fn locals(at: u32) -> u32 {
    let _a = D(1);
    let x = may_panic(1, at);
    let _b = D(2);
    let y = may_panic(2, at);
    let p = Pair { a: D(3), b: D(4) };
    let z = may_panic(3, at);
    drop(p.a);
    let w = may_panic(4, at);
    let _keep = p.b;
    x + y + z + w + may_panic(5, at)
}

#[inline(never)]
fn build_vec(n: u32, at: u32) -> Vec<D> {
    let mut v = Vec::new();
    for i in 0..n {
        v.push(D(10 + may_panic(i, at)));
    }
    v
}

#[inline(never)]
fn build_array(at: u32) -> [D; 4] {
    [D(may_panic(0, at)), D(may_panic(1, at)), D(may_panic(2, at)), D(may_panic(3, at))]
}

#[inline(never)]
fn in_loop(at: u32) -> u64 {
    let mut acc = 0u64;
    let outer = D(100);
    for i in 0..6u32 {
        let g = D(200 + i);
        acc = acc.wrapping_mul(31).wrapping_add(may_panic(i, at) as u64);
        if i % 2 == 0 {
            continue;
        }
        std::mem::forget(g);
    }
    drop(outer);
    acc
}

struct Show(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, f64, f64);
impl Drop for Show {
    fn drop(&mut self) {
        log(format!(
            "show({},{},{},{},{},{},{},{},{},{},{},{})",
            self.0, self.1, self.2, self.3, self.4, self.5, self.6, self.7, self.8, self.9, self.10, self.11
        ));
    }
}

// Many values live across the call that unwinds (callee-saved registers and
// spill slots must hold them at the landing pad).
#[inline(never)]
fn many_live(at: u32, s: &[u64; 12], f: f64) -> u64 {
    let (a, b, c, d) = (s[0] + 1, s[1] * 3, s[2] ^ 5, s[3] + s[4]);
    let (e, g, h, i) = (s[5] << 2, s[6] | 9, s[7] - 1, s[8] * s[9]);
    let (j, k) = (s[10] + 7, s[11] * 11);
    let fa = f * 1.5;
    let fb = f + 2.25;
    let r = may_panic(7, at) as u64;
    let _s = Show(a, b, c, d, e, g, h, i, j, k, fa, fb);
    let r2 = may_panic(8, at) as u64;
    r + r2 + a + b + c + d + e + g + h + i + j + k + (fa + fb) as u64
}

fn run<T: std::fmt::Debug>(title: &str, f: impl FnOnce() -> T) {
    let r = panic::catch_unwind(AssertUnwindSafe(f));
    match r {
        Ok(v) => println!("{title} -> ok {v:?}"),
        Err(e) => println!("{title} -> panic {:?}", e.downcast_ref::<String>()),
    }
    flush(title);
}

fn main() {
    panic::set_hook(Box::new(|_| {}));
    for at in [99, 1, 2, 3, 4, 5] {
        run(&format!("locals({at})"), || locals(at));
    }
    for at in [99, 0, 3] {
        run(&format!("vec({at})"), || build_vec(5, at).len());
        run(&format!("array({at})"), || build_array(at).len());
        run(&format!("loop({at})"), || in_loop(at));
    }
    let s = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];
    for at in [99, 7, 8] {
        run(&format!("live({at})"), || many_live(at, &s, 0.5));
    }
}
