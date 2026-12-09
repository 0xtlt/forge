// LICM must not hoist guarded `readonly notrap` loads (such as vtable loads
// behind `Option<&dyn Trait>`) out of diverging loops or past calls that may
// unwind.

use std::hint::black_box;

trait Foo {
    fn get(&self) -> u32;
}

struct Val(u32);
impl Foo for Val {
    fn get(&self) -> u32 {
        self.0
    }
}

#[inline(never)]
fn maybe_stop(n: &mut u32) {
    if *n == 0 {
        panic!("stop");
    }
    *n -= 1;
}

#[inline(never)]
fn loop_guarded_dyn(opt: Option<&dyn Foo>, mut n: u32) -> ! {
    loop {
        maybe_stop(&mut n);
        if let Some(x) = opt {
            black_box(x.get());
        }
    }
}

#[inline(never)]
fn loop_post_call_vtable(x: Option<&dyn Foo>, mut n: u32) -> u32 {
    let mut acc = 0u32;
    loop {
        maybe_stop(&mut n);
        if let Some(f) = x {
            acc = acc.wrapping_add(f.get());
        }
        if n == 0 {
            return acc;
        }
    }
}

fn main() {
    // Silence the default panic hook so OS thread IDs on stderr don't differ across runs.
    std::panic::set_hook(Box::new(|_| {}));

    let r1 = std::panic::catch_unwind(|| loop_guarded_dyn(black_box(None), black_box(0)));
    println!("none_stop={}", r1.is_err());

    let v = Val(7);
    let r2 = std::panic::catch_unwind(|| loop_guarded_dyn(black_box(Some(&v)), black_box(2)));
    println!("some_stop={}", r2.is_err());

    let r3 = std::panic::catch_unwind(|| loop_post_call_vtable(black_box(None), black_box(0)));
    println!("post_call_none={}", r3.is_err());

    let r4 = loop_post_call_vtable(black_box(Some(&v)), black_box(3));
    println!("post_call_some={r4}");
}
