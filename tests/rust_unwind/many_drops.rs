// One function with hundreds of live locals to drop and as many calls that
// can unwind (the shape of `proc_macro::quote::quote`): every local is
// dropped once, in reverse order, wherever the panic starts.
use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};

thread_local! {
    static NEXT: Cell<u32> = const { Cell::new(0) };
    static SUM: Cell<u64> = const { Cell::new(0) };
    static DROPS: Cell<u32> = const { Cell::new(0) };
}

struct D {
    id: u32,
    weight: u64,
}

impl D {
    #[inline(never)]
    fn new(at: u32) -> D {
        let id = NEXT.get();
        NEXT.set(id + 1);
        if id == at {
            panic!("at {id}");
        }
        D { id, weight: id as u64 * 0x9e37_79b9 + 1 }
    }
}

impl Drop for D {
    // Out of line: the locals' addresses escape in the cleanup code only.
    #[inline(never)]
    fn drop(&mut self) {
        // Order-sensitive checksum.
        SUM.set(SUM.get().wrapping_mul(31).wrapping_add(self.weight ^ self.id as u64));
        DROPS.set(DROPS.get() + 1);
    }
}

macro_rules! x4 {
    ($($t:tt)*) => { $($t)* $($t)* $($t)* $($t)* };
}

#[inline(never)]
fn many(at: u32) -> u64 {
    let mut acc = 0u64;
    x4! { x4! { x4! { x4! {
        let d = D::new(at);
        acc = acc.wrapping_add(d.weight);
    } } } }
    acc
}

fn main() {
    panic::set_hook(Box::new(|_| {}));
    for at in [u32::MAX, 0, 1, 7, 100, 254, 255, 256] {
        NEXT.set(0);
        SUM.set(0);
        DROPS.set(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| many(at)));
        println!("at {at}: {:?} drops {} sum {:#x}", r.ok(), DROPS.get(), SUM.get());
    }
}
