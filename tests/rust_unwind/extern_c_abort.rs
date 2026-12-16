// A panic that reaches an `extern "C"` function: it cannot unwind, so the
// process aborts there ("panic in a function that cannot unwind"), even
// under `catch_unwind`. The frames it left first drop their locals. A hook
// replaces the default one, which prints a backtrace for the second panic.
struct Loud(&'static str);

impl Drop for Loud {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

#[inline(never)]
fn inner(n: u32) -> u32 {
    let _l = Loud("inner");
    if n > 2 {
        panic!("boom {n}");
    }
    n + 1
}

#[inline(never)]
extern "C" fn boundary(n: u32) -> u32 {
    let _l = Loud("boundary");
    inner(n) * 2
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let msg = info.payload_as_str().unwrap_or("?");
        eprintln!("panicked: {msg}");
    }));
    let _l = Loud("main");
    println!("ok {}", boundary(1));
    let r = std::panic::catch_unwind(|| boundary(std::hint::black_box(5)));
    println!("not reached: {}", r.is_err());
}
