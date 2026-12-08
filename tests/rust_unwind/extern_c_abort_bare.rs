// A panic that reaches a drop-free `extern "C"` function: with no locals to
// drop, MIR emits `UnwindAction::Terminate` directly on the call instead of
// routing through a cleanup block, exercising MSVC's `catch (...)` terminate
// pad at runtime.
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
extern "C" fn bare(n: u32) -> u32 {
    inner(n).wrapping_mul(2)
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let msg = info.payload_as_str().unwrap_or("?");
        eprintln!("panicked: {msg}");
    }));
    let _l = Loud("main");
    println!("ok {}", bare(1));
    let r = std::panic::catch_unwind(|| bare(std::hint::black_box(5)));
    println!("not reached: {}", r.is_err());
}
