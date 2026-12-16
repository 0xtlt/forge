// `black_box(())` after a call keeps the call out of tail position: the
// caller's frame stays on the stack. std marks the ends of a short backtrace
// that way (`__rust_end_short_backtrace`); without the frame, a panic prints
// an empty backtrace.
use std::cell::RefCell;
use std::hint::black_box;

thread_local! {
    static TRACE: RefCell<String> = const { RefCell::new(String::new()) };
}

#[inline(never)]
fn capture(n: usize) -> usize {
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let len = bt.len();
    TRACE.with(|t| *t.borrow_mut() = bt);
    (len > 0) as usize + n
}

#[inline(never)]
fn marker_indirect(f: fn(usize) -> usize, n: usize) -> usize {
    let r = f(n);
    black_box(());
    r
}

#[inline(never)]
fn marker_direct(n: usize) -> usize {
    let r = capture(n);
    black_box(());
    r
}

fn report(name: &str, r: usize) {
    let bt = TRACE.with(|t| t.borrow().clone());
    if std::env::var_os("SHOW_TRACE").is_some() {
        println!("{bt}");
    }
    println!("{name}: {r} capture {} marker {}", bt.contains("::capture"), bt.contains(name));
}

fn main() {
    report("::marker_indirect", marker_indirect(black_box(capture as fn(usize) -> usize), black_box(41)));
    report("::marker_direct", marker_direct(black_box(6)));
}
