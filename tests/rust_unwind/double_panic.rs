// A panic in a destructor while another panic unwinds: the process aborts
// (after running the destructors up to that point).
struct Loud(&'static str);
impl Drop for Loud {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
struct Bomb;
impl Drop for Bomb {
    fn drop(&mut self) {
        println!("bomb drop");
        if std::thread::panicking() {
            panic!("second panic");
        }
    }
}
#[inline(never)]
fn inner() {
    let _a = Loud("inner-a");
    let _b = Bomb;
    let _c = Loud("inner-c");
    panic!("first panic");
}
fn main() {
    std::panic::set_hook(Box::new(|i| println!("hook: {}", i.payload().downcast_ref::<&str>().copied().unwrap_or("?"))));
    let _outer = Loud("outer (never dropped)");
    let r = std::panic::catch_unwind(inner);
    println!("unreachable {}", r.is_err());
}
