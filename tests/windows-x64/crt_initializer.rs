// A constructor registered with the CRT, as winit and the `ctor` crate do
// on Windows: the CRT calls every pointer in `.CRT$XCU` before `main`.
static mut INIT: u32 = 0;

#[used]
#[unsafe(link_section = ".CRT$XCU")]
static INITER: unsafe extern "C" fn() = {
    unsafe extern "C" fn initer() {
        unsafe { INIT = 42 }
    }
    initer
};

fn main() {
    let init = unsafe { *std::ptr::addr_of!(INIT) };
    println!("init={init}");
    std::process::exit(if init == 42 { 0 } else { 1 });
}
