// Two clashing extern declarations of one symbol in one CGU: the first,
// used for its address, declares no return value; the second calls it with
// one. Codegen must follow the call site ABI, not the first declaration.

#[allow(clashing_extern_declarations)]
mod address_taken {
    unsafe extern "C" {
        fn forge_clashing_extern();
    }
    pub fn address() -> *const () {
        forge_clashing_extern as *const ()
    }
}

#[allow(clashing_extern_declarations)]
mod called {
    unsafe extern "C" {
        fn forge_clashing_extern() -> i32;
    }
    pub unsafe fn call() -> i32 {
        let _ = core::hint::black_box(super::address_taken::address());
        unsafe { forge_clashing_extern() }
    }
}

fn main() {
    let _ = unsafe { called::call() };
}
