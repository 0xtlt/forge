// One symbol declared twice: `extern "C-unwind"`, and `extern "C"`, which
// promises that a call does not unwind. The promise only holds for the calls
// of the second: the destructors run for those of the first, and for those of
// the definition. (In the other order LLVM believes the promise for all.)
use std::panic::{catch_unwind, panic_any, set_hook};

struct Note(&'static str);
impl Drop for Note {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

mod callers {
    use super::Note;
    mod first {
        extern "C-unwind" {
            pub fn two_promises_thrower(x: i32) -> i32;
        }
    }
    mod second {
        #[allow(clashing_extern_declarations)]
        extern "C" {
            pub fn two_promises_thrower(x: i32) -> i32;
        }
    }
    #[inline(never)]
    pub fn first(x: i32) -> i32 {
        let _note = Note("first");
        unsafe { first::two_promises_thrower(x) + 1 }
    }
    #[inline(never)]
    pub fn second(x: i32) -> i32 {
        let _note = Note("second");
        unsafe { second::two_promises_thrower(x) + 1 }
    }
}

mod definition {
    use super::{panic_any, Note};
    #[no_mangle]
    #[inline(never)]
    pub extern "C-unwind" fn two_promises_thrower(x: i32) -> i32 {
        if x > 0 {
            panic_any(x)
        }
        // (Recursive, so that it stays a function of its own.)
        if x < -1 { two_promises_thrower(x + 2) - 2 } else { x }
    }
    #[inline(never)]
    pub fn direct(x: i32) -> i32 {
        let _note = Note("definition");
        two_promises_thrower(x) + 1
    }
}

fn main() {
    set_hook(Box::new(|_| {}));
    let n = std::env::args().count() as i32;
    println!("{}", callers::second(-9 * n));
    for f in [callers::first, definition::direct] {
        println!("{:?}", catch_unwind(|| f(n)).map_err(|e| *e.downcast::<i32>().unwrap()));
    }
}
