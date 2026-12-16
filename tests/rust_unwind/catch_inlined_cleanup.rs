// A panic that crosses a cleanup in the frame that catches it: once the
// closure is inlined under `catch_unwind` (a thread's main function,
// hashbrown's `test_catch_panic_clone_from` tests), the call site of its
// cleanup is in the catching frame, and the unwinder's search for a
// handler must stop there ("failed to initiate panic" otherwise).
use std::thread;

struct Guard(&'static str);
impl Drop for Guard {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

struct Item(u32, bool);
impl Clone for Item {
    fn clone(&self) -> Self {
        if self.1 {
            panic!("panic in clone")
        }
        Item(self.0, false)
    }
}

fn copy_all(src: &[Item]) -> Vec<Item> {
    let _g = Guard("copy_all");
    src.iter().cloned().collect()
}

fn main() {
    let items: Vec<Item> = (0..8).map(|i| Item(i, i == 5)).collect();
    let r = thread::spawn(move || {
        let _g = Guard("thread");
        copy_all(&items).len()
    })
    .join();
    println!("joined: {}", r.is_err());
    let r = std::panic::catch_unwind(|| {
        let _g = Guard("closure");
        copy_all(&[Item(1, true)]).len()
    });
    println!("caught: {}", r.is_err());
    let r = thread::scope(|s| {
        s.spawn(|| {
            let _g = Guard("scoped");
            copy_all(&[Item(1, false), Item(2, true)]).iter().map(|i| i.0).sum::<u32>()
        })
        .join()
    });
    println!("scoped: {}", r.is_err());
}
