//! Minimal `wasm32-unknown-unknown` bin crate whose `main` export must carry
//! the C `(i32, i32) -> i32` signature expected by `wasm-bindgen`.

#[link(wasm_import_module = "host")]
extern "C" {
    fn record(val: i32);
}

fn main() {
    unsafe {
        record(11);
        record(31);
    }
}
