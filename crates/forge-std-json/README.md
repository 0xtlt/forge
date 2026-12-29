# forge-std-json

C ABI v1 for JSON validation, borrowed member lookup, string scanning and
owned compact UTF-8 strings. Build with `cargo build --release` for the
static and shared libraries. See `include/forge_std_json.h` for lifetime,
alignment and ownership rules, and `examples/event.c` for a C11 client.
The same client also builds as C++11.

Rust callers can use `forge-std` directly.

Dual-licensed under MIT or Apache-2.0.
