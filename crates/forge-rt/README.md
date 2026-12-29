# forge-rt

Format-independent storage for immutable UTF-8. `CompactStr` is 24 bytes,
stores up to 23 bytes inline and shares larger strings on clone. It borrows
as `str` and compares and hashes by contents. The underlying representation
is private. Use `forge_std_json.h` when passing strings across the C ABI.

```rust
use forge_rt::CompactStr;
let name: CompactStr = "build".parse().unwrap();
assert!(name.is_inline());
assert_eq!(name.as_str(), "build");
```

Dual-licensed under MIT or Apache-2.0.
