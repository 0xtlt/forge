# forge-toml

Native TOML 1.0 documents. The root is a table. The reader supports table
arrays, dotted and quoted keys, multiline strings, inline tables and mixed
arrays. Date and time literals are validated and exposed as text. Writing
that text produces a quoted string. Map entries with `None` are omitted.
Integers use the signed 64-bit TOML range and nesting is bounded at 64.

```rust
use std::collections::BTreeMap;
let ports: BTreeMap<String, u16> = forge_toml::from_str("api = 443").unwrap();
assert_eq!(ports["api"], 443);
```

Use `forge-std` for typed record derives. Dual-licensed under MIT or Apache-2.0.
