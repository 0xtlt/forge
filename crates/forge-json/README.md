# forge-json

Typed RFC 8259 parsing and compact or indented UTF-8 serialization. The
decoder validates skipped data, caps nesting at 128 and supports borrowed
strings, `CompactStr` and owned values. `from_stream` accepts whitespace
separated texts, including NDJSON. Use `stream` or `stream_array` for lazy
iteration over borrowed input, or `stream_reader` and `stream_array_reader`
for owned items from a `BufRead` source. `validate` and `get_raw` operate on bytes.

```rust
let ids: Vec<u64> = forge_json::from_slice(b"[1,2]").unwrap();
assert_eq!(forge_json::to_string(&ids).unwrap(), "[1,2]");
```

Use `forge-std` for format-independent derives. The direct crate also
provides `ForgeJson` behind the default `derive` feature.

Dual-licensed under MIT or Apache-2.0.
