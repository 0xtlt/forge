# Forge Std JSON for Rust and native callers

See the [shared schema guide](serialization.md) for all formats, Cargo
dependencies and attributes. Use `forge std add json` in a Rust package to
install the bundled sources under `forge-libs/` and select just JSON. Cargo
resolves the relative path offline. Check in the directory, `Cargo.toml`
and the application lockfile. A collaborator can then run `cargo build`.
If unrelated packages cannot resolve offline, complete the staged install
with `cargo add --path forge-libs/forge-std --no-default-features --features json`.

```rust
use forge_std::{json, CompactStr, Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Event<'a> {
    id: CompactStr,
    r#type: &'a str,
    #[forge(rename = "created_at")]
    created: String,
    #[forge(default)]
    public: bool,
    #[forge(skip)]
    local: u32,
}

fn main() -> json::Result<()> {
    let bytes = br#"{"id":"7","type":"Push","created_at":"2026-01-01T00:00:00Z"}"#;
    let event: Event = json::from_slice(bytes)?;
    assert_eq!(event.id, "7");
    assert_eq!(event.r#type, "Push");
    assert!(!event.public);
    assert_eq!(event.local, 0);
    println!("{}", json::to_string(&event)?);
    Ok(())
}
```

For a path dependency on a Forge checkout, add `crates/forge-json` directly
with Cargo and import `forge_json::{self as json, CompactStr, ForgeJson}`.
The combined `ForgeJson` derive remains available for existing clients.
Disable the direct crate's default `derive` feature to omit the macro crate.
All direct and transitive dependencies of these libraries are in this repository.

## Build store

```sh
forge std warm json --release
forge std add json
forge build --release
cargo build --locked
```

The first command is optional. It builds a temporary application using the
bundled sources and the selected toolchain, then removes that application.
Use `forge std warm json` for a development build. The normal store validates
the compiler, backend, arguments, dependency identities, sources and tracked
environment before a hit. Changes to target, profile, flags, source or
workspace settings can cause misses. Each application still compiles its
own types and links its own binary. No project gets an implicit dependency,
and no compiler plugin is required by the library.

## Wire format and ownership

- `from_slice` checks UTF-8 while reading. `from_str` takes a UTF-8 string.
  Both require one complete JSON text. `from_stream` accepts whitespace-separated
  texts, including NDJSON, and returns a vector. For
  [lazy iteration](serialization.md#read-one-value-at-a-time) over texts or
  array elements, use `stream` or `stream_array` and their slice and reader
  variants. `validate` checks syntax without constructing values.
  `get_raw` borrows the exact JSON spelling of one member after validating the
  full object. `to_vec` and `to_string` produce compact UTF-8 JSON.
  `to_string_pretty` indents by two spaces. `Value<'_>` preserves the
  original spelling of JSON numbers, including arbitrarily long integers.
- `CompactStr` owns its bytes. On 64-bit targets it occupies the same 24 bytes
  as `String`. Values up to 23 UTF-8 bytes live inline. Longer values use
  `Arc<str>`. A decoder keeps up to four recently allocated strings of
  24 through 4096 bytes in a local ring. Repetition can reuse those allocations.
  Distinct long strings can allocate for every occurrence. Escapes in compact
  values decode on the stack up to 23 UTF-8 bytes. Longer escaped strings may
  require a temporary buffer. There is no global interner or borrowed buffer
  inside `CompactStr`.
- `&str` borrows unescaped input and rejects escapes. `Cow<'a, str>` borrows
  when possible and owns decoded escapes. `String` always owns its result.
- The codec also handles booleans, unit, integer and floating-point primitives,
  `Box`, `Option`, vectors, tuples up to twelve elements, and `HashMap` or
  `BTreeMap` with string, boolean or integer keys. Encoding supports slices. A hash map
  has no fixed iteration order. Floating-point inputs must fit the destination
  type as finite values. Non-finite outputs are errors.
- Derived records ignore unknown fields after validating them. A repeated
  known member or map key is an error. Missing `Option` fields default to
  `None`. `#[forge(default)]` fills a missing field with `Default::default()`.
  `#[forge(skip)]` omits a field on output and uses its default on input.
  Raw identifiers use the unprefixed field name. Use the shared `Deserialize`
  and `Serialize` traits in manual implementations. The codec also exposes
  `Decoder` and a reusable `Encoder`.
- Readers enforce a maximum of 128 nested arrays or objects. Strings reject
  unescaped controls, invalid UTF-8 and unpaired UTF-16 surrogates. Number
  syntax is checked even when an unknown value is skipped. `Error` exposes
  a zero-based byte offset and one-based line and byte column.
- Ordinary string records can match declaration-order keys directly.
  Reordered fields, escapes and other spellings go through the general
  decoder. It dispatches by byte length and up to four leading bytes, then
  compares the whole key. The scanner uses SSE2, AVX2 or little-endian NEON
  when enabled at compile time. `forge-json/portable` forces the word scanner.
  Input needs no padding. When collecting large arrays or streams into a
  vector, the decoder samples up to 32 elements in at most 4 KiB of stack
  slots. It uses their mean encoded size for one bounded growth estimate.
  Both the decoder and encoder cap individual speculative reservations at
  16 MiB. Larger inputs still work through ordinary vector growth.

## Enums

```rust
use forge_std::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[forge(tag = "kind", content = "data")]
enum Message {
    Ready,
    Name(String),
    Point(i32, i32),
    Count { n: u64 },
}
```

Here `Point(3, 4)` becomes `{"kind":"Point","data":[3,4]}`. Content may
precede the tag. With only `#[forge(tag = "kind")]`, unit and named variants
share the outer object, for example `{"kind":"Count","n":7}`. Without a tag,
unit variants are strings, a single payload is unwrapped, and other variants
use an object with one named member, for example `{"Point":[3,4]}`.
`#[forge(rename = "...")]` sets a variant name.

## Native interface

`forge-rt` owns the string representation. `forge-json` owns JSON parsing
and encoding. `forge-std` re-exports the codec alongside the shared traits and derives.
Rust calls these libraries directly. The separate `forge-std-json` crate
builds static and dynamic libraries with a C ABI. It exposes validation,
string scanning, raw member lookup, JSON string encoding and decoding, and
owned string slots. Typed record derives are a Rust feature.

See the [C header](../crates/forge-std-json/include/forge_std_json.h) and
[example](../crates/forge-std-json/examples/event.c) for lifetimes and error
handling. Bindings can use C-compatible pointers and byte lengths. The
24-byte, 8-byte-aligned string slot is opaque. Never copy a slot as bytes.
Use `forge_rt_str_clone` and drop each initialized slot exactly once. A
borrowed member expires with the input. A string view expires with its owner.

Run the following on Linux from the repository root.

```sh
cargo build --locked --release -p forge-std-json
cc -std=c11 -Icrates/forge-std-json/include crates/forge-std-json/examples/event.c \
    -Ltarget/release -lforge_std_json -Wl,-rpath,"$PWD/target/release" -o target/event
target/event
```

See the [GH Archive results](benchmarks.md#forge-std) for decoding time
and allocation counts, and the [benchmark procedure](../bench/json/README.md) for reproduction,
SIMD checks, the external JSON corpus and Miri.
