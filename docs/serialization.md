# Forge Std for JSON, YAML and TOML

[`forge-std`](../crates/forge-std/README.md) works with stock Cargo on
Rust 1.85 or newer. The three formats are enabled by default and share
a single schema. The same crate also exposes [allocation](forge-alloc.md),
[hashing](hash.md), [time](time.md), [logging](log.md) and [regular
expressions](regex.md). Choose one dependency line.

```toml
[dependencies]
forge-std = "0.3.0"
# forge-std = { version = "0.3", default-features = false, features = ["json"] }
# forge-std = { version = "0.3", features = ["full"] }
```

The eight module features are `json`, `yaml`, `toml`, `alloc`, `hash`,
`time`, `log` and `regex`. `full` enables them together. With every module
disabled, `CompactStr`, `Value`, the traits and the two derives remain
available. The derives use Rust's `proc_macro` API and need no third-party
parser. Use `forge-rt` directly if you only need string storage.

## One schema for three formats

```rust
use forge_std::{json, toml, yaml, CompactStr, Deserialize, Serialize};

#[derive(Serialize, Deserialize, PartialEq, Debug)]
#[forge(rename_all = "camelCase", deny_unknown_fields)]
struct Service {
    #[forge(alias = "name")]
    service_name: CompactStr,
    #[forge(default)]
    ports: Vec<u16>,
    #[forge(skip_serializing_if = "Option::is_none")]
    contact: Option<String>,
}

fn main() -> forge_std::Result<()> {
    let service: Service = yaml::from_str("name: search\nports: [443, 8443]\n")?;
    let bytes = json::to_vec(&service)?;
    assert_eq!(json::from_slice::<Service>(&bytes)?, service);
    let config = toml::to_string(&service)?;
    assert_eq!(toml::from_str::<Service>(&config)?, service);
    Ok(())
}
```

## Inspect a document or borrow a single field

Use `Value<'de>` when the schema is unknown. All formats share the same type.
Indexing a missing key, an out-of-range index or a scalar returns a shared
null. Use `get` or `get_index` to tell an absent entry from an explicit null.
Call `into_owned()` to keep a subtree after dropping the input.

```rust
use forge_std::{json, toml, yaml, Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Envelope<'a> {
    user: json::RawValue<'a>,
}

fn main() -> forge_std::Result<()> {
    let text = r#"{"user":{"name":"Ada","ids":[7, 9]}}"#;
    let doc = json::from_str::<json::Value>(text)?;
    assert_eq!(doc["user"]["name"].as_str(), Some("Ada"));
    assert!(doc["missing"][0].is_null());

    let user = json::get(text, "user")?.unwrap();
    let path = &["user".into(), "ids".into(), 1.into()];
    assert_eq!(json::get_path(text, path)?.unwrap().as_str(), "9");
    let y = yaml::get_path("user: {ids: [7, 9]}", path)?.unwrap();
    let t = toml::get_path("user.ids = [7, 9]", path)?.unwrap();
    assert_eq!((y.as_u64(), t.as_u64()), (Some(9), Some(9)));

    let envelope: Envelope = json::from_str(text)?;
    assert_eq!(envelope.user, user);
    assert_eq!(json::to_string(&envelope)?, text);
    Ok(())
}
```

For one lookup, `get` takes a literal key or zero-based index. `get_path`
takes a slice of `Segment::Key` and `Segment::Index` steps. Dots in keys
are literal. An empty path selects the root. Both functions accept UTF-8
text or bytes, validate the entire input and return `Ok(None)` on a miss.

JSON skips unrelated tokens in place. A repeated key on the requested path
is an error. The returned `RawValue` borrows the exact JSON token, including
internal whitespace. Decode it later with `json::from_str(raw.as_str())`.
Raw fields require the streaming JSON reader. A buffered enum payload or
flattened field has already lost its original token boundaries.

YAML and TOML return a `Value` for the selected subtree. Their readers
discard unrelated values as they go. They still keep keys for duplicate
checks, YAML line positions and anchors for aliases, and TOML declarations
for later headers. Resolving escapes or normalized scalars can allocate.

## Read one value at a time

Each iterator yields a `Result<T>` and stops after the first error. Use
`take` or `break` to leave the remaining input unchecked.

```rust
use forge_std::{json, yaml, Result};

fn main() -> Result<()> {
    for name in json::stream_array::<&str>(r#"["Ada","Lin"]"#)?.take(1) {
        assert_eq!(name?, "Ada");
    }
    let input = b"1\n2\n3".as_slice();
    let mut ids = json::stream_reader::<u64, _>(input);
    assert_eq!(ids.next().transpose()?, Some(1));

    let mut docs = yaml::stream::<&str>("--- blue\n...\n--- green\n");
    assert_eq!(docs.next().transpose()?, Some("blue"));
    Ok(())
}
```

For NDJSON, multiline values and adjacent objects, use `json::stream` on
text or `json::stream_slice` on bytes. For one array, use `stream_array`
or `stream_array_slice`. All four support borrowed strings and
`json::RawValue`. Use `byte_offset()` to find the end of the last value
just read.

`json::stream_reader` and `json::stream_array_reader` accept any
`std::io::BufRead`, such as `BufReader<File>`. The result must own its data
(`T: for<'de> Deserialize<'de>`). One reusable buffer grows to fit the largest
encoded element. All array iterators check `[` immediately. Iterate to the end
to validate `]` and reject trailing data.

`yaml::stream` reads one document at a time. At column zero, `---` starts
a document and `...` ends one. Empty marked documents decode as null.
Comments between documents produce no items. Each document has its own
anchors and expansion limits. TOML accepts a single document.

## Local bundles and store

For the three default formats, run these commands inside the application.

```sh
forge std warm --release
forge std add
forge build --release
cargo build --locked
```

For a new package that needs YAML and logging, select both explicitly.
Add more modules later without replacing existing selections.

```sh
forge std add yaml log
forge std warm yaml log
forge std add full
forge std warm --release full
```

`add` writes source and licenses to `forge-libs/`, then calls Cargo offline
to add `forge-std` by relative path. Commit the directory, manifest and
lockfile. Earlier three-format bundles can be upgraded when their generated
`forge-std/Cargo.toml` and `forge-std/src/lib.rs` are intact. An upgrade
conflict names the files to restore before retrying. For details, see
[bundles and upgrades](cli.md#bundles-and-upgrades).

`warm` builds a temporary project without writing to the current one.
Select the same modules, compiler, profile, target and flags as the next
build. The store validates each dependency before reuse. An application
still compiles its own schema and links its binary.

For the allocator, use `forge std add alloc` or `forge std add alloc-hardened`
and install `forge_std::alloc::ForgeAlloc` with `#[global_allocator]` in the
application. The [standalone `forge-allocator`](../crates/forge-allocator)
exposes the same type. It and the direct `forge-hash`, `forge-time`,
`forge-log` and `forge-regex` crates need no procedural macros.

## Types and derives

`forge_std::CompactStr` and `forge_std::str::CompactStr` are the same owned
UTF-8 type. A 64-bit target stores up to 23 bytes inline in a 24-byte value.
Longer strings share immutable storage through `Arc<str>`. Use `&str` for
unescaped borrowed text, `Cow<'a, str>` when escapes can require ownership,
or `String` for mutable text. Looking up a `CompactStr` map key by `&str`
uses `Borrow<str>`.

Derive either trait or both. Implementations use generic readers and writers
with static dispatch. The derive crate only uses the compiler's `proc_macro`
API. The supported syntax includes structs, tuples, newtypes, enums, lifetimes,
type and const parameters, simple bounds and `where` clauses. Use
`#[forge(crate = "my_std")]` if Cargo renamed the `forge-std` dependency.

```rust
use forge_std::{Deserialize, Serialize};

#[derive(Serialize)]
struct Reply<'a> {
    text: &'a str,
}

#[derive(Deserialize)]
struct Request {
    #[serde(alias = "msg")]
    message: String,
}
```

The canonical attribute is `#[forge(...)]`. The same supported options work
in `#[serde(...)]`. Unknown Forge options produce a compile error. Options
specific to Serde are ignored under that spelling. The alias does not add
a dependency on Serde or implement Serde's traits. A custom hook takes
Forge's reader or writer.

| Where | Option | Effect |
|---|---|---|
| Struct or enum | `rename_all = "camelCase"` | Change field or variant spellings |
| Enum | `rename_all_fields = "camelCase"` | Change fields inside named variants. A variant may override this with `rename_all` |
| Struct or enum | `deny_unknown_fields` | Reject extra keys after named fields and flattened fields have been read |
| Named struct | `default`, `default = "settings"` | Fill missing fields from `Default` or a function returning the struct |
| Newtype | `transparent` | Use the single field as the complete representation |
| Enum | `tag = "kind"` | Share the same map between the discriminant and named fields or a map-like newtype |
| Enum | `tag = "kind", content = "args"` | Store the discriminant and optional payload separately in either input order |
| Enum | `untagged` | Try variants in declaration order, with bounded recursion and retries |
| Field or variant | `rename = "id"`, `rename(serialize = "id", deserialize = "key")` | Set one or both external names |
| Field or variant | `alias = "key"` | Accept another input name. Repeat for more aliases |
| Field or variant | `skip`, `skip_serializing`, `skip_deserializing` | Omit a field, default a skipped input or disallow a variant in that direction |
| Field or newtype payload | `default`, `default = "make_value"` | Supply a missing value. Field defaults take precedence over a container default |
| Field or newtype payload | `skip_serializing_if = "Option::is_none"` | Test the value by reference before writing |
| Named field | `flatten` | Move a struct or map into its parent. Named fields are collected before the remaining keys go to a map |
| Field or newtype payload | `with = "module"` | Call `module::serialize` and `module::deserialize` |
| Field or newtype payload | `serialize_with = "write"`, `deserialize_with = "read"` | Customize either direction independently |

Case rules are `lowercase`, `UPPERCASE`, `PascalCase`, `camelCase`,
`snake_case`, `SCREAMING_SNAKE_CASE`, `kebab-case` and
`SCREAMING-KEBAB-CASE`. Explicit names take priority. By default an enum
uses an external tag, with a string for a unit variant and a single-key map
for a data variant. A tuple variant with several elements needs an external
tag, an adjacent tag or `untagged`. A skipped standalone newtype payload
writes null where supported. A skipped variant returns an error.

A module used with `#[forge(with = "decimal")]` on a `u32` field can
encode a decimal string in all three formats.

```rust
mod decimal {
    use forge_std::{Deserialize, Deserializer, Result, Serializer};

    pub fn serialize<S: Serializer>(value: &u32, out: &mut S) -> Result<()> {
        out.string(&value.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(input: &mut D) -> Result<u32> {
        String::deserialize(input)?.parse().map_err(|_| input.error("expected u32"))
    }
}
```

## Wire formats

All three modules export `from_str`, `from_slice`, `to_string` and `to_vec`.
Errors expose a zero-based byte offset and a one-based line and UTF-8 byte
column. A missing `Option<T>` becomes `None`. Map keys have a textual
representation. Supported Rust key types include strings, integers and
booleans. A hash map has no stable iteration order.

- [JSON](json.md) decodes ordinary records directly. It also offers
  whitespace-separated streams, including NDJSON, pretty printing, validation
  and raw member access. A buffered `Value<'de>` retains numeric spellings.
  Flattening buffers extra fields and enum dispatch buffers its payload.
- [YAML 1.2 Core](https://yaml.org/spec/1.2.2/#103-core-schema) supports
  scalar mapping keys, flow and block collections, quoted,
  plain, literal and folded strings, directives and anchors. Alias expansion
  counts nodes and string bytes towards a shared 8 MiB copy budget. A document
  holds at most 4,096 anchor names. Unknown tags are inert. Cycles, forward
  references and complex collection keys are rejected. Use `stream` for
  multiple documents. The other readers require a single document.
  The `<<` key has no merge semantics. Output uses block collections and quotes
  strings to keep their types stable.
- [TOML 1.0](https://toml.io/en/v1.0.0) requires a map at the root. Integers
  must fit `i64`. Date and time tokens are validated, exposed as strings and
  written as quoted strings. `None` is omitted in tables and rejected in
  arrays. Nested records are emitted as inline tables. Reopening an explicitly
  defined table, changing the kind of a key or extending an inline table fails.

For typed decoding, YAML and TOML build an intermediate document with
borrowed strings where possible. They limit nesting to 64 levels. JSON
limits input nesting to 128 arrays and objects. Reading and writing can
change layout, comments and original quoting.

See the [JSON, YAML and TOML results](benchmarks.md#forge-std) for
decoding times and allocation counts. See the
[JSON benchmark](../bench/json/README.md)
and [configuration benchmark](../bench/formats/README.md) for reproduction.
