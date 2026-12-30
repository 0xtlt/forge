# forge-std

[![crates.io](https://img.shields.io/crates/v/forge-std.svg)](https://crates.io/crates/forge-std)
[![docs.rs](https://docs.rs/forge-std/badge.svg)](https://docs.rs/forge-std)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-std/latest/source/)

**One zero-dependency standard library for Rust (JSON, YAML, TOML, Alloc, Hash, Time, Log, Regex) - works with stock Cargo or pre-warmed with Forge.**

The whole library uses only Rust and first-party Forge crates. Choose any
combination of modules. Shared types and derives stay available even when
every module is off.

[Guides](https://forge.prismsdk.dev) | [API](https://docs.rs/forge-std) | [Source](https://github.com/0xtlt/forge) | [Benchmarks](https://github.com/0xtlt/forge/blob/main/docs/benchmarks.md#forge-std)

## Pick a module

| Feature | What you get | Cold release build | Measured workload |
| --- | --- | --- | --- |
| [`json`](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | Typed records, streams, raw values | No `syn` | 1.87x vs `serde_json` on 207 MB of events |
| [`yaml`](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | YAML 1.2 Core, aliases, multiple documents | No `syn` | 2.78x vs `serde_yaml` on 2,048 services |
| [`toml`](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | TOML 1.0 tables and arrays | No `syn` | 2.07x vs `toml` on 2,048 services |
| [`alloc`](https://github.com/0xtlt/forge/blob/main/docs/forge-alloc.md) | `ForgeAlloc`, per-thread heaps | 0.912 s standalone | 26.3% less time and 8.0% less peak RSS vs glibc on a Rust parser |
| [`hash`](https://github.com/0xtlt/forge/blob/main/docs/hash.md) | SHA-256, HMAC, BLAKE3, maps and sets | 6.21x vs `sha2` + `blake3` + `ahash` | 1.23x throughput vs `blake3` on 64 MiB with AVX2 |
| [`time`](https://github.com/0xtlt/forge/blob/main/docs/time.md) | RFC 3339, civil dates, fixed offsets | 7.47x vs `chrono` | 1.80x vs `chrono` on 1M parses |
| [`log`](https://github.com/0xtlt/forge/blob/main/docs/log.md) | Text and JSON Lines, target filters | 18.6x vs `tracing` + subscriber | 5.16x vs that stack on 100k JSON records without timestamps |
| [`regex`](https://github.com/0xtlt/forge/blob/main/docs/regex.md) | UTF-8 search, captures, replacement | 5.06x vs `regex` | 1.72x vs `regex` on Rust keywords |

These are workload-specific medians. Ratios compare reference time with
Forge time, except for throughput. Format tests ran on a Ryzen 7 8700GE.
No cold times were recorded for the formats. Other tests used a Ryzen 7
2700X and stock Rust 1.101.0. Builds used cached sources and empty targets.
The times cover individual libraries, including `forge-log` with `time`.
See the [method and caveats](https://github.com/0xtlt/forge/blob/main/docs/benchmarks.md#forge-std).

## Install

Choose one line in your `Cargo.toml`.

```toml
[dependencies]
forge-std = "0.3"  # JSON, YAML and TOML
# forge-std = { version = "0.3", features = ["full"] }
# forge-std = { version = "0.3", default-features = false, features = ["json", "regex"] }
```

To vendor the sources into a package with Forge, start in its directory.

```sh
forge std add json regex       # select two modules
forge std warm json regex      # populate the dev store
forge std add full             # add the remaining modules
forge std warm --release full  # prebuild the release configuration
```

Commit `forge-libs/`, the manifest and the lockfile. Team members can use
ordinary Cargo. Running either command without module names selects the
three formats. Warming the store leaves the project untouched.

## One schema, three formats

This example uses the default features. The two derives share field names
and defaults across all three codecs.

```rust
use forge_std::{json, toml, yaml, CompactStr, Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[forge(rename_all = "camelCase")]
struct Service {
    service_name: CompactStr,
    #[forge(default)]
    ports: Vec<u16>,
}

fn main() -> forge_std::Result<()> {
    let service: Service = yaml::from_str("serviceName: api\nports: [443]\n")?;
    let encoded = json::to_string(&service)?;
    assert_eq!(encoded, r#"{"serviceName":"api","ports":[443]}"#);
    let restored: Service = toml::from_str(&toml::to_string(&service)?)?;
    assert_eq!(restored.ports, [443]);
    Ok(())
}
```

## Extract and log a request

Enable `full` for the next two examples. This one records a path fingerprint
and the Unix time of a request.

```rust
use forge_std::{hash::sha256, log, regex::Regex, time::parse_rfc3339};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    log::Logger::builder().format(log::Format::Json).filter("info").init()?;
    let request = Regex::new(r"^(\S+) GET (\S+)$")?;
    let fields = request.captures("2026-02-01T10:00:00Z GET /health").unwrap();
    let at = parse_rfc3339(&fields[1])?.to_timestamp();
    let id = sha256(fields[2].as_bytes());
    log::info!("request", unix_secs = at.as_unix_secs(), path_hash = format_args!("{id}"));
    Ok(())
}
```

## Select the allocator in the application

```rust
use forge_std::alloc::ForgeAlloc;

#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();

fn main() {
    let bytes = vec![42_u8; 8192];
    assert_eq!(bytes.len(), 8192);
}
```

## Feature combinations

| Selection | Effect |
| --- | --- |
| Always | `str::CompactStr`, `CompactStr`, `Value`, `Serialize`, `Deserialize` and both derives |
| `default` | `json`, `yaml` and `toml` |
| `full` | All eight modules with the standard allocator profile |
| `alloc-hardened` | Enables `alloc` with extra checks, scrubbing and quarantine |
| `log` | Includes timestamp support internally. Enable `time` to access `forge_std::time` |

The derives use Rust's `proc_macro` API directly. For a build without
procedural macros, use [`forge-allocator`](https://crates.io/crates/forge-allocator),
[`forge-hash`](https://crates.io/crates/forge-hash), [`forge-time`](https://crates.io/crates/forge-time),
[`forge-log`](https://crates.io/crates/forge-log) or [`forge-regex`](https://crates.io/crates/forge-regex)
directly. The allocator takes effect only after the application selects it.

Licensed under MIT OR Apache-2.0.
