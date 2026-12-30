# forge-log

[![crates.io](https://img.shields.io/crates/v/forge-log.svg)](https://crates.io/crates/forge-log)
[![docs.rs](https://docs.rs/forge-log/badge.svg)](https://docs.rs/forge-log)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-log/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std) - use standalone or enable `features = ["log"]` on `forge-std`.

Write synchronous text or JSON Lines with typed fields and per-module
filters. Send records to stderr or to your own `Write` sink.

## Why forge-log?

- Filtered macros skip the message and field expressions entirely.
- Format a complete record before locking the writer, including custom
  `Display` and `Debug` calls.
- Keep encoded records up to 1,024 bytes on the stack. Larger records reuse
  a growable buffer on each thread.
- Build without dependencies by default. Add `forge-time` for timestamps.

| Measurement | forge-log | tracing + subscriber | env_logger + JSON |
| --- | ---: | ---: | ---: |
| Cold release build | 0.388 s | 9.112 s | 11.614 s |
| 100k JSON records | 19.584 ms | 100.998 ms | 89.328 ms |

With `time`, Forge built in **0.490 s** and wrote 100k timestamped records
in **31.448 ms**. All three columns above omit timestamps. The
[benchmark](https://github.com/0xtlt/forge/blob/main/docs/benchmarks.md#forge-std) used Rust 1.101.0 on a shared
Linux Ryzen 7 2700X, three builds with cached sources and empty targets,
and seven single-threaded runs into a byte counter. These medians cover
short records measured before the change to overflow buffering. They
exclude terminal and disk I/O. The reference stacks include JSON support
and filtering.

## Install

Choose one dependency in `Cargo.toml`.

```toml
[dependencies]
forge-log = "0.3"
# Or import through forge_std::log
# forge-std = { version = "0.3", default-features = false, features = ["log"] }
```

For a project with bundled sources, run these commands instead.

```sh
forge std add log
forge std warm --release log
```

The `forge-std` module enables RFC 3339 timestamps. For the same behavior
standalone, set `forge-log = { version = "0.3", features = ["time"] }`.

## Quick start

Initialize once in your application. Keep numbers and booleans typed
when the output is JSON.

```rust
use forge_log::{debug, info, Format, Logger};

fn main() -> Result<(), forge_log::InitError> {
    Logger::builder()
        .format(Format::Json)
        .filter("info,app::db=debug")
        .init()?;
    info!("listening on port {}", 8080);
    info!("request", method = "GET", status = 200_u16, cached = true);
    debug!("connection pool ready");
    Ok(())
}
```

For an independent sink, use `build` and pass the logger explicitly. The
fallible `log` and `flush` methods let the caller handle I/O errors.

```rust
use forge_log::{Level, Logger};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let logger = Logger::builder()
        .writer(std::io::stdout())
        .filter("warn")
        .build()?;
    logger.log(Level::Warn, "app", format_args!("retry {}", 2), &[])?;
    logger.flush()?;
    Ok(())
}
```

## API and features

| Entry | Purpose |
| --- | --- |
| `error!`, `warn!`, `info!`, `debug!`, `trace!` | Emit through the global logger |
| `Format::Text`, `Format::Json` | Human-readable lines or structured UTF-8 |
| `Logger::builder()` | Choose a filter, format and writer |
| `Level`, `enabled`, `max_level` | Inspect filtering before expensive work |
| `time` | Include an RFC 3339 timestamp using `forge-time` |

## Scope and limits

- Macros are silent before initialization. A second global installation
  returns `InitError::AlreadyInitialized`.
- Without an explicit filter, `RUST_LOG` defaults to `info`. The longest
  matching module prefix wins. Invalid levels and non-Unicode values
  return `InitError::InvalidFilter`.
- Writes are synchronous. A slow sink delays writers. The stack limit
  includes the newline, and custom formatters or sinks can allocate.

[Logging guide](https://github.com/0xtlt/forge/blob/main/docs/log.md) | [API](https://docs.rs/forge-log)

Licensed under MIT OR Apache-2.0.
