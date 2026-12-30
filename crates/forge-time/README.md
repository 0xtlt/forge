# forge-time

[![crates.io](https://img.shields.io/crates/v/forge-time.svg)](https://crates.io/crates/forge-time)
[![docs.rs](https://docs.rs/forge-time/badge.svg)](https://docs.rs/forge-time)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-time/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std) - use standalone or enable `features = ["time"]` on `forge-std`.

Read an RFC 3339 timestamp, preserve its offset, convert it to UTC and write
it back into a fixed-size buffer.

## Why forge-time?

- Separate calendar dates, fixed-offset date-times and Unix timestamps.
- Parse and format RFC 3339 without a heap allocation.
- Use checked arithmetic and signed durations across the Unix epoch.
- Ship one crate with the Rust standard library and no procedural macros.

| Measurement | forge-time | chrono 0.4.46 | time 0.3.55 |
| --- | ---: | ---: | ---: |
| Cold release build | 0.287 s | 2.144 s | 3.082 s |
| Parse 1M timestamps | 24.013 ms | 43.112 ms | 24.934 ms |
| Write 1M to a buffer | 27.234 ms | 230.326 ms | 65.724 ms |
| Format 1M owned results | 21.560 ms | 68.137 ms | 33.952 ms |

[Measurements](https://github.com/0xtlt/forge/blob/main/docs/benchmarks.md#forge-std) used Rust 1.101.0 on a
shared Linux Ryzen 7 2700X. The table shows medians of three builds with
cached sources and empty targets, and seven runs over eight inputs with
different offsets and fractional precision. `chrono` used default features.
`time` enabled parsing and formatting. The owned Forge result stores its
bytes inline. The buffer test allows both `Z` and `+00:00` for UTC.

## Install

Choose one dependency in `Cargo.toml`.

```toml
[dependencies]
forge-time = "0.3"
# Or import through forge_std::time
# forge-std = { version = "0.3", default-features = false, features = ["time"] }
```

For a project with bundled sources, run these commands instead.

```sh
forge std add time
forge std warm --release time
```

## Quick start

Convert an offset timestamp and add 30 seconds. The UTC date falls on
the previous day.

```rust
use forge_time::{parse_rfc3339, Duration};

fn main() -> Result<(), forge_time::Error> {
    let local = parse_rfc3339("2000-02-29T04:30:00.125+05:30")?;
    let utc = local.to_timestamp();
    let later = utc.checked_add(Duration::from_secs(30)).unwrap();
    let mut buffer = [0; 35];
    assert_eq!(later.write_rfc3339(&mut buffer), "2000-02-28T23:00:30.125Z");
    Ok(())
}
```

Preserve the sign of a difference when events arrive out of order.

```rust
use forge_time::Timestamp;

fn main() {
    let created = Timestamp::from_unix_millis(1_500);
    let received = Timestamp::from_unix_millis(1_000);
    let delta = received.duration_since(created);
    assert_eq!(delta.as_millis(), -500);
    assert!(received.checked_duration_since(created).is_none());
}
```

## API and features

| Entry | Purpose |
| --- | --- |
| `Timestamp` | UTC instant, Unix conversions and `now()` |
| `Date`, `Time`, `DateTime`, `UtcOffset` | Validated civil components and fixed offsets |
| `parse_rfc3339` | Parse and retain the original fixed offset |
| `Timestamp::parse_rfc3339` | Parse and convert directly to UTC |
| `SignedDuration`, `Duration` | Signed differences and standard unsigned spans |
| `Instant` | Monotonic elapsed time via `std::time` |

The standalone crate has no feature flags. Enable `time` on `forge-std`
to use the same API as `forge_std::time`.

## Scope and limits

- Offsets are fixed. There is no time zone database or daylight-saving rule engine.
- Parsing requires seconds and an offset. It rejects leap seconds,
  `24:00` and more than nine fractional digits.
- For years outside 0000 through 9999 or offsets with seconds, use
  `try_format_rfc3339` or `try_write_rfc3339` to handle the error.

[Time guide](https://github.com/0xtlt/forge/blob/main/docs/time.md) | [API](https://docs.rs/forge-time)

Licensed under MIT OR Apache-2.0.
