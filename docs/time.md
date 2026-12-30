# Dates and time

Enable `time` on `forge-std` or depend on `forge-time` directly. Both
interfaces work on Rust 1.85 and newer. To install the source bundle in an
ordinary Rust package and optionally warm the release cache, run

```sh
forge std warm --release time
forge std add time
```

For a registry dependency, select only the module you need.

```toml
[dependencies]
forge-std = { version = "0.3", default-features = false, features = ["time"] }
```

## From local time to UTC

```rust
use forge_std::time::{parse_rfc3339, DateTime, Duration, Timestamp, UtcOffset};

fn main() -> Result<(), forge_std::time::Error> {
    let local = parse_rfc3339("2000-03-01T01:15:00.500+05:30")?;
    let utc = local.to_timestamp();
    assert_eq!(utc.format_rfc3339(), "2000-02-29T19:45:00.5Z");
    assert_eq!(local.offset, UtcOffset::from_minutes(330)?);

    let next = utc.checked_add(Duration::from_secs(60)).unwrap();
    let mut buf = [0; 35];
    assert_eq!(next.write_rfc3339(&mut buf), "2000-02-29T19:46:00.5Z");
    assert_eq!(DateTime::from_timestamp(utc).to_offset(local.offset)?, local);
    assert_eq!(Timestamp::from_unix_nanos(-1).as_unix_secs(), -1);
    Ok(())
}
```

`DateTime` contains a validated date, time of day and fixed UTC offset.
Its equality includes all three. To compare instants from different
offsets, compare their `to_timestamp()` results. A positive offset is east
of UTC. The library has no time zone database or daylight saving rules.

## Clocks and arithmetic

- `Timestamp::now()` reads the system clock. Use `Instant::now()` and
  `elapsed()` for monotonic measurements.
- Unix seconds are signed 64-bit counts. Within each second, nanoseconds
  run from 0 to 999,999,999. Whole Unix seconds and milliseconds round
  down. One nanosecond before the epoch has Unix second -1.
- `checked_add` and `checked_sub` accept a standard `Duration` or a
  `SignedDuration`. They return `None` on overflow. `duration_since` gives
  the signed difference. `checked_duration_since` returns an unsigned
  duration or `None` when the arguments are reversed.
- `Date::new(year, month, day)` uses the proleptic Gregorian calendar,
  including year zero and negative years. Month, day and ordinal start at
  one. `weekday().number_from_monday()` counts Monday as one.
- `Date::from_unix_days` and `Date::to_unix_days` use constant-time
  arithmetic over 400-year cycles. All i32 years fit in a timestamp.
  For arbitrary i64 second counts, use
  `DateTime::checked_from_timestamp(timestamp, offset)` to check the year.

## RFC 3339 and ISO 8601

The parser handles the extended calendar date and time profile with
four-digit years, a required seconds field and a required offset. It
accepts `T`, `t` or a space, one to nine optional fractional digits after
a decimal point, and `Z`, `z` or a signed `HH:MM` offset. Numeric zero
offsets, including `-00:00`, normalize to UTC. The parser rejects leap
seconds, 24:00, impossible dates, incomplete offsets and trailing data.

`parse_rfc3339` retains the fixed offset. `Timestamp::parse_rfc3339`
converts to UTC. Formatting uses `T`, removes trailing fractional zeros
and writes UTC as `Z`. The output is at most 35 ASCII bytes.
`format_rfc3339()` returns an owned inline string with `as_str()` and
`Display`. `write_rfc3339(&mut [u8; 35])` borrows the caller's buffer.
Neither operation allocates.

For years outside 0000 through 9999 or offsets with sub-minute precision,
the `try_format_rfc3339` and `try_write_rfc3339` variants return an error.
Their infallible counterparts panic for those inputs. Converting a local
date at either end of the four-digit range to UTC can cross this boundary.
