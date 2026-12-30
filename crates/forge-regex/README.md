# forge-regex

[![crates.io](https://img.shields.io/crates/v/forge-regex.svg)](https://crates.io/crates/forge-regex)
[![docs.rs](https://docs.rs/forge-regex/badge.svg)](https://docs.rs/forge-regex)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-regex/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std) - use standalone or enable `features = ["regex"]` on `forge-std`.

Compile a pattern once, extract named captures, replace text and classify
UTF-8 input without an external dependency or procedural macro.

## Why forge-regex?

- Borrow matches and report byte offsets on UTF-8 boundaries.
- Search in linear time in the input length for a fixed pattern.
- Combine SIMD literal filters, bounded lazy DFAs and a prioritized VM.
- Use sets to check many patterns and keep their original indices.

| Measurement | forge-regex | regex 1.13.2 |
| --- | ---: | ---: |
| Cold release build | 0.976 s | 4.932 s |
| Cold dev build | 0.552 s | 2.643 s |
| Find Rust keywords | 8.068 ms | 13.853 ms |
| Find Rust identifiers | 58.680 ms | 91.042 ms |
| Extract HTTP captures | 14.953 ms | 21.184 ms |

[Measurements](https://github.com/0xtlt/forge/blob/main/docs/benchmarks.md#forge-std) used Rust 1.101.0 on a
shared Linux Ryzen 7 2700X. Build times are medians of five runs with
cached sources and empty targets. Search times are medians of 11 runs
with precompiled patterns over 297 Rust files (8.4 MB) or 50,000 synthetic
HTTP log lines (7.7 MB). Results depend on the expression and corpus.
For the word pattern the difference was less than 1%.

## Install

Choose one dependency in `Cargo.toml`.

```toml
[dependencies]
forge-regex = "0.3"
# Or import through forge_std::regex
# forge-std = { version = "0.3", default-features = false, features = ["regex"] }
```

For a project with bundled sources, run these commands instead.

```sh
forge std add regex
forge std warm --release regex
```

## Quick start

Extract fields by name and change their representation. Braces separate
a capture reference from the rest of the replacement.

```rust
use forge_regex::Regex;

fn main() -> Result<(), forge_regex::Error> {
    let pair = Regex::new(r"(?<key>\w+)=(?<value>\d+)")?;
    let text = "port=443 retries=3";
    let fields = pair.captures(text).unwrap();
    assert_eq!(&fields["key"], "port");
    assert_eq!(fields.name("value").unwrap().range(), 5..8);
    assert_eq!(pair.replace_all(text, "${key}:$value"), "port:443 retries:3");
    Ok(())
}
```

Classify a request by method and status in one call.

```rust
use forge_regex::RegexSet;

fn main() -> Result<(), forge_regex::Error> {
    let rules = RegexSet::new([r"^GET ", r"^POST ", r" 5\d\d$"])?;
    let hits = rules.matches("GET /health 503");
    assert_eq!(hits.iter().collect::<Vec<_>>(), [0, 2]);
    Ok(())
}
```

## API and features

| Entry | Purpose |
| --- | --- |
| `Regex::new` | Compile a pattern or report an error with a byte offset |
| `is_match`, `find`, `find_iter` | Check for a hit or borrow `Match` values |
| `captures`, `captures_iter` | Extract `Captures` by index or name |
| `split`, `replace`, `replace_all` | Split input or rewrite matched spans |
| `RegexSet` | Find which patterns matched |
| `escape`, `NoExpand` | Treat pattern or replacement text literally |

The standalone crate has no feature flags. Use `regex` on `forge-std` for
the same API under `forge_std::regex`.

## Scope and limits

- Backreferences and lookaround are rejected. The supported Unicode
  properties and scripts are listed in the [syntax guide](https://github.com/0xtlt/forge/blob/main/docs/regex.md).
- Compilation limits include 64 KiB of pattern text, 64 levels of nesting
  and 256 capture groups. Some iterators use extra memory for long rescans.
- Unbraced `$name` consumes `[A-Za-z0-9_]+`. Use `${name}` for Unicode or
  punctuation, including `${user.id}`. Use `$$` for a literal dollar sign.

[API](https://docs.rs/forge-regex) | [Syntax and limits](https://github.com/0xtlt/forge/blob/main/docs/regex.md)

Licensed under MIT OR Apache-2.0. The Unicode 16.0.0 data in
`src/unicode.rs` includes its Unicode license.
