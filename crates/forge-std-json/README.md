# forge-std-json

[![crates.io](https://img.shields.io/crates/v/forge-std-json.svg)](https://crates.io/crates/forge-std-json)
[![docs.rs](https://docs.rs/forge-std-json/badge.svg)](https://docs.rs/forge-std-json)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-std-json/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

Use JSON validation, borrowed member lookup and compact UTF-8 strings from
C11 or C++11 through the versioned Forge JSON ABI.

## Quick start

In the crate directory, run `cargo build --release`. Include the header
from `include/` and link the static or shared `forge_std_json` library.
Check the ABI version before using the exported functions.

```c
#include "forge_std_json.h"

int main(void) {
    const uint8_t text[] = "{\"id\":7}";
    forge_bytes input = {text, sizeof(text) - 1};
    forge_json_error error;
    if (forge_std_json_abi_version() != FORGE_STD_JSON_ABI_VERSION) {
        return 2;
    }
    return forge_std_json_validate(input, &error) == FORGE_OK ? 0 : 1;
}
```

## API and ownership

| Entry | Purpose |
| --- | --- |
| `forge_std_json_validate` | Validate a complete document and locate errors |
| `forge_std_json_get` | Borrow a member from the input |
| `forge_std_json_scan_string` | Locate a string boundary |
| `forge_rt_str_init`, `forge_rt_str_clone` | Initialize an opaque, owned string slot |
| `forge_rt_str_view`, `forge_rt_str_drop` | Borrow UTF-8 bytes or release the slot |

The crate has no feature flags. Pass byte lengths explicitly. A borrowed
view lives only as long as its input. Drop each successfully initialized
string once and never copy the opaque bytes. The header defines the full
alignment and ownership contract. Rust applications can use `forge_std::json`.

[Native guide](https://github.com/0xtlt/forge/blob/main/docs/json.md) | [Header](https://docs.rs/crate/forge-std-json/latest/source/include/forge_std_json.h) | [C client](https://docs.rs/crate/forge-std-json/latest/source/examples/event.c)

Licensed under MIT OR Apache-2.0.
