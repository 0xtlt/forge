# Structured logging

Enable the `log` feature on `forge-std` for timestamped records. The
standalone `forge-log` crate defaults to no dependencies and offers an
optional `time` feature for the same RFC 3339 timestamps. Both interfaces
use declarative macros and work on Rust 1.85 and newer.

```sh
forge std warm --release time log
forge std add time log
```

Select `log` alone if the application does not also use `forge_std::time`.

```toml
[dependencies]
forge-std = { version = "0.3", default-features = false, features = ["log"] }
```

## Log messages and fields

```rust
use forge_std::log::{self, debug, info, Format, Logger};

fn main() -> Result<(), log::InitError> {
    Logger::builder().format(Format::Json).init()?;
    let port = 8080;
    info!("started on port {}", port);
    info!("request", method = "GET", status = 200u16, latency_ms = 12);
    debug!("listening on {port}");
    Ok(())
}
```

The second record has this shape when the binary is named `app`.

```json
{"timestamp":"2026-01-02T03:04:05.123Z","level":"INFO","target":"app","message":"request","fields":{"method":"GET","status":200,"latency_ms":12}}
```

Use `error!`, `warn!`, `info!`, `debug!` or `trace!` for a literal,
a Rust format string with positional arguments, or a message followed by
`key = value` fields. Named fields are separate from the message. Capture
local variables in the message with `{name}`. Fields preserve integer,
boolean and finite float types. `None` and non-finite floats become JSON
`null`. Strings, characters, and `format_args!` values are escaped.
The nested `fields` object keeps application keys separate from metadata.

## Filter directives

`Logger::builder().init()` reads `RUST_LOG` once. The default is `info`.
Calling `.filter("warn,app::http=debug")` overrides the environment.
Level names are case insensitive. Module prefixes are case sensitive and
match the start of the caller's `module_path!()` string.

| RUST_LOG | Enabled records |
| --- | --- |
| `warn` | Errors and warnings everywhere |
| `info,app=debug,app::noisy=warn` | Info globally, debug under app, warnings under app::noisy |
| `app=trace,app::sql=off` | All levels under app except app::sql, all other targets off |
| `app` | Trace and above for targets starting with app |
| `off` | None |

The longest matching prefix wins and the last directive for an identical
prefix wins. A bare target or `target=` selects trace. A nonempty list of
target rules without a global level disables unmatched modules. An invalid
level after `=` or a non-Unicode `RUST_LOG` returns `InitError::InvalidFilter`.
An explicit filter bypasses the environment. Directives only filter levels
and module paths.

## Writers and cost

Before initialization, macros are silent. Install one global logger per
process. A second installation returns `InitError::AlreadyInitialized`.
A relaxed atomic load rejects levels above the global maximum. Module
filters also run before evaluating message arguments or fields.

`Format::Text` is the default. It writes one line per record with ANSI
level colors when stderr is a terminal and `NO_COLOR` is absent.
`Format::Json` emits UTF-8 JSON Lines. Both formats finish the entire record,
including custom `Display` and `Debug` calls, before locking the writer.
The lock covers the complete write, so concurrent records stay together.
Records up to 1,024 encoded bytes including the newline fit on the stack.
Longer records can allocate a growable buffer. Each thread reuses its
buffer on subsequent overflows and releases it on exit. User expressions
and custom writers can allocate independently.

For tests or independent sinks use `.writer(writer).build()?` with a
`std::io::Write + Send + 'static` writer. Call `logger.log(...)` to handle
I/O errors explicitly. Macros ignore writer errors, and nested records
from a writer or formatter are dropped to avoid a recursive lock.
Call `log::flush()` before exit when using a buffered global writer.
